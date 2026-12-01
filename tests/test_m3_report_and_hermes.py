"""Tests for M3: Hermes adapters, reconciled Decimal ROI reports, CLI report, and pre-push hygiene."""
from __future__ import annotations

import asyncio
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from hermes_router import cli
from hermes_router.adapters.hermes import (
    DelegateRequest,
    HermesDelegateBridge,
    HermesMemoryBridge,
)
from hermes_router.config import load_app_config
from hermes_router.memory import DispatchAttempt, SQLiteMemoryProvider, SecretScrubber
from hermes_router.models import ModelRegistry, TokenUsage
from hermes_router.report import generate_roi_report
from hermes_router.router import CostRouter, ExecutionContext, ExecutionOutcome

ROOT = Path(__file__).resolve().parent.parent


class TestM3ReportAndHermes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.td = Path(self.tmp.name)
        cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        mem_cfg = replace(cfg.routing_cfg.memory, snapshot_dir=str(ROOT / "memories/example"))
        self.app_cfg = replace(cfg, routing_cfg=replace(cfg.routing_cfg, memory=mem_cfg))
        self.reg = ModelRegistry(self.app_cfg.models_cfg)
        self.db_path = self.td / "m3.sqlite"
        self.memory = SQLiteMemoryProvider(self.db_path, mem_cfg)
        self.router = CostRouter(self.reg, self.app_cfg, self.memory)

    def tearDown(self) -> None:
        self.memory.close()
        self.tmp.cleanup()

    def test_hermes_memory_bridge_lifecycle_and_dynamic_routes(self) -> None:
        bridge = HermesMemoryBridge(self.memory, self.reg, self.router)
        init_info = bridge.initialize()
        self.assertTrue(init_info["prefix_sha256"])
        self.assertIn("<soul>", init_info["rendered_prefix"])

        # sync_turn must scrub secrets before FTS5 indexing
        entry_id = bridge.sync_turn(
            run_id="h-run-1",
            task_type="code_edit",
            content="Worktree fix lesson: avoid committing pycache; never log sk-proj-secret1234567890abcdefghij",
            tags=("worktree", "pycache"),
        )
        self.assertGreater(entry_id, 0)

        recalled = bridge.prefetch_all("worktree pycache", task_type="code_edit", limit=3)
        self.assertIn("<recalled_memory>", recalled)
        self.assertIn("avoid committing pycache", recalled)
        self.assertNotIn("sk-proj-secret123", recalled)
        self.assertIn("[REDACTED:", recalled)

        routes = bridge.export_model_routes(task_type="code_edit")
        route_names = [r["route_name"] for r in routes]
        self.assertEqual(route_names, ["fast_cheap_coder", "balanced_coder", "frontier_reasoner"])
        self.assertTrue(all("sample_unit_cost_usd" in r for r in routes))

    def test_hermes_delegate_bridge_direct_and_dag_plus_reconciled_roi_report(self) -> None:
        async def mock_exec(ctx: ExecutionContext) -> ExecutionOutcome:
            if ctx.node.node_id == "n2" and ctx.model.tier == "cheap":
                return ExecutionOutcome(
                    outcome="VERIFY_FAIL",
                    usage=TokenUsage(input_tokens=2000, cached_tokens=500, output_tokens=400),
                    latency_ms=100,
                    error_summary="test failure",
                )
            return ExecutionOutcome(
                outcome="PASS",
                usage=TokenUsage(input_tokens=3000, cached_tokens=1000, output_tokens=600),
                latency_ms=150,
                output_summary="done",
            )

        delegate = HermesDelegateBridge(self.app_cfg, self.reg, self.router, self.memory, executor=mock_exec)

        # 1) Small request -> direct route without DAG overhead
        direct_res = asyncio.run(
            delegate.delegate_task(
                DelegateRequest(
                    run_id="h-direct-1",
                    task="Fix one typo in README",
                    target_files=("README.md",),
                    estimated_subtasks=1,
                )
            )
        )
        self.assertEqual(direct_res.mode, "direct")
        self.assertEqual(direct_res.status, "ROUTED_DIRECT")
        self.assertEqual(direct_res.recommended_model_id, "fast_cheap_coder")

        # 2) Large request -> DAG execution with escalation
        dag_res = asyncio.run(
            delegate.delegate_task(
                DelegateRequest(
                    run_id="h-dag-1",
                    task="Refactor two modules and run checks across 3 files",
                    target_files=("a.py", "b.py", "c.py"),
                    estimated_subtasks=2,
                    dag_payload={
                        "nodes": [
                            {
                                "node_id": "n1",
                                "title": "Edit A",
                                "task_type": "code_edit",
                                "prompt": "Edit A",
                                "deps": [],
                                "required_traits": ["coding"],
                                "min_tier": "cheap",
                                "write_scope": ["a.py"],
                            },
                            {
                                "node_id": "n2",
                                "title": "Edit B",
                                "task_type": "code_edit",
                                "prompt": "Edit B",
                                "deps": [],
                                "required_traits": ["coding"],
                                "min_tier": "cheap",
                                "write_scope": ["b.py"],
                            },
                        ]
                    },
                )
            )
        )
        self.assertEqual(dag_res.mode, "dag")
        self.assertEqual(dag_res.status, "SUCCESS")
        self.assertLess(dag_res.total_cost_usd, dag_res.baseline_frontier_cost_usd)

        # Also add one independent review record to confirm worker vs review separation in report
        self.memory.record_attempt(
            DispatchAttempt(
                run_id="h-dag-1",
                node_id="n1::review",
                task_type="code_review",
                attempt_no=1,
                model_id="balanced_coder",
                tier="balanced",
                input_tokens=500,
                cached_tokens=0,
                output_tokens=50,
                cost_usd=Decimal("0.00105000"),
                latency_ms=80,
                outcome="PASS",
            )
        )

        # 3) Verify exact Decimal ledger reconciliation & CLI report (JSON + Markdown)
        rep = generate_roi_report(self.db_path, run_id="h-dag-1")
        self.assertTrue(rep.ledger_reconciled)
        self.assertEqual(rep.reconciliation_diff_usd, Decimal("0.00000000"))
        self.assertEqual(rep.worker_cost_usd, dag_res.total_cost_usd)
        self.assertEqual(rep.review_cost_usd, Decimal("0.00105000"))
        self.assertEqual(rep.total_all_cost_usd, rep.worker_cost_usd + rep.review_cost_usd)
        self.assertEqual(rep.escalated_nodes, 1)
        self.assertEqual(rep.escalation_rate_pct, Decimal("50.0"))
        self.assertGreater(rep.saved_vs_frontier_pct, Decimal("0"))

        buf_json = io.StringIO()
        with redirect_stdout(buf_json):
            rc1 = cli.main(
                [
                    "report",
                    "--models",
                    str(ROOT / "config/models.example.toml"),
                    "--routing",
                    str(ROOT / "config/routing.example.toml"),
                    "--db",
                    str(self.db_path),
                    "--run-id",
                    "h-dag-1",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(rc1, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertTrue(parsed["ledger_reconciled"])

        buf_md = io.StringIO()
        with redirect_stdout(buf_md):
            rc2 = cli.main(
                [
                    "report",
                    "--models",
                    str(ROOT / "config/models.example.toml"),
                    "--routing",
                    str(ROOT / "config/routing.example.toml"),
                    "--db",
                    str(self.db_path),
                    "--format",
                    "markdown",
                ]
            )
        self.assertEqual(rc2, 0)
        md_out = buf_md.getvalue()
        self.assertIn("账本逐笔复算对账", md_out)
        # Escalated model (balanced_coder on code_edit entered at attempt 3) must show N/A, not 0.0%
        self.assertIn("| `code_edit` | `balanced_coder` | `balanced` | 1 | 100.0% | N/A |", md_out)
        # No scientific notation like 0E-8 in formatted report output
        self.assertNotIn("0E-8", md_out)
        self.assertNotIn("0E-8", buf_json.getvalue())

    def test_pre_push_repository_hygiene_and_secret_scan(self) -> None:
        """Verify zero real secrets, zero host home paths, and no tracked runtime artifacts."""
        scrubber = SecretScrubber()
        if (ROOT / ".git").exists():
            tracked = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True).splitlines()
            others = subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard"], cwd=str(ROOT), text=True
            ).splitlines()
            candidates = sorted(set(tracked + others))
        else:
            candidates = sorted(
                str(p.relative_to(ROOT))
                for p in ROOT.rglob("*")
                if p.is_file()
                and not any(
                    part in (".venv", "__pycache__", ".worktrees", "state", ".git")
                    for part in p.parts
                )
                and not p.name.startswith("._")
                and p.name != ".DS_Store"
            )
        self.assertTrue(candidates)

        for rel in candidates:
            self.assertFalse(rel.endswith(".sqlite"), f"SQLite file must not be tracked: {rel}")
            self.assertNotEqual(rel, ".env", ".env must never be tracked")
            self.assertNotIn(rel, ("config/models.toml", "config/routing.toml"))
            # Skip test files that intentionally embed synthetic dummy tokens to test SecretScrubber
            if rel.startswith("tests/"):
                continue
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
            self.assertNotIn("/Users/", text, f"Hardcoded host path found in {rel}")
            self.assertFalse(scrubber.has_secrets(text), f"Potential secret found in {rel}")


if __name__ == "__main__":
    unittest.main()
