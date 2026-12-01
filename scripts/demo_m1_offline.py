#!/usr/bin/env python3
"""Offline M1 end-to-end simulation: Gatekeeper -> DAG -> Parallel Dispatch + Escalation -> Hermes Memory."""
from __future__ import annotations

import asyncio
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hermes_router.config import load_app_config
from hermes_router.gatekeeper import Gatekeeper, TaskRequest
from hermes_router.memory import SQLiteMemoryProvider
from hermes_router.models import ModelRegistry, TokenUsage
from hermes_router.planner import validate_and_build_dag
from hermes_router.router import CostRouter, DAGOrchestrator, ExecutionContext, ExecutionOutcome


async def main() -> None:
    app_cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
    registry = ModelRegistry(app_cfg.models_cfg)
    gk = Gatekeeper(app_cfg.routing_cfg.gatekeeper)

    decision = gk.evaluate(
        TaskRequest(
            prompt="Refactor auth, billing, and integration tests across 3 modules",
            target_files=("src/auth.py", "src/billing.py", "tests/test_integration.py"),
            estimated_subtasks=3,
        )
    )
    print(f"[Gatekeeper] mode={decision.mode} reasons={decision.reasons}")

    dag = validate_and_build_dag(
        {
            "nodes": [
                {
                    "node_id": "auth",
                    "title": "Refactor auth module",
                    "task_type": "code_edit",
                    "prompt": "Add token expiry helper",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/auth.py"],
                    "verify_cmds": ["pytest tests/test_auth.py"],
                },
                {
                    "node_id": "billing",
                    "title": "Refactor billing module",
                    "task_type": "code_edit",
                    "prompt": "Fix rounding edge case",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/billing.py"],
                    "verify_cmds": ["pytest tests/test_billing.py"],
                },
                {
                    "node_id": "integrate",
                    "title": "Wire integration tests",
                    "task_type": "refactor",
                    "prompt": "Verify auth + billing integration",
                    "deps": ["auth", "billing"],
                    "required_traits": ["coding", "refactor"],
                    "min_tier": "balanced",
                    "write_scope": ["tests/test_integration.py"],
                    "verify_cmds": ["pytest tests/test_integration.py"],
                },
            ]
        },
        registry,
        app_cfg.routing_cfg.budget.default_node_budget_usd,
    )
    print(f"[Planner] validated DAG waves={dag.waves}")

    with tempfile.TemporaryDirectory() as td:
        mem_cfg = app_cfg.routing_cfg.memory
        # Point snapshot_dir to memories/example for offline demo
        from dataclasses import replace

        demo_mem_cfg = replace(mem_cfg, snapshot_dir=str(ROOT / "memories/example"))
        memory = SQLiteMemoryProvider(Path(td) / "demo.sqlite", demo_mem_cfg)
        try:
            router = CostRouter(registry, app_cfg, memory)

            async def mock_exec(ctx: ExecutionContext) -> ExecutionOutcome:
                await asyncio.sleep(0.01)
                if ctx.node.node_id == "billing" and ctx.model.tier == "cheap":
                    return ExecutionOutcome(
                        outcome="VERIFY_FAIL",
                        usage=TokenUsage(input_tokens=4000, cached_tokens=1200, output_tokens=700),
                        latency_ms=110,
                        error_summary="Decimal precision mismatch in billing test",
                    )
                return ExecutionOutcome(
                    outcome="PASS",
                    usage=TokenUsage(input_tokens=4500, cached_tokens=1500, output_tokens=900),
                    latency_ms=180,
                    output_summary="All unit tests green",
                )

            orch = DAGOrchestrator(app_cfg, registry, router, memory, mock_exec)
            res = await orch.execute_dag("demo-m1-001", "/tmp/demo-repo", dag)
            saved_pct = (
                (Decimal("1") - res.total_cost_usd / res.baseline_frontier_cost_usd) * Decimal("100")
                if res.baseline_frontier_cost_usd > 0
                else Decimal("0")
            )
            print(f"[Result] status={res.status} snapshot_sha256={res.snapshot_prefix_sha256[:12]}")
            print(
                f"[Cost ROI] actual=${res.total_cost_usd:.6f} vs frontier_baseline=${res.baseline_frontier_cost_usd:.6f} "
                f"(saved {saved_pct:.1f}%)"
            )
            for nid, nr in res.node_results.items():
                print(
                    f"  - {nid}: {nr.status} model={nr.final_model_id} attempts={nr.attempts} "
                    f"escalations={nr.escalations} cost=${nr.cost_usd:.6f}"
                )
            hits = memory.prefetch("billing escalations", limit=3)
            print(f"[Hermes FTS5 Prefetch] hits={len(hits)}")
        finally:
            memory.close()


if __name__ == "__main__":
    asyncio.run(main())
