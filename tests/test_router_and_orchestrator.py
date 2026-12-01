"""Tests for CostRouter, Escalation, Decimal budget circuit breakers, and closed-loop learning."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from hermes_router.config import load_app_config
from hermes_router.memory import DispatchAttempt, SQLiteMemoryProvider
from hermes_router.models import ModelRegistry, TokenUsage
from hermes_router.planner import validate_and_build_dag
from hermes_router.router import CostRouter, DAGOrchestrator, ExecutionContext, ExecutionOutcome

ROOT = Path(__file__).resolve().parent.parent


class TestRouterAndOrchestrator(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.td = Path(self.tmp.name)
        self.app_cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        self.reg = ModelRegistry(self.app_cfg.models_cfg)
        self.memory = SQLiteMemoryProvider(
            self.td / "router.sqlite",
            self.app_cfg.routing_cfg.memory,
            base_dir=ROOT,
        )
        self.router = CostRouter(self.reg, self.app_cfg, self.memory)

    def tearDown(self) -> None:
        self.memory.close()
        self.tmp.cleanup()

    def test_parallel_dag_with_retry_and_escalation(self) -> None:
        dag = validate_and_build_dag(
            {
                "nodes": [
                    {
                        "node_id": "n1",
                        "title": "Simple edit",
                        "task_type": "code_edit",
                        "prompt": "Edit module A",
                        "deps": [],
                        "required_traits": ["coding"],
                        "min_tier": "cheap",
                        "write_scope": ["a.py"],
                    },
                    {
                        "node_id": "n2",
                        "title": "Tricky edit needing escalation",
                        "task_type": "code_edit",
                        "prompt": "Edit module B",
                        "deps": [],
                        "required_traits": ["coding"],
                        "min_tier": "cheap",
                        "write_scope": ["b.py"],
                    },
                    {
                        "node_id": "n3",
                        "title": "Integration",
                        "task_type": "refactor",
                        "prompt": "Wire A and B",
                        "deps": ["n1", "n2"],
                        "required_traits": ["coding", "refactor"],
                        "min_tier": "balanced",
                        "write_scope": ["main.py"],
                    },
                ]
            },
            self.reg,
            self.app_cfg.routing_cfg.budget.default_node_budget_usd,
        )

        seen_calls: list[tuple[str, str, int, str]] = []

        async def mock_executor(ctx: ExecutionContext) -> ExecutionOutcome:
            seen_calls.append((ctx.node.node_id, ctx.model.model_id, ctx.attempt_no, ctx.previous_feedback))
            await asyncio.sleep(0.01)
            # n2 fails on cheap tier (attempt 1 + 1 same-tier retry), then succeeds after escalating to balanced
            if ctx.node.node_id == "n2" and ctx.model.tier == "cheap":
                return ExecutionOutcome(
                    outcome="VERIFY_FAIL",
                    usage=TokenUsage(input_tokens=3000, cached_tokens=1000, output_tokens=500),
                    latency_ms=120,
                    error_summary="AssertionError in test_b.py::test_edge",
                )
            return ExecutionOutcome(
                outcome="PASS",
                usage=TokenUsage(input_tokens=4000, cached_tokens=1500, output_tokens=800),
                latency_ms=200,
                output_summary="ok",
            )

        orch = DAGOrchestrator(self.app_cfg, self.reg, self.router, self.memory, mock_executor)
        res = asyncio.run(orch.execute_dag("run-esc-1", "/tmp/repo", dag))

        self.assertEqual(res.status, "SUCCESS")
        self.assertEqual(res.node_results["n1"].final_model_id, "fast_cheap_coder")
        self.assertEqual(res.node_results["n1"].attempts, 1)
        # n2: attempt 1 cheap FAIL -> attempt 2 cheap retry FAIL (with feedback!) -> attempt 3 balanced PASS
        self.assertEqual(res.node_results["n2"].attempts, 3)
        self.assertEqual(res.node_results["n2"].escalations, 1)
        self.assertEqual(res.node_results["n2"].final_model_id, "balanced_coder")
        self.assertEqual(res.node_results["n3"].status, "PASS")
        # Verify feedback was carried on retry/escalation
        n2_calls = [c for c in seen_calls if c[0] == "n2"]
        self.assertIn("AssertionError", n2_calls[1][3])
        self.assertIn("AssertionError", n2_calls[2][3])
        # Routing cost should be strictly cheaper than running all 3 nodes on frontier baseline
        self.assertLess(res.total_cost_usd, res.baseline_frontier_cost_usd)

    def test_budget_circuit_breaker_aborts_cleanly(self) -> None:
        dag = validate_and_build_dag(
            {
                "nodes": [
                    {
                        "node_id": "n1",
                        "title": "Expensive node",
                        "task_type": "refactor",
                        "prompt": "Large refactor",
                        "deps": [],
                        "required_traits": ["planning", "reasoning"],
                        "min_tier": "frontier",
                        "write_scope": ["a.py"],
                        "max_cost_usd": "0.001",  # Smaller than frontier estimate
                        "est_input_tokens": 50000,
                        "est_output_tokens": 5000,
                    },
                    {
                        "node_id": "n2",
                        "title": "Downstream node",
                        "task_type": "code_edit",
                        "prompt": "Follow up",
                        "deps": ["n1"],
                        "required_traits": ["coding"],
                        "min_tier": "cheap",
                        "write_scope": ["b.py"],
                    },
                ]
            },
            self.reg,
            Decimal("0.50"),
        )

        called = False

        async def should_not_run(ctx: ExecutionContext) -> ExecutionOutcome:
            nonlocal called
            called = True
            return ExecutionOutcome("PASS", TokenUsage(100, 100), 10)

        orch = DAGOrchestrator(self.app_cfg, self.reg, self.router, self.memory, should_not_run)
        res = asyncio.run(orch.execute_dag("run-budget-1", "/tmp/repo", dag))

        self.assertFalse(called)
        self.assertEqual(res.status, "BUDGET_ABORT")
        self.assertEqual(res.node_results["n1"].status, "BUDGET_ABORT")
        self.assertEqual(res.node_results["n2"].status, "SKIPPED_DEP_FAILED")

    def test_closed_loop_empirical_pass_rate_shifts_routing(self) -> None:
        # Initially, fast_cheap_coder has lower effective cost than balanced_coder
        initial = self.router.select_model(
            required_traits=("coding",),
            min_tier="cheap",
            task_type="tricky_patch",
            est_input_tokens=4000,
            est_output_tokens=1000,
        )
        self.assertEqual(initial.model.model_id, "fast_cheap_coder")

        # Record 6 empirical failures for fast_cheap_coder on tricky_patch (exceeds min_samples=5)
        # while balanced_coder passes 6/6, and set tight price ratio in a custom registry or test degradation:
        # Even with default example prices, test that empirical pass rate drops to 0.00 -> floored at 0.25,
        # raising effective cost by 4x; and when two cheap/mid models are close in price, routing flips!
        custom_models = self.td / "models_close.toml"
        custom_models.write_text(
            """
[schema]
version = "1.0"
tier_order = ["cheap", "balanced", "frontier"]

[providers.p1]
base_url = "https://api.example.com/v1"
api_key_env = "K"

[models.cheap_flaky]
provider = "p1"
model_name = "flaky"
tier = "cheap"
traits = ["coding"]
prior_pass_rate = "0.80"
max_context_tokens = 64000
max_output_tokens = 4096
[models.cheap_flaky.pricing]
input_per_1m = "0.50"
cached_input_per_1m = "0.10"
output_per_1m = "1.00"

[models.balanced_solid]
provider = "p1"
model_name = "solid"
tier = "balanced"
traits = ["coding", "planning", "reasoning", "code_review"]
prior_pass_rate = "0.85"
max_context_tokens = 64000
max_output_tokens = 4096
[models.balanced_solid.pricing]
input_per_1m = "0.90"
cached_input_per_1m = "0.20"
output_per_1m = "1.80"

[models.frontier_base]
provider = "p1"
model_name = "front"
tier = "frontier"
traits = ["coding", "planning", "reasoning", "code_review"]
prior_pass_rate = "0.95"
max_context_tokens = 128000
max_output_tokens = 8192
[models.frontier_base.pricing]
input_per_1m = "5.00"
cached_input_per_1m = "1.00"
output_per_1m = "15.00"
""",
            encoding="utf-8",
        )
        cfg2 = load_app_config(custom_models, ROOT / "config/routing.example.toml")
        reg2 = ModelRegistry(cfg2.models_cfg)
        router2 = CostRouter(reg2, cfg2, self.memory)

        before = router2.select_model(("coding",), "cheap", "tricky_patch", 4000, 1000)
        self.assertEqual(before.model.model_id, "cheap_flaky")

        self.memory.start_run("hist-1", "/tmp/repo", "dag", Decimal("5.00"), [])
        for i in range(1, 7):
            self.memory.record_attempt(
                DispatchAttempt(
                    run_id="hist-1",
                    node_id=f"n{i}",
                    task_type="tricky_patch",
                    attempt_no=1,
                    model_id="cheap_flaky",
                    tier="cheap",
                    input_tokens=4000,
                    cached_tokens=0,
                    output_tokens=1000,
                    cost_usd=Decimal("0.0030"),
                    latency_ms=300,
                    outcome="VERIFY_FAIL",
                )
            )
            self.memory.record_attempt(
                DispatchAttempt(
                    run_id="hist-1",
                    node_id=f"b{i}",
                    task_type="tricky_patch",
                    attempt_no=1,
                    model_id="balanced_solid",
                    tier="balanced",
                    input_tokens=4000,
                    cached_tokens=0,
                    output_tokens=1000,
                    cost_usd=Decimal("0.0054"),
                    latency_ms=400,
                    outcome="PASS",
                )
            )

        after = router2.select_model(("coding",), "cheap", "tricky_patch", 4000, 1000)
        self.assertEqual(after.model.model_id, "balanced_solid")
        self.assertTrue(after.used_empirical)

    def test_parallel_run_level_budget_reservation_prevents_overspend(self) -> None:
        # Two parallel frontier nodes each estimate ~$0.175; run budget $0.25 allows ONLY ONE to start!
        dag = validate_and_build_dag(
            {
                "nodes": [
                    {
                        "node_id": "p1",
                        "title": "Parallel 1",
                        "task_type": "refactor",
                        "prompt": "P1",
                        "deps": [],
                        "required_traits": ["planning", "reasoning"],
                        "min_tier": "frontier",
                        "write_scope": ["p1.py"],
                        "est_input_tokens": 15000,
                        "est_output_tokens": 5000,
                    },
                    {
                        "node_id": "p2",
                        "title": "Parallel 2",
                        "task_type": "refactor",
                        "prompt": "P2",
                        "deps": [],
                        "required_traits": ["planning", "reasoning"],
                        "min_tier": "frontier",
                        "write_scope": ["p2.py"],
                        "est_input_tokens": 15000,
                        "est_output_tokens": 5000,
                    },
                ]
            },
            self.reg,
            Decimal("1.00"),
        )

        async def slow_pass(ctx: ExecutionContext) -> ExecutionOutcome:
            await asyncio.sleep(0.03)
            return ExecutionOutcome("PASS", TokenUsage(15000, 5000), 30)

        orch = DAGOrchestrator(self.app_cfg, self.reg, self.router, self.memory, slow_pass)
        res = asyncio.run(orch.execute_dag("run-par-budget", "/tmp/repo", dag, run_budget_usd=Decimal("0.25")))
        statuses = sorted(r.status for r in res.node_results.values())
        self.assertEqual(statuses, ["BUDGET_ABORT", "PASS"])
        self.assertLessEqual(res.total_cost_usd, Decimal("0.25"))


if __name__ == "__main__":
    unittest.main()
