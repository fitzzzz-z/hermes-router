"""Tests for Gatekeeper thresholds and DAG static validation (cycles & write_scope overlaps)."""
from __future__ import annotations

import unittest
from decimal import Decimal
from pathlib import Path

from hermes_router.config import load_app_config
from hermes_router.gatekeeper import Gatekeeper, TaskRequest
from hermes_router.models import ModelRegistry
from hermes_router.planner import DAGValidationError, path_matches_scope, validate_and_build_dag

ROOT = Path(__file__).resolve().parent.parent


class TestGatekeeperAndPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        self.reg = ModelRegistry(self.cfg.models_cfg)

    def test_gatekeeper_direct_vs_dag(self) -> None:
        gk = Gatekeeper(self.cfg.routing_cfg.gatekeeper)
        small = gk.evaluate(TaskRequest(prompt="fix typo", target_files=("a.py",), estimated_subtasks=1))
        self.assertEqual(small.mode, "direct")

        large = gk.evaluate(
            TaskRequest(prompt="refactor modules", target_files=("a.py", "b.py", "c.py"), estimated_subtasks=1)
        )
        self.assertEqual(large.mode, "dag")

        forced_direct = gk.evaluate(
            TaskRequest(
                prompt="refactor modules",
                target_files=("a.py", "b.py", "c.py"),
                mode_override="direct",
            )
        )
        self.assertEqual(forced_direct.mode, "direct")

    def test_valid_parallel_dag_and_sequential_shared_scope(self) -> None:
        payload = {
            "nodes": [
                {
                    "node_id": "n1",
                    "title": "Edit auth",
                    "task_type": "code_edit",
                    "prompt": "Update auth handler",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "read_scope": ["src/auth/"],
                    "write_scope": ["src/auth/"],
                    "verify_cmds": ["pytest tests/test_auth.py"],
                },
                {
                    "node_id": "n2",
                    "title": "Edit billing",
                    "task_type": "code_edit",
                    "prompt": "Update billing handler",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "read_scope": ["src/billing/"],
                    "write_scope": ["src/billing/"],
                    "verify_cmds": ["pytest tests/test_billing.py"],
                },
                {
                    "node_id": "n3",
                    "title": "Integrate auth & billing",
                    "task_type": "refactor",
                    "prompt": "Wire modules together",
                    "deps": ["n1", "n2"],
                    "required_traits": ["coding", "refactor"],
                    "min_tier": "balanced",
                    "read_scope": ["src/"],
                    # Allowed to overlap n1/n2 because n3 runs strictly AFTER both!
                    "write_scope": ["src/auth/bridge.py", "src/billing/bridge.py"],
                    "verify_cmds": ["pytest"],
                },
            ]
        }
        dag = validate_and_build_dag(payload, self.reg, Decimal("0.50"))
        self.assertEqual(dag.waves, (("n1", "n2"), ("n3",)))
        self.assertTrue(path_matches_scope("src/auth/login.py", dag.nodes["n1"].write_scope))
        self.assertFalse(path_matches_scope("src/billing/invoice.py", dag.nodes["n1"].write_scope))

    def test_rejects_cycle(self) -> None:
        payload = {
            "nodes": [
                {
                    "node_id": "a",
                    "title": "A",
                    "task_type": "code_edit",
                    "prompt": "A",
                    "deps": ["b"],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["a.py"],
                },
                {
                    "node_id": "b",
                    "title": "B",
                    "task_type": "code_edit",
                    "prompt": "B",
                    "deps": ["a"],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["b.py"],
                },
            ]
        }
        with self.assertRaisesRegex(DAGValidationError, "Cycle detected"):
            validate_and_build_dag(payload, self.reg, Decimal("0.50"))

    def test_rejects_parallel_write_scope_overlap(self) -> None:
        payload = {
            "nodes": [
                {
                    "node_id": "a",
                    "title": "A",
                    "task_type": "code_edit",
                    "prompt": "A",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/core/"],
                },
                {
                    "node_id": "b",
                    "title": "B",
                    "task_type": "code_edit",
                    "prompt": "B",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/core/engine.py"],
                },
            ]
        }
        with self.assertRaisesRegex(DAGValidationError, "Parallel write_scope overlap"):
            validate_and_build_dag(payload, self.reg, Decimal("0.50"))

    def test_rejects_path_traversal_and_invalid_tier(self) -> None:
        payload = {
            "nodes": [
                {
                    "node_id": "a",
                    "title": "A",
                    "task_type": "code_edit",
                    "prompt": "A",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["../outside.py"],
                }
            ]
        }
        with self.assertRaisesRegex(DAGValidationError, "Unsafe scope path"):
            validate_and_build_dag(payload, self.reg, Decimal("0.50"))

        payload["nodes"][0]["write_scope"] = ["safe.py"]
        payload["nodes"][0]["min_tier"] = "nonexistent_tier"
        with self.assertRaisesRegex(DAGValidationError, "invalid min_tier"):
            validate_and_build_dag(payload, self.reg, Decimal("0.50"))

    def test_rejects_glob_overlap_and_missing_fields(self) -> None:
        overlap_glob = {
            "nodes": [
                {
                    "node_id": "a",
                    "title": "A",
                    "task_type": "code_edit",
                    "prompt": "A",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/**/*.py"],
                },
                {
                    "node_id": "b",
                    "title": "B",
                    "task_type": "code_edit",
                    "prompt": "B",
                    "deps": [],
                    "required_traits": ["coding"],
                    "min_tier": "cheap",
                    "write_scope": ["src/api/routes.py"],
                },
            ]
        }
        with self.assertRaisesRegex(DAGValidationError, "Parallel write_scope overlap"):
            validate_and_build_dag(overlap_glob, self.reg, Decimal("0.50"))

        missing_traits = {
            "nodes": [
                {
                    "node_id": "x",
                    "title": "X",
                    "task_type": "code_edit",
                    "prompt": "X",
                    "deps": [],
                    "required_traits": [],
                    "min_tier": "cheap",
                }
            ]
        }
        with self.assertRaisesRegex(DAGValidationError, "at least one required_trait"):
            validate_and_build_dag(missing_traits, self.reg, Decimal("0.50"))


if __name__ == "__main__":
    unittest.main()
