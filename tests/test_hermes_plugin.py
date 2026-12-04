"""Tests for the native Hermes Agent plugin layer (plugin.yaml, register(ctx), PluginLlmGateway)."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from hermes_router.hermes_plugin import (
    AUXILIARY_SLOTS,
    HermesRouterPluginRuntime,
    build_app_config_from_plugin,
    register,
)


@dataclass
class _FakeUsage:
    input_tokens: int = 1000
    output_tokens: int = 400
    total_tokens: int = 1400
    cache_read_tokens: int = 200
    cache_write_tokens: int = 0
    cost_usd: float | None = None


@dataclass
class _FakeCompleteResult:
    text: str
    provider: str = "openrouter"
    model: str = "fake/model"
    agent_id: str = "hermes-router"
    usage: _FakeUsage = field(default_factory=_FakeUsage)


class _FakePluginLlm:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> _FakeCompleteResult:
        task = kwargs.get("task", "")
        self.calls.append({"task": task, "messages": messages, "kwargs": kwargs})
        if task == "router_reviewer":
            payload = {
                "verdict": "PASS",
                "summary": "Independent review passed cleanly.",
                "issues": [],
            }
            return _FakeCompleteResult(
                text=json.dumps(payload),
                model="anthropic/claude-sonnet-4",
                usage=_FakeUsage(input_tokens=600, output_tokens=150, total_tokens=750, cache_read_tokens=100),
            )
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        if "alpha.py" in joined:
            payload = {
                "summary": "Implement alpha helper",
                "edits": [{"path": "alpha.py", "content": "def add(a: int, b: int) -> int:\n    return a + b\n"}],
            }
        else:
            payload = {
                "summary": "Implement beta helper",
                "edits": [{"path": "beta.py", "content": "def mul(a: int, b: int) -> int:\n    return a * b\n"}],
            }
        return _FakeCompleteResult(
            text=json.dumps(payload),
            model=f"mock/{task}",
            usage=_FakeUsage(input_tokens=1200, output_tokens=300, total_tokens=1500, cache_read_tokens=400),
        )


class _FakePluginContext:
    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self._settings = dict(settings or {})
        self.llm = _FakePluginLlm()
        self.aux_tasks: dict[str, dict[str, Any]] = {}
        self.tools: dict[str, dict[str, Any]] = {}
        self.commands: dict[str, dict[str, Any]] = {}
        self.cli_commands: dict[str, dict[str, Any]] = {}
        self.prompt_sections: dict[str, dict[str, Any]] = {}

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._settings.get(key, default)

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.aux_tasks[key] = kwargs

    def register_tool(self, **kwargs: Any) -> None:
        self.tools[kwargs["name"]] = kwargs

    def register_command(self, **kwargs: Any) -> None:
        self.commands[kwargs["name"]] = kwargs

    def register_cli_command(self, **kwargs: Any) -> None:
        self.cli_commands[kwargs["name"]] = kwargs

    def register_system_prompt_section(self, **kwargs: Any) -> None:
        self.prompt_sections[kwargs["id"]] = kwargs


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Demo Repo\n", encoding="utf-8")
    env_git = [
        ["git", "init", "-b", "main"],
        ["git", "config", "user.name", "Test Bot"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "add", "README.md"],
        ["git", "commit", "-m", "init"],
    ]
    for cmd in env_git:
        subprocess.run(cmd, cwd=str(repo_dir), check=True, capture_output=True, text=True)


class TestHermesNativePlugin(unittest.TestCase):
    def test_plugin_yaml_and_root_register_surface(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        manifest_text = (repo_root / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn("manifest_version: 2", manifest_text)
        self.assertIn("name: hermes-router", manifest_text)
        self.assertIn("config_schema:", manifest_text)
        self.assertIn("router_dispatch", manifest_text)

        ctx = _FakePluginContext()
        register(ctx)

        self.assertEqual(set(ctx.aux_tasks.keys()), {s.slot_key for s in AUXILIARY_SLOTS})
        self.assertEqual(set(ctx.tools.keys()), {"router_plan_check", "router_dispatch", "router_report"})
        self.assertIn("router", ctx.commands)
        self.assertIn("router", ctx.cli_commands)
        self.assertIn("hermes-router-policy", ctx.prompt_sections)

    def test_models_dev_cache_pricing_and_plugin_settings_binding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "hermes-home"
            home.mkdir(parents=True)
            (home / "models_dev_cache.json").write_text(
                json.dumps(
                    {
                        "openrouter": {
                            "models": {
                                "deepseek/deepseek-v3": {
                                    "cost": {"input": 0.28, "output": 0.88, "cache_read": 0.07},
                                    "limit": {"context": 131072, "output": 8192},
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            ctx = _FakePluginContext(
                {
                    "run_budget_usd": 2.75,
                    "max_parallel_nodes": 4,
                    "pass_rate_floor": 0.65,
                }
            )
            cfg, external, slots = build_app_config_from_plugin(
                ctx,
                hermes_home=home,
                slot_resolver=lambda k: (
                    {"provider": "openrouter", "model": "deepseek/deepseek-v3", "timeout": 60}
                    if k == "router_cheap_worker"
                    else {"provider": "auto", "model": "", "timeout": 90}
                ),
            )
            self.assertFalse(external)
            self.assertEqual(cfg.routing_cfg.budget.default_run_budget_usd, Decimal("2.75"))
            self.assertEqual(cfg.routing_cfg.routing.max_parallel_nodes, 4)
            self.assertEqual(cfg.routing_cfg.routing.pass_rate_floor, Decimal("0.65"))
            cheap_spec = cfg.models_cfg.models["slot-cheap"]
            self.assertEqual(cheap_spec.pricing.input_per_1m, Decimal("0.28"))
            self.assertEqual(cheap_spec.pricing.cached_input_per_1m, Decimal("0.07"))
            self.assertEqual(cheap_spec.pricing.output_per_1m, Decimal("0.88"))
            self.assertEqual(slots["router_cheap_worker"]["pricing_source"], "models_dev_cache")

    def test_end_to_end_plugin_plan_dispatch_report_and_slash_command(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "hermes-home"
            (home / "memories").mkdir(parents=True)
            repo_dir = Path(td) / "target-repo"
            _init_temp_git_repo(repo_dir)

            ctx = _FakePluginContext({"run_budget_usd": 3.0, "default_node_budget_usd": 0.5})
            runtime = HermesRouterPluginRuntime(
                ctx,
                hermes_home_fn=lambda: home,
                slot_resolver=lambda k: {"provider": "openrouter", "model": f"mock/{k}", "timeout": 45},
            )

            dag = {
                "nodes": [
                    {
                        "node_id": "n_alpha",
                        "title": "Add alpha helper",
                        "task_type": "code_edit",
                        "prompt": "Create alpha.py with add(a, b) returning a + b.",
                        "read_scope": ["README.md"],
                        "write_scope": ["alpha.py"],
                        "deps": [],
                        "min_tier": "cheap",
                        "required_traits": ["code", "json"],
                        "verify_cmds": ["python3 -c 'import alpha; assert alpha.add(2, 3) == 5'"],
                        "acceptance_criteria": ["alpha.add(2, 3) returns 5"],
                    },
                    {
                        "node_id": "n_beta",
                        "title": "Add beta helper",
                        "task_type": "code_edit",
                        "prompt": "Create beta.py with mul(a, b) returning a * b.",
                        "read_scope": ["README.md"],
                        "write_scope": ["beta.py"],
                        "deps": [],
                        "min_tier": "cheap",
                        "required_traits": ["code", "json"],
                        "verify_cmds": ["python3 -c 'import beta; assert beta.mul(3, 4) == 12'"],
                        "acceptance_criteria": ["beta.mul(3, 4) returns 12"],
                    },
                ]
            }

            check_out = json.loads(runtime.handle_plan_check({"dag": dag}))
            self.assertTrue(check_out["ok"])
            self.assertEqual(check_out["node_count"], 2)
            self.assertEqual(len(check_out["waves"]), 1)

            dispatch_out = json.loads(
                runtime.handle_dispatch(
                    {
                        "repo_path": str(repo_dir),
                        "dag": dag,
                        "run_id": "plugin-e2e-001",
                    }
                )
            )
            self.assertTrue(dispatch_out["ok"], dispatch_out)
            self.assertEqual(dispatch_out["status"], "SUCCESS")
            self.assertTrue(dispatch_out["ledger_reconciled"])
            self.assertEqual(dispatch_out["merge"]["integration_branch"], "router/plugin-e2e-001")
            self.assertEqual(set(dispatch_out["merge"]["merged_nodes"]), {"n_alpha", "n_beta"})

            called_tasks = [c["task"] for c in ctx.llm.calls]
            self.assertIn("router_cheap_worker", called_tasks)
            self.assertIn("router_reviewer", called_tasks)

            report_out = json.loads(runtime.handle_report({"run_id": "plugin-e2e-001"}))
            self.assertTrue(report_out["ok"])
            self.assertTrue(report_out["report"]["ledger_reconciled"])
            self.assertGreaterEqual(len(report_out["model_stats"]), 2)

            status_md = runtime.handle_slash_command("status")
            self.assertIn("Hermes Router Status", status_md)
            self.assertIn("router_cheap_worker", status_md)

            report_md = runtime.handle_slash_command("report plugin-e2e-001")
            self.assertIn("plugin-e2e-001", report_md)

            prompt_sec = runtime.build_system_prompt_section({})
            self.assertIn("Hermes Router Policy", prompt_sec)
            self.assertIn("Tier L0 Anchor", prompt_sec)
            self.assertIn("3x", prompt_sec)
            self.assertIn("5x", prompt_sec)
            self.assertLessEqual(len(prompt_sec), 900)


if __name__ == "__main__":
    unittest.main()
