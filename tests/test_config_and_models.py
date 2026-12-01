"""Tests for declarative TOML config loading, ModelRegistry, and Decimal billing."""
from __future__ import annotations

import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from hermes_router.config import ConfigError, load_app_config, load_env_file_strict, load_models_config
from hermes_router.models import ModelRegistry, TokenUsage, compute_cost_usd

ROOT = Path(__file__).resolve().parent.parent


class TestConfigAndModels(unittest.TestCase):
    def test_load_example_configs_and_registry(self) -> None:
        cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        reg = ModelRegistry(cfg.models_cfg)
        self.assertEqual(reg.tier_order, ("cheap", "balanced", "frontier"))
        self.assertEqual(reg.next_tier("cheap"), "balanced")
        self.assertEqual(reg.next_tier("balanced", max_tier="frontier"), "frontier")
        self.assertIsNone(reg.next_tier("frontier", max_tier="frontier"))
        # local_worker is disabled in example config
        enabled_ids = {m.model_id for m in reg.enabled_models()}
        self.assertNotIn("local_worker", enabled_ids)
        self.assertIn("fast_cheap_coder", enabled_ids)

    def test_decimal_billing_with_cached_tokens(self) -> None:
        cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        reg = ModelRegistry(cfg.models_cfg)
        spec = reg.get("balanced_coder")
        # input=1.50/1M, cached=0.30/1M, output=6.00/1M
        # 100k total input (60k cached, 40k uncached), 10k output:
        # 40k * 1.50/1M = 0.06, 60k * 0.30/1M = 0.018, 10k * 6.00/1M = 0.06 -> 0.138
        usage = TokenUsage(input_tokens=100_000, cached_tokens=60_000, output_tokens=10_000)
        cost = compute_cost_usd(spec, usage)
        self.assertEqual(cost, Decimal("0.13800000"))

    def test_rejects_invalid_fallback_and_tier(self) -> None:
        bad_toml = """
[schema]
version = "1.0"
tier_order = ["cheap"]

[providers.p1]
base_url = "https://api.example.com/v1"
api_key_env = "KEY"

[models.m1]
provider = "p1"
model_name = "x"
tier = "cheap"
traits = ["coding"]
prior_pass_rate = "0.8"
max_context_tokens = 1000
max_output_tokens = 500
fallback_models = ["does_not_exist"]

[models.m1.pricing]
input_per_1m = "1.0"
cached_input_per_1m = "0.5"
output_per_1m = "2.0"
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.toml"
            p.write_text(bad_toml, encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_models_config(p)

    def test_env_file_permission_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / ".env"
            p.write_text("OPENROUTER_API_KEY=sk-test-value\n", encoding="utf-8")
            os.chmod(p, 0o644)
            with self.assertRaises(ConfigError):
                load_env_file_strict(p)
            os.chmod(p, 0o600)
            loaded = load_env_file_strict(p)
            self.assertEqual(loaded["OPENROUTER_API_KEY"], "sk-test-value")


if __name__ == "__main__":
    unittest.main()
