"""Tests for OpenAICompatGateway: normal JSON + cached_tokens, 429 retry, 500 fallback, timeout, dirty JSON."""
from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hermes_router.config import load_models_config
from hermes_router.gateway import GatewayError, OpenAICompatGateway
from hermes_router.models import ModelRegistry


class _MockOpenAIServer:
    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.requests: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                parent.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
                code, resp_body = parent.handler_fn(body, len(parent.requests))
                encoded = (resp_body if isinstance(resp_body, str) else json.dumps(resp_body)).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _make_registry(base_url: str, timeout_s: int = 5) -> ModelRegistry:
    toml_txt = f"""
[schema]
version = "1.0"
tier_order = ["cheap", "balanced"]

[providers.local_mock]
base_url = "{base_url}"
api_key_env = "MOCK_API_KEY"

[models.primary_m]
provider = "local_mock"
model_name = "mock-primary"
tier = "cheap"
traits = ["coding"]
prior_pass_rate = "0.8"
max_context_tokens = 32000
max_output_tokens = 2048
timeout_seconds = {timeout_s}
fallback_models = ["backup_m"]
[models.primary_m.pricing]
input_per_1m = "0.20"
cached_input_per_1m = "0.05"
output_per_1m = "0.60"

[models.backup_m]
provider = "local_mock"
model_name = "mock-backup"
tier = "balanced"
traits = ["coding"]
prior_pass_rate = "0.9"
max_context_tokens = 32000
max_output_tokens = 2048
timeout_seconds = {timeout_s}
[models.backup_m.pricing]
input_per_1m = "1.00"
cached_input_per_1m = "0.20"
output_per_1m = "3.00"
"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "models.toml"
        p.write_text(toml_txt, encoding="utf-8")
        return ModelRegistry(load_models_config(p))


class TestGateway(unittest.TestCase):
    def test_429_retry_then_success_and_cached_tokens(self) -> None:
        def handler(body: dict, call_no: int):
            if call_no == 1:
                return 429, {"error": "rate_limited"}
            return 200, {
                "model": body["model"],
                "choices": [{"message": {"content": '```json\n{"ok": true}\n```'}}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 200,
                    "prompt_tokens_details": {"cached_tokens": 600},
                },
            }

        srv = _MockOpenAIServer(handler)
        try:
            reg = _make_registry(srv.base_url)
            gw = OpenAICompatGateway(
                reg, env_overrides={"MOCK_API_KEY": "test-secret"}, transient_retries=2, backoff_base_seconds=0.0
            )
            parsed, resp = asyncio.run(
                gw.complete_json("primary_m", [{"role": "user", "content": "hi"}])
            )
            self.assertEqual(parsed, {"ok": True})
            self.assertEqual(resp.model_id, "primary_m")
            self.assertFalse(resp.used_fallback)
            self.assertEqual(resp.usage.cached_tokens, 600)
            self.assertEqual(len(srv.requests), 2)
            self.assertEqual(srv.requests[0]["headers"].get("Authorization"), "Bearer test-secret")
        finally:
            srv.close()

    def test_http_500_triggers_automatic_fallback(self) -> None:
        def handler(body: dict, call_no: int):
            if body["model"] == "mock-primary":
                return 500, {"error": "upstream_down"}
            return 200, {
                "model": body["model"],
                "choices": [{"message": {"content": '{"recovered": true}'}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            }

        srv = _MockOpenAIServer(handler)
        try:
            reg = _make_registry(srv.base_url)
            gw = OpenAICompatGateway(reg, transient_retries=1, backoff_base_seconds=0.0)
            parsed, resp = asyncio.run(
                gw.complete_json("primary_m", [{"role": "user", "content": "hi"}])
            )
            self.assertEqual(parsed, {"recovered": True})
            self.assertEqual(resp.model_id, "backup_m")
            self.assertTrue(resp.used_fallback)
        finally:
            srv.close()

    def test_timeout_and_dirty_json_handling(self) -> None:
        def slow_handler(body: dict, call_no: int):
            if body["model"] == "mock-primary":
                time.sleep(1.2)
            return 200, {
                "model": body["model"],
                "choices": [{"message": {"content": "NOT VALID JSON AT ALL"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

        srv = _MockOpenAIServer(slow_handler)
        try:
            reg = _make_registry(srv.base_url, timeout_s=1)
            gw = OpenAICompatGateway(reg, transient_retries=0, backoff_base_seconds=0.0)
            # Primary times out -> falls back to backup_m -> backup returns dirty JSON -> raises GatewayError
            with self.assertRaisesRegex(GatewayError, "invalid JSON"):
                asyncio.run(gw.complete_json("primary_m", [{"role": "user", "content": "hi"}]))
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
