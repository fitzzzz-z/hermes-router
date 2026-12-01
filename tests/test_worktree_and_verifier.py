"""Tests for WorktreeManager + HybridVerifier Gates A (scope/secret), B (commands), C (independent review)."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hermes_router.config import load_app_config
from hermes_router.gateway import OpenAICompatGateway
from hermes_router.memory import SQLiteMemoryProvider
from hermes_router.models import ModelRegistry
from hermes_router.planner import DAGNode
from hermes_router.router import CostRouter
from hermes_router.verifier import HybridVerifier
from hermes_router.worktree import WorktreeManager

ROOT = Path(__file__).resolve().parent.parent


def _init_temp_git_repo(repo_dir: Path) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@local",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@local",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "src/a.py").write_text("def add(x, y):\n    return x + y\n", encoding="utf-8")
    (repo_dir / "src/b.py").write_text("SECRET_HOLDER = 'clean'\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True, env=env)


class TestWorktreeAndVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.td = Path(self.tmp.name)
        self.repo = self.td / "repo"
        self.repo.mkdir()
        _init_temp_git_repo(self.repo)
        self.cfg = load_app_config(ROOT / "config/models.example.toml", ROOT / "config/routing.example.toml")
        self.reg = ModelRegistry(self.cfg.models_cfg)
        self.mem = SQLiteMemoryProvider(self.td / "r.sqlite", self.cfg.routing_cfg.memory)
        self.router = CostRouter(self.reg, self.cfg, self.mem)
        self.wt_mgr = WorktreeManager(self.repo, keep_failed_worktrees=False)

    def tearDown(self) -> None:
        self.mem.close()
        self.tmp.cleanup()

    def _sample_node(self, verify_cmds: tuple[str, ...] = ()) -> DAGNode:
        return DAGNode(
            node_id="n1",
            title="Update a.py",
            task_type="code_edit",
            prompt="Edit a.py",
            deps=(),
            required_traits=("coding",),
            min_tier="cheap",
            read_scope=("src/a.py",),
            write_scope=("src/a.py",),
            verify_cmds=verify_cmds,
            acceptance_criteria=("add returns sum",),
            max_cost_usd=Decimal("0.50"),
        )

    def test_gate_a_blocks_out_of_scope_and_secret_leaks(self) -> None:
        verifier = HybridVerifier(self.cfg, self.reg, self.router, gateway=None)
        base = self.wt_mgr.head_commit()

        # 1) Out of scope modification
        wt1 = self.wt_mgr.create_node_worktree("r1", "n1", base, attempt_no=1)
        try:
            self.wt_mgr.apply_edits(wt1.path, [{"path": "src/b.py", "content": "X = 1\n"}])
            res1 = asyncio.run(verifier.verify_node(self._sample_node(), wt1, self.wt_mgr, "fast_cheap_coder"))
            self.assertFalse(res1.passed)
            self.assertEqual(res1.outcome, "SCOPE_VIOLATION")
            self.assertEqual(res1.gate, "A_SCOPE")
        finally:
            self.wt_mgr.cleanup_worktree(wt1.path, wt1.branch, remove_branch=True)

        # 2) Simulated secret leak inside allowed write_scope
        wt2 = self.wt_mgr.create_node_worktree("r1", "n1", base, attempt_no=2)
        try:
            self.wt_mgr.apply_edits(
                wt2.path,
                [{"path": "src/a.py", "content": 'KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"\n'}],
            )
            res2 = asyncio.run(verifier.verify_node(self._sample_node(), wt2, self.wt_mgr, "fast_cheap_coder"))
            self.assertFalse(res2.passed)
            self.assertEqual(res2.outcome, "SCOPE_VIOLATION")
            self.assertEqual(res2.gate, "A_SECRET")
            self.assertNotIn("sk-proj-", res2.summary)
        finally:
            self.wt_mgr.cleanup_worktree(wt2.path, wt2.branch, remove_branch=True)

    def test_gate_b_blocks_failing_command(self) -> None:
        verifier = HybridVerifier(self.cfg, self.reg, self.router, gateway=None)
        base = self.wt_mgr.head_commit()
        wt = self.wt_mgr.create_node_worktree("r2", "n1", base, attempt_no=1)
        try:
            self.wt_mgr.apply_edits(wt.path, [{"path": "src/a.py", "content": "def add(x, y):\n    return x - y\n"}])
            cmd = f'{sys.executable} -c "import src.a as a; assert a.add(2, 3) == 5"'
            res = asyncio.run(
                verifier.verify_node(self._sample_node(verify_cmds=(cmd,)), wt, self.wt_mgr, "fast_cheap_coder")
            )
            self.assertFalse(res.passed)
            self.assertEqual(res.outcome, "VERIFY_FAIL")
            self.assertEqual(res.gate, "B_CMD")
        finally:
            self.wt_mgr.cleanup_worktree(wt.path, wt.branch, remove_branch=True)

    def test_gate_c_enforces_distinct_reviewer_model(self) -> None:
        seen_models: list[str] = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                seen_models.append(body["model"])
                resp = json.dumps(
                    {
                        "model": body["model"],
                        "choices": [{"message": {"content": '{"verdict": "PASS", "issues": []}'}}],
                        "usage": {"prompt_tokens": 400, "completion_tokens": 50},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            m_toml = (ROOT / "config/models.example.toml").read_text(encoding="utf-8")
            m_toml = m_toml.replace("https://openrouter.ai/api/v1", f"http://127.0.0.1:{port}/v1")
            m_toml = m_toml.replace("https://api.example.com/v1", f"http://127.0.0.1:{port}/v1")
            m_path = self.td / "m.toml"
            m_path.write_text(m_toml, encoding="utf-8")
            cfg2 = load_app_config(m_path, ROOT / "config/routing.example.toml")
            reg2 = ModelRegistry(cfg2.models_cfg)
            router2 = CostRouter(reg2, cfg2, self.mem)
            gw = OpenAICompatGateway(reg2, backoff_base_seconds=0.0)
            verifier = HybridVerifier(cfg2, reg2, router2, gateway=gw)

            base = self.wt_mgr.head_commit()
            wt = self.wt_mgr.create_node_worktree("r3", "n1", base, attempt_no=1)
            try:
                self.wt_mgr.apply_edits(
                    wt.path, [{"path": "src/a.py", "content": "def add(x, y):\n    return x + y\n"}]
                )
                # Author is balanced_coder -> reviewer MUST be distinct (frontier_reasoner)!
                res = asyncio.run(verifier.verify_node(self._sample_node(), wt, self.wt_mgr, "balanced_coder"))
                self.assertTrue(res.passed)
                self.assertEqual(res.reviewer_model_id, "frontier_reasoner")
                self.assertNotEqual(res.reviewer_model_id, "balanced_coder")
                self.assertFalse(res.degraded_same_model)
            finally:
                self.wt_mgr.cleanup_worktree(wt.path, wt.branch, remove_branch=True)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
