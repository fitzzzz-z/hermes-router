"""Full M2 End-to-End Acceptance Test:
Real temp Git repo + real local HTTP OpenAI-compatible server + CLI run + parallel worktrees
+ deliberate cheap-tier failure -> Escalation -> distinct reviewer -> topological merge -> clean main.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hermes_router import cli

ROOT = Path(__file__).resolve().parent.parent


def _init_arena_repo(repo_dir: Path) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "arena",
        "GIT_AUTHOR_EMAIL": "arena@local",
        "GIT_COMMITTER_NAME": "arena",
        "GIT_COMMITTER_EMAIL": "arena@local",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "app/__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app/auth.py").write_text("def normalize_user(name: str) -> str:\n    return name\n", encoding="utf-8")
    (repo_dir / "app/billing.py").write_text(
        "from decimal import Decimal\ndef calc_total(price: str, qty: int) -> Decimal:\n    return Decimal('0')\n",
        encoding="utf-8",
    )
    (repo_dir / "tests/test_auth.py").write_text(
        "import unittest\nfrom app.auth import normalize_user\n"
        "class T(unittest.TestCase):\n"
        "    def test_norm(self):\n"
        "        self.assertEqual(normalize_user('  Alice  '), 'alice')\n",
        encoding="utf-8",
    )
    (repo_dir / "tests/test_billing.py").write_text(
        "import unittest\nfrom decimal import Decimal\nfrom app.billing import calc_total\n"
        "class T(unittest.TestCase):\n"
        "    def test_total(self):\n"
        "        self.assertEqual(calc_total('19.95', 3), Decimal('59.85'))\n",
        encoding="utf-8",
    )
    (repo_dir / "tests/test_integration.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n    def test_placeholder(self):\n        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init arena"], cwd=str(repo_dir), check=True, capture_output=True, env=env)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()


class TestM2EndToEndGitArena(unittest.TestCase):
    def test_full_parallel_dag_escalation_review_merge_and_cli(self) -> None:
        review_pairs: list[tuple[str, str]] = []

        class ArenaHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                model_name = body["model"]
                user_msg = json.loads(body["messages"][-1]["content"])
                role = user_msg.get("role")

                if role == "independent_code_review":
                    review_pairs.append((user_msg["node_id"], model_name))
                    content = json.dumps({"verdict": "PASS", "issues": []})
                    usage = {"prompt_tokens": 500, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 200}}
                elif user_msg["node_id"] == "auth":
                    content = json.dumps(
                        {
                            "summary": "Trim and lowercase username",
                            "edits": [
                                {
                                    "path": "app/auth.py",
                                    "content": "def normalize_user(name: str) -> str:\n    return name.strip().lower()\n",
                                }
                            ],
                        }
                    )
                    usage = {"prompt_tokens": 1200, "completion_tokens": 150, "prompt_tokens_details": {"cached_tokens": 400}}
                elif user_msg["node_id"] == "billing":
                    # Cheap model deliberately produces buggy code -> forces retry + Escalation to balanced!
                    if "cheap" in model_name:
                        content = json.dumps(
                            {
                                "summary": "Buggy billing calculation",
                                "edits": [
                                    {
                                        "path": "app/billing.py",
                                        "content": (
                                            "from decimal import Decimal\n"
                                            "def calc_total(price: str, qty: int) -> Decimal:\n"
                                            "    return Decimal(price) + Decimal(qty)\n"
                                        ),
                                    }
                                ],
                            }
                        )
                    else:
                        content = json.dumps(
                            {
                                "summary": "Exact Decimal multiplication for billing",
                                "edits": [
                                    {
                                        "path": "app/billing.py",
                                        "content": (
                                            "from decimal import Decimal\n"
                                            "def calc_total(price: str, qty: int) -> Decimal:\n"
                                            "    return Decimal(price) * Decimal(qty)\n"
                                        ),
                                    }
                                ],
                            }
                        )
                    usage = {"prompt_tokens": 1400, "completion_tokens": 180, "prompt_tokens_details": {"cached_tokens": 500}}
                elif user_msg["node_id"] == "integrate":
                    content = json.dumps(
                        {
                            "summary": "Add real integration test covering auth + billing",
                            "edits": [
                                {
                                    "path": "tests/test_integration.py",
                                    "content": (
                                        "import unittest\n"
                                        "from decimal import Decimal\n"
                                        "from app.auth import normalize_user\n"
                                        "from app.billing import calc_total\n"
                                        "class T(unittest.TestCase):\n"
                                        "    def test_auth_and_billing(self):\n"
                                        "        self.assertEqual(normalize_user(' Bob '), 'bob')\n"
                                        "        self.assertEqual(calc_total('12.50', 4), Decimal('50.00'))\n"
                                    ),
                                }
                            ],
                        }
                    )
                    usage = {"prompt_tokens": 1600, "completion_tokens": 220, "prompt_tokens_details": {"cached_tokens": 600}}
                else:
                    raise AssertionError(f"Unexpected request: {user_msg}")

                resp = json.dumps(
                    {"model": model_name, "choices": [{"message": {"content": content}}], "usage": usage}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ArenaHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as td_str:
                td = Path(td_str)
                repo = td / "arena-repo"
                repo.mkdir()
                initial_main_head = _init_arena_repo(repo)

                m_toml = (ROOT / "config/models.example.toml").read_text(encoding="utf-8")
                m_toml = m_toml.replace("https://openrouter.ai/api/v1", f"http://127.0.0.1:{port}/v1")
                m_toml = m_toml.replace("https://api.example.com/v1", f"http://127.0.0.1:{port}/v1")
                m_path = td / "models.toml"
                m_path.write_text(m_toml, encoding="utf-8")

                r_toml = (ROOT / "config/routing.example.toml").read_text(encoding="utf-8")
                r_toml = r_toml.replace("keep_failed_worktrees = true", "keep_failed_worktrees = false")
                r_toml = r_toml.replace('snapshot_dir = "memories/local"', f'snapshot_dir = "{ROOT / "memories/example"}"')
                r_path = td / "routing.toml"
                r_path.write_text(r_toml, encoding="utf-8")

                py = sys.executable
                dag_path = td / "dag.json"
                dag_path.write_text(
                    json.dumps(
                        {
                            "nodes": [
                                {
                                    "node_id": "auth",
                                    "title": "Normalize usernames",
                                    "task_type": "code_edit",
                                    "prompt": "Strip and lowercase username in app/auth.py",
                                    "deps": [],
                                    "required_traits": ["coding"],
                                    "min_tier": "cheap",
                                    "read_scope": ["app/auth.py", "tests/test_auth.py"],
                                    "write_scope": ["app/auth.py"],
                                    "verify_cmds": [f"{py} -m unittest tests/test_auth.py"],
                                    "acceptance_criteria": ["normalize_user trims and lowercases"],
                                },
                                {
                                    "node_id": "billing",
                                    "title": "Compute exact Decimal total",
                                    "task_type": "code_edit",
                                    "prompt": "Multiply Decimal price by qty in app/billing.py",
                                    "deps": [],
                                    "required_traits": ["coding"],
                                    "min_tier": "cheap",
                                    "read_scope": ["app/billing.py", "tests/test_billing.py"],
                                    "write_scope": ["app/billing.py"],
                                    "verify_cmds": [f"{py} -m unittest tests/test_billing.py"],
                                    "acceptance_criteria": ["calc_total uses exact Decimal multiplication"],
                                },
                                {
                                    "node_id": "integrate",
                                    "title": "Add cross-module integration test",
                                    "task_type": "refactor",
                                    "prompt": "Write integration test for auth and billing",
                                    "deps": ["auth", "billing"],
                                    "required_traits": ["coding", "refactor"],
                                    "min_tier": "balanced",
                                    "read_scope": ["app/", "tests/test_integration.py"],
                                    "write_scope": ["tests/test_integration.py"],
                                    "verify_cmds": [f"{py} -m unittest discover -s tests"],
                                    "acceptance_criteria": ["tests both normalize_user and calc_total"],
                                },
                            ]
                        }
                    ),
                    encoding="utf-8",
                )

                db_path = td / "arena.sqlite"

                # 1) CLI validate-config & plan-check
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_v = cli.main(["validate-config", "--models", str(m_path), "--routing", str(r_path)])
                self.assertEqual(rc_v, 0)

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_p = cli.main(
                        ["plan-check", "--models", str(m_path), "--routing", str(r_path), "--dag", str(dag_path)]
                    )
                self.assertEqual(rc_p, 0)
                plan_out = json.loads(buf.getvalue())
                self.assertEqual(plan_out["waves"], [["auth", "billing"], ["integrate"]])

                # 2) CLI full run + topological merge + full regression
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_run = cli.main(
                        [
                            "run",
                            "--models",
                            str(m_path),
                            "--routing",
                            str(r_path),
                            "--repo",
                            str(repo),
                            "--dag",
                            str(dag_path),
                            "--run-id",
                            "m2-e2e-001",
                            "--db",
                            str(db_path),
                            "--regression-cmd",
                            f"{py} -m unittest discover -s tests",
                        ]
                    )
                self.assertEqual(rc_run, 0, f"CLI run failed:\n{buf.getvalue()}")
                run_out = json.loads(buf.getvalue())

                self.assertEqual(run_out["status"], "SUCCESS")
                self.assertEqual(run_out["nodes"]["auth"]["final_model_id"], "fast_cheap_coder")
                self.assertEqual(run_out["nodes"]["auth"]["attempts"], 1)
                self.assertEqual(run_out["nodes"]["billing"]["final_model_id"], "balanced_coder")
                self.assertEqual(run_out["nodes"]["billing"]["attempts"], 3)
                self.assertEqual(run_out["nodes"]["billing"]["escalations"], 1)
                self.assertEqual(run_out["nodes"]["integrate"]["final_model_id"], "balanced_coder")
                self.assertEqual(run_out["merge"]["integration_branch"], "router/m2-e2e-001")
                self.assertTrue(run_out["merge"]["regression_passed"])

                # 3) Verify main branch untouched & no leftover worktrees
                cur_main = subprocess.check_output(["git", "rev-parse", "main"], cwd=str(repo), text=True).strip()
                self.assertEqual(cur_main, initial_main_head)
                porcelain = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(repo), text=True).strip()
                self.assertEqual(porcelain, "")
                wt_list = subprocess.check_output(["git", "worktree", "list"], cwd=str(repo), text=True).splitlines()
                self.assertEqual(len(wt_list), 1)

                # 4) Verify distinct reviewers were invoked for all 3 nodes
                self.assertEqual(len(review_pairs), 3)
                rev_map = dict(review_pairs)
                self.assertIn("balanced", rev_map["auth"])  # fast_cheap_coder reviewed by balanced_coder
                self.assertIn("frontier", rev_map["billing"])  # balanced_coder reviewed by frontier_reasoner
                self.assertIn("frontier", rev_map["integrate"])

                # 5) Verify CLI stats & FTS5 memory-search read back real run records
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_st = cli.main(
                        [
                            "stats",
                            "--models",
                            str(m_path),
                            "--routing",
                            str(r_path),
                            "--db",
                            str(db_path),
                            "--task-type",
                            "code_edit",
                        ]
                    )
                self.assertEqual(rc_st, 0)
                st_out = json.loads(buf.getvalue())
                self.assertEqual(st_out["fast_cheap_coder"]["total_attempts"], 3)  # auth(1 PASS) + billing(2 FAIL)
                self.assertEqual(st_out["fast_cheap_coder"]["pass_count"], 1)
                self.assertEqual(st_out["balanced_coder"]["pass_count"], 1)

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc_ms = cli.main(
                        [
                            "memory-search",
                            "--models",
                            str(m_path),
                            "--routing",
                            str(r_path),
                            "--db",
                            str(db_path),
                            "--query",
                            "m2-e2e-001",
                        ]
                    )
                self.assertEqual(rc_ms, 0)
                self.assertEqual(len(json.loads(buf.getvalue())), 1)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
