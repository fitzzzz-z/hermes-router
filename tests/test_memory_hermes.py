"""Tests for Hermes-compatible MemoryProvider: SecretScrubber, frozen snapshots, SQLite WAL + FTS5."""
from __future__ import annotations

import dataclasses
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from hermes_router.config import MemoryConfig
from hermes_router.memory import (
    DispatchAttempt,
    RunSummary,
    SQLiteMemoryProvider,
    SecretScrubber,
)


class TestHermesMemoryLayer(unittest.TestCase):
    def test_secret_scrubber_catches_common_credentials(self) -> None:
        scrubber = SecretScrubber()
        sample = (
            "OpenAI sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
            "OpenRouter sk-or-v1-1234567890abcdef1234567890abcdef\n"
            "GitHub ghp_1234567890abcdefghij1234567890abcd\n"
            "AWS AKIAIOSFODNN7EXAMPLE\n"
            "Header: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig\n"
            "passphrase=mySuperSecret99\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n"
        )
        res = scrubber.scrub(sample)
        self.assertGreaterEqual(res.redaction_count, 7)
        for leak in (
            "sk-proj-",
            "sk-or-v1-",
            "ghp_1234",
            "AKIAIOSFODNN7EXAMPLE",
            "eyJhbGciOiJIUzI1NiJ9",
            "mySuperSecret99",
            "MIIEpAIBAAKCAQEA",
        ):
            self.assertNotIn(leak, res.text)
        self.assertIn("[REDACTED:", res.text)

    def test_frozen_snapshot_truncation_and_immutability(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            snap_dir = Path(td) / "mem"
            snap_dir.mkdir()
            (snap_dir / "SOUL.md").write_text("A" * 500, encoding="utf-8")
            (snap_dir / "USER.md").write_text("token=supersecret12345", encoding="utf-8")
            (snap_dir / "MEMORY.md").write_text("Keep prompt cache stable.", encoding="utf-8")

            mcfg = MemoryConfig(
                enabled=True,
                snapshot_dir=str(snap_dir),
                soul_max_chars=120,
                user_max_chars=200,
                memory_max_chars=200,
                prefetch_top_k=5,
                prefetch_max_chars=1000,
                scrub_secrets_on_write=True,
            )
            store = SQLiteMemoryProvider(Path(td) / "router.sqlite", mcfg)
            try:
                snap1 = store.freeze_snapshot()
                self.assertEqual(len(snap1.soul), 120)
                self.assertIn("SOUL.md", snap1.truncated_files)
                self.assertNotIn("supersecret12345", snap1.user)
                self.assertGreaterEqual(snap1.redactions, 1)

                # Mutating disk file mid-session MUST NOT change frozen snapshot hash (Prompt Cache stability)
                (snap_dir / "MEMORY.md").write_text("Mutated mid-session!", encoding="utf-8")
                snap2 = store.freeze_snapshot()
                self.assertEqual(snap1.prefix_sha256, snap2.prefix_sha256)
                self.assertEqual(snap1.rendered_prefix, snap2.rendered_prefix)
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    snap1.soul = "hack"  # type: ignore[misc]
            finally:
                store.close()

    def test_sqlite_wal_fts5_prefetch_and_model_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "router.sqlite"
            mcfg = MemoryConfig(
                enabled=True,
                snapshot_dir=str(Path(td) / "empty_mem"),
                soul_max_chars=500,
                user_max_chars=500,
                memory_max_chars=500,
                prefetch_top_k=3,
                prefetch_max_chars=500,
                scrub_secrets_on_write=True,
            )
            store = SQLiteMemoryProvider(db, mcfg)
            try:
                store.start_run("r1", "/tmp/repo", "dag", Decimal("2.00"), [])
                store.record_attempt(
                    DispatchAttempt(
                        run_id="r1",
                        node_id="n1",
                        task_type="code_edit",
                        attempt_no=1,
                        model_id="cheap_a",
                        tier="cheap",
                        input_tokens=2000,
                        cached_tokens=500,
                        output_tokens=600,
                        cost_usd=Decimal("0.0010"),
                        latency_ms=800,
                        outcome="VERIFY_FAIL",
                        error_summary="leaked sk-proj-zzzzzzzzzzzzzzzzzzzzzzzzzz in test",
                    )
                )
                store.record_attempt(
                    DispatchAttempt(
                        run_id="r1",
                        node_id="n1",
                        task_type="code_edit",
                        attempt_no=2,
                        model_id="cheap_a",
                        tier="cheap",
                        input_tokens=2200,
                        cached_tokens=500,
                        output_tokens=700,
                        cost_usd=Decimal("0.0012"),
                        latency_ms=900,
                        outcome="PASS",
                    )
                )
                store.sync_run_summary(
                    RunSummary(
                        run_id="r1",
                        repo_path="/tmp/repo",
                        mode="dag",
                        status="SUCCESS",
                        budget_limit_usd=Decimal("2.00"),
                        actual_cost_usd=Decimal("0.0022"),
                        baseline_frontier_cost_usd=Decimal("0.0250"),
                        summary_text="SQLite migration lesson: always keep WAL mode and avoid api_key=leak99999999",
                        task_type="code_edit",
                        tags=("sqlite", "migration"),
                    )
                )

                hits = store.prefetch("SQLite migration WAL", task_type="code_edit", limit=3)
                self.assertEqual(len(hits), 1)
                self.assertIn("WAL mode", hits[0].content)
                self.assertNotIn("leak99999999", hits[0].content)

                stats = store.get_model_stats("code_edit")
                self.assertIn("cheap_a", stats)
                self.assertEqual(stats["cheap_a"].total_attempts, 2)
                self.assertEqual(stats["cheap_a"].pass_count, 1)
                self.assertEqual(stats["cheap_a"].pass_rate, Decimal("0.5"))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
