"""SQLite WAL + FTS5 implementation of the Hermes-compatible MemoryProvider."""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from ..config import MemoryConfig
from ..planner import DAGNode
from .provider import (
    DispatchAttempt,
    MemoryHit,
    MemoryProvider,
    ModelPerformance,
    RunSummary,
)
from .scrubber import SecretScrubber
from .snapshot import SnapshotContext, load_frozen_snapshot


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_fts_query(raw: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR token query."""
    tokens = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]{2,}", raw)
    if not tokens:
        return ""
    seen: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in seen:
            seen.append(low)
        if len(seen) >= 12:
            break
    return " OR ".join(f'"{t}"' for t in seen)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    repo_path TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('direct', 'dag')),
    status TEXT NOT NULL,
    budget_limit_usd TEXT NOT NULL,
    actual_cost_usd TEXT NOT NULL DEFAULT '0',
    baseline_frontier_cost_usd TEXT NOT NULL DEFAULT '0',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS dag_nodes (
    run_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    deps_json TEXT NOT NULL,
    write_scope_json TEXT NOT NULL,
    min_tier TEXT NOT NULL,
    status TEXT NOT NULL,
    final_model_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    cost_usd TEXT NOT NULL DEFAULT '0',
    PRIMARY KEY (run_id, node_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS dispatch_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    task_type TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    tier TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL,
    cost_usd TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    error_summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_attempts_model_type
    ON dispatch_attempts(model_id, task_type);

CREATE TABLE IF NOT EXISTS memory_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK(kind IN ('task_pattern', 'failure_lesson', 'routing_note')),
    task_type TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    source_run_id TEXT NOT NULL,
    redaction_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    content,
    tags,
    task_type,
    content='memory_entries',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS memory_entries_ai AFTER INSERT ON memory_entries BEGIN
    INSERT INTO memory_fts(rowid, content, tags, task_type)
    VALUES (new.id, new.content, new.tags, new.task_type);
END;

CREATE TRIGGER IF NOT EXISTS memory_entries_ad AFTER DELETE ON memory_entries BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, content, tags, task_type)
    VALUES ('delete', old.id, old.content, old.tags, old.task_type);
END;

CREATE TRIGGER IF NOT EXISTS memory_entries_au AFTER UPDATE ON memory_entries BEGIN
    INSERT INTO memory_fts(memory_fts, rowid, content, tags, task_type)
    VALUES ('delete', old.id, old.content, old.tags, old.task_type);
    INSERT INTO memory_fts(rowid, content, tags, task_type)
    VALUES (new.id, new.content, new.tags, new.task_type);
END;
"""


class SQLiteMemoryProvider(MemoryProvider):
    """Single-file SQLite WAL + FTS5 memory & routing ledger."""

    def __init__(
        self,
        db_path: str | Path,
        memory_cfg: MemoryConfig,
        base_dir: str | Path | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._cfg = memory_cfg
        self._base_dir = Path(base_dir) if base_dir else None
        self._scrubber = scrubber or SecretScrubber()
        self._frozen_snapshot: SnapshotContext | None = None
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _scrub_text(self, text: str) -> tuple[str, int]:
        if not self._cfg.scrub_secrets_on_write:
            return text, 0
        res = self._scrubber.scrub(text)
        return res.text, res.redaction_count

    def freeze_snapshot(self) -> SnapshotContext:
        if self._frozen_snapshot is None:
            self._frozen_snapshot = load_frozen_snapshot(
                self._cfg, base_dir=self._base_dir, scrubber=self._scrubber
            )
        return self._frozen_snapshot

    def start_run(
        self,
        run_id: str,
        repo_path: str,
        mode: str,
        budget_limit_usd: Decimal,
        nodes: list[DAGNode],
    ) -> None:
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs(run_id, repo_path, mode, status, budget_limit_usd, created_at)
                VALUES (?, ?, ?, 'RUNNING', ?, ?)
                """,
                (run_id, repo_path, mode, str(budget_limit_usd), now),
            )
            for node in nodes:
                self._conn.execute(
                    """
                    INSERT INTO dag_nodes(
                        run_id, node_id, task_type, deps_json, write_scope_json, min_tier, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 'PENDING')
                    """,
                    (
                        run_id,
                        node.node_id,
                        node.task_type,
                        json.dumps(list(node.deps), ensure_ascii=False),
                        json.dumps(list(node.write_scope), ensure_ascii=False),
                        node.min_tier,
                    ),
                )

    def update_node_state(
        self,
        run_id: str,
        node_id: str,
        status: str,
        final_model_id: str | None,
        attempts: int,
        cost_usd: Decimal,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE dag_nodes
                SET status = ?, final_model_id = ?, attempts = ?, cost_usd = ?
                WHERE run_id = ? AND node_id = ?
                """,
                (status, final_model_id, attempts, str(cost_usd), run_id, node_id),
            )

    def record_attempt(self, attempt: DispatchAttempt) -> None:
        scrubbed_err, _ = self._scrub_text(attempt.error_summary)
        created = attempt.created_at or _utc_now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO dispatch_attempts(
                    run_id, node_id, task_type, attempt_no, model_id, tier,
                    input_tokens, cached_tokens, output_tokens, cost_usd,
                    latency_ms, outcome, error_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt.run_id,
                    attempt.node_id,
                    attempt.task_type,
                    attempt.attempt_no,
                    attempt.model_id,
                    attempt.tier,
                    attempt.input_tokens,
                    attempt.cached_tokens,
                    attempt.output_tokens,
                    str(attempt.cost_usd),
                    attempt.latency_ms,
                    attempt.outcome,
                    scrubbed_err,
                    created,
                ),
            )

    def add_memory_entry(
        self,
        kind: str,
        task_type: str,
        content: str,
        source_run_id: str,
        tags: tuple[str, ...] = (),
    ) -> int:
        scrubbed, redactions = self._scrub_text(content)
        tags_str = ",".join(tags)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO memory_entries(kind, task_type, tags, content, source_run_id, redaction_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (kind, task_type, tags_str, scrubbed, source_run_id, redactions, _utc_now()),
            )
            return int(cur.lastrowid)

    def sync_run_summary(self, run_summary: RunSummary) -> None:
        now = _utc_now()
        with self._conn:
            self._conn.execute(
                """
                UPDATE runs
                SET status = ?, actual_cost_usd = ?, baseline_frontier_cost_usd = ?, finished_at = ?
                WHERE run_id = ?
                """,
                (
                    run_summary.status,
                    str(run_summary.actual_cost_usd),
                    str(run_summary.baseline_frontier_cost_usd),
                    now,
                    run_summary.run_id,
                ),
            )
        if run_summary.summary_text.strip():
            self.add_memory_entry(
                kind=run_summary.kind,
                task_type=run_summary.task_type,
                content=run_summary.summary_text,
                source_run_id=run_summary.run_id,
                tags=run_summary.tags,
            )

    def prefetch(self, query: str, task_type: str | None = None, limit: int = 5) -> list[MemoryHit]:
        fts_q = _safe_fts_query(query)
        if not fts_q:
            return []
        eff_limit = min(limit, self._cfg.prefetch_top_k) if limit > 0 else self._cfg.prefetch_top_k
        if task_type:
            rows = self._conn.execute(
                """
                SELECT m.id, m.kind, m.task_type, m.tags, m.content, m.source_run_id, m.created_at,
                       bm25(memory_fts) AS rank
                FROM memory_fts
                JOIN memory_entries m ON m.id = memory_fts.rowid
                WHERE memory_fts MATCH ? AND m.task_type = ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_q, task_type, eff_limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT m.id, m.kind, m.task_type, m.tags, m.content, m.source_run_id, m.created_at,
                       bm25(memory_fts) AS rank
                FROM memory_fts
                JOIN memory_entries m ON m.id = memory_fts.rowid
                WHERE memory_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_q, eff_limit),
            ).fetchall()

        hits: list[MemoryHit] = []
        used_chars = 0
        for row in rows:
            content = str(row["content"])
            if used_chars + len(content) > self._cfg.prefetch_max_chars:
                remaining = self._cfg.prefetch_max_chars - used_chars
                if remaining <= 20:
                    break
                content = content[:remaining].rstrip()
            used_chars += len(content)
            hits.append(
                MemoryHit(
                    entry_id=int(row["id"]),
                    kind=str(row["kind"]),
                    task_type=str(row["task_type"]),
                    tags=str(row["tags"]),
                    content=content,
                    source_run_id=str(row["source_run_id"]),
                    created_at=str(row["created_at"]),
                    rank=float(row["rank"]),
                )
            )
        return hits

    def get_model_stats(self, task_type: str) -> dict[str, ModelPerformance]:
        rows = self._conn.execute(
            """
            SELECT model_id, attempt_no, cost_usd, latency_ms, outcome
            FROM dispatch_attempts
            WHERE task_type = ? AND outcome != 'BUDGET_ABORT'
            """,
            (task_type,),
        ).fetchall()

        agg: dict[str, dict[str, object]] = {}
        for r in rows:
            mid = str(r["model_id"])
            bucket = agg.setdefault(
                mid,
                {
                    "total": 0,
                    "pass": 0,
                    "first_total": 0,
                    "first_pass": 0,
                    "cost_sum": Decimal("0"),
                    "lat_sum": Decimal("0"),
                },
            )
            bucket["total"] = int(bucket["total"]) + 1
            if str(r["outcome"]) == "PASS":
                bucket["pass"] = int(bucket["pass"]) + 1
            if int(r["attempt_no"]) == 1:
                bucket["first_total"] = int(bucket["first_total"]) + 1
                if str(r["outcome"]) == "PASS":
                    bucket["first_pass"] = int(bucket["first_pass"]) + 1
            bucket["cost_sum"] = Decimal(bucket["cost_sum"]) + Decimal(str(r["cost_usd"]))
            bucket["lat_sum"] = Decimal(bucket["lat_sum"]) + Decimal(int(r["latency_ms"]))

        out: dict[str, ModelPerformance] = {}
        for mid, b in agg.items():
            total = int(b["total"])
            out[mid] = ModelPerformance(
                model_id=mid,
                task_type=task_type,
                total_attempts=total,
                pass_count=int(b["pass"]),
                first_try_total=int(b["first_total"]),
                first_try_pass=int(b["first_pass"]),
                avg_latency_ms=(Decimal(b["lat_sum"]) / Decimal(total)),
                avg_cost_usd=(Decimal(b["cost_sum"]) / Decimal(total)),
            )
        return out
