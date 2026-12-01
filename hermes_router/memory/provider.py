"""Abstract Hermes-compatible MemoryProvider contract and shared memory records."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal

from .snapshot import SnapshotContext


@dataclass(frozen=True)
class MemoryHit:
    entry_id: int
    kind: str
    task_type: str
    tags: str
    content: str
    source_run_id: str
    created_at: str
    rank: float


@dataclass(frozen=True)
class DispatchAttempt:
    run_id: str
    node_id: str
    task_type: str
    attempt_no: int
    model_id: str
    tier: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_usd: Decimal
    latency_ms: int
    outcome: str  # PASS | VERIFY_FAIL | API_ERROR | SCOPE_VIOLATION | BUDGET_ABORT
    error_summary: str = ""
    created_at: str = ""


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    repo_path: str
    mode: str  # direct | dag
    status: str  # SUCCESS | FAILED | BUDGET_ABORT
    budget_limit_usd: Decimal
    actual_cost_usd: Decimal
    baseline_frontier_cost_usd: Decimal
    summary_text: str
    task_type: str = "general"
    tags: tuple[str, ...] = ()
    kind: str = "task_pattern"  # task_pattern | failure_lesson | routing_note


@dataclass(frozen=True)
class ModelPerformance:
    model_id: str
    task_type: str
    total_attempts: int
    pass_count: int
    first_try_total: int
    first_try_pass: int
    avg_latency_ms: Decimal
    avg_cost_usd: Decimal

    @property
    def pass_rate(self) -> Decimal:
        if self.total_attempts == 0:
            return Decimal("0")
        return Decimal(self.pass_count) / Decimal(self.total_attempts)

    @property
    def first_pass_rate(self) -> Decimal:
        if self.first_try_total == 0:
            return self.pass_rate
        return Decimal(self.first_try_pass) / Decimal(self.first_try_total)


class MemoryProvider(ABC):
    """Decoupled memory contract aligned with NousResearch/hermes-agent MemoryProvider."""

    @abstractmethod
    def freeze_snapshot(self) -> SnapshotContext:
        """Freeze static SOUL/USER/MEMORY prefix once at session start."""

    @abstractmethod
    def prefetch(self, query: str, task_type: str | None = None, limit: int = 5) -> list[MemoryHit]:
        """Retrieve relevant cross-session lessons and patterns via FTS5."""

    @abstractmethod
    def record_attempt(self, attempt: DispatchAttempt) -> None:
        """Persist a single dispatch attempt and update empirical model stats."""

    @abstractmethod
    def sync_run_summary(self, run_summary: RunSummary) -> None:
        """Finalize run ledger and persist scrubbed lesson into cold memory."""

    @abstractmethod
    def get_model_stats(self, task_type: str) -> dict[str, ModelPerformance]:
        """Return empirical per-model pass rates and costs for a given task_type."""
