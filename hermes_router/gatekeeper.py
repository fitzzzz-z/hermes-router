"""Gatekeeper: decides whether a task should run direct on one model or split into a DAG."""
from __future__ import annotations

from dataclasses import dataclass

from .config import GatekeeperConfig


@dataclass(frozen=True)
class TaskRequest:
    prompt: str
    target_files: tuple[str, ...] = ()
    estimated_subtasks: int = 1
    mode_override: str | None = None  # None | "auto" | "direct" | "dag"


@dataclass(frozen=True)
class GateDecision:
    mode: str  # "direct" | "dag"
    reasons: tuple[str, ...]


class Gatekeeper:
    def __init__(self, cfg: GatekeeperConfig) -> None:
        self._cfg = cfg

    def evaluate(self, req: TaskRequest) -> GateDecision:
        mode = req.mode_override or self._cfg.default_mode
        if mode not in ("auto", "direct", "dag"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if mode == "direct":
            return GateDecision(mode="direct", reasons=("explicit_direct_mode",))
        if mode == "dag":
            return GateDecision(mode="dag", reasons=("explicit_dag_mode",))

        reasons: list[str] = []
        if len(req.target_files) >= self._cfg.min_files_for_dag:
            reasons.append(f"target_files({len(req.target_files)})>={self._cfg.min_files_for_dag}")
        if len(req.prompt) >= self._cfg.min_prompt_chars_for_dag:
            reasons.append(f"prompt_chars({len(req.prompt)})>={self._cfg.min_prompt_chars_for_dag}")
        if req.estimated_subtasks >= self._cfg.min_estimated_subtasks_for_dag:
            reasons.append(
                f"estimated_subtasks({req.estimated_subtasks})>={self._cfg.min_estimated_subtasks_for_dag}"
            )

        if reasons:
            return GateDecision(mode="dag", reasons=tuple(reasons))
        return GateDecision(mode="direct", reasons=("below_dag_thresholds",))
