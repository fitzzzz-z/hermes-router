"""Exact Decimal ROI & empirical routing report generator reconciled directly from SQLite."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

PCT_QUANT = Decimal("0.1")
COST_QUANT = Decimal("0.00000001")


def _fmt_usd(val: Decimal) -> str:
    return format(val.quantize(COST_QUANT, rounding=ROUND_HALF_UP), "f")


def _fmt_pct(val: Decimal | None) -> str:
    return "N/A" if val is None else f"{val}%"


@dataclass(frozen=True)
class ModelTaskSummary:
    task_type: str
    model_id: str
    tier: str
    attempts: int
    pass_count: int
    pass_rate_pct: Decimal
    first_try_total: int
    first_try_pass: int
    first_pass_rate_pct: Decimal | None
    total_cost_usd: Decimal
    avg_cost_usd: Decimal
    avg_latency_ms: Decimal


@dataclass(frozen=True)
class ROIReport:
    scope_run_id: str | None
    runs_count: int
    success_runs: int
    total_nodes: int
    escalated_nodes: int
    escalation_rate_pct: Decimal
    total_attempts: int
    worker_cost_usd: Decimal
    review_cost_usd: Decimal
    total_all_cost_usd: Decimal
    baseline_frontier_cost_usd: Decimal
    saved_vs_frontier_usd: Decimal
    saved_vs_frontier_pct: Decimal
    worker_first_pass_rate_pct: Decimal
    ledger_reconciled: bool
    reconciliation_diff_usd: Decimal
    by_model_and_task: tuple[ModelTaskSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_run_id": self.scope_run_id,
            "runs_count": self.runs_count,
            "success_runs": self.success_runs,
            "total_nodes": self.total_nodes,
            "escalated_nodes": self.escalated_nodes,
            "escalation_rate_pct": str(self.escalation_rate_pct),
            "total_attempts": self.total_attempts,
            "worker_cost_usd": _fmt_usd(self.worker_cost_usd),
            "review_cost_usd": _fmt_usd(self.review_cost_usd),
            "total_all_cost_usd": _fmt_usd(self.total_all_cost_usd),
            "baseline_frontier_cost_usd": _fmt_usd(self.baseline_frontier_cost_usd),
            "saved_vs_frontier_usd": _fmt_usd(self.saved_vs_frontier_usd),
            "saved_vs_frontier_pct": str(self.saved_vs_frontier_pct),
            "worker_first_pass_rate_pct": str(self.worker_first_pass_rate_pct),
            "ledger_reconciled": self.ledger_reconciled,
            "reconciliation_diff_usd": _fmt_usd(self.reconciliation_diff_usd),
            "by_model_and_task": [
                {
                    "task_type": r.task_type,
                    "model_id": r.model_id,
                    "tier": r.tier,
                    "attempts": r.attempts,
                    "pass_count": r.pass_count,
                    "pass_rate_pct": str(r.pass_rate_pct),
                    "first_pass_rate_pct": str(r.first_pass_rate_pct) if r.first_pass_rate_pct is not None else None,
                    "total_cost_usd": _fmt_usd(r.total_cost_usd),
                    "avg_cost_usd": _fmt_usd(r.avg_cost_usd),
                    "avg_latency_ms": str(r.avg_latency_ms),
                }
                for r in self.by_model_and_task
            ],
        }

    def to_markdown(self) -> str:
        scope = self.scope_run_id or "ALL RUNS"
        lines = [
            f"# hermes-router ROI & 实绩报表（{scope}）",
            "",
            f"- **运行批次**：{self.runs_count} 次（成功 {self.success_runs} 次）｜**总节点**：{self.total_nodes}（升级节点 {self.escalated_nodes}，升级率 {self.escalation_rate_pct}%）",
            f"- **实际总花费（Worker + Review）**：`${_fmt_usd(self.total_all_cost_usd)}`（其中 Worker `${_fmt_usd(self.worker_cost_usd)}`，独立评审 `${_fmt_usd(self.review_cost_usd)}`）",
            f"- **全顶配基线估算**：`${_fmt_usd(self.baseline_frontier_cost_usd)}`｜**节省**：`${_fmt_usd(self.saved_vs_frontier_usd)}`（`{self.saved_vs_frontier_pct}%`）",
            f"- **Worker 一次通过率**：`{self.worker_first_pass_rate_pct}%`｜**账本逐笔复算对账**：`{'OK' if self.ledger_reconciled else 'MISMATCH'}`（差额 `${_fmt_usd(self.reconciliation_diff_usd)}`）",
            "",
            "| 任务类型 | 模型 | 档位 | 调用次数 | 通过率 | 一次通过率 | 总花费 (USD) | 均次花费 (USD) | 均延迟 (ms) |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in self.by_model_and_task:
            lines.append(
                f"| `{r.task_type}` | `{r.model_id}` | `{r.tier}` | {r.attempts} | "
                f"{r.pass_rate_pct}% | {_fmt_pct(r.first_pass_rate_pct)} | {_fmt_usd(r.total_cost_usd)} | "
                f"{_fmt_usd(r.avg_cost_usd)} | {r.avg_latency_ms} |"
            )
        return "\n".join(lines) + "\n"


def _pct(num: Decimal, den: Decimal) -> Decimal:
    if den <= Decimal("0"):
        return Decimal("0.0")
    return ((num / den) * Decimal("100")).quantize(PCT_QUANT, rounding=ROUND_HALF_UP)


def generate_roi_report(db_path: str | Path, run_id: str | None = None) -> ROIReport:
    """Compute exact Decimal ROI report directly from raw SQLite ledger tables."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        if run_id:
            run_rows = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchall()
            node_rows = conn.execute("SELECT * FROM dag_nodes WHERE run_id = ?", (run_id,)).fetchall()
            att_rows = conn.execute("SELECT * FROM dispatch_attempts WHERE run_id = ?", (run_id,)).fetchall()
        else:
            run_rows = conn.execute("SELECT * FROM runs").fetchall()
            node_rows = conn.execute("SELECT * FROM dag_nodes").fetchall()
            att_rows = conn.execute("SELECT * FROM dispatch_attempts").fetchall()

        runs_count = len(run_rows)
        success_runs = sum(1 for r in run_rows if str(r["status"]) == "SUCCESS")
        stored_worker_cost = sum((Decimal(str(r["actual_cost_usd"])) for r in run_rows), Decimal("0"))
        baseline_cost = sum((Decimal(str(r["baseline_frontier_cost_usd"])) for r in run_rows), Decimal("0"))

        # Recompute exact Decimal costs from dispatch_attempts
        worker_cost = Decimal("0")
        review_cost = Decimal("0")
        worker_first_total = 0
        worker_first_pass = 0

        # Track per-node tiers seen to count escalated nodes accurately
        node_tiers: dict[tuple[str, str], set[str]] = {}
        buckets: dict[tuple[str, str], dict[str, Any]] = {}

        for a in att_rows:
            nid = str(a["node_id"])
            is_review = nid.endswith("::review")
            cost = Decimal(str(a["cost_usd"]))
            outcome = str(a["outcome"])
            tier = str(a["tier"])
            mid = str(a["model_id"])
            ttype = str(a["task_type"])
            att_no = int(a["attempt_no"])
            lat = int(a["latency_ms"])

            if is_review:
                review_cost += cost
            else:
                worker_cost += cost
                if outcome != "BUDGET_ABORT":
                    node_tiers.setdefault((str(a["run_id"]), nid), set()).add(tier)
                    if att_no == 1:
                        worker_first_total += 1
                        if outcome == "PASS":
                            worker_first_pass += 1

            if outcome == "BUDGET_ABORT":
                continue

            b = buckets.setdefault(
                (ttype, mid),
                {
                    "tier": tier,
                    "attempts": 0,
                    "pass_count": 0,
                    "first_total": 0,
                    "first_pass": 0,
                    "cost_sum": Decimal("0"),
                    "lat_sum": Decimal("0"),
                },
            )
            b["attempts"] += 1
            if outcome == "PASS":
                b["pass_count"] += 1
            if att_no == 1:
                b["first_total"] += 1
                if outcome == "PASS":
                    b["first_pass"] += 1
            b["cost_sum"] += cost
            b["lat_sum"] += Decimal(lat)

        worker_cost = worker_cost.quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        review_cost = review_cost.quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        total_all = (worker_cost + review_cost).quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        baseline_cost = baseline_cost.quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        saved_usd = (baseline_cost - total_all).quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        saved_pct = _pct(saved_usd, baseline_cost)

        reconcile_diff = (worker_cost - stored_worker_cost).quantize(COST_QUANT, rounding=ROUND_HALF_UP)
        reconciled = reconcile_diff == Decimal("0")

        total_nodes = len(node_rows)
        escalated_nodes = sum(1 for tiers in node_tiers.values() if len(tiers) > 1)
        esc_pct = _pct(Decimal(escalated_nodes), Decimal(total_nodes))
        first_pass_pct = _pct(Decimal(worker_first_pass), Decimal(worker_first_total))

        model_summaries: list[ModelTaskSummary] = []
        for (ttype, mid), b in sorted(buckets.items()):
            atts = int(b["attempts"])
            p_cnt = int(b["pass_count"])
            ft = int(b["first_total"])
            fp = int(b["first_pass"])
            csum = Decimal(b["cost_sum"]).quantize(COST_QUANT, rounding=ROUND_HALF_UP)
            avg_c = (csum / Decimal(atts)).quantize(COST_QUANT, rounding=ROUND_HALF_UP)
            avg_l = (Decimal(b["lat_sum"]) / Decimal(atts)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            model_summaries.append(
                ModelTaskSummary(
                    task_type=ttype,
                    model_id=mid,
                    tier=str(b["tier"]),
                    attempts=atts,
                    pass_count=p_cnt,
                    pass_rate_pct=_pct(Decimal(p_cnt), Decimal(atts)),
                    first_try_total=ft,
                    first_try_pass=fp,
                    first_pass_rate_pct=_pct(Decimal(fp), Decimal(ft)) if ft > 0 else None,
                    total_cost_usd=csum,
                    avg_cost_usd=avg_c,
                    avg_latency_ms=avg_l,
                )
            )

        return ROIReport(
            scope_run_id=run_id,
            runs_count=runs_count,
            success_runs=success_runs,
            total_nodes=total_nodes,
            escalated_nodes=escalated_nodes,
            escalation_rate_pct=esc_pct,
            total_attempts=len(att_rows),
            worker_cost_usd=worker_cost,
            review_cost_usd=review_cost,
            total_all_cost_usd=total_all,
            baseline_frontier_cost_usd=baseline_cost,
            saved_vs_frontier_usd=saved_usd,
            saved_vs_frontier_pct=saved_pct,
            worker_first_pass_rate_pct=first_pass_pct,
            ledger_reconciled=reconciled,
            reconciliation_diff_usd=reconcile_diff,
            by_model_and_task=tuple(model_summaries),
        )
    finally:
        conn.close()
