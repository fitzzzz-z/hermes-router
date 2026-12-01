"""Cost-aware router, Escalation state machine, budget guardrails, and async DAG orchestrator."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Awaitable, Callable

from .config import AppConfig, ModelSpec
from .memory import (
    DispatchAttempt,
    MemoryHit,
    MemoryProvider,
    ModelPerformance,
    RunSummary,
    SnapshotContext,
)
from .memory.store import SQLiteMemoryProvider
from .models import ModelRegistry, TokenUsage, compute_cost_usd, estimate_unit_cost_usd
from .planner import DAGNode, TaskDAG

RATE_QUANT = Decimal("0.0001")


class RoutingError(RuntimeError):
    """Raised when no enabled model satisfies node capability/tier constraints."""


@dataclass(frozen=True)
class RouteChoice:
    model: ModelSpec
    estimated_unit_cost: Decimal
    smoothed_pass_rate: Decimal
    effective_cost: Decimal
    used_empirical: bool


@dataclass(frozen=True)
class ExecutionContext:
    run_id: str
    node: DAGNode
    model: ModelSpec
    attempt_no: int
    snapshot: SnapshotContext
    prefetched_memories: tuple[MemoryHit, ...]
    previous_feedback: str


@dataclass(frozen=True)
class ExecutionOutcome:
    outcome: str  # PASS | VERIFY_FAIL | API_ERROR | SCOPE_VIOLATION
    usage: TokenUsage
    latency_ms: int
    output_summary: str = ""
    error_summary: str = ""


NodeExecutor = Callable[[ExecutionContext], Awaitable[ExecutionOutcome]]


@dataclass(frozen=True)
class NodeRunResult:
    node_id: str
    status: str  # PASS | FAILED | BUDGET_ABORT | SKIPPED_DEP_FAILED
    final_model_id: str | None
    attempts: int
    escalations: int
    cost_usd: Decimal
    baseline_cost_usd: Decimal
    last_error: str = ""


@dataclass(frozen=True)
class OrchestratorResult:
    run_id: str
    status: str  # SUCCESS | FAILED | BUDGET_ABORT
    snapshot_prefix_sha256: str
    total_cost_usd: Decimal
    baseline_frontier_cost_usd: Decimal
    node_results: dict[str, NodeRunResult]


class CostRouter:
    """Selects optimal model using declarative traits/pricing + empirical pass rates."""

    def __init__(self, registry: ModelRegistry, app_cfg: AppConfig, memory: MemoryProvider) -> None:
        self._registry = registry
        self._cfg = app_cfg.routing_cfg
        self._memory = memory

    def compute_smoothed_pass_rate(
        self, spec: ModelSpec, perf: ModelPerformance | None
    ) -> tuple[Decimal, bool]:
        if perf is None or perf.total_attempts == 0:
            return spec.prior_pass_rate, False
        if perf.total_attempts >= self._cfg.routing.min_samples_for_empirical:
            return perf.pass_rate.quantize(RATE_QUANT, rounding=ROUND_HALF_UP), True
        pw = Decimal(self._cfg.routing.prior_weight_samples)
        num = Decimal(perf.pass_count) + pw * spec.prior_pass_rate
        den = Decimal(perf.total_attempts) + pw
        return (num / den).quantize(RATE_QUANT, rounding=ROUND_HALF_UP), True

    def select_model(
        self,
        required_traits: tuple[str, ...],
        min_tier: str,
        task_type: str,
        est_input_tokens: int,
        est_output_tokens: int,
        est_cached_tokens: int = 0,
        exact_tier: str | None = None,
        exclude_ids: tuple[str, ...] = (),
    ) -> RouteChoice:
        candidates = self._registry.filter_candidates(
            required_traits=required_traits,
            min_tier=min_tier,
            min_context_tokens=est_input_tokens + est_output_tokens,
            exclude_ids=exclude_ids,
            exact_tier=exact_tier,
        )
        if not candidates:
            raise RoutingError(
                f"No enabled model matches traits={required_traits}, min_tier={min_tier!r}, "
                f"exact_tier={exact_tier!r}, ctx>={est_input_tokens + est_output_tokens}"
            )

        stats = self._memory.get_model_stats(task_type)
        floor = self._cfg.routing.pass_rate_floor
        scored: list[RouteChoice] = []

        for spec in candidates:
            unit = estimate_unit_cost_usd(spec, est_input_tokens, est_output_tokens, est_cached_tokens)
            perf = stats.get(spec.model_id)
            smoothed, used_emp = self.compute_smoothed_pass_rate(spec, perf)
            denom = max(smoothed, floor)
            eff = (unit / denom).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
            scored.append(
                RouteChoice(
                    model=spec,
                    estimated_unit_cost=unit,
                    smoothed_pass_rate=smoothed,
                    effective_cost=eff,
                    used_empirical=used_emp,
                )
            )

        scored.sort(
            key=lambda c: (c.effective_cost, self._registry.tier_rank(c.model.tier), c.model.model_id)
        )
        return scored[0]


class DAGOrchestrator:
    """Async parallel DAG runner with escalation, Decimal budget locks, and Hermes memory loop."""

    def __init__(
        self,
        app_cfg: AppConfig,
        registry: ModelRegistry,
        router: CostRouter,
        memory: MemoryProvider,
        executor: NodeExecutor,
    ) -> None:
        self._cfg = app_cfg.routing_cfg
        self._registry = registry
        self._router = router
        self._memory = memory
        self._executor = executor

    async def execute_dag(
        self,
        run_id: str,
        repo_path: str,
        dag: TaskDAG,
        mode: str = "dag",
        run_budget_usd: Decimal | None = None,
    ) -> OrchestratorResult:
        budget_limit = run_budget_usd or self._cfg.budget.default_run_budget_usd
        snapshot = self._memory.freeze_snapshot()
        baseline_spec = self._registry.baseline_model_for_tier(self._cfg.budget.baseline_tier_for_roi)

        if isinstance(self._memory, SQLiteMemoryProvider):
            self._memory.start_run(
                run_id=run_id,
                repo_path=repo_path,
                mode=mode,
                budget_limit_usd=budget_limit,
                nodes=[dag.nodes[nid] for nid in dag.topo_order],
            )

        budget_lock = asyncio.Lock()
        run_spent = Decimal("0")
        run_reserved = Decimal("0")
        global_sem = asyncio.Semaphore(self._cfg.routing.max_parallel_nodes)
        model_sems = {
            spec.model_id: asyncio.Semaphore(spec.max_concurrency)
            for spec in self._registry.enabled_models()
        }

        node_results: dict[str, NodeRunResult] = {}

        async def _try_reserve(node_spent: Decimal, node_cap: Decimal, est: Decimal) -> str | None:
            nonlocal run_reserved
            async with budget_lock:
                if node_spent + est > node_cap:
                    return f"node_budget_exceeded({node_spent}+{est}>{node_cap})"
                if run_spent + run_reserved + est > budget_limit:
                    return f"run_budget_exceeded({run_spent}+{run_reserved}+{est}>{budget_limit})"
                run_reserved += est
                return None

        async def _settle_spend(reserved: Decimal, actual_cost: Decimal) -> None:
            nonlocal run_spent, run_reserved
            async with budget_lock:
                run_reserved -= reserved
                run_spent += actual_cost

        async def _run_single_node(node: DAGNode) -> NodeRunResult:
            # Skip if any dependency failed
            for dep in node.deps:
                if node_results[dep].status != "PASS":
                    res = NodeRunResult(
                        node_id=node.node_id,
                        status="SKIPPED_DEP_FAILED",
                        final_model_id=None,
                        attempts=0,
                        escalations=0,
                        cost_usd=Decimal("0"),
                        baseline_cost_usd=Decimal("0"),
                        last_error=f"dependency_failed:{dep}",
                    )
                    if isinstance(self._memory, SQLiteMemoryProvider):
                        self._memory.update_node_state(run_id, node.node_id, res.status, None, 0, Decimal("0"))
                    return res

            prefetched = tuple(
                self._memory.prefetch(
                    f"{node.title} {node.prompt}",
                    task_type=node.task_type,
                    limit=self._cfg.memory.prefetch_top_k,
                )
            )
            choice = self._router.select_model(
                required_traits=node.required_traits,
                min_tier=node.min_tier,
                task_type=node.task_type,
                est_input_tokens=node.est_input_tokens,
                est_output_tokens=node.est_output_tokens,
            )

            current_tier = choice.model.tier
            current_choice = choice
            same_tier_retries = 0
            escalations = 0
            attempt_no = 0
            node_spent = Decimal("0")
            feedback = ""
            last_error = ""

            while True:
                attempt_no += 1
                est_reserve = current_choice.estimated_unit_cost
                abort_reason = await _try_reserve(node_spent, node.max_cost_usd, est_reserve)
                if abort_reason is not None:
                    self._memory.record_attempt(
                        DispatchAttempt(
                            run_id=run_id,
                            node_id=node.node_id,
                            task_type=node.task_type,
                            attempt_no=attempt_no,
                            model_id=current_choice.model.model_id,
                            tier=current_choice.model.tier,
                            input_tokens=0,
                            cached_tokens=0,
                            output_tokens=0,
                            cost_usd=Decimal("0"),
                            latency_ms=0,
                            outcome="BUDGET_ABORT",
                            error_summary=abort_reason,
                        )
                    )
                    res = NodeRunResult(
                        node_id=node.node_id,
                        status="BUDGET_ABORT",
                        final_model_id=current_choice.model.model_id,
                        attempts=attempt_no,
                        escalations=escalations,
                        cost_usd=node_spent,
                        baseline_cost_usd=Decimal("0"),
                        last_error=abort_reason,
                    )
                    if isinstance(self._memory, SQLiteMemoryProvider):
                        self._memory.update_node_state(
                            run_id, node.node_id, res.status, res.final_model_id, attempt_no, node_spent
                        )
                    return res

                ctx = ExecutionContext(
                    run_id=run_id,
                    node=node,
                    model=current_choice.model,
                    attempt_no=attempt_no,
                    snapshot=snapshot,
                    prefetched_memories=prefetched,
                    previous_feedback=feedback,
                )

                settled = False
                try:
                    async with global_sem:
                        async with model_sems[current_choice.model.model_id]:
                            exec_out = await self._executor(ctx)
                    actual_cost = compute_cost_usd(current_choice.model, exec_out.usage)
                    node_spent += actual_cost
                    await _settle_spend(est_reserve, actual_cost)
                    settled = True
                finally:
                    if not settled:
                        await _settle_spend(est_reserve, Decimal("0"))

                self._memory.record_attempt(
                    DispatchAttempt(
                        run_id=run_id,
                        node_id=node.node_id,
                        task_type=node.task_type,
                        attempt_no=attempt_no,
                        model_id=current_choice.model.model_id,
                        tier=current_choice.model.tier,
                        input_tokens=exec_out.usage.input_tokens,
                        cached_tokens=exec_out.usage.cached_tokens,
                        output_tokens=exec_out.usage.output_tokens,
                        cost_usd=actual_cost,
                        latency_ms=exec_out.latency_ms,
                        outcome=exec_out.outcome,
                        error_summary=exec_out.error_summary,
                    )
                )

                if exec_out.outcome == "PASS":
                    base_cost = compute_cost_usd(baseline_spec, exec_out.usage)
                    res = NodeRunResult(
                        node_id=node.node_id,
                        status="PASS",
                        final_model_id=current_choice.model.model_id,
                        attempts=attempt_no,
                        escalations=escalations,
                        cost_usd=node_spent,
                        baseline_cost_usd=base_cost,
                    )
                    if isinstance(self._memory, SQLiteMemoryProvider):
                        self._memory.update_node_state(
                            run_id, node.node_id, "PASS", res.final_model_id, attempt_no, node_spent
                        )
                    return res

                last_error = exec_out.error_summary or exec_out.outcome
                feedback = f"Attempt {attempt_no} ({current_choice.model.model_id}) failed: {last_error}"

                # 1) Same-tier retry with failure feedback
                if same_tier_retries < self._cfg.escalation.max_same_tier_retries:
                    same_tier_retries += 1
                    continue

                # 2) Escalate to next higher tier
                if escalations < self._cfg.escalation.max_tier_escalations:
                    next_tier = self._registry.next_tier(
                        current_tier, max_tier=self._cfg.escalation.max_escalation_tier
                    )
                    if next_tier is not None:
                        try:
                            next_choice = self._router.select_model(
                                required_traits=node.required_traits,
                                min_tier=next_tier,
                                task_type=node.task_type,
                                est_input_tokens=node.est_input_tokens,
                                est_output_tokens=node.est_output_tokens,
                                exact_tier=next_tier,
                            )
                        except RoutingError:
                            next_choice = None
                        if next_choice is not None:
                            current_tier = next_tier
                            current_choice = next_choice
                            same_tier_retries = 0
                            escalations += 1
                            continue

                # Exhausted retries and escalations
                res = NodeRunResult(
                    node_id=node.node_id,
                    status="FAILED",
                    final_model_id=current_choice.model.model_id,
                    attempts=attempt_no,
                    escalations=escalations,
                    cost_usd=node_spent,
                    baseline_cost_usd=Decimal("0"),
                    last_error=last_error,
                )
                if isinstance(self._memory, SQLiteMemoryProvider):
                    self._memory.update_node_state(
                        run_id, node.node_id, "FAILED", res.final_model_id, attempt_no, node_spent
                    )
                return res

        # Execute wave by wave so parallel nodes run concurrently while respecting DAG deps
        for wave in dag.waves:
            wave_results = await asyncio.gather(*(_run_single_node(dag.nodes[nid]) for nid in wave))
            for r in wave_results:
                node_results[r.node_id] = r

        total_cost = sum((r.cost_usd for r in node_results.values()), Decimal("0"))
        baseline_cost = sum((r.baseline_cost_usd for r in node_results.values()), Decimal("0"))

        if all(r.status == "PASS" for r in node_results.values()):
            overall = "SUCCESS"
        elif any(r.status == "BUDGET_ABORT" for r in node_results.values()):
            overall = "BUDGET_ABORT"
        else:
            overall = "FAILED"

        summary_lines = [
            f"Run {run_id} ({mode}) finished with {overall}; cost=${total_cost} vs frontier_baseline=${baseline_cost}.",
        ]
        for nid in dag.topo_order:
            nr = node_results[nid]
            summary_lines.append(
                f"node={nid} status={nr.status} model={nr.final_model_id} attempts={nr.attempts} escalations={nr.escalations}"
            )

        primary_type = dag.nodes[dag.topo_order[0]].task_type
        self._memory.sync_run_summary(
            RunSummary(
                run_id=run_id,
                repo_path=repo_path,
                mode=mode,
                status=overall,
                budget_limit_usd=budget_limit,
                actual_cost_usd=total_cost,
                baseline_frontier_cost_usd=baseline_cost,
                summary_text="\n".join(summary_lines),
                task_type=primary_type,
                tags=(mode, overall.lower()),
                kind="task_pattern" if overall == "SUCCESS" else "failure_lesson",
            )
        )

        return OrchestratorResult(
            run_id=run_id,
            status=overall,
            snapshot_prefix_sha256=snapshot.prefix_sha256,
            total_cost_usd=total_cost,
            baseline_frontier_cost_usd=baseline_cost,
            node_results=node_results,
        )
