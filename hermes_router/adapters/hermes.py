"""Thin adapter bridging hermes-router with NousResearch/hermes-agent MemoryProvider & delegate_task."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from ..config import AppConfig
from ..gatekeeper import Gatekeeper, TaskRequest
from ..memory import SQLiteMemoryProvider, SecretScrubber
from ..models import ModelRegistry, estimate_unit_cost_usd
from ..planner import validate_and_build_dag
from ..router import CostRouter, DAGOrchestrator, NodeExecutor


@dataclass(frozen=True)
class DelegateRequest:
    """Normalized request payload compatible with Hermes delegate_task tool semantics."""

    run_id: str
    task: str
    repo_path: str = "."
    target_files: tuple[str, ...] = ()
    task_type: str = "code_edit"
    required_traits: tuple[str, ...] = ("coding",)
    min_tier: str = "cheap"
    estimated_subtasks: int = 1
    mode: str | None = None  # None | auto | direct | dag
    budget_usd: Decimal | None = None
    dag_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class DelegateSummary:
    """Concise, scrubbed result returned to parent Hermes context (never floods parent with raw logs)."""

    run_id: str
    mode: str
    status: str
    recommended_model_id: str | None
    total_cost_usd: Decimal
    baseline_frontier_cost_usd: Decimal
    summary: str
    node_statuses: dict[str, str]


class HermesMemoryBridge:
    """Exposes SQLiteMemoryProvider in NousResearch/hermes-agent MemoryProvider lifecycle style."""

    def __init__(
        self,
        memory: SQLiteMemoryProvider,
        registry: ModelRegistry,
        router: CostRouter,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self._memory = memory
        self._registry = registry
        self._router = router
        self._scrubber = scrubber or SecretScrubber()

    def initialize(self) -> dict[str, Any]:
        """Freeze SOUL/USER/MEMORY snapshot once at session start to protect Prompt Cache."""
        snap = self._memory.freeze_snapshot()
        return {
            "prefix_sha256": snap.prefix_sha256,
            "rendered_prefix": snap.rendered_prefix,
            "truncated_files": list(snap.truncated_files),
            "redactions": snap.redactions,
        }

    def prefetch_all(self, query: str, task_type: str | None = None, limit: int = 5) -> str:
        """Retrieve relevant cross-session memories formatted for Hermes pre-turn injection."""
        hits = self._memory.prefetch(query, task_type=task_type, limit=limit)
        if not hits:
            return ""
        lines = ["<recalled_memory>"]
        for h in hits:
            lines.append(f"- [{h.kind} | {h.task_type} | {h.source_run_id}] {h.content}")
        lines.append("</recalled_memory>")
        return "\n".join(lines)

    def sync_turn(
        self,
        run_id: str,
        task_type: str,
        content: str,
        kind: str = "task_pattern",
        tags: tuple[str, ...] = (),
    ) -> int:
        """Persist a scrubbed post-turn insight into FTS5 cold memory."""
        return self._memory.add_memory_entry(
            kind=kind,
            task_type=task_type,
            content=content,
            source_run_id=run_id,
            tags=tags,
        )

    def export_model_routes(
        self,
        task_type: str = "code_edit",
        sample_input_tokens: int = 4000,
        sample_output_tokens: int = 1000,
    ) -> list[dict[str, Any]]:
        """Export dynamic named model routes for Hermes delegation config (zero hardcoded models)."""
        stats = self._memory.get_model_stats(task_type)
        routes: list[dict[str, Any]] = []
        for spec in self._registry.enabled_models():
            perf = stats.get(spec.model_id)
            smoothed, used_emp = self._router.compute_smoothed_pass_rate(spec, perf)
            est_unit = estimate_unit_cost_usd(spec, sample_input_tokens, sample_output_tokens)
            routes.append(
                {
                    "route_name": spec.model_id,
                    "provider": spec.provider,
                    "model": spec.model_name,
                    "tier": spec.tier,
                    "traits": sorted(spec.traits),
                    "smoothed_pass_rate": str(smoothed),
                    "used_empirical": used_emp,
                    "sample_unit_cost_usd": str(est_unit),
                    "description": (
                        f"tier={spec.tier}; traits={','.join(sorted(spec.traits))}; "
                        f"pass_rate={smoothed}; est_cost=${est_unit}"
                    ),
                }
            )
        routes.sort(key=lambda r: (self._registry.tier_rank(r["tier"]), r["route_name"]))
        return routes


class HermesDelegateBridge:
    """Routes Hermes delegate_task requests through Gatekeeper -> CostRouter -> DAGOrchestrator."""

    def __init__(
        self,
        app_cfg: AppConfig,
        registry: ModelRegistry,
        router: CostRouter,
        memory: SQLiteMemoryProvider,
        executor: NodeExecutor | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self._cfg = app_cfg
        self._registry = registry
        self._router = router
        self._memory = memory
        self._gatekeeper = Gatekeeper(app_cfg.routing_cfg.gatekeeper)
        self._executor = executor
        self._scrubber = scrubber or SecretScrubber()

    async def delegate_task(self, req: DelegateRequest) -> DelegateSummary:
        decision = self._gatekeeper.evaluate(
            TaskRequest(
                prompt=req.task,
                target_files=req.target_files,
                estimated_subtasks=req.estimated_subtasks,
                mode_override=req.mode,
            )
        )

        # Small task: return direct cost-optimal route without unnecessary DAG overhead
        if decision.mode == "direct" or req.dag_payload is None:
            choice = self._router.select_model(
                required_traits=req.required_traits,
                min_tier=req.min_tier,
                task_type=req.task_type,
                est_input_tokens=max(1000, len(req.task) // 3 + 1000),
                est_output_tokens=1000,
            )
            msg = self._scrubber.scrub(
                f"Direct route selected: model={choice.model.model_id} (tier={choice.model.tier}, "
                f"effective_cost=${choice.effective_cost}, reasons={list(decision.reasons)})."
            ).text
            return DelegateSummary(
                run_id=req.run_id,
                mode="direct",
                status="ROUTED_DIRECT",
                recommended_model_id=choice.model.model_id,
                total_cost_usd=Decimal("0"),
                baseline_frontier_cost_usd=Decimal("0"),
                summary=msg,
                node_statuses={},
            )

        if self._executor is None:
            raise RuntimeError("DAG execution requested without a configured NodeExecutor")

        dag = validate_and_build_dag(
            req.dag_payload,
            self._registry,
            self._cfg.routing_cfg.budget.default_node_budget_usd,
        )
        orch = DAGOrchestrator(self._cfg, self._registry, self._router, self._memory, self._executor)
        res = await orch.execute_dag(
            run_id=req.run_id,
            repo_path=req.repo_path,
            dag=dag,
            mode="dag",
            run_budget_usd=req.budget_usd,
        )
        scrubbed_summary = self._scrubber.scrub(
            f"DAG run {res.run_id} finished: status={res.status}, "
            f"actual=${res.total_cost_usd} vs frontier_baseline=${res.baseline_frontier_cost_usd}."
        ).text
        return DelegateSummary(
            run_id=res.run_id,
            mode="dag",
            status=res.status,
            recommended_model_id=None,
            total_cost_usd=res.total_cost_usd,
            baseline_frontier_cost_usd=res.baseline_frontier_cost_usd,
            summary=scrubbed_summary,
            node_statuses={nid: nr.status for nid, nr in res.node_results.items()},
        )
