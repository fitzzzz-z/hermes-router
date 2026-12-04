"""Native Hermes Agent plugin integration for hermes-router.

Bridges Hermes Desktop frontend settings (Auxiliary Models + Plugin Settings) and
host-owned LLM credentials (``ctx.llm``) into the zero-dependency hermes-router core:
  - Registers 4 auxiliary model slots visible in Hermes Models settings:
      * ``router_cheap_worker``
      * ``router_mid_worker``
      * ``router_frontier_worker``
      * ``router_reviewer``
  - Reads routing policy knobs from Plugin Settings (``plugin.yaml`` ``config_schema``)
    or optional external ``models.toml`` / ``routing.toml``.
  - Exposes 3 agent tools (``router_plan_check``, ``router_dispatch``, ``router_report``),
    the in-session ``/router`` slash command, the ``hermes router`` CLI subcommand,
    and a bounded system prompt section surfacing active tiers and empirical alerts.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import (
    AppConfig,
    BudgetConfig,
    EscalationConfig,
    GatekeeperConfig,
    MemoryConfig,
    ModelSpec,
    ModelsConfig,
    PricingSpec,
    ProviderSpec,
    RoutingConfig,
    RoutingPolicyConfig,
    StorageConfig,
    VerifierConfig,
    load_app_config,
)
from .gatekeeper import Gatekeeper, TaskRequest
from .gateway import GatewayError, GatewayResponse, OpenAICompatGateway, _extract_json_text
from .memory import SQLiteMemoryProvider
from .models import ModelRegistry, TokenUsage
from .planner import validate_and_build_dag
from .report import generate_roi_report
from .router import CostRouter, DAGOrchestrator
from .verifier import HybridVerifier, WorktreeNodeExecutor
from .worktree import WorktreeManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuxiliarySlotSpec:
    slot_key: str
    model_id: str
    tier: str
    display_name: str
    description: str
    traits: frozenset[str]
    prior_pass_rate: Decimal
    default_pricing: PricingSpec
    fallback_ids: tuple[str, ...]


AUXILIARY_SLOTS: tuple[AuxiliarySlotSpec, ...] = (
    AuxiliarySlotSpec(
        slot_key="router_cheap_worker",
        model_id="slot-cheap",
        tier="cheap",
        display_name="Router: Cheap Worker",
        description="Low-cost model for boilerplate, docs, tests, and mechanical edits in hermes-router DAGs.",
        traits=frozenset({"code", "json", "fast", "test", "doc"}),
        prior_pass_rate=Decimal("0.72"),
        default_pricing=PricingSpec(Decimal("0.25"), Decimal("0.05"), Decimal("1.00")),
        fallback_ids=("slot-mid", "slot-frontier"),
    ),
    AuxiliarySlotSpec(
        slot_key="router_mid_worker",
        model_id="slot-mid",
        tier="mid",
        display_name="Router: Mid Worker",
        description="Balanced mid-tier model for standard feature implementation and fixes in hermes-router DAGs.",
        traits=frozenset({"code", "json", "fast", "test", "doc", "reasoning"}),
        prior_pass_rate=Decimal("0.88"),
        default_pricing=PricingSpec(Decimal("1.25"), Decimal("0.30"), Decimal("5.00")),
        fallback_ids=("slot-frontier",),
    ),
    AuxiliarySlotSpec(
        slot_key="router_frontier_worker",
        model_id="slot-frontier",
        tier="frontier",
        display_name="Router: Frontier Worker",
        description="Frontier reasoning model for architecture, complex nodes, and escalated retries in hermes-router DAGs.",
        traits=frozenset({"code", "json", "test", "doc", "reasoning", "architecture", "review"}),
        prior_pass_rate=Decimal("0.96"),
        default_pricing=PricingSpec(Decimal("5.00"), Decimal("1.25"), Decimal("25.00")),
        fallback_ids=(),
    ),
    AuxiliarySlotSpec(
        slot_key="router_reviewer",
        model_id="slot-reviewer",
        tier="mid",
        display_name="Router: Independent Reviewer",
        description="Gate C adversarial code reviewer for hermes-router (choose a distinct model from workers).",
        traits=frozenset({"json", "reasoning", "review"}),
        prior_pass_rate=Decimal("0.93"),
        default_pricing=PricingSpec(Decimal("1.25"), Decimal("0.30"), Decimal("5.00")),
        fallback_ids=("slot-frontier",),
    ),
)

SLOT_BY_MODEL_ID: dict[str, AuxiliarySlotSpec] = {s.model_id: s for s in AUXILIARY_SLOTS}


def _resolve_hermes_home() -> Path:
    env_home = os.environ.get("HERMES_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".hermes"


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML mapping via PyYAML when available (Hermes runtime), else stdlib subset."""
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        parsed = yaml.safe_load(raw)
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except Exception:
        # Minimal indentation parser for top-level auxiliary.<slot>.<key>: value
        out: dict[str, Any] = {}
        in_aux = False
        cur_slot: str | None = None
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip(" "))
            if indent == 0:
                in_aux = stripped == "auxiliary:"
                cur_slot = None
                continue
            if not in_aux:
                continue
            if indent == 2 and stripped.endswith(":"):
                cur_slot = stripped[:-1].strip()
                out.setdefault("auxiliary", {})[cur_slot] = {}
            elif indent >= 4 and cur_slot and ":" in stripped:
                k, v = stripped.split(":", 1)
                out.setdefault("auxiliary", {}).setdefault(cur_slot, {})[k.strip()] = v.strip().strip("'\"")
        return out


def _resolve_auxiliary_slot_config(slot_key: str, hermes_home: Path | None = None) -> dict[str, Any]:
    """Read live provider/model assignment for a registered Hermes auxiliary slot without private imports."""
    home = hermes_home or _resolve_hermes_home()
    cfg = _load_yaml_mapping(home / "config.yaml")
    aux = cfg.get("auxiliary") if isinstance(cfg.get("auxiliary"), Mapping) else {}
    slot_cfg = aux.get(slot_key) if isinstance(aux.get(slot_key), Mapping) else {}

    env_prefix = f"AUXILIARY_{slot_key.upper()}_"
    provider = str(os.environ.get(f"{env_prefix}PROVIDER") or slot_cfg.get("provider") or "auto").strip() or "auto"
    model = str(os.environ.get(f"{env_prefix}MODEL") or slot_cfg.get("model") or "").strip()
    base_url = str(os.environ.get(f"{env_prefix}BASE_URL") or slot_cfg.get("base_url") or "").strip()
    timeout = slot_cfg.get("timeout", 90)
    return {"provider": provider, "model": model, "base_url": base_url, "timeout": timeout}


def _to_dec(value: Any, fallback: Decimal) -> Decimal:
    if value is None or isinstance(value, bool):
        return fallback
    try:
        d = Decimal(str(value))
        return fallback if (d.is_nan() or d.is_infinite()) else d
    except (InvalidOperation, ValueError, TypeError):
        return fallback


def _to_int(value: Any, fallback: int, minimum: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return fallback
    try:
        return max(minimum, int(value))
    except (ValueError, TypeError):
        return fallback


def _to_bool(value: Any, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"true", "1", "yes", "on"}:
            return True
        if low in {"false", "0", "no", "off"}:
            return False
    return fallback


def _lookup_models_dev_pricing(
    hermes_home: Path,
    model_name: str,
    provider_name: str = "",
) -> tuple[PricingSpec | None, int | None, int | None]:
    """Best-effort pricing & limit lookup from Hermes's models_dev_cache.json (read-only)."""
    clean_model = (model_name or "").strip()
    if not clean_model:
        return None, None, None
    cache_path = hermes_home / "models_dev_cache.json"
    if not cache_path.is_file():
        return None, None, None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None, None
    if not isinstance(data, dict):
        return None, None, None

    candidates = [clean_model]
    if "/" in clean_model:
        candidates.append(clean_model.split("/", 1)[1])

    def _extract(entry: Mapping[str, Any]) -> tuple[PricingSpec | None, int | None, int | None]:
        cost = entry.get("cost") if isinstance(entry.get("cost"), Mapping) else {}
        limit = entry.get("limit") if isinstance(entry.get("limit"), Mapping) else {}
        pricing = None
        if "input" in cost and "output" in cost:
            inp = _to_dec(cost.get("input"), Decimal("0"))
            out = _to_dec(cost.get("output"), Decimal("0"))
            cached = _to_dec(cost.get("cache_read"), inp)
            pricing = PricingSpec(input_per_1m=inp, cached_input_per_1m=cached, output_per_1m=out)
        ctx_lim = _to_int(limit.get("context"), 0, 0) or None
        out_lim = _to_int(limit.get("output"), 0, 0) or None
        return pricing, ctx_lim, out_lim

    # Prefer exact provider bucket first, then global scan.
    ordered_providers: list[Any] = []
    if provider_name and provider_name in data:
        ordered_providers.append(data[provider_name])
    ordered_providers.extend(v for k, v in data.items() if k != provider_name)

    for prov_block in ordered_providers:
        if not isinstance(prov_block, Mapping):
            continue
        models_map = prov_block.get("models")
        if not isinstance(models_map, Mapping):
            continue
        for cand in candidates:
            if cand in models_map and isinstance(models_map[cand], Mapping):
                pricing, ctx_lim, out_lim = _extract(models_map[cand])
                if pricing is not None or ctx_lim is not None:
                    return pricing, ctx_lim, out_lim
    return None, None, None


class HermesPluginLlmGateway:
    """Chat gateway backed directly by Hermes ``ctx.llm.complete(..., task=<slot>)``."""

    def __init__(
        self,
        registry: ModelRegistry,
        llm_client: Any,
        slot_by_model_id: Mapping[str, str] | None = None,
        transient_retries: int = 1,
        backoff_base_seconds: float = 0.5,
    ) -> None:
        self._registry = registry
        self._llm = llm_client
        self._slot_by_model_id = dict(
            slot_by_model_id or {s.model_id: s.slot_key for s in AUXILIARY_SLOTS}
        )
        self._transient_retries = max(0, transient_retries)
        self._backoff_base = max(0.0, backoff_base_seconds)

    def _call_once_sync(
        self,
        spec: ModelSpec,
        messages: list[dict[str, str]],
        json_mode: bool,
        temperature: float,
    ) -> GatewayResponse:
        slot_key = self._slot_by_model_id.get(spec.model_id)
        if not slot_key:
            raise GatewayError(f"No Hermes auxiliary slot mapped for model_id={spec.model_id!r}", retryable=False)

        call_messages = list(messages)
        if json_mode:
            call_messages = [
                *call_messages,
                {
                    "role": "system",
                    "content": "Return a single valid JSON object only without extra prose.",
                },
            ]

        t0 = time.monotonic()
        try:
            res = self._llm.complete(
                call_messages,
                task=slot_key,
                temperature=temperature,
                max_tokens=spec.max_output_tokens,
                timeout=float(spec.timeout_seconds),
                purpose=f"hermes-router:{slot_key}",
            )
        except Exception as exc:
            msg = str(exc)
            retryable = any(tok in msg.lower() for tok in ("429", "rate limit", "timeout", "502", "503", "504", "connection"))
            raise GatewayError(f"Hermes ctx.llm error on {spec.model_id} ({slot_key}): {exc}", retryable=retryable) from exc

        latency_ms = int((time.monotonic() - t0) * 1000)
        text = getattr(res, "text", "")
        if not isinstance(text, str):
            raise GatewayError(f"Hermes ctx.llm returned non-string text for {spec.model_id}", retryable=False)

        raw_usage = getattr(res, "usage", None)
        in_tok = max(0, int(getattr(raw_usage, "input_tokens", 0) or 0))
        out_tok = max(0, int(getattr(raw_usage, "output_tokens", 0) or 0))
        cached_tok = max(0, int(getattr(raw_usage, "cache_read_tokens", 0) or 0))
        cached_tok = min(cached_tok, in_tok)

        return GatewayResponse(
            model_id=spec.model_id,
            content=text,
            usage=TokenUsage(input_tokens=in_tok, output_tokens=out_tok, cached_tokens=cached_tok),
            latency_ms=latency_ms,
            used_fallback=False,
            raw_model=str(getattr(res, "model", "") or spec.model_name),
        )

    async def complete(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float = 0.0,
        allow_fallback: bool = True,
    ) -> GatewayResponse:
        chain: list[str] = [model_id]
        if allow_fallback:
            visited = {model_id}
            queue = list(self._registry.get(model_id).fallback_models)
            while queue:
                fb = queue.pop(0)
                if fb in visited:
                    continue
                visited.add(fb)
                if self._registry.get(fb).enabled:
                    chain.append(fb)

        last_err: Exception | None = None
        for idx, cid in enumerate(chain):
            spec = self._registry.get(cid)
            for attempt in range(self._transient_retries + 1):
                try:
                    resp = await asyncio.to_thread(
                        self._call_once_sync, spec, messages, json_mode, temperature
                    )
                    if idx > 0:
                        return GatewayResponse(
                            model_id=resp.model_id,
                            content=resp.content,
                            usage=resp.usage,
                            latency_ms=resp.latency_ms,
                            used_fallback=True,
                            raw_model=resp.raw_model,
                        )
                    return resp
                except GatewayError as exc:
                    last_err = exc
                    if exc.retryable and attempt < self._transient_retries:
                        await asyncio.sleep(self._backoff_base * (2**attempt))
                        continue
                    break

        raise GatewayError(f"All Hermes auxiliary slots in chain {chain} failed; last error: {last_err}") from last_err

    async def complete_json(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        allow_fallback: bool = True,
    ) -> tuple[dict[str, Any], GatewayResponse]:
        resp = await self.complete(
            model_id=model_id,
            messages=messages,
            json_mode=True,
            temperature=temperature,
            allow_fallback=allow_fallback,
        )
        extracted = _extract_json_text(resp.content)
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as exc:
            raise GatewayError(
                f"Slot {resp.model_id} returned invalid JSON: {exc}; snippet={extracted[:160]!r}",
                retryable=False,
            ) from exc
        if not isinstance(parsed, dict):
            raise GatewayError(
                f"Slot {resp.model_id} returned non-object JSON ({type(parsed).__name__})",
                retryable=False,
            )
        return parsed, resp


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine safely whether or not the caller already has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _state_dir_for_ctx(ctx: Any, hermes_home: Path) -> Path:
    configured = str(ctx.get_config("state_dir", "") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return hermes_home / "hermes-router-state"


def build_app_config_from_plugin(
    ctx: Any,
    *,
    hermes_home: Path | None = None,
    slot_resolver: Callable[[str], dict[str, Any]] = _resolve_auxiliary_slot_config,
) -> tuple[AppConfig, bool, dict[str, dict[str, str]]]:
    """Build AppConfig from Hermes Plugin Settings + Auxiliary Models UI slots.

    Returns ``(app_config, uses_external_models_toml, slot_summary)``.
    """
    home = hermes_home or _resolve_hermes_home()
    state_dir = _state_dir_for_ctx(ctx, home)
    state_dir.mkdir(parents=True, exist_ok=True)

    models_path = str(ctx.get_config("models_config_path", "") or "").strip()
    routing_path = str(ctx.get_config("routing_config_path", "") or "").strip()
    if models_path and routing_path:
        cfg = load_app_config(Path(models_path).expanduser(), Path(routing_path).expanduser())
        return cfg, True, {}

    slot_summary: dict[str, dict[str, str]] = {}
    providers: dict[str, ProviderSpec] = {
        "hermes-host": ProviderSpec(name="hermes-host", base_url="hermes://auxiliary", api_key_env="")
    }
    models: dict[str, ModelSpec] = {}
    for slot in AUXILIARY_SLOTS:
        scfg = (
            _resolve_auxiliary_slot_config(slot.slot_key, hermes_home=home)
            if slot_resolver is _resolve_auxiliary_slot_config
            else slot_resolver(slot.slot_key)
        )
        prov = str(scfg.get("provider") or "auto").strip() or "auto"
        model_name = str(scfg.get("model") or "").strip()
        timeout_sec = _to_int(scfg.get("timeout"), 90, 5)
        pricing, ctx_lim, out_lim = _lookup_models_dev_pricing(home, model_name, prov)
        resolved_pricing = pricing or slot.default_pricing
        display_model = model_name or f"auto:{slot.slot_key}"
        slot_summary[slot.slot_key] = {
            "model_id": slot.model_id,
            "tier": slot.tier,
            "provider": prov,
            "model": display_model,
            "pricing_source": "models_dev_cache" if pricing is not None else "tier_default",
        }
        models[slot.model_id] = ModelSpec(
            model_id=slot.model_id,
            provider="hermes-host",
            model_name=display_model,
            tier=slot.tier,
            traits=slot.traits,
            prior_pass_rate=slot.prior_pass_rate,
            max_context_tokens=ctx_lim or 128000,
            max_output_tokens=min(out_lim or 8192, 16384),
            max_concurrency=4,
            timeout_seconds=timeout_sec,
            pricing=resolved_pricing,
            fallback_models=slot.fallback_ids,
            enabled=True,
        )

    models_cfg = ModelsConfig(
        schema_version="1.0",
        tier_order=("cheap", "mid", "frontier"),
        providers=providers,
        models=models,
    )

    routing_cfg = RoutingConfig(
        schema_version="1.0",
        storage=StorageConfig(
            sqlite_path=str(state_dir / "router.sqlite"),
            worktree_root=".worktrees/hermes-router",
            keep_failed_worktrees=True,
        ),
        gatekeeper=GatekeeperConfig(
            min_files_for_dag=_to_int(ctx.get_config("min_files_for_dag", 2), 2, 1),
            min_prompt_chars_for_dag=_to_int(ctx.get_config("min_prompt_chars_for_dag", 240), 240, 1),
            min_estimated_subtasks_for_dag=_to_int(ctx.get_config("min_estimated_subtasks_for_dag", 2), 2, 1),
            default_mode="direct",
            planner_required_traits=("reasoning", "json"),
            planner_min_tier="mid",
        ),
        routing=RoutingPolicyConfig(
            min_samples_for_empirical=_to_int(ctx.get_config("min_samples_for_empirical", 3), 3, 1),
            prior_weight_samples=2,
            pass_rate_floor=_to_dec(ctx.get_config("pass_rate_floor", 0.55), Decimal("0.55")),
            max_parallel_nodes=_to_int(ctx.get_config("max_parallel_nodes", 3), 3, 1),
        ),
        escalation=EscalationConfig(
            max_same_tier_retries=_to_int(ctx.get_config("max_same_tier_retries", 1), 1, 0),
            max_tier_escalations=_to_int(ctx.get_config("max_tier_escalations", 2), 2, 0),
            max_escalation_tier="frontier",
        ),
        budget=BudgetConfig(
            default_run_budget_usd=_to_dec(ctx.get_config("run_budget_usd", 1.5), Decimal("1.50")),
            default_node_budget_usd=_to_dec(ctx.get_config("default_node_budget_usd", 0.25), Decimal("0.25")),
            baseline_tier_for_roi="frontier",
        ),
        verifier=VerifierConfig(
            enable_scope_check=True,
            enable_secret_scan=True,
            enable_independent_llm_review=_to_bool(ctx.get_config("enable_independent_llm_review", True), True),
            require_distinct_reviewer_model=_to_bool(ctx.get_config("require_distinct_reviewer", True), True),
            reviewer_required_traits=("review", "json"),
            reviewer_min_tier="mid",
            verify_command_timeout_seconds=120,
        ),
        memory=MemoryConfig(
            enabled=True,
            snapshot_dir=str(home / "memories"),
            soul_max_chars=2200,
            user_max_chars=1375,
            memory_max_chars=2200,
            prefetch_top_k=5,
            prefetch_max_chars=1800,
            scrub_secrets_on_write=True,
        ),
    )

    if models_path:
        from .config import load_models_config

        models_cfg = load_models_config(Path(models_path).expanduser())
        return AppConfig(models_cfg=models_cfg, routing_cfg=routing_cfg), True, slot_summary

    if routing_path:
        from .config import load_routing_config

        routing_cfg = load_routing_config(Path(routing_path).expanduser(), models_cfg)

    return AppConfig(models_cfg=models_cfg, routing_cfg=routing_cfg), False, slot_summary


ROUTER_PLAN_CHECK_SCHEMA: dict[str, Any] = {
    "name": "router_plan_check",
    "description": (
        "Validate a candidate multi-model DAG plan before spending tokens: runs the "
        "Gatekeeper (direct vs DAG), cycle detection, parallel write_scope overlap check, "
        "and reports active Hermes Auxiliary Model slot assignments and policy settings."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "dag": {
                "type": "object",
                "description": (
                    "DAG object with 'nodes' list; each node has node_id, title, task_type, "
                    "prompt, write_scope, read_scope, deps, min_tier, required_traits, "
                    "verify_cmds, and acceptance_criteria."
                ),
            },
            "prompt": {
                "type": "string",
                "description": "Optional raw task prompt for Gatekeeper evaluation when dag is omitted.",
            },
            "target_files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional target file list for Gatekeeper evaluation.",
            },
            "estimated_subtasks": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional subtask count for Gatekeeper evaluation.",
            },
        },
        "required": [],
    },
}

ROUTER_DISPATCH_SCHEMA: dict[str, Any] = {
    "name": "router_dispatch",
    "description": (
        "Execute a validated multi-model DAG across isolated Git worktrees using the models "
        "configured in Hermes Auxiliary Models (router_cheap_worker, router_mid_worker, "
        "router_frontier_worker, router_reviewer) with 3-gate verification, escalation, "
        "concurrent budget reservation, topological merge, and reconciled Decimal ROI report."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "repo_path": {
                "type": "string",
                "description": "Absolute path to the target Git repository.",
            },
            "dag": {
                "type": "object",
                "description": "Validated DAG object containing a 'nodes' list.",
            },
            "run_id": {
                "type": "string",
                "description": "Optional run identifier (auto-generated UTC id if omitted).",
            },
            "budget_usd": {
                "type": "number",
                "description": "Optional run budget ceiling in USD (defaults to Plugin Setting run_budget_usd).",
            },
            "regression_cmds": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional final regression commands executed after topological merge.",
            },
            "merge_to_integration_branch": {
                "type": "boolean",
                "description": "Whether to merge passing node worktrees to router/<run_id> (default true).",
            },
        },
        "required": ["repo_path", "dag"],
    },
}

ROUTER_REPORT_SCHEMA: dict[str, Any] = {
    "name": "router_report",
    "description": (
        "Inspect hermes-router empirical routing stats (pass rate, first-pass rate, cost, "
        "latency) and generate a reconciled Decimal ROI Markdown report from SQLite."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "run_id": {
                "type": "string",
                "description": "Optional run_id to scope the ROI report (omit for all runs).",
            },
            "task_type": {
                "type": "string",
                "description": "Optional task_type filter for cumulative model_stats.",
            },
        },
        "required": [],
    },
}


class HermesRouterPluginRuntime:
    """Stateless-per-call plugin facade bound to a Hermes ``PluginContext``."""

    def __init__(
        self,
        ctx: Any,
        *,
        hermes_home_fn: Callable[[], Path] = _resolve_hermes_home,
        slot_resolver: Callable[[str], dict[str, Any]] = _resolve_auxiliary_slot_config,
    ) -> None:
        self._ctx = ctx
        self._hermes_home_fn = hermes_home_fn
        self._slot_resolver = slot_resolver

    def _build_env(self) -> tuple[AppConfig, ModelRegistry, bool, dict[str, dict[str, str]], Path]:
        home = self._hermes_home_fn()
        cfg, external_models, slots = build_app_config_from_plugin(
            self._ctx, hermes_home=home, slot_resolver=self._slot_resolver
        )
        reg = ModelRegistry(cfg.models_cfg)
        return cfg, reg, external_models, slots, home

    def _db_path(self, cfg: AppConfig, home: Path) -> Path:
        raw = Path(cfg.routing_cfg.storage.sqlite_path)
        return raw if raw.is_absolute() else (home / raw)

    def handle_plan_check(self, args: dict[str, Any], **_kw: Any) -> str:
        try:
            cfg, reg, external_models, slots, _home = self._build_env()
            gk = Gatekeeper(cfg.routing_cfg.gatekeeper)
            dag_obj = args.get("dag")
            if dag_obj is not None:
                raw_json = json.dumps(dag_obj, ensure_ascii=False)
                dag = validate_and_build_dag(raw_json, reg, cfg.routing_cfg.budget.default_node_budget_usd)
                all_files = sorted({p for n in dag.nodes.values() for p in n.write_scope})
                decision = gk.evaluate(
                    TaskRequest(
                        prompt=" ".join(n.prompt for n in dag.nodes.values()),
                        target_files=tuple(all_files),
                        estimated_subtasks=len(dag.nodes),
                    )
                )
                return json.dumps(
                    {
                        "ok": True,
                        "gatekeeper_mode": decision.mode,
                        "gatekeeper_reasons": list(decision.reasons),
                        "node_count": len(dag.nodes),
                        "waves": [list(w) for w in dag.waves],
                        "topo_order": list(dag.topo_order),
                        "uses_external_models_toml": external_models,
                        "auxiliary_slots": slots,
                        "policy": {
                            "run_budget_usd": str(cfg.routing_cfg.budget.default_run_budget_usd),
                            "max_parallel_nodes": cfg.routing_cfg.routing.max_parallel_nodes,
                            "require_distinct_reviewer": cfg.routing_cfg.verifier.require_distinct_reviewer_model,
                            "pass_rate_floor": str(cfg.routing_cfg.routing.pass_rate_floor),
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                )

            decision = gk.evaluate(
                TaskRequest(
                    prompt=str(args.get("prompt") or ""),
                    target_files=tuple(str(f) for f in (args.get("target_files") or ())),
                    estimated_subtasks=_to_int(args.get("estimated_subtasks"), 1, 1),
                )
            )
            return json.dumps(
                {
                    "ok": True,
                    "gatekeeper_mode": decision.mode,
                    "gatekeeper_reasons": list(decision.reasons),
                    "uses_external_models_toml": external_models,
                    "auxiliary_slots": slots,
                },
                ensure_ascii=False,
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2)

    def handle_dispatch(self, args: dict[str, Any], **_kw: Any) -> str:
        try:
            repo_path = str(args.get("repo_path") or "").strip()
            dag_obj = args.get("dag")
            if not repo_path:
                return json.dumps({"ok": False, "error": "repo_path is required"}, ensure_ascii=False)
            if not isinstance(dag_obj, Mapping):
                return json.dumps({"ok": False, "error": "dag must be an object with a 'nodes' list"}, ensure_ascii=False)

            cfg, reg, external_models, _slots, home = self._build_env()
            dag = validate_and_build_dag(
                json.dumps(dag_obj, ensure_ascii=False),
                reg,
                cfg.routing_cfg.budget.default_node_budget_usd,
            )
            run_id = str(args.get("run_id") or "").strip() or (
                f"hermes-run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            )
            budget = (
                _to_dec(args.get("budget_usd"), cfg.routing_cfg.budget.default_run_budget_usd)
                if args.get("budget_usd") is not None
                else cfg.routing_cfg.budget.default_run_budget_usd
            )
            do_merge = _to_bool(args.get("merge_to_integration_branch", True), True)
            regression_cmds = tuple(str(c) for c in (args.get("regression_cmds") or ()))

            db_path = self._db_path(cfg, home)
            memory = SQLiteMemoryProvider(db_path, cfg.routing_cfg.memory, base_dir=home)
            try:
                router = CostRouter(reg, cfg, memory)
                gateway: Any = (
                    OpenAICompatGateway(reg)
                    if external_models
                    else HermesPluginLlmGateway(reg, self._ctx.llm)
                )
                verifier = HybridVerifier(cfg, reg, router, gateway=gateway)
                wt_mgr = WorktreeManager(
                    repo_path,
                    worktree_root=cfg.routing_cfg.storage.worktree_root,
                    keep_failed_worktrees=cfg.routing_cfg.storage.keep_failed_worktrees,
                )
                base_ref = wt_mgr.head_commit()
                executor = WorktreeNodeExecutor(wt_mgr, base_ref, gateway, verifier, reg, memory)
                orch = DAGOrchestrator(cfg, reg, router, memory, executor)

                res = _run_coro_sync(
                    orch.execute_dag(run_id, str(wt_mgr.repo_path), dag, mode="dag", run_budget_usd=budget)
                )

                merge_info = None
                if res.status == "SUCCESS" and do_merge:
                    ordered = [(nid, executor.committed_branches[nid]) for nid in dag.topo_order]
                    merge_res = wt_mgr.merge_topologically(
                        run_id=run_id,
                        base_ref=base_ref,
                        ordered_nodes=ordered,
                        regression_cmds=regression_cmds,
                        cmd_timeout_seconds=cfg.routing_cfg.verifier.verify_command_timeout_seconds,
                    )
                    merge_info = {
                        "integration_branch": merge_res.integration_branch,
                        "merged_nodes": list(merge_res.merged_nodes),
                        "regression_passed": merge_res.regression_passed,
                    }

                report = generate_roi_report(db_path, run_id=run_id)
                return json.dumps(
                    {
                        "ok": res.status == "SUCCESS" and (merge_info is None or merge_info["regression_passed"]),
                        "run_id": res.run_id,
                        "status": res.status,
                        "total_cost_usd": format(res.total_cost_usd, "f"),
                        "baseline_frontier_cost_usd": format(res.baseline_frontier_cost_usd, "f"),
                        "ledger_reconciled": report.ledger_reconciled,
                        "saved_vs_frontier_pct": str(report.saved_vs_frontier_pct),
                        "nodes": {
                            nid: {
                                "status": nr.status,
                                "final_model_id": nr.final_model_id,
                                "attempts": nr.attempts,
                                "escalations": nr.escalations,
                                "cost_usd": format(nr.cost_usd, "f"),
                            }
                            for nid, nr in res.node_results.items()
                        },
                        "merge": merge_info,
                        "report_markdown": report.to_markdown(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            finally:
                memory.close()
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2)

    def handle_report(self, args: dict[str, Any], **_kw: Any) -> str:
        try:
            cfg, _reg, _external, slots, home = self._build_env()
            db_path = self._db_path(cfg, home)
            if not db_path.is_file():
                return json.dumps(
                    {
                        "ok": True,
                        "runs_count": 0,
                        "message": "No hermes-router runs recorded yet.",
                        "auxiliary_slots": slots,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            run_id = str(args.get("run_id") or "").strip() or None
            task_type = str(args.get("task_type") or "").strip() or None
            report = generate_roi_report(db_path, run_id=run_id)
            rows = [
                r
                for r in report.by_model_and_task
                if task_type is None or r.task_type == task_type
            ]
            return json.dumps(
                {
                    "ok": True,
                    "report": report.to_dict(),
                    "report_markdown": report.to_markdown(),
                    "model_stats": [
                        {
                            "task_type": r.task_type,
                            "model_id": r.model_id,
                            "tier": r.tier,
                            "total_attempts": r.attempts,
                            "pass_count": r.pass_count,
                            "pass_rate_pct": str(r.pass_rate_pct),
                            "first_pass_rate_pct": str(r.first_pass_rate_pct) if r.first_pass_rate_pct is not None else None,
                            "avg_cost_usd": format(r.avg_cost_usd, "f"),
                            "avg_latency_ms": str(r.avg_latency_ms),
                        }
                        for r in rows
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2)

    def handle_slash_command(self, raw_args: str) -> str:
        tokens = (raw_args or "").strip().split()
        sub = tokens[0].lower() if tokens else "status"
        if sub in {"status", "tiers"}:
            cfg, _reg, external_models, slots, home = self._build_env()
            lines = [
                "### Hermes Router Status",
                f"- Mode: `{'external models.toml' if external_models else 'Hermes Auxiliary Models UI'}`",
                f"- Budget: run `${cfg.routing_cfg.budget.default_run_budget_usd}` / node `${cfg.routing_cfg.budget.default_node_budget_usd}` | max_parallel `{cfg.routing_cfg.routing.max_parallel_nodes}`",
                f"- Gate C: independent_review=`{cfg.routing_cfg.verifier.enable_independent_llm_review}`, distinct_reviewer=`{cfg.routing_cfg.verifier.require_distinct_reviewer_model}`",
                f"- Empirical floor: pass_rate >= `{cfg.routing_cfg.routing.pass_rate_floor}` (min_samples=`{cfg.routing_cfg.routing.min_samples_for_empirical}`)",
                f"- SQLite ledger: `{self._db_path(cfg, home)}`",
            ]
            if slots:
                lines.append("\n**Configured Auxiliary Model Slots (Models → Auxiliary Models):**")
                for key, info in slots.items():
                    lines.append(
                        f"- `{key}` ({info['tier']}): provider=`{info['provider']}`, model=`{info['model']}` ({info['pricing_source']})"
                    )
            return "\n".join(lines)
        if sub == "report":
            run_id = tokens[1] if len(tokens) > 1 else None
            cfg, _reg, _ext, _slots, home = self._build_env()
            db_path = self._db_path(cfg, home)
            if not db_path.is_file():
                return "No hermes-router runs recorded yet. Run a multi-file task via `router_dispatch` first."
            return generate_roi_report(db_path, run_id=run_id).to_markdown()
        return "Usage: `/router [status|tiers|report [run_id]]`"

    def build_system_prompt_section(self, _session_info: Mapping[str, Any] | None = None) -> str:
        try:
            cfg, _reg, _ext, slots, home = self._build_env()
            slot_bits = ", ".join(
                f"{info['tier']}={info['model']}" for info in slots.values()
            ) or "external models.toml"
            lines = [
                "## Hermes Router Policy",
                (
                    "Tier L0 Anchor: buy judgment with frontier/pro models, throughput with cheap models, "
                    "and write deterministic scripts before calling LLMs for fixed rules. "
                    "Default to NOT executing medium/large mismatched work (bulk loops, long boilerplate, "
                    "or high-risk overreach); propose a role-aligned split first (exempt trivial 1-turn tasks). "
                    "Verify live /models pricing on new providers; alert at 3x daily baseline, hard-stop at 5x."
                ),
                (
                    f"Single-file/small edits (<{cfg.routing_cfg.gatekeeper.min_files_for_dag} files): work directly. "
                    "Multi-file parallel work or cross-model review: call `router_plan_check` then `router_dispatch`."
                ),
                f"Active slots: {slot_bits}. Run budget cap: ${cfg.routing_cfg.budget.default_run_budget_usd}.",
            ]
            db_path = self._db_path(cfg, home)
            if db_path.is_file():
                rep = generate_roi_report(db_path)
                floor_pct = cfg.routing_cfg.routing.pass_rate_floor * Decimal("100")
                min_n = cfg.routing_cfg.routing.min_samples_for_empirical
                weak = [
                    f"{r.model_id}({r.task_type}:{r.pass_rate_pct}%,n={r.attempts})"
                    for r in rep.by_model_and_task
                    if r.attempts >= min_n and r.pass_rate_pct < floor_pct
                ]
                if weak:
                    lines.append(f"Empirical alerts (below {floor_pct:.0f}%): " + ", ".join(weak[:4]))
            return "\n".join(lines)
        except Exception as exc:
            logger.debug("hermes-router system prompt section skipped: %s", exc)
            return ""

    def setup_cli(self, parser: Any) -> None:
        sub = parser.add_subparsers(dest="router_action")
        sub.add_parser("status", help="Show active hermes-router tiers and policy")
        rep = sub.add_parser("report", help="Print reconciled Decimal ROI Markdown report")
        rep.add_argument("--run-id", default=None, help="Optional run_id filter")

    def handle_cli(self, args: Any) -> None:
        action = getattr(args, "router_action", None) or "status"
        if action == "report":
            run_id = getattr(args, "run_id", None)
            print(self.handle_slash_command(f"report {run_id}" if run_id else "report"))
            return
        print(self.handle_slash_command("status"))


def register(ctx: Any) -> HermesRouterPluginRuntime:
    """Hermes Plugin entry point invoked by ``PluginManager``."""
    runtime = HermesRouterPluginRuntime(ctx)

    for slot in AUXILIARY_SLOTS:
        ctx.register_auxiliary_task(
            slot.slot_key,
            display_name=slot.display_name,
            description=slot.description,
            defaults={"provider": "auto", "model": "", "timeout": 90},
        )

    ctx.register_tool(
        name="router_plan_check",
        toolset="hermes_router",
        schema=ROUTER_PLAN_CHECK_SCHEMA,
        handler=runtime.handle_plan_check,
        description="Validate a multi-model DAG plan, Gatekeeper mode, and active Hermes Router slots.",
        emoji="🧭",
    )
    ctx.register_tool(
        name="router_dispatch",
        toolset="hermes_router",
        schema=ROUTER_DISPATCH_SCHEMA,
        handler=runtime.handle_dispatch,
        description="Execute a multi-model DAG across isolated Git worktrees with 3-gate verification and ROI reporting.",
        emoji="🔀",
    )
    ctx.register_tool(
        name="router_report",
        toolset="hermes_router",
        schema=ROUTER_REPORT_SCHEMA,
        handler=runtime.handle_report,
        description="Inspect hermes-router empirical model stats and reconciled Decimal ROI reports.",
        emoji="📊",
    )

    ctx.register_command(
        name="router",
        handler=runtime.handle_slash_command,
        description="Inspect hermes-router auxiliary model slots, policy settings, or ROI report",
        args_hint="[status|tiers|report [run_id]]",
    )
    ctx.register_cli_command(
        name="router",
        help="Inspect hermes-router tiers, routing policy, and ROI reports",
        setup_fn=runtime.setup_cli,
        handler_fn=runtime.handle_cli,
        description="Operator CLI for the hermes-router multi-model DAG routing plugin.",
    )
    ctx.register_system_prompt_section(
        id="hermes-router-policy",
        content=runtime.build_system_prompt_section,
        position="after_memory",
        max_chars=900,
    )
    return runtime
