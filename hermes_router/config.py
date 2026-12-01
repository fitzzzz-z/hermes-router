"""Configuration loader and schema validation using Python 3.11+ stdlib tomllib."""
from __future__ import annotations

import os
import stat
import tomllib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when TOML configuration is missing required keys or violates schema."""


def _dec(val: Any, field_name: str) -> Decimal:
    try:
        d = Decimal(str(val))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid Decimal for {field_name}: {val!r}") from exc
    if d.is_nan() or d.is_infinite():
        raise ConfigError(f"Non-finite Decimal for {field_name}: {val!r}")
    return d


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    api_key_env: str
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class PricingSpec:
    input_per_1m: Decimal
    cached_input_per_1m: Decimal
    output_per_1m: Decimal


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    provider: str
    model_name: str
    tier: str
    traits: frozenset[str]
    prior_pass_rate: Decimal
    max_context_tokens: int
    max_output_tokens: int
    max_concurrency: int
    timeout_seconds: int
    pricing: PricingSpec
    fallback_models: tuple[str, ...] = ()
    enabled: bool = True


@dataclass(frozen=True)
class StorageConfig:
    sqlite_path: str
    worktree_root: str
    keep_failed_worktrees: bool


@dataclass(frozen=True)
class GatekeeperConfig:
    min_files_for_dag: int
    min_prompt_chars_for_dag: int
    min_estimated_subtasks_for_dag: int
    default_mode: str
    planner_required_traits: tuple[str, ...]
    planner_min_tier: str


@dataclass(frozen=True)
class RoutingPolicyConfig:
    min_samples_for_empirical: int
    prior_weight_samples: int
    pass_rate_floor: Decimal
    max_parallel_nodes: int


@dataclass(frozen=True)
class EscalationConfig:
    max_same_tier_retries: int
    max_tier_escalations: int
    max_escalation_tier: str


@dataclass(frozen=True)
class BudgetConfig:
    default_run_budget_usd: Decimal
    default_node_budget_usd: Decimal
    baseline_tier_for_roi: str


@dataclass(frozen=True)
class VerifierConfig:
    enable_scope_check: bool
    enable_secret_scan: bool
    enable_independent_llm_review: bool
    require_distinct_reviewer_model: bool
    reviewer_required_traits: tuple[str, ...]
    reviewer_min_tier: str
    verify_command_timeout_seconds: int


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool
    snapshot_dir: str
    soul_max_chars: int
    user_max_chars: int
    memory_max_chars: int
    prefetch_top_k: int
    prefetch_max_chars: int
    scrub_secrets_on_write: bool


@dataclass(frozen=True)
class ModelsConfig:
    schema_version: str
    tier_order: tuple[str, ...]
    providers: dict[str, ProviderSpec]
    models: dict[str, ModelSpec]


@dataclass(frozen=True)
class RoutingConfig:
    schema_version: str
    storage: StorageConfig
    gatekeeper: GatekeeperConfig
    routing: RoutingPolicyConfig
    escalation: EscalationConfig
    budget: BudgetConfig
    verifier: VerifierConfig
    memory: MemoryConfig


@dataclass(frozen=True)
class AppConfig:
    models_cfg: ModelsConfig
    routing_cfg: RoutingConfig


def load_models_config(path: str | Path) -> ModelsConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    schema = raw.get("schema", {})
    tier_order = tuple(schema.get("tier_order", ()))
    if not tier_order or len(set(tier_order)) != len(tier_order):
        raise ConfigError("schema.tier_order must be a non-empty list of unique tier names")

    providers_raw = raw.get("providers", {})
    if not providers_raw:
        raise ConfigError("At least one [providers.<name>] entry is required")
    providers: dict[str, ProviderSpec] = {}
    for pname, pcfg in providers_raw.items():
        base_url = str(pcfg.get("base_url", "")).strip()
        if not base_url:
            raise ConfigError(f"Provider {pname!r} missing base_url")
        providers[pname] = ProviderSpec(
            name=pname,
            base_url=base_url.rstrip("/"),
            api_key_env=str(pcfg.get("api_key_env", "")).strip(),
            extra_headers={str(k): str(v) for k, v in pcfg.get("extra_headers", {}).items()},
        )

    models_raw = raw.get("models", {})
    if not models_raw:
        raise ConfigError("At least one [models.<id>] entry is required")
    models: dict[str, ModelSpec] = {}
    for mid, mcfg in models_raw.items():
        prov = str(mcfg.get("provider", ""))
        if prov not in providers:
            raise ConfigError(f"Model {mid!r} references unknown provider {prov!r}")
        tier = str(mcfg.get("tier", ""))
        if tier not in tier_order:
            raise ConfigError(f"Model {mid!r} references unknown tier {tier!r}")
        prior = _dec(mcfg.get("prior_pass_rate"), f"models.{mid}.prior_pass_rate")
        if not (Decimal("0") < prior <= Decimal("1")):
            raise ConfigError(f"models.{mid}.prior_pass_rate must be in (0, 1], got {prior}")
        pricing_raw = mcfg.get("pricing")
        if not isinstance(pricing_raw, dict):
            raise ConfigError(f"models.{mid}.pricing table is required")
        pricing = PricingSpec(
            input_per_1m=_dec(pricing_raw.get("input_per_1m"), f"models.{mid}.pricing.input_per_1m"),
            cached_input_per_1m=_dec(
                pricing_raw.get("cached_input_per_1m"), f"models.{mid}.pricing.cached_input_per_1m"
            ),
            output_per_1m=_dec(pricing_raw.get("output_per_1m"), f"models.{mid}.pricing.output_per_1m"),
        )
        for pname_k, pval in (
            ("input_per_1m", pricing.input_per_1m),
            ("cached_input_per_1m", pricing.cached_input_per_1m),
            ("output_per_1m", pricing.output_per_1m),
        ):
            if pval < Decimal("0"):
                raise ConfigError(f"models.{mid}.pricing.{pname_k} must be >= 0")

        max_ctx = int(mcfg.get("max_context_tokens", 0))
        max_out = int(mcfg.get("max_output_tokens", 0))
        max_conc = int(mcfg.get("max_concurrency", 1))
        timeout = int(mcfg.get("timeout_seconds", 60))
        if max_ctx <= 0 or max_out <= 0 or max_conc <= 0 or timeout <= 0:
            raise ConfigError(f"models.{mid} numeric limits must be > 0")

        traits = frozenset(str(t) for t in mcfg.get("traits", ()))
        if not traits:
            raise ConfigError(f"models.{mid}.traits must be non-empty")

        models[mid] = ModelSpec(
            model_id=mid,
            provider=prov,
            model_name=str(mcfg.get("model_name", "")).strip() or mid,
            tier=tier,
            traits=traits,
            prior_pass_rate=prior,
            max_context_tokens=max_ctx,
            max_output_tokens=max_out,
            max_concurrency=max_conc,
            timeout_seconds=timeout,
            pricing=pricing,
            fallback_models=tuple(str(x) for x in mcfg.get("fallback_models", ())),
            enabled=bool(mcfg.get("enabled", True)),
        )

    for mid, spec in models.items():
        for fb in spec.fallback_models:
            if fb not in models:
                raise ConfigError(f"Model {mid!r} references unknown fallback model {fb!r}")
            if fb == mid:
                raise ConfigError(f"Model {mid!r} cannot list itself as fallback")

    return ModelsConfig(
        schema_version=str(schema.get("version", "1.0")),
        tier_order=tier_order,
        providers=providers,
        models=models,
    )


def load_routing_config(path: str | Path, models_cfg: ModelsConfig) -> RoutingConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    tiers = set(models_cfg.tier_order)

    def _require_tier(val: str, name: str) -> str:
        if val not in tiers:
            raise ConfigError(f"{name} references unknown tier {val!r}; valid={models_cfg.tier_order}")
        return val

    st = raw.get("storage", {})
    gk = raw.get("gatekeeper", {})
    rt = raw.get("routing", {})
    es = raw.get("escalation", {})
    bg = raw.get("budget", {})
    vf = raw.get("verifier", {})
    mm = raw.get("memory", {})

    mode = str(gk.get("default_mode", "auto"))
    if mode not in ("auto", "direct", "dag"):
        raise ConfigError(f"gatekeeper.default_mode must be auto|direct|dag, got {mode!r}")

    pass_floor = _dec(rt.get("pass_rate_floor", "0.25"), "routing.pass_rate_floor")
    if not (Decimal("0") < pass_floor <= Decimal("1")):
        raise ConfigError(f"routing.pass_rate_floor must be in (0, 1], got {pass_floor}")

    run_budget = _dec(bg.get("default_run_budget_usd", "2.00"), "budget.default_run_budget_usd")
    node_budget = _dec(bg.get("default_node_budget_usd", "0.50"), "budget.default_node_budget_usd")
    if run_budget <= Decimal("0") or node_budget <= Decimal("0"):
        raise ConfigError("Budget limits must be > 0")

    max_parallel = int(rt.get("max_parallel_nodes", 3))
    if max_parallel <= 0:
        raise ConfigError("routing.max_parallel_nodes must be > 0")

    return RoutingConfig(
        schema_version=str(raw.get("schema", {}).get("version", "1.0")),
        storage=StorageConfig(
            sqlite_path=str(st.get("sqlite_path", "state/router.sqlite")),
            worktree_root=str(st.get("worktree_root", ".worktrees")),
            keep_failed_worktrees=bool(st.get("keep_failed_worktrees", True)),
        ),
        gatekeeper=GatekeeperConfig(
            min_files_for_dag=int(gk.get("min_files_for_dag", 3)),
            min_prompt_chars_for_dag=int(gk.get("min_prompt_chars_for_dag", 400)),
            min_estimated_subtasks_for_dag=int(gk.get("min_estimated_subtasks_for_dag", 2)),
            default_mode=mode,
            planner_required_traits=tuple(str(x) for x in gk.get("planner_required_traits", ("planning",))),
            planner_min_tier=_require_tier(str(gk.get("planner_min_tier", "")), "gatekeeper.planner_min_tier"),
        ),
        routing=RoutingPolicyConfig(
            min_samples_for_empirical=int(rt.get("min_samples_for_empirical", 5)),
            prior_weight_samples=int(rt.get("prior_weight_samples", 3)),
            pass_rate_floor=pass_floor,
            max_parallel_nodes=max_parallel,
        ),
        escalation=EscalationConfig(
            max_same_tier_retries=int(es.get("max_same_tier_retries", 1)),
            max_tier_escalations=int(es.get("max_tier_escalations", 2)),
            max_escalation_tier=_require_tier(
                str(es.get("max_escalation_tier", "")), "escalation.max_escalation_tier"
            ),
        ),
        budget=BudgetConfig(
            default_run_budget_usd=run_budget,
            default_node_budget_usd=node_budget,
            baseline_tier_for_roi=_require_tier(
                str(bg.get("baseline_tier_for_roi", "")), "budget.baseline_tier_for_roi"
            ),
        ),
        verifier=VerifierConfig(
            enable_scope_check=bool(vf.get("enable_scope_check", True)),
            enable_secret_scan=bool(vf.get("enable_secret_scan", True)),
            enable_independent_llm_review=bool(vf.get("enable_independent_llm_review", True)),
            require_distinct_reviewer_model=bool(vf.get("require_distinct_reviewer_model", True)),
            reviewer_required_traits=tuple(str(x) for x in vf.get("reviewer_required_traits", ("code_review",))),
            reviewer_min_tier=_require_tier(
                str(vf.get("reviewer_min_tier", "")), "verifier.reviewer_min_tier"
            ),
            verify_command_timeout_seconds=int(vf.get("verify_command_timeout_seconds", 120)),
        ),
        memory=MemoryConfig(
            enabled=bool(mm.get("enabled", True)),
            snapshot_dir=str(mm.get("snapshot_dir", "memories/local")),
            soul_max_chars=int(mm.get("soul_max_chars", 1600)),
            user_max_chars=int(mm.get("user_max_chars", 1400)),
            memory_max_chars=int(mm.get("memory_max_chars", 2400)),
            prefetch_top_k=int(mm.get("prefetch_top_k", 5)),
            prefetch_max_chars=int(mm.get("prefetch_max_chars", 2000)),
            scrub_secrets_on_write=bool(mm.get("scrub_secrets_on_write", True)),
        ),
    )


def load_app_config(models_path: str | Path, routing_path: str | Path) -> AppConfig:
    m_cfg = load_models_config(models_path)
    r_cfg = load_routing_config(routing_path, m_cfg)
    return AppConfig(models_cfg=m_cfg, routing_cfg=r_cfg)


def load_env_file_strict(env_path: str | Path) -> dict[str, str]:
    """Load KEY=VALUE secrets from a local 0600 file owned by current user (POSIX check skipped on Windows)."""
    p = Path(env_path)
    if not p.is_file():
        raise ConfigError(f"Env file not found: {p}")
    if os.name != "nt":
        st = p.stat()
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ConfigError(f"Env file {p} is not owned by current user")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise ConfigError(f"Env file {p} permissions too open (must be 0600)")
    loaded: dict[str, str] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        loaded[k.strip()] = v.strip().strip("'\"")
    return loaded
