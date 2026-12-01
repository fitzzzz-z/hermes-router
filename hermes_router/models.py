"""ModelRegistry, tier ordering, and exact Decimal billing calculations."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable

from .config import ModelSpec, ModelsConfig, ProviderSpec

ONE_MILLION = Decimal("1000000")
COST_QUANT = Decimal("0.00000001")


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        if self.input_tokens < 0 or self.output_tokens < 0 or self.cached_tokens < 0:
            raise ValueError("Token counts must be non-negative")
        if self.cached_tokens > self.input_tokens:
            raise ValueError("cached_tokens cannot exceed input_tokens")


def compute_cost_usd(spec: ModelSpec, usage: TokenUsage) -> Decimal:
    """Compute exact USD cost with Decimal arithmetic (no float drift)."""
    uncached_input = usage.input_tokens - usage.cached_tokens
    raw = (
        Decimal(uncached_input) * spec.pricing.input_per_1m
        + Decimal(usage.cached_tokens) * spec.pricing.cached_input_per_1m
        + Decimal(usage.output_tokens) * spec.pricing.output_per_1m
    ) / ONE_MILLION
    return raw.quantize(COST_QUANT, rounding=ROUND_HALF_UP)


def estimate_unit_cost_usd(
    spec: ModelSpec,
    est_input_tokens: int,
    est_output_tokens: int,
    est_cached_tokens: int = 0,
) -> Decimal:
    return compute_cost_usd(
        spec,
        TokenUsage(
            input_tokens=est_input_tokens,
            output_tokens=est_output_tokens,
            cached_tokens=min(est_cached_tokens, est_input_tokens),
        ),
    )


class ModelRegistry:
    """Read-only registry backed by declarative ModelsConfig."""

    def __init__(self, cfg: ModelsConfig) -> None:
        self._cfg = cfg
        self._tier_rank = {tier: idx for idx, tier in enumerate(cfg.tier_order)}

    @property
    def tier_order(self) -> tuple[str, ...]:
        return self._cfg.tier_order

    def tier_rank(self, tier: str) -> int:
        if tier not in self._tier_rank:
            raise KeyError(f"Unknown tier: {tier!r}")
        return self._tier_rank[tier]

    def next_tier(self, tier: str, max_tier: str | None = None) -> str | None:
        idx = self.tier_rank(tier)
        limit_idx = self.tier_rank(max_tier) if max_tier else len(self._cfg.tier_order) - 1
        if idx + 1 > limit_idx or idx + 1 >= len(self._cfg.tier_order):
            return None
        return self._cfg.tier_order[idx + 1]

    def get(self, model_id: str) -> ModelSpec:
        return self._cfg.models[model_id]

    def get_provider(self, provider_name: str) -> ProviderSpec:
        return self._cfg.providers[provider_name]

    def enabled_models(self) -> list[ModelSpec]:
        return [m for m in self._cfg.models.values() if m.enabled]

    def filter_candidates(
        self,
        required_traits: Iterable[str],
        min_tier: str,
        min_context_tokens: int = 0,
        exclude_ids: Iterable[str] = (),
        exact_tier: str | None = None,
    ) -> list[ModelSpec]:
        req = frozenset(required_traits)
        min_rank = self.tier_rank(min_tier)
        excluded = set(exclude_ids)
        out: list[ModelSpec] = []
        for spec in self.enabled_models():
            if spec.model_id in excluded:
                continue
            if exact_tier is not None:
                if spec.tier != exact_tier:
                    continue
            elif self.tier_rank(spec.tier) < min_rank:
                continue
            if not req.issubset(spec.traits):
                continue
            if spec.max_context_tokens < min_context_tokens:
                continue
            out.append(spec)
        return out

    def baseline_model_for_tier(self, tier: str) -> ModelSpec:
        """Pick the canonical (lowest-cost enabled) model in the ROI baseline tier."""
        cands = [m for m in self.enabled_models() if m.tier == tier]
        if not cands:
            raise ValueError(f"No enabled models available in baseline tier {tier!r}")
        return min(
            cands,
            key=lambda m: (m.pricing.input_per_1m + m.pricing.output_per_1m, m.model_id),
        )
