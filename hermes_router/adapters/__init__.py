"""External ecosystem adapters (NousResearch/hermes-agent bridge)."""
from .hermes import DelegateRequest, DelegateSummary, HermesDelegateBridge, HermesMemoryBridge

__all__ = [
    "DelegateRequest",
    "DelegateSummary",
    "HermesDelegateBridge",
    "HermesMemoryBridge",
]
