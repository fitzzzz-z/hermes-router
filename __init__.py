"""Hermes Agent native plugin entrypoint for hermes-router."""
from __future__ import annotations

import sys
from pathlib import Path

_PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

from hermes_router.hermes_plugin import register

__all__ = ["register"]
