# hermes-router

[![Tests](https://github.com/fitzzzz-z/hermes-router/actions/workflows/tests.yml/badge.svg)](https://github.com/fitzzzz-z/hermes-router/actions/workflows/tests.yml)

A zero-dependency, configuration-driven **multi-model task router & parallel DAG dispatcher** with a **Hermes-compatible two-tier memory layer** (`SOUL / USER / MEMORY` frozen snapshots + SQLite WAL/FTS5 + empirical routing ledger).

Built to solve one practical problem: **manage multiple LLM providers through a single entry point**, route small tasks directly without orchestration overhead, split large multi-file coding tasks into isolated parallel Git worktrees by model capability and price, verify outputs through a 3-gate hybrid verifier, and feed real pass-rate & rework costs back into future routing decisions.

---

## Key Properties

- **Zero external Python dependencies**: Runs on Python 3.11+ standard library (`tomllib`, `sqlite3` WAL + FTS5, `asyncio`, `urllib`, `decimal`) — no LangGraph/CrewAI/Redis/Docker required.
- **Zero hardcoded models or prices**: Tiers, capability traits, per-1M `Decimal` token pricing (including `cached_input_per_1m`), thresholds, budgets, retry/escalation caps, and snapshot character budgets live in external TOML configs.
- **Isolated Git Worktree parallelism**: Static DAG validator rejects cycles and overlapping parallel `write_scope` paths before execution; each node runs in its own worktree and merges topologically into `router/<run_id>` without touching `main`.
- **3-Gate Hybrid Verification**:
  1. **Gate A**: `write_scope` diff audit + `SecretScrubber` leak scan.
  2. **Gate B**: Deterministic test/lint commands (`PYTHONDONTWRITEBYTECODE=1`).
  3. **Gate C**: Independent semantic LLM review enforcing a distinct reviewer model (no self-review).
- **Automatic Escalation & Budget Locks**: Failed nodes retry once at the same tier with failure feedback, then escalate up the configured `tier_order`; concurrent budget reservations enforce hard per-node and per-run `Decimal` caps.
- **Hermes-Compatible Memory Layer**:
  - **Hot tier**: Character-bounded `SOUL.md` / `USER.md` / `MEMORY.md` frozen once per run to preserve Prompt Cache hits.
  - **Cold tier**: SQLite WAL + FTS5 full-text recall + per-`(model_id, task_type)` empirical pass-rate stats, guarded by mandatory `SecretScrubber` redaction.
  - **Thin Hermes Adapter** (`hermes_router/adapters/hermes.py`): Bridges `NousResearch/hermes-agent` `MemoryProvider` lifecycle hooks and `delegate_task` routing.

---

## Quickstart

### 1. Create an isolated Python 3.11+ environment

```bash
python3.12 -m venv --without-pip .venv
```

### 2. Prepare local configs & secrets (never committed)

```bash
cp config/models.example.toml config/models.toml
cp config/routing.example.toml config/routing.toml
cp .env.example .env && chmod 600 .env
```

Edit `config/models.toml` with your OpenAI-compatible endpoints (OpenRouter, LiteLLM, official compatible endpoints, or local Ollama), model names, traits, and `Decimal` pricing.

### 3. Validate configs & DAG plans

```bash
.venv/bin/python -m hermes_router.cli validate-config \
  --models config/models.toml \
  --routing config/routing.toml

.venv/bin/python -m hermes_router.cli plan-check \
  --models config/models.toml \
  --routing config/routing.toml \
  --dag path/to/dag.json
```

### 4. Execute a DAG in isolated Git worktrees & inspect ROI

```bash
.venv/bin/python -m hermes_router.cli run \
  --models config/models.toml \
  --routing config/routing.toml \
  --env-file .env \
  --repo /path/to/target-git-repo \
  --dag path/to/dag.json \
  --regression-cmd "python3 -m unittest discover -s tests"

# Reconciled Decimal ROI & empirical performance report
.venv/bin/python -m hermes_router.cli report \
  --models config/models.toml \
  --routing config/routing.toml \
  --format markdown

# Query cross-session FTS5 memory
.venv/bin/python -m hermes_router.cli memory-search \
  --models config/models.toml \
  --routing config/routing.toml \
  --query "escalation billing"
```

---

## Integrating with Hermes Agent

### Option A: Native Hermes Plugin (Recommended — Frontend UI + Host Credentials)

`hermes-router` ships with a native Hermes Agent Plugin v2 manifest (`plugin.yaml` + root `__init__.py` + `hermes_router/hermes_plugin.py`):

```bash
hermes plugins install https://github.com/fitzzzz-z/hermes-router
```

Or copy/clone this repository directly into `~/.hermes/plugins/hermes-router` and enable it in **Hermes Desktop → Plugins**.

Once enabled, Hermes Desktop automatically exposes:
1. **Models → Auxiliary Models** — 4 model dropdown slots (reusing your already authenticated Hermes providers, no duplicate API keys needed):
   - `router_cheap_worker` (*Router: Cheap Worker*)
   - `router_mid_worker` (*Router: Mid Worker*)
   - `router_frontier_worker` (*Router: Frontier Worker*)
   - `router_reviewer` (*Router: Independent Reviewer*)
2. **Plugins → Hermes Router → Settings** — visual form generated from `plugin.yaml` `config_schema` (`run_budget_usd`, `default_node_budget_usd`, `max_parallel_nodes`, `min_files_for_dag`, `require_distinct_reviewer`, `pass_rate_floor`, etc., plus optional `models_config_path` / `routing_config_path` overrides).
3. **Agent Tools & Slash Command**:
   - Tools: `router_plan_check`, `router_dispatch`, `router_report`
   - Chat command: `/router status`, `/router tiers`, `/router report [run_id]`
   - CLI: `hermes router status`, `hermes router report`

Pricing & context limits for models selected in Auxiliary Models are automatically resolved from Hermes's `models_dev_cache.json` (with safe tier defaults when offline).

### Option B: Python Library Bridge

`hermes_router.adapters.hermes` also provides two zero-framework bridge classes for custom integrations:

```python
from hermes_router.config import load_app_config
from hermes_router.models import ModelRegistry
from hermes_router.memory import SQLiteMemoryProvider
from hermes_router.router import CostRouter
from hermes_router.adapters.hermes import HermesMemoryBridge, HermesDelegateBridge

cfg = load_app_config("config/models.toml", "config/routing.toml")
reg = ModelRegistry(cfg.models_cfg)
mem = SQLiteMemoryProvider("state/router.sqlite", cfg.routing_cfg.memory)
router = CostRouter(reg, cfg, mem)

memory_bridge = HermesMemoryBridge(mem, reg, router)
snapshot_info = memory_bridge.initialize()           # Frozen Prompt-Cache prefix
recalled_xml = memory_bridge.prefetch_all("auth refactor", task_type="code_edit")
dynamic_routes = memory_bridge.export_model_routes() # Named routes with empirical stats
```

---

## Verification & Offline Demo

Run the entire offline test suite (unit tests + local HTTP gateway fault injection + real temporary Git worktree E2E arena + ROI reconciliation + Hermes adapter + pre-push hygiene check):

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/demo_m1_offline.py
```

---

## Security & Operational Guardrails

- Secrets are read strictly from environment variables or a `0600` owner-only `.env` file and scrubbed before any SQLite, memory, or error-log write.
- Target repositories are never modified on their checked-out default branch; verified commits merge into `router/<run_id>` for review.
- `config/models.toml`, `config/routing.toml`, `.env*`, `state/*.sqlite*`, `memories/local/`, and `.worktrees/` are excluded via `.gitignore`.
