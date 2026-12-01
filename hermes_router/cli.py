"""Zero-dependency CLI entrypoint for hermes-router."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .config import load_app_config, load_env_file_strict
from .gatekeeper import Gatekeeper, TaskRequest
from .gateway import OpenAICompatGateway
from .memory import SQLiteMemoryProvider
from .models import ModelRegistry
from .planner import validate_and_build_dag
from .report import generate_roi_report
from .router import CostRouter, DAGOrchestrator
from .verifier import HybridVerifier, WorktreeNodeExecutor
from .worktree import WorktreeManager


def _cmd_validate_config(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    reg = ModelRegistry(cfg.models_cfg)
    print(
        json.dumps(
            {
                "status": "OK",
                "tiers": list(reg.tier_order),
                "enabled_models": [m.model_id for m in reg.enabled_models()],
                "sqlite_path": cfg.routing_cfg.storage.sqlite_path,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_plan_check(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    reg = ModelRegistry(cfg.models_cfg)
    raw = Path(args.dag).read_text(encoding="utf-8")
    dag = validate_and_build_dag(raw, reg, cfg.routing_cfg.budget.default_node_budget_usd)
    gk = Gatekeeper(cfg.routing_cfg.gatekeeper)
    all_files = sorted({p for n in dag.nodes.values() for p in n.write_scope})
    decision = gk.evaluate(
        TaskRequest(
            prompt=" ".join(n.prompt for n in dag.nodes.values()),
            target_files=tuple(all_files),
            estimated_subtasks=len(dag.nodes),
        )
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "gatekeeper_mode": decision.mode,
                "gatekeeper_reasons": list(decision.reasons),
                "node_count": len(dag.nodes),
                "waves": [list(w) for w in dag.waves],
                "topo_order": list(dag.topo_order),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    reg = ModelRegistry(cfg.models_cfg)
    env_map = load_env_file_strict(args.env_file) if args.env_file else {}
    dag = validate_and_build_dag(
        Path(args.dag).read_text(encoding="utf-8"),
        reg,
        cfg.routing_cfg.budget.default_node_budget_usd,
    )

    run_id = args.run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    budget = Decimal(args.budget) if args.budget else cfg.routing_cfg.budget.default_run_budget_usd
    base_dir = Path(args.routing).resolve().parent.parent
    db_path = Path(args.db) if args.db else (base_dir / cfg.routing_cfg.storage.sqlite_path)

    memory = SQLiteMemoryProvider(db_path, cfg.routing_cfg.memory, base_dir=base_dir)
    try:
        router = CostRouter(reg, cfg, memory)
        gateway = OpenAICompatGateway(reg, env_overrides=env_map)
        verifier = HybridVerifier(cfg, reg, router, gateway=gateway)
        wt_mgr = WorktreeManager(
            args.repo,
            worktree_root=cfg.routing_cfg.storage.worktree_root,
            keep_failed_worktrees=cfg.routing_cfg.storage.keep_failed_worktrees,
        )
        base_ref = wt_mgr.head_commit()
        executor = WorktreeNodeExecutor(wt_mgr, base_ref, gateway, verifier, reg, memory)
        orch = DAGOrchestrator(cfg, reg, router, memory, executor)

        res = asyncio.run(orch.execute_dag(run_id, str(wt_mgr.repo_path), dag, mode="dag", run_budget_usd=budget))

        merge_info = None
        if res.status == "SUCCESS":
            ordered = [(nid, executor.committed_branches[nid]) for nid in dag.topo_order]
            merge_res = wt_mgr.merge_topologically(
                run_id=run_id,
                base_ref=base_ref,
                ordered_nodes=ordered,
                regression_cmds=tuple(args.regression_cmd or ()),
                cmd_timeout_seconds=cfg.routing_cfg.verifier.verify_command_timeout_seconds,
            )
            merge_info = {
                "integration_branch": merge_res.integration_branch,
                "merged_nodes": list(merge_res.merged_nodes),
                "regression_passed": merge_res.regression_passed,
            }

        out = {
            "run_id": res.run_id,
            "status": res.status,
            "snapshot_prefix_sha256": res.snapshot_prefix_sha256,
            "total_cost_usd": format(res.total_cost_usd, "f"),
            "baseline_frontier_cost_usd": format(res.baseline_frontier_cost_usd, "f"),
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
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if (res.status == "SUCCESS" and (merge_info is None or merge_info["regression_passed"])) else 1
    finally:
        memory.close()


def _cmd_memory_search(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    base_dir = Path(args.routing).resolve().parent.parent
    db_path = Path(args.db) if args.db else (base_dir / cfg.routing_cfg.storage.sqlite_path)
    memory = SQLiteMemoryProvider(db_path, cfg.routing_cfg.memory, base_dir=base_dir)
    try:
        hits = memory.prefetch(args.query, task_type=args.task_type, limit=args.limit)
        print(
            json.dumps(
                [
                    {
                        "id": h.entry_id,
                        "kind": h.kind,
                        "task_type": h.task_type,
                        "source_run_id": h.source_run_id,
                        "content": h.content,
                    }
                    for h in hits
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    finally:
        memory.close()


def _cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    base_dir = Path(args.routing).resolve().parent.parent
    db_path = Path(args.db) if args.db else (base_dir / cfg.routing_cfg.storage.sqlite_path)
    memory = SQLiteMemoryProvider(db_path, cfg.routing_cfg.memory, base_dir=base_dir)
    try:
        stats = memory.get_model_stats(args.task_type)
        print(
            json.dumps(
                {
                    mid: {
                        "total_attempts": p.total_attempts,
                        "pass_count": p.pass_count,
                        "pass_rate": str(p.pass_rate),
                        "first_pass_rate": str(p.first_pass_rate),
                        "avg_cost_usd": str(p.avg_cost_usd),
                        "avg_latency_ms": str(p.avg_latency_ms),
                    }
                    for mid, p in sorted(stats.items())
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    finally:
        memory.close()


def _cmd_report(args: argparse.Namespace) -> int:
    cfg = load_app_config(args.models, args.routing)
    base_dir = Path(args.routing).resolve().parent.parent
    db_path = Path(args.db) if args.db else (base_dir / cfg.routing_cfg.storage.sqlite_path)
    rep = generate_roi_report(db_path, run_id=args.run_id)
    if args.format == "markdown":
        print(rep.to_markdown(), end="")
    else:
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0 if rep.ledger_reconciled else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hermes-router", description="Multi-model DAG router with Hermes memory")
    sub = p.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-config", help="Validate models.toml and routing.toml")
    p_val.add_argument("--models", required=True)
    p_val.add_argument("--routing", required=True)
    p_val.set_defaults(func=_cmd_validate_config)

    p_plan = sub.add_parser("plan-check", help="Validate DAG JSON for cycles and parallel write_scope conflicts")
    p_plan.add_argument("--models", required=True)
    p_plan.add_argument("--routing", required=True)
    p_plan.add_argument("--dag", required=True)
    p_plan.set_defaults(func=_cmd_plan_check)

    p_run = sub.add_parser("run", help="Execute validated DAG in isolated git worktrees and merge")
    p_run.add_argument("--models", required=True)
    p_run.add_argument("--routing", required=True)
    p_run.add_argument("--repo", required=True)
    p_run.add_argument("--dag", required=True)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--budget", default=None)
    p_run.add_argument("--db", default=None)
    p_run.add_argument("--env-file", default=None)
    p_run.add_argument("--regression-cmd", action="append", default=[])
    p_run.set_defaults(func=_cmd_run)

    p_mem = sub.add_parser("memory-search", help="Search Hermes SQLite FTS5 memory")
    p_mem.add_argument("--models", required=True)
    p_mem.add_argument("--routing", required=True)
    p_mem.add_argument("--db", default=None)
    p_mem.add_argument("--query", required=True)
    p_mem.add_argument("--task-type", default=None)
    p_mem.add_argument("--limit", type=int, default=5)
    p_mem.set_defaults(func=_cmd_memory_search)

    p_st = sub.add_parser("stats", help="Show empirical model stats by task_type")
    p_st.add_argument("--models", required=True)
    p_st.add_argument("--routing", required=True)
    p_st.add_argument("--db", default=None)
    p_st.add_argument("--task-type", required=True)
    p_st.set_defaults(func=_cmd_stats)

    p_rep = sub.add_parser("report", help="Generate reconciled Decimal ROI & model performance report")
    p_rep.add_argument("--models", required=True)
    p_rep.add_argument("--routing", required=True)
    p_rep.add_argument("--db", default=None)
    p_rep.add_argument("--run-id", default=None)
    p_rep.add_argument("--format", choices=("json", "markdown"), default="json")
    p_rep.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
