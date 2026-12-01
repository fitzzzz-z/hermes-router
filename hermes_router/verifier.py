"""Three-stage HybridVerifier (Gate A Scope/Secret -> Gate B Commands -> Gate C Independent Review)
and WorktreeNodeExecutor connecting DAGOrchestrator to Gateway + Git Worktrees.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import AppConfig
from .gateway import GatewayError, OpenAICompatGateway
from .memory import DispatchAttempt, MemoryProvider, SecretScrubber
from .models import ModelRegistry, TokenUsage, compute_cost_usd
from .planner import DAGNode, path_matches_scope
from .router import CostRouter, ExecutionContext, ExecutionOutcome, RoutingError
from .worktree import MergeConflictError, NodeWorktree, WorktreeError, WorktreeManager


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    outcome: str  # PASS | SCOPE_VIOLATION | VERIFY_FAIL
    gate: str  # ALL_PASS | A_SCOPE | A_SECRET | B_CMD | C_REVIEW
    summary: str
    issues: tuple[str, ...] = ()
    reviewer_model_id: str | None = None
    reviewer_usage: TokenUsage | None = None
    reviewer_cost_usd: Decimal = Decimal("0")
    reviewer_latency_ms: int = 0
    reviewer_call_ok: bool = True
    degraded_same_model: bool = False


class HybridVerifier:
    """Short-circuit 3-gate verifier enforcing scope, secret hygiene, deterministic tests, and independent review."""

    def __init__(
        self,
        app_cfg: AppConfig,
        registry: ModelRegistry,
        router: CostRouter,
        gateway: OpenAICompatGateway | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self._cfg = app_cfg.routing_cfg.verifier
        self._registry = registry
        self._router = router
        self._gateway = gateway
        self._scrubber = scrubber or SecretScrubber()

    def _run_cmd_sync(self, cmd: str, cwd: Path) -> tuple[int, str]:
        try:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd),
                text=True,
                capture_output=True,
                timeout=self._cfg.verify_command_timeout_seconds,
                env=env,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            scrubbed = self._scrubber.scrub(combined).text
            return proc.returncode, scrubbed[-1200:]
        except subprocess.TimeoutExpired:
            return 124, f"Command timed out after {self._cfg.verify_command_timeout_seconds}s: {cmd}"

    async def verify_node(
        self,
        node: DAGNode,
        wt: NodeWorktree,
        wt_mgr: WorktreeManager,
        author_model_id: str,
        snapshot_prefix: str = "",
    ) -> VerificationResult:
        changed = wt_mgr.changed_files(wt)
        diff = wt_mgr.diff_text(wt)

        # Gate A1: write_scope boundary audit
        if self._cfg.enable_scope_check:
            out_of_scope = [p for p in changed if not path_matches_scope(p, node.write_scope)]
            if out_of_scope:
                return VerificationResult(
                    passed=False,
                    outcome="SCOPE_VIOLATION",
                    gate="A_SCOPE",
                    summary=f"Out-of-scope files modified: {out_of_scope}; allowed={list(node.write_scope)}",
                    issues=tuple(f"out_of_scope:{p}" for p in out_of_scope),
                )

        # Gate A2: secret leak scan on diff
        if self._cfg.enable_secret_scan and diff:
            scrub_res = self._scrubber.scrub(diff)
            if scrub_res.redaction_count > 0:
                return VerificationResult(
                    passed=False,
                    outcome="SCOPE_VIOLATION",
                    gate="A_SECRET",
                    summary=(
                        f"Secret leak detected in diff: {scrub_res.redaction_count} match(es), "
                        f"rules={list(scrub_res.matched_rules)}"
                    ),
                    issues=tuple(f"secret_detected:{r}" for r in scrub_res.matched_rules),
                )

        # Gate B: deterministic verification commands
        cmd_logs: list[str] = []
        for cmd in node.verify_cmds:
            rc, log = await asyncio.to_thread(self._run_cmd_sync, cmd, wt.path)
            cmd_logs.append(f"$ {cmd} (rc={rc})\n{log}")
            if rc != 0:
                return VerificationResult(
                    passed=False,
                    outcome="VERIFY_FAIL",
                    gate="B_CMD",
                    summary=f"Deterministic check failed (rc={rc}): {cmd}\n{log[-600:]}",
                    issues=(f"cmd_failed:{cmd}:rc={rc}",),
                )

        # Gate C: independent semantic LLM review
        if self._cfg.enable_independent_llm_review and self._gateway is not None:
            exclude = (author_model_id,) if self._cfg.require_distinct_reviewer_model else ()
            degraded = False
            try:
                choice = self._router.select_model(
                    required_traits=self._cfg.reviewer_required_traits,
                    min_tier=self._cfg.reviewer_min_tier,
                    task_type="code_review",
                    est_input_tokens=max(1000, len(diff) // 4 + 800),
                    est_output_tokens=600,
                    exclude_ids=exclude,
                )
            except RoutingError:
                # Explicit degraded fallback if no distinct reviewer model exists in config
                degraded = True
                choice = self._router.select_model(
                    required_traits=self._cfg.reviewer_required_traits,
                    min_tier=self._cfg.reviewer_min_tier,
                    task_type="code_review",
                    est_input_tokens=max(1000, len(diff) // 4 + 800),
                    est_output_tokens=600,
                    exclude_ids=(),
                )

            review_sys = (
                (snapshot_prefix + "\n\n" if snapshot_prefix else "")
                + "You are an independent code verifier. Return STRICT JSON only: "
                + '{"verdict": "PASS" | "FAIL", "issues": ["..."]}.'
            )
            review_user = json.dumps(
                {
                    "role": "independent_code_review",
                    "node_id": node.node_id,
                    "title": node.title,
                    "acceptance_criteria": list(node.acceptance_criteria),
                    "changed_files": changed,
                    "deterministic_logs": cmd_logs,
                    "diff": diff[:16000],
                },
                ensure_ascii=False,
            )
            try:
                parsed, resp = await self._gateway.complete_json(
                    model_id=choice.model.model_id,
                    messages=[
                        {"role": "system", "content": review_sys},
                        {"role": "user", "content": review_user},
                    ],
                )
            except GatewayError as exc:
                return VerificationResult(
                    passed=False,
                    outcome="VERIFY_FAIL",
                    gate="C_REVIEW",
                    summary=f"Independent reviewer gateway failure: {exc}",
                    issues=(f"reviewer_error:{exc}",),
                    reviewer_model_id=choice.model.model_id,
                    reviewer_latency_ms=0,
                    reviewer_call_ok=False,
                    degraded_same_model=degraded,
                )

            actual_spec = self._registry.get(resp.model_id)
            rev_cost = compute_cost_usd(actual_spec, resp.usage)
            verdict = str(parsed.get("verdict", "")).upper().strip()
            raw_issues = parsed.get("issues") or []
            issues = tuple(str(x) for x in raw_issues if str(x).strip())

            if verdict != "PASS":
                return VerificationResult(
                    passed=False,
                    outcome="VERIFY_FAIL",
                    gate="C_REVIEW",
                    summary=f"Independent review ({resp.model_id}) rejected patch: {list(issues)}",
                    issues=issues or ("review_rejected_without_reason",),
                    reviewer_model_id=resp.model_id,
                    reviewer_usage=resp.usage,
                    reviewer_cost_usd=rev_cost,
                    reviewer_latency_ms=resp.latency_ms,
                    reviewer_call_ok=True,
                    degraded_same_model=degraded,
                )
            return VerificationResult(
                passed=True,
                outcome="PASS",
                gate="ALL_PASS",
                summary=f"Passed Gates A+B+C (reviewer={resp.model_id}, degraded={degraded})",
                reviewer_model_id=resp.model_id,
                reviewer_usage=resp.usage,
                reviewer_cost_usd=rev_cost,
                reviewer_latency_ms=resp.latency_ms,
                reviewer_call_ok=True,
                degraded_same_model=degraded,
            )

        return VerificationResult(
            passed=True,
            outcome="PASS",
            gate="ALL_PASS",
            summary="Passed Gates A+B (LLM review disabled)",
        )


class WorktreeNodeExecutor:
    """Real NodeExecutor that runs LLM code edits in isolated Git worktrees + HybridVerifier."""

    def __init__(
        self,
        wt_mgr: WorktreeManager,
        base_ref: str,
        gateway: OpenAICompatGateway,
        verifier: HybridVerifier,
        registry: ModelRegistry,
        memory: MemoryProvider,
    ) -> None:
        self._wt_mgr = wt_mgr
        self._base_ref = base_ref
        self._gateway = gateway
        self._verifier = verifier
        self._registry = registry
        self._memory = memory
        self._committed_branches: dict[str, str] = {}
        self._failed_worktrees: list[Path] = []

    @property
    def committed_branches(self) -> dict[str, str]:
        return dict(self._committed_branches)

    @property
    def failed_worktrees(self) -> list[Path]:
        return list(self._failed_worktrees)

    def _read_context_files(self, wt_path: Path, node: DAGNode) -> dict[str, str]:
        files: dict[str, str] = {}
        scopes = node.read_scope or node.write_scope
        for raw in scopes:
            p = wt_path / raw.rstrip("/")
            if p.is_file():
                files[raw] = p.read_text(encoding="utf-8", errors="replace")[:12000]
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and len(files) < 12:
                        rel = str(child.relative_to(wt_path))
                        files[rel] = child.read_text(encoding="utf-8", errors="replace")[:8000]
        return files

    async def __call__(self, ctx: ExecutionContext) -> ExecutionOutcome:
        dep_branches = tuple(
            self._committed_branches[dep]
            for dep in ctx.node.deps
            if dep in self._committed_branches
        )
        try:
            wt = await asyncio.to_thread(
                self._wt_mgr.create_node_worktree,
                ctx.run_id,
                ctx.node.node_id,
                self._base_ref,
                dep_branches,
                ctx.attempt_no,
            )
        except (WorktreeError, MergeConflictError) as exc:
            return ExecutionOutcome(
                outcome="VERIFY_FAIL",
                usage=TokenUsage(0, 0, 0),
                latency_ms=0,
                error_summary=str(exc),
            )

        context_files = await asyncio.to_thread(self._read_context_files, wt.path, ctx.node)
        sys_prompt = (
            (ctx.snapshot.rendered_prefix + "\n\n" if ctx.snapshot.rendered_prefix else "")
            + "You are a scoped code worker. Only edit files inside write_scope. "
            + 'Return STRICT JSON only: {"summary": "...", "edits": [{"path": "rel/path", "content": "..."}]}.'
        )
        user_payload: dict[str, Any] = {
            "role": "code_worker",
            "node_id": ctx.node.node_id,
            "title": ctx.node.title,
            "task_type": ctx.node.task_type,
            "prompt": ctx.node.prompt,
            "attempt_no": ctx.attempt_no,
            "write_scope": list(ctx.node.write_scope),
            "verify_cmds": list(ctx.node.verify_cmds),
            "acceptance_criteria": list(ctx.node.acceptance_criteria),
            "context_files": context_files,
            "prefetched_memories": [m.content for m in ctx.prefetched_memories],
            "previous_feedback": ctx.previous_feedback,
        }

        try:
            parsed, resp = await self._gateway.complete_json(
                model_id=ctx.model.model_id,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
        except GatewayError as exc:
            await asyncio.to_thread(self._wt_mgr.cleanup_worktree, wt.path, wt.branch, True)
            return ExecutionOutcome(
                outcome="API_ERROR",
                usage=TokenUsage(0, 0, 0),
                latency_ms=0,
                error_summary=str(exc),
            )

        edits = parsed.get("edits")
        if not isinstance(edits, list):
            await asyncio.to_thread(self._wt_mgr.cleanup_worktree, wt.path, wt.branch, True)
            return ExecutionOutcome(
                outcome="VERIFY_FAIL",
                usage=resp.usage,
                latency_ms=resp.latency_ms,
                error_summary="Worker JSON missing 'edits' list",
            )

        try:
            touched_paths = await asyncio.to_thread(self._wt_mgr.apply_edits, wt.path, edits)
        except WorktreeError as exc:
            await asyncio.to_thread(self._wt_mgr.cleanup_worktree, wt.path, wt.branch, True)
            return ExecutionOutcome(
                outcome="SCOPE_VIOLATION",
                usage=resp.usage,
                latency_ms=resp.latency_ms,
                error_summary=str(exc),
            )

        vres = await self._verifier.verify_node(
            node=ctx.node,
            wt=wt,
            wt_mgr=self._wt_mgr,
            author_model_id=resp.model_id,
            snapshot_prefix=ctx.snapshot.rendered_prefix,
        )

        # Record independent reviewer call in memory ledger if executed.
        # Reviewer's own outcome is PASS whenever it returned a valid verdict (even when it rejects a buggy patch!),
        # so catching worker bugs never penalizes the reviewer's empirical stats.
        if vres.reviewer_model_id and (vres.reviewer_usage is not None or not vres.reviewer_call_ok):
            rev_spec = self._registry.get(vres.reviewer_model_id)
            rev_usage = vres.reviewer_usage or TokenUsage(0, 0, 0)
            rev_outcome = "PASS" if vres.reviewer_call_ok else "API_ERROR"
            rev_note = (
                f"verdict={'PASS' if vres.passed else 'FAIL'}: {vres.summary}"
                if not vres.passed
                else ""
            )
            self._memory.record_attempt(
                DispatchAttempt(
                    run_id=ctx.run_id,
                    node_id=f"{ctx.node.node_id}::review",
                    task_type="code_review",
                    attempt_no=ctx.attempt_no,
                    model_id=rev_spec.model_id,
                    tier=rev_spec.tier,
                    input_tokens=rev_usage.input_tokens,
                    cached_tokens=rev_usage.cached_tokens,
                    output_tokens=rev_usage.output_tokens,
                    cost_usd=vres.reviewer_cost_usd,
                    latency_ms=vres.reviewer_latency_ms,
                    outcome=rev_outcome,
                    error_summary=rev_note,
                )
            )

        if vres.passed:
            msg = f"router({ctx.run_id}/{ctx.node.node_id}): {str(parsed.get('summary', ctx.node.title))[:120]}"
            await asyncio.to_thread(self._wt_mgr.commit_node, wt, msg, touched_paths)
            self._committed_branches[ctx.node.node_id] = wt.branch
            # Remove temp worktree dir, keep committed branch for merge
            await asyncio.to_thread(self._wt_mgr.cleanup_worktree, wt.path, None, False)
            return ExecutionOutcome(
                outcome="PASS",
                usage=resp.usage,
                latency_ms=resp.latency_ms,
                output_summary=str(parsed.get("summary", vres.summary)),
            )

        # Failed verification: clean up intermediate attempt worktree (or keep when configured)
        if not self._wt_mgr.keep_failed_worktrees:
            await asyncio.to_thread(self._wt_mgr.cleanup_worktree, wt.path, wt.branch, True)
        else:
            self._failed_worktrees.append(wt.path)
        return ExecutionOutcome(
            outcome=vres.outcome,
            usage=resp.usage,
            latency_ms=resp.latency_ms,
            error_summary=vres.summary,
        )
