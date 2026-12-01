"""Git Worktree isolation, safe scoped edits, diff extraction, topological merge, and cleanup."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class WorktreeError(RuntimeError):
    """Raised on Git worktree creation, edit safety, or merge failure."""


class MergeConflictError(WorktreeError):
    """Raised when merging a node branch into the integration branch produces conflicts."""

    def __init__(self, node_id: str, branch: str, conflicted_files: tuple[str, ...]) -> None:
        super().__init__(
            f"Merge conflict on node {node_id!r} ({branch}): files={list(conflicted_files)}"
        )
        self.node_id = node_id
        self.branch = branch
        self.conflicted_files = conflicted_files


@dataclass(frozen=True)
class NodeWorktree:
    run_id: str
    node_id: str
    branch: str
    path: Path
    base_ref: str


@dataclass(frozen=True)
class MergeResult:
    integration_branch: str
    merged_nodes: tuple[str, ...]
    regression_passed: bool
    regression_logs: tuple[str, ...]


_GIT_ENV_AUTHOR = {
    "GIT_AUTHOR_NAME": "hermes-router",
    "GIT_AUTHOR_EMAIL": "hermes-router@local",
    "GIT_COMMITTER_NAME": "hermes-router",
    "GIT_COMMITTER_EMAIL": "hermes-router@local",
}


class WorktreeManager:
    """Manages isolated Git worktrees without ever touching the user's primary checked-out branch."""

    def __init__(
        self,
        repo_path: str | Path,
        worktree_root: str = ".worktrees",
        keep_failed_worktrees: bool = True,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not (self.repo_path / ".git").exists():
            raise WorktreeError(f"Not a git repository: {self.repo_path}")
        wt = Path(worktree_root)
        self.worktree_root = wt if wt.is_absolute() else (self.repo_path / wt)
        self.keep_failed_worktrees = keep_failed_worktrees

    def _git(
        self,
        args: list[str],
        cwd: Path | None = None,
        check: bool = True,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_path),
            text=True,
            capture_output=True,
            env=env,
        )
        if check and proc.returncode != 0:
            raise WorktreeError(
                f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc

    def head_commit(self) -> str:
        return self._git(["rev-parse", "HEAD"]).stdout.strip()

    def create_node_worktree(
        self,
        run_id: str,
        node_id: str,
        base_ref: str,
        dep_branches: tuple[str, ...] = (),
        attempt_no: int = 1,
    ) -> NodeWorktree:
        safe_run = run_id.replace("/", "_")
        safe_node = node_id.replace("/", "_")
        branch = f"router-nodes/{safe_run}/{safe_node}-a{attempt_no}"
        wt_path = self.worktree_root / safe_run / f"{safe_node}-a{attempt_no}"
        if wt_path.exists():
            self.cleanup_worktree(wt_path, branch_name=branch, remove_branch=True)
        wt_path.parent.mkdir(parents=True, exist_ok=True)

        self._git(["worktree", "add", "-b", branch, str(wt_path), base_ref])

        # Bring verified upstream dependency commits into this node's isolated worktree
        for dep_br in dep_branches:
            proc = self._git(
                ["merge", "--no-ff", "--no-edit", dep_br],
                cwd=wt_path,
                check=False,
                extra_env=_GIT_ENV_AUTHOR,
            )
            if proc.returncode != 0:
                conflicts = self._list_conflicts(wt_path)
                self._git(["merge", "--abort"], cwd=wt_path, check=False)
                raise MergeConflictError(node_id, dep_br, conflicts)

        node_base = self._git(["rev-parse", "HEAD"], cwd=wt_path).stdout.strip()
        return NodeWorktree(
            run_id=run_id,
            node_id=node_id,
            branch=branch,
            path=wt_path,
            base_ref=node_base,
        )

    def apply_edits(self, wt_path: Path, edits: list[dict[str, Any]]) -> list[str]:
        """Apply structured file create/update/delete edits strictly inside wt_path."""
        root = wt_path.resolve()
        touched: list[str] = []
        for idx, item in enumerate(edits):
            if not isinstance(item, dict) or not item.get("path"):
                raise WorktreeError(f"Edit #{idx} missing 'path'")
            rel = str(item["path"]).strip().replace("\\", "/")
            while rel.startswith("./"):
                rel = rel[2:]
            if not rel or rel.startswith("/") or ".." in rel.split("/"):
                raise WorktreeError(f"Unsafe edit path rejected: {rel!r}")
            target = (root / rel).resolve()
            if not target.is_relative_to(root):
                raise WorktreeError(f"Path escape rejected: {rel!r}")

            if item.get("delete"):
                if target.exists():
                    target.unlink()
            else:
                if "content" not in item or not isinstance(item["content"], str):
                    raise WorktreeError(f"Edit #{idx} ({rel}) missing string 'content'")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(item["content"], encoding="utf-8")
            touched.append(rel)
        return touched

    def changed_files(self, wt: NodeWorktree) -> list[str]:
        """Return all modified, added, deleted, or untracked relative paths vs wt.base_ref."""
        # Tracked diff vs base_ref
        tracked = self._git(["diff", "--name-only", wt.base_ref], cwd=wt.path).stdout.splitlines()
        # Untracked files
        untracked = self._git(
            ["ls-files", "--others", "--exclude-standard"], cwd=wt.path
        ).stdout.splitlines()
        seen = sorted({p.strip() for p in (*tracked, *untracked) if p.strip()})
        return seen

    def diff_text(self, wt: NodeWorktree) -> str:
        """Return unified diff including untracked files (read-only via git add -N in temp worktree)."""
        untracked = self._git(
            ["ls-files", "--others", "--exclude-standard"], cwd=wt.path
        ).stdout.splitlines()
        if untracked:
            self._git(["add", "-N", "--", *untracked], cwd=wt.path)
        diff = self._git(["diff", wt.base_ref], cwd=wt.path).stdout
        if untracked:
            self._git(["reset", "--", *untracked], cwd=wt.path, check=False)
        return diff

    def commit_node(self, wt: NodeWorktree, message: str, paths: list[str] | None = None) -> str:
        if paths:
            self._git(["add", "--", *paths], cwd=wt.path)
        else:
            self._git(["add", "-A"], cwd=wt.path)
        # Allow empty commit if a review/no-op node had zero diff
        status = self._git(["diff", "--cached", "--name-only"], cwd=wt.path).stdout.strip()
        args = ["commit", "-m", message]
        if not status:
            args.append("--allow-empty")
        self._git(args, cwd=wt.path, extra_env=_GIT_ENV_AUTHOR)
        return self._git(["rev-parse", "HEAD"], cwd=wt.path).stdout.strip()

    def _list_conflicts(self, cwd: Path) -> tuple[str, ...]:
        out = self._git(["diff", "--name-only", "--diff-filter=U"], cwd=cwd, check=False).stdout
        return tuple(sorted(p.strip() for p in out.splitlines() if p.strip()))

    def cleanup_worktree(
        self,
        wt_path: Path,
        branch_name: str | None = None,
        remove_branch: bool = False,
    ) -> None:
        if wt_path.exists():
            self._git(["worktree", "remove", "--force", str(wt_path)], check=False)
            if wt_path.exists():
                shutil.rmtree(wt_path, ignore_errors=True)
        self._git(["worktree", "prune"], check=False)
        if remove_branch and branch_name:
            self._git(["branch", "-D", branch_name], check=False)

    def merge_topologically(
        self,
        run_id: str,
        base_ref: str,
        ordered_nodes: list[tuple[str, str]],
        regression_cmds: tuple[str, ...] = (),
        cmd_timeout_seconds: int = 120,
    ) -> MergeResult:
        """Merge verified node branches in topological order into router/<run_id> and run regression."""
        safe_run = run_id.replace("/", "_")
        int_branch = f"router/{safe_run}"
        int_wt = self.worktree_root / safe_run / "_integration"
        if int_wt.exists():
            self.cleanup_worktree(int_wt, branch_name=int_branch, remove_branch=True)
        int_wt.parent.mkdir(parents=True, exist_ok=True)
        self._git(["worktree", "add", "-b", int_branch, str(int_wt), base_ref])

        merged: list[str] = []
        reg_logs: list[str] = []
        reg_ok = True
        try:
            for nid, branch in ordered_nodes:
                proc = self._git(
                    ["merge", "--no-ff", "--no-edit", branch],
                    cwd=int_wt,
                    check=False,
                    extra_env=_GIT_ENV_AUTHOR,
                )
                if proc.returncode != 0:
                    conflicts = self._list_conflicts(int_wt)
                    self._git(["merge", "--abort"], cwd=int_wt, check=False)
                    raise MergeConflictError(nid, branch, conflicts)
                merged.append(nid)

            for cmd in regression_cmds:
                reg_env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
                cproc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(int_wt),
                    text=True,
                    capture_output=True,
                    timeout=cmd_timeout_seconds,
                    env=reg_env,
                )
                snippet = (cproc.stdout + "\n" + cproc.stderr).strip()[-1000:]
                reg_logs.append(f"$ {cmd} (rc={cproc.returncode})\n{snippet}")
                if cproc.returncode != 0:
                    reg_ok = False
                    break
        finally:
            if reg_ok or not self.keep_failed_worktrees:
                self.cleanup_worktree(int_wt, branch_name=None, remove_branch=False)
                # Clean empty run dir if all node worktrees are already gone
                run_dir = self.worktree_root / safe_run
                if run_dir.exists() and not any(run_dir.iterdir()):
                    run_dir.rmdir()
                if self.worktree_root.exists() and not any(self.worktree_root.iterdir()):
                    self.worktree_root.rmdir()

        return MergeResult(
            integration_branch=int_branch,
            merged_nodes=tuple(merged),
            regression_passed=reg_ok,
            regression_logs=tuple(reg_logs),
        )
