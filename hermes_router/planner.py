"""DAG schema validation, cycle detection, and static parallel write_scope conflict checks."""
from __future__ import annotations

import fnmatch
import json
import posixpath
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from .models import ModelRegistry


class DAGValidationError(ValueError):
    """Raised when a planned DAG violates structural, tier, cycle, or write_scope rules."""


@dataclass(frozen=True)
class DAGNode:
    node_id: str
    title: str
    task_type: str
    prompt: str
    deps: tuple[str, ...]
    required_traits: tuple[str, ...]
    min_tier: str
    read_scope: tuple[str, ...]
    write_scope: tuple[str, ...]
    verify_cmds: tuple[str, ...]
    acceptance_criteria: tuple[str, ...]
    max_cost_usd: Decimal
    est_input_tokens: int = 4000
    est_output_tokens: int = 1200


@dataclass(frozen=True)
class TaskDAG:
    nodes: dict[str, DAGNode]
    topo_order: tuple[str, ...]
    waves: tuple[tuple[str, ...], ...]


def _norm_scope(pattern: str) -> str:
    s = pattern.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if not s or s.startswith("/") or ".." in s.split("/"):
        raise DAGValidationError(f"Unsafe scope path outside repo: {pattern!r}")
    return s


def _has_glob(p: str) -> bool:
    return any(ch in p for ch in "*?[")


def _static_prefix(p: str) -> str:
    """Return directory/path prefix before the first glob wildcard."""
    parts = p.split("/")
    out: list[str] = []
    for part in parts:
        if _has_glob(part):
            break
        out.append(part)
    return "/".join(out)


def scopes_may_overlap(a: str, b: str) -> bool:
    """Conservative overlap check for two repo-relative file/dir/glob write scopes."""
    na = _norm_scope(a).rstrip("/")
    nb = _norm_scope(b).rstrip("/")
    if na == nb:
        return True
    # Exact/prefix directory containment (e.g. "src/api" and "src/api/users.py")
    if not _has_glob(na) and not _has_glob(nb):
        return na.startswith(nb + "/") or nb.startswith(na + "/")
    # Direct glob matching in either direction
    if fnmatch.fnmatch(na, nb) or fnmatch.fnmatch(nb, na):
        return True
    # Compare static non-glob prefixes conservatively
    pa = _static_prefix(na)
    pb = _static_prefix(nb)
    if not pa or not pb:
        return True  # Root-level glob like "**/*.py" overlaps everything
    if pa == pb or pa.startswith(pb + "/") or pb.startswith(pa + "/"):
        # Narrower check: if both are single-dir globs in the same dir with disjoint extensions
        if (
            posixpath.dirname(na) == posixpath.dirname(nb)
            and "/" not in na[len(pa):].lstrip("/")
            and "/" not in nb[len(pb):].lstrip("/")
            and "**" not in na
            and "**" not in nb
        ):
            ba, bb = posixpath.basename(na), posixpath.basename(nb)
            if ba.startswith("*.") and bb.startswith("*.") and ba != bb:
                return False
        return True
    return False


def path_matches_scope(rel_path: str, write_scopes: tuple[str, ...]) -> bool:
    """Check if a concrete modified relative file path falls inside allowed write_scope."""
    np = _norm_scope(rel_path)
    for raw in write_scopes:
        sc = _norm_scope(raw)
        if sc.endswith("/"):
            if np.startswith(sc):
                return True
        elif not _has_glob(sc):
            if np == sc or np.startswith(sc + "/"):
                return True
        else:
            if fnmatch.fnmatch(np, sc):
                return True
            if "**/" in sc and fnmatch.fnmatch(np, sc.replace("**/", "")):
                return True
    return False


def _compute_ancestors(nodes: dict[str, DAGNode], topo: list[str]) -> dict[str, set[str]]:
    anc: dict[str, set[str]] = {nid: set() for nid in nodes}
    for nid in topo:
        for dep in nodes[nid].deps:
            anc[nid].add(dep)
            anc[nid].update(anc[dep])
    return anc


def validate_and_build_dag(
    raw_payload: dict[str, Any] | str,
    registry: ModelRegistry,
    default_node_budget_usd: Decimal,
) -> TaskDAG:
    """Parse & validate DAG JSON: required fields, valid tiers, acyclic, disjoint parallel write_scopes."""
    if isinstance(raw_payload, str):
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise DAGValidationError(f"Invalid DAG JSON: {exc}") from exc
    else:
        payload = raw_payload

    if not isinstance(payload, dict) or not isinstance(payload.get("nodes"), list) or not payload["nodes"]:
        raise DAGValidationError("DAG payload must be an object with a non-empty 'nodes' list")

    valid_tiers = set(registry.tier_order)
    nodes: dict[str, DAGNode] = {}

    for idx, item in enumerate(payload["nodes"]):
        if not isinstance(item, dict):
            raise DAGValidationError(f"Node #{idx} must be a JSON object")
        nid = str(item.get("node_id", "")).strip()
        if not nid:
            raise DAGValidationError(f"Node #{idx} missing node_id")
        if nid in nodes:
            raise DAGValidationError(f"Duplicate node_id: {nid!r}")

        title = str(item.get("title", "")).strip()
        task_type = str(item.get("task_type", "")).strip()
        prompt = str(item.get("prompt", "")).strip()
        if not title or not task_type or not prompt:
            raise DAGValidationError(f"Node {nid!r} requires non-empty title, task_type, and prompt")

        min_tier = str(item.get("min_tier", "")).strip()
        if min_tier not in valid_tiers:
            raise DAGValidationError(f"Node {nid!r} has invalid min_tier {min_tier!r}")

        traits = tuple(str(t).strip() for t in item.get("required_traits", []) if str(t).strip())
        if not traits:
            raise DAGValidationError(f"Node {nid!r} must declare at least one required_trait")

        deps = tuple(str(d).strip() for d in item.get("deps", []) if str(d).strip())
        if nid in deps:
            raise DAGValidationError(f"Node {nid!r} cannot depend on itself")

        read_scope = tuple(_norm_scope(str(x)) for x in item.get("read_scope", []))
        write_scope = tuple(_norm_scope(str(x)) for x in item.get("write_scope", []))
        verify_cmds = tuple(str(c).strip() for c in item.get("verify_cmds", []) if str(c).strip())
        criteria = tuple(str(c).strip() for c in item.get("acceptance_criteria", []) if str(c).strip())

        raw_budget = item.get("max_cost_usd")
        if raw_budget is None:
            budget = default_node_budget_usd
        else:
            try:
                budget = Decimal(str(raw_budget))
            except (InvalidOperation, ValueError) as exc:
                raise DAGValidationError(f"Node {nid!r} invalid max_cost_usd: {raw_budget!r}") from exc
            if budget <= Decimal("0"):
                raise DAGValidationError(f"Node {nid!r} max_cost_usd must be > 0")

        est_in = int(item.get("est_input_tokens", 4000))
        est_out = int(item.get("est_output_tokens", 1200))
        if est_in <= 0 or est_out <= 0:
            raise DAGValidationError(f"Node {nid!r} estimated tokens must be > 0")

        nodes[nid] = DAGNode(
            node_id=nid,
            title=title,
            task_type=task_type,
            prompt=prompt,
            deps=deps,
            required_traits=traits,
            min_tier=min_tier,
            read_scope=read_scope,
            write_scope=write_scope,
            verify_cmds=verify_cmds,
            acceptance_criteria=criteria,
            max_cost_usd=budget,
            est_input_tokens=est_in,
            est_output_tokens=est_out,
        )

    # Dependency existence check
    for nid, node in nodes.items():
        for dep in node.deps:
            if dep not in nodes:
                raise DAGValidationError(f"Node {nid!r} depends on unknown node {dep!r}")

    # Kahn's algorithm for cycle detection & parallel wave grouping
    in_degree: dict[str, int] = {nid: len(node.deps) for nid, node in nodes.items()}
    children: dict[str, list[str]] = {nid: [] for nid in nodes}
    for nid, node in nodes.items():
        for dep in node.deps:
            children[dep].append(nid)

    ready = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
    topo: list[str] = []
    waves: list[tuple[str, ...]] = []

    while ready:
        wave = sorted(ready)
        ready.clear()
        waves.append(tuple(wave))
        next_ready: list[str] = []
        for nid in wave:
            topo.append(nid)
            for ch in children[nid]:
                in_degree[ch] -= 1
                if in_degree[ch] == 0:
                    next_ready.append(ch)
        ready.extend(sorted(next_ready))

    if len(topo) != len(nodes):
        cycled = sorted(set(nodes) - set(topo))
        raise DAGValidationError(f"Cycle detected in DAG involving nodes: {cycled}")

    # Parallel write_scope overlap check: any pair (a, b) with no ancestor relation can run concurrently
    ancestors = _compute_ancestors(nodes, topo)
    node_ids = sorted(nodes.keys())
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            a, b = node_ids[i], node_ids[j]
            if a in ancestors[b] or b in ancestors[a]:
                continue  # Sequentially ordered: shared write_scope is safe
            for sa in nodes[a].write_scope:
                for sb in nodes[b].write_scope:
                    if scopes_may_overlap(sa, sb):
                        raise DAGValidationError(
                            f"Parallel write_scope overlap between {a!r} ({sa!r}) and {b!r} ({sb!r}); "
                            "add a dependency edge or partition write_scope"
                        )

    return TaskDAG(nodes=nodes, topo_order=tuple(topo), waves=tuple(waves))
