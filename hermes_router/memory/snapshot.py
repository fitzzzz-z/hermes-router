"""Hermes-style frozen hot memory snapshot for Prompt Cache stability."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..config import MemoryConfig
from .scrubber import SecretScrubber


@dataclass(frozen=True)
class SnapshotContext:
    """Immutable session-level core memory frozen at run initialization."""

    soul: str
    user: str
    memory: str
    rendered_prefix: str
    prefix_sha256: str
    truncated_files: tuple[str, ...]
    redactions: int


def _read_bounded(
    path: Path, max_chars: int, scrubber: SecretScrubber, scrub_enabled: bool
) -> tuple[str, bool, int]:
    if not path.is_file():
        return "", False, 0
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    redactions = 0
    if scrub_enabled:
        res = scrubber.scrub(raw)
        raw = res.text
        redactions = res.redaction_count
    if len(raw) > max_chars:
        return raw[:max_chars].rstrip(), True, redactions
    return raw, False, redactions


def load_frozen_snapshot(
    cfg: MemoryConfig,
    base_dir: str | Path | None = None,
    scrubber: SecretScrubber | None = None,
) -> SnapshotContext:
    """Read SOUL.md, USER.md, MEMORY.md once with strict char caps and freeze them."""
    sc = scrubber or SecretScrubber()
    snap_dir = Path(cfg.snapshot_dir)
    if not snap_dir.is_absolute() and base_dir is not None:
        snap_dir = Path(base_dir) / snap_dir

    truncated: list[str] = []
    total_redactions = 0

    soul, t1, r1 = _read_bounded(snap_dir / "SOUL.md", cfg.soul_max_chars, sc, cfg.scrub_secrets_on_write)
    user, t2, r2 = _read_bounded(snap_dir / "USER.md", cfg.user_max_chars, sc, cfg.scrub_secrets_on_write)
    mem, t3, r3 = _read_bounded(snap_dir / "MEMORY.md", cfg.memory_max_chars, sc, cfg.scrub_secrets_on_write)

    for fn, flag in (("SOUL.md", t1), ("USER.md", t2), ("MEMORY.md", t3)):
        if flag:
            truncated.append(fn)
    total_redactions = r1 + r2 + r3

    sections: list[str] = []
    if soul:
        sections.append(f"<soul>\n{soul}\n</soul>")
    if user:
        sections.append(f"<user>\n{user}\n</user>")
    if mem:
        sections.append(f"<memory>\n{mem}\n</memory>")
    rendered = "\n\n".join(sections)
    digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()

    return SnapshotContext(
        soul=soul,
        user=user,
        memory=mem,
        rendered_prefix=rendered,
        prefix_sha256=digest,
        truncated_files=tuple(truncated),
        redactions=total_redactions,
    )
