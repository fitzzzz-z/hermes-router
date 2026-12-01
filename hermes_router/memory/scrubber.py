"""Mandatory secret scrubber before writing to memory files, SQLite, or logs."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ScrubResult:
    text: str
    redaction_count: int
    matched_rules: tuple[str, ...]


class SecretScrubber:
    """Regex-based secret redaction layer aligned with Hermes memory security boundaries."""

    _RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
        (
            "pem_private_key",
            re.compile(
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
                re.MULTILINE,
            ),
        ),
        (
            "openrouter_key",
            re.compile(r"\bsk-or-v1-[A-Za-z0-9]{16,}\b"),
        ),
        (
            "anthropic_key",
            re.compile(r"\bsk-ant-[A-Za-z0-9\-_]{16,}\b"),
        ),
        (
            "openai_key",
            re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9\-_]{20,}\b"),
        ),
        (
            "github_token",
            re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
        ),
        (
            "aws_access_key",
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        ),
        (
            "google_api_key",
            re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b"),
        ),
        (
            "bearer_token",
            re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{12,}=*"),
        ),
        (
            "kv_secret",
            re.compile(
                r"""(?i)(\b(?:api[_-]?key|secret|token|passphrase|password)\b\s*[:=]\s*['"]?)([A-Za-z0-9\-._~+/=]{8,})(['"]?)"""
            ),
        ),
    )

    def scrub(self, text: str) -> ScrubResult:
        if not text:
            return ScrubResult(text=text, redaction_count=0, matched_rules=())
        out = text
        total = 0
        matched: list[str] = []
        for name, pattern in self._RULES:
            if name == "kv_secret":
                def _repl(m: re.Match[str], rname: str = name) -> str:
                    prefix, val, suffix = m.group(1), m.group(2), m.group(3)
                    if val.startswith("[REDACTED:"):
                        return m.group(0)
                    # Skip unquoted code expressions like `api_key = self._resolve_api_key(...)`
                    quoted = prefix.endswith(("'", '"')) and suffix in ("'", '"')
                    if not quoted and (
                        val.startswith(("self.", "cls.", "os.", "cfg.", "env.", "args."))
                        or (m.end() < len(out) and out[m.end()] == "(")
                    ):
                        return m.group(0)
                    return f"{prefix}[REDACTED:{rname}]{suffix}"

                new_out, count = pattern.subn(_repl, out)
                # Only count actual redactions
                if new_out != out:
                    actual = new_out.count(f"[REDACTED:{name}]") - out.count(f"[REDACTED:{name}]")
                    if actual > 0:
                        total += actual
                        matched.append(name)
                        out = new_out
            else:
                new_out, count = pattern.subn(f"[REDACTED:{name}]", out)
                if count > 0:
                    total += count
                    matched.append(name)
                    out = new_out
        return ScrubResult(text=out, redaction_count=total, matched_rules=tuple(matched))

    def has_secrets(self, text: str) -> bool:
        return self.scrub(text).redaction_count > 0
