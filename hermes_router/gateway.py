"""OpenAI-compatible HTTP gateway with retry, timeout, Fallback chain, and JSON parsing."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .config import ModelSpec, ProviderSpec
from .models import ModelRegistry, TokenUsage


class GatewayError(RuntimeError):
    """Raised when an LLM HTTP call or JSON response parsing fails."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass(frozen=True)
class GatewayResponse:
    model_id: str
    content: str
    usage: TokenUsage
    latency_ms: int
    used_fallback: bool = False
    raw_model: str = ""


def _extract_json_text(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return s


def _extract_usage(payload: dict[str, Any]) -> TokenUsage:
    u = payload.get("usage") or {}
    in_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    out_tok = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    details = u.get("prompt_tokens_details") or {}
    cached = int(
        details.get("cached_tokens")
        or u.get("cached_tokens")
        or u.get("cache_read_input_tokens")
        or 0
    )
    cached = min(max(cached, 0), max(in_tok, 0))
    return TokenUsage(input_tokens=max(in_tok, 0), output_tokens=max(out_tok, 0), cached_tokens=cached)


class OpenAICompatGateway:
    """Zero-dependency OpenAI-compatible HTTP client with transient retries and Fallback chain."""

    def __init__(
        self,
        registry: ModelRegistry,
        env_overrides: dict[str, str] | None = None,
        transient_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self._registry = registry
        self._env = dict(env_overrides or {})
        self._transient_retries = max(0, transient_retries)
        self._backoff_base = max(0.0, backoff_base_seconds)
        self._sleep_fn = sleep_fn

    def _resolve_api_key(self, provider: ProviderSpec) -> str:
        if not provider.api_key_env:
            return ""
        if provider.api_key_env in self._env:
            return self._env[provider.api_key_env]
        return os.environ.get(provider.api_key_env, "")

    def _post_once_sync(
        self,
        spec: ModelSpec,
        messages: list[dict[str, str]],
        json_mode: bool,
        temperature: float,
    ) -> GatewayResponse:
        provider = self._registry.get_provider(spec.provider)
        url = f"{provider.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **provider.extra_headers,
        }
        api_key = self._resolve_api_key(provider)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": spec.model_name,
            "messages": messages,
            "max_tokens": spec.max_output_tokens,
            "temperature": temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=spec.timeout_seconds) as resp:
                raw_bytes = resp.read()
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as exc:
            code = exc.code
            retryable = code == 429 or 500 <= code < 600
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise GatewayError(
                f"HTTP {code} from {spec.model_id} ({provider.name}): {detail}",
                status_code=code,
                retryable=retryable,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise GatewayError(
                f"Network/timeout error on {spec.model_id}: {exc}",
                status_code=None,
                retryable=True,
            ) from exc

        latency_ms = int((time.monotonic() - t0) * 1000)
        if status != 200:
            raise GatewayError(f"Unexpected HTTP {status}", status_code=status, retryable=status >= 500)

        try:
            data = json.loads(raw_bytes.decode("utf-8"))
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise KeyError("empty choices")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if not isinstance(content, str):
                raise KeyError("missing string message.content")
        except Exception as exc:
            raise GatewayError(f"Malformed provider JSON from {spec.model_id}: {exc}", retryable=False) from exc

        return GatewayResponse(
            model_id=spec.model_id,
            content=content,
            usage=_extract_usage(data),
            latency_ms=latency_ms,
            used_fallback=False,
            raw_model=str(data.get("model") or spec.model_name),
        )

    async def _sleep(self, sec: float) -> None:
        if sec <= 0:
            return
        if self._sleep_fn is not None:
            res = self._sleep_fn(sec)
            if asyncio.iscoroutine(res):
                await res
            return
        await asyncio.sleep(sec)

    async def complete(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float = 0.0,
        allow_fallback: bool = True,
    ) -> GatewayResponse:
        """Invoke model with transient retries, then walk fallback_models chain on failure."""
        chain: list[str] = [model_id]
        if allow_fallback:
            visited = {model_id}
            queue = list(self._registry.get(model_id).fallback_models)
            while queue:
                fb = queue.pop(0)
                if fb in visited:
                    continue
                visited.add(fb)
                if self._registry.get(fb).enabled:
                    chain.append(fb)

        last_err: Exception | None = None
        for idx, cid in enumerate(chain):
            spec = self._registry.get(cid)
            for attempt in range(self._transient_retries + 1):
                try:
                    resp = await asyncio.to_thread(
                        self._post_once_sync, spec, messages, json_mode, temperature
                    )
                    if idx > 0:
                        return GatewayResponse(
                            model_id=resp.model_id,
                            content=resp.content,
                            usage=resp.usage,
                            latency_ms=resp.latency_ms,
                            used_fallback=True,
                            raw_model=resp.raw_model,
                        )
                    return resp
                except GatewayError as exc:
                    last_err = exc
                    if exc.retryable and attempt < self._transient_retries:
                        await self._sleep(self._backoff_base * (2**attempt))
                        continue
                    break  # Move to next fallback model

        raise GatewayError(f"All models in chain {chain} failed; last error: {last_err}") from last_err

    async def complete_json(
        self,
        model_id: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        allow_fallback: bool = True,
    ) -> tuple[dict[str, Any], GatewayResponse]:
        """Invoke model expecting a JSON object; raises GatewayError on dirty/non-object output."""
        resp = await self.complete(
            model_id=model_id,
            messages=messages,
            json_mode=True,
            temperature=temperature,
            allow_fallback=allow_fallback,
        )
        extracted = _extract_json_text(resp.content)
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as exc:
            raise GatewayError(
                f"Model {resp.model_id} returned invalid JSON: {exc}; snippet={extracted[:160]!r}",
                retryable=False,
            ) from exc
        if not isinstance(parsed, dict):
            raise GatewayError(
                f"Model {resp.model_id} returned non-object JSON ({type(parsed).__name__})",
                retryable=False,
            )
        return parsed, resp
