"""Provider-independent runtime LLM & Vision client with accounting, retries, and redaction."""

from __future__ import annotations

import base64
import json
import os
import random
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ProviderName = Literal["gemini", "openai", "groq", "mock"]
ModelRole = Literal["primary", "vision", "fallback", "compact"]


class ConfigurationError(RuntimeError):
    """Raised when required provider model or credential configuration is missing."""


class ProviderTransientError(RuntimeError):
    """Transient timeout, HTTP 429 rate-limit, or 5xx error eligible for retry."""


class ProviderPermanentError(RuntimeError):
    """Non-retryable provider error or exhausted retry error."""


class RetryExhaustedError(ProviderPermanentError):
    """Raised when bounded retries are exhausted."""


class CancelledError(RuntimeError):
    """Raised when an execution is cancelled via cancellation event."""


class ModelBudgetExhaustedError(RuntimeError):
    """Raised when a per-case global model-call budget is exhausted."""


class CallBudget:
    """Thread-safe per-case global model-call budget (covers tool, vision, judge, synthesis, and fallback)."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max_calls
        self._lock = threading.Lock()
        self.used_calls = 0
        self.exhausted_reason: str | None = None

    def consume(self, label: str = "model_call") -> None:
        with self._lock:
            if self.used_calls >= self.max_calls:
                self.exhausted_reason = f"max_model_calls_reached ({self.used_calls}/{self.max_calls} before {label})"
                raise ModelBudgetExhaustedError(self.exhausted_reason)
            self.used_calls += 1

    def snapshot(self) -> int:
        with self._lock:
            return self.used_calls


class ModelPricing(BaseModel):
    """Explicit per-1M-token USD pricing for a configured model."""

    input_usd_per_1m: Decimal = Field(ge=Decimal("0"))
    output_usd_per_1m: Decimal = Field(ge=Decimal("0"))


class ModelQuotaSpec(BaseModel):
    """Per-model RPM, TPM, RPD limits and capability flags for quota-aware routing."""

    rpm: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)
    supports_tools: bool = True
    supports_json: bool = True
    supports_vision: bool = True


def _parse_csv_models(raw: str) -> list[str]:
    return [m.strip() for m in raw.split(",") if m.strip()]


class ModelConfig(BaseModel):
    """Runtime model, concurrency, timeout, quota-routing, and pricing configuration."""

    provider: ProviderName = "gemini"
    primary_model: str = ""
    vision_model: str = ""
    fallback_model: str = ""
    compact_model: str = ""
    primary_candidates: list[str] = Field(default_factory=list)
    vision_candidates: list[str] = Field(default_factory=list)
    fallback_candidates: list[str] = Field(default_factory=list)
    compact_candidates: list[str] = Field(default_factory=list)
    model_quotas: dict[str, ModelQuotaSpec] = Field(default_factory=dict)
    quota_state_path: str = ""
    max_quota_wait_s: float = Field(default=65.0, ge=0.0)
    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = ""
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    max_concurrency: int = Field(default=4, ge=1, le=64)
    request_timeout_s: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    backoff_base_s: float = Field(default=0.5, gt=0.0)
    pricing: dict[str, ModelPricing] = Field(default_factory=dict)

    @classmethod
    def from_env(cls, env_path: str | None = None) -> "ModelConfig":
        """Load configuration from environment variables or a gitignored .env file."""
        load_dotenv(dotenv_path=env_path, override=False)
        raw_pricing = os.environ.get("MODEL_PRICING_JSON", "").strip()
        pricing: dict[str, ModelPricing] = {}
        if raw_pricing:
            parsed = json.loads(raw_pricing)
            for mid, pdict in parsed.items():
                pricing[mid] = ModelPricing(
                    input_usd_per_1m=Decimal(str(pdict["input_usd_per_1m"])),
                    output_usd_per_1m=Decimal(str(pdict["output_usd_per_1m"])),
                )
        raw_quotas = os.environ.get("MODEL_QUOTAS_JSON", "").strip()
        quotas: dict[str, ModelQuotaSpec] = {}
        if raw_quotas:
            parsed_q = json.loads(raw_quotas)
            for mid, qdict in parsed_q.items():
                quotas[mid] = ModelQuotaSpec.model_validate(qdict)
        provider_raw = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
        provider: ProviderName = provider_raw if provider_raw in ("gemini", "openai", "groq", "mock") else "gemini"  # type: ignore[assignment]
        return cls(
            provider=provider,
            primary_model=os.environ.get("PRIMARY_MODEL", "").strip(),
            vision_model=os.environ.get("VISION_MODEL", "").strip(),
            fallback_model=os.environ.get("FALLBACK_MODEL", "").strip(),
            compact_model=os.environ.get("COMPACT_MODEL", "").strip(),
            primary_candidates=_parse_csv_models(os.environ.get("PRIMARY_MODEL_POOL", "")),
            vision_candidates=_parse_csv_models(os.environ.get("VISION_MODEL_POOL", "")),
            fallback_candidates=_parse_csv_models(os.environ.get("FALLBACK_MODEL_POOL", "")),
            compact_candidates=_parse_csv_models(os.environ.get("COMPACT_MODEL_POOL", "")),
            model_quotas=quotas,
            quota_state_path=os.environ.get("QUOTA_STATE_PATH", "").strip(),
            max_quota_wait_s=float(os.environ.get("MAX_QUOTA_WAIT_S", "65")),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
            groq_base_url=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip() or "https://api.groq.com/openai/v1",
            max_concurrency=int(os.environ.get("MAX_CONCURRENCY", "4")),
            request_timeout_s=float(os.environ.get("REQUEST_TIMEOUT_S", "60")),
            max_retries=int(os.environ.get("MAX_RETRIES", "3")),
            pricing=pricing,
        )

    def resolve_model(self, role: ModelRole) -> str:
        """Resolve configured model identifier for a role."""
        if role == "primary":
            return self.primary_model or (self.primary_candidates[0] if self.primary_candidates else "")
        if role == "compact":
            return self.compact_model or (self.compact_candidates[0] if self.compact_candidates else self.resolve_model("primary"))
        if role == "vision":
            return self.vision_model or (self.vision_candidates[0] if self.vision_candidates else self.resolve_model("primary"))
        return self.fallback_model or (self.fallback_candidates[0] if self.fallback_candidates else "")

    def candidate_chain(self, role: ModelRole) -> list[str]:
        """Return ordered unique candidate models for a role."""
        ordered: list[str] = []
        if role == "primary":
            seeds = ([self.primary_model] if self.primary_model else []) + self.primary_candidates + (
                [self.fallback_model] if self.fallback_model else []
            ) + self.fallback_candidates
        elif role == "compact":
            if self.compact_model or self.compact_candidates:
                seeds = ([self.compact_model] if self.compact_model else []) + self.compact_candidates
            else:
                return self.candidate_chain("primary")
        elif role == "vision":
            seeds = (
                ([self.vision_model] if self.vision_model else [])
                + self.vision_candidates
                + ([self.primary_model] if self.primary_model else [])
                + self.primary_candidates
                + ([self.fallback_model] if self.fallback_model else [])
                + self.fallback_candidates
            )
        else:
            seeds = ([self.fallback_model] if self.fallback_model else []) + self.fallback_candidates
        for m in seeds:
            if m and m not in ordered:
                ordered.append(m)
        return ordered


_SECRET_PATTERNS = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{20,}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"sk-[0-9A-Za-z\-_]{16,}"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"gsk_[0-9A-Za-z\-_]{16,}"), "[REDACTED_GROQ_KEY]"),
    (re.compile(r"(Bearer\s+)[0-9A-Za-z\-_.=]+", re.I), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(api[_-]?key\s*[=:]\s*)[^\s,;'\"]+", re.I), r"\1[REDACTED]"),
)


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Redact API keys, bearer tokens, and configured secrets from text."""
    out = text
    for secret in extra_secrets or []:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class TokenUsage(BaseModel):
    """Token counts distinguishing unavailable usage (None) from measured zero (0)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    is_usage_available: bool = False


class ToolDeclaration(BaseModel):
    """Provider-independent function/tool specification."""

    name: str
    description: str
    parameters_json_schema: dict[str, Any]


class ToolCallRequest(BaseModel):
    """Model-requested tool invocation."""

    call_id: str
    name: str
    arguments: dict[str, Any]


class ImageInput(BaseModel):
    """Raw image bytes and MIME type for multimodal inspection."""

    data: bytes
    mime_type: str = "image/jpeg"
    label: str = ""


class ModelResponse(BaseModel):
    """Normalized response from any model provider."""

    text: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    provider: ProviderName
    model_id: str
    used_fallback: bool = False
    fallback_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: Decimal | None = None
    latency_ms: int = 0
    attempts: int = 1
    finish_reason: str | None = None
    raw_content: Any = Field(default=None, exclude=True)


class ModelCallTrace(BaseModel):
    """Auditable trace record for one model request (never contains credentials)."""

    trace_id: str
    timestamp: str
    role: ModelRole
    provider: ProviderName
    model_id: str
    used_fallback: bool = False
    fallback_reason: str | None = None
    attempts: int = 1
    latency_ms: int = 0
    usage: TokenUsage
    estimated_cost_usd: Decimal | None = None
    tool_calls_emitted: list[str] = Field(default_factory=list)
    error: str | None = None


class UsageLedger:
    """Thread-safe accumulator for per-model call counts, tokens, and estimated costs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.traces: list[ModelCallTrace] = []

    def record(self, trace: ModelCallTrace) -> None:
        with self._lock:
            self.traces.append(trace)

    def summarize(self) -> dict[str, Any]:
        """Return per-model breakdown and overall totals without fabricating unknown counts."""
        with self._lock:
            traces = list(self.traces)

        by_model: dict[tuple[str, str], dict[str, Any]] = {}
        for t in traces:
            key = (t.provider, t.model_id)
            bucket = by_model.setdefault(
                key,
                {
                    "provider": t.provider,
                    "model_id": t.model_id,
                    "calls": 0,
                    "fallback_calls": 0,
                    "error_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "calls_missing_usage": 0,
                    "estimated_cost_usd": Decimal("0"),
                    "calls_missing_pricing": 0,
                },
            )
            bucket["calls"] += 1
            if t.used_fallback:
                bucket["fallback_calls"] += 1
            if t.error:
                bucket["error_calls"] += 1
            if t.usage.is_usage_available:
                bucket["input_tokens"] += t.usage.input_tokens or 0
                bucket["output_tokens"] += t.usage.output_tokens or 0
                bucket["total_tokens"] += t.usage.total_tokens or ((t.usage.input_tokens or 0) + (t.usage.output_tokens or 0))
            else:
                bucket["calls_missing_usage"] += 1
            if t.estimated_cost_usd is not None:
                bucket["estimated_cost_usd"] += t.estimated_cost_usd
            else:
                bucket["calls_missing_pricing"] += 1

        total_calls = len(traces)
        total_in = sum(b["input_tokens"] for b in by_model.values())
        total_out = sum(b["output_tokens"] for b in by_model.values())
        total_tok = sum(b["total_tokens"] for b in by_model.values())
        missing_usage = sum(b["calls_missing_usage"] for b in by_model.values())
        missing_pricing = sum(b["calls_missing_pricing"] for b in by_model.values())
        total_cost = (
            sum((b["estimated_cost_usd"] for b in by_model.values()), Decimal("0"))
            if missing_pricing < total_calls
            else None
        )

        return {
            "total_calls": total_calls,
            "total_input_tokens": total_in if missing_usage < total_calls else None,
            "total_output_tokens": total_out if missing_usage < total_calls else None,
            "total_tokens": total_tok if missing_usage < total_calls else None,
            "calls_missing_usage": missing_usage,
            "estimated_total_cost_usd": str(total_cost) if total_cost is not None else None,
            "calls_missing_pricing": missing_pricing,
            "per_model": [
                {**b, "estimated_cost_usd": str(b["estimated_cost_usd"]) if b["calls_missing_pricing"] < b["calls"] else None}
                for b in by_model.values()
            ],
        }


class ProviderAdapter(Protocol):
    """Low-level provider execution contract."""

    provider_name: ProviderName

    def invoke(
        self,
        *,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        timeout_s: float = 60.0,
    ) -> ModelResponse:
        """Execute a single provider call and return normalized ModelResponse."""


def estimate_cost(
    usage: TokenUsage,
    model_id: str,
    pricing: dict[str, ModelPricing],
) -> Decimal | None:
    """Estimate USD cost only when both usage and explicit model pricing exist."""
    if not usage.is_usage_available or usage.input_tokens is None or usage.output_tokens is None:
        return None
    p = pricing.get(model_id)
    if p is None:
        return None
    in_cost = (Decimal(usage.input_tokens) / Decimal(1_000_000)) * p.input_usd_per_1m
    out_cost = (Decimal(usage.output_tokens) / Decimal(1_000_000)) * p.output_usd_per_1m
    return (in_cost + out_cost).quantize(Decimal("0.000001"))


_TRANSIENT_KEYWORDS = (
    "429",
    "500",
    "503",
    "504",
    "rate",
    "quota",
    "resource_exhausted",
    "timeout",
    "timed out",
    "deadline",
    "temporarily",
    "unavailable",
    "overloaded",
)

QUOTA_RESET_UTC_HOUR = 8  # 08:00 UTC = 13:30 IST (1:30 PM IST) = 00:00 PST (Dec)
QUOTA_RESET_UTC_MINUTE = 0
_RETRY_DELAY_RE = re.compile(r"(?:retry(?:delay| in)?|try again in)[:\s=]+(?:(\d+)m)?([0-9]+(?:\.[0-9]+)?)s?", re.I)


def current_quota_day_id(now_utc: datetime | None = None) -> str:
    """Return quota day identifier (YYYY-MM-DD) rolling over at 08:00 UTC (1:30 PM IST)."""
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    shifted = dt - timedelta(hours=QUOTA_RESET_UTC_HOUR, minutes=QUOTA_RESET_UTC_MINUTE)
    return shifted.strftime("%Y-%m-%d")


def next_quota_reset_utc(now_utc: datetime | None = None) -> datetime:
    """Return the next UTC timestamp corresponding to 1:30 PM IST (08:00 UTC)."""
    dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    candidate = dt.replace(hour=QUOTA_RESET_UTC_HOUR, minute=QUOTA_RESET_UTC_MINUTE, second=0, microsecond=0)
    if dt >= candidate:
        candidate = candidate + timedelta(days=1)
    return candidate


def classify_rate_limit_error(err_msg: str) -> tuple[bool, float | None]:
    """Return (is_daily_rpd_exhausted, suggested_retry_delay_s) from provider error text."""
    low = err_msg.lower()
    is_daily = any(
        tok in low
        for tok in (
            "perday",
            "per_day",
            "per day",
            "requestsperday",
            "tokensperday",
            "daily",
            "rpd",
            "tpd",
        )
    )
    m = _RETRY_DELAY_RE.search(err_msg)
    if m:
        mins = float(m.group(1) or 0.0)
        secs = float(m.group(2) or 0.0)
        retry_s = mins * 60.0 + secs
    else:
        retry_s = None
    return is_daily, retry_s


def _is_transient_error_msg(msg: str) -> bool:
    low = msg.lower()
    return any(k in low for k in _TRANSIENT_KEYWORDS)


class GeminiModelAdapter:
    """Google Gemini adapter backed by the official google-genai SDK."""

    provider_name: ProviderName = "gemini"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ConfigurationError("GEMINI_API_KEY is not configured.")
        self._api_key = api_key
        self._tool_role_overrides: dict[str, str] = {}
        from google import genai  # Lazy import so offline tests need no network/client init

        self._client = genai.Client(api_key=api_key)

    def _resolve_tool_role(self, model_id: str) -> str:
        overrides = getattr(self, "_tool_role_overrides", None) or {}
        if model_id in overrides:
            return overrides[model_id]
        if model_id.startswith("gemini-3.5"):
            return "user"
        return "tool"

    def _build_contents(
        self,
        *,
        types: Any,
        messages: list[dict[str, Any]],
        images: list[ImageInput] | None,
        tool_role: str,
        strip_raw_content: bool = False,
    ) -> list[Any]:
        contents: list[Any] = []
        pending_tool_parts: list[Any] = []

        def flush_tool_parts() -> None:
            if pending_tool_parts:
                contents.append(types.Content(role=tool_role, parts=list(pending_tool_parts)))
                pending_tool_parts.clear()

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                resp_payload = msg.get("response_dict")
                if resp_payload is None:
                    raw_c = msg.get("content", "")
                    try:
                        parsed = json.loads(raw_c) if isinstance(raw_c, str) else raw_c
                        resp_payload = parsed if isinstance(parsed, dict) else {"result": parsed}
                    except Exception:
                        resp_payload = {"result": str(raw_c)}
                pending_tool_parts.append(
                    types.Part.from_function_response(
                        name=str(msg["name"]),
                        response=resp_payload,
                        id=msg.get("tool_call_id"),
                    )
                )
                continue

            flush_tool_parts()
            if role == "assistant":
                if not strip_raw_content and msg.get("raw_content") is not None:
                    contents.append(msg["raw_content"])
                    continue
                parts: list[Any] = []
                text = msg.get("content", "")
                if text:
                    parts.append(types.Part.from_text(text=str(text)))
                for tc in msg.get("tool_calls", []):
                    parts.append(types.Part.from_function_call(name=tc["name"], args=tc.get("arguments") or {}))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                continue

            text = msg.get("content", "")
            if text:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(text))]))

        flush_tool_parts()
        if images:
            img_parts = [types.Part.from_bytes(data=img.data, mime_type=img.mime_type) for img in images]
            if contents and contents[-1].role == "user":
                contents[-1].parts.extend(img_parts)
            else:
                contents.append(types.Content(role="user", parts=img_parts))
        return contents

    def invoke(
        self,
        *,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        timeout_s: float = 60.0,
    ) -> ModelResponse:
        from google.genai import types

        if not model_id:
            raise ConfigurationError("Gemini model_id is empty. Configure PRIMARY_MODEL / VISION_MODEL.")

        tool_objs = None
        if tools:
            decls = [
                types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=t.parameters_json_schema,
                )
                for t in tools
            ]
            tool_objs = [types.Tool(function_declarations=decls)]

        gen_cfg_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt or None,
            "response_mime_type": "application/json" if response_format == "json" else "text/plain",
            "tools": tool_objs,
            "http_options": types.HttpOptions(timeout=int(timeout_s * 1000)),
        }
        if model_id.startswith("gemma-4"):
            gen_cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        cfg = types.GenerateContentConfig(**gen_cfg_kwargs)

        tool_role = self._resolve_tool_role(model_id)
        strip_raw = False
        has_raw = any(m.get("raw_content") is not None for m in messages)
        contents = self._build_contents(
            types=types, messages=messages, images=images, tool_role=tool_role, strip_raw_content=strip_raw
        )

        for _compat_try in range(3):
            try:
                resp = self._client.models.generate_content(model=model_id, contents=contents, config=cfg)
                break
            except Exception as exc:
                msg = redact_secrets(str(exc), [self._api_key])
                low = msg.lower()
                if tool_role == "tool" and "role 'tool' is not supported" in low:
                    if not hasattr(self, "_tool_role_overrides"):
                        self._tool_role_overrides = {}
                    self._tool_role_overrides[model_id] = "user"
                    tool_role = "user"
                    contents = self._build_contents(
                        types=types, messages=messages, images=images, tool_role=tool_role, strip_raw_content=strip_raw
                    )
                    continue
                if (
                    has_raw
                    and not strip_raw
                    and ("invalid_argument" in low or "400" in low)
                    and any(k in low for k in ("thought", "signature", "content", "part"))
                ):
                    strip_raw = True
                    contents = self._build_contents(
                        types=types, messages=messages, images=images, tool_role=tool_role, strip_raw_content=True
                    )
                    continue
                if _is_transient_error_msg(msg):
                    raise ProviderTransientError(msg) from exc
                raise ProviderPermanentError(msg) from exc

        tool_calls: list[ToolCallRequest] = []
        if getattr(resp, "function_calls", None):
            for idx, fc in enumerate(resp.function_calls):
                tool_calls.append(
                    ToolCallRequest(
                        call_id=getattr(fc, "id", None) or f"tc_{idx}",
                        name=fc.name,
                        arguments=dict(fc.args or {}),
                    )
                )

        um = getattr(resp, "usage_metadata", None)
        if um is not None and (getattr(um, "prompt_token_count", None) is not None or getattr(um, "candidates_token_count", None) is not None):
            in_tok = getattr(um, "prompt_token_count", None)
            out_tok = getattr(um, "candidates_token_count", None)
            tot_tok = getattr(um, "total_token_count", None)
            usage = TokenUsage(
                input_tokens=int(in_tok) if in_tok is not None else None,
                output_tokens=int(out_tok) if out_tok is not None else None,
                total_tokens=int(tot_tok) if tot_tok is not None else None,
                is_usage_available=True,
            )
        else:
            usage = TokenUsage(is_usage_available=False)

        candidates = getattr(resp, "candidates", None) or []
        raw_content = getattr(candidates[0], "content", None) if candidates else None

        return ModelResponse(
            text=getattr(resp, "text", None) or "",
            tool_calls=tool_calls,
            provider="gemini",
            model_id=model_id,
            usage=usage,
            raw_content=raw_content,
        )


class OpenAIModelAdapter:
    """OpenAI and OpenAI-compatible (e.g., Groq) adapter backed by the official openai SDK."""

    provider_name: ProviderName = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        provider_name: ProviderName = "openai",
    ) -> None:
        if not api_key:
            env_name = "GROQ_API_KEY" if provider_name == "groq" else "OPENAI_API_KEY"
            raise ConfigurationError(f"{env_name} is not configured.")
        self._api_key = api_key
        self.provider_name = provider_name
        self._base_url = base_url
        self.last_rate_limits: dict[str, dict[str, str]] = {}
        self._rl_lock = threading.Lock()
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url or None)

    def invoke(
        self,
        *,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        timeout_s: float = 60.0,
    ) -> ModelResponse:
        if not model_id:
            raise ConfigurationError("OpenAI-compatible model_id is empty. Configure PRIMARY_MODEL / VISION_MODEL.")

        chat_msgs: list[dict[str, Any]] = []
        if system_prompt:
            chat_msgs.append({"role": "system", "content": system_prompt})
        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            if role == "tool":
                content_str = msg.get("content")
                if content_str is None:
                    content_str = json.dumps(msg.get("response_dict", {}), ensure_ascii=False)
                chat_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", ""),
                        "content": str(content_str),
                    }
                )
            elif role == "assistant" and msg.get("tool_calls"):
                chat_msgs.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc["call_id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif images and idx == len(messages) - 1 and role == "user":
                parts: list[dict[str, Any]] = [{"type": "text", "text": str(msg.get("content", ""))}]
                for img in images:
                    b64 = base64.b64encode(img.data).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:{img.mime_type};base64,{b64}"}})
                chat_msgs.append({"role": "user", "content": parts})
            else:
                chat_msgs.append({"role": role, "content": msg.get("content", "")})

        kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": chat_msgs,
            "timeout": timeout_s,
        }
        if response_format == "json" and not tools:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_json_schema,
                    },
                }
                for t in tools
            ]

        prov_name = getattr(self, "provider_name", "openai")
        try:
            raw_api = getattr(self._client.chat.completions, "with_raw_response", None)
            if raw_api is not None and callable(getattr(raw_api, "create", None)):
                raw_resp = raw_api.create(**kwargs)
                headers = getattr(raw_resp, "headers", None) or {}
                rl_info = {
                    str(k).lower(): str(v)
                    for k, v in headers.items()
                    if str(k).lower().startswith("x-ratelimit-") or str(k).lower() == "retry-after"
                }
                if rl_info:
                    rl_lock = getattr(self, "_rl_lock", None)
                    rl_map = getattr(self, "last_rate_limits", None)
                    if rl_map is not None:
                        if rl_lock is not None:
                            with rl_lock:
                                rl_map[model_id] = rl_info
                        else:
                            rl_map[model_id] = rl_info
                resp = raw_resp.parse()
            else:
                resp = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            msg = redact_secrets(str(exc), [self._api_key])
            low = msg.lower()
            if _is_transient_error_msg(msg) or "connection" in low:
                raise ProviderTransientError(msg) from exc
            raise ProviderPermanentError(msg) from exc

        choice = resp.choices[0]
        tool_calls: list[ToolCallRequest] = []
        if getattr(choice.message, "tool_calls", None):
            for tc in choice.message.tool_calls:
                tool_calls.append(
                    ToolCallRequest(
                        call_id=tc.id,
                        name=tc.function.name,
                        arguments=json.loads(tc.function.arguments or "{}"),
                    )
                )

        u = getattr(resp, "usage", None)
        if u is not None:
            usage = TokenUsage(
                input_tokens=getattr(u, "prompt_tokens", None),
                output_tokens=getattr(u, "completion_tokens", None),
                total_tokens=getattr(u, "total_tokens", None),
                is_usage_available=True,
            )
        else:
            usage = TokenUsage(is_usage_available=False)

        return ModelResponse(
            text=choice.message.content or "",
            tool_calls=tool_calls,
            provider=prov_name,
            model_id=model_id,
            usage=usage,
            finish_reason=choice.finish_reason,
        )


@dataclass
class MockCallRecord:
    model_id: str
    system_prompt: str
    messages: list[dict[str, Any]]
    response_format: str
    tools: list[ToolDeclaration] | None
    images_count: int


class MockModelAdapter:
    """Offline deterministic test adapter supporting scripted responses and faults."""

    provider_name: ProviderName = "mock"

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[MockCallRecord] = []

    def invoke(
        self,
        *,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        timeout_s: float = 60.0,
    ) -> ModelResponse:
        rec = MockCallRecord(
            model_id=model_id,
            system_prompt=system_prompt,
            messages=messages,
            response_format=response_format,
            tools=tools,
            images_count=len(images or []),
        )
        self.calls.append(rec)
        return self.handler(
            model_id=model_id,
            system_prompt=system_prompt,
            messages=messages,
            response_format=response_format,
            tools=tools,
            images=images,
            timeout_s=timeout_s,
        )


def estimate_request_tokens(
    system_prompt: str,
    messages: list[dict[str, Any]],
    images: list[ImageInput] | None = None,
    tools: list[ToolDeclaration] | None = None,
) -> int:
    """Lightweight pre-flight input token estimate for TPM quota pacing (including tool schemas)."""
    chars = len(system_prompt or "")
    for m in messages:
        chars += len(str(m.get("content", "")))
        if m.get("response_dict") is not None:
            chars += len(json.dumps(m["response_dict"], ensure_ascii=False))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    if tools:
        chars += len(json.dumps([t.model_dump() for t in tools], ensure_ascii=False))
    tok = max(1, chars // 4) + (len(images or []) * 1100)
    return tok


class ModelQuotaRouter:
    """Thread-safe RPM, TPM, and RPD (1:30 PM IST reset) quota tracker and model router."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        sleep_fn: Any = time.sleep,
        now_utc_fn: Callable[[], datetime] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self._sleep = sleep_fn
        self._now_utc = now_utc_fn or (lambda: datetime.now(timezone.utc))
        self._mono = monotonic_fn or time.monotonic
        self._lock = threading.Lock()
        self._windows: dict[str, deque[list[Any]]] = {}  # model_id -> deque of [mono_ts, tokens, res_id]
        self._cooldowns: dict[str, float] = {}  # model_id -> mono_ts
        self._daily_counts: dict[str, int] = {}  # model_id -> used today
        self._rpd_exhausted: set[str] = set()
        self._day_id: str = current_quota_day_id(self._now_utc())
        self._state_path = Path(config.quota_state_path) if config.quota_state_path else None
        if self._state_path is not None:
            self._load_state_locked()

    def _rollover_if_needed_locked(self) -> None:
        cur_day = current_quota_day_id(self._now_utc())
        if cur_day != self._day_id:
            self._day_id = cur_day
            self._daily_counts.clear()
            self._rpd_exhausted.clear()
            self._save_state_locked()

    def _load_state_locked(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if raw.get("quota_day_id") == self._day_id:
                self._daily_counts = {str(k): int(v) for k, v in (raw.get("daily_counts") or {}).items()}
                self._rpd_exhausted = {str(m) for m in (raw.get("rpd_exhausted") or [])}
        except Exception:
            pass

    def _save_state_locked(self) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "quota_day_id": self._day_id,
                "next_reset_utc": next_quota_reset_utc(self._now_utc()).isoformat(),
                "daily_counts": self._daily_counts,
                "rpd_exhausted": sorted(self._rpd_exhausted),
            }
            fd, tmp_name = tempfile.mkstemp(prefix="tmp_q_", suffix=".json", dir=str(self._state_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(payload, indent=2))
                os.replace(tmp_name, self._state_path)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        except Exception:
            pass

    def _prune_window_locked(self, model_id: str, now_mono: float) -> deque[list[Any]]:
        dq = self._windows.setdefault(model_id, deque())
        cutoff = now_mono - 60.0
        while dq and dq[0][0] <= cutoff:
            dq.popleft()
        return dq

    def _supports_request(self, model_id: str, *, requires_tools: bool, requires_json: bool, requires_vision: bool) -> bool:
        spec = self.config.model_quotas.get(model_id)
        if spec is None:
            return True
        if requires_tools and not spec.supports_tools:
            return False
        if requires_json and not spec.supports_json:
            return False
        if requires_vision and not spec.supports_vision:
            return False
        return True

    def _ready_time_locked(self, model_id: str, est_tokens: int, now_mono: float) -> tuple[bool, float]:
        """Return (is_eligible_today, ready_at_mono)."""
        if model_id in self._rpd_exhausted:
            return False, float("inf")
        spec = self.config.model_quotas.get(model_id)
        if spec and spec.rpd is not None and self._daily_counts.get(model_id, 0) >= spec.rpd:
            self._rpd_exhausted.add(model_id)
            return False, float("inf")

        ready_at = max(now_mono, self._cooldowns.get(model_id, 0.0))
        if spec is None:
            return True, ready_at

        if spec.tpm is not None:
            # Guard low-TPM models (e.g. Gemma 15K TPM) against oversized single requests before sending
            single_max = int(spec.tpm * 0.92) if spec.tpm <= 30000 else spec.tpm
            if est_tokens > single_max:
                return False, float("inf")

        dq = self._prune_window_locked(model_id, now_mono)
        if spec.rpm is not None and len(dq) >= spec.rpm:
            idx = len(dq) - spec.rpm
            ready_at = max(ready_at, dq[idx][0] + 60.05)

        if spec.tpm is not None and dq:
            used_tok = sum(item[1] for item in dq)
            if used_tok + est_tokens > spec.tpm:
                rem = used_tok + est_tokens - spec.tpm
                acc = 0
                for item in dq:
                    acc += item[1]
                    if acc >= rem:
                        ready_at = max(ready_at, item[0] + 60.05)
                        break
        return True, ready_at

    def select_and_reserve(
        self,
        candidates: list[str],
        *,
        requires_tools: bool = False,
        requires_json: bool = False,
        requires_vision: bool = False,
        est_tokens: int = 100,
        exclude: set[str] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, str]:
        """Select highest-priority eligible model with RPM/TPM/RPD headroom and reserve a slot."""
        eligible = [
            m
            for m in candidates
            if m not in (exclude or ())
            and self._supports_request(
                m,
                requires_tools=requires_tools,
                requires_json=requires_json,
                requires_vision=requires_vision,
            )
        ]
        if not eligible:
            raise RetryExhaustedError("No candidate models satisfy request capabilities or exclusions.")

        waited_total = 0.0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Model request cancelled.")
            with self._lock:
                self._rollover_if_needed_locked()
                now_mono = self._mono()
                best_model: str | None = None
                best_ready = float("inf")
                any_daily_left = False
                for mid in eligible:
                    ok_today, ready_at = self._ready_time_locked(mid, est_tokens, now_mono)
                    if not ok_today:
                        continue
                    any_daily_left = True
                    if ready_at <= now_mono:
                        best_model = mid
                        best_ready = now_mono
                        break
                    if ready_at < best_ready:
                        best_ready = ready_at
                        best_model = mid

                if not any_daily_left or best_model is None:
                    # Distinguish RPD exhaustion from oversized-request TPM rejection
                    all_rpd_exhausted = all(
                        (mid in self._rpd_exhausted)
                        or (
                            (s := self.config.model_quotas.get(mid)) is not None
                            and s.rpd is not None
                            and self._daily_counts.get(mid, 0) >= s.rpd
                        )
                        for mid in eligible
                    )
                    if all_rpd_exhausted:
                        nxt = next_quota_reset_utc(self._now_utc()).isoformat()
                        raise RetryExhaustedError(
                            f"All candidate models exhausted RPD quota for day {self._day_id}; next reset at {nxt} (1:30 PM IST)."
                        )
                    raise RetryExhaustedError(
                        f"Request estimated at {est_tokens} tokens exceeds single-request TPM limits of remaining eligible models {eligible}."
                    )

                wait_s = max(0.0, best_ready - now_mono)
                if wait_s == 0.0:
                    res_id = str(uuid.uuid4())
                    dq = self._prune_window_locked(best_model, now_mono)
                    dq.append([now_mono, est_tokens, res_id])
                    self._daily_counts[best_model] = self._daily_counts.get(best_model, 0) + 1
                    self._save_state_locked()
                    return best_model, res_id

            if waited_total + wait_s > self.config.max_quota_wait_s:
                raise RetryExhaustedError(
                    f"Quota wait ({wait_s:.1f}s) exceeds max_quota_wait_s ({self.config.max_quota_wait_s}s) for {eligible}."
                )
            sleep_chunk = min(wait_s + 0.05, 5.0)
            self._sleep(sleep_chunk)
            waited_total += sleep_chunk

    def record_actual_usage(self, model_id: str, res_id: str, usage: TokenUsage) -> None:
        if not usage.is_usage_available:
            return
        actual = usage.input_tokens if usage.input_tokens is not None else (usage.total_tokens or 0)
        with self._lock:
            dq = self._windows.get(model_id)
            if not dq:
                return
            for item in dq:
                if item[2] == res_id:
                    item[1] = max(0, int(actual))
                    break

    def mark_transient_failure(self, model_id: str, err_msg: str) -> None:
        is_daily, retry_s = classify_rate_limit_error(err_msg)
        with self._lock:
            self._rollover_if_needed_locked()
            if is_daily:
                self._rpd_exhausted.add(model_id)
                self._save_state_locked()
                return
            low = err_msg.lower()
            default_cd = 15.0 if ("429" in low or "rate" in low or "quota" in low) else 8.0
            cd = max(1.0, min(65.0, retry_s if retry_s is not None else default_cd))
            self._cooldowns[model_id] = max(self._cooldowns.get(model_id, 0.0), self._mono() + cd)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._rollover_if_needed_locked()
            now_mono = self._mono()
            models_info: dict[str, Any] = {}
            all_m = set(self.config.model_quotas) | set(self._daily_counts) | self._rpd_exhausted
            for mid in sorted(all_m):
                dq = self._prune_window_locked(mid, now_mono)
                spec = self.config.model_quotas.get(mid)
                models_info[mid] = {
                    "rpd_used": self._daily_counts.get(mid, 0),
                    "rpd_limit": spec.rpd if spec else None,
                    "rpd_exhausted": mid in self._rpd_exhausted,
                    "rpm_window_used": len(dq),
                    "rpm_limit": spec.rpm if spec else None,
                    "tpm_window_used": sum(x[1] for x in dq),
                    "tpm_limit": spec.tpm if spec else None,
                    "cooldown_remaining_s": round(max(0.0, self._cooldowns.get(mid, 0.0) - now_mono), 2),
                }
            return {
                "quota_day_id": self._day_id,
                "next_reset_utc": next_quota_reset_utc(self._now_utc()).isoformat(),
                "models": models_info,
            }


class RuntimeModelClient:
    """Provider-independent orchestrator handling concurrency, quota routing, retries, fallback, and accounting."""

    def __init__(
        self,
        config: ModelConfig,
        adapter: ProviderAdapter | None = None,
        ledger: UsageLedger | None = None,
        sleep_fn: Any = time.sleep,
        router: ModelQuotaRouter | None = None,
    ) -> None:
        self.config = config
        self.ledger = ledger or UsageLedger()
        self._sem = threading.Semaphore(config.max_concurrency)
        self._sleep = sleep_fn
        self.router = router or ModelQuotaRouter(config, sleep_fn=sleep_fn)
        self.groq_adapter: OpenAIModelAdapter | None = None
        if adapter is not None:
            self.adapter = adapter
        elif config.provider == "gemini":
            self.adapter = GeminiModelAdapter(config.gemini_api_key)
            if config.groq_api_key:
                self.groq_adapter = OpenAIModelAdapter(
                    config.groq_api_key,
                    base_url=config.groq_base_url,
                    provider_name="groq",
                )
        elif config.provider == "openai":
            self.adapter = OpenAIModelAdapter(
                config.openai_api_key,
                base_url=config.openai_base_url or None,
                provider_name="openai",
            )
            if config.groq_api_key:
                self.groq_adapter = OpenAIModelAdapter(
                    config.groq_api_key,
                    base_url=config.groq_base_url,
                    provider_name="groq",
                )
        elif config.provider == "groq":
            self.adapter = OpenAIModelAdapter(
                config.groq_api_key,
                base_url=config.groq_base_url,
                provider_name="groq",
            )
            self.groq_adapter = self.adapter
        else:
            raise ConfigurationError(f"Unsupported provider without explicit adapter: {config.provider}")

    def _secrets(self) -> list[str]:
        return [s for s in (self.config.gemini_api_key, self.config.openai_api_key, self.config.groq_api_key) if s]

    def _resolve_adapter_and_model(self, model_id: str) -> tuple[ProviderAdapter, str]:
        if model_id.startswith("groq/") and self.groq_adapter is not None:
            return self.groq_adapter, model_id[len("groq/"):]
        return self.adapter, model_id

    def _use_quota_routing(self, role: ModelRole) -> bool:
        return bool(
            self.config.model_quotas
            or self.config.primary_candidates
            or self.config.compact_candidates
            or self.config.vision_candidates
            or self.config.fallback_candidates
        ) and len(self.config.candidate_chain(role)) >= 1

    def _invoke_with_retries(
        self,
        *,
        model_id: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"],
        tools: list[ToolDeclaration] | None,
        images: list[ImageInput] | None,
        cancel_event: threading.Event | None,
    ) -> tuple[ModelResponse, int]:
        last_exc: Exception | None = None
        for attempt in range(1, self.config.max_retries + 2):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Model request cancelled.")
            try:
                adapter, api_model_id = self._resolve_adapter_and_model(model_id)
                with self._sem:
                    resp = adapter.invoke(
                        model_id=api_model_id,
                        system_prompt=system_prompt,
                        messages=messages,
                        response_format=response_format,
                        tools=tools,
                        images=images,
                        timeout_s=self.config.request_timeout_s,
                    )
                resp.model_id = model_id
                return resp, attempt
            except ProviderTransientError as exc:
                last_exc = exc
                if attempt <= self.config.max_retries:
                    delay = self.config.backoff_base_s * (2 ** (attempt - 1)) + random.uniform(0.0, 0.05)
                    self._sleep(delay)
                    continue
                raise RetryExhaustedError(redact_secrets(str(exc), self._secrets())) from exc
            except ProviderPermanentError:
                raise
            except Exception as exc:
                raise ProviderPermanentError(redact_secrets(str(exc), self._secrets())) from exc

        raise RetryExhaustedError(redact_secrets(str(last_exc or "retry exhausted"), self._secrets()))

    def _call_routed(
        self,
        *,
        role: ModelRole,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"],
        tools: list[ToolDeclaration] | None,
        images: list[ImageInput] | None,
        cancel_event: threading.Event | None,
        on_attempt: Callable[[str], None] | None,
        extra_ledger: UsageLedger | None,
    ) -> ModelResponse:
        candidates = self.config.candidate_chain(role)
        if not candidates:
            raise ConfigurationError(f"No model configured for role={role}.")
        preferred = candidates[0]
        est_tokens = estimate_request_tokens(system_prompt, messages, images, tools=tools)
        t0 = time.monotonic()

        tried_failed: set[str] = set()
        fallback_reason: str | None = None
        attempts_total = 0
        last_exc: Exception | None = None
        max_rounds = max(len(candidates) * max(1, self.config.max_retries + 1), len(candidates))

        for _ in range(max_rounds):
            if len(tried_failed) >= len(candidates):
                tried_failed.clear()
            if on_attempt is not None:
                on_attempt(f"{'fallback' if fallback_reason else 'primary'}:{role}")
            try:
                model_id, res_id = self.router.select_and_reserve(
                    candidates,
                    requires_tools=bool(tools),
                    requires_json=(response_format == "json"),
                    requires_vision=bool(images),
                    est_tokens=est_tokens,
                    exclude=tried_failed,
                    cancel_event=cancel_event,
                )
            except RetryExhaustedError as exc:
                if tried_failed and len(tried_failed) < len(candidates):
                    tried_failed.clear()
                    continue
                self._record_error(role, preferred, bool(fallback_reason), fallback_reason, last_exc or exc, t0, extra_ledger=extra_ledger)
                raise

            used_fb = model_id != preferred or bool(fallback_reason)
            attempts_total += 1
            try:
                adapter, api_model_id = self._resolve_adapter_and_model(model_id)
                with self._sem:
                    resp = adapter.invoke(
                        model_id=api_model_id,
                        system_prompt=system_prompt,
                        messages=messages,
                        response_format=response_format,
                        tools=tools,
                        images=images,
                        timeout_s=self.config.request_timeout_s,
                    )
                resp.model_id = model_id
                self.router.record_actual_usage(model_id, res_id, resp.usage)
                return self._finalize_response(
                    resp=resp,
                    role=role,
                    used_fallback=used_fb,
                    fallback_reason=fallback_reason,
                    attempts=attempts_total,
                    t0=t0,
                    extra_ledger=extra_ledger,
                )
            except ProviderTransientError as exc:
                msg = redact_secrets(str(exc), self._secrets())
                last_exc = exc
                fallback_reason = fallback_reason or msg
                self.router.mark_transient_failure(model_id, msg)
                tried_failed.add(model_id)
                if attempts_total >= max_rounds:
                    self._record_error(role, model_id, used_fb, fallback_reason, exc, t0, extra_ledger=extra_ledger)
                    raise RetryExhaustedError(msg) from exc
                if len(tried_failed) >= len(candidates):
                    delay = self.config.backoff_base_s * (2 ** min(attempts_total - 1, 4)) + random.uniform(0.0, 0.05)
                    self._sleep(delay)
            except ProviderPermanentError as exc:
                msg = redact_secrets(str(exc), self._secrets())
                last_exc = exc
                fallback_reason = fallback_reason or msg
                tried_failed.add(model_id)
                if len(tried_failed) >= len(candidates):
                    self._record_error(role, model_id, used_fb, fallback_reason, exc, t0, extra_ledger=extra_ledger)
                    raise
            except Exception as exc:
                msg = redact_secrets(str(exc), self._secrets())
                self._record_error(role, model_id, used_fb, fallback_reason, exc, t0, extra_ledger=extra_ledger)
                raise ProviderPermanentError(msg) from exc

        self._record_error(role, preferred, bool(fallback_reason), fallback_reason, last_exc or RetryExhaustedError("routed retries exhausted"), t0, extra_ledger=extra_ledger)
        raise RetryExhaustedError(redact_secrets(str(last_exc or "routed retries exhausted"), self._secrets()))

    def _finalize_response(
        self,
        *,
        resp: ModelResponse,
        role: ModelRole,
        used_fallback: bool,
        fallback_reason: str | None,
        attempts: int,
        t0: float,
        extra_ledger: UsageLedger | None,
    ) -> ModelResponse:
        latency_ms = int((time.monotonic() - t0) * 1000)
        cost = estimate_cost(resp.usage, resp.model_id, self.config.pricing)
        resp.used_fallback = used_fallback
        resp.fallback_reason = fallback_reason
        resp.estimated_cost_usd = cost
        resp.latency_ms = latency_ms
        resp.attempts = attempts

        trace_obj = ModelCallTrace(
            trace_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            role=role,
            provider=resp.provider,
            model_id=resp.model_id,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            attempts=attempts,
            latency_ms=latency_ms,
            usage=resp.usage,
            estimated_cost_usd=cost,
            tool_calls_emitted=[tc.name for tc in resp.tool_calls],
        )
        self.ledger.record(trace_obj)
        if extra_ledger is not None:
            extra_ledger.record(trace_obj)
        return resp

    def call(
        self,
        *,
        role: ModelRole,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        cancel_event: threading.Event | None = None,
        on_attempt: Callable[[str], None] | None = None,
        extra_ledger: UsageLedger | None = None,
    ) -> ModelResponse:
        """Execute a model call with quota-aware routing, retries, optional fallback, and usage tracing."""
        if self._use_quota_routing(role):
            return self._call_routed(
                role=role,
                system_prompt=system_prompt,
                messages=messages,
                response_format=response_format,
                tools=tools,
                images=images,
                cancel_event=cancel_event,
                on_attempt=on_attempt,
                extra_ledger=extra_ledger,
            )

        primary_model = self.config.resolve_model(role)
        if not primary_model:
            raise ConfigurationError(f"No model configured for role={role}.")

        t0 = time.monotonic()
        used_fallback = False
        fallback_reason: str | None = None

        try:
            if on_attempt is not None:
                on_attempt(f"primary:{role}")
            resp, attempts = self._invoke_with_retries(
                model_id=primary_model,
                system_prompt=system_prompt,
                messages=messages,
                response_format=response_format,
                tools=tools,
                images=images,
                cancel_event=cancel_event,
            )
        except (RetryExhaustedError, ProviderPermanentError) as exc:
            fb_model = self.config.resolve_model("fallback")
            if fb_model and fb_model != primary_model and role != "fallback":
                used_fallback = True
                fallback_reason = redact_secrets(str(exc), self._secrets())
                try:
                    if on_attempt is not None:
                        on_attempt(f"fallback:{role}")
                    resp, attempts = self._invoke_with_retries(
                        model_id=fb_model,
                        system_prompt=system_prompt,
                        messages=messages,
                        response_format=response_format,
                        tools=tools,
                        images=images,
                        cancel_event=cancel_event,
                    )
                except ModelBudgetExhaustedError:
                    raise
                except Exception as fb_exc:
                    self._record_error(role, fb_model, True, fallback_reason, fb_exc, t0, extra_ledger=extra_ledger)
                    raise
            else:
                self._record_error(role, primary_model, False, None, exc, t0, extra_ledger=extra_ledger)
                raise

        return self._finalize_response(
            resp=resp,
            role=role,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            attempts=attempts,
            t0=t0,
            extra_ledger=extra_ledger,
        )

    def _record_error(
        self,
        role: ModelRole,
        model_id: str,
        used_fallback: bool,
        fallback_reason: str | None,
        exc: Exception,
        t0: float,
        extra_ledger: UsageLedger | None = None,
    ) -> None:
        err_trace = ModelCallTrace(
            trace_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            role=role,
            provider=self.adapter.provider_name,
            model_id=model_id,
            used_fallback=used_fallback,
            fallback_reason=fallback_reason,
            latency_ms=int((time.monotonic() - t0) * 1000),
            usage=TokenUsage(is_usage_available=False),
            error=redact_secrets(str(exc), self._secrets()),
        )
        self.ledger.record(err_trace)
        if extra_ledger is not None:
            extra_ledger.record(err_trace)

    def generate_text(self, system_prompt: str, user_prompt: str, role: ModelRole = "primary") -> ModelResponse:
        return self.call(role=role, system_prompt=system_prompt, messages=[{"role": "user", "content": user_prompt}], response_format="text")

    def complete_json(self, system_prompt: str, user_prompt: str, schema_name: str = "", role: ModelRole = "primary") -> str:
        """Implement Phase 2 TextCompletionPort using structured JSON mode."""
        resp = self.call(role=role, system_prompt=system_prompt, messages=[{"role": "user", "content": user_prompt}], response_format="json")
        return resp.text

    def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDeclaration],
        role: ModelRole = "primary",
    ) -> ModelResponse:
        return self.call(role=role, system_prompt=system_prompt, messages=messages, response_format="text", tools=tools)

    def inspect_images(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[ImageInput],
        response_format: Literal["text", "json"] = "json",
    ) -> ModelResponse:
        return self.call(
            role="vision",
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            response_format=response_format,
            images=images,
        )


def verify_groq_quotas(
    config: ModelConfig,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Query Groq OpenAI-compatible /models and probe configured models for live x-ratelimit-* headers."""
    if not config.groq_api_key:
        raise ConfigurationError("GROQ_API_KEY is not configured.")
    adapter = OpenAIModelAdapter(
        config.groq_api_key,
        base_url=config.groq_base_url,
        provider_name="groq",
    )
    available_ids = sorted(m.id for m in adapter._client.models.list().data)
    targets = models or [
        m[len("groq/"):] if m.startswith("groq/") else m
        for m in (
            config.candidate_chain("primary")
            + config.candidate_chain("compact")
            + config.candidate_chain("vision")
            + config.candidate_chain("fallback")
        )
        if m.startswith("groq/") or config.provider == "groq"
    ]
    dedup_targets = list(dict.fromkeys(targets))
    if not dedup_targets:
        dedup_targets = [
            m
            for m in (
                "llama-3.3-70b-versatile",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "llama-3.1-8b-instant",
            )
            if m in available_ids
        ]

    probed: dict[str, Any] = {}
    for mid in dedup_targets:
        if mid not in available_ids:
            probed[mid] = {"available": False, "error": "model_not_in_groq_catalog"}
            continue
        try:
            raw_resp = adapter._client.chat.completions.with_raw_response.create(
                model=mid,
                messages=[{"role": "user", "content": "OK"}],
                max_tokens=4,
                timeout=config.request_timeout_s,
            )
            headers = {
                str(k).lower(): str(v)
                for k, v in (getattr(raw_resp, "headers", None) or {}).items()
                if str(k).lower().startswith("x-ratelimit-") or str(k).lower() == "retry-after"
            }
            parsed = raw_resp.parse()
            probed[mid] = {
                "available": True,
                "rate_limits": headers,
                "usage": {
                    "prompt_tokens": getattr(parsed.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(parsed.usage, "completion_tokens", None),
                }
                if getattr(parsed, "usage", None) is not None
                else None,
            }
        except Exception as exc:
            probed[mid] = {
                "available": True,
                "probe_error": redact_secrets(str(exc), [config.groq_api_key]),
            }
    return {
        "base_url": config.groq_base_url,
        "available_models_count": len(available_ids),
        "available_models": available_ids,
        "probed": probed,
    }


class ScopedModelClient:
    """Per-case proxy around RuntimeModelClient enforcing a shared CallBudget across threads/tools."""

    def __init__(self, inner: RuntimeModelClient, budget: CallBudget) -> None:
        self._inner = inner
        self.budget = budget
        self.case_ledger = UsageLedger()
        self.config = inner.config
        self.ledger = inner.ledger
        self.adapter = inner.adapter
        self.router = inner.router

    def call(
        self,
        *,
        role: ModelRole,
        system_prompt: str,
        messages: list[dict[str, Any]],
        response_format: Literal["text", "json"] = "text",
        tools: list[ToolDeclaration] | None = None,
        images: list[ImageInput] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelResponse:
        return self._inner.call(
            role=role,
            system_prompt=system_prompt,
            messages=messages,
            response_format=response_format,
            tools=tools,
            images=images,
            cancel_event=cancel_event,
            on_attempt=self.budget.consume,
            extra_ledger=self.case_ledger,
        )

    def generate_text(self, system_prompt: str, user_prompt: str, role: ModelRole = "primary") -> ModelResponse:
        return self.call(
            role=role,
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            response_format="text",
        )

    def complete_json(self, system_prompt: str, user_prompt: str, schema_name: str = "", role: ModelRole = "primary") -> str:
        resp = self.call(
            role=role,
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            response_format="json",
        )
        return resp.text

    def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolDeclaration],
        role: ModelRole = "primary",
    ) -> ModelResponse:
        return self.call(
            role=role,
            system_prompt=system_prompt,
            messages=messages,
            response_format="text",
            tools=tools,
        )

    def inspect_images(
        self,
        system_prompt: str,
        user_prompt: str,
        images: list[ImageInput],
        response_format: Literal["text", "json"] = "json",
    ) -> ModelResponse:
        return self.call(
            role="vision",
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            response_format=response_format,
            images=images,
        )


def verify_groq_quotas(
    config: ModelConfig,
    models: list[str] | None = None,
) -> dict[str, Any]:
    """Query Groq OpenAI-compatible /models and probe configured models for live x-ratelimit-* headers."""
    if not config.groq_api_key:
        raise ConfigurationError("GROQ_API_KEY is not configured.")
    adapter = OpenAIModelAdapter(
        config.groq_api_key,
        base_url=config.groq_base_url,
        provider_name="groq",
    )
    available_ids = sorted(m.id for m in adapter._client.models.list().data)
    targets = models or [
        m[len("groq/"):] if m.startswith("groq/") else m
        for m in (
            config.candidate_chain("primary")
            + config.candidate_chain("compact")
            + config.candidate_chain("vision")
            + config.candidate_chain("fallback")
        )
        if m.startswith("groq/") or config.provider == "groq"
    ]
    dedup_targets = list(dict.fromkeys(targets))
    if not dedup_targets:
        dedup_targets = [
            m
            for m in (
                "llama-3.3-70b-versatile",
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "llama-3.1-8b-instant",
            )
            if m in available_ids
        ]

    probed: dict[str, Any] = {}
    for mid in dedup_targets:
        if mid not in available_ids:
            probed[mid] = {"available": False, "error": "model_not_in_groq_catalog"}
            continue
        try:
            raw_resp = adapter._client.chat.completions.with_raw_response.create(
                model=mid,
                messages=[{"role": "user", "content": "OK"}],
                max_tokens=4,
                timeout=config.request_timeout_s,
            )
            headers = {
                str(k).lower(): str(v)
                for k, v in (getattr(raw_resp, "headers", None) or {}).items()
                if str(k).lower().startswith("x-ratelimit-") or str(k).lower() == "retry-after"
            }
            parsed = raw_resp.parse()
            probed[mid] = {
                "available": True,
                "rate_limits": headers,
                "usage": {
                    "prompt_tokens": getattr(parsed.usage, "prompt_tokens", None),
                    "completion_tokens": getattr(parsed.usage, "completion_tokens", None),
                }
                if getattr(parsed, "usage", None) is not None
                else None,
            }
        except Exception as exc:
            probed[mid] = {
                "available": True,
                "probe_error": redact_secrets(str(exc), [config.groq_api_key]),
            }
    return {
        "base_url": config.groq_base_url,
        "available_models_count": len(available_ids),
        "available_models": available_ids,
        "probed": probed,
    }
