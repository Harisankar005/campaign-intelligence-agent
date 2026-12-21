"""Phase 6 unit tests for Gemini 3.5 / Gemma compatibility, quota-aware routing, and synthesis extraction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types as gtypes

from code.agent import _extract_json_object
from code.model_client import (
    GeminiModelAdapter,
    ModelConfig,
    ModelQuotaRouter,
    ModelQuotaSpec,
    ModelResponse,
    MockModelAdapter,
    ProviderTransientError,
    RetryExhaustedError,
    RuntimeModelClient,
    TokenUsage,
    ToolDeclaration,
    classify_rate_limit_error,
    current_quota_day_id,
    next_quota_reset_utc,
)

from .conftest import get_available_dataset_dir


def test_quota_day_rollover_at_130pm_ist() -> None:
    # 1:29:59 PM IST = 07:59:59 UTC -> still previous quota day; resets at 08:00:00 UTC today
    before = datetime(2026, 12, 13, 7, 59, 59, tzinfo=timezone.utc)
    assert current_quota_day_id(before) == "2026-12-12"
    assert next_quota_reset_utc(before) == datetime(2026, 12, 13, 8, 0, 0, tzinfo=timezone.utc)

    # 1:30:00 PM IST = 08:00:00 UTC -> new quota day; next reset is tomorrow 08:00:00 UTC
    at_reset = datetime(2026, 12, 13, 8, 0, 0, tzinfo=timezone.utc)
    assert current_quota_day_id(at_reset) == "2026-12-13"
    assert next_quota_reset_utc(at_reset) == datetime(2026, 12, 14, 8, 0, 0, tzinfo=timezone.utc)


def test_rate_limit_error_classification() -> None:
    is_daily, retry_s = classify_rate_limit_error(
        "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: GenerateRequestsPerDayPerProject, retry in 12.5s"
    )
    assert is_daily is True
    assert retry_s == 12.5

    is_daily_rpm, retry_s_rpm = classify_rate_limit_error(
        "429 RESOURCE_EXHAUSTED: GenerateRequestsPerMinutePerProject, retryDelay: 4s"
    )
    assert is_daily_rpm is False
    assert retry_s_rpm == 4.0


def test_quota_router_rpm_tpm_rpd_rotation_and_persistence(tmp_path: Path) -> None:
    state_file = tmp_path / "quota_state.json"
    clock = {"utc": datetime(2026, 12, 13, 7, 55, 0, tzinfo=timezone.utc), "mono": 100.0}

    def sleep_adv(secs: float) -> None:
        clock["mono"] += secs

    cfg = ModelConfig(
        provider="mock",
        primary_model="m1",
        fallback_model="m2",
        primary_candidates=["m1", "m2"],
        model_quotas={
            "m1": ModelQuotaSpec(rpm=1, tpm=500, rpd=2),
            "m2": ModelQuotaSpec(rpm=2, tpm=1000, rpd=5),
        },
        quota_state_path=str(state_file),
        max_quota_wait_s=5.0,
        backoff_base_s=0.001,
    )
    called: list[str] = []

    def handler(**kwargs):
        mid = kwargs["model_id"]
        called.append(mid)
        return ModelResponse(
            text="ok",
            provider="mock",
            model_id=mid,
            usage=TokenUsage(input_tokens=40, output_tokens=10, total_tokens=50, is_usage_available=True),
        )

    router = ModelQuotaRouter(
        cfg,
        sleep_fn=sleep_adv,
        now_utc_fn=lambda: clock["utc"],
        monotonic_fn=lambda: clock["mono"],
    )
    client = RuntimeModelClient(cfg, adapter=MockModelAdapter(handler), sleep_fn=sleep_adv, router=router)

    # First call uses m1 (rpm=1); second immediate call rotates immediately to m2 (no 60s wait!)
    r1 = client.generate_text("sys", "hello 1")
    r2 = client.generate_text("sys", "hello 2")
    assert r1.model_id == "m1"
    assert r2.model_id == "m2"
    assert r2.used_fallback is True
    assert state_file.exists()

    # Advance 61s -> m1 RPM window clears, uses m1's 2nd RPD slot; next call sees m1 RPD=2/2 -> uses m2
    clock["mono"] += 61.0
    r3 = client.generate_text("sys", "hello 3")
    assert r3.model_id == "m1"
    clock["mono"] += 61.0
    r4 = client.generate_text("sys", "hello 4")
    assert r4.model_id == "m2"

    # Reload router from persisted quota_state.json before 1:30 PM IST -> m1 remains RPD-exhausted
    router2 = ModelQuotaRouter(
        cfg,
        sleep_fn=sleep_adv,
        now_utc_fn=lambda: clock["utc"],
        monotonic_fn=lambda: clock["mono"],
    )
    snap2 = router2.snapshot()
    assert snap2["models"]["m1"]["rpd_used"] == 2
    assert snap2["models"]["m2"]["rpd_used"] == 2

    # Advance clock past 1:30 PM IST (08:00 UTC) -> daily counters reset and m1 is primary again!
    clock["utc"] = datetime(2026, 12, 13, 8, 1, 0, tzinfo=timezone.utc)
    snap_after = router2.snapshot()
    assert snap_after["quota_day_id"] == "2026-12-13"
    assert snap_after["models"]["m1"]["rpd_used"] == 0


def test_routed_client_rotates_on_daily_429_without_wasting_retries() -> None:
    cfg = ModelConfig(
        provider="mock",
        primary_model="m1",
        fallback_model="m2",
        primary_candidates=["m1", "m2"],
        model_quotas={
            "m1": ModelQuotaSpec(rpm=15, rpd=500),
            "m2": ModelQuotaSpec(rpm=30, rpd=14400),
        },
        max_retries=3,
        backoff_base_s=0.001,
    )
    calls: list[str] = []

    def handler(**kwargs):
        mid = kwargs["model_id"]
        calls.append(mid)
        if mid == "m1":
            raise ProviderTransientError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay limit reached")
        return ModelResponse(
            text="ok",
            provider="mock",
            model_id=mid,
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15, is_usage_available=True),
        )

    client = RuntimeModelClient(cfg, adapter=MockModelAdapter(handler), sleep_fn=lambda _: None)
    r1 = client.generate_text("sys", "q1")
    r2 = client.generate_text("sys", "q2")
    assert r1.model_id == "m2"
    assert r2.model_id == "m2"
    # m1 was marked RPD-exhausted after first daily-429, so q2 did not waste a call on m1
    assert calls == ["m1", "m2", "m2"]


def test_gemini_35_and_dynamic_tool_role_compatibility() -> None:
    captured_roles: list[tuple[str, str]] = []

    class _DummyModels:
        def generate_content(self, *, model, contents, config):
            tool_c = contents[-1]
            captured_roles.append((model, tool_c.role))
            if model == "gemini-future-quirk" and tool_c.role == "tool":
                raise RuntimeError("400 INVALID_ARGUMENT: Role 'tool' is not supported. Please use a valid role: user, model.")
            return SimpleNamespace(
                text="Budget is 180",
                function_calls=None,
                candidates=[SimpleNamespace(content=gtypes.Content(role="model", parts=[gtypes.Part.from_text(text="Budget is 180")]))],
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
            )

    gem = GeminiModelAdapter.__new__(GeminiModelAdapter)
    gem._api_key = "test"
    gem._tool_role_overrides = {}
    gem._client = SimpleNamespace(models=_DummyModels())

    msgs = [
        {"role": "user", "content": "Check"},
        {"role": "assistant", "content": "", "tool_calls": [{"call_id": "c1", "name": "t1", "arguments": {}}]},
        {"role": "tool", "name": "t1", "tool_call_id": "c1", "response_dict": {"ok": True}, "content": '{"ok": true}'},
    ]
    tools = [ToolDeclaration(name="t1", description="d", parameters_json_schema={"type": "object"})]

    # gemini-3.5-flash-lite sends role="user" immediately (0 wasted calls)
    r35 = gem.invoke(model_id="gemini-3.5-flash-lite", system_prompt="s", messages=msgs, tools=tools)
    assert r35.text == "Budget is 180"
    assert ("gemini-3.5-flash-lite", "user") in captured_roles

    # gemini-3.1-flash-lite and gemma-4-26b-a4b-it keep standard role="tool"
    gem.invoke(model_id="gemini-3.1-flash-lite", system_prompt="s", messages=msgs, tools=tools)
    gem.invoke(model_id="gemma-4-26b-a4b-it", system_prompt="s", messages=msgs, tools=tools)
    assert ("gemini-3.1-flash-lite", "tool") in captured_roles
    assert ("gemma-4-26b-a4b-it", "tool") in captured_roles

    # Unknown model rejecting role="tool" auto-learns role="user" and recovers
    r_quirk = gem.invoke(model_id="gemini-future-quirk", system_prompt="s", messages=msgs, tools=tools)
    assert r_quirk.text == "Budget is 180"
    assert gem._tool_role_overrides["gemini-future-quirk"] == "user"


def test_extract_json_object_handles_fences_and_prose() -> None:
    prose_wrapped = 'Here is your final analysis:\n```json\n{"rationale": "ok", "evidence_refs": []}\n```\nDone.'
    parsed = _extract_json_object(prose_wrapped)
    assert parsed["rationale"] == "ok"

    inline_prose = 'Summary: {"rationale": "inline", "comparisons": []}'
    assert _extract_json_object(inline_prose)["rationale"] == "inline"

    with pytest.raises(ValueError):
        _extract_json_object("no json here")


def test_cross_model_raw_content_strip_and_safe_case_restart() -> None:
    from code.agent import AgentConfig, CampaignAgent
    from code.model_client import ProviderPermanentError, ToolCallRequest
    from code.repository import DatasetRepository

    raw_model_turn = gtypes.Content(
        role="model",
        parts=[gtypes.Part.from_function_call(name="t1", args={})],
    )

    class _StripModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, *, model, contents, config):
            self.calls += 1
            if contents[1] is raw_model_turn:
                raise RuntimeError("400 INVALID_ARGUMENT: thought signature invalid across models")
            return SimpleNamespace(
                text="Recovered",
                function_calls=None,
                candidates=[SimpleNamespace(content=gtypes.Content(role="model", parts=[gtypes.Part.from_text(text="Recovered")]))],
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
            )

    gem = GeminiModelAdapter.__new__(GeminiModelAdapter)
    gem._api_key = "test"
    gem._tool_role_overrides = {}
    gem._client = SimpleNamespace(models=_StripModels())
    r = gem.invoke(
        model_id="gemma-4-26b-a4b-it",
        system_prompt="s",
        messages=[
            {"role": "user", "content": "Check"},
            {"role": "assistant", "content": "", "tool_calls": [{"call_id": "c1", "name": "t1", "arguments": {}}], "raw_content": raw_model_turn},
            {"role": "tool", "name": "t1", "tool_call_id": "c1", "response_dict": {"ok": True}, "content": '{"ok": true}'},
        ],
    )
    assert r.text == "Recovered"
    assert gem._client.models.calls == 2

    # Safe case restart when mid-case permanent error occurs after tool_turns > 0
    ds_dir = get_available_dataset_dir()
    repo = DatasetRepository(ds_dir)
    req_csv = ds_dir / ("sample_marketing_requests.csv" if (ds_dir / "sample_marketing_requests.csv").exists() else "marketing_requests.csv")
    req = repo.load_request_by_id("case_01", req_csv)
    step = {"n": 0}

    def restart_handler(**kwargs):
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(
                tool_calls=[ToolCallRequest(call_id="c1", name="get_campaign_brief_and_request", arguments={"case_id": "case_01"})],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        if step["n"] == 2:
            raise ProviderPermanentError("400 INVALID_ARGUMENT: cross-model history mismatch")
        if step["n"] == 3:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="r1", name="get_campaign_brief_and_request", arguments={"case_id": "case_01"}),
                    ToolCallRequest(call_id="r2", name="run_optimizer", arguments={"case_id": "case_01"}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_01", "detail": "Recovered after restart."}],
                "rationale": "Allocated after safe restart.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    cfg = ModelConfig(provider="mock", primary_model="m1", backoff_base_s=0.001)
    client = RuntimeModelClient(cfg, adapter=MockModelAdapter(restart_handler), sleep_fn=lambda _: None)
    res = CampaignAgent(repo=repo, model_client=client, config=AgentConfig(max_model_calls=8)).run_case(req)
    assert res.execution_status == "success"
    assert "safe_case_restart_after_midcase_model_error" in res.trace.guardrail_events


def test_quota_router_tpm_single_large_call_waits_for_drain() -> None:
    clock = {"utc": datetime(2026, 12, 13, 6, 0, 0, tzinfo=timezone.utc), "mono": 10.0}

    def sleep_adv(secs: float) -> None:
        clock["mono"] += secs

    cfg = ModelConfig(
        provider="mock",
        primary_model="gemma-4-26b-a4b-it",
        primary_candidates=["gemma-4-26b-a4b-it"],
        model_quotas={"gemma-4-26b-a4b-it": ModelQuotaSpec(rpm=15, tpm=15000, rpd=14400)},
        max_quota_wait_s=70.0,
    )
    router = ModelQuotaRouter(
        cfg,
        sleep_fn=sleep_adv,
        now_utc_fn=lambda: clock["utc"],
        monotonic_fn=lambda: clock["mono"],
    )
    # 10,000 est tokens fits inside 15,000 TPM on empty window
    m1, _ = router.select_and_reserve(["gemma-4-26b-a4b-it"], est_tokens=10000)
    assert m1 == "gemma-4-26b-a4b-it"
    # Second 10,000-token request exceeds remaining 5,000 TPM and must wait ~60s for window drain
    before_mono = clock["mono"]
    m2, _ = router.select_and_reserve(["gemma-4-26b-a4b-it"], est_tokens=10000)
    assert m2 == "gemma-4-26b-a4b-it"
    assert clock["mono"] - before_mono >= 60.0
    # Oversized 20,000-token single request > 15,000 TPM must be rejected immediately
    with pytest.raises(RetryExhaustedError, match="exceeds single-request TPM limits"):
        router.select_and_reserve(["gemma-4-26b-a4b-it"], est_tokens=20000)

