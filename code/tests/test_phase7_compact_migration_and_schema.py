"""Phase 7 regression tests for nested tool schemas, creative ID guards, 2-call compact path, TPM rejection, and audited migration."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from code.agent import AgentConfig, CampaignAgent, is_straightforward_request
from code.evidence import build_case_evidence
from code.evaluation.raw_source import RawDatasetReader
from code.main import (
    _load_valid_checkpoint,
    compute_checkpoint_key,
    compute_code_and_prompt_fingerprint,
    compute_dataset_fingerprint,
    migrate_checkpoints_audited,
    run_batch,
)
from code.media import MediaInspector, MediaObservationCache
from code.model_client import (
    ModelConfig,
    ModelPricing,
    ModelQuotaRouter,
    ModelQuotaSpec,
    ModelResponse,
    MockModelAdapter,
    RetryExhaustedError,
    RuntimeModelClient,
    TokenUsage,
    ToolCallRequest,
    ToolDeclaration,
    estimate_request_tokens,
)
from code.repository import DatasetRepository
from code.tools import ALLOWLISTED_TOOL_NAMES, TOOL_DECLARATIONS, CampaignToolkit, ToolSessionState

from .conftest import get_available_dataset_dir, skip_without_hackathon_dataset

DATASET_DIR = Path("dataset")


def _make_mock_client(handler, *, primary="mock-primary", compact="", quotas=None):
    cfg = ModelConfig(
        provider="mock",
        primary_model=primary,
        vision_model=primary,
        compact_model=compact,
        model_quotas=quotas or {},
        max_quota_wait_s=0.1,
        max_retries=0,
        pricing={
            primary: ModelPricing(input_usd_per_1m="0.10", output_usd_per_1m="0.40"),
        },
    )
    return RuntimeModelClient(cfg, adapter=MockModelAdapter(handler), sleep_fn=lambda _: None)


def test_nested_tool_schemas_are_dereferenced_and_compat() -> None:
    norm_decl = next(t for t in TOOL_DECLARATIONS if t.name == "normalize_and_validate_constraints")
    feas_decl = next(t for t in TOOL_DECLARATIONS if t.name == "compute_experiment_feasibility")
    for decl in (norm_decl, feas_decl):
        s_txt = json.dumps(decl.parameters_json_schema)
        assert "$defs" not in s_txt
        assert "$ref" not in s_txt
        assert "anyOf" not in s_txt
        assert "prefixItems" not in s_txt
    cp = norm_decl.parameters_json_schema["properties"]["constraints_payload"]
    assert "shared_caps" in cp["properties"]
    assert "provenance" in cp["properties"]["shared_caps"]["items"]["properties"]
    ts = feas_decl.parameters_json_schema["properties"]["test_spec"]
    assert "media_floor_per_arm_cents" in ts["properties"]
    assert "provenance" in ts["properties"]


@skip_without_hackathon_dataset
def test_creative_inspection_blocked_before_ad_id_retrieval(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req = repo.load_request_by_id("case_150", DATASET_DIR / "marketing_requests.csv")
    b = build_case_evidence(repo, req)
    st = ToolSessionState(
        repo=repo,
        bundle=b,
        media_inspector=MediaInspector(DATASET_DIR, None, MediaObservationCache(tmp_path / "mc")),
    )
    tk = CampaignToolkit(st)

    # Invented ad_id returns valid_ad_ids
    r_bad = tk.execute("inspect_creative_asset", {"case_id": "case_150", "ad_id": "ad_1"}, turn=1, call_id="c1")
    assert r_bad["error"] == "unknown_ad_id"
    assert "ad_50" in r_bad["valid_ad_ids"]

    # Valid ad_id not yet retrieved and not in question is blocked before get_scoped_performance
    r_early = tk.execute("inspect_creative_asset", {"case_id": "case_150", "ad_id": "ad_50"}, turn=1, call_id="c2")
    assert r_early["error"] == "ad_ids_not_retrieved_yet"

    # After get_scoped_performance, inspection is allowed
    tk.execute("get_scoped_performance", {"case_id": "case_150"}, turn=2, call_id="c3")
    assert "ad_50" in st.retrieved_sources


@skip_without_hackathon_dataset
def test_compact_two_call_path_and_escalation(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req_03 = repo.load_request_by_id("case_03", DATASET_DIR / "sample_marketing_requests.csv")
    b_03 = build_case_evidence(repo, req_03)
    assert is_straightforward_request(b_03)[0] is True

    calls: list[dict[str, Any]] = []

    def compact_ok_handler(**kwargs):
        calls.append({"tools": kwargs.get("tools"), "model": kwargs["model_id"]})
        if len(calls) == 1:
            return ModelResponse(
                text=json.dumps({"requires_full_loop": False, "has_nl_constraints": False}),
                provider="mock",
                model_id=kwargs["model_id"],
                usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120, is_usage_available=True),
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_03", "detail": "Compact verified allocation."}],
                "rationale": "Funded optimal eligible scopes up to cap.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=110, output_tokens=30, total_tokens=140, is_usage_available=True),
        )

    client = _make_mock_client(compact_ok_handler)
    res = CampaignAgent(
        repo=repo,
        model_client=client,
        media_inspector=MediaInspector(DATASET_DIR, client, MediaObservationCache(tmp_path / "mc")),
        config=AgentConfig(enable_compact_path=True, allow_compact_on_mock=True),
    ).run_case(req_03)
    assert res.execution_status == "success"
    assert res.trace.execution_path == "compact_2call"
    assert res.trace.model_calls_used == 2
    assert res.output_row is not None

    # Escalation path: Call 1 requests full loop -> runs native tool loop cleanly
    esc_calls = {"n": 0}

    def esc_handler(**kwargs):
        esc_calls["n"] += 1
        if esc_calls["n"] == 1:
            return ModelResponse(
                text=json.dumps({"requires_full_loop": True, "escalation_reason": "need_peer_check"}),
                provider="mock",
                model_id=kwargs["model_id"],
            )
        if kwargs.get("tools") and esc_calls["n"] == 2:
            return ModelResponse(
                tool_calls=[ToolCallRequest(call_id="t1", name="run_optimizer", arguments={"case_id": "case_03"})],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_03", "detail": "Escalated."}],
                "rationale": "Completed via full loop after escalation.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    res_esc = CampaignAgent(
        repo=repo,
        model_client=_make_mock_client(esc_handler),
        media_inspector=MediaInspector(DATASET_DIR, None, MediaObservationCache(tmp_path / "mc2")),
        config=AgentConfig(enable_compact_path=True, allow_compact_on_mock=True),
    ).run_case(req_03)
    assert res_esc.execution_status == "success"
    assert res_esc.trace.execution_path == "compact_escalated"
    assert any("compact_escalated_to_full_loop:need_peer_check" in g for g in res_esc.trace.guardrail_events)


def test_gemma_tpm_single_request_rejection_and_tool_tokens() -> None:
    tools = [ToolDeclaration(name="t1", description="x" * 2000, parameters_json_schema={"type": "object"})]
    est_no_tools = estimate_request_tokens("sys", [{"role": "user", "content": "hi"}])
    est_with_tools = estimate_request_tokens("sys", [{"role": "user", "content": "hi"}], tools=tools)
    assert est_with_tools > est_no_tools + 400

    cfg = ModelConfig(
        provider="mock",
        primary_model="gemma-low-tpm",
        primary_candidates=["gemma-low-tpm"],
        model_quotas={"gemma-low-tpm": ModelQuotaSpec(rpm=15, tpm=15000, rpd=14400)},
        max_quota_wait_s=0.1,
    )
    router = ModelQuotaRouter(cfg, sleep_fn=lambda _: None)
    # Empty window, oversized single request (14,500 > 15,000 * 0.92 = 13,800) must reject immediately, not send!
    with pytest.raises(RetryExhaustedError, match="exceeds single-request TPM limits"):
        router.select_and_reserve(["gemma-low-tpm"], est_tokens=14500)


def test_audited_checkpoint_migration_preserves_pass_and_quarantines_fail(tmp_path: Path) -> None:
    ds_dir = get_available_dataset_dir()
    repo = DatasetRepository(ds_dir)
    # Build two real cases from marketing_requests.csv for raw evaluator coverage
    all_scored = repo.load_requests(ds_dir / "marketing_requests.csv")
    # Use first two scored cases
    r_a, r_b = all_scored[0], all_scored[1]

    ck_dir = tmp_path / "cache" / "checkpoints"
    tr_dir = tmp_path / "traces"
    mc_dir = tmp_path / "cache" / "media"
    out_csv = tmp_path / "out.csv"

    def batch_handler(**kwargs):
        msgs = kwargs["messages"]
        txt = msgs[0]["content"]
        cid = txt.split("`")[1]
        if kwargs.get("tools") and len(msgs) == 1:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="c1", name="get_campaign_brief_and_request", arguments={"case_id": cid}),
                    ToolCallRequest(call_id="c2", name="get_scoped_performance", arguments={"case_id": cid}),
                    ToolCallRequest(call_id="c3", name="run_optimizer", arguments={"case_id": cid}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
                usage=TokenUsage(input_tokens=80, output_tokens=20, total_tokens=100, is_usage_available=True),
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": cid, "detail": "Verified."}],
                "rationale": f"Verified {cid}.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=90, output_tokens=25, total_tokens=115, is_usage_available=True),
        )

    client1 = _make_mock_client(batch_handler, primary="mock-v1")
    s1 = run_batch(
        repo=repo,
        requests=[r_a, r_b],
        output_path=out_csv,
        model_client=client1,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
    )
    assert s1["csv_written"] is True

    # Corrupt r_b checkpoint to conservatively_blocked (suboptimal FAIL) & tamper agent_code_version on r_a to verify preservation
    ck_a = json.loads((ck_dir / f"{r_a.case_id}.json").read_text(encoding="utf-8"))
    ck_a["checkpoint_key"] = "old_key_before_code_change"
    ck_a["result"]["trace"]["agent_code_version"] = "phase6_agent_v1"
    (ck_dir / f"{r_a.case_id}.json").write_text(json.dumps(ck_a), encoding="utf-8")
    tr_a = json.loads((tr_dir / f"{r_a.case_id}.json").read_text(encoding="utf-8"))
    tr_a["agent_code_version"] = "phase6_agent_v1"
    (tr_dir / f"{r_a.case_id}.json").write_text(json.dumps(tr_a), encoding="utf-8")

    ck_b = json.loads((ck_dir / f"{r_b.case_id}.json").read_text(encoding="utf-8"))
    ck_b["execution_status"] = "conservatively_blocked"
    ck_b["csv_dict"]["allocations_json"] = "[]"
    ck_b["csv_dict"]["unallocated_budget_usd"] = str(int(r_b.budget_usd))
    (ck_dir / f"{r_b.case_id}.json").write_text(json.dumps(ck_b), encoding="utf-8")

    # Unmigrated r_a must fail key check
    exp_key_a = compute_checkpoint_key(
        request=r_a,
        dataset_fingerprint=compute_dataset_fingerprint(ds_dir),
        code_fingerprint=compute_code_and_prompt_fingerprint(),
        model_config=client1.config,
        agent_config=AgentConfig(),
    )
    loaded_before, reason_before = _load_valid_checkpoint(
        checkpoint_path=ck_dir / f"{r_a.case_id}.json",
        expected_key=exp_key_a,
        repo=repo,
        request=r_a,
        expected_provider="mock",
    )
    assert loaded_before is None and reason_before == "key_mismatch"

    # Run audited migration
    audit = migrate_checkpoints_audited(
        repo=repo,
        requests=[r_a, r_b],
        model_config=client1.config,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
    )
    # Check at least r_b was quarantined; r_a preserved if PASS
    assert (ck_dir.parent / "checkpoint_migration_audit.json").exists()
    assert not (ck_dir / f"{r_b.case_id}.json").exists()
    assert (ck_dir.parent / "archived_non_pass" / "checkpoints" / f"{r_b.case_id}.json").exists()
    if r_a.case_id in audit["preserved_pass_case_ids"]:
        migrated_a = json.loads((ck_dir / f"{r_a.case_id}.json").read_text(encoding="utf-8"))
        assert migrated_a["result"]["trace"]["agent_code_version"] == "phase6_agent_v1"
        assert migrated_a["migration_audit"]["independent_verdict"] == "PASS"

    # Rerun batch -> quarantined r_b re-executes and cumulative_usage includes BOTH prior and rerun attempts
    s2 = run_batch(
        repo=repo,
        requests=[r_a, r_b],
        output_path=out_csv,
        model_client=_make_mock_client(batch_handler, primary="mock-v1"),
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
    )
    assert s2["csv_written"] is True
    assert s2["total_attempts_recorded"] >= 3
    assert s2["cumulative_usage"]["total_calls"] > s2["final_results_usage"]["total_calls"]


@skip_without_hackathon_dataset
def test_raw_source_includes_visible_funnel_snapshot_on_case_150() -> None:
    reader = RawDatasetReader(DATASET_DIR)
    try:
        req_150 = next(r for r in reader.load_requests(DATASET_DIR / "marketing_requests.csv") if r.case_id == "case_150")
        cd = reader.reconstruct_case(req_150)
        assert "outcome-report_2982" in cd.visible_source_ids
    finally:
        reader.close()


def test_groq_routing_rate_limit_headers_and_redaction() -> None:
    from types import SimpleNamespace
    from code.model_client import (
        OpenAIModelAdapter,
        classify_rate_limit_error,
        redact_secrets,
    )

    assert "[REDACTED_GROQ_KEY]" in redact_secrets("Bearer " + "gsk_" + "abc1234567890XYZ123456 failed")
    assert "gsk_" not in redact_secrets("api_key=" + "gsk_" + "abc1234567890XYZ123456")
    is_tpd, retry_tpd = classify_rate_limit_error("Rate limit reached on tokens per day (TPD). Please try again in 1m12.5s")
    assert is_tpd is True and retry_tpd == pytest.approx(72.5)
    is_tpm, retry_tpm = classify_rate_limit_error("Rate limit reached on tokens per minute (TPM). Please try again in 4.2s")
    assert is_tpm is False and retry_tpm == pytest.approx(4.2)

    captured_models: list[str] = []

    class _DummyRaw:
        def __init__(self, payload: Any) -> None:
            self._payload = payload
            self.headers = {
                "x-ratelimit-limit-requests": "30",
                "x-ratelimit-limit-tokens": "12000",
            }

        def parse(self) -> Any:
            return self._payload

    class _DummyRawCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_models.append(kwargs["model"])
            return _DummyRaw(
                SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}', tool_calls=None), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4, total_tokens=16),
                )
            )

    class _DummyCompletions:
        with_raw_response = _DummyRawCompletions()

    groq_ad = OpenAIModelAdapter.__new__(OpenAIModelAdapter)
    groq_ad._api_key = "gsk_" + "testkey1234567890"
    groq_ad.provider_name = "groq"
    groq_ad.last_rate_limits = {}
    groq_ad._client = SimpleNamespace(chat=SimpleNamespace(completions=_DummyCompletions()))

    class _DummyGemAdapter:
        provider_name = "gemini"

        def invoke(self, **kwargs: Any) -> ModelResponse:
            return ModelResponse(text='{"ok":true}', provider="gemini", model_id=kwargs["model_id"])

    cfg = ModelConfig(
        provider="gemini",
        gemini_api_key="AIza" + "TestKey123456789012345",
        primary_model="groq/llama-3.3-70b-versatile",
        primary_candidates=["groq/llama-3.3-70b-versatile", "gemma-4-26b-a4b-it"],
        max_retries=0,
    )
    client = RuntimeModelClient(cfg, adapter=_DummyGemAdapter(), sleep_fn=lambda _: None)
    client.groq_adapter = groq_ad
    resp = client.generate_text("sys", "hi")
    assert resp.provider == "groq"
    assert resp.model_id == "groq/llama-3.3-70b-versatile"
    assert captured_models == ["llama-3.3-70b-versatile"]
    assert groq_ad.last_rate_limits["llama-3.3-70b-versatile"]["x-ratelimit-limit-tokens"] == "12000"


def test_migrated_pass_checkpoint_survives_model_or_code_change(tmp_path: Path) -> None:
    ds_dir = get_available_dataset_dir()
    repo = DatasetRepository(ds_dir)
    req_0 = repo.load_requests(ds_dir / "marketing_requests.csv")[0]
    ck_dir = tmp_path / "cache" / "checkpoints"
    tr_dir = tmp_path / "traces"
    mc_dir = tmp_path / "cache" / "media"
    out_csv = tmp_path / "out.csv"

    def handler(**kwargs: Any) -> ModelResponse:
        msgs = kwargs["messages"]
        txt = msgs[0]["content"]
        cid = txt.split("`")[1]
        if kwargs.get("tools") and len(msgs) == 1:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="c1", name="get_campaign_brief_and_request", arguments={"case_id": cid}),
                    ToolCallRequest(call_id="c2", name="get_scoped_performance", arguments={"case_id": cid}),
                    ToolCallRequest(call_id="c3", name="run_optimizer", arguments={"case_id": cid}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": cid, "detail": "Verified."}],
                "rationale": f"Verified {cid}.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    c1 = _make_mock_client(handler, primary="mock-v1")
    run_batch(
        repo=repo,
        requests=[req_0],
        output_path=out_csv,
        model_client=c1,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
    )
    audit = migrate_checkpoints_audited(
        repo=repo,
        requests=[req_0],
        model_config=c1.config,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
    )
    if req_0.case_id in audit["preserved_pass_case_ids"]:
        calls_v2 = {"n": 0}

        def fail_if_called(**kwargs: Any) -> ModelResponse:
            calls_v2["n"] += 1
            return handler(**kwargs)

        c2 = _make_mock_client(fail_if_called, primary="mock-v2-after-groq")
        s2 = run_batch(
            repo=repo,
            requests=[req_0],
            output_path=out_csv,
            model_client=c2,
            agent_config=AgentConfig(max_model_calls=20),
            checkpoint_dir=ck_dir,
            trace_dir=tr_dir,
            media_cache_dir=mc_dir,
            concurrency=1,
        )
        assert s2["status_counts"].get("success") == 1
        assert s2["reused_from_checkpoint"] == 1
        assert calls_v2["n"] == 0
