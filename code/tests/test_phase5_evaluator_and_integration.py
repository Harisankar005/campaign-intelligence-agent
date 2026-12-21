"""Phase 5 targeted regression tests for Phase 4 fixes and the independent evaluator."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from code.agent import AgentConfig, CampaignAgent
from code.evaluation.main import evaluate_run
from code.evaluation.raw_source import RawDatasetReader
from code.main import (
    _load_valid_checkpoint,
    compute_dataset_fingerprint,
    run_batch,
)
from code.media import DEFAULT_MEDIA_CACHE_DIR, MediaInspector, MediaObservationCache, VisualObservation
from code.model_client import (
    ModelConfig,
    ModelPricing,
    ModelResponse,
    MockModelAdapter,
    ProviderTransientError,
    RuntimeModelClient,
    TokenUsage,
    ToolCallRequest,
)
from code.repository import DatasetRepository
from code.schemas import AdRecord

from .conftest import get_available_dataset_dir, skip_without_hackathon_dataset

DATASET_DIR = Path("dataset")


def _make_mock_client(handler, *, primary="mock-primary", vision="mock-vision", fallback="", max_retries=0):
    cfg = ModelConfig(
        provider="mock",
        primary_model=primary,
        vision_model=vision,
        fallback_model=fallback,
        max_retries=max_retries,
        pricing={
            primary: ModelPricing(input_usd_per_1m="0.10", output_usd_per_1m="0.40"),
            vision: ModelPricing(input_usd_per_1m="0.20", output_usd_per_1m="0.60"),
        },
    )
    return RuntimeModelClient(cfg, adapter=MockModelAdapter(handler))


def test_mock_media_cache_and_checkpoint_isolation(tmp_path: Path) -> None:
    # 1. Production cache directory rejects mock writes/reads
    prod_cache = MediaObservationCache(DEFAULT_MEDIA_CACHE_DIR)
    assert prod_cache.allow_mock is False
    k_mock = prod_cache.build_key(
        media_sha256="deadbeef",
        intervals=[],
        sampling=None,
        carousel_index=None,
        crop_box=None,
        focus="f",
        model_id="gemini-test",
        prompt_version="v1",
        provider="mock",
    )
    k_real = prod_cache.build_key(
        media_sha256="deadbeef",
        intervals=[],
        sampling=None,
        carousel_index=None,
        crop_box=None,
        focus="f",
        model_id="gemini-test",
        prompt_version="v1",
        provider="gemini",
    )
    assert k_mock != k_real

    mock_obs = VisualObservation(
        ad_id="ad_test",
        media_path="media/x.jpg",
        media_sha256="deadbeef",
        media_type="image",
        provider="mock",
        model_id="gemini-test",
        observation_details="mock observation",
    )
    assert prod_cache.put(k_mock, mock_obs) is False
    assert prod_cache.get(k_mock, "ad_test", "media/x.jpg", expected_provider="mock") is None

    # 2. Isolated tmp cache blocks cross-provider mock reads when expected_provider != "mock"
    iso_cache = MediaObservationCache(tmp_path / "mcache")
    assert iso_cache.allow_mock is True
    assert iso_cache.put(k_mock, mock_obs) is True
    assert iso_cache.get(k_mock, "ad_test", "media/x.jpg", expected_provider="mock") is not None
    assert iso_cache.get(k_mock, "ad_test", "media/x.jpg", expected_provider="gemini") is None

    # 3. _load_valid_checkpoint rejects mock provider checkpoints when loading for non-mock
    ds_dir = get_available_dataset_dir()
    repo = DatasetRepository(ds_dir)
    req_csv = ds_dir / ("sample_marketing_requests.csv" if (ds_dir / "sample_marketing_requests.csv").exists() else "marketing_requests.csv")
    req = repo.load_request_by_id("case_01", req_csv)
    ck_file = tmp_path / "case_01.json"
    ck_file.write_text(json.dumps({"checkpoint_key": "k1", "provider": "mock", "execution_status": "success"}), encoding="utf-8")
    loaded, reason = _load_valid_checkpoint(
        checkpoint_path=ck_file,
        expected_key="k1",
        repo=repo,
        request=req,
        expected_provider="gemini",
    )
    assert loaded is None
    assert reason == "mock_provider_rejected"


@skip_without_hackathon_dataset
def test_case_216_ad_195_vs_ad_194_served_interval_isolation(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req = repo.load_request_by_id("case_216", DATASET_DIR / "marketing_requests.csv")

    def handler(**kwargs):
        if kwargs.get("tools") is None:
            prompt_txt = kwargs["messages"][0]["content"]
            if "Required creative condition" in prompt_txt:
                return ModelResponse(
                    text=json.dumps({"status": "approved", "reason": "Observed in served window."}),
                    provider="mock",
                    model_id=kwargs["model_id"],
                )
            return ModelResponse(
                text=json.dumps({
                    "visible_text": ["Samsung presents", "Quick Share"],
                    "disclosures_and_ui_labels": ["Samsung presents", "Quick Share"],
                    "observation_details": "Verified frame.",
                    "insufficient_evidence": False,
                }),
                provider="mock",
                model_id=kwargs["model_id"],
            )

        turn = sum(1 for m in kwargs["messages"] if m.get("role") == "assistant")
        if turn == 0:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="c1", name="inspect_creative_asset", arguments={"case_id": "case_216", "ad_id": "ad_195", "step_ms": 800}),
                    ToolCallRequest(call_id="c2", name="inspect_creative_asset", arguments={"case_id": "case_216", "ad_id": "ad_194", "step_ms": 800}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": "case_216", "detail": "Checked served intervals."}],
                "rationale": "Inspected ad_195 and ad_194 independently.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    client = _make_mock_client(handler)
    inspector = MediaInspector(DATASET_DIR, model_client=client, cache=MediaObservationCache(tmp_path / "mc"))
    res = CampaignAgent(repo=repo, model_client=client, media_inspector=inspector).run_case(req)

    # Verify tool trace retrieved ad_195 (522..524 -> 0..5200 ms) separately from ad_194 (519..521 -> 7800..12000 ms)
    t_195 = next(t for t in res.trace.tool_calls if t.arguments.get("ad_id") == "ad_195")
    t_194 = next(t for t in res.trace.tool_calls if t.arguments.get("ad_id") == "ad_194")
    assert set(t_195.retrieved_sources_added) >= {"video-segment_522", "video-segment_523", "video-segment_524"}
    assert "video-segment_519" not in t_195.retrieved_sources_added
    assert set(t_194.retrieved_sources_added) >= {"video-segment_519", "video-segment_520", "video-segment_521"}
    assert "video-segment_522" not in t_194.retrieved_sources_added


def test_dataset_fingerprint_includes_csv_and_media(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    (ds / "campaign_briefs").mkdir(parents=True)
    (ds / "media").mkdir(parents=True)
    (ds / "ads.sqlite").write_bytes(b"sqlite-bytes")
    (ds / "campaign_briefs" / "b1.md").write_text("# Brief", encoding="utf-8")
    (ds / "marketing_requests.csv").write_text("case_id\ncase_1\n", encoding="utf-8")
    (ds / "media" / "pic.jpg").write_bytes(b"jpg-v1")

    fp1 = compute_dataset_fingerprint(ds)
    (ds / "marketing_requests.csv").write_text("case_id\ncase_2\n", encoding="utf-8")
    fp2 = compute_dataset_fingerprint(ds)
    assert fp1 != fp2

    (ds / "media" / "pic.jpg").write_bytes(b"jpg-v2")
    fp3 = compute_dataset_fingerprint(ds)
    assert fp2 != fp3


@skip_without_hackathon_dataset
def test_global_model_call_budget_counts_nested_vision_judge_and_fallback(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req = repo.load_request_by_id("case_216", DATASET_DIR / "marketing_requests.csv")

    # Turn 0 calls tool loop (#1), which calls inspect_creative_asset -> vision (#2) & evaluate_visual_approval -> judge (#3).
    # With max_model_calls=3, synthesis/next turn must hit ModelBudgetExhaustedError -> incomplete, never >3 calls!
    def handler(**kwargs):
        if kwargs.get("tools") is None:
            prompt_txt = kwargs["messages"][0]["content"]
            if "Required creative condition" in prompt_txt:
                return ModelResponse(
                    text=json.dumps({"status": "approved", "reason": "ok"}),
                    provider="mock",
                    model_id=kwargs["model_id"],
                )
            return ModelResponse(
                text=json.dumps({
                    "visible_text": ["Samsung presents"],
                    "disclosures_and_ui_labels": ["Samsung presents"],
                    "observation_details": "Samsung presents",
                    "insufficient_evidence": False,
                }),
                provider="mock",
                model_id=kwargs["model_id"],
            )
        turn = sum(1 for m in kwargs["messages"] if m.get("role") == "assistant")
        if turn == 0:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="t1", name="inspect_creative_asset", arguments={"case_id": "case_216", "ad_id": "ad_195", "step_ms": 1000}),
                    ToolCallRequest(
                        call_id="t2",
                        name="evaluate_visual_approval",
                        arguments={
                            "case_id": "case_216",
                            "ad_id": "ad_195",
                            "scope_id": "scope_1169",
                            "required_detail": "Samsung presents",
                            "source_id": "ad-limit_783",
                            "original_text": "The “Samsung presents” introduction must be visible in the served window.",
                        },
                    ),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(
            text=json.dumps({"creative_recommendations": [], "comparisons": [], "evidence_refs": [{"source_id": "case_216", "detail": "d"}], "rationale": "r"}),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    client = _make_mock_client(handler)
    inspector = MediaInspector(DATASET_DIR, model_client=client, cache=MediaObservationCache(tmp_path / "mc"))
    res = CampaignAgent(
        repo=repo,
        model_client=client,
        media_inspector=inspector,
        config=AgentConfig(max_model_calls=3, max_tool_turns=6),
    ).run_case(req)

    assert res.trace.model_calls_used == 3
    assert res.execution_status == "incomplete"
    assert "budget_exhausted:max_model_calls" in res.trace.guardrail_events

    # Also verify fallback attempts count against CallBudget
    def fb_handler(**kwargs):
        if kwargs["model_id"] == "mock-primary":
            raise ProviderTransientError("429 rate limit")
        return ModelResponse(
            text=json.dumps({"creative_recommendations": [], "comparisons": [], "evidence_refs": [{"source_id": "case_01", "detail": "d"}], "rationale": "ok"}),
            provider="mock",
            model_id=kwargs["model_id"],
        )

    req_01 = repo.load_request_by_id("case_01", DATASET_DIR / "sample_marketing_requests.csv")
    fb_client = _make_mock_client(fb_handler, fallback="mock-fallback")
    res_fb = CampaignAgent(
        repo=repo,
        model_client=fb_client,
        config=AgentConfig(max_model_calls=1),
    ).run_case(req_01)
    # Primary attempt consumes 1, fallback attempt hits budget=1 -> incomplete
    assert res_fb.trace.model_calls_used == 1
    assert res_fb.execution_status == "incomplete"


@skip_without_hackathon_dataset
def test_independent_evaluator_pass_fail_needs_review_and_reports(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req_01 = repo.load_request_by_id("case_01", DATASET_DIR / "sample_marketing_requests.csv")
    req_csv = tmp_path / "reqs.csv"
    with (DATASET_DIR / "sample_marketing_requests.csv").open("r", encoding="utf-8", newline="") as fin:
        rows = list(csv.DictReader(fin))
        fieldnames = list(rows[0].keys())
    with req_csv.open("w", encoding="utf-8", newline="\n") as fout:
        w = csv.DictWriter(fout, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerow(next(r for r in rows if r["case_id"] == "case_01"))

    def ok_handler(**kwargs):
        turn = sum(1 for m in kwargs["messages"] if m.get("role") == "assistant")
        if kwargs.get("tools") and turn == 0:
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="c1", name="get_campaign_brief_and_request", arguments={"case_id": "case_01"}),
                    ToolCallRequest(call_id="c2", name="get_scoped_performance", arguments={"case_id": "case_01"}),
                    ToolCallRequest(call_id="c3", name="audit_ab_comparisons", arguments={"case_id": "case_01"}),
                    ToolCallRequest(call_id="c4", name="run_optimizer", arguments={"case_id": "case_01"}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
                usage=TokenUsage(input_tokens=100, output_tokens=40, total_tokens=140, is_usage_available=True),
            )
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [
                    {"ad_variant_id": "ad_13", "element": "opening", "proposed_change": "Open with order ahead.", "reference": "00:03–00:04", "source_id": "ad_13"}
                ],
                "comparisons": [
                    {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"], "varied": ["video"], "held_fixed": ["copy", "audience"], "finding": "Video failed 12% > 10%; text passed at 4%."},
                    {"status": "proposed", "comparison_id": None, "arms": ["current", "recut"], "varied": ["opening"], "held_fixed": ["Seattle audience"], "decision_rule": "Switch if CPO improves and uninstalls <= 10%."},
                ],
                "evidence_refs": [{"source_id": "secondary-report_02", "detail": "Boston text had 4% uninstalls."}],
                "rationale": "Fund Boston text up to its $55 cap based on confirmed metrics and passing uninstall rate.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=120, output_tokens=60, total_tokens=180, is_usage_available=True),
        )

    out_csv = tmp_path / "output.csv"
    tr_dir = tmp_path / "traces"
    client = _make_mock_client(ok_handler)
    batch_sum = run_batch(
        repo=repo,
        requests=[req_01],
        output_path=out_csv,
        model_client=client,
        agent_config=AgentConfig(),
        checkpoint_dir=tmp_path / "ck",
        trace_dir=tr_dir,
        media_cache_dir=tmp_path / "mc",
        concurrency=1,
    )
    assert batch_sum["csv_written"] is True

    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"
    ev_pass = evaluate_run(
        dataset_dir=DATASET_DIR,
        requests_csv=req_csv,
        output_csv=out_csv,
        trace_dir=tr_dir,
        run_summary_path=tr_dir / "run_summary.json",
        eval_md_path=eval_md,
        usage_md_path=usage_md,
    )
    assert ev_pass["verdict_counts"] == {"PASS": 1, "FAIL": 0, "NEEDS_REVIEW": 0}
    assert "| case_01 | PASS |" in eval_md.read_text(encoding="utf-8")
    usage_txt = usage_md.read_text(encoding="utf-8")
    assert "320" in usage_txt  # 140 + 180 tokens
    assert "mock-primary" in usage_txt

    # 1. Missing trace -> NEEDS_REVIEW (never PASS)
    (tr_dir / "case_01.json").unlink()
    ev_rev = evaluate_run(
        dataset_dir=DATASET_DIR,
        requests_csv=req_csv,
        output_csv=out_csv,
        trace_dir=tr_dir,
        run_summary_path=tr_dir / "run_summary.json",
    )
    assert ev_rev["verdict_counts"] == {"PASS": 0, "FAIL": 0, "NEEDS_REVIEW": 1}

    # 2. Tamper output.csv -> suboptimal & metric mismatch & bad timestamp -> FAIL
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        r0 = next(csv.DictReader(f))
    r0["allocations_json"] = json.dumps([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 10}])
    r0["unallocated_budget_usd"] = "170"
    r0["creative_recommendations_json"] = json.dumps([
        {"ad_variant_id": "ad_13", "element": "opening", "proposed_change": "x", "reference": "09:59–10:00", "source_id": "ad_13"}
    ])
    bad_csv = tmp_path / "bad_output.csv"
    with bad_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(r0.keys()), lineterminator="\n")
        w.writeheader()
        w.writerow(r0)

    ev_fail = evaluate_run(
        dataset_dir=DATASET_DIR,
        requests_csv=req_csv,
        output_csv=bad_csv,
        trace_dir=tr_dir,
    )
    assert ev_fail["verdict_counts"] == {"PASS": 0, "FAIL": 1, "NEEDS_REVIEW": 0}
    fail_keys = {k for k, _ in ev_fail["top_failures"]}
    assert any("suboptimal_allocation" in k for k in fail_keys)
    assert any("timestamp_exceeds_video_duration" in k for k in fail_keys)


@skip_without_hackathon_dataset
def test_independent_evaluator_37_samples_zero_failures() -> None:
    res = evaluate_run(
        dataset_dir=DATASET_DIR,
        requests_csv=DATASET_DIR / "sample_marketing_requests.csv",
        output_csv=DATASET_DIR / "sample_output.csv",
        trace_dir=DATASET_DIR / "_nonexistent_traces",
    )
    assert res["total_cases"] == 37
    assert res["verdict_counts"]["FAIL"] == 0
    assert res["verdict_counts"]["NEEDS_REVIEW"] == 37


@skip_without_hackathon_dataset
def test_evaluator_catches_temporal_leak_confound_bundle_and_feasibility(tmp_path: Path) -> None:
    from code.evaluation.main import evaluate_case

    # 1a. Temporal leak on case_50
    reader = RawDatasetReader(DATASET_DIR)
    try:
        req_50 = next(r for r in reader.load_requests(DATASET_DIR / "marketing_requests.csv") if r.case_id == "case_50")
        cd_50 = reader.reconstruct_case(req_50)
        assert cd_50.post_cutoff_source_ids
        post_id = sorted(cd_50.post_cutoff_source_ids)[0]
        req_32 = next(r for r in reader.load_requests(DATASET_DIR / "sample_marketing_requests.csv") if r.case_id == "case_32")
        cd_32 = reader.reconstruct_case(req_32)
    finally:
        reader.close()

    leak_row = {
        "case_id": "case_50",
        "allocations_json": "[]",
        "unallocated_budget_usd": str(int(cd_50.request.budget_cents // 100)),
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": post_id, "detail": "Leaked post-cutoff record."}]),
        "rationale": "Test temporal leak.",
    }
    ev_50 = evaluate_case(
        case_data=cd_50,
        csv_row=leak_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_50", cd_50.request.campaign_id, post_id], "visual_observations_count": 0, "visual_verdicts": []},
        dataset_dir=DATASET_DIR,
    )
    assert ev_50.verdict == "FAIL"
    assert any("temporal_leak" in f for f in ev_50.failures)

    # 1b. Confounded claim on case_32
    bad_row = {
        "case_id": "case_32",
        "allocations_json": "[]",
        "unallocated_budget_usd": str(int(cd_32.request.budget_cents // 100)),
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": json.dumps([
            {
                "status": "analyzed",
                "comparison_id": "ab-test_32",
                "arms": ["arm_01", "arm_02"],
                "varied": ["cup count"],
                "held_fixed": ["flavor"],
                "finding": "This test isolated cup count cleanly.",
            }
        ]),
        "evidence_refs_json": json.dumps([{"source_id": "ab-test_32", "detail": "Confounded test."}]),
        "rationale": "Test rationale.",
    }
    ev_32 = evaluate_case(
        case_data=cd_32,
        csv_row=bad_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_32", cd_32.request.campaign_id, "ab-test_32"], "visual_observations_count": 0, "visual_verdicts": []},
        dataset_dir=DATASET_DIR,
    )
    assert ev_32.verdict == "FAIL"
    assert any("confounded_claimed_isolated" in f for f in ev_32.failures)

    # 2. Bundle optimality & aggregate secondary limit on case_293 (Two-market bundle $42+$58 = 17 orders, 2/30 = 6.67% <= 10%)
    reader = RawDatasetReader(DATASET_DIR)
    try:
        req_293 = next(r for r in reader.load_requests(DATASET_DIR / "marketing_requests.csv") if r.case_id == "case_293")
        cd_293 = reader.reconstruct_case(req_293)
    finally:
        reader.close()

    # Optimal is Two-market bundle (17 orders). Standalone Boston text (8 orders) is suboptimal!
    boston_sid = next(
        sid for sid, sr in cd_293.scopes.items() if sr.get("region") == "Boston" and sr.get("eligible") == 1
    )
    subopt_bundle_row = {
        "case_id": "case_293",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_12", "scope": {"scope_id": boston_sid}, "allocation_usd": 60}]),
        "unallocated_budget_usd": "60",
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "case_293", "detail": "Bundle terms."}]),
        "rationale": "Booked Boston only.",
    }
    ev_293 = evaluate_case(
        case_data=cd_293,
        csv_row=subopt_bundle_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_293", cd_293.request.campaign_id], "visual_observations_count": 0, "visual_verdicts": []},
        dataset_dir=DATASET_DIR,
    )
    assert ev_293.verdict == "FAIL"
    assert any("bundle_suboptimal" in f for f in ev_293.failures)

    # 3. Experiment feasibility error detection on case_88
    reader = RawDatasetReader(DATASET_DIR)
    try:
        req_88 = next(r for r in reader.load_requests(DATASET_DIR / "marketing_requests.csv") if r.case_id == "case_88")
        cd_88 = reader.reconstruct_case(req_88)
    finally:
        reader.close()

    bad_feas_row = {
        "case_id": "case_88",
        "allocations_json": "[]",
        "unallocated_budget_usd": str(int(cd_88.request.budget_cents // 100)),
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": json.dumps([
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["a", "b"],
                "varied": ["overlay"],
                "held_fixed": ["audience"],
                "estimated_cost_usd": 999,
                "available_for_test_usd": 0,
                "fits_budget": True,
                "decision_rule": "Switch if better.",
            }
        ]),
        "evidence_refs_json": json.dumps([{"source_id": "case_88", "detail": "Terms."}]),
        "rationale": "Test feasibility mismatch.",
    }
    ev_88 = evaluate_case(
        case_data=cd_88,
        csv_row=bad_feas_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_88", cd_88.request.campaign_id], "visual_observations_count": 0, "visual_verdicts": []},
        dataset_dir=DATASET_DIR,
    )
    assert ev_88.verdict == "FAIL"
    assert any("test_feasibility:estimated_cost_mismatch" in f for f in ev_88.failures)
    assert any("test_feasibility:available_for_test_mismatch" in f for f in ev_88.failures)
