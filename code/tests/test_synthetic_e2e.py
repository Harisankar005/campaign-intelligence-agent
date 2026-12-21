"""Comprehensive offline end-to-end and regression tests using the original synthetic dataset."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from code.agent import AgentConfig, CampaignAgent, is_straightforward_request
from code.constraints import VisualApprovalPrerequisite, build_tabular_baseline_constraints
from code.evaluation.main import evaluate_case, evaluate_run
from code.evaluation.raw_source import RawDatasetReader
from code.evidence import build_case_evidence
from code.media import (
    MediaInspector,
    MediaObservationCache,
    SamplingConfig,
    VideoInterval,
    evaluate_visual_approval,
    extract_video_frames,
    format_timestamp_ms,
    get_served_intervals,
    load_or_crop_image,
    probe_video,
    resolve_safe_media_path,
)
from code.model_client import (
    ModelConfig,
    ModelPricing,
    ModelResponse,
    MockModelAdapter,
    RuntimeModelClient,
    TokenUsage,
    ToolCallRequest,
)
from code.optimizer import optimize_plan
from code.repository import DatasetRepository
from code.schemas import VideoSegmentRow
from code.tools import CampaignToolkit, ToolSessionState
from scripts.generate_synthetic_dataset import generate_synthetic_dataset
from scripts.run_demo import run_offline_demo

from .conftest import SYNTHETIC_DATASET_DIR


def _make_mock_client(handler, *, primary: str = "mock-primary", vision: str = "mock-vision") -> RuntimeModelClient:
    cfg = ModelConfig(
        provider="mock",
        primary_model=primary,
        vision_model=vision,
        max_retries=0,
        pricing={
            primary: ModelPricing(input_usd_per_1m="0.10", output_usd_per_1m="0.40"),
            vision: ModelPricing(input_usd_per_1m="0.20", output_usd_per_1m="0.60"),
        },
    )
    return RuntimeModelClient(cfg, adapter=MockModelAdapter(handler), sleep_fn=lambda _: None)


def test_synthetic_generator_and_offline_demo_e2e(tmp_path: Path) -> None:
    # Verify synthetic dataset generator creates a fresh valid dataset cleanly
    gen_dir = tmp_path / "syn_ds"
    gen_summary = generate_synthetic_dataset(gen_dir)
    assert gen_summary["cases"] == 6
    assert gen_summary["campaigns"] == 6
    assert (gen_dir / "media" / "brightdesk" / "demo_cut.mp4").exists()

    # Run full offline mock-provider demo + independent 8-dimension evaluator
    demo_res = run_offline_demo(tmp_path / "demo_out")
    assert demo_res["batch_summary"]["csv_written"] is True
    assert demo_res["batch_summary"]["total_requests"] == 6
    assert demo_res["evaluator_summary"]["verdict_counts"] == {"PASS": 6, "FAIL": 0, "NEEDS_REVIEW": 0}

    allocs = {c["case_id"]: c for c in demo_res["case_allocations"]}
    assert allocs["case_01"]["unallocated_budget_usd"] == "0"
    assert allocs["case_02"]["allocations"][0]["ad_variant_id"] == "ad_04"
    assert {a["scope"]["scope_id"] for a in allocs["case_03"]["allocations"]} == {"scope_04", "scope_05"}
    assert allocs["case_03"]["unallocated_budget_usd"] == "20"
    assert allocs["case_04"]["allocations"][0]["ad_variant_id"] == "ad_08"
    assert allocs["case_05"]["unallocated_budget_usd"] == "80"
    assert allocs["case_06"]["unallocated_budget_usd"] == "95"


def test_synthetic_carousel_and_ffmpeg_served_interval_pts(tmp_path: Path) -> None:
    repo = DatasetRepository(SYNTHETIC_DATASET_DIR)

    # Multi-image carousel loading & real ffmpeg crop
    ad_01 = repo.get_ads_by_ids(["ad_01"])["ad_01"]
    assert len(ad_01.media_paths) == 2
    card1_abs = resolve_safe_media_path(SYNTHETIC_DATASET_DIR, ad_01.media_paths[0])
    full_bytes = load_or_crop_image(card1_abs)
    crop_bytes = load_or_crop_image(card1_abs, crop_box=(10, 10, 80, 80))
    assert len(full_bytes) > 0 and len(crop_bytes) > 0 and crop_bytes != full_bytes

    # Served-interval video extraction vs full-source + 3-state approval
    req_05 = repo.load_request_by_id("case_05")
    bundle_05 = build_case_evidence(repo, req_05)
    ev_10 = next(ev for ev in bundle_05.deliveries if ev.ad.ad_id == "ad_10")

    mp4_rel = ev_10.ad.media_paths[0]
    mp4_abs = resolve_safe_media_path(SYNTHETIC_DATASET_DIR, mp4_rel)
    meta = probe_video(mp4_abs, mp4_rel)
    assert meta.error is None
    assert meta.duration_ms and meta.duration_ms >= 5500

    ivs = get_served_intervals(ev_10.video_segments, req_05.as_of)
    assert [(iv.start_ms, iv.end_ms) for iv in ivs] == [(2000, 3800), (3800, 5500)]

    frames, is_sparse = extract_video_frames(
        mp4_abs, ivs, SamplingConfig(samples_per_interval=2), duration_ms=meta.duration_ms, work_dir=tmp_path / "f10"
    )
    assert len(frames) == 4
    assert is_sparse is True
    for fr in frames:
        assert fr.timestamp_ms is not None
        assert 2000 <= fr.timestamp_ms <= 5500
        assert fr.timestamp_hhmmss == format_timestamp_ms(fr.timestamp_ms)

    def vis_handler(**kwargs: Any) -> ModelResponse:
        return ModelResponse(
            text=json.dumps(
                {
                    "visible_text": ["BrightDesk Workflow"],
                    "disclosures_and_ui_labels": ["Workflow Triage"],
                    "observation_details": "Workflow Triage visible in frame.",
                    "insufficient_evidence": False,
                }
            ),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=80, output_tokens=30, total_tokens=110, is_usage_available=True),
        )

    inspector = MediaInspector(
        SYNTHETIC_DATASET_DIR,
        model_client=_make_mock_client(vis_handler),
        cache=MediaObservationCache(tmp_path / "mc"),
    )
    served_obs = inspector.inspect_ad_creative(
        ad=ev_10.ad,
        video_segments=ev_10.video_segments,
        as_of=req_05.as_of,
        inspect_full_source_video=False,
        sampling=SamplingConfig(step_ms=500),
    )
    full_obs = inspector.inspect_ad_creative(
        ad=ev_10.ad,
        video_segments=ev_10.video_segments,
        as_of=req_05.as_of,
        inspect_full_source_video=True,
        sampling=SamplingConfig(step_ms=1000),
    )
    assert served_obs[0].is_served_evidence is True
    assert all(2000 <= ts <= 5500 for ts in served_obs[0].frame_timestamps_ms)
    assert full_obs[0].is_served_evidence is False
    assert full_obs[0].frame_timestamps_ms[0] == 0

    prereq = VisualApprovalPrerequisite(
        ad_id="ad_10",
        scope_id=ev_10.scope.scope_id,
        required_detail="Workflow Triage",
        provenance={
            "source_id": "ad-limit_05",
            "original_text": "Workflow Triage must be visible.",
            "normalized_value": "Workflow Triage",
            "unit": "label",
            "applicable_scope": "ad_10",
        },
    )
    assert evaluate_visual_approval(prereq, full_obs).status == "uncertain"
    assert evaluate_visual_approval(prereq, served_obs).status == "approved"

    # Disjoint gap check: gap (1200, 3800) must have zero sampled timestamps
    disjoint = [
        VideoSegmentRow(
            segment_report_id="vs_a", delivery_id="d_syn", segment_start_ms=0, segment_end_ms=1200,
            playbacks_at_start=100, playbacks_at_end=90, reported_on="2026-11-01",
        ),
        VideoSegmentRow(
            segment_report_id="vs_b", delivery_id="d_syn", segment_start_ms=3800, segment_end_ms=5200,
            playbacks_at_start=80, playbacks_at_end=70, reported_on="2026-11-01",
        ),
    ]
    d_ivs = get_served_intervals(disjoint, as_of="2026-11-05")
    d_frames, _ = extract_video_frames(mp4_abs, d_ivs, SamplingConfig(step_ms=400), work_dir=tmp_path / "disjoint")
    d_ts = [f.timestamp_ms for f in d_frames]
    assert any(0 <= t <= 1200 for t in d_ts)
    assert any(3800 <= t <= 5200 for t in d_ts)
    assert not any(1200 < t < 3800 for t in d_ts)


def test_synthetic_compact_two_call_and_creative_guard(tmp_path: Path) -> None:
    repo = DatasetRepository(SYNTHETIC_DATASET_DIR)
    req_01 = repo.load_request_by_id("case_01")
    b_01 = build_case_evidence(repo, req_01)
    assert is_straightforward_request(b_01)[0] is True

    calls: list[int] = []

    def compact_handler(**kwargs: Any) -> ModelResponse:
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(
                text=json.dumps({"requires_full_loop": False, "has_nl_constraints": False}),
                provider="mock",
                model_id=kwargs["model_id"],
                usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120, is_usage_available=True),
            )
        return ModelResponse(
            text=json.dumps(
                {
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [{"source_id": "case_01", "detail": "Compact verified allocation."}],
                    "rationale": "Allocated $90 to ad_01 and $60 to ad_02 within active limits.",
                }
            ),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=110, output_tokens=30, total_tokens=140, is_usage_available=True),
        )

    client = _make_mock_client(compact_handler)
    res = CampaignAgent(
        repo=repo,
        model_client=client,
        media_inspector=MediaInspector(SYNTHETIC_DATASET_DIR, client, MediaObservationCache(tmp_path / "mc")),
        config=AgentConfig(enable_compact_path=True, allow_compact_on_mock=True),
    ).run_case(req_01)
    assert res.execution_status == "success"
    assert res.trace.execution_path == "compact_2call"
    assert res.trace.model_calls_used == 2

    # Creative inspection guard before ad_id retrieval on case_05
    req_05 = repo.load_request_by_id("case_05")
    b_05 = build_case_evidence(repo, req_05)
    st = ToolSessionState(
        repo=repo,
        bundle=b_05,
        media_inspector=MediaInspector(SYNTHETIC_DATASET_DIR, None, MediaObservationCache(tmp_path / "mc2")),
    )
    tk = CampaignToolkit(st)
    bad = tk.execute("inspect_creative_asset", {"case_id": "case_05", "ad_id": "ad_999"}, turn=1, call_id="c1")
    assert bad["error"] == "unknown_ad_id"
    assert "ad_10" in bad["valid_ad_ids"]
    early = tk.execute("inspect_creative_asset", {"case_id": "case_05", "ad_id": "ad_09"}, turn=1, call_id="c2")
    assert early["error"] == "ad_ids_not_retrieved_yet"
    tk.execute("get_scoped_performance", {"case_id": "case_05"}, turn=2, call_id="c3")
    assert "ad_09" in st.retrieved_sources


def test_synthetic_evaluator_catches_leaks_suboptimal_and_bad_timestamps(tmp_path: Path) -> None:
    reader = RawDatasetReader(SYNTHETIC_DATASET_DIR)
    try:
        reqs = reader.load_requests(SYNTHETIC_DATASET_DIR / "marketing_requests.csv")
        cd_02 = reader.reconstruct_case(next(r for r in reqs if r.case_id == "case_02"))
        cd_05 = reader.reconstruct_case(next(r for r in reqs if r.case_id == "case_05"))
    finally:
        reader.close()

    # Temporal leak: citing post-cutoff outcome-report_07 (2026-09-12 > 2026-09-10) must FAIL
    assert "outcome-report_07" in cd_02.post_cutoff_source_ids
    leak_row = {
        "case_id": "case_02",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_04", "scope": {"scope_id": "scope_03"}, "allocation_usd": 140}]),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "outcome-report_07", "detail": "Leaked post-cutoff."}]),
        "rationale": "Test leak.",
    }
    ev_leak = evaluate_case(
        case_data=cd_02,
        csv_row=leak_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_02", "campaign_02", "outcome-report_07"], "visual_observations_count": 0, "visual_verdicts": []},
        dataset_dir=SYNTHETIC_DATASET_DIR,
    )
    assert ev_leak.verdict == "FAIL"
    assert any("temporal_leak" in f for f in ev_leak.failures)

    # Exceeding video duration + missing feasibility on case_05 must FAIL
    bad_vid_row = {
        "case_id": "case_05",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_10", "scope": {"scope_id": "scope_07"}, "allocation_usd": 10}]),
        "unallocated_budget_usd": "170",
        "decision_metrics_json": "[]",
        "creative_recommendations_json": json.dumps(
            [{"ad_variant_id": "ad_10", "element": "opening", "proposed_change": "x", "reference": "09:59-10:00", "source_id": "ad_10"}]
        ),
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "case_05", "detail": "Checked."}]),
        "rationale": "Suboptimal & bad timestamp.",
    }
    ev_bad = evaluate_case(
        case_data=cd_05,
        csv_row=bad_vid_row,
        trace_data={"execution_status": "success", "retrieved_sources": ["case_05", "campaign_05", "ad_10"], "visual_observations_count": 1, "visual_verdicts": []},
        dataset_dir=SYNTHETIC_DATASET_DIR,
    )
    assert ev_bad.verdict == "FAIL"
    assert any("timestamp_exceeds_video_duration" in f for f in ev_bad.failures)
    assert any("suboptimal_allocation" in f for f in ev_bad.failures)
