"""Phase 4 unit and offline end-to-end tests for bundles, native agent loop, locking, and batch runner."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from code.agent import AgentConfig, CampaignAgent
from code.constraints import (
    AggregateSecondaryLimitConstraint,
    BundleLegConstraint,
    BundleOptionConstraint,
    ExtendedProvenance,
    MutualExclusionConstraint,
    NormalizedConstraints,
    WholeOutcomeProjectionRule,
    build_tabular_baseline_constraints,
)
from code.evidence import build_case_evidence
from code.main import compute_checkpoint_key, run_batch
from code.media import MediaInspector, MediaObservationCache, SamplingConfig, VideoInterval, extract_video_frames, resolve_safe_media_path
from code.model_client import (
    GeminiModelAdapter,
    ModelConfig,
    ModelPricing,
    ModelResponse,
    MockModelAdapter,
    OpenAIModelAdapter,
    ProviderTransientError,
    RuntimeModelClient,
    TokenUsage,
    ToolCallRequest,
)
from code.optimizer import enumerate_discrete_optimum, optimize_plan, verify_allocation_plan
from code.output_schema import OUTPUT_CSV_COLUMNS, validate_output_csv
from code.repository import DatasetRepository
from code.schemas import (
    AdRecord,
    CampaignBrief,
    CaseEvidenceBundle,
    DeliveryEvaluation,
    DeliveryRecord,
    PrimaryMetricResult,
    RequestRecord,
    ScopeRecord,
    SecondaryMetricResult,
)

from .conftest import skip_without_hackathon_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def _make_mock_client(
    handler,
    *,
    max_retries: int = 1,
    primary_model: str = "gemini-test-primary",
    vision_model: str = "gemini-test-vision",
) -> RuntimeModelClient:
    cfg = ModelConfig(
        provider="mock",
        primary_model=primary_model,
        vision_model=vision_model,
        max_retries=max_retries,
        backoff_base_s=0.001,
        pricing={
            primary_model: ModelPricing(input_usd_per_1m=Decimal("0.10"), output_usd_per_1m=Decimal("0.40")),
            vision_model: ModelPricing(input_usd_per_1m=Decimal("0.10"), output_usd_per_1m=Decimal("0.40")),
        },
    )
    return RuntimeModelClient(cfg, adapter=MockModelAdapter(handler), sleep_fn=lambda _: None)


def _synthetic_bundle(
    *,
    case_id: str = "syn_case",
    budget_usd: str = "120",
    operator: str = "<=",
    limit_pct: str = "10",
    objective: str = "max_confirmed_outcomes",
) -> CaseEvidenceBundle:
    req = RequestRecord(
        case_id=case_id,
        campaign_id="camp_syn",
        question="Synthetic bundle test request.",
        as_of="2026-06-01",
        decision_deadline="2026-06-05",
        budget_cents=int(Decimal(budget_usd) * 100),
        budget_usd=Decimal(budget_usd),
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        secondary_metric="uninstall_rate",
        secondary_operator=operator,  # type: ignore[arg-type]
        secondary_limit_pct=Decimal(limit_pct),
    )
    brief = CampaignBrief(
        campaign_id="camp_syn",
        brand="Brand",
        title="Synthetic",
        about="Test",
        primary_metric_desc="Orders",
        qualifying_outcome_desc="Paid order",
        raw_markdown="# Brand",
    )
    s1 = ScopeRecord(
        scope_id="sc_1", case_id=case_id, country="US", region="Seattle",
        audience="new", platform="meta", channel="feed", eligible=1, max_spend_cents=8000,
    )
    s2 = ScopeRecord(
        scope_id="sc_2", case_id=case_id, country="US", region="Boston",
        audience="new", platform="meta", channel="feed", eligible=1, max_spend_cents=8000,
    )
    a1 = AdRecord(ad_id="ad_1", campaign_id="camp_syn", ad_source="campaign", brand="Brand")
    a2 = AdRecord(ad_id="ad_2", campaign_id="camp_syn", ad_source="campaign", brand="Brand")
    deliveries = [
        DeliveryEvaluation(
            delivery=DeliveryRecord(delivery_id="del_1", scope_id="sc_1", delivery_date="2026-05-20", impressions=1000, clicks=50, spend_cents=5000, ad_id="ad_1"),
            scope=s1,
            ad=a1,
            primary=PrimaryMetricResult(name=objective, value=Decimal("10"), unit="count", status="confirmed", spend_cents=5000, qualifying_outcomes=10),  # type: ignore[arg-type]
            secondary=SecondaryMetricResult(name="uninstall_rate", value=Decimal("8"), status="confirmed", operator=operator, limit_pct=Decimal(limit_pct), meets_limit=True, numerator=4, denominator=50),  # type: ignore[arg-type]
            is_rollout_eligible_candidate=True,
        ),
        DeliveryEvaluation(
            delivery=DeliveryRecord(delivery_id="del_2", scope_id="sc_2", delivery_date="2026-05-20", impressions=1000, clicks=50, spend_cents=5000, ad_id="ad_2"),
            scope=s2,
            ad=a2,
            primary=PrimaryMetricResult(name=objective, value=Decimal("10"), unit="count", status="confirmed", spend_cents=5000, qualifying_outcomes=10),  # type: ignore[arg-type]
            secondary=SecondaryMetricResult(name="uninstall_rate", value=Decimal("8"), status="confirmed", operator=operator, limit_pct=Decimal(limit_pct), meets_limit=True, numerator=4, denominator=50),  # type: ignore[arg-type]
            is_rollout_eligible_candidate=True,
        ),
    ]
    return CaseEvidenceBundle(
        request=req, brief=brief, scopes=[s1, s2], deliveries=deliveries, campaign_ads=[a1, a2]
    )


def _prov(source_id: str, text: str = "Synthetic") -> ExtendedProvenance:
    return ExtendedProvenance(
        source_id=source_id, original_text=text, normalized_value="1", unit="USD",
        applicable_scope="case", effective_on="2026-06-01", reported_on="2026-06-01",
    )


# ---------------------------------------------------------------------------
# 1. Combined multi-market bundle math & verifier tests (<=, >=, 0-den, floor, weighting)
# ---------------------------------------------------------------------------

def test_bundle_aggregate_le_allows_failing_individual_when_explicit_and_verifies() -> None:
    bundle = _synthetic_bundle(budget_usd="120", operator="<=", limit_pct="10")
    norm = build_tabular_baseline_constraints(bundle)
    norm.bundle_mode_exclusive = True
    p = _prov("syn_case")
    # Opt A fails 10% individually (3/20 = 15%), Opt B passes (1/20 = 5%); combined A+B = 4/40 = 10% <= 10%
    opt_a = BundleOptionConstraint(
        bundle_id="opt_a", label="Seattle A",
        legs=[BundleLegConstraint(ad_id="ad_1", scope_id="sc_1", spend_cents=6000, projected_outcomes=Decimal("12"), projected_secondary_numerator=3, projected_secondary_denominator=20)],
        provenance=p,
    )
    opt_b = BundleOptionConstraint(
        bundle_id="opt_b", label="Boston B",
        legs=[BundleLegConstraint(ad_id="ad_2", scope_id="sc_2", spend_cents=6000, projected_outcomes=Decimal("8"), projected_secondary_numerator=1, projected_secondary_denominator=20)],
        provenance=p,
    )
    opt_c = BundleOptionConstraint(
        bundle_id="opt_c", label="Two-market bundle",
        legs=[
            BundleLegConstraint(ad_id="ad_1", scope_id="sc_1", spend_cents=4200, projected_outcomes=Decimal("10"), projected_secondary_numerator=1, projected_secondary_denominator=12),
            BundleLegConstraint(ad_id="ad_2", scope_id="sc_2", spend_cents=5800, projected_outcomes=Decimal("7"), projected_secondary_numerator=1, projected_secondary_denominator=18),
        ],
        provenance=p,
    )
    norm.bundle_options = [opt_a, opt_b, opt_c]
    norm.mutual_exclusions = [
        MutualExclusionConstraint(group_id="mx_ac", member_bundle_ids=["opt_c", "opt_a"], max_selected=1, provenance=p),
        MutualExclusionConstraint(group_id="mx_bc", member_bundle_ids=["opt_c", "opt_b"], max_selected=1, provenance=p),
    ]
    norm.aggregate_secondary_limits = [
        AggregateSecondaryLimitConstraint(
            limit_id="agg_10",
            permitted_bundle_ids=["opt_a", "opt_b", "opt_c"],
            operator="<=",
            limit_pct=Decimal("10"),
            allow_individual_threshold_override=True,
            provenance=p,
        )
    ]

    res = optimize_plan(bundle, norm)
    assert res.solver_status == "optimal"
    assert res.verification is not None and res.verification.passed
    assert res.total_allocated_cents == 12000
    assert res.unallocated_budget_cents == 0
    assert res.objective_value == Decimal("20")
    assert {a.bundle_id for a in res.allocations} == {"opt_a", "opt_b"}
    assert res.aggregate_secondary_checks[0].total_numerator == 4
    assert res.aggregate_secondary_checks[0].total_denominator == 40
    assert res.aggregate_secondary_checks[0].meets_limit is True

    enum_obj, _ = enumerate_discrete_optimum(bundle, norm)
    assert enum_obj == Fraction(20, 1)

    # Negative case: add explicit per-market 12% cap -> opt_a (15% > 12%) must be excluded, opt_c wins!
    norm.aggregate_secondary_limits[0].per_member_operator = "<="
    norm.aggregate_secondary_limits[0].per_member_limit_pct = Decimal("12")
    res_per_mkt = optimize_plan(bundle, norm)
    assert res_per_mkt.solver_status == "optimal"
    assert res_per_mkt.verification is not None and res_per_mkt.verification.passed
    assert {a.bundle_id for a in res_per_mkt.allocations} == {"opt_c"}
    assert res_per_mkt.total_allocated_cents == 10000
    assert res_per_mkt.unallocated_budget_cents == 2000
    assert res_per_mkt.objective_value == Decimal("17")
    assert res_per_mkt.aggregate_secondary_checks[0].total_numerator == 2
    assert res_per_mkt.aggregate_secondary_checks[0].total_denominator == 30

    # Tamper check: forcing opt_a into allocations under 12% per-market cap must fail verifier
    bad_res = res_per_mkt.model_copy(update={"allocations": res.allocations, "total_allocated_cents": 12000, "unallocated_budget_cents": 0})
    ver = verify_allocation_plan(bundle, norm, bad_res)
    assert not ver.passed
    assert any("bundle_per_member_secondary_violated" in v for v in ver.violations)


def test_bundle_aggregate_ge_operator_nonzero_den_floor_and_weighted_avg() -> None:
    # >= operator: Opt A has 80/100 (80% < 85%), Opt B has 90/100 (90%), Opt Z has 0 denominator (excluded)
    # Combined A+B = 170/200 = 85.0% >= 85% -> both selected!
    bundle = _synthetic_bundle(budget_usd="150", operator=">=", limit_pct="85")
    norm = build_tabular_baseline_constraints(bundle)
    norm.bundle_mode_exclusive = True
    norm.whole_outcome_floor = True
    p = _prov("syn_case")
    opt_a = BundleOptionConstraint(
        bundle_id="opt_a",
        legs=[BundleLegConstraint(ad_id="ad_1", scope_id="sc_1", spend_cents=6000, projected_outcomes=Decimal("10.9"), projected_secondary_numerator=80, projected_secondary_denominator=100)],
        provenance=p,
    )
    opt_b = BundleOptionConstraint(
        bundle_id="opt_b",
        legs=[BundleLegConstraint(ad_id="ad_2", scope_id="sc_2", spend_cents=6000, projected_outcomes=Decimal("8.7"), projected_secondary_numerator=90, projected_secondary_denominator=100)],
        provenance=p,
    )
    opt_zero = BundleOptionConstraint(
        bundle_id="opt_zero",
        legs=[BundleLegConstraint(ad_id="ad_1", scope_id="sc_1", spend_cents=2000, projected_outcomes=Decimal("5"), projected_secondary_numerator=0, projected_secondary_denominator=0)],
        provenance=p,
    )
    norm.bundle_options = [opt_a, opt_b, opt_zero]
    norm.aggregate_secondary_limits = [
        AggregateSecondaryLimitConstraint(
            limit_id="agg_ge_85",
            permitted_bundle_ids=["opt_a", "opt_b"],
            operator=">=",
            limit_pct=Decimal("85"),
            allow_individual_threshold_override=True,
            provenance=p,
        )
    ]

    res = optimize_plan(bundle, norm)
    assert res.solver_status == "optimal"
    assert res.verification is not None and res.verification.passed
    # Whole-outcome floor: floor(10.9)=10 + floor(8.7)=8 = 18
    assert res.objective_value == Decimal("18")
    assert {a.bundle_id for a in res.allocations} == {"opt_a", "opt_b"}
    assert any("zero_or_missing_projected_secondary_counts" in r for ex in res.excluded_candidates for r in ex.reasons)

    # Negative >= case: threshold raised to 88% -> A+B (85%) cannot join; only B (90%) passes!
    norm.aggregate_secondary_limits[0].limit_pct = Decimal("88")
    res_hi = optimize_plan(bundle, norm)
    assert {a.bundle_id for a in res_hi.allocations} == {"opt_b"}
    assert res_hi.objective_value == Decimal("8")

    # Never average percentages without weighting denominators:
    # 0/10 (0%) + 18/90 (20%) has unweighted avg 10%, but weighted rate is 18/100 = 18% (> 10% limit).
    bundle_w = _synthetic_bundle(budget_usd="150", operator="<=", limit_pct="10")
    norm_w = build_tabular_baseline_constraints(bundle_w)
    norm_w.bundle_mode_exclusive = True
    norm_w.bundle_options = [
        BundleOptionConstraint(
            bundle_id="small_den",
            legs=[BundleLegConstraint(ad_id="ad_1", scope_id="sc_1", spend_cents=5000, projected_outcomes=Decimal("5"), projected_secondary_numerator=0, projected_secondary_denominator=10)],
            provenance=p,
        ),
        BundleOptionConstraint(
            bundle_id="large_den",
            legs=[BundleLegConstraint(ad_id="ad_2", scope_id="sc_2", spend_cents=5000, projected_outcomes=Decimal("20"), projected_secondary_numerator=18, projected_secondary_denominator=90)],
            provenance=p,
        ),
    ]
    norm_w.aggregate_secondary_limits = [
        AggregateSecondaryLimitConstraint(
            limit_id="agg_w",
            permitted_bundle_ids=["small_den", "large_den"],
            operator="<=",
            limit_pct=Decimal("10"),
            allow_individual_threshold_override=True,
            provenance=p,
        )
    ]
    res_w = optimize_plan(bundle_w, norm_w)
    assert {a.bundle_id for a in res_w.allocations} == {"small_den"}  # large_den rejected because 18/100 = 18% > 10%


# ---------------------------------------------------------------------------
# 2. Offline End-to-End Agent Tests (Mocked Native Tool Calls)
# ---------------------------------------------------------------------------

def _scripted_tool_loop(steps: list[dict[str, Any]]):
    """Build a MockModelAdapter handler from scripted step responses."""
    idx = {"i": 0}

    def handler(**kwargs):
        i = idx["i"]
        idx["i"] += 1
        step = steps[i] if i < len(steps) else steps[-1]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(**kwargs)
        tcs = [ToolCallRequest(**tc) for tc in step.get("tool_calls", [])]
        return ModelResponse(
            text=step.get("text", ""),
            tool_calls=tcs,
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=120, output_tokens=45, total_tokens=165, is_usage_available=True),
        )

    return handler


@skip_without_hackathon_dataset
def test_agent_ordinary_capped_and_shared_cap_e2e() -> None:
    repo = DatasetRepository(DATASET_DIR)

    # A) Ordinary capped allocation (case_02) - adaptive minimal tool calls
    req_02 = repo.load_request_by_id("case_02", DATASET_DIR / "sample_marketing_requests.csv")
    client_02 = _make_mock_client(
        _scripted_tool_loop(
            [
                {
                    "tool_calls": [
                        {"call_id": "c1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_02"}},
                        {"call_id": "c2", "name": "get_scoped_performance", "arguments": {"case_id": "case_02"}},
                    ]
                },
                {"tool_calls": [{"call_id": "c3", "name": "run_optimizer", "arguments": {"case_id": "case_02"}}]},
                {
                    "text": json.dumps(
                        {
                            "creative_recommendations": [],
                            "comparisons": [],
                            "evidence_refs": [
                                {"source_id": "case_02", "detail": "$171 budget and Jan 17 cutoff."},
                                {"source_id": "scope_40", "detail": "Chicago eligible placement capped at $77."},
                                {"source_id": "scope_54", "detail": "NYC eligible placement capped at $77."},
                            ],
                            "rationale": "Allocate $77 to ad_04 in Chicago (scope_40) and $77 to ad_05 in NYC (scope_54), leaving $17 unallocated.",
                        }
                    )
                },
            ]
        )
    )
    res_02 = CampaignAgent(repo=repo, model_client=client_02).run_case(req_02)
    assert res_02.execution_status == "success"
    assert res_02.output_row is not None
    assert res_02.output_row.unallocated_budget_usd == 17
    assert {(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in res_02.output_row.allocations} == {
        ("ad_04", "scope_40", 77),
        ("ad_05", "scope_54", 77),
    }

    # B) Shared cap + future/dated terms (case_82)
    req_82 = repo.load_request_by_id("case_82", DATASET_DIR / "marketing_requests.csv")
    client_82 = _make_mock_client(
        _scripted_tool_loop(
            [
                {
                    "tool_calls": [
                        {"call_id": "c1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_82"}},
                        {"call_id": "c2", "name": "get_scoped_performance", "arguments": {"case_id": "case_82"}},
                        {"call_id": "c3", "name": "get_commercial_terms", "arguments": {"case_id": "case_82"}},
                    ]
                },
                {
                    "tool_calls": [
                        {
                            "call_id": "c4",
                            "name": "normalize_and_validate_constraints",
                            "arguments": {
                                "case_id": "case_82",
                                "constraints_payload": {
                                    "shared_caps": [
                                        {
                                            "cap_kind": "shared",
                                            "cap_cents": 11000,
                                            "ad_ids": ["ad_135", "ad_136"],
                                            "scope_ids": [],
                                            "provenance": {
                                                "source_id": "case_82",
                                                "original_text": "The shared cap published and effective on 2026-10-05 is $110.",
                                                "normalized_value": "110.00",
                                                "unit": "USD",
                                                "applicable_scope": "ad_135,ad_136",
                                                "effective_on": "2026-10-05",
                                                "reported_on": "2026-10-05",
                                            },
                                        }
                                    ]
                                },
                            },
                        }
                    ]
                },
                {"tool_calls": [{"call_id": "c5", "name": "run_optimizer", "arguments": {"case_id": "case_82"}}]},
                {
                    "text": json.dumps(
                        {
                            "creative_recommendations": [],
                            "comparisons": [
                                {
                                    "status": "proposed",
                                    "comparison_id": None,
                                    "arms": ["ad_136 current", "ad_136 showing passing test before preview"],
                                    "varied": ["passing test result placement"],
                                    "held_fixed": ["audience", "placement", "CTA"],
                                    "decision_rule": "Switch if passing test placement lowers CPA while keeping failure rate <= 12%.",
                                }
                            ],
                            "evidence_refs": [
                                {"source_id": "case_82", "detail": "Shared cap $110 effective 2026-10-05."}
                            ],
                            "rationale": "Shared cap limits ad_135 + ad_136 to $110, leaving $15 unallocated.",
                        }
                    )
                },
            ]
        )
    )
    res_82 = CampaignAgent(repo=repo, model_client=client_82).run_case(req_82)
    assert res_82.execution_status == "success"
    assert res_82.output_row is not None
    assert sum(a.allocation_usd for a in res_82.output_row.allocations) == 110
    assert res_82.output_row.unallocated_budget_usd == 15


@skip_without_hackathon_dataset
def test_agent_multimarket_bundles_e2e_case_293_and_442() -> None:
    repo = DatasetRepository(DATASET_DIR)

    for cid, has_per_market, exp_unalloc, exp_pairs in [
        ("case_293", False, 0, {("ad_13", "scope_291", 60), ("ad_12", "scope_292", 60)}),
        ("case_442", True, 20, {("ad_13", "scope_293", 42), ("ad_12", "scope_294", 58)}),
    ]:
        req = repo.load_request_by_id(cid, DATASET_DIR / "marketing_requests.csv")
        b = build_case_evidence(repo, req)
        s_sea = next(s.scope_id for s in b.scopes if s.region == "Seattle")
        s_bos = next(s.scope_id for s in b.scopes if s.region == "Boston")

        agg_limit: dict[str, Any] = {
            "limit_id": "agg_uninstall",
            "permitted_bundle_ids": ["seattle_video", "boston_text", "two_market_bundle"],
            "operator": "<=",
            "limit_pct": "10",
            "allow_individual_threshold_override": True,
            "provenance": {
                "source_id": cid,
                "original_text": "Apply the 10% secondary limit to the rollout using its combined projected uninstall and install counts.",
                "normalized_value": "10",
                "unit": "percent",
                "applicable_scope": "case",
                "effective_on": req.as_of,
                "reported_on": req.as_of,
            },
        }
        if has_per_market:
            agg_limit["per_member_operator"] = "<="
            agg_limit["per_member_limit_pct"] = "12"

        payload = {
            "bundle_mode_exclusive": True,
            "bundle_options": [
                {
                    "bundle_id": "seattle_video",
                    "label": "Seattle video",
                    "legs": [{"ad_id": "ad_13", "scope_id": s_sea, "spend_cents": 6000, "projected_outcomes": "12", "projected_secondary_numerator": 3, "projected_secondary_denominator": 20}],
                    "provenance": {"source_id": cid, "original_text": "Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3 expected uninstalls.", "normalized_value": "60", "unit": "USD", "applicable_scope": s_sea},
                },
                {
                    "bundle_id": "boston_text",
                    "label": "Boston text",
                    "legs": [{"ad_id": "ad_12", "scope_id": s_bos, "spend_cents": 6000, "projected_outcomes": "8", "projected_secondary_numerator": 1, "projected_secondary_denominator": 20}],
                    "provenance": {"source_id": cid, "original_text": "Boston text: spend $60 on ad_12 in Boston for 8 qualifying orders from 20 installs with 1 expected uninstall.", "normalized_value": "60", "unit": "USD", "applicable_scope": s_bos},
                },
                {
                    "bundle_id": "two_market_bundle",
                    "label": "Two-market bundle",
                    "legs": [
                        {"ad_id": "ad_13", "scope_id": s_sea, "spend_cents": 4200, "projected_outcomes": "10", "projected_secondary_numerator": 1, "projected_secondary_denominator": 12},
                        {"ad_id": "ad_12", "scope_id": s_bos, "spend_cents": 5800, "projected_outcomes": "7", "projected_secondary_numerator": 1, "projected_secondary_denominator": 18},
                    ],
                    "provenance": {"source_id": cid, "original_text": "Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7.", "normalized_value": "100", "unit": "USD", "applicable_scope": "bundle"},
                },
            ],
            "mutual_exclusions": [
                {"group_id": "mx1", "member_bundle_ids": ["two_market_bundle", "seattle_video"], "max_selected": 1, "provenance": {"source_id": cid, "original_text": "The bundle overlaps both standalone buys.", "normalized_value": "1", "unit": "count", "applicable_scope": "bundle"}},
                {"group_id": "mx2", "member_bundle_ids": ["two_market_bundle", "boston_text"], "max_selected": 1, "provenance": {"source_id": cid, "original_text": "The bundle overlaps both standalone buys.", "normalized_value": "1", "unit": "count", "applicable_scope": "bundle"}},
            ],
            "aggregate_secondary_limits": [agg_limit],
        }

        client = _make_mock_client(
            _scripted_tool_loop(
                [
                    {"tool_calls": [{"call_id": "t1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": cid}}, {"call_id": "t2", "name": "get_scoped_performance", "arguments": {"case_id": cid}}]},
                    {"tool_calls": [{"call_id": "t3", "name": "normalize_and_validate_constraints", "arguments": {"case_id": cid, "constraints_payload": payload}}]},
                    {"tool_calls": [{"call_id": "t4", "name": "run_optimizer", "arguments": {"case_id": cid}}]},
                    {"text": json.dumps({"creative_recommendations": [], "comparisons": [], "evidence_refs": [{"source_id": cid, "detail": "Signed fixed bundle plan."}], "rationale": "Verified optimal bundle selection."})},
                ]
            )
        )
        res = CampaignAgent(repo=repo, model_client=client).run_case(req)
        assert res.execution_status == "success"
        assert res.output_row is not None
        assert res.output_row.unallocated_budget_usd == exp_unalloc
        assert {(a.ad_variant_id, a.scope.scope_id, a.allocation_usd) for a in res.output_row.allocations} == exp_pairs


@skip_without_hackathon_dataset
def test_agent_ab_confounds_pending_future_and_peer_e2e() -> None:
    repo = DatasetRepository(DATASET_DIR)

    # Confounded A/B test (case_32 -> ab-test_32)
    req_32 = repo.load_request_by_id("case_32", DATASET_DIR / "sample_marketing_requests.csv")
    client_32 = _make_mock_client(
        _scripted_tool_loop(
            [
                {"tool_calls": [{"call_id": "t1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_32"}}, {"call_id": "t2", "name": "audit_ab_comparisons", "arguments": {"case_id": "case_32"}}, {"call_id": "t3", "name": "run_optimizer", "arguments": {"case_id": "case_32"}}]},
                {
                    "text": json.dumps(
                        {
                            "creative_recommendations": [{"ad_variant_id": "ad_102", "element": "cup count", "proposed_change": "Isolate cup count while holding flavor fixed.", "source_id": "ab-test_32"}],
                            "comparisons": [{"status": "analyzed", "comparison_id": "ab-test_32", "arms": ["arm_01", "arm_02"], "varied": ["flavor", "cup count"], "held_fixed": ["audience", "placement"], "finding": "Both flavor and cup count varied (confounded)."}],
                            "evidence_refs": [{"source_id": "ab-test_32", "detail": "Confounded multi-element comparison."}],
                            "rationale": "Confounded test cannot isolate a single creative element.",
                        }
                    )
                },
            ]
        )
    )
    res_32 = CampaignAgent(repo=repo, model_client=client_32).run_case(req_32)
    assert res_32.execution_status == "success"
    assert res_32.output_row is not None
    assert res_32.output_row.comparisons[0].comparison_id == "ab-test_32"

    # Peer benchmark retrieval (case_68)
    req_68 = repo.load_request_by_id("case_68", DATASET_DIR / "marketing_requests.csv")
    client_68 = _make_mock_client(
        _scripted_tool_loop(
            [
                {"tool_calls": [{"call_id": "t1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_68"}}, {"call_id": "t2", "name": "get_peer_evidence", "arguments": {"case_id": "case_68"}}, {"call_id": "t3", "name": "run_optimizer", "arguments": {"case_id": "case_68"}}]},
                {"text": json.dumps({"creative_recommendations": [], "comparisons": [], "evidence_refs": [{"source_id": "case_68", "detail": "Request details."}], "rationale": "Peer benchmarks cannot be funded."})},
            ]
        )
    )
    res_68 = CampaignAgent(repo=repo, model_client=client_68).run_case(req_68)
    assert res_68.execution_status == "success"
    assert res_68.output_row is not None
    peer_ids = {ev.ad.ad_id for ev in build_case_evidence(repo, req_68, include_campaign_peers=True).peer_deliveries}
    assert all(a.ad_variant_id not in peer_ids for a in res_68.output_row.allocations)


@skip_without_hackathon_dataset
def test_agent_visual_approval_adaptive_denser_inspection(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    req = repo.load_request_by_id("case_216", DATASET_DIR / "marketing_requests.csv")

    # Vision mock: sparse sampling returns insufficient/absent; dense sampling observes "Samsung presents"
    def handler(**kwargs):
        if kwargs.get("tools") is None:
            # Vision or judge call
            prompt_txt = kwargs["messages"][0]["content"]
            if "Required creative condition" in prompt_txt:
                # Approval judge: check ONLY the factual observations JSON section
                obs_part = prompt_txt.split("Factual observations JSON:", 1)[-1]
                if "Samsung presents" in obs_part:
                    return ModelResponse(text=json.dumps({"status": "approved", "reason": "Observed in served interval."}), provider="mock", model_id=kwargs["model_id"])
                return ModelResponse(text=json.dumps({"status": "uncertain", "reason": "Sparse samples did not confirm.", "recommended_followup_inspection": "Use denser step_ms=400."}), provider="mock", model_id=kwargs["model_id"])
            # Vision frame extraction call: check if dense (many images) vs sparse (<= 3)
            img_count = len(kwargs.get("images") or [])
            obs_text = ["Samsung presents"] if img_count >= 10 else []
            return ModelResponse(
                text=json.dumps({
                    "visible_text": obs_text,
                    "disclosures_and_ui_labels": obs_text,
                    "observation_details": "Samsung presents intro shown" if obs_text else "Sparse frame",
                    "insufficient_evidence": img_count < 10,
                }),
                provider="mock",
                model_id=kwargs["model_id"],
            )

        # Tool-calling agent turns
        turn = sum(1 for m in kwargs["messages"] if m.get("role") == "assistant")
        if turn == 0:
            tcs = [
                ToolCallRequest(call_id="t1", name="get_commercial_terms", arguments={"case_id": "case_216"}),
                ToolCallRequest(call_id="t2", name="inspect_creative_asset", arguments={"case_id": "case_216", "ad_id": "ad_195", "samples_per_interval": 2}),
            ]
        elif turn == 1:
            tcs = [
                ToolCallRequest(
                    call_id="t3",
                    name="evaluate_visual_approval",
                    arguments={
                        "case_id": "case_216",
                        "ad_id": "ad_195",
                        "scope_id": "scope_1169",
                        "required_detail": "Samsung presents",
                        "source_id": "ad-limit_783",
                        "original_text": "The “Samsung presents” introduction must be visible in the served window.",
                    },
                )
            ]
        elif turn == 2:
            # Saw uncertain -> re-inspect densely with step_ms=400!
            tcs = [
                ToolCallRequest(call_id="t4", name="inspect_creative_asset", arguments={"case_id": "case_216", "ad_id": "ad_195", "step_ms": 400}),
            ]
        elif turn == 3:
            tcs = [
                ToolCallRequest(
                    call_id="t5",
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
                ToolCallRequest(call_id="t6", name="run_optimizer", arguments={"case_id": "case_216"}),
            ]
        else:
            return ModelResponse(
                text=json.dumps({
                    "creative_recommendations": [{"ad_variant_id": "ad_195", "element": "opening", "proposed_change": "Keep Samsung presents opener.", "source_id": "ad_195"}],
                    "comparisons": [],
                    "evidence_refs": [{"source_id": "ad-limit_783", "detail": "Served footage shows Samsung presents."}],
                    "rationale": "Denser served-interval inspection verified Samsung presents on ad_195.",
                }),
                provider="mock",
                model_id=kwargs["model_id"],
            )
        return ModelResponse(tool_calls=tcs, provider="mock", model_id=kwargs["model_id"])

    client = _make_mock_client(handler)
    inspector = MediaInspector(DATASET_DIR, model_client=client, cache=MediaObservationCache(tmp_path / "mcache"))
    res = CampaignAgent(repo=repo, model_client=client, media_inspector=inspector).run_case(req)
    assert res.execution_status == "success"
    eval_calls = [tc for tc in res.trace.tool_calls if tc.tool_name == "evaluate_visual_approval"]
    assert len(eval_calls) == 2
    assert all(tc.ok and not tc.blocked_duplicate for tc in eval_calls)
    assert [v["status"] for v in res.trace.visual_verdicts] == ["uncertain", "approved"]
    assert res.output_row is not None
    assert any(a.ad_variant_id == "ad_195" and a.allocation_usd == 160 for a in res.output_row.allocations)


@skip_without_hackathon_dataset
def test_agent_guardrails_errors_duplicates_budget_tampering_and_citations() -> None:
    repo = DatasetRepository(DATASET_DIR)

    # 1. Unsupported/malformed constraint -> conservatively blocked
    req_36 = repo.load_request_by_id("case_36", DATASET_DIR / "marketing_requests.csv")
    client_bad_c = _make_mock_client(
        _scripted_tool_loop(
            [
                {
                    "tool_calls": [
                        {
                            "call_id": "t1",
                            "name": "normalize_and_validate_constraints",
                            "arguments": {
                                "case_id": "case_36",
                                "constraints_payload": {
                                    "outcome_value_terms": [
                                        {
                                            "ad_id": "ad_09",
                                            "value_cents": 9900,
                                            "provenance": {
                                                "source_id": "case_36",
                                                "original_text": "fabricated quote not in request",
                                                "normalized_value": "99",
                                                "unit": "USD",
                                                "applicable_scope": "ad_09",
                                            },
                                        }
                                    ]
                                },
                            },
                        }
                    ]
                },
                {"text": json.dumps({"creative_recommendations": [], "comparisons": [], "evidence_refs": [], "rationale": "Blocked."})},
            ]
        )
    )
    res_bad_c = CampaignAgent(repo=repo, model_client=client_bad_c).run_case(req_36)
    assert res_bad_c.execution_status == "conservatively_blocked"
    assert res_bad_c.output_row is not None
    assert res_bad_c.output_row.allocations == []
    assert res_bad_c.output_row.unallocated_budget_usd == 125

    # 2. Unknown tool, invalid args, repeated identical tool call, invalid citations, AND tampered numeric override
    req_88 = repo.load_request_by_id("case_88", DATASET_DIR / "marketing_requests.csv")
    client_g = _make_mock_client(
        _scripted_tool_loop(
            [
                {
                    "tool_calls": [
                        {"call_id": "u1", "name": "run_raw_sql", "arguments": {"sql": "SELECT * FROM ads"}},
                        {"call_id": "b1", "name": "get_scoped_performance", "arguments": {"case_id": "wrong_case"}},
                        {"call_id": "g1", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_88"}},
                        {"call_id": "g2", "name": "get_campaign_brief_and_request", "arguments": {"case_id": "case_88"}},
                        {"call_id": "g3", "name": "get_commercial_terms", "arguments": {"case_id": "case_88"}},
                        {
                            "call_id": "tf1",
                            "name": "compute_experiment_feasibility",
                            "arguments": {
                                "case_id": "case_88",
                                "test_spec": {
                                    "target_scope_id": "scope_289",
                                    "slot_date": "2026-01-28",
                                    "media_floor_per_arm_cents": 2200,
                                    "setup_fee_cents": 600,
                                    "num_arms": 2,
                                    "min_recipients_per_arm": 15,
                                    "daily_capacity_per_arm": 18,
                                    "review_lag_days": 2,
                                    "start_date_is_day_zero": True,
                                    "result_deadline": "2026-01-31",
                                    "provenance": {
                                        "source_id": "ad-limit_13",
                                        "original_text": "The agreed media floor is $22 for each arm and the experiment readout setup is $6 once.",
                                        "normalized_value": "50",
                                        "unit": "USD",
                                        "applicable_scope": "scope_289",
                                    },
                                },
                            },
                        },
                    ]
                },
                {
                    # Attempt to tamper with allocations, unallocated_budget_usd, test cost, fits_budget, and cite invalid/post-cutoff source!
                    "text": json.dumps(
                        {
                            "allocations": [{"ad_variant_id": "ad_05", "scope": {"scope_id": "scope_289"}, "allocation_usd": 999}],
                            "unallocated_budget_usd": 0,
                            "creative_recommendations": [],
                            "comparisons": [
                                {
                                    "status": "proposed",
                                    "comparison_id": None,
                                    "arms": ["current", "model-check first"],
                                    "varied": ["opening"],
                                    "held_fixed": ["audience", "offer"],
                                    "estimated_cost_usd": 1,
                                    "available_for_test_usd": 999,
                                    "fits_budget": True,
                                    "fits_deadline": True,
                                    "decision_rule": "Switch if cheaper.",
                                }
                            ],
                            "evidence_refs": [
                                {"source_id": "fake_source_999", "detail": "Hallucinated"},
                                {"source_id": "ad-limit_13", "detail": "Signed test pricing."},
                            ],
                            "rationale": "Run validated placements.",
                        }
                    )
                },
            ]
        )
    )
    res_g = CampaignAgent(repo=repo, model_client=client_g).run_case(req_88)
    assert res_g.execution_status == "success"
    assert res_g.output_row is not None
    # Tampered allocations/test figures overwritten with verified values:
    assert res_g.output_row.unallocated_budget_usd == 0 or res_g.output_row.unallocated_budget_usd == 166 - sum(a.allocation_usd for a in res_g.output_row.allocations)
    assert res_g.output_row.comparisons[0].estimated_cost_usd == 50
    assert res_g.output_row.comparisons[0].fits_budget is False  # NYC $98 + Chicago $68 = $166 -> $0 left < $50
    assert res_g.output_row.comparisons[0].fits_deadline is True  # Jan 28 + 1 + 2 = Jan 31 <= Jan 31
    assert all(e.source_id != "fake_source_999" for e in res_g.output_row.evidence_refs)
    assert any("duplicate_tool_call_blocked" in g for g in res_g.trace.guardrail_events)
    assert any("attempted_numeric_override_blocked:allocations" in g for g in res_g.trace.guardrail_events)
    assert any("attempted_numeric_override_blocked:estimated_cost_usd" in g for g in res_g.trace.guardrail_events)
    assert any("invalid_evidence_ref_rejected:fake_source_999" in g for g in res_g.trace.guardrail_events)

    # 3. Tool budget exhaustion (max_model_calls=1 -> hits budget before synthesis -> incomplete)
    req_01 = repo.load_request_by_id("case_01", DATASET_DIR / "sample_marketing_requests.csv")
    client_exh = _make_mock_client(
        _scripted_tool_loop([{"tool_calls": [{"call_id": "c1", "name": "get_scoped_performance", "arguments": {"case_id": "case_01"}}]}])
    )
    res_exh = CampaignAgent(
        repo=repo,
        model_client=client_exh,
        config=AgentConfig(max_tool_turns=1, max_model_calls=1),
    ).run_case(req_01)
    assert res_exh.execution_status == "incomplete"
    assert res_exh.output_row is None


@skip_without_hackathon_dataset
def test_agent_provider_timeout_and_batch_checkpoint_resume_invalidation(tmp_path: Path) -> None:
    repo = DatasetRepository(DATASET_DIR)
    reqs = repo.load_requests(DATASET_DIR / "sample_marketing_requests.csv")[:2]

    # 1. Provider timeout / retry exhaustion -> complete failure without fabricated results
    failing_client = _make_mock_client(
        _scripted_tool_loop([ProviderTransientError("504 Gateway Timeout")]),
        max_retries=1,
    )
    fail_out = tmp_path / "fail_output.csv"
    fail_summary = run_batch(
        repo=repo,
        requests=reqs,
        output_path=fail_out,
        model_client=failing_client,
        agent_config=AgentConfig(),
        checkpoint_dir=tmp_path / "ck_fail",
        trace_dir=tmp_path / "tr_fail",
        media_cache_dir=tmp_path / "mc_fail",
        concurrency=1,
        resume=True,
    )
    assert fail_summary["csv_written"] is False
    assert not fail_out.exists()
    assert fail_summary["status_counts"]["failed"] == 2
    assert len(fail_summary["failed_or_incomplete"]) == 2

    # 2. Successful batch -> exact CSV schema & order -> checkpoint resume (0 calls) -> invalidation on model change
    call_counter = {"n": 0}

    def ok_handler(**kwargs):
        call_counter["n"] += 1
        msgs = kwargs["messages"]
        if len(msgs) == 1:
            # Extract case_id from prompt line `case_XX`
            txt = msgs[0]["content"]
            cid = txt.split("`")[1]
            return ModelResponse(
                tool_calls=[
                    ToolCallRequest(call_id="t1", name="get_campaign_brief_and_request", arguments={"case_id": cid}),
                    ToolCallRequest(call_id="t2", name="run_optimizer", arguments={"case_id": cid}),
                ],
                provider="mock",
                model_id=kwargs["model_id"],
                usage=TokenUsage(input_tokens=50, output_tokens=20, total_tokens=70, is_usage_available=True),
            )
        cid = msgs[1]["tool_calls"][0]["arguments"]["case_id"]
        return ModelResponse(
            text=json.dumps({
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [{"source_id": cid, "detail": "Verified case parameters."}],
                "rationale": f"Completed verified allocation for {cid}.",
            }),
            provider="mock",
            model_id=kwargs["model_id"],
            usage=TokenUsage(input_tokens=60, output_tokens=25, total_tokens=85, is_usage_available=True),
        )

    out_csv = tmp_path / "output.csv"
    ck_dir = tmp_path / "ck"
    tr_dir = tmp_path / "tr"
    mc_dir = tmp_path / "mc"
    client1 = _make_mock_client(ok_handler, primary_model="model-v1")
    s1 = run_batch(
        repo=repo,
        requests=reqs,
        output_path=out_csv,
        model_client=client1,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
        resume=True,
    )
    assert s1["csv_written"] is True
    assert s1["csv_validation"]["valid"] is True
    assert call_counter["n"] == 4  # 2 calls per case

    # Validate exact CSV header, LF endings, UTF-8, and order
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == OUTPUT_CSV_COLUMNS
        rows = list(reader)
        assert [r["case_id"] for r in rows] == [r.case_id for r in reqs]

    # Resume with same config -> 0 new model calls!
    call_counter["n"] = 0
    client2 = _make_mock_client(ok_handler, primary_model="model-v1")
    s2 = run_batch(
        repo=repo,
        requests=reqs,
        output_path=out_csv,
        model_client=client2,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
        resume=True,
    )
    assert s2["reused_from_checkpoint"] == 2
    assert call_counter["n"] == 0

    # Change model ID -> checkpoint invalidated -> re-executes!
    call_counter["n"] = 0
    client3 = _make_mock_client(ok_handler, primary_model="model-v2")
    s3 = run_batch(
        repo=repo,
        requests=reqs,
        output_path=out_csv,
        model_client=client3,
        agent_config=AgentConfig(),
        checkpoint_dir=ck_dir,
        trace_dir=tr_dir,
        media_cache_dir=mc_dir,
        concurrency=1,
        resume=True,
    )
    assert s3["reused_from_checkpoint"] == 0
    assert s3["checkpoint_events"]["key_mismatch"] == 2
    assert call_counter["n"] == 4

    # Checkpoint key also changes on request mutation
    mod_req = reqs[0].model_copy(update={"budget_cents": reqs[0].budget_cents + 100})
    k_orig = compute_checkpoint_key(request=reqs[0], dataset_fingerprint="d", code_fingerprint="c", model_config=client1.config, agent_config=AgentConfig())
    k_mod = compute_checkpoint_key(request=mod_req, dataset_fingerprint="d", code_fingerprint="c", model_config=client1.config, agent_config=AgentConfig())
    assert k_orig != k_mod


@skip_without_hackathon_dataset
def test_ffmpeg_decoded_pts_verification_and_multiturn_adapter_formatting(tmp_path: Path) -> None:
    mp4_abs = resolve_safe_media_path(DATASET_DIR, "media/samsung/fold8-quick-share-2640137879781161.mp4")
    frames, _ = extract_video_frames(
        mp4_abs,
        [VideoInterval(start_ms=7800, end_ms=12000)],
        SamplingConfig(samples_per_interval=3),
        work_dir=tmp_path / "pts",
    )
    assert len(frames) == 3
    assert all(f.timestamp_verified for f in frames)
    assert all(f.decoded_timestamp_ms is not None and 7800 <= f.decoded_timestamp_ms <= 12000 for f in frames)
    # First frame requested 7800 ms, actual decoded PTS in H.264 stream is > 7800 (e.g., ~7841 ms)
    assert frames[0].requested_timestamp_ms == 7800
    assert frames[0].decoded_timestamp_ms != frames[0].requested_timestamp_ms

    # Verify Gemini & OpenAI multi-turn tool-call/function-response message construction
    from types import SimpleNamespace
    from google.genai import types as gtypes
    from code.model_client import ToolDeclaration

    captured_gemini: dict[str, Any] = {}

    class _DummyGeminiModels:
        def generate_content(self, *, model, contents, config):
            captured_gemini["contents"] = contents
            return SimpleNamespace(
                text="Final answer",
                function_calls=None,
                candidates=[SimpleNamespace(content=gtypes.Content(role="model", parts=[gtypes.Part.from_text(text="Final answer")]))],
                usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, total_token_count=15),
            )

    gem_adapter = GeminiModelAdapter.__new__(GeminiModelAdapter)
    gem_adapter._api_key = "test"
    gem_adapter._client = SimpleNamespace(models=_DummyGeminiModels())
    raw_model_turn = gtypes.Content(
        role="model",
        parts=[gtypes.Part.from_function_call(name="get_scoped_performance", args={"case_id": "case_01"})],
    )
    gem_adapter.invoke(
        model_id="gemini-test",
        system_prompt="sys",
        messages=[
            {"role": "user", "content": "Analyze case_01"},
            {"role": "assistant", "content": "", "tool_calls": [{"call_id": "c1", "name": "get_scoped_performance", "arguments": {"case_id": "case_01"}}], "raw_content": raw_model_turn},
            {"role": "tool", "name": "get_scoped_performance", "tool_call_id": "c1", "response_dict": {"ok": True}, "content": '{"ok": true}'},
        ],
        tools=[ToolDeclaration(name="get_scoped_performance", description="desc", parameters_json_schema={"type": "object"})],
    )
    assert len(captured_gemini["contents"]) == 3
    assert captured_gemini["contents"][1] is raw_model_turn
    assert captured_gemini["contents"][2].role == "tool"
    assert captured_gemini["contents"][2].parts[0].function_response.name == "get_scoped_performance"

    captured_openai: dict[str, Any] = {}

    class _DummyOpenAICompletions:
        def create(self, **kwargs):
            captured_openai["messages"] = kwargs["messages"]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Done", tool_calls=None), finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    oa_adapter = OpenAIModelAdapter.__new__(OpenAIModelAdapter)
    oa_adapter._api_key = "test"
    oa_adapter._client = SimpleNamespace(chat=SimpleNamespace(completions=_DummyOpenAICompletions()))
    oa_adapter.invoke(
        model_id="gpt-test",
        system_prompt="sys",
        messages=[
            {"role": "user", "content": "Analyze case_01"},
            {"role": "assistant", "content": "", "tool_calls": [{"call_id": "c1", "name": "get_scoped_performance", "arguments": {"case_id": "case_01"}}]},
            {"role": "tool", "name": "get_scoped_performance", "tool_call_id": "c1", "content": '{"ok": true}'},
        ],
    )
    assert captured_openai["messages"][2]["role"] == "assistant"
    assert captured_openai["messages"][3]["role"] == "tool"
    assert captured_openai["messages"][3]["tool_call_id"] == "c1"
