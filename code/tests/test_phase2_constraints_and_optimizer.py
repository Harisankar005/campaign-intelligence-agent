"""Phase 2 regression, discrete-enumeration, mock-LLM, and metamorphic tests."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from code.constraints import (
    BlockOfferConstraint,
    CapacityConstraint,
    ExtendedProvenance,
    IncentiveCostTerm,
    LLMConstraintExtractor,
    MinAllocationConstraint,
    MutualExclusionConstraint,
    NormalizedConstraints,
    OutcomeValueTerm,
    SpendCapConstraint,
    TestSpecConstraint,
    VisualApprovalPrerequisite,
    WholeOutcomeProjectionRule,
    build_tabular_baseline_constraints,
)
from code.evaluation.sample_verifier import verify_sample_allocations
from code.evidence import build_case_evidence
from code.metrics import evaluate_delivery
from code.optimizer import (
    AllocationItem,
    OptimizationResult,
    compute_test_feasibility,
    enumerate_discrete_optimum,
    optimize_plan,
    verify_allocation_plan,
)
from code.repository import DatasetRepository
from code.schemas import (
    AdLimitRow,
    AdRecord,
    CampaignBrief,
    CaseEvidenceBundle,
    DeliveryRecord,
    OutcomeReportRow,
    RequestRecord,
    ScopeRecord,
    SecondaryReportRow,
    cents_to_decimal,
)

from .conftest import skip_without_hackathon_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def _make_synthetic_bundle(
    *,
    budget_cents: int = 10000,
    objective: str = "cost_per_outcome",
    question: str = "Allocate budget.",
    as_of: str = "2026-06-10",
    outcome_value_cents: int | None = None,
    incentive_cost_cents: int = 0,
    secondary_operator: str = "<=",
    secondary_limit_pct: str = "10",
    candidates: list[dict],
) -> CaseEvidenceBundle:
    """Build an isolated synthetic CaseEvidenceBundle for deterministic Phase 2 tests."""
    req = RequestRecord(
        case_id="case_syn",
        campaign_id="campaign_syn",
        question=question,
        as_of=as_of,
        decision_deadline="2026-06-15",
        budget_cents=budget_cents,
        budget_usd=cents_to_decimal(budget_cents),
        objective=objective,  # type: ignore[arg-type]
        success_event="qualifying_event",
        outcome_value_cents=outcome_value_cents,
        incentive_cost_cents=incentive_cost_cents,
        secondary_metric="sec_rate",
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=Decimal(secondary_limit_pct),
    )
    brief = CampaignBrief(
        campaign_id="campaign_syn",
        brand="TestBrand",
        title="Test Campaign",
        about="Synthetic test.",
        primary_metric_desc="CPA",
        qualifying_outcome_desc="One event",
        raw_markdown="# TestBrand · Test Campaign\n- **Campaign ID** `campaign_syn`",
    )
    scopes: list[ScopeRecord] = []
    seen_scopes: set[str] = set()
    evals = []
    ads: list[AdRecord] = []

    for idx, c in enumerate(candidates):
        sid = c["scope_id"]
        aid = c["ad_id"]
        did = c.get("delivery_id", f"delivery_syn_{idx}")
        if sid not in seen_scopes:
            seen_scopes.add(sid)
            scopes.append(
                ScopeRecord(
                    scope_id=sid,
                    case_id="case_syn",
                    country="US",
                    region=c.get("region", f"Region_{sid}"),
                    audience="test_audience",
                    platform="Facebook",
                    channel="facebook_feed",
                    eligible=c.get("eligible", 1),
                    max_spend_cents=c.get("scope_cap_cents"),
                    is_peer_scope=c.get("is_peer", False),
                )
            )
        sc = next(s for s in scopes if s.scope_id == sid)
        ad = AdRecord(
            ad_id=aid,
            campaign_id="campaign_syn",
            ad_copy=c.get("ad_copy", "Copy"),
            cta="Learn More",
            media_paths=[],
            ad_source=c.get("ad_source", "campaign"),
            brand="TestBrand",
        )
        ads.append(ad)
        d = DeliveryRecord(
            delivery_id=did,
            scope_id=sid,
            delivery_date="2026-06-01",
            impressions=1000,
            clicks=100,
            spend_cents=c["spend_cents"],
            ad_id=aid,
        )
        out_rows = [
            OutcomeReportRow(
                report_id=f"or_{idx}",
                delivery_id=did,
                event="qualifying_event",
                stage="outcome",
                count=c["outcomes"],
                reported_on="2026-06-05",
            )
        ]
        sec_rows = [
            SecondaryReportRow(
                report_id=f"sr_{idx}",
                delivery_id=did,
                metric="sec_rate",
                numerator=c["sec_num"],
                denominator=c["sec_den"],
                window_days=3,
                reported_on="2026-06-05",
            )
        ]
        lims: list[AdLimitRow] = []
        if "ad_cap_cents" in c:
            lims.append(
                AdLimitRow(
                    limit_id=f"lim_{idx}",
                    scope_id=sid,
                    ad_id=aid,
                    max_spend_cents=c["ad_cap_cents"],
                    remaining_capacity=c.get("remaining_capacity"),
                    effective_on=c.get("effective_on", "2026-06-05"),
                    reported_on=c.get("reported_on", "2026-06-05"),
                    reason=c.get("limit_reason", "Cleared limit."),
                )
            )
        evals.append(evaluate_delivery(d, sc, ad, out_rows, sec_rows, lims, [], req))

    return CaseEvidenceBundle(
        request=req,
        brief=brief,
        scopes=scopes,
        deliveries=evals,
        campaign_ads=ads,
    )


def _prov(source_id: str, text: str, val: str, unit: str, scope: str, eff: str = "2026-06-05") -> ExtendedProvenance:
    return ExtendedProvenance(
        source_id=source_id,
        original_text=text,
        normalized_value=val,
        unit=unit,
        applicable_scope=scope,
        effective_on=eff,
        reported_on=eff,
    )


def test_cheapest_first_allocation_and_efficiency_vs_volume() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=10000,
        objective="cost_per_outcome",
        candidates=[
            # ad_1: CPA = $2.50 (20 outcomes / $50)
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
            # ad_2: CPA = $5.00 (10 outcomes / $50)
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
        ],
    )
    # Default policy: maximize projected outcomes under budget -> $60 on ad_1 + $40 on ad_2
    c_vol = build_tabular_baseline_constraints(bundle)
    res_vol = optimize_plan(bundle, c_vol)
    assert res_vol.solver_status == "optimal"
    assert res_vol.proven_optimal is True
    assert res_vol.verification and res_vol.verification.passed
    alloc_map = {a.ad_variant_id: a.allocation_cents for a in res_vol.allocations}
    assert alloc_map == {"ad_1": 6000, "ad_2": 4000}

    # Efficiency-first threshold policy (max CPA <= $3.00) -> excludes ad_2, leaves $40 unallocated
    c_eff = build_tabular_baseline_constraints(bundle)
    c_eff.efficiency_policy = "efficiency_first_threshold"
    c_eff.max_cpa_cents = 300
    res_eff = optimize_plan(bundle, c_eff)
    assert res_eff.verification and res_eff.verification.passed
    assert {a.ad_variant_id: a.allocation_cents for a in res_eff.allocations} == {"ad_1": 6000}
    assert res_eff.unallocated_budget_cents == 4000


def test_multiple_ads_sharing_scope_cap_and_cross_scope_shared_cap() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=15000,
        question="Shared cap across ad_1 and ad_2 is $110.",
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 8000},
            {"ad_id": "ad_3", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 8000},
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 15, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 7000},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    # Cross-scope shared cap of $110 across ad_1 (s1) and ad_2 (s2)
    c.shared_caps.append(
        SpendCapConstraint(
            cap_kind="shared",
            cap_cents=11000,
            ad_ids=["ad_1", "ad_2"],
            scope_ids=["s1", "s2"],
            provenance=_prov("case_syn", "Shared cap across ad_1 and ad_2 is $110.", "110.00", "USD", "shared_group"),
        )
    )
    res = optimize_plan(bundle, c)
    assert res.verification and res.verification.passed
    amap = {(a.ad_variant_id, a.scope_id): a.allocation_cents for a in res.allocations}
    # Greedy would put $80 on ad_1 and $30 on ad_2 (41 outcomes).
    # Global MILP optimum shifts $40 from ad_1 to ad_3 within s1 so ad_2 can reach $70 (45 outcomes)!
    assert amap == {("ad_1", "s1"): 4000, ("ad_3", "s1"): 4000, ("ad_2", "s2"): 7000}
    assert res.objective_value == Decimal("45")
    assert res.unallocated_budget_cents == 0


def test_indivisible_blocks_insufficient_budget_and_discrete_enumeration() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=15000,
        objective="max_confirmed_outcomes",
        question="Book at most one $125 or $100 block; floor projected outcomes.",
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 15000},
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 11, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 15000},
            {"ad_id": "ad_3", "scope_id": "s3", "spend_cents": 5000, "outcomes": 25, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 16000},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    c.whole_outcome_floor = True
    c.block_offers = [
        BlockOfferConstraint(
            block_id="blk_1", ad_id="ad_1", scope_id="s1", block_spend_cents=10000, mutually_exclusive_group="g1",
            provenance=_prov("case_syn", "$100", "100", "USD", "ad_1@s1"),
        ),
        BlockOfferConstraint(
            block_id="blk_2", ad_id="ad_2", scope_id="s2", block_spend_cents=12500, mutually_exclusive_group="g1",
            provenance=_prov("case_syn", "$125", "125", "USD", "ad_2@s2"),
        ),
        BlockOfferConstraint(
            block_id="blk_3", ad_id="ad_3", scope_id="s3", block_spend_cents=16000, mutually_exclusive_group=None,
            provenance=_prov("case_syn", "$160", "160", "USD", "ad_3@s3"),
        ),
    ]
    c.mutual_exclusions = [
        MutualExclusionConstraint(
            group_id="g1",
            member_block_ids=["blk_1", "blk_2"],
            max_selected=1,
            provenance=_prov("case_syn", "at most one", "1", "count", "case"),
        )
    ]

    res = optimize_plan(bundle, c)
    assert res.verification and res.verification.passed
    # blk_3 ($160) exceeds $150 budget -> excluded; between blk_1 (20 outcomes) and blk_2 (27 outcomes), pick blk_2!
    assert len(res.allocations) == 1
    assert res.allocations[0].block_id == "blk_2"
    assert res.allocations[0].allocation_cents == 12500

    enum_obj, enum_allocs = enumerate_discrete_optimum(bundle, c)
    assert float(enum_obj) == float(res.objective_value)
    assert [a.block_id for a in enum_allocs] == ["blk_2"]

    # Insufficient budget ($90) for ALL blocks -> 0 allocated
    b_low = bundle.model_copy(update={"request": bundle.request.model_copy(update={"budget_cents": 9000, "budget_usd": Decimal("90")})})
    res_low = optimize_plan(b_low, c)
    assert res_low.allocations == []
    assert res_low.unallocated_budget_cents == 9000


def test_mixed_continuous_and_discrete_allocations() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=15000,
        objective="max_confirmed_outcomes",
        candidates=[
            {"ad_id": "ad_blk", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 10000},
            {"ad_id": "ad_cont", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 10000},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    c.block_offers = [
        BlockOfferConstraint(
            block_id="blk_a", ad_id="ad_blk", scope_id="s1", block_spend_cents=10000,
            provenance=_prov("case_syn", "$100", "100", "USD", "ad_blk@s1"),
        )
    ]
    res = optimize_plan(bundle, c)
    assert res.verification and res.verification.passed
    amap = {a.ad_variant_id: a.allocation_cents for a in res.allocations}
    assert amap == {"ad_blk": 10000, "ad_cont": 5000}
    assert res.unallocated_budget_cents == 0


def test_variant_contributions_incentive_double_count_prevention_and_future_terms() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=12500,
        objective="net_value",
        incentive_cost_cents=200,  # $2.00 in CSV
        question="Signed contribution $22 for ad_1 (effective 2026-06-08), $30 for ad_1 (effective 2026-06-20), $10 for ad_2 (already includes incentives).",
        as_of="2026-06-10",
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 12500},
            # ad_2: 5 outcomes/$50 = 0.1/dollar; at $10 contribution -> $10*5 - $50 = $0 (nonpositive -> excluded!)
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 5, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 12500},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    # Signed contribution terms: ad_1 = $22 already includes incentives (effective <= as_of), plus future $30 term > as_of
    from code.constraints import ExtractedConstraintsPayload, validate_and_ground_constraints
    payload = ExtractedConstraintsPayload(
        outcome_value_terms=[
            OutcomeValueTerm(
                ad_id="ad_1", value_cents=2200, already_includes_returns_and_credits=True, already_includes_incentives=True,
                provenance=_prov("case_syn", "$22 for ad_1", "22", "USD", "ad_1", eff="2026-06-08"),
            ),
            OutcomeValueTerm(
                ad_id="ad_1", value_cents=3000, already_includes_returns_and_credits=True, already_includes_incentives=True,
                provenance=_prov("case_syn", "$30 for ad_1", "30", "USD", "ad_1", eff="2026-06-20"),
            ),
            OutcomeValueTerm(
                ad_id="ad_2", value_cents=1000, already_includes_returns_and_credits=True, already_includes_incentives=True,
                provenance=_prov("case_syn", "$10 for ad_2", "10", "USD", "ad_2", eff="2026-06-08"),
            ),
        ]
    )
    norm = validate_and_ground_constraints(payload, bundle)
    assert len(norm.future_terms) == 1
    assert norm.future_terms[0].effective_on == "2026-06-20"

    res = optimize_plan(bundle, norm)
    assert res.verification and res.verification.passed
    # Only ad_1 funded; net value = ($22 * (10/50 * 125)) - $125 = $22 * 25 - $125 = $425 (NOT $20 * 25 - $125 = $375!)
    assert len(res.allocations) == 1
    assert res.allocations[0].ad_variant_id == "ad_1"
    assert res.objective_value == Decimal("425")
    assert any(ex.ad_id == "ad_2" and "nonpositive_net_value_yield" in ex.reasons for ex in res.excluded_candidates)


def test_secondary_operators_margin_tie_break_and_deterministic_pass3() -> None:
    # Two candidates with IDENTICAL CPA ($5.00), operator ">=" limit 90%.
    # ad_hi has 96% (margin +6%), ad_lo has 92% (margin +2%). Pass 2 must pick ad_hi!
    b_ge = _make_synthetic_bundle(
        budget_cents=5000,
        objective="cost_per_outcome",
        secondary_operator=">=",
        secondary_limit_pct="90",
        candidates=[
            {"ad_id": "ad_lo", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 92, "sec_den": 100, "scope_cap_cents": 5000},
            {"ad_id": "ad_hi", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 96, "sec_den": 100, "scope_cap_cents": 5000},
        ],
    )
    res_ge = optimize_plan(b_ge, build_tabular_baseline_constraints(b_ge))
    assert res_ge.verification and res_ge.verification.passed
    assert [a.ad_variant_id for a in res_ge.allocations] == ["ad_hi"]

    # Operator "<=" limit 10%: ad_safe has 2% (margin +8%), ad_risky has 8% (margin +2%). Pass 2 must pick ad_safe!
    b_le = _make_synthetic_bundle(
        budget_cents=5000,
        objective="cost_per_outcome",
        secondary_operator="<=",
        secondary_limit_pct="10",
        candidates=[
            {"ad_id": "ad_risky", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 8, "sec_den": 100, "scope_cap_cents": 5000},
            {"ad_id": "ad_safe", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 2, "sec_den": 100, "scope_cap_cents": 5000},
        ],
    )
    res_le = optimize_plan(b_le, build_tabular_baseline_constraints(b_le))
    assert res_le.verification and res_le.verification.passed
    assert [a.ad_variant_id for a in res_le.allocations] == ["ad_safe"]


def test_unknown_visual_approval_blocks_rollout() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=10000,
        candidates=[
            {
                "ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10,
                "sec_num": 1, "sec_den": 20, "scope_cap_cents": 10000, "ad_cap_cents": 10000,
                "limit_reason": "Cleared only if viewers can see a Fold8 screen explicitly labeled Quick Share.",
            }
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    c.visual_prerequisites.append(
        VisualApprovalPrerequisite(
            ad_id="ad_1", scope_id="s1", required_detail="Quick Share screen", approval_status="unknown",
            provenance=_prov("lim_0", "Cleared only if viewers can see a Fold8 screen explicitly labeled Quick Share.", "unknown", "boolean", "ad_1@s1"),
        )
    )
    res = optimize_plan(bundle, c)
    assert res.allocations == []
    assert res.unallocated_budget_cents == 10000
    assert any("visual_approval_unknown" in r for ex in res.excluded_candidates for r in ex.reasons)


def test_mock_llm_constraint_extraction_and_ambiguity_rejection() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=12500,
        question="The shared cap covers ad_1 and ad_2 together and is $110.",
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 8000},
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 8000},
        ],
    )

    class MockClient:
        def __init__(self, response: str) -> None:
            self.response = response

        def complete_json(self, system_prompt: str, user_prompt: str, schema_name: str) -> str:
            return self.response

    # 1. Valid grounded response
    valid_json = json.dumps({
        "shared_caps": [{
            "cap_kind": "shared",
            "cap_cents": 11000,
            "ad_ids": ["ad_1", "ad_2"],
            "scope_ids": ["s1", "s2"],
            "provenance": {
                "source_id": "case_syn",
                "original_text": "The shared cap covers ad_1 and ad_2 together and is $110.",
                "normalized_value": "110.00",
                "unit": "USD",
                "applicable_scope": "shared_group",
                "effective_on": "2026-06-05",
                "reported_on": "2026-06-05",
            },
        }]
    })
    norm_ok = LLMConstraintExtractor(MockClient(valid_json)).extract(bundle)
    assert len(norm_ok.shared_caps) == 1
    assert norm_ok.unresolved == []

    # 2. Hallucinated quote / mismatched amount rejected into unresolved (blocks rollout)
    bad_quote_json = json.dumps({
        "shared_caps": [{
            "cap_kind": "shared",
            "cap_cents": 99900,
            "ad_ids": ["ad_1", "ad_2"],
            "scope_ids": ["s1", "s2"],
            "provenance": {
                "source_id": "case_syn",
                "original_text": "The shared cap covers ad_1 and ad_2 together and is $110.",
                "normalized_value": "999.00",
                "unit": "USD",
                "applicable_scope": "shared_group",
                "effective_on": "2026-06-05",
                "reported_on": "2026-06-05",
            },
        }]
    })
    norm_bad = LLMConstraintExtractor(MockClient(bad_quote_json)).extract(bundle)
    assert norm_bad.shared_caps == []
    assert any(u.reason == "amount_mismatch_with_quote" and u.blocks_rollout for u in norm_bad.unresolved)

    # 3. Malformed JSON fails strict Pydantic validation cleanly
    norm_malformed = LLMConstraintExtractor(MockClient("{not valid json")).extract(bundle)
    assert any(u.constraint_type == "SchemaValidationError" and u.blocks_rollout for u in norm_malformed.unresolved)


def test_test_feasibility_fees_capacity_and_deadlines() -> None:
    spec = TestSpecConstraint(
        target_scope_id="scope_289",
        target_region="New York City",
        slot_date="2026-01-28",
        media_floor_per_arm_cents=2200,
        setup_fee_cents=600,
        num_arms=2,
        min_recipients_per_arm=15,
        total_available_per_arm=34,
        daily_capacity_per_arm=18,
        review_lag_days=2,
        start_date_is_day_zero=True,
        result_deadline="2026-01-31",
        provenance=_prov("ad-limit_13", "The agreed media floor is $22 for each arm and the experiment readout setup is $6 once.", "50.00", "USD", "scope_289", eff="2026-01-26"),
    )
    # Remaining budget after rollout = $56 (5600 cents) -> fits $50 cost ($22*2 + $6), delivery=ceil(15/18)=1d, +2d lag = 2026-01-31 <= 2026-01-31
    feas_ok = compute_test_feasibility(spec, available_for_test_cents=5600, as_of="2026-01-27")
    assert feas_ok.estimated_cost_cents == 5000
    assert feas_ok.fits_budget is True
    assert feas_ok.surplus_or_shortfall_cents == 600
    assert feas_ok.delivery_days == 1
    assert feas_ok.projected_result_date == "2026-01-31"
    assert feas_ok.fits_deadline is True
    assert feas_ok.meets_recipient_requirement is True

    # If 20 recipients/arm at 18/day -> ceil(20/18)=2 delivery days + 2 lag = 2026-02-01 > 2026-01-31 -> misses deadline!
    spec_late = spec.model_copy(update={"min_recipients_per_arm": 20})
    feas_late = compute_test_feasibility(spec_late, available_for_test_cents=4000, as_of="2026-01-27")
    assert feas_late.fits_budget is False
    assert feas_late.surplus_or_shortfall_cents == -1000
    assert feas_late.projected_result_date == "2026-02-01"
    assert feas_late.fits_deadline is False


def test_infeasible_and_timed_out_solver_status_never_claims_optimal() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=10000,
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 10000},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)

    res_infeas = optimize_plan(bundle, c, milp_runner=lambda **kw: SimpleNamespace(status=2, x=None, message="infeasible"))
    assert res_infeas.solver_status == "infeasible"
    assert res_infeas.proven_optimal is False
    assert res_infeas.allocations == []

    res_timeout = optimize_plan(bundle, c, milp_runner=lambda **kw: SimpleNamespace(status=1, x=[5000.0], message="time limit"))
    assert res_timeout.solver_status == "timed_out"
    assert res_timeout.proven_optimal is False
    assert res_timeout.allocations[0].allocation_cents == 5000


def test_independent_verifier_catches_tampered_allocations() -> None:
    bundle = _make_synthetic_bundle(
        budget_cents=10000,
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
        ],
    )
    c = build_tabular_baseline_constraints(bundle)
    bad_res = OptimizationResult(
        case_id="case_syn",
        objective="cost_per_outcome",
        objective_note="tampered",
        solver_status="optimal",
        proven_optimal=True,
        budget_cents=10000,
        total_allocated_cents=8000,
        unallocated_budget_cents=2000,
        unallocated_budget_usd=Decimal("20.00"),
        allocations=[
            AllocationItem(
                ad_variant_id="ad_1",
                scope_id="s1",
                allocation_cents=8000,
                allocation_usd=Decimal("80.00"),
                option_id="ad_1@s1",
            )
        ],
    )
    ver = verify_allocation_plan(bundle, c, bad_res)
    assert ver.passed is False
    assert any("scope_cap_exceeded" in v for v in ver.violations)


def test_metamorphic_invariants() -> None:
    base = _make_synthetic_bundle(
        budget_cents=8000,
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
        ],
    )
    res_base = optimize_plan(base, build_tabular_baseline_constraints(base))

    # 1. Increased budget -> non-decreasing allocation & objective
    more_bud = base.model_copy(update={"request": base.request.model_copy(update={"budget_cents": 12000, "budget_usd": Decimal("120")})})
    res_more = optimize_plan(more_bud, build_tabular_baseline_constraints(more_bud))
    assert res_more.total_allocated_cents >= res_base.total_allocated_cents
    assert res_more.objective_value >= res_base.objective_value

    # 2. Tightened cap -> non-increasing allocation & objective
    c_tight = build_tabular_baseline_constraints(base)
    c_tight.scope_caps[0].cap_cents = 3000
    res_tight = optimize_plan(base, c_tight)
    assert res_tight.total_allocated_cents <= res_base.total_allocated_cents
    assert res_tight.objective_value <= res_base.objective_value

    # 3. Reordered candidates -> invariant objective
    reordered = _make_synthetic_bundle(
        budget_cents=8000,
        candidates=[
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
        ],
    )
    res_reord = optimize_plan(reordered, build_tabular_baseline_constraints(reordered))
    assert res_reord.objective_value == res_base.objective_value

    # 4. Added ineligible (peer & failing secondary) candidates -> invariant allocation
    with_inelig = _make_synthetic_bundle(
        budget_cents=8000,
        candidates=[
            {"ad_id": "ad_1", "scope_id": "s1", "spend_cents": 5000, "outcomes": 20, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
            {"ad_id": "ad_2", "scope_id": "s2", "spend_cents": 5000, "outcomes": 10, "sec_num": 1, "sec_den": 20, "scope_cap_cents": 6000},
            {"ad_id": "ad_peer", "scope_id": "s_peer", "spend_cents": 1000, "outcomes": 50, "sec_num": 0, "sec_den": 50, "ad_source": "peer", "is_peer": True, "eligible": None},
            {"ad_id": "ad_fail", "scope_id": "s3", "spend_cents": 1000, "outcomes": 50, "sec_num": 10, "sec_den": 20, "scope_cap_cents": 8000},
        ],
    )
    res_inel = optimize_plan(with_inelig, build_tabular_baseline_constraints(with_inelig))
    assert {(a.ad_variant_id, a.scope_id): a.allocation_cents for a in res_inel.allocations} == {
        (a.ad_variant_id, a.scope_id): a.allocation_cents for a in res_base.allocations
    }

    # 5. Reduced permitted capacity -> cap tightened
    c_cap = build_tabular_baseline_constraints(base)
    c_cap.capacity_constraints.append(
        CapacityConstraint(
            ad_id="ad_1", scope_id="s1", remaining_capacity=4, unit_cost_cents=500,
            provenance=_prov("lim", "4 remaining at $5", "4", "units", "ad_1@s1"),
        )
    )
    res_cap = optimize_plan(base, c_cap)
    amap_cap = {a.ad_variant_id: a.allocation_cents for a in res_cap.allocations}
    assert amap_cap["ad_1"] == 2000


@skip_without_hackathon_dataset
def test_sample_allocation_parity_baseline() -> None:
    report = verify_sample_allocations(DATASET_DIR)
    assert report["total_samples"] == 37
    assert report["verifier_failures"] == []
    assert report["exact_matches_count"] == 37
    assert report["discrepancies_count"] == 0
