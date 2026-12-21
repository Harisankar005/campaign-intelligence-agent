"""Phase 1 unit, dataset-invariant, and metamorphic regression tests."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from code.evaluation.sample_verifier import verify_samples
from code.evidence import build_case_evidence
from code.metrics import (
    compute_primary_value,
    evaluate_secondary_limit,
    reconstruct_primary_metric,
    reconstruct_secondary_metric,
    resolve_ad_limits,
)
from code.repository import DatasetRepository
from code.schemas import (
    AdLimitRow,
    DeliveryRecord,
    OutcomeReportRow,
    RequestRecord,
    SecondaryReportRow,
)

from .conftest import get_available_dataset_dir, skip_without_hackathon_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


@pytest.fixture(scope="module")
def repo() -> DatasetRepository:
    return DatasetRepository(DATASET_DIR)


@pytest.fixture(scope="module")
def available_repo() -> DatasetRepository:
    return DatasetRepository(get_available_dataset_dir())


def _dummy_request(**overrides) -> RequestRecord:
    base = {
        "case_id": "case_test",
        "campaign_id": "campaign_01",
        "question": "Test request",
        "as_of": "2026-06-05",
        "decision_deadline": "2026-06-07",
        "budget_cents": 10000,
        "budget_usd": Decimal("100"),
        "objective": "cost_per_outcome",
        "success_event": "qualifying_order",
        "outcome_value_cents": None,
        "incentive_cost_cents": 0,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": Decimal("10"),
    }
    base.update(overrides)
    return RequestRecord(**base)


def _dummy_delivery(**overrides) -> DeliveryRecord:
    base = {
        "delivery_id": "delivery_test",
        "scope_id": "scope_test",
        "delivery_date": "2026-06-01",
        "impressions": 1000,
        "clicks": 50,
        "interactions": 60,
        "video_starts": None,
        "spend_cents": 5000,
        "ad_id": "ad_test",
    }
    base.update(overrides)
    return DeliveryRecord(**base)


def test_sqlite_read_only_enforced(available_repo: DatasetRepository) -> None:
    with available_repo._connect("ads.sqlite") as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM ads WHERE ad_id = 'nonexistent'")


@skip_without_hackathon_dataset
def test_all_briefs_and_requests_load(repo: DatasetRepository) -> None:
    briefs = repo.load_all_briefs()
    assert len(briefs) == 30
    scored = repo.load_requests(DATASET_DIR / "marketing_requests.csv")
    samples = repo.load_requests(DATASET_DIR / "sample_marketing_requests.csv")
    assert len(scored) == 500
    assert len(samples) == 37
    assert {r.campaign_id for r in scored} <= set(briefs.keys())


@skip_without_hackathon_dataset
def test_carousel_media_paths_exist(repo: DatasetRepository) -> None:
    ads = repo._connect("ads.sqlite").execute("SELECT ad_id FROM ads").fetchall()
    ad_map = repo.get_ads_by_ids([r["ad_id"] for r in ads])
    multi = [ad for ad in ad_map.values() if len(ad.media_paths) > 1]
    assert len(multi) == 6
    for ad in ad_map.values():
        for rel in ad.media_paths:
            assert (DATASET_DIR / rel).exists(), f"Missing media for {ad.ad_id}: {rel}"


@skip_without_hackathon_dataset
def test_non_unique_regions_preserve_full_dimensions(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_04", DATASET_DIR / "sample_marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    boston_scopes = [s for s in bundle.scopes if s.region == "Boston"]
    assert len(boston_scopes) == 2
    assert boston_scopes[0].full_dimension_key != boston_scopes[1].full_dimension_key
    assert {s.eligible for s in boston_scopes} == {0, 1}


@skip_without_hackathon_dataset
def test_peer_deliveries_never_rollout_eligible(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_68", DATASET_DIR / "marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    peer_ids = {ev.delivery.delivery_id for ev in bundle.peer_deliveries}
    assert "delivery_1977" in peer_ids
    for ev in bundle.peer_deliveries:
        assert ev.is_rollout_eligible_candidate is False
        assert "peer_delivery_not_rollout_eligible" in ev.ineligibility_reasons


@skip_without_hackathon_dataset
def test_signed_reconciliation_vs_operational_dashboard_export(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_323", DATASET_DIR / "marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    d1061 = next(ev for ev in bundle.deliveries if ev.delivery.delivery_id == "delivery_1061")
    # 2026-01-28 signed review (13) must beat 2026-01-29 operational dashboard export (27)
    assert d1061.primary.qualifying_outcomes == 13
    assert d1061.primary.source_id == "outcome-report_2200"
    assert any(r.source_id == "outcome-report_5211" and "provisional" in r.reason for r in d1061.rejected_records)


def test_non_blanket_signed_rule_allows_later_mature_replacement() -> None:
    req = _dummy_request(as_of="2026-02-10")
    d = _dummy_delivery()
    snaps = [
        OutcomeReportRow(
            report_id="r1",
            delivery_id=d.delivery_id,
            event=req.success_event,
            stage="outcome",
            count=25,
            reported_on="2026-02-01",
            measurement_definition="Signed seven-day reconciliation.",
        ),
        OutcomeReportRow(
            report_id="r2",
            delivery_id=d.delivery_id,
            event=req.success_event,
            stage="outcome",
            count=21,
            reported_on="2026-02-05",
            measurement_definition="Final cohort adjustment after courier returns.",
        ),
    ]
    res, _ = reconstruct_primary_metric(d, snaps, req)
    assert res.source_id == "r2"
    assert res.qualifying_outcomes == 21


@skip_without_hackathon_dataset
def test_no_double_counting_and_post_cutoff_excluded(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_161", DATASET_DIR / "marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    d649 = next(ev for ev in bundle.deliveries if ev.delivery.delivery_id == "delivery_649")
    # 90 -> 83 after signed return reconciliation (never 90+83=173)
    assert d649.primary.qualifying_outcomes == 83
    assert d649.primary.source_id == "outcome-report_5217"

    # Post-cutoff report (reported_on=2026-09-01 > as_of=2026-08-28) excluded in case_58
    req58 = repo.load_request_by_id("case_58", DATASET_DIR / "marketing_requests.csv")
    b58 = build_case_evidence(repo, req58)
    d698 = next(ev for ev in b58.deliveries if ev.delivery.delivery_id == "delivery_698")
    assert d698.primary.status == "pending"
    assert any(r.source_id == "outcome-report_5214" and "post_cutoff" in r.reason for r in d698.rejected_records)


def test_pending_never_inferred_from_passed_settles_on_and_confirmed_zero() -> None:
    req = _dummy_request(as_of="2026-06-10")
    d = _dummy_delivery()
    # settles_on (2026-06-08) <= as_of (2026-06-10), but latest report is still count=None!
    pending_out = [
        OutcomeReportRow(
            report_id="r_pend",
            delivery_id=d.delivery_id,
            event=req.success_event,
            stage="outcome",
            count=None,
            reported_on="2026-06-05",
            settles_on="2026-06-08",
            measurement_definition="Qualification review still open for this cohort.",
        )
    ]
    p_res, _ = reconstruct_primary_metric(d, pending_out, req)
    assert p_res.status == "pending"
    assert p_res.qualifying_outcomes is None
    assert p_res.value is None

    # Confirmed zero primary outcome -> CPA unavailable (not 0), qualifying_outcomes == 0
    zero_out = [
        OutcomeReportRow(
            report_id="r_zero",
            delivery_id=d.delivery_id,
            event=req.success_event,
            stage="outcome",
            count=0,
            reported_on="2026-06-09",
        )
    ]
    z_res, _ = reconstruct_primary_metric(d, zero_out, req)
    assert z_res.status == "unavailable"
    assert z_res.qualifying_outcomes == 0
    assert z_res.value is None

    # Confirmed zero secondary vs zero denominator vs pending past settles_on
    sec_zero = reconstruct_secondary_metric(
        [
            SecondaryReportRow(
                report_id="s_zero",
                delivery_id=d.delivery_id,
                metric=req.secondary_metric,
                numerator=0,
                denominator=20,
                window_days=7,
                reported_on="2026-06-09",
            )
        ],
        req,
    )
    assert sec_zero.status == "confirmed"
    assert sec_zero.value == Decimal("0")
    assert sec_zero.meets_limit is True

    sec_zero_den = reconstruct_secondary_metric(
        [
            SecondaryReportRow(
                report_id="s_zden",
                delivery_id=d.delivery_id,
                metric=req.secondary_metric,
                numerator=0,
                denominator=0,
                window_days=7,
                reported_on="2026-06-09",
            )
        ],
        req,
    )
    assert sec_zero_den.status == "unavailable"
    assert sec_zero_den.value is None
    assert sec_zero_den.meets_limit is None


@skip_without_hackathon_dataset
def test_repending_secondary_metric_case_189(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_189", DATASET_DIR / "marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    d947 = next(ev for ev in bundle.deliveries if ev.delivery.delivery_id == "delivery_947")
    assert d947.secondary.status == "pending"
    assert d947.secondary.value is None
    assert d947.secondary.meets_limit is None
    assert d947.is_rollout_eligible_candidate is False


@skip_without_hackathon_dataset
def test_active_vs_future_limits_and_metamorphic_cutoff(repo: DatasetRepository) -> None:
    req = repo.load_request_by_id("case_82", DATASET_DIR / "marketing_requests.csv")
    bundle = build_case_evidence(repo, req)
    d2376 = next(ev for ev in bundle.deliveries if ev.delivery.delivery_id == "delivery_2376")
    assert d2376.active_limit is not None
    assert d2376.active_limit.limit_id == "ad-limit_490"
    assert d2376.active_limit.max_spend_cents == 7200
    assert [fl.limit_id for fl in d2376.future_limits] == ["ad-limit_492"]

    # Metamorphic: advancing as_of to effective_on=2026-10-10 activates ad-limit_492
    later_req = req.model_copy(update={"as_of": "2026-10-10"})
    later_bundle = build_case_evidence(repo, later_req)
    d2376_later = next(ev for ev in later_bundle.deliveries if ev.delivery.delivery_id == "delivery_2376")
    assert d2376_later.active_limit is not None
    assert d2376_later.active_limit.limit_id == "ad-limit_492"
    assert d2376_later.active_limit.max_spend_cents == 12500
    assert d2376_later.future_limits == []


def test_exact_inclusive_boundary_and_incentive_metamorphic() -> None:
    rate, ok_le = evaluate_secondary_limit(6, 100, "<=", Decimal("6"))
    assert rate == Decimal("6")
    assert ok_le is True

    _, fail_le = evaluate_secondary_limit(601, 10000, "<=", Decimal("6"))
    assert fail_le is False

    _, ok_ge = evaluate_secondary_limit(89, 100, ">=", Decimal("89"))
    assert ok_ge is True

    _, fail_ge = evaluate_secondary_limit(8899, 10000, ">=", Decimal("89"))
    assert fail_ge is False

    # Metamorphic: increasing incentive_cost_cents by 100c decreases net_value by $1 * outcomes
    v0, _, _ = compute_primary_value("net_value", spend_cents=5000, outcomes=10, outcome_value_cents=2500, incentive_cost_cents=0)
    v1, _, _ = compute_primary_value("net_value", spend_cents=5000, outcomes=10, outcome_value_cents=2500, incentive_cost_cents=100)
    assert v0 - v1 == Decimal("10.00")


@skip_without_hackathon_dataset
def test_ab_pooling_and_confound_detection(repo: DatasetRepository) -> None:
    # Disjoint reconciled multi-delivery arm -> poolable
    req412 = repo.load_request_by_id("case_412", DATASET_DIR / "marketing_requests.csv")
    b412 = build_case_evidence(repo, req412)
    c412 = b412.comparisons[0]
    assert c412.is_clean_single_element_test is True
    assert all(a.poolable for a in c412.arms)
    arm2 = next(a for a in c412.arms if a.arm_id == "arm_02")
    assert arm2.pooled_spend_cents == 88016
    assert arm2.pooled_outcomes == 192

    # Compromised overlap multi-delivery arm -> NOT poolable
    req596 = repo.load_request_by_id("case_596", DATASET_DIR / "marketing_requests.csv")
    b596 = build_case_evidence(repo, req596)
    c596 = b596.comparisons[0]
    assert c596.is_confounded is True
    arm2_596 = next(a for a in c596.arms if a.arm_id == "arm_02")
    assert arm2_596.poolable is False
    assert arm2_596.pooled_outcomes is None

    # Multi-change confound (flavor + cup count) in ab-test_32
    req32 = repo.load_request_by_id("case_32", DATASET_DIR / "sample_marketing_requests.csv")
    b32 = build_case_evidence(repo, req32)
    assert b32.comparisons[0].is_confounded is True

    # Open reconciliation in ab-test_58 -> not settled, not pooled
    req58 = repo.load_request_by_id("case_58", DATASET_DIR / "marketing_requests.csv")
    b58 = build_case_evidence(repo, req58)
    assert b58.comparisons[0].is_fully_settled is False


@skip_without_hackathon_dataset
def test_sample_verifier_parity() -> None:
    report = verify_samples(DATASET_DIR)
    assert report["sample_cases"] == 37
    assert report["sample_metric_items"] == 270
    assert report["exact_even_matches"] == 270
    assert report["discrepancies"] == []
    assert report["alloc_eligibility_mismatches"] == []
    assert report["scored_stats"]["total_cases"] == 500
    assert report["scored_errors"] == []
