"""A/B comparison audit, arm pooling eligibility, and confound detection."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from .metrics import compute_primary_value, evaluate_secondary_limit
from .schemas import (
    AbTestRow,
    ComparisonArmSummary,
    ComparisonAudit,
    DeliveryEvaluation,
    PrimaryMetricResult,
    RejectedRecord,
    RequestRecord,
    SecondaryMetricResult,
)

_POOL_DISQUALIFIERS = (
    "overlap",
    "cannot clear",
    "repeat shoppers",
    "unlinked roster",
    "cannot be joined",
    "automatic audience expansion",
    "never used the",
    "opt-in reminder",
    "no cross-list",
    "still open at the booking cutoff",
    "scope recorded separately",
)

_POOL_QUALIFIERS = (
    "disjoint subjects",
    "distinct eligible keys",
    "passed deduplication",
    "mutually exclusive assignment roster",
    "randomized share",
)

_CONFOUND_TEXT_MARKERS = (
    "different advertised pdf edition",
    "different destination",
    "written in different languages",
    "changed in both",
    "also changed",
    "confound",
)


def _check_arm_pooling(
    arm_rows: list[AbTestRow],
    arm_evals: list[DeliveryEvaluation],
) -> tuple[bool, list[str]]:
    """Determine whether deliveries within an arm may be pooled by counts."""
    if len(arm_evals) <= 1:
        return True, []

    blockers: list[str] = []
    ad_ids = {ev.ad.ad_id for ev in arm_evals}
    scope_ids = {ev.scope.scope_id for ev in arm_evals}

    if len(ad_ids) > 1:
        blockers.append(f"multiple_ads_in_arm ({sorted(ad_ids)})")
    if len(scope_ids) > 1:
        blockers.append(f"multiple_scopes_in_arm ({sorted(scope_ids)})")

    combined_text = " ".join(
        f"{r.assignment_method} {r.held_fixed}" for r in arm_rows
    ).lower()

    for marker in _POOL_DISQUALIFIERS:
        if marker in combined_text:
            blockers.append(f"roster_integrity_issue ({marker})")

    has_qualifier = any(q in combined_text for q in _POOL_QUALIFIERS)
    if not has_qualifier:
        blockers.append("missing_explicit_disjoint_or_deduplicated_roster_evidence")

    for ev in arm_evals:
        if ev.primary.status != "confirmed" or ev.primary.qualifying_outcomes is None:
            blockers.append(f"unsettled_primary_outcome ({ev.delivery.delivery_id}: {ev.primary.status})")

    return len(blockers) == 0, blockers


def _pool_arm_metrics(
    arm_evals: list[DeliveryEvaluation],
    request: RequestRecord,
) -> tuple[int, int | None, PrimaryMetricResult, SecondaryMetricResult]:
    """Pool compatible arm deliveries by summing spend, outcomes, numerators, and denominators."""
    total_spend_cents = sum(ev.delivery.spend_cents for ev in arm_evals)

    if all(ev.primary.status == "confirmed" and ev.primary.qualifying_outcomes is not None for ev in arm_evals):
        total_outcomes = sum(ev.primary.qualifying_outcomes or 0 for ev in arm_evals)
        val, unit, status_override = compute_primary_value(
            objective=request.objective,
            spend_cents=total_spend_cents,
            outcomes=total_outcomes,
            outcome_value_cents=request.outcome_value_cents,
            incentive_cost_cents=request.incentive_cost_cents,
        )
        primary_status = status_override or "confirmed"
        pooled_primary = PrimaryMetricResult(
            name=request.objective,
            value=val,
            unit=unit,
            status=primary_status,
            spend_cents=total_spend_cents,
            qualifying_outcomes=total_outcomes,
            source_id=",".join(ev.primary.source_id for ev in arm_evals if ev.primary.source_id),
            provenance_note=f"Pooled {len(arm_evals)} compatible deliveries by count.",
        )
    else:
        total_outcomes = None
        statuses = {ev.primary.status for ev in arm_evals}
        pooled_status = "pending" if "pending" in statuses else "unavailable"
        pooled_primary = PrimaryMetricResult(
            name=request.objective,
            value=None,
            unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
            status=pooled_status,  # type: ignore[arg-type]
            spend_cents=total_spend_cents,
            qualifying_outcomes=None,
            provenance_note="Arm cannot pool primary metric while component deliveries are unsettled.",
        )

    if all(
        ev.secondary.status == "confirmed"
        and ev.secondary.numerator is not None
        and ev.secondary.denominator is not None
        for ev in arm_evals
    ):
        total_num = sum(ev.secondary.numerator or 0 for ev in arm_evals)
        total_den = sum(ev.secondary.denominator or 0 for ev in arm_evals)
        if total_den > 0:
            rate, meets = evaluate_secondary_limit(
                total_num,
                total_den,
                request.secondary_operator,
                request.secondary_limit_pct,
            )
            pooled_secondary = SecondaryMetricResult(
                name=request.secondary_metric,
                value=rate,
                status="confirmed",
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                meets_limit=meets,
                numerator=total_num,
                denominator=total_den,
                window_days=arm_evals[0].secondary.window_days,
                source_id=",".join(ev.secondary.source_id for ev in arm_evals if ev.secondary.source_id),
                provenance_note=f"Pooled {total_num}/{total_den} across {len(arm_evals)} deliveries.",
            )
        else:
            pooled_secondary = SecondaryMetricResult(
                name=request.secondary_metric,
                value=None,
                status="unavailable",
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                meets_limit=None,
                numerator=total_num,
                denominator=0,
            )
    else:
        sec_statuses = {ev.secondary.status for ev in arm_evals}
        sec_status = "pending" if "pending" in sec_statuses else "unavailable"
        pooled_secondary = SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            status=sec_status,  # type: ignore[arg-type]
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=None,
            provenance_note="Secondary metric not settled across all arm deliveries.",
        )

    return total_spend_cents, total_outcomes, pooled_primary, pooled_secondary


def audit_comparisons(
    ab_rows: list[AbTestRow],
    delivery_eval_map: dict[str, DeliveryEvaluation],
    request: RequestRecord,
) -> tuple[list[ComparisonAudit], list[RejectedRecord]]:
    """Audit all A/B comparisons visible by as_of for pooling integrity and confounds."""
    by_comp: dict[str, list[AbTestRow]] = defaultdict(list)
    for r in ab_rows:
        by_comp[r.comparison_id].append(r)

    audits: list[ComparisonAudit] = []
    rejected: list[RejectedRecord] = []

    for comp_id, rows in sorted(by_comp.items()):
        reported_on = max(r.reported_on for r in rows)
        if reported_on > request.as_of:
            rejected.append(
                RejectedRecord(
                    source_id=comp_id,
                    record_type="ab_test",
                    reason=f"post_cutoff (reported_on={reported_on} > as_of={request.as_of})",
                    reported_on=reported_on,
                )
            )
            continue

        by_arm: dict[str, list[AbTestRow]] = defaultdict(list)
        for r in rows:
            by_arm[r.arm_id].append(r)

        arm_summaries: list[ComparisonArmSummary] = []
        for arm_id, arows in sorted(by_arm.items()):
            evals = [delivery_eval_map[r.delivery_id] for r in arows if r.delivery_id in delivery_eval_map]
            poolable, blockers = _check_arm_pooling(arows, evals)
            if len(evals) == 1:
                ev = evals[0]
                arm_summaries.append(
                    ComparisonArmSummary(
                        arm_id=arm_id,
                        delivery_ids=[ev.delivery.delivery_id],
                        ad_ids=[ev.ad.ad_id],
                        scope_ids=[ev.scope.scope_id],
                        poolable=True,
                        pooling_blockers=[],
                        pooled_spend_cents=ev.delivery.spend_cents,
                        pooled_outcomes=ev.primary.qualifying_outcomes,
                        pooled_primary=ev.primary,
                        pooled_secondary=ev.secondary,
                        per_delivery_metrics=evals,
                        assignment_notes=[r.assignment_method for r in arows],
                    )
                )
            elif poolable:
                spend_c, outs, p_prim, p_sec = _pool_arm_metrics(evals, request)
                arm_summaries.append(
                    ComparisonArmSummary(
                        arm_id=arm_id,
                        delivery_ids=[ev.delivery.delivery_id for ev in evals],
                        ad_ids=sorted({ev.ad.ad_id for ev in evals}),
                        scope_ids=sorted({ev.scope.scope_id for ev in evals}),
                        poolable=True,
                        pooling_blockers=[],
                        pooled_spend_cents=spend_c,
                        pooled_outcomes=outs,
                        pooled_primary=p_prim,
                        pooled_secondary=p_sec,
                        per_delivery_metrics=evals,
                        assignment_notes=[r.assignment_method for r in arows],
                    )
                )
            else:
                arm_summaries.append(
                    ComparisonArmSummary(
                        arm_id=arm_id,
                        delivery_ids=[ev.delivery.delivery_id for ev in evals],
                        ad_ids=sorted({ev.ad.ad_id for ev in evals}),
                        scope_ids=sorted({ev.scope.scope_id for ev in evals}),
                        poolable=False,
                        pooling_blockers=blockers,
                        pooled_spend_cents=None,
                        pooled_outcomes=None,
                        pooled_primary=None,
                        pooled_secondary=None,
                        per_delivery_metrics=evals,
                        assignment_notes=[r.assignment_method for r in arows],
                    )
                )

        # Confound checks vs incomplete evidence vs unequal precision/spend
        confounds: list[str] = []
        incomplete_flags: list[str] = []
        precision_notes: list[str] = []

        full_text = " ".join(
            f"{r.assignment_method} {r.changed_element} {r.held_fixed}" for r in rows
        ).lower()
        for m in _CONFOUND_TEXT_MARKERS:
            if m in full_text:
                confounds.append(f"text_indicator:{m}")

        for a in arm_summaries:
            if not a.poolable:
                roster_blockers = [b for b in a.pooling_blockers if not b.startswith("unsettled_primary_outcome")]
                unsettled_blockers = [b for b in a.pooling_blockers if b.startswith("unsettled_primary_outcome")]
                if roster_blockers:
                    confounds.append("non_poolable_or_compromised_arm_deliveries")
                if unsettled_blockers:
                    incomplete_flags.extend(unsettled_blockers)
            if a.pooled_primary is not None and a.pooled_primary.status != "confirmed":
                incomplete_flags.append(f"{a.arm_id}:primary_{a.pooled_primary.status}")
            if a.pooled_secondary is not None and a.pooled_secondary.status != "confirmed":
                incomplete_flags.append(f"{a.arm_id}:secondary_{a.pooled_secondary.status}")

        if len(arm_summaries) == 2:
            a1, a2 = arm_summaries[0], arm_summaries[1]
            # Check dimension alignment across arms
            s1 = {ev.scope.full_dimension_key for ev in a1.per_delivery_metrics}
            s2 = {ev.scope.full_dimension_key for ev in a2.per_delivery_metrics}
            if s1 != s2:
                confounds.append("different_delivery_dimensions_across_arms")

            # Check whether multiple ad elements changed simultaneously (copy + CTA + media)
            if a1.per_delivery_metrics and a2.per_delivery_metrics:
                ad1 = a1.per_delivery_metrics[0].ad
                ad2 = a2.per_delivery_metrics[0].ad
                diffs = 0
                diff_labels: list[str] = []
                if (ad1.ad_copy or "") != (ad2.ad_copy or ""):
                    diffs += 1
                    diff_labels.append("ad_copy")
                if (ad1.cta or "") != (ad2.cta or ""):
                    diffs += 1
                    diff_labels.append("cta")
                if ad1.media_paths != ad2.media_paths:
                    diffs += 1
                    diff_labels.append("media")
                if diffs > 1:
                    confounds.append(f"multiple_ad_fields_differ ({','.join(diff_labels)})")

            # Unequal spend affects statistical precision/comparability of raw counts,
            # not causal attribution by itself when normalized rates (CPA / rates) are used.
            if a1.pooled_spend_cents is not None and a2.pooled_spend_cents is not None:
                if abs(a1.pooled_spend_cents - a2.pooled_spend_cents) > 100:  # >$1 difference
                    precision_notes.append(
                        f"unequal_arm_spend ({a1.pooled_spend_cents}c vs {a2.pooled_spend_cents}c)"
                    )

        fully_settled = all(
            a.pooled_primary is not None
            and a.pooled_primary.status == "confirmed"
            and a.pooled_secondary is not None
            and a.pooled_secondary.status == "confirmed"
            for a in arm_summaries
        )

        audits.append(
            ComparisonAudit(
                comparison_id=comp_id,
                reported_on=reported_on,
                is_visible_at_cutoff=True,
                arms=arm_summaries,
                varied_elements=sorted({r.changed_element for r in rows}),
                held_fixed_elements=sorted({r.held_fixed for r in rows}),
                confound_flags=sorted(set(confounds)),
                incomplete_evidence_flags=sorted(set(incomplete_flags)),
                precision_or_imbalance_notes=sorted(set(precision_notes)),
                is_confounded=len(confounds) > 0,
                is_clean_single_element_test=(len(confounds) == 0 and len(incomplete_flags) == 0),
                is_fully_settled=fully_settled,
            )
        )

    return audits, rejected
