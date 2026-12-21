"""Temporal snapshot selection, metric reconstruction, and limit resolution."""

from __future__ import annotations

from decimal import Decimal
from typing import Iterable

from .schemas import (
    AdLimitRow,
    AdRecord,
    ClassifiedOutcomeSnapshot,
    DeliveryEvaluation,
    DeliveryRecord,
    MetricStatus,
    ObjectiveType,
    OutcomeReportRow,
    PrimaryMetricResult,
    RejectedRecord,
    RequestRecord,
    ResolvedAdLimit,
    ScopeRecord,
    SecondaryMetricResult,
    SecondaryOperator,
    SecondaryReportRow,
    SnapshotAuthority,
    VideoSegmentRow,
    cents_to_decimal,
)

_PLACEHOLDER_MARKERS = ("dashboard placeholder",)
_PARTIAL_MARKERS = (
    "partial export",
    "final day is incomplete",
    "only the first six hours",
)
_PROVISIONAL_MARKERS = (
    "operational dashboard export",
    "provisional",
    "rolling 14-day",
    "pending model checks",
    "repeated household submissions",
    "previews and migrated drafts",
    "planning attribution",
)
_RECONCILED_MARKERS = (
    "signed seven-day reconciliation",
    "signed return reconciliation",
    "signed review replacing",
    "final unique qualifying outcomes",
    "final attributed outcome",
    "reconciled unique",
)


def classify_outcome_snapshot(row: OutcomeReportRow, as_of: str) -> ClassifiedOutcomeSnapshot:
    """Classify an outcome snapshot's cutoff visibility, reconciliation status, and maturity."""
    if row.reported_on > as_of:
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority="standard",
            authority_rank=-1,
            is_visible_at_cutoff=False,
            rejection_reason=f"post_cutoff (reported_on={row.reported_on} > as_of={as_of})",
        )

    defn = (row.measurement_definition or "").lower()
    if any(m in defn for m in _PLACEHOLDER_MARKERS):
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority="placeholder",
            authority_rank=0,
            is_visible_at_cutoff=True,
            rejection_reason="placeholder_report",
        )
    if any(m in defn for m in _PARTIAL_MARKERS):
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority="partial_window",
            authority_rank=1,
            is_visible_at_cutoff=True,
        )
    if any(m in defn for m in _PROVISIONAL_MARKERS):
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority="provisional_or_dashboard",
            authority_rank=1,
            is_visible_at_cutoff=True,
        )
    if row.count is None:
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority="open_review",
            authority_rank=2,
            is_visible_at_cutoff=True,
        )
    if any(m in defn for m in _RECONCILED_MARKERS):
        auth: SnapshotAuthority = "final_reconciled" if "final" in defn or "reconciled unique" in defn else "signed_reconciled"
        return ClassifiedOutcomeSnapshot(
            row=row,
            authority=auth,
            authority_rank=3,
            is_visible_at_cutoff=True,
        )
    return ClassifiedOutcomeSnapshot(
        row=row,
        authority="standard",
        authority_rank=2,
        is_visible_at_cutoff=True,
    )


def compute_primary_value(
    objective: ObjectiveType,
    spend_cents: int,
    outcomes: int | None,
    outcome_value_cents: int | None,
    incentive_cost_cents: int = 0,
) -> tuple[Decimal | None, str, MetricStatus | None]:
    """Compute primary metric value and unit using exact Decimal/cent arithmetic."""
    if objective == "cost_per_outcome":
        unit = "USD"
        if outcomes is None:
            return None, unit, None
        if outcomes == 0:
            return None, unit, "unavailable"
        spend_usd = cents_to_decimal(spend_cents)
        return spend_usd / Decimal(outcomes), unit, None

    if objective == "max_confirmed_outcomes":
        unit = "count"
        if outcomes is None:
            return None, unit, None
        return Decimal(outcomes), unit, None

    if objective == "net_value":
        unit = "USD"
        if outcomes is None:
            return None, unit, None
        if outcome_value_cents is None:
            return None, unit, "unavailable"
        net_cents = (outcome_value_cents - incentive_cost_cents) * outcomes - spend_cents
        return cents_to_decimal(net_cents), unit, None

    raise ValueError(f"Unsupported objective: {objective}")


def reconstruct_primary_metric(
    delivery: DeliveryRecord,
    outcome_rows: Iterable[OutcomeReportRow],
    request: RequestRecord,
    outcome_value_cents_override: int | None = None,
) -> tuple[PrimaryMetricResult, list[ClassifiedOutcomeSnapshot]]:
    """Select the authoritative outcome snapshot <= as_of and compute the primary metric."""
    classified = [classify_outcome_snapshot(r, request.as_of) for r in outcome_rows]
    rejected: list[RejectedRecord] = []
    matching: list[ClassifiedOutcomeSnapshot] = []
    funnel_snapshots: list[ClassifiedOutcomeSnapshot] = []

    for snap in classified:
        if not snap.is_visible_at_cutoff:
            rejected.append(
                RejectedRecord(
                    source_id=snap.row.report_id,
                    record_type="outcome_report",
                    reason=snap.rejection_reason or "post_cutoff",
                    reported_on=snap.row.reported_on,
                    details=f"event={snap.row.event}",
                )
            )
            continue

        if snap.row.event == request.success_event:
            if snap.authority == "placeholder":
                rejected.append(
                    RejectedRecord(
                        source_id=snap.row.report_id,
                        record_type="outcome_report",
                        reason="placeholder_report",
                        reported_on=snap.row.reported_on,
                        details=snap.row.measurement_definition,
                    )
                )
            else:
                matching.append(snap)
        else:
            funnel_snapshots.append(snap)

    eff_value_cents = outcome_value_cents_override if outcome_value_cents_override is not None else request.outcome_value_cents

    if not matching:
        return (
            PrimaryMetricResult(
                name=request.objective,
                value=None,
                unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
                status="unavailable",
                spend_cents=delivery.spend_cents,
                qualifying_outcomes=None,
                provenance_note=f"No usable report for event={request.success_event} by as_of={request.as_of}.",
                rejected_snapshots=rejected,
            ),
            funnel_snapshots,
        )

    # Prefer mature/authoritative reports (rank >= 2) over provisional/partial exports (rank == 1),
    # then select the latest reported_on <= as_of (breaking same-day ties by authority_rank, report_id).
    chosen = max(
        matching,
        key=lambda s: (
            1 if s.authority_rank >= 2 else 0,
            s.row.reported_on,
            s.authority_rank,
            s.row.report_id,
        ),
    )

    for snap in matching:
        if snap.row.report_id != chosen.row.report_id:
            reason = (
                "superseded_provisional_or_dashboard"
                if snap.authority_rank < 2 and chosen.authority_rank >= 2
                else "superseded_earlier_snapshot"
            )
            rejected.append(
                RejectedRecord(
                    source_id=snap.row.report_id,
                    record_type="outcome_report",
                    reason=reason,
                    reported_on=snap.row.reported_on,
                    details=snap.row.measurement_definition,
                )
            )

    row = chosen.row
    if row.count is None:
        # Never infer settlement merely because settles_on <= as_of.
        return (
            PrimaryMetricResult(
                name=request.objective,
                value=None,
                unit="count" if request.objective == "max_confirmed_outcomes" else "USD",
                status="pending",
                spend_cents=delivery.spend_cents,
                qualifying_outcomes=None,
                source_id=row.report_id,
                reported_on=row.reported_on,
                settles_on=row.settles_on,
                measurement_definition=row.measurement_definition,
                authority=chosen.authority,
                provenance_note=f"Outcome pending settlement (settles_on={row.settles_on}).",
                rejected_snapshots=rejected,
            ),
            funnel_snapshots,
        )

    val, unit, status_override = compute_primary_value(
        objective=request.objective,
        spend_cents=delivery.spend_cents,
        outcomes=row.count,
        outcome_value_cents=eff_value_cents,
        incentive_cost_cents=request.incentive_cost_cents,
    )

    is_provisional = chosen.authority == "provisional_or_dashboard"
    if status_override is not None:
        status: MetricStatus = status_override
    elif chosen.authority == "partial_window":
        status = "partial_window"
    elif is_provisional:
        status = "unavailable"
    else:
        status = "confirmed"

    note_parts = [f"Selected {row.report_id} ({chosen.authority}, reported_on={row.reported_on})"]
    if row.measurement_definition:
        note_parts.append(row.measurement_definition)
    if is_provisional:
        note_parts.append("Provisional/dashboard export only; not treated as confirmed settled outcome.")
    if request.objective == "net_value" and eff_value_cents is None:
        note_parts.append("Per-unit outcome value not specified in CSV; awaiting signed term extraction.")
    if request.objective == "cost_per_outcome" and row.count == 0:
        note_parts.append("Confirmed zero qualifying outcomes; CPA undefined (unavailable).")

    return (
        PrimaryMetricResult(
            name=request.objective,
            value=val,
            unit=unit,
            status=status,
            spend_cents=delivery.spend_cents,
            qualifying_outcomes=row.count,
            source_id=row.report_id,
            reported_on=row.reported_on,
            settles_on=row.settles_on,
            measurement_definition=row.measurement_definition,
            authority=chosen.authority,
            is_provisional=is_provisional,
            provenance_note=" | ".join(note_parts),
            rejected_snapshots=rejected,
        ),
        funnel_snapshots,
    )


def evaluate_secondary_limit(
    numerator: int,
    denominator: int,
    operator: SecondaryOperator,
    limit_pct: Decimal,
) -> tuple[Decimal, bool]:
    """Compute exact percentage rate and unrounded inclusive limit check."""
    rate = (Decimal(numerator) * Decimal(100)) / Decimal(denominator)
    lhs = Decimal(numerator) * Decimal(100)
    rhs = limit_pct * Decimal(denominator)
    if operator == "<=":
        return rate, lhs <= rhs
    if operator == ">=":
        return rate, lhs >= rhs
    raise ValueError(f"Unsupported secondary operator: {operator}")


def reconstruct_secondary_metric(
    secondary_rows: Iterable[SecondaryReportRow],
    request: RequestRecord,
) -> SecondaryMetricResult:
    """Select the latest visible secondary snapshot <= as_of and evaluate limit."""
    rejected: list[RejectedRecord] = []
    visible: list[SecondaryReportRow] = []

    for row in secondary_rows:
        if row.reported_on > request.as_of:
            rejected.append(
                RejectedRecord(
                    source_id=row.report_id,
                    record_type="secondary_report",
                    reason=f"post_cutoff (reported_on={row.reported_on} > as_of={request.as_of})",
                    reported_on=row.reported_on,
                    details=f"metric={row.metric}",
                )
            )
            continue
        if row.metric == request.secondary_metric:
            visible.append(row)

    if not visible:
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            status="unavailable",
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=None,
            provenance_note=f"No report for metric={request.secondary_metric} by as_of={request.as_of}.",
            rejected_snapshots=rejected,
        )

    chosen = max(visible, key=lambda r: (r.reported_on, r.report_id))
    for row in visible:
        if row.report_id != chosen.report_id:
            rejected.append(
                RejectedRecord(
                    source_id=row.report_id,
                    record_type="secondary_report",
                    reason="superseded_earlier_snapshot",
                    reported_on=row.reported_on,
                    details=f"numerator={row.numerator}, denominator={row.denominator}",
                )
            )

    if chosen.numerator is None:
        # Never infer settlement merely because settles_on <= as_of.
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            status="pending",
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=None,
            numerator=None,
            denominator=chosen.denominator,
            window_days=chosen.window_days,
            source_id=chosen.report_id,
            reported_on=chosen.reported_on,
            settles_on=chosen.settles_on,
            provenance_note=f"Secondary metric pending (settles_on={chosen.settles_on}).",
            rejected_snapshots=rejected,
        )

    if chosen.denominator == 0:
        return SecondaryMetricResult(
            name=request.secondary_metric,
            value=None,
            status="unavailable",
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=None,
            numerator=chosen.numerator,
            denominator=0,
            window_days=chosen.window_days,
            source_id=chosen.report_id,
            reported_on=chosen.reported_on,
            settles_on=chosen.settles_on,
            provenance_note="Zero denominator; rate unavailable (not 0%).",
            rejected_snapshots=rejected,
        )

    rate, meets = evaluate_secondary_limit(
        chosen.numerator,
        chosen.denominator,
        request.secondary_operator,
        request.secondary_limit_pct,
    )
    return SecondaryMetricResult(
        name=request.secondary_metric,
        value=rate,
        status="confirmed",
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        meets_limit=meets,
        numerator=chosen.numerator,
        denominator=chosen.denominator,
        window_days=chosen.window_days,
        source_id=chosen.report_id,
        reported_on=chosen.reported_on,
        settles_on=chosen.settles_on,
        provenance_note=f"Observed {chosen.numerator}/{chosen.denominator} over {chosen.window_days}d.",
        rejected_snapshots=rejected,
    )


def resolve_ad_limits(
    limits: Iterable[AdLimitRow],
    scope_id: str,
    ad_id: str,
    as_of: str,
) -> ResolvedAdLimit:
    """Separate active limits (reported_on<=as_of & effective_on<=as_of) from future revisions."""
    active_candidates: list[AdLimitRow] = []
    future_revisions: list[AdLimitRow] = []
    rejected: list[RejectedRecord] = []

    for row in limits:
        if row.scope_id != scope_id or row.ad_id != ad_id:
            continue
        if row.reported_on > as_of:
            rejected.append(
                RejectedRecord(
                    source_id=row.limit_id,
                    record_type="ad_limit",
                    reason=f"post_cutoff (reported_on={row.reported_on} > as_of={as_of})",
                    reported_on=row.reported_on,
                    effective_on=row.effective_on,
                )
            )
            continue
        if row.effective_on > as_of:
            future_revisions.append(row)
        else:
            active_candidates.append(row)

    active_limit: AdLimitRow | None = None
    if active_candidates:
        active_limit = max(
            active_candidates,
            key=lambda r: (r.effective_on, r.reported_on, r.limit_id),
        )
        for row in active_candidates:
            if row.limit_id != active_limit.limit_id:
                rejected.append(
                    RejectedRecord(
                        source_id=row.limit_id,
                        record_type="ad_limit",
                        reason="superseded_earlier_limit",
                        reported_on=row.reported_on,
                        effective_on=row.effective_on,
                        details=row.reason,
                    )
                )

    future_revisions.sort(key=lambda r: (r.effective_on, r.reported_on, r.limit_id))
    return ResolvedAdLimit(
        scope_id=scope_id,
        ad_id=ad_id,
        active_limit=active_limit,
        future_revisions=future_revisions,
        rejected_limits=rejected,
    )


def compute_effective_max_spend_cents(
    scope: ScopeRecord,
    active_limit: AdLimitRow | None,
) -> int | None:
    """Compute effective spend cap in cents from scope and active ad limit."""
    if scope.is_peer_scope or scope.eligible != 1:
        return 0
    caps: list[int] = []
    if scope.max_spend_cents is not None:
        caps.append(scope.max_spend_cents)
    if active_limit is not None:
        if active_limit.remaining_capacity == 0:
            caps.append(0)
        elif active_limit.max_spend_cents is not None:
            caps.append(active_limit.max_spend_cents)
    return min(caps) if caps else None


def evaluate_delivery(
    delivery: DeliveryRecord,
    scope: ScopeRecord,
    ad: AdRecord,
    outcome_rows: Iterable[OutcomeReportRow],
    secondary_rows: Iterable[SecondaryReportRow],
    limit_rows: Iterable[AdLimitRow],
    video_segments: Iterable[VideoSegmentRow],
    request: RequestRecord,
) -> DeliveryEvaluation:
    """Build complete evaluated evidence for a delivery at the cutoff date."""
    primary, funnel = reconstruct_primary_metric(delivery, outcome_rows, request)
    secondary = reconstruct_secondary_metric(secondary_rows, request)
    resolved_lim = resolve_ad_limits(limit_rows, scope.scope_id, ad.ad_id, request.as_of)

    visible_segments: list[VideoSegmentRow] = []
    rejected_all: list[RejectedRecord] = []
    rejected_all.extend(primary.rejected_snapshots)
    rejected_all.extend(secondary.rejected_snapshots)
    rejected_all.extend(resolved_lim.rejected_limits)

    for seg in video_segments:
        if seg.reported_on > request.as_of:
            rejected_all.append(
                RejectedRecord(
                    source_id=seg.segment_report_id,
                    record_type="video_segment",
                    reason=f"post_cutoff (reported_on={seg.reported_on} > as_of={request.as_of})",
                    reported_on=seg.reported_on,
                )
            )
        else:
            visible_segments.append(seg)

    eff_cap = compute_effective_max_spend_cents(scope, resolved_lim.active_limit)
    reasons: list[str] = []

    if scope.is_peer_scope or ad.ad_source == "peer":
        reasons.append("peer_delivery_not_rollout_eligible")
    if scope.eligible != 1:
        reasons.append(f"ineligible_scope (scope_id={scope.scope_id}, eligible={scope.eligible})")
    if eff_cap == 0:
        reasons.append("zero_spend_cap_or_capacity")
    if primary.status == "pending":
        reasons.append("primary_outcome_pending")
    elif primary.status == "unavailable":
        if request.objective == "cost_per_outcome" and primary.qualifying_outcomes == 0:
            reasons.append("zero_qualifying_outcomes_cpa_undefined")
        elif request.objective == "net_value" and request.outcome_value_cents is None and primary.qualifying_outcomes is not None:
            # Net value terms may be provided in request text and resolved in Phase 2.
            pass
        else:
            reasons.append("primary_outcome_unavailable")

    if secondary.status != "confirmed":
        reasons.append(f"secondary_not_confirmed ({secondary.status})")
    elif secondary.meets_limit is False:
        reasons.append(
            f"secondary_limit_failed ({secondary.value}% {secondary.operator} {secondary.limit_pct}%)"
        )

    eligible_candidate = len(reasons) == 0

    return DeliveryEvaluation(
        delivery=delivery,
        scope=scope,
        ad=ad,
        primary=primary,
        secondary=secondary,
        funnel_snapshots=funnel,
        active_limit=resolved_lim.active_limit,
        future_limits=resolved_lim.future_revisions,
        effective_max_spend_cents=eff_cap,
        video_segments=visible_segments,
        is_rollout_eligible_candidate=eligible_candidate,
        ineligibility_reasons=reasons,
        rejected_records=rejected_all,
    )
