"""Deterministic MILP budget optimizer, independent allocation verifier, and test feasibility."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from math import ceil
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, milp

from .constraints import (
    AggregateSecondaryLimitConstraint,
    BlockOfferConstraint,
    BundleLegConstraint,
    BundleOptionConstraint,
    NormalizedConstraints,
    TestSpecConstraint,
)
from .metrics import compute_effective_max_spend_cents, evaluate_secondary_limit
from .schemas import (
    CaseEvidenceBundle,
    ConstraintProvenance,
    DeliveryEvaluation,
    ObjectiveType,
    SecondaryOperator,
    cents_to_decimal,
)

SolverStatus = Literal[
    "optimal",
    "feasible_not_proven_optimal",
    "infeasible",
    "timed_out",
    "failed",
    "blocked",
]


class CandidateOption(BaseModel):
    """Normalized optimization option (continuous placement, discrete block, or multi-market bundle)."""

    option_id: str
    ad_id: str
    scope_id: str
    is_block: bool = False
    is_bundle: bool = False
    block_id: str | None = None
    bundle_id: str | None = None
    block_spend_cents: int | None = None
    min_spend_cents: int = 0
    max_spend_cents: int
    historical_spend_cents: int
    historical_outcomes: int
    secondary_margin_pct: Decimal
    projected_outcomes_num: int  # Exact integer numerator for discrete/rate calculations
    projected_outcomes_den: int
    net_per_outcome_cents: int | None = None
    discrete_projected_outcomes: int | None = None
    discrete_net_value_cents: int | None = None
    projected_net_cents_num: int | None = None
    projected_net_cents_den: int = 1
    max_selections: int = 1
    bundle_legs: list[BundleLegConstraint] = Field(default_factory=list)
    aggregate_sec_num: int | None = None
    aggregate_sec_den: int | None = None
    source_delivery_ids: list[str] = Field(default_factory=list)
    mutual_exclusion_groups: list[str] = Field(default_factory=list)


class AllocationItem(BaseModel):
    """Recommended placement funding in exact integer cents and USD Decimal."""

    ad_variant_id: str
    scope_id: str
    allocation_cents: int
    allocation_usd: Decimal
    option_id: str
    is_block: bool = False
    block_id: str | None = None
    bundle_id: str | None = None


class AggregateSecondaryCheck(BaseModel):
    """Verified aggregate secondary metric check across selected bundle options."""

    limit_id: str
    selected_bundle_ids: list[str] = Field(default_factory=list)
    total_numerator: int
    total_denominator: int
    aggregate_rate_pct: Decimal | None = None
    operator: SecondaryOperator
    limit_pct: Decimal
    meets_limit: bool | None = None
    total_projected_outcomes: int = 0
    total_spend_cents: int = 0


class ExcludedCandidate(BaseModel):
    """Candidate placement excluded from rollout with explicit reasons."""

    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    reasons: list[str]


class VerificationReport(BaseModel):
    """Independent post-solve verification report."""

    passed: bool
    violations: list[str] = Field(default_factory=list)
    checked_budget_reconciliation: bool = False
    checked_caps_and_blocks: bool = False
    checked_eligibility_and_dates: bool = False
    recomputed_objective_exact: str | None = None


class OptimizationResult(BaseModel):
    """Auditable solver output with provenance, binding constraints, and verifier verdict."""

    case_id: str
    objective: ObjectiveType
    objective_note: str
    solver_status: SolverStatus
    proven_optimal: bool
    objective_value: Decimal | None = None
    budget_cents: int
    total_allocated_cents: int
    unallocated_budget_cents: int
    unallocated_budget_usd: Decimal
    allocations: list[AllocationItem] = Field(default_factory=list)
    aggregate_secondary_checks: list[AggregateSecondaryCheck] = Field(default_factory=list)
    excluded_candidates: list[ExcludedCandidate] = Field(default_factory=list)
    binding_constraints: list[str] = Field(default_factory=list)
    provenance_refs: list[ConstraintProvenance] = Field(default_factory=list)
    tie_break_notes: list[str] = Field(default_factory=list)
    verification: VerificationReport | None = None


class TestFeasibilityResult(BaseModel):
    """Deterministic feasibility evaluation for a proposed A/B comparison."""

    target_scope_id: str | None = None
    target_region: str | None = None
    num_arms: int
    media_floor_per_arm_cents: int
    setup_fee_cents: int
    estimated_cost_cents: int
    available_for_test_cents: int
    surplus_or_shortfall_cents: int
    affordable_per_arm_cents: int
    fits_budget: bool
    min_recipients_per_arm: int | None = None
    total_available_per_arm: int | None = None
    meets_recipient_requirement: bool | None = None
    delivery_days: int | None = None
    review_lag_days: int = 0
    earliest_start_date: str | None = None
    projected_result_date: str | None = None
    result_deadline: str | None = None
    fits_deadline: bool | None = None
    notes: list[str] = Field(default_factory=list)
    provenance: ConstraintProvenance


def _aggregate_group_deliveries(
    evs: list[DeliveryEvaluation],
    bundle: CaseEvidenceBundle,
) -> tuple[bool, int, int | None, int | None, int | None, Decimal | None, list[str]]:
    """Aggregate deliveries sharing (ad_id, scope_id) only when evidence supports pooling."""
    if len(evs) == 1:
        ev = evs[0]
        return (
            True,
            ev.delivery.spend_cents,
            ev.primary.qualifying_outcomes,
            ev.secondary.numerator,
            ev.secondary.denominator,
            ev.secondary.value,
            [],
        )

    did_set = {ev.delivery.delivery_id for ev in evs}
    poolable_by_ab = False
    for comp in bundle.comparisons:
        for arm in comp.arms:
            if did_set <= set(arm.delivery_ids):
                poolable_by_ab = arm.poolable
                break

    if not poolable_by_ab:
        # Check whether identical measurement definitions & settled counts allow safe pooling
        defs = {ev.primary.measurement_definition for ev in evs}
        all_confirmed = all(
            ev.primary.status == "confirmed" and ev.secondary.status == "confirmed"
            for ev in evs
        )
        if not (all_confirmed and len(defs) == 1):
            return (
                False,
                sum(ev.delivery.spend_cents for ev in evs),
                None,
                None,
                None,
                None,
                ["multi_delivery_same_ad_scope_not_poolable"],
            )

    total_spend = sum(ev.delivery.spend_cents for ev in evs)
    if any(ev.primary.qualifying_outcomes is None for ev in evs):
        return False, total_spend, None, None, None, None, ["multi_delivery_unsettled_outcomes"]
    total_out = sum(ev.primary.qualifying_outcomes or 0 for ev in evs)

    if any(ev.secondary.numerator is None or ev.secondary.denominator is None for ev in evs):
        return False, total_spend, total_out, None, None, None, ["multi_delivery_unsettled_secondary"]

    total_num = sum(ev.secondary.numerator or 0 for ev in evs)
    total_den = sum(ev.secondary.denominator or 0 for ev in evs)
    if total_den <= 0:
        return False, total_spend, total_out, total_num, total_den, None, ["multi_delivery_zero_denominator"]

    rate, meets = evaluate_secondary_limit(
        total_num,
        total_den,
        bundle.request.secondary_operator,
        bundle.request.secondary_limit_pct,
    )
    if not meets:
        return (
            False,
            total_spend,
            total_out,
            total_num,
            total_den,
            rate,
            [f"pooled_secondary_limit_failed ({rate}% {bundle.request.secondary_operator} {bundle.request.secondary_limit_pct}%)"],
        )
    return True, total_spend, total_out, total_num, total_den, rate, []


def _resolve_net_per_outcome_cents(
    ad_id: str,
    scope_id: str,
    constraints: NormalizedConstraints,
    bundle: CaseEvidenceBundle,
) -> tuple[int | None, list[str]]:
    """Resolve net per-outcome contribution in cents without double-subtracting included costs."""
    matching_ov = [
        ov
        for ov in constraints.outcome_value_terms
        if (ov.ad_id in (ad_id, None)) and (ov.scope_id in (scope_id, None))
    ]
    if not matching_ov:
        return None, ["missing_outcome_value_term"]

    # Prefer most specific match: (ad_id & scope_id) > (ad_id) > (scope_id) > (global)
    matching_ov.sort(
        key=lambda ov: (
            1 if ov.ad_id == ad_id else 0,
            1 if ov.scope_id == scope_id else 0,
            ov.provenance.effective_on or "",
        ),
        reverse=True,
    )
    ov = matching_ov[0]

    if ov.already_includes_incentives or ov.already_includes_returns_and_credits:
        # Signed net contribution already reflects offer credits; only subtract separate incentive
        # if an explicit incentive term is NOT already included.
        matching_inc = [
            inc
            for inc in constraints.incentive_terms
            if (inc.ad_id in (ad_id, None))
            and (inc.scope_id in (scope_id, None))
            and not inc.already_included_in_contribution
        ]
        # If ov explicitly says already_includes_incentives=True, never subtract again
        inc_cents = 0 if ov.already_includes_incentives else sum(i.incentive_cents for i in matching_inc)
        return ov.value_cents - inc_cents, []

    matching_inc = [
        inc
        for inc in constraints.incentive_terms
        if (inc.ad_id in (ad_id, None))
        and (inc.scope_id in (scope_id, None))
        and not inc.already_included_in_contribution
    ]
    inc_cents = sum(i.incentive_cents for i in matching_inc)
    if not matching_inc and bundle.request.incentive_cost_cents > 0:
        inc_cents = bundle.request.incentive_cost_cents
    return ov.value_cents - inc_cents, []


def _visual_approval_check(
    ad_id: str,
    scope_id: str,
    constraints: NormalizedConstraints,
) -> str | None:
    """Return rejection reason if visual prerequisite exists and is not explicitly approved."""
    for vp in constraints.visual_prerequisites:
        if vp.ad_id in (ad_id, None) and vp.scope_id in (scope_id, None):
            if vp.approval_status != "approved":
                return f"visual_approval_{vp.approval_status} ({vp.required_detail})"
    return None


def _compute_margin_pct(
    rate: Decimal,
    operator: str,
    limit_pct: Decimal,
) -> Decimal:
    """Compute signed safety margin (>= 0 means passing) respecting <= and >=."""
    if operator == "<=":
        return limit_pct - rate
    if operator == ">=":
        return rate - limit_pct
    raise ValueError(f"Unsupported operator: {operator}")


def _effective_pair_cap_cents(
    ad_id: str,
    scope_id: str,
    scope_map: dict[str, object],
    evs: list[DeliveryEvaluation],
    constraints: NormalizedConstraints,
    budget_cents: int,
) -> int:
    """Compute effective spend cap in cents for a specific (ad_id, scope_id) pair."""
    sc = scope_map.get(scope_id)
    active_lim = evs[0].active_limit if evs else None
    eff_cap = compute_effective_max_spend_cents(sc, active_lim) if sc is not None else 0  # type: ignore[arg-type]
    for ac in constraints.ad_caps:
        if (not ac.ad_ids or ad_id in ac.ad_ids) and (not ac.scope_ids or scope_id in ac.scope_ids):
            eff_cap = ac.cap_cents if eff_cap is None else min(eff_cap, ac.cap_cents)
    for cap_c in constraints.capacity_constraints:
        if cap_c.ad_id == ad_id and cap_c.scope_id == scope_id:
            if cap_c.remaining_capacity == 0:
                eff_cap = 0
            elif cap_c.unit_cost_cents is not None:
                cap_limit_cents = cap_c.remaining_capacity * cap_c.unit_cost_cents
                eff_cap = cap_limit_cents if eff_cap is None else min(eff_cap, cap_limit_cents)
    if eff_cap is not None:
        return min(eff_cap, budget_cents)
    return budget_cents


def _build_bundle_candidates(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
    grouped: dict[tuple[str, str], list[DeliveryEvaluation]],
) -> tuple[list[CandidateOption], list[ExcludedCandidate]]:
    """Validate and build fixed single-market or multi-market bundle CandidateOptions."""
    req = bundle.request
    scope_map = {s.scope_id: s for s in bundle.scopes}
    ad_map = {a.ad_id: a for a in bundle.campaign_ads}
    for ev in bundle.deliveries:
        ad_map.setdefault(ev.ad.ad_id, ev.ad)

    options: list[CandidateOption] = []
    excluded: list[ExcludedCandidate] = []

    for bopt in constraints.bundle_options:
        reasons: list[str] = []
        tot_spend = sum(lg.spend_cents for lg in bopt.legs)
        if tot_spend > req.budget_cents:
            reasons.append(f"bundle_spend_exceeds_budget ({tot_spend} > {req.budget_cents})")

        # Aggregate limits explicitly permitting this bundle
        matching_aggs = [
            agg
            for agg in constraints.aggregate_secondary_limits
            if agg.applies_to_all_bundles or bopt.bundle_id in agg.permitted_bundle_ids
        ]
        allow_indiv_override = any(agg.allow_individual_threshold_override for agg in matching_aggs)

        scope_spend_in_bundle: dict[str, int] = defaultdict(int)
        pair_spend_in_bundle: dict[tuple[str, str], int] = defaultdict(int)
        tot_sec_num = 0
        tot_sec_den = 0
        tot_proj_out_frac = Fraction(0, 1)
        tot_net_frac = Fraction(0, 1)
        apply_floor = constraints.whole_outcome_floor if bopt.whole_outcome_floor is None else bopt.whole_outcome_floor
        source_dids: list[str] = []
        mx_groups: list[str] = list(bopt.mutually_exclusive_groups)

        for mx in constraints.mutual_exclusions:
            if bopt.bundle_id in mx.member_bundle_ids and mx.group_id not in mx_groups:
                mx_groups.append(mx.group_id)

        for lg in bopt.legs:
            scope_spend_in_bundle[lg.scope_id] += lg.spend_cents
            pair_spend_in_bundle[(lg.ad_id, lg.scope_id)] += lg.spend_cents
            sc = scope_map.get(lg.scope_id)
            ad = ad_map.get(lg.ad_id)
            evs = grouped.get((lg.ad_id, lg.scope_id), [])
            source_dids.extend(e.delivery.delivery_id for e in evs)

            if sc is None or sc.is_peer_scope or sc.eligible != 1:
                reasons.append(f"ineligible_scope ({lg.scope_id})")
            if ad is None or ad.ad_source != "campaign":
                reasons.append(f"ineligible_ad ({lg.ad_id})")

            for u in constraints.unresolved:
                if u.blocks_rollout and u.provenance.applicable_scope == f"{lg.ad_id}@{lg.scope_id}":
                    reasons.append(f"unresolved_constraint:{u.constraint_type}")

            vis_err = _visual_approval_check(lg.ad_id, lg.scope_id, constraints)
            if vis_err:
                reasons.append(vis_err)

            for mx in constraints.mutual_exclusions:
                if (lg.ad_id, lg.scope_id) in mx.member_pairs and mx.group_id not in mx_groups:
                    mx_groups.append(mx.group_id)

            # Nonzero denominator & non-missing secondary requirement
            if lg.projected_secondary_denominator is None or lg.projected_secondary_denominator <= 0 or lg.projected_secondary_numerator is None:
                reasons.append(f"zero_or_missing_projected_secondary_counts ({lg.ad_id}@{lg.scope_id})")
            else:
                tot_sec_num += lg.projected_secondary_numerator
                tot_sec_den += lg.projected_secondary_denominator

                if allow_indiv_override:
                    # Only per-member limits explicitly requested apply per leg
                    for agg in matching_aggs:
                        if agg.per_member_limit_pct is not None:
                            pm_op = agg.per_member_operator or agg.operator
                            rate, meets = evaluate_secondary_limit(
                                lg.projected_secondary_numerator,
                                lg.projected_secondary_denominator,
                                pm_op,
                                agg.per_member_limit_pct,
                            )
                            if not meets:
                                reasons.append(
                                    f"per_market_secondary_limit_failed ({lg.ad_id}@{lg.scope_id}: {rate}% {pm_op} {agg.per_member_limit_pct}%)"
                                )
                else:
                    # Without explicit aggregate override, each leg must pass the request's secondary limit individually
                    rate, meets = evaluate_secondary_limit(
                        lg.projected_secondary_numerator,
                        lg.projected_secondary_denominator,
                        req.secondary_operator,
                        req.secondary_limit_pct,
                    )
                    if not meets:
                        reasons.append(
                            f"leg_individual_secondary_limit_failed ({lg.ad_id}@{lg.scope_id}: {rate}% {req.secondary_operator} {req.secondary_limit_pct}%)"
                        )

            leg_out_frac = Fraction(str(lg.projected_outcomes))
            if apply_floor:
                leg_out_frac = Fraction(math.floor(leg_out_frac), 1)
            tot_proj_out_frac += leg_out_frac

            if req.objective == "net_value":
                net_per_out = lg.net_per_outcome_cents
                if net_per_out is None:
                    net_per_out, ov_errs = _resolve_net_per_outcome_cents(lg.ad_id, lg.scope_id, constraints, bundle)
                    reasons.extend(ov_errs)
                if net_per_out is not None:
                    tot_net_frac += Fraction(net_per_out) * leg_out_frac - Fraction(lg.spend_cents)

        for sid, s_spend in scope_spend_in_bundle.items():
            sc = scope_map.get(sid)
            if sc is not None and sc.max_spend_cents is not None and s_spend > sc.max_spend_cents:
                reasons.append(f"bundle_scope_cap_exceeded ({sid}: {s_spend} > {sc.max_spend_cents})")
            for sc_c in constraints.scope_caps:
                if sid in sc_c.scope_ids and s_spend > sc_c.cap_cents:
                    reasons.append(f"bundle_scope_cap_exceeded ({sid}: {s_spend} > {sc_c.cap_cents})")

        for (ad_id, sid), p_spend in pair_spend_in_bundle.items():
            eff_cap = _effective_pair_cap_cents(
                ad_id,
                sid,
                scope_map,
                grouped.get((ad_id, sid), []),
                constraints,
                req.budget_cents,
            )
            if p_spend > eff_cap:
                reasons.append(f"bundle_leg_cap_exceeded ({ad_id}@{sid}: {p_spend} > {eff_cap})")

        if tot_sec_den <= 0:
            reasons.append("bundle_zero_projected_denominator")

        if req.objective == "cost_per_outcome" and tot_proj_out_frac <= 0:
            reasons.append("zero_projected_outcomes_cpa_undefined")

        if req.objective == "net_value" and not reasons and tot_net_frac <= 0:
            reasons.append("nonpositive_bundle_net_value")

        if reasons:
            excluded.append(
                ExcludedCandidate(
                    ad_id=bopt.legs[0].ad_id,
                    scope_id=bopt.legs[0].scope_id,
                    delivery_ids=sorted(set(source_dids)),
                    reasons=sorted(set(reasons)),
                )
            )
            continue

        agg_rate, _ = evaluate_secondary_limit(
            tot_sec_num,
            tot_sec_den,
            req.secondary_operator,
            req.secondary_limit_pct,
        )
        margin_pct = _compute_margin_pct(agg_rate, req.secondary_operator, req.secondary_limit_pct)
        disc_out_int = int(tot_proj_out_frac) if tot_proj_out_frac.denominator == 1 else None
        disc_net_int = (
            int(tot_net_frac)
            if req.objective == "net_value" and tot_net_frac.denominator == 1
            else None
        )

        options.append(
            CandidateOption(
                option_id=f"bundle:{bopt.bundle_id}",
                ad_id=bopt.legs[0].ad_id,
                scope_id=bopt.legs[0].scope_id,
                is_block=True,
                is_bundle=True,
                bundle_id=bopt.bundle_id,
                block_spend_cents=tot_spend,
                min_spend_cents=tot_spend,
                max_spend_cents=tot_spend,
                historical_spend_cents=tot_spend,
                historical_outcomes=int(math.floor(tot_proj_out_frac)),
                secondary_margin_pct=margin_pct,
                projected_outcomes_num=tot_proj_out_frac.numerator,
                projected_outcomes_den=tot_proj_out_frac.denominator,
                discrete_projected_outcomes=disc_out_int,
                discrete_net_value_cents=disc_net_int,
                projected_net_cents_num=tot_net_frac.numerator if req.objective == "net_value" else None,
                projected_net_cents_den=tot_net_frac.denominator if req.objective == "net_value" else 1,
                max_selections=bopt.max_selections,
                bundle_legs=list(bopt.legs),
                aggregate_sec_num=tot_sec_num,
                aggregate_sec_den=tot_sec_den,
                source_delivery_ids=sorted(set(source_dids)),
                mutual_exclusion_groups=mx_groups,
            )
        )

    return options, excluded


def _build_candidates(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
) -> tuple[list[CandidateOption], list[ExcludedCandidate], list[str]]:
    """Build eligible CandidateOptions and ExcludedCandidates from evidence & constraints."""
    req = bundle.request
    excluded: list[ExcludedCandidate] = []
    global_blockers: list[str] = []

    for u in constraints.unresolved:
        if u.blocks_rollout and u.provenance.applicable_scope in ("case", "shared_group"):
            global_blockers.append(f"unresolved_constraint:{u.constraint_type} ({u.reason})")

    grouped: dict[tuple[str, str], list[DeliveryEvaluation]] = defaultdict(list)
    for ev in bundle.deliveries:
        grouped[(ev.ad.ad_id, ev.scope.scope_id)].append(ev)

    blocks_by_pair: dict[tuple[str, str], list[BlockOfferConstraint]] = defaultdict(list)
    for blk in constraints.block_offers:
        blocks_by_pair[(blk.ad_id, blk.scope_id)].append(blk)

    options: list[CandidateOption] = []

    if constraints.bundle_options:
        b_opts, b_excl = _build_bundle_candidates(bundle, constraints, grouped)
        options.extend(b_opts)
        excluded.extend(b_excl)

    bundle_exclusive = constraints.bundle_mode_exclusive and bool(constraints.bundle_options)
    bundle_pairs = {
        (lg.ad_id, lg.scope_id)
        for bopt in constraints.bundle_options
        for lg in bopt.legs
    }

    for (ad_id, scope_id), evs in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][0])):
        dids = [e.delivery.delivery_id for e in evs]
        if bundle_exclusive or (ad_id, scope_id) in bundle_pairs:
            excluded.append(
                ExcludedCandidate(
                    ad_id=ad_id,
                    scope_id=scope_id,
                    delivery_ids=dids,
                    reasons=["superseded_by_fixed_bundle_options"],
                )
            )
            continue
        first = evs[0]
        reasons: list[str] = []

        # 1. Scope & Ad source eligibility
        if first.scope.is_peer_scope or first.ad.ad_source != "campaign":
            reasons.append("peer_delivery_not_rollout_eligible")
        if first.scope.eligible != 1:
            reasons.append(f"ineligible_scope ({scope_id})")

        # 2. Candidate-specific unresolved blockers
        for u in constraints.unresolved:
            if u.blocks_rollout and u.provenance.applicable_scope == f"{ad_id}@{scope_id}":
                reasons.append(f"unresolved_constraint:{u.constraint_type}")

        # 3. Visual prerequisite check (never default-approve)
        vis_err = _visual_approval_check(ad_id, scope_id, constraints)
        if vis_err:
            reasons.append(vis_err)

        # 4. Aggregate / pool multi-delivery if applicable
        pool_ok, h_spend, h_out, h_num, h_den, sec_rate, pool_errs = _aggregate_group_deliveries(evs, bundle)
        if not pool_ok:
            reasons.extend(pool_errs)

        # 5. Primary & secondary status check (single-delivery specifics)
        if len(evs) == 1:
            allowed_prim = ("confirmed", "partial_window") if constraints.allow_partial_window else ("confirmed",)
            net_value_awaiting_terms = (
                req.objective == "net_value"
                and req.outcome_value_cents is None
                and first.primary.status == "unavailable"
                and not first.primary.is_provisional
                and first.primary.qualifying_outcomes is not None
                and (
                    first.primary.authority != "partial_window"
                    or constraints.allow_partial_window
                )
            )
            if first.primary.status not in allowed_prim and not net_value_awaiting_terms:
                reasons.append(f"primary_status_{first.primary.status}")
            if first.secondary.status != "confirmed":
                reasons.append(f"secondary_status_{first.secondary.status}")
            elif first.secondary.meets_limit is False:
                reasons.append(
                    f"secondary_limit_failed ({first.secondary.value}% {req.secondary_operator} {req.secondary_limit_pct}%)"
                )
            sec_rate = first.secondary.value

        if h_out is not None and req.objective == "cost_per_outcome" and h_out == 0:
            reasons.append("zero_qualifying_outcomes_cpa_undefined")
        if h_spend <= 0:
            reasons.append("nonpositive_historical_spend")

        # 6. Minimum confirmed outcomes requirement
        for mc in constraints.min_confirmed_outcomes:
            applies_ad = not mc.ad_ids or ad_id in mc.ad_ids
            applies_sc = not mc.scope_ids or scope_id in mc.scope_ids
            if applies_ad and applies_sc and (h_out is None or h_out < mc.min_outcomes):
                reasons.append(f"below_min_confirmed_outcomes ({h_out} < {mc.min_outcomes})")

        # 7. Effective cap (never multiply by len(evs))
        eff_cap = compute_effective_max_spend_cents(first.scope, first.active_limit)
        for ac in constraints.ad_caps:
            if (not ac.ad_ids or ad_id in ac.ad_ids) and (not ac.scope_ids or scope_id in ac.scope_ids):
                eff_cap = ac.cap_cents if eff_cap is None else min(eff_cap, ac.cap_cents)
        for cap_c in constraints.capacity_constraints:
            if cap_c.ad_id == ad_id and cap_c.scope_id == scope_id:
                if cap_c.remaining_capacity == 0:
                    eff_cap = 0
                elif cap_c.unit_cost_cents is not None:
                    cap_limit_cents = cap_c.remaining_capacity * cap_c.unit_cost_cents
                    eff_cap = cap_limit_cents if eff_cap is None else min(eff_cap, cap_limit_cents)
        if eff_cap is not None:
            eff_cap = min(eff_cap, req.budget_cents)
        else:
            eff_cap = req.budget_cents
        if eff_cap <= 0:
            reasons.append("zero_effective_spend_cap")

        # 8. Efficiency-first threshold check if requested
        if (
            constraints.efficiency_policy == "efficiency_first_threshold"
            and constraints.max_cpa_cents is not None
            and h_out
            and h_out > 0
        ):
            if Fraction(h_spend, h_out) > Fraction(constraints.max_cpa_cents, 1):
                reasons.append("exceeds_max_cpa_threshold")

        # 9. Net value terms
        net_per_out: int | None = None
        if req.objective == "net_value":
            net_per_out, ov_errs = _resolve_net_per_outcome_cents(ad_id, scope_id, constraints, bundle)
            reasons.extend(ov_errs)

        if reasons:
            excluded.append(
                ExcludedCandidate(ad_id=ad_id, scope_id=scope_id, delivery_ids=dids, reasons=reasons)
            )
            continue

        assert h_out is not None and sec_rate is not None
        margin_pct = _compute_margin_pct(sec_rate, req.secondary_operator, req.secondary_limit_pct)

        min_alloc = 0
        for ma in constraints.min_allocations:
            if ma.ad_id in (ad_id, None) and ma.scope_id in (scope_id, None):
                min_alloc = max(min_alloc, ma.min_spend_cents)
        if min_alloc > eff_cap:
            excluded.append(
                ExcludedCandidate(
                    ad_id=ad_id,
                    scope_id=scope_id,
                    delivery_ids=dids,
                    reasons=[f"min_allocation_exceeds_cap ({min_alloc} > {eff_cap})"],
                )
            )
            continue

        # Mutual exclusion group membership
        mx_groups: list[str] = []
        for mx in constraints.mutual_exclusions:
            if (ad_id, scope_id) in mx.member_pairs:
                mx_groups.append(mx.group_id)

        pair_blocks = blocks_by_pair.get((ad_id, scope_id), [])
        if pair_blocks:
            for blk in pair_blocks:
                if blk.block_spend_cents > eff_cap:
                    excluded.append(
                        ExcludedCandidate(
                            ad_id=ad_id,
                            scope_id=scope_id,
                            delivery_ids=dids,
                            reasons=[f"block_spend_exceeds_cap ({blk.block_spend_cents} > {eff_cap})"],
                        )
                    )
                    continue
                b_groups = list(mx_groups)
                if blk.mutually_exclusive_group and blk.mutually_exclusive_group not in b_groups:
                    b_groups.append(blk.mutually_exclusive_group)
                for mx in constraints.mutual_exclusions:
                    if blk.block_id in mx.member_block_ids and mx.group_id not in b_groups:
                        b_groups.append(mx.group_id)

                if constraints.whole_outcome_floor:
                    disc_out = (blk.block_spend_cents * h_out) // h_spend
                    if disc_out <= 0:
                        excluded.append(
                            ExcludedCandidate(
                                ad_id=ad_id,
                                scope_id=scope_id,
                                delivery_ids=dids,
                                reasons=["projected_whole_outcomes_zero"],
                            )
                        )
                        continue
                else:
                    disc_out = None

                disc_net: int | None = None
                if req.objective == "net_value":
                    assert net_per_out is not None
                    if disc_out is not None:
                        disc_net = net_per_out * disc_out - blk.block_spend_cents
                        if disc_net <= 0:
                            excluded.append(
                                ExcludedCandidate(
                                    ad_id=ad_id,
                                    scope_id=scope_id,
                                    delivery_ids=dids,
                                    reasons=[f"nonpositive_block_net_value ({disc_net}c)"],
                                )
                            )
                            continue
                    else:
                        # Linear check: net_per_out * (B * h_out / h_spend) - B <= 0
                        if Fraction(net_per_out * h_out, h_spend) <= 1:
                            excluded.append(
                                ExcludedCandidate(
                                    ad_id=ad_id,
                                    scope_id=scope_id,
                                    delivery_ids=dids,
                                    reasons=["nonpositive_net_value_yield"],
                                )
                            )
                            continue

                options.append(
                    CandidateOption(
                        option_id=f"block:{blk.block_id}",
                        ad_id=ad_id,
                        scope_id=scope_id,
                        is_block=True,
                        block_id=blk.block_id,
                        block_spend_cents=blk.block_spend_cents,
                        min_spend_cents=blk.block_spend_cents,
                        max_spend_cents=blk.block_spend_cents,
                        historical_spend_cents=h_spend,
                        historical_outcomes=h_out,
                        secondary_margin_pct=margin_pct,
                        projected_outcomes_num=h_out,
                        projected_outcomes_den=h_spend,
                        net_per_outcome_cents=net_per_out,
                        discrete_projected_outcomes=disc_out,
                        discrete_net_value_cents=disc_net,
                        source_delivery_ids=dids,
                        mutual_exclusion_groups=b_groups,
                    )
                )
        else:
            if req.objective == "net_value":
                assert net_per_out is not None
                if Fraction(net_per_out * h_out, h_spend) <= 1:
                    excluded.append(
                        ExcludedCandidate(
                            ad_id=ad_id,
                            scope_id=scope_id,
                            delivery_ids=dids,
                            reasons=["nonpositive_net_value_yield"],
                        )
                    )
                    continue

            options.append(
                CandidateOption(
                    option_id=f"{ad_id}@{scope_id}",
                    ad_id=ad_id,
                    scope_id=scope_id,
                    is_block=False,
                    min_spend_cents=min_alloc,
                    max_spend_cents=eff_cap,
                    historical_spend_cents=h_spend,
                    historical_outcomes=h_out,
                    secondary_margin_pct=margin_pct,
                    projected_outcomes_num=h_out,
                    projected_outcomes_den=h_spend,
                    net_per_outcome_cents=net_per_out,
                    source_delivery_ids=dids,
                    mutual_exclusion_groups=mx_groups,
                )
            )

    return options, excluded, global_blockers


def _option_primary_coeff(opt: CandidateOption, objective: ObjectiveType, policy: str) -> Fraction:
    """Exact rational objective coefficient per unit decision variable (cents or binary block)."""
    if opt.is_bundle:
        assert opt.block_spend_cents is not None
        if objective == "net_value":
            if opt.projected_net_cents_num is not None:
                return Fraction(opt.projected_net_cents_num, opt.projected_net_cents_den * 100)
            if opt.discrete_net_value_cents is not None:
                return Fraction(opt.discrete_net_value_cents, 100)
        proj_out = Fraction(opt.projected_outcomes_num, opt.projected_outcomes_den)
        if opt.discrete_projected_outcomes is not None:
            return Fraction(opt.discrete_projected_outcomes, 1)
        return proj_out

    if opt.is_block:
        assert opt.block_spend_cents is not None
        if objective == "net_value":
            assert opt.net_per_outcome_cents is not None
            if opt.discrete_net_value_cents is not None:
                return Fraction(opt.discrete_net_value_cents, 100)  # USD
            return Fraction(opt.net_per_outcome_cents * opt.block_spend_cents * opt.historical_outcomes, opt.historical_spend_cents * 100) - Fraction(opt.block_spend_cents, 100)
        # cost_per_outcome / max_confirmed_outcomes
        if opt.discrete_projected_outcomes is not None:
            return Fraction(opt.discrete_projected_outcomes, 1)
        return Fraction(opt.block_spend_cents * opt.historical_outcomes, opt.historical_spend_cents)

    # Continuous allocation variable x_i in cents
    if objective == "net_value":
        assert opt.net_per_outcome_cents is not None
        # Net USD per cent spent: (net_per_out * h_out / h_spend - 1) / 100
        return (Fraction(opt.net_per_outcome_cents * opt.historical_outcomes, opt.historical_spend_cents) - 1) / 100
    if objective == "cost_per_outcome" and policy == "min_cpa_ranking":
        # Strictly prefers lower CPA even if spending less? No, still per-cent weight so higher efficiency wins first.
        return Fraction(opt.historical_outcomes, opt.historical_spend_cents)
    return Fraction(opt.historical_outcomes, opt.historical_spend_cents)


def _solve_milp_passes(
    options: list[CandidateOption],
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
    timeout_s: float = 5.0,
    milp_runner: Callable[..., object] = milp,
) -> tuple[SolverStatus, list[int], list[str], list[str]]:
    """Run sequential SciPy MILP passes without arbitrary epsilon weights."""
    n = len(options)
    # Variables:
    # - Option i: if is_block -> binary y_i in {0,1} (index i); else integer cents x_i (index i)
    # - Optional indicator z_i in {0,1} for continuous options with min_spend_cents > 0 or in mutual exclusion
    ind_indices: dict[int, int] = {}
    num_vars = n
    for i, opt in enumerate(options):
        if not opt.is_block and (opt.min_spend_cents > 0 or opt.mutual_exclusion_groups):
            ind_indices[i] = num_vars
            num_vars += 1

    integrality = np.ones(num_vars, dtype=int)
    lb = np.zeros(num_vars, dtype=float)
    ub = np.zeros(num_vars, dtype=float)

    for i, opt in enumerate(options):
        if opt.is_block:
            ub[i] = float(opt.max_selections)
        else:
            ub[i] = float(opt.max_spend_cents)
    for i, z_idx in ind_indices.items():
        ub[z_idx] = 1.0

    rows: list[np.ndarray] = []
    lhs_list: list[float] = []
    rhs_list: list[float] = []
    constraint_names: list[str] = []

    def add_row(coeffs: dict[int, float], low: float, high: float, name: str) -> None:
        r = np.zeros(num_vars, dtype=float)
        for idx, val in coeffs.items():
            r[idx] = val
        rows.append(r)
        lhs_list.append(low)
        rhs_list.append(high)
        constraint_names.append(name)

    def spend_coeff(i: int) -> float:
        return float(options[i].block_spend_cents) if options[i].is_block else 1.0

    def scope_spend_coeff(i: int, sid: str) -> float:
        opt = options[i]
        if opt.is_bundle:
            return float(sum(lg.spend_cents for lg in opt.bundle_legs if lg.scope_id == sid))
        return spend_coeff(i) if opt.scope_id == sid else 0.0

    def pair_spend_coeff(i: int, ad_id: str, sid: str) -> float:
        opt = options[i]
        if opt.is_bundle:
            return float(sum(lg.spend_cents for lg in opt.bundle_legs if lg.ad_id == ad_id and lg.scope_id == sid))
        return spend_coeff(i) if (opt.ad_id == ad_id and opt.scope_id == sid) else 0.0

    # 1. Total budget
    add_row({i: spend_coeff(i) for i in range(n)}, -np.inf, float(bundle.request.budget_cents), "budget_total")

    # 2. Scope caps (shared across ads in same scope_id, including multi-leg bundles)
    scope_cap_map: dict[str, int] = {}
    for sc in bundle.scopes:
        if sc.eligible == 1 and sc.max_spend_cents is not None:
            scope_cap_map[sc.scope_id] = sc.max_spend_cents
    for sc_c in constraints.scope_caps:
        for sid in sc_c.scope_ids:
            scope_cap_map[sid] = min(scope_cap_map[sid], sc_c.cap_cents) if sid in scope_cap_map else sc_c.cap_cents

    for sid, cap_c in sorted(scope_cap_map.items()):
        coeffs = {i: scope_spend_coeff(i, sid) for i in range(n)}
        coeffs = {i: v for i, v in coeffs.items() if v > 0}
        if coeffs:
            add_row(coeffs, -np.inf, float(cap_c), f"scope_cap:{sid}")

    # 2b. Per-(ad_id, scope_id) effective caps across all options/bundle legs
    scope_obj_map = {s.scope_id: s for s in bundle.scopes}
    grouped_evs: dict[tuple[str, str], list[DeliveryEvaluation]] = defaultdict(list)
    for ev in bundle.deliveries:
        grouped_evs[(ev.ad.ad_id, ev.scope.scope_id)].append(ev)
    all_pairs_seen: set[tuple[str, str]] = set()
    for opt in options:
        if opt.is_bundle:
            for lg in opt.bundle_legs:
                all_pairs_seen.add((lg.ad_id, lg.scope_id))
        else:
            all_pairs_seen.add((opt.ad_id, opt.scope_id))
    for ad_id, sid in sorted(all_pairs_seen):
        coeffs = {i: pair_spend_coeff(i, ad_id, sid) for i in range(n)}
        coeffs = {i: v for i, v in coeffs.items() if v > 0}
        if len(coeffs) > 1 or any(options[i].is_bundle for i in coeffs):
            p_cap = _effective_pair_cap_cents(
                ad_id,
                sid,
                scope_obj_map,
                grouped_evs.get((ad_id, sid), []),
                constraints,
                bundle.request.budget_cents,
            )
            add_row(coeffs, -np.inf, float(p_cap), f"pair_cap:{ad_id}@{sid}")

    # 3. Shared caps across ads/scopes (handling multi-leg bundles accurately per leg)
    for sh_idx, sh in enumerate(constraints.shared_caps):
        coeffs = {}
        for i, opt in enumerate(options):
            if opt.is_bundle:
                val = float(
                    sum(
                        lg.spend_cents
                        for lg in opt.bundle_legs
                        if (not sh.ad_ids or lg.ad_id in sh.ad_ids)
                        and (not sh.scope_ids or lg.scope_id in sh.scope_ids)
                    )
                )
            elif (not sh.ad_ids or opt.ad_id in sh.ad_ids) and (not sh.scope_ids or opt.scope_id in sh.scope_ids):
                val = spend_coeff(i)
            else:
                val = 0.0
            if val > 0:
                coeffs[i] = val
        if coeffs:
            add_row(coeffs, -np.inf, float(sh.cap_cents), f"shared_cap:{sh.provenance.source_id}:{sh_idx}")

    # 3b. Aggregate secondary metric linear inequality:
    # sum_i (p_den * N_i - p_num * D_i) * y_i <= 0 (for <=) or >= 0 (for >=)
    for agg_idx, agg in enumerate(constraints.aggregate_secondary_limits):
        p_frac = Fraction(agg.limit_pct) / 100
        p_num, p_den = p_frac.numerator, p_frac.denominator
        agg_coeffs: dict[int, float] = {}
        for i, opt in enumerate(options):
            if (
                opt.is_bundle
                and (agg.applies_to_all_bundles or opt.bundle_id in agg.permitted_bundle_ids)
                and opt.aggregate_sec_num is not None
                and opt.aggregate_sec_den is not None
            ):
                coeff_int = p_den * opt.aggregate_sec_num - p_num * opt.aggregate_sec_den
                if coeff_int != 0:
                    agg_coeffs[i] = float(coeff_int)
        if agg_coeffs:
            if agg.operator == "<=":
                add_row(agg_coeffs, -np.inf, 0.0, f"agg_secondary:{agg.limit_id}:{agg_idx}")
            else:
                add_row(agg_coeffs, 0.0, np.inf, f"agg_secondary:{agg.limit_id}:{agg_idx}")

    # 4. Continuous min_spend_cents / indicator linking
    for i, z_idx in ind_indices.items():
        opt = options[i]
        add_row({i: 1.0, z_idx: -float(opt.max_spend_cents)}, -np.inf, 0.0, f"ind_upper:{opt.option_id}")
        if opt.min_spend_cents > 0:
            add_row({i: 1.0, z_idx: -float(opt.min_spend_cents)}, 0.0, np.inf, f"ind_lower:{opt.option_id}")

    # 5. Mutual exclusion groups (and at most 1 option per (ad_id, scope_id) if multiple blocks exist)
    mx_members: dict[str, list[int]] = defaultdict(list)
    for i, opt in enumerate(options):
        for g in opt.mutual_exclusion_groups:
            var_i = i if opt.is_block else ind_indices[i]
            mx_members[g].append(var_i)
    max_sel_map = {mx.group_id: mx.max_selected for mx in constraints.mutual_exclusions}
    for g, vars_list in sorted(mx_members.items()):
        max_k = max_sel_map.get(g, 1)
        add_row({v: 1.0 for v in vars_list}, -np.inf, float(max_k), f"mutual_exclusion:{g}")

    # Primary objective coefficients (maximize -> negate for scipy milp which minimizes)
    c1_frac = [_option_primary_coeff(opt, bundle.request.objective, constraints.efficiency_policy) for opt in options]
    c1 = np.zeros(num_vars, dtype=float)
    for i, fval in enumerate(c1_frac):
        c1[i] = -float(fval)

    def run_pass(c_vec: np.ndarray, extra_rows: list[tuple[np.ndarray, float, float]]) -> object:
        all_rows = rows + [r for r, _, _ in extra_rows]
        all_lhs = lhs_list + [l for _, l, _ in extra_rows]
        all_rhs = rhs_list + [u for _, _, u in extra_rows]
        A = np.vstack(all_rows) if all_rows else np.zeros((0, num_vars))
        lc = LinearConstraint(A, np.array(all_lhs, dtype=float), np.array(all_rhs, dtype=float))
        return milp_runner(
            c=c_vec,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=lc,
            options={"time_limit": timeout_s, "mip_rel_gap": 0.0},
        )

    res1 = run_pass(c1, [])
    raw_status = int(getattr(res1, "status", 4))
    res1_x = getattr(res1, "x", None)

    if raw_status == 2:
        return "infeasible", [0] * n, [], []
    if raw_status == 1:
        if res1_x is not None:
            allocs = [int(round(res1_x[i])) * (options[i].block_spend_cents or 1 if options[i].is_block else 1) for i in range(n)]
            return "timed_out", allocs, [], ["Solver hit time limit; returned best incumbent without optimality proof."]
        return "timed_out", [0] * n, [], ["Solver timed out before finding a feasible solution."]
    if raw_status != 0 or res1_x is None:
        return "failed", [0] * n, [], [f"Solver failed (status={raw_status}): {getattr(res1, 'message', '')}"]

    best_x = res1_x
    tie_notes: list[str] = []

    def exact_z1(x_vec) -> Fraction:
        return sum((c1_frac[i] * int(round(float(x_vec[i]))) for i in range(n)), Fraction(0, 1))

    def exact_z2(x_vec) -> Fraction:
        return sum(
            (Fraction(options[i].secondary_margin_pct) * (options[i].block_spend_cents if options[i].is_block else 1) * int(round(float(x_vec[i]))) / 100
             for i in range(n)),
            Fraction(0, 1),
        )

    if n > 1:
        z1_exact_ref = exact_z1(best_x)
        z1_opt = float(np.dot(-c1, best_x))
        tol1 = max(1e-11, abs(z1_opt) * 1e-11)
        extra: list[tuple[np.ndarray, float, float]] = [(-c1, z1_opt - tol1, np.inf)]

        # Pass 2: maximize spend-weighted secondary safety margin (positive margin = safer)
        c2 = np.zeros(num_vars, dtype=float)
        for i, opt in enumerate(options):
            c2[i] = -float(opt.secondary_margin_pct) * spend_coeff(i) / 100.0
        res2 = run_pass(c2, extra)
        if int(getattr(res2, "status", 4)) == 0 and getattr(res2, "x", None) is not None:
            cand2 = res2.x  # type: ignore[assignment]
            if exact_z1(cand2) >= z1_exact_ref:
                best_x = cand2
                z2_exact_ref = exact_z2(best_x)
                z2_opt = float(np.dot(-c2, best_x))
                tol2 = max(1e-11, abs(z2_opt) * 1e-11)
                extra.append((-c2, z2_opt - tol2, np.inf))
                tie_notes.append("Pass 2 sequential tie-break maximized secondary safety margin.")

                # Pass 3: deterministic tie-break (higher historical outcomes, then index order)
                c3 = np.zeros(num_vars, dtype=float)
                for i, opt in enumerate(options):
                    weight = float(opt.historical_outcomes) + (n - i) / float(n + 1)
                    c3[i] = -weight * spend_coeff(i) / 100.0
                res3 = run_pass(c3, extra)
                if int(getattr(res3, "status", 4)) == 0 and getattr(res3, "x", None) is not None:
                    cand3 = res3.x  # type: ignore[assignment]
                    if exact_z1(cand3) >= z1_exact_ref and exact_z2(cand3) >= z2_exact_ref:
                        best_x = cand3
                        tie_notes.append("Pass 3 deterministic tie-break applied (historical outcomes, then placement order).")
                    else:
                        tie_notes.append("Pass 3 skipped to protect exact Pass 1/2 optimum.")
            else:
                tie_notes.append("Pass 2 skipped to protect exact Pass 1 primary optimum.")

    alloc_cents: list[int] = []
    for i, opt in enumerate(options):
        val = int(round(float(best_x[i])))
        if opt.is_block:
            assert opt.block_spend_cents is not None
            alloc_cents.append(opt.block_spend_cents if val >= 1 else 0)
        else:
            alloc_cents.append(max(0, val))

    # Identify binding constraints on verified allocation
    binding: list[str] = []
    total_alloc = sum(alloc_cents)
    if total_alloc == bundle.request.budget_cents:
        binding.append(f"budget_total ({cents_to_decimal(bundle.request.budget_cents)} USD)")
    for sid, cap_c in sorted(scope_cap_map.items()):
        s_sum = int(sum(round(float(best_x[i])) * scope_spend_coeff(i, sid) for i in range(n)))
        if s_sum == cap_c and s_sum > 0:
            binding.append(f"scope_cap:{sid} ({cents_to_decimal(cap_c)} USD)")
    for i, opt in enumerate(options):
        if alloc_cents[i] == opt.max_spend_cents and alloc_cents[i] > 0:
            binding.append(f"option_cap:{opt.option_id} ({cents_to_decimal(opt.max_spend_cents)} USD)")
    for sh in constraints.shared_caps:
        sh_sum = 0
        for i, opt in enumerate(options):
            if alloc_cents[i] <= 0:
                continue
            if opt.is_bundle:
                sh_sum += sum(
                    lg.spend_cents
                    for lg in opt.bundle_legs
                    if (not sh.ad_ids or lg.ad_id in sh.ad_ids)
                    and (not sh.scope_ids or lg.scope_id in sh.scope_ids)
                )
            elif (not sh.ad_ids or opt.ad_id in sh.ad_ids) and (not sh.scope_ids or opt.scope_id in sh.scope_ids):
                sh_sum += alloc_cents[i]
        if sh_sum == sh.cap_cents and sh_sum > 0:
            binding.append(f"shared_cap:{sh.provenance.source_id} ({cents_to_decimal(sh.cap_cents)} USD)")
    for agg in constraints.aggregate_secondary_limits:
        sel_opts = [
            opt
            for i, opt in enumerate(options)
            if alloc_cents[i] > 0
            and opt.is_bundle
            and (agg.applies_to_all_bundles or opt.bundle_id in agg.permitted_bundle_ids)
        ]
        if sel_opts:
            tot_n = sum(o.aggregate_sec_num or 0 for o in sel_opts)
            tot_d = sum(o.aggregate_sec_den or 0 for o in sel_opts)
            if tot_d > 0 and Decimal(tot_n * 100) == agg.limit_pct * Decimal(tot_d):
                binding.append(f"agg_secondary:{agg.limit_id} ({tot_n}/{tot_d} = {agg.limit_pct}%)")

    return "optimal", alloc_cents, binding, tie_notes


def verify_allocation_plan(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
    result: OptimizationResult,
    options_by_id: dict[str, CandidateOption] | None = None,
) -> VerificationReport:
    """Independently verify exact cent feasibility, eligibility, caps, dates, and objective."""
    violations: list[str] = []
    req = bundle.request

    # 1. Budget reconciliation in exact integer cents
    if result.budget_cents != req.budget_cents:
        violations.append(f"budget_mismatch ({result.budget_cents} != {req.budget_cents})")
    alloc_sum = sum(a.allocation_cents for a in result.allocations)
    if alloc_sum != result.total_allocated_cents:
        violations.append(f"total_allocated_mismatch ({alloc_sum} != {result.total_allocated_cents})")
    if alloc_sum + result.unallocated_budget_cents != req.budget_cents:
        violations.append(
            f"budget_reconciliation_failed ({alloc_sum} + {result.unallocated_budget_cents} != {req.budget_cents})"
        )
    if alloc_sum > req.budget_cents:
        violations.append(f"budget_exceeded ({alloc_sum} > {req.budget_cents})")

    for a in result.allocations:
        if a.allocation_cents < 0:
            violations.append(f"negative_allocation ({a.ad_variant_id}@{a.scope_id}: {a.allocation_cents})")
        if cents_to_decimal(a.allocation_cents) != a.allocation_usd:
            violations.append(f"usd_cent_mismatch ({a.allocation_cents}c vs {a.allocation_usd})")

    # 2. Index raw case evidence independently
    ev_by_pair: dict[tuple[str, str], list[DeliveryEvaluation]] = defaultdict(list)
    for ev in bundle.deliveries:
        ev_by_pair[(ev.ad.ad_id, ev.scope.scope_id)].append(ev)

    scope_map = {s.scope_id: s for s in bundle.scopes}
    scope_caps: dict[str, int] = {
        s.scope_id: s.max_spend_cents
        for s in bundle.scopes
        if s.eligible == 1 and s.max_spend_cents is not None
    }
    for sc in constraints.scope_caps:
        for sid in sc.scope_ids:
            scope_caps[sid] = min(scope_caps[sid], sc.cap_cents) if sid in scope_caps else sc.cap_cents

    # 3. Check each funded allocation independently
    for u in constraints.unresolved:
        if u.blocks_rollout and u.provenance.applicable_scope in ("case", "shared_group") and any(a.allocation_cents > 0 for a in result.allocations):
            violations.append(f"allocated_despite_global_unresolved_constraint ({u.constraint_type})")

    spend_by_scope: dict[str, int] = defaultdict(int)
    spend_by_pair: dict[tuple[str, str], int] = defaultdict(int)
    active_pairs: set[tuple[str, str]] = set()
    active_blocks: set[str] = set()
    active_bundles: dict[str, list[AllocationItem]] = defaultdict(list)
    ad_map = {a.ad_id: a for a in bundle.campaign_ads}
    for ev in bundle.deliveries:
        ad_map.setdefault(ev.ad.ad_id, ev.ad)
    bundle_opt_map = {b.bundle_id: b for b in constraints.bundle_options}

    if constraints.bundle_mode_exclusive and constraints.bundle_options:
        for a in result.allocations:
            if a.allocation_cents > 0 and not a.bundle_id:
                violations.append(f"non_bundle_allocation_in_bundle_exclusive_mode ({a.ad_variant_id}@{a.scope_id})")

    for a in result.allocations:
        if a.allocation_cents == 0:
            continue
        pair = (a.ad_variant_id, a.scope_id)
        active_pairs.add(pair)
        spend_by_scope[a.scope_id] += a.allocation_cents
        spend_by_pair[pair] += a.allocation_cents

        sc = scope_map.get(a.scope_id)
        if sc is None or sc.eligible != 1 or sc.is_peer_scope:
            violations.append(f"ineligible_scope_allocated ({a.scope_id})")

        evs = ev_by_pair.get(pair, [])
        if a.bundle_id is not None:
            active_bundles[a.bundle_id].append(a)
            ad_obj = ad_map.get(a.ad_variant_id)
            if ad_obj is None or ad_obj.ad_source != "campaign":
                violations.append(f"ineligible_or_peer_ad_in_bundle ({a.ad_variant_id})")
        elif not evs:
            violations.append(f"no_delivery_evidence_for_allocation ({pair})")
        else:
            first = evs[0]
            if first.ad.ad_source != "campaign":
                violations.append(f"peer_ad_allocated ({a.ad_variant_id})")
            if first.active_limit is not None:
                if first.active_limit.effective_on > req.as_of or first.active_limit.reported_on > req.as_of:
                    violations.append(f"future_limit_used ({first.active_limit.limit_id})")
                if first.active_limit.remaining_capacity == 0:
                    violations.append(f"zero_remaining_capacity_allocated ({pair})")
                if first.active_limit.max_spend_cents is not None and a.allocation_cents > first.active_limit.max_spend_cents:
                    violations.append(
                        f"ad_limit_exceeded ({pair}: {a.allocation_cents} > {first.active_limit.max_spend_cents})"
                    )
            for ac in constraints.ad_caps:
                if (not ac.ad_ids or a.ad_variant_id in ac.ad_ids) and (not ac.scope_ids or a.scope_id in ac.scope_ids):
                    if a.allocation_cents > ac.cap_cents:
                        violations.append(f"ad_cap_exceeded ({pair}: {a.allocation_cents} > {ac.cap_cents})")
            pool_ok, h_spend, h_out, _, _, sec_rate, _ = _aggregate_group_deliveries(evs, bundle)
            if not pool_ok or h_out is None or sec_rate is None:
                violations.append(f"unsettled_or_failing_evidence_allocated ({pair})")
            elif req.objective == "cost_per_outcome" and h_out == 0:
                violations.append(f"zero_outcome_cpa_allocated ({pair})")

            for mc in constraints.min_confirmed_outcomes:
                if (not mc.ad_ids or a.ad_variant_id in mc.ad_ids) and (not mc.scope_ids or a.scope_id in mc.scope_ids):
                    if h_out is None or h_out < mc.min_outcomes:
                        violations.append(f"min_confirmed_outcomes_violated ({pair})")

        vis_err = _visual_approval_check(a.ad_variant_id, a.scope_id, constraints)
        if vis_err:
            violations.append(f"unapproved_visual_allocated ({pair}: {vis_err})")

        for ma in constraints.min_allocations:
            if ma.ad_id in (a.ad_variant_id, None) and ma.scope_id in (a.scope_id, None):
                if a.allocation_cents < ma.min_spend_cents:
                    violations.append(f"min_allocation_violated ({pair}: {a.allocation_cents} < {ma.min_spend_cents})")

        if a.is_block and a.block_id:
            active_blocks.add(a.block_id)
            blk = next((b for b in constraints.block_offers if b.block_id == a.block_id), None)
            if blk is None:
                violations.append(f"unknown_block_allocated ({a.block_id})")
            elif a.allocation_cents != blk.block_spend_cents:
                violations.append(
                    f"indivisible_block_amount_mismatch ({a.block_id}: {a.allocation_cents} != {blk.block_spend_cents})"
                )

    # Verify per-pair aggregate spend caps across all options/bundle legs
    for (ad_id, sid), p_spend in spend_by_pair.items():
        eff_cap = _effective_pair_cap_cents(
            ad_id, sid, scope_map, ev_by_pair.get((ad_id, sid), []), constraints, req.budget_cents
        )
        if p_spend > eff_cap:
            violations.append(f"pair_cap_exceeded ({ad_id}@{sid}: {p_spend} > {eff_cap})")

    # Verify bundle completeness, individual/per-leg secondary limits, and aggregate secondary limits
    for bid, leg_items in active_bundles.items():
        bopt = bundle_opt_map.get(bid)
        if bopt is None:
            violations.append(f"unknown_bundle_allocated ({bid})")
            continue
        expected_legs = sorted((lg.ad_id, lg.scope_id, lg.spend_cents) for lg in bopt.legs)
        actual_legs = sorted((it.ad_variant_id, it.scope_id, it.allocation_cents) for it in leg_items)
        if expected_legs != actual_legs:
            violations.append(f"incomplete_or_prorated_bundle ({bid}: expected {expected_legs}, got {actual_legs})")

        matching_aggs = [
            agg
            for agg in constraints.aggregate_secondary_limits
            if agg.applies_to_all_bundles or bid in agg.permitted_bundle_ids
        ]
        allow_override = any(agg.allow_individual_threshold_override for agg in matching_aggs)
        for lg in bopt.legs:
            if lg.projected_secondary_denominator is None or lg.projected_secondary_denominator <= 0 or lg.projected_secondary_numerator is None:
                violations.append(f"bundle_zero_or_missing_denominator ({bid}:{lg.ad_id}@{lg.scope_id})")
                continue
            if allow_override:
                for agg in matching_aggs:
                    if agg.per_member_limit_pct is not None:
                        pm_op = agg.per_member_operator or agg.operator
                        _, ok = evaluate_secondary_limit(
                            lg.projected_secondary_numerator,
                            lg.projected_secondary_denominator,
                            pm_op,
                            agg.per_member_limit_pct,
                        )
                        if not ok:
                            violations.append(f"bundle_per_member_secondary_violated ({bid}:{lg.ad_id}@{lg.scope_id})")
            else:
                _, ok = evaluate_secondary_limit(
                    lg.projected_secondary_numerator,
                    lg.projected_secondary_denominator,
                    req.secondary_operator,
                    req.secondary_limit_pct,
                )
                if not ok:
                    violations.append(f"bundle_individual_secondary_violated ({bid}:{lg.ad_id}@{lg.scope_id})")

    for agg in constraints.aggregate_secondary_limits:
        sel_bids = [
            bid
            for bid in active_bundles
            if bid in bundle_opt_map and (agg.applies_to_all_bundles or bid in agg.permitted_bundle_ids)
        ]
        if not sel_bids:
            continue
        tot_n = sum(lg.projected_secondary_numerator or 0 for bid in sel_bids for lg in bundle_opt_map[bid].legs)
        tot_d = sum(lg.projected_secondary_denominator or 0 for bid in sel_bids for lg in bundle_opt_map[bid].legs)
        if tot_d <= 0:
            violations.append(f"aggregate_secondary_zero_denominator ({agg.limit_id})")
        else:
            _, ok = evaluate_secondary_limit(tot_n, tot_d, agg.operator, agg.limit_pct)
            if not ok:
                violations.append(
                    f"aggregate_secondary_limit_violated ({agg.limit_id}: {tot_n}/{tot_d} fails {agg.operator} {agg.limit_pct}%)"
                )

    # Check if block-constrained pairs got partial non-block amounts
    block_pairs = {(b.ad_id, b.scope_id) for b in constraints.block_offers}
    for a in result.allocations:
        if (a.ad_variant_id, a.scope_id) in block_pairs and not a.is_block and a.allocation_cents > 0:
            violations.append(f"partial_spend_on_block_only_pair ({a.ad_variant_id}@{a.scope_id})")

    # 4. Aggregate scope caps, shared caps, capacity caps, mutual exclusions
    for sid, s_spend in spend_by_scope.items():
        if sid in scope_caps and s_spend > scope_caps[sid]:
            violations.append(f"scope_cap_exceeded ({sid}: {s_spend} > {scope_caps[sid]})")

    for sh in constraints.shared_caps:
        if (sh.provenance.effective_on and sh.provenance.effective_on > req.as_of) or (
            sh.provenance.reported_on and sh.provenance.reported_on > req.as_of
        ):
            violations.append(f"future_shared_cap_applied ({sh.provenance.source_id})")
        sh_spend = sum(
            a.allocation_cents
            for a in result.allocations
            if (not sh.ad_ids or a.ad_variant_id in sh.ad_ids)
            and (not sh.scope_ids or a.scope_id in sh.scope_ids)
        )
        if sh_spend > sh.cap_cents:
            violations.append(f"shared_cap_exceeded ({sh.provenance.source_id}: {sh_spend} > {sh.cap_cents})")

    for cap_c in constraints.capacity_constraints:
        pair = (cap_c.ad_id, cap_c.scope_id)
        if pair in spend_by_pair:
            if cap_c.remaining_capacity == 0:
                violations.append(f"capacity_exhausted_allocated ({pair})")
            elif cap_c.unit_cost_cents is not None and spend_by_pair[pair] > cap_c.remaining_capacity * cap_c.unit_cost_cents:
                violations.append(f"capacity_limit_exceeded ({pair})")

    for mx in constraints.mutual_exclusions:
        cnt = 0
        for p in mx.member_pairs:
            if p in active_pairs:
                cnt += 1
        for bid in mx.member_block_ids:
            if bid in active_blocks:
                cnt += 1
        for bun_id in mx.member_bundle_ids:
            if bun_id in active_bundles:
                cnt += 1
        if cnt > mx.max_selected:
            violations.append(f"mutual_exclusion_violated ({mx.group_id}: {cnt} > {mx.max_selected})")

    # 5. Recompute exact objective arithmetic (counting multi-leg bundles once per bundle option)
    recomputed_str: str | None = None
    if options_by_id is not None and result.allocations:
        obj_frac = Fraction(0, 1)
        seen_bundle_opts: set[str] = set()
        for a in result.allocations:
            opt = options_by_id.get(a.option_id)
            if opt is not None:
                if opt.is_bundle:
                    if opt.option_id in seen_bundle_opts:
                        continue
                    seen_bundle_opts.add(opt.option_id)
                c_frac = _option_primary_coeff(opt, req.objective, constraints.efficiency_policy)
                var_val = 1 if opt.is_block else a.allocation_cents
                obj_frac += c_frac * var_val
                if req.objective == "net_value" and c_frac <= 0:
                    violations.append(f"nonpositive_net_value_funded ({a.option_id})")
        recomputed_str = str(Decimal(obj_frac.numerator) / Decimal(obj_frac.denominator))

    return VerificationReport(
        passed=len(violations) == 0,
        violations=violations,
        checked_budget_reconciliation=True,
        checked_caps_and_blocks=True,
        checked_eligibility_and_dates=True,
        recomputed_objective_exact=recomputed_str,
    )


def optimize_plan(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
    timeout_s: float = 5.0,
    milp_runner: Callable[..., object] = milp,
) -> OptimizationResult:
    """Solve constrained integer-cent allocation and run independent post-solve verification."""
    req = bundle.request
    options, excluded, global_blockers = _build_candidates(bundle, constraints)

    obj_note = (
        "Maximized supported projected outcomes under available budget (note: differs from nonlinear minimum aggregate CPA)."
        if req.objective == "cost_per_outcome" and constraints.efficiency_policy == "max_outcomes_under_budget"
        else f"Objective={req.objective}, policy={constraints.efficiency_policy}."
    )

    if global_blockers:
        res = OptimizationResult(
            case_id=req.case_id,
            objective=req.objective,
            objective_note=obj_note,
            solver_status="blocked",
            proven_optimal=False,
            objective_value=None,
            budget_cents=req.budget_cents,
            total_allocated_cents=0,
            unallocated_budget_cents=req.budget_cents,
            unallocated_budget_usd=cents_to_decimal(req.budget_cents),
            allocations=[],
            excluded_candidates=excluded,
            binding_constraints=global_blockers,
            provenance_refs=constraints.all_provenance,
        )
        res.verification = verify_allocation_plan(bundle, constraints, res, {})
        return res

    if not options or req.budget_cents == 0:
        res = OptimizationResult(
            case_id=req.case_id,
            objective=req.objective,
            objective_note=obj_note,
            solver_status="optimal",
            proven_optimal=True,
            objective_value=Decimal("0"),
            budget_cents=req.budget_cents,
            total_allocated_cents=0,
            unallocated_budget_cents=req.budget_cents,
            unallocated_budget_usd=cents_to_decimal(req.budget_cents),
            allocations=[],
            excluded_candidates=excluded,
            binding_constraints=["zero_budget_or_no_eligible_candidates"],
            provenance_refs=constraints.all_provenance,
        )
        res.verification = verify_allocation_plan(bundle, constraints, res, {})
        return res

    status, alloc_cents, binding, tie_notes = _solve_milp_passes(
        options, bundle, constraints, timeout_s=timeout_s, milp_runner=milp_runner
    )

    alloc_items: list[AllocationItem] = []
    obj_frac = Fraction(0, 1)
    selected_bundles: list[CandidateOption] = []
    for i, cents in enumerate(alloc_cents):
        if cents > 0:
            opt = options[i]
            if opt.is_bundle:
                selected_bundles.append(opt)
                for lg in opt.bundle_legs:
                    alloc_items.append(
                        AllocationItem(
                            ad_variant_id=lg.ad_id,
                            scope_id=lg.scope_id,
                            allocation_cents=lg.spend_cents,
                            allocation_usd=cents_to_decimal(lg.spend_cents),
                            option_id=opt.option_id,
                            is_block=True,
                            bundle_id=opt.bundle_id,
                        )
                    )
            else:
                alloc_items.append(
                    AllocationItem(
                        ad_variant_id=opt.ad_id,
                        scope_id=opt.scope_id,
                        allocation_cents=cents,
                        allocation_usd=cents_to_decimal(cents),
                        option_id=opt.option_id,
                        is_block=opt.is_block,
                        block_id=opt.block_id,
                    )
                )
            c_frac = _option_primary_coeff(opt, req.objective, constraints.efficiency_policy)
            var_val = 1 if opt.is_block else cents
            obj_frac += c_frac * var_val

    agg_checks: list[AggregateSecondaryCheck] = []
    for agg in constraints.aggregate_secondary_limits:
        matched_sel = [
            o
            for o in selected_bundles
            if o.bundle_id and (agg.applies_to_all_bundles or o.bundle_id in agg.permitted_bundle_ids)
        ]
        tot_n = sum(o.aggregate_sec_num or 0 for o in matched_sel)
        tot_d = sum(o.aggregate_sec_den or 0 for o in matched_sel)
        if tot_d > 0:
            agg_rate, agg_meets = evaluate_secondary_limit(tot_n, tot_d, agg.operator, agg.limit_pct)
        else:
            agg_rate, agg_meets = None, None
        agg_checks.append(
            AggregateSecondaryCheck(
                limit_id=agg.limit_id,
                selected_bundle_ids=[o.bundle_id for o in matched_sel if o.bundle_id],
                total_numerator=tot_n,
                total_denominator=tot_d,
                aggregate_rate_pct=agg_rate,
                operator=agg.operator,
                limit_pct=agg.limit_pct,
                meets_limit=agg_meets,
                total_projected_outcomes=sum(o.historical_outcomes for o in matched_sel),
                total_spend_cents=sum(o.block_spend_cents or 0 for o in matched_sel),
            )
        )

    tot_alloc = sum(a.allocation_cents for a in alloc_items)
    unalloc = req.budget_cents - tot_alloc
    obj_dec = (
        (Decimal(obj_frac.numerator) / Decimal(obj_frac.denominator))
        if status in ("optimal", "timed_out", "feasible_not_proven_optimal")
        else None
    )

    res = OptimizationResult(
        case_id=req.case_id,
        objective=req.objective,
        objective_note=obj_note,
        solver_status=status,
        proven_optimal=(status == "optimal"),
        objective_value=obj_dec,
        budget_cents=req.budget_cents,
        total_allocated_cents=tot_alloc,
        unallocated_budget_cents=unalloc,
        unallocated_budget_usd=cents_to_decimal(unalloc),
        allocations=alloc_items,
        aggregate_secondary_checks=agg_checks,
        excluded_candidates=excluded,
        binding_constraints=binding,
        provenance_refs=constraints.all_provenance,
        tie_break_notes=tie_notes,
    )
    opt_map = {opt.option_id: opt for opt in options}
    res.verification = verify_allocation_plan(bundle, constraints, res, opt_map)
    if not res.verification.passed:
        res.solver_status = "failed"
        res.proven_optimal = False
    return res


def enumerate_discrete_optimum(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
) -> tuple[Fraction | None, list[AllocationItem]]:
    """Independent brute-force enumerator for small discrete block instances (|options| <= 12)."""
    options, _, global_blockers = _build_candidates(bundle, constraints)
    if global_blockers or not options:
        return Fraction(0, 1), []
    if len(options) > 12 or not all(o.is_block for o in options):
        raise ValueError("Discrete enumeration is restricted to <= 12 block-only options.")

    best_obj: Fraction | None = None
    best_allocs: list[AllocationItem] = []

    for bits in itertools.product([0, 1], repeat=len(options)):
        alloc_items: list[AllocationItem] = []
        tot_spend = 0
        for i, b in enumerate(bits):
            if b:
                opt = options[i]
                assert opt.block_spend_cents is not None
                tot_spend += opt.block_spend_cents
                if opt.is_bundle:
                    for lg in opt.bundle_legs:
                        alloc_items.append(
                            AllocationItem(
                                ad_variant_id=lg.ad_id,
                                scope_id=lg.scope_id,
                                allocation_cents=lg.spend_cents,
                                allocation_usd=cents_to_decimal(lg.spend_cents),
                                option_id=opt.option_id,
                                is_block=True,
                                bundle_id=opt.bundle_id,
                            )
                        )
                else:
                    alloc_items.append(
                        AllocationItem(
                            ad_variant_id=opt.ad_id,
                            scope_id=opt.scope_id,
                            allocation_cents=opt.block_spend_cents,
                            allocation_usd=cents_to_decimal(opt.block_spend_cents),
                            option_id=opt.option_id,
                            is_block=True,
                            block_id=opt.block_id,
                        )
                    )
        if tot_spend > bundle.request.budget_cents:
            continue

        cand = OptimizationResult(
            case_id=bundle.request.case_id,
            objective=bundle.request.objective,
            objective_note="discrete_enumeration",
            solver_status="optimal",
            proven_optimal=True,
            budget_cents=bundle.request.budget_cents,
            total_allocated_cents=tot_spend,
            unallocated_budget_cents=bundle.request.budget_cents - tot_spend,
            unallocated_budget_usd=cents_to_decimal(bundle.request.budget_cents - tot_spend),
            allocations=alloc_items,
        )
        opt_map = {o.option_id: o for o in options}
        ver = verify_allocation_plan(bundle, constraints, cand, opt_map)
        if not ver.passed:
            continue

        obj = Fraction(0, 1)
        for i, b in enumerate(bits):
            if b:
                obj += _option_primary_coeff(options[i], bundle.request.objective, constraints.efficiency_policy)
        if best_obj is None or obj > best_obj:
            best_obj = obj
            best_allocs = alloc_items

    return best_obj, best_allocs


def compute_test_feasibility(
    spec: TestSpecConstraint,
    available_for_test_cents: int,
    as_of: str,
) -> TestFeasibilityResult:
    """Compute test cost, recipient capacity, and timing feasibility from remaining rollout budget."""
    estimated_cost = spec.num_arms * spec.media_floor_per_arm_cents + spec.setup_fee_cents
    surplus_or_shortfall = available_for_test_cents - estimated_cost
    fits_budget = available_for_test_cents >= estimated_cost
    affordable_per_arm = max(0, (available_for_test_cents - spec.setup_fee_cents) // spec.num_arms)

    notes: list[str] = []
    meets_recipients: bool | None = None
    if spec.min_recipients_per_arm is not None and spec.total_available_per_arm is not None:
        meets_recipients = spec.total_available_per_arm >= spec.min_recipients_per_arm
        if not meets_recipients:
            notes.append(
                f"Insufficient recipients per arm ({spec.total_available_per_arm} < {spec.min_recipients_per_arm})."
            )

    delivery_days: int | None = spec.delivery_days_override
    if delivery_days is None and spec.min_recipients_per_arm is not None and spec.daily_capacity_per_arm is not None:
        delivery_days = ceil(spec.min_recipients_per_arm / spec.daily_capacity_per_arm)

    earliest_start = spec.slot_date if (spec.slot_date and spec.slot_date >= as_of) else as_of
    projected_result_date: str | None = None
    fits_deadline: bool | None = None

    if delivery_days is not None:
        start_d = date.fromisoformat(earliest_start)
        total_days = delivery_days + spec.review_lag_days + (0 if spec.start_date_is_day_zero else 1)
        res_d = start_d + timedelta(days=total_days)
        projected_result_date = res_d.isoformat()
        if spec.result_deadline:
            fits_deadline = projected_result_date <= spec.result_deadline
            if not fits_deadline:
                notes.append(
                    f"Result date {projected_result_date} misses deadline {spec.result_deadline}."
                )

    return TestFeasibilityResult(
        target_scope_id=spec.target_scope_id,
        target_region=spec.target_region,
        num_arms=spec.num_arms,
        media_floor_per_arm_cents=spec.media_floor_per_arm_cents,
        setup_fee_cents=spec.setup_fee_cents,
        estimated_cost_cents=estimated_cost,
        available_for_test_cents=available_for_test_cents,
        surplus_or_shortfall_cents=surplus_or_shortfall,
        affordable_per_arm_cents=affordable_per_arm,
        fits_budget=fits_budget,
        min_recipients_per_arm=spec.min_recipients_per_arm,
        total_available_per_arm=spec.total_available_per_arm,
        meets_recipient_requirement=meets_recipients,
        delivery_days=delivery_days,
        review_lag_days=spec.review_lag_days,
        earliest_start_date=earliest_start,
        projected_result_date=projected_result_date,
        result_deadline=spec.result_deadline,
        fits_deadline=fits_deadline,
        notes=notes,
        provenance=spec.provenance,
    )
