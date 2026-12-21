"""Typed operational/financial constraints, LLM extraction interface, and deterministic grounding."""

from __future__ import annotations

import math
import re
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, Field, ValidationError

from .schemas import (
    CaseEvidenceBundle,
    ConstraintProvenance,
    SecondaryOperator,
    cents_to_decimal,
    usd_to_cents,
)


class ExtendedProvenance(ConstraintProvenance):
    """Constraint provenance extended with temporal applicability."""

    effective_on: str | None = None
    reported_on: str | None = None


class SpendCapConstraint(BaseModel):
    """Individual scope/ad cap or shared cross-ad/cross-scope cap."""

    cap_kind: Literal["scope", "ad", "shared"]
    cap_cents: int = Field(ge=0)
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    provenance: ExtendedProvenance


class BlockOfferConstraint(BaseModel):
    """Indivisible fixed-spend booking block."""

    block_id: str
    ad_id: str
    scope_id: str
    block_spend_cents: int = Field(gt=0)
    mutually_exclusive_group: str | None = None
    provenance: ExtendedProvenance


class MutualExclusionConstraint(BaseModel):
    """At-most-one (or bounded k) mutually exclusive booking group."""

    group_id: str
    member_pairs: list[tuple[str, str]] = Field(default_factory=list)  # (ad_id, scope_id)
    member_block_ids: list[str] = Field(default_factory=list)
    member_bundle_ids: list[str] = Field(default_factory=list)
    max_selected: int = Field(default=1, ge=1)
    provenance: ExtendedProvenance


class BundleLegConstraint(BaseModel):
    """Single fixed (ad_id, scope_id) placement leg within a booking option or bundle."""

    ad_id: str
    scope_id: str
    spend_cents: int = Field(gt=0)
    projected_outcomes: Decimal = Field(ge=Decimal("0"))
    projected_secondary_numerator: int | None = Field(default=None, ge=0)
    projected_secondary_denominator: int | None = Field(default=None, ge=0)
    net_per_outcome_cents: int | None = None


class BundleOptionConstraint(BaseModel):
    """Fixed non-proratable single-market or multi-market bundle booking option."""

    bundle_id: str
    label: str = ""
    legs: list[BundleLegConstraint] = Field(min_length=1)
    mutually_exclusive_groups: list[str] = Field(default_factory=list)
    max_selections: int = Field(default=1, ge=1)
    whole_outcome_floor: bool | None = None
    provenance: ExtendedProvenance


class AggregateSecondaryLimitConstraint(BaseModel):
    """Explicit aggregate secondary guardrail across permitted bundle options."""

    limit_id: str = "agg_secondary_limit"
    permitted_bundle_ids: list[str] = Field(default_factory=list)
    applies_to_all_bundles: bool = False
    operator: SecondaryOperator
    limit_pct: Decimal
    basis: Literal["projected_counts", "historical_counts"] = "projected_counts"
    per_member_operator: SecondaryOperator | None = None
    per_member_limit_pct: Decimal | None = None
    allow_individual_threshold_override: bool = False
    provenance: ExtendedProvenance


class MinAllocationConstraint(BaseModel):
    """Minimum positive allocation if a placement is funded."""

    ad_id: str | None = None
    scope_id: str | None = None
    min_spend_cents: int = Field(gt=0)
    provenance: ExtendedProvenance


class CapacityConstraint(BaseModel):
    """Remaining fulfillment or recipient capacity limit."""

    ad_id: str
    scope_id: str
    remaining_capacity: int = Field(ge=0)
    unit_cost_cents: int | None = Field(default=None, gt=0)
    provenance: ExtendedProvenance


class OutcomeValueTerm(BaseModel):
    """Per-outcome gross value or signed net contribution term."""

    ad_id: str | None = None
    scope_id: str | None = None
    value_cents: int
    already_includes_returns_and_credits: bool = False
    already_includes_incentives: bool = False
    provenance: ExtendedProvenance


class IncentiveCostTerm(BaseModel):
    """Per-outcome incentive cost subtracted unless already reflected in contribution."""

    ad_id: str | None = None
    scope_id: str | None = None
    incentive_cents: int = Field(ge=0)
    already_included_in_contribution: bool = False
    provenance: ExtendedProvenance


class MinConfirmedOutcomesConstraint(BaseModel):
    """Minimum historical confirmed outcome threshold for rollout eligibility."""

    min_outcomes: int = Field(ge=1)
    ad_ids: list[str] = Field(default_factory=list)
    scope_ids: list[str] = Field(default_factory=list)
    provenance: ExtendedProvenance


class WholeOutcomeProjectionRule(BaseModel):
    """Instruction to floor projected whole outcomes when scoring allocations."""

    enabled: bool = True
    formula_note: str = ""
    provenance: ExtendedProvenance


class VisualApprovalPrerequisite(BaseModel):
    """Creative or visual prerequisite gating placement eligibility."""

    ad_id: str | None = None
    scope_id: str | None = None
    required_detail: str
    approval_status: Literal["approved", "rejected", "unknown"] = "unknown"
    provenance: ExtendedProvenance


class TestSpecConstraint(BaseModel):
    """Proposed A/B test pricing, sample size, and timing specification."""

    __test__ = False  # Prevent pytest from collecting this Pydantic model as a test class

    target_scope_id: str | None = None
    target_region: str | None = None
    slot_date: str | None = None
    media_floor_per_arm_cents: int = Field(ge=0)
    setup_fee_cents: int = Field(default=0, ge=0)
    num_arms: int = Field(default=2, ge=2)
    min_recipients_per_arm: int | None = Field(default=None, ge=1)
    total_available_per_arm: int | None = Field(default=None, ge=0)
    daily_capacity_per_arm: int | None = Field(default=None, ge=1)
    delivery_days_override: int | None = Field(default=None, ge=0)
    review_lag_days: int = Field(default=0, ge=0)
    start_date_is_day_zero: bool = True
    result_deadline: str | None = None
    fallback_budget_only: bool = False
    provenance: ExtendedProvenance


class UnresolvedConstraint(BaseModel):
    """Explicitly surfaced unresolved, ungrounded, or ambiguous constraint."""

    constraint_type: str
    description: str
    reason: str
    blocks_rollout: bool = True
    provenance: ExtendedProvenance


class ExtractedConstraintsPayload(BaseModel):
    """Strict Pydantic schema returned by an LLM constraint extraction step."""

    efficiency_policy: Literal[
        "max_outcomes_under_budget",
        "efficiency_first_threshold",
        "min_cpa_ranking",
    ] = "max_outcomes_under_budget"
    max_cpa_cents: int | None = Field(default=None, ge=0)
    allow_partial_window: bool = False
    shared_caps: list[SpendCapConstraint] = Field(default_factory=list)
    block_offers: list[BlockOfferConstraint] = Field(default_factory=list)
    bundle_options: list[BundleOptionConstraint] = Field(default_factory=list)
    bundle_mode_exclusive: bool = False
    aggregate_secondary_limits: list[AggregateSecondaryLimitConstraint] = Field(default_factory=list)
    mutual_exclusions: list[MutualExclusionConstraint] = Field(default_factory=list)
    min_allocations: list[MinAllocationConstraint] = Field(default_factory=list)
    capacity_constraints: list[CapacityConstraint] = Field(default_factory=list)
    outcome_value_terms: list[OutcomeValueTerm] = Field(default_factory=list)
    incentive_terms: list[IncentiveCostTerm] = Field(default_factory=list)
    min_confirmed_outcomes: list[MinConfirmedOutcomesConstraint] = Field(default_factory=list)
    whole_outcome_rules: list[WholeOutcomeProjectionRule] = Field(default_factory=list)
    visual_prerequisites: list[VisualApprovalPrerequisite] = Field(default_factory=list)
    test_specs: list[TestSpecConstraint] = Field(default_factory=list)
    ambiguities: list[UnresolvedConstraint] = Field(default_factory=list)


class NormalizedConstraints(BaseModel):
    """Validated, grounded, and cutoff-filtered constraint set for optimization."""

    case_id: str
    as_of: str
    efficiency_policy: Literal[
        "max_outcomes_under_budget",
        "efficiency_first_threshold",
        "min_cpa_ranking",
    ] = "max_outcomes_under_budget"
    max_cpa_cents: int | None = None
    allow_partial_window: bool = False
    scope_caps: list[SpendCapConstraint] = Field(default_factory=list)
    ad_caps: list[SpendCapConstraint] = Field(default_factory=list)
    shared_caps: list[SpendCapConstraint] = Field(default_factory=list)
    block_offers: list[BlockOfferConstraint] = Field(default_factory=list)
    bundle_options: list[BundleOptionConstraint] = Field(default_factory=list)
    bundle_mode_exclusive: bool = False
    aggregate_secondary_limits: list[AggregateSecondaryLimitConstraint] = Field(default_factory=list)
    mutual_exclusions: list[MutualExclusionConstraint] = Field(default_factory=list)
    min_allocations: list[MinAllocationConstraint] = Field(default_factory=list)
    capacity_constraints: list[CapacityConstraint] = Field(default_factory=list)
    outcome_value_terms: list[OutcomeValueTerm] = Field(default_factory=list)
    incentive_terms: list[IncentiveCostTerm] = Field(default_factory=list)
    min_confirmed_outcomes: list[MinConfirmedOutcomesConstraint] = Field(default_factory=list)
    whole_outcome_floor: bool = False
    whole_outcome_rules: list[WholeOutcomeProjectionRule] = Field(default_factory=list)
    visual_prerequisites: list[VisualApprovalPrerequisite] = Field(default_factory=list)
    test_specs: list[TestSpecConstraint] = Field(default_factory=list)
    unresolved: list[UnresolvedConstraint] = Field(default_factory=list)
    future_terms: list[ExtendedProvenance] = Field(default_factory=list)
    all_provenance: list[ExtendedProvenance] = Field(default_factory=list)


class TextCompletionPort(Protocol):
    """Provider-independent interface for structured JSON completion."""

    def complete_json(self, system_prompt: str, user_prompt: str, schema_name: str) -> str:
        """Return a JSON string conforming to the requested schema."""


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def _source_text_map(bundle: CaseEvidenceBundle) -> dict[str, str]:
    """Build allowlisted map of source_id -> verbatim text for grounding checks."""
    sources: dict[str, str] = {
        bundle.request.case_id: bundle.request.question,
        bundle.brief.campaign_id: bundle.brief.raw_markdown,
    }
    for s in bundle.scopes:
        sources[s.scope_id] = s.describe()
    for ev in bundle.deliveries:
        if ev.active_limit is not None:
            sources[ev.active_limit.limit_id] = ev.active_limit.reason
        for fl in ev.future_limits:
            sources[fl.limit_id] = fl.reason
    for fl in bundle.future_limits:
        sources[fl.limit_id] = fl.reason
    for comp in bundle.comparisons:
        sources[comp.comparison_id] = " ".join(comp.varied_elements + comp.held_fixed_elements)
    return sources


def _verify_provenance(prov: ExtendedProvenance, source_map: dict[str, str]) -> str | None:
    """Verify source_id exists and original_text is grounded in that source."""
    if prov.source_id not in source_map:
        return f"unknown_source_id:{prov.source_id}"
    quote = _normalize_ws(prov.original_text)
    if not quote or quote not in _normalize_ws(source_map[prov.source_id]):
        return f"quote_not_found_in_source:{prov.source_id}"
    return None


def _is_future_term(prov: ExtendedProvenance, as_of: str) -> bool:
    if prov.reported_on and prov.reported_on > as_of:
        return True
    if prov.effective_on and prov.effective_on > as_of:
        return True
    return False


_DOLLAR_RE = re.compile(r"\$\s*([0-9]+(?:\.[0-9]+)?)")


def _verify_cents_in_quote(cents: int, original_text: str) -> bool:
    """Verify a cent amount appears as a matching USD number in the quoted text."""
    matches = _DOLLAR_RE.findall(original_text)
    if not matches:
        return True  # Quote may express non-dollar or indirect rule; do not fail purely on symbol absence
    expected_vals = {usd_to_cents(m) for m in matches}
    return cents in expected_vals


def build_tabular_baseline_constraints(bundle: CaseEvidenceBundle) -> NormalizedConstraints:
    """Build deterministic constraints directly from SQLite/CSV fields without NL inference."""
    req = bundle.request
    scope_caps: list[SpendCapConstraint] = []
    ad_caps: list[SpendCapConstraint] = []
    cap_constraints: list[CapacityConstraint] = []
    outcome_terms: list[OutcomeValueTerm] = []
    incentive_terms: list[IncentiveCostTerm] = []
    future_terms: list[ExtendedProvenance] = []
    all_prov: list[ExtendedProvenance] = []

    for s in bundle.scopes:
        if s.eligible == 1 and s.max_spend_cents is not None:
            prov = ExtendedProvenance(
                source_id=s.scope_id,
                original_text=f"eligible={s.eligible}, max_spend_usd={cents_to_decimal(s.max_spend_cents)}",
                normalized_value=str(cents_to_decimal(s.max_spend_cents)),
                unit="USD",
                applicable_scope=s.scope_id,
                effective_on=req.as_of,
                reported_on=req.as_of,
            )
            scope_caps.append(
                SpendCapConstraint(
                    cap_kind="scope",
                    cap_cents=s.max_spend_cents,
                    scope_ids=[s.scope_id],
                    provenance=prov,
                )
            )
            all_prov.append(prov)

    seen_limits: set[str] = set()
    for ev in bundle.deliveries:
        lim = ev.active_limit
        if lim is not None and lim.limit_id not in seen_limits:
            seen_limits.add(lim.limit_id)
            if lim.max_spend_cents is not None:
                prov = ExtendedProvenance(
                    source_id=lim.limit_id,
                    original_text=lim.reason,
                    normalized_value=str(cents_to_decimal(lim.max_spend_cents)),
                    unit="USD",
                    applicable_scope=f"{lim.ad_id}@{lim.scope_id}",
                    effective_on=lim.effective_on,
                    reported_on=lim.reported_on,
                )
                ad_caps.append(
                    SpendCapConstraint(
                        cap_kind="ad",
                        cap_cents=lim.max_spend_cents,
                        ad_ids=[lim.ad_id],
                        scope_ids=[lim.scope_id],
                        provenance=prov,
                    )
                )
                all_prov.append(prov)
            if lim.remaining_capacity is not None:
                cprov = ExtendedProvenance(
                    source_id=lim.limit_id,
                    original_text=lim.reason,
                    normalized_value=str(lim.remaining_capacity),
                    unit="units",
                    applicable_scope=f"{lim.ad_id}@{lim.scope_id}",
                    effective_on=lim.effective_on,
                    reported_on=lim.reported_on,
                )
                cap_constraints.append(
                    CapacityConstraint(
                        ad_id=lim.ad_id,
                        scope_id=lim.scope_id,
                        remaining_capacity=lim.remaining_capacity,
                        unit_cost_cents=None,
                        provenance=cprov,
                    )
                )
                all_prov.append(cprov)

        for fl in ev.future_limits:
            future_terms.append(
                ExtendedProvenance(
                    source_id=fl.limit_id,
                    original_text=fl.reason,
                    normalized_value=str(cents_to_decimal(fl.max_spend_cents)) if fl.max_spend_cents is not None else "N/A",
                    unit="USD",
                    applicable_scope=f"{fl.ad_id}@{fl.scope_id}",
                    effective_on=fl.effective_on,
                    reported_on=fl.reported_on,
                )
            )

    if req.outcome_value_cents is not None:
        prov = ExtendedProvenance(
            source_id=req.case_id,
            original_text=f"outcome_value_usd={cents_to_decimal(req.outcome_value_cents)}",
            normalized_value=str(cents_to_decimal(req.outcome_value_cents)),
            unit="USD",
            applicable_scope="all_campaign_ads",
            effective_on=req.as_of,
            reported_on=req.as_of,
        )
        outcome_terms.append(
            OutcomeValueTerm(
                value_cents=req.outcome_value_cents,
                already_includes_returns_and_credits=False,
                already_includes_incentives=False,
                provenance=prov,
            )
        )
        all_prov.append(prov)

    if req.incentive_cost_cents > 0:
        iprov = ExtendedProvenance(
            source_id=req.case_id,
            original_text=f"incentive_cost_usd={cents_to_decimal(req.incentive_cost_cents)}",
            normalized_value=str(cents_to_decimal(req.incentive_cost_cents)),
            unit="USD",
            applicable_scope="all_campaign_ads",
            effective_on=req.as_of,
            reported_on=req.as_of,
        )
        incentive_terms.append(
            IncentiveCostTerm(
                incentive_cents=req.incentive_cost_cents,
                already_included_in_contribution=False,
                provenance=iprov,
            )
        )
        all_prov.append(iprov)

    return NormalizedConstraints(
        case_id=req.case_id,
        as_of=req.as_of,
        scope_caps=scope_caps,
        ad_caps=ad_caps,
        capacity_constraints=cap_constraints,
        outcome_value_terms=outcome_terms,
        incentive_terms=incentive_terms,
        future_terms=future_terms,
        all_provenance=all_prov,
    )


def _detect_unhandled_signal_constraints(
    bundle: CaseEvidenceBundle,
    norm: NormalizedConstraints,
) -> list[UnresolvedConstraint]:
    """Detect NL constraint signals in request/limits that are missing from normalized constraints."""
    unresolved: list[UnresolvedConstraint] = []
    q_low = bundle.request.question.lower()
    as_of = bundle.request.as_of

    def add_unresolved(ctype: str, desc: str, reason: str, source_id: str, orig: str, scope: str, blocks: bool = True) -> None:
        unresolved.append(
            UnresolvedConstraint(
                constraint_type=ctype,
                description=desc,
                reason=reason,
                blocks_rollout=blocks,
                provenance=ExtendedProvenance(
                    source_id=source_id,
                    original_text=orig,
                    normalized_value="unresolved",
                    unit="N/A",
                    applicable_scope=scope,
                    effective_on=as_of,
                    reported_on=as_of,
                ),
            )
        )

    if re.search(r"shared\s+(?:cap|limit|budget)|covers\s+[^.]{0,60}\btogether\b", q_low) and not norm.shared_caps:
        add_unresolved(
            "shared_cap",
            "Request text specifies a shared spend cap.",
            "Shared cap mentioned in question was not extracted.",
            bundle.request.case_id,
            bundle.request.question,
            "shared_group",
        )

    if any(k in q_low for k in ("at most one", "mutually exclusive", "cannot run both")) and not norm.mutual_exclusions:
        add_unresolved(
            "mutual_exclusion",
            "Request text specifies mutually exclusive alternatives.",
            "Mutual exclusion mentioned in question was not extracted.",
            bundle.request.case_id,
            bundle.request.question,
            "case",
        )

    if re.search(r"\$\d+\s+block\b|\bfull-budget alternatives\b|\bcomplete block\b", q_low) and not norm.block_offers:
        add_unresolved(
            "block_offer",
            "Request text specifies indivisible block reservation(s).",
            "Block reservation constraint was not extracted.",
            bundle.request.case_id,
            bundle.request.question,
            "case",
        )

    if re.search(r"\bbundle\b|\bfixed booking options\b|\bcannot be prorated\b", q_low) and not norm.bundle_options:
        add_unresolved(
            "bundle_option",
            "Request text specifies fixed booking options or multi-market bundles.",
            "Fixed bundle booking options were not extracted.",
            bundle.request.case_id,
            bundle.request.question,
            "case",
        )

    if re.search(r"combined\s+projected|account-wide\s+\d+%|\bcombined\b[^.]{0,40}\bsecondary\s+limit\b", q_low) and not norm.aggregate_secondary_limits:
        add_unresolved(
            "aggregate_secondary_limit",
            "Request text specifies an aggregate secondary metric limit across bundle options.",
            "Aggregate secondary limit constraint was not extracted.",
            bundle.request.case_id,
            bundle.request.question,
            "case",
        )

    if (
        bundle.request.objective == "net_value"
        and not norm.outcome_value_terms
    ):
        add_unresolved(
            "outcome_value_term",
            "Net value objective requires per-outcome value/contribution terms.",
            "No active outcome_value_cents in CSV or extracted signed contribution terms.",
            bundle.request.case_id,
            bundle.request.question,
            "case",
        )

    for ev in bundle.deliveries:
        lim = ev.active_limit
        if lim is None:
            continue
        rlow = lim.reason.lower()
        if "only if viewers can see" in rlow or "explicitly labeled" in rlow:
            has_vis = any(
                vp.ad_id in (ev.ad.ad_id, None) and vp.scope_id in (ev.scope.scope_id, None)
                for vp in norm.visual_prerequisites
            )
            if not has_vis:
                add_unresolved(
                    "visual_approval",
                    f"Visual prerequisite for {ev.ad.ad_id} in {ev.scope.scope_id} requires inspection.",
                    "Visual prerequisite present in active limit reason was not resolved.",
                    lim.limit_id,
                    lim.reason,
                    f"{ev.ad.ad_id}@{ev.scope.scope_id}",
                )

    return unresolved


def validate_and_ground_constraints(
    payload: ExtractedConstraintsPayload,
    bundle: CaseEvidenceBundle,
) -> NormalizedConstraints:
    """Validate LLM-extracted constraints against raw case sources and merge with tabular baselines."""
    norm = build_tabular_baseline_constraints(bundle)
    norm.efficiency_policy = payload.efficiency_policy
    norm.max_cpa_cents = payload.max_cpa_cents
    norm.allow_partial_window = payload.allow_partial_window
    norm.bundle_mode_exclusive = payload.bundle_mode_exclusive

    source_map = _source_text_map(bundle)
    as_of = bundle.request.as_of
    known_ads = {a.ad_id for a in bundle.campaign_ads} | {ev.ad.ad_id for ev in bundle.deliveries}
    known_scopes = {s.scope_id for s in bundle.scopes}

    def handle_item(item, target_list: list, check_cents: int | None = None, blocks_on_fail: bool = True) -> None:
        prov: ExtendedProvenance = item.provenance
        err = _verify_provenance(prov, source_map)
        if err is not None:
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type=type(item).__name__,
                    description=f"Rejected ungrounded extracted constraint ({err}).",
                    reason=err,
                    blocks_rollout=blocks_on_fail,
                    provenance=prov,
                )
            )
            return
        if _is_future_term(prov, as_of):
            norm.future_terms.append(prov)
            return
        if check_cents is not None and not _verify_cents_in_quote(check_cents, prov.original_text):
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type=type(item).__name__,
                    description=f"Extracted dollar amount ({cents_to_decimal(check_cents)}) not verified in quote.",
                    reason="amount_mismatch_with_quote",
                    blocks_rollout=blocks_on_fail,
                    provenance=prov,
                )
            )
            return
        target_list.append(item)
        norm.all_provenance.append(prov)

    for sc in payload.shared_caps:
        if any(a not in known_ads for a in sc.ad_ids) or any(s not in known_scopes for s in sc.scope_ids):
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="SpendCapConstraint",
                    description="Shared cap references unknown ad_id or scope_id.",
                    reason="unknown_entity_in_shared_cap",
                    blocks_rollout=True,
                    provenance=sc.provenance,
                )
            )
            continue
        handle_item(sc, norm.shared_caps, check_cents=sc.cap_cents)

    for blk in payload.block_offers:
        if blk.ad_id not in known_ads or blk.scope_id not in known_scopes:
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="BlockOfferConstraint",
                    description=f"Block offer references unknown entity ({blk.ad_id}, {blk.scope_id}).",
                    reason="unknown_entity_in_block",
                    blocks_rollout=True,
                    provenance=blk.provenance,
                )
            )
            continue
        handle_item(blk, norm.block_offers, check_cents=blk.block_spend_cents)

    for bopt in payload.bundle_options:
        bad_leg = next(
            (lg for lg in bopt.legs if lg.ad_id not in known_ads or lg.scope_id not in known_scopes),
            None,
        )
        if bad_leg is not None:
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="BundleOptionConstraint",
                    description=f"Bundle {bopt.bundle_id} references unknown entity ({bad_leg.ad_id}, {bad_leg.scope_id}).",
                    reason="unknown_entity_in_bundle",
                    blocks_rollout=True,
                    provenance=bopt.provenance,
                )
            )
            continue
        # Verify dollar amounts: each leg's spend (or total bundle spend) must match quoted $ values if $ appears in quote
        err = _verify_provenance(bopt.provenance, source_map)
        if err is not None:
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="BundleOptionConstraint",
                    description=f"Rejected ungrounded bundle option ({err}).",
                    reason=err,
                    blocks_rollout=True,
                    provenance=bopt.provenance,
                )
            )
            continue
        if _is_future_term(bopt.provenance, as_of):
            norm.future_terms.append(bopt.provenance)
            continue
        total_b_cents = sum(lg.spend_cents for lg in bopt.legs)
        leg_cents_ok = all(_verify_cents_in_quote(lg.spend_cents, bopt.provenance.original_text) for lg in bopt.legs)
        tot_cents_ok = _verify_cents_in_quote(total_b_cents, bopt.provenance.original_text)
        if not (leg_cents_ok or tot_cents_ok):
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="BundleOptionConstraint",
                    description=f"Bundle {bopt.bundle_id} spend ({cents_to_decimal(total_b_cents)}) not verified in quote.",
                    reason="amount_mismatch_with_quote",
                    blocks_rollout=True,
                    provenance=bopt.provenance,
                )
            )
            continue
        norm.bundle_options.append(bopt)
        norm.all_provenance.append(bopt.provenance)

    known_bundle_ids = {b.bundle_id for b in norm.bundle_options}
    for agg in payload.aggregate_secondary_limits:
        if any(bid not in known_bundle_ids for bid in agg.permitted_bundle_ids):
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="AggregateSecondaryLimitConstraint",
                    description=f"Aggregate secondary limit {agg.limit_id} references unknown bundle_id.",
                    reason="unknown_bundle_id_in_aggregate_limit",
                    blocks_rollout=True,
                    provenance=agg.provenance,
                )
            )
            continue
        handle_item(agg, norm.aggregate_secondary_limits)

    for mx in payload.mutual_exclusions:
        handle_item(mx, norm.mutual_exclusions)

    for ma in payload.min_allocations:
        handle_item(ma, norm.min_allocations, check_cents=ma.min_spend_cents)

    for cap in payload.capacity_constraints:
        # Merge unit_cost_cents onto existing tabular capacity if matching
        err = _verify_provenance(cap.provenance, source_map)
        if err:
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="CapacityConstraint",
                    description="Rejected ungrounded capacity translation.",
                    reason=err,
                    blocks_rollout=True,
                    provenance=cap.provenance,
                )
            )
        elif not _is_future_term(cap.provenance, as_of):
            norm.capacity_constraints.append(cap)
            norm.all_provenance.append(cap.provenance)

    # For dated outcome_value_terms per ad, keep latest effective_on <= as_of per (ad_id, scope_id)
    candidate_ov: list[OutcomeValueTerm] = []
    for ov in payload.outcome_value_terms:
        handle_item(ov, candidate_ov, check_cents=ov.value_cents)
    if candidate_ov:
        by_key: dict[tuple[str | None, str | None], OutcomeValueTerm] = {}
        for ov in candidate_ov:
            k = (ov.ad_id, ov.scope_id)
            prev = by_key.get(k)
            eff_new = ov.provenance.effective_on or ""
            eff_old = (prev.provenance.effective_on or "") if prev else ""
            if prev is None or eff_new >= eff_old:
                by_key[k] = ov
        # Extracted active outcome value terms override/augment blank CSV outcome_value_usd
        if bundle.request.outcome_value_cents is None:
            norm.outcome_value_terms = list(by_key.values())
        else:
            norm.outcome_value_terms.extend(by_key.values())

    for inc in payload.incentive_terms:
        handle_item(inc, norm.incentive_terms, check_cents=inc.incentive_cents)

    for mc in payload.min_confirmed_outcomes:
        handle_item(mc, norm.min_confirmed_outcomes)

    for wr in payload.whole_outcome_rules:
        handle_item(wr, norm.whole_outcome_rules)
    norm.whole_outcome_floor = any(r.enabled for r in norm.whole_outcome_rules)

    for vp in payload.visual_prerequisites:
        handle_item(vp, norm.visual_prerequisites, blocks_on_fail=True)

    for ts in payload.test_specs:
        handle_item(ts, norm.test_specs, blocks_on_fail=False)

    for amb in payload.ambiguities:
        norm.unresolved.append(amb)

    norm.unresolved.extend(_detect_unhandled_signal_constraints(bundle, norm))
    return norm


class LLMConstraintExtractor:
    """Structured LLM constraint extractor with strict Pydantic and deterministic validation."""

    SYSTEM_PROMPT = (
        "You extract operational and financial constraints from marketing requests and signed operational limits. "
        "Return ONLY valid JSON matching ExtractedConstraintsPayload. Every extracted item must cite an exact "
        "source_id and verbatim original_text substring from the provided sources. Never invent numbers, dates, "
        "or creative approvals. Put ambiguous or unsupported conditions in ambiguities."
    )

    def __init__(self, client: TextCompletionPort) -> None:
        self.client = client

    def build_user_prompt(self, bundle: CaseEvidenceBundle) -> str:
        """Assemble source-labeled context for extraction (no sample outputs ever included)."""
        lines = [
            f"case_id={bundle.request.case_id} as_of={bundle.request.as_of} decision_deadline={bundle.request.decision_deadline}",
            f"objective={bundle.request.objective} budget_usd={bundle.request.budget_usd}",
            f"SOURCE[{bundle.request.case_id}]: {bundle.request.question}",
            f"SOURCE[{bundle.brief.campaign_id}]: {bundle.brief.qualifying_outcome_desc}",
        ]
        for s in bundle.scopes:
            lines.append(f"SOURCE[{s.scope_id}]: {s.describe()} eligible={s.eligible} max_spend_cents={s.max_spend_cents}")
        seen_lims = set()
        for ev in bundle.deliveries:
            if ev.active_limit and ev.active_limit.limit_id not in seen_lims:
                seen_lims.add(ev.active_limit.limit_id)
                lines.append(
                    f"SOURCE[{ev.active_limit.limit_id}] (ad={ev.active_limit.ad_id}, scope={ev.active_limit.scope_id}, "
                    f"effective_on={ev.active_limit.effective_on}, reported_on={ev.active_limit.reported_on}): {ev.active_limit.reason}"
                )
        for fl in bundle.future_limits:
            if fl.limit_id not in seen_lims:
                seen_lims.add(fl.limit_id)
                lines.append(
                    f"FUTURE_SOURCE[{fl.limit_id}] (effective_on={fl.effective_on}, reported_on={fl.reported_on}): {fl.reason}"
                )
        return "\n".join(lines)

    def extract(self, bundle: CaseEvidenceBundle) -> NormalizedConstraints:
        """Call model interface, validate Pydantic payload, and ground against sources."""
        raw_json = self.client.complete_json(
            self.SYSTEM_PROMPT,
            self.build_user_prompt(bundle),
            "ExtractedConstraintsPayload",
        )
        try:
            payload = ExtractedConstraintsPayload.model_validate_json(raw_json)
        except ValidationError as exc:
            norm = build_tabular_baseline_constraints(bundle)
            norm.unresolved.append(
                UnresolvedConstraint(
                    constraint_type="SchemaValidationError",
                    description="Model output failed ExtractedConstraintsPayload validation.",
                    reason=str(exc),
                    blocks_rollout=True,
                    provenance=ExtendedProvenance(
                        source_id=bundle.request.case_id,
                        original_text=bundle.request.question,
                        normalized_value="invalid_json",
                        unit="N/A",
                        applicable_scope="case",
                        effective_on=bundle.request.as_of,
                        reported_on=bundle.request.as_of,
                    ),
                )
            )
            return norm
        return validate_and_ground_constraints(payload, bundle)
