"""Official output.csv Pydantic models, deterministic numeric assembly, and strict validation."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .constraints import NormalizedConstraints
from .metrics import compute_primary_value, evaluate_secondary_limit
from .optimizer import OptimizationResult, _aggregate_group_deliveries, _resolve_net_per_outcome_cents
from .schemas import (
    CaseEvidenceBundle,
    MetricStatus,
    ObjectiveType,
    SecondaryOperator,
    cents_to_decimal,
    round_display_decimal,
    usd_to_cents,
)

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

VALID_METRIC_STATUSES: set[str] = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def cents_to_json_usd(cents: int) -> int | float:
    """Convert exact integer cents to clean int (whole USD) or float (fractional cents)."""
    if cents % 100 == 0:
        return cents // 100
    return float(cents_to_decimal(cents))


def decimal_to_clean_num(val: Decimal) -> int | float:
    """Convert Decimal to int if exact whole number, else rounded float."""
    rounded = round_display_decimal(val, 2)
    if rounded == int(rounded):
        return int(rounded)
    return rounded


def _check_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Forbidden NaN/Infinity float at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]")


def _compact_json(data: list[dict[str, Any]]) -> str:
    _check_no_nan_inf(data)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class ScopeRefOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str


class AllocationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRefOutput
    allocation_usd: int | float


class PrimaryMetricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ObjectiveType
    value: float | None
    unit: str
    status: MetricStatus


class SecondaryMetricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | None
    unit: str = "percent"
    status: MetricStatus
    operator: SecondaryOperator
    limit: int | float
    meets_limit: bool | None


class DecisionMetricOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRefOutput
    spend_usd: float
    qualifying_outcomes: int | None
    primary: PrimaryMetricOutput
    secondary: SecondaryMetricOutput


class CreativeRecommendationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        if self.reference is not None:
            out["reference"] = self.reference
        if self.reason is not None:
            out["reason"] = self.reason
        if self.source_id is not None:
            out["source_id"] = self.source_id
        return out


class ComparisonOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str] = Field(min_length=1)
    varied: list[str] = Field(min_length=1)
    held_fixed: list[str] = Field(min_length=1)
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: int | float | None = None
    available_for_test_usd: int | float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    def to_output_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        if self.status == "analyzed":
            out["finding"] = self.finding or ""
        else:
            if self.estimated_cost_usd is not None:
                out["estimated_cost_usd"] = self.estimated_cost_usd
            if self.available_for_test_usd is not None:
                out["available_for_test_usd"] = self.available_for_test_usd
            if self.fits_budget is not None:
                out["fits_budget"] = self.fits_budget
            if self.fits_deadline is not None:
                out["fits_deadline"] = self.fits_deadline
            out["decision_rule"] = self.decision_rule or ""
        return out


class EvidenceRefOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class OutputCsvRow(BaseModel):
    """Typed representation of one complete output.csv record."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations: list[AllocationOutput] = Field(default_factory=list)
    unallocated_budget_usd: int | float
    decision_metrics: list[DecisionMetricOutput] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationOutput] = Field(default_factory=list)
    comparisons: list[ComparisonOutput] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefOutput] = Field(default_factory=list)
    rationale: str

    def to_csv_dict(self) -> dict[str, str]:
        unalloc_str = (
            str(int(self.unallocated_budget_usd))
            if isinstance(self.unallocated_budget_usd, int)
            or float(self.unallocated_budget_usd) == int(self.unallocated_budget_usd)
            else f"{Decimal(str(self.unallocated_budget_usd)).quantize(Decimal('0.01'))}"
        )
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json([a.model_dump() for a in self.allocations]),
            "unallocated_budget_usd": unalloc_str,
            "decision_metrics_json": _compact_json([m.model_dump() for m in self.decision_metrics]),
            "creative_recommendations_json": _compact_json(
                [c.to_output_dict() for c in self.creative_recommendations]
            ),
            "comparisons_json": _compact_json([p.to_output_dict() for p in self.comparisons]),
            "evidence_refs_json": _compact_json([e.model_dump() for e in self.evidence_refs]),
            "rationale": " ".join(self.rationale.split()),
        }


def build_locked_allocations(opt_result: OptimizationResult) -> list[AllocationOutput]:
    """Deterministically build allocations_json entries from verified OptimizationResult."""
    by_pair_cents: dict[tuple[str, str], int] = defaultdict(int)
    pair_order: list[tuple[str, str]] = []
    for item in opt_result.allocations:
        if item.allocation_cents <= 0:
            continue
        key = (item.ad_variant_id, item.scope_id)
        if key not in by_pair_cents:
            pair_order.append(key)
        by_pair_cents[key] += item.allocation_cents

    return [
        AllocationOutput(
            ad_variant_id=ad_id,
            scope=ScopeRefOutput(scope_id=scope_id),
            allocation_usd=cents_to_json_usd(by_pair_cents[(ad_id, scope_id)]),
        )
        for ad_id, scope_id in pair_order
    ]


def build_locked_decision_metrics(
    bundle: CaseEvidenceBundle,
    constraints: NormalizedConstraints,
) -> list[DecisionMetricOutput]:
    """Deterministically reconstruct decision_metrics_json from verified case evidence."""
    req = bundle.request
    grouped: dict[tuple[str, str], list] = defaultdict(list)
    for ev in bundle.deliveries:
        grouped[(ev.ad.ad_id, ev.scope.scope_id)].append(ev)

    limit_num = decimal_to_clean_num(req.secondary_limit_pct)
    out: list[DecisionMetricOutput] = []

    for (ad_id, scope_id), evs in grouped.items():
        if len(evs) == 1:
            ev = evs[0]
            prim = ev.primary
            sec = ev.secondary
            prim_val = prim.value
            prim_status = prim.status
            if (
                req.objective == "net_value"
                and req.outcome_value_cents is None
                and prim.qualifying_outcomes is not None
                and not prim.is_provisional
                and prim.authority != "partial_window"
            ):
                net_per_out, ov_errs = _resolve_net_per_outcome_cents(ad_id, scope_id, constraints, bundle)
                if not ov_errs and net_per_out is not None:
                    prim_val, _, st_ov = compute_primary_value(
                        "net_value",
                        ev.delivery.spend_cents,
                        prim.qualifying_outcomes,
                        net_per_out,
                        0,
                    )
                    prim_status = st_ov or "confirmed"

            out.append(
                DecisionMetricOutput(
                    ad_variant_id=ad_id,
                    scope=ScopeRefOutput(scope_id=scope_id),
                    spend_usd=round_display_decimal(cents_to_decimal(ev.delivery.spend_cents), 2),
                    qualifying_outcomes=prim.qualifying_outcomes,
                    primary=PrimaryMetricOutput(
                        name=prim.name,
                        value=round_display_decimal(prim_val, 2) if prim_val is not None else None,
                        unit=prim.unit,
                        status=prim_status,
                    ),
                    secondary=SecondaryMetricOutput(
                        name=sec.name,
                        value=round_display_decimal(sec.value, 2) if sec.value is not None else None,
                        unit=sec.unit,
                        status=sec.status,
                        operator=sec.operator,
                        limit=limit_num,
                        meets_limit=sec.meets_limit,
                    ),
                )
            )
        else:
            pool_ok, tot_spend, tot_out, tot_num, tot_den, sec_rate, _ = _aggregate_group_deliveries(evs, bundle)
            if pool_ok and tot_out is not None:
                ov_cents = req.outcome_value_cents
                inc_cents = req.incentive_cost_cents
                if req.objective == "net_value" and ov_cents is None:
                    net_c, errs = _resolve_net_per_outcome_cents(ad_id, scope_id, constraints, bundle)
                    if not errs and net_c is not None:
                        ov_cents, inc_cents = net_c, 0
                p_val, p_unit, p_st = compute_primary_value(
                    req.objective, tot_spend, tot_out, ov_cents, inc_cents
                )
                _, meets = (
                    evaluate_secondary_limit(tot_num, tot_den, req.secondary_operator, req.secondary_limit_pct)
                    if (tot_num is not None and tot_den is not None and tot_den > 0)
                    else (None, None)
                )
                out.append(
                    DecisionMetricOutput(
                        ad_variant_id=ad_id,
                        scope=ScopeRefOutput(scope_id=scope_id),
                        spend_usd=round_display_decimal(cents_to_decimal(tot_spend), 2),
                        qualifying_outcomes=tot_out,
                        primary=PrimaryMetricOutput(
                            name=req.objective,
                            value=round_display_decimal(p_val, 2) if p_val is not None else None,
                            unit=p_unit,
                            status=p_st or "confirmed",
                        ),
                        secondary=SecondaryMetricOutput(
                            name=req.secondary_metric,
                            value=round_display_decimal(sec_rate, 2) if sec_rate is not None else None,
                            unit="percent",
                            status="confirmed" if sec_rate is not None else "unavailable",
                            operator=req.secondary_operator,
                            limit=limit_num,
                            meets_limit=meets,
                        ),
                    )
                )
            else:
                for ev in evs:
                    prim = ev.primary
                    sec = ev.secondary
                    out.append(
                        DecisionMetricOutput(
                            ad_variant_id=ad_id,
                            scope=ScopeRefOutput(scope_id=scope_id),
                            spend_usd=round_display_decimal(cents_to_decimal(ev.delivery.spend_cents), 2),
                            qualifying_outcomes=prim.qualifying_outcomes,
                            primary=PrimaryMetricOutput(
                                name=prim.name,
                                value=round_display_decimal(prim.value, 2) if prim.value is not None else None,
                                unit=prim.unit,
                                status=prim.status,
                            ),
                            secondary=SecondaryMetricOutput(
                                name=sec.name,
                                value=round_display_decimal(sec.value, 2) if sec.value is not None else None,
                                unit=sec.unit,
                                status=sec.status,
                                operator=sec.operator,
                                limit=limit_num,
                                meets_limit=sec.meets_limit,
                            ),
                        )
                    )

    # Also emit projected leg metrics for fixed bundle options if present
    seen_bundle_pairs = {(m.ad_variant_id, m.scope.scope_id) for m in out}
    for bopt in constraints.bundle_options:
        for lg in bopt.legs:
            if (lg.ad_id, lg.scope_id) in seen_bundle_pairs:
                continue
            seen_bundle_pairs.add((lg.ad_id, lg.scope_id))
            proj_out = int(lg.projected_outcomes)
            p_val, p_unit, _ = compute_primary_value(req.objective, lg.spend_cents, proj_out, req.outcome_value_cents, req.incentive_cost_cents)
            if lg.projected_secondary_numerator is not None and lg.projected_secondary_denominator and lg.projected_secondary_denominator > 0:
                s_rate, s_meets = evaluate_secondary_limit(
                    lg.projected_secondary_numerator,
                    lg.projected_secondary_denominator,
                    req.secondary_operator,
                    req.secondary_limit_pct,
                )
                s_val = round_display_decimal(s_rate, 2)
            else:
                s_val, s_meets = None, None
            out.append(
                DecisionMetricOutput(
                    ad_variant_id=lg.ad_id,
                    scope=ScopeRefOutput(scope_id=lg.scope_id),
                    spend_usd=round_display_decimal(cents_to_decimal(lg.spend_cents), 2),
                    qualifying_outcomes=proj_out,
                    primary=PrimaryMetricOutput(
                        name=req.objective,
                        value=round_display_decimal(p_val, 2) if p_val is not None else None,
                        unit=p_unit,
                        status="projected",
                    ),
                    secondary=SecondaryMetricOutput(
                        name=req.secondary_metric,
                        value=s_val,
                        unit="percent",
                        status="projected" if s_val is not None else "unavailable",
                        operator=req.secondary_operator,
                        limit=limit_num,
                        meets_limit=s_meets,
                    ),
                )
            )
    return out


def build_visible_source_registry(bundle: CaseEvidenceBundle) -> dict[str, str]:
    """Build exact allowlist of valid source_ids visible at request.as_of for citation validation."""
    reg: dict[str, str] = {
        bundle.request.case_id: "marketing_request",
        bundle.brief.campaign_id: "campaign_brief",
    }
    for sc in bundle.scopes:
        reg[sc.scope_id] = "scope"
    for ad in bundle.campaign_ads:
        reg[ad.ad_id] = "ad"

    for ev in bundle.deliveries + bundle.explicitly_referenced_deliveries + bundle.peer_deliveries:
        reg[ev.delivery.delivery_id] = "delivery"
        reg[ev.ad.ad_id] = "ad"
        reg[ev.scope.scope_id] = "scope"
        if ev.primary.source_id:
            reg[ev.primary.source_id] = "outcome_report"
        for snap in ev.funnel_snapshots:
            if snap.is_visible_at_cutoff:
                reg[snap.row.report_id] = "outcome_report"
        if ev.secondary.source_id:
            reg[ev.secondary.source_id] = "secondary_report"
        if ev.active_limit is not None:
            reg[ev.active_limit.limit_id] = "ad_limit"
        for fl in ev.future_limits:
            reg[fl.limit_id] = "ad_limit"
        for seg in ev.video_segments:
            reg[seg.segment_report_id] = "video_segment"
        # Include superseded-but-visible snapshots if cited for provenance
        for rej in ev.rejected_records:
            if not rej.reason.startswith("post_cutoff") and rej.reason != "placeholder_report":
                reg[rej.source_id] = rej.record_type

    for fl in bundle.future_limits:
        reg[fl.limit_id] = "ad_limit"
    for comp in bundle.comparisons:
        if comp.is_visible_at_cutoff:
            reg[comp.comparison_id] = "ab_test"
    return reg


def validate_output_row(
    row_dict: dict[str, str],
    bundle: CaseEvidenceBundle,
    optimization_result: OptimizationResult | None = None,
    allowed_source_ids: set[str] | None = None,
) -> list[str]:
    """Validate one serialized CSV row against the official contract and verified state."""
    violations: list[str] = []
    if tuple(row_dict.keys()) != OUTPUT_CSV_COLUMNS:
        violations.append(f"column_mismatch ({list(row_dict.keys())} != {list(OUTPUT_CSV_COLUMNS)})")
        return violations

    req = bundle.request
    if row_dict["case_id"] != req.case_id:
        violations.append(f"case_id_mismatch ({row_dict['case_id']} != {req.case_id})")

    valid_scopes = {s.scope_id: s for s in bundle.scopes}
    valid_ads = {a.ad_id for a in bundle.campaign_ads} | {ev.ad.ad_id for ev in bundle.deliveries}
    visible_registry = build_visible_source_registry(bundle)
    permitted_sources = set(visible_registry.keys())
    if allowed_source_ids is not None:
        permitted_sources &= allowed_source_ids

    # Parse JSON cells safely
    parsed_cells: dict[str, list[dict[str, Any]]] = {}
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        raw = row_dict[col]
        try:
            val = json.loads(raw)
            _check_no_nan_inf(val, col)
            if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
                violations.append(f"{col}_not_array_of_objects")
            else:
                parsed_cells[col] = val
        except Exception as exc:
            violations.append(f"{col}_invalid_json ({exc})")

    if len(parsed_cells) < 5:
        return violations

    # 1. Allocations & exact budget reconciliation
    alloc_cents_total = 0
    alloc_pair_cents: dict[tuple[str, str], int] = defaultdict(int)
    for item in parsed_cells["allocations_json"]:
        try:
            aobj = AllocationOutput.model_validate(item)
        except Exception as exc:
            violations.append(f"allocation_schema_error ({exc})")
            continue
        if aobj.ad_variant_id not in valid_ads:
            violations.append(f"unknown_ad_in_allocation ({aobj.ad_variant_id})")
        sc = valid_scopes.get(aobj.scope.scope_id)
        if sc is None or sc.eligible != 1 or sc.is_peer_scope:
            violations.append(f"ineligible_or_unknown_scope_in_allocation ({aobj.scope.scope_id})")
        c_val = usd_to_cents(aobj.allocation_usd)
        if c_val < 0:
            violations.append(f"negative_allocation ({c_val})")
        alloc_cents_total += c_val
        alloc_pair_cents[(aobj.ad_variant_id, aobj.scope.scope_id)] += c_val

    try:
        unalloc_dec = Decimal(row_dict["unallocated_budget_usd"])
        if unalloc_dec.is_nan() or unalloc_dec.is_infinite():
            raise ValueError("NaN/Inf unallocated_budget_usd")
        unalloc_cents = usd_to_cents(unalloc_dec)
    except Exception as exc:
        violations.append(f"invalid_unallocated_budget ({exc})")
        unalloc_cents = -1

    if unalloc_cents < 0 or alloc_cents_total + unalloc_cents != req.budget_cents:
        violations.append(
            f"budget_reconciliation_failed ({alloc_cents_total} + {unalloc_cents} != {req.budget_cents})"
        )

    if optimization_result is not None:
        exp_pairs: dict[tuple[str, str], int] = defaultdict(int)
        for item in optimization_result.allocations:
            if item.allocation_cents > 0:
                exp_pairs[(item.ad_variant_id, item.scope_id)] += item.allocation_cents
        if dict(alloc_pair_cents) != dict(exp_pairs):
            violations.append(f"allocation_differs_from_verified_optimizer ({dict(alloc_pair_cents)} != {dict(exp_pairs)})")
        if unalloc_cents != optimization_result.unallocated_budget_cents:
            violations.append(
                f"unallocated_differs_from_verified_optimizer ({unalloc_cents} != {optimization_result.unallocated_budget_cents})"
            )

    # 2. Decision metrics
    for item in parsed_cells["decision_metrics_json"]:
        try:
            dm = DecisionMetricOutput.model_validate(item)
            if dm.ad_variant_id not in valid_ads:
                violations.append(f"unknown_ad_in_decision_metrics ({dm.ad_variant_id})")
            if dm.scope.scope_id not in valid_scopes:
                violations.append(f"unknown_scope_in_decision_metrics ({dm.scope.scope_id})")
            if dm.primary.status not in VALID_METRIC_STATUSES or dm.secondary.status not in VALID_METRIC_STATUSES:
                violations.append("invalid_metric_status")
        except Exception as exc:
            violations.append(f"decision_metric_schema_error ({exc})")

    # 3. Creative recommendations
    for item in parsed_cells["creative_recommendations_json"]:
        try:
            cr = CreativeRecommendationOutput.model_validate(item)
            if cr.ad_variant_id is not None and cr.ad_variant_id not in valid_ads:
                violations.append(f"unknown_ad_in_creative_rec ({cr.ad_variant_id})")
            if cr.source_id is not None and cr.source_id not in permitted_sources:
                violations.append(f"invalid_or_unretrieved_source_in_creative_rec ({cr.source_id})")
        except Exception as exc:
            violations.append(f"creative_rec_schema_error ({exc})")

    # 4. Comparisons
    visible_comp_ids = {c.comparison_id for c in bundle.comparisons if c.is_visible_at_cutoff}
    for item in parsed_cells["comparisons_json"]:
        try:
            cp = ComparisonOutput.model_validate(item)
            if cp.status == "analyzed":
                if not cp.comparison_id or cp.comparison_id not in visible_comp_ids:
                    violations.append(f"invalid_or_invisible_comparison_id ({cp.comparison_id})")
            elif cp.status == "proposed":
                if cp.comparison_id is not None:
                    violations.append(f"proposed_comparison_must_have_null_id ({cp.comparison_id})")
        except Exception as exc:
            violations.append(f"comparison_schema_error ({exc})")

    # 5. Evidence references
    refs = parsed_cells["evidence_refs_json"]
    if not refs:
        violations.append("missing_evidence_refs")
    for item in refs:
        try:
            er = EvidenceRefOutput.model_validate(item)
            if er.source_id not in permitted_sources:
                violations.append(f"invalid_or_unretrieved_evidence_ref ({er.source_id})")
        except Exception as exc:
            violations.append(f"evidence_ref_schema_error ({exc})")

    # 6. Rationale
    if not row_dict["rationale"].strip():
        violations.append("empty_rationale")

    return violations


def validate_output_csv(
    csv_path: str | Path,
    expected_case_ids: list[str],
    bundles_by_id: dict[str, CaseEvidenceBundle] | None = None,
) -> dict[str, Any]:
    """Validate an output.csv file for UTF-8, LF line endings, header, case order, and row schemas."""
    path = Path(csv_path)
    raw_bytes = path.read_bytes()
    has_crlf = b"\r\n" in raw_bytes
    text = raw_bytes.decode("utf-8")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = tuple(reader.fieldnames or ())
        rows = list(reader)

    errors: list[str] = []
    if has_crlf:
        errors.append("file_contains_crlf_line_endings")
    if header != OUTPUT_CSV_COLUMNS:
        errors.append(f"header_mismatch ({header} != {OUTPUT_CSV_COLUMNS})")

    actual_ids = [r["case_id"] for r in rows]
    if actual_ids != expected_case_ids:
        missing = sorted(set(expected_case_ids) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_case_ids))
        errors.append(
            f"case_id_coverage_or_order_mismatch (count={len(actual_ids)} vs {len(expected_case_ids)}, missing={missing[:5]}, extra={extra[:5]})"
        )

    row_violations: dict[str, list[str]] = {}
    if bundles_by_id is not None:
        for r in rows:
            cid = r.get("case_id", "")
            b = bundles_by_id.get(cid)
            if b is None:
                row_violations[cid] = ["unexpected_case_id"]
                continue
            v = validate_output_row(r, b)
            if v:
                row_violations[cid] = v

    return {
        "valid": (len(errors) == 0 and len(row_violations) == 0),
        "row_count": len(rows),
        "has_crlf": has_crlf,
        "header_ok": header == OUTPUT_CSV_COLUMNS,
        "case_order_ok": actual_ids == expected_case_ids,
        "file_errors": errors,
        "row_violations": row_violations,
    }
