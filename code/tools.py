"""Typed, allowlisted evidence, media, constraint, and optimization tools for the agent."""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .constraints import (
    ExtractedConstraintsPayload,
    NormalizedConstraints,
    TestSpecConstraint,
    VisualApprovalPrerequisite,
    _detect_unhandled_signal_constraints,
    _source_text_map,
    _verify_provenance,
    build_tabular_baseline_constraints,
    validate_and_ground_constraints,
)
from .media import (
    MediaInspector,
    SamplingConfig,
    VisualApprovalVerdict,
    VisualObservation,
    evaluate_visual_approval as run_visual_approval_eval,
)
from .metrics import evaluate_delivery
from .model_client import ModelBudgetExhaustedError, RuntimeModelClient, ToolDeclaration
from .optimizer import (
    OptimizationResult,
    TestFeasibilityResult,
    compute_test_feasibility,
    optimize_plan,
)
from .output_schema import build_visible_source_registry
from .repository import DatasetRepository
from .schemas import (
    CaseEvidenceBundle,
    DeliveryEvaluation,
    cents_to_decimal,
    round_display_decimal,
)


class ToolCallTrace(BaseModel):
    """Structured audit record of a single tool invocation."""

    turn: int
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    blocked_duplicate: bool = False
    error: str | None = None
    duration_ms: int = 0
    retrieved_sources_added: list[str] = Field(default_factory=list)


class ToolSessionState:
    """Mutable per-case authoritative state shared between allowlisted tools and post-loop verifier."""

    def __init__(
        self,
        *,
        repo: DatasetRepository,
        bundle: CaseEvidenceBundle,
        media_inspector: MediaInspector,
        model_client: RuntimeModelClient | None = None,
    ) -> None:
        self.repo = repo
        self.bundle = bundle
        self.media_inspector = media_inspector
        self.model_client = model_client
        self.visible_registry: dict[str, str] = build_visible_source_registry(bundle)
        self.retrieved_sources: set[str] = set()

        # Baseline tabular constraints initialized cleanly; updated via normalize_and_validate_constraints
        base = build_tabular_baseline_constraints(bundle)
        base.unresolved.extend(_detect_unhandled_signal_constraints(bundle, base))
        self.constraints: NormalizedConstraints = base
        self.custom_constraints_applied: bool = False
        self.constraints_dirty: bool = True

        self.optimization_result: OptimizationResult | None = None
        self.test_feasibility_results: list[TestFeasibilityResult] = []
        self.visual_observations: dict[str, list[VisualObservation]] = {}
        self.visual_verdicts: list[VisualApprovalVerdict] = []
        self.visual_obs_epoch: int = 0
        self.constraints_epoch: int = 0
        self.opt_epoch: int = 0
        self.evidence_preloaded: bool = False
        self.last_custom_payload: dict[str, Any] = {}
        self.tool_history: list[ToolCallTrace] = []
        self.seen_call_keys: set[str] = set()
        self.guardrail_events: list[str] = []

    def mark_retrieved(self, *source_ids: str | None) -> list[str]:
        added: list[str] = []
        for sid in source_ids:
            if sid and sid in self.visible_registry and sid not in self.retrieved_sources:
                self.retrieved_sources.add(sid)
                added.append(sid)
        return added


def _compact_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Build a dereferenced, Gemini- and Gemma-compatible JSON schema without $defs/$ref/anyOf."""
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {})

    def resolve(node: Any, depth: int = 0) -> Any:
        if depth > 12:
            return {"type": "object"}
        if isinstance(node, list):
            return [resolve(x, depth + 1) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref_name = str(node["$ref"]).split("/")[-1]
            target = defs.get(ref_name, {})
            merged = dict(target)
            for k, v in node.items():
                if k != "$ref":
                    merged[k] = v
            return resolve(merged, depth + 1)
        if "anyOf" in node:
            opts = [o for o in node["anyOf"] if not (isinstance(o, dict) and o.get("type") == "null")]
            return resolve(opts[0], depth + 1) if opts else {"type": "string"}

        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in (
                "$defs",
                "title",
                "default",
                "additionalProperties",
                "description",
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "minItems",
                "maxItems",
                "minLength",
                "maxLength",
            ):
                continue
            if k == "properties" and isinstance(v, dict):
                out["properties"] = {pk: resolve(pv, depth + 1) for pk, pv in v.items()}
            elif k == "items":
                out["items"] = resolve(v, depth + 1)
            elif k == "prefixItems" and isinstance(v, list):
                out["items"] = resolve(v[0], depth + 1) if v else {"type": "string"}
            else:
                out[k] = v
        if out.get("type") == "object" and "properties" not in out:
            out["properties"] = {}
        return out

    return resolve(raw)


_CONSTRAINTS_PAYLOAD_SCHEMA = _compact_json_schema(ExtractedConstraintsPayload)
_TEST_SPEC_SCHEMA = _compact_json_schema(TestSpecConstraint)


def _build_tool_declarations() -> list[ToolDeclaration]:
    """Build JSON-schema declarations for the 12 allowlisted tools."""
    return [
        ToolDeclaration(
            name="get_campaign_brief_and_request",
            description="Retrieve the client's request details, campaign brief (goal, qualifying outcome, budget, deadline), and explicit delivery IDs mentioned in the question.",
            parameters_json_schema={
                "type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="get_scoped_performance",
            description="Retrieve case scopes (eligibility, full dimensions, scope spend caps) and cutoff-filtered delivery performance snapshots (primary and secondary metrics, counts, statuses, rollout eligibility).",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "scope_ids": {"type": "array", "items": {"type": "string"}},
                    "include_ineligible": {"type": "boolean"},
                },
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="inspect_measurement_and_provenance",
            description="Inspect measurement definitions, snapshot authority, reporting/settlement dates, funnel snapshots, served video segment metrics <= as_of, and rejected post-cutoff/superseded records.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "delivery_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="get_commercial_terms",
            description="Retrieve active commercial terms and ad_limits (effective_on <= as_of and reported_on <= as_of), including reason text, capacity, test quotes, and quarantined future_limits.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "include_future": {"type": "boolean"},
                },
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="inspect_creative_asset",
            description="Inspect the actual creative copy, CTA, images, carousels, or served/full-source video frames for a campaign or peer ad using local media files and vision inspection.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "ad_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "delivery_id": {"type": "string"},
                    "focus": {"type": "string"},
                    "inspect_full_source_video": {"type": "boolean"},
                    "samples_per_interval": {"type": "integer", "minimum": 1, "maximum": 50},
                    "step_ms": {"type": "integer", "minimum": 50},
                    "crop_box": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["case_id", "ad_id"],
            },
        ),
        ToolDeclaration(
            name="evaluate_visual_approval",
            description="Evaluate a mandatory creative/visual approval prerequisite against factual served visual observations from inspect_creative_asset.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "ad_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "required_detail": {"type": "string"},
                    "source_id": {"type": "string"},
                    "original_text": {"type": "string"},
                },
                "required": ["case_id", "ad_id", "required_detail", "source_id", "original_text"],
            },
        ),
        ToolDeclaration(
            name="audit_ab_comparisons",
            description="Audit A/B comparisons visible by as_of for arm pooling eligibility, confounds, incomplete evidence, and precision/spend imbalance.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "comparison_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="get_peer_evidence",
            description="Retrieve peer/competitor creative deliveries and explicitly referenced external deliveries (strictly non-rollout-eligible benchmark evidence).",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "include_campaign_peers": {"type": "boolean"},
                },
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="normalize_and_validate_constraints",
            description=(
                "Validate extracted NL constraints beyond tabular CSV/scopes against raw sources with verbatim provenance. "
                "Every constraint item requires `provenance` with `source_id`, verbatim `original_text`, string `normalized_value`, "
                "`unit`, `applicable_scope`, `effective_on` (YYYY-MM-DD), `reported_on` (YYYY-MM-DD). "
                "Examples: shared_caps=[{\"cap_kind\":\"shared\",\"cap_cents\":11000,\"ad_ids\":[\"ad_1\",\"ad_2\"],\"scope_ids\":[],\"provenance\":{...}}]; "
                "outcome_value_terms=[{\"ad_id\":\"ad_1\",\"value_cents\":2200,\"already_includes_returns_and_credits\":true,\"already_includes_incentives\":true,\"provenance\":{...}}]."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "constraints_payload": _CONSTRAINTS_PAYLOAD_SCHEMA,
                },
                "required": ["case_id", "constraints_payload"],
            },
        ),
        ToolDeclaration(
            name="run_optimizer",
            description="Run the deterministic MILP budget optimizer and independent post-solve verifier using the currently validated constraints.",
            parameters_json_schema={
                "type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"],
            },
        ),
        ToolDeclaration(
            name="compute_experiment_feasibility",
            description=(
                "Compute exact test cost, remaining-budget fit, recipient capacity, and projected result date vs deadline for a quoted A/B test specification. "
                "Requires `provenance` with `source_id`, verbatim `original_text`, string `normalized_value`, `unit`, `applicable_scope`."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "test_spec": _TEST_SPEC_SCHEMA,
                },
                "required": ["case_id", "test_spec"],
            },
        ),
        ToolDeclaration(
            name="get_verified_allocation_results",
            description="Retrieve the locked deterministic OptimizationResult, VerificationReport, aggregate bundle checks, and TestFeasibilityResults.",
            parameters_json_schema={
                "type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"],
            },
        ),
    ]


TOOL_DECLARATIONS: list[ToolDeclaration] = _build_tool_declarations()
TOOL_DECLARATIONS_BY_NAME: dict[str, ToolDeclaration] = {t.name: t for t in TOOL_DECLARATIONS}
ALLOWLISTED_TOOL_NAMES: set[str] = {t.name for t in TOOL_DECLARATIONS}


def needs_constraint_tool(bundle: CaseEvidenceBundle) -> bool:
    """Return True when the case may require normalize_and_validate_constraints."""
    req = bundle.request
    base = build_tabular_baseline_constraints(bundle)
    if _detect_unhandled_signal_constraints(bundle, base):
        return True
    if req.objective == "net_value" and req.outcome_value_cents is None:
        return True
    texts = [req.question.lower()]
    for ev in bundle.deliveries:
        if ev.active_limit is not None:
            texts.append(ev.active_limit.reason.lower())
    joined = "\n".join(texts)
    return any(
        k in joined
        for k in (
            "shared ",
            "together",
            "block",
            "indivisible",
            "bundle",
            "prorat",
            "mutually exclusive",
            "at most one",
            "cannot run both",
            "signed contribution",
            "effective on",
            "confirmed outcome",
            "minimum confirmed",
            "whole outcome",
            "round",
            "floor",
            "only if",
            "explicitly labeled",
            "contribution",
            "incentive",
            "deduplicat",
            "provisional",
            "capacity",
        )
    )


def _slim_tool(
    decl: ToolDeclaration,
    short_desc: str,
    *,
    drop_props: tuple[str, ...] = (),
) -> ToolDeclaration:
    """Return a compact copy of a tool declaration without mutating TOOL_DECLARATIONS."""
    schema = json.loads(json.dumps(decl.parameters_json_schema))
    if drop_props and isinstance(schema.get("properties"), dict):
        for p in drop_props:
            schema["properties"].pop(p, None)
    return ToolDeclaration(name=decl.name, description=short_desc, parameters_json_schema=schema)


def _strip_nested_required(node: Any, depth: int = 0) -> Any:
    """Strip inner `required` arrays inside nested constraint schemas to cut repeated token overhead."""
    if isinstance(node, list):
        return [_strip_nested_required(x, depth + 1) for x in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "required" and depth >= 1:
            continue
        out[k] = _strip_nested_required(v, depth + 1)
    return out


def _targeted_constraint_declaration(bundle: CaseEvidenceBundle, joined: str) -> ToolDeclaration:
    """Build a compact case-targeted normalize_and_validate_constraints declaration."""
    full_decl = TOOL_DECLARATIONS_BY_NAME["normalize_and_validate_constraints"]
    full_props = full_decl.parameters_json_schema["properties"]["constraints_payload"]["properties"]
    keep: set[str] = {"efficiency_policy", "allow_partial_window", "ambiguities"}
    if any(k in joined for k in ("cpa", "cost per", "max cost")):
        keep.add("max_cpa_cents")
    if any(k in joined for k in ("shared", "together", "combined")):
        keep.add("shared_caps")
    if any(k in joined for k in ("block", "indivisible", "full-budget", "no partial")):
        keep.update({"block_offers", "mutual_exclusions"})
    if any(k in joined for k in ("bundle", "prorat", "standalone", "two-market")):
        keep.update({"bundle_options", "bundle_mode_exclusive", "aggregate_secondary_limits", "mutual_exclusions"})
    if any(k in joined for k in ("mutually exclusive", "at most one", "cannot run both")):
        keep.add("mutual_exclusions")
    if any(k in joined for k in ("min allocation", "minimum allocation", "minimum spend", "at least $")):
        keep.add("min_allocations")
    if "capacity" in joined or "unit cost" in joined:
        keep.add("capacity_constraints")
    if bundle.request.objective == "net_value" or any(k in joined for k in ("contribution", "incentive", "effective on", "outcome value")):
        keep.update({"outcome_value_terms", "incentive_terms"})
    if "confirmed outcome" in joined or "minimum confirmed" in joined or ("at least " in joined and "outcome" in joined):
        keep.add("min_confirmed_outcomes")
    if any(k in joined for k in ("whole outcome", "round", "floor")):
        keep.add("whole_outcome_rules")
    if any(k in joined for k in ("only if", "explicitly labeled", "must be visible", "viewers can see")):
        keep.add("visual_prerequisites")
    if len(keep) <= 3:
        keep.update({"shared_caps", "outcome_value_terms", "visual_prerequisites"})

    targeted_props = {k: _strip_nested_required(v) for k, v in full_props.items() if k in keep}
    return ToolDeclaration(
        name=full_decl.name,
        description=(
            "Validate NL constraints with provenance "
            "(source_id, original_text, normalized_value, unit, applicable_scope, effective_on, reported_on)."
        ),
        parameters_json_schema={
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "constraints_payload": {"type": "object", "properties": targeted_props},
            },
            "required": ["case_id", "constraints_payload"],
        },
    )


def select_tools_for_bundle(bundle: CaseEvidenceBundle) -> list[ToolDeclaration]:
    """Select minimal case-relevant tool declarations to keep low-TPM requests compact."""
    texts = [bundle.request.question.lower()]
    for ev in bundle.deliveries:
        if ev.active_limit is not None:
            texts.append(ev.active_limit.reason.lower())
    joined = "\n".join(texts)

    out: list[ToolDeclaration] = [
        _slim_tool(TOOL_DECLARATIONS_BY_NAME["run_optimizer"], "Run deterministic MILP optimizer and verifier."),
    ]
    if any(k in joined for k in ("provisional", "settled", "supersede", "cutoff", "dedup", "funnel", "segment", "authority", "snapshot", "measurement", "discrepanc", "window", "partial")):
        out.append(
            _slim_tool(
                TOOL_DECLARATIONS_BY_NAME["inspect_measurement_and_provenance"],
                "Inspect snapshot authority, settlement dates, video segments, and rejected rows.",
            )
        )
    if needs_constraint_tool(bundle):
        out.append(_targeted_constraint_declaration(bundle, joined))
    if any(k in joined for k in ("media floor", "setup", "per arm", "test slot", "test quote", "recipients", "test cost")):
        out.append(
            _slim_tool(
                TOOL_DECLARATIONS_BY_NAME["compute_experiment_feasibility"],
                "Compute A/B test cost, budget fit, and projected result date vs deadline.",
            )
        )
    if any(k in joined for k in ("visual", "image", "video", "carousel", "screenshot", "frame", "opening", "logo", "label", "visible", "shown", "graphic", "footage", "shot", "clip", "caption", "inspect", "thumbnail", "crop", "creative", "copy", "cta", "peer", "competitor")):
        drop_vis = () if any(k in joined for k in ("frame", "step", "ms", "sampling", "interval")) else ("samples_per_interval", "step_ms")
        out.extend([
            _slim_tool(
                TOOL_DECLARATIONS_BY_NAME["inspect_creative_asset"],
                "Inspect ad copy, images, carousel cards, or video frames for a valid ad_id.",
                drop_props=drop_vis,
            ),
            _slim_tool(
                TOOL_DECLARATIONS_BY_NAME["evaluate_visual_approval"],
                "Evaluate visual approval prerequisite from inspect_creative_asset facts.",
            ),
        ])
    if any(k in joined for k in ("peer", "competitor", "benchmark")):
        out.append(
            _slim_tool(
                TOOL_DECLARATIONS_BY_NAME["get_peer_evidence"],
                "Retrieve peer/competitor or explicitly referenced non-rollout benchmark deliveries.",
            )
        )
    return out


def _compact_dict(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None and v != [] and v != {}}


def _delivery_summary(ev: DeliveryEvaluation) -> dict[str, Any]:
    p_dict: dict[str, Any] = {
        "v": round_display_decimal(ev.primary.value, 2) if ev.primary.value is not None else None,
        "st": ev.primary.status,
        "n": ev.primary.qualifying_outcomes,
        "sid": ev.primary.source_id,
        "rep": ev.primary.reported_on,
    }
    if ev.primary.status != "confirmed":
        p_dict["set"] = ev.primary.settles_on

    s_dict: dict[str, Any] = {
        "v": round_display_decimal(ev.secondary.value, 2) if ev.secondary.value is not None else None,
        "st": ev.secondary.status,
        "ok": ev.secondary.meets_limit,
        "num": ev.secondary.numerator,
        "den": ev.secondary.denominator,
        "win": ev.secondary.window_days,
        "sid": ev.secondary.source_id,
        "rep": ev.secondary.reported_on,
    }
    if ev.secondary.status != "confirmed":
        s_dict["set"] = ev.secondary.settles_on

    return _compact_dict(
        {
            "id": ev.delivery.delivery_id,
            "ad": ev.ad.ad_id,
            "src": ev.ad.ad_source if ev.ad.ad_source != "client" else None,
            "sc": ev.scope.scope_id,
            "peer": ev.scope.is_peer_scope or None,
            "dt": ev.delivery.delivery_date,
            "imp": ev.delivery.impressions or None,
            "clk": ev.delivery.clicks or None,
            "vs": ev.delivery.video_starts or None,
            "usd": float(cents_to_decimal(ev.delivery.spend_cents)),
            "p": _compact_dict(p_dict),
            "s": _compact_dict(s_dict),
            "cap": (
                float(cents_to_decimal(ev.effective_max_spend_cents))
                if ev.effective_max_spend_cents is not None
                else None
            ),
            "elig": ev.is_rollout_eligible_candidate,
            "why": ev.ineligibility_reasons,
        }
    )


def preload_compact_evidence(state: ToolSessionState, *, include_deliveries: bool = True) -> dict[str, Any]:
    """Preload compact cutoff-safe case evidence and mark visible baseline sources retrieved."""
    b = state.bundle
    req = b.request

    state.mark_retrieved(req.case_id, b.brief.campaign_id, *b.explicitly_referenced_delivery_ids)
    scopes_out: list[dict[str, Any]] = []
    for s in b.scopes:
        state.mark_retrieved(s.scope_id)
        scopes_out.append(
            _compact_dict(
                {
                    "id": s.scope_id,
                    "dim": s.describe(),
                    "elig": s.eligible,
                    "cap": float(cents_to_decimal(s.max_spend_cents))
                    if s.max_spend_cents is not None
                    else None,
                }
            )
        )

    ads_out: list[dict[str, Any]] = []
    for a in b.campaign_ads:
        state.mark_retrieved(a.ad_id)
        ads_out.append(
            _compact_dict(
                {
                    "id": a.ad_id,
                    "src": a.ad_source if a.ad_source != "client" else None,
                    "copy": a.ad_copy,
                    "cta": a.cta,
                    "media": a.media_paths or None,
                }
            )
        )

    deliveries_out: list[dict[str, Any]] = []
    active_limits_out: list[dict[str, Any]] = []
    seen_lims: set[str] = set()
    for ev in b.deliveries:
        state.mark_retrieved(
            ev.delivery.delivery_id,
            ev.ad.ad_id,
            ev.scope.scope_id,
            ev.primary.source_id,
            ev.secondary.source_id,
        )
        deliveries_out.append(_delivery_summary(ev))
        lim = ev.active_limit
        if lim is not None and lim.limit_id not in seen_lims:
            seen_lims.add(lim.limit_id)
            state.mark_retrieved(lim.limit_id)
            active_limits_out.append(
                _compact_dict(
                    {
                        "id": lim.limit_id,
                        "ad": lim.ad_id,
                        "sc": lim.scope_id,
                        "cap": float(cents_to_decimal(lim.max_spend_cents))
                        if lim.max_spend_cents is not None
                        else None,
                        "rem_cap": lim.remaining_capacity,
                        "eff": lim.effective_on,
                        "rep": lim.reported_on,
                        "reason": lim.reason,
                    }
                )
            )

    future_limits_out: list[dict[str, Any]] = []
    for fl in b.future_limits:
        state.mark_retrieved(fl.limit_id)
        future_limits_out.append(
            _compact_dict(
                {
                    "id": fl.limit_id,
                    "ad": fl.ad_id,
                    "sc": fl.scope_id,
                    "cap": float(cents_to_decimal(fl.max_spend_cents))
                    if fl.max_spend_cents is not None
                    else None,
                    "eff": fl.effective_on,
                    "rep": fl.reported_on,
                    "reason": fl.reason,
                    "note": "NOT effective at as_of",
                }
            )
        )

    comparisons_out: list[dict[str, Any]] = []
    for comp in b.comparisons:
        if not comp.is_visible_at_cutoff:
            continue
        state.mark_retrieved(comp.comparison_id)
        arms_summary = []
        for arm in comp.arms:
            state.mark_retrieved(*arm.delivery_ids, *arm.ad_ids, *arm.scope_ids)
            for ev in arm.per_delivery_metrics:
                state.mark_retrieved(ev.primary.source_id, ev.secondary.source_id)
            arms_summary.append(
                _compact_dict(
                    {
                        "id": arm.arm_id,
                        "ads": arm.ad_ids,
                        "scs": arm.scope_ids,
                        "pool": arm.poolable,
                        "usd": float(cents_to_decimal(arm.pooled_spend_cents))
                        if arm.pooled_spend_cents is not None
                        else None,
                        "n": arm.pooled_outcomes,
                        "p": round_display_decimal(arm.pooled_primary.value, 2)
                        if arm.pooled_primary and arm.pooled_primary.value is not None
                        else None,
                        "pst": arm.pooled_primary.status if arm.pooled_primary else None,
                        "s": round_display_decimal(arm.pooled_secondary.value, 2)
                        if arm.pooled_secondary and arm.pooled_secondary.value is not None
                        else None,
                        "sst": arm.pooled_secondary.status if arm.pooled_secondary else None,
                        "ok": arm.pooled_secondary.meets_limit if arm.pooled_secondary else None,
                    }
                )
            )
        comparisons_out.append(
            _compact_dict(
                {
                    "id": comp.comparison_id,
                    "rep": comp.reported_on,
                    "var": comp.varied_elements,
                    "fix": comp.held_fixed_elements,
                    "conf": comp.is_confounded,
                    "flags": comp.confound_flags or None,
                    "clean": comp.is_clean_single_element_test,
                    "set": comp.is_fully_settled,
                    "inc": comp.incomplete_evidence_flags or None,
                    "arms": arms_summary,
                }
            )
        )

    explicit_out: list[dict[str, Any]] = []
    for ev in b.explicitly_referenced_deliveries:
        state.mark_retrieved(
            ev.delivery.delivery_id,
            ev.ad.ad_id,
            ev.scope.scope_id,
            ev.primary.source_id,
            ev.secondary.source_id,
        )
        if ev.active_limit is not None:
            state.mark_retrieved(ev.active_limit.limit_id)
        d = _delivery_summary(ev)
        d["sc_desc"] = ev.scope.describe()
        explicit_out.append(d)

    state.evidence_preloaded = True
    payload_dict: dict[str, Any] = {
        "brief": _compact_dict(
            {
                "id": b.brief.campaign_id,
                "brand": b.brief.brand,
                "outcome": b.brief.qualifying_outcome_desc,
                "test_usd": float(b.brief.testing_allowance_usd)
                if b.brief.testing_allowance_usd is not None
                else None,
            }
        ),
        "valid_ad_ids": [a.ad_id for a in b.campaign_ads],
        "scopes": scopes_out,
        "active_limits": active_limits_out,
        "future_limits_not_yet_effective": future_limits_out,
        "visible_comparisons": comparisons_out,
        "explicitly_referenced_deliveries": explicit_out,
    }
    if include_deliveries:
        payload_dict["campaign_ads"] = ads_out
        payload_dict["deliveries"] = deliveries_out
    return _compact_dict(payload_dict)


class CampaignToolkit:
    """Executes allowlisted tools with strict argument checks, provenance tracking, and loop guards."""

    def __init__(self, state: ToolSessionState) -> None:
        self.state = state

    def ensure_constraints_and_optimize(self) -> OptimizationResult:
        """Deterministically enforce visual verdicts, unhandled constraint checks, optimization, and verification."""
        # Re-apply any evaluated visual verdicts onto constraints so optimizer always sees current status
        self._sync_visual_verdicts_into_constraints()
        if self.state.optimization_result is None or self.state.constraints_dirty:
            res = optimize_plan(self.state.bundle, self.state.constraints)
            self.state.optimization_result = res
            self.state.constraints_dirty = False
            for ts in self.state.constraints.test_specs:
                already = any(
                    r.provenance.source_id == ts.provenance.source_id
                    and r.target_scope_id == ts.target_scope_id
                    for r in self.state.test_feasibility_results
                )
                if not already:
                    self.state.test_feasibility_results.append(
                        compute_test_feasibility(
                            ts,
                            res.unallocated_budget_cents,
                            self.state.bundle.request.as_of,
                        )
                    )
        assert self.state.optimization_result is not None
        return self.state.optimization_result

    def _sync_visual_verdicts_into_constraints(self) -> None:
        if not self.state.visual_verdicts:
            return
        verdict_map = {(v.ad_id, v.scope_id): v for v in self.state.visual_verdicts}
        verdict_by_ad = {v.ad_id: v for v in self.state.visual_verdicts}

        new_vps: list[VisualApprovalPrerequisite] = []
        matched_keys: set[tuple[str | None, str | None]] = set()
        for vp in self.state.constraints.visual_prerequisites:
            v = verdict_map.get((vp.ad_id, vp.scope_id)) or (verdict_by_ad.get(vp.ad_id) if vp.ad_id else None)
            if v is not None:
                vp = vp.model_copy(update={"approval_status": v.to_prerequisite_status()})
                matched_keys.add((vp.ad_id, vp.scope_id))
            new_vps.append(vp)
        self.state.constraints.visual_prerequisites = new_vps

        # Clear matching unresolved visual_approval blockers if verdict resolved them
        if self.state.constraints.unresolved:
            kept_unresolved = []
            for u in self.state.constraints.unresolved:
                if u.constraint_type == "visual_approval":
                    # Check if a verdict covers this scope
                    covered = any(
                        u.provenance.applicable_scope == f"{v.ad_id}@{v.scope_id}"
                        or (v.scope_id is None and u.provenance.applicable_scope.startswith(f"{v.ad_id}@"))
                        for v in self.state.visual_verdicts
                    )
                    if covered:
                        continue
                kept_unresolved.append(u)
            self.state.constraints.unresolved = kept_unresolved

    def execute(self, tool_name: str, arguments: dict[str, Any], turn: int = 0, call_id: str = "") -> dict[str, Any]:
        """Validate tool name/arguments, block exact duplicates, execute, and record trace."""
        t0 = time.monotonic()
        if tool_name not in ALLOWLISTED_TOOL_NAMES:
            err = f"Unknown or non-allowlisted tool '{tool_name}'."
            self.state.tool_history.append(
                ToolCallTrace(
                    turn=turn,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=arguments if isinstance(arguments, dict) else {},
                    ok=False,
                    error=err,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            )
            return {
                "error": "unknown_tool",
                "message": err,
                "allowlisted_tools": sorted(ALLOWLISTED_TOOL_NAMES),
            }

        if not isinstance(arguments, dict):
            err = "Tool arguments must be a JSON object."
            self.state.tool_history.append(
                ToolCallTrace(
                    turn=turn, call_id=call_id, tool_name=tool_name, arguments={}, ok=False, error=err
                )
            )
            return {"error": "invalid_tool_arguments", "tool": tool_name, "message": err}

        req_case = self.state.bundle.request.case_id
        arg_case = arguments.get("case_id")
        if arg_case != req_case:
            err = f"case_id mismatch: expected '{req_case}', got '{arg_case}'."
            self.state.tool_history.append(
                ToolCallTrace(
                    turn=turn, call_id=call_id, tool_name=tool_name, arguments=arguments, ok=False, error=err
                )
            )
            return {"error": "case_id_mismatch", "message": err}

        epoch_suffix = ""
        if tool_name == "evaluate_visual_approval":
            epoch_suffix = f":v{self.state.visual_obs_epoch}"
        elif tool_name == "run_optimizer":
            epoch_suffix = f":c{self.state.constraints_epoch}"
        elif tool_name in ("compute_experiment_feasibility", "get_verified_allocation_results"):
            epoch_suffix = f":o{self.state.opt_epoch}"

        call_key = f"{tool_name}:{json.dumps(arguments, sort_keys=True, separators=(',', ':'))}{epoch_suffix}"
        if call_key in self.state.seen_call_keys:
            err = f"Duplicate identical tool call blocked for {tool_name}."
            self.state.guardrail_events.append(f"duplicate_tool_call_blocked:{tool_name}")
            self.state.tool_history.append(
                ToolCallTrace(
                    turn=turn,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    ok=False,
                    blocked_duplicate=True,
                    error=err,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            )
            return {
                "error": "duplicate_tool_call_blocked",
                "message": "Identical tool call with identical arguments was already executed. Use the previous result or call a different tool/argument.",
            }
        self.state.seen_call_keys.add(call_key)

        before_sources = set(self.state.retrieved_sources)
        try:
            res = self._dispatch(tool_name, arguments)
            ok = "error" not in res
            err_msg = res.get("message") or res.get("error") if not ok else None
        except ModelBudgetExhaustedError as exc:
            self.state.tool_history.append(
                ToolCallTrace(
                    turn=turn,
                    call_id=call_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    ok=False,
                    error=str(exc),
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )
            )
            raise
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            ok = False
            err_msg = str(exc)
            res = {"error": "invalid_tool_arguments", "tool": tool_name, "message": str(exc)}
        except Exception as exc:
            ok = False
            err_msg = str(exc)
            res = {"error": "tool_execution_error", "tool": tool_name, "message": str(exc)}

        added = sorted(self.state.retrieved_sources - before_sources)
        self.state.tool_history.append(
            ToolCallTrace(
                turn=turn,
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
                ok=ok,
                error=err_msg,
                duration_ms=int((time.monotonic() - t0) * 1000),
                retrieved_sources_added=added,
            )
        )
        return res

    def _dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        b = self.state.bundle
        req = b.request

        if tool_name == "get_campaign_brief_and_request":
            self.state.mark_retrieved(req.case_id, b.brief.campaign_id, *b.explicitly_referenced_delivery_ids)
            return {
                "request": {
                    "case_id": req.case_id,
                    "campaign_id": req.campaign_id,
                    "as_of": req.as_of,
                    "decision_deadline": req.decision_deadline,
                    "budget_usd": float(req.budget_usd),
                    "objective": req.objective,
                    "success_event": req.success_event,
                    "outcome_value_usd": float(cents_to_decimal(req.outcome_value_cents))
                    if req.outcome_value_cents is not None
                    else None,
                    "incentive_cost_usd": float(cents_to_decimal(req.incentive_cost_cents)),
                    "secondary_metric": req.secondary_metric,
                    "secondary_operator": req.secondary_operator,
                    "secondary_limit_pct": float(req.secondary_limit_pct),
                    "question": req.question,
                },
                "brief": {
                    "campaign_id": b.brief.campaign_id,
                    "brand": b.brief.brand,
                    "title": b.brief.title,
                    "about": b.brief.about,
                    "primary_metric_desc": b.brief.primary_metric_desc,
                    "qualifying_outcome_desc": b.brief.qualifying_outcome_desc,
                    "total_budget_usd": float(b.brief.total_budget_usd) if b.brief.total_budget_usd is not None else None,
                    "testing_allowance_usd": float(b.brief.testing_allowance_usd)
                    if b.brief.testing_allowance_usd is not None
                    else None,
                    "decision_deadline_desc": b.brief.decision_deadline_desc,
                },
                "explicitly_referenced_delivery_ids": b.explicitly_referenced_delivery_ids,
            }

        if tool_name == "get_scoped_performance":
            scope_filter = set(args["scope_ids"]) if args.get("scope_ids") is not None else None
            include_ineligible = bool(args.get("include_ineligible", True))
            if scope_filter is not None:
                unknown = sorted(scope_filter - {s.scope_id for s in b.scopes})
                if unknown:
                    return {"error": "unknown_scope_ids", "message": f"Unknown scope_ids for {req.case_id}: {unknown}"}

            scopes_out = []
            for s in b.scopes:
                if scope_filter is not None and s.scope_id not in scope_filter:
                    continue
                if not include_ineligible and s.eligible != 1:
                    continue
                self.state.mark_retrieved(s.scope_id)
                scopes_out.append(
                    _compact_dict(
                        {
                            "scope_id": s.scope_id,
                            "country": s.country,
                            "region": s.region,
                            "audience": s.audience,
                            "platform": s.platform,
                            "channel": s.channel,
                            "device": s.device,
                            "os": s.os,
                            "language": s.language,
                            "age_band": s.age_band,
                            "eligible": s.eligible,
                            "max_spend_usd": float(cents_to_decimal(s.max_spend_cents))
                            if s.max_spend_cents is not None
                            else None,
                        }
                    )
                )

            deliveries_out = []
            for ev in b.deliveries:
                if scope_filter is not None and ev.scope.scope_id not in scope_filter:
                    continue
                if not include_ineligible and not ev.is_rollout_eligible_candidate:
                    continue
                self.state.mark_retrieved(
                    ev.delivery.delivery_id,
                    ev.ad.ad_id,
                    ev.scope.scope_id,
                    ev.primary.source_id,
                    ev.secondary.source_id,
                )
                deliveries_out.append(_delivery_summary(ev))

            return {"scopes": scopes_out, "deliveries": deliveries_out}

        if tool_name == "inspect_measurement_and_provenance":
            did_filter = set(args["delivery_ids"]) if args.get("delivery_ids") is not None else None
            all_evs = b.deliveries + b.explicitly_referenced_deliveries
            if did_filter is not None:
                known_dids = {e.delivery.delivery_id for e in all_evs}
                unknown = sorted(did_filter - known_dids)
                if unknown:
                    return {"error": "unknown_delivery_ids", "message": f"Unknown delivery_ids: {unknown}"}

            items = []
            for ev in all_evs:
                if did_filter is not None and ev.delivery.delivery_id not in did_filter:
                    continue
                self.state.mark_retrieved(
                    ev.delivery.delivery_id,
                    ev.primary.source_id,
                    ev.secondary.source_id,
                    *(s.row.report_id for s in ev.funnel_snapshots if s.is_visible_at_cutoff),
                    *(vs.segment_report_id for vs in ev.video_segments),
                )
                items.append(
                    {
                        "delivery_id": ev.delivery.delivery_id,
                        "ad_id": ev.ad.ad_id,
                        "scope_id": ev.scope.scope_id,
                        "primary_provenance": {
                            "source_id": ev.primary.source_id,
                            "authority": ev.primary.authority,
                            "is_provisional": ev.primary.is_provisional,
                            "measurement_definition": ev.primary.measurement_definition,
                            "reported_on": ev.primary.reported_on,
                            "settles_on": ev.primary.settles_on,
                            "note": ev.primary.provenance_note,
                        },
                        "secondary_provenance": {
                            "source_id": ev.secondary.source_id,
                            "window_days": ev.secondary.window_days,
                            "reported_on": ev.secondary.reported_on,
                            "settles_on": ev.secondary.settles_on,
                            "note": ev.secondary.provenance_note,
                        },
                        "funnel_snapshots": [
                            {
                                "report_id": s.row.report_id,
                                "event": s.row.event,
                                "count": s.row.count,
                                "reported_on": s.row.reported_on,
                                "authority": s.authority,
                            }
                            for s in ev.funnel_snapshots
                            if s.is_visible_at_cutoff
                        ],
                        "video_segments": [
                            {
                                "segment_report_id": vs.segment_report_id,
                                "segment_start_ms": vs.segment_start_ms,
                                "segment_end_ms": vs.segment_end_ms,
                                "playbacks_at_start": vs.playbacks_at_start,
                                "playbacks_at_end": vs.playbacks_at_end,
                                "cta_clicks": vs.cta_clicks,
                                "reported_on": vs.reported_on,
                            }
                            for vs in ev.video_segments
                        ],
                        "rejected_records": [r.model_dump() for r in ev.rejected_records],
                    }
                )
            return {"measurement_records": items}

        if tool_name == "get_commercial_terms":
            include_future = bool(args.get("include_future", True))
            active = []
            seen_act: set[str] = set()
            for ev in b.deliveries:
                lim = ev.active_limit
                if lim and lim.limit_id not in seen_act:
                    seen_act.add(lim.limit_id)
                    self.state.mark_retrieved(lim.limit_id)
                    active.append(
                        {
                            "limit_id": lim.limit_id,
                            "ad_id": lim.ad_id,
                            "scope_id": lim.scope_id,
                            "max_spend_usd": float(cents_to_decimal(lim.max_spend_cents))
                            if lim.max_spend_cents is not None
                            else None,
                            "remaining_capacity": lim.remaining_capacity,
                            "effective_on": lim.effective_on,
                            "reported_on": lim.reported_on,
                            "reason": lim.reason,
                        }
                    )
            future = []
            if include_future:
                for fl in b.future_limits:
                    self.state.mark_retrieved(fl.limit_id)
                    future.append(
                        {
                            "limit_id": fl.limit_id,
                            "ad_id": fl.ad_id,
                            "scope_id": fl.scope_id,
                            "max_spend_usd": float(cents_to_decimal(fl.max_spend_cents))
                            if fl.max_spend_cents is not None
                            else None,
                            "effective_on": fl.effective_on,
                            "reported_on": fl.reported_on,
                            "reason": fl.reason,
                            "note": "NOT effective at as_of; cannot apply to current rollout.",
                        }
                    )
            return {"active_limits": active, "future_limits_not_yet_effective": future}

        if tool_name == "inspect_creative_asset":
            ad_id = str(args["ad_id"])
            scope_id_filter = str(args["scope_id"]) if args.get("scope_id") is not None else None
            delivery_id_filter = str(args["delivery_id"]) if args.get("delivery_id") is not None else None
            ad_map = {a.ad_id: a for a in b.campaign_ads}
            all_evs = b.deliveries + b.explicitly_referenced_deliveries + b.peer_deliveries
            for ev in all_evs:
                ad_map[ev.ad.ad_id] = ev.ad
            known_retrieved_ads = {aid for aid in ad_map if aid in self.state.retrieved_sources}
            mentioned_in_q = set(re.findall(r"\b(ad_\d+)\b", req.question))
            if ad_id not in ad_map:
                return {
                    "error": "unknown_ad_id",
                    "message": f"Ad '{ad_id}' not found in campaign {req.campaign_id}. Valid ad_ids: {sorted(ad_map.keys())}.",
                    "valid_ad_ids": sorted(ad_map.keys()),
                }
            if (not self.state.evidence_preloaded) and (ad_id not in known_retrieved_ads) and (ad_id not in mentioned_in_q):
                return {
                    "error": "ad_ids_not_retrieved_yet",
                    "message": f"Retrieve actual ad_ids via get_scoped_performance or get_peer_evidence before inspecting '{ad_id}'.",
                }
            ad = ad_map[ad_id]

            self.state.mark_retrieved(ad.ad_id)
            if scope_id_filter is not None:
                self.state.mark_retrieved(scope_id_filter)
            if delivery_id_filter is not None:
                self.state.mark_retrieved(delivery_id_filter)

            matching_evs = [ev for ev in all_evs if ev.ad.ad_id == ad_id]
            if delivery_id_filter is not None:
                matching_evs = [ev for ev in matching_evs if ev.delivery.delivery_id == delivery_id_filter]
            elif scope_id_filter is not None:
                matching_evs = [ev for ev in matching_evs if ev.scope.scope_id == scope_id_filter]

            vsegs = []
            seen_seg_ids: set[str] = set()
            for ev in matching_evs:
                for vs in ev.video_segments:
                    if vs.segment_report_id not in seen_seg_ids:
                        seen_seg_ids.add(vs.segment_report_id)
                        vsegs.append(vs)
                        self.state.mark_retrieved(vs.segment_report_id)

            crop_raw = args.get("crop_box")
            crop_tuple = tuple(int(x) for x in crop_raw) if crop_raw else None
            sampling = SamplingConfig(
                samples_per_interval=int(args.get("samples_per_interval", 3)),
                step_ms=int(args["step_ms"]) if args.get("step_ms") is not None else None,
                crop_box=crop_tuple,  # type: ignore[arg-type]
            )
            obs_list = self.state.media_inspector.inspect_ad_creative(
                ad=ad,
                focus=str(args.get("focus", "Inspect visible text, CTA, language, and key visual details.")),
                video_segments=vsegs,
                as_of=req.as_of,
                inspect_full_source_video=bool(args.get("inspect_full_source_video", False)),
                sampling=sampling,
            )
            self.state.visual_observations[ad_id] = obs_list
            self.state.visual_obs_epoch += 1
            return {
                "ad_id": ad.ad_id,
                "ad_source": ad.ad_source,
                "brand": ad.brand,
                "ad_copy": ad.ad_copy,
                "cta": ad.cta,
                "media_paths": ad.media_paths,
                "observations": [o.model_dump() for o in obs_list],
                "cache_stats": self.state.media_inspector.cache.stats(),
            }

        if tool_name == "evaluate_visual_approval":
            ad_id = str(args["ad_id"])
            scope_id = args.get("scope_id")
            required_detail = str(args["required_detail"])
            source_id = str(args["source_id"])
            original_text = str(args["original_text"])

            source_map = _source_text_map(b)
            if source_id not in source_map:
                return {
                    "error": "unknown_source_id",
                    "message": f"source_id '{source_id}' not valid for {req.case_id}.",
                    "valid_source_ids": sorted(source_map.keys()),
                }
            self.state.mark_retrieved(source_id, ad_id)
            if scope_id:
                self.state.mark_retrieved(scope_id)

            obs_list = self.state.visual_observations.get(ad_id, [])
            if not obs_list:
                return {
                    "error": "missing_visual_observations",
                    "message": f"Call inspect_creative_asset for {ad_id} before evaluate_visual_approval.",
                }

            prereq = VisualApprovalPrerequisite(
                ad_id=ad_id,
                scope_id=scope_id,
                required_detail=required_detail,
                approval_status="unknown",
                provenance={
                    "source_id": source_id,
                    "original_text": original_text,
                    "normalized_value": required_detail,
                    "unit": "visual_check",
                    "applicable_scope": f"{ad_id}@{scope_id}" if scope_id else ad_id,
                    "effective_on": req.as_of,
                    "reported_on": req.as_of,
                },
            )
            verdict = run_visual_approval_eval(prereq, obs_list, model_client=self.state.model_client)
            self.state.visual_verdicts.append(verdict)
            self.state.constraints_dirty = True
            self.state.constraints_epoch += 1
            return verdict.model_dump()

        if tool_name == "audit_ab_comparisons":
            comp_filter = set(args["comparison_ids"]) if args.get("comparison_ids") is not None else None
            audits_out = []
            for comp in b.comparisons:
                if comp_filter is not None and comp.comparison_id not in comp_filter:
                    continue
                self.state.mark_retrieved(comp.comparison_id)
                arms_out = []
                for arm in comp.arms:
                    self.state.mark_retrieved(*arm.delivery_ids, *arm.ad_ids, *arm.scope_ids)
                    for ev in arm.per_delivery_metrics:
                        self.state.mark_retrieved(ev.primary.source_id, ev.secondary.source_id)
                    arms_out.append(
                        {
                            "arm_id": arm.arm_id,
                            "delivery_ids": arm.delivery_ids,
                            "ad_ids": arm.ad_ids,
                            "scope_ids": arm.scope_ids,
                            "poolable": arm.poolable,
                            "pooling_blockers": arm.pooling_blockers,
                            "pooled_spend_usd": float(cents_to_decimal(arm.pooled_spend_cents))
                            if arm.pooled_spend_cents is not None
                            else None,
                            "pooled_outcomes": arm.pooled_outcomes,
                            "pooled_primary": (
                                {
                                    "name": arm.pooled_primary.name,
                                    "value": round_display_decimal(arm.pooled_primary.value, 2)
                                    if arm.pooled_primary.value is not None
                                    else None,
                                    "status": arm.pooled_primary.status,
                                }
                                if arm.pooled_primary
                                else None
                            ),
                            "pooled_secondary": (
                                {
                                    "name": arm.pooled_secondary.name,
                                    "value": round_display_decimal(arm.pooled_secondary.value, 2)
                                    if arm.pooled_secondary.value is not None
                                    else None,
                                    "status": arm.pooled_secondary.status,
                                    "meets_limit": arm.pooled_secondary.meets_limit,
                                    "numerator": arm.pooled_secondary.numerator,
                                    "denominator": arm.pooled_secondary.denominator,
                                }
                                if arm.pooled_secondary
                                else None
                            ),
                            "assignment_notes": arm.assignment_notes,
                        }
                    )
                audits_out.append(
                    {
                        "comparison_id": comp.comparison_id,
                        "reported_on": comp.reported_on,
                        "varied_elements": comp.varied_elements,
                        "held_fixed_elements": comp.held_fixed_elements,
                        "is_confounded": comp.is_confounded,
                        "confound_flags": comp.confound_flags,
                        "is_clean_single_element_test": comp.is_clean_single_element_test,
                        "is_fully_settled": comp.is_fully_settled,
                        "incomplete_evidence_flags": comp.incomplete_evidence_flags,
                        "precision_or_imbalance_notes": comp.precision_or_imbalance_notes,
                        "arms": arms_out,
                    }
                )
            return {
                "comparisons": audits_out,
                "rejected_post_cutoff_comparisons": [r.model_dump() for r in b.rejected_comparisons],
            }

        if tool_name == "get_peer_evidence":
            include_peers = bool(args.get("include_campaign_peers", True))
            if include_peers and not b.peer_deliveries:
                # Lazily load peer deliveries for campaign
                raw_peers = self.state.repo.get_peer_deliveries_for_campaign(req.campaign_id)
                if raw_peers:
                    dids = [d.delivery_id for d in raw_peers]
                    sids = [d.scope_id for d in raw_peers]
                    aids = [d.ad_id for d in raw_peers]
                    smap = self.state.repo.get_scopes_by_ids(sids)
                    amap = self.state.repo.get_ads_by_ids(aids)
                    outs = self.state.repo.get_outcome_reports(dids)
                    secs = self.state.repo.get_secondary_reports(dids)
                    lims = self.state.repo.get_ad_limits(sids)
                    vsegs = self.state.repo.get_video_segments(dids)
                    for d in raw_peers:
                        ev = evaluate_delivery(
                            delivery=d,
                            scope=smap[d.scope_id],
                            ad=amap[d.ad_id],
                            outcome_rows=[r for r in outs if r.delivery_id == d.delivery_id],
                            secondary_rows=[r for r in secs if r.delivery_id == d.delivery_id],
                            limit_rows=[r for r in lims if r.scope_id == d.scope_id],
                            video_segments=[r for r in vsegs if r.delivery_id == d.delivery_id],
                            request=req,
                        )
                        b.peer_deliveries.append(ev)
                    self.state.visible_registry = build_visible_source_registry(b)

            peers_out = []
            for ev in b.peer_deliveries:
                self.state.mark_retrieved(
                    ev.delivery.delivery_id,
                    ev.ad.ad_id,
                    ev.scope.scope_id,
                    ev.primary.source_id,
                    ev.secondary.source_id,
                )
                d = _delivery_summary(ev)
                d["scope_description"] = ev.scope.describe()
                d["ad_copy"] = ev.ad.ad_copy
                d["cta"] = ev.ad.cta
                d["comparability_note"] = "Peer benchmark only (not rollout-eligible). Check goal, audience, and window comparability."
                peers_out.append(d)

            explicit_out = []
            for ev in b.explicitly_referenced_deliveries:
                self.state.mark_retrieved(
                    ev.delivery.delivery_id,
                    ev.ad.ad_id,
                    ev.scope.scope_id,
                    ev.primary.source_id,
                    ev.secondary.source_id,
                )
                d = _delivery_summary(ev)
                d["scope_description"] = ev.scope.describe()
                explicit_out.append(d)

            return {"peer_deliveries": peers_out, "explicitly_referenced_deliveries": explicit_out}

        if tool_name == "normalize_and_validate_constraints":
            raw_payload = args["constraints_payload"]
            if isinstance(raw_payload, dict):
                unknown_keys = sorted(set(raw_payload.keys()) - set(ExtractedConstraintsPayload.model_fields.keys()))
                if unknown_keys:
                    return {
                        "error": "invalid_constraints_payload_keys",
                        "message": (
                            f"Unknown constraints_payload keys: {unknown_keys}. "
                            f"Allowed keys: {sorted(ExtractedConstraintsPayload.model_fields.keys())}. "
                            "Only call this tool when NL constraints exist beyond tabular CSV/scope/ad_limit caps."
                        ),
                    }
                merged_payload = dict(self.state.last_custom_payload)
                for k, v in raw_payload.items():
                    if v is not None and v != [] and v != {}:
                        merged_payload[k] = v
                    elif k not in merged_payload:
                        merged_payload[k] = v
                raw_payload = merged_payload
            try:
                payload = ExtractedConstraintsPayload.model_validate(raw_payload)
            except ValidationError as exc:
                errs = [
                    {
                        "loc": ".".join(str(x) for x in e.get("loc", ())),
                        "msg": e.get("msg"),
                        "type": e.get("type"),
                    }
                    for e in exc.errors()[:8]
                ]
                return {
                    "error": "invalid_constraints_payload",
                    "message": "Schema validation failed for constraints_payload. Ensure list fields are arrays, amounts are integer cents, normalized_value is a string, and provenance includes source_id, original_text, normalized_value, unit, applicable_scope.",
                    "validation_errors": errs,
                }
            if isinstance(raw_payload, dict):
                self.state.last_custom_payload = dict(raw_payload)

            # Security guard: LLM cannot mark visual_prerequisites approved/rejected without evaluate_visual_approval verdict
            verdict_map = {(v.ad_id, v.scope_id): v for v in self.state.visual_verdicts}
            verdict_by_ad = {v.ad_id: v for v in self.state.visual_verdicts}
            sanitized_vps = []
            for vp in payload.visual_prerequisites:
                if vp.approval_status in ("approved", "rejected"):
                    v = verdict_map.get((vp.ad_id, vp.scope_id)) or (verdict_by_ad.get(vp.ad_id) if vp.ad_id else None)
                    if v is None:
                        self.state.guardrail_events.append(
                            f"unverified_visual_approval_downgraded:{vp.ad_id}@{vp.scope_id}"
                        )
                        vp = vp.model_copy(update={"approval_status": "unknown"})
                    else:
                        vp = vp.model_copy(update={"approval_status": v.to_prerequisite_status()})
                sanitized_vps.append(vp)
            payload = payload.model_copy(update={"visual_prerequisites": sanitized_vps})

            norm = validate_and_ground_constraints(payload, b)
            for prov in norm.all_provenance:
                self.state.mark_retrieved(prov.source_id)
            self.state.constraints = norm
            self.state.custom_constraints_applied = True
            self.state.constraints_dirty = True
            self.state.constraints_epoch += 1
            self._sync_visual_verdicts_into_constraints()
            applied_counts = _compact_dict(
                {
                    "shared_caps": len(norm.shared_caps),
                    "block_offers": len(norm.block_offers),
                    "bundle_options": len(norm.bundle_options),
                    "aggregate_secondary_limits": len(norm.aggregate_secondary_limits),
                    "mutual_exclusions": len(norm.mutual_exclusions),
                    "min_allocations": len(norm.min_allocations),
                    "outcome_value_terms": len(norm.outcome_value_terms),
                    "incentive_terms": len(norm.incentive_terms),
                    "min_confirmed_outcomes": len(norm.min_confirmed_outcomes),
                    "whole_outcome_rules": len(norm.whole_outcome_rules),
                    "visual_prerequisites": len(norm.visual_prerequisites),
                    "test_specs": len(norm.test_specs),
                }
            )
            return {
                "ok": True,
                "applied_counts": applied_counts,
                "has_unresolved_blockers": any(u.blocks_rollout for u in norm.unresolved),
                "unresolved": [{"type": u.constraint_type, "reason": u.reason} for u in norm.unresolved],
            }

        if tool_name == "run_optimizer":
            res = self.ensure_constraints_and_optimize()
            self.state.opt_epoch += 1
            return {
                "solver_status": res.solver_status,
                "allocations": [
                    {
                        "ad_id": a.ad_variant_id,
                        "scope_id": a.scope_id,
                        "allocation_usd": float(cents_to_decimal(a.allocation_cents)),
                    }
                    for a in res.allocations
                ],
                "unallocated_budget_usd": float(cents_to_decimal(res.unallocated_budget_cents)),
                "binding_constraints": res.binding_constraints,
                "verification_passed": res.verification.passed if res.verification else None,
            }

        if tool_name == "compute_experiment_feasibility":
            try:
                spec = TestSpecConstraint.model_validate(args["test_spec"])
            except ValidationError as exc:
                errs = [
                    {"loc": ".".join(str(x) for x in e.get("loc", ())), "msg": e.get("msg")}
                    for e in exc.errors()[:6]
                ]
                return {
                    "error": "invalid_test_spec",
                    "message": "Schema validation failed for test_spec. Check integer cent fields (media_floor_per_arm_cents, setup_fee_cents) and provenance.",
                    "validation_errors": errs,
                }
            smap = _source_text_map(b)
            err = _verify_provenance(spec.provenance, smap)
            if err is not None:
                return {
                    "error": "ungrounded_test_spec",
                    "message": f"Test spec provenance failed: {err}. For question quotes use source_id='{req.case_id}'.",
                    "valid_source_ids": sorted(smap.keys()),
                }
            self.state.mark_retrieved(spec.provenance.source_id)
            if self.state.optimization_result is not None and not self.state.constraints_dirty:
                avail = self.state.optimization_result.unallocated_budget_cents
            else:
                res = self.ensure_constraints_and_optimize()
                avail = res.unallocated_budget_cents
            feas = compute_test_feasibility(spec, avail, req.as_of)
            self.state.test_feasibility_results.append(feas)
            return feas.model_dump(mode="json")

        if tool_name == "get_verified_allocation_results":
            res = self.ensure_constraints_and_optimize()
            return {
                "optimization_result": res.model_dump(mode="json"),
                "test_feasibility_results": [t.model_dump(mode="json") for t in self.state.test_feasibility_results],
                "visual_verdicts": [v.model_dump(mode="json") for v in self.state.visual_verdicts],
                "retrieved_sources_count": len(self.state.retrieved_sources),
            }

        return {"error": "unhandled_tool", "message": tool_name}
