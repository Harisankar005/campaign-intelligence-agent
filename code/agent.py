"""Bounded native function-calling campaign planning agent with deterministic locking."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .constraints import (
    ExtractedConstraintsPayload,
    _detect_unhandled_signal_constraints,
    build_tabular_baseline_constraints,
    validate_and_ground_constraints,
)
from .media import MediaInspector, MediaObservationCache
from .model_client import (
    CallBudget,
    CancelledError,
    ConfigurationError,
    ModelBudgetExhaustedError,
    ModelConfig,
    ModelRole,
    ProviderPermanentError,
    RetryExhaustedError,
    RuntimeModelClient,
    ScopedModelClient,
    estimate_request_tokens,
    redact_secrets,
)
from .optimizer import OptimizationResult, TestFeasibilityResult
from .output_schema import (
    ComparisonOutput,
    CreativeRecommendationOutput,
    EvidenceRefOutput,
    OutputCsvRow,
    build_locked_allocations,
    build_locked_decision_metrics,
    cents_to_json_usd,
    validate_output_row,
)
from .prompts import AGENT_SYSTEM_PROMPT, COMPACT_INTERPRET_SYSTEM_PROMPT, PROMPT_VERSION, SYNTHESIS_SYSTEM_PROMPT
from .repository import DatasetRepository
from .schemas import CaseEvidenceBundle, RequestRecord, cents_to_decimal, usd_to_cents
from .tools import TOOL_DECLARATIONS, CampaignToolkit, ToolCallTrace, ToolSessionState, preload_compact_evidence, select_tools_for_bundle
from .evidence import build_case_evidence

AGENT_CODE_VERSION = "phase7_agent_v3"

ExecutionStatus = Literal["success", "conservatively_blocked", "failed", "incomplete"]
ExecutionPath = Literal["compact_2call", "full_loop", "compact_escalated"]


class AgentConfig(BaseModel):
    """Configurable bounds for native tool turns, calls, time, and correction retries."""

    max_tool_turns: int = Field(default=8, ge=1, le=30)
    max_total_tool_calls: int = Field(default=20, ge=1, le=60)
    max_model_calls: int = Field(default=20, ge=1, le=40)
    max_elapsed_s: float = Field(default=120.0, gt=0.0)
    max_correction_attempts: int = Field(default=2, ge=0, le=5)
    enable_compact_path: bool = True
    allow_compact_on_mock: bool = False


class CompactInterpretationPayload(BaseModel):
    """Structured triage & constraint extraction payload for the 2-call compact path."""

    model_config = ConfigDict(extra="allow")

    requires_full_loop: bool = False
    escalation_reason: str | None = None
    has_nl_constraints: bool = False
    constraints_payload: dict[str, Any] | None = None


class AgentSynthesisPayload(BaseModel):
    """Structured synthesis returned by the model; numeric fields are locked deterministically."""

    model_config = ConfigDict(extra="allow")

    creative_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    comparisons: list[dict[str, Any]] = Field(default_factory=list)
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)
    rationale: str = ""
    # Optional fields monitored strictly to catch numeric override attempts
    allocations: list[dict[str, Any]] | None = None
    unallocated_budget_usd: Any = None

    @classmethod
    def coerce_and_validate(cls, data: dict[str, Any]) -> "AgentSynthesisPayload":
        """Normalize harmless formatting variants (e.g., null lists, dict rationale) before strict validation."""
        cleaned = dict(data)
        for list_k in ("creative_recommendations", "comparisons", "evidence_refs"):
            val = cleaned.get(list_k)
            if val is None:
                cleaned[list_k] = []
            elif isinstance(val, dict):
                cleaned[list_k] = [val]
            elif isinstance(val, list):
                cleaned[list_k] = [x for x in val if isinstance(x, dict)]
        rat = cleaned.get("rationale")
        if rat is None:
            cleaned["rationale"] = ""
        elif isinstance(rat, dict):
            cleaned["rationale"] = " ".join(f"{k}: {v}" for k, v in rat.items() if v is not None)
        elif isinstance(rat, list):
            cleaned["rationale"] = " ".join(str(x) for x in rat if x is not None)
        elif not isinstance(rat, str):
            cleaned["rationale"] = str(rat)
        return cls.model_validate(cleaned)


class AgentTrace(BaseModel):
    """Compact structured per-case runtime trace (never includes credentials or hidden CoT)."""

    case_id: str
    campaign_id: str
    as_of: str
    prompt_version: str = PROMPT_VERSION
    agent_code_version: str = AGENT_CODE_VERSION
    execution_path: ExecutionPath | None = None
    execution_status: ExecutionStatus
    solver_status: str | None = None
    verification_passed: bool | None = None
    tool_turns_used: int = 0
    total_tool_calls: int = 0
    model_calls_used: int = 0
    correction_attempts_used: int = 0
    elapsed_ms: int = 0
    budget_exhausted_reason: str | None = None
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    guardrail_events: list[str] = Field(default_factory=list)
    media_cache_stats: dict[str, int] = Field(default_factory=dict)
    visual_observations_count: int = 0
    visual_verdicts: list[dict[str, Any]] = Field(default_factory=list)
    usage_summary: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CaseExecutionResult(BaseModel):
    """Full result of executing one request through CampaignAgent."""

    case_id: str
    execution_status: ExecutionStatus
    output_row: OutputCsvRow | None = None
    csv_dict: dict[str, str] | None = None
    trace: AgentTrace
    error: str | None = None


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.I)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text, tolerating optional Markdown fences, think tags, or brief prose."""
    txt = _THINK_RE.sub("", raw_text).strip()
    if not txt:
        raise ValueError("Empty model response.")
    for candidate in (txt, *(_FENCE_RE.findall(txt))):
        s = candidate.strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    decoder = json.JSONDecoder()
    idx = txt.find("{")
    while idx != -1:
        try:
            parsed, _ = decoder.raw_decode(txt, idx)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        idx = txt.find("{", idx + 1)
    raise ValueError("Expected top-level JSON object.")


_NL_CONSTRAINT_KEYWORDS = (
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
    "at least ",
    "minimum",
    "whole outcome",
    "round",
    "floor",
    "only if",
    "explicitly labeled",
    "contribution",
    "incentive",
    "deduplicat",
    "provisional",
)

_VISUAL_KEYWORDS = (
    "visual",
    "image",
    "video",
    "carousel",
    "screenshot",
    "frame",
    "opening",
    "logo",
    "label",
    "visible",
    "shown",
    "graphic",
    "footage",
    "shot",
    "clip",
    "caption",
    "inspect",
    "thumbnail",
    "crop",
)

_TEST_FEASIBILITY_KEYWORDS = (
    "media floor",
    "setup",
    "per arm",
    "test slot",
    "test quote",
    "recipients",
    "test cost",
    "available per arm",
    "how many days",
    "deadline support",
    "fit in the remaining",
    "whether the budget",
)


def is_straightforward_request(bundle: CaseEvidenceBundle) -> tuple[bool, str]:
    """Conservatively classify whether a request qualifies for the 2-call compact path."""
    req = bundle.request
    base = build_tabular_baseline_constraints(bundle)
    if _detect_unhandled_signal_constraints(bundle, base):
        return False, "unhandled_signal_constraints"
    if req.objective == "net_value" and req.outcome_value_cents is None:
        return False, "net_value_requires_term_resolution"
    if bundle.explicitly_referenced_deliveries or re.search(r"\bdelivery_\d+\b", req.question):
        return False, "explicit_delivery_reference"

    texts = [req.question.lower()]
    for ev in bundle.deliveries:
        if ev.active_limit is not None:
            texts.append(ev.active_limit.reason.lower())
    joined = "\n".join(texts)

    if any(k in joined for k in _NL_CONSTRAINT_KEYWORDS):
        return False, "nl_constraint_signal"
    if any(k in joined for k in _VISUAL_KEYWORDS):
        return False, "visual_inspection_signal"
    if any(k in joined for k in _TEST_FEASIBILITY_KEYWORDS):
        return False, "test_feasibility_signal"
    if any(k in req.question.lower() for k in ("peer", "competitor")):
        return False, "peer_benchmark_signal"
    return True, "straightforward_tabular_allocation"


def _build_initial_user_prompt(req: RequestRecord, preloaded_evidence: dict[str, Any] | None = None) -> str:
    val_s = cents_to_decimal(req.outcome_value_cents) if req.outcome_value_cents is not None else "unspec"
    base = (
        f"Request `{req.case_id}` (campaign `{req.campaign_id}`): as_of={req.as_of}, deadline={req.decision_deadline}, "
        f"budget=${req.budget_usd}, obj={req.objective}({req.success_event}), val={val_s}, "
        f"inc=${cents_to_decimal(req.incentive_cost_cents)}, guard={req.secondary_metric}{req.secondary_operator}{req.secondary_limit_pct}%\n"
        f"Question (source_id={req.case_id}): {req.question}\n"
    )
    if preloaded_evidence is not None:
        ev_json = json.dumps(preloaded_evidence, ensure_ascii=False, separators=(",", ":"))
        base += f"Evidence(<=as_of): {ev_json}\n"
    base += "Verify constraints, optimize, and return final JSON."
    return base


def _compact_tool_history_for_tpm(messages: list[dict[str, Any]], max_chars: int = 12000) -> list[dict[str, Any]]:
    """Trim verbose earlier tool response payloads when message history grows."""
    total_chars = sum(len(json.dumps(m.get("response_dict") or m.get("content", ""), ensure_ascii=False)) for m in messages)
    if total_chars <= max_chars:
        return messages
    compacted: list[dict[str, Any]] = []
    # Keep index 0 (initial user prompt) and last 2 messages intact; trim earlier tool responses
    cutoff_idx = max(1, len(messages) - 2)
    for idx, m in enumerate(messages):
        if idx < cutoff_idx and m.get("role") == "tool" and isinstance(m.get("response_dict"), dict):
            rd = m["response_dict"]
            slim: dict[str, Any] = {}
            for k in ("error", "message", "has_unresolved_blockers", "solver_status", "unallocated_budget_cents"):
                if k in rd:
                    slim[k] = rd[k]
            if "deliveries" in rd:
                slim["deliveries_count"] = len(rd["deliveries"])
            if "observations" in rd:
                slim["observations"] = rd["observations"]
            if not slim:
                slim = {"summary": "prior_tool_result_compacted"}
            mc = dict(m)
            mc["response_dict"] = slim
            mc["content"] = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
            compacted.append(mc)
        else:
            compacted.append(m)
    return compacted


def _build_synthesis_context(state: ToolSessionState) -> str:
    """Build ultra-compact verified deterministic state for grounded synthesis/repair."""
    opt = state.optimization_result
    assert opt is not None
    b = state.bundle
    req = b.request

    locked_allocs = [
        {"ad": a.ad_variant_id, "sc": a.scope.scope_id, "usd": a.allocation_usd}
        for a in build_locked_allocations(opt)
    ]
    locked_metrics = [
        {k: v for k, v in m.model_dump().items() if v is not None}
        for m in build_locked_decision_metrics(b, state.constraints)
    ]
    comparisons_ctx = [
        {
            k: v
            for k, v in {
                "id": c.comparison_id,
                "rep": c.reported_on,
                "var": c.varied_elements,
                "fix": c.held_fixed_elements,
                "conf": c.is_confounded,
                "flags": c.confound_flags or None,
                "clean": c.is_clean_single_element_test,
                "set": c.is_fully_settled,
                "inc": c.incomplete_evidence_flags or None,
                "notes": c.precision_or_imbalance_notes or None,
                "arms": [
                    {
                        ak: av
                        for ak, av in {
                            "id": a.arm_id,
                            "ads": a.ad_ids,
                            "scs": a.scope_ids,
                            "pool": a.poolable,
                            "usd": float(cents_to_decimal(a.pooled_spend_cents))
                            if a.pooled_spend_cents is not None
                            else None,
                            "n": a.pooled_outcomes,
                            "p": float(a.pooled_primary.value)
                            if a.pooled_primary and a.pooled_primary.value is not None
                            else None,
                            "pst": a.pooled_primary.status if a.pooled_primary else None,
                            "s": float(a.pooled_secondary.value)
                            if a.pooled_secondary and a.pooled_secondary.value is not None
                            else None,
                            "sst": a.pooled_secondary.status if a.pooled_secondary else None,
                            "ok": a.pooled_secondary.meets_limit if a.pooled_secondary else None,
                        }.items()
                        if av is not None and av != []
                    }
                    for a in c.arms
                ],
            }.items()
            if v is not None and v != []
        }
        for c in b.comparisons
        if c.is_visible_at_cutoff
    ]

    summary = {
        k: v
        for k, v in {
            "case_id": req.case_id,
            "question": req.question,
            "as_of": req.as_of,
            "solver_status": opt.solver_status,
            "allocs": locked_allocs,
            "unalloc_usd": cents_to_json_usd(opt.unallocated_budget_cents),
            "binding": opt.binding_constraints,
            "agg_checks": [c.model_dump(mode="json") for c in opt.aggregate_secondary_checks] or None,
            "unresolved": [u.model_dump(mode="json") for u in state.constraints.unresolved] or None,
            "metrics": locked_metrics,
            "test_feasibility": [t.model_dump(mode="json") for t in state.test_feasibility_results] or None,
            "comparisons": comparisons_ctx or None,
            "visual_verdicts": [v.model_dump(mode="json") for v in state.visual_verdicts] or None,
            "retrieved_source_ids": sorted(state.retrieved_sources),
        }.items()
        if v is not None
    }
    return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))


class CampaignAgent:
    """Bounded native function-calling agent with deterministic optimization & output locking."""

    def __init__(
        self,
        *,
        repo: DatasetRepository,
        model_client: RuntimeModelClient,
        media_inspector: MediaInspector | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self.repo = repo
        self.model_client = model_client
        self.config = config or AgentConfig()
        self.media_inspector = media_inspector or MediaInspector(
            dataset_dir=repo.dataset_dir,
            model_client=model_client,
            cache=MediaObservationCache(),
        )

    def run_case(self, request: RequestRecord) -> CaseExecutionResult:
        """Execute one marketing request end-to-end with preloaded evidence, compact/full routing, and strict verification."""
        t_start = time.monotonic()
        budget = CallBudget(self.config.max_model_calls)
        case_client = ScopedModelClient(self.model_client, budget)
        case_inspector = MediaInspector(
            dataset_dir=self.media_inspector.dataset_dir,
            model_client=case_client,
            cache=self.media_inspector.cache,
            prompt_version=self.media_inspector.prompt_version,
        )
        bundle = build_case_evidence(self.repo, request)
        use_compact = (
            self.config.enable_compact_path
            and (self.model_client.config.provider != "mock" or self.config.allow_compact_on_mock)
            and is_straightforward_request(bundle)[0]
        )

        exec_path: ExecutionPath = "compact_2call" if use_compact else "full_loop"
        synth_role: ModelRole = "compact" if use_compact else "primary"
        loop_tools = TOOL_DECLARATIONS if self.model_client.config.provider == "mock" else select_tools_for_bundle(bundle)

        for case_restart in range(2):
            state = ToolSessionState(
                repo=self.repo,
                bundle=bundle,
                media_inspector=case_inspector,
                model_client=case_client,
            )
            preloaded = preload_compact_evidence(state, include_deliveries=(not use_compact))
            toolkit = CampaignToolkit(state)

            tool_turns = 0
            total_calls = 0
            corrections = 0
            budget_exhausted_reason: str | None = None
            last_model_text = ""
            restart_needed = False
            if case_restart > 0:
                state.guardrail_events.append("safe_case_restart_after_midcase_model_error")

            run_full_loop = not use_compact
            if use_compact:
                # Call 1: Genuine structured LLM interpretation & triage on preloaded compact evidence
                try:
                    raw_interp = case_client.complete_json(
                        COMPACT_INTERPRET_SYSTEM_PROMPT,
                        _build_initial_user_prompt(request, preloaded),
                        "CompactInterpretationPayload",
                        role="compact",
                    )
                    interp = CompactInterpretationPayload.model_validate(_extract_json_object(raw_interp))
                    if interp.requires_full_loop:
                        state.guardrail_events.append(
                            f"compact_escalated_to_full_loop:{interp.escalation_reason or 'model_requested'}"
                        )
                        run_full_loop = True
                    elif interp.has_nl_constraints and interp.constraints_payload:
                        try:
                            payload = ExtractedConstraintsPayload.model_validate(interp.constraints_payload)
                            norm = validate_and_ground_constraints(payload, bundle)
                            if any(u.blocks_rollout for u in norm.unresolved):
                                state.guardrail_events.append("compact_escalated_to_full_loop:unresolved_constraints")
                                run_full_loop = True
                            else:
                                for prov in norm.all_provenance:
                                    state.mark_retrieved(prov.source_id)
                                state.constraints = norm
                                state.custom_constraints_applied = True
                                state.constraints_dirty = True
                                state.constraints_epoch += 1
                        except Exception:
                            state.guardrail_events.append("compact_escalated_to_full_loop:constraint_validation_error")
                            run_full_loop = True
                except ModelBudgetExhaustedError as exc:
                    budget_exhausted_reason = str(exc)
                    state.guardrail_events.append("budget_exhausted:max_model_calls")
                except (RetryExhaustedError, ProviderPermanentError, ConfigurationError, CancelledError) as exc:
                    return self._build_failure_result(
                        state=state,
                        error=redact_secrets(str(exc)),
                        tool_turns=tool_turns,
                        total_calls=total_calls,
                        model_calls=budget.snapshot(),
                        corrections=corrections,
                        budget_exhausted_reason=budget_exhausted_reason,
                        t_start=t_start,
                        execution_path=exec_path,
                    )
                except Exception:
                    state.guardrail_events.append("compact_escalated_to_full_loop:interpret_parse_error")
                    run_full_loop = True

                if run_full_loop:
                    exec_path = "compact_escalated"
                    synth_role = "primary"
                    preloaded = preload_compact_evidence(state, include_deliveries=True)

            if run_full_loop and budget_exhausted_reason is None:
                messages: list[dict[str, Any]] = [
                    {"role": "user", "content": _build_initial_user_prompt(request, preloaded)}
                ]

                # 1. Model-driven bounded native tool-calling loop
                while True:
                    elapsed = time.monotonic() - t_start
                    if elapsed >= self.config.max_elapsed_s:
                        budget_exhausted_reason = f"max_elapsed_s_reached ({elapsed:.2f}s >= {self.config.max_elapsed_s}s)"
                        state.guardrail_events.append("budget_exhausted:elapsed_time")
                        break
                    if tool_turns >= self.config.max_tool_turns:
                        budget_exhausted_reason = f"max_tool_turns_reached ({tool_turns})"
                        state.guardrail_events.append("budget_exhausted:max_tool_turns")
                        break
                    if budget.snapshot() >= self.config.max_model_calls:
                        budget_exhausted_reason = f"max_model_calls_reached ({budget.snapshot()})"
                        state.guardrail_events.append("budget_exhausted:max_model_calls")
                        break

                    send_msgs = messages
                    if estimate_request_tokens(AGENT_SYSTEM_PROMPT, send_msgs, tools=loop_tools) > 5500:
                        send_msgs = _compact_tool_history_for_tpm(messages)

                    try:
                        resp = case_client.generate_with_tools(
                            system_prompt=AGENT_SYSTEM_PROMPT,
                            messages=send_msgs,
                            tools=loop_tools,
                            role="primary",
                        )
                    except ModelBudgetExhaustedError as exc:
                        budget_exhausted_reason = str(exc)
                        state.guardrail_events.append("budget_exhausted:max_model_calls")
                        break
                    except ProviderPermanentError as exc:
                        if case_restart == 0 and tool_turns > 0 and budget.snapshot() < self.config.max_model_calls:
                            restart_needed = True
                            break
                        return self._build_failure_result(
                            state=state,
                            error=redact_secrets(str(exc)),
                            tool_turns=tool_turns,
                            total_calls=total_calls,
                            model_calls=budget.snapshot(),
                            corrections=corrections,
                            budget_exhausted_reason=budget_exhausted_reason,
                            t_start=t_start,
                            execution_path=exec_path,
                        )
                    except (
                        RetryExhaustedError,
                        ConfigurationError,
                        CancelledError,
                    ) as exc:
                        return self._build_failure_result(
                            state=state,
                            error=redact_secrets(str(exc)),
                            tool_turns=tool_turns,
                            total_calls=total_calls,
                            model_calls=budget.snapshot(),
                            corrections=corrections,
                            budget_exhausted_reason=budget_exhausted_reason,
                            t_start=t_start,
                            execution_path=exec_path,
                        )

                    last_model_text = resp.text or ""
                    messages.append(
                        {
                            "role": "assistant",
                            "content": resp.text,
                            "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
                            "raw_content": resp.raw_content,
                        }
                    )

                    if not resp.tool_calls:
                        break

                    tool_turns += 1
                    stop_after_turn = False
                    for tc in resp.tool_calls:
                        if total_calls >= self.config.max_total_tool_calls:
                            budget_exhausted_reason = f"max_total_tool_calls_reached ({total_calls})"
                            state.guardrail_events.append("budget_exhausted:max_total_tool_calls")
                            tool_res = {
                                "error": "tool_call_budget_exhausted",
                                "message": "Maximum tool calls reached; finalize using verified evidence.",
                            }
                            stop_after_turn = True
                        else:
                            total_calls += 1
                            declared_names = {t.name for t in loop_tools}
                            if self.model_client.config.provider != "mock" and tc.name not in declared_names:
                                tool_res = {
                                    "error": "tool_not_declared",
                                    "message": f"Tool '{tc.name}' is not needed/declared for this request. Use ONLY: {sorted(declared_names)}.",
                                }
                            else:
                                try:
                                    tool_res = toolkit.execute(tc.name, tc.arguments, turn=tool_turns, call_id=tc.call_id)
                                except ModelBudgetExhaustedError as exc:
                                    budget_exhausted_reason = str(exc)
                                    state.guardrail_events.append("budget_exhausted:max_model_calls")
                                    tool_res = {
                                        "error": "model_budget_exhausted",
                                        "message": str(exc),
                                    }
                                    stop_after_turn = True

                        messages.append(
                            {
                                "role": "tool",
                                "name": tc.name,
                                "tool_call_id": tc.call_id,
                                "response_dict": tool_res,
                                "content": json.dumps(tool_res, ensure_ascii=False),
                            }
                        )
                    if stop_after_turn:
                        break
                    if (
                        self.model_client.config.provider != "mock"
                        and state.optimization_result is not None
                        and not state.constraints_dirty
                        and any(tc.name == "run_optimizer" for tc in resp.tool_calls)
                        and state.optimization_result.solver_status != "failed"
                        and not state.constraints.unresolved
                    ):
                        # Deterministic solve succeeded cleanly; jump directly to schema-free complete_json synthesis
                        break
                    # Skip extra round-trip just to call run_optimizer when constraints are validated and no visual/peer/feasibility tools remain
                    if (
                        self.model_client.config.provider != "mock"
                        and any(tc.name == "normalize_and_validate_constraints" for tc in resp.tool_calls)
                        and state.custom_constraints_applied
                        and not state.constraints.unresolved
                        and not any(
                            t.name in ("inspect_creative_asset", "evaluate_visual_approval", "get_peer_evidence", "compute_experiment_feasibility")
                            for t in loop_tools
                        )
                    ):
                        break

            if restart_needed:
                continue
            break

        # 2. Mandatory deterministic verification gate outside model control
        saw_opt_in_loop = state.optimization_result is not None and not state.constraints_dirty
        opt_res = toolkit.ensure_constraints_and_optimize()
        if opt_res.solver_status == "failed" or (opt_res.verification and not opt_res.verification.passed):
            err = f"Deterministic verification failed: {opt_res.verification.violations if opt_res.verification else opt_res.solver_status}"
            return self._build_failure_result(
                state=state,
                error=err,
                tool_turns=tool_turns,
                total_calls=total_calls,
                model_calls=budget.snapshot(),
                corrections=corrections,
                budget_exhausted_reason=budget_exhausted_reason,
                t_start=t_start,
                execution_path=exec_path,
            )

        # 3. Parse or run bounded structured synthesis
        synthesis: AgentSynthesisPayload | None = None
        allow_direct_synth = saw_opt_in_loop or self.model_client.config.provider == "mock"
        if last_model_text.strip() and budget_exhausted_reason is None and allow_direct_synth:
            try:
                parsed_obj = _extract_json_object(last_model_text)
                synthesis = AgentSynthesisPayload.coerce_and_validate(parsed_obj)
            except Exception:
                synthesis = None

        if synthesis is None:
            # If model calls / elapsed time already exhausted before synthesis could run, mark incomplete
            if budget.snapshot() >= self.config.max_model_calls or (time.monotonic() - t_start) >= self.config.max_elapsed_s or budget_exhausted_reason is not None:
                return self._build_incomplete_result(
                    state=state,
                    reason=budget_exhausted_reason or "model_budget_exhausted_before_synthesis",
                    tool_turns=tool_turns,
                    total_calls=total_calls,
                    model_calls=budget.snapshot(),
                    corrections=corrections,
                    t_start=t_start,
                )

            synth_ctx = _build_synthesis_context(state)
            repair_hint = ""
            while corrections <= self.config.max_correction_attempts and budget.snapshot() < self.config.max_model_calls:
                try:
                    raw_synth = case_client.complete_json(
                        SYNTHESIS_SYSTEM_PROMPT,
                        f"Verified case state JSON:\n{synth_ctx}{repair_hint}",
                        "AgentSynthesisPayload",
                        role=synth_role,
                    )
                    parsed_obj = _extract_json_object(raw_synth)
                    synthesis = AgentSynthesisPayload.coerce_and_validate(parsed_obj)
                    break
                except ModelBudgetExhaustedError as exc:
                    budget_exhausted_reason = str(exc)
                    state.guardrail_events.append("budget_exhausted:max_model_calls")
                    return self._build_incomplete_result(
                        state=state,
                        reason=budget_exhausted_reason,
                        tool_turns=tool_turns,
                        total_calls=total_calls,
                        model_calls=budget.snapshot(),
                        corrections=corrections,
                        t_start=t_start,
                    )
                except (RetryExhaustedError, ProviderPermanentError, ConfigurationError, CancelledError) as exc:
                    return self._build_failure_result(
                        state=state,
                        error=redact_secrets(str(exc)),
                        tool_turns=tool_turns,
                        total_calls=total_calls,
                        model_calls=budget.snapshot(),
                        corrections=corrections,
                        budget_exhausted_reason=budget_exhausted_reason,
                        t_start=t_start,
                    )
                except Exception as exc:
                    corrections += 1
                    state.guardrail_events.append(f"synthesis_schema_repair:{type(exc).__name__}")
                    repair_hint = f"\nPrevious JSON was invalid ({exc}). Return ONLY valid JSON matching AgentSynthesisPayload."

        if synthesis is None:
            if budget.snapshot() >= self.config.max_model_calls:
                return self._build_incomplete_result(
                    state=state,
                    reason=budget_exhausted_reason or f"max_model_calls_reached ({budget.snapshot()})",
                    tool_turns=tool_turns,
                    total_calls=total_calls,
                    model_calls=budget.snapshot(),
                    corrections=corrections,
                    t_start=t_start,
                )
            return self._build_failure_result(
                state=state,
                error="Synthesis failed after bounded schema correction attempts.",
                tool_turns=tool_turns,
                total_calls=total_calls,
                model_calls=budget.snapshot(),
                corrections=corrections,
                budget_exhausted_reason=budget_exhausted_reason,
                t_start=t_start,
            )

        # 4. Assemble and validate final output row with deterministic numeric locking
        output_row, row_errors = self._assemble_and_lock_output(state, opt_res, synthesis)

        # Bounded correction pass if synthesis had invalid citations and budget permits
        if row_errors and corrections < self.config.max_correction_attempts and budget.snapshot() < self.config.max_model_calls:
            corrections += 1
            try:
                raw_fix = case_client.complete_json(
                    SYNTHESIS_SYSTEM_PROMPT,
                    (
                        f"Verified case state JSON:\n{_build_synthesis_context(state)}\n"
                        f"Validation errors in your previous response: {row_errors}\n"
                        "Fix ONLY creative_recommendations, comparisons, evidence_refs (using ONLY retrieved_source_ids), and rationale."
                    ),
                    "AgentSynthesisPayload",
                    role=synth_role,
                )
                synthesis_fixed = AgentSynthesisPayload.coerce_and_validate(_extract_json_object(raw_fix))
                output_row, row_errors = self._assemble_and_lock_output(state, opt_res, synthesis_fixed)
            except ModelBudgetExhaustedError as exc:
                budget_exhausted_reason = str(exc)
                state.guardrail_events.append("budget_exhausted:max_model_calls")
            except (RetryExhaustedError, ProviderPermanentError, ConfigurationError, CancelledError) as exc:
                return self._build_failure_result(
                    state=state,
                    error=redact_secrets(str(exc)),
                    tool_turns=tool_turns,
                    total_calls=total_calls,
                    model_calls=budget.snapshot(),
                    corrections=corrections,
                    budget_exhausted_reason=budget_exhausted_reason,
                    t_start=t_start,
                )
            except Exception as exc:
                state.guardrail_events.append(f"citation_repair_parse_error:{type(exc).__name__}")

        if row_errors:
            return self._build_failure_result(
                state=state,
                error=f"Output validation failed: {row_errors}",
                tool_turns=tool_turns,
                total_calls=total_calls,
                model_calls=budget.snapshot(),
                corrections=corrections,
                budget_exhausted_reason=budget_exhausted_reason,
                t_start=t_start,
            )

        exec_status: ExecutionStatus = "success"
        if opt_res.solver_status == "blocked":
            exec_status = "conservatively_blocked"
        elif opt_res.solver_status in ("timed_out", "feasible_not_proven_optimal"):
            exec_status = "incomplete"

        csv_dict = output_row.to_csv_dict()
        trace = self._build_trace(
            state=state,
            exec_status=exec_status,
            tool_turns=tool_turns,
            total_calls=total_calls,
            model_calls=budget.snapshot(),
            corrections=corrections,
            budget_exhausted_reason=budget_exhausted_reason,
            t_start=t_start,
            error=None,
            execution_path=exec_path,
        )
        return CaseExecutionResult(
            case_id=request.case_id,
            execution_status=exec_status,
            output_row=output_row,
            csv_dict=csv_dict,
            trace=trace,
        )

    def _assemble_and_lock_output(
        self,
        state: ToolSessionState,
        opt_res: OptimizationResult,
        synthesis: AgentSynthesisPayload,
    ) -> tuple[OutputCsvRow, list[str]]:
        """Lock all numerical outputs deterministically and validate all prose/citations."""
        b = state.bundle
        req = b.request

        # 1. Locked deterministic numbers
        locked_allocs = build_locked_allocations(opt_res)
        locked_unalloc = cents_to_json_usd(opt_res.unallocated_budget_cents)
        locked_metrics = build_locked_decision_metrics(b, state.constraints)

        # Detect if LLM attempted to alter verified allocation amounts or unallocated budget
        if synthesis.allocations is not None:
            exp_map = {(a.ad_variant_id, a.scope.scope_id): usd_to_cents(a.allocation_usd) for a in locked_allocs}
            got_map: dict[tuple[str, str], int] = {}
            for item in synthesis.allocations:
                try:
                    sc = item.get("scope", {})
                    sid = sc.get("scope_id") if isinstance(sc, dict) else item.get("scope_id")
                    ad_id = item.get("ad_variant_id") or item.get("ad_id")
                    amt = usd_to_cents(item.get("allocation_usd", 0))
                    if ad_id and sid:
                        got_map[(str(ad_id), str(sid))] = got_map.get((str(ad_id), str(sid)), 0) + amt
                except Exception:
                    got_map[("__invalid__", "__invalid__")] = -1
            if got_map != exp_map:
                state.guardrail_events.append("attempted_numeric_override_blocked:allocations")

        if synthesis.unallocated_budget_usd is not None:
            try:
                if usd_to_cents(synthesis.unallocated_budget_usd) != opt_res.unallocated_budget_cents:
                    state.guardrail_events.append("attempted_numeric_override_blocked:unallocated_budget_usd")
            except Exception:
                state.guardrail_events.append("attempted_numeric_override_blocked:unallocated_budget_usd")

        # 2. Creative recommendations (grounded ad_id & retrieved source_id)
        valid_ads = {a.ad_id for a in b.campaign_ads} | {ev.ad.ad_id for ev in b.deliveries}
        creatives: list[CreativeRecommendationOutput] = []
        for raw_cr in synthesis.creative_recommendations:
            cr = dict(raw_cr)
            ad_id = cr.get("ad_variant_id")
            if ad_id is not None and ad_id not in valid_ads:
                state.guardrail_events.append(f"invalid_creative_ad_id_rejected:{ad_id}")
                continue
            src_id = cr.get("source_id")
            if src_id is not None and src_id not in state.retrieved_sources:
                state.guardrail_events.append(f"invalid_evidence_ref_rejected:creative:{src_id}")
                cr["source_id"] = None
            try:
                creatives.append(CreativeRecommendationOutput.model_validate(cr))
            except ValidationError:
                state.guardrail_events.append("invalid_creative_recommendation_dropped")

        # 3. Comparisons (validate analyzed comparison_id; lock proposed test feasibility fields)
        visible_comp_ids = {c.comparison_id for c in b.comparisons if c.is_visible_at_cutoff}
        comp_map = {c.comparison_id: c for c in b.comparisons if c.is_visible_at_cutoff}
        comparisons: list[ComparisonOutput] = []
        feas_idx = 0
        for raw_cp in synthesis.comparisons:
            cp = dict(raw_cp)
            st = cp.get("status")
            if st == "analyzed" and not cp.get("comparison_id") and (cp.get("decision_rule") or state.test_feasibility_results):
                st = "proposed"
                cp["status"] = "proposed"
            if st == "analyzed":
                cid = cp.get("comparison_id")
                if not cid or cid not in visible_comp_ids:
                    state.guardrail_events.append(f"invalid_comparison_id_rejected:{cid}")
                    continue
                comp_audit = comp_map[cid]
                # Ensure arms match actual recorded arms
                if not cp.get("arms"):
                    cp["arms"] = [a.arm_id for a in comp_audit.arms]
                if not cp.get("varied"):
                    cp["varied"] = comp_audit.varied_elements or ["variant"]
                if not cp.get("held_fixed"):
                    cp["held_fixed"] = comp_audit.held_fixed_elements or ["audience"]
                # Lock/strip test feasibility keys not applicable to analyzed comparisons
                for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                    cp.pop(k, None)
            elif st == "proposed":
                cp["comparison_id"] = None
                if state.test_feasibility_results and feas_idx < len(state.test_feasibility_results):
                    feas: TestFeasibilityResult = state.test_feasibility_results[feas_idx]
                    feas_idx += 1
                    exp_cost = cents_to_json_usd(feas.estimated_cost_cents)
                    exp_avail = cents_to_json_usd(feas.available_for_test_cents)
                    if "estimated_cost_usd" in cp and cp["estimated_cost_usd"] != exp_cost:
                        state.guardrail_events.append("attempted_numeric_override_blocked:estimated_cost_usd")
                    if "available_for_test_usd" in cp and cp["available_for_test_usd"] != exp_avail:
                        state.guardrail_events.append("attempted_numeric_override_blocked:available_for_test_usd")
                    if "fits_budget" in cp and cp["fits_budget"] != feas.fits_budget:
                        state.guardrail_events.append("attempted_numeric_override_blocked:fits_budget")
                    cp["estimated_cost_usd"] = exp_cost
                    cp["available_for_test_usd"] = exp_avail
                    cp["fits_budget"] = feas.fits_budget
                    if feas.result_deadline is not None:
                        if "fits_deadline" in cp and cp["fits_deadline"] != feas.fits_deadline:
                            state.guardrail_events.append("attempted_numeric_override_blocked:fits_deadline")
                        cp["fits_deadline"] = feas.fits_deadline
                    else:
                        cp.pop("fits_deadline", None)
            try:
                comparisons.append(ComparisonOutput.model_validate(cp))
            except ValidationError:
                state.guardrail_events.append("invalid_comparison_entry_dropped")

        if state.test_feasibility_results and not any(c.status == "proposed" for c in comparisons):
            feas = state.test_feasibility_results[-1]
            comparisons.append(
                ComparisonOutput(
                    status="proposed",
                    comparison_id=None,
                    arms=["incumbent", "variant"],
                    varied=["creative_element"],
                    held_fixed=["target_scope", "cta"],
                    estimated_cost_usd=cents_to_json_usd(feas.estimated_cost_cents),
                    available_for_test_usd=cents_to_json_usd(feas.available_for_test_cents),
                    fits_budget=feas.fits_budget,
                    fits_deadline=feas.fits_deadline,
                    decision_rule="Switch only if settled primary outcomes improve while meeting the secondary guardrail.",
                )
            )
            state.guardrail_events.append("synthesized_proposed_comparison_from_feasibility")

        # 4. Evidence refs: strictly validate against retrieved_sources & visible_registry
        ev_refs: list[EvidenceRefOutput] = []
        seen_ref_ids: set[str] = set()
        for raw_er in synthesis.evidence_refs:
            er = dict(raw_er)
            sid = er.get("source_id")
            if not sid or sid not in state.visible_registry or sid not in state.retrieved_sources:
                state.guardrail_events.append(f"invalid_evidence_ref_rejected:{sid}")
                continue
            if sid in seen_ref_ids:
                continue
            if not er.get("detail"):
                alt = er.get("description") or er.get("claim") or er.get("note") or er.get("summary") or er.get("reason")
                if alt:
                    er = {"source_id": sid, "detail": str(alt)}
            else:
                er = {"source_id": sid, "detail": str(er["detail"])}
            seen_ref_ids.add(sid)
            try:
                ev_refs.append(EvidenceRefOutput.model_validate(er))
            except ValidationError:
                state.guardrail_events.append(f"invalid_evidence_ref_schema:{sid}")

        # Ensure essential retrieved provenance is represented when valid
        if not ev_refs:
            if req.case_id in state.retrieved_sources:
                ev_refs.append(
                    EvidenceRefOutput(
                        source_id=req.case_id,
                        detail=f"Budget ${req.budget_usd}, objective={req.objective}, cutoff={req.as_of}.",
                    )
                )
                seen_ref_ids.add(req.case_id)
            for item in opt_res.allocations:
                if item.scope_id in state.retrieved_sources and item.scope_id not in seen_ref_ids:
                    ev_refs.append(
                        EvidenceRefOutput(
                            source_id=item.scope_id,
                            detail=f"Funded eligible scope for {item.ad_variant_id}.",
                        )
                    )
                    seen_ref_ids.add(item.scope_id)
            for prov in opt_res.provenance_refs:
                if prov.source_id in state.retrieved_sources and prov.source_id not in seen_ref_ids:
                    ev_refs.append(
                        EvidenceRefOutput(
                            source_id=prov.source_id,
                            detail=f"{prov.applicable_scope}: {prov.normalized_value} {prov.unit}.",
                        )
                    )
                    seen_ref_ids.add(prov.source_id)
        if not ev_refs:
            # Last resort: mark request source explicitly retrieved by deterministic verifier
            state.mark_retrieved(req.case_id)
            ev_refs.append(
                EvidenceRefOutput(
                    source_id=req.case_id,
                    detail=f"Request {req.case_id}: budget=${req.budget_usd}, cutoff={req.as_of}.",
                )
            )

        rationale = synthesis.rationale.strip()
        if not rationale:
            if opt_res.solver_status == "blocked":
                rationale = f"Rollout conservatively blocked due to unresolved requirements: {', '.join(opt_res.binding_constraints)}."
            else:
                rationale = f"Verified deterministic allocation with ${locked_unalloc} unallocated under {req.objective}."

        row = OutputCsvRow(
            case_id=req.case_id,
            allocations=locked_allocs,
            unallocated_budget_usd=locked_unalloc,
            decision_metrics=locked_metrics,
            creative_recommendations=creatives,
            comparisons=comparisons,
            evidence_refs=ev_refs,
            rationale=rationale,
        )
        csv_dict = row.to_csv_dict()
        violations = validate_output_row(
            csv_dict,
            b,
            optimization_result=opt_res,
            allowed_source_ids=state.retrieved_sources,
        )
        return row, violations

    def _build_trace(
        self,
        *,
        state: ToolSessionState,
        exec_status: ExecutionStatus,
        tool_turns: int,
        total_calls: int,
        model_calls: int,
        corrections: int,
        budget_exhausted_reason: str | None,
        t_start: float,
        error: str | None,
        execution_path: ExecutionPath | None = None,
    ) -> AgentTrace:
        opt = state.optimization_result
        case_usage: dict[str, Any] = {}
        if state.model_client is not None and hasattr(state.model_client, "case_ledger"):
            case_usage = state.model_client.case_ledger.summarize()
        return AgentTrace(
            case_id=state.bundle.request.case_id,
            campaign_id=state.bundle.request.campaign_id,
            as_of=state.bundle.request.as_of,
            execution_path=execution_path,
            execution_status=exec_status,
            solver_status=opt.solver_status if opt else None,
            verification_passed=opt.verification.passed if (opt and opt.verification) else None,
            tool_turns_used=tool_turns,
            total_tool_calls=total_calls,
            model_calls_used=model_calls,
            correction_attempts_used=corrections,
            elapsed_ms=int((time.monotonic() - t_start) * 1000),
            budget_exhausted_reason=budget_exhausted_reason,
            tool_calls=state.tool_history,
            retrieved_sources=sorted(state.retrieved_sources),
            guardrail_events=state.guardrail_events,
            media_cache_stats=self.media_inspector.cache.stats(),
            visual_observations_count=sum(len(v) for v in state.visual_observations.values()),
            visual_verdicts=[v.model_dump(mode="json") for v in state.visual_verdicts],
            usage_summary=case_usage,
            error=error,
        )

    def _build_failure_result(
        self,
        *,
        state: ToolSessionState,
        error: str,
        tool_turns: int,
        total_calls: int,
        model_calls: int,
        corrections: int,
        budget_exhausted_reason: str | None,
        t_start: float,
        execution_path: ExecutionPath | None = None,
    ) -> CaseExecutionResult:
        trace = self._build_trace(
            state=state,
            exec_status="failed",
            tool_turns=tool_turns,
            total_calls=total_calls,
            model_calls=model_calls,
            corrections=corrections,
            budget_exhausted_reason=budget_exhausted_reason,
            t_start=t_start,
            error=error,
            execution_path=execution_path,
        )
        return CaseExecutionResult(
            case_id=state.bundle.request.case_id,
            execution_status="failed",
            output_row=None,
            csv_dict=None,
            trace=trace,
            error=error,
        )

    def _build_incomplete_result(
        self,
        *,
        state: ToolSessionState,
        reason: str,
        tool_turns: int,
        total_calls: int,
        model_calls: int,
        corrections: int,
        t_start: float,
        execution_path: ExecutionPath | None = None,
    ) -> CaseExecutionResult:
        trace = self._build_trace(
            state=state,
            exec_status="incomplete",
            tool_turns=tool_turns,
            total_calls=total_calls,
            model_calls=model_calls,
            corrections=corrections,
            budget_exhausted_reason=reason,
            t_start=t_start,
            error=reason,
            execution_path=execution_path,
        )
        return CaseExecutionResult(
            case_id=state.bundle.request.case_id,
            execution_status="incomplete",
            output_row=None,
            csv_dict=None,
            trace=trace,
            error=reason,
        )
