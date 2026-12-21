"""Independent Phase 5 evaluator and submission report generator (evaluation.md & usage_report.md).

Reconstructs evidence, metrics, constraints, optimality, comparisons, creative grounding, and
experiment feasibility directly from raw SQLite/CSV/brief/media sources without relying on
the agent's decision functions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

_CODE_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _CODE_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from code.evaluation.question_audit import (
    QuestionAuditSpec,
    audit_question_constraints,
    verify_optimality_and_constraints,
)
from code.evaluation.raw_source import (
    RawCaseData,
    RawDatasetReader,
    RawDelivery,
    cents_to_dec,
    eval_secondary_limit,
    probe_video_duration_ms,
    round_even,
    to_cents,
)

Verdict = Literal["PASS", "FAIL", "NEEDS_REVIEW"]

EXPECTED_CSV_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

_VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
_TIME_RANGE_RE = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")


@dataclass
class CaseEvalResult:
    case_id: str
    verdict: Verdict
    evidence_status: str
    reasoning_status: str
    decision_status: str
    failures: list[str] = field(default_factory=list)
    review_flags: list[str] = field(default_factory=list)
    checks_passed: list[str] = field(default_factory=list)


def _parse_json_cell(raw: str, col_name: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
            return None, f"{col_name}:not_array_of_objects"
        return parsed, None
    except Exception as exc:
        return None, f"{col_name}:invalid_json:{exc}"


def _extract_max_timestamp_ms(ref_text: str) -> int | None:
    matches = _TIME_RANGE_RE.findall(ref_text)
    if not matches:
        return None
    max_ms = 0
    for g1, g2, g3 in matches:
        if g3:
            sec = int(g1) * 3600 + int(g2) * 60 + int(g3)
        else:
            sec = int(g1) * 60 + int(g2)
        max_ms = max(max_ms, sec * 1000)
    return max_ms


def _check_metric_accuracy(
    case_data: RawCaseData,
    spec: QuestionAuditSpec,
    dms: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    reviews: list[str] = []
    req = case_data.request

    by_pair: dict[tuple[str, str], list[RawDelivery]] = {}
    for d in case_data.deliveries:
        by_pair.setdefault((d.ad_id, d.scope_id), []).append(d)

    bundle_pairs: set[tuple[str, str]] = {
        (lg.ad_id, lg.scope_id) for bo in spec.bundle_options for lg in bo.legs
    }

    for dm in dms:
        aid = dm.get("ad_variant_id")
        sc = dm.get("scope") or {}
        sid = sc.get("scope_id") if isinstance(sc, dict) else None
        if not aid or not sid:
            failures.append("decision_metrics:missing_ad_or_scope")
            continue
        prim = dm.get("primary") or {}
        sec = dm.get("secondary") or {}
        if prim.get("status") not in _VALID_METRIC_STATUSES or sec.get("status") not in _VALID_METRIC_STATUSES:
            failures.append(f"decision_metrics:invalid_status:{aid}@{sid}")
            continue

        if prim.get("status") == "projected":
            if (aid, sid) not in bundle_pairs:
                failures.append(f"decision_metrics:unexpected_projected_metric:{aid}@{sid}")
            continue

        ds = by_pair.get((aid, sid))
        if not ds:
            failures.append(f"decision_metrics:unknown_delivery_pair:{aid}@{sid}")
            continue

        # Check against single delivery or pooled multi-delivery pair
        matched = False
        for d in ds:
            if _delivery_matches_dm(d, dm, req, spec):
                matched = True
                break
        if not matched and len(ds) > 1:
            if _pooled_deliveries_match_dm(ds, dm, req, spec):
                matched = True
        if not matched:
            failures.append(f"decision_metrics:mismatch_vs_raw_sqlite:{aid}@{sid}")

    return failures, reviews


def _delivery_matches_dm(
    d: RawDelivery,
    dm: dict[str, Any],
    req: Any,
    spec: QuestionAuditSpec,
) -> bool:
    prim = dm["primary"]
    sec = dm["secondary"]

    # Primary value & status (re-evaluate net_value if signed contribution overrides blank CSV)
    exp_p_status = d.primary.status
    exp_p_val = d.primary.value
    if (
        req.objective == "net_value"
        and req.outcome_value_cents is None
        and d.ad_id in spec.signed_net_by_ad_cents
        and d.primary.qualifying_outcomes is not None
        and not d.primary.is_provisional
        and d.primary.status != "partial_window"
    ):
        ov = spec.signed_net_by_ad_cents[d.ad_id]
        inc = 0 if spec.signed_already_includes_incentives else req.incentive_cost_cents
        net_c = (ov - inc) * d.primary.qualifying_outcomes - d.spend_cents
        exp_p_val = Decimal(net_c) / Decimal(100)
        exp_p_status = "confirmed"

    if prim.get("status") != exp_p_status:
        return False
    if (prim.get("value") is None) != (exp_p_val is None):
        return False
    if exp_p_val is not None and abs(float(prim["value"]) - round_even(exp_p_val, 2)) > 1e-6:
        return False

    if "spend_usd" in dm and dm["spend_usd"] is not None:
        if abs(float(dm["spend_usd"]) - round_even(cents_to_dec(d.spend_cents), 2)) > 1e-6:
            return False
    if "qualifying_outcomes" in dm:
        if dm["qualifying_outcomes"] != d.primary.qualifying_outcomes:
            return False

    if sec.get("status") != d.secondary.status:
        return False
    if sec.get("meets_limit") != d.secondary.meets_limit:
        return False
    if (sec.get("value") is None) != (d.secondary.value is None):
        return False
    if d.secondary.value is not None and abs(float(sec["value"]) - round_even(d.secondary.value, 2)) > 1e-6:
        return False
    return True


def _pooled_deliveries_match_dm(
    ds: list[RawDelivery],
    dm: dict[str, Any],
    req: Any,
    spec: QuestionAuditSpec,
) -> bool:
    if not all(d.primary.status == "confirmed" and d.secondary.status == "confirmed" for d in ds):
        return False
    tot_spend = sum(d.spend_cents for d in ds)
    tot_out = sum(d.primary.qualifying_outcomes or 0 for d in ds)
    tot_num = sum(d.secondary.numerator or 0 for d in ds)
    tot_den = sum(d.secondary.denominator or 0 for d in ds)
    if tot_den <= 0:
        return False
    if "spend_usd" in dm and dm["spend_usd"] is not None:
        if abs(float(dm["spend_usd"]) - round_even(cents_to_dec(tot_spend), 2)) > 1e-6:
            return False
    if "qualifying_outcomes" in dm and dm["qualifying_outcomes"] != tot_out:
        return False

    ov = spec.signed_net_by_ad_cents.get(ds[0].ad_id, req.outcome_value_cents)
    inc = 0 if (ds[0].ad_id in spec.signed_net_by_ad_cents and spec.signed_already_includes_incentives) else req.incentive_cost_cents
    if req.objective == "max_confirmed_outcomes":
        p_val: Decimal | None = Decimal(tot_out)
    elif req.objective == "cost_per_outcome":
        p_val = Decimal(tot_spend) / Decimal(100 * tot_out) if tot_out > 0 else None
    else:
        p_val = Decimal((ov - inc) * tot_out - tot_spend) / Decimal(100) if ov is not None else None

    prim = dm["primary"]
    if (prim.get("value") is None) != (p_val is None):
        return False
    if p_val is not None and abs(float(prim["value"]) - round_even(p_val, 2)) > 1e-6:
        return False

    s_rate, s_meets = eval_secondary_limit(tot_num, tot_den, req.secondary_operator, req.secondary_limit_pct)
    sec = dm["secondary"]
    if sec.get("meets_limit") != s_meets:
        return False
    if s_rate is not None and abs(float(sec["value"]) - round_even(s_rate, 2)) > 1e-6:
        return False
    return True


def evaluate_case(
    *,
    case_data: RawCaseData,
    csv_row: dict[str, str] | None,
    trace_data: dict[str, Any] | None,
    dataset_dir: Path,
) -> CaseEvalResult:
    """Independently evaluate one scored case across all 8 Phase 5 dimensions."""
    cid = case_data.request.case_id
    failures: list[str] = []
    reviews: list[str] = []
    passed: list[str] = []

    if csv_row is None:
        return CaseEvalResult(
            case_id=cid,
            verdict="FAIL",
            evidence_status="FAIL",
            reasoning_status="FAIL",
            decision_status="FAIL",
            failures=["missing_output_row"],
        )

    # Parse JSON cells
    parsed: dict[str, list[dict[str, Any]]] = {}
    for col in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        arr, err = _parse_json_cell(csv_row.get(col, ""), col)
        if err:
            failures.append(err)
        else:
            assert arr is not None
            parsed[col] = arr

    if failures:
        return CaseEvalResult(
            case_id=cid,
            verdict="FAIL",
            evidence_status="FAIL",
            reasoning_status="FAIL",
            decision_status="FAIL",
            failures=failures,
        )

    allocs = parsed["allocations_json"]
    dms = parsed["decision_metrics_json"]
    crec = parsed["creative_recommendations_json"]
    comps = parsed["comparisons_json"]
    refs = parsed["evidence_refs_json"]
    rationale = str(csv_row.get("rationale") or "").strip()

    # 1 & 2. Temporal Integrity & Evidence Retrieval
    ev_failures: list[str] = []
    ev_reviews: list[str] = []
    retrieved_set: set[str] | None = None
    visual_approved_ads: set[str] | None = None
    visual_obs_count = 0

    if trace_data is None:
        ev_reviews.append("missing_agent_trace:cannot_verify_tool_retrieval_or_visual_inspection")
    else:
        if trace_data.get("execution_status") == "incomplete":
            ev_reviews.append(f"incomplete_execution_status:{trace_data.get('budget_exhausted_reason')}")
        elif trace_data.get("execution_status") == "failed":
            ev_failures.append(f"failed_execution_status:{trace_data.get('error')}")
        retrieved_set = set(trace_data.get("retrieved_sources") or [])
        visual_obs_count = int(trace_data.get("visual_observations_count") or 0)
        visual_approved_ads = {
            str(v.get("ad_id"))
            for v in (trace_data.get("visual_verdicts") or [])
            if v.get("status") == "approved" and v.get("ad_id")
        }
        # Check post-cutoff leakage in trace retrieved_sources
        post_leaks = retrieved_set & case_data.post_cutoff_source_ids
        if post_leaks:
            ev_failures.append(f"temporal_leak_in_trace_sources:{sorted(post_leaks)}")
        if case_data.request.campaign_id not in retrieved_set and case_data.request.case_id not in retrieved_set:
            ev_reviews.append("trace_missing_brief_or_request_retrieval")

    if not refs:
        ev_failures.append("missing_evidence_refs")
    for er in refs:
        sid = er.get("source_id")
        if not sid:
            ev_failures.append("evidence_ref_missing_source_id")
            continue
        if sid in case_data.post_cutoff_source_ids:
            ev_failures.append(f"temporal_leak_in_evidence_refs:{sid}")
        elif sid not in case_data.visible_source_ids:
            ev_failures.append(f"ungrounded_or_unknown_source_id:{sid}")
        elif retrieved_set is not None and sid not in retrieved_set:
            ev_failures.append(f"uncited_unretrieved_source_id:{sid}")

    if not ev_failures:
        passed.append("temporal_integrity")
    if not ev_failures and not ev_reviews:
        passed.append("evidence_retrieval")

    # Audit question & active ad_limits independently
    spec = audit_question_constraints(case_data)

    # 3. Metric Accuracy
    m_fail, m_rev = _check_metric_accuracy(case_data, spec, dms)
    if not m_fail and not m_rev:
        passed.append("metric_accuracy")

    # 4, 5, 6. Financial Constraints, Constraint Completeness, & Optimality
    alloc_pair_cents: dict[tuple[str, str], int] = {}
    for a in allocs:
        aid = a.get("ad_variant_id")
        sc = a.get("scope") or {}
        sid = sc.get("scope_id") if isinstance(sc, dict) else None
        amt_c = to_cents(a.get("allocation_usd"))
        if not aid or not sid or amt_c is None or amt_c < 0:
            ev_failures.append(f"invalid_allocation_entry:{a}")
            continue
        alloc_pair_cents[(aid, sid)] = alloc_pair_cents.get((aid, sid), 0) + amt_c

    unalloc_c = to_cents(csv_row.get("unallocated_budget_usd"))
    if unalloc_c is None:
        unalloc_c = -1

    opt_fail, opt_rev = verify_optimality_and_constraints(
        case_data,
        spec,
        alloc_pair_cents,
        unalloc_c,
        visual_approved_ads=visual_approved_ads,
    )
    if not opt_fail and not opt_rev:
        passed.extend(["financial_constraints", "constraint_completeness", "optimality"])

    # 7. Comparison Validity & Experiment Feasibility
    comp_fail, comp_rev = _check_comparisons_and_feasibility(
        case_data, spec, comps, unalloc_c
    )
    if not comp_fail and not comp_rev:
        passed.extend(["comparison_validity", "experiment_feasibility"])

    # 8. Creative Grounding
    cr_fail, cr_rev = _check_creative_grounding(
        case_data, spec, crec, visual_obs_count, dataset_dir
    )
    if not cr_fail and not cr_rev:
        passed.append("creative_grounding")

    if not rationale:
        opt_fail.append("empty_rationale")

    failures.extend(ev_failures + m_fail + opt_fail + comp_fail + cr_fail)
    reviews.extend(ev_reviews + m_rev + opt_rev + comp_rev + cr_rev)

    if failures:
        verdict: Verdict = "FAIL"
    elif reviews:
        verdict = "NEEDS_REVIEW"
    else:
        verdict = "PASS"

    ev_st = "FAIL" if ev_failures else ("NEEDS_REVIEW" if ev_reviews else "PASS")
    reas_st = "FAIL" if (m_fail or comp_fail or cr_fail) else ("NEEDS_REVIEW" if (m_rev or comp_rev or cr_rev) else "PASS")
    dec_st = "FAIL" if opt_fail else ("NEEDS_REVIEW" if opt_rev else "PASS")

    return CaseEvalResult(
        case_id=cid,
        verdict=verdict,
        evidence_status=ev_st,
        reasoning_status=reas_st,
        decision_status=dec_st,
        failures=failures,
        review_flags=reviews,
        checks_passed=passed,
    )


def _check_comparisons_and_feasibility(
    case_data: RawCaseData,
    spec: QuestionAuditSpec,
    comps: list[dict[str, Any]],
    unalloc_cents: int,
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    reviews: list[str] = []
    comp_map = {c.comparison_id: c for c in case_data.comparisons}
    has_proposed = False

    for cp in comps:
        st = cp.get("status")
        cid = cp.get("comparison_id")
        if st == "analyzed":
            if not cid or cid not in comp_map:
                failures.append(f"comparison:unknown_id:{cid}")
                continue
            raw_c = comp_map[cid]
            if not raw_c.is_visible:
                failures.append(f"comparison:post_cutoff:{cid}")
                continue
            finding = str(cp.get("finding") or "").lower()
            if raw_c.is_confounded and (
                ("isolated" in finding or "isolates" in finding)
                and "not isolated" not in finding
                and "confound" not in finding
                and "cannot isolate" not in finding
            ):
                failures.append(f"comparison:confounded_claimed_isolated:{cid}")
            if not raw_c.is_fully_settled and "pending" not in finding and "unsettled" not in finding and "not pool" not in finding:
                reviews.append(f"comparison:check_unsettled_caveat:{cid}")
        elif st == "proposed":
            has_proposed = True
            if cid is not None:
                failures.append(f"comparison:proposed_non_null_id:{cid}")
            if not cp.get("decision_rule"):
                failures.append("comparison:proposed_missing_decision_rule")

            # Verify feasibility math against raw test_quotes
            if spec.test_quotes:
                est_c = to_cents(cp.get("estimated_cost_usd"))
                avail_c = to_cents(cp.get("available_for_test_usd"))
                fits_b = cp.get("fits_budget")
                fits_d = cp.get("fits_deadline")
                if avail_c is not None and avail_c != unalloc_cents:
                    failures.append(f"test_feasibility:available_for_test_mismatch ({avail_c} != {unalloc_cents})")
                if est_c is None:
                    failures.append("test_feasibility:missing_estimated_cost_usd")
                else:
                    matching_q = [q for q in spec.test_quotes if q.estimated_cost_cents == est_c]
                    if not matching_q:
                        failures.append(
                            f"test_feasibility:estimated_cost_mismatch ({est_c} not in {[q.estimated_cost_cents for q in spec.test_quotes]})"
                        )
                    else:
                        q_match = matching_q[0]
                        exp_fb = unalloc_cents >= est_c
                        if fits_b is not None and fits_b != exp_fb:
                            failures.append(f"test_feasibility:fits_budget_mismatch ({fits_b} != {exp_fb})")
                        if q_match.fits_deadline is not None:
                            if fits_d is None:
                                failures.append("test_feasibility:missing_fits_deadline")
                            elif fits_d != q_match.fits_deadline:
                                failures.append(f"test_feasibility:fits_deadline_mismatch ({fits_d} != {q_match.fits_deadline})")
        else:
            failures.append(f"comparison:invalid_status:{st}")

    if spec.test_quotes and not has_proposed:
        failures.append("test_feasibility:missing_proposed_comparison_for_quoted_test")
    elif spec.expects_proposed_test and not has_proposed:
        reviews.append("expected_proposed_comparison_not_present")

    return failures, reviews


def _check_creative_grounding(
    case_data: RawCaseData,
    spec: QuestionAuditSpec,
    crec: list[dict[str, Any]],
    visual_obs_count: int,
    dataset_dir: Path,
) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    reviews: list[str] = []
    valid_ads = set(case_data.ads.keys())
    all_ads_by_id = {d.ad_id: d for d in case_data.deliveries + case_data.explicit_deliveries + case_data.peer_deliveries}

    for cr in crec:
        aid = cr.get("ad_variant_id")
        if aid is not None and aid not in valid_ads:
            failures.append(f"creative_rec:unknown_ad:{aid}")
        sid = cr.get("source_id")
        if sid is not None:
            if sid in case_data.post_cutoff_source_ids:
                failures.append(f"creative_rec:post_cutoff_source:{sid}")
            elif sid not in case_data.visible_source_ids:
                failures.append(f"creative_rec:unknown_source:{sid}")

        ref = str(cr.get("reference") or "")
        max_ts_ms = _extract_max_timestamp_ms(ref)
        if max_ts_ms is not None and aid and aid in all_ads_by_id:
            d_obj = all_ads_by_id[aid]
            for mp in d_obj.media_paths:
                if mp.lower().endswith(".mp4"):
                    dur_ms = probe_video_duration_ms(dataset_dir, mp)
                    if dur_ms is not None and max_ts_ms > dur_ms + 500:
                        failures.append(f"creative_rec:timestamp_exceeds_video_duration:{aid} ({max_ts_ms} > {dur_ms})")

    if spec.requires_visual_check and visual_obs_count == 0:
        # Check if any creative recommendation relies on visual elements without visual inspection trace
        if crec or spec.visual_prereq_ads:
            reviews.append("visual_claim_or_prereq_without_visual_observation_trace")

    return failures, reviews


def evaluate_run(
    *,
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    trace_dir: Path,
    run_summary_path: Path | None = None,
    eval_md_path: Path | None = None,
    usage_md_path: Path | None = None,
) -> dict[str, Any]:
    """Run full independent evaluation across all requests and generate evaluation.md & usage_report.md."""
    reader = RawDatasetReader(dataset_dir)
    try:
        requests = reader.load_requests(requests_csv)
        csv_rows: dict[str, dict[str, str]] = {}
        csv_file_errors: list[str] = []

        if not output_csv.exists():
            csv_file_errors.append(f"missing_output_csv:{output_csv}")
        else:
            raw_bytes = output_csv.read_bytes()
            if b"\r\n" in raw_bytes:
                csv_file_errors.append("output_csv_contains_crlf")
            with output_csv.open("r", encoding="utf-8", newline="") as f:
                dr = csv.DictReader(f)
                if tuple(dr.fieldnames or ()) != EXPECTED_CSV_COLUMNS:
                    csv_file_errors.append(f"header_mismatch:{dr.fieldnames}")
                for row in dr:
                    csv_rows[row["case_id"]] = row

        results: list[CaseEvalResult] = []
        for req in requests:
            case_data = reader.reconstruct_case(req)
            tpath = trace_dir / f"{req.case_id}.json"
            trace_data: dict[str, Any] | None = None
            if tpath.exists():
                try:
                    trace_data = json.loads(tpath.read_text(encoding="utf-8"))
                except Exception:
                    trace_data = None
            res = evaluate_case(
                case_data=case_data,
                csv_row=csv_rows.get(req.case_id),
                trace_data=trace_data,
                dataset_dir=dataset_dir,
            )
            results.append(res)
    finally:
        reader.close()

    verdict_counts = Counter(r.verdict for r in results)
    failure_reasons = Counter(f for r in results for f in r.failures)
    review_reasons = Counter(rv for r in results for rv in r.review_flags)

    summary_data: dict[str, Any] = {}
    if run_summary_path and run_summary_path.exists():
        try:
            summary_data = json.loads(run_summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_data = {}

    if eval_md_path is not None:
        write_evaluation_md(
            path=eval_md_path,
            requests_csv=requests_csv,
            output_csv=output_csv,
            trace_dir=trace_dir,
            csv_file_errors=csv_file_errors,
            results=results,
            verdict_counts=verdict_counts,
            failure_reasons=failure_reasons,
            review_reasons=review_reasons,
        )

    if usage_md_path is not None:
        write_usage_report_md(
            path=usage_md_path,
            num_requests=len(requests),
            summary_data=summary_data,
            output_rows_present=len(csv_rows),
        )

    return {
        "total_cases": len(results),
        "verdict_counts": {
            "PASS": verdict_counts.get("PASS", 0),
            "FAIL": verdict_counts.get("FAIL", 0),
            "NEEDS_REVIEW": verdict_counts.get("NEEDS_REVIEW", 0),
        },
        "csv_file_errors": csv_file_errors,
        "top_failures": failure_reasons.most_common(10),
        "top_review_flags": review_reasons.most_common(10),
    }


def _display_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except Exception:
        return p.as_posix()


def write_evaluation_md(
    *,
    path: Path,
    requests_csv: Path,
    output_csv: Path,
    trace_dir: Path,
    csv_file_errors: list[str],
    results: list[CaseEvalResult],
    verdict_counts: Counter[Verdict],
    failure_reasons: Counter[str],
    review_reasons: Counter[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# Independent Agent Evaluation Report",
        "",
        f"- **Generated (UTC):** {ts}",
        f"- **Requests CSV:** `{_display_path(requests_csv)}`",
        f"- **Evaluated Output CSV:** `{_display_path(output_csv)}`",
        f"- **Trace Directory:** `{_display_path(trace_dir)}`",
        f"- **Total Cases Evaluated:** {len(results)}",
        "",
        "## Verdict Summary",
        "",
        f"- **PASS:** {verdict_counts.get('PASS', 0)}",
        f"- **FAIL:** {verdict_counts.get('FAIL', 0)}",
        f"- **NEEDS_REVIEW:** {verdict_counts.get('NEEDS_REVIEW', 0)}",
        "",
    ]
    if csv_file_errors:
        lines.extend(["## CSV File-Level Checks", ""])
        for err in csv_file_errors:
            lines.append(f"- `FAIL`: {err}")
        lines.append("")

    if failure_reasons:
        lines.extend(["## Failure Breakdown", ""])
        for k, v in failure_reasons.most_common(20):
            lines.append(f"- `{k}`: {v}")
        lines.append("")

    if review_reasons:
        lines.extend(["## Needs-Review Breakdown", ""])
        for k, v in review_reasons.most_common(20):
            lines.append(f"- `{k}`: {v}")
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Details |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in results:
        notes = r.failures + r.review_flags
        detail = "; ".join(notes) if notes else "All 8 independent checks passed."
        detail = detail.replace("|", "\\|")
        lines.append(
            f"| {r.case_id} | {r.verdict} | {r.evidence_status} | {r.reasoning_status} | {r.decision_status} | {detail} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_usage_report_md(
    *,
    path: Path,
    num_requests: int,
    summary_data: dict[str, Any],
    output_rows_present: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    usage = summary_data.get("cumulative_usage") or summary_data.get("usage") or {}
    final_usage = summary_data.get("final_results_usage")
    attempts_recorded = summary_data.get("total_attempts_recorded")
    per_model = usage.get("per_model") or []
    total_calls = usage.get("total_calls")
    total_in = usage.get("total_input_tokens")
    total_out = usage.get("total_output_tokens")
    total_tok = usage.get("total_tokens")
    total_cost = usage.get("estimated_total_cost_usd")

    denom = num_requests if num_requests > 0 else 1
    avg_tok = f"{(total_tok / denom):.2f}" if isinstance(total_tok, int) and output_rows_present > 0 else "unavailable"
    avg_cost = (
        f"${(Decimal(str(total_cost)) / Decimal(denom)):.6f}"
        if total_cost is not None and output_rows_present > 0
        else "unavailable"
    )

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Generated (UTC):** {ts}",
        f"- **Target Requests in Dataset:** {num_requests}",
        f"- **Completed Output Rows Present:** {output_rows_present}",
        f"- **Total Recorded Case Attempts (Including Previous/Reruns):** {attempts_recorded if attempts_recorded is not None else 'unavailable'}",
        "",
    ]

    if not per_model or output_rows_present == 0:
        lines.extend(
            [
                "> **Status:** No completed live scored run usage ledger is present yet (`output.csv` has 0 rows or `run_summary.json` is absent). "
                "Zero values are not fabricated for unexecuted runs.",
                "",
            ]
        )

    lines.extend(
        [
            "## Cumulative Totals (All Attempts Including Previous Runs)",
            "",
            f"- **Total Model Calls:** {total_calls if total_calls is not None else 'unavailable'}",
            f"- **Total Input Tokens:** {total_in if total_in is not None else 'unavailable'}",
            f"- **Total Output Tokens:** {total_out if total_out is not None else 'unavailable'}",
            f"- **Total Tokens:** {total_tok if total_tok is not None else 'unavailable'}",
            f"- **Average Tokens per Request ({num_requests} requests):** {avg_tok}",
            f"- **Estimated Total Cost (USD):** {f'${total_cost}' if total_cost is not None else 'unavailable'}",
            f"- **Estimated Cost per Request ({num_requests} requests):** {avg_cost}",
            "",
        ]
    )
    if isinstance(final_usage, dict) and final_usage.get("total_calls") is not None:
        lines.extend(
            [
                "## Final Accepted Results Totals",
                "",
                f"- **Final-Row Model Calls:** {final_usage.get('total_calls')}",
                f"- **Final-Row Input Tokens:** {final_usage.get('total_input_tokens')}",
                f"- **Final-Row Output Tokens:** {final_usage.get('total_output_tokens')}",
                f"- **Final-Row Total Tokens:** {final_usage.get('total_tokens')}",
                "",
            ]
        )
    lines.extend(
        [
            "## Per-Model Breakdown (Cumulative Across All Attempts)",
            "",
            "| Provider | Model | Calls | Fallback Calls | Error Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if per_model:
        for pm in per_model:
            cost_s = f"${pm['estimated_cost_usd']}" if pm.get("estimated_cost_usd") is not None else "unavailable"
            lines.append(
                f"| {pm.get('provider')} | {pm.get('model_id')} | {pm.get('calls')} | "
                f"{pm.get('fallback_calls', 0)} | {pm.get('error_calls', 0)} | "
                f"{pm.get('input_tokens')} | {pm.get('output_tokens')} | {pm.get('total_tokens')} | {cost_s} |"
            )
    else:
        lines.append("| unavailable | unavailable | 0 | 0 | 0 | unavailable | unavailable | unavailable | unavailable |")

    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Independent Phase 5 Evaluator")
    p.add_argument("--dataset", type=Path, default=_REPO_ROOT / "dataset")
    p.add_argument("--requests", type=Path, default=None)
    p.add_argument("--sample", action="store_true", help="Evaluate sample_marketing_requests.csv")
    p.add_argument("--output-csv", type=Path, default=_REPO_ROOT / "output.csv")
    p.add_argument("--trace-dir", type=Path, default=_CODE_DIR / "evaluation" / "traces")
    p.add_argument("--run-summary", type=Path, default=None)
    p.add_argument("--eval-md", type=Path, default=_CODE_DIR / "evaluation" / "evaluation.md")
    p.add_argument("--usage-md", type=Path, default=_CODE_DIR / "evaluation" / "usage_report.md")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    req_csv = args.requests or (
        args.dataset / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    )
    run_summary = args.run_summary or (args.trace_dir / "run_summary.json")
    summary = evaluate_run(
        dataset_dir=args.dataset,
        requests_csv=req_csv,
        output_csv=args.output_csv,
        trace_dir=args.trace_dir,
        run_summary_path=run_summary,
        eval_md_path=args.eval_md,
        usage_md_path=args.usage_md,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
