"""Independent sample verification utility (strictly for offline evaluation, never runtime)."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from pathlib import Path

from code.constraints import _detect_unhandled_signal_constraints, build_tabular_baseline_constraints
from code.evidence import build_case_evidence
from code.optimizer import optimize_plan
from code.repository import DatasetRepository
from code.schemas import cents_to_decimal, usd_to_cents


def _round_even(val: Decimal, places: int = 2) -> float:
    q = Decimal(10) ** -places
    return float(val.quantize(q, rounding=ROUND_HALF_EVEN))


def _round_up(val: Decimal, places: int = 2) -> float:
    q = Decimal(10) ** -places
    return float(val.quantize(q, rounding=ROUND_HALF_UP))


def verify_samples(dataset_dir: str | Path = "dataset") -> dict:
    """Compare Phase 1 reconstructed case metrics and eligibility against dataset/sample_output.csv."""
    ds = Path(dataset_dir)
    repo = DatasetRepository(ds)
    sample_reqs = repo.load_requests(ds / "sample_marketing_requests.csv")

    with (ds / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        sample_outs = {row["case_id"]: row for row in csv.DictReader(f)}

    total_items = 0
    exact_even_matches = 0
    missing_from_bundle = []
    discrepancies = []
    rounding_notes = []
    alloc_eligibility_mismatches = []
    total_sample_allocs = 0

    for req in sample_reqs:
        bundle = build_case_evidence(repo, req)
        out_row = sample_outs[req.case_id]
        expected_dms = json.loads(out_row["decision_metrics_json"])
        expected_allocs = json.loads(out_row["allocations_json"])

        by_key: dict[tuple[str, str], list] = {}
        for ev in bundle.deliveries:
            by_key.setdefault((ev.ad.ad_id, ev.scope.scope_id), []).append(ev)

        for alloc in expected_allocs:
            total_sample_allocs += 1
            key = (alloc["ad_variant_id"], alloc["scope"]["scope_id"])
            evs = by_key.get(key, [])
            if not evs or not any(ev.is_rollout_eligible_candidate for ev in evs):
                alloc_eligibility_mismatches.append(
                    {
                        "case_id": req.case_id,
                        "key": key,
                        "reasons": [ev.ineligibility_reasons for ev in evs],
                    }
                )

        for exp in expected_dms:
            total_items += 1
            key = (exp["ad_variant_id"], exp["scope"]["scope_id"])
            evs = by_key.get(key)
            if not evs:
                missing_from_bundle.append({"case_id": req.case_id, "key": key})
                continue

            ev = evs[0]
            issues: list[str] = []

            exp_p = exp["primary"]
            if ev.primary.status != exp_p["status"]:
                issues.append(f"primary.status got={ev.primary.status} exp={exp_p['status']}")
            if (ev.primary.value is None) != (exp_p["value"] is None):
                issues.append(f"primary.value null mismatch got={ev.primary.value} exp={exp_p['value']}")
            elif ev.primary.value is not None and exp_p["value"] is not None:
                ge = _round_even(ev.primary.value, 2)
                gu = _round_up(ev.primary.value, 2)
                exp_v = float(exp_p["value"])
                if abs(ge - exp_v) > 1e-9:
                    if abs(gu - exp_v) <= 1e-9:
                        rounding_notes.append(
                            f"{req.case_id} {key} primary: exact={ev.primary.value}, round_even={ge}, round_up={gu}, sample={exp_v}"
                        )
                    else:
                        issues.append(f"primary.value got={ge} (exact={ev.primary.value}) exp={exp_v}")

            if "spend_usd" in exp:
                got_spend = float(cents_to_decimal(ev.delivery.spend_cents))
                if abs(got_spend - float(exp["spend_usd"])) > 1e-9:
                    issues.append(f"spend_usd got={got_spend} exp={exp['spend_usd']}")
            if "qualifying_outcomes" in exp:
                if ev.primary.qualifying_outcomes != exp["qualifying_outcomes"]:
                    issues.append(
                        f"qualifying_outcomes got={ev.primary.qualifying_outcomes} exp={exp['qualifying_outcomes']}"
                    )

            exp_s = exp["secondary"]
            if ev.secondary.status != exp_s["status"]:
                issues.append(f"secondary.status got={ev.secondary.status} exp={exp_s['status']}")
            if ev.secondary.meets_limit != exp_s["meets_limit"]:
                issues.append(f"secondary.meets_limit got={ev.secondary.meets_limit} exp={exp_s['meets_limit']}")
            if (ev.secondary.value is None) != (exp_s["value"] is None):
                issues.append(f"secondary.value null mismatch got={ev.secondary.value} exp={exp_s['value']}")
            elif ev.secondary.value is not None and exp_s["value"] is not None:
                ge_s = _round_even(ev.secondary.value, 2)
                gu_s = _round_up(ev.secondary.value, 2)
                exp_sv = float(exp_s["value"])
                if abs(ge_s - exp_sv) > 1e-9:
                    if abs(gu_s - exp_sv) <= 1e-9:
                        rounding_notes.append(
                            f"{req.case_id} {key} secondary: exact={ev.secondary.value}, round_even={ge_s}, round_up={gu_s}, sample={exp_sv}"
                        )
                    else:
                        issues.append(f"secondary.value got={ge_s} (exact={ev.secondary.value}) exp={exp_sv}")

            if issues:
                discrepancies.append(
                    {
                        "case_id": req.case_id,
                        "key": key,
                        "issues": issues,
                    }
                )
            else:
                exact_even_matches += 1

    # Diagnostics on all 500 scored requests
    scored_reqs = repo.load_requests(ds / "marketing_requests.csv")
    scored_stats = Counter()
    scored_errors = []
    for req in scored_reqs:
        try:
            b = build_case_evidence(repo, req)
            scored_stats["total_cases"] += 1
            scored_stats["deliveries"] += len(b.deliveries)
            scored_stats["rollout_eligible_deliveries"] += sum(1 for d in b.deliveries if d.is_rollout_eligible_candidate)
            scored_stats["future_limits_cases"] += 1 if b.future_limits else 0
            scored_stats["peer_deliveries_loaded"] += len(b.peer_deliveries)
            scored_stats["explicit_ref_deliveries"] += len(b.explicitly_referenced_deliveries)
            scored_stats["comparisons_visible"] += len(b.comparisons)
            scored_stats["comparisons_confounded"] += sum(1 for c in b.comparisons if c.is_confounded)
            if req.objective == "net_value" and req.outcome_value_cents is None:
                scored_stats["net_value_awaiting_text_terms"] += 1
            for d in b.deliveries:
                scored_stats[f"primary_status:{d.primary.status}"] += 1
                scored_stats[f"secondary_status:{d.secondary.status}"] += 1
        except Exception as exc:
            scored_errors.append((req.case_id, repr(exc)))

    return {
        "sample_cases": len(sample_reqs),
        "sample_metric_items": total_items,
        "exact_even_matches": exact_even_matches,
        "rounding_notes": rounding_notes,
        "missing_from_bundle": missing_from_bundle,
        "discrepancies": discrepancies,
        "total_sample_allocs": total_sample_allocs,
        "alloc_eligibility_mismatches": alloc_eligibility_mismatches,
        "scored_stats": dict(sorted(scored_stats.items())),
        "scored_errors": scored_errors,
    }


def verify_sample_allocations(dataset_dir: str | Path = "dataset") -> dict:
    """Compare baseline Phase 2 MILP allocations (without LLM/vision) against sample_output.csv."""
    from fractions import Fraction

    ds = Path(dataset_dir)
    repo = DatasetRepository(ds)
    sample_reqs = repo.load_requests(ds / "sample_marketing_requests.csv")
    with (ds / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        sample_outs = {row["case_id"]: row for row in csv.DictReader(f)}

    exact_matches: list[str] = []
    objective_equivalent: list[dict] = []
    blocked_unimplemented: list[dict] = []
    discrepancies: list[dict] = []
    verifier_failures: list[str] = []

    for req in sample_reqs:
        bundle = build_case_evidence(repo, req)
        norm = build_tabular_baseline_constraints(bundle)
        norm.unresolved.extend(_detect_unhandled_signal_constraints(bundle, norm))
        res = optimize_plan(bundle, norm)

        if res.verification is None or not res.verification.passed:
            verifier_failures.append(req.case_id)

        got_map = {(a.ad_variant_id, a.scope_id): a.allocation_cents for a in res.allocations}
        got_unalloc = res.unallocated_budget_cents

        out_row = sample_outs[req.case_id]
        exp_allocs = json.loads(out_row["allocations_json"])
        exp_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): usd_to_cents(a["allocation_usd"]) for a in exp_allocs}
        exp_unalloc = usd_to_cents(out_row["unallocated_budget_usd"])

        if got_map == exp_map and got_unalloc == exp_unalloc:
            exact_matches.append(req.case_id)
            continue

        if norm.unresolved:
            blocked_unimplemented.append(
                {
                    "case_id": req.case_id,
                    "reason": [u.constraint_type for u in norm.unresolved],
                    "got": {f"{k[0]}@{k[1]}": v for k, v in got_map.items()},
                    "exp": {f"{k[0]}@{k[1]}": v for k, v in exp_map.items()},
                }
            )
            continue

        # Check objective equivalence using raw bundle deliveries
        ev_map = {(ev.ad.ad_id, ev.scope.scope_id): ev for ev in bundle.deliveries}

        def score_alloc(amap: dict[tuple[str, str], int]) -> Fraction:
            tot = Fraction(0, 1)
            for pair, cents in amap.items():
                ev = ev_map.get(pair)
                if ev and ev.primary.qualifying_outcomes is not None and ev.delivery.spend_cents > 0:
                    if req.objective == "net_value" and req.outcome_value_cents is not None:
                        net_per_out = req.outcome_value_cents - req.incentive_cost_cents
                        tot += (Fraction(net_per_out * ev.primary.qualifying_outcomes, ev.delivery.spend_cents) - 1) * cents / 100
                    else:
                        tot += Fraction(ev.primary.qualifying_outcomes, ev.delivery.spend_cents) * cents
            return tot

        got_score = score_alloc(got_map)
        exp_score = score_alloc(exp_map)
        if got_score == exp_score and got_unalloc == exp_unalloc:
            objective_equivalent.append(
                {
                    "case_id": req.case_id,
                    "score": str(float(got_score)),
                    "got": {f"{k[0]}@{k[1]}": v for k, v in got_map.items()},
                    "exp": {f"{k[0]}@{k[1]}": v for k, v in exp_map.items()},
                }
            )
        else:
            discrepancies.append(
                {
                    "case_id": req.case_id,
                    "question": req.question,
                    "got_score": str(float(got_score)),
                    "exp_score": str(float(exp_score)),
                    "got_unalloc": got_unalloc,
                    "exp_unalloc": exp_unalloc,
                    "got": {f"{k[0]}@{k[1]}": v for k, v in got_map.items()},
                    "exp": {f"{k[0]}@{k[1]}": v for k, v in exp_map.items()},
                }
            )

    return {
        "total_samples": len(sample_reqs),
        "exact_matches_count": len(exact_matches),
        "exact_matches": exact_matches,
        "objective_equivalent_count": len(objective_equivalent),
        "objective_equivalent": objective_equivalent,
        "blocked_unimplemented_count": len(blocked_unimplemented),
        "blocked_unimplemented": blocked_unimplemented,
        "discrepancies_count": len(discrepancies),
        "discrepancies": discrepancies,
        "verifier_failures": verifier_failures,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    print("=== METRICS PARITY ===")
    print(json.dumps(verify_samples(root / "dataset"), indent=2, ensure_ascii=False))
    print("\n=== PHASE 2 ALLOCATION PARITY (BASELINE WITHOUT LLM/VISION) ===")
    print(json.dumps(verify_sample_allocations(root / "dataset"), indent=2, ensure_ascii=False))
