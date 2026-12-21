# Independent Evaluator Architecture

The evaluator (`code/evaluation/main.py`, `code/evaluation/raw_source.py`, `code/evaluation/question_audit.py`) is architecturally isolated from the agent runtime: **`raw_source.py` and `question_audit.py` have zero imports from `evidence.py`, `metrics.py`, `comparisons.py`, `constraints.py`, `optimizer.py`, `output_schema.py`, `media.py`, `tools.py`, or `agent.py`.**

## Eight Verification Dimensions

For each case row in `output.csv` and its corresponding trace JSON in `trace_dir`, `evaluate_case` reconstructs ground truth independently from raw SQLite databases, briefs, request CSV rows, and `ffprobe` video durations:

1. **Temporal Integrity (`temporal_integrity`):** Verifies that neither `evidence_refs_json` nor the trace's `retrieved_sources` contains any post-cutoff (`reported_on > as_of`) or future-effective (`effective_on > as_of`) source IDs.
2. **Evidence Retrieval (`evidence_retrieval`):** Confirms a runtime trace exists, execution did not fail or stall `incomplete`, the brief/case was retrieved, `evidence_refs_json` is non-empty, and every cited `source_id` belongs to `visible_source_ids` and `retrieved_sources`.
3. **Metric Accuracy (`metric_accuracy`):** Re-computes primary and secondary metrics directly from raw SQLite snapshots using exact `Decimal` arithmetic and `ROUND_HALF_EVEN` display rounding, checking status labels (`confirmed`, `pending`, `unavailable`, `partial_window`, `projected`), `qualifying_outcomes`, `spend_usd`, and `meets_limit`.
4. **Financial Constraints (`financial_constraints`):** Verifies budget reconciliation (`sum(allocations) + unallocated == budget`), rollout eligibility (`eligible == 1`, non-peer), secondary metric compliance, and active `ad_limits`.
5. **Constraint Completeness (`constraint_completeness`):** Independently parses natural-language constraints from the raw question and active `ad_limits.reason` (shared caps, indivisible blocks, mutual exclusions, whole-outcome flooring, minimum confirmed outcomes, variant net-value terms, multi-market bundles, aggregate secondary limits, and visual prerequisites) and checks that submitted allocations satisfy them.
6. **Optimality (`optimality`):** Solves an independent SciPy MILP / discrete enumeration check on the reconstructed candidate set and flags suboptimal allocations or unnecessary unallocated budget.
7. **Comparison Validity & Experiment Feasibility (`comparison_validity`, `experiment_feasibility`):** Audits analyzed `ab_tests` for confound isolation claims or missing unsettled/pending caveats, and verifies proposed test quotes (`estimated_cost_usd`, `available_for_test_usd == unallocated_budget_usd`, `fits_budget`, and `fits_deadline`).
8. **Creative Grounding (`creative_grounding`):** Checks that recommended `ad_variant_id`s and `source_id`s exist and are visible at cutoff, verifies any cited video timestamps (`MM:SS` / `HH:MM:SS`) do not exceed `ffprobe` video duration (+500 ms tolerance), and flags visual claims/prerequisites lacking a `visual_observations_count > 0` trace.

## Verdicts & Reports

- **`PASS`**: All 8 dimensions passed with zero failures and zero review flags.
- **`FAIL`**: Any hard violation (missing row, temporal leak, metric mismatch, constraint breach, suboptimal allocation, invalid comparison claim, or invalid citation).
- **`NEEDS_REVIEW`**: Zero hard failures, but missing runtime trace, `incomplete` execution status, missing unsettled caveat, or unverified visual observation trace.

`evaluate_run` writes two Markdown reports:
- `evaluation.md`: Verdict summary, CSV file-level checks, failure/review breakdowns, and a per-case verdict table.
- `usage_report.md`: Cumulative (all recorded attempts) and final-accepted-row model calls, input/output/total tokens, and USD cost estimates (reported as `unavailable` when `MODEL_PRICING_JSON` is omitted).
