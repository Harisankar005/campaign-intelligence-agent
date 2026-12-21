# Key Engineering & Design Decisions

## 1. Deterministic Numerics & Numeric Output Locking
LLMs are effective at interpreting natural-language constraints and inspecting creatives, but unreliable at multi-constraint arithmetic and linear optimization. This system separates responsibilities:
- All currency values are represented in **exact integer cents** (`usd_to_cents`, `ROUND_HALF_UP`) and rates use **`Decimal` / `Fraction` cross-multiplication** (never floating-point division for guardrail checks).
- The 3-pass `scipy.optimize.milp` solver maximizes primary objective value (Pass 1), maximizes secondary guardrail safety margin (Pass 2), and applies deterministic tie-breaking (Pass 3), guarded by an exact `Fraction` non-degradation constraint between passes.
- `output_schema.py` builds `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` directly from the verified `OptimizationResult` and `CaseEvidenceBundle`. The LLM synthesis step cannot overwrite locked numeric fields.

## 2. Non-Blanket Snapshot Authority
Selecting the latest snapshot with `MAX(reported_on) <= as_of` fails when an un-reconciled `Operational dashboard export` is published after an earlier `Signed seven-day reconciliation`. Both `metrics.py` and `evaluation/raw_source.py` rank snapshot authority (`signed_reconciled` / `final_reconciled` / `standard` over `provisional_or_dashboard` / `placeholder`), while allowing newer mature reconciled snapshots to supersede older ones.

## 3. Strict Pending vs. Confirmed Zero vs. Unavailable Separation
A passed `settles_on <= as_of` date does not convert a `count IS NULL` report into settled data, and a later pending row (`numerator IS NULL`) supersedes an earlier settled snapshot if re-opened for review. Confirmed `0` outcomes remain numeric `0`, whereas unsettled/missing metrics preserve `null` and status `pending`/`unavailable`.

## 4. Temporal Quarantine of Future `ad_limits`
`ad_limits` carries both `reported_on` and `effective_on`. Filtering solely by `reported_on <= as_of` leaks future spend clearances into today's budget allocation. Both `reported_on <= as_of` and `effective_on <= as_of` are required for an active limit; rows with `effective_on > as_of` are surfaced separately in `future_limits`.

## 5. Served-Interval Video Inspection & Prompt-Injection Defense
When `video_segment_metrics` records that viewers only saw a specific slice (e.g., `7800–12000 ms`), `MediaInspector` extracts frames strictly within served intervals using `ffmpeg -copyts` and verifies decoded timestamps via `showinfo` `pts_time` without interpolating across unobserved gaps. Full-source inspection is tagged `is_served_evidence=False` and cannot satisfy a rollout `VisualApprovalPrerequisite` alone. All ad copy and CTA strings are wrapped in `<untrusted_creative_text>` tags, and sparse sampling triggers an automatic `uncertain` downgrade rather than a false rejection.

## 6. Quota-Aware Routing & Audited Checkpoint Migration
To operate within strict free-tier RPM/TPM/RPD limits across Gemini, Gemma, and Groq pools:
- `ModelQuotaRouter` tracks sliding 60-second RPM/TPM windows and daily RPD counters resetting at `08:00 UTC` (`13:30 IST`), rejects single requests exceeding low TPM caps before sending, and rotates models without wasting retries on daily 429 exhaustion.
- `GeminiModelAdapter` handles per-model `FunctionResponse` role quirks (`role="user"` on `gemini-3.5*` + dynamic fallback) and strips incompatible `raw_content` thought signatures on cross-model failover.
- `migrate_checkpoints_audited` validates existing checkpoints against the independent evaluator (`evaluate_case`), preserving `PASS` results across code/model iterations while quarantining non-`PASS` checkpoints for rerun and retaining cumulative token usage in `attempt_usage_ledger.json`.
