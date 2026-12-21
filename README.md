# Campaign Intelligence Agent

An evidence-grounded, multimodal AI agent for marketing campaign analysis, constrained budget optimization, and independent decision verification.

Developed originally for the **HackerRank Orchestrate — December 2026** challenge (*"Are the Campaigns Working?"*) and reconstructed into a self-contained, reproducible portfolio repository with synthetic fixtures and offline CI.

---

## The Problem

Marketing agencies managing multi-channel campaigns face recurring budget-review decisions across fragmented data sources:

- **Temporal & snapshot traps:** Un-reconciled dashboard exports can appear after signed reconciliations, pending reports can remain unsettled even past expected settlement dates, and future commercial spend limits (`effective_on > as_of`) can be published before taking effect.
- **Guardrail violations:** High-volume or low-CPA ads frequently breach secondary quality limits (return rate, uninstall rate, abandonment rate, or negative net contribution after incentives).
- **Non-linear operational rules:** Requests mix tabular limits with natural-language rules—shared cross-ad caps, indivisible booking blocks, multi-market non-proratable bundles, aggregate secondary thresholds, visual approval prerequisites, and follow-up A/B test quotes.
- **Unverified LLM math:** Relying on an LLM to compute ratios, enforce constraints, or allocate budgets invites arithmetic drift and hallucinated citations.

## Key Engineering Capabilities

- **Bounded Native Tool-Calling Agent (`code/agent.py`, `code/tools.py`):** Routes straightforward tabular cases through a 2-call compact path (`compact_2call`) and escalates complex requests to a bounded tool-calling loop (`max_tool_turns=8`, `max_total_tool_calls=20`, `max_model_calls=20`) over 12 allowlisted tools.
- **Deterministic MILP Optimization & Output Locking (`code/optimizer.py`, `code/output_schema.py`):** Solves constrained budget allocation in exact integer cents via a 3-pass `scipy.optimize.milp` formulation with exact `Fraction` non-degradation guards, independent post-solve verification (`verify_allocation_plan`), and deterministic locking of `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json`.
- **Evidence Provenance & Cutoff Enforcement (`code/repository.py`, `code/metrics.py`, `code/comparisons.py`):** Opens all 8 SQLite databases strictly read-only (`mode=ro`, `PRAGMA query_only = ON`), filters reports by `as_of`, ranks snapshot authority, separates pending/zero/missing states, and audits A/B comparisons for disjoint arm pooling vs. causal confounds.
- **Multimodal Creative Inspection (`code/media.py`):** Inspects text-only ads, single images, `\n`-delimited carousels (with FFmpeg cropping), and MP4 videos strictly inside served `video_segment_metrics` intervals via `ffmpeg -copyts` and `showinfo` PTS verification, backed by a thread-safe SHA-256 `MediaObservationCache`, `<untrusted_creative_text>` prompt-injection wrapping, and a 3-state `evaluate_visual_approval` gate.
- **Independent 8-Dimension Evaluator (`code/evaluation/`):** Zero imports from runtime decision modules; independently re-reads raw SQLite, CSV, briefs, and `ffprobe` durations to score every row (`PASS`, `FAIL`, `NEEDS_REVIEW`) across temporal integrity, retrieval, metric accuracy, financial constraints, constraint completeness, optimality, comparison/test feasibility, and creative grounding.
- **Multi-Provider Routing & Quota Management (`code/model_client.py`, `code/main.py`):** Supports Gemini (`google-genai`), OpenAI (`openai`), Groq (OpenAI-compatible `groq/` routing), and `MockModelAdapter`, with `ModelQuotaRouter` (RPM/TPM/RPD + `08:00 UTC` / `13:30 IST` reset), per-case `CallBudget`, durable checkpoints, audited checkpoint migration (`--migrate-checkpoints`), and automatic secret redaction.

---

## System Architecture

```mermaid
flowchart TD
    A[Request CSV + Campaign Briefs + 8 Read-Only SQLite DBs + Local Media] --> B[DatasetRepository<br/>mode=ro + PRAGMA query_only]
    B --> C[metrics.py & comparisons.py<br/>Cutoff, Snapshot Authority, A/B Pooling]
    C --> D[evidence.py<br/>CaseEvidenceBundle]
    D --> E{is_straightforward_request?}
    E -->|Yes: compact_2call| F[Compact Triage Call]
    F -->|Needs Tools| G[Bounded Tool-Calling Loop]
    F -->|Straightforward| H[Deterministic Constraints & MILP]
    E -->|No: full_loop| G
    G --> I[CampaignToolkit: 12 Allowlisted Tools]
    I --> J[constraints.py<br/>Quote/Source Grounding]
    I --> K[media.py<br/>FFmpeg/FFprobe + SHA-256 Cache]
    J --> L[optimizer.py<br/>3-Pass SciPy MILP + Fraction Guard]
    K --> L
    L --> M[verify_allocation_plan<br/>Post-Solve Gate]
    H --> M
    M --> N[Locked Numeric Output<br/>output_schema.py]
    N --> O[Grounded Synthesis Call]
    O --> P[Atomic UTF-8 LF output.csv + Trace JSON]
    P --> Q[Independent Evaluator<br/>code/evaluation/main.py]
```

See [docs/architecture.md](docs/architecture.md), [docs/evaluation.md](docs/evaluation.md), and [docs/design-decisions.md](docs/design-decisions.md) for deeper technical details.

---

## LLM Reasoning vs. Deterministic MILP Optimization

The system enforces a strict boundary between **semantic interpretation** and **quantitative decision-making**:

1. **What the LLM does:** Triages complexity, extracts natural-language constraints with verbatim `provenance` (`source_id`, `original_text`, `effective_on`, `reported_on`), summarizes factual visual observations from served images/frames, and synthesizes `creative_recommendations`, `comparisons`, `evidence_refs`, and `rationale`.
2. **What deterministic Python + SciPy does:** Validates every extracted constraint against visible raw sources (`validate_and_ground_constraints`), computes all ratios and secondary limits using unrounded `Decimal` cross-multiplication, solves the integer-cent + binary MILP (`optimize_plan`) across 3 non-degrading `Fraction`-checked passes, computes A/B test cost/deadline feasibility (`compute_test_feasibility`), and locks numeric output columns so synthesis cannot alter allocations or metrics.

---

## Multimodal Creative Inspection

`code/media.py` handles creative inspection with strict provenance and media boundaries:

- **Path Confinement:** `resolve_safe_media_path` blocks traversal outside `dataset_dir/media/`.
- **Carousels & Cropping:** `\n`-delimited `media_path` entries are split into ordered cards; optional `crop_box` crops are generated via `ffmpeg`.
- **Served-Interval Video Extraction:** When `video_segment_metrics` records served slices (e.g., `2000–5500 ms`), `extract_video_frames` uses `ffmpeg -copyts` and parses `showinfo` `pts_time` to confirm every decoded frame lands inside the served interval without interpolating across unobserved gaps.
- **3-State Visual Approval:** `evaluate_visual_approval` returns `approved`, `rejected`, or `uncertain` (automatically downgrading `rejected` to `uncertain` on sparse sampling or full-source-only footage) and blocks rollout until `approved`.

---

## Evidence Provenance & Temporal Validation

- **Snapshot Authority (`code/metrics.py`):** Prefers reconciled/mature reports (`Signed seven-day reconciliation`, `final`, `audited`) over later `Operational dashboard export` or `provisional` snapshots when `reported_on <= as_of`.
- **Pending vs. Confirmed Zero vs. Unavailable:** A passed `settles_on <= as_of` never turns `count=NULL` into settled data, and a later re-pending snapshot supersedes an earlier settled one. Confirmed `0` stays numeric `0`; unsettled metrics preserve `null`.
- **Active vs. Future `ad_limits`:** Both `reported_on <= as_of` and `effective_on <= as_of` are required; future clearances are quarantined in `future_limits`.
- **Citation Grounding:** `CampaignAgent` rejects fabricated `source_id`s or unretrieved references before writing `evidence_refs_json`.

---

## Independent Evaluator Architecture

`code/evaluation/main.py` (`RawDatasetReader` + `question_audit.py`) shares **zero imports** with the runtime decision modules and audits every output row and trace across 8 checks:

1. `temporal_integrity` (no post-cutoff or future-effective `source_id`s)
2. `evidence_retrieval` (trace completeness and `retrieved_sources` backing)
3. `metric_accuracy` (`ROUND_HALF_EVEN` primary/secondary parity from raw SQLite)
4. `financial_constraints` (budget reconciliation, eligibility, active limits)
5. `constraint_completeness` (independent question & `ad_limits.reason` rule audit)
6. `optimality` (independent SciPy MILP / discrete enumeration check)
7. `comparison_validity` & `experiment_feasibility` (confounds, unsettled caveats, exact test cost/deadline math)
8. `creative_grounding` (valid `ad_id`s, visible sources, `ffprobe` timestamp bounds, visual trace presence)

---

## Model Routing, Quota Management & Caching

- **Quota-Aware Routing (`ModelQuotaRouter`):** Tracks sliding 60-second RPM/TPM windows and daily RPD counters resetting at `08:00 UTC` (`13:30 IST`), counts tool-schema tokens before dispatch, rejects single requests exceeding low-TPM ceilings without wasting retries, and rotates across `PRIMARY_MODEL_POOL`, `VISION_MODEL_POOL`, `COMPACT_MODEL_POOL`, and `FALLBACK_MODEL_POOL`.
- **Cross-Model Compatibility:** `GeminiModelAdapter` handles per-model `FunctionResponse` role requirements (`role="user"` on `gemini-3.5*` + dynamic fallback) and strips incompatible `raw_content` thought signatures on cross-model failover.
- **Content-Addressed Caching (`MediaObservationCache`):** Keys observations by media SHA-256, served intervals, sampling config, crop box, focus, model ID, prompt version, and provider using thread-safe atomic writes (isolating `mock` entries from production caches).
- **Checkpointing & Audited Migration:** `run_batch` invalidates checkpoints on dataset, code, prompt, or model pool fingerprints, and `--migrate-checkpoints` preserves independently verified `PASS` checkpoints while quarantining non-`PASS` rows.

---

## Installation

**Prerequisites:** Python 3.12+ and `ffmpeg` / `ffprobe` on `PATH`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Environment Configuration

For **offline synthetic demos and tests**, no `.env` file or API keys are needed.

For **real LLM execution**, copy `.env.example` to `.env` (gitignored) and configure your provider:

- **Gemini / Gemma:** `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...`, `PRIMARY_MODEL=...`, `VISION_MODEL=...`, `FALLBACK_MODEL=...`
- **Groq (OpenAI-compatible):** `GROQ_API_KEY=...`, `GROQ_BASE_URL=https://api.groq.com/openai/v1`, with `LLM_PROVIDER=groq` or `groq/<model>` entries in `*_MODEL_POOL`
- **OpenAI:** `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...`
- **Optional Quotas & Pricing:** `MODEL_QUOTAS_JSON` and `MODEL_PRICING_JSON` (when omitted, cost estimates report `unavailable` rather than guessing)

---

## Quick-Start Demonstration (Offline Mock Provider)

> **Note:** The quick-start demonstration below runs on an **original 6-case synthetic dataset** (`examples/synthetic_dataset/`) using `MockModelAdapter` with **zero real LLM API calls**. It is separate from real LLM evaluation.

Generate (or refresh) the synthetic dataset and run the full end-to-end mock demonstration + independent 8-dimension evaluator:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_dataset.py
.\.venv\Scripts\python.exe scripts\run_demo.py
```

The demo exercises all 6 representative scenarios (`case_01`–`case_06`), writes artifacts to `demo_output/` (gitignored), and prints the batch summary, allocations, and independent evaluator verdicts (`6/6 PASS`):

- `case_01`: Budget allocation across carousel/text ads with active vs. future `ad_limits` (`effective_on > as_of` quarantined).
- `case_02`: Secondary metric guardrail disqualification (`14.0% > 10%`) and signed reconciliation snapshot authority over provisional exports.
- `case_03`: Fixed non-proratable multi-market bundle selection (`Austin + Denver`) with an account-wide 10% aggregate secondary limit.
- `case_04`: Delayed/pending outcomes (`settles_on <= as_of` still `pending`) and re-pending secondary metrics.
- `case_05`: Clean A/B comparison, FFmpeg served-interval (`2000–5500 ms`) video inspection, and follow-up test cost/deadline feasibility (`$70 <= $80` unallocated).
- `case_06`: `net_value` maximization with `incentive_cost_usd`, negative-net-value exclusion, and unallocated budget (`$95`).

### Running with a Real LLM Provider

Once `.env` is configured and you authorize API usage:

```powershell
# Dry-run configuration check (zero API calls)
.\.venv\Scripts\python.exe code\main.py --dataset examples\synthetic_dataset --dry-run

# Verify Groq quotas (if GROQ_API_KEY is configured)
.\.venv\Scripts\python.exe -m code.main --verify-groq

# Run the agent on the synthetic dataset using your configured provider
.\.venv\Scripts\python.exe code\main.py --dataset examples\synthetic_dataset --output demo_output\live_output.csv --trace-dir demo_output\live_traces --evaluate-on-complete
```

---

## Testing

Run the offline test suite (unit tests, MILP/verifier tests, media/FFmpeg tests, quota-routing tests, and synthetic E2E tests):

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -m pytest code\tests\ -v -rs
```

Tests that target specific IDs, counts (`30` briefs / `500` scored / `37` samples), or worked outputs from the original private HackerRank `dataset/` (not redistributed in this repository) are automatically skipped with `skipif` when `dataset/` is absent, while every core capability is exercised offline against `examples/synthetic_dataset/`.

---

## Repository Structure

```text
campaign-intelligence-agent/
├── .github/workflows/ci.yml           # Offline CI (pytest + synthetic demo + dry-run)
├── .env.example                       # Sanitized provider/model/quota config template
├── .gitignore
├── LICENSE                            # MIT License for original source code
├── README.md
├── requirements.txt
├── docs/
│   ├── architecture.md                # Module map & Mermaid system diagram
│   ├── design-decisions.md            # Numerics, snapshot authority, routing, media safety
│   └── evaluation.md                  # 8-dimension independent evaluator specification
├── examples/
│   └── synthetic_dataset/             # Original 6-case synthetic dataset (CSVs, briefs, 8 SQLite DBs, media)
├── scripts/
│   ├── generate_synthetic_dataset.py  # Deterministic synthetic dataset generator
│   └── run_demo.py                    # Offline mock-provider demo + independent evaluator runner
└── code/
    ├── agent.py                       # Bounded tool-calling agent & compact 2-call path
    ├── comparisons.py                 # A/B cutoff audit, arm pooling, confound detection
    ├── constraints.py                 # Typed constraints, NL grounding & provenance validation
    ├── evidence.py                    # CaseEvidenceBundle builder
    ├── main.py                        # CLI runner, batch execution, checkpoints, CSV writer
    ├── media.py                       # FFmpeg/FFprobe served-interval media & SHA-256 cache
    ├── metrics.py                     # Snapshot authority, exact Decimal metrics, active limits
    ├── model_client.py                # Gemini / OpenAI / Groq / Mock adapters & ModelQuotaRouter
    ├── optimizer.py                   # 3-pass SciPy MILP solver, verifier & test feasibility
    ├── output_schema.py               # Pydantic CSV schema & deterministic numeric locking
    ├── repository.py                  # Strict read-only SQLite access & brief parser
    ├── schemas.py                     # Core domain models & integer-cent helpers
    ├── tools.py                       # 12 allowlisted tools & dereferenced JSON schemas
    ├── prompts/
    │   └── agent_prompts.py           # Versioned system, triage & synthesis prompts
    ├── evaluation/
    │   ├── main.py                    # Independent 8-dimension evaluator & report generator
    │   ├── question_audit.py          # Raw question/limit auditor & MILP optimality checker
    │   ├── raw_source.py              # Zero-runtime-import raw SQLite/CSV/media loader
    │   └── sample_verifier.py         # Offline sample parity utility (for full dataset)
    └── tests/
        ├── conftest.py                # Synthetic fixture discovery & private-dataset skipif
        ├── test_phase1_data_and_metrics.py
        ├── test_phase2_constraints_and_optimizer.py
        ├── test_phase3_media_and_model_client.py
        ├── test_phase4_agent_and_integration.py
        ├── test_phase5_evaluator_and_integration.py
        ├── test_phase6_routing_and_compat.py
        ├── test_phase7_compact_migration_and_schema.py
        └── test_synthetic_e2e.py      # Full offline E2E & evaluator tests on synthetic data
```

---

## Known Limitations

- **Incomplete Original Hackathon Run:** During the December 2026 HackerRank Orchestrate challenge, free-tier daily quota exhaustion (`500/500` RPD on Flash-Lite models) and the free-tier `15,000` TPM ceiling on Gemma overflow models prevented completing all 500 scored requests before the contest deadline (`222/500` scored rows completed and independently verified `PASS`, `278` `missing_output_row`).
- **Heuristic Regex Coverage in `question_audit.py`:** The independent evaluator's natural-language constraint auditor relies on regex patterns calibrated to structured commercial phrasing and flags unrecognized phrasing via `unparsed_signals` for manual review.
- **FFmpeg Requirement for Video Extraction:** Video frame extraction (`extract_video_frames`) and duration checks (`probe_video`) require `ffmpeg` and `ffprobe` on `PATH`; image/carousel/text workflows and MILP optimization remain functional without them.

## Future Improvements

- Add async/streaming batch execution and adaptive token-budget estimation per tool turn.
- Extend `question_audit.py` and `constraints.py` with structured grammar/LLM-cross-checked constraint parsing for unseen phrasing patterns.
- Package a lightweight FastAPI or Streamlit inspection UI over `AgentTrace` and `evaluation.md` reports.

---

## Origin & Attribution

- Built originally for the **HackerRank Orchestrate — December 2026** challenge (*"Are the Campaigns Working?"*, upstream problem repository: `interviewstreet/hackerrank-orchestrate-december26`).
- Because the upstream challenge repository does not include an open-source license, **none of the upstream dataset files, media assets, or challenge instruction documents are redistributed here**. All source code, evaluator modules, tests, documentation, and synthetic demonstration fixtures in this repository are original work.
