# System Architecture

The Campaign Intelligence Agent separates **untrusted natural-language reasoning** (performed by LLMs) from **deterministic evidence retrieval, financial arithmetic, constrained optimization, and post-solve verification** (performed in Python + SciPy).

## High-Level Data & Control Flow

```mermaid
flowchart TD
    A[Request CSV + Campaign Briefs + 8 Read-Only SQLite DBs + Local Media] --> B[DatasetRepository<br/>mode=ro + PRAGMA query_only]
    B --> C[metrics.py & comparisons.py<br/>Cutoff, Snapshot Authority, A/B Pooling]
    C --> D[evidence.py<br/>CaseEvidenceBundle]
    D --> E{is_straightforward_request?}
    E -->|Yes: compact_2call| F[Compact Triage Call]
    F -->|Needs Tools| G[Bounded Tool-Calling Loop<br/>AGENT_SYSTEM_PROMPT]
    F -->|Straightforward| H[Deterministic Constraints & MILP]
    E -->|No: full_loop| G
    G --> I[CampaignToolkit<br/>12 Allowlisted Tools]
    I --> J[constraints.py<br/>Grounding & Provenance Validation]
    I --> K[media.py<br/>FFmpeg / FFprobe + MediaObservationCache]
    J --> L[optimizer.py<br/>3-Pass SciPy MILP + Fraction Guard]
    K --> L
    L --> M[verify_allocation_plan<br/>Independent Post-Solve Gate]
    H --> M
    M --> N[Locked Allocations & Decision Metrics<br/>output_schema.py]
    N --> O[Grounded Synthesis Call<br/>SYNTHESIS_SYSTEM_PROMPT]
    O --> P[Atomic UTF-8 LF output.csv + AgentTrace JSON]
    P --> Q[Independent Evaluator<br/>code/evaluation/main.py]
```

## Module Responsibilities

| Module | Primary Responsibility |
| --- | --- |
| `code/schemas.py` | Pydantic domain models, exact integer-cent helpers (`usd_to_cents`, `cents_to_decimal`), and `ROUND_HALF_EVEN` display rounding (`round_display_decimal`). |
| `code/repository.py` | Strict read-only SQLite access (`mode=ro`, `PRAGMA query_only = ON`), Markdown brief parsing, `\n`-delimited carousel `media_path` splitting, explicit `delivery_N` extraction, and peer benchmark retrieval. |
| `code/metrics.py` | Temporal cutoff filtering (`reported_on <= as_of`), snapshot authority classification, pending/zero/missing state separation, exact `Decimal` cross-multiplied secondary limit checks, and active vs. future `ad_limits` (`effective_on <= as_of`). |
| `code/comparisons.py` | A/B comparison cutoff audit (`audit_comparisons`), disjoint multi-delivery arm pooling, and separation of causal confounds, unsettled/pending arms, and unequal-spend precision notes. |
| `code/evidence.py` | Assembles the per-case `CaseEvidenceBundle` combining brief, scopes, case deliveries, explicit/peer deliveries, future limits, and audited comparisons. |
| `code/constraints.py` | Typed operational and financial constraint schema (`NormalizedConstraints`, `ExtractedConstraintsPayload`) covering shared caps, indivisible blocks, multi-market bundles (`BundleOptionConstraint`), aggregate secondary limits (`AggregateSecondaryLimitConstraint`), outcome value/incentive terms, visual approval prerequisites, and test feasibility specs (`TestSpecConstraint`). |
| `code/optimizer.py` | 3-pass `scipy.optimize.milp` solver in integer cents + binary variables with `Fraction` non-degradation guards across passes, discrete enumeration (`enumerate_discrete_optimum`), independent `verify_allocation_plan`, and `compute_test_feasibility`. |
| `code/media.py` | Path-confined image/carousel/video inspection, `ffprobe`/`ffmpeg -copyts` + `showinfo` PTS verification inside served `video_segment_metrics` intervals, thread-safe atomic `MediaObservationCache`, `<untrusted_creative_text>` prompt-injection wrapping, and 3-state `evaluate_visual_approval`. |
| `code/model_client.py` | Provider-independent `RuntimeModelClient` supporting Gemini (`google-genai`), OpenAI (`openai`), Groq (OpenAI-compatible routing via `groq/` prefix or `LLM_PROVIDER=groq`), and `MockModelAdapter`, plus `ModelQuotaRouter`, `CallBudget`, `UsageLedger`, `estimate_cost`, and `redact_secrets`. |
| `code/prompts/agent_prompts.py` | Versioned system/triage/synthesis prompts (`PROMPT_VERSION = "phase7_v3_compact"`) and `get_prompt_fingerprint()`. |
| `code/tools.py` | 12 allowlisted tools (`TOOL_DECLARATIONS`) with dereferenced JSON schemas, case-targeted schema pruning (`select_tools_for_bundle`), preloaded compact cutoff-safe evidence, state-epoch dedup, and `valid_ad_ids` guards. |
| `code/agent.py` | `CampaignAgent` orchestrating `compact_2call`, `compact_escalated`, and `full_loop` execution within bounded turns, tool calls, model-call budgets, and elapsed time, followed by deterministic numeric locking and citation validation. |
| `code/output_schema.py` | Pydantic `OutputCsvRow` validation, `build_locked_allocations`, `build_locked_decision_metrics`, and compact single-line JSON serialization. |
| `code/main.py` | CLI runner (`run_batch`), durable checkpoints with dataset/code/prompt/model fingerprint invalidation, `--migrate-checkpoints`, `--wait-for-reset`, `--evaluate-on-complete`, `--verify-groq`, `--smoke-test`, and atomic UTF-8 LF CSV writing. |
| `code/evaluation/` | Independent 8-dimension evaluator (`raw_source.py`, `question_audit.py`, `main.py`, `sample_verifier.py`) with zero imports from runtime decision modules. |

## Execution Pipeline

1. **Pre-Retrieval & Bundle Assembly:** `DatasetRepository` opens the 8 SQLite files read-only and `build_case_evidence` filters reports by `as_of`, ranks snapshot authority, resolves active vs. future `ad_limits`, and audits `ab_tests`.
2. **Adaptive Routing (`compact_2call` vs. `full_loop`):** `is_straightforward_request` routes simple tabular cases to a 2-call path (triage + grounded synthesis), while cases with NL constraint signals, visual checks, test quotes, or peer references run the bounded native tool-calling loop (`max_tool_turns=8`, `max_total_tool_calls=20`, `max_model_calls=20`).
3. **Deterministic Optimization & Verification:** `CampaignToolkit.ensure_constraints_and_optimize` syncs visual verdicts into `NormalizedConstraints`, runs the 3-pass MILP solver (`optimize_plan`), and verifies every constraint via `verify_allocation_plan`.
4. **Numeric Output Locking & Grounded Synthesis:** `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json` are built deterministically by `output_schema.py`. The LLM produces only `creative_recommendations`, `comparisons`, `evidence_refs`, and `rationale`, which are checked against `retrieved_sources` and `valid_ad_ids`.
