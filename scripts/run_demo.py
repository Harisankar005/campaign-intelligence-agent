"""Offline end-to-end demonstration using the synthetic dataset and MockModelAdapter.

This script demonstrates the full CampaignAgent tool-calling loop, deterministic MILP
optimization, FFmpeg served-interval video frame extraction, test feasibility computation,
and the independent 8-dimension evaluator with zero external API keys or paid LLM calls.

For real Gemini / OpenAI / Groq execution, configure `.env` and run `python code/main.py`.

Usage:
    python scripts/run_demo.py
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from code.agent import AgentConfig
from code.evaluation.main import evaluate_run
from code.main import run_batch
from code.model_client import (
    ModelConfig,
    ModelPricing,
    ModelResponse,
    MockModelAdapter,
    RuntimeModelClient,
    TokenUsage,
    ToolCallRequest,
)
from code.repository import DatasetRepository
from scripts.generate_synthetic_dataset import generate_synthetic_dataset

_CASE_ID_RE = re.compile(r"\b(case_\d+)\b")


def _extract_case_id(messages: list[dict[str, Any]]) -> str:
    for m in messages:
        content = str(m.get("content") or "")
        match = _CASE_ID_RE.search(content)
        if match:
            return match.group(1)
    return "case_01"


def _build_demo_mock_handler():
    """Create a deterministic offline MockModelAdapter handler for the 6 synthetic cases."""

    def handler(**kwargs: Any) -> ModelResponse:
        messages = kwargs.get("messages", [])
        tools = kwargs.get("tools")
        model_id = kwargs.get("model_id", "mock-demo-model")
        system_prompt = str(kwargs.get("system_prompt") or "")
        usage = TokenUsage(input_tokens=320, output_tokens=95, total_tokens=415, is_usage_available=True)

        # 1. Visual inspection JSON call from MediaInspector
        if "Inspect" in system_prompt or kwargs.get("images") or (
            messages and any("Factual creative inspection" in str(m.get("content", "")) for m in messages)
        ):
            return ModelResponse(
                text=json.dumps(
                    {
                        "visible_text": ["BrightDesk Workflow Triage", "15-second demo"],
                        "cta_visible": "Try workflow",
                        "language_observed": "en",
                        "objects_and_counts": {"dashboard_screen": 1},
                        "visual_attributes": ["synthetic test pattern", "timer overlay"],
                        "disclosures_and_ui_labels": ["demo_cut"],
                        "observation_details": "Observed synthetic served video frames inside 2000-5500ms interval.",
                        "interpretation_notes": "Opening served segment displays continuous frame sequence.",
                        "insufficient_evidence": False,
                        "uncertainty_and_limitations": [],
                    }
                ),
                provider="mock",
                model_id=model_id,
                usage=usage,
            )

        case_id = _extract_case_id(messages)

        # 2. Native tool-calling turns
        if tools:
            has_tool_turns = any(m.get("role") == "tool" for m in messages)
            if not has_tool_turns:
                calls: list[ToolCallRequest] = [
                    ToolCallRequest(call_id=f"{case_id}_brief", name="get_campaign_brief_and_request", arguments={"case_id": case_id}),
                    ToolCallRequest(call_id=f"{case_id}_perf", name="get_scoped_performance", arguments={"case_id": case_id}),
                ]
                if case_id == "case_03":
                    calls.append(
                        ToolCallRequest(
                            call_id=f"{case_id}_norm",
                            name="normalize_and_validate_constraints",
                            arguments={
                                "case_id": case_id,
                                "constraints_payload": {
                                    "bundle_mode_exclusive": True,
                                    "bundle_options": [
                                        {
                                            "bundle_id": "austin_video",
                                            "label": "Austin video",
                                            "legs": [
                                                {
                                                    "ad_id": "ad_05",
                                                    "scope_id": "scope_04",
                                                    "spend_cents": 6000,
                                                    "projected_outcomes": "12",
                                                    "projected_secondary_numerator": 3,
                                                    "projected_secondary_denominator": 20,
                                                }
                                            ],
                                            "mutually_exclusive_groups": ["bundle_choices"],
                                            "provenance": {
                                                "source_id": "case_03",
                                                "original_text": "Austin video: spend $60 on ad_05 in Austin for 12 qualifying orders from 20 installs with 3 expected cancels.",
                                                "normalized_value": "6000",
                                                "unit": "cents",
                                                "applicable_scope": "scope_04",
                                            },
                                        },
                                        {
                                            "bundle_id": "denver_text",
                                            "label": "Denver text",
                                            "legs": [
                                                {
                                                    "ad_id": "ad_06",
                                                    "scope_id": "scope_05",
                                                    "spend_cents": 6000,
                                                    "projected_outcomes": "10",
                                                    "projected_secondary_numerator": 1,
                                                    "projected_secondary_denominator": 20,
                                                }
                                            ],
                                            "mutually_exclusive_groups": ["bundle_choices"],
                                            "provenance": {
                                                "source_id": "case_03",
                                                "original_text": "Denver text: spend $60 on ad_06 in Denver for 10 qualifying orders from 20 installs with 1 expected cancel.",
                                                "normalized_value": "6000",
                                                "unit": "cents",
                                                "applicable_scope": "scope_05",
                                            },
                                        },
                                        {
                                            "bundle_id": "two_market_bundle",
                                            "label": "Two-market bundle",
                                            "legs": [
                                                {
                                                    "ad_id": "ad_05",
                                                    "scope_id": "scope_04",
                                                    "spend_cents": 4200,
                                                    "projected_outcomes": "15",
                                                    "projected_secondary_numerator": 2,
                                                    "projected_secondary_denominator": 20,
                                                },
                                                {
                                                    "ad_id": "ad_06",
                                                    "scope_id": "scope_05",
                                                    "spend_cents": 5800,
                                                    "projected_outcomes": "14",
                                                    "projected_secondary_numerator": 1,
                                                    "projected_secondary_denominator": 20,
                                                },
                                            ],
                                            "mutually_exclusive_groups": ["bundle_choices"],
                                            "provenance": {
                                                "source_id": "case_03",
                                                "original_text": "Two-market bundle: spend $42 on Austin ad_05 for 15 qualifying orders and $58 on Denver ad_06 for 14 qualifying orders.",
                                                "normalized_value": "10000",
                                                "unit": "cents",
                                                "applicable_scope": "bundle",
                                            },
                                        },
                                    ],
                                    "aggregate_secondary_limits": [
                                        {
                                            "limit_id": "agg_cancel_cap",
                                            "applies_to_all_bundles": True,
                                            "operator": "<=",
                                            "limit_pct": "10",
                                            "basis": "projected_counts",
                                            "allow_individual_threshold_override": True,
                                            "provenance": {
                                                "source_id": "case_03",
                                                "original_text": "Maintain an account-wide 10% combined projected cancel cap.",
                                                "normalized_value": "10",
                                                "unit": "percent",
                                                "applicable_scope": "account_wide",
                                            },
                                        }
                                    ],
                                },
                            },
                        )
                    )
                if case_id == "case_05":
                    calls.append(
                        ToolCallRequest(
                            call_id=f"{case_id}_ab",
                            name="audit_ab_comparisons",
                            arguments={"case_id": case_id},
                        )
                    )
                if case_id in ("case_01", "case_05", "case_06"):
                    calls.append(
                        ToolCallRequest(
                            call_id=f"{case_id}_comm",
                            name="get_commercial_terms",
                            arguments={"case_id": case_id, "include_future": True},
                        )
                    )
                if case_id != "case_05":
                    calls.append(
                        ToolCallRequest(call_id=f"{case_id}_opt", name="run_optimizer", arguments={"case_id": case_id})
                    )
                return ModelResponse(tool_calls=calls, provider="mock", model_id=model_id, usage=usage)

            # Second tool turn for case_05 (after valid_ad_ids are retrieved)
            already_inspected = any(
                "inspect_creative_asset" in str(m.get("name", "")) for m in messages if m.get("role") == "tool"
            )
            if case_id == "case_05" and not already_inspected:
                return ModelResponse(
                    tool_calls=[
                        ToolCallRequest(
                            call_id=f"{case_id}_vis",
                            name="inspect_creative_asset",
                            arguments={"case_id": case_id, "ad_id": "ad_10", "scope_id": "scope_07"},
                        ),
                        ToolCallRequest(
                            call_id=f"{case_id}_feas",
                            name="compute_experiment_feasibility",
                            arguments={
                                "case_id": case_id,
                                "test_spec": {
                                    "target_scope_id": "scope_07",
                                    "slot_date": "2026-11-06",
                                    "media_floor_per_arm_cents": 3000,
                                    "setup_fee_cents": 1000,
                                    "num_arms": 2,
                                    "min_recipients_per_arm": 20,
                                    "total_available_per_arm": 30,
                                    "daily_capacity_per_arm": 10,
                                    "review_lag_days": 2,
                                    "result_deadline": "2026-11-20",
                                    "provenance": {
                                        "source_id": "ad-limit_05",
                                        "original_text": "Media floor is $30 for each arm, setup is $10, test slot is 2026-11-06, takes 20 distinct eligible users per arm with 30 available per arm and assign 10 per arm per day. Allow 2 days after delivery for review.",
                                        "normalized_value": "7000",
                                        "unit": "cents",
                                        "applicable_scope": "scope_07",
                                    },
                                },
                            },
                        ),
                        ToolCallRequest(call_id=f"{case_id}_opt", name="run_optimizer", arguments={"case_id": case_id}),
                    ],
                    provider="mock",
                    model_id=model_id,
                    usage=usage,
                )

        # 3. Grounded synthesis payloads per synthetic case
        synth_by_case: dict[str, dict[str, Any]] = {
            "case_01": {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_01",
                        "element": "carousel",
                        "proposed_change": "Maintain two-card Austin grocery carousel while capped at $90.",
                        "reference": "card_01.jpg -> card_02.jpg",
                        "reason": "ad_01 achieves $4.00 CPA with 4.0% late_order_rate; future $150 cap is not effective until 2026-08-15.",
                        "source_id": "ad-limit_01",
                    }
                ],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_01", "detail": "Budget $150 as of 2026-08-10; late_order_rate <= 8%."},
                    {"source_id": "ad-limit_01", "detail": "Active cap $90 for ad_01 in scope_01 effective 2026-08-05."},
                    {"source_id": "ad-limit_02", "detail": "Future $150 limit effective 2026-08-15 excluded at 2026-08-10 cutoff."},
                    {"source_id": "ad-limit_03", "detail": "Active cap $100 for ad_02 in scope_01."},
                ],
                "rationale": "Allocated $90 to ad_01 ($4.00 CPA) and remaining $60 to ad_02 ($5.00 CPA) in eligible scope_01, respecting active ad-limit_01 and ignoring future ad-limit_02.",
            },
            "case_02": {
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_02", "detail": "Budget $140 as of 2026-09-10; setup_abandon_rate <= 10%."},
                    {"source_id": "outcome-report_05", "detail": "Signed seven-day reconciliation selected (60 outcomes, $5.00 CPA) over provisional dashboard export."},
                    {"source_id": "secondary-report_04", "detail": "ad_03 disqualified with 14.0% setup_abandon_rate (> 10% limit)."},
                ],
                "rationale": "Allocated full $140 to compliant ad_04 using signed reconciliation snapshot outcome-report_05; disqualified ad_03 due to 14.0% setup_abandon_rate.",
            },
            "case_03": {
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_03", "detail": "Fixed non-proratable multi-market bundles within $120 budget and 10% combined cancel cap."},
                    {"source_id": "scope_04", "detail": "Eligible Austin podcast scope."},
                    {"source_id": "scope_05", "detail": "Eligible Denver podcast scope."},
                ],
                "rationale": "Selected the Two-market bundle ($42 Austin ad_05 + $58 Denver ad_06 = $100) projecting 29 outcomes at 7.5% combined cancel rate (<= 10%), leaving $20 unallocated.",
            },
            "case_04": {
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_04", "detail": "Budget $120 as of 2026-10-20; churn_rate <= 10%."},
                    {"source_id": "outcome-report_11", "detail": "ad_07 primary outcome remains pending despite 2026-10-18 settles_on."},
                    {"source_id": "outcome-report_12", "detail": "ad_08 confirmed 25 linked accounts at $8.00 CPA with 5.0% churn_rate."},
                ],
                "rationale": "Allocated full $120 to confirmed ad_08; excluded ad_07 because its outcome and re-pending secondary reports remain unsettled.",
            },
            "case_05": {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_10",
                        "element": "video_opening",
                        "proposed_change": "Retain served 2000-5500ms workflow opening cut and test follow-up CTA hook.",
                        "reference": "00:02-00:05",
                        "reason": "ad_10 delivered 50 activations at $4.00 CPA vs $8.00 control in ab-test_01.",
                        "source_id": "ad_10",
                    }
                ],
                "comparisons": [
                    {
                        "status": "analyzed",
                        "comparison_id": "ab-test_01",
                        "arms": ["arm_01 (ad_09)", "arm_02 (ad_10)"],
                        "varied": ["opening_demo_cut"],
                        "held_fixed": ["audience", "placement", "offer"],
                        "finding": "Clean single-element A/B test confirms ad_10 lowered CPA from $8.00 to $4.00 within the 12% onboarding_drop_rate cap.",
                    },
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["ad_10 (current cut)", "ad_10 (variant CTA)"],
                        "varied": ["cta_overlay"],
                        "held_fixed": ["scope_07", "opening_demo_cut"],
                        "estimated_cost_usd": 70,
                        "available_for_test_usd": 80,
                        "fits_budget": True,
                        "fits_deadline": True,
                        "decision_rule": "Adopt variant CTA if team_activation CPA < $4.00 with onboarding_drop_rate <= 12%.",
                    },
                ],
                "evidence_refs": [
                    {"source_id": "case_05", "detail": "Budget $180, deadline 2026-11-20, onboarding_drop_rate <= 12%."},
                    {"source_id": "ab-test_01", "detail": "Clean randomized split comparing ad_09 vs ad_10."},
                    {"source_id": "ad-limit_05", "detail": "$100 rollout cap on ad_10 plus $70 quoted follow-up test completing 2026-11-10."},
                ],
                "rationale": "Allocated $100 to winning ad_10 per ad-limit_05, leaving $80 unallocated which covers the $70 follow-up test (completing 2026-11-10 before the 2026-11-20 deadline).",
            },
            "case_06": {
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_06", "detail": "net_value objective with $30 value and $2 incentive cost; refund_rate <= 8%."},
                    {"source_id": "ad-limit_06", "detail": "Roastery capacity caps ad_11 in scope_08 at $65."},
                    {"source_id": "outcome-report_16", "detail": "ad_12 yielded negative net value (-$44) and is excluded."},
                ],
                "rationale": "Allocated $65 to profitable ad_11 up to ad-limit_06; left $95 unallocated because ad_12 has negative net value (-$44).",
            },
        }
        return ModelResponse(
            text=json.dumps(synth_by_case[case_id]),
            provider="mock",
            model_id=model_id,
            usage=usage,
        )

    return handler


def run_offline_demo(demo_dir: Path | None = None) -> dict[str, Any]:
    """Generate synthetic dataset if needed, run mock-provider batch, and run independent evaluator."""
    dataset_dir = REPO_ROOT / "examples" / "synthetic_dataset"
    if not (dataset_dir / "marketing_requests.csv").exists():
        generate_synthetic_dataset(dataset_dir)

    out_root = demo_dir or (REPO_ROOT / "demo_output")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    output_csv = out_root / "output.csv"
    trace_dir = out_root / "traces"
    ckpt_dir = out_root / "checkpoints"
    media_cache_dir = out_root / "media_cache"
    eval_md = out_root / "evaluation.md"
    usage_md = out_root / "usage_report.md"

    repo = DatasetRepository(dataset_dir)
    requests = repo.load_requests()
    cfg = ModelConfig(
        provider="mock",
        primary_model="mock-demo-primary",
        vision_model="mock-demo-vision",
        pricing={
            "mock-demo-primary": ModelPricing(input_usd_per_1m="0.00", output_usd_per_1m="0.00"),
            "mock-demo-vision": ModelPricing(input_usd_per_1m="0.00", output_usd_per_1m="0.00"),
        },
    )
    client = RuntimeModelClient(cfg, adapter=MockModelAdapter(_build_demo_mock_handler()), sleep_fn=lambda _: None)

    batch_summary = run_batch(
        repo=repo,
        requests=requests,
        output_path=output_csv,
        model_client=client,
        agent_config=AgentConfig(enable_compact_path=False),
        checkpoint_dir=ckpt_dir,
        trace_dir=trace_dir,
        media_cache_dir=media_cache_dir,
        concurrency=1,
        resume=False,
    )
    eval_summary = evaluate_run(
        dataset_dir=dataset_dir,
        requests_csv=dataset_dir / "marketing_requests.csv",
        output_csv=output_csv,
        trace_dir=trace_dir,
        run_summary_path=trace_dir / "run_summary.json",
        eval_md_path=eval_md,
        usage_md_path=usage_md,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    return {
        "mode": "OFFLINE_MOCK_DEMONSTRATION",
        "dataset_dir": str(dataset_dir),
        "output_csv": str(output_csv),
        "evaluation_md": str(eval_md),
        "usage_report_md": str(usage_md),
        "batch_summary": {
            "csv_written": batch_summary["csv_written"],
            "total_requests": batch_summary["total_requests"],
            "status_counts": batch_summary["status_counts"],
        },
        "evaluator_summary": eval_summary,
        "case_allocations": [
            {
                "case_id": r["case_id"],
                "allocations": json.loads(r["allocations_json"]),
                "unallocated_budget_usd": r["unallocated_budget_usd"],
            }
            for r in rows
        ],
    }


def main() -> int:
    print("=== Campaign Intelligence Agent — Offline Mock-Provider Demonstration ===")
    print("Note: Uses MockModelAdapter on synthetic data (0 real LLM API calls).\n")
    result = run_offline_demo()
    print(json.dumps(result, indent=2))
    counts = result["evaluator_summary"]["verdict_counts"]
    return 0 if counts.get("PASS") == 6 and counts.get("FAIL") == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
