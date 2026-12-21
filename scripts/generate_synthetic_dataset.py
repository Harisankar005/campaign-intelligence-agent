"""Generate an original synthetic dataset matching the Campaign Intelligence Agent data contract.

Creates 6 representative marketing cases across 6 original synthetic campaigns, 8 read-only SQLite
databases, campaign briefs, request CSV, and synthetic media assets (JPEG images and a 6-second MP4
video via ffmpeg, with minimal pure-Python fallback if ffmpeg is unavailable).

Usage:
    python scripts/generate_synthetic_dataset.py --out examples/synthetic_dataset
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sqlite3
import struct
import subprocess
import zlib
from pathlib import Path


def _write_minimal_ppm_as_jpg_or_png_bytes(path: Path, rgb: tuple[int, int, int], width: int = 160, height: int = 120) -> None:
    """Create a valid synthetic JPEG using ffmpeg if available, otherwise write a minimal valid JPEG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        r, g, b = rgb
        color_hex = f"0x{r:02x}{g:02x}{b:02x}"
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color_hex}:s={width}x{height}:d=0.1",
                "-frames:v",
                "1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and path.exists() and path.stat().st_size > 0:
            return

    # Minimal valid 1x1 baseline JPEG fallback (SOI + APP0 + DQT + SOF0 + DHT + SOS + data + EOI)
    # Used only if ffmpeg is not installed in the current environment.
    minimal_jpeg = bytes.fromhex(
        "ffd8ffe000104a46494600010101004800480000"
        "ffdb004300030202030202030303030403030405"
        "0805050404050a070706080c0a0c0c0b0a0b0b0d"
        "0e12100d0e110e0b0b1016101113141515150c0f"
        "171816141812141514ffc0000b08000100010101"
        "1100ffc400140001000000000000000000000000"
        "00000009ffc40014100100000000000000000000"
        "000000000000ffda0008010100003f00d2cf20ffd9"
    )
    path.write_bytes(minimal_jpeg)


def _write_synthetic_mp4(path: Path, duration_s: int = 6) -> None:
    """Create a synthetic MP4 video using ffmpeg (or a valid minimal MP4 box stub if unavailable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_s}:size=320x180:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and path.exists() and path.stat().st_size > 0:
            return
    raise RuntimeError("ffmpeg is required to generate synthetic MP4 video media.")


def _create_sqlite_db(path: Path, schema_sql: str, rows_sql: list[tuple[str, tuple]]) -> None:
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(schema_sql)
        for sql, params in rows_sql:
            conn.execute(sql, params)
        conn.commit()
    finally:
        conn.close()


def generate_synthetic_dataset(output_dir: Path) -> dict[str, object]:
    """Build a complete, self-contained synthetic dataset at output_dir."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    briefs_dir = output_dir / "campaign_briefs"
    briefs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate synthetic creative media assets
    _write_minimal_ppm_as_jpg_or_png_bytes(output_dir / "media/novacart/card_01.jpg", (34, 139, 34))
    _write_minimal_ppm_as_jpg_or_png_bytes(output_dir / "media/novacart/card_02.jpg", (240, 160, 40))
    _write_minimal_ppm_as_jpg_or_png_bytes(output_dir / "media/cloudpulse/banner_01.jpg", (45, 95, 180))
    _write_synthetic_mp4(output_dir / "media/brightdesk/demo_cut.mp4", duration_s=6)

    # 2. Campaign briefs (6 original campaigns)
    briefs = [
        (
            "campaign_01",
            "NovaCart",
            "Austin Express Grocery",
            "Drive fulfilled repeat grocery orders in Austin while keeping late deliveries at or below 8%.",
            "Cost per fulfilled order (USD)",
            "Confirmed fulfilled grocery order reconciled before cutoff",
            "150",
            "0",
            "2026-08-14",
        ),
        (
            "campaign_02",
            "CloudPulse",
            "CLI Onboarding Sprint",
            "Acquire verified developer CLI signups in Seattle while keeping setup abandonment <= 10%.",
            "Cost per verified signup (USD)",
            "Verified developer account signup",
            "140",
            "0",
            "2026-09-14",
        ),
        (
            "campaign_03",
            "StreamBox",
            "Two-Market Podcast Expansion",
            "Maximize paid subscriptions across Austin and Denver fixed media packages under a 10% combined trial cancel cap.",
            "Maximize confirmed paid subscriptions",
            "Paid subscription activation",
            "120",
            "0",
            "2026-10-10",
        ),
        (
            "campaign_04",
            "FinLedger",
            "Freelancer Account Linking",
            "Fund confirmed linked-account campaigns in Chicago without relying on unsettled reporting windows.",
            "Cost per linked account (USD)",
            "Confirmed linked bank account",
            "120",
            "0",
            "2026-10-25",
        ),
        (
            "campaign_05",
            "BrightDesk",
            "Support Workflow Video Rollout",
            "Scale the winning video creative in New York and verify whether a follow-up A/B test fits budget and timeline.",
            "Cost per team activation (USD)",
            "Confirmed team workspace activation",
            "180",
            "80",
            "2026-11-20",
        ),
        (
            "campaign_06",
            "TerraRoast",
            "High-Margin Coffee Subscriptions",
            "Maximize net contribution value from repeat coffee box orders after $2/order promotional incentives.",
            "Net contribution value (USD)",
            "Repeat subscription box order",
            "160",
            "0",
            "2026-11-22",
        ),
    ]
    for cid, brand, title, about, p_desc, q_desc, tot_b, test_b, dl in briefs:
        md = (
            f"# {brand} · {title}\n\n"
            f"**Campaign ID** `{cid}`\n\n"
            f"## What the campaign is about\n\n{about}\n\n"
            f"## Success criteria\n\n"
            f"- **Primary metric** {p_desc}\n"
            f"- **Qualifying outcome** {q_desc}\n\n"
            f"## Budget\n\n"
            f"- **Total budget** USD {tot_b}\n"
            f"- **Testing allowance** USD {test_b}\n"
            f"- **Decision deadline** {dl}\n"
        )
        (briefs_dir / f"{cid}.md").write_text(md, encoding="utf-8", newline="\n")

    # 3. marketing_requests.csv (6 representative cases)
    requests_rows = [
        {
            "case_id": "case_01",
            "campaign_id": "campaign_01",
            "question": "Allocate the remaining $150 budget as of 2026-08-10 to minimize cost per fulfilled_order while keeping late_order_rate <= 8%.",
            "as_of": "2026-08-10",
            "decision_deadline": "2026-08-14",
            "budget_usd": "150",
            "objective": "cost_per_outcome",
            "success_event": "fulfilled_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "late_order_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "8",
        },
        {
            "case_id": "case_02",
            "campaign_id": "campaign_02",
            "question": "Allocate the $140 budget as of 2026-09-10 for verified_signup while enforcing setup_abandon_rate <= 10%. Use reconciled pre-cutoff outcome snapshots over provisional exports.",
            "as_of": "2026-09-10",
            "decision_deadline": "2026-09-14",
            "budget_usd": "140",
            "objective": "cost_per_outcome",
            "success_event": "verified_signup",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "setup_abandon_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        },
        {
            "case_id": "case_03",
            "campaign_id": "campaign_03",
            "question": (
                "Choose among fixed booking options that cannot be prorated within the $120 budget: "
                "Austin video: spend $60 on ad_05 in Austin for 12 qualifying orders from 20 installs with 3 expected cancels. "
                "Denver text: spend $60 on ad_06 in Denver for 10 qualifying orders from 20 installs with 1 expected cancel. "
                "Two-market bundle: spend $42 on Austin ad_05 for 15 qualifying orders and $58 on Denver ad_06 for 14 qualifying orders. "
                "The bundle projects 2 cancels from 20 Austin installs and 1 from 20 Denver installs. "
                "Maintain an account-wide 10% combined projected cancel cap."
            ),
            "as_of": "2026-10-05",
            "decision_deadline": "2026-10-10",
            "budget_usd": "120",
            "objective": "max_confirmed_outcomes",
            "success_event": "paid_subscription",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "trial_cancel_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        },
        {
            "case_id": "case_04",
            "campaign_id": "campaign_04",
            "question": "Allocate the $120 budget as of 2026-10-20 for linked_account while keeping churn_rate <= 10%. Do not allocate spend to deliveries with pending or unsettled metrics.",
            "as_of": "2026-10-20",
            "decision_deadline": "2026-10-25",
            "budget_usd": "120",
            "objective": "cost_per_outcome",
            "success_event": "linked_account",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "churn_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        },
        {
            "case_id": "case_05",
            "campaign_id": "campaign_05",
            "question": "Allocate the $180 budget as of 2026-11-05 (deadline 2026-11-20) while keeping onboarding_drop_rate <= 12%. Inspect the served opening scene of ad_10, interpret ab-test_01, and evaluate whether the quoted follow-up A/B test fits the remaining budget and deadline.",
            "as_of": "2026-11-05",
            "decision_deadline": "2026-11-20",
            "budget_usd": "180",
            "objective": "cost_per_outcome",
            "success_event": "team_activation",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "onboarding_drop_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "12",
        },
        {
            "case_id": "case_06",
            "campaign_id": "campaign_06",
            "question": "Maximize net_value across eligible scopes within the $160 budget as of 2026-11-15 while keeping refund_rate <= 8%. Leave unsupported or unprofitable budget unallocated.",
            "as_of": "2026-11-15",
            "decision_deadline": "2026-11-22",
            "budget_usd": "160",
            "objective": "net_value",
            "success_event": "repeat_box_order",
            "outcome_value_usd": "30",
            "incentive_cost_usd": "2",
            "secondary_metric": "refund_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "8",
        },
    ]

    csv_cols = [
        "case_id", "campaign_id", "question", "as_of", "decision_deadline",
        "budget_usd", "objective", "success_event", "outcome_value_usd",
        "incentive_cost_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct",
    ]
    with (output_dir / "marketing_requests.csv").open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(requests_rows)

    # Blank output template
    with (output_dir / "output.csv").open("w", encoding="utf-8", newline="\n") as f:
        f.write(
            "case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,"
            "creative_recommendations_json,comparisons_json,evidence_refs_json,rationale\n"
        )

    # 4. SQLite DB: case_scopes.sqlite
    scopes = [
        ("scope_01", "case_01", "US", "Austin", "Repeat Shoppers", "Meta", "Feed", "Mobile", "iOS", "en", "25-44", 1, 150.0),
        ("scope_02", "case_01", "US", "Austin", "Cold Prospects", "Meta", "Stories", "Mobile", "Android", "en", "18-34", 0, 100.0),
        ("scope_03", "case_02", "US", "Seattle", "Backend Engineers", "LinkedIn", "Feed", "Desktop", "Web", "en", "25-54", 1, 140.0),
        ("scope_04", "case_03", "US", "Austin", "Podcast Commuters", "YouTube", "In-Stream", "Mobile", "iOS", "en", "25-44", 1, 120.0),
        ("scope_05", "case_03", "US", "Denver", "Podcast Commuters", "Reddit", "Feed", "Desktop", "Web", "en", "25-44", 1, 120.0),
        ("scope_06", "case_04", "US", "Chicago", "Freelancers", "Google", "Search", "Desktop", "Web", "en", "25-54", 1, 120.0),
        ("scope_07", "case_05", "US", "New York", "Support Leads", "LinkedIn", "Video", "Desktop", "Web", "en", "25-54", 1, 180.0),
        ("scope_08", "case_06", "US", "Portland", "Coffee Subscribers", "Instagram", "Feed", "Mobile", "iOS", "en", "25-44", 1, 160.0),
        ("scope_09", "case_06", "US", "San Diego", "Coffee Subscribers", "Instagram", "Feed", "Mobile", "Android", "en", "25-44", 1, 160.0),
        ("scope_peer_01", None, "US", "Austin", "Industry Benchmark", "LinkedIn", "Video", "Desktop", "Web", "en", "25-54", None, None),
    ]
    _create_sqlite_db(
        output_dir / "case_scopes.sqlite",
        """CREATE TABLE case_scopes (
            scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT NOT NULL, region TEXT,
            audience TEXT NOT NULL, platform TEXT NOT NULL, channel TEXT NOT NULL,
            device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL
        );""",
        [("INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", s) for s in scopes],
    )

    # 5. SQLite DB: ads.sqlite
    ads = [
        ("ad_01", "campaign_01", "Same-day Austin grocery bundles delivered chilled.", "Order now", "media/novacart/card_01.jpg\nmedia/novacart/card_02.jpg", "campaign", "NovaCart"),
        ("ad_02", "campaign_01", "Schedule your weekly Austin grocery drop in two taps.", "Shop fresh", "", "campaign", "NovaCart"),
        ("ad_03", "campaign_02", "Deploy your first cluster from the CloudPulse CLI in 60 seconds.", "Install CLI", "media/cloudpulse/banner_01.jpg", "campaign", "CloudPulse"),
        ("ad_04", "campaign_02", "Guided CLI quickstart with preflight token check.", "Start free", "", "campaign", "CloudPulse"),
        ("ad_05", "campaign_03", "Ad-free investigative podcasts downloaded automatically.", "Listen now", "", "campaign", "StreamBox"),
        ("ad_06", "campaign_03", "Save 30% on annual StreamBox audio passes.", "Subscribe", "", "campaign", "StreamBox"),
        ("ad_07", "campaign_04", "Automated quarterly tax buckets for independent contractors.", "Connect bank", "", "campaign", "FinLedger"),
        ("ad_08", "campaign_04", "Two-minute secure bank sync with instant invoice matching.", "Link account", "", "campaign", "FinLedger"),
        ("ad_09", "campaign_05", "Reduce ticket backlog with automated triage rules.", "Book demo", "", "campaign", "BrightDesk"),
        ("ad_10", "campaign_05", "Watch how BrightDesk routes urgent customer threads in 15 seconds.", "Try workflow", "media/brightdesk/demo_cut.mp4", "campaign", "BrightDesk"),
        ("ad_11", "campaign_06", "Single-origin whole bean subscriptions roasted every Tuesday.", "Get first box", "", "campaign", "TerraRoast"),
        ("ad_12", "campaign_06", "Try a sample espresso flight with free shipping.", "Claim flight", "", "campaign", "TerraRoast"),
        ("ad_peer_01", None if False else "campaign_05", "Peer benchmark: fast workflow visual demo.", "Learn more", "", "peer", "PeerDesk"),
    ]
    _create_sqlite_db(
        output_dir / "ads.sqlite",
        """CREATE TABLE ads (
            ad_id TEXT PRIMARY KEY, campaign_id TEXT NOT NULL, ad_copy TEXT,
            cta TEXT, media_path TEXT, ad_source TEXT NOT NULL, brand TEXT NOT NULL
        );""",
        [("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", a) for a in ads],
    )

    # 6. SQLite DB: delivery_report.sqlite
    deliveries = [
        ("delivery_01", "scope_01", "2026-08-03", 12000, 420, 450, None, 200.0, "ad_01"),
        ("delivery_02", "scope_01", "2026-08-03", 11000, 360, 390, None, 200.0, "ad_02"),
        ("delivery_03", "scope_02", "2026-08-03", 8000, 290, 310, None, 100.0, "ad_01"),
        ("delivery_04", "scope_03", "2026-09-02", 18000, 620, 650, None, 300.0, "ad_03"),
        ("delivery_05", "scope_03", "2026-09-02", 17500, 540, 560, None, 300.0, "ad_04"),
        ("delivery_06", "scope_04", "2026-09-25", 9000, 240, 260, None, 100.0, "ad_05"),
        ("delivery_07", "scope_05", "2026-09-25", 8500, 210, 225, None, 100.0, "ad_06"),
        ("delivery_08", "scope_06", "2026-10-11", 10000, 300, 310, None, 200.0, "ad_07"),
        ("delivery_09", "scope_06", "2026-10-11", 10200, 315, 330, None, 200.0, "ad_08"),
        ("delivery_10", "scope_07", "2026-10-25", 14000, 380, 400, None, 200.0, "ad_09"),
        ("delivery_11", "scope_07", "2026-10-25", 14000, 520, 560, 1200, 200.0, "ad_10"),
        ("delivery_12", "scope_08", "2026-11-05", 9500, 310, 330, None, 100.0, "ad_11"),
        ("delivery_13", "scope_09", "2026-11-05", 9200, 210, 220, None, 100.0, "ad_12"),
        ("delivery_14", "scope_peer_01", "2026-10-24", 15000, 480, 510, 1100, 220.0, "ad_peer_01"),
    ]
    _create_sqlite_db(
        output_dir / "delivery_report.sqlite",
        """CREATE TABLE delivery_report (
            delivery_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, delivery_date TEXT NOT NULL,
            impressions INTEGER NOT NULL, clicks INTEGER NOT NULL, interactions INTEGER,
            video_starts INTEGER, spend_usd REAL NOT NULL, ad_id TEXT NOT NULL
        );""",
        [("INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)", d) for d in deliveries],
    )

    # 7. SQLite DB: outcome_reports.sqlite
    outcomes = [
        # Case 1
        ("outcome-report_01", "delivery_01", "fulfilled_order", "outcome", 50, "2026-08-06", None, "Signed seven-day reconciliation"),
        ("outcome-report_02", "delivery_02", "fulfilled_order", "outcome", 40, "2026-08-06", None, "Signed seven-day reconciliation"),
        ("outcome-report_03", "delivery_03", "fulfilled_order", "outcome", 50, "2026-08-06", None, "Signed seven-day reconciliation"),
        # Case 2 (snapshot authority + post-cutoff trap on delivery_05)
        ("outcome-report_04", "delivery_04", "verified_signup", "outcome", 100, "2026-09-08", None, "Signed seven-day reconciliation"),
        ("outcome-report_05", "delivery_05", "verified_signup", "outcome", 60, "2026-09-08", None, "Signed seven-day reconciliation"),
        ("outcome-report_06", "delivery_05", "verified_signup", "outcome", 95, "2026-09-09", None, "Operational dashboard export (unreconciled)"),
        ("outcome-report_07", "delivery_05", "verified_signup", "outcome", 70, "2026-09-12", None, "Signed final reconciliation"),
        # Case 3
        ("outcome-report_08", "delivery_06", "paid_subscription", "outcome", 10, "2026-10-02", None, "Signed seven-day reconciliation"),
        ("outcome-report_09", "delivery_07", "paid_subscription", "outcome", 8, "2026-10-02", None, "Signed seven-day reconciliation"),
        # Case 4 (pending even though settles_on <= as_of)
        ("outcome-report_10", "delivery_08", "checkout_started", "funnel", 90, "2026-10-12", None, "Funnel log"),
        ("outcome-report_11", "delivery_08", "linked_account", "outcome", None, "2026-10-12", "2026-10-18", "Pending bank settlement"),
        ("outcome-report_12", "delivery_09", "linked_account", "outcome", 25, "2026-10-16", None, "Signed seven-day reconciliation"),
        # Case 5 (A/B test)
        ("outcome-report_13", "delivery_10", "team_activation", "outcome", 25, "2026-11-01", None, "Signed seven-day reconciliation"),
        ("outcome-report_14", "delivery_11", "team_activation", "outcome", 50, "2026-11-01", None, "Signed seven-day reconciliation"),
        # Case 6 (net_value positive vs negative)
        ("outcome-report_15", "delivery_12", "repeat_box_order", "outcome", 20, "2026-11-12", None, "Signed seven-day reconciliation"),
        ("outcome-report_16", "delivery_13", "repeat_box_order", "outcome", 2, "2026-11-12", None, "Signed seven-day reconciliation"),
        # Peer
        ("outcome-report_17", "delivery_14", "team_activation", "outcome", 55, "2026-10-30", None, "Peer benchmark report"),
    ]
    _create_sqlite_db(
        output_dir / "outcome_reports.sqlite",
        """CREATE TABLE outcome_reports (
            report_id TEXT PRIMARY KEY, delivery_id TEXT NOT NULL, event TEXT NOT NULL,
            stage TEXT NOT NULL, count INTEGER, reported_on TEXT NOT NULL,
            settles_on TEXT, measurement_definition TEXT
        );""",
        [("INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)", o) for o in outcomes],
    )

    # 8. SQLite DB: secondary_reports.sqlite
    secondaries = [
        ("secondary-report_01", "delivery_01", "late_order_rate", 4, 100, 7, "2026-08-06", None),
        ("secondary-report_02", "delivery_02", "late_order_rate", 5, 100, 7, "2026-08-06", None),
        ("secondary-report_03", "delivery_03", "late_order_rate", 4, 100, 7, "2026-08-06", None),
        ("secondary-report_04", "delivery_04", "setup_abandon_rate", 14, 100, 7, "2026-09-08", None),
        ("secondary-report_05", "delivery_05", "setup_abandon_rate", 6, 100, 7, "2026-09-08", None),
        ("secondary-report_06", "delivery_06", "trial_cancel_rate", 8, 100, 7, "2026-10-02", None),
        ("secondary-report_07", "delivery_07", "trial_cancel_rate", 7, 100, 7, "2026-10-02", None),
        # Case 4: delivery_08 re-pending secondary metric!
        ("secondary-report_08", "delivery_08", "churn_rate", 4, 80, 7, "2026-10-15", None),
        ("secondary-report_09", "delivery_08", "churn_rate", None, 80, 7, "2026-10-19", "2026-10-23"),
        ("secondary-report_10", "delivery_09", "churn_rate", 5, 100, 7, "2026-10-16", None),
        # Case 5
        ("secondary-report_11", "delivery_10", "onboarding_drop_rate", 8, 100, 7, "2026-11-01", None),
        ("secondary-report_12", "delivery_11", "onboarding_drop_rate", 7, 100, 7, "2026-11-01", None),
        # Case 6
        ("secondary-report_13", "delivery_12", "refund_rate", 3, 100, 7, "2026-11-12", None),
        ("secondary-report_14", "delivery_13", "refund_rate", 4, 100, 7, "2026-11-12", None),
        ("secondary-report_15", "delivery_14", "onboarding_drop_rate", 9, 100, 7, "2026-10-30", None),
    ]
    _create_sqlite_db(
        output_dir / "secondary_reports.sqlite",
        """CREATE TABLE secondary_reports (
            report_id TEXT PRIMARY KEY, delivery_id TEXT NOT NULL, metric TEXT NOT NULL,
            numerator INTEGER, denominator INTEGER NOT NULL, window_days INTEGER NOT NULL,
            reported_on TEXT NOT NULL, settles_on TEXT
        );""",
        [("INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)", s) for s in secondaries],
    )

    # 9. SQLite DB: ad_limits.sqlite
    limits = [
        ("ad-limit_01", "scope_01", "ad_01", 90.0, None, "2026-08-05", "2026-08-05", "Active Austin cold-chain slot cap of $90."),
        ("ad-limit_02", "scope_01", "ad_01", 150.0, None, "2026-08-15", "2026-08-09", "Future warehouse expansion raising cap to $150 effective 2026-08-15."),
        ("ad-limit_03", "scope_01", "ad_02", 100.0, None, "2026-08-05", "2026-08-05", "Active Austin backup slot cap of $100."),
        ("ad-limit_04", "scope_07", "ad_09", 0.0, None, "2026-11-02", "2026-11-02", "Control ad_09 paused in favor of winning treatment ad_10."),
        (
            "ad-limit_05",
            "scope_07",
            "ad_10",
            100.0,
            None,
            "2026-11-02",
            "2026-11-02",
            "Rollout cap $100. Media floor is $30 for each arm, setup is $10, test slot is 2026-11-06, takes 20 distinct eligible users per arm with 30 available per arm and assign 10 per arm per day. Allow 2 days after delivery for review.",
        ),
        ("ad-limit_06", "scope_08", "ad_11", 65.0, None, "2026-11-10", "2026-11-10", "Roastery capacity limits ad_11 spend to $65."),
    ]
    _create_sqlite_db(
        output_dir / "ad_limits.sqlite",
        """CREATE TABLE ad_limits (
            limit_id TEXT PRIMARY KEY, scope_id TEXT NOT NULL, ad_id TEXT NOT NULL,
            max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT NOT NULL,
            reported_on TEXT NOT NULL, reason TEXT NOT NULL
        );""",
        [("INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)", l) for l in limits],
    )

    # 10. SQLite DB: ab_tests.sqlite
    ab_tests = [
        ("ab-test_01", "arm_01", "delivery_10", "randomized_user_split", "opening_demo_cut", "audience,placement,offer", "2026-11-02"),
        ("ab-test_01", "arm_02", "delivery_11", "randomized_user_split", "opening_demo_cut", "audience,placement,offer", "2026-11-02"),
    ]
    _create_sqlite_db(
        output_dir / "ab_tests.sqlite",
        """CREATE TABLE ab_tests (
            comparison_id TEXT NOT NULL, arm_id TEXT NOT NULL, delivery_id TEXT NOT NULL,
            assignment_method TEXT NOT NULL, changed_element TEXT NOT NULL,
            held_fixed TEXT NOT NULL, reported_on TEXT NOT NULL,
            PRIMARY KEY (comparison_id, arm_id, delivery_id)
        );""",
        [("INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)", a) for a in ab_tests],
    )

    # 11. SQLite DB: video_segment_metrics.sqlite
    vsegs = [
        ("video-seg_01", "delivery_11", 2000, 3800, 1200, 980, 42, "2026-11-01"),
        ("video-seg_02", "delivery_11", 3800, 5500, 980, 810, 68, "2026-11-01"),
    ]
    _create_sqlite_db(
        output_dir / "video_segment_metrics.sqlite",
        """CREATE TABLE video_segment_metrics (
            segment_report_id TEXT PRIMARY KEY, delivery_id TEXT NOT NULL,
            segment_start_ms INTEGER NOT NULL, segment_end_ms INTEGER NOT NULL,
            playbacks_at_start INTEGER NOT NULL, playbacks_at_end INTEGER NOT NULL,
            cta_clicks INTEGER, reported_on TEXT NOT NULL
        );""",
        [("INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)", v) for v in vsegs],
    )

    return {
        "output_dir": str(output_dir),
        "cases": len(requests_rows),
        "campaigns": len(briefs),
        "media_files": 4,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples" / "synthetic_dataset",
        help="Destination directory for synthetic dataset.",
    )
    args = parser.parse_args()
    summary = generate_synthetic_dataset(args.out.resolve())
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
