"""Read-only repository for SQLite databases, CSV requests, and campaign briefs."""

from __future__ import annotations

import csv
import re
import sqlite3
from decimal import Decimal
from pathlib import Path

from .schemas import (
    AbTestRow,
    AdLimitRow,
    AdRecord,
    CampaignBrief,
    DeliveryRecord,
    OutcomeReportRow,
    RequestRecord,
    ScopeRecord,
    SecondaryReportRow,
    VideoSegmentRow,
    usd_to_cents,
)

_DELIVERY_ID_RE = re.compile(r"\bdelivery_\d+\b")
_USD_NUM_RE = re.compile(r"USD\s+([0-9]+(?:\.[0-9]+)?)", re.I)


class DatasetRepository:
    """Read-only access layer over the supplied dataset directory."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self._brief_cache: dict[str, CampaignBrief] | None = None

    def _connect(self, db_filename: str) -> sqlite3.Connection:
        """Open a SQLite database strictly read-only."""
        db_path = (self.dataset_dir / db_filename).resolve()
        if not db_path.exists():
            raise FileNotFoundError(f"Missing SQLite database: {db_path}")
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def load_requests(self, csv_path: str | Path | None = None) -> list[RequestRecord]:
        """Load marketing requests from CSV (defaults to dataset/marketing_requests.csv)."""
        target = Path(csv_path) if csv_path is not None else self.dataset_dir / "marketing_requests.csv"
        records: list[RequestRecord] = []
        with target.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                budget_usd = Decimal(row["budget_usd"].strip())
                out_val_raw = row.get("outcome_value_usd", "").strip()
                inc_val_raw = row.get("incentive_cost_usd", "").strip()
                records.append(
                    RequestRecord(
                        case_id=row["case_id"].strip(),
                        campaign_id=row["campaign_id"].strip(),
                        question=row["question"].strip(),
                        as_of=row["as_of"].strip(),
                        decision_deadline=row["decision_deadline"].strip(),
                        budget_cents=usd_to_cents(budget_usd),
                        budget_usd=budget_usd,
                        objective=row["objective"].strip(),  # type: ignore[arg-type]
                        success_event=row["success_event"].strip(),
                        outcome_value_cents=usd_to_cents(out_val_raw) if out_val_raw else None,
                        incentive_cost_cents=usd_to_cents(inc_val_raw) if inc_val_raw else 0,
                        secondary_metric=row["secondary_metric"].strip(),
                        secondary_operator=row["secondary_operator"].strip(),  # type: ignore[arg-type]
                        secondary_limit_pct=Decimal(row["secondary_limit_pct"].strip()),
                    )
                )
        return records

    def load_request_by_id(self, case_id: str, csv_path: str | Path | None = None) -> RequestRecord:
        """Load a single marketing request by case_id."""
        for req in self.load_requests(csv_path):
            if req.case_id == case_id:
                return req
        raise KeyError(f"Request not found for case_id={case_id}")

    def load_all_briefs(self) -> dict[str, CampaignBrief]:
        """Parse and cache all Markdown campaign briefs."""
        if self._brief_cache is not None:
            return self._brief_cache

        briefs_dir = self.dataset_dir / "campaign_briefs"
        parsed: dict[str, CampaignBrief] = {}
        for path in sorted(briefs_dir.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            brief = self._parse_brief_markdown(raw, path.name)
            parsed[brief.campaign_id] = brief
        self._brief_cache = parsed
        return parsed

    def load_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Retrieve a campaign brief by campaign_id."""
        briefs = self.load_all_briefs()
        if campaign_id not in briefs:
            raise KeyError(f"Campaign brief not found for campaign_id={campaign_id}")
        return briefs[campaign_id]

    @staticmethod
    def _parse_brief_markdown(raw: str, filename: str) -> CampaignBrief:
        lines = [line.rstrip() for line in raw.splitlines()]
        header = next((l[2:].strip() for l in lines if l.startswith("# ")), filename)
        if "·" in header:
            brand, title = [part.strip() for part in header.split("·", 1)]
        else:
            brand, title = header, header

        cid_match = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", raw)
        if not cid_match:
            raise ValueError(f"Missing Campaign ID in brief {filename}")
        campaign_id = cid_match.group(1).strip()

        def extract_section(heading: str) -> str:
            marker = f"## {heading}"
            if marker not in lines:
                return ""
            idx = lines.index(marker) + 1
            buf: list[str] = []
            while idx < len(lines) and not lines[idx].startswith("## "):
                if lines[idx].strip():
                    buf.append(lines[idx].strip())
                idx += 1
            return "\n".join(buf)

        def extract_bullet(section_text: str, label: str) -> str:
            pat = re.compile(rf"-\s+\*\*{re.escape(label)}\*\*\s+(.+)")
            for line in section_text.splitlines():
                m = pat.match(line.strip())
                if m:
                    return m.group(1).strip()
            return ""

        about = extract_section("What the campaign is about")
        success = extract_section("Success criteria")
        budget_sec = extract_section("Budget")

        total_budget_line = extract_bullet(budget_sec, "Total budget")
        testing_line = extract_bullet(budget_sec, "Testing allowance")
        total_m = _USD_NUM_RE.search(total_budget_line)
        test_m = _USD_NUM_RE.search(testing_line)

        return CampaignBrief(
            campaign_id=campaign_id,
            brand=brand,
            title=title,
            about=about,
            primary_metric_desc=extract_bullet(success, "Primary metric"),
            qualifying_outcome_desc=extract_bullet(success, "Qualifying outcome"),
            total_budget_usd=Decimal(total_m.group(1)) if total_m else None,
            testing_allowance_usd=Decimal(test_m.group(1)) if test_m else None,
            decision_deadline_desc=extract_bullet(budget_sec, "Decision deadline"),
            raw_markdown=raw,
        )

    @staticmethod
    def _row_to_scope(row: sqlite3.Row) -> ScopeRecord:
        max_spend = row["max_spend_usd"]
        return ScopeRecord(
            scope_id=row["scope_id"],
            case_id=row["case_id"],
            country=row["country"],
            region=row["region"],
            audience=row["audience"],
            platform=row["platform"],
            channel=row["channel"],
            device=row["device"],
            os=row["os"],
            language=row["language"],
            age_band=row["age_band"],
            eligible=row["eligible"],
            max_spend_cents=usd_to_cents(max_spend) if max_spend is not None else None,
            is_peer_scope=(row["case_id"] is None),
        )

    def get_case_scopes(self, case_id: str) -> list[ScopeRecord]:
        """Return all scopes belonging to case_id."""
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        return [self._row_to_scope(r) for r in rows]

    def get_scopes_by_ids(self, scope_ids: list[str]) -> dict[str, ScopeRecord]:
        """Return scopes indexed by scope_id."""
        if not scope_ids:
            return {}
        unique_ids = sorted(set(scope_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("case_scopes.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM case_scopes WHERE scope_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        return {r["scope_id"]: self._row_to_scope(r) for r in rows}

    def get_ads_by_ids(self, ad_ids: list[str]) -> dict[str, AdRecord]:
        """Return creative catalog entries indexed by ad_id."""
        if not ad_ids:
            return {}
        unique_ids = sorted(set(ad_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("ads.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM ads WHERE ad_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        return {r["ad_id"]: self._row_to_ad(r) for r in rows}

    def get_campaign_ads(self, campaign_id: str) -> list[AdRecord]:
        """Return all campaign and peer ads registered for campaign_id."""
        with self._connect("ads.sqlite") as conn:
            rows = conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        return [self._row_to_ad(r) for r in rows]

    @staticmethod
    def _row_to_ad(row: sqlite3.Row) -> AdRecord:
        raw_media = row["media_path"] or ""
        media_paths = [p.strip() for p in raw_media.splitlines() if p.strip()]
        return AdRecord(
            ad_id=row["ad_id"],
            campaign_id=row["campaign_id"],
            ad_copy=row["ad_copy"],
            cta=row["cta"],
            raw_media_path=raw_media,
            media_paths=media_paths,
            ad_source=row["ad_source"],
            brand=row["brand"],
        )

    @staticmethod
    def _row_to_delivery(row: sqlite3.Row) -> DeliveryRecord:
        return DeliveryRecord(
            delivery_id=row["delivery_id"],
            scope_id=row["scope_id"],
            delivery_date=row["delivery_date"],
            impressions=int(row["impressions"]),
            clicks=int(row["clicks"]),
            interactions=int(row["interactions"]) if row["interactions"] is not None else None,
            video_starts=int(row["video_starts"]) if row["video_starts"] is not None else None,
            spend_cents=usd_to_cents(row["spend_usd"]),
            ad_id=row["ad_id"],
        )

    def get_deliveries_for_scopes(self, scope_ids: list[str]) -> list[DeliveryRecord]:
        """Return deliveries associated with the given scope_ids."""
        if not scope_ids:
            return []
        unique_ids = sorted(set(scope_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) ORDER BY delivery_id",
                unique_ids,
            ).fetchall()
        return [self._row_to_delivery(r) for r in rows]

    def get_deliveries_by_ids(self, delivery_ids: list[str]) -> list[DeliveryRecord]:
        """Return specific deliveries by delivery_id."""
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id",
                unique_ids,
            ).fetchall()
        return [self._row_to_delivery(r) for r in rows]

    def get_peer_deliveries_for_campaign(self, campaign_id: str) -> list[DeliveryRecord]:
        """Return deliveries for peer ads belonging to campaign_id (kept strictly outside rollout)."""
        peer_ad_ids = [ad.ad_id for ad in self.get_campaign_ads(campaign_id) if ad.ad_source == "peer"]
        if not peer_ad_ids:
            return []
        placeholders = ",".join("?" * len(peer_ad_ids))
        with self._connect("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM delivery_report WHERE ad_id IN ({placeholders}) ORDER BY delivery_id",
                peer_ad_ids,
            ).fetchall()
        return [self._row_to_delivery(r) for r in rows]

    @staticmethod
    def extract_explicit_delivery_ids(question: str) -> list[str]:
        """Extract explicit delivery_N references mentioned in a request question."""
        return sorted(set(_DELIVERY_ID_RE.findall(question)))

    def get_outcome_reports(self, delivery_ids: list[str]) -> list[OutcomeReportRow]:
        """Return all raw outcome and funnel snapshots for delivery_ids."""
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("outcome_reports.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
                unique_ids,
            ).fetchall()
        return [
            OutcomeReportRow(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                event=r["event"],
                stage=r["stage"],
                count=int(r["count"]) if r["count"] is not None else None,
                reported_on=r["reported_on"],
                settles_on=r["settles_on"],
                measurement_definition=r["measurement_definition"],
            )
            for r in rows
        ]

    def get_secondary_reports(self, delivery_ids: list[str]) -> list[SecondaryReportRow]:
        """Return all raw secondary metric snapshots for delivery_ids."""
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("secondary_reports.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) ORDER BY reported_on, report_id",
                unique_ids,
            ).fetchall()
        return [
            SecondaryReportRow(
                report_id=r["report_id"],
                delivery_id=r["delivery_id"],
                metric=r["metric"],
                numerator=int(r["numerator"]) if r["numerator"] is not None else None,
                denominator=int(r["denominator"]),
                window_days=int(r["window_days"]),
                reported_on=r["reported_on"],
                settles_on=r["settles_on"],
            )
            for r in rows
        ]

    def get_ad_limits(self, scope_ids: list[str]) -> list[AdLimitRow]:
        """Return all ad_limits rows for scope_ids."""
        if not scope_ids:
            return []
        unique_ids = sorted(set(scope_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("ad_limits.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) ORDER BY effective_on, reported_on, limit_id",
                unique_ids,
            ).fetchall()
        return [
            AdLimitRow(
                limit_id=r["limit_id"],
                scope_id=r["scope_id"],
                ad_id=r["ad_id"],
                max_spend_cents=usd_to_cents(r["max_spend_usd"]) if r["max_spend_usd"] is not None else None,
                remaining_capacity=int(r["remaining_capacity"]) if r["remaining_capacity"] is not None else None,
                effective_on=r["effective_on"],
                reported_on=r["reported_on"],
                reason=r["reason"],
            )
            for r in rows
        ]

    def get_ab_tests_for_deliveries(self, delivery_ids: list[str]) -> list[AbTestRow]:
        """Return complete A/B test rows for any comparison linked to delivery_ids."""
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("ab_tests.sqlite") as conn:
            comp_rows = conn.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
            comp_ids = [r["comparison_id"] for r in comp_rows]
            if not comp_ids:
                return []
            cph = ",".join("?" * len(comp_ids))
            rows = conn.execute(
                f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) ORDER BY comparison_id, arm_id, delivery_id",
                comp_ids,
            ).fetchall()
        return [
            AbTestRow(
                comparison_id=r["comparison_id"],
                arm_id=r["arm_id"],
                delivery_id=r["delivery_id"],
                assignment_method=r["assignment_method"],
                changed_element=r["changed_element"],
                held_fixed=r["held_fixed"],
                reported_on=r["reported_on"],
            )
            for r in rows
        ]

    def get_video_segments(self, delivery_ids: list[str]) -> list[VideoSegmentRow]:
        """Return video segment metrics for delivery_ids ordered by segment_start_ms."""
        if not delivery_ids:
            return []
        unique_ids = sorted(set(delivery_ids))
        placeholders = ",".join("?" * len(unique_ids))
        with self._connect("video_segment_metrics.sqlite") as conn:
            rows = conn.execute(
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id, segment_start_ms",
                unique_ids,
            ).fetchall()
        return [
            VideoSegmentRow(
                segment_report_id=r["segment_report_id"],
                delivery_id=r["delivery_id"],
                segment_start_ms=int(r["segment_start_ms"]),
                segment_end_ms=int(r["segment_end_ms"]),
                playbacks_at_start=int(r["playbacks_at_start"]),
                playbacks_at_end=int(r["playbacks_at_end"]),
                cta_clicks=int(r["cta_clicks"]) if r["cta_clicks"] is not None else None,
                reported_on=r["reported_on"],
            )
            for r in rows
        ]
