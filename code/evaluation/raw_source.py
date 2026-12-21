"""Independent read-only raw-source loader and temporal/metric reconstructor for Phase 5 evaluation.

Zero imports from the agent's runtime decision modules (evidence, metrics, comparisons,
constraints, optimizer, output_schema, media, tools, agent).
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any


def to_cents(val: str | int | float | Decimal | None) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    d = Decimal(s)
    return int((d * 100).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def cents_to_dec(cents: int) -> Decimal:
    return (Decimal(cents) / Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)


def round_even(val: Decimal, places: int = 2) -> float:
    q = Decimal(10) ** -places
    return float(val.quantize(q, rounding=ROUND_HALF_EVEN))


def open_ro_db(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


@dataclass
class RawRequest:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_cents: int
    objective: str
    success_event: str
    outcome_value_cents: int | None
    incentive_cost_cents: int
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: Decimal


@dataclass
class RawMetricEval:
    source_id: str | None
    status: str  # confirmed | pending | unavailable | partial_window | projected
    value: Decimal | None
    unit: str
    qualifying_outcomes: int | None = None
    numerator: int | None = None
    denominator: int | None = None
    meets_limit: bool | None = None
    is_provisional: bool = False
    reported_on: str | None = None
    settles_on: str | None = None
    measurement_definition: str | None = None


@dataclass
class RawDelivery:
    delivery_id: str
    scope_id: str
    ad_id: str
    ad_source: str
    brand: str
    ad_copy: str
    cta: str
    media_paths: list[str]
    scope: dict[str, Any]
    delivery_date: str
    impressions: int
    clicks: int
    spend_cents: int
    primary: RawMetricEval
    secondary: RawMetricEval
    active_limit: dict[str, Any] | None
    future_limits: list[dict[str, Any]] = field(default_factory=list)
    video_segments: list[dict[str, Any]] = field(default_factory=list)
    is_rollout_eligible: bool = False
    ineligibility_reasons: list[str] = field(default_factory=list)
    post_cutoff_ids: set[str] = field(default_factory=set)
    visible_source_ids: set[str] = field(default_factory=set)


@dataclass
class RawComparisonArm:
    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    scope_ids: list[str]
    poolable: bool
    pooling_reason: str | None
    spend_cents: int | None
    outcomes: int | None
    primary_value: Decimal | None
    primary_status: str
    secondary_value: Decimal | None
    secondary_status: str
    meets_limit: bool | None


@dataclass
class RawComparison:
    comparison_id: str
    reported_on: str
    is_visible: bool
    changed_elements: list[str]
    held_fixed_elements: list[str]
    is_confounded: bool
    confound_reasons: list[str]
    is_fully_settled: bool
    arms: list[RawComparisonArm]


@dataclass
class RawCaseData:
    request: RawRequest
    brief_markdown: str
    scopes: dict[str, dict[str, Any]]
    ads: dict[str, dict[str, Any]]
    deliveries: list[RawDelivery]
    explicit_deliveries: list[RawDelivery]
    peer_deliveries: list[RawDelivery]
    future_limits: list[dict[str, Any]]
    comparisons: list[RawComparison]
    visible_source_ids: set[str]
    post_cutoff_source_ids: set[str]
    source_texts: dict[str, str]


_DELIVERY_ID_RE = re.compile(r"\b(delivery_\d+)\b")


def _parse_json_list_or_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    txt = raw.strip()
    if txt.startswith("["):
        try:
            arr = json.loads(txt)
            if isinstance(arr, list):
                return [str(x).strip() for x in arr if str(x).strip()]
        except Exception:
            pass
    return [p.strip() for p in re.split(r"[,;\n]+", txt) if p.strip()]


def _outcome_authority_rank(defn: str | None) -> tuple[int, str]:
    d = (defn or "").strip().lower()
    if not d:
        return (2, "")
    if "placeholder" in d:
        return (0, d)
    if "operational dashboard export" in d or "provisional" in d or "unreconciled" in d:
        return (1, d)
    if "partial" in d or "window" in d and "signed" not in d and "reconcil" not in d and "mature" not in d:
        return (2, d)
    if any(k in d for k in ("signed", "reconcil", "mature", "settled", "final", "audited")):
        return (4, d)
    return (3, d)


def select_outcome_snapshot(
    rows: list[dict[str, Any]],
    as_of: str,
    objective: str,
    spend_cents: int,
    outcome_value_cents: int | None,
    incentive_cost_cents: int,
) -> tuple[RawMetricEval, set[str], set[str]]:
    visible_ids: set[str] = set()
    post_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r["report_id"])
        if str(r["reported_on"]) > as_of:
            post_ids.add(rid)
            continue
        visible_ids.add(rid)
        defn_low = str(r.get("measurement_definition") or "").lower()
        if "placeholder" in defn_low:
            continue
        candidates.append(r)

    if not candidates:
        return (
            RawMetricEval(
                source_id=None,
                status="unavailable",
                value=None,
                unit="USD" if objective in ("cost_per_outcome", "net_value") else "count",
            ),
            visible_ids,
            post_ids,
        )

    # Prefer highest authority rank, then latest reported_on
    def sort_key(r: dict[str, Any]) -> tuple[int, str, str]:
        rank, _ = _outcome_authority_rank(r.get("measurement_definition"))
        return (rank, str(r["reported_on"]), str(r["report_id"]))

    best = max(candidates, key=sort_key)
    defn = str(best.get("measurement_definition") or "")
    defn_low = defn.lower()
    cnt = best.get("count")
    is_prov = "operational dashboard export" in defn_low or "provisional" in defn_low
    is_partial = "partial" in defn_low and "signed" not in defn_low and "reconcil" not in defn_low

    if cnt is None:
        return (
            RawMetricEval(
                source_id=str(best["report_id"]),
                status="pending",
                value=None,
                unit="USD" if objective in ("cost_per_outcome", "net_value") else "count",
                qualifying_outcomes=None,
                is_provisional=True,
                reported_on=str(best["reported_on"]),
                settles_on=best.get("settles_on"),
                measurement_definition=defn,
            ),
            visible_ids,
            post_ids,
        )

    q_out = int(cnt)
    if is_partial:
        status = "partial_window"
    else:
        status = "confirmed"

    val, unit = compute_primary(objective, spend_cents, q_out, outcome_value_cents, incentive_cost_cents)
    if val is None and status == "confirmed":
        status = "unavailable"

    return (
        RawMetricEval(
            source_id=str(best["report_id"]),
            status=status,
            value=val,
            unit=unit,
            qualifying_outcomes=q_out,
            is_provisional=is_prov,
            reported_on=str(best["reported_on"]),
            settles_on=best.get("settles_on"),
            measurement_definition=defn,
        ),
        visible_ids,
        post_ids,
    )


def compute_primary(
    objective: str,
    spend_cents: int,
    outcomes: int,
    outcome_value_cents: int | None,
    incentive_cost_cents: int,
) -> tuple[Decimal | None, str]:
    if objective == "max_confirmed_outcomes":
        return Decimal(outcomes), "count"
    if objective == "cost_per_outcome":
        if outcomes <= 0:
            return None, "USD"
        return Decimal(spend_cents) / Decimal(100 * outcomes), "USD"
    if objective == "net_value":
        if outcome_value_cents is None:
            return None, "USD"
        net_cents = (outcome_value_cents - incentive_cost_cents) * outcomes - spend_cents
        return Decimal(net_cents) / Decimal(100), "USD"
    raise ValueError(f"Unsupported objective: {objective}")


def eval_secondary_limit(num: int, den: int, op: str, limit_pct: Decimal) -> tuple[Decimal | None, bool | None]:
    if den <= 0:
        return None, None
    rate = (Decimal(num) * Decimal(100)) / Decimal(den)
    # Exact cross-multiplication: 100 * num <op> limit_pct * den
    lhs = Decimal(num) * Decimal(100)
    rhs = limit_pct * Decimal(den)
    if op == "<=":
        return rate, lhs <= rhs
    if op == ">=":
        return rate, lhs >= rhs
    raise ValueError(f"Unsupported operator: {op}")


def select_secondary_snapshot(
    rows: list[dict[str, Any]],
    as_of: str,
    op: str,
    limit_pct: Decimal,
) -> tuple[RawMetricEval, set[str], set[str]]:
    visible_ids: set[str] = set()
    post_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r["report_id"])
        if str(r["reported_on"]) > as_of:
            post_ids.add(rid)
            continue
        visible_ids.add(rid)
        candidates.append(r)

    if not candidates:
        return (
            RawMetricEval(
                source_id=None,
                status="unavailable",
                value=None,
                unit="percent",
                meets_limit=None,
            ),
            visible_ids,
            post_ids,
        )

    best = max(candidates, key=lambda r: (str(r["reported_on"]), str(r["report_id"])))
    num = best.get("numerator")
    den = best.get("denominator")
    if num is None:
        return (
            RawMetricEval(
                source_id=str(best["report_id"]),
                status="pending",
                value=None,
                unit="percent",
                numerator=None,
                denominator=int(den) if den is not None else None,
                meets_limit=None,
                reported_on=str(best["reported_on"]),
                settles_on=best.get("settles_on"),
            ),
            visible_ids,
            post_ids,
        )

    n_int = int(num)
    d_int = int(den) if den is not None else 0
    if d_int <= 0:
        return (
            RawMetricEval(
                source_id=str(best["report_id"]),
                status="unavailable",
                value=None,
                unit="percent",
                numerator=n_int,
                denominator=d_int,
                meets_limit=None,
                reported_on=str(best["reported_on"]),
                settles_on=best.get("settles_on"),
            ),
            visible_ids,
            post_ids,
        )

    rate, meets = eval_secondary_limit(n_int, d_int, op, limit_pct)
    return (
        RawMetricEval(
            source_id=str(best["report_id"]),
            status="confirmed",
            value=rate,
            unit="percent",
            numerator=n_int,
            denominator=d_int,
            meets_limit=meets,
            reported_on=str(best["reported_on"]),
            settles_on=best.get("settles_on"),
        ),
        visible_ids,
        post_ids,
    )


class RawDatasetReader:
    """Independent raw SQLite/CSV/brief reader (strictly read-only)."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self._conns: dict[str, sqlite3.Connection] = {}
        self._briefs: dict[str, str] = {}
        self._ads_cache: dict[str, dict[str, Any]] | None = None

    def _db(self, name: str) -> sqlite3.Connection:
        if name not in self._conns:
            self._conns[name] = open_ro_db(self.dataset_dir / f"{name}.sqlite")
        return self._conns[name]

    def close(self) -> None:
        for c in self._conns.values():
            c.close()
        self._conns.clear()

    def load_requests(self, csv_path: Path) -> list[RawRequest]:
        out: list[RawRequest] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                out.append(
                    RawRequest(
                        case_id=row["case_id"],
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=row["as_of"],
                        decision_deadline=row["decision_deadline"],
                        budget_cents=to_cents(row["budget_usd"]) or 0,
                        objective=row["objective"],
                        success_event=row["success_event"],
                        outcome_value_cents=to_cents(row.get("outcome_value_usd")),
                        incentive_cost_cents=to_cents(row.get("incentive_cost_usd")) or 0,
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],
                        secondary_limit_pct=Decimal(str(row["secondary_limit_pct"])),
                    )
                )
        return out

    def load_brief(self, campaign_id: str) -> str:
        if not self._briefs:
            for p in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
                txt = p.read_text(encoding="utf-8")
                m = re.search(r"(campaign_\d+)", txt)
                if m:
                    self._briefs[m.group(1)] = txt
        return self._briefs.get(campaign_id, "")

    def load_all_ads(self) -> dict[str, dict[str, Any]]:
        if self._ads_cache is None:
            rows = self._db("ads").execute("SELECT * FROM ads").fetchall()
            self._ads_cache = {}
            for r in rows:
                d = dict(r)
                mp = str(d.get("media_path") or "")
                d["media_paths"] = [p.strip() for p in mp.splitlines() if p.strip()]
                self._ads_cache[d["ad_id"]] = d
        return self._ads_cache

    def _build_delivery(
        self,
        d_row: dict[str, Any],
        scope_row: dict[str, Any],
        ad_row: dict[str, Any],
        req: RawRequest,
        outcome_rows: list[dict[str, Any]],
        sec_rows: list[dict[str, Any]],
        limit_rows: list[dict[str, Any]],
        vseg_rows: list[dict[str, Any]],
    ) -> RawDelivery:
        spend_cents = to_cents(d_row["spend_usd"]) or 0
        primary, p_vis, p_post = select_outcome_snapshot(
            outcome_rows,
            req.as_of,
            req.objective,
            spend_cents,
            req.outcome_value_cents,
            req.incentive_cost_cents,
        )
        secondary, s_vis, s_post = select_secondary_snapshot(
            sec_rows,
            req.as_of,
            req.secondary_operator,
            req.secondary_limit_pct,
        )

        active_cand: list[dict[str, Any]] = []
        future_lims: list[dict[str, Any]] = []
        l_vis: set[str] = set()
        l_post: set[str] = set()
        for lr in limit_rows:
            lid = str(lr["limit_id"])
            if str(lr["reported_on"]) > req.as_of:
                l_post.add(lid)
                continue
            l_vis.add(lid)
            if str(lr["effective_on"]) <= req.as_of:
                active_cand.append(lr)
            else:
                future_lims.append(lr)

        active_limit = (
            max(active_cand, key=lambda r: (str(r["effective_on"]), str(r["reported_on"]), str(r["limit_id"])))
            if active_cand
            else None
        )

        v_vis_rows: list[dict[str, Any]] = []
        v_vis: set[str] = set()
        v_post: set[str] = set()
        for vr in vseg_rows:
            vid = str(vr["segment_report_id"])
            if str(vr["reported_on"]) > req.as_of:
                v_post.add(vid)
                continue
            v_vis.add(vid)
            v_vis_rows.append(vr)

        # Rollout eligibility (mirrors raw domain contract independently)
        reasons: list[str] = []
        if scope_row.get("case_id") != req.case_id:
            reasons.append("peer_or_external_scope")
        if scope_row.get("eligible") != 1:
            reasons.append("scope_ineligible")
        if ad_row.get("ad_source") != "campaign":
            reasons.append("peer_ad")
        if primary.status != "confirmed" or primary.is_provisional:
            reasons.append(f"primary_not_confirmed:{primary.status}")
        if secondary.status != "confirmed" or secondary.meets_limit is not True:
            reasons.append(f"secondary_not_confirmed_pass:{secondary.status}:{secondary.meets_limit}")
        scope_max = to_cents(scope_row.get("max_spend_usd"))
        lim_max = to_cents(active_limit.get("max_spend_usd")) if active_limit else None
        if scope_max == 0:
            reasons.append("scope_max_spend_zero")
        if lim_max == 0:
            reasons.append("active_limit_max_spend_zero")

        vis_ids = {d_row["delivery_id"], scope_row["scope_id"], ad_row["ad_id"]} | p_vis | s_vis | l_vis | v_vis
        post_ids = p_post | s_post | l_post | v_post

        return RawDelivery(
            delivery_id=str(d_row["delivery_id"]),
            scope_id=str(scope_row["scope_id"]),
            ad_id=str(ad_row["ad_id"]),
            ad_source=str(ad_row.get("ad_source") or ""),
            brand=str(ad_row.get("brand") or ""),
            ad_copy=str(ad_row.get("ad_copy") or ""),
            cta=str(ad_row.get("cta") or ""),
            media_paths=list(ad_row.get("media_paths") or []),
            scope=scope_row,
            delivery_date=str(d_row["delivery_date"]),
            impressions=int(d_row["impressions"]),
            clicks=int(d_row["clicks"]),
            spend_cents=spend_cents,
            primary=primary,
            secondary=secondary,
            active_limit=active_limit,
            future_limits=future_lims,
            video_segments=v_vis_rows,
            is_rollout_eligible=(len(reasons) == 0),
            ineligibility_reasons=reasons,
            post_cutoff_ids=post_ids,
            visible_source_ids=vis_ids,
        )

    def reconstruct_case(self, req: RawRequest) -> RawCaseData:
        all_ads = self.load_all_ads()
        campaign_ads = {aid: a for aid, a in all_ads.items() if a["campaign_id"] == req.campaign_id}

        scope_rows = self._db("case_scopes").execute(
            "SELECT * FROM case_scopes WHERE case_id = ?", (req.case_id,)
        ).fetchall()
        scopes = {r["scope_id"]: dict(r) for r in scope_rows}
        scope_ids = list(scopes.keys())

        def fetch_for_dids(d_rows: list[dict[str, Any]], scope_lookup: dict[str, dict[str, Any]]) -> list[RawDelivery]:
            if not d_rows:
                return []
            dids = [r["delivery_id"] for r in d_rows]
            ph = ",".join("?" for _ in dids)
            all_out_rows = self._db("outcome_reports").execute(
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph})",
                dids,
            ).fetchall()
            out_rows = [r for r in all_out_rows if r["event"] == req.success_event]
            funnel_rows = [r for r in all_out_rows if r["stage"] == "funnel" and r["event"] != req.success_event]
            sec_rows = self._db("secondary_reports").execute(
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph}) AND metric = ?",
                [*dids, req.secondary_metric],
            ).fetchall()
            vseg_rows = self._db("video_segment_metrics").execute(
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph})", dids
            ).fetchall()

            sids = sorted({r["scope_id"] for r in d_rows})
            sph = ",".join("?" for _ in sids)
            lim_rows = self._db("ad_limits").execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({sph})", sids
            ).fetchall()

            out_by_d: dict[str, list[dict[str, Any]]] = {}
            for r in out_rows:
                out_by_d.setdefault(r["delivery_id"], []).append(dict(r))
            funnel_by_d: dict[str, list[dict[str, Any]]] = {}
            for r in funnel_rows:
                funnel_by_d.setdefault(r["delivery_id"], []).append(dict(r))
            sec_by_d: dict[str, list[dict[str, Any]]] = {}
            for r in sec_rows:
                sec_by_d.setdefault(r["delivery_id"], []).append(dict(r))
            vseg_by_d: dict[str, list[dict[str, Any]]] = {}
            for r in vseg_rows:
                vseg_by_d.setdefault(r["delivery_id"], []).append(dict(r))
            lim_by_sa: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for r in lim_rows:
                d = dict(r)
                lim_by_sa.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

            built: list[RawDelivery] = []
            for dr in d_rows:
                did = dr["delivery_id"]
                sid = dr["scope_id"]
                aid = dr["ad_id"]
                rd = self._build_delivery(
                    dr,
                    scope_lookup[sid],
                    all_ads[aid],
                    req,
                    out_by_d.get(did, []),
                    sec_by_d.get(did, []),
                    lim_by_sa.get((sid, aid), []),
                    vseg_by_d.get(did, []),
                )
                for fr in funnel_by_d.get(did, []):
                    frid = str(fr["report_id"])
                    if str(fr["reported_on"]) <= req.as_of:
                        rd.visible_source_ids.add(frid)
                    else:
                        rd.post_cutoff_ids.add(frid)
                built.append(rd)
            return built

        case_d_rows: list[dict[str, Any]] = []
        if scope_ids:
            sph = ",".join("?" for _ in scope_ids)
            case_d_rows = [
                dict(r)
                for r in self._db("delivery_report")
                .execute(f"SELECT * FROM delivery_report WHERE scope_id IN ({sph})", scope_ids)
                .fetchall()
            ]
        deliveries = fetch_for_dids(case_d_rows, scopes)

        # Explicit delivery_N mentioned in question outside case_scopes
        explicit_dids = _DELIVERY_ID_RE.findall(req.question)
        known_dids = {d.delivery_id for d in deliveries}
        extra_dids = [d for d in dict.fromkeys(explicit_dids) if d not in known_dids]
        explicit_deliveries: list[RawDelivery] = []
        extra_scopes: dict[str, dict[str, Any]] = {}
        if extra_dids:
            ep = ",".join("?" for _ in extra_dids)
            ed_rows = [
                dict(r)
                for r in self._db("delivery_report")
                .execute(f"SELECT * FROM delivery_report WHERE delivery_id IN ({ep})", extra_dids)
                .fetchall()
            ]
            esids = sorted({r["scope_id"] for r in ed_rows})
            if esids:
                esp = ",".join("?" for _ in esids)
                for r in self._db("case_scopes").execute(
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({esp})", esids
                ).fetchall():
                    extra_scopes[r["scope_id"]] = dict(r)
            explicit_deliveries = fetch_for_dids(ed_rows, extra_scopes)

        # Peer deliveries for same campaign
        peer_ad_ids = [aid for aid, a in campaign_ads.items() if a["ad_source"] == "peer"]
        peer_deliveries: list[RawDelivery] = []
        peer_scopes: dict[str, dict[str, Any]] = {}
        if peer_ad_ids:
            aph = ",".join("?" for _ in peer_ad_ids)
            pd_rows = [
                dict(r)
                for r in self._db("delivery_report")
                .execute(f"SELECT * FROM delivery_report WHERE ad_id IN ({aph})", peer_ad_ids)
                .fetchall()
            ]
            psids = sorted({r["scope_id"] for r in pd_rows})
            if psids:
                psp = ",".join("?" for _ in psids)
                for r in self._db("case_scopes").execute(
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({psp})", psids
                ).fetchall():
                    peer_scopes[r["scope_id"]] = dict(r)
            peer_deliveries = fetch_for_dids(pd_rows, peer_scopes)

        # Future limits across case_scopes
        future_limits: list[dict[str, Any]] = []
        seen_fl: set[str] = set()
        for d in deliveries:
            for fl in d.future_limits:
                if fl["limit_id"] not in seen_fl:
                    seen_fl.add(fl["limit_id"])
                    future_limits.append(fl)

        # Reconstruct A/B comparisons from raw ab_tests
        all_d_map = {d.delivery_id: d for d in deliveries + explicit_deliveries + peer_deliveries}
        case_dids = [d.delivery_id for d in deliveries]
        comparisons: list[RawComparison] = []
        vis_comp_ids: set[str] = set()
        post_comp_ids: set[str] = set()
        if case_dids:
            cph = ",".join("?" for _ in case_dids)
            comp_ids = [
                r[0]
                for r in self._db("ab_tests")
                .execute(f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({cph})", case_dids)
                .fetchall()
            ]
            if comp_ids:
                cmph = ",".join("?" for _ in comp_ids)
                ab_rows = [
                    dict(r)
                    for r in self._db("ab_tests")
                    .execute(f"SELECT * FROM ab_tests WHERE comparison_id IN ({cmph})", comp_ids)
                    .fetchall()
                ]
                by_cid: dict[str, list[dict[str, Any]]] = {}
                for r in ab_rows:
                    by_cid.setdefault(r["comparison_id"], []).append(r)

                # Fetch any deliveries referenced by ab_tests not yet loaded
                ab_dids = {r["delivery_id"] for r in ab_rows} - set(all_d_map.keys())
                if ab_dids:
                    adph = ",".join("?" for _ in ab_dids)
                    abd_rows = [
                        dict(r)
                        for r in self._db("delivery_report")
                        .execute(f"SELECT * FROM delivery_report WHERE delivery_id IN ({adph})", list(ab_dids))
                        .fetchall()
                    ]
                    absids = sorted({r["scope_id"] for r in abd_rows})
                    ab_scopes: dict[str, dict[str, Any]] = {}
                    if absids:
                        absp = ",".join("?" for _ in absids)
                        for sr in self._db("case_scopes").execute(
                            f"SELECT * FROM case_scopes WHERE scope_id IN ({absp})", absids
                        ).fetchall():
                            ab_scopes[sr["scope_id"]] = dict(sr)
                    for rd in fetch_for_dids(abd_rows, ab_scopes):
                        all_d_map[rd.delivery_id] = rd

                for cid, rows in sorted(by_cid.items()):
                    rep_on = max(str(r["reported_on"]) for r in rows)
                    is_vis = rep_on <= req.as_of
                    if is_vis:
                        vis_comp_ids.add(cid)
                    else:
                        post_comp_ids.add(cid)
                    changed = _parse_json_list_or_csv(rows[0].get("changed_element"))
                    fixed = _parse_json_list_or_csv(rows[0].get("held_fixed"))

                    arm_groups: dict[str, list[dict[str, Any]]] = {}
                    for r in rows:
                        arm_groups.setdefault(r["arm_id"], []).append(r)

                    arms: list[RawComparisonArm] = []
                    all_settled = True
                    for arm_id, arows in sorted(arm_groups.items()):
                        d_objs = [all_d_map[r["delivery_id"]] for r in arows if r["delivery_id"] in all_d_map]
                        assign_text = " ".join(str(r.get("assignment_method") or "") for r in arows).lower()
                        poolable = True
                        pool_reason: str | None = None
                        if len(d_objs) > 1:
                            if any(k in assign_text for k in ("overlap", "refill", "duplicate", "non-comparable")):
                                poolable = False
                                pool_reason = "multi_delivery_arm_non_poolable"
                            elif not all(
                                d.primary.status == "confirmed"
                                and not d.primary.is_provisional
                                and d.secondary.status == "confirmed"
                                for d in d_objs
                            ):
                                poolable = False
                                pool_reason = "unsettled_arm_delivery"
                        elif d_objs:
                            d0 = d_objs[0]
                            if d0.primary.status != "confirmed" or d0.secondary.status != "confirmed":
                                all_settled = False

                        if not d_objs or not poolable or any(
                            d.primary.status != "confirmed" or d.secondary.status != "confirmed" for d in d_objs
                        ):
                            all_settled = False

                        if poolable and d_objs and all(d.primary.qualifying_outcomes is not None for d in d_objs):
                            sp = sum(d.spend_cents for d in d_objs)
                            oc = sum(d.primary.qualifying_outcomes or 0 for d in d_objs)
                            pval, _ = compute_primary(
                                req.objective, sp, oc, req.outcome_value_cents, req.incentive_cost_cents
                            )
                            p_st = "confirmed" if all(d.primary.status == "confirmed" for d in d_objs) else "pending"
                        else:
                            sp = sum(d.spend_cents for d in d_objs) if d_objs else None
                            oc = None
                            pval = None
                            p_st = d_objs[0].primary.status if d_objs else "unavailable"

                        if poolable and d_objs and all(
                            d.secondary.numerator is not None and (d.secondary.denominator or 0) > 0 for d in d_objs
                        ):
                            snum = sum(d.secondary.numerator or 0 for d in d_objs)
                            sden = sum(d.secondary.denominator or 0 for d in d_objs)
                            sval, smeets = eval_secondary_limit(
                                snum, sden, req.secondary_operator, req.secondary_limit_pct
                            )
                            s_st = "confirmed"
                        else:
                            sval, smeets = None, None
                            s_st = d_objs[0].secondary.status if d_objs else "unavailable"

                        arms.append(
                            RawComparisonArm(
                                arm_id=arm_id,
                                delivery_ids=[d.delivery_id for d in d_objs],
                                ad_ids=sorted({d.ad_id for d in d_objs}),
                                scope_ids=sorted({d.scope_id for d in d_objs}),
                                poolable=poolable,
                                pooling_reason=pool_reason,
                                spend_cents=sp,
                                outcomes=oc,
                                primary_value=pval,
                                primary_status=p_st,
                                secondary_value=sval,
                                secondary_status=s_st,
                                meets_limit=smeets,
                            )
                        )

                    confound_reasons: list[str] = []
                    ce_raw = " ".join(str(r.get("changed_element") or "") for r in rows).lower()
                    if len(changed) > 1 and not ce_raw.startswith("this is the "):
                        confound_reasons.append(f"multiple_varied_elements:{changed}")
                    if re.search(r"changed in both|also reports a|confirms a different|also changed", ce_raw):
                        confound_reasons.append("multiple_changes_in_changed_element_prose")
                    if "added an opening line" in ce_raw and "cta changed" in ce_raw:
                        confound_reasons.append("opening_line_and_cta_both_changed")
                    if "primary ad copy language" in ce_raw and "cta changed" in ce_raw:
                        confound_reasons.append("language_and_cta_both_changed")

                    arm_ads_list = [all_d_map[r["delivery_id"]] for r in rows if r["delivery_id"] in all_d_map]
                    if len({d.ad_id for d in arm_ads_list}) >= 2:
                        ctas = {d.cta.strip() for d in arm_ads_list}
                        copies = {d.ad_copy.strip() for d in arm_ads_list}
                        medias = {tuple(d.media_paths) for d in arm_ads_list}
                        diffs = (1 if len(ctas) > 1 else 0) + (1 if len(copies) > 1 else 0) + (1 if len(medias) > 1 else 0)
                        if diffs >= 2:
                            confound_reasons.append("multiple_ad_fields_differ_across_arms")

                    arm_scopes = [
                        all_d_map[r["delivery_id"]].scope
                        for r in rows
                        if r["delivery_id"] in all_d_map
                    ]
                    if len({s.get("language") for s in arm_scopes}) > 1:
                        confound_reasons.append("audience_language_differs_across_arms")
                    if len({s.get("audience") for s in arm_scopes}) > 1:
                        confound_reasons.append("audience_segment_differs_across_arms")
                    if len({s.get("placement") for s in arm_scopes if "placement" in s}) > 1:
                        confound_reasons.append("placement_differs_across_arms")

                    comparisons.append(
                        RawComparison(
                            comparison_id=cid,
                            reported_on=rep_on,
                            is_visible=is_vis,
                            changed_elements=changed,
                            held_fixed_elements=fixed,
                            is_confounded=bool(confound_reasons),
                            confound_reasons=confound_reasons,
                            is_fully_settled=all_settled,
                            arms=arms,
                        )
                    )

        brief_md = self.load_brief(req.campaign_id)
        vis_ids: set[str] = {req.case_id, req.campaign_id} | set(scopes.keys()) | set(campaign_ads.keys()) | vis_comp_ids
        post_ids: set[str] = set(post_comp_ids)
        source_texts: dict[str, str] = {
            req.case_id: req.question,
            req.campaign_id: brief_md,
        }
        for sid, sr in scopes.items():
            source_texts[sid] = json.dumps(sr, sort_keys=True)
        for aid, ar in campaign_ads.items():
            source_texts[aid] = f"{ar.get('ad_copy', '')} {ar.get('cta', '')}"
        for d in deliveries + explicit_deliveries + peer_deliveries:
            vis_ids |= d.visible_source_ids
            post_ids |= d.post_cutoff_ids
            if d.active_limit:
                source_texts[d.active_limit["limit_id"]] = str(d.active_limit.get("reason") or "")
            for fl in d.future_limits:
                source_texts[fl["limit_id"]] = str(fl.get("reason") or "")

        return RawCaseData(
            request=req,
            brief_markdown=brief_md,
            scopes=scopes,
            ads=campaign_ads,
            deliveries=deliveries,
            explicit_deliveries=explicit_deliveries,
            peer_deliveries=peer_deliveries,
            future_limits=future_limits,
            comparisons=comparisons,
            visible_source_ids=vis_ids,
            post_cutoff_source_ids=post_ids,
            source_texts=source_texts,
        )


def probe_video_duration_ms(dataset_dir: Path, rel_media_path: str) -> int | None:
    """Independently inspect local video duration using ffprobe with path confinement."""
    media_root = (dataset_dir / "media").resolve()
    rel_clean = rel_media_path.strip().lstrip("/")
    if rel_clean.startswith("media/"):
        rel_clean = rel_clean[len("media/") :]
    target = (media_root / rel_clean).resolve()
    try:
        target.relative_to(media_root)
    except ValueError:
        return None
    if not target.is_file():
        return None
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", str(target)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return None
        info = json.loads(proc.stdout)
        dur = info.get("format", {}).get("duration")
        return int(round(float(dur) * 1000)) if dur is not None else None
    except Exception:
        return None
