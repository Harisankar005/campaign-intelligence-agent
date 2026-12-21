"""Independent raw-question constraint auditor, optimality verifier, and test feasibility checker."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .raw_source import RawCaseData, RawDelivery, eval_secondary_limit, to_cents


@dataclass
class AuditSharedCap:
    cap_cents: int
    ad_ids: list[str]
    scope_ids: list[str]
    effective_on: str | None = None
    source_text: str = ""


@dataclass
class AuditBundleLeg:
    ad_id: str
    scope_id: str
    spend_cents: int
    projected_outcomes: Decimal
    proj_num: int | None = None
    proj_den: int | None = None


@dataclass
class AuditBundleOption:
    bundle_id: str
    legs: list[AuditBundleLeg]
    overlaps_with: list[str] = field(default_factory=list)


@dataclass
class AuditTestQuote:
    source_id: str
    label: str
    estimated_cost_cents: int
    media_per_arm_cents: int | None = None
    setup_fee_cents: int = 0
    num_arms: int = 2
    slot_date: str | None = None
    min_recipients_per_arm: int | None = None
    total_available_per_arm: int | None = None
    daily_capacity_per_arm: int | None = None
    review_lag_days: int = 0
    result_deadline: str | None = None
    fits_deadline: bool | None = None
    is_provisional_rejected: bool = False


@dataclass
class QuestionAuditSpec:
    shared_caps: list[AuditSharedCap] = field(default_factory=list)
    block_spend_cents: int | None = None
    block_spend_by_pair: dict[tuple[str, str], int] = field(default_factory=dict)
    mutually_exclusive_all: bool = False
    bundle_options: list[AuditBundleOption] = field(default_factory=list)
    agg_sec_operator: str | None = None
    agg_sec_limit_pct: Decimal | None = None
    require_per_market_sec: bool = True
    whole_outcome_floor: bool = False
    min_confirmed_outcomes: int | None = None
    min_allocation_cents: int | None = None
    signed_net_by_ad_cents: dict[str, int] = field(default_factory=dict)
    signed_already_includes_incentives: bool = False
    visual_prereq_ads: list[str] = field(default_factory=list)
    requires_visual_check: bool = False
    expects_proposed_test: bool = False
    test_quotes: list[AuditTestQuote] = field(default_factory=list)
    unparsed_signals: list[str] = field(default_factory=list)


_MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _parse_date_token(raw: str, default_year: int) -> str | None:
    s = raw.strip().rstrip(".,;")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{1,2})(?:,?\s*(\d{4}))?", s)
    if m:
        mon = _MONTH_MAP.get(m.group(1).lower())
        if mon:
            yr = int(m.group(3)) if m.group(3) else default_year
            return f"{yr:04d}-{mon:02d}-{int(m.group(2)):02d}"
    return None


def _parse_word_num(tok: str) -> int | None:
    words = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return words.get(t)


def audit_question_constraints(case_data: RawCaseData) -> QuestionAuditSpec:
    """Independently extract constraints & test requirements from raw question + active ad_limits."""
    req = case_data.request
    q = req.question
    q_low = q.lower()
    as_of_yr = int(req.as_of[:4])
    spec = QuestionAuditSpec()

    # 1. Shared caps (supporting dated shared caps where latest effective_on <= as_of wins)
    if re.search(r"shared\s+(?:cap|limit|budget)|covers\s+[^.]{0,80}\btogether\b", q_low):
        target_ads = sorted(set(re.findall(r"\b(ad_\d+)\b", q)))
        # Also match region names if ads not explicitly listed
        target_scopes: list[str] = []
        for sid, sr in case_data.scopes.items():
            reg = str(sr.get("region") or "").lower()
            if reg and reg in q_low:
                target_scopes.append(sid)

        dated_caps = re.findall(
            r"shared\s+(?:cap|limit|budget)[^.]*?(?:effective\s+on\s+(\d{4}-\d{2}-\d{2}))[^.]*?\$(\d+(?:\.\d+)?)",
            q,
            re.I,
        )
        if dated_caps:
            valid = [(dt, to_cents(amt)) for dt, amt in dated_caps if dt <= req.as_of and to_cents(amt) is not None]
            if valid:
                best_dt, best_c = max(valid, key=lambda x: x[0])
                spec.shared_caps.append(
                    AuditSharedCap(
                        cap_cents=best_c or 0,
                        ad_ids=target_ads,
                        scope_ids=[] if target_ads else sorted(target_scopes),
                        effective_on=best_dt,
                        source_text=q,
                    )
                )
        else:
            m_cap = re.search(r"shared\s+(?:cap|limit|budget)[^.$]{0,60}\$(\d+(?:\.\d+)?)", q, re.I)
            if m_cap:
                c = to_cents(m_cap.group(1))
                if c is not None:
                    spec.shared_caps.append(
                        AuditSharedCap(
                            cap_cents=c,
                            ad_ids=target_ads,
                            scope_ids=[] if target_ads else sorted(target_scopes),
                            source_text=m_cap.group(0),
                        )
                    )
            else:
                spec.unparsed_signals.append("shared_cap_unparsed")

    # 2. Indivisible blocks & mutual exclusions
    m_blk = re.search(r"\$(\d+(?:\.\d+)?)\s+block\b", q, re.I)
    if m_blk:
        spec.block_spend_cents = to_cents(m_blk.group(1))
    if any(k in q_low for k in ("at most one", "mutually exclusive", "cannot run both", "full-budget alternatives")):
        spec.mutually_exclusive_all = True
    if "no partial blocks" in q_low or "complete block" in q_low or "full-budget alternatives" in q_low:
        if spec.block_spend_cents is None and not spec.mutually_exclusive_all:
            spec.unparsed_signals.append("block_reservation_unparsed")

    # Also extract per-ad indivisible blocks and contribution terms from active ad_limits
    for d in case_data.deliveries:
        lim = d.active_limit
        if not lim:
            continue
        ltxt = str(lim.get("reason") or "")
        llow = ltxt.lower()
        if any(k in llow for k in ("indivisible booking", "full block price", "no partial placement", "full $")):
            m_b = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:total|booking)", ltxt, re.I)
            bc = to_cents(m_b.group(1)) if m_b else to_cents(lim.get("max_spend_usd"))
            if bc is not None and bc > 0:
                spec.block_spend_by_pair[(d.ad_id, d.scope_id)] = bc
        m_contrib = re.search(r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying", ltxt, re.I)
        if m_contrib:
            cc = to_cents(m_contrib.group(1))
            if cc is not None:
                spec.signed_net_by_ad_cents[d.ad_id] = cc
                if "before the per-order incentive" in llow or "before incentives" in llow:
                    spec.signed_already_includes_incentives = False

    # 3. Whole outcome flooring
    if "whole outcome" in q_low or "round the projected count down" in q_low or "rounding down" in q_low:
        spec.whole_outcome_floor = True

    # 4. Minimum confirmed outcomes
    m_mc = re.search(r"at least\s+(\d+)\s+confirmed\s+outcomes?", q, re.I)
    if m_mc:
        spec.min_confirmed_outcomes = int(m_mc.group(1))

    # 5. Signed net contribution terms in question
    if "signed contribution" in q_low or re.search(r"effective\s+on\s+\d{4}-\d{2}-\d{2}", q_low):
        # Match per-ad clauses like "$22 per qualifying unit for ad_09 and $25 for ad_11"
        ad_terms = re.findall(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+[^.;]+?)?\bfor\s+(ad_\d+)\b", q, re.I)
        eff_dates = re.findall(r"effective\s+on\s+(\d{4}-\d{2}-\d{2})", q, re.I)
        active_date_ok = all(d <= req.as_of for d in eff_dates) if eff_dates else True
        if ad_terms and active_date_ok:
            for amt_s, aid in ad_terms:
                c = to_cents(amt_s)
                if c is not None:
                    spec.signed_net_by_ad_cents[aid] = c
            if "already reflect" in q_low or "already includes" in q_low or "before incentives" not in q_low:
                if "before incentives" in q_low:
                    spec.signed_already_includes_incentives = False
                elif "already reflect" in q_low:
                    spec.signed_already_includes_incentives = True
        elif not ad_terms and req.objective == "net_value" and req.outcome_value_cents is None:
            # Try active ad_limits or single-ad signed contribution
            m_single = re.search(r"signed\s+contribution[^.$]{0,50}\$(\d+(?:\.\d+)?)", q, re.I)
            if m_single:
                c = to_cents(m_single.group(1))
                if c is not None:
                    for d in case_data.deliveries:
                        spec.signed_net_by_ad_cents[d.ad_id] = c
            else:
                spec.unparsed_signals.append("signed_contribution_unparsed")

    # 6. Fixed multi-market bundles & aggregate secondary limit
    if re.search(r"\bbundle\b|fixed\s+booking\s+options|cannot\s+be\s+prorated", q_low):
        # Parse standalone and multi-leg bundle patterns directly from question text
        # Example: "Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3 expected uninstalls."
        standalones = re.findall(
            r"([A-Za-z][A-Za-z\s]+?):\s*spend\s+\$(\d+(?:\.\d+)?)\s+on\s+(ad_\d+)\s+in\s+([A-Za-z]+)\s+for\s+(\d+)\s+qualifying\s+orders\s+from\s+(\d+)\s+\w+\s+with\s+(\d+)\s+expected",
            q,
            re.I,
        )
        region_to_scope = {
            str(sr.get("region") or "").lower(): sid
            for sid, sr in case_data.scopes.items()
            if sr.get("eligible") == 1
        }
        for label, sp_s, aid, reg, qord, inst, uninst in standalones:
            sid = region_to_scope.get(reg.lower())
            if sid:
                spec.bundle_options.append(
                    AuditBundleOption(
                        bundle_id=label.strip().lower().replace(" ", "_"),
                        legs=[
                            AuditBundleLeg(
                                ad_id=aid,
                                scope_id=sid,
                                spend_cents=to_cents(sp_s) or 0,
                                projected_outcomes=Decimal(qord),
                                proj_num=int(uninst),
                                proj_den=int(inst),
                            )
                        ],
                    )
                )
        # Multi-market bundle clause
        m_bnd = re.search(
            r"([A-Za-z-]+(?:\s+[A-Za-z-]+)*\s+bundle):\s*spend\s+\$(\d+(?:\.\d+)?)\s+on\s+([A-Za-z]+)\s+(ad_\d+)\s+for\s+(\d+)\s+qualifying\s+orders\s+and\s+\$(\d+(?:\.\d+)?)\s+on\s+([A-Za-z]+)\s+(ad_\d+)\s+for\s+(\d+)",
            q,
            re.I,
        )
        if m_bnd:
            s1 = region_to_scope.get(m_bnd.group(3).lower())
            s2 = region_to_scope.get(m_bnd.group(7).lower())
            m_proj = re.search(
                r"bundle\s+projects\s+(\d+)\s+\w+\s+from\s+(\d+)\s+([A-Za-z]+)\s+\w+\s+and\s+(\d+)\s+from\s+(\d+)\s+([A-Za-z]+)",
                q,
                re.I,
            )
            p1_n, p1_d, p2_n, p2_d = None, None, None, None
            if m_proj:
                p1_n, p1_d = int(m_proj.group(1)), int(m_proj.group(2))
                p2_n, p2_d = int(m_proj.group(4)), int(m_proj.group(5))
            if s1 and s2:
                standalone_ids = [b.bundle_id for b in spec.bundle_options]
                spec.bundle_options.append(
                    AuditBundleOption(
                        bundle_id="two_market_bundle",
                        legs=[
                            AuditBundleLeg(
                                ad_id=m_bnd.group(4),
                                scope_id=s1,
                                spend_cents=to_cents(m_bnd.group(2)) or 0,
                                projected_outcomes=Decimal(m_bnd.group(5)),
                                proj_num=p1_n,
                                proj_den=p1_d,
                            ),
                            AuditBundleLeg(
                                ad_id=m_bnd.group(8),
                                scope_id=s2,
                                spend_cents=to_cents(m_bnd.group(6)) or 0,
                                projected_outcomes=Decimal(m_bnd.group(9)),
                                proj_num=p2_n,
                                proj_den=p2_d,
                            ),
                        ],
                        overlaps_with=standalone_ids,
                    )
                )
        m_agg = re.search(r"account-wide\s+(\d+(?:\.\d+)?)%|combined\s+projected[^.]{0,60}(\d+(?:\.\d+)?)%", q, re.I)
        if m_agg or "combined projected" in q_low:
            spec.agg_sec_operator = req.secondary_operator
            pct_str = next((g for g in m_agg.groups() if g), None) if m_agg else None
            spec.agg_sec_limit_pct = Decimal(pct_str) if pct_str else req.secondary_limit_pct
            # Check if a separate per-market cap also exists (e.g. "There is also a 12% uninstall cap in every funded market")
            if "account-wide" in q_low and "every funded market" not in q_low:
                spec.require_per_market_sec = False
        if not spec.bundle_options:
            spec.unparsed_signals.append("bundle_options_unparsed")

    # 7. Visual approval prerequisites (from active ad_limits or question)
    for d in case_data.deliveries:
        lim = d.active_limit
        if lim:
            rlow = str(lim.get("reason") or "").lower()
            if "only if viewers can see" in rlow or "explicitly labeled" in rlow or "must be visible in the served window" in rlow:
                if d.ad_id not in spec.visual_prereq_ads:
                    spec.visual_prereq_ads.append(d.ad_id)
                spec.requires_visual_check = True
    if any(k in q_low for k in ("only if viewers", "explicitly labeled", "opening scene", "carousel", "cropped", "video opening", "show a ")):
        spec.requires_visual_check = True

    # 8. Test quote & timing extraction (from question + active ad_limits)
    if re.search(r"a/b\s+test|recommend\s+a\s+(?:comparison|follow-up\s+test)|test\s+the\s+second\s+variant|test\s+slot|next\s+test", q_low):
        spec.expects_proposed_test = True

    # Check active ad_limits for test quotes
    seen_lims: set[str] = set()
    for d in case_data.deliveries:
        lim = d.active_limit
        if not lim or lim["limit_id"] in seen_lims:
            continue
        seen_lims.add(lim["limit_id"])
        txt = str(lim.get("reason") or "")
        tlow = txt.lower()
        if any(k in tlow for k in ("provisional", "had not been deduplicated")) and "too late" not in tlow:
            # Skip un-deduplicated provisional quotes if another active quote exists
            continue
        if any(k in tlow for k in ("media floor", "setup", "per arm", "test slot", "costs $")):
            spec.expects_proposed_test = True
            # Multi-slot quote (e.g. Standard vs Accelerated in ad-limit_698)
            slot_matches = re.findall(
                r"(Standard|Accelerated)\s+costs\s+\$(\d+(?:\.\d+)?)\s+total,\s+needs\s+(\d+)[^.]*?per\s+arm,\s+(?:has|can\s+deliver)[^.]*?(\d+)\s+[^.]*?per\s+arm[^.]*?,\s+and\s+(?:delivers|has)\s+(\d+)",
                txt,
                re.I,
            )
            m_start = re.search(r"(?:test\s+slot\s+is|Start)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", txt, re.I)
            slot_dt = _parse_date_token(m_start.group(1), as_of_yr) if m_start else None
            m_lag = re.search(r"Allow\s+(\w+)\s+(?:more\s+)?days?\s+after\s+delivery", txt, re.I)
            lag_days = _parse_word_num(m_lag.group(1)) if m_lag else 0
            if slot_matches:
                # Extract each named slot accurately
                for slot_seg in re.split(r"(?=\b(?:Standard|Accelerated)\s+costs\b)", txt):
                    ms = re.search(
                        r"(Standard|Accelerated)\s+costs\s+\$(\d+(?:\.\d+)?)\s+total.*?needs\s+(\d+)",
                        slot_seg,
                        re.I,
                    )
                    if not ms:
                        continue
                    cost_c = to_cents(ms.group(2)) or 0
                    min_rec = int(ms.group(3))
                    m_tot = re.search(r"(\d+)\s+(?:approved\s+unique\s+\w+\s+)?(?:available|per\s+arm\s+in\s+total)", slot_seg, re.I)
                    m_daily = re.search(r"(?:delivers|can\s+deliver)\s+(\d+)\s+per\s+arm\s+per\s+day", slot_seg, re.I)
                    tot_avail = int(m_tot.group(1)) if m_tot else None
                    daily_cap = int(m_daily.group(1)) if m_daily else None
                    fits_dl = _compute_fits_deadline(
                        slot_dt, min_rec, tot_avail, daily_cap, lag_days or 0, req.decision_deadline
                    )
                    spec.test_quotes.append(
                        AuditTestQuote(
                            source_id=lim["limit_id"],
                            label=ms.group(1),
                            estimated_cost_cents=cost_c,
                            slot_date=slot_dt,
                            min_recipients_per_arm=min_rec,
                            total_available_per_arm=tot_avail,
                            daily_capacity_per_arm=daily_cap,
                            review_lag_days=lag_days or 0,
                            result_deadline=req.decision_deadline,
                            fits_deadline=fits_dl,
                        )
                    )
            else:
                m_media = re.search(r"(?:media\s+floor\s+is|Media\s+is)\s+\$(\d+(?:\.\d+)?)\s+(?:for\s+each|per)\s+arm", txt, re.I)
                m_setup = re.search(r"setup\s+is\s+\$(\d+(?:\.\d+)?)", txt, re.I)
                if m_media:
                    m_c = to_cents(m_media.group(1)) or 0
                    s_c = to_cents(m_setup.group(1)) if m_setup else 0
                    s_c = s_c or 0
                    m_min_r = re.search(r"(?:book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible\s+\w+\s+per\s+arm", txt, re.I)
                    m_tot_r = re.search(r"with\s+(\d+)\s+available\s+per\s+arm", txt, re.I)
                    m_day_r = re.search(r"(?:and|assign)\s+(\d+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day", txt, re.I)
                    min_r = int(m_min_r.group(1)) if m_min_r else None
                    tot_r = int(m_tot_r.group(1)) if m_tot_r else None
                    day_r = int(m_day_r.group(1)) if m_day_r else None
                    fits_dl = _compute_fits_deadline(
                        slot_dt, min_r, tot_r, day_r, lag_days or 0, req.decision_deadline
                    )
                    spec.test_quotes.append(
                        AuditTestQuote(
                            source_id=lim["limit_id"],
                            label="quoted_test",
                            estimated_cost_cents=2 * m_c + s_c,
                            media_per_arm_cents=m_c,
                            setup_fee_cents=s_c,
                            slot_date=slot_dt,
                            min_recipients_per_arm=min_r,
                            total_available_per_arm=tot_r,
                            daily_capacity_per_arm=day_r,
                            review_lag_days=lag_days or 0,
                            result_deadline=req.decision_deadline,
                            fits_deadline=fits_dl,
                        )
                    )

    # Also check question text for test media floor (e.g. "requires at least $24 of media per arm")
    if not spec.test_quotes:
        m_qm = re.search(r"at\s+least\s+\$(\d+(?:\.\d+)?)\s+of\s+media\s+per\s+arm", q, re.I)
        if m_qm:
            m_c = to_cents(m_qm.group(1)) or 0
            m_qs = re.search(
                r"(?:setup\s+fee\s+of\s+\$(\d+(?:\.\d+)?)|\$(\d+(?:\.\d+)?)\s+setup\s+fee)",
                q,
                re.I,
            )
            s_amt = (m_qs.group(1) or m_qs.group(2)) if m_qs else None
            s_c = (to_cents(s_amt) or 0) if s_amt else 0
            spec.test_quotes.append(
                AuditTestQuote(
                    source_id=req.case_id,
                    label="question_test",
                    estimated_cost_cents=2 * m_c + s_c,
                    media_per_arm_cents=m_c,
                    setup_fee_cents=s_c,
                    result_deadline=req.decision_deadline,
                )
            )

    return spec


def _compute_fits_deadline(
    slot_date: str | None,
    min_rec: int | None,
    tot_avail: int | None,
    daily_cap: int | None,
    lag_days: int,
    deadline: str | None,
) -> bool | None:
    if tot_avail is not None and min_rec is not None and min_rec > tot_avail:
        return False
    if not slot_date or not deadline:
        return None
    if min_rec is not None and daily_cap is not None and daily_cap > 0:
        delivery_days = math.ceil(min_rec / daily_cap)
    else:
        delivery_days = 0
    start_d = date.fromisoformat(slot_date)
    result_d = start_d + timedelta(days=delivery_days + lag_days)
    dl_d = date.fromisoformat(deadline)
    return result_d <= dl_d


def verify_optimality_and_constraints(
    case_data: RawCaseData,
    spec: QuestionAuditSpec,
    alloc_pair_cents: dict[tuple[str, str], int],
    unalloc_cents: int,
    visual_approved_ads: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Independently check feasibility and exact optimality vs raw SQLite/question reconstruction.

    Returns (hard_failures, review_flags).
    """
    failures: list[str] = []
    reviews: list[str] = []
    req = case_data.request

    # Budget check
    total_alloc = sum(alloc_pair_cents.values())
    if unalloc_cents < 0 or total_alloc + unalloc_cents != req.budget_cents:
        failures.append(f"budget_mismatch ({total_alloc} + {unalloc_cents} != {req.budget_cents})")

    # Visual prerequisites check
    if spec.visual_prereq_ads and visual_approved_ads is None:
        reviews.append(f"missing_visual_approval_trace_for:{spec.visual_prereq_ads}")

    # Bundle mode optimality check (discrete fixed bundles)
    if spec.bundle_options:
        return _verify_bundle_optimality(case_data, spec, alloc_pair_cents, failures, reviews)

    # Group raw deliveries by (ad_id, scope_id)
    by_pair: dict[tuple[str, str], list[RawDelivery]] = {}
    for d in case_data.deliveries:
        by_pair.setdefault((d.ad_id, d.scope_id), []).append(d)

    # Build independent eligible candidate list
    candidates: list[dict[str, Any]] = []
    for (aid, sid), ds in sorted(by_pair.items()):
        # All deliveries in group must be rollout eligible unless multi-delivery arm pooling applies
        if not all(d.is_rollout_eligible for d in ds):
            continue
        if aid in spec.visual_prereq_ads and (visual_approved_ads is None or aid not in visual_approved_ads):
            continue
        tot_spend = sum(d.spend_cents for d in ds)
        tot_out = sum(d.primary.qualifying_outcomes or 0 for d in ds)
        if tot_spend <= 0:
            continue
        if spec.min_confirmed_outcomes is not None and tot_out < spec.min_confirmed_outcomes:
            continue

        # Effective max spend cap from scope and active ad_limit
        sc = ds[0].scope
        lim = ds[0].active_limit
        caps = [req.budget_cents]
        sc_max = to_cents(sc.get("max_spend_usd"))
        if sc_max is not None:
            caps.append(sc_max)
        lim_max = to_cents(lim.get("max_spend_usd")) if lim else None
        if lim_max is not None:
            caps.append(lim_max)
        if lim and lim.get("remaining_capacity") is not None:
            # Remaining capacity cap if unit cost known or zero capacity
            rem_cap = int(lim["remaining_capacity"])
            if rem_cap <= 0:
                continue
        max_cap = min(caps)
        if max_cap <= 0:
            continue

        # Objective yield per cent allocated
        net_per_out: int | None = None
        if req.objective == "net_value":
            ov = spec.signed_net_by_ad_cents.get(aid, req.outcome_value_cents)
            if ov is None:
                continue
            inc = 0 if (aid in spec.signed_net_by_ad_cents and spec.signed_already_includes_incentives) else req.incentive_cost_cents
            net_per_out = ov - inc
            # Net value per cent spent = ((ov - inc) * tot_out / tot_spend) - 1
            yield_per_cent = Fraction((ov - inc) * tot_out - tot_spend, tot_spend)
        elif req.objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            # Minimizing CPA for total outcomes under budget / maximizing outcomes == max outcomes/dollar
            yield_per_cent = Fraction(tot_out, tot_spend)
        else:
            yield_per_cent = Fraction(0, 1)

        candidates.append(
            {
                "ad_id": aid,
                "scope_id": sid,
                "max_cap": max_cap,
                "yield_per_cent": yield_per_cent,
                "net_per_out": net_per_out,
                "hist_spend": tot_spend,
                "hist_out": tot_out,
                "block_cents": spec.block_spend_by_pair.get((aid, sid), spec.block_spend_cents),
            }
        )

    cand_map = {(c["ad_id"], c["scope_id"]): c for c in candidates}

    # Verify every funded allocation is an eligible candidate and within individual caps
    for pair, cents in alloc_pair_cents.items():
        if cents <= 0:
            continue
        c = cand_map.get(pair)
        if c is None:
            failures.append(f"funded_ineligible_or_blocked_placement:{pair[0]}@{pair[1]}")
            continue
        if cents > c["max_cap"]:
            failures.append(f"exceeds_individual_cap:{pair[0]}@{pair[1]} ({cents} > {c['max_cap']})")
        req_blk = c["block_cents"]
        if req_blk is not None and cents != req_blk:
            failures.append(f"violates_indivisible_block:{pair[0]}@{pair[1]} ({cents} != {req_blk})")
        if spec.min_allocation_cents is not None and cents < spec.min_allocation_cents:
            failures.append(f"below_min_allocation:{pair[0]}@{pair[1]} ({cents} < {spec.min_allocation_cents})")

    # Check scope-level max_spend_usd caps (sum across all ads in the same scope_id)
    spend_by_scope: dict[str, int] = {}
    for (aid, sid), cents in alloc_pair_cents.items():
        if cents > 0:
            spend_by_scope[sid] = spend_by_scope.get(sid, 0) + cents
    for sid, sc_spend in spend_by_scope.items():
        sc_row = case_data.scopes.get(sid, {})
        sc_max = to_cents(sc_row.get("max_spend_usd"))
        if sc_max is not None and sc_spend > sc_max:
            failures.append(f"exceeds_scope_cap:{sid} ({sc_spend} > {sc_max})")

    # Shared caps
    for scap in spec.shared_caps:
        used = 0
        for (aid, sid), cents in alloc_pair_cents.items():
            ad_match = (not scap.ad_ids) or (aid in scap.ad_ids)
            sc_match = (not scap.scope_ids) or (sid in scap.scope_ids)
            if ad_match and sc_match:
                used += cents
        if used > scap.cap_cents:
            failures.append(f"violates_shared_cap ({used} > {scap.cap_cents})")

    # Mutual exclusions
    funded_count = sum(1 for v in alloc_pair_cents.values() if v > 0)
    if spec.mutually_exclusive_all and funded_count > 1:
        failures.append(f"violates_mutual_exclusion (funded={funded_count} > 1)")

    if spec.unparsed_signals:
        reviews.extend(f"unparsed_question_signal:{s}" for s in spec.unparsed_signals)
        return failures, reviews

    if failures:
        return failures, reviews

    # Solve independent optimal plan via exact MILP (integer cents / discrete blocks)
    opt_score = _solve_independent_optimum(candidates, req.budget_cents, spec, req.objective, case_data)
    if opt_score is None:
        reviews.append("independent_solver_failed")
        return failures, reviews

    actual_score = Fraction(0, 1)
    for pair, cents in alloc_pair_cents.items():
        if cents > 0 and pair in cand_map:
            c = cand_map[pair]
            if spec.whole_outcome_floor and req.objective == "net_value":
                proj_out = math.floor(Fraction(c["hist_out"] * cents, c["hist_spend"]))
                actual_score += Fraction((c["net_per_out"] or 0) * proj_out - cents, 1)
            elif spec.whole_outcome_floor:
                actual_score += Fraction(math.floor(Fraction(c["hist_out"] * cents, c["hist_spend"])), 1)
            else:
                actual_score += c["yield_per_cent"] * cents

    if actual_score < opt_score:
        failures.append(f"suboptimal_allocation (actual_score={float(actual_score):.6f} < opt_score={float(opt_score):.6f})")

    return failures, reviews


def _solve_independent_optimum(
    candidates: list[dict[str, Any]],
    budget_cents: int,
    spec: QuestionAuditSpec,
    objective: str,
    case_data: RawCaseData,
) -> Fraction | None:
    if not candidates:
        return Fraction(0, 1)

    # Discrete enumeration when mutually_exclusive_all applies
    if spec.mutually_exclusive_all:
        best = Fraction(0, 1)
        for c in candidates:
            sp = c["block_cents"] if c["block_cents"] is not None else min(c["max_cap"], budget_cents)
            if sp > c["max_cap"] or sp > budget_cents:
                continue
            if spec.whole_outcome_floor:
                proj_out = math.floor(Fraction(c["hist_out"] * sp, c["hist_spend"]))
                if objective == "net_value":
                    sc = Fraction((c["net_per_out"] or 0) * proj_out - sp, 1)
                else:
                    sc = Fraction(proj_out, 1)
            else:
                sc = c["yield_per_cent"] * sp
            if sc > best:
                best = sc
        return best

    n = len(candidates)
    # Continuous/integer-cent MILP: variables x_i in [0, max_cap] (integer cents) or block binary y_i
    has_blocks = any(c["block_cents"] is not None for c in candidates)
    if has_blocks:
        eligible_idx = [
            i for i, c in enumerate(candidates)
            if c["block_cents"] is not None and c["max_cap"] >= c["block_cents"] and c["block_cents"] <= budget_cents
        ]
        if not eligible_idx:
            return Fraction(0, 1)
        c_vec = np.array(
            [-float(candidates[i]["yield_per_cent"] * candidates[i]["block_cents"]) for i in eligible_idx],
            dtype=float,
        )
        rows = [np.array([float(candidates[i]["block_cents"]) for i in eligible_idx], dtype=float)]
        ubs = [float(budget_cents)]
        for scap in spec.shared_caps:
            row = []
            for i in eligible_idx:
                cand = candidates[i]
                am = (not scap.ad_ids) or (cand["ad_id"] in scap.ad_ids)
                sm = (not scap.scope_ids) or (cand["scope_id"] in scap.scope_ids)
                row.append(float(cand["block_cents"]) if (am and sm) else 0.0)
            rows.append(np.array(row, dtype=float))
            ubs.append(float(scap.cap_cents))
        res = milp(
            c=c_vec,
            integrality=np.ones(len(eligible_idx)),
            bounds=Bounds(np.zeros(len(eligible_idx)), np.ones(len(eligible_idx))),
            constraints=LinearConstraint(np.vstack(rows), -np.inf, np.array(ubs)),
        )
        if not res.success:
            return None
        chosen = [eligible_idx[k] for k, v in enumerate(res.x) if round(v) == 1]
        return sum((candidates[i]["yield_per_cent"] * candidates[i]["block_cents"] for i in chosen), Fraction(0, 1))

    # Standard continuous/integer-cent spend allocation
    c_vec = np.array([-float(c["yield_per_cent"]) for c in candidates], dtype=float)
    rows = [np.ones(n, dtype=float)]
    ubs = [float(budget_cents)]
    # Scope-level max_spend_usd across all ads in the same scope_id
    by_scope_idx: dict[str, list[int]] = {}
    for i, cand in enumerate(candidates):
        by_scope_idx.setdefault(cand["scope_id"], []).append(i)
    for sid, idxs in by_scope_idx.items():
        sc_max = to_cents(case_data.scopes.get(sid, {}).get("max_spend_usd"))
        if sc_max is not None and len(idxs) > 1:
            srow = np.zeros(n, dtype=float)
            for idx in idxs:
                srow[idx] = 1.0
            rows.append(srow)
            ubs.append(float(sc_max))
    for scap in spec.shared_caps:
        row = []
        for cand in candidates:
            am = (not scap.ad_ids) or (cand["ad_id"] in scap.ad_ids)
            sm = (not scap.scope_ids) or (cand["scope_id"] in scap.scope_ids)
            row.append(1.0 if (am and sm) else 0.0)
        rows.append(np.array(row, dtype=float))
        ubs.append(float(scap.cap_cents))
    res = milp(
        c=c_vec,
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.array([float(c["max_cap"]) for c in candidates], dtype=float)),
        constraints=LinearConstraint(np.vstack(rows), -np.inf, np.array(ubs)),
    )
    if not res.success:
        return None
    return sum((candidates[i]["yield_per_cent"] * int(round(res.x[i])) for i in range(n)), Fraction(0, 1))


def _verify_bundle_optimality(
    case_data: RawCaseData,
    spec: QuestionAuditSpec,
    alloc_pair_cents: dict[tuple[str, str], int],
    failures: list[str],
    reviews: list[str],
) -> tuple[list[str], list[str]]:
    opts = spec.bundle_options
    m = len(opts)
    # Enumerate all 2^m subsets independently
    feasible_subsets: list[tuple[list[AuditBundleOption], Fraction]] = []
    for mask in range(1 << m):
        chosen = [opts[i] for i in range(m) if (mask >> i) & 1]
        # Mutual exclusion / overlap check
        chosen_ids = {b.bundle_id for b in chosen}
        if any(ov in chosen_ids for b in chosen for ov in b.overlaps_with):
            continue
        # Total budget and per-(ad, scope) cap checks
        pair_spend: dict[tuple[str, str], int] = {}
        tot_spend = 0
        tot_out = Fraction(0, 1)
        agg_num, agg_den = 0, 0
        cap_ok = True
        per_mkt_ok = True
        for b in chosen:
            for lg in b.legs:
                pair = (lg.ad_id, lg.scope_id)
                pair_spend[pair] = pair_spend.get(pair, 0) + lg.spend_cents
                tot_spend += lg.spend_cents
                tot_out += Fraction(lg.projected_outcomes)
                if lg.proj_num is not None and lg.proj_den is not None:
                    agg_num += lg.proj_num
                    agg_den += lg.proj_den
                    if spec.require_per_market_sec:
                        _, mk_ok = eval_secondary_limit(
                            lg.proj_num, lg.proj_den, case_data.request.secondary_operator, case_data.request.secondary_limit_pct
                        )
                        if mk_ok is False:
                            per_mkt_ok = False
        if tot_spend > case_data.request.budget_cents or not per_mkt_ok:
            continue
        for (aid, sid), sp in pair_spend.items():
            sc = case_data.scopes.get(sid, {})
            sc_max = to_cents(sc.get("max_spend_usd"))
            if sc.get("eligible") != 1 or (sc_max is not None and sp > sc_max):
                cap_ok = False
        if not cap_ok:
            continue
        if spec.agg_sec_operator and spec.agg_sec_limit_pct is not None and agg_den > 0:
            _, agg_ok = eval_secondary_limit(agg_num, agg_den, spec.agg_sec_operator, spec.agg_sec_limit_pct)
            if agg_ok is False:
                continue
        feasible_subsets.append((chosen, tot_out))

    # Find matching feasible subset for actual allocation
    actual_match = None
    for chosen, score in feasible_subsets:
        pmap: dict[tuple[str, str], int] = {}
        for b in chosen:
            for lg in b.legs:
                k = (lg.ad_id, lg.scope_id)
                pmap[k] = pmap.get(k, 0) + lg.spend_cents
        if pmap == {k: v for k, v in alloc_pair_cents.items() if v > 0}:
            actual_match = score
            break

    if actual_match is None:
        failures.append("bundle_allocation_infeasible_or_violates_constraints")
        return failures, reviews

    opt_score = max(sc for _, sc in feasible_subsets)
    if actual_match < opt_score:
        failures.append(f"bundle_suboptimal ({float(actual_match)} < {float(opt_score)})")
    return failures, reviews
