"""Case-scoped evidence bundle builder combining repository, metrics, and comparisons."""

from __future__ import annotations

from collections import defaultdict

from .comparisons import audit_comparisons
from .metrics import evaluate_delivery
from .repository import DatasetRepository
from .schemas import (
    AdLimitRow,
    CaseEvidenceBundle,
    DeliveryEvaluation,
    RequestRecord,
    ScopeRecord,
)


def build_case_evidence(
    repo: DatasetRepository,
    request: RequestRecord,
    include_campaign_peers: bool = False,
) -> CaseEvidenceBundle:
    """Retrieve and evaluate all case-scoped and explicitly referenced evidence as of request.as_of."""
    brief = repo.load_campaign_brief(request.campaign_id)
    scopes = repo.get_case_scopes(request.case_id)
    scope_map: dict[str, ScopeRecord] = {s.scope_id: s for s in scopes}

    case_deliveries = repo.get_deliveries_for_scopes([s.scope_id for s in scopes])

    # Retrieve any explicit delivery_N references (including peer deliveries on case_id IS NULL scopes)
    explicit_dids = repo.extract_explicit_delivery_ids(request.question)
    case_did_set = {d.delivery_id for d in case_deliveries}
    missing_explicit_dids = [did for did in explicit_dids if did not in case_did_set]
    explicit_deliveries = repo.get_deliveries_by_ids(missing_explicit_dids)

    peer_deliveries_raw = (
        repo.get_peer_deliveries_for_campaign(request.campaign_id)
        if include_campaign_peers or "peer" in request.question.lower() or "competitor" in request.question.lower()
        else []
    )

    all_extra_deliveries = {d.delivery_id: d for d in explicit_deliveries}
    for d in peer_deliveries_raw:
        if d.delivery_id not in case_did_set:
            all_extra_deliveries[d.delivery_id] = d

    extra_scope_ids = [d.scope_id for d in all_extra_deliveries.values() if d.scope_id not in scope_map]
    scope_map.update(repo.get_scopes_by_ids(extra_scope_ids))

    all_deliveries = case_deliveries + list(all_extra_deliveries.values())
    all_delivery_ids = [d.delivery_id for d in all_deliveries]
    all_scope_ids = list(scope_map.keys())
    all_ad_ids = [d.ad_id for d in all_deliveries]

    ad_map = repo.get_ads_by_ids(all_ad_ids)
    campaign_ads = repo.get_campaign_ads(request.campaign_id)

    outcomes_by_del = defaultdict(list)
    for r in repo.get_outcome_reports(all_delivery_ids):
        outcomes_by_del[r.delivery_id].append(r)

    sec_by_del = defaultdict(list)
    for r in repo.get_secondary_reports(all_delivery_ids):
        sec_by_del[r.delivery_id].append(r)

    limits_by_scope = defaultdict(list)
    for r in repo.get_ad_limits(all_scope_ids):
        limits_by_scope[r.scope_id].append(r)

    vsegs_by_del = defaultdict(list)
    for r in repo.get_video_segments(all_delivery_ids):
        vsegs_by_del[r.delivery_id].append(r)

    eval_map: dict[str, DeliveryEvaluation] = {}
    future_limits_all: list[AdLimitRow] = []

    for d in all_deliveries:
        sc = scope_map[d.scope_id]
        ad = ad_map[d.ad_id]
        ev = evaluate_delivery(
            delivery=d,
            scope=sc,
            ad=ad,
            outcome_rows=outcomes_by_del[d.delivery_id],
            secondary_rows=sec_by_del[d.delivery_id],
            limit_rows=limits_by_scope[d.scope_id],
            video_segments=vsegs_by_del[d.delivery_id],
            request=request,
        )
        eval_map[d.delivery_id] = ev
        if d.delivery_id in case_did_set:
            future_limits_all.extend(ev.future_limits)

    case_evals = [eval_map[d.delivery_id] for d in case_deliveries]
    explicit_evals = [eval_map[did] for did in explicit_dids if did in eval_map and did not in case_did_set]
    peer_evals = [
        eval_map[d.delivery_id]
        for d in all_extra_deliveries.values()
        if eval_map[d.delivery_id].ad.ad_source == "peer" or eval_map[d.delivery_id].scope.is_peer_scope
    ]

    ab_rows = repo.get_ab_tests_for_deliveries(case_did_set and [d.delivery_id for d in case_deliveries] or [])
    comparisons, rejected_comparisons = audit_comparisons(ab_rows, eval_map, request)

    # Deduplicate future_limits by limit_id
    dedup_future = list({fl.limit_id: fl for fl in future_limits_all}.values())
    dedup_future.sort(key=lambda r: (r.effective_on, r.limit_id))

    return CaseEvidenceBundle(
        request=request,
        brief=brief,
        scopes=scopes,
        deliveries=case_evals,
        peer_deliveries=peer_evals,
        explicitly_referenced_deliveries=explicit_evals,
        explicitly_referenced_delivery_ids=explicit_dids,
        campaign_ads=campaign_ads,
        future_limits=dedup_future,
        comparisons=comparisons,
        rejected_comparisons=rejected_comparisons,
    )
