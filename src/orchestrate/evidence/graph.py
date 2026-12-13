from __future__ import annotations
from dataclasses import dataclass
from ..model.schemas import RequestRow, ScopeRow, DeliveryRow, AdRow
from ..io.load_data import DataStore


@dataclass
class Candidate:
    scope: ScopeRow
    ad: AdRow
    deliveries: list[DeliveryRow]
    spend_usd: float


@dataclass
class CaseBundle:
    request: RequestRow
    scopes: list[ScopeRow]
    eligible_scopes: list[ScopeRow]
    blocked_scopes: list[ScopeRow]
    candidates: list[Candidate]


def build_case_bundle(ds: DataStore, req: RequestRow) -> CaseBundle:
    scopes = [s for s in ds.scopes_by_case.get(req.case_id, []) if s.case_id == req.case_id]
    eligible_scopes = [s for s in scopes if s.eligible == 1]
    blocked_scopes = [s for s in scopes if s.eligible != 1]
    candidates: list[Candidate] = []
    for s in eligible_scopes:
        dels = [d for d in ds.deliveries_by_scope.get(s.scope_id, []) if (d.delivery_date or "") <= req.as_of]
        by_ad: dict[str, list[DeliveryRow]] = {}
        for d in dels:
            by_ad.setdefault(d.ad_id, []).append(d)
        for ad_id, ad_dels in by_ad.items():
            ad = ds.ads_by_id.get(ad_id)
            if not ad:
                continue
            # Only same-campaign ads are allocatable candidates.
            if ad.campaign_id != req.campaign_id:
                continue
            spend = sum(float(d.spend_usd or 0.0) for d in ad_dels)
            candidates.append(Candidate(scope=s, ad=ad, deliveries=ad_dels, spend_usd=spend))
    # stable order
    candidates.sort(key=lambda c: (c.scope.scope_id, c.ad.ad_id))
    return CaseBundle(request=req, scopes=scopes, eligible_scopes=eligible_scopes, blocked_scopes=blocked_scopes, candidates=candidates)
