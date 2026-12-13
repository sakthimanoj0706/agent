"""Independent deterministic validation of a proposed allocation plan.

This module deliberately does not import the engine or its evidence graph.
It recomputes caps, confirmed outcomes and secondary ratios straight from the
dataset rows so that an LLM-selected plan is checked by a second implementation.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

from ..io.load_data import DataStore

PLACEHOLDER_MARKERS = ("dashboard placeholder", "planning deck", "estimated from funnel")


def _placeholder(definition: Optional[str]) -> bool:
    t = (definition or "").lower()
    return any(m in t for m in PLACEHOLDER_MARKERS)


def _effective_limit(limits: list, as_of: str):
    usable = []
    for lim in limits:
        eff = lim.effective_on or lim.reported_on
        if eff and eff <= as_of:
            usable.append(lim)
    if not usable:
        return None
    usable.sort(key=lambda l: (l.effective_on or "", l.reported_on or "", l.limit_id))
    return usable[-1]


def _meets(value: Optional[float], op: str, limit: float) -> Optional[bool]:
    if value is None:
        return None
    if op == "<=":
        return value <= limit + 1e-9
    if op == ">=":
        return value + 1e-9 >= limit
    if op == "<":
        return value < limit
    if op == ">":
        return value > limit
    return None


def recompute_primary(ds: DataStore, req, delivery_ids: list[str]) -> dict[str, Any]:
    rows = []
    for did in delivery_ids:
        rows.extend(ds.outcomes_by_delivery.get(did, []))
    relevant = [r for r in rows if r.event == req.success_event and r.stage == "outcome"]
    if not relevant:
        return {"name": req.objective if req.objective != "max_confirmed_outcomes" else "confirmed_outcomes",
                "count": None, "status": "unavailable", "reason": "no_matching_outcome_rows"}
    reported = [r for r in relevant if (r.reported_on or "") <= req.as_of]
    usable = [
        r for r in reported
        if r.count is not None and not _placeholder(r.measurement_definition)
        and not (r.settles_on and r.settles_on > req.as_of)
    ]
    pending = [
        r for r in reported
        if r.count is None or (r.settles_on and r.settles_on > req.as_of)
    ]
    if usable:
        usable.sort(key=lambda r: (r.reported_on or "", r.report_id))
        chosen = usable[-1]
        return {"count": int(chosen.count), "status": "confirmed", "report_id": chosen.report_id,
                "reported_on": chosen.reported_on}
    if pending:
        pending.sort(key=lambda r: (r.reported_on or "", r.report_id))
        return {"count": None, "status": "pending", "report_id": pending[-1].report_id,
                "reported_on": pending[-1].reported_on}
    return {"count": None, "status": "unavailable", "reason": "only_post_as_of_or_placeholder"}


def recompute_secondary(ds: DataStore, req, delivery_ids: list[str]) -> dict[str, Any]:
    rows = []
    for did in delivery_ids:
        rows.extend(ds.secondary_by_delivery.get(did, []))
    relevant = [r for r in rows if r.metric == req.secondary_metric]
    reported = [r for r in relevant if (r.reported_on or "") <= req.as_of]
    usable = [
        r for r in reported
        if r.numerator is not None and r.denominator is not None
        and not (r.settles_on and r.settles_on > req.as_of)
    ]
    pending = [
        r for r in reported
        if r.numerator is None or r.denominator is None or (r.settles_on and r.settles_on > req.as_of)
    ]
    if usable:
        usable.sort(key=lambda r: (r.reported_on or "", r.report_id))
        chosen = usable[-1]
        denom = float(chosen.denominator or 0)
        if denom <= 0:
            return {"value": None, "status": "unavailable", "reason": "zero_denominator"}
        value = float(chosen.numerator or 0) / denom * 100.0
        return {"value": round(value, 6), "status": "confirmed", "report_id": chosen.report_id,
                "numerator": chosen.numerator, "denominator": chosen.denominator,
                "meets_limit": _meets(value, req.secondary_operator, float(req.secondary_limit_pct))}
    if pending:
        pending.sort(key=lambda r: (r.reported_on or "", r.report_id))
        return {"value": None, "status": "pending", "report_id": pending[-1].report_id, "meets_limit": None}
    return {"value": None, "status": "unavailable", "meets_limit": None, "reason": "no_usable_secondary_report"}


def recompute_candidate(ds: DataStore, req, ad_id: str, scope_id: str) -> dict[str, Any]:
    scope = ds.scope_by_id.get(scope_id)
    ad = ds.ads_by_id.get(ad_id)
    issues: list[str] = []
    if scope is None:
        return {"ad_id": ad_id, "scope_id": scope_id, "valid": False, "issues": ["unknown_scope"]}
    if ad is None:
        return {"ad_id": ad_id, "scope_id": scope_id, "valid": False, "issues": ["unknown_ad"]}
    if scope.case_id != req.case_id:
        issues.append("scope_not_in_case")
    if scope.eligible != 1:
        issues.append("scope_ineligible")
    if ad.campaign_id != req.campaign_id:
        issues.append("ad_not_in_campaign")

    deliveries = [
        d for d in ds.deliveries_by_scope.get(scope_id, [])
        if d.ad_id == ad_id and (d.delivery_date or "") <= req.as_of
    ]
    if not deliveries:
        issues.append("no_delivery_evidence_by_as_of")
    spend = round(sum(float(d.spend_usd or 0.0) for d in deliveries), 2)
    delivery_ids = [d.delivery_id for d in deliveries]

    limits = ds.limits_by_scope_ad.get((scope_id, ad_id), [])
    lim = _effective_limit(limits, req.as_of)
    caps = [float(req.budget_usd)]
    cap_sources = ["request.budget_usd"]
    if scope.max_spend_usd is not None:
        caps.append(float(scope.max_spend_usd))
        cap_sources.append(f"case_scopes.max_spend_usd:{scope_id}")
    if lim is not None and lim.max_spend_usd is not None:
        caps.append(float(lim.max_spend_usd))
        cap_sources.append(f"ad_limits.max_spend_usd:{lim.limit_id}")
    cap = max(0.0, min(caps))
    if scope.max_spend_usd is not None and float(scope.max_spend_usd) <= 0:
        issues.append("scope_cap_zero")
    if lim is not None and lim.max_spend_usd is not None and float(lim.max_spend_usd) <= 0:
        issues.append("ad_cap_zero")

    primary = recompute_primary(ds, req, delivery_ids)
    secondary = recompute_secondary(ds, req, delivery_ids)

    # compute objective-specific primary metric value and fundability
    ql = (req.question or "").lower()
    is_reservation = (
        "reservations are full-budget alternatives" in ql
        or "project whole qualifying outcomes" in ql
    )
    primary_status = primary.get("status")
    primary_val: Optional[float] = None
    out_count = primary.get("count")

    if req.objective == "cost_per_outcome":
        if primary_status == "confirmed" and out_count is not None and out_count > 0:
            primary_val = round(spend / float(out_count), 6)
        elif primary_status == "confirmed" and out_count == 0:
            primary_status = "unavailable"
    elif req.objective == "max_confirmed_outcomes":
        if primary_status == "confirmed" and out_count is not None:
            primary_val = float(out_count)
    else:  # net_value
        if is_reservation:
            m_lim = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", (lim.reason or "")) if lim else None
            if m_lim and primary_status == "confirmed" and out_count is not None and spend > 0:
                c_pre = float(m_lim.group(1))
                res_price = float(lim.max_spend_usd) if (lim and lim.max_spend_usd is not None) else float(req.budget_usd)
                proj_out = math.floor(res_price * (float(out_count) / spend))
                incentive = float(req.incentive_cost_usd or 0.0)
                primary_val = round(proj_out * (c_pre - incentive) - res_price, 2)
                primary_status = "projected"
            elif primary_status != "pending":
                primary_status = "unavailable"
        else:
            m_q = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+" + re.escape(ad_id), req.question or "")
            if not m_q:
                m_q = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+unit\s+)?(?:for\s+)?" + re.escape(ad_id), req.question or "")
            if m_q and primary_status == "confirmed" and out_count is not None:
                primary_val = round(float(m_q.group(1)) * float(out_count), 6)
            elif req.outcome_value_usd is not None and primary_status == "confirmed" and out_count is not None:
                incentive = float(req.incentive_cost_usd or 0.0)
                primary_val = round(float(out_count) * (float(req.outcome_value_usd) - incentive) - spend, 2)
            elif primary_status != "pending":
                primary_status = "unavailable"

    primary_ok = (
        (primary_status == "confirmed" or (is_reservation and primary_status == "projected"))
        and primary_val is not None
        and (req.objective != "net_value" or primary_val > 0.0)
    )
    if req.objective == "net_value" and primary_val is not None and primary_val <= 0.0:
        issues.append("non_positive_net_value")
    fundable = (
        not issues
        and cap > 0
        and primary_ok
        and secondary.get("status") == "confirmed"
        and secondary.get("meets_limit") is True
    )
    return {
        "ad_id": ad_id,
        "scope_id": scope_id,
        "valid": not issues,
        "issues": issues,
        "delivery_ids": delivery_ids,
        "spend_usd": spend,
        "outcomes": out_count,
        "primary_status": primary_status,
        "primary_value": primary_val,
        "secondary_status": secondary.get("status"),
        "secondary_value": secondary.get("value"),
        "secondary_meets_limit": secondary.get("meets_limit"),
        "cap_usd": round(cap, 2),
        "cap_sources": cap_sources,
        "fundable": fundable,
    }


def recompute_case_candidates(ds: DataStore, req) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for scope in ds.scopes_by_case.get(req.case_id, []):
        if scope.eligible != 1:
            continue
        seen_ads: set[str] = set()
        for d in ds.deliveries_by_scope.get(scope.scope_id, []):
            if (d.delivery_date or "") > req.as_of:
                continue
            if d.ad_id in seen_ads:
                continue
            ad = ds.ads_by_id.get(d.ad_id)
            if ad is None or ad.campaign_id != req.campaign_id:
                continue
            seen_ads.add(d.ad_id)
            out.append(recompute_candidate(ds, req, d.ad_id, scope.scope_id))
    out.sort(key=lambda c: (c["scope_id"], c["ad_id"]))
    return out


def validate_allocations(ds: DataStore, req, allocations: list[dict[str, Any]],
                         budget: Optional[float] = None) -> dict[str, Any]:
    """Second-implementation check of a chosen plan. Never trusts engine output."""
    budget = float(budget if budget is not None else req.budget_usd)
    issues: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    total = 0.0
    checked = []
    if not isinstance(allocations, list):
        return {"ok": False, "issues": [{"code": "allocations_not_list", "detail": type(allocations).__name__}],
                "total_usd": 0.0, "unallocated_usd": budget, "candidates": []}

    for i, a in enumerate(allocations):
        if not isinstance(a, dict):
            issues.append({"code": "allocation_not_object", "detail": f"[{i}]"})
            continue
        ad_id = a.get("ad_variant_id")
        scope = a.get("scope") or {}
        scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
        try:
            amt = float(a.get("allocation_usd"))
        except Exception:
            issues.append({"code": "allocation_amount_invalid", "detail": f"[{i}]"})
            continue
        if not ad_id or not scope_id:
            issues.append({"code": "allocation_missing_ids", "detail": f"[{i}]"})
            continue
        key = (str(ad_id), str(scope_id))
        if key in seen:
            issues.append({"code": "duplicate_allocation", "detail": f"{ad_id}/{scope_id}"})
        seen.add(key)
        if amt <= 0:
            issues.append({"code": "allocation_not_positive", "detail": f"{ad_id}/{scope_id}={amt}"})

        cand = recompute_candidate(ds, req, str(ad_id), str(scope_id))
        checked.append(cand)
        for issue in cand.get("issues", []):
            issues.append({"code": issue, "detail": f"{ad_id}/{scope_id}"})
        cap = float(cand.get("cap_usd") or 0.0)
        if amt > cap + 0.01:
            issues.append({"code": "allocation_exceeds_cap", "detail": f"{ad_id}/{scope_id} {amt} > {cap}"})
        ql = (req.question or "").lower()
        is_reservation = (
            "reservations are full-budget alternatives" in ql
            or "project whole qualifying outcomes" in ql
        )
        allowed_p = {"confirmed", "projected"} if is_reservation else {"confirmed"}
        if cand.get("primary_status") not in allowed_p:
            issues.append({"code": "primary_not_confirmed", "detail": f"{ad_id}/{scope_id}={cand.get('primary_status')}"})
        if cand.get("secondary_status") != "confirmed":
            issues.append({"code": "secondary_not_confirmed", "detail": f"{ad_id}/{scope_id}={cand.get('secondary_status')}"})
        elif cand.get("secondary_meets_limit") is not True:
            issues.append({"code": "secondary_limit_violated", "detail": f"{ad_id}/{scope_id}={cand.get('secondary_value')}"})
        total += amt

    ql = (req.question or "").lower()
    if ("reservations are full-budget alternatives" in ql or "project whole qualifying outcomes" in ql) and len(allocations) > 1:
        issues.append({"code": "multiple_reservations_not_allowed", "detail": str(len(allocations))})

    total = round(total + 1e-9, 2)
    unallocated = round(budget - total + 1e-9, 2)
    if total > budget + 0.005:
        issues.append({"code": "budget_exceeded", "detail": f"{total} > {budget}"})
    if unallocated < -0.005:
        issues.append({"code": "unallocated_negative", "detail": str(unallocated)})

    return {
        "ok": not issues,
        "issues": issues,
        "total_usd": total,
        "unallocated_usd": unallocated,
        "candidates": checked,
    }
