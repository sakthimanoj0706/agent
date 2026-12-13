"""Independent semantic evaluator for competition outputs (Priority D).

This module deliberately recomputes report selection, primary/secondary metrics,
eligibility, spend caps, A/B contamination, creative grounding, budget
reconciliation, and rationale consistency directly from DataStore + RequestRow
without importing engine.py or report_selector.py.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from ..io.load_data import DataStore
from ..model.schemas import RequestRow

PLACEHOLDER_MARKERS = ("dashboard placeholder", "planning deck", "estimated from funnel")
FINAL_MARKERS = ("final", "signed review replacing", "after reconciliation", "after deduplication")
CONTAMINATION_MARKERS = (
    "replenished", "overlap", "unlinked roster", "replay", "session-keyed",
    "migrated draft ids", "recorded separately", "same active pool", "overlap cannot be cleared",
)


_CREATIVE_STOPWORDS = {"and", "the", "with", "for", "use", "copy", "creative", "wording", "visual", "message", "still", "video", "without", "only"}


def _creative_match_score(desc: str, ad) -> int:
    dl = desc.lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", dl) if len(t) >= 3 and t not in _CREATIVE_STOPWORDS]
    if not tokens:
        return 0
    hay = " ".join([(ad.ad_copy or ""), (ad.cta or ""), (ad.media_path or "")]).lower()
    neg = "no checklist" in dl and "checklist" in hay
    return sum(1 for t in tokens if t in hay) - (3 if neg else 0)


def _is_placeholder(defn: Optional[str]) -> bool:
    t = (defn or "").lower()
    return any(m in t for m in PLACEHOLDER_MARKERS)


def _is_final(defn: Optional[str]) -> bool:
    t = (defn or "").lower()
    return any(m in t for m in FINAL_MARKERS)


def _meets(val: Optional[float], op: str, limit: float) -> Optional[bool]:
    if val is None:
        return None
    if op == "<=":
        return val <= limit + 1e-9
    if op == ">=":
        return val + 1e-9 >= limit
    if op == "<":
        return val < limit
    if op == ">":
        return val > limit
    return None


def _eff_ad_limit(ds: DataStore, scope_id: str, ad_id: str, as_of: str):
    lims = ds.limits_by_scope_ad.get((scope_id, ad_id), [])
    usable = []
    for lim in lims:
        eff = lim.effective_on or lim.reported_on
        if eff and eff <= as_of:
            usable.append(lim)
    if not usable:
        return None
    usable.sort(key=lambda l: (l.effective_on or "", l.reported_on or "", l.limit_id))
    return usable[-1]


def _select_outcome_indep(ds: DataStore, delivery_ids: list[str], event: str, as_of: str) -> dict[str, Any]:
    rows = []
    for did in delivery_ids:
        rows.extend(ds.outcomes_by_delivery.get(did, []))
    rel = [r for r in rows if r.event == event and r.stage == "outcome"]
    if not rel:
        return {"status": "unavailable", "value": None, "report": None}
    rep = [r for r in rel if (r.reported_on or "") <= as_of]
    confirmed, pending = [], []
    for r in rep:
        if _is_placeholder(r.measurement_definition):
            continue
        settles_future = bool(r.settles_on and r.settles_on > as_of)
        if r.count is not None and not settles_future:
            confirmed.append(r)
        else:
            pending.append(r)
    if not confirmed and not pending:
        for r in rep:
            if r.count is None or (r.settles_on and r.settles_on > as_of):
                pending.append(r)
    confirmed.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))
    pending.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))

    finals = [r for r in confirmed if _is_final(r.measurement_definition)]
    pool = finals if finals else confirmed
    if pool:
        chosen = pool[-1]
        later_pending = [r for r in pending if (r.reported_on or "", r.report_id) > (chosen.reported_on or "", chosen.report_id)]
        if later_pending:
            return {"status": "pending", "value": None, "report": later_pending[-1]}
        return {"status": "confirmed", "value": float(chosen.count), "report": chosen}
    if pending:
        return {"status": "pending", "value": None, "report": pending[-1]}
    return {"status": "unavailable", "value": None, "report": None}


def _select_secondary_indep(ds: DataStore, delivery_ids: list[str], metric: str, as_of: str) -> dict[str, Any]:
    rows = []
    for did in delivery_ids:
        rows.extend(ds.secondary_by_delivery.get(did, []))
    rel = [r for r in rows if r.metric == metric]
    if not rel:
        return {"status": "unavailable", "value": None, "report": None}
    rep = [r for r in rel if (r.reported_on or "") <= as_of]
    confirmed, pending = [], []
    for r in rep:
        settles_future = bool(r.settles_on and r.settles_on > as_of)
        if r.numerator is not None and r.denominator is not None and not settles_future:
            confirmed.append(r)
        else:
            pending.append(r)
    confirmed.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))
    pending.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))
    if confirmed:
        chosen = confirmed[-1]
        later_pending = [r for r in pending if (r.reported_on or "", r.report_id) > (chosen.reported_on or "", chosen.report_id)]
        if later_pending:
            return {"status": "pending", "value": None, "report": later_pending[-1]}
        denom = float(chosen.denominator or 0)
        if denom <= 0:
            return {"status": "unavailable", "value": None, "report": chosen}
        return {"status": "confirmed", "value": float(chosen.numerator or 0) / denom * 100.0, "report": chosen}
    if pending:
        return {"status": "pending", "value": None, "report": pending[-1]}
    return {"status": "unavailable", "value": None, "report": None}


def _recompute_candidate_indep(ds: DataStore, req: RequestRow, ad_id: str, scope_id: str) -> dict[str, Any]:
    scope = ds.scope_by_id.get(scope_id)
    ad = ds.ads_by_id.get(ad_id)
    if scope is None or ad is None:
        return {"exists": False, "eligible": False, "fundable": False, "cap_usd": 0.0}
    in_case = scope.case_id == req.case_id
    in_camp = ad.campaign_id == req.campaign_id
    eligible_scope = scope.eligible == 1

    dels = [d for d in ds.deliveries_by_scope.get(scope_id, []) if d.ad_id == ad_id and (d.delivery_date or "") <= req.as_of]
    dids = [d.delivery_id for d in dels]
    spend = sum(float(d.spend_usd or 0.0) for d in dels)

    lim = _eff_ad_limit(ds, scope_id, ad_id, req.as_of)
    blocked = (not in_case) or (not in_camp) or (not eligible_scope) or (not dels)
    if scope.max_spend_usd is not None and float(scope.max_spend_usd) <= 0:
        blocked = True
    if lim is not None:
        if lim.max_spend_usd is not None and float(lim.max_spend_usd) <= 0:
            blocked = True
        if lim.remaining_capacity is not None and int(lim.remaining_capacity) == 0 and (lim.max_spend_usd is None or float(lim.max_spend_usd) <= 0):
            blocked = True
    caps = [float(req.budget_usd)]
    if scope.max_spend_usd is not None:
        caps.append(float(scope.max_spend_usd))
    if lim is not None and lim.max_spend_usd is not None:
        caps.append(float(lim.max_spend_usd))
    cap = 0.0 if blocked else max(0.0, min(caps))

    o = _select_outcome_indep(ds, dids, req.success_event, req.as_of)
    s = _select_secondary_indep(ds, dids, req.secondary_metric, req.as_of)
    meets = _meets(s["value"], req.secondary_operator, float(req.secondary_limit_pct))

    ql = (req.question or "").lower()
    is_res = ("reservations are full-budget alternatives" in ql or "project whole qualifying outcomes" in ql)
    p_status, p_val = o["status"], None
    if req.objective == "cost_per_outcome":
        if o["status"] == "confirmed" and o["value"] is not None:
            if o["value"] > 0:
                p_val = round(spend / float(o["value"]), 6)
            else:
                p_status = "unavailable"
    elif req.objective == "max_confirmed_outcomes":
        if o["status"] == "confirmed" and o["value"] is not None:
            p_val = float(o["value"])
    else:  # net_value
        if is_res:
            m_lim = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", (lim.reason or "")) if lim else None
            if m_lim and o["status"] == "confirmed" and o["value"] is not None and spend > 0:
                res_p = float(lim.max_spend_usd) if (lim and lim.max_spend_usd is not None) else float(req.budget_usd)
                proj_out = math.floor(res_p * (float(o["value"]) / spend))
                p_val = round(proj_out * (float(m_lim.group(1)) - float(req.incentive_cost_usd or 0.0)) - res_p, 2)
                p_status = "projected"
            elif o["status"] != "pending":
                p_status = "unavailable"
        else:
            m_q = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+" + re.escape(ad_id), req.question or "")
            if not m_q:
                m_q = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+unit\s+)?(?:for\s+)?" + re.escape(ad_id), req.question or "")
            if m_q and o["status"] == "confirmed" and o["value"] is not None:
                p_val = round(float(m_q.group(1)) * float(o["value"]), 6)
            elif req.outcome_value_usd is not None and o["status"] == "confirmed" and o["value"] is not None:
                p_val = round(float(o["value"]) * (float(req.outcome_value_usd) - float(req.incentive_cost_usd or 0.0)) - spend, 2)
            elif o["status"] != "pending":
                p_status = "unavailable"

    p_ok = (p_status == "confirmed" or (is_res and p_status == "projected")) and p_val is not None
    if req.objective == "net_value" and p_val is not None and p_val <= 0:
        p_ok = False
    fundable = (not blocked) and cap > 0 and p_ok and s["status"] == "confirmed" and (meets is True)
    return {
        "exists": True,
        "in_case": in_case,
        "in_campaign": in_camp,
        "eligible_scope": eligible_scope,
        "has_delivery": bool(dels),
        "cap_usd": round(cap, 2),
        "primary_status": p_status,
        "primary_value": p_val,
        "secondary_status": s["status"],
        "secondary_value": s["value"],
        "secondary_meets_limit": meets,
        "fundable": fundable,
        "is_reservation": is_res,
    }


def _build_known_evidence_ids(ds: DataStore) -> dict[str, Optional[str]]:
    """Map every known dataset source_id to its publication/delivery date if applicable."""
    dates: dict[str, Optional[str]] = {}
    for s in ds.scopes:
        dates[s.scope_id] = None
    for a in ds.ads:
        dates[a.ad_id] = None
    for d in ds.deliveries:
        dates[d.delivery_id] = d.delivery_date
    for o in ds.outcomes:
        dates[o.report_id] = o.reported_on
    for s in ds.secondary:
        dates[s.report_id] = s.reported_on
    for l in ds.limits:
        dates[l.limit_id] = l.effective_on or l.reported_on
    for ab in ds.ab_tests:
        prev = dates.get(ab.comparison_id)
        if ab.reported_on and (prev is None or ab.reported_on > prev):
            dates[ab.comparison_id] = ab.reported_on
        elif ab.comparison_id not in dates:
            dates[ab.comparison_id] = None
    for seg in ds.segments:
        dates[seg.segment_report_id] = seg.reported_on
    return dates


def check_row_semantic(
    row: dict[str, str],
    req: RequestRow,
    ds: DataStore,
    known_dates: Optional[dict[str, Optional[str]]] = None,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if known_dates is None:
        known_dates = _build_known_evidence_ids(ds)

    def parse(col: str) -> list[Any]:
        try:
            v = json.loads(row.get(col, "[]"))
            return v if isinstance(v, list) else []
        except Exception:
            return []

    allocs = parse("allocations_json")
    metrics = parse("decision_metrics_json")
    creatives = parse("creative_recommendations_json")
    comparisons = parse("comparisons_json")
    ev_refs = parse("evidence_refs_json")
    rationale = (row.get("rationale") or "").strip()

    # 1 & 2 & 3. Metrics recalculation, as_of/report selection, secondary compliance
    metric_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for m in metrics:
        if not isinstance(m, dict):
            continue
        ad_id = str(m.get("ad_variant_id") or "")
        sid = str(((m.get("scope") or {}) if isinstance(m.get("scope"), dict) else {}).get("scope_id") or "")
        metric_by_key[(ad_id, sid)] = m
        indep = _recompute_candidate_indep(ds, req, ad_id, sid)
        if not indep["exists"]:
            issues.append({"severity": "FAIL", "check": "metric_unknown_entity", "detail": f"{ad_id}/{sid}"})
            continue
        p = m.get("primary") or {}
        s = m.get("secondary") or {}
        p_rep_st = p.get("status")
        p_exp_st = indep["primary_status"]
        if p_rep_st == "confirmed" and p_exp_st in {"pending", "unavailable"}:
            issues.append({"severity": "FAIL", "check": "as_of_or_pending_primary_violation",
                           "detail": f"{ad_id}/{sid} reported={p_rep_st} expected={p_exp_st}"})
        elif p_rep_st != p_exp_st:
            issues.append({"severity": "FAIL", "check": "primary_status_mismatch",
                           "detail": f"{ad_id}/{sid} reported={p_rep_st} expected={p_exp_st}"})
        elif p_exp_st in {"confirmed", "projected"} and indep["primary_value"] is not None:
            try:
                rv = float(p.get("value"))
                tol = max(0.05, 0.01 * abs(float(indep["primary_value"])))
                if abs(rv - float(indep["primary_value"])) > tol:
                    issues.append({"severity": "FAIL", "check": "primary_value_mismatch",
                                   "detail": f"{ad_id}/{sid} got={rv} expected={indep['primary_value']}"})
            except Exception:
                issues.append({"severity": "FAIL", "check": "primary_value_missing", "detail": f"{ad_id}/{sid}"})

        s_rep_st = s.get("status")
        s_exp_st = indep["secondary_status"]
        if s_rep_st == "confirmed" and s_exp_st in {"pending", "unavailable"}:
            issues.append({"severity": "FAIL", "check": "as_of_or_pending_secondary_violation",
                           "detail": f"{ad_id}/{sid} reported={s_rep_st} expected={s_exp_st}"})
        elif s_rep_st != s_exp_st:
            issues.append({"severity": "FAIL", "check": "secondary_status_mismatch",
                           "detail": f"{ad_id}/{sid} reported={s_rep_st} expected={s_exp_st}"})
        elif s_exp_st == "confirmed" and indep["secondary_value"] is not None:
            try:
                sv = float(s.get("value"))
                if abs(sv - float(indep["secondary_value"])) > 0.05:
                    issues.append({"severity": "FAIL", "check": "secondary_value_mismatch",
                                   "detail": f"{ad_id}/{sid} got={sv} expected={indep['secondary_value']}"})
            except Exception:
                issues.append({"severity": "FAIL", "check": "secondary_value_missing", "detail": f"{ad_id}/{sid}"})
        if s.get("operator") != req.secondary_operator or abs(float(s.get("limit") or 0.0) - float(req.secondary_limit_pct)) > 1e-4:
            issues.append({"severity": "FAIL", "check": "secondary_limit_def_mismatch", "detail": f"{ad_id}/{sid}"})
        if s.get("meets_limit") != indep["secondary_meets_limit"]:
            issues.append({"severity": "FAIL", "check": "meets_limit_mismatch",
                           "detail": f"{ad_id}/{sid} got={s.get('meets_limit')} expected={indep['secondary_meets_limit']}"})

    # 4. Eligibility, caps, secondary compliance on allocations, reservation uniqueness
    seen_alloc: set[tuple[str, str]] = set()
    ql = (req.question or "").lower()
    is_res = ("reservations are full-budget alternatives" in ql or "project whole qualifying outcomes" in ql)
    if is_res and len(allocs) > 1:
        issues.append({"severity": "FAIL", "check": "multiple_reservations_funded", "detail": str(len(allocs))})

    alloc_entities: set[str] = set()
    for a in allocs:
        if not isinstance(a, dict):
            continue
        ad_id = str(a.get("ad_variant_id") or "")
        sid = str(((a.get("scope") or {}) if isinstance(a.get("scope"), dict) else {}).get("scope_id") or "")
        alloc_entities.add(ad_id)
        alloc_entities.add(sid)
        if (ad_id, sid) in seen_alloc:
            issues.append({"severity": "FAIL", "check": "duplicate_allocation", "detail": f"{ad_id}/{sid}"})
        seen_alloc.add((ad_id, sid))
        if (ad_id, sid) not in metric_by_key:
            issues.append({"severity": "FAIL", "check": "allocated_metric_missing", "detail": f"{ad_id}/{sid}"})
        indep = _recompute_candidate_indep(ds, req, ad_id, sid)
        if not indep["exists"] or not indep["in_case"] or not indep["eligible_scope"]:
            issues.append({"severity": "FAIL", "check": "allocated_ineligible_scope", "detail": f"{ad_id}/{sid}"})
            continue
        if not indep["in_campaign"]:
            issues.append({"severity": "FAIL", "check": "allocated_wrong_campaign_ad", "detail": f"{ad_id}/{sid}"})
        if not indep["has_delivery"]:
            issues.append({"severity": "FAIL", "check": "allocated_no_delivery_by_as_of", "detail": f"{ad_id}/{sid}"})
        if indep["secondary_status"] != "confirmed" or indep["secondary_meets_limit"] is not True:
            issues.append({"severity": "FAIL", "check": "allocated_secondary_violation", "detail": f"{ad_id}/{sid}"})
        if not indep["fundable"]:
            issues.append({"severity": "FAIL", "check": "allocated_non_fundable_candidate",
                           "detail": f"{ad_id}/{sid} p={indep['primary_status']}:{indep['primary_value']}"})
        try:
            amt = float(a.get("allocation_usd"))
            if amt <= 0:
                issues.append({"severity": "FAIL", "check": "allocation_non_positive", "detail": f"{ad_id}/{sid}={amt}"})
            if amt > float(indep["cap_usd"]) + 0.01:
                issues.append({"severity": "FAIL", "check": "allocation_exceeds_cap",
                               "detail": f"{ad_id}/{sid} {amt} > {indep['cap_usd']}"})
        except Exception:
            issues.append({"severity": "FAIL", "check": "allocation_amount_invalid", "detail": f"{ad_id}/{sid}"})

    # 5. Evidence references
    if not ev_refs:
        issues.append({"severity": "FAIL", "check": "evidence_refs_empty", "detail": req.case_id})
    cited_ids: set[str] = set()
    for e in ev_refs:
        if not isinstance(e, dict):
            continue
        sid = str(e.get("source_id") or "").strip()
        detail = str(e.get("detail") or "").strip()
        if not sid:
            continue
        cited_ids.add(sid)
        if not detail:
            issues.append({"severity": "FAIL", "check": "evidence_detail_empty", "detail": sid})
        if sid == req.case_id or sid == f"brief:{req.campaign_id}":
            continue
        if sid not in known_dates:
            issues.append({"severity": "FAIL", "check": "unknown_evidence_source_id", "detail": sid})
        else:
            dt = known_dates[sid]
            if dt and dt > req.as_of and not any(w in detail.lower() for w in ("post-cutoff", "after cutoff", "excluded", "deferred", "post-as_of")):
                issues.append({"severity": "WARN", "check": "post_as_of_evidence_cited", "detail": f"{sid} date={dt} > {req.as_of}"})
    missing_cited = sorted(alloc_entities - cited_ids)
    if missing_cited:
        issues.append({"severity": "WARN", "check": "allocated_entity_not_cited", "detail": ",".join(missing_cited)})

    # 6. A/B contamination & coverage
    case_comp_ids: set[str] = set()
    for s in ds.scopes_by_case.get(req.case_id, []):
        for d in ds.deliveries_by_scope.get(s.scope_id, []):
            if (d.delivery_date or "") > req.as_of:
                continue
            for ab in ds.ab_by_delivery.get(d.delivery_id, []):
                if (ab.reported_on or "") <= req.as_of:
                    case_comp_ids.add(ab.comparison_id)

    analyzed_ids: set[str] = set()
    for c in comparisons:
        if not isinstance(c, dict):
            continue
        if c.get("status") == "analyzed":
            cid = str(c.get("comparison_id") or "")
            if cid:
                analyzed_ids.add(cid)
            ab_rows = ds.ab_by_comp.get(cid, [])
            if ab_rows:
                blob = " ".join([(r.assignment_method or "") + " " + (r.changed_element or "") + " " + (r.held_fixed or "") for r in ab_rows]).lower()
                contam = any(k in blob for k in CONTAMINATION_MARKERS)
                generic = any("planned comparison changed" in (r.changed_element or "").lower() for r in ab_rows) or any((r.changed_element or "").strip().lower() == "creative" for r in ab_rows)
                pend = any((ds.deliveries_by_id.get(r.delivery_id) and (ds.deliveries_by_id[r.delivery_id].delivery_date or "") > req.as_of) for r in ab_rows)
                finding = str(c.get("finding") or "").lower()
                if (contam or generic or pend) and not any(w in finding for w in ("not clean", "contaminat", "context", "cannot", "non-causal", "generic", "pending", "not causal")):
                    issues.append({"severity": "FAIL", "check": "ab_contamination_unflagged", "detail": cid})
        elif c.get("status") == "proposed":
            if re.search(r"\$\d+", req.question or "") and ("test" in ql or "arm" in ql) and "fee" in ql:
                if "estimated_cost_usd" not in c:
                    issues.append({"severity": "WARN", "check": "proposed_test_missing_cost", "detail": req.case_id})
    missing_ab = sorted(case_comp_ids - analyzed_ids)
    if missing_ab:
        issues.append({"severity": "WARN", "check": "missing_ab_comparison", "detail": ",".join(missing_ab)})

    # 7. Creative evidence (+ placement approval creative requirement)
    m_place = re.search(r"Placement approval requires the shipped creative to use ([^.]+)\.", req.question or "", re.I)
    if m_place and allocs:
        desc = m_place.group(1)
        for a in allocs:
            if not isinstance(a, dict):
                continue
            ad_id = str(a.get("ad_variant_id") or "")
            sid = str(((a.get("scope") or {}) if isinstance(a.get("scope"), dict) else {}).get("scope_id") or "")
            ad_obj = ds.ads_by_id.get(ad_id)
            if not ad_obj:
                continue
            chosen_sc = _creative_match_score(desc, ad_obj)
            # check if another fundable ad in same scope matches strictly better
            for d in ds.deliveries_by_scope.get(sid, []):
                if (d.delivery_date or "") > req.as_of or d.ad_id == ad_id:
                    continue
                alt_ad = ds.ads_by_id.get(d.ad_id)
                if alt_ad and alt_ad.campaign_id == req.campaign_id:
                    alt_indep = _recompute_candidate_indep(ds, req, d.ad_id, sid)
                    if alt_indep["fundable"] and _creative_match_score(desc, alt_ad) > chosen_sc:
                        issues.append({
                            "severity": "FAIL",
                            "check": "creative_placement_approval_mismatch",
                            "detail": f"{ad_id}/{sid} score={chosen_sc} < {d.ad_id} score={_creative_match_score(desc, alt_ad)}",
                        })
                        break

    if not creatives and metrics:
        issues.append({"severity": "WARN", "check": "creative_recommendations_empty", "detail": req.case_id})
    for c in creatives:
        if not isinstance(c, dict):
            continue
        ad_id = c.get("ad_variant_id")
        ref = c.get("reference")
        if ad_id is not None:
            ad = ds.ads_by_id.get(str(ad_id))
            if ad is None or ad.campaign_id != req.campaign_id:
                issues.append({"severity": "FAIL", "check": "creative_ad_invalid", "detail": str(ad_id)})
                continue
            if isinstance(ref, str) and ref.strip():
                r_str = ref.strip()
                if r_str.startswith("media/"):
                    ad_paths = {p.strip() for p in (ad.media_path or "").splitlines() if p.strip()}
                    if r_str not in ad_paths or not (ds.dataset_dir / r_str).exists():
                        issues.append({"severity": "FAIL", "check": "creative_media_missing", "detail": f"{ad_id}:{r_str}"})
                elif "ms" in r_str:
                    # check ad has video segment metrics on case deliveries
                    has_seg = any(
                        ds.segments_by_delivery.get(d.delivery_id)
                        for s in ds.scopes_by_case.get(req.case_id, [])
                        for d in ds.deliveries_by_scope.get(s.scope_id, [])
                        if d.ad_id == ad.ad_id
                    )
                    if not has_seg:
                        issues.append({"severity": "WARN", "check": "creative_segment_ungrounded", "detail": f"{ad_id}:{r_str}"})

    # 9. Rationale consistency (budget reconciliation is check 8 in checks.py + here)
    rl = rationale.lower()
    if allocs:
        if "no allocation" in rl or "left full budget unallocated" in rl:
            issues.append({"severity": "FAIL", "check": "rationale_contradicts_allocation", "detail": req.case_id})
    else:
        # check whether any candidate in case is actually fundable
        fundable_any = False
        for s in ds.scopes_by_case.get(req.case_id, []):
            if s.eligible != 1:
                continue
            seen_ads: set[str] = set()
            for d in ds.deliveries_by_scope.get(s.scope_id, []):
                if (d.delivery_date or "") > req.as_of or d.ad_id in seen_ads:
                    continue
                ad = ds.ads_by_id.get(d.ad_id)
                if ad and ad.campaign_id == req.campaign_id:
                    seen_ads.add(d.ad_id)
                    if _recompute_candidate_indep(ds, req, d.ad_id, s.scope_id)["fundable"]:
                        fundable_any = True
                        break
            if fundable_any:
                break
        if fundable_any:
            if "primary not confirmed" in rl or "formula_not_proven" in rl or "unresolved/ambiguous formula" in rl:
                issues.append({"severity": "FAIL", "check": "false_unconfirmed_rationale", "detail": req.case_id})
            else:
                issues.append({"severity": "WARN", "check": "hold_with_fundable_candidates", "detail": req.case_id})

    return issues
