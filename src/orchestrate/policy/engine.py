from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Optional
import re

from ..io.load_data import DataStore
from ..evidence.graph import build_case_bundle, Candidate
from ..evidence.report_selector import select_outcome, select_secondary
from ..policy.caps import cap_for_candidate, effective_ad_limit
from ..model.schemas import (
    allocation_obj, primary_metric, secondary_metric, metric_obj,
    evidence_obj, analyzed_comparison, proposed_comparison, money
)


@dataclass
class CandidateEval:
    candidate: Candidate
    primary_name: str
    primary_value: Optional[float]
    primary_status: str
    primary_unit: str
    secondary_name: str
    secondary_value: Optional[float]
    secondary_status: str
    secondary_unit: str
    secondary_operator: str
    secondary_limit: float
    meets_limit: Optional[bool]
    cap_usd: float
    cap_blocked: bool
    cap_reason: str
    evidence_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    confirmed_outcomes: Optional[float] = None
    confirmed_spend: float = 0.0


def _meets_limit(value: Optional[float], op: str, limit: float) -> Optional[bool]:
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


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except Exception:
        return None


_STOPWORDS = {"and", "the", "with", "for", "use", "copy", "creative", "wording", "visual", "message", "still", "video", "without", "only"}


def _placement_creative_score(question: str, ad) -> int:
    m = re.search(r"Placement approval requires the shipped creative to use ([^.]+)\.", question or "", re.I)
    if not m:
        return 0
    desc = m.group(1).lower()
    tokens = [t for t in re.split(r"[^a-z0-9]+", desc) if len(t) >= 3 and t not in _STOPWORDS]
    if not tokens:
        return 0
    hay = " ".join([(ad.ad_copy or ""), (ad.cta or ""), (ad.media_path or "")]).lower()
    neg = "no checklist" in desc and "checklist" in hay
    score = sum(1 for t in tokens if t in hay) - (3 if neg else 0)
    return score


def _primary_for_candidate(req, cand: Candidate, ds: DataStore) -> tuple[str, Optional[float], str, str, list[str], list[str], Optional[float]]:
    notes: list[str] = []
    evidence: list[str] = []
    outcome_rows = []
    for d in cand.deliveries:
        evidence.append(d.delivery_id)
        outcome_rows.extend(ds.outcomes_by_delivery.get(d.delivery_id, []))
    sel = select_outcome(outcome_rows, req.success_event, req.as_of)
    if sel.report:
        evidence.append(sel.report.report_id)
    spend = sum(float(d.spend_usd or 0.0) for d in cand.deliveries)

    if req.objective == "cost_per_outcome":
        name, unit = "cost_per_outcome", "USD"
        if sel.status == "confirmed" and sel.value is not None and sel.value > 0:
            return name, round(spend / sel.value, 6), "confirmed", unit, evidence, notes, sel.value
        if sel.status == "confirmed" and sel.value == 0:
            notes.append("confirmed_zero_outcomes_no_valid_cpo")
            return name, None, "unavailable", unit, evidence, notes, sel.value
        if sel.status == "pending":
            return name, None, "pending", unit, evidence, notes, None
        return name, None, "unavailable", unit, evidence, notes, None

    if req.objective == "max_confirmed_outcomes":
        name, unit = "confirmed_outcomes", "count"
        if sel.status == "confirmed" and sel.value is not None:
            return name, float(sel.value), "confirmed", unit, evidence, notes, sel.value
        if sel.status == "pending":
            return name, None, "pending", unit, evidence, notes, None
        return name, None, "unavailable", unit, evidence, notes, None

    # net_value: use only verified, request-grounded formulas
    name, unit = "net_value", "USD"
    q = (req.question or "")
    ql = q.lower()
    is_reservation = (
        "reservations are full-budget alternatives" in ql
        or "project whole qualifying outcomes" in ql
    )
    if is_reservation:
        limits = ds.limits_by_scope_ad.get((cand.scope.scope_id, cand.ad.ad_id), [])
        lim = effective_ad_limit(limits, req.as_of)
        m_lim = re.search(r"Contribution is \$(\d+(?:\.\d+)?)", (lim.reason or "")) if lim else None
        if m_lim and sel.status == "confirmed" and sel.value is not None and spend > 0:
            c_pre = float(m_lim.group(1))
            res_price = float(lim.max_spend_usd) if (lim and lim.max_spend_usd is not None) else float(req.budget_usd)
            proj_outcomes = math.floor(res_price * (float(sel.value) / spend))
            incentive = float(req.incentive_cost_usd or 0.0)
            proj_net = round(proj_outcomes * (c_pre - incentive) - res_price, 2)
            notes.append("net_value_projected_from_signed_ad_limit_terms")
            return name, proj_net, "projected", unit, evidence, notes, float(proj_outcomes)
        if sel.status == "pending":
            notes.append("net_value_pending_outcomes")
            return name, None, "pending", unit, evidence, notes, None
        notes.append("net_value_missing_signed_contribution_before_incentives")
        return name, None, "unavailable", unit, evidence, notes, sel.value

    # supported explicit per-unit contribution in question for a specific ad (case_36 pattern)
    # handles "$22 per qualifying unit for ad_09 and $25 for ad_11"
    m = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit\s+)?for\s+" + re.escape(cand.ad.ad_id), q)
    if not m:
        m = re.search(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+unit\s+)?(?:for\s+)?" + re.escape(cand.ad.ad_id), q)
    if m and sel.status == "confirmed" and sel.value is not None:
        contrib = float(m.group(1)) * float(sel.value)
        notes.append("net_value_used_explicit_contribution_per_unit_from_question")
        return name, round(contrib, 6), "confirmed", unit, evidence, notes, sel.value
    if m and sel.status == "pending":
        notes.append("net_value_pending_outcomes")
        return name, None, "pending", unit, evidence, notes, None

    # structured outcome_value_usd minus ad spend (verified against sample_output.csv case_12 & case_27)
    if req.outcome_value_usd is not None:
        if sel.status == "confirmed" and sel.value is not None:
            incentive = float(req.incentive_cost_usd or 0.0)
            net_val = round(float(sel.value) * (float(req.outcome_value_usd) - incentive) - spend, 2)
            notes.append("net_value_from_outcome_value_usd_minus_spend")
            return name, net_val, "confirmed", unit, evidence, notes, sel.value
        if sel.status == "pending":
            notes.append("net_value_pending_outcomes")
            return name, None, "pending", unit, evidence, notes, None
        notes.append("net_value_unavailable_outcomes")
        return name, None, "unavailable", unit, evidence, notes, sel.value

    if sel.status == "pending":
        return name, None, "pending", unit, evidence, notes, None
    return name, None, "unavailable", unit, evidence, notes, sel.value


def _add_ev(seen: set[str], out: list[dict], source_id: str, detail: str):
    if not source_id or source_id in seen:
        return
    seen.add(source_id)
    out.append(evidence_obj(source_id, detail))


def evaluate_case(ds: DataStore, req) -> dict[str, Any]:
    bundle = build_case_bundle(ds, req)
    evidence_refs: list[dict] = []
    seen: set[str] = set()
    add = lambda sid, detail: _add_ev(seen, evidence_refs, sid, detail)

    add(req.case_id, f"Request {req.case_id} campaign={req.campaign_id} objective={req.objective} success_event={req.success_event} as_of={req.as_of} budget_usd={req.budget_usd} secondary={req.secondary_metric}{req.secondary_operator}{req.secondary_limit_pct}")
    # include campaign brief as evidence reference (file-level)
    add(f"brief:{req.campaign_id}", f"Campaign brief for {req.campaign_id} used for goal/qualifying outcome context")

    for s in bundle.scopes:
        add(s.scope_id, f"Scope {s.scope_id} eligible={s.eligible} max_spend_usd={s.max_spend_usd} audience={s.audience} platform={s.platform} region={s.region}")

    evals: list[CandidateEval] = []
    for cand in bundle.candidates:
        limits = ds.limits_by_scope_ad.get((cand.scope.scope_id, cand.ad.ad_id), [])
        cap = cap_for_candidate(cand.scope, limits, req.budget_usd, req.as_of)
        lim = effective_ad_limit(limits, req.as_of)
        if lim:
            add(lim.limit_id, f"Ad limit {lim.limit_id} for {cand.ad.ad_id}/{cand.scope.scope_id} max_spend_usd={lim.max_spend_usd} remaining_capacity={lim.remaining_capacity} reason={lim.reason}")
        add(cand.ad.ad_id, f"Ad {cand.ad.ad_id} campaign={cand.ad.campaign_id} source={cand.ad.ad_source}")

        sec_rows = []
        for d in cand.deliveries:
            add(d.delivery_id, f"Delivery {d.delivery_id} ad={d.ad_id} scope={d.scope_id} date={d.delivery_date} spend_usd={d.spend_usd}")
            sec_rows.extend(ds.secondary_by_delivery.get(d.delivery_id, []))
        sec_sel = select_secondary(sec_rows, req.secondary_metric, req.as_of)
        if sec_sel.report:
            add(sec_sel.report.report_id, f"Secondary report {sec_sel.report.report_id} metric={req.secondary_metric} num={sec_sel.numerator} den={sec_sel.denominator} reported_on={sec_sel.report.reported_on} settles_on={sec_sel.report.settles_on}")
        meets = _meets_limit(sec_sel.value, req.secondary_operator, float(req.secondary_limit_pct))

        primary_name, primary_value, primary_status, primary_unit, p_evs, notes, confirmed_outcomes = _primary_for_candidate(req, cand, ds)
        for ev in p_evs:
            if ev.startswith("outcome-report"):
                # find report detail
                rep = None
                for d in cand.deliveries:
                    for r in ds.outcomes_by_delivery.get(d.delivery_id, []):
                        if r.report_id == ev:
                            rep = r
                            break
                if rep:
                    add(ev, f"Outcome report {ev} event={rep.event} stage={rep.stage} count={rep.count} reported_on={rep.reported_on} settles_on={rep.settles_on}")
                else:
                    add(ev, "Outcome report")
            elif ev.startswith("delivery_"):
                pass
            else:
                add(ev, "Evidence")

        evals.append(CandidateEval(
            candidate=cand,
            primary_name=primary_name, primary_value=primary_value, primary_status=primary_status, primary_unit=primary_unit,
            secondary_name=req.secondary_metric, secondary_value=sec_sel.value, secondary_status=sec_sel.status, secondary_unit="percent",
            secondary_operator=req.secondary_operator, secondary_limit=float(req.secondary_limit_pct), meets_limit=meets,
            cap_usd=float(cap.amount_usd), cap_blocked=cap.blocked, cap_reason=cap.reason,
            evidence_ids=p_evs, notes=notes, confirmed_outcomes=confirmed_outcomes, confirmed_spend=cand.spend_usd,
        ))

    # deterministic ranking/selection
    allocs: list[dict] = []
    remaining = round(float(req.budget_usd) + 1e-9, 2)
    ql = (req.question or "").lower()
    is_reservation = (
        "reservations are full-budget alternatives" in ql
        or "project whole qualifying outcomes" in ql
    )
    allowed_primary_statuses = {"confirmed", "projected"} if is_reservation else {"confirmed"}
    fundable = [
        e for e in evals
        if (not e.cap_blocked)
        and e.cap_usd > 0
        and e.secondary_status == "confirmed"
        and e.meets_limit is True
        and e.primary_status in allowed_primary_statuses
        and e.primary_value is not None
        and (req.objective != "net_value" or float(e.primary_value) > 0.0)
    ]
    if req.objective == "cost_per_outcome":
        fundable.sort(key=lambda e: (round(float(e.primary_value), 6), -_placement_creative_score(req.question, e.candidate.ad), -(float(e.confirmed_outcomes or 0.0)), e.candidate.scope.scope_id, e.candidate.ad.ad_id))
    elif req.objective == "max_confirmed_outcomes":
        # higher confirmed outcomes, then lower cost/outcome proxy
        def cpo(e):
            if e.confirmed_outcomes and e.confirmed_outcomes > 0:
                return e.confirmed_spend / e.confirmed_outcomes
            return float("inf")
        fundable.sort(key=lambda e: (-float(e.confirmed_outcomes or 0.0), -_placement_creative_score(req.question, e.candidate.ad), cpo(e), e.candidate.scope.scope_id, e.candidate.ad.ad_id))
    else:  # net_value
        fundable.sort(key=lambda e: (-round(float(e.primary_value), 2), -_placement_creative_score(req.question, e.candidate.ad), e.candidate.scope.scope_id, e.candidate.ad.ad_id))

    # allocate greedily by caps (reservations allow at most one full-budget alternative)
    allocated_by_key: dict[tuple[str,str], float] = {}
    for e in fundable:
        if remaining <= 0:
            break
        if is_reservation and len(allocs) >= 1:
            break
        key = (e.candidate.ad.ad_id, e.candidate.scope.scope_id)
        already = allocated_by_key.get(key, 0.0)
        room = max(0.0, e.cap_usd - already)
        amt = min(remaining, room)
        if amt <= 0:
            continue
        amt = round(amt + 1e-9, 2)
        allocs.append(allocation_obj(e.candidate.ad.ad_id, e.candidate.scope.scope_id, amt))
        allocated_by_key[key] = already + amt
        remaining = round(remaining - amt + 1e-9, 2)
        add(e.candidate.ad.ad_id, f"Allocation decision: fund {e.candidate.ad.ad_id}/{e.candidate.scope.scope_id} amount_usd={amt} under cap_usd={e.cap_usd} (primary {e.primary_status}, secondary confirmed within limit)")

    # decision metrics for all evaluated candidates
    metrics = []
    for e in evals:
        metrics.append(metric_obj(
            e.candidate.ad.ad_id, e.candidate.scope.scope_id,
            primary_metric(e.primary_name, e.primary_value, e.primary_unit, e.primary_status),
            secondary_metric(e.secondary_name, e.secondary_value, e.secondary_unit, e.secondary_status, e.secondary_operator, e.secondary_limit, e.meets_limit),
        ))

    # comparisons (scan all case scopes so comparisons on blocked scopes aren't missed)
    comparisons = []
    comp_ids = set()
    for s in bundle.scopes:
        for d in ds.deliveries_by_scope.get(s.scope_id, []):
            if (d.delivery_date or "") > req.as_of:
                continue
            for ab in ds.ab_by_delivery.get(d.delivery_id, []):
                if (ab.reported_on or "") <= req.as_of:
                    comp_ids.add(ab.comparison_id)
    for comp_id in sorted(comp_ids):
        rows = ds.ab_by_comp.get(comp_id, [])
        if not rows:
            continue
        arms = sorted({r.arm_id for r in rows})
        varied = sorted({(r.changed_element or "").strip() for r in rows if (r.changed_element or "").strip()})
        held_fixed = sorted({(r.held_fixed or "").strip() for r in rows if (r.held_fixed or "").strip()})
        blob = " ".join([(r.assignment_method or "") + " " + (r.changed_element or "") + " " + (r.held_fixed or "") for r in rows]).lower()
        contaminated = any(k in blob for k in [
            "replenished", "overlap", "unlinked roster", "replay", "session-keyed", "migrated draft ids", "recorded separately", "same active pool", "overlap cannot be cleared"
        ])
        generic = any("planned comparison changed" in (r.changed_element or "").lower() for r in rows) or any((r.changed_element or "").strip().lower() == "creative" for r in rows)
        pending_delivery = False
        for r in rows:
            d = ds.deliveries_by_id.get(r.delivery_id)
            if d and (d.delivery_date or "") > req.as_of:
                pending_delivery = True
        if contaminated or generic or pending_delivery:
            finding = f"Comparison {comp_id} is not clean causal evidence by as_of (contaminated={contaminated}, generic_element={generic}, pending_delivery={pending_delivery}); use only as context, not causal proof."
        else:
            # summarize spend/outcomes available
            parts = []
            for r in rows:
                d = ds.deliveries_by_id.get(r.delivery_id)
                if not d:
                    continue
                o_sel = select_outcome(ds.outcomes_by_delivery.get(d.delivery_id, []), req.success_event, req.as_of)
                s_sel = select_secondary(ds.secondary_by_delivery.get(d.delivery_id, []), req.secondary_metric, req.as_of)
                parts.append(f"{r.arm_id}:{r.delivery_id} spend={d.spend_usd} primary={o_sel.value if o_sel.status=='confirmed' else o_sel.status} secondary={round(s_sel.value,4) if s_sel.value is not None else s_sel.status}")
            finding = "Clean comparison by available records: " + "; ".join(parts) if parts else f"Comparison {comp_id} has no usable delivery rows by as_of."
        comparisons.append(analyzed_comparison(comp_id, arms, varied or ["unknown"], held_fixed or ["not specified"], finding))
        add(comp_id, f"Comparison {comp_id} reviewed (arms={','.join(arms)})")

    # creative recommendations
    creatives = []
    target = None
    if allocs:
        a0 = allocs[0]
        for e in evals:
            if e.candidate.ad.ad_id == a0["ad_variant_id"] and e.candidate.scope.scope_id == a0["scope"]["scope_id"]:
                target = e
                break
    if target is None and evals:
        # pick best evidence-backed candidate
        evals_sorted = sorted(evals, key=lambda e: (0 if e.primary_status=='confirmed' else 1, 0 if e.meets_limit else 1, e.candidate.scope.scope_id, e.candidate.ad.ad_id))
        target = evals_sorted[0]
    if target:
        ad = target.candidate.ad
        ref = None
        # use video segment reference when available
        for d in target.candidate.deliveries:
            segs = ds.segments_by_delivery.get(d.delivery_id, [])
            if segs:
                s0 = sorted(segs, key=lambda x:(x.segment_start_ms, x.segment_end_ms))[0]
                ref = f"segment {s0.segment_start_ms}-{s0.segment_end_ms}ms"
                add(s0.segment_report_id, f"Video segment {s0.segment_report_id} delivery={d.delivery_id} range={s0.segment_start_ms}-{s0.segment_end_ms}ms playbacks_start={s0.playbacks_at_start} playbacks_end={s0.playbacks_at_end} clicks={s0.cta_clicks}")
                break
        if ref is None and ad.media_path:
            # reference media path (existing asset) as inspection anchor
            ref = (ad.media_path.splitlines()[0].strip() if ad.media_path else None)
        change = "Retain the verified message/format and run only one isolated creative change in a follow-up test; avoid changes that break confirmed constraints."
        if req.objective == "max_confirmed_outcomes" and target.meets_limit is True:
            change = "Scale the verified creative on eligible scope and test one isolated element (headline/CTA) while preserving the secondary-metric guardrail."
        creatives.append({
            "ad_variant_id": ad.ad_id,
            "element": "primary message/creative",
            "proposed_change": change,
            **({"reference": ref} if ref else {})
        })
        add(ad.ad_id, f"Creative recommendation based on {ad.ad_id} evidence")

    # rationale
    if not evals:
        rationale = f"Case {req.case_id}: no eligible in-scope campaign deliveries with as_of evidence. Left full budget unallocated and reported no fundable confirmed metrics."
    elif allocs:
        rationale = f"Case {req.case_id} ({req.objective}, as_of {req.as_of}): allocated only to eligible scope/ad pairs with confirmed primary and confirmed secondary within limit and known caps; left remaining budget unallocated for rollout."
    else:
        reasons = []
        if any(e.notes for e in evals):
            reasons.append("unresolved/ambiguous formula or projection inputs")
        if any(e.primary_status != 'confirmed' for e in evals):
            reasons.append("primary not confirmed")
        if any(e.meets_limit is not True for e in evals):
            reasons.append("secondary limit not confirmed/pass")
        rationale = f"Case {req.case_id} ({req.objective}, as_of {req.as_of}): no allocation. Evidence was insufficient or non-compliant ({'; '.join(sorted(set(reasons))) or 'hard constraints not met'}). Unresolved values left null/unavailable; budget left unallocated."

    # candidate metadata used to build LLM choices (stripped from the CSV output)
    rank = {id(e): i for i, e in enumerate(fundable)}
    candidates_meta = []
    for e in evals:
        candidates_meta.append({
            "ad_id": e.candidate.ad.ad_id,
            "scope_id": e.candidate.scope.scope_id,
            "primary": primary_metric(e.primary_name, e.primary_value, e.primary_unit, e.primary_status),
            "secondary": secondary_metric(e.secondary_name, e.secondary_value, e.secondary_unit, e.secondary_status,
                                          e.secondary_operator, e.secondary_limit, e.meets_limit),
            "cap_usd": round(float(e.cap_usd), 2),
            "cap_blocked": bool(e.cap_blocked),
            "cap_reason": e.cap_reason,
            "fundable": e in fundable,
            "rank": rank.get(id(e)),
            "notes": list(e.notes),
            "spend_usd": round(float(e.confirmed_spend or 0.0), 2),
            "confirmed_outcomes": e.confirmed_outcomes,
            "ad_copy": (e.candidate.ad.ad_copy or "")[:240],
            "cta": e.candidate.ad.cta,
            "media_path": e.candidate.ad.media_path,
        })
    candidates_meta.sort(key=lambda c: (c["rank"] is None, c["rank"] if c["rank"] is not None else 0,
                                        c["scope_id"], c["ad_id"]))

    row = {
        "case_id": req.case_id,
        "allocations_json": allocs,
        "unallocated_budget_usd": round(remaining + 1e-9, 2),
        "decision_metrics_json": metrics,
        "creative_recommendations_json": creatives,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale,
        "_debug": {"candidates": len(evals), "fundable": len(fundable), "alloc_count": len(allocs)},
        "_candidates": candidates_meta,
    }
    return row
