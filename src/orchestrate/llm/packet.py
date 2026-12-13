"""Builds the prevalidated candidate plans and the decision packet.

Every plan here is constructed from the deterministic engine's own fundable
candidates, so the model can only choose among plans that already pass the
budget, eligibility and secondary-limit checks. The model is never asked to do
arithmetic.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

MAX_PLANS = 6
MAX_SINGLE_PLANS = 4
MAX_EVIDENCE = 22
MAX_QUESTION_CHARS = 700

EVIDENCE_PRIORITY = (
    ("case_", 0),
    ("brief:", 1),
    ("outcome-report", 2),
    ("secondary-report", 3),
    ("ad-limit", 4),
    ("scope_", 5),
    ("delivery_", 6),
    ("ab-", 7),
    ("segment", 8),
    ("ad_", 9),
)


def _hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def _plan_id(prefix: str, allocs: list[dict[str, Any]]) -> str:
    return f"{prefix}_{_hash_payload(allocs)}"


def _alloc(ad_id: str, scope_id: str, usd: float) -> dict[str, Any]:
    return {"ad_variant_id": ad_id, "scope": {"scope_id": scope_id}, "allocation_usd": round(float(usd) + 1e-9, 2)}


def _candidate_index(base: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for c in base.get("_candidates", []) or []:
        out[(str(c.get("ad_id")), str(c.get("scope_id")))] = c
    return out


def _plan_block(plan_id: str, kind: str, label: str, allocs: list[dict[str, Any]], budget: float,
                idx: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    spend = round(sum(float(a["allocation_usd"]) for a in allocs) + 1e-9, 2)
    lines = []
    for a in allocs:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        c = idx.get(key, {})
        p = c.get("primary") or {}
        s = c.get("secondary") or {}
        cap = c.get("cap_usd")
        pv = p.get("value")
        sv = s.get("value")
        parts = [
            f"{key[0]} on {key[1]}",
            f"${a['allocation_usd']:.2f} of ${float(cap):.2f} cap" if isinstance(cap, (int, float)) else f"${a['allocation_usd']:.2f}",
            f"primary {p.get('name')}={pv} ({p.get('status')})" if p else "primary unknown",
        ]
        if s:
            parts.append(f"secondary {s.get('name')}={sv}% limit {s.get('operator')}{s.get('limit')} meets={s.get('meets_limit')}")
        lines.append("; ".join(parts))
    return {
        "plan_id": plan_id,
        "kind": kind,
        "label": label,
        "allocations": allocs,
        "spend_usd": spend,
        "unallocated_usd": round(float(budget) - spend + 1e-9, 2),
        "allocated_evidence": lines,
    }


def _allocs_signature(allocs: list[dict[str, Any]]) -> str:
    norm = sorted(
        (str(a["ad_variant_id"]), str(a["scope"]["scope_id"]), round(float(a["allocation_usd"]), 2))
        for a in allocs
    )
    return json.dumps(norm)


def build_candidate_plans(base: dict[str, Any], req) -> list[dict[str, Any]]:
    """Hold + engine default rollout + single-candidate alternatives."""
    budget = float(req.budget_usd)
    idx = _candidate_index(base)
    plans: list[dict[str, Any]] = []
    plans.append({
        "plan_id": "hold",
        "kind": "hold",
        "label": "Hold: allocate nothing and leave the whole budget unallocated",
        "allocations": [],
        "spend_usd": 0.0,
        "unallocated_usd": round(budget, 2),
        "allocated_evidence": [],
    })

    det = base.get("allocations_json") or []
    if det:
        plans.append(_plan_block(_plan_id("plan_full", det), "full_rollout",
                                 "Fund every candidate the deterministic ranking supports, within caps",
                                 det, budget, idx))

    seen = {_allocs_signature(p["allocations"]) for p in plans}

    # Best-1-per-scope rollout (useful when multiple ads are fundable in the same scope
    # and the client wants only the leading variant per market instead of filling leftover room)
    ql = (req.question or "").lower()
    is_reservation = (
        "reservations are full-budget alternatives" in ql
        or "project whole qualifying outcomes" in ql
    )
    if not is_reservation:
        best_scope_allocs: list[dict[str, Any]] = []
        used_scopes: set[str] = set()
        rem = round(budget + 1e-9, 2)
        for c in base.get("_candidates", []) or []:
            if not c.get("fundable") or rem <= 0:
                continue
            sid = str(c["scope_id"])
            if sid in used_scopes:
                continue
            cap = float(c.get("cap_usd") or 0.0)
            amt = round(min(cap, rem) + 1e-9, 2)
            if amt <= 0:
                continue
            used_scopes.add(sid)
            best_scope_allocs.append(_alloc(str(c["ad_id"]), sid, amt))
            rem = round(rem - amt + 1e-9, 2)
        if len(best_scope_allocs) >= 2:
            key = _allocs_signature(best_scope_allocs)
            if key not in seen:
                seen.add(key)
                plans.append(_plan_block(
                    _plan_id("plan_scope_best", best_scope_allocs),
                    "best_per_scope",
                    "Fund only the top-ranked candidate in each eligible scope, leaving any remaining budget unallocated",
                    best_scope_allocs,
                    budget,
                    idx,
                ))

    singles = 0
    for c in base.get("_candidates", []) or []:
        if not c.get("fundable"):
            continue
        cap = float(c.get("cap_usd") or 0.0)
        if cap <= 0:
            continue
        amt = round(min(cap, budget) + 1e-9, 2)
        if amt <= 0:
            continue
        allocs = [_alloc(str(c["ad_id"]), str(c["scope_id"]), amt)]
        key = _allocs_signature(allocs)
        if key in seen:
            continue
        seen.add(key)
        label = f"Fund only {c['ad_id']} on {c['scope_id']}, leaving the rest unallocated"
        plans.append(_plan_block(_plan_id("plan_only", allocs), "single_candidate", label, allocs, budget, idx))
        singles += 1
        if singles >= MAX_SINGLE_PLANS:
            break

    return plans[:MAX_PLANS]


def _evidence_score(source_id: str) -> tuple[int, str]:
    for prefix, score in EVIDENCE_PRIORITY:
        if source_id.startswith(prefix):
            return score, source_id
    return 50, source_id


def build_decision_packet(req, base: dict[str, Any], plans: list[dict[str, Any]],
                          max_evidence: int = MAX_EVIDENCE) -> dict[str, Any]:
    used_ids: set[str] = set()
    for p in plans:
        for a in p["allocations"]:
            used_ids.add(a["ad_variant_id"])
            used_ids.add(a["scope"]["scope_id"])

    refs = [e for e in (base.get("evidence_refs_json") or []) if isinstance(e, dict) and e.get("source_id")]
    # keep every id that a candidate plan touches, then fill by priority
    must = [e for e in refs if e["source_id"] in used_ids]
    rest = [e for e in refs if e["source_id"] not in used_ids]
    rest.sort(key=lambda e: _evidence_score(e["source_id"]))
    chosen = must + rest
    seen: set[str] = set()
    evidence = []
    for e in chosen:
        sid = e["source_id"]
        if sid in seen:
            continue
        seen.add(sid)
        evidence.append({"source_id": sid, "detail": str(e.get("detail", ""))[:260]})
        if len(evidence) >= max_evidence:
            break

    allowed = sorted({e["source_id"] for e in refs} | {req.case_id})

    observed = []
    for c in (base.get("_candidates", []) or [])[:8]:
        observed.append({
            "ad_id": c.get("ad_id"),
            "scope_id": c.get("scope_id"),
            "primary": c.get("primary"),
            "secondary": c.get("secondary"),
            "cap_usd": c.get("cap_usd"),
            "cap_blocked": c.get("cap_blocked"),
            "cap_reason": c.get("cap_reason"),
            "fundable": c.get("fundable"),
            "notes": c.get("notes", []),
            "ad_copy": c.get("ad_copy"),
            "cta": c.get("cta"),
            "media_path": c.get("media_path"),
        })

    return {
        "case_id": req.case_id,
        "objective": req.objective,
        "budget_usd": float(req.budget_usd),
        "as_of": req.as_of,
        "decision_deadline": req.decision_deadline,
        "question": (req.question or "")[:MAX_QUESTION_CHARS],
        "client_goal": {
            "success_event": req.success_event,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "incentive_cost_usd": req.incentive_cost_usd,
            "outcome_value_usd": req.outcome_value_usd,
        },
        "candidate_plans": plans,
        "observed_candidates": observed,
        "evidence": evidence,
        "allowed_evidence_ids": allowed,
    }


def build_prompt(packet: dict[str, Any], repair_errors: list[dict[str, str]] | None = None,
                 previous_text: str | None = None) -> str:
    from .decision_schema import SCHEMA_TEXT

    rules = [
        "Choose exactly one plan_id from candidate_plans for selected_plan_id.",
        "Every candidate plan was already checked for budget, eligibility, caps and the secondary limit. Do not recompute or invent allocations, amounts, ids or metrics.",
        "Use action \"hold\" only when the evidence does not support funding any candidate or when a hard limit is unresolved.",
        "Use action \"test\" when a follow-up comparison is justified; then fill the experiment object. Otherwise omit it.",
        "Cite 1-8 source ids in evidence_source_ids from allowed_evidence_ids. Never cite an id that is not in that list.",
        "Base the choice only on evidence dated on or before as_of. Never rely on post-cutoff records.",
        "If the question specifies a creative placement approval requirement, pick the candidate plan whose ad_copy/media_path matches that creative requirement.",
        "Answer with a single JSON object and nothing else. No prose, no markdown, no tool calls.",
    ]
    parts = [
        "You are the decision step of a marketing budget agent.",
        "A deterministic engine already built and validated the candidate plans. Your job is to pick one and explain it.",
        "",
        "RULES:",
        *[f"{i+1}. {r}" for i, r in enumerate(rules)],
        "",
        "OUTPUT SCHEMA:",
        SCHEMA_TEXT,
        "",
        "PACKET:",
        json.dumps(packet, ensure_ascii=False, separators=(",", ":")),
    ]
    if repair_errors:
        summary = "; ".join(f"{e.get('code')}: {e.get('detail')}" for e in repair_errors[:8])
        parts += [
            "",
            "YOUR PREVIOUS REPLY WAS REJECTED BY THE SCHEMA VALIDATOR.",
            f"Errors: {summary}",
        ]
        if previous_text:
            parts.append("Previous reply (truncated): " + previous_text[:600].replace("\n", " "))
        parts.append("Reply again with a single corrected JSON object using only the schema keys.")
    return "\n".join(parts) + "\n"
