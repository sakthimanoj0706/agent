"""Reliability harness for the LLM decision layer.

Selects diverse cases programmatically from the real scored dataset, runs the
repaired decision path on each, and records whether the model call worked, the
decision validated, and whether a deterministic fallback was required.

Nothing here writes output.csv or the production trace directory.

Usage:
    python code/reliability/run_reliability.py --plan          # show selection only
    python code/reliability/run_reliability.py                 # run the slice
    python code/reliability/run_reliability.py --cases case_37 # ad hoc
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestrate.config import Config
from orchestrate.io.load_data import DataStore
from orchestrate.io.load_requests import load_requests
from orchestrate.policy.engine import evaluate_case
from orchestrate.policy.plan_validator import validate_allocations, recompute_case_candidates
from orchestrate.llm.provider import AntigravityCLIProvider, OpenCodeCLIProvider
from orchestrate.llm.decision_agent import LLMDecisionAgent
from orchestrate.llm.packet import build_candidate_plans, build_decision_packet

OUT_DIR = ROOT / "reliability"
REQUIRED_NET_VALUE = ("case_59", "case_150")

TEST_WORDS = re.compile(r"\b(a/b|test|experiment|comparison|compare|split|variant)\b", re.I)
CREATIVE_WORDS = re.compile(r"\b(creative|headline|copy|image|video|opening|thumbnail|cta|call to action|edit|reshoot|scene|logo)\b", re.I)

CATEGORIES = [
    "net_value_unresolved",
    "net_value_fundable",
    "cost_per_outcome_multi",
    "max_confirmed_outcomes_multi",
    "secondary_limit_decides",
    "secondary_unconfirmed",
    "pending_evidence",
    "proposed_experiment",
    "creative_recommendation",
    "completed_comparison",
    "no_eligible_candidates",
]


def _bases(ds: DataStore, reqs: list) -> dict[str, dict[str, Any]]:
    out = {}
    for r in reqs:
        out[r.case_id] = evaluate_case(ds, r)
    return out


def _cands(base: dict[str, Any]) -> list[dict[str, Any]]:
    return base.get("_candidates", []) or []


def select_cases(reqs: list, bases: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick one real case per decision scenario, in dataset order, deduped."""
    by_id = {r.case_id: r for r in reqs}
    picked: list[dict[str, Any]] = []
    used: set[str] = set()

    def add(category: str, case_id: str, why: str) -> bool:
        if case_id in used or case_id not in by_id:
            return False
        used.add(case_id)
        picked.append({"category": category, "case_id": case_id, "why": why})
        return True

    # 1. unresolved net value (explicitly requested examples first)
    for cid in REQUIRED_NET_VALUE:
        if cid in by_id:
            b = bases[cid]
            add("net_value_unresolved", cid,
                f"objective={by_id[cid].objective}, fundable={b['_debug']['fundable']}, "
                f"primary={_cands(b)[0]['primary']['status'] if _cands(b) else 'n/a'}")
    for r in reqs:
        if r.objective == "net_value" and bases[r.case_id]["_debug"]["fundable"] == 0:
            if add("net_value_unresolved", r.case_id,
                   "net_value with no fundable candidate; primary unresolved"):
                break

    # 2. net value with a fundable alternative
    for r in reqs:
        if r.objective == "net_value" and bases[r.case_id]["_debug"]["fundable"] >= 1:
            if add("net_value_fundable", r.case_id,
                   f"fundable={bases[r.case_id]['_debug']['fundable']}"):
                break

    # 3. cost_per_outcome with several feasible alternatives
    for r in reqs:
        if r.objective == "cost_per_outcome" and bases[r.case_id]["_debug"]["fundable"] >= 3:
            if add("cost_per_outcome_multi", r.case_id,
                   f"fundable={bases[r.case_id]['_debug']['fundable']}"):
                break

    # 4. max_confirmed_outcomes with several feasible alternatives
    for r in reqs:
        if r.objective == "max_confirmed_outcomes" and bases[r.case_id]["_debug"]["fundable"] >= 3:
            if add("max_confirmed_outcomes_multi", r.case_id,
                   f"fundable={bases[r.case_id]['_debug']['fundable']}"):
                break

    # 5. a case where the secondary limit actually rejects a candidate
    for r in reqs:
        c = _cands(bases[r.case_id])
        fails = [x for x in c if x["secondary"]["status"] == "confirmed" and x["secondary"]["meets_limit"] is False]
        passes = [x for x in c if x["secondary"]["status"] == "confirmed" and x["secondary"]["meets_limit"] is True]
        if fails and passes:
            if add("secondary_limit_decides", r.case_id,
                   f"{len(fails)} candidate(s) fail {r.secondary_metric}{r.secondary_operator}{r.secondary_limit_pct}, "
                   f"{len(passes)} pass"):
                break

    # 6. secondary evidence not confirmed (pending/unavailable) -> hold expected
    for r in reqs:
        c = _cands(bases[r.case_id])
        if c and all(x["secondary"]["status"] != "confirmed" for x in c):
            if add("secondary_unconfirmed", r.case_id,
                   f"all {len(c)} candidate secondary reports unconfirmed"):
                break

    # 7. pending primary evidence
    for r in reqs:
        c = _cands(bases[r.case_id])
        if any(x["primary"]["status"] == "pending" for x in c):
            if add("pending_evidence", r.case_id,
                   "candidate has pending primary outcome report"):
                break

    # 8. request that asks for a test / comparison
    for r in reqs:
        if TEST_WORDS.search(r.question or "") and bases[r.case_id]["_debug"]["fundable"] >= 1:
            if add("proposed_experiment", r.case_id,
                   "question asks for a comparison/test and a rollout is feasible"):
                break

    # 9. request that depends on creative details
    for r in reqs:
        if CREATIVE_WORDS.search(r.question or "") and bases[r.case_id]["_debug"]["fundable"] >= 1:
            if add("creative_recommendation", r.case_id,
                   "question references creative elements and a rollout is feasible"):
                break

    # 10. completed A/B comparison available by as_of
    for r in reqs:
        b = bases[r.case_id]
        if b.get("comparisons_json") and b["_debug"]["fundable"] >= 1:
            analyzed = [c for c in b["comparisons_json"] if c.get("status") == "analyzed"]
            if analyzed:
                if add("completed_comparison", r.case_id,
                       f"{len(analyzed)} analyzed comparison(s) by as_of"):
                    break

    # 11. hold-only case with no eligible candidates at all
    for r in reqs:
        b = bases[r.case_id]
        if b["_debug"]["candidates"] == 0:
            if add("no_eligible_candidates", r.case_id, "no eligible in-campaign candidates"):
                break

    return picked


def _deterministic_default_plan(base: dict[str, Any], plans: list[dict[str, Any]]) -> dict[str, Any]:
    det = base.get("allocations_json") or []
    key = json.dumps(det, sort_keys=True)
    for p in plans:
        if json.dumps(p["allocations"], sort_keys=True) == key:
            return p
    return plans[0]


def run_slice(case_specs: list[dict[str, Any]], ds: DataStore, reqs_by_id: dict,
              bases: dict[str, dict[str, Any]], model: str, timeout: int,
              provider_name: str = "antigravity") -> dict[str, Any]:
    if provider_name == "opencode":
        provider = OpenCodeCLIProvider(model=model, timeout=timeout)
    else:
        provider = AntigravityCLIProvider(model=model, timeout=timeout)
    exe = provider.resolve()
    agent = LLMDecisionAgent(provider)

    from orchestrate.runner import _process_case

    results = []
    for spec in case_specs:
        cid = spec["case_id"]
        req = reqs_by_id[cid]
        started = time.time()
        row, trace = _process_case(ds, req, agent, True)
        elapsed = round(time.time() - started, 1)

        base = bases[cid]
        plans = build_candidate_plans(base, req)
        packet = build_decision_packet(req, base, plans)
        default_plan = _deterministic_default_plan(base, plans)
        llm = trace.get("llm") or {}
        decision = llm.get("decision") or {}
        chosen_id = trace["selected_plan_id"]
        chosen_plan = next(p for p in plans if p["plan_id"] == chosen_id)

        independent = validate_allocations(ds, req, chosen_plan["allocations"], float(req.budget_usd))
        recandidates = recompute_case_candidates(ds, req)
        fundable_alt = [c for c in recandidates if c["fundable"]]
        alt_plans = [p for p in plans if p["kind"] != "hold"]

        attempts = llm.get("attempts") or []
        provider_ok = any(a.get("provider_ok") for a in attempts)
        struct_ok = llm.get("status") == "ok" and bool(decision)
        evidence_ids = decision.get("evidence_source_ids") or decision.get("evidence_ids") or []
        action_val = decision.get("action") or decision.get("decision")
        reasoning_val = decision.get("reasoning") or decision.get("rationale")
        allowed = set(packet["allowed_evidence_ids"])
        evidence_all_allowed = all(e in allowed for e in evidence_ids)

        results.append({
            "category": spec["category"],
            "why_selected": spec["why"],
            "case_id": cid,
            "objective": req.objective,
            "budget_usd": req.budget_usd,
            "elapsed_s": elapsed,
            "prompt_chars": attempts[0]["prompt_chars"] if attempts else 0,
            "executable": exe,
            "llm_call_ok": provider_ok,
            "llm_status": llm.get("status"),
            "attempts": llm.get("attempt_count", 0),
            "valid_structured_decision": struct_ok,
            "decision": action_val,
            "selected_plan_id": chosen_id,
            "selected_plan_kind": chosen_plan["kind"],
            "selected_plan_spend_usd": chosen_plan["spend_usd"],
            "selected_allocations": chosen_plan["allocations"],
            "deterministic_validator_passed": bool(independent["ok"]),
            "deterministic_validator_issues": independent["issues"],
            "fallback_used": trace["fallback_used"],
            "fallback_reason": trace["fallback_reason"],
            "decision_source": trace["decision_source"],
            "tokens": llm.get("usage"),
            "evidence_ids": evidence_ids,
            "evidence_all_allowed": evidence_all_allowed,
            "rationale": reasoning_val,
            "creative_element": decision.get("creative_element"),
            "creative_change": decision.get("creative_change"),
            "experiment": decision.get("experiment"),
            "validation_errors": llm.get("validation_errors") or [],
            "attempt_texts": [a.get("text", "")[:1200] for a in attempts],
            "provider_errors": [a.get("provider_error") for a in attempts if a.get("provider_error")],
            "alternatives_available": len(alt_plans),
            "fundable_candidates_recomputed": len(fundable_alt),
            "default_plan_id": default_plan["plan_id"],
            "chosen_differs_from_default": chosen_id != default_plan["plan_id"],
            "evidence_refs_sent": len(packet["evidence"]),
            "allowed_evidence_count": len(packet["allowed_evidence_ids"]),
            "output_allocations": row["allocations_json"],
            "output_unallocated_budget_usd": row["unallocated_budget_usd"],
        })
        print(f"[{spec['category']}] {cid}: status={llm.get('status')} decision={action_val} "
              f"plan={chosen_id} validator={'PASS' if independent['ok'] else 'FAIL'} "
              f"fallback={trace['fallback_used']} attempts={llm.get('attempt_count')} {elapsed}s")

    return {"model": model, "executable": exe, "cases": results}


def influence_proof(result: dict[str, Any], bases: dict[str, dict[str, Any]], ds: DataStore,
                    reqs_by_id: dict) -> Optional[dict[str, Any]]:
    """Find a case where the model really chose among feasible alternatives."""
    ranked = sorted(
        result["cases"],
        key=lambda r: (not (r["valid_structured_decision"] and r["deterministic_validator_passed"]
                            and r["decision_source"] == "llm"
                            and r["alternatives_available"] >= 2
                            and r["chosen_differs_from_default"]),
                       -r["alternatives_available"]),
    )
    for r in ranked:
        if not (r["valid_structured_decision"] and r["deterministic_validator_passed"]):
            continue
        if r["decision_source"] != "llm" or r["alternatives_available"] < 2:
            continue
        if not r["chosen_differs_from_default"]:
            continue
        req = reqs_by_id[r["case_id"]]
        base = bases[r["case_id"]]
        plans = build_candidate_plans(base, req)
        packet = build_decision_packet(req, base, plans)
        chosen = next(p for p in plans if p["plan_id"] == r["selected_plan_id"])
        default = next(p for p in plans if p["plan_id"] == r["default_plan_id"])
        evidence = [e for e in packet["evidence"] if e["source_id"] in set(r["evidence_ids"])]
        return {
            "case_id": r["case_id"],
            "objective": r["objective"],
            "alternative_plan_count": r["alternatives_available"],
            "all_candidate_plans": [
                {"plan_id": p["plan_id"], "kind": p["kind"], "label": p["label"], "spend_usd": p["spend_usd"]}
                for p in plans
            ],
            "deterministic_default_plan": {"plan_id": default["plan_id"], "kind": default["kind"],
                                           "spend_usd": default["spend_usd"]},
            "llm_selected_plan": {"plan_id": chosen["plan_id"], "kind": chosen["kind"],
                                  "spend_usd": chosen["spend_usd"], "allocations": chosen["allocations"]},
            "model_rationale": r["rationale"],
            "cited_evidence": evidence,
            "validator_passed": r["deterministic_validator_passed"],
            "recomputed_candidates": [
                {k: c[k] for k in ("ad_id", "scope_id", "fundable", "cap_usd", "outcomes",
                                   "secondary_value", "secondary_meets_limit")}
                for c in recompute_case_candidates(ds, req)
            ],
        }
    return None


def write_report(payload: dict[str, Any], path: Path) -> None:
    cases = payload["cases"]
    lines = ["# LLM reliability slice", "",
             f"- Model: `{payload['model']}`",
             f"- Executable: `{payload['executable']}`",
             f"- Cases: {len(cases)}",
             f"- Model calls: {sum(c['attempts'] for c in cases)}",
             f"- Cases with a validated LLM decision: {sum(1 for c in cases if c['decision_source'] == 'llm')}",
             f"- Cases needing fallback: {sum(1 for c in cases if c['fallback_used'])}",
             f"- Deterministic validator failures: {sum(1 for c in cases if not c['deterministic_validator_passed'])}",
             f"- Scenarios with no matching case in the dataset: {', '.join(payload.get('selection_gaps') or []) or 'none'}",
             "", "## Per-case results", "",
             "| case | scenario | LLM call | Valid schema | Decision | Plan validated | Fallback | Tokens in/out | Cost |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        t = c.get("tokens") or {}
        lines.append(
            f"| {c['case_id']} | {c['category']} | {'yes' if c['llm_call_ok'] else 'no'} | "
            f"{'yes' if c['valid_structured_decision'] else 'no'} | {c['decision'] or '-'} | "
            f"{'yes' if c['deterministic_validator_passed'] else 'no'} | "
            f"{('yes (' + str(c['fallback_reason']) + ')') if c['fallback_used'] else 'no'} | "
            f"{t.get('input_tokens', 0)}/{t.get('output_tokens', 0)} | {t.get('cost', 0)} |"
        )
    lines += ["", "## Details", ""]
    for c in cases:
        lines += [
            f"### {c['case_id']} — {c['category']}",
            "",
            f"- Why selected: {c['why_selected']}",
            f"- Decision: {c['decision']} · plan `{c['selected_plan_id']}` ({c['selected_plan_kind']}, "
            f"${c['selected_plan_spend_usd']})",
            f"- Candidate plans offered: {c['alternatives_available']} feasible + hold",
            f"- Differs from deterministic default: {c['chosen_differs_from_default']}",
            f"- Evidence cited: {', '.join(c['evidence_ids']) or '(none)'}",
            f"- Rationale: {c['rationale'] or '(none)'}",
            f"- Attempts: {c['attempts']} · tokens {json.dumps(c.get('tokens'))}",
            "",
        ]
    if payload.get("influence_proof"):
        p = payload["influence_proof"]
        lines += ["## LLM influence proof", "",
                  f"- Case: `{p['case_id']}` (objective `{p['objective']}`)",
                  f"- Candidate plans: {len(p['all_candidate_plans'])}",
                  f"- Deterministic default: `{p['deterministic_default_plan']['plan_id']}` "
                  f"(${p['deterministic_default_plan']['spend_usd']})",
                  f"- Model selected: `{p['llm_selected_plan']['plan_id']}` "
                  f"(${p['llm_selected_plan']['spend_usd']})",
                  f"- Independent validator passed: {p['validator_passed']}",
                  f"- Model rationale: {p['model_rationale']}",
                  "- Cited evidence: " + "; ".join(f"{e['source_id']} — {e['detail']}" for e in p["cited_evidence"]),
                  ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="only print the selected cases")
    ap.add_argument("--cases", default=None, help="comma-separated case ids to run instead of selection")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    cfg = Config.from_env(ROOT)
    provider_name = (args.provider or cfg.llm_provider).lower()
    model = args.model or cfg.llm_model
    ds = DataStore(cfg.dataset_dir)
    reqs = load_requests(cfg.requests_csv)
    reqs_by_id = {r.case_id: r for r in reqs}
    bases = _bases(ds, reqs)

    if args.cases:
        specs = [{"category": "manual", "case_id": c.strip(), "why": "requested on the command line"}
                 for c in args.cases.split(",") if c.strip()]
    else:
        specs = select_cases(reqs, bases)

    print(f"selected {len(specs)} cases:")
    for s in specs:
        print(f"  {s['case_id']:10s} {s['category']:28s} {s['why']}")
    if args.plan:
        return

    payload = run_slice(specs, ds, reqs_by_id, bases, model, args.timeout, provider_name=provider_name)
    payload["influence_proof"] = influence_proof(payload, bases, ds, reqs_by_id)
    payload["selection"] = specs
    payload["selection_gaps"] = [c for c in CATEGORIES if c not in {s["category"] for s in specs}]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(payload, OUT_DIR / "REPORT.md")

    print("\nsummary:")
    print(f"  calls={sum(c['attempts'] for c in payload['cases'])}")
    print(f"  accepted={sum(1 for c in payload['cases'] if c['decision_source'] == 'llm')}")
    print(f"  fallbacks={sum(1 for c in payload['cases'] if c['fallback_used'])}")
    print(f"  validator_failures={sum(1 for c in payload['cases'] if not c['deterministic_validator_passed'])}")
    print(f"  influence_proof={payload['influence_proof']['case_id'] if payload['influence_proof'] else None}")
    print(f"  report -> {OUT_DIR / 'REPORT.md'}")


if __name__ == "__main__":
    main()
