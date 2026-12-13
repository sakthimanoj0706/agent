from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from .config import Config
from .io.load_requests import load_requests
from .io.load_data import DataStore
from .io.write_output import write_output
from .policy.engine import evaluate_case
from .policy.plan_validator import validate_allocations
from .llm.provider import AntigravityCLIProvider, OpenCodeCLIProvider, check_antigravity_quota
from .llm.decision_agent import LLMDecisionAgent
from .llm.decision_schema import parse_decision_text, validate_decision
from .llm.packet import _allocs_signature, build_candidate_plans, build_decision_packet
from .trace.logger import TraceLogger

CONTRACT_KEYS = ["allocations_json", "decision_metrics_json", "creative_recommendations_json",
                 "comparisons_json", "evidence_refs_json"]

_TEST_CUES = re.compile(r"\b(propose|future test|a/b|ab test|follow-up test|next test|comparison|compare|can we credit)\b", re.I)
_CREATIVE_CUES = re.compile(r"(placement approval requires|\bopening\b|\btimestamp\b|\bheadline\b|\bcopy\b|\bcreative\b|\bvideo\b|\bimage\b)", re.I)
_QUOTA_ERR_CUES = ("quota", "rate limit", "rate_limit", "limit reached", "429", "resource_exhausted")


def triage_cases(reqs: list, bases: dict[str, dict[str, Any]], plans_map: dict[str, list[dict[str, Any]]],
                 reused_ids: set[str] | None = None) -> tuple[list[str], dict[str, Any]]:
    """Deterministically rank cases that materially benefit from LLM selection."""
    reused = reused_ids or set()
    zero_f = one_f = multi_f = 0
    scored: list[tuple[int, int, str]] = []
    for req in reqs:
        plans = plans_map[req.case_id]
        base = bases[req.case_id]
        non_hold = [p for p in plans if p["kind"] != "hold"]
        sigs = {_allocs_signature(p["allocations"]) for p in non_hold}
        n_feas = len(non_hold)
        if n_feas == 0:
            zero_f += 1
            continue
        if n_feas == 1 or len(sigs) < 2:
            one_f += 1
            continue
        multi_f += 1
        if req.case_id in reused:
            continue
        kinds = {p["kind"] for p in non_hold}
        score = 0
        if "best_per_scope" in kinds and "full_rollout" in kinds:
            score += 5
        if _TEST_CUES.search(req.question or ""):
            score += 4
        if _CREATIVE_CUES.search(req.question or ""):
            score += 3
        if base.get("comparisons_json"):
            score += 3
        cands = base.get("_candidates", []) or []
        if any(c["primary"]["status"] == "pending" or c["secondary"]["status"] == "pending" for c in cands):
            score += 1
        scored.append((score, n_feas, req.case_id))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
    return [x[2] for x in scored], {
        "total": len(reqs),
        "zero_feasible": zero_f,
        "one_feasible": one_f,
        "multi_feasible": multi_f,
        "eligible_for_new_llm": len(scored),
    }


def _load_reused_slice(slice_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    if not slice_path or not slice_path.exists():
        return {}
    try:
        payload = json.loads(slice_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for c in payload.get("cases") or []:
            if isinstance(c, dict) and c.get("case_id"):
                out[str(c["case_id"])] = c
        return out
    except Exception:
        return {}


def _verify_reused_case(entry: dict[str, Any], req, base: dict[str, Any],
                        plans: list[dict[str, Any]], ds: DataStore) -> Optional[dict[str, Any]]:
    """Reuse an earlier slice decision only if it still validates against current plans/contract."""
    if not entry.get("valid_structured_decision") or entry.get("decision_source") != "llm":
        return None
    texts = entry.get("attempt_texts") or []
    if not texts:
        return None
    parsed = parse_decision_text(texts[-1])
    if parsed.obj is None:
        return None
    dec = parsed.obj
    plan_ids = {str(p["plan_id"]) for p in plans}
    pkt = build_decision_packet(req, base, plans)
    allowed_ids = set(pkt.get("allowed_evidence_ids") or [])
    if validate_decision(dec, plan_ids, "hold", allowed_ids, req.case_id):
        return None
    chosen = next((p for p in plans if p["plan_id"] == dec["selected_plan_id"]), None)
    if chosen is None:
        return None
    val = validate_allocations(ds, req, chosen["allocations"], float(req.budget_usd))
    if not val["ok"]:
        return None
    usage = dict(entry.get("tokens") or {})
    return {
        "status": "ok",
        "ok": True,
        "provider": "antigravity-cli" if "agy" in str(entry.get("executable", "")).lower() else "opencode-cli",
        "model": entry.get("model") or "gemini-4-hydrogen-low",
        "decision": dec,
        "attempts": [{"attempt": entry.get("attempts", 1), "reused_from_slice": True, "usage": usage,
                      "executable": entry.get("executable", ""), "text": texts[-1]}],
        "attempt_count": int(entry.get("attempts", 1) or 1),
        "validation_errors": [],
        "usage": usage,
        "executable": entry.get("executable", ""),
        "reused_from_slice": True,
    }


def _apply_llm_decision(base: dict[str, Any], req, decision: dict[str, Any], chosen_allocs: list[dict[str, Any]]) -> None:
    """Apply validated model fields only. Allocations come from the chosen plan."""
    alloc_ad_ids = {a.get("ad_variant_id") for a in chosen_allocs}

    element = decision.get("creative_element")
    change = decision.get("creative_change")
    if isinstance(element, str) and isinstance(change, str) and element.strip() and change.strip():
        target_ad = next((a for a in chosen_allocs), None)
        target_ad_id = target_ad.get("ad_variant_id") if target_ad else None
        updated = False
        for c in base.get("creative_recommendations_json", []):
            if not isinstance(c, dict):
                continue
            if target_ad_id is None or c.get("ad_variant_id") == target_ad_id:
                c["element"] = element.strip()[:120]
                c["proposed_change"] = change.strip()[:300]
                updated = True
                break
        if not updated and target_ad_id:
            base.setdefault("creative_recommendations_json", []).append({
                "ad_variant_id": target_ad_id,
                "element": element.strip()[:120],
                "proposed_change": change.strip()[:300],
            })

    if decision.get("action") == "test":
        exp = decision.get("experiment") or {}
        allocated_ad = next((a.get("ad_variant_id") for a in chosen_allocs
                             if a.get("ad_variant_id") in alloc_ad_ids), None)
        arms = [allocated_ad, f"variant of {allocated_ad}"] if allocated_ad else ["current creative", "variant"]
        base.setdefault("comparisons_json", []).append({
            "status": "proposed",
            "comparison_id": None,
            "arms": arms,
            "varied": [str(exp.get("change", ""))[:300]],
            "held_fixed": [str(exp.get("held_fixed", ""))[:300]],
            "decision_rule": (
                f"Primary: {str(exp.get('primary_rule', ''))[:200]}; "
                f"Secondary: {str(exp.get('secondary_rule', ''))[:200]}"
            ),
        })


def _process_case(ds: DataStore, req, agent: Optional[LLMDecisionAgent],
                  llm_enabled: bool, base: Optional[dict[str, Any]] = None,
                  plans: Optional[list[dict[str, Any]]] = None,
                  reused_llm_result: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    if base is None:
        base = evaluate_case(ds, req)
    if plans is None:
        plans = build_candidate_plans(base, req)
    plan_by_id = {p["plan_id"]: p for p in plans}

    llm_result: Optional[dict[str, Any]] = None
    llm_validation: Optional[dict[str, Any]] = None
    fallback_used = False
    fallback_reason: Optional[str] = None
    decision_source = "deterministic"
    chosen_plan: Optional[dict[str, Any]] = None
    llm_case_usage: dict[str, Any] = {}
    reused_flag = False

    if reused_llm_result is not None:
        llm_result = reused_llm_result
        reused_flag = True
    elif llm_enabled and agent is not None:
        packet = build_decision_packet(req, base, plans)
        llm_result = agent.choose(packet)

    if llm_result is not None:
        llm_case_usage = dict(llm_result.get("usage") or {})
        decision = llm_result.get("decision")

        if llm_result.get("ok") and isinstance(decision, dict):
            plan = plan_by_id.get(str(decision.get("selected_plan_id")))
            if plan is None:
                fallback_used = True
                fallback_reason = "selected_plan_id_not_in_candidate_plans"
                decision_source = "fallback"
            else:
                llm_validation = validate_allocations(ds, req, plan["allocations"], float(req.budget_usd))
                if llm_validation["ok"]:
                    chosen_plan = plan
                    decision_source = "llm"
                else:
                    fallback_used = True
                    fallback_reason = "deterministic_plan_validation_failed"
                    decision_source = "fallback"
        else:
            fallback_used = True
            decision_source = "fallback"
            status = llm_result.get("status")
            fallback_reason = {
                "invalid_schema": "invalid_decision_schema",
                "timeout": "provider_timeout",
                "provider_error": "provider_error",
            }.get(status, f"llm_{status}")

        base["rationale"] = base.get("rationale", "")
        if decision_source == "llm" and isinstance(decision, dict):
            reasoning = str(decision.get("reasoning", "")).strip()
            if chosen_plan and _allocs_signature(chosen_plan["allocations"]) != _allocs_signature(base.get("allocations_json", [])):
                base["rationale"] = f"Case {req.case_id} ({req.objective}, as_of {req.as_of}): {reasoning}"[:2000]
            else:
                base["rationale"] = (base["rationale"] + " LLM_decision: " + reasoning)[:2000]
            _apply_llm_decision(base, req, decision, chosen_plan["allocations"] if chosen_plan else [])
        else:
            base["rationale"] = (
                base["rationale"]
                + f" LLM decision unavailable ({fallback_reason}); deterministic fallback used."
            )[:2000]

    if chosen_plan is None:
        det_allocs = base.get("allocations_json", [])
        det_plan = next((p for p in plans
                         if _allocs_signature(p["allocations"]) == _allocs_signature(det_allocs)), None)
        if det_plan is None:
            det_plan = next((p for p in plans if p["kind"] == "full_rollout"), None) or plans[0]
        chosen_plan = det_plan

    det_check = validate_allocations(ds, req, chosen_plan["allocations"], float(req.budget_usd))
    if not det_check["ok"] and chosen_plan["allocations"]:
        # last-resort guard: never emit an allocation set that fails the second validator
        chosen_plan = plans[0]
        det_check = validate_allocations(ds, req, chosen_plan["allocations"], float(req.budget_usd))
        decision_source = "fallback"
        fallback_used = True
        fallback_reason = (fallback_reason + ";final_guard_reset_to_hold") if fallback_reason else "final_guard_reset_to_hold"
        base["rationale"] = (base.get("rationale", "") + " Deterministic guard: invalid allocation set reset to hold.")[:2000]

    base["allocations_json"] = chosen_plan["allocations"]
    alloc_sum = round(sum(float(a.get("allocation_usd", 0) or 0) for a in base["allocations_json"]) + 1e-9, 2)
    base["unallocated_budget_usd"] = round(float(req.budget_usd) - alloc_sum + 1e-9, 2)

    for k in CONTRACT_KEYS:
        if not isinstance(base.get(k), list):
            base[k] = []
    if not any(e.get("source_id") == req.case_id for e in base["evidence_refs_json"] if isinstance(e, dict)):
        base["evidence_refs_json"].insert(0, {"source_id": req.case_id, "detail": f"Request {req.case_id} evidence basis"})

    trace = {
        "case_id": req.case_id,
        "request": req.__dict__,
        "candidate_plans": plans,
        "selected_plan_id": chosen_plan["plan_id"],
        "selected_plan_kind": chosen_plan["kind"],
        "decision_source": decision_source,
        "reused_from_slice": reused_flag,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "llm": llm_result,
        "llm_plan_validation": llm_validation,
        "deterministic_validation": det_check,
        "deterministic_debug": base.get("_debug"),
        "usage": llm_case_usage,
        "output": {k: v for k, v in base.items() if not k.startswith("_")},
    }
    return {k: v for k, v in base.items() if not k.startswith("_")}, trace


def _has_quota_or_rate_error(llm_result: Optional[dict[str, Any]]) -> bool:
    if not llm_result:
        return False
    for a in llm_result.get("attempts") or []:
        blob = f"{a.get('provider_error') or ''} {a.get('stderr_tail') or ''}".lower()
        if any(k in blob for k in _QUOTA_ERR_CUES):
            return True
    return False


def run_all(config: Config, limit: int | None = None, case_ids: list[str] | None = None,
            output_csv: Path | None = None, traces_dir: Path | None = None,
            llm_enabled: bool | None = None, llm_policy: str | None = None,
            max_new_llm_calls: int | None = None, reuse_slice: Path | None = None,
            quota_stop_pct: float | None = None,
            selected_cases_override: list[str] | None = None) -> dict[str, Any]:
    ds = DataStore(config.dataset_dir)
    reqs = load_requests(config.requests_csv)
    if case_ids:
        wanted = set(case_ids)
        reqs = [r for r in reqs if r.case_id in wanted]
    if limit:
        reqs = reqs[:limit]

    policy = (llm_policy or config.llm_policy or "selective").lower()
    enabled = (config.llm_enabled if llm_enabled is None else llm_enabled) and policy != "off"
    max_new = config.max_new_llm_calls if max_new_llm_calls is None else max_new_llm_calls
    stop_pct = config.quota_stop_pct if quota_stop_pct is None else quota_stop_pct

    provider: Optional[AntigravityCLIProvider | OpenCodeCLIProvider] = None
    agent: Optional[LLMDecisionAgent] = None
    provider_error: Optional[str] = None
    if enabled:
        try:
            if config.llm_provider == "opencode":
                provider = OpenCodeCLIProvider(model=config.llm_model, timeout=config.llm_timeout)
            else:
                provider = AntigravityCLIProvider(model=config.llm_model, timeout=config.llm_timeout)
            provider.resolve()
            agent = LLMDecisionAgent(provider)
        except Exception as e:  # noqa: BLE001
            provider_error = f"{type(e).__name__}: {e}"
            agent = None

    logger = TraceLogger(
        traces_dir or config.traces_dir,
        provider_name=getattr(provider, "provider_name", config.llm_provider),
    )
    out_csv = Path(output_csv) if output_csv else config.output_csv

    bases: dict[str, dict[str, Any]] = {}
    plans_map: dict[str, list[dict[str, Any]]] = {}
    for req in reqs:
        b = evaluate_case(ds, req)
        bases[req.case_id] = b
        plans_map[req.case_id] = build_candidate_plans(b, req)

    slice_raw = _load_reused_slice(reuse_slice)
    reused_results: dict[str, dict[str, Any]] = {}
    if enabled and slice_raw:
        for req in reqs:
            entry = slice_raw.get(req.case_id)
            if entry:
                verified = _verify_reused_case(entry, req, bases[req.case_id], plans_map[req.case_id], ds)
                if verified is not None:
                    reused_results[req.case_id] = verified

    ranked_candidates, triage_summary = triage_cases(reqs, bases, plans_map, set(reused_results.keys()))
    if not enabled or agent is None:
        new_target_set: set[str] = set()
    elif policy == "all":
        new_target_set = {r.case_id for r in reqs if r.case_id not in reused_results}
    else:
        if selected_cases_override is not None:
            cand_set = set(ranked_candidates)
            ordered = [c for c in selected_cases_override if c in cand_set and c not in reused_results]
        else:
            ordered = ranked_candidates
        new_target_set = set(ordered[: max(0, max_new)])

    stop_new_calls = False
    if new_target_set and isinstance(provider, AntigravityCLIProvider):
        q0 = check_antigravity_quota(provider.last_executable or provider.resolve())
        logger.quota_checks.append({"after_new_calls": 0, **q0})
        if q0.get("ok") and q0.get("remaining_pct") is not None and q0["remaining_pct"] <= stop_pct:
            stop_new_calls = True
            logger.quota_stop_reason = f"initial_quota_below_{stop_pct}pct ({q0['remaining_pct']}%)"

    rows_out = []
    llm_ok = llm_fallback = llm_calls = new_calls_done = 0
    for req in reqs:
        cid = req.case_id
        reused = reused_results.get(cid)
        call_llm = (cid in new_target_set) and (not stop_new_calls) and (agent is not None)
        row, trace = _process_case(
            ds, req, agent, call_llm,
            base=bases[cid], plans=plans_map[cid], reused_llm_result=reused,
        )
        logger.record_decision_source(trace["decision_source"])
        if trace.get("llm"):
            att = int(trace["llm"].get("attempt_count", 0) or 0)
            llm_calls += att
            if not trace.get("reused_from_slice"):
                new_calls_done += 1
            if trace["decision_source"] == "llm":
                llm_ok += 1
            elif trace["fallback_used"]:
                llm_fallback += 1
            logger.add_usage({
                "case_id": cid,
                "provider": (trace.get("llm") or {}).get("provider") or getattr(provider, "provider_name", ""),
                "model": (trace.get("llm") or {}).get("model") or config.llm_model,
                "status": (trace.get("llm") or {}).get("status"),
                "attempts": att,
                "reused_from_slice": bool(trace.get("reused_from_slice")),
                "fallback_used": trace["fallback_used"],
                "fallback_reason": trace["fallback_reason"],
                "decision_source": trace["decision_source"],
                **(trace.get("usage") or {}),
            })
            if call_llm:
                if _has_quota_or_rate_error(trace.get("llm")):
                    stop_new_calls = True
                    logger.quota_stop_reason = f"provider_quota_or_rate_error_on_{cid}"
                elif trace["fallback_used"]:
                    stop_new_calls = True
                    logger.quota_stop_reason = f"structured_output_failure_on_{cid}"
                elif isinstance(provider, AntigravityCLIProvider) and new_calls_done % 2 == 0:
                    q_now = check_antigravity_quota(provider.last_executable or provider.resolve())
                    logger.quota_checks.append({"after_new_calls": new_calls_done, **q_now})
                    if q_now.get("ok") and q_now.get("remaining_pct") is not None and q_now["remaining_pct"] <= stop_pct:
                        stop_new_calls = True
                        logger.quota_stop_reason = f"quota_reached_{q_now['remaining_pct']}pct_le_{stop_pct}pct"

        logger.write_case(cid, trace)
        rows_out.append(row)

    if new_calls_done > 0 and isinstance(provider, AntigravityCLIProvider) and (not logger.quota_checks or logger.quota_checks[-1].get("after_new_calls") != new_calls_done):
        qf = check_antigravity_quota(provider.last_executable or provider.resolve())
        logger.quota_checks.append({"after_new_calls": new_calls_done, **qf})

    write_output(out_csv, rows_out)
    usage = logger.usage_summary()
    usage["provider_error"] = provider_error
    summary = {
        "cases": len(rows_out),
        "llm_enabled": enabled and (agent is not None or bool(reused_results)),
        "llm_policy": policy,
        "triage": triage_summary,
        "llm_model_calls": llm_calls,
        "llm_new_cases_called": new_calls_done,
        "llm_reused_cases": len(reused_results),
        "llm_accepted": llm_ok,
        "llm_fallbacks": llm_fallback,
        "decision_counts": dict(logger.decision_counts),
        "output_csv": str(out_csv),
        "traces_dir": str(logger.traces_dir),
        "usage": usage,
    }
    logger.traces_dir.mkdir(parents=True, exist_ok=True)
    (logger.traces_dir / "usage_summary.json").write_text(
        json.dumps(usage, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
