"""Deterministic self-tests for strict decision validation and plan checking.

No model calls. Run: python code/reliability/self_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from orchestrate.config import Config
from orchestrate.io.load_data import DataStore
from orchestrate.io.load_requests import load_requests
from orchestrate.policy.engine import evaluate_case
from orchestrate.policy.plan_validator import validate_allocations
from orchestrate.llm.decision_schema import parse_decision_text, validate_decision

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))


PLAN_IDS = {"hold", "plan_full_abc12345", "plan_only_def67890"}
ALLOWED = {"case_1", "delivery_1", "secondary-report_1", "scope_1"}


def good(**over) -> dict:
    obj = {
        "case_id": "case_1",
        "selected_plan_id": "plan_full_abc12345",
        "action": "fund",
        "evidence_source_ids": ["delivery_1", "secondary-report_1"],
        "reasoning": "Lowest confirmed cost per outcome with the secondary rate inside the limit.",
    }
    obj.update(over)
    return obj


def expect_valid(name: str, obj: dict) -> None:
    errs = validate_decision(obj, PLAN_IDS, "hold", ALLOWED, "case_1")
    check(name, not errs, json.dumps(errs)[:200])


def expect_invalid(name: str, obj: dict, code: str) -> None:
    errs = validate_decision(obj, PLAN_IDS, "hold", ALLOWED, "case_1")
    codes = {e["code"] for e in errs}
    check(name, code in codes, f"got {sorted(codes)}")


# ---- parsing ---------------------------------------------------------------
p = parse_decision_text(json.dumps(good()))
check("parse_strict_json", p.obj is not None and p.extraction == "strict", str(p))

p = parse_decision_text("```json\n" + json.dumps(good()) + "\n```")
check("parse_fenced_json", p.obj is not None, str(p))

p = parse_decision_text("Here is my answer:\n" + json.dumps(good()) + "\nHope that helps.")
check("parse_brace_scan_prose", p.obj is not None and p.extraction == "brace_scan", str(p))

p = parse_decision_text("I would fund plan_full_abc12345 because it is best.")
check("parse_rejects_prose_only", p.obj is None, str(p))

p = parse_decision_text("")
check("parse_rejects_empty", p.obj is None and p.parse_error == "empty_response", str(p))

# ---- schema ----------------------------------------------------------------
expect_valid("schema_valid_fund", good())
expect_valid("schema_valid_hold", good(action="hold", selected_plan_id="hold", evidence_source_ids=["case_1"]))
expect_valid("schema_valid_test", good(action="test", experiment={
    "change": "Open with the product demo in the first 3s",
    "held_fixed": "Same audience, placement and offer",
    "primary_rule": "Fund only if cost per outcome stays at or below the current confirmed level",
    "secondary_rule": "Revert if the return rate goes above the client limit",
}))
expect_invalid("schema_reject_unknown_key", good(bonus="x"), "unknown_keys")
expect_invalid("schema_reject_missing_evidence", {k: v for k, v in good().items() if k != "evidence_source_ids"}, "missing_keys")
expect_invalid("schema_reject_invented_plan", good(selected_plan_id="plan_ffffffff"), "plan_not_candidate")
expect_invalid("schema_reject_unknown_evidence", good(evidence_source_ids=["delivery_999"]), "evidence_id_not_allowed")
expect_invalid("schema_reject_bad_decision", good(action="maybe"), "invalid_action")
expect_invalid("schema_reject_empty_rationale", good(reasoning="   "), "reasoning_missing")
expect_invalid("schema_reject_hold_with_fund_plan", good(action="hold"), "hold_plan_mismatch")
expect_invalid("schema_reject_fund_with_hold_plan", good(selected_plan_id="hold"), "fund_chose_hold_plan")
expect_invalid("schema_reject_test_without_experiment", good(action="test"), "experiment_required")
expect_invalid("schema_reject_experiment_on_fund", good(experiment={
    "change": "a", "held_fixed": "b", "primary_rule": "c", "secondary_rule": "d"}), "experiment_not_allowed")
expect_invalid("schema_reject_wrong_case", good(case_id="case_999"), "case_id_mismatch")
expect_invalid("schema_reject_too_many_evidence", good(evidence_source_ids=["delivery_1"] * 9), "too_many_evidence_ids")

# ---- plan validator on a real case (optional when dataset is present) ----
cfg = Config.from_env(ROOT)
if cfg.requests_csv.exists():
    ds = DataStore(cfg.dataset_dir)
    reqs = {r.case_id: r for r in load_requests(cfg.requests_csv)}
    case = next((cid for cid in ("case_37", "case_38", "case_41", "case_50") if cid in reqs), None)
    check("real_case_available", case is not None, str(case))
    if case:
        req = reqs[case]
        base = evaluate_case(ds, req)
        allocs = base["allocations_json"]
        res = validate_allocations(ds, req, allocs, float(req.budget_usd))
        check("plan_validator_accepts_engine_plan", res["ok"], json.dumps(res["issues"])[:300])

        bad_amount = [dict(a, allocation_usd=float(a["allocation_usd"]) * 100) for a in allocs]
        res = validate_allocations(ds, req, bad_amount, float(req.budget_usd))
        check("plan_validator_rejects_cap_breach", not res["ok"], json.dumps(res["issues"])[:300])

        if len(allocs) >= 2:
            res = validate_allocations(ds, req, [allocs[0], allocs[0]], float(req.budget_usd))
            check("plan_validator_rejects_duplicate", not res["ok"], json.dumps(res["issues"])[:300])

        res = validate_allocations(ds, req, allocs, float(req.budget_usd) / 10.0)
        check("plan_validator_rejects_budget_breach", not res["ok"], json.dumps(res["issues"])[:300])

        res = validate_allocations(ds, req, [{"ad_variant_id": "ad_999", "scope": {"scope_id": "scope_999"},
                                             "allocation_usd": 10.0}], float(req.budget_usd))
        check("plan_validator_rejects_unknown_ids", not res["ok"], json.dumps(res["issues"])[:300])
else:
    print("SKIP  real-dataset plan validator checks (dataset/ intentionally excluded)")

# ---- report ---------------------------------------------------------------
passed = sum(1 for _, ok, _ in RESULTS if ok)
for name, ok, detail in RESULTS:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if not ok and detail else ""))
print(f"\n{passed}/{len(RESULTS)} checks passed")
sys.exit(0 if passed == len(RESULTS) else 1)
