from __future__ import annotations
import json
from typing import Any

REQUIRED_COLS = [
    "case_id","allocations_json","unallocated_budget_usd","decision_metrics_json",
    "creative_recommendations_json","comparisons_json","evidence_refs_json","rationale"
]

ALLOWED_ALLOC_KEYS = {"ad_variant_id","scope","allocation_usd"}
ALLOWED_SCOPE_KEYS = {"scope_id"}
ALLOWED_METRIC_KEYS = {"ad_variant_id","scope","primary","secondary"}
ALLOWED_PRIMARY_KEYS = {"name","value","unit","status"}
ALLOWED_SECONDARY_KEYS = {"name","value","unit","status","operator","limit","meets_limit"}
ALLOWED_CREATIVE_KEYS = {"ad_variant_id","element","proposed_change","reference"}
ALLOWED_EVIDENCE_KEYS = {"source_id","detail"}
ALLOWED_STATUS = {"confirmed","pending","unavailable","partial_window","projected"}


def _is_json_array(s: str) -> tuple[bool, Any]:
    try:
        v = json.loads(s)
        return isinstance(v, list), v
    except Exception:
        return False, None


def check_row(row: dict[str, str], budget_by_case: dict[str, float]) -> list[dict[str, Any]]:
    issues = []
    for c in REQUIRED_COLS:
        if c not in row:
            issues.append({"severity":"FAIL","check":"missing_column","detail":c})
    case_id = row.get("case_id","")
    # JSON arrays
    parsed = {}
    for k in REQUIRED_COLS:
        if k.endswith('_json'):
            ok, v = _is_json_array(row.get(k,''))
            if not ok:
                issues.append({"severity":"FAIL","check":"json_array_invalid","detail":k})
                parsed[k] = []
            else:
                parsed[k] = v
                # object elements
                for i,item in enumerate(v):
                    if not isinstance(item, dict):
                        issues.append({"severity":"FAIL","check":"json_item_not_object","detail":f"{k}[{i}]"})
    allocs = parsed.get('allocations_json',[])
    # allocation schema/budget
    alloc_sum = 0.0
    for i,a in enumerate(allocs):
        extra = set(a.keys()) - ALLOWED_ALLOC_KEYS
        missing = ALLOWED_ALLOC_KEYS - set(a.keys())
        if extra or missing:
            issues.append({"severity":"FAIL","check":"allocation_schema","detail":f"extra={sorted(extra)} missing={sorted(missing)}"})
        scope = a.get('scope')
        if not isinstance(scope, dict) or set(scope.keys()) != ALLOWED_SCOPE_KEYS:
            issues.append({"severity":"FAIL","check":"allocation_scope_schema","detail":str(scope)})
        try:
            amt = float(a.get('allocation_usd'))
            alloc_sum += amt
            if amt < -1e-9:
                issues.append({"severity":"FAIL","check":"negative_allocation","detail":str(a)})
        except Exception:
            issues.append({"severity":"FAIL","check":"allocation_amount_invalid","detail":str(a.get('allocation_usd'))})
    try:
        unalloc = float(row.get('unallocated_budget_usd',''))
    except Exception:
        unalloc = None
        issues.append({"severity":"FAIL","check":"unallocated_not_numeric","detail":row.get('unallocated_budget_usd')})
    if unalloc is not None and case_id in budget_by_case:
        budget = budget_by_case[case_id]
        if abs((alloc_sum + unalloc) - budget) > 0.05:
            issues.append({"severity":"FAIL","check":"budget_mismatch","detail":f"alloc_sum={alloc_sum} unalloc={unalloc} budget={budget}"})
        if unalloc < -0.05:
            issues.append({"severity":"FAIL","check":"negative_unallocated","detail":str(unalloc)})
    # decision metrics schema
    for i,m in enumerate(parsed.get('decision_metrics_json',[])):
        extra = set(m.keys()) - ALLOWED_METRIC_KEYS
        missing = ALLOWED_METRIC_KEYS - set(m.keys())
        if extra or missing:
            issues.append({"severity":"WARN","check":"metric_schema_keys","detail":f"{case_id}[{i}] extra={sorted(extra)} missing={sorted(missing)}"})
        scope = m.get('scope')
        if not isinstance(scope, dict) or set(scope.keys()) != ALLOWED_SCOPE_KEYS:
            issues.append({"severity":"FAIL","check":"metric_scope_schema","detail":f"{case_id}[{i}]"})
        p = m.get('primary',{})
        s = m.get('secondary',{})
        if not isinstance(p, dict) or not ALLOWED_PRIMARY_KEYS.issubset(set(p.keys())):
            issues.append({"severity":"FAIL","check":"primary_schema","detail":f"{case_id}[{i}]"})
        else:
            if p.get('status') not in ALLOWED_STATUS:
                issues.append({"severity":"FAIL","check":"primary_status_invalid","detail":str(p.get('status'))})
        if not isinstance(s, dict) or not ALLOWED_SECONDARY_KEYS.issubset(set(s.keys())):
            issues.append({"severity":"FAIL","check":"secondary_schema","detail":f"{case_id}[{i}]"})
        else:
            if s.get('status') not in ALLOWED_STATUS:
                issues.append({"severity":"FAIL","check":"secondary_status_invalid","detail":str(s.get('status'))})
            if s.get('operator') not in {'<=','>=','<','>'}:
                issues.append({"severity":"WARN","check":"secondary_operator_unexpected","detail":str(s.get('operator'))})
            if s.get('meets_limit') not in {True, False, None}:
                issues.append({"severity":"FAIL","check":"meets_limit_invalid","detail":str(s.get('meets_limit'))})
    # creative schema
    for i,c in enumerate(parsed.get('creative_recommendations_json',[])):
        extra = set(c.keys()) - ALLOWED_CREATIVE_KEYS
        missing = {"ad_variant_id","element","proposed_change"} - set(c.keys())
        if extra or missing:
            issues.append({"severity":"WARN","check":"creative_schema_keys","detail":f"extra={sorted(extra)} missing={sorted(missing)}"})
    # evidence schema
    for i,e in enumerate(parsed.get('evidence_refs_json',[])):
        extra = set(e.keys()) - ALLOWED_EVIDENCE_KEYS
        missing = ALLOWED_EVIDENCE_KEYS - set(e.keys())
        if extra or missing:
            issues.append({"severity":"FAIL","check":"evidence_schema_keys","detail":f"extra={sorted(extra)} missing={sorted(missing)}"})
        if not str(e.get('source_id','')).strip():
            issues.append({"severity":"FAIL","check":"evidence_source_id_empty","detail":str(e)})
    # comparisons schema basic
    for i,c in enumerate(parsed.get('comparisons_json',[])):
        if c.get('status') not in {'analyzed','proposed'}:
            issues.append({"severity":"FAIL","check":"comparison_status_invalid","detail":str(c.get('status'))})
        for k in ['arms','varied','held_fixed']:
            if not isinstance(c.get(k), list):
                issues.append({"severity":"FAIL","check":"comparison_list_missing","detail":f"{k} in {case_id}"})
        if c.get('status') == 'analyzed' and not c.get('comparison_id'):
            issues.append({"severity":"WARN","check":"analyzed_missing_comparison_id","detail":case_id})
        if c.get('status') == 'proposed' and 'decision_rule' not in c:
            issues.append({"severity":"WARN","check":"proposed_missing_decision_rule","detail":case_id})
    # rationale
    if not str(row.get('rationale','')).strip():
        issues.append({"severity":"FAIL","check":"rationale_empty","detail":case_id})
    return issues
