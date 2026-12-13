from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any
from .checks import check_row, REQUIRED_COLS
from .semantic import check_row_semantic, _build_known_evidence_ids
from ..io.load_data import DataStore
from ..io.load_requests import load_requests
from ..io.load_sqlite import fetch_all


def _load_budget_map(requests_csv: Path) -> dict[str, float]:
    reqs = load_requests(requests_csv)
    return {r.case_id: float(r.budget_usd) for r in reqs}


def _load_known_ids(dataset_dir: Path) -> dict[str, set[str]]:
    scopes = {r['scope_id'] for r in fetch_all(dataset_dir/'case_scopes.sqlite','select scope_id from case_scopes')}
    ads = {r['ad_id'] for r in fetch_all(dataset_dir/'ads.sqlite','select ad_id from ads')}
    comps = {r['comparison_id'] for r in fetch_all(dataset_dir/'ab_tests.sqlite','select distinct comparison_id from ab_tests')}
    return {"scopes": scopes, "ads": ads, "comparisons": comps}


def evaluate_output(output_csv: Path, requests_csv: Path, dataset_dir: Path) -> dict[str, Any]:
    reqs = load_requests(requests_csv)
    reqs_by_id = {r.case_id: r for r in reqs}
    budgets = {r.case_id: float(r.budget_usd) for r in reqs}
    known = _load_known_ids(dataset_dir)
    ds = DataStore(dataset_dir)
    known_dates = _build_known_evidence_ids(ds)
    with output_csv.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    seen = set()
    dupes = []
    for r in rows:
        cid = r.get('case_id')
        if cid in seen:
            dupes.append(cid)
        seen.add(cid)
    missing_cases = sorted(set(budgets.keys()) - seen)
    extra_cases = sorted(seen - set(budgets.keys()))
    case_results = []
    fail_count = warn_count = 0
    check_counts: dict[str, dict[str, int]] = {}
    for r in rows:
        issues = check_row(r, budgets)
        cid = r.get('case_id','')
        # referential integrity checks
        try:
            allocs = json.loads(r.get('allocations_json','[]'))
        except Exception:
            allocs = []
        for a in allocs:
            ad = a.get('ad_variant_id')
            sid = ((a.get('scope') or {}) if isinstance(a, dict) else {}).get('scope_id')
            if ad and ad not in known['ads']:
                issues.append({"severity":"FAIL","check":"unknown_ad_id","detail":ad})
            if sid and sid not in known['scopes']:
                issues.append({"severity":"FAIL","check":"unknown_scope_id","detail":sid})
        try:
            comps = json.loads(r.get('comparisons_json','[]'))
        except Exception:
            comps = []
        for c in comps:
            comp_id = c.get('comparison_id')
            if comp_id and comp_id not in known['comparisons']:
                issues.append({"severity":"WARN","check":"unknown_comparison_id","detail":comp_id})
        if cid in reqs_by_id:
            issues.extend(check_row_semantic(r, reqs_by_id[cid], ds, known_dates))
        for i in issues:
            chk = i.get("check", "unknown")
            sev = i.get("severity", "WARN")
            entry = check_counts.setdefault(chk, {"FAIL": 0, "WARN": 0})
            if sev in entry:
                entry[sev] += 1
        verdict = 'PASS'
        if any(i['severity']=='FAIL' for i in issues):
            verdict = 'FAIL'; fail_count += 1
        elif any(i['severity']=='WARN' for i in issues):
            verdict = 'WARN'; warn_count += 1
        case_results.append({"case_id": cid, "verdict": verdict, "issues": issues})
    # global issues
    global_issues = []
    if dupes:
        global_issues.append({"severity":"FAIL","check":"duplicate_case_ids","detail":dupes[:20]})
    if missing_cases:
        global_issues.append({"severity":"FAIL","check":"missing_case_ids","detail":f"count={len(missing_cases)} first={missing_cases[:10]}"})
    if extra_cases:
        global_issues.append({"severity":"FAIL","check":"extra_case_ids","detail":f"count={len(extra_cases)} first={extra_cases[:10]}"})
    header_ok = list(rows[0].keys()) == REQUIRED_COLS if rows else False
    if not header_ok:
        global_issues.append({"severity":"FAIL","check":"header_mismatch","detail":list(rows[0].keys()) if rows else []})
    return {
        "row_count": len(rows),
        "header_ok": header_ok,
        "global_issues": global_issues,
        "summary": {
            "pass": sum(1 for r in case_results if r['verdict']=='PASS'),
            "warn": sum(1 for r in case_results if r['verdict']=='WARN'),
            "fail": sum(1 for r in case_results if r['verdict']=='FAIL'),
            "missing_cases": len(missing_cases),
            "extra_cases": len(extra_cases),
            "check_counts": check_counts,
        },
        "cases": case_results,
    }


def write_evaluation_md(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    s = report['summary']
    lines.append('# Evaluation Report')
    lines.append('')
    lines.append(f"- Rows: {report['row_count']}")
    lines.append(f"- Header OK: {report['header_ok']}")
    lines.append(f"- PASS: {s['pass']}  WARN: {s['warn']}  FAIL: {s['fail']}")
    lines.append(f"- Missing cases: {s['missing_cases']}  Extra cases: {s['extra_cases']}")
    lines.append('')
    if report['global_issues']:
        lines.append('## Global Issues')
        for gi in report['global_issues']:
            lines.append(f"- [{gi['severity']}] {gi['check']}: {gi['detail']}")
        lines.append('')
    check_counts = s.get('check_counts') or {}
    if check_counts:
        lines.append('## Issue Breakdown (Structural + Semantic)')
        lines.append('')
        lines.append('| check | FAIL | WARN |')
        lines.append('|---|---|---|')
        for chk, cnts in sorted(check_counts.items()):
            lines.append(f"| {chk} | {cnts.get('FAIL', 0)} | {cnts.get('WARN', 0)} |")
        lines.append('')
    lines.append('## Per-case Verdicts')
    lines.append('')
    lines.append('| case_id | verdict | issues |')
    lines.append('|---|---|---|')
    for c in report['cases']:
        msg = '; '.join(f"{i['check']}:{i['detail']}" for i in c['issues'][:5])
        if len(c['issues']) > 5:
            msg += f" (+{len(c['issues'])-5} more)"
        lines.append(f"| {c['case_id']} | {c['verdict']} | {msg.replace('|','/')} |")
    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_usage_report(summary: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    usage = summary.get('usage', {})
    counts = usage.get('decision_counts') or {}
    total_cases = sum(int(counts.get(k, 0) or 0) for k in ('llm', 'deterministic', 'fallback')) or int(usage.get('cases_instrumented') or 0)
    tot = int(usage.get('total_tokens') or 0)
    cost = float(usage.get('reported_cost_usd') or 0.0)
    avg_tok_all = round(tot / total_cases, 2) if total_cases else 0.0
    avg_cost_all = round(cost / total_cases, 6) if total_cases else 0.0
    reused = usage.get('reused_slice') or {}
    new_prod = usage.get('new_production') or {}
    qchecks = usage.get('quota_checks') or []
    lines = []
    lines.append('# Usage Report')
    lines.append('')
    lines.append(f"- Provider: {usage.get('provider')}")
    lines.append(f"- Models: {', '.join(usage.get('models') or []) or 'none'}")
    lines.append(f"- Scored requests in run: {total_cases}")
    lines.append(f"- Decision sources: llm={counts.get('llm', 0)}, deterministic={counts.get('deterministic', 0)}, fallback={counts.get('fallback', 0)}")
    lines.append(f"- Total model calls (combined): {usage.get('model_calls')}")
    lines.append(f"- Input tokens (combined): {usage.get('input_tokens')}")
    lines.append(f"- Output tokens (combined): {usage.get('output_tokens')}")
    lines.append(f"- Reasoning / thinking tokens (subset of output): {usage.get('reasoning_tokens')}")
    lines.append(f"- Cached read tokens (subset of input, not double-counted): {usage.get('cached_read_tokens')}")
    lines.append(f"- Total tokens (combined): {tot}")
    lines.append(f"- Average tokens per request (across {total_cases} requests): {avg_tok_all}")
    lines.append(f"- Reported cost USD (combined): {cost}")
    lines.append(f"- Average cost USD per request: {avg_cost_all}")
    if usage.get('quota_stop_reason'):
        lines.append(f"- Quota stop reason: {usage.get('quota_stop_reason')}")
    if qchecks:
        last_q = qchecks[-1]
        lines.append(f"- Remaining Antigravity quota after run: {last_q.get('remaining_pct')}% (reset: {last_q.get('reset_time')})")
    lines.append(f"- Cost note: {usage.get('cost_note')}")
    lines.append('')
    lines.append('## Breakdown by Call Origin')
    lines.append('')
    lines.append('| Origin | Cases | Calls | Input Tokens | Cached Read | Output Tokens | Thinking Tokens | Total Tokens | Cost USD |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for label, blk in [('Reused validated slice', reused), ('New production calls', new_prod), ('Combined LLM total', usage)]:
        lines.append(
            f"| {label} | {blk.get('cases', usage.get('cases_instrumented', 0))} | {blk.get('model_calls', 0)} | "
            f"{blk.get('input_tokens', 0)} | {blk.get('cached_read_tokens', 0)} | {blk.get('output_tokens', 0)} | "
            f"{blk.get('reasoning_tokens', 0)} | {blk.get('total_tokens', 0)} | {blk.get('reported_cost_usd', 0.0)} |"
        )
    lines.append('')
    lines.append('## Per-call Records')
    lines.append('')
    for c in usage.get('calls', [])[:200]:
        lines.append(f"- {json.dumps(c, ensure_ascii=False)}")
    if len(usage.get('calls', [])) > 200:
        lines.append(f"- ... truncated ({len(usage.get('calls',[])) - 200} more)")
    out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
