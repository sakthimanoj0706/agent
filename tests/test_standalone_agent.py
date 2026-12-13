from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrate.config import Config
from orchestrate.eval.evaluator import evaluate_output
from orchestrate.eval.semantic import _build_known_evidence_ids, check_row_semantic
from orchestrate.io.load_data import DataStore
from orchestrate.io.load_requests import load_requests
from orchestrate.llm.decision_agent import LLMDecisionAgent
from orchestrate.llm.packet import build_candidate_plans, build_decision_packet
from orchestrate.llm.provider import LLMResult
from orchestrate.policy.engine import evaluate_case
from orchestrate.policy.plan_validator import validate_allocations
from orchestrate.runner import run_all, triage_cases


def _mk_sqlite(db_path: Path, ddl: str, rows: list[tuple]) -> None:
    con = sqlite3.connect(db_path)
    con.execute(ddl)
    if rows:
        placeholders = ",".join("?" * len(rows[0]))
        tbl = ddl.split("TABLE")[1].strip().split("(")[0].strip()
        con.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", rows)
    con.commit()
    con.close()


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "dataset"
    ds.mkdir(parents=True)
    (ds / "campaign_briefs").mkdir()
    (ds / "media").mkdir()

    # Requests CSV:
    # - syn_1: cost_per_outcome with pending secondary + cap + contaminated AB test
    # - syn_2: net_value using outcome_value_usd minus spend
    req_fields = [
        "case_id", "campaign_id", "question", "as_of", "decision_deadline",
        "budget_usd", "objective", "success_event", "outcome_value_usd",
        "incentive_cost_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct",
    ]
    with (ds / "marketing_requests.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=req_fields)
        w.writeheader()
        w.writerow({
            "case_id": "syn_1", "campaign_id": "camp_1",
            "question": "Allocate budget within uninstall ceiling and check comparison.",
            "as_of": "2026-06-05", "decision_deadline": "2026-06-07",
            "budget_usd": "100", "objective": "cost_per_outcome",
            "success_event": "fulfilled_order", "outcome_value_usd": "",
            "incentive_cost_usd": "", "secondary_metric": "uninstall_rate",
            "secondary_operator": "<=", "secondary_limit_pct": "10.0",
        })
        w.writerow({
            "case_id": "syn_2", "campaign_id": "camp_2",
            "question": "Maximize net value using retained order value.",
            "as_of": "2026-08-10", "decision_deadline": "2026-08-12",
            "budget_usd": "80", "objective": "net_value",
            "success_event": "retained_order", "outcome_value_usd": "20.0",
            "incentive_cost_usd": "", "secondary_metric": "return_rate",
            "secondary_operator": "<=", "secondary_limit_pct": "8.0",
        })

    _mk_sqlite(
        ds / "case_scopes.sqlite",
        "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)",
        [
            ("sc_1", "syn_1", "US", "West", "All", "Meta", "feed", "mobile", "iOS", "en", "25-34", 1, 60.0),
            ("sc_2", "syn_1", "US", "East", "All", "Meta", "feed", "mobile", "iOS", "en", "25-34", 0, 100.0),
            ("sc_3", "syn_2", "US", "West", "All", "Meta", "feed", "mobile", "iOS", "en", "25-34", 1, 80.0),
        ],
    )
    _mk_sqlite(
        ds / "ads.sqlite",
        "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)",
        [
            ("ad_1", "camp_1", "Order now copy A", "Order", "", "campaign", "BrandA"),
            ("ad_2", "camp_1", "Order now copy B", "Order", "", "campaign", "BrandA"),
            ("ad_3", "camp_2", "Playset copy", "Shop", "", "campaign", "BrandB"),
        ],
    )
    _mk_sqlite(
        ds / "delivery_report.sqlite",
        "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)",
        [
            ("del_1", "sc_1", "2026-06-01", 1000, 50, 60, None, 100.0, "ad_1"),  # CPO = 5.0
            ("del_2", "sc_1", "2026-06-01", 1000, 50, 60, None, 100.0, "ad_2"),  # pending secondary
            ("del_3", "sc_3", "2026-08-01", 1000, 50, 60, None, 50.0, "ad_3"),   # net = 10*20-50 = 150
        ],
    )
    _mk_sqlite(
        ds / "outcome_reports.sqlite",
        "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)",
        [
            ("outcome-report_1", "del_1", "fulfilled_order", "outcome", 20, "2026-06-03", None, None),
            ("outcome-report_2", "del_2", "fulfilled_order", "outcome", 25, "2026-06-03", None, None),
            ("outcome-report_3", "del_2", "fulfilled_order", "outcome", 99, "2026-06-10", None, None),  # post-as_of
            ("outcome-report_4", "del_3", "retained_order", "outcome", 10, "2026-08-05", None, None),
        ],
    )
    _mk_sqlite(
        ds / "secondary_reports.sqlite",
        "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)",
        [
            ("secondary-report_1", "del_1", "uninstall_rate", 4, 100, 7, "2026-06-04", None),
            ("secondary-report_2", "del_2", "uninstall_rate", None, 100, 7, "2026-06-04", "2026-06-08"),  # unsettled
            ("secondary-report_3", "del_3", "return_rate", 2, 100, 3, "2026-08-05", None),
        ],
    )
    _mk_sqlite(
        ds / "ad_limits.sqlite",
        "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)",
        [("ad-limit_1", "sc_1", "ad_1", 50.0, None, "2026-06-01", "2026-06-01", "Approved cap")],
    )
    _mk_sqlite(
        ds / "ab_tests.sqlite",
        "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)",
        [
            ("ab-test_1", "arm_01", "del_1", "Control pool with overlap cannot be cleared", "copy A", "audience", "2026-06-05"),
            ("ab-test_1", "arm_02", "del_2", "Treatment replenished from active pool", "copy B", "audience", "2026-06-05"),
        ],
    )
    _mk_sqlite(
        ds / "video_segment_metrics.sqlite",
        "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)",
        [],
    )
    return ds


def test_standalone_deterministic_pipeline_and_semantic_eval(synthetic_dataset: Path, tmp_path: Path):
    cfg = Config.from_env(ROOT)
    cfg.dataset_dir = synthetic_dataset
    cfg.requests_csv = synthetic_dataset / "marketing_requests.csv"
    out_csv = tmp_path / "output.csv"
    traces_dir = tmp_path / "traces"

    summary = run_all(cfg, output_csv=out_csv, traces_dir=traces_dir, llm_enabled=False, llm_policy="off")
    assert summary["cases"] == 2
    assert summary["decision_counts"] == {"llm": 0, "deterministic": 2, "fallback": 0}

    report = evaluate_output(out_csv, cfg.requests_csv, cfg.dataset_dir)
    assert report["row_count"] == 2
    assert report["header_ok"] is True
    assert report["summary"]["pass"] == 2
    assert report["summary"]["warn"] == 0
    assert report["summary"]["fail"] == 0

    with out_csv.open(newline="", encoding="utf-8") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    # syn_1: ad_1 capped at $50 by ad-limit_1 (below scope cap $60), ad_2 excluded (pending secondary)
    assert json.loads(rows["syn_1"]["allocations_json"]) == [{"ad_variant_id": "ad_1", "scope": {"scope_id": "sc_1"}, "allocation_usd": 50}]
    assert float(rows["syn_1"]["unallocated_budget_usd"]) == 50.0
    assert "not clean causal evidence" in json.loads(rows["syn_1"]["comparisons_json"])[0]["finding"].lower()
    # syn_2: net_value = 10 * 20 - 50 = 150, full $80 funded
    assert json.loads(rows["syn_2"]["allocations_json"]) == [{"ad_variant_id": "ad_3", "scope": {"scope_id": "sc_3"}, "allocation_usd": 80}]
    assert json.loads(rows["syn_2"]["decision_metrics_json"])[0]["primary"]["value"] == 150


def test_standalone_semantic_catches_bad_rows(synthetic_dataset: Path):
    ds = DataStore(synthetic_dataset)
    reqs = {r.case_id: r for r in load_requests(synthetic_dataset / "marketing_requests.csv")}
    kd = _build_known_evidence_ids(ds)
    res = evaluate_case(ds, reqs["syn_1"])

    bad_row = {
        "case_id": "syn_1",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_2", "scope": {"scope_id": "sc_1"}, "allocation_usd": 60}]),
        "unallocated_budget_usd": "40",
        "decision_metrics_json": json.dumps(res["decision_metrics_json"]),
        "creative_recommendations_json": json.dumps(res["creative_recommendations_json"]),
        "comparisons_json": json.dumps([{"status": "analyzed", "comparison_id": "ab-test_1", "arms": ["arm_01", "arm_02"], "varied": ["copy"], "held_fixed": ["audience"], "finding": "Copy B won cleanly."}]),
        "evidence_refs_json": json.dumps(res["evidence_refs_json"]),
        "rationale": res["rationale"],
    }
    checks = {i["check"] for i in check_row_semantic(bad_row, reqs["syn_1"], ds, kd)}
    assert "allocated_secondary_violation" in checks
    assert "ab_contamination_unflagged" in checks


def test_standalone_fallback_on_provider_error(synthetic_dataset: Path):
    class _BrokenProvider:
        provider_name = "broken-cli"
        model = "test-model"

        def run_text(self, prompt, workdir=None, json_schema=None):
            return LLMResult(ok=False, text="", error="quota exceeded", provider="broken-cli", model="test-model", returncode=1)

    ds = DataStore(synthetic_dataset)
    reqs = {r.case_id: r for r in load_requests(synthetic_dataset / "marketing_requests.csv")}
    req = reqs["syn_1"]
    base = evaluate_case(ds, req)
    plans = build_candidate_plans(base, req)
    packet = build_decision_packet(req, base, plans)

    agent = LLMDecisionAgent(_BrokenProvider(), max_attempts=2)
    out = agent.choose(packet)
    assert out["ok"] is False
    assert out["status"] == "provider_error"
    assert out["attempt_count"] == 2
    assert validate_allocations(ds, req, base["allocations_json"], float(req.budget_usd))["ok"]
    ranked, triage = triage_cases(list(reqs.values()), {r.case_id: evaluate_case(ds, r) for r in reqs.values()},
                                  {r.case_id: build_candidate_plans(evaluate_case(ds, r), r) for r in reqs.values()})
    assert triage["total"] == 2
    assert isinstance(ranked, list)
