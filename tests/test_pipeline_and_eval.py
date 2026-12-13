from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrate.config import Config
from orchestrate.io.load_data import DataStore
from orchestrate.io.load_requests import load_requests
from orchestrate.io.write_output import _json_cell
from orchestrate.evidence.report_selector import select_outcome, select_secondary
from orchestrate.policy.engine import evaluate_case
from orchestrate.policy.plan_validator import validate_allocations
from orchestrate.eval.semantic import check_row_semantic, _build_known_evidence_ids
from orchestrate.llm.decision_agent import LLMDecisionAgent
from orchestrate.llm.decision_schema import build_decision_json_schema
from orchestrate.llm.packet import build_candidate_plans, build_decision_packet
from orchestrate.llm.provider import (
    AntigravityCLIProvider,
    LLMResult,
    find_antigravity_executable,
    parse_antigravity_envelope,
)
from orchestrate.runner import _load_reused_slice, _verify_reused_case, triage_cases

_CFG = Config.from_env(ROOT)
HAS_DATASET = _CFG.requests_csv.exists()
HAS_SLICE = (ROOT / "reliability" / "results.json").exists()
skip_no_dataset = pytest.mark.skipif(not HAS_DATASET, reason="Competition dataset intentionally excluded from public repository")


@pytest.fixture(scope="module")
def ds() -> DataStore:
    if not HAS_DATASET:
        pytest.skip("Competition dataset intentionally excluded from public repository")
    return DataStore(_CFG.dataset_dir)


@pytest.fixture(scope="module")
def known_dates(ds: DataStore):
    return _build_known_evidence_ids(ds)


@pytest.fixture(scope="module")
def sample_reqs():
    if not (_CFG.dataset_dir / "sample_marketing_requests.csv").exists():
        pytest.skip("Competition sample dataset intentionally excluded from public repository")
    return {r.case_id: r for r in load_requests(_CFG.dataset_dir / "sample_marketing_requests.csv")}


@pytest.fixture(scope="module")
def scored_reqs():
    if not HAS_DATASET:
        pytest.skip("Competition dataset intentionally excluded from public repository")
    return {r.case_id: r for r in load_requests(_CFG.requests_csv)}


def _to_row(res: dict) -> dict[str, str]:
    return {k: (_json_cell(v) if k.endswith("_json") else str(v)) for k, v in res.items() if not k.startswith("_")}


# ---- 1. Critical dataset cases ---------------------------------------------

def test_case_01_starbucks_pending_and_caps(ds, sample_reqs, known_dates):
    req = sample_reqs["case_01"]
    res = evaluate_case(ds, req)
    allocs = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in res["allocations_json"]}
    assert allocs == {("ad_13", "scope_29"): 110, ("ad_12", "scope_110"): 55}
    assert res["unallocated_budget_usd"] == 15.0
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res), req, ds, known_dates))


def test_case_36_target_explicit_contribution(ds, scored_reqs, known_dates):
    req = scored_reqs["case_36"]
    res = evaluate_case(ds, req)
    assert res["allocations_json"] == [{"ad_variant_id": "ad_09", "scope": {"scope_id": "scope_1379"}, "allocation_usd": 125}]
    assert res["unallocated_budget_usd"] == 0.0
    by_ad = {m["ad_variant_id"]: m for m in res["decision_metrics_json"]}
    assert by_ad["ad_09"]["primary"]["value"] == 6160
    assert by_ad["ad_11"]["primary"]["value"] == 5600
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res), req, ds, known_dates))


def test_case_59_chagee_projected_reservation_and_case_470_negative_hold(ds, scored_reqs, known_dates):
    req59 = scored_reqs["case_59"]
    res59 = evaluate_case(ds, req59)
    assert res59["allocations_json"] == [{"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_340"}, "allocation_usd": 135}]
    assert res59["unallocated_budget_usd"] == 0.0
    by_ad59 = {m["ad_variant_id"]: m for m in res59["decision_metrics_json"]}
    assert by_ad59["ad_101"]["primary"]["status"] == "projected"
    assert by_ad59["ad_101"]["primary"]["value"] == 46.65
    assert by_ad59["ad_102"]["primary"]["value"] == 26
    assert validate_allocations(ds, req59, res59["allocations_json"], float(req59.budget_usd))["ok"]
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res59), req59, ds, known_dates))

    req470 = scored_reqs["case_470"]
    res470 = evaluate_case(ds, req470)
    assert res470["allocations_json"] == []
    assert res470["unallocated_budget_usd"] == 135.0
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res470), req470, ds, known_dates))


def test_case_150_barnes_and_noble_net_contribution_after_spend(ds, scored_reqs, known_dates):
    req = scored_reqs["case_150"]
    res = evaluate_case(ds, req)
    assert len(res["allocations_json"]) >= 2
    assert validate_allocations(ds, req, res["allocations_json"], float(req.budget_usd))["ok"]
    by_key = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in res["decision_metrics_json"]}
    # ad_50/scope_723: 184 * 26 - 589.20 = 4194.80
    assert by_key[("ad_50", "scope_723")]["primary"]["status"] == "confirmed"
    assert by_key[("ad_50", "scope_723")]["primary"]["value"] == 4194.8
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res), req, ds, known_dates))


def test_delivery_947_pending_vs_confirmed_conflict(ds, scored_reqs):
    req = scored_reqs["case_189"]  # as_of=2026-11-13
    sec = select_secondary(ds.secondary_by_delivery["delivery_947"], req.secondary_metric, req.as_of)
    assert sec.status == "pending"
    assert sec.conflict is True
    res = evaluate_case(ds, req)
    assert res["allocations_json"] == [{"ad_variant_id": "ad_139", "scope": {"scope_id": "scope_415"}, "allocation_usd": 130}]


def test_delivery_831_post_cutoff_replacement(ds):
    rows = ds.outcomes_by_delivery["delivery_831"]
    before = select_outcome(rows, "fulfilled_paid_featured_tiramisu_drink_order", "2026-07-24")
    after = select_outcome(rows, "fulfilled_paid_featured_tiramisu_drink_order", "2026-07-25")
    assert before.status == "confirmed" and before.value == 220.0
    assert after.status == "confirmed" and after.value == 120.0


def test_delivery_1010_reconciliation_and_placeholder(ds):
    rows = ds.outcomes_by_delivery["delivery_1010"]
    at_cutoff = select_outcome(rows, "unique_confirmed_ai_factory_guide_download", "2026-08-19")
    after_rec = select_outcome(rows, "unique_confirmed_ai_factory_guide_download", "2026-08-24")
    assert at_cutoff.status == "pending" and at_cutoff.value is None
    assert after_rec.status == "confirmed" and after_rec.value == 0.0


def test_ab_test_219_contaminated(ds, scored_reqs, known_dates):
    req = scored_reqs["case_219"]
    res = evaluate_case(ds, req)
    c219 = next(c for c in res["comparisons_json"] if c.get("comparison_id") == "ab-test_219")
    assert "not clean causal evidence" in c219["finding"].lower()
    assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res), req, ds, known_dates))


def test_creative_placement_approval_cases(ds, scored_reqs, known_dates):
    for cid, expected_ad in [("case_64", "ad_132"), ("case_304", "ad_124"), ("case_407", "ad_51"), ("case_516", "ad_11")]:
        req = scored_reqs[cid]
        res = evaluate_case(ds, req)
        assert [a["ad_variant_id"] for a in res["allocations_json"]] == [expected_ad]
        assert not any(i["severity"] == "FAIL" for i in check_row_semantic(_to_row(res), req, ds, known_dates))


# ---- 2. Semantic evaluator catches real violations -------------------------

def test_semantic_evaluator_detects_violations(ds, scored_reqs, known_dates):
    req = scored_reqs["case_36"]
    row = _to_row(evaluate_case(ds, req))

    # Cap breach
    bad_cap = dict(row)
    allocs = json.loads(row["allocations_json"])
    allocs[0]["allocation_usd"] = 999
    bad_cap["allocations_json"] = _json_cell(allocs)
    checks = {i["check"] for i in check_row_semantic(bad_cap, req, ds, known_dates)}
    assert "allocation_exceeds_cap" in checks

    # Unflagged contaminated A/B test
    req219 = scored_reqs["case_219"]
    row219 = _to_row(evaluate_case(ds, req219))
    comps = json.loads(row219["comparisons_json"])
    comps[0]["finding"] = "Treatment improved results cleanly."
    row219["comparisons_json"] = _json_cell(comps)
    checks219 = {i["check"] for i in check_row_semantic(row219, req219, ds, known_dates)}
    assert "ab_contamination_unflagged" in checks219

    # Wrong creative under placement approval
    req304 = scored_reqs["case_304"]
    row304 = _to_row(evaluate_case(ds, req304))
    a304 = json.loads(row304["allocations_json"])
    a304[0]["ad_variant_id"] = "ad_123"
    row304["allocations_json"] = _json_cell(a304)
    checks304 = {i["check"] for i in check_row_semantic(row304, req304, ds, known_dates)}
    assert "creative_placement_approval_mismatch" in checks304

    # False unconfirmed rationale when fundable candidate exists
    req150 = scored_reqs["case_150"]
    row150 = _to_row(evaluate_case(ds, req150))
    row150["allocations_json"] = "[]"
    row150["unallocated_budget_usd"] = "125"
    row150["rationale"] = "No allocation because primary not confirmed."
    checks150 = {i["check"] for i in check_row_semantic(row150, req150, ds, known_dates)}
    assert "false_unconfirmed_rationale" in checks150


# ---- 3. LLMDecisionAgent bounded retry & fallback contract -----------------

class _FakeProvider:
    provider_name = "fake-cli"

    def __init__(self, replies: list[LLMResult]):
        self.replies = list(replies)
        self.model = "fake-model"
        self.prompts: list[str] = []
        self.schemas: list[dict | None] = []

    def run_text(self, prompt: str, workdir=None, json_schema=None) -> LLMResult:
        self.prompts.append(prompt)
        self.schemas.append(json_schema)
        return self.replies.pop(0)


def test_decision_agent_bounded_retry_and_repair(ds, scored_reqs):
    req = scored_reqs["case_37"]
    base = evaluate_case(ds, req)
    plans = build_candidate_plans(base, req)
    packet = build_decision_packet(req, base, plans)
    plan_id = next(p["plan_id"] for p in plans if p["kind"] == "best_per_scope")
    ev_id = packet["allowed_evidence_ids"][0]

    bad_reply = LLMResult(
        ok=True,
        text='{"case_id":"case_37","selected_plan_id":"bogus","action":"fund","evidence_source_ids":["' + ev_id + '"],"reasoning":"x"}',
        input_tokens=100, output_tokens=20, model="fake-model", returncode=0,
    )
    good_payload = {
        "case_id": "case_37",
        "selected_plan_id": plan_id,
        "action": "fund",
        "evidence_source_ids": [ev_id],
        "reasoning": f"Choose best per scope using {ev_id}.",
    }
    good_reply = LLMResult(
        ok=True,
        text=json.dumps(good_payload),
        structured_output=good_payload,
        input_tokens=120, output_tokens=30, reported_total_tokens=150,
        model="fake-model", returncode=0,
    )

    prov = _FakeProvider([bad_reply, good_reply])
    agent = LLMDecisionAgent(prov, max_attempts=2)
    out = agent.choose(packet)
    assert out["ok"] is True
    assert out["attempt_count"] == 2
    assert out["decision"]["selected_plan_id"] == plan_id
    assert out["usage"]["input_tokens"] == 220
    assert out["usage"]["output_tokens"] == 50
    assert out["usage"]["total_tokens"] == 270
    assert prov.schemas[0] is not None
    assert set(prov.schemas[0]["required"]) == {"selected_plan_id", "action", "evidence_source_ids", "reasoning"}
    assert "YOUR PREVIOUS REPLY WAS REJECTED" in prov.prompts[1]


def test_antigravity_envelope_parser_and_schema():
    good_env = json.dumps({
        "conversation_id": "conv-123",
        "status": "SUCCESS",
        "response": "{\"ok\":true}",
        "structured_output": {"selected_plan_id": "hold", "action": "hold", "evidence_source_ids": ["case_1"], "reasoning": "Hold."},
        "usage": {"input_tokens": 21800, "output_tokens": 70, "thinking_tokens": 40, "cache_read_tokens": 0, "total_tokens": 21870},
    })
    res = parse_antigravity_envelope(good_env, rc=0, timed_out=False, timeout=60, model="gemini-4-hydrogen-low",
                                     exe="agy", duration_ms=1000, prompt_chars=500, stderr="")
    assert res.ok is True
    assert res.provider == "antigravity-cli"
    assert res.structured_output["selected_plan_id"] == "hold"
    assert res.total_tokens == 21870  # does not double-count thinking_tokens

    bad_env = json.dumps({"status": "ERROR", "error": "quota exceeded", "usage": {}})
    res_err = parse_antigravity_envelope(bad_env, rc=1, timed_out=False, timeout=60, model="gemini-4-hydrogen-low",
                                         exe="agy", duration_ms=500, prompt_chars=500, stderr="quota exceeded")
    assert res_err.ok is False
    assert "quota exceeded" in (res_err.error or "")

    schema = build_decision_json_schema(["hold", "plan_1"], ["case_1", "scope_1"])
    assert schema["properties"]["selected_plan_id"]["enum"] == ["hold", "plan_1"]
    assert schema["properties"]["evidence_source_ids"]["items"]["enum"] == ["case_1", "scope_1"]


@pytest.mark.skipif(not (HAS_DATASET and HAS_SLICE), reason="Requires local competition dataset and slice artifact")
def test_selective_triage_and_slice_reuse(ds, scored_reqs):
    reqs = list(scored_reqs.values())
    bases = {r.case_id: evaluate_case(ds, r) for r in reqs}
    plans_map = {r.case_id: build_candidate_plans(bases[r.case_id], r) for r in reqs}

    slice_raw = _load_reused_slice(ROOT / "reliability" / "results.json")
    assert set(slice_raw.keys()) == {"case_36", "case_59", "case_150", "case_304", "case_470"}
    reused_ok = {}
    for cid, entry in slice_raw.items():
        v = _verify_reused_case(entry, scored_reqs[cid], bases[cid], plans_map[cid], ds)
        assert v is not None, f"{cid} failed slice reuse verification"
        reused_ok[cid] = v

    ranked, summary = triage_cases(reqs, bases, plans_map, set(reused_ok.keys()))
    assert summary["total"] == 500
    assert summary["zero_feasible"] == 2
    assert summary["one_feasible"] == 100
    assert summary["multi_feasible"] == 398
    # Single-plan / hold cases must never appear in ranked LLM targets
    assert "case_58" not in ranked
    assert "case_470" not in ranked
    assert "case_36" not in ranked  # already reused
