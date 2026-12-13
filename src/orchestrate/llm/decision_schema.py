"""Strict schema for the LLM decision object.

The model never allocates money. It picks one prevalidated candidate plan and
justifies the choice with source ids that were supplied to it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

DECISIONS = {"fund", "hold", "test"}

REQUIRED_KEYS = ("selected_plan_id", "action", "evidence_source_ids", "reasoning")
OPTIONAL_KEYS = ("case_id", "creative_element", "creative_change", "experiment")
ALLOWED_KEYS = set(REQUIRED_KEYS) | set(OPTIONAL_KEYS)

MAX_RATIONALE_CHARS = 600
MAX_EVIDENCE_IDS = 8
MAX_CREATIVE_FIELD_CHARS = 300

EXPERIMENT_KEYS = ("change", "held_fixed", "primary_rule", "secondary_rule")

SCHEMA_TEXT = """{
  "case_id": "<the case id from PACKET>",
  "selected_plan_id": "<exactly one plan_id from PACKET.candidate_plans>",
  "action": "fund" | "hold" | "test",
  "evidence_source_ids": ["<1-8 ids copied from PACKET.allowed_evidence_ids>"],
  "reasoning": "<one or two sentences, <= 60 words, citing the evidence you used>",
  "creative_element": "<optional: element to keep or change, e.g. 'headline' / 'opening 0-3000ms'>",
  "creative_change": "<optional: the single change to make>",
  "experiment": {
    "change": "<what changes in the test>",
    "held_fixed": "<audience, placement and offer kept fixed>",
    "primary_rule": "<the primary-metric result that would change the plan>",
    "secondary_rule": "<the secondary-metric result that would block the change>"
  }
}
No other keys. "experiment" is required when action is "test" and forbidden otherwise."""


def build_decision_json_schema(plan_ids: list[str], allowed_evidence_ids: list[str]) -> dict[str, Any]:
    """Build strict JSON Schema for headless CLI `--json-schema` enforcement."""
    ev_item: dict[str, Any] = {"type": "string"}
    if allowed_evidence_ids:
        ev_item["enum"] = sorted(set(str(x) for x in allowed_evidence_ids))
    plan_prop: dict[str, Any] = {"type": "string"}
    if plan_ids:
        plan_prop["enum"] = sorted(set(str(x) for x in plan_ids))
    return {
        "type": "object",
        "properties": {
            "case_id": {"type": "string"},
            "selected_plan_id": plan_prop,
            "action": {"type": "string", "enum": ["fund", "hold", "test"]},
            "evidence_source_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_EVIDENCE_IDS,
                "items": ev_item,
            },
            "reasoning": {"type": "string"},
            "creative_element": {"type": "string"},
            "creative_change": {"type": "string"},
            "experiment": {
                "type": "object",
                "properties": {
                    "change": {"type": "string"},
                    "held_fixed": {"type": "string"},
                    "primary_rule": {"type": "string"},
                    "secondary_rule": {"type": "string"},
                },
                "required": list(EXPERIMENT_KEYS),
                "additionalProperties": False,
            },
        },
        "required": list(REQUIRED_KEYS),
        "additionalProperties": False,
    }


@dataclass
class ParsedDecision:
    obj: Optional[dict[str, Any]]
    parse_error: Optional[str] = None
    extraction: str = "strict"  # strict | fenced | brace_scan
    raw_text: str = ""


def _strip_fence(text: str) -> Optional[str]:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def _first_json_object(text: str) -> Optional[str]:
    """Return the first balanced {...} object, ignoring braces inside strings."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_decision_text(text: str) -> ParsedDecision:
    raw = (text or "").strip()
    if not raw:
        return ParsedDecision(None, "empty_response", "strict", raw)

    candidates: list[tuple[str, str]] = [("strict", raw)]
    fenced = _strip_fence(raw)
    if fenced and fenced != raw:
        candidates.append(("fenced", fenced))
    brace = _first_json_object(raw)
    if brace:
        candidates.append(("brace_scan", brace))

    seen = set()
    for mode, chunk in candidates:
        if chunk in seen:
            continue
        seen.add(chunk)
        try:
            obj = json.loads(chunk)
        except Exception as e:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            return ParsedDecision(obj, None, mode, raw)
    return ParsedDecision(None, "no_json_object", "strict", raw)


def validate_decision(
    obj: Optional[dict[str, Any]],
    plan_ids: set[str],
    hold_plan_id: str,
    allowed_evidence_ids: set[str],
    case_id: str,
) -> list[dict[str, str]]:
    """Return a list of {code, detail} errors. Empty list means valid."""
    errs: list[dict[str, str]] = []
    if not isinstance(obj, dict):
        return [{"code": "not_object", "detail": type(obj).__name__}]

    unknown = sorted(set(obj) - ALLOWED_KEYS)
    if unknown:
        errs.append({"code": "unknown_keys", "detail": ",".join(unknown)})
    missing = [k for k in REQUIRED_KEYS if k not in obj]
    if missing:
        errs.append({"code": "missing_keys", "detail": ",".join(missing)})

    decision = obj.get("action")
    if decision not in DECISIONS:
        errs.append({"code": "invalid_action", "detail": str(decision)})

    pid = obj.get("selected_plan_id")
    if not isinstance(pid, str) or not pid.strip():
        errs.append({"code": "plan_id_not_string", "detail": str(pid)})
    elif pid not in plan_ids:
        errs.append({"code": "plan_not_candidate", "detail": pid})

    cid = obj.get("case_id")
    if cid is not None and cid != case_id:
        errs.append({"code": "case_id_mismatch", "detail": str(cid)})

    rationale = obj.get("reasoning")
    if not isinstance(rationale, str) or not rationale.strip():
        errs.append({"code": "reasoning_missing", "detail": str(rationale)[:80]})
    elif len(rationale) > MAX_RATIONALE_CHARS:
        errs.append({"code": "reasoning_too_long", "detail": str(len(rationale))})

    ev = obj.get("evidence_source_ids")
    if not isinstance(ev, list) or any(not isinstance(x, str) for x in ev):
        errs.append({"code": "evidence_source_ids_not_list", "detail": str(ev)[:80]})
    else:
        if len(ev) > MAX_EVIDENCE_IDS:
            errs.append({"code": "too_many_evidence_ids", "detail": str(len(ev))})
        bad = [x for x in ev if x not in allowed_evidence_ids]
        if bad:
            errs.append({"code": "evidence_id_not_allowed", "detail": ",".join(bad[:5])})
        if allowed_evidence_ids and not ev:
            errs.append({"code": "evidence_ids_empty", "detail": "model cited nothing"})

    for k in ("creative_element", "creative_change"):
        v = obj.get(k)
        if v is not None and (not isinstance(v, str) or len(v) > MAX_CREATIVE_FIELD_CHARS):
            errs.append({"code": f"{k}_invalid", "detail": str(v)[:80]})

    exp = obj.get("experiment")
    if decision == "test":
        if not isinstance(exp, dict):
            errs.append({"code": "experiment_required", "detail": "action=test"})
        else:
            missing_e = [k for k in EXPERIMENT_KEYS if not isinstance(exp.get(k), str) or not exp.get(k, "").strip()]
            if missing_e:
                errs.append({"code": "experiment_incomplete", "detail": ",".join(missing_e)})
            extra_e = sorted(set(exp) - set(EXPERIMENT_KEYS))
            if extra_e:
                errs.append({"code": "experiment_unknown_keys", "detail": ",".join(extra_e)})
    elif exp is not None:
        errs.append({"code": "experiment_not_allowed", "detail": f"action={decision}"})

    if decision == "hold":
        if isinstance(pid, str) and pid != hold_plan_id:
            errs.append({"code": "hold_plan_mismatch", "detail": pid})
    elif decision in {"fund", "test"}:
        if isinstance(pid, str) and pid == hold_plan_id:
            errs.append({"code": "fund_chose_hold_plan", "detail": pid})
    return errs
