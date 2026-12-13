"""Structured decision agent with strict parsing, bounded retry and diagnostics.

Contract:
  * the provider returns assistant text (or an error)
  * the text must contain exactly one JSON decision object
  * the object must satisfy decision_schema and reference real candidate ids
  * any failure is reported as a failure; deterministic fallback is the caller's
    decision and is labelled as such in the trace
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from .provider import AntigravityCLIProvider, OpenCodeCLIProvider
from .decision_schema import build_decision_json_schema, parse_decision_text, validate_decision
from .packet import build_prompt

MAX_ATTEMPTS = int(os.environ.get("ORCHESTRATE_LLM_ATTEMPTS", "2"))


class LLMDecisionAgent:
    def __init__(self, provider: AntigravityCLIProvider | OpenCodeCLIProvider | Any, max_attempts: int = MAX_ATTEMPTS):
        self.provider = provider
        self.max_attempts = max(1, int(max_attempts))

    def choose(self, packet: dict[str, Any], workdir: Optional[str] = None) -> dict[str, Any]:
        plan_ids = {str(p.get("plan_id")) for p in packet.get("candidate_plans", []) if isinstance(p, dict)}
        hold_plan_id = "hold"
        allowed_ids = set(packet.get("allowed_evidence_ids", []) or [])
        case_id = str(packet.get("case_id", ""))
        json_schema = build_decision_json_schema(sorted(plan_ids), sorted(allowed_ids))

        attempts: list[dict[str, Any]] = []
        totals = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
                  "cached_read_tokens": 0, "total_tokens": 0, "cost": 0.0, "duration_ms": 0}
        decision: Optional[dict[str, Any]] = None
        final_status = "invalid_schema"
        schema_errors: list[dict[str, str]] = []
        last_text = ""

        for attempt in range(1, self.max_attempts + 1):
            repair = attempt > 1
            prompt = build_prompt(
                packet,
                repair_errors=schema_errors if repair else None,
                previous_text=last_text if repair else None,
            )
            res = self.provider.run_text(prompt, workdir=workdir, json_schema=json_schema)
            last_text = res.text
            usage = {
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "reasoning_tokens": res.reasoning_tokens,
                "cached_read_tokens": res.cached_read_tokens,
                "total_tokens": res.total_tokens,
                "cost": res.cost,
                "duration_ms": res.duration_ms,
            }
            for k in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_read_tokens", "total_tokens", "duration_ms"):
                totals[k] += int(usage[k] or 0)
            totals["cost"] += float(usage["cost"] or 0.0)

            record: dict[str, Any] = {
                "attempt": attempt,
                "repair": repair,
                "prompt_chars": len(prompt),
                "provider": res.provider or getattr(self.provider, "provider_name", ""),
                "conversation_id": res.conversation_id,
                "provider_ok": res.ok,
                "returncode": res.returncode,
                "timed_out": res.timed_out,
                "executable": res.executable,
                "events": len(res.raw),
                "provider_errors": res.errors,
                "provider_error": res.error,
                "stderr_tail": res.stderr_tail,
                "duration_ms": res.duration_ms,
                "usage": usage,
                "text": (res.text or "")[:2500],
                "text_chars": len(res.text or ""),
                "chunks": len(res.chunks),
                "parse_error": None,
                "extraction": None,
                "schema_errors": [],
                "status": None,
            }

            if res.timed_out:
                record["status"] = "timeout"
                attempts.append(record)
                final_status = "timeout"
                break  # a second timeout would only double the wall-clock cost
            if not res.ok or (not (res.text or "").strip() and not isinstance(res.structured_output, dict)):
                record["status"] = "provider_error"
                attempts.append(record)
                final_status = "provider_error"
                continue  # one bounded retry for transient provider failures

            if isinstance(res.structured_output, dict):
                obj = res.structured_output
                record["parse_error"] = None
                record["extraction"] = "structured_output"
            else:
                parsed = parse_decision_text(res.text)
                record["parse_error"] = parsed.parse_error
                record["extraction"] = parsed.extraction
                obj = parsed.obj
                if obj is None:
                    record["status"] = "invalid_schema"
                    record["schema_errors"] = [{"code": parsed.parse_error or "no_json_object", "detail": res.text[:120]}]
                    attempts.append(record)
                    final_status = "invalid_schema"
                    schema_errors = record["schema_errors"]
                    continue

            errs = validate_decision(obj, plan_ids, hold_plan_id, allowed_ids, case_id)
            record["schema_errors"] = errs
            if not errs:
                decision = obj
                record["status"] = "ok"
                attempts.append(record)
                final_status = "ok"
                break

            record["status"] = "invalid_schema"
            attempts.append(record)
            final_status = "invalid_schema"
            schema_errors = errs

        out = {
            "status": final_status,
            "ok": final_status == "ok" and decision is not None,
            "provider": getattr(self.provider, "provider_name", ""),
            "model": self.provider.model,
            "decision": decision,
            "attempts": attempts,
            "attempt_count": len(attempts),
            "validation_errors": schema_errors,
            "usage": totals,
            "executable": attempts[-1]["executable"] if attempts else "",
        }
        return out
