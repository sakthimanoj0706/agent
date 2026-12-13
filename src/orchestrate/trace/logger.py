from __future__ import annotations
import json
from pathlib import Path
from typing import Any


class TraceLogger:
    def __init__(self, traces_dir: Path, provider_name: str = "antigravity-cli"):
        self.traces_dir = traces_dir
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.provider_name = provider_name
        self.usage: list[dict[str, Any]] = []
        self.decision_counts: dict[str, int] = {"llm": 0, "deterministic": 0, "fallback": 0}
        self.quota_checks: list[dict[str, Any]] = []
        self.quota_stop_reason: Optional[str] = None

    def write_case(self, case_id: str, payload: dict[str, Any]) -> None:
        p = self.traces_dir / f"{case_id}.trace.json"
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_usage(self, record: dict[str, Any]) -> None:
        self.usage.append(record)

    def record_decision_source(self, source: str) -> None:
        self.decision_counts[source] = self.decision_counts.get(source, 0) + 1

    @staticmethod
    def _agg(records: list[dict[str, Any]]) -> dict[str, Any]:
        total_in = sum(int(u.get("input_tokens", 0) or 0) for u in records)
        total_out = sum(int(u.get("output_tokens", 0) or 0) for u in records)
        total_reason = sum(int(u.get("reasoning_tokens", 0) or 0) for u in records)
        total_cached = sum(int(u.get("cached_read_tokens", 0) or 0) for u in records)
        total_tok = sum(
            int(u["total_tokens"]) if u.get("total_tokens") is not None
            else (int(u.get("input_tokens", 0) or 0) + int(u.get("output_tokens", 0) or 0) + int(u.get("reasoning_tokens", 0) or 0))
            for u in records
        )
        calls = sum(int(u.get("attempts", 0) or 0) for u in records)
        cost = sum(float(u.get("cost", 0) or 0) for u in records)
        return {
            "cases": len(records),
            "model_calls": calls,
            "input_tokens": total_in,
            "output_tokens": total_out,
            "reasoning_tokens": total_reason,
            "cached_read_tokens": total_cached,
            "total_tokens": total_tok,
            "reported_cost_usd": cost,
        }

    def usage_summary(self) -> dict[str, Any]:
        reused = [u for u in self.usage if u.get("reused_from_slice")]
        new_prod = [u for u in self.usage if not u.get("reused_from_slice")]
        comb = self._agg(self.usage)
        models = sorted({str(u.get("model")) for u in self.usage if u.get("model")})
        providers = sorted({str(u.get("provider") or self.provider_name) for u in self.usage if (u.get("provider") or self.provider_name)})
        return {
            "provider": ", ".join(providers) if providers else self.provider_name,
            "models": models,
            "model_calls": comb["model_calls"],
            "cases_instrumented": len(self.usage),
            "input_tokens": comb["input_tokens"],
            "output_tokens": comb["output_tokens"],
            "reasoning_tokens": comb["reasoning_tokens"],
            "cached_read_tokens": comb["cached_read_tokens"],
            "total_tokens": comb["total_tokens"],
            "reported_cost_usd": comb["reported_cost_usd"],
            "reused_slice": self._agg(reused),
            "new_production": self._agg(new_prod),
            "decision_counts": dict(self.decision_counts),
            "quota_checks": list(self.quota_checks),
            "quota_stop_reason": self.quota_stop_reason,
            "cost_note": (
                "Antigravity CLI reports token counts (with cache_read_tokens and thinking_tokens subsets, not double-counted in total_tokens) "
                "and account quota percentage without USD billing; reused slice calls are separated from new production calls."
            ),
            "calls": self.usage,
        }
