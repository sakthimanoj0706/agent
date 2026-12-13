from __future__ import annotations
import csv
import json
from pathlib import Path

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _json_cell(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def write_output(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in OUTPUT_COLUMNS}
            for k in OUTPUT_COLUMNS:
                if k.endswith("_json"):
                    out[k] = _json_cell(out[k] if out[k] not in (None, "") else [])
            # unallocated_budget_usd numeric as plain string
            v = out["unallocated_budget_usd"]
            if isinstance(v, float):
                if abs(v - round(v)) < 1e-9:
                    out["unallocated_budget_usd"] = str(int(round(v)))
                else:
                    out["unallocated_budget_usd"] = f"{v:.2f}".rstrip("0").rstrip(".")
            w.writerow(out)
