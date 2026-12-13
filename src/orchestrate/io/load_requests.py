from __future__ import annotations
import csv
from pathlib import Path
from ..model.schemas import RequestRow


def _f(v: str):
    v = (v or "").strip()
    return float(v) if v else None


def load_requests(path: Path) -> list[RequestRow]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        out.append(RequestRow(
            case_id=r["case_id"].strip(),
            campaign_id=r["campaign_id"].strip(),
            question=r["question"],
            as_of=r["as_of"].strip(),
            decision_deadline=r["decision_deadline"].strip(),
            budget_usd=float(r["budget_usd"]),
            objective=r["objective"].strip(),
            success_event=r["success_event"].strip(),
            outcome_value_usd=_f(r.get("outcome_value_usd", "")),
            incentive_cost_usd=_f(r.get("incentive_cost_usd", "")),
            secondary_metric=r["secondary_metric"].strip(),
            secondary_operator=r["secondary_operator"].strip(),
            secondary_limit_pct=float(r["secondary_limit_pct"]),
        ))
    return out
