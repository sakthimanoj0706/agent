from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional

@dataclass
class RequestRow:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: Optional[float]
    incentive_cost_usd: Optional[float]
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

@dataclass
class ScopeRow:
    scope_id: str
    case_id: Optional[str]
    country: Optional[str]
    region: Optional[str]
    audience: Optional[str]
    platform: Optional[str]
    channel: Optional[str]
    device: Optional[str]
    os: Optional[str]
    language: Optional[str]
    age_band: Optional[str]
    eligible: Optional[int]
    max_spend_usd: Optional[float]

@dataclass
class AdRow:
    ad_id: str
    campaign_id: Optional[str]
    ad_copy: str
    cta: Optional[str]
    media_path: Optional[str]
    ad_source: str
    brand: Optional[str]

@dataclass
class DeliveryRow:
    delivery_id: str
    scope_id: str
    delivery_date: Optional[str]
    impressions: Optional[int]
    clicks: Optional[int]
    interactions: Optional[int]
    video_starts: Optional[int]
    spend_usd: float
    ad_id: str

@dataclass
class OutcomeRow:
    report_id: str
    delivery_id: str
    event: str
    stage: str
    count: Optional[int]
    reported_on: Optional[str]
    settles_on: Optional[str]
    measurement_definition: Optional[str]

@dataclass
class SecondaryRow:
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int]
    denominator: Optional[int]
    window_days: Optional[int]
    reported_on: Optional[str]
    settles_on: Optional[str]

@dataclass
class AdLimitRow:
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float]
    remaining_capacity: Optional[int]
    effective_on: Optional[str]
    reported_on: Optional[str]
    reason: Optional[str]

@dataclass
class ABTestRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: Optional[str]
    changed_element: Optional[str]
    held_fixed: Optional[str]
    reported_on: Optional[str]

@dataclass
class VideoSegmentRow:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: Optional[int]
    playbacks_at_end: Optional[int]
    cta_clicks: Optional[int]
    reported_on: Optional[str]

def _clean(v: Any):
    if isinstance(v, float) and v.is_integer():
        if abs(v) < 1e15:
            return int(v)
    return v

def money(v: float) -> float:
    return round(float(v) + 1e-9, 2)

def num(v: Optional[float], nd: int = 6):
    if v is None: return None
    return _clean(round(float(v) + 1e-9, nd))

def allocation_obj(ad_variant_id: str, scope_id: str, allocation_usd: float) -> dict:
    return {"ad_variant_id": ad_variant_id, "scope": {"scope_id": scope_id}, "allocation_usd": _clean(money(allocation_usd))}

def primary_metric(name: str, value: Optional[float], unit: str, status: str) -> dict:
    return {"name": name, "value": num(value), "unit": unit, "status": status}

def secondary_metric(name: str, value: Optional[float], unit: str, status: str, operator: str, limit: float, meets_limit: Optional[bool]) -> dict:
    return {"name": name, "value": num(value), "unit": unit, "status": status, "operator": operator, "limit": _clean(limit), "meets_limit": meets_limit}

def metric_obj(ad_variant_id: str, scope_id: str, primary: dict, secondary: dict) -> dict:
    return {"ad_variant_id": ad_variant_id, "scope": {"scope_id": scope_id}, "primary": primary, "secondary": secondary}

def creative_obj(ad_variant_id: Optional[str], element: str, proposed_change: str, reference: Optional[str]=None) -> dict:
    o = {"ad_variant_id": ad_variant_id, "element": element, "proposed_change": proposed_change}
    if reference is not None:
        o["reference"] = reference
    return o

def analyzed_comparison(comparison_id: str, arms: list[str], varied: list[str], held_fixed: list[str], finding: str) -> dict:
    return {"status":"analyzed","comparison_id":comparison_id,"arms":arms,"varied":varied,"held_fixed":held_fixed,"finding":finding}

def proposed_comparison(arms: list[str], varied: list[str], held_fixed: list[str], decision_rule: str, **extra: Any) -> dict:
    o = {"status":"proposed","comparison_id":None,"arms":arms,"varied":varied,"held_fixed":held_fixed,"decision_rule":decision_rule}
    for k in ["estimated_cost_usd","available_for_test_usd","fits_budget","fits_deadline"]:
        if k in extra and extra[k] is not None:
            o[k] = extra[k]
    return o

def evidence_obj(source_id: str, detail: str) -> dict:
    return {"source_id": source_id, "detail": detail}
