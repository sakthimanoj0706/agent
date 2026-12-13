from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from ..model.schemas import ScopeRow, AdLimitRow


@dataclass
class CapDecision:
    amount_usd: float
    blocked: bool
    reason: str
    source: str
    limit_id: Optional[str] = None


def effective_ad_limit(limits: list[AdLimitRow], as_of: str) -> Optional[AdLimitRow]:
    eligible = []
    for lim in limits:
        eff = lim.effective_on or lim.reported_on
        if eff and eff <= as_of:
            eligible.append(lim)
    if not eligible:
        return None
    eligible.sort(key=lambda l: (l.effective_on or "", l.reported_on or "", l.limit_id))
    return eligible[-1]


def cap_for_candidate(scope: ScopeRow, limits: list[AdLimitRow], request_budget: float, as_of: str) -> CapDecision:
    if scope.eligible != 1:
        return CapDecision(0.0, True, "scope_ineligible", "case_scopes.eligible")
    if scope.max_spend_usd is not None and float(scope.max_spend_usd) <= 0:
        return CapDecision(0.0, True, "scope_max_spend_zero_or_negative", "case_scopes.max_spend_usd")

    lim = effective_ad_limit(limits, as_of)
    if lim is not None:
        if lim.max_spend_usd is not None and float(lim.max_spend_usd) <= 0:
            return CapDecision(0.0, True, "ad_limit_max_spend_zero", f"ad_limits.max_spend_usd:{lim.limit_id}", lim.limit_id)
        # ambiguous remaining_capacity: only block when explicitly zero and no positive max spend known
        if lim.remaining_capacity is not None and int(lim.remaining_capacity) == 0 and (lim.max_spend_usd is None or float(lim.max_spend_usd) <= 0):
            return CapDecision(0.0, True, "ad_limit_remaining_capacity_zero", f"ad_limits.remaining_capacity:{lim.limit_id}", lim.limit_id)

    caps = [float(request_budget)]
    sources = ["request.budget_usd"]
    if scope.max_spend_usd is not None:
        caps.append(float(scope.max_spend_usd))
        sources.append(f"case_scopes.max_spend_usd:{scope.scope_id}")
    if lim is not None and lim.max_spend_usd is not None:
        caps.append(float(lim.max_spend_usd))
        sources.append(f"ad_limits.max_spend_usd:{lim.limit_id}")

    amount = max(0.0, min(caps))
    reason = "bounded"
    if scope.max_spend_usd is None and (lim is None or lim.max_spend_usd is None):
        reason = "budget_only_no_scope_or_ad_usd_cap"
    return CapDecision(amount, amount <= 0, reason, "+".join(sources), lim.limit_id if lim else None)
