from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from ..model.schemas import OutcomeRow, SecondaryRow


@dataclass
class OutcomeSelection:
    status: str  # confirmed|pending|unavailable
    value: Optional[float]
    report: Optional[OutcomeRow]
    reason: str
    conflict: bool = False


@dataclass
class SecondarySelection:
    status: str
    numerator: Optional[int]
    denominator: Optional[int]
    value: Optional[float]
    report: Optional[SecondaryRow]
    reason: str
    conflict: bool = False


def _placeholder(md: str | None) -> bool:
    t = (md or "").lower()
    return ("dashboard placeholder" in t) or ("planning deck" in t) or ("estimated from funnel" in t)


def select_outcome(rows: list[OutcomeRow], success_event: str, as_of: str) -> OutcomeSelection:
    # only same event and outcome-stage rows are candidates for primary outcome
    relevant = [r for r in rows if r.event == success_event and r.stage == "outcome"]
    if not relevant:
        return OutcomeSelection("unavailable", None, None, "no_matching_outcome_rows")

    reported = [r for r in relevant if (r.reported_on or "") <= as_of]
    post_as_of = [r for r in relevant if r.reported_on and r.reported_on > as_of]
    # pending rows visible now? (reported by as_of but unsettled)
    pending = []
    confirmed = []
    for r in reported:
        if _placeholder(r.measurement_definition):
            continue
        has_val = r.count is not None
        settles_future = bool(r.settles_on and r.settles_on > as_of)
        if has_val and not settles_future:
            confirmed.append(r)
        else:
            # null value or settles in future => pending/unusable
            pending.append(r)

    # if no usable confirmed/pending after placeholder filter, consider non-placeholder reported
    if not confirmed and not pending:
        # maybe all placeholders; treat as unavailable unless there is a pending signal
        for r in reported:
            has_val = r.count is not None
            settles_future = bool(r.settles_on and r.settles_on > as_of)
            if not has_val or settles_future:
                pending.append(r)
        # no confirmed from placeholders

    confirmed.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))
    pending.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))

    # explicit final/replacement among confirmed
    finals = [r for r in confirmed if any(k in ((r.measurement_definition or "").lower()) for k in ["final", "signed review replacing", "after reconciliation", "after deduplication"])]
    if finals:
        chosen = finals[-1]
        # later pending conflict only if pending after chosen and no explicit void evidence
        later_pending = [r for r in pending if (r.reported_on or "", r.report_id) > (chosen.reported_on or "", chosen.report_id)]
        if later_pending:
            return OutcomeSelection("pending", None, later_pending[-1], "later_pending_conflict_after_confirmed", True)
        return OutcomeSelection("confirmed", float(chosen.count), chosen, "final_or_replacement_confirmed", False)

    if confirmed:
        chosen = confirmed[-1]
        later_pending = [r for r in pending if (r.reported_on or "", r.report_id) > (chosen.reported_on or "", chosen.report_id)]
        if later_pending:
            # Frozen rule: do not let later pending supersede earlier confirmed without evidence.
            # But mark conflict; conservative handling uses pending to avoid overclaim.
            return OutcomeSelection("pending", None, later_pending[-1], "later_pending_conflict_after_confirmed", True)
        return OutcomeSelection("confirmed", float(chosen.count), chosen, "latest_confirmed", False)

    if pending:
        return OutcomeSelection("pending", None, pending[-1], "pending_report", False)

    # reported rows existed but none usable; if post-as_of exists only, unavailable
    if post_as_of:
        return OutcomeSelection("unavailable", None, None, "only_post_as_of_reports")
    return OutcomeSelection("unavailable", None, None, "no_usable_outcome_report")


def select_secondary(rows: list[SecondaryRow], metric: str, as_of: str) -> SecondarySelection:
    relevant = [r for r in rows if r.metric == metric]
    if not relevant:
        return SecondarySelection("unavailable", None, None, None, None, "no_matching_secondary_rows")
    reported = [r for r in relevant if (r.reported_on or "") <= as_of]
    pending = []
    confirmed = []
    for r in reported:
        has_val = r.numerator is not None and r.denominator is not None
        settles_future = bool(r.settles_on and r.settles_on > as_of)
        if has_val and not settles_future:
            confirmed.append(r)
        else:
            pending.append(r)
    confirmed.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))
    pending.sort(key=lambda r: (r.reported_on or "", r.settles_on or "", r.report_id))

    if confirmed:
        chosen = confirmed[-1]
        later_pending = [r for r in pending if (r.reported_on or "", r.report_id) > (chosen.reported_on or "", chosen.report_id)]
        if later_pending:
            return SecondarySelection("pending", later_pending[-1].numerator, later_pending[-1].denominator, None, later_pending[-1], "later_pending_conflict_after_confirmed", True)
        denom = float(chosen.denominator or 0)
        if denom <= 0:
            return SecondarySelection("unavailable", chosen.numerator, chosen.denominator, None, chosen, "zero_denominator", False)
        val = float(chosen.numerator or 0) / denom * 100.0
        return SecondarySelection("confirmed", chosen.numerator, chosen.denominator, val, chosen, "latest_confirmed", False)

    if pending:
        p = pending[-1]
        return SecondarySelection("pending", p.numerator, p.denominator, None, p, "pending_report", False)
    return SecondarySelection("unavailable", None, None, None, None, "no_usable_secondary_report")
