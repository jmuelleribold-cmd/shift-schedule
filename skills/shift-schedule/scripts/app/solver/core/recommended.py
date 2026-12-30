"""Which schedule of a solve batch is recommended, and its figures."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduleSummary:
    result_name: str
    shifts: int
    people: int
    hours: float
    open_hours: float


def _shift_hours(time_range: str) -> float:
    try:
        start, end = time_range.split("-", 1)
        sh, sm = (int(x) for x in start.strip().split(":"))
        eh, em = (int(x) for x in end.strip().split(":"))
    except (ValueError, AttributeError):
        return 0.0
    minutes = (eh * 60 + em) - (sh * 60 + sm)
    if minutes <= 0:
        minutes += 24 * 60
    return minutes / 60.0


def summarize_result(name: str, result: dict, slot_minutes: int) -> ScheduleSummary | None:
    schedule = result.get("schedule") if isinstance(result, dict) else None
    if not isinstance(schedule, dict):
        return None
    shifts = 0
    hours = 0.0
    people = 0
    for days in schedule.values():
        if not isinstance(days, dict):
            continue
        worked = False
        for entries in days.values():
            for entry in entries if isinstance(entries, list) else []:
                if isinstance(entry, dict) and isinstance(entry.get("time"), str):
                    shifts += 1
                    hours += _shift_hours(entry["time"])
                    worked = True
        people += 1 if worked else 0
    breakdown = result.get("score_breakdown") if isinstance(result.get("score_breakdown"), dict) else {}
    under = breakdown.get("demand_under_coverage_total") or 0
    try:
        open_hours = float(under) * slot_minutes / 60.0
    except (TypeError, ValueError):
        open_hours = 0.0
    return ScheduleSummary(name, shifts, people, round(hours, 1), round(open_hours, 1))


def is_raised_caps_result(result: dict) -> bool:
    caps = result.get("demand_caps") if isinstance(result, dict) else None
    return isinstance(caps, dict) and caps.get("mode") == "raised"


def is_relaxed_relations_result(result: dict) -> bool:
    """The relaxed-relations alternative (solver/core/staffing_relations.py): it
    breaks a staffing ratio the owner set, so it is offered, never recommended."""
    block = result.get("staffing_relations") if isinstance(result, dict) else None
    return isinstance(block, dict) and block.get("mode") == "relaxed"


def is_offered_alternative(result: dict) -> bool:
    """A schedule that breaks one of the owner's own rules on purpose to give
    people more hours: shown as an alternative, never picked by default."""
    return is_raised_caps_result(result) or is_relaxed_relations_result(result)
