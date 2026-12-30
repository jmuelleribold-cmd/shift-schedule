"""The "raised caps" alternative: a schedule that may go OVER the owner's
maxPersons caps so people below their target hours get the hours they want."""
from __future__ import annotations

import math
from typing import Any, Iterable

# How far one cap may be raised: a quarter of it, at least one person
# (cap 1-4 -> +1, 5-8 -> +2, 12 -> +3). Big enough to show what more hours
# would take, small enough that a raised shift still looks like the owner's.
RAISE_SHARE = 0.25
RAISE_MIN_EXTRA = 1

TASK_NAME = "opt_raised_caps"


def raise_allowance(cap: float) -> int:
    """How many people ABOVE `cap` the raised-caps task may schedule. A cap
    of 0 (or less) is never raised — nobody was meant to work there."""
    if cap is None or cap <= 0 or not math.isfinite(cap):
        return 0
    return max(RAISE_MIN_EXTRA, math.ceil(RAISE_SHARE * cap - 1e-9))


def _finite_cap(window: Any) -> float | None:
    if not isinstance(window, dict):
        return None
    raw = window.get("maxPersons")
    if raw in (None, ""):
        return None
    try:
        cap = float(raw)
    except (TypeError, ValueError):
        return None
    return cap if math.isfinite(cap) and cap > 0 else None


def _has_cap(month_days: Any) -> bool:
    if not isinstance(month_days, dict):
        return False
    return any(
        _finite_cap(window) is not None
        for windows in month_days.values()
        if isinstance(windows, list)
        for window in windows
    )


def _hours(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", ".") or 0)
        except ValueError:
            return 0.0
    return 0.0


def should_offer_raised_caps(payload: dict) -> bool:
    """True when a cap could be what keeps someone under target: some job
    (or pooled demand group) has a finite maxPersons AND a person with target
    hours may work it. Otherwise the extra task could not change anything."""
    if not isinstance(payload, dict):
        return False
    with_target = {
        person.get("name")
        for person in payload.get("persons", []) or []
        if isinstance(person, dict) and _hours(person.get("hours", 0)) > 0
    }
    if not with_target:
        return False
    allowed_by_job: dict[str, set] = {}
    for position in payload.get("positions", []) or []:
        if not isinstance(position, dict):
            continue
        allowed = set(position.get("allowedPersons", []) or [])
        allowed_by_job[position.get("name")] = allowed
        if allowed & with_target and _has_cap(position.get("monthDays")):
            return True
    for group in payload.get("demandGroups", []) or []:
        if not isinstance(group, dict) or not _has_cap(group.get("monthDays")):
            continue
        members = set()
        for job in group.get("positions", []) or []:
            members |= allowed_by_job.get(job, set())
        if members & with_target:
            return True
    return False


def summarize_raises(rows: Iterable[tuple], slot_minutes: int) -> dict:
    """Solver rows -> the result's `demand_caps` block."""
    minutes = max(1, int(slot_minutes or 15))
    by_key: dict[tuple, list[tuple]] = {}
    over_person_hours = 0.0
    for kind, name, day, slot, cap, staffed in rows:
        extra = staffed - cap
        if extra <= 0:
            continue
        over_person_hours += extra * minutes / 60.0
        by_key.setdefault((kind, name, int(day)), []).append((int(slot), cap, staffed))

    raises = []
    for (kind, name, day), slots in sorted(by_key.items(), key=lambda item: (item[0][2], item[0][1], item[0][0])):
        slots.sort()
        start = prev = None
        current = None
        for slot, cap, staffed in slots + [(None, None, None)]:
            if start is not None and (slot != prev + 1 or (cap, staffed) != current):
                raises.append({
                    "kind": kind,
                    "name": name,
                    "day": day,
                    "from": _clock(start * minutes),
                    "to": _clock((prev + 1) * minutes),
                    "cap": _int_or_float(current[0]),
                    "staffed": _int_or_float(current[1]),
                })
                start = None
            if slot is None:
                break
            if start is None:
                start, current = slot, (cap, staffed)
            prev = slot

    return {
        "mode": "raised",
        "share": RAISE_SHARE,
        "min_extra": RAISE_MIN_EXTRA,
        "raises": raises,
        "over_person_hours": round(over_person_hours, 2),
    }


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _int_or_float(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value
