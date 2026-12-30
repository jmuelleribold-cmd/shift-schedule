"""How long will a solve take? — a cheap, self-calibrating estimate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from solver.core.solver_utils import FORMER_DAY_END_MINUTES

# --- Coefficients (see the module docstring for where they come from) -------

# What one batch on the Rust engine may take (engine.py runs it with this): the
# floor, enough for a small plan, and the ceiling for a large one. The first
# schedule is there after about 0.1 s in either case; the rest improves it.
RAPID_BATCH_SECONDS = 2.5
RAPID_MAX_BATCH_SECONDS = 10.0
# persons x positions x days that are worth one second of search.
RAPID_SIZE_PER_SECOND = 100
RELAXATION_BASE_SECONDS = 180
RELAXATION_MAX_SECONDS = 600


def relaxation_time_limit(size: int) -> int:
    """Seconds one relaxation task may run (meta_algorithm.relaxation_time_limit)."""
    return max(RELAXATION_BASE_SECONDS, min(RELAXATION_BASE_SECONDS + size // 10, RELAXATION_MAX_SECONDS))


def _count(items: Any) -> int:
    return len(items) if isinstance(items, list) else 0


def _slot_minutes(payload: dict) -> int:
    try:
        value = int(payload.get("timeSlotMinutes") or 15)
    except (TypeError, ValueError):
        value = 15
    return value if value in (15, 30, 60) else 15


def _hours(value: Any) -> float | None:
    """'HH:MM' (up to 36:00 on the logical day) -> hours, else None."""
    if not isinstance(value, str) or ":" not in value:
        return None
    try:
        hh, mm = value.strip().split(":", 1)
        return int(hh) + int(mm) / 60.0
    except ValueError:
        return None


def _window(start: float | None, end: float | None) -> tuple[float, float] | None:
    if start is None or end is None:
        return None
    if end <= start:
        end += 24.0
    return (start, end) if end > start else None


def _count_patterns(window_hours: float, low: float, high: float, slot_hours: float) -> int:
    """Start x length patterns of `low..high` hours fitting in a window."""
    count = 0
    length = low
    while length <= min(high, window_hours) + 1e-9:
        count += int((window_hours - length) / slot_hours + 1e-9) + 1
        length += slot_hours
    return count


@dataclass(frozen=True)
class PatternWorkload:
    # (person, position, day) triples the solver builds patterns for: the
    # person is available that day, may work the position, and the position
    # has operating hours that day (generate_patterns' own loop).
    active_pair_days: int
    # Mean start x length patterns per such triple, counted in the overlap of
    # the person's availability and the position's hours.
    mean_patterns: float


def _day_window(availability: dict, month_days: dict, day_key: str, skip_tail: bool = False):
    """(start, end, the job's demand spans, the end of the person's own window) of
    the hours one person can work one job that day, or None. `skip_tail`: without the hours after midnight that
    only let a night run on (period_payload._join_open_hours); they are no demand
    step."""
    requirements = month_days.get(day_key)
    entry = availability.get(day_key)
    if not requirements or not isinstance(entry, dict) or entry.get("status") != "Arbeiten":
        return None
    person_window = _window(_hours(entry.get("from")), _hours(entry.get("to")))
    spans = [
        _window(_hours(req.get("from")), _hours(req.get("to")))
        for req in requirements
        if isinstance(req, dict)
        and not (skip_tail and req.get("from") == "24:00" and not req.get("minPersons"))
    ]
    spans = [span for span in spans if span]
    if person_window is None or not spans:
        return None
    return (max(person_window[0], min(span[0] for span in spans)),
            min(person_window[1], max(span[1] for span in spans)), spans, person_window[1])


def pattern_workload(payload: dict) -> PatternWorkload:
    slot_hours = _slot_minutes(payload) / 60.0
    block_mode = (payload.get("RulesOverview") or {}).get("Bedarfsorientierte Schichtblöcke") == "Aktiv"
    people: dict[str, tuple[float, float, dict]] = {}
    for person in payload.get("persons") or []:
        if not isinstance(person, dict):
            continue
        try:
            high = float(person.get("maxShiftLength") or 0)
            low = float(person.get("minShiftLength") or 0) or high
        except (TypeError, ValueError):
            continue
        availability = person.get("monthAvailability")
        if high > 0 and isinstance(availability, dict):
            people[person.get("name")] = (low, high, availability)
    active = 0
    total = 0
    for position in payload.get("positions") or []:
        if not isinstance(position, dict) or position.get("auxiliaryTaskType"):
            continue  # aux jobs only ever extend a regular shift
        month_days = position.get("monthDays") or {}
        if not isinstance(month_days, dict):
            continue
        for name in set(position.get("allowedPersons") or []):
            if name not in people:
                continue
            low, high, availability = people[name]
            for day_key, requirements in month_days.items():
                window = _day_window(availability, month_days, day_key, skip_tail=block_mode)
                if window is None:
                    continue
                start, end, spans, available_until = window
                if end - start + 1e-9 < low:
                    continue
                if block_mode:
                    edges = sorted({t for span in spans for t in span if start <= t <= end} | {start, end})
                    segments = max(1, len(edges) - 1)
                    count = segments * (segments + 1) // 2
                else:
                    count = _count_patterns(end - start, low, high, slot_hours)
                    if available_until * 60 > FORMER_DAY_END_MINUTES and str(day_key).isdigit():
                        # Starts after midnight that the next day allows too are
                        # booked there (generate_patterns).
                        following = _day_window(availability, month_days, str(int(day_key) + 1))
                        if following is not None:
                            both = min(end, 24.0 + following[1]) - max(start, 24.0 + following[0])
                            count -= _count_patterns(both, low, high, slot_hours)
                if count <= 0:
                    continue
                active += 1
                total += count
    return PatternWorkload(active, total / active if active else 1.0)


def rapid_batch_seconds(size: int) -> float:
    """What one batch on the Rust engine may take for a plan of persons x positions x days."""
    return min(RAPID_MAX_BATCH_SECONDS, max(RAPID_BATCH_SECONDS, size / RAPID_SIZE_PER_SECOND))
