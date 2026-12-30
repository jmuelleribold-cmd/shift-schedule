"""Checks a finished schedule against every rule, separately from the solvers."""
from __future__ import annotations

import calendar
import datetime
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal

from solver.core import matrix_memo
from solver.core.solver_utils import (
    FORMER_DAY_END_MINUTES, LOGICAL_DAY_END_MINUTES, day_row_layout,
)


MINUTES_PER_SLOT = 15
PREFERENCE_MIN, PREFERENCE_MAX = -3, 3
PREFERENCE_MIN_PREFER_ONLY = 0
DEFAULT_MAX_CONSECUTIVE_DAYS = 6
DEFAULT_SUPERVISION_THRESHOLD = 0.75

# Tolerances.
EPS = 1e-6
STAT_EPS = 0.05

MONTH_NAME_TO_NUMBER = {
    "Januar": 1, "Februar": 2, "März": 3, "April": 4, "Mai": 5, "Juni": 6,
    "Juli": 7, "August": 8, "September": 9, "Oktober": 10,
    "November": 11, "Dezember": 12,
}
NUMBER_TO_MONTH_NAME = {v: k for k, v in MONTH_NAME_TO_NUMBER.items()}

SLACK_MODE_CATEGORIES: dict[str, set[str]] = {
    "none": set(),
    "protect_workers": {"demand", "shift_count", "staffing_relation"},
    "cover_demand": {
        "target_hours", "shift_count", "rest_time", "free_days", "consecutive",
        "max_consecutive_work", "max_weekend_days",
        "max_special_fairness_days", "supervision",
    },
    "balanced": {
        "demand", "staffing_relation", "target_hours", "shift_count", "rest_time", "free_days", "consecutive",
        "max_consecutive_work", "max_weekend_days",
        "max_special_fairness_days", "supervision",
    },
    "relax_supervision": {"supervision"},
}


# Data types

Severity = Literal["hard", "soft", "expected", "info"]


@dataclass(frozen=True)
class Violation:
    constraint: str
    severity: Severity
    person: str | None
    day: int | None
    message: str
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Shift:
    person: str
    day: int           # 1..31
    weekday: int       # 0=Mon..6=Sun
    start_min: int     # minutes since 00:00
    end_min: int       # 1440 if shift ends at midnight
    duration_min: int
    position: str

    @property
    def start_slot(self) -> int:
        return self.start_min // MINUTES_PER_SLOT

    @property
    def end_slot(self) -> int:
        return self.end_min // MINUTES_PER_SLOT


@dataclass
class VerificationReport:
    task_name: str | None = None
    status: str | None = None
    slack_mode: str | None = None
    hard_violations: list[Violation] = field(default_factory=list)
    soft_violations: list[Violation] = field(default_factory=list)
    expected_violations: list[Violation] = field(default_factory=list)
    skipped_checks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.hard_violations

    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"[{verdict}] task={self.task_name} status={self.status} "
            f"slack={self.slack_mode} "
            f"hard={len(self.hard_violations)} "
            f"soft={len(self.soft_violations)} "
            f"expected={len(self.expected_violations)} "
            f"skipped={len(self.skipped_checks)}"
        )


@dataclass
class _Indices:
    """Pre-built lookups passed to every check function."""
    persons_by_name: dict[str, dict]
    positions_by_name: dict[str, dict]
    year: int
    month: int
    num_days: int
    dates: list
    day_weekdays: dict[int, int]
    day_to_key: dict[int, str]
    key_to_day: dict[str, int]
    weekend_pairs: list[tuple[int, ...]]
    weekend_day_set: set[int]
    special_day_set: set[int]
    fairness_day_set: set[int]


# Helpers

def parse_hhmm(s: str) -> int:
    """'HH:MM' -> minutes since 00:00. Accepts '24:00' as 1440."""
    if not isinstance(s, str) or ":" not in s:
        raise ValueError(f"bad time string: {s!r}")
    hh, mm = s.split(":", 1)
    return int(hh) * 60 + int(mm)


def parse_time_range(token: str) -> tuple[int, int]:
    """'08:00-16:00' -> (480, 960). '22:00-00:00' -> (1320, 1440)."""
    if not isinstance(token, str) or "-" not in token:
        raise ValueError(f"bad time range: {token!r}")
    start_s, end_s = token.split("-", 1)
    start = parse_hhmm(start_s)
    end = parse_hhmm(end_s)
    if end == 0 and start > 0:
        end = 1440
    return start, end


def parse_window(start: Any, end: Any) -> tuple[int, int]:
    """A window the PAYLOAD states (availability, demand, a pin) -> minutes.
    Unlike a schedule entry it may be written in plain clock times, which the
    solver lifts over midnight ('23:00'-'07:00' = 23:00-31:00)."""
    start_min, end_min = parse_time_range(f"{start}-{end}")
    return start_min, end_min + 1440 if end_min < start_min else end_min


def parse_hours(value: Any) -> float:
    """Mirrors backend parse_hours_value (lines 87-101). Accepts int/float/str."""
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", ".")
        if not cleaned:
            return 0.0
        try:
            return float(cleaned)
        except ValueError:
            return 0.0
    return 0.0


def german_day_key(day: int, month: int) -> str:
    return f"{day}.{NUMBER_TO_MONTH_NAME[month]}"


def parse_german_day_key(key: str) -> int:
    """'12.Mai' -> 12. Tolerant of bare-number strings ('12' -> 12)."""
    if "." in key:
        return int(key.split(".", 1)[0])
    return int(key)


def payload_dates(payload: dict) -> list[datetime.date]:
    raw_start = payload.get("startDate")
    num_days = payload.get("numDays")
    if isinstance(raw_start, str) and isinstance(num_days, int) and num_days >= 1:
        parts = raw_start.split("-")
        if len(parts) == 3:
            try:
                start = datetime.date(int(parts[0]), int(parts[1]), int(parts[2]))
                return [start + datetime.timedelta(days=i) for i in range(num_days)]
            except ValueError:
                pass
    year = int(payload.get("year", 2026))
    month = int(payload.get("month", 1))
    num = calendar.monthrange(year, month)[1]
    return [datetime.date(year, month, d) for d in range(1, num + 1)]


def weekend_pairs_from_dates(dates: list[datetime.date]) -> list[tuple[int, ...]]:
    """Weekend days of the span as period-day-index tuples: every (Sat, Sun)
    pair plus a 1-tuple for an edge Saturday/Sunday without its partner."""
    groups: list[tuple[int, ...]] = []
    index = 1
    while index <= len(dates):
        weekday = dates[index - 1].weekday()
        if weekday == 5:
            if index + 1 <= len(dates):
                groups.append((index, index + 1))
                index += 2
                continue
            groups.append((index,))
        elif weekday == 6:
            groups.append((index,))
        index += 1
    return groups


def special_fairness_days(payload: dict, dates: list[datetime.date] | None = None) -> set[int]:
    """payload['specialFairnessDates'] (ISO YYYY-MM-DD) as period-day indices."""
    if dates is None:
        dates = payload_dates(payload)
    date_to_day = {date: index for index, date in enumerate(dates, start=1)}
    out: set[int] = set()
    for raw in payload.get("specialFairnessDates") or []:
        if not isinstance(raw, str):
            continue
        parts = raw.split("-")
        if len(parts) != 3:
            continue
        try:
            parsed = datetime.date(int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            continue
        day = date_to_day.get(parsed)
        if day is not None:
            out.add(day)
    return out


def parse_fairness_groups(rules_overview: dict) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    if not isinstance(rules_overview, dict):
        return groups
    for key, value in rules_overview.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if not key.strip().startswith("-> Fairness Gruppe"):
            continue
        if not value.startswith("Aktiv:"):
            continue
        names_str = value.replace("Aktiv:", "").strip()
        members = [n.strip() for n in names_str.split(",") if n.strip()]
        if len(members) >= 2:
            group_id = key.strip().lstrip("- >").strip()
            groups[group_id] = members
    return groups


def is_rule_active(payload: dict, key: str) -> bool:
    rules = payload.get("RulesOverview") or {}
    return rules.get(key, "Nicht Aktiv") == "Aktiv"


def is_fairness_active(payload: dict) -> bool:
    return (
        is_rule_active(payload, "Wochenend-Strategie & Fairness")
        or is_rule_active(payload, "Wochenend-Fairness")
    )


def expected_violation_categories(result: dict) -> set[str]:
    """Categories the solver was allowed to soften in this run."""
    mode = result.get("slack_mode") or "none"
    categories = SLACK_MODE_CATEGORIES.get(mode, set())
    if result.get("solve_mode") == "rest_time_only":
        # Accurate mode keeps rest time HARD under every slack_mode (a slack
        # on the occupancy clique could buy physical overlap), so a rest
        # violation there is a real bug — never demote it to "expected".
        categories = categories - {"rest_time"}
    if raised_cap_allowance(result) is not None:
        # The raised-caps alternative may go over maxPersons, but only within
        # the allowance it declares (check_demand grades anything beyond it
        # as a plain, never-relaxed demand_over).
        categories = categories | {"demand_cap"}
    relations = result.get("staffing_relations") if isinstance(result, dict) else None
    if isinstance(relations, dict) and relations.get("mode") == "relaxed":
        # The relaxed-relations alternative may break a HARD staffing
        # relation (check_staffing_relations_report pins what it declares).
        categories = categories | {"staffing_relation"}
    return categories


def raised_cap_allowance(result: dict) -> Callable[[float], int] | None:
    caps = result.get("demand_caps") if isinstance(result, dict) else None
    if not isinstance(caps, dict) or caps.get("mode") != "raised":
        return None
    try:
        share = min(max(float(caps.get("share", 0)), 0.0), 0.5)
        min_extra = min(max(int(caps.get("min_extra", 0)), 0), 1)
    except (TypeError, ValueError):
        return None

    def allowance(cap: float) -> int:
        if cap <= 0 or not math.isfinite(cap):
            return 0
        return max(min_extra, math.ceil(share * cap - 1e-9))

    return allowance


def _build_indices(payload: dict) -> _Indices:
    dates = payload_dates(payload)
    pairs = weekend_pairs_from_dates(dates)
    weekend_set = {d for pair in pairs for d in pair}
    special_set = special_fairness_days(payload, dates)
    day_to_key = {
        index: german_day_key(date.day, date.month)
        for index, date in enumerate(dates, start=1)
    }
    key_to_day = {key: index for index, key in day_to_key.items()}
    return _Indices(
        persons_by_name={p["name"]: p for p in payload.get("persons", []) if p.get("name")},
        positions_by_name={p["name"]: p for p in payload.get("positions", []) if p.get("name")},
        year=dates[0].year,
        month=dates[0].month,
        num_days=len(dates),
        dates=dates,
        day_weekdays={index: date.weekday() for index, date in enumerate(dates, start=1)},
        day_to_key=day_to_key,
        key_to_day=key_to_day,
        weekend_pairs=pairs,
        weekend_day_set=weekend_set,
        special_day_set=special_set,
        fairness_day_set=weekend_set | special_set,
    )


def flatten_schedule(payload: dict, result: dict) -> list[Shift]:
    """Walk result['schedule'] into a flat, sorted (person, day, start) Shift list."""
    dates = payload_dates(payload)
    schedule = result.get("schedule") or {}
    shifts: list[Shift] = []
    for person, by_day in schedule.items():
        if not isinstance(by_day, dict):
            continue
        for day_key, entries in by_day.items():
            try:
                day = int(day_key)
            except (TypeError, ValueError):
                continue
            if not isinstance(entries, list):
                continue
            # Out-of-span days keep a synthetic weekday so the Shift still
            # exists for check_schema_integrity to flag.
            wd = dates[day - 1].weekday() if 1 <= day <= len(dates) else (day - 1) % 7
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                time_token = entry.get("time")
                position = entry.get("position") or entry.get("job")
                if not time_token or not position:
                    continue
                try:
                    start, end = parse_time_range(time_token)
                except (ValueError, KeyError):
                    continue
                shifts.append(Shift(
                    person=person, day=day, weekday=wd,
                    start_min=start, end_min=end,
                    duration_min=end - start, position=position,
                ))
    shifts.sort(key=lambda s: (s.person, s.day, s.start_min))
    return shifts


def _shifts_by_person(shifts: Iterable[Shift]) -> dict[str, list[Shift]]:
    out: dict[str, list[Shift]] = defaultdict(list)
    for s in shifts:
        out[s.person].append(s)
    return out


def _shifts_by_person_day(shifts: Iterable[Shift]) -> dict[tuple[str, int], list[Shift]]:
    out: dict[tuple[str, int], list[Shift]] = defaultdict(list)
    for s in shifts:
        out[(s.person, s.day)].append(s)
    return out


def aux_positions(payload: dict) -> dict[str, str]:
    """position name -> "opening" | "closing" for auxiliary positions."""
    out: dict[str, str] = {}
    for position in payload.get("positions") or []:
        kind = position.get("auxiliaryTaskType")
        name = position.get("name")
        if name and kind in ("opening", "closing"):
            out[name] = kind
    return out


def merge_aux_pieces(payload: dict, shifts: list[Shift]) -> list[Shift]:
    """Fold auxiliary pieces into the regular shift they were generated with."""
    aux = aux_positions(payload)
    if not aux:
        return list(shifts)
    merged: list[Shift] = []
    for (person, day), entries in _shifts_by_person_day(shifts).items():
        regular = [s for s in entries if s.position not in aux]
        pieces = [s for s in entries if s.position in aux]
        consumed: set[int] = set()
        for reg in regular:
            start, end = reg.start_min, reg.end_min
            for i, piece in enumerate(pieces):
                if i in consumed:
                    continue
                kind = aux[piece.position]
                if kind == "opening" and piece.end_min == start:
                    start = piece.start_min
                    consumed.add(i)
                elif kind == "closing" and piece.start_min == end:
                    end = piece.end_min
                    consumed.add(i)
            merged.append(Shift(
                person=person, day=day, weekday=reg.weekday,
                start_min=start, end_min=end, duration_min=end - start,
                position=reg.position,
            ))
        merged.extend(piece for i, piece in enumerate(pieces) if i not in consumed)
    merged.sort(key=lambda s: (s.person, s.day, s.start_min))
    return merged


def job_hours(position: dict, day: int, idx: _Indices) -> tuple[int, int] | None:
    """First and last minute the job is staffed on `day`, None on a day it is closed."""
    month_days = position.get("monthDays") or {}
    spans = []
    for row in month_days.get(idx.day_to_key.get(day, "")) or month_days.get(str(day)) or []:
        try:
            spans.append(parse_window(row.get("from", ""), row.get("to", "")))
        except (ValueError, TypeError, AttributeError):
            continue
    return (min(s[0] for s in spans), max(s[1] for s in spans)) if spans else None


def wall_clock(day: int, start_min: int, end_min: int) -> tuple[int, int]:
    """A shift's (start, end) in minutes since the window's first midnight."""
    return (day - 1) * 1440 + start_min, (day - 1) * 1440 + end_min


def pre_assigned_shapes(payload: dict) -> set[tuple[str, int, int, int]]:
    """{(person, day, start, end)} of every pre-assigned shift. A shape is honoured
    outside the rules on the pin's own day only: booked on the other day that has
    those hours, it is an ordinary shift of that day."""
    out: set[tuple[str, int, int, int]] = set()
    for person in payload.get("persons", []):
        name = person.get("name")
        for pre in person.get("preAssignedShifts") or []:
            try:
                start, end = parse_window(pre.get("from", ""), pre.get("to", ""))
            except (ValueError, TypeError):
                continue
            day = pre.get("day")
            if isinstance(day, int):
                out.add((name, day, start, end))
    return out


def _paid_vacation_days(person: dict) -> int:
    avail = person.get("monthAvailability") or {}
    return sum(
        1 for entry in avail.values()
        if isinstance(entry, dict) and parse_hours(entry.get("vacationHours (day)")) > 0
    )


def _person_free_days_value(person: dict) -> int | None:
    raw = person.get("Freie Tage pro Woche")
    if isinstance(raw, str) and raw.strip().lower() == "egal":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


# 0. Schema integrity (defense-in-depth — solver should never emit any of these)

def check_schema_integrity(payload, shifts, result, idx) -> list[Violation]:
    """Reject schedule entries that reference unknown persons/positions, sit
    outside availability or the job's hours, end after the logical day, exceed
    shift-length limits, or have non-positive duration. The solver never emits
    these, so any hit is a real bug or a corrupted result file."""
    out: list[Violation] = []
    aux = aux_positions(payload)
    pinned = pre_assigned_shapes(payload)
    for s in shifts:
        if s.duration_min <= 0:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day}: shift {s.start_min}-{s.end_min} "
                         f"has non-positive duration {s.duration_min}min"),
                detail={"start_min": s.start_min, "end_min": s.end_min,
                        "duration_min": s.duration_min},
            ))
            continue
        if s.end_min > LOGICAL_DAY_END_MINUTES:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day}: shift {s.start_min}-{s.end_min} ends after "
                         f"12:00 the next day ({LOGICAL_DAY_END_MINUTES}min)"),
                detail={"start_min": s.start_min, "end_min": s.end_min},
            ))

        person = idx.persons_by_name.get(s.person)
        if person is None:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=f"schedule references unknown person {s.person!r}",
            ))
            continue

        position = idx.positions_by_name.get(s.position)
        if position is None:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=f"schedule references unknown position {s.position!r}",
                detail={"position": s.position},
            ))
            continue

        allowed = set(position.get("allowedPersons") or [])
        if allowed and s.person not in allowed:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} assigned to {s.position} but not in "
                         f"allowedPersons {sorted(allowed)}"),
                detail={"position": s.position, "allowed": sorted(allowed)},
            ))

        # A shift lies within the job's hours of its day, an auxiliary piece is
        # that day's whole window. Only a pinned shape is honoured outside them.
        hours = job_hours(position, s.day, idx)
        if s.position in aux:
            inside = hours == (s.start_min, s.end_min)
        else:
            inside = (hours is not None and hours[0] <= s.start_min and s.end_min <= hours[1]
                      or (s.person, s.day, s.start_min, s.end_min) in pinned)
        if not inside:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day} shift {s.start_min}-{s.end_min} "
                         f"outside the hours of {s.position} ({hours})"),
                detail={"position": s.position, "shift_start": s.start_min, "shift_end": s.end_min,
                        "hours": hours},
            ))

        avail = person.get("monthAvailability") or {}
        day_info = avail.get(idx.day_to_key.get(s.day, "")) or avail.get(str(s.day))
        if isinstance(day_info, dict):
            status = day_info.get("status")
            if status in ("Frei", "Urlaub"):
                out.append(Violation(
                    constraint="schema", severity="hard",
                    person=s.person, day=s.day,
                    message=f"{s.person} d{s.day} scheduled on a {status!r} day",
                    detail={"status": status},
                ))
            else:
                try:
                    avail_start, avail_end = parse_window(
                        day_info.get("from", "00:00"), day_info.get("to", "00:00"))
                    if s.start_min < avail_start or s.end_min > avail_end:
                        out.append(Violation(
                            constraint="schema", severity="hard",
                            person=s.person, day=s.day,
                            message=(f"{s.person} d{s.day} shift {s.start_min}-{s.end_min} "
                                     f"outside availability {avail_start}-{avail_end}"),
                            detail={"shift_start": s.start_min, "shift_end": s.end_min,
                                    "avail_start": avail_start, "avail_end": avail_end},
                        ))
                except (ValueError, TypeError):
                    pass

    if is_rule_active(payload, "Bedarfsorientierte Schichtblöcke"):
        return out
    for s in merge_aux_pieces(payload, shifts):
        if s.duration_min <= 0:
            continue
        person = idx.persons_by_name.get(s.person)
        if person is None:
            continue
        if (s.person, s.day, s.start_min, s.end_min) in pinned:
            continue
        try:
            min_shift_h = parse_hours(person.get("minShiftLength"))
            max_shift_h = parse_hours(person.get("maxShiftLength"))
        except (TypeError, ValueError):
            min_shift_h = max_shift_h = 0
        min_shift_min = int(min_shift_h * 60)
        max_shift_min = int(max_shift_h * 60)
        if min_shift_min > 0 and s.duration_min < min_shift_min:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day} shift {s.duration_min}min "
                         f"< minShiftLength {min_shift_min}min"),
                detail={"duration_min": s.duration_min,
                        "min_shift_min": min_shift_min},
            ))
        if max_shift_min > 0 and s.duration_min > max_shift_min:
            out.append(Violation(
                constraint="schema", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day} shift {s.duration_min}min "
                         f"> maxShiftLength {max_shift_min}min"),
                detail={"duration_min": s.duration_min,
                        "max_shift_min": max_shift_min},
            ))
    return out


# 1. Pre-assigned shifts

def check_pre_assigned_shifts(payload, shifts, result, idx) -> list[Violation]:
    """Every preAssignedShifts entry must appear in the schedule, at its hours on
    the wall clock: one pinned at 25:00 may be booked as 01:00 of the next day."""
    by_person = _shifts_by_person(shifts)
    out: list[Violation] = []
    for person in payload.get("persons", []):
        name = person.get("name")
        for pre in person.get("preAssignedShifts") or []:
            day = pre.get("day")
            try:
                start, end = parse_window(pre.get("from", ""), pre.get("to", ""))
            except (ValueError, TypeError):
                continue
            if not isinstance(day, int):
                continue
            wanted_job = pre.get("job")
            day_shifts = [s for s in by_person.get(name, []) if s.day == day]
            matched = any(
                wall_clock(s.day, s.start_min, s.end_min) == wall_clock(day, start, end)
                and (wanted_job is None or s.position == wanted_job)
                for s in by_person.get(name, [])
            )
            if not matched:
                out.append(Violation(
                    constraint="pre_assigned_shifts", severity="hard",
                    person=name, day=day,
                    message=(
                        f"pre-assigned shift {pre.get('from')}-{pre.get('to')}"
                        f"{(' job=' + wanted_job) if wanted_job else ''} not present in schedule"
                    ),
                    detail={"pre": pre, "actual_shifts_on_day": [
                        {"time": f"{s.start_min // 60:02d}:{s.start_min % 60:02d}-"
                                 f"{s.end_min // 60:02d}:{s.end_min % 60:02d}",
                         "position": s.position} for s in day_shifts
                    ]},
                ))
    return out


# 1b. The day a shift after midnight is booked on

def check_booked_day(payload, shifts, result, idx) -> list[Violation]:
    def on_day(by_day: Any, day: int) -> Any:
        by_day = by_day or {}
        return by_day.get(str(day)) or by_day.get(idx.day_to_key.get(day, ""))

    def span(entry: Any) -> tuple[int, int] | None:
        if not isinstance(entry, dict) or entry.get("status") in ("Frei", "Urlaub"):
            return None
        try:
            return parse_window(entry.get("from"), entry.get("to"))
        except (ValueError, TypeError):
            return None

    aux = aux_positions(payload)
    blocks = is_rule_active(payload, "Bedarfsorientierte Schichtblöcke")
    groups = [g for g in payload.get("demandGroups") or [] if isinstance(g, dict)]

    def piece_allowed(person: dict, position_name: str, day: int, start: int, end: int) -> bool:
        position = idx.positions_by_name.get(position_name) or {}
        if position_name in aux:
            return job_hours(position, day, idx) == (start, end)
        for pre in person.get("preAssignedShifts") or []:
            if pre.get("day") == day and pre.get("job") in (None, "", position_name) and span(pre) == (start, end):
                return True
        hours = job_hours(position, day, idx)
        if hours is None or not (hours[0] <= start and end <= hours[1]):
            return False
        if blocks:
            starts, ends = demand_block_edges(position, groups, day, idx)
            return start in starts and end in ends or (start, end) in night_blocks(position, groups, day, idx)
        shortest, longest = parse_hours(person.get("minShiftLength")), parse_hours(person.get("maxShiftLength"))
        return shortest * 60 <= end - start and (longest <= 0 or end - start <= longest * 60)

    out: list[Violation] = []
    pieces_by_pd = _shifts_by_person_day(shifts)
    for s in merge_aux_pieces(payload, shifts):
        calendar_day = s.day + s.start_min // 1440
        eve = calendar_day - 1
        if eve < 1 or s.day not in (eve, calendar_day):
            continue
        person = idx.persons_by_name.get(s.person) or {}
        pieces = [p for p in pieces_by_pd[(s.person, s.day)] if s.start_min <= p.start_min and p.end_min <= s.end_min]

        def allowed(day: int) -> bool:
            shift_by = (s.day - day) * 1440
            window = span(on_day(person.get("monthAvailability"), day))
            return (window is not None
                    and window[0] <= s.start_min + shift_by and s.end_min + shift_by <= window[1]
                    and all(piece_allowed(person, p.position, day, p.start_min + shift_by, p.end_min + shift_by)
                            for p in pieces))

        if not (allowed(eve) and allowed(calendar_day)):
            continue
        short_evening = span(on_day(person["monthAvailability"], eve))[1] <= FORMER_DAY_END_MINUTES
        due = eve if short_evening else calendar_day
        if s.day != due:
            why = (f"the window of d{eve} ends by 28:00" if short_evening
                   else f"the windows of d{calendar_day} allow it")
            out.append(Violation(
                constraint="booked_day", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day} {s.start_min // 60:02d}:{s.start_min % 60:02d} belongs to "
                         f"d{due}: {why}"),
                detail={"position": s.position, "start_min": s.start_min, "end_min": s.end_min, "due_day": due},
            ))
    return out


# 2. One shift per person per day

def check_one_shift_per_day(payload, shifts, result, idx) -> list[Violation]:
    """Solver allows at most one pattern per person per day."""
    if result.get("solve_mode") == "rest_time_only":
        return []
    # Logical shifts: an auxiliary opening/closing piece plus its adjacent
    # regular piece are ONE solver decision (see merge_aux_pieces).
    by_pd = _shifts_by_person_day(merge_aux_pieces(payload, shifts))
    out: list[Violation] = []
    for (person, day), entries in by_pd.items():
        if len(entries) > 1:
            out.append(Violation(
                constraint="one_shift_per_day", severity="hard",
                person=person, day=day,
                message=f"{person} has {len(entries)} shifts on day {day}",
                detail={"shifts": [
                    {"time": f"{s.start_min // 60:02d}:{s.start_min % 60:02d}-"
                             f"{s.end_min // 60:02d}:{s.end_min % 60:02d}",
                     "position": s.position} for s in entries
                ]},
            ))
    return out


# 3. Demand (minPersons / maxPersons per window)

def check_demand(payload, shifts, result, idx) -> list[Violation]:
    """For each (position, day, window), every covered slot needs min<=count<=max.
    A raised-caps result may exceed max by its declared allowance: that is a
    `demand_over_raised` finding (expected for it); beyond the allowance it is
    the ordinary hard `demand_over`."""
    out: list[Violation] = []
    allowance = raised_cap_allowance(result)
    # Bucket shifts by (position, day) for fast slot counting.
    shifts_by_pd: dict[tuple[str, int], list[Shift]] = defaultdict(list)
    for s in shifts:
        shifts_by_pd[(s.position, s.day)].append(s)

    for position in payload.get("positions", []):
        pos_name = position.get("name")
        if not pos_name:
            continue
        month_days = position.get("monthDays") or {}
        for day_key, windows in month_days.items():
            day = idx.key_to_day.get(day_key)
            if day is None:
                try:
                    day = parse_german_day_key(day_key)
                except (TypeError, ValueError):
                    continue
            if not isinstance(windows, list):
                continue
            nearby_shifts = [
                (s, (day - dd) * 1440)
                for dd in (day - 1, day, day + 1)
                for s in shifts_by_pd.get((pos_name, dd), [])
            ]
            for window in windows:
                if not isinstance(window, dict):
                    continue
                try:
                    w_start, w_end = parse_window(window.get("from", ""), window.get("to", ""))
                except (ValueError, KeyError):
                    continue
                if w_end <= w_start:
                    continue
                min_p = int(window.get("minPersons", 0) or 0)
                max_p_raw = window.get("maxPersons")
                max_p = float("inf") if max_p_raw in (None, "") else int(max_p_raw)

                # Slot-by-slot coverage count.
                coverage: list[int] = []
                for slot_start in range(w_start, w_end, MINUTES_PER_SLOT):
                    count = sum(
                        1 for s, adjust in nearby_shifts
                        if s.start_min <= slot_start + adjust < s.end_min
                    )
                    coverage.append(count)

                if not coverage:
                    continue
                under = [c for c in coverage if c < min_p]
                over = [c for c in coverage if c > max_p]
                # Demand under-coverage and over-coverage are reported as
                # separate constraints because the solver only relaxes
                # under-coverage (`slack_mode in {protect_workers, balanced}`),
                # never over-coverage.
                if under:
                    out.append(Violation(
                        constraint="demand_under", severity="hard",
                        person=None, day=day,
                        message=(f"{pos_name} d{day} {window.get('from')}-{window.get('to')} "
                                 f"under-staffed (min={min_p}, observed min={min(coverage)})"),
                        detail={"position": pos_name, "window": window,
                                "min_observed": min(coverage),
                                "max_observed": max(coverage)},
                    ))
                if over:
                    limit = max_p + allowance(max_p) if allowance is not None else max_p
                    within_raise = max(coverage) <= limit
                    out.append(Violation(
                        constraint="demand_over_raised" if within_raise else "demand_over",
                        severity="hard",
                        person=None, day=day,
                        message=(f"{pos_name} d{day} {window.get('from')}-{window.get('to')} "
                                 f"over-staffed (max={max_p}"
                                 + (f", raised limit={limit}" if allowance is not None else "")
                                 + f", observed max={max(coverage)})"),
                        detail={"position": pos_name, "window": window,
                                "min_observed": min(coverage),
                                "max_observed": max(coverage)},
                    ))
    return out


def check_demand_group(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    allowance = raised_cap_allowance(result)
    groups = payload.get("demandGroups") or []
    if not groups:
        return out

    # Bucket shifts by day; membership is filtered per group below.
    shifts_by_day: dict[int, list[Shift]] = defaultdict(list)
    for s in shifts:
        shifts_by_day[s.day].append(s)

    for group in groups:
        if not isinstance(group, dict):
            continue
        group_name = group.get("name") or "group"
        members = {m for m in (group.get("positions") or []) if isinstance(m, str)}
        if not members:
            continue
        month_days = group.get("monthDays") or {}
        for day_key, windows in month_days.items():
            day = idx.key_to_day.get(day_key)
            if day is None:
                try:
                    day = parse_german_day_key(day_key)
                except (TypeError, ValueError):
                    continue
            if not isinstance(windows, list):
                continue
            nearby_shifts = [
                (s, (day - dd) * 1440)
                for dd in (day - 1, day, day + 1)
                for s in shifts_by_day.get(dd, [])
                if s.position in members
            ]
            for window in windows:
                if not isinstance(window, dict):
                    continue
                try:
                    w_start, w_end = parse_window(window.get("from", ""), window.get("to", ""))
                except (ValueError, KeyError):
                    continue
                if w_end <= w_start:
                    continue
                min_p = int(window.get("minPersons", 0) or 0)
                max_p_raw = window.get("maxPersons")
                max_p = float("inf") if max_p_raw in (None, "") else int(max_p_raw)
                if min_p <= 0 and max_p == float("inf"):
                    continue

                coverage: list[int] = []
                for slot_start in range(w_start, w_end, MINUTES_PER_SLOT):
                    count = sum(
                        1 for s, adjust in nearby_shifts
                        if s.start_min <= slot_start + adjust < s.end_min
                    )
                    coverage.append(count)

                if not coverage:
                    continue
                if min_p > 0 and any(c < min_p for c in coverage):
                    out.append(Violation(
                        constraint="demand_group_under", severity="hard",
                        person=None, day=day,
                        message=(f"group {group_name} d{day} "
                                 f"{window.get('from')}-{window.get('to')} pooled "
                                 f"under-staffed (min={min_p}, observed min={min(coverage)})"),
                        detail={"group": group_name,
                                "positions": sorted(members),
                                "window": window,
                                "min_observed": min(coverage),
                                "max_observed": max(coverage)},
                    ))
                if any(c > max_p for c in coverage):
                    limit = max_p + allowance(max_p) if allowance is not None else max_p
                    out.append(Violation(
                        constraint=("demand_group_over_raised" if max(coverage) <= limit
                                    else "demand_group_over"),
                        severity="hard",
                        person=None, day=day,
                        message=(f"group {group_name} d{day} "
                                 f"{window.get('from')}-{window.get('to')} pooled "
                                 f"over-staffed (max={max_p}"
                                 + (f", raised limit={limit}" if allowance is not None else "")
                                 + f", observed max={max(coverage)})"),
                        detail={"group": group_name,
                                "positions": sorted(members),
                                "window": window,
                                "min_observed": min(coverage),
                                "max_observed": max(coverage)},
                    ))
    return out


def _relation_minutes(relation: dict, idx) -> list[int]:
    """Sorted absolute wall-clock minutes ((day-1)*1440 + minute, 15-minute
    steps) in a staffing relation's scope. Aliased windows (a day-d >24:00
    tail and day d+1's early window) name one minute once."""
    minutes: set[int] = set()
    for day_key, windows in (relation.get("monthDays") or {}).items():
        day = idx.key_to_day.get(day_key)
        if day is None:
            try:
                day = int(day_key)
            except (TypeError, ValueError):
                continue
        for window in windows or []:
            if not isinstance(window, dict):
                continue
            try:
                w_start, w_end = parse_window(window.get("from", ""), window.get("to", ""))
            except (ValueError, KeyError):
                continue
            if w_end <= w_start:
                continue
            base = (day - 1) * 1440
            minutes.update(base + m for m in range(w_start, w_end, MINUTES_PER_SLOT))
    return sorted(minutes)


def _relation_shortfall(op: str, rhs: int, lhs: int) -> int:
    if op == ">=":
        return max(0, rhs - lhs)
    if op == "<=":
        return max(0, lhs - rhs)
    return abs(lhs - rhs)


def relation_breaches(payload: dict, shifts: list[Shift], idx) -> list[tuple[dict, int, int]]:
    out: list[tuple[dict, int, int]] = []
    relations = [r for r in (payload.get("staffingRelations") or []) if isinstance(r, dict)]
    if not relations:
        return out
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s in shifts:
        base = (s.day - 1) * 1440
        intervals[s.position].append((base + s.start_min, base + s.end_min))
    for relation in relations:
        op = relation.get("op")
        try:
            rhs = int(relation.get("rhs", 0) or 0)
            terms = [(t["position"], int(t["coef"])) for t in relation.get("terms") or []]
        except (KeyError, TypeError, ValueError):
            continue
        if op not in (">=", "<=", "=") or not terms:
            continue
        staffed_only = relation.get("appliesWhen") == "staffed"
        for minute in _relation_minutes(relation, idx):
            counts = {job: sum(1 for a, b in intervals.get(job, ()) if a <= minute < b) for job, _c in terms}
            if staffed_only and sum(counts.values()) == 0:
                continue
            lhs = sum(coef * counts[job] for job, coef in terms)
            shortfall = _relation_shortfall(op, rhs, lhs)
            if shortfall > 0:
                out.append((relation, minute, shortfall))
    return out


def check_staffing_relation(payload, shifts, result, idx) -> list[Violation]:
    """Staffing relations (payload key `staffingRelations`, normalized by
    solver/core/staffing_relations.py)."""
    out: list[Violation] = []
    # By the relation itself: two of a hand-made payload may have the same name.
    grouped: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    kinds: dict[int, dict] = {}
    for relation, minute, shortfall in relation_breaches(payload, shifts, idx):
        kinds[id(relation)] = relation
        grouped[(id(relation), minute // 1440 + 1)].append((minute % 1440, shortfall))
    named = [(day, kinds[key].get("name") or "relation", kinds[key], entries)
             for (key, day), entries in grouped.items()]
    for day, name, relation, entries in sorted(named, key=lambda row: row[:2]):
        preferred = relation.get("strength") == "preferred"
        out.append(Violation(
            constraint="staffing_relation_preferred" if preferred else "staffing_relation",
            severity="soft" if preferred else "hard",
            person=None, day=day,
            message=(f"staffing relation {name} d{day}: breached at {len(entries)} quarter-hour(s) "
                     f"from {entries[0][0] // 60:02d}:{entries[0][0] % 60:02d} "
                     f"(worst shortfall {max(s for _m, s in entries)})"),
            detail={"relation": name, "terms": relation.get("terms"), "op": relation.get("op"),
                    "rhs": relation.get("rhs"), "applies_when": relation.get("appliesWhen", "always"),
                    "minutes": [m for m, _s in entries],
                    "breached_hours": round(sum(s for _m, s in entries) * MINUTES_PER_SLOT / 60.0, 2)},
        ))
    return out


def check_staffing_relations_report(payload, shifts, result, idx) -> list[Violation]:
    block = result.get("staffing_relations") if isinstance(result, dict) else None
    if not isinstance(block, dict) or block.get("mode") != "relaxed":
        return []
    actual = sum(
        shortfall for relation, _m, shortfall in relation_breaches(payload, shifts, idx)
        if relation.get("strength") != "preferred"
    ) * MINUTES_PER_SLOT / 60.0
    try:
        declared = float(block.get("breached_hours"))
    except (TypeError, ValueError):
        declared = None
    out: list[Violation] = []
    if declared is None or abs(declared - actual) > STAT_EPS:
        out.append(Violation(
            constraint="staffing_relations_report", severity="hard", person=None, day=None,
            message=(f"staffing_relations.breached_hours is {block.get('breached_hours')!r} but the "
                     f"schedule breaks its hard relations for {actual:.2f} unit-hours"),
            detail={"declared": block.get("breached_hours"), "actual": round(actual, 2)},
        ))
    if actual <= 0:
        out.append(Violation(
            constraint="staffing_relations_report", severity="hard", person=None, day=None,
            message="a relaxed-relations result must break a staffing relation (it is not kept otherwise)",
            detail={"breaches": block.get("breaches")},
        ))
    return out


def _over_cap_by_minute(payload, shifts, idx) -> dict[tuple[str, str, int], int]:
    """{(kind, name, absolute minute): people above the cap} for every capped
    per-job ("job") or pooled ("group") window slot staffed above its cap.
    Aliased windows (a >24:00 tail and the next day's early window) count one
    wall-clock minute once, against the smaller cap."""
    over: dict[tuple[str, str, int], int] = {}
    sources = [("job", p.get("name"), {p.get("name")}, p.get("monthDays"))
               for p in payload.get("positions", []) if isinstance(p, dict)]
    sources += [("group", g.get("name") or "group",
                 {m for m in (g.get("positions") or []) if isinstance(m, str)}, g.get("monthDays"))
                for g in (payload.get("demandGroups") or []) if isinstance(g, dict)]
    for kind, name, members, month_days in sources:
        if not name or not members or not isinstance(month_days, dict):
            continue
        for day_key, windows in month_days.items():
            day = idx.key_to_day.get(day_key)
            if day is None:
                try:
                    day = parse_german_day_key(day_key)
                except (TypeError, ValueError):
                    continue
            if not isinstance(windows, list):
                continue
            nearby = [(s, (day - s.day) * 1440) for s in shifts
                      if s.position in members and s.day in (day - 1, day, day + 1)]
            for window in windows:
                if not isinstance(window, dict) or window.get("maxPersons") in (None, ""):
                    continue
                try:
                    w_start, w_end = parse_window(window.get("from", ""), window.get("to", ""))
                    cap = int(window.get("maxPersons"))
                except (ValueError, KeyError, TypeError):
                    continue
                for slot_start in range(w_start, w_end, MINUTES_PER_SLOT):
                    count = sum(1 for s, adjust in nearby if s.start_min <= slot_start + adjust < s.end_min)
                    if count > cap:
                        key = (kind, name, (day - 1) * 1440 + slot_start)
                        over[key] = max(over.get(key, 0), count - cap)
    return over


def check_demand_caps_report(payload, shifts, result, idx) -> list[Violation]:
    caps = result.get("demand_caps")
    if raised_cap_allowance(result) is None or not isinstance(caps, dict):
        return []
    out: list[Violation] = []
    observed = sum(_over_cap_by_minute(payload, shifts, idx).values()) * MINUTES_PER_SLOT / 60.0
    declared = caps.get("over_person_hours")
    if not isinstance(declared, (int, float)) or abs(declared - observed) > STAT_EPS:
        out.append(Violation(
            constraint="demand_caps_report", severity="hard", person=None, day=None,
            message=(f"demand_caps.over_person_hours is {declared!r} but the schedule is "
                     f"{observed:.2f} person-hours over the caps"),
            detail={"declared": declared, "observed": round(observed, 2)},
        ))
    if not caps.get("raises") or observed <= 0:
        out.append(Violation(
            constraint="demand_caps_report", severity="hard", person=None, day=None,
            message="a raised-caps result was kept although it raised no cap",
            detail={"raises": caps.get("raises"), "observed": round(observed, 2)},
        ))
    return out


# 4. Target hours and undertime

def check_target_hours(payload, shifts, result, idx) -> list[Violation]:
    """Worked hours must not exceed target. The solver formulation is one-sided:
    `worked <= target + overtime_slack`; undertime (`max(0, target - worked)`)
    is reported in `result["statistics"]` as a derived stat but is NOT a
    constraint, so this check only flags overtime."""
    out: list[Violation] = []
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        target = parse_hours(person.get("hours"))
        if target <= 0:
            continue
        worked = sum(s.duration_min for s in by_p.get(name, [])) / 60.0
        if worked > target + EPS:
            out.append(Violation(
                constraint="target_hours", severity="hard",
                person=name, day=None,
                message=f"{name} worked {worked:.2f}h > target {target:.2f}h "
                        f"(overtime {worked - target:.2f}h)",
                detail={"target": target, "worked": worked,
                        "overtime": worked - target},
            ))
    return out


def check_week_hours(payload, shifts, result, idx) -> list[Violation]:
    """Hours that count per week hold in every calendar week (`persons[].weekHours`:
    period days from/to and the most hours in them), not only as the sum over the
    window. A shift counts whole for the day it is booked on. Relaxed exactly where
    the target hours are, so it shares their category."""
    out: list[Violation] = []
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        for week in person.get("weekHours") or []:
            first, last, most = int(week["from"]), int(week["to"]), float(week["hours"])
            worked = sum(s.duration_min for s in by_p.get(name, []) if first <= s.day <= last) / 60.0
            if worked > most + EPS:
                out.append(Violation(
                    constraint="week_hours", severity="hard", person=name, day=first,
                    message=f"{name} worked {worked:.2f}h in the week from d{first} to d{last}, more than the "
                            f"{most:.2f}h a week allows",
                    detail={"from": first, "to": last, "most": most, "worked": worked, "overtime": worked - most},
                ))
    return out


def _has_a_shift(payload, person) -> bool:
    """Is there certainly a shift this person could work on their own? Deliberately
    narrow (a block has to hold a whole stretch of demand), so that nobody is held to
    a number the solver had no shift for."""
    blocks = is_rule_active(payload, "Bedarfsorientierte Schichtblöcke")
    shortest, longest = parse_hours(person.get("minShiftLength")) * 60, parse_hours(person.get("maxShiftLength")) * 60
    for key, info in (person.get("monthAvailability") or {}).items():
        if not isinstance(info, dict) or info.get("status") in ("Frei", "Urlaub"):
            continue
        try:
            free = parse_window(info.get("from"), info.get("to"))
        except (ValueError, TypeError):
            continue
        for job in payload.get("positions", []):
            if person.get("name") not in (job.get("allowedPersons") or []) or job.get("auxiliaryTaskType"):
                continue
            try:
                needs = [(*parse_window(r.get("from"), r.get("to")), int(r.get("minPersons", 1) or 0))
                         for r in (job.get("monthDays") or {}).get(key) or []]
            except (ValueError, TypeError):
                continue
            if blocks:
                stretches: list[list[int]] = []
                for start, end in sorted((a, b) for a, b, level in needs if level > 0):
                    if stretches and start <= stretches[-1][1]:
                        stretches[-1][1] = max(stretches[-1][1], end)
                    else:
                        stretches.append([start, end])
                if any(free[0] <= start and end <= free[1] for start, end in stretches):
                    return True
            elif needs:
                room = min(free[1], max(b for _a, b, _n in needs)) - max(free[0], min(a for a, _b, _n in needs))
                if max(shortest, MINUTES_PER_SLOT) <= min(room, longest):
                    return True
    return False


def check_shift_count(payload, shifts, result, idx) -> list[Violation]:
    """A person who stated a wanted NUMBER OF SHIFTS must get that many."""
    out: list[Violation] = []
    by_p = _shifts_by_person(merge_aux_pieces(payload, shifts))
    for person in payload.get("persons", []):
        name = person.get("name")
        wanted = person.get("shiftCount")
        if not isinstance(wanted, dict):
            continue
        try:
            low, high = int(wanted.get("min")), int(wanted.get("max"))
        except (TypeError, ValueError):
            continue
        high = max(low, high)
        worked = len(by_p.get(name, []))
        if worked == 0 and (
                low <= 0 or name in (result.get("unchanged_people") or ()) or not _has_a_shift(payload, person)):
            continue
        if worked > high:
            out.append(Violation(
                constraint="shift_count", severity="hard", person=name, day=None,
                message=f"{name} worked {worked} shifts > the {high} they asked for",
                detail={"min": low, "max": high, "worked": worked},
            ))
        elif low > 0 and worked < low:
            out.append(Violation(
                constraint="shift_count", severity="hard", person=name, day=None,
                message=f"{name} worked {worked} shifts < the {low} they asked for",
                detail={"min": low, "max": high, "worked": worked},
            ))
    return out


# 5. Rest time / Ruhzeit

def _check_rest_time_global(payload, shifts) -> list[Violation]:
    """Accurate-mode ("rest_time_only") shift separation on the wall clock."""
    out: list[Violation] = []
    ruh_by_name = {
        p.get("name"): parse_hours(p.get("ruhzeit"))
        for p in payload.get("persons", [])
    }
    # Logical shifts: an auxiliary opening/closing piece and the regular
    # piece it extends are ONE shift (gap 0 between them is not a rest).
    by_p = _shifts_by_person(merge_aux_pieces(payload, shifts))
    for name, person_shifts in by_p.items():
        required_min = max(0.0, ruh_by_name.get(name, 0.0)) * 60
        timeline = sorted(
            (((s.day - 1) * 1440 + s.start_min, (s.day - 1) * 1440 + s.end_min, s)
             for s in person_shifts),
            key=lambda entry: entry[:2],  # two shifts at the very same time cannot be compared
        )
        for (g1_start, g1_end, s1), (g2_start, g2_end, s2) in zip(timeline, timeline[1:]):
            gap = g2_start - g1_end
            if gap < 0:
                out.append(Violation(
                    constraint="shift_overlap", severity="hard",
                    person=name, day=s1.day,
                    message=(f"{name} shifts overlap on the wall clock: "
                             f"d{s1.day} ends {s1.end_min}min, "
                             f"d{s2.day} starts {s2.start_min}min "
                             f"(overlap {-gap}min)"),
                    detail={"overlap_min": -gap,
                            "first": {"day": s1.day, "start_min": s1.start_min,
                                      "end_min": s1.end_min},
                            "second": {"day": s2.day, "start_min": s2.start_min,
                                       "end_min": s2.end_min}},
                ))
            elif gap + EPS < required_min:
                out.append(Violation(
                    constraint="rest_time", severity="hard",
                    person=name, day=s1.day,
                    message=(f"{name} d{s1.day}->d{s2.day} gap {gap}min "
                             f"< required {int(required_min)}min"),
                    detail={"gap_min": gap, "required_min": required_min},
                ))
    return out


def check_rest_time(payload, shifts, result, idx) -> list[Violation]:
    """Gap between the shifts of two days must be >= person.ruhzeit hours: the
    next day, and any later one the end plus the rest can still touch (a night
    to 36:00 with 13 h of rest reaches 01:00 of the day after next)."""
    if result.get("solve_mode") == "rest_time_only":
        return _check_rest_time_global(payload, shifts)
    out: list[Violation] = []
    by_pd = _shifts_by_person_day(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        ruh_h = max(0.0, parse_hours(person.get("ruhzeit")))
        required_min = ruh_h * 60
        worked = [d for d in range(1, idx.num_days + 1) if by_pd.get((name, d))]
        for d, later in ((d, later) for i, d in enumerate(worked) for later in worked[i + 1:]):
            latest_end = max(s.end_min for s in by_pd[(name, d)])
            earliest_start = min(s.start_min for s in by_pd[(name, later)])
            gap = ((later - d) * 1440 - latest_end) + earliest_start
            if gap < 0:
                # A day-d overnight tail (logical end past 24:00) that runs
                # INTO the next day's shift is a physical double booking, not
                # a short rest — never demotable, whatever the rest time or
                # slack mode (the rest-time slack must not buy overlap).
                out.append(Violation(
                    constraint="shift_overlap", severity="hard",
                    person=name, day=d,
                    message=(f"{name} shifts overlap on the wall clock: "
                             f"d{d} ends {latest_end}min (logical), "
                             f"d{later} starts {earliest_start}min "
                             f"(overlap {-gap}min)"),
                    detail={"overlap_min": -gap, "latest_end_min": latest_end,
                            "earliest_start_min": earliest_start},
                ))
            elif required_min > 0 and gap + EPS < required_min:
                out.append(Violation(
                    constraint="rest_time", severity="hard",
                    person=name, day=d,
                    message=(f"{name} d{d}->d{later} gap {gap}min "
                             f"< required {int(required_min)}min ({ruh_h}h)"),
                    detail={"gap_min": gap, "required_min": required_min,
                            "ruhzeit_h": ruh_h},
                ))
    return out


# 6. Free days per week (fixed weekdays)

def check_free_days(payload, shifts, result, idx) -> list[Violation]:
    """Skipped when fairness active (defer to flexible_free_days)."""
    out: list[Violation] = []
    if not is_rule_active(payload, "Freie Tage pro Woche"):
        return out
    if is_fairness_active(payload):
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        n_off = _person_free_days_value(person)
        if n_off is None or n_off <= 0:
            continue
        worked_weekdays = {s.weekday for s in by_p.get(name, [])}
        off_count = 7 - len(worked_weekdays)
        if off_count < n_off:
            out.append(Violation(
                constraint="free_days", severity="hard",
                person=name, day=None,
                message=(f"{name} off-weekdays={off_count}, required {n_off} "
                         f"(worked weekdays {sorted(worked_weekdays)})"),
                detail={"required": n_off, "off_weekdays": off_count,
                        "worked_weekdays": sorted(worked_weekdays)},
            ))
    return out


# 7. Flexible free days (monthly count when fairness active)

def check_flexible_free_days(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_fairness_active(payload):
        return out
    if not is_rule_active(payload, "Freie Tage pro Woche"):
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        n_per_week = _person_free_days_value(person)
        if n_per_week is None or n_per_week <= 0:
            continue
        min_free = math.ceil(idx.num_days / 7 * n_per_week)
        vacation = _paid_vacation_days(person)
        max_work = idx.num_days - min_free - vacation
        worked_days = {s.day for s in by_p.get(name, [])}
        if len(worked_days) > max_work:
            out.append(Violation(
                constraint="free_days", severity="hard",
                person=name, day=None,
                message=(f"{name} worked {len(worked_days)} days, allowed {max_work} "
                         f"(min_free={min_free}, vacation={vacation})"),
                detail={"worked_days": len(worked_days), "max_work": max_work,
                        "min_free": min_free, "vacation_days": vacation,
                        "free_days_per_week": n_per_week},
            ))
    return out


# 8. Consecutive free days

def check_consecutive_free_days(payload, shifts, result, idx) -> list[Violation]:
    """Cyclic scan over weekdays 0..6 (so Sun→Mon counts as consecutive).
    The solver's block-start formulation also wraps weekdays since "free days
    per week" refers to recurring weekday designations, not a fixed Mon-Sun
    boundary."""
    out: list[Violation] = []
    if not is_rule_active(payload, "Freie Tage pro Woche"):
        return out
    if is_fairness_active(payload):
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        if person.get("Aufeinanderfolgend") != "Ja":
            continue
        n = _person_free_days_value(person)
        if n is None or n <= 1:
            continue
        name = person.get("name")
        worked_weekdays = {s.weekday for s in by_p.get(name, [])}
        # Cyclic scan for a window of N consecutive off weekdays.
        ok = any(
            all(((start + i) % 7) not in worked_weekdays for i in range(n))
            for start in range(7)
        )
        if not ok:
            out.append(Violation(
                constraint="consecutive", severity="hard",
                person=name, day=None,
                message=f"{name} no consecutive block of {n} off weekdays found",
                detail={"required_block": n,
                        "worked_weekdays": sorted(worked_weekdays)},
            ))
    return out


# 9. Max consecutive work days

def check_max_consecutive_work(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_rule_active(payload, "Maximale Arbeitstage in Folge"):
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        try:
            limit = int(person.get("max arbeitstage in folge", DEFAULT_MAX_CONSECUTIVE_DAYS))
        except (TypeError, ValueError):
            limit = DEFAULT_MAX_CONSECUTIVE_DAYS
        if limit <= 0:
            continue
        worked_days = {s.day for s in by_p.get(name, [])}
        # Rolling window of size limit+1; flag if every day in window is worked.
        for start in range(1, idx.num_days - limit + 1):
            window = range(start, start + limit + 1)
            if all(d in worked_days for d in window):
                out.append(Violation(
                    constraint="max_consecutive_work", severity="hard",
                    person=name, day=start,
                    message=(f"{name} worked {limit + 1} consecutive days "
                             f"d{start}..d{start + limit} (limit {limit})"),
                    detail={"limit": limit, "window_start": start,
                            "window_end": start + limit},
                ))
    return out


# 10. Supervision (Anfänger needs Experte coverage)

def _skill(person: dict) -> str:
    return str(person.get("skillLevel") or "").strip().lower()


def check_supervision(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_rule_active(payload, "Qualifikationslevel"):
        return out
    has_anf = any(_skill(p) == "anfänger" for p in payload.get("persons", []))
    has_exp = any(_skill(p) == "experte" for p in payload.get("persons", []))
    if not (has_anf and has_exp):
        return out

    threshold = result.get("supervision_overlap_threshold")
    if not isinstance(threshold, (int, float)) or threshold <= 0:
        threshold = DEFAULT_SUPERVISION_THRESHOLD

    expert_names = {
        p.get("name") for p in payload.get("persons", [])
        if _skill(p) == "experte"
    }
    anfanger_names = {
        p.get("name") for p in payload.get("persons", [])
        if _skill(p) == "anfänger"
    }
    # The solver computed the overlap on the COMBINED pattern when an
    # auxiliary opening/closing piece is involved (both for the Anfänger and
    # for the covering expert), so compare logical shifts, not pieces.
    logical_shifts = merge_aux_pieces(payload, shifts)
    expert_shifts = [s for s in logical_shifts if s.person in expert_names]

    for s in logical_shifts:
        if s.person not in anfanger_names:
            continue
        if s.duration_min <= 0:
            continue
        max_overlap = 0
        for e in expert_shifts:
            offset = (e.day - s.day) * 1440
            overlap = max(0, min(s.end_min, e.end_min + offset) - max(s.start_min, e.start_min + offset))
            if overlap > max_overlap:
                max_overlap = overlap
        ratio = max_overlap / s.duration_min
        if ratio + EPS < threshold:
            out.append(Violation(
                constraint="supervision", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person}(Anfänger) d{s.day} {s.start_min // 60:02d}:"
                         f"{s.start_min % 60:02d}-{s.end_min // 60:02d}:"
                         f"{s.end_min % 60:02d} max expert overlap "
                         f"{ratio * 100:.1f}% < {threshold * 100:.1f}%"),
                detail={"overlap_min": max_overlap,
                        "shift_duration_min": s.duration_min,
                        "ratio": ratio, "threshold": threshold},
            ))
    return out


# 11. Job preferences

def check_job_preferences(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    stats = result.get("statistics") or {}
    for person in payload.get("persons", []):
        name = person.get("name")
        prefer = set(person.get("preferredJobs") or [])
        if not prefer:
            continue
        # Prefer-only: there is no avoid penalty, so the stat should stay ~0.
        stat_penalty = stats.get(name, {}).get("job_preference_penalty")
        if isinstance(stat_penalty, (int, float)) and abs(stat_penalty) > STAT_EPS:
            out.append(Violation(
                constraint="job_preferences", severity="info",
                person=name, day=None,
                message=(f"statistics.job_preference_penalty {stat_penalty:.2f} is non-zero "
                         f"but job preferences are prefer-only"),
                detail={"stat": stat_penalty},
            ))
    return out


# 12. Coworker preferences

def _shift_overlap_minutes(a: Shift, b: Shift) -> int:
    if a.day != b.day:
        return 0
    return max(0, min(a.end_min, b.end_min) - max(a.start_min, b.start_min))


def check_coworker_preferences(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        name = person.get("name")
        prefer = list(person.get("preferredCoworkers") or [])
        avoid = [o for o in (person.get("avoidedCoworkers") or []) if o not in prefer]
        if not prefer and not avoid:
            continue
        my_shifts = by_p.get(name, [])
        for other in prefer:
            other_shifts = by_p.get(other, [])
            total_overlap = sum(
                _shift_overlap_minutes(a, b)
                for a in my_shifts for b in other_shifts
            )
            if total_overlap == 0:
                out.append(Violation(
                    constraint="coworker_preferences", severity="info",
                    person=name, day=None,
                    message=(f"{name} never overlapped with preferred coworker '{other}'"),
                    detail={"other": other, "overlap_min": 0},
                ))
        for other in avoid:
            other_shifts = by_p.get(other, [])
            total_overlap = sum(
                _shift_overlap_minutes(a, b)
                for a in my_shifts for b in other_shifts
            )
            if total_overlap > 0:
                out.append(Violation(
                    constraint="coworker_preferences", severity="soft",
                    person=name, day=None,
                    message=(f"{name} overlapped {total_overlap}min with avoided coworker '{other}'"),
                    detail={"other": other, "overlap_min": total_overlap},
                ))
    return out


# 13. Unpleasant-job distribution

def check_unpleasant_distribution(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    unpleasant_positions = [
        p for p in payload.get("positions", [])
        if p.get("isUnpleasantJob") is True and p.get("name")
    ]
    if not unpleasant_positions:
        return out
    score_break = result.get("score_breakdown") or {}
    for position in unpleasant_positions:
        pos_name = position.get("name")
        allowed = set(position.get("allowedPersons") or [])
        normalized: dict[str, float] = {}
        for person in payload.get("persons", []):
            name = person.get("name")
            if allowed and name not in allowed:
                continue
            target = parse_hours(person.get("hours"))
            if target <= 0:
                continue
            hours = sum(
                s.duration_min for s in shifts
                if s.person == name and s.position == pos_name
            ) / 60.0
            normalized[name] = hours / target
        if len(normalized) < 2:
            continue
        spread = max(normalized.values()) - min(normalized.values())
        out.append(Violation(
            constraint="unpleasant_distribution", severity="info",
            person=None, day=None,
            message=(f"unpleasant '{pos_name}' normalized exposure spread "
                     f"max-min = {spread:.3f} across {len(normalized)} allowed persons"),
            detail={"position": pos_name, "spread": spread,
                    "per_person": normalized,
                    "stat_unpleasant_hours_range_all_persons":
                        score_break.get("unpleasant_hours_range")},
        ))
    return out


# 14. Max weekend days per person

def _person_int_or_none(person: dict, key: str) -> int | None:
    raw = person.get(key)
    if raw in (None, "-", ""):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def check_max_weekend_days(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_rule_active(payload, "Wochenendarbeit"):
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        limit = _person_int_or_none(person, "Max. Wochenend-Arbeitstage")
        if limit is None:
            continue
        name = person.get("name")
        worked_days = {s.day for s in by_p.get(name, [])}
        worked_weekend_days = sorted(worked_days & idx.weekend_day_set)
        count = len(worked_weekend_days)
        if count > limit:
            out.append(Violation(
                constraint="max_weekend_days", severity="hard",
                person=name, day=worked_weekend_days[0],
                message=(f"{name} worked {count} weekend days "
                         f"in the period (limit {limit})"),
                detail={"days": worked_weekend_days, "count": count, "limit": limit},
            ))
    return out


# 15. Max selected special-day days

def check_max_special_fairness_days(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_rule_active(payload, "Wochenendarbeit"):
        return out
    if not idx.special_day_set:
        return out
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        limit = _person_int_or_none(person, "Max. Sondertags-Arbeitstage")
        if limit is None:
            continue
        name = person.get("name")
        worked_days = {s.day for s in by_p.get(name, [])}
        special_worked = worked_days & idx.special_day_set
        if len(special_worked) > limit:
            out.append(Violation(
                constraint="max_special_fairness_days", severity="hard",
                person=name, day=None,
                message=(f"{name} worked {len(special_worked)} special-day days "
                         f"(limit {limit})"),
                detail={"limit": limit, "special_worked": sorted(special_worked),
                        "special_days_in_month": sorted(idx.special_day_set)},
            ))
    return out


# 16. Weekend / special-day fairness (info only)

def check_weekend_fairness(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_fairness_active(payload):
        return out
    groups = parse_fairness_groups(payload.get("RulesOverview") or {})
    if not groups:
        return out
    by_p = _shifts_by_person(shifts)
    score_break = result.get("score_breakdown") or {}
    for group_id, members in groups.items():
        loads: dict[str, float] = {}
        for name in members:
            hours = sum(
                s.duration_min for s in by_p.get(name, [])
                if s.day in idx.fairness_day_set
            ) / 60.0
            loads[name] = hours
        if len(loads) < 2:
            continue
        spread = max(loads.values()) - min(loads.values())
        out.append(Violation(
            constraint="weekend_fairness", severity="info",
            person=None, day=None,
            message=(f"fairness group '{group_id}' fairness-day hours range "
                     f"max-min = {spread:.2f}h"),
            detail={"group": group_id, "loads": loads, "spread": spread,
                    "stat_special_day_hours_range":
                        score_break.get("special_day_hours_range")},
        ))
    return out


# 17. Weekend preferences

def check_weekend_preferences(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    by_p = _shifts_by_person(shifts)
    for person in payload.get("persons", []):
        pref = person.get("Wochenend präferenz")
        if not isinstance(pref, str):
            continue
        norm = pref.strip().lower()
        if norm not in ("arbeiten", "frei"):
            continue
        name = person.get("name")
        weekend_hours = sum(
            s.duration_min for s in by_p.get(name, [])
            if s.day in idx.weekend_day_set
        ) / 60.0
        if norm == "frei" and weekend_hours > EPS:
            out.append(Violation(
                constraint="weekend_preferences", severity="soft",
                person=name, day=None,
                message=(f"{name} prefers weekends free but worked "
                         f"{weekend_hours:.2f}h on weekends"),
                detail={"preference": pref, "weekend_hours": weekend_hours},
            ))
        elif norm == "arbeiten" and weekend_hours <= EPS:
            out.append(Violation(
                constraint="weekend_preferences", severity="soft",
                person=name, day=None,
                message=(f"{name} prefers weekend work but worked 0h on weekends"),
                detail={"preference": pref, "weekend_hours": weekend_hours},
            ))
    return out


# 18. Time-slot preferences

def check_time_preferences(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    stats = result.get("statistics") or {}
    for person in payload.get("persons", []):
        matrix = person.get("timePreferences")
        if not isinstance(matrix, list) or not matrix:
            continue
        name = person.get("name")
        # Prefer-only: slot scores are >= 0, so the penalty stat should stay ~0.
        stat_penalty = stats.get(name, {}).get("time_preference_penalty")
        if isinstance(stat_penalty, (int, float)) and abs(stat_penalty) > STAT_EPS:
            out.append(Violation(
                constraint="time_preferences", severity="info",
                person=name, day=None,
                message=(f"statistics.time_preference_penalty {stat_penalty:.2f} is non-zero "
                         f"but time preferences are prefer-only"),
                detail={"stat": stat_penalty},
            ))
    return out


# 18b. Demand-driven shift blocks (shift edges on demand steps)

def demand_block_boundaries(windows: list[dict]) -> tuple[set[int], set[int]]:
    ranges: list[tuple[int, int, int]] = []
    for w in windows:
        if not isinstance(w, dict):
            continue
        try:
            start, end = parse_window(w.get("from", ""), w.get("to", ""))
        except (ValueError, KeyError):
            continue
        if end <= start:
            continue
        raw_level = w.get("minPersons", 1)
        try:
            level = int(raw_level if raw_level is not None else 1)
        except (TypeError, ValueError):
            level = 1
        ranges.append((start, end, max(0, level)))
    if not ranges:
        return set(), set()

    def level_at(minute: int) -> int:
        return max((lvl for s, e, lvl in ranges if s <= minute < e), default=0)

    points = sorted({r[0] for r in ranges} | {r[1] for r in ranges})
    starts: set[int] = set()
    ends: set[int] = set()
    prev = 0
    for t in points:
        cur = level_at(t)
        if cur > prev:
            starts.add(t)
        elif cur < prev:
            ends.add(t)
        prev = cur
    return starts, ends


def night_blocks(position: dict, groups: list[dict], day: int, idx: _Indices) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for holder in [position, *(g for g in groups if position.get("name") in (g.get("positions") or []))]:
        month_days = holder.get("monthDays") or {}

        def staffed(on: int) -> list[tuple[int, int]]:
            """The day's stretches with somebody required, touching windows merged."""
            merged: list[tuple[int, int]] = []
            for start, end in sorted(
                parse_window(w.get("from", ""), w.get("to", ""))
                for w in month_days.get(idx.day_to_key.get(on, "")) or month_days.get(str(on)) or []
                if isinstance(w, dict) and int(w.get("minPersons", 1) or 0) > 0
            ):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            return merged

        evening = [stretch for stretch in staffed(day) if stretch[1] == 1440]
        if not evening:
            continue
        starts = {t for t in demand_block_edges({**holder, "name": None}, [], day, idx)[0] if evening[0][0] <= t < 1440}
        if day < idx.num_days:
            morning = [stretch for stretch in staffed(day + 1) if stretch[0] == 0]
            steps = demand_block_edges({**holder, "name": None}, [], day + 1, idx)[1]
            ends = {1440 + t for t in steps if morning and t <= morning[0][1]}
        else:
            hours = job_hours(holder, day, idx)
            ends = {hours[1]} if hours and 1440 < hours[1] < LOGICAL_DAY_END_MINUTES else set()
        out |= {(start, end) for start in starts for end in ends}
    return out


def demand_block_edges(position: dict, groups: list[dict], day: int, idx: _Indices) -> tuple[set[int], set[int]]:
    """Where a block of the position may start and end on `day`: its own steps and
    those of every demand group it belongs to."""
    starts: set[int] = set()
    ends: set[int] = set()
    for holder in [position, *(g for g in groups if position.get("name") in (g.get("positions") or []))]:
        month_days = holder.get("monthDays") or {}
        own = demand_block_boundaries(month_days.get(idx.day_to_key.get(day, "")) or month_days.get(str(day)) or [])
        starts |= own[0]
        ends |= own[1]
    return starts, ends


def check_demand_blocks(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    if not is_rule_active(payload, "Bedarfsorientierte Schichtblöcke"):
        return out
    aux = aux_positions(payload)
    pinned = pre_assigned_shapes(payload)
    groups = [g for g in payload.get("demandGroups") or [] if isinstance(g, dict)]
    for s in shifts:
        if s.position in aux or (s.person, s.day, s.start_min, s.end_min) in pinned:
            continue
        position = idx.positions_by_name.get(s.position)
        if position is None:
            continue
        starts, ends = demand_block_edges(position, groups, s.day, idx)
        if ((s.start_min not in starts or s.end_min not in ends)
                and (s.start_min, s.end_min) not in night_blocks(position, groups, s.day, idx)):
            out.append(Violation(
                constraint="demand_blocks", severity="hard",
                person=s.person, day=s.day,
                message=(f"{s.person} d{s.day} {s.position} {s.start_min // 60:02d}:{s.start_min % 60:02d}-"
                         f"{s.end_min // 60:02d}:{s.end_min % 60:02d} is not a demand block "
                         f"(starts {sorted(starts)}, ends {sorted(ends)} in minutes)"),
                detail={"position": s.position, "start_min": s.start_min, "end_min": s.end_min,
                        "block_starts": sorted(starts), "block_ends": sorted(ends)},
            ))
    return out


# 19. Statistics consistency (result["statistics"] must be reproducible)

def normalize_preference_matrix(matrix: Any, minutes_per_slot: int) -> list[list[int]]:
    logical_slots = LOGICAL_DAY_END_MINUTES // minutes_per_slot
    row_count = len(matrix) if isinstance(matrix, list) and len(matrix) > 7 else 7
    if not isinstance(matrix, list):
        matrix = []

    def clamp(value: Any) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            return 0
        return max(PREFERENCE_MIN_PREFER_ONLY, min(PREFERENCE_MAX, float(value)))

    def value_for(source_day: list, slot: int) -> int:
        if not source_day:
            return 0
        solver_start = slot * minutes_per_slot
        solver_end = solver_start + minutes_per_slot
        row_start, cell = day_row_layout(len(source_day))
        values = [
            clamp(raw)
            for index, raw in enumerate(source_day)
            if row_start + index * cell < solver_end
            and row_start + (index + 1) * cell > solver_start
        ]
        if not values:
            return 0
        return round(sum(values) / len(values))

    normalized: list[list[int]] = []
    for day_index in range(row_count):
        source_day = (
            matrix[day_index]
            if day_index < len(matrix) and isinstance(matrix[day_index], list)
            else []
        )
        normalized.append([
            max(PREFERENCE_MIN_PREFER_ONLY, min(PREFERENCE_MAX, value_for(source_day, slot)))
            for slot in range(logical_slots)
        ])
    return normalized


normalize_preference_matrix = matrix_memo.remembered(normalize_preference_matrix)


def expected_time_preference_score(payload: dict, person: dict, person_shifts: list[Shift],
                                   idx: _Indices, minutes_per_slot: int) -> float:
    """Sum over the person's shifts of (preference value x hours) on the solver
    grid — what `pattern_time_preference_score` yields for the selected
    patterns. Columns are relative to the shift's START day (an overnight
    tail indexes columns >= 24h of that day's row), exactly like the solver."""
    matrix = person.get("timePreferences")
    if not isinstance(matrix, list) or not matrix:
        return 0.0
    normalized = normalize_preference_matrix(matrix, minutes_per_slot)
    if not any(v != 0 for row in normalized for v in row):
        return 0.0
    logical_slots = LOGICAL_DAY_END_MINUTES // minutes_per_slot
    hours_per_slot = minutes_per_slot / 60.0
    score = 0.0
    for s in person_shifts:
        row_index = s.day - 1 if len(normalized) > 7 else idx.day_weekdays.get(s.day, s.weekday)
        if row_index < 0 or row_index >= len(normalized):
            continue
        row = normalized[row_index]
        for slot in range(s.start_min // minutes_per_slot, s.end_min // minutes_per_slot):
            if 0 <= slot < logical_slots:
                score += row[slot] * hours_per_slot
    return score


def check_statistics_consistency(payload, shifts, result, idx) -> list[Violation]:
    out: list[Violation] = []
    stats = result.get("statistics")
    if not isinstance(stats, dict):
        return out
    minutes_per_slot = result.get("time_slot_minutes") or payload.get("timeSlotMinutes") or MINUTES_PER_SLOT
    try:
        minutes_per_slot = int(minutes_per_slot)
    except (TypeError, ValueError):
        minutes_per_slot = MINUTES_PER_SLOT
    unpleasant = {
        p.get("name") for p in payload.get("positions", [])
        if p.get("isUnpleasantJob") is True and p.get("name")
    }
    job_names = {p.get("name") for p in payload.get("positions", []) if p.get("name")}
    allowed_jobs: dict[str, set[str]] = defaultdict(set)
    for position in payload.get("positions", []):
        for name in position.get("allowedPersons") or []:
            allowed_jobs[name].add(position.get("name"))
    by_p = _shifts_by_person(shifts)

    def compare(name: str, field_name: str, expected: float, detail: dict) -> None:
        actual = stats.get(name, {}).get(field_name)
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return
        if abs(actual - expected) > STAT_EPS:
            out.append(Violation(
                constraint="statistics", severity="hard",
                person=name, day=None,
                message=(f"statistics.{field_name} for {name} is {actual:.2f} but the "
                         f"schedule gives {expected:.2f}"),
                detail={"field": field_name, "stat": actual, "computed": expected, **detail},
            ))

    for person in payload.get("persons", []):
        name = person.get("name")
        if name not in stats:
            continue
        person_shifts = by_p.get(name, [])
        target = parse_hours(person.get("hours"))
        worked = sum(s.duration_min for s in person_shifts) / 60.0
        compare(name, "worked", worked, {"target": target})
        compare(name, "undertime", max(0.0, target - worked), {"target": target, "worked": worked})
        compare(name, "overtime", max(0.0, worked - target), {"target": target, "worked": worked})
        compare(name, "target_gap", abs(target - worked), {"target": target, "worked": worked})
        weekend_hours = sum(s.duration_min for s in person_shifts if s.day in idx.weekend_day_set) / 60.0
        compare(name, "weekend_hours", weekend_hours, {"weekend_days": sorted(idx.weekend_day_set)})
        special_hours = sum(s.duration_min for s in person_shifts if s.day in idx.fairness_day_set) / 60.0
        compare(name, "special_day_hours", special_hours, {"fairness_days": sorted(idx.fairness_day_set)})
        unpleasant_hours = sum(s.duration_min for s in person_shifts if s.position in unpleasant) / 60.0
        compare(name, "unpleasant_hours", unpleasant_hours, {"unpleasant_positions": sorted(unpleasant)})
        unpleasant_shifts = sum(1 for s in person_shifts if s.position in unpleasant)
        compare(name, "unpleasant_shifts", unpleasant_shifts, {"unpleasant_positions": sorted(unpleasant)})
        # `shifts` counts SOLVER DECISIONS, so an auxiliary piece counts with the
        # regular shift it extends — the same unit persons[].shiftCount is stated in.
        compare(name, "shifts", len(_shifts_by_person(merge_aux_pieces(payload, shifts)).get(name, [])), {})
        # Job preferences: the meta-algorithm only keeps preferred jobs that
        # exist AND that the person is allowed to work; each hour on such a
        # job scores 1 (prefer-only, so the penalty is always 0).
        prefer = [
            j for j in (person.get("preferredJobs") or [])
            if j in job_names and j in allowed_jobs.get(name, set())
        ]
        job_score = sum(s.duration_min for s in person_shifts if s.position in prefer) / 60.0
        compare(name, "job_preference_score", job_score, {"preferred_jobs": prefer})
        time_score = expected_time_preference_score(payload, person, person_shifts, idx, minutes_per_slot)
        compare(name, "time_preference_score", time_score, {"minutes_per_slot": minutes_per_slot})
    return out


# Orchestration

# Map from violation.constraint -> slack_category. When a hard violation's
# constraint is in this map AND the lookup category is in the result's
# expected_violation_categories, the violation is promoted to "expected".
# Constraints set to None (or absent) are never demoted — true hard finds.
CONSTRAINT_SLACK_CATEGORY: dict[str, str | None] = {
    # Always hard
    "schema": None,
    "pre_assigned_shifts": None,
    "booked_day": None,
    "one_shift_per_day": None,
    # Physical overlap between two shifts of one person (accurate-mode check;
    # the solver keeps the occupancy cliques hard under every slack_mode).
    "shift_overlap": None,
    # Demand: only under-coverage is relaxed (slack_mode in
    # {protect_workers, balanced}); over-staffing against maxPersons is
    # never relaxed by the solver.
    "demand_under": "demand",
    "demand_over": None,
    # Pooled cross-job demand (demandGroups): relaxed in exactly the modes
    # that relax per-job demand — the solver's group slack shares the demand
    # slack modes and objective weight, so it maps onto the same category.
    # The pooled maxPersons cap is hard under every mode (like demand_over).
    "demand_group_under": "demand",
    "demand_group_over": None,
    # The raised-caps alternative (solver/core/demand_caps.py): over a cap but
    # within the allowance the result declares — expected for that result
    # only (category "demand_cap"). Its own report must match the schedule.
    "demand_over_raised": "demand_cap",
    "demand_group_over_raised": "demand_cap",
    "demand_caps_report": None,
    # Staffing relations (staffingRelations): a HARD relation is softened in
    # exactly the demand-relaxed modes (protect_workers / balanced) and in the
    # relaxed-relations alternative; a PREFERRED one is soft by design.
    "staffing_relation": "staffing_relation",
    "staffing_relation_preferred": None,
    "staffing_relations_report": None,
    # Worker rules — softened in cover_demand / balanced.
    "rest_time": "rest_time",
    "free_days": "free_days",
    "consecutive": "consecutive",
    "max_consecutive_work": "max_consecutive_work",
    "max_weekend_days": "max_weekend_days",
    "max_special_fairness_days": "max_special_fairness_days",
    # Supervision — softened in cover_demand / balanced / relax_supervision.
    "supervision": "supervision",
    # Target hours: HARD cap in the solver; only cover_demand / balanced
    # create the overtime slack, so only there is overtime "expected".
    "target_hours": "target_hours",
    # The same hours in every single calendar week.
    "week_hours": "target_hours",
    # A wanted shift COUNT: hard in both directions in the solver, and each slack
    # mode buys exactly one direction (cover_demand shifts above the max,
    # protect_workers a schedule below the min), which is what the shared
    # `shift_count` category expresses.
    "shift_count": "shift_count",
    "statistics": None,
    # Demand-block alignment is a pattern-generation property, never relaxed.
    "demand_blocks": None,
    # Soft objectives — never relaxed/demoted (already soft by design).
    "job_preferences": None,
    "coworker_preferences": None,
    "unpleasant_distribution": None,
    "weekend_fairness": None,
    "weekend_preferences": None,
    "time_preferences": None,
}

# Statuses where missing `schedule` is expected (no bug).
NO_SCHEDULE_OK_STATUSES: frozenset[str] = frozenset({
    "infeasible", "no_solution_found", "skipped_strict_infeasible",
})

CheckFn = Callable[[dict, list["Shift"], dict, "_Indices"], list[Violation]]
CHECK_REGISTRY: list[CheckFn] = [
    check_schema_integrity,
    check_pre_assigned_shifts,
    check_booked_day,
    check_one_shift_per_day,
    check_demand,
    check_demand_group,
    check_demand_caps_report,
    check_staffing_relation,
    check_staffing_relations_report,
    check_target_hours,
    check_week_hours,
    check_shift_count,
    check_rest_time,
    check_free_days,
    check_flexible_free_days,
    check_consecutive_free_days,
    check_max_consecutive_work,
    check_supervision,
    check_job_preferences,
    check_coworker_preferences,
    check_unpleasant_distribution,
    check_max_weekend_days,
    check_max_special_fairness_days,
    check_weekend_fairness,
    check_weekend_preferences,
    check_time_preferences,
    check_demand_blocks,
    check_statistics_consistency,
]


def verify_solution(
    payload: dict,
    result: dict,
    *,
    task_name: str | None = None,
) -> VerificationReport:
    status = result.get("status")
    report = VerificationReport(
        task_name=task_name,
        status=status,
        slack_mode=result.get("slack_mode"),
    )

    if not isinstance(result.get("schedule"), dict):
        if status in NO_SCHEDULE_OK_STATUSES:
            report.notes.append(
                f"no 'schedule' field; status={status!r} (expected for this status)"
            )
        else:
            # Anything else — error/load_error/None/unrecognized — is a real
            # finding worth surfacing as hard, not silently passing.
            report.hard_violations.append(Violation(
                constraint="schema", severity="hard",
                person=None, day=None,
                message=(f"no 'schedule' field and status is {status!r} "
                         f"(not a recognized no-schedule status)"),
                detail={"status": status, "result_keys": sorted(result.keys())},
            ))
        return report

    indices = _build_indices(payload)
    shifts = flatten_schedule(payload, result)
    expected_cats = expected_violation_categories(result)

    for check_fn in CHECK_REGISTRY:
        try:
            violations = check_fn(payload, shifts, result, indices)
        except Exception as exc:
            # What a check could not look at is not verified.
            report.hard_violations.append(Violation(
                constraint="verifier_crash", severity="hard", person=None, day=None,
                message=f"{check_fn.__name__} crashed: {exc!r}",
                detail={"check": check_fn.__name__},
            ))
            continue
        for v in violations:
            severity = v.severity
            if severity == "hard":
                slack_cat = CONSTRAINT_SLACK_CATEGORY.get(v.constraint)
                if slack_cat and slack_cat in expected_cats:
                    severity = "expected"
            if severity == "hard":
                report.hard_violations.append(v)
            elif severity == "soft":
                report.soft_violations.append(v)
            elif severity == "expected":
                report.expected_violations.append(Violation(
                    constraint=v.constraint, severity="expected",
                    person=v.person, day=v.day, message=v.message, detail=v.detail,
                ))
            else:  # info
                report.notes.append(f"[{v.constraint}] {v.message}")
    return report
