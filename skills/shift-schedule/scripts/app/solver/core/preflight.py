"""Solver pre-check: what in the inputs makes a fully staffed schedule impossible."""

from __future__ import annotations

import copy
import datetime as _dt
from math import gcd as _gcd
import dataclasses
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from solver.core import flexible_pattern_formulation_solver as pf
from solver.core import solver_utils as su

WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


# How many of the other windows' shifts the one note about them spells out.
GIVEN_SHIFTS_LISTED = 5


@dataclass
class PreflightIssue:
    severity: str  # "blocking" | "warning" | "info"
    check: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightReport:
    total_target_hours: float
    total_min_demand_hours: float
    total_gap_hours: float
    # Person-hours of demand no candidate pattern can reach at all — the floor of
    # what will stay unstaffed however the solver tries.
    uncoverable_hours: float
    per_position: list[dict[str, Any]]
    issues: list[PreflightIssue] = field(default_factory=list)

    @property
    def blocking_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "blocking")

    @property
    def warning_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "warning")

    @property
    def info_count(self) -> int:
        return sum(1 for issue in self.issues if issue.severity == "info")

    @property
    def likely_strict_feasible(self) -> bool:
        return self.blocking_count == 0

    @property
    def proves_strict_infeasible(self) -> bool:
        """Every blocking issue is a proof, so one is enough to skip the strict check."""
        return self.blocking_count > 0

    def blocking(self) -> list[PreflightIssue]:
        return [issue for issue in self.issues if issue.severity == "blocking"]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "target_hours": round(self.total_target_hours, 2),
            "min_demand_hours": round(self.total_min_demand_hours, 2),
            "gap_hours": round(self.total_gap_hours, 2),
            "uncoverable_hours": round(self.uncoverable_hours, 2),
            "blocking": self.blocking_count,
            "warnings": self.warning_count,
            "info": self.info_count,
            "likely_strict_feasible": self.likely_strict_feasible,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary_dict(),
            "per_position": self.per_position,
            "issues": [dataclasses.asdict(issue) for issue in self.issues],
        }

    def log_lines(self, limit: int = 12) -> list[str]:
        if not self.issues:
            return ["[Pre-check] no problems found in the inputs."]
        lines = [
            f"[Pre-check] {self.blocking_count} blocking, {self.warning_count} warning(s), "
            f"{self.info_count} note(s); at least {self.uncoverable_hours:.1f}h of demand "
            f"cannot be staffed by anyone."
            if self.uncoverable_hours > 0
            else f"[Pre-check] {self.blocking_count} blocking, {self.warning_count} warning(s), "
            f"{self.info_count} note(s)."
        ]
        ordered = sorted(self.issues, key=lambda i: {"blocking": 0, "warning": 1, "info": 2}.get(i.severity, 3))
        for issue in ordered[:limit]:
            tag = "BLOCKING" if issue.severity == "blocking" else issue.severity
            lines.append(f"[Pre-check] {tag}: {issue.message}")
        if len(ordered) > limit:
            lines.append(f"[Pre-check] ... and {len(ordered) - limit} more (see preflight.json).")
        return lines


# Coverage index — the analytic mirror of generate_patterns

@dataclass
class CoverageIndex:
    """Who can be on duty where. Keys use the solver's wall-clock global slot
    (`(day-1)*SLOTS_PER_DAY + local_slot`), so a day-d overnight pattern and a
    day-d+1 early window meet in the same pool — exactly like the solver's
    `slot_to_patterns`."""
    coverers: dict[tuple[str, int], set[str]]
    # Persons owning a candidate pattern that STARTS at (position, global slot).
    starters: dict[tuple[str, int], set[str]]
    # Persons owning a candidate pattern that ENDS at (position, global slot)
    # (regular jobs only — a closing extension attaches where one ends).
    enders: dict[tuple[str, int], set[str]]
    # Days (period-day index) on which the person owns at least one pattern.
    person_days: dict[str, set[int]]
    # Positions the person owns at least one pattern on (regular jobs only).
    person_positions: dict[str, set[str]]
    # Any availability or demand window reaching past 24:00 (informational; the
    # day-count bounds handle it by judging each day on its exclusive slots).
    has_overnight: bool
    # (person, day) -> the last local slot a pattern booked on that day reaches,
    # for the days whose window outlives 28:00. Their windows say little: somebody
    # available around the clock has one to 36:00 every day.
    pattern_ends: dict[tuple[str, int], int] = field(default_factory=dict)


def _requirement_bounds(requirements: Iterable[dict]) -> tuple[int, int] | None:
    starts: list[int] = []
    ends: list[int] = []
    for req in requirements:
        s = su.parse_time_string_to_slot(req.get("from"))
        e = su.parse_time_string_to_slot(req.get("to"))
        if s is None or e is None:
            continue
        e = su.normalize_end_slot(s, e)
        starts.append(s)
        ends.append(e)
    if not starts:
        return None
    return min(starts), max(ends)


def coverage_index(data: dict, jobs_available: dict[str, list[dict]]) -> CoverageIndex:
    """Build the coverers/starters index for a preprocessed payload (see
    `run_preflight` for the preprocessing; `data` must carry
    `preassign_specific_keys` / `preassign_flexible` like the solver input)."""
    slots_per_day = pf.SLOTS_PER_DAY
    slots_per_hour = pf.SLOTS_PER_HOUR
    day_shapes = pf.DayShapes(data, jobs_available)

    positions = data.get("positions", []) or []
    aux_opening = {p["name"]: p for p in positions if p.get("auxiliaryTaskType") == "opening"}
    aux_closing = {p["name"]: p for p in positions if p.get("auxiliaryTaskType") == "closing"}

    coverers: dict[tuple[str, int], set[str]] = defaultdict(set)
    starters: dict[tuple[str, int], set[str]] = defaultdict(set)
    enders: dict[tuple[str, int], set[str]] = defaultdict(set)
    person_days: dict[str, set[int]] = defaultdict(set)
    person_positions: dict[str, set[str]] = defaultdict(set)
    pattern_ends: dict[tuple[str, int], int] = {}
    has_overnight = False

    for job in positions:
        for reqs in (job.get("monthDays", {}) or {}).values():
            bounds = _requirement_bounds(reqs or [])
            if bounds and bounds[1] > slots_per_day:
                has_overnight = True

    for person in data.get("persons", []) or []:
        person_name = person["name"]
        max_slots = int(su.parse_hours_value(person.get("maxShiftLength", pf.DEFAULT_MAX_SHIFT_LENGTH_HOURS)) * slots_per_hour)
        min_slots = int(su.parse_hours_value(person.get("minShiftLength", 0)) * slots_per_hour)

        availability = day_shapes.availability(person, data)
        for day, (p_start, p_end) in availability.items():
            if p_end > slots_per_day:
                has_overnight = True
            day_base = (day - 1) * slots_per_day

            for job in jobs_available.get(person_name, []):
                job_name = job["name"]
                if job_name in aux_opening or job_name in aux_closing:
                    continue
                # Duration 0 patterns exist in the solver but cover nothing.
                candidates = [
                    shape for shape in
                    day_shapes.shapes(person_name, job, day, (p_start, p_end), min_slots, max_slots) or ()
                    if shape[1] > 0
                ]
                if not candidates:
                    continue
                # Shifts after midnight that are booked on the next day count there.
                left_to_next_day = day_shapes.left_to_next_day(
                    person_name, job, day, availability, candidates, min_slots, max_slots)
                booked_here = [shape for shape in candidates if shape not in left_to_next_day]

                if booked_here:
                    person_days[person_name].add(day)
                    person_positions[person_name].add(job_name)
                ends = [start + duration for start, duration in booked_here]
                # Covered slots = the union of the candidate intervals. The grid
                # is contiguous ([window_start, window_end) whenever any pattern
                # fits), so a per-interval union is cheap for blocks/pins and
                # exact for the grid alike.
                covered: set[int] = set()
                for start, duration in booked_here:
                    starters[(job_name, day_base + start)].add(person_name)
                    enders[(job_name, day_base + start + duration)].add(person_name)
                    covered.update(range(start, start + duration))
                for slot in covered:
                    coverers[(job_name, day_base + slot)].add(person_name)

                # Auxiliary extensions: an opening window ending exactly where a
                # candidate starts (closing: starting exactly where one ends),
                # inside availability, with the WHOLE stretch within the max shift.
                for aux_name, aux_job in aux_opening.items():
                    if person_name not in (aux_job.get("allowedPersons") or []):
                        continue
                    win = pf._aux_window_for_day(aux_job, day, data)
                    if win is None:
                        continue
                    aux_start, aux_end = win
                    aux_dur = aux_end - aux_start
                    if aux_start < p_start:
                        continue
                    if any(start == aux_end and duration + aux_dur <= max_slots for start, duration in candidates):
                        for slot in range(aux_start, aux_end):
                            coverers[(aux_name, day_base + slot)].add(person_name)
                        starters[(aux_name, day_base + aux_start)].add(person_name)
                        person_days[person_name].add(day)
                        ends.append(aux_end + max_slots)
                for aux_name, aux_job in aux_closing.items():
                    if person_name not in (aux_job.get("allowedPersons") or []):
                        continue
                    win = pf._aux_window_for_day(aux_job, day, data)
                    if win is None:
                        continue
                    aux_start, aux_end = win
                    aux_dur = aux_end - aux_start
                    if aux_end > p_end:
                        continue
                    if any(start + duration == aux_start and duration + aux_dur <= max_slots for start, duration in candidates):
                        for slot in range(aux_start, aux_end):
                            coverers[(aux_name, day_base + slot)].add(person_name)
                        starters[(aux_name, day_base + aux_start)].add(person_name)
                        person_days[person_name].add(day)
                        ends.append(aux_end)

                if p_end * pf.MINUTES_PER_SLOT > su.FORMER_DAY_END_MINUTES and ends:
                    reach = min(p_end, max(ends))
                    pattern_ends[(person_name, day)] = max(reach, pattern_ends.get((person_name, day), 0))

    return CoverageIndex(
        coverers=dict(coverers),
        starters=dict(starters),
        enders=dict(enders),
        person_days=dict(person_days),
        person_positions=dict(person_positions),
        has_overnight=has_overnight,
        pattern_ends=pattern_ends,
    )


# Demand geometry helpers

@dataclass
class DemandWindow:
    position: str
    day: int
    start: int  # local slot
    end: int    # local slot (may exceed SLOTS_PER_DAY for overnight windows)
    min_persons: int
    max_persons: float  # inf when unlimited
    raw: dict


def _demand_windows(data: dict, issues: list[PreflightIssue]) -> list[DemandWindow]:
    out: list[DemandWindow] = []
    for position in data.get("positions", []) or []:
        pos_name = position.get("name")
        for day_key, day_windows in (position.get("monthDays", {}) or {}).items():
            try:
                day = su.day_index_from_key(data, day_key)
            except (TypeError, ValueError):
                issues.append(PreflightIssue(
                    "warning", "invalid_demand_day",
                    f"{pos_name}: demand keyed by unknown day {day_key!r} is ignored.",
                    {"position": pos_name, "day_key": day_key},
                ))
                continue
            if not isinstance(day_windows, list):
                continue
            for raw in day_windows:
                if not isinstance(raw, dict):
                    continue
                try:
                    start = su.parse_time_string_to_slot(raw.get("from"))
                    end = su.parse_time_string_to_slot(raw.get("to"))
                except (TypeError, ValueError, AttributeError):
                    start = end = None
                if start is None or end is None:
                    issues.append(PreflightIssue(
                        "blocking", "invalid_demand_time",
                        f"{pos_name} day {day}: demand window {raw.get('from')!r}-{raw.get('to')!r} "
                        f"has an invalid time — the solver rejects the payload.",
                        {"position": pos_name, "day": day, "window": raw},
                    ))
                    continue
                end = su.normalize_end_slot(start, end)
                if end <= start:
                    continue
                try:
                    min_persons = int(raw.get("minPersons") or 0)
                except (TypeError, ValueError):
                    min_persons = 0
                # A present maxPersons is a LITERAL cap in the solver, 0 included
                # (a stored 0 = "unlimited" never reaches the payload — the
                # builders omit the key); only an absent key means no cap.
                max_raw = raw.get("maxPersons")
                max_persons: float
                if max_raw in (None, ""):
                    max_persons = float("inf")
                else:
                    try:
                        max_persons = float(int(max_raw))
                    except (TypeError, ValueError):
                        max_persons = float("inf")
                out.append(DemandWindow(pos_name, day, start, end, max(0, min_persons), max_persons, raw))
    return out


def _group_windows(data: dict, positions_by_name: dict[str, dict]) -> list[tuple[str, list[str], int, int, int, int]]:
    """(group name, member positions, day, start, end, min) for every pooled window."""
    out = []
    for group in data.get("demandGroups", []) or []:
        if not isinstance(group, dict):
            continue
        name = group.get("name") or "group"
        members = [m for m in (group.get("positions") or []) if m in positions_by_name]
        for day_key, windows in (group.get("monthDays", {}) or {}).items():
            try:
                day = su.day_index_from_key(data, day_key)
            except (TypeError, ValueError):
                continue
            if not isinstance(windows, list):
                continue
            for raw in windows:
                if not isinstance(raw, dict):
                    continue
                try:
                    start = su.parse_time_string_to_slot(raw.get("from"))
                    end = su.parse_time_string_to_slot(raw.get("to"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if start is None or end is None:
                    continue
                end = su.normalize_end_slot(start, end)
                try:
                    min_persons = int(raw.get("minPersons") or 0)
                except (TypeError, ValueError):
                    min_persons = 0
                if end <= start or min_persons <= 0:
                    continue
                out.append((name, members, day, start, end, min_persons))
    return out


def _time_label(slot: int) -> str:
    """Local slot -> 'HH:MM', with a next-day marker past midnight ('01:00+1')."""
    minutes = slot * pf.MINUTES_PER_SLOT
    hours, mins = divmod(minutes, 60)
    if hours >= 24:
        return f"{hours - 24:02d}:{mins:02d}+1"
    return f"{hours:02d}:{mins:02d}"


def _day_label(axis: su.DayAxis, day: int) -> str:
    try:
        date = axis.dates[day - 1]
    except (IndexError, TypeError):
        return f"day {day}"
    return f"{WEEKDAY_NAMES[date.weekday()]} {date.isoformat()}"


def _given_label(axis: su.DayAxis, shift: dict) -> str:
    """One entry of the payload's publishedShifts; its day may lie outside the window."""
    date = axis.dates[0] + _dt.timedelta(days=int(shift["day"]) - 1)
    start, end = (su.parse_time_string_to_slot(shift[side]) for side in ("from", "to"))
    return (f"{shift['person']} {WEEKDAY_NAMES[date.weekday()]} {date.isoformat()} "
            f"{_time_label(start)}-{_time_label(end)} {shift['job']}").rstrip()


def _runs(slots: Iterable[int]) -> list[tuple[int, int]]:
    """Consecutive slot runs as (first, last+1)."""
    ordered = sorted(set(slots))
    runs: list[tuple[int, int]] = []
    for slot in ordered:
        if runs and runs[-1][1] == slot:
            runs[-1] = (runs[-1][0], slot + 1)
        else:
            runs.append((slot, slot + 1))
    return runs


def _max_bmatching(left: list[str], capacities: dict[str, int], edges: dict[str, set[str]]) -> int:
    """Size of a maximum b-matching: each `left` node once, each right node up to
    its capacity (tiny instances — augmenting paths are plenty)."""
    right_slots: list[tuple[str, int]] = [
        (name, k) for name, cap in capacities.items() for k in range(cap)
    ]
    match_right: dict[tuple[str, int], str] = {}

    def try_assign(person: str, seen: set[tuple[str, int]]) -> bool:
        for slot in right_slots:
            if slot[0] not in edges.get(person, ()) or slot in seen:
                continue
            seen.add(slot)
            holder = match_right.get(slot)
            if holder is None or try_assign(holder, seen):
                match_right[slot] = person
                return True
        return False

    size = 0
    for person in left:
        if try_assign(person, set()):
            size += 1
    return size


# The pre-check

def run_preflight(payload: dict) -> PreflightReport:
    """Run every check on a COPY of `payload` (the caller's dict is untouched;
    the copy is normalized exactly like the solver input)."""
    # Deferred import: meta_algorithm imports this module at load time.
    from solver.core import meta_algorithm as ma

    data = ma.normalize_input_payload(copy.deepcopy(payload))
    jobs_available, target_hours, _max_daily, _ruhzeit, paid_vacation = ma.preprocess_data(data)
    constraints = ma.get_auto_filled_constraints(data)
    axis = su.get_day_axis(data)
    slots_per_day = pf.SLOTS_PER_DAY
    hours_per_slot = pf.HOURS_PER_SLOT
    fast_mode = constraints.get("solve_mode") != "rest_time_only"

    issues: list[PreflightIssue] = []
    persons = data.get("persons", []) or []
    positions = data.get("positions", []) or []
    persons_by_name = {p.get("name"): p for p in persons if p.get("name")}
    positions_by_name = {p.get("name"): p for p in positions if p.get("name")}
    aux_names = {p.get("name") for p in positions if p.get("auxiliaryTaskType") in ("opening", "closing")}

    index = coverage_index(data, jobs_available)
    windows = _demand_windows(data, issues)
    group_windows = _group_windows(data, positions_by_name)

    def day_base(day: int) -> int:
        return (day - 1) * slots_per_day

    # --- per-slot demand tables ---------------------------------------------
    # need[(position, g)] = minimum head count; cap[(position, g)] = maximum
    # (inf when unlimited).
    need: dict[tuple[str, int], int] = {}
    cap: dict[tuple[str, int], float] = {}
    for w in windows:
        for slot in range(w.start, w.end):
            key = (w.position, day_base(w.day) + slot)
            need[key] = max(need.get(key, 0), w.min_persons)
            cap[key] = min(cap.get(key, float("inf")), w.max_persons)
    group_need: dict[tuple[str, int], int] = {}
    group_members: dict[str, list[str]] = {}
    for (g_name, members, day, start, end, min_persons) in group_windows:
        group_members[g_name] = members
        for slot in range(start, end):
            key = (g_name, day_base(day) + slot)
            group_need[key] = max(group_need.get(key, 0), min_persons)

    # The COVERABLE part of the demand: a slot nobody can reach is reported
    # once, as a wall, and must not echo through every derived bound (hours,
    # day capacity, concurrency) — those are judged on what CAN be staffed,
    # which keeps each of them a sharp, non-redundant proof.
    cov_need: dict[tuple[str, int], int] = {
        key: min(minimum, len(index.coverers.get(key, ()))) for key, minimum in need.items()
    }
    cov_group_need: dict[tuple[str, int], int] = {}
    for (g_name, g), pooled in group_need.items():
        reachable: set[str] = set()
        for member in group_members.get(g_name, []):
            reachable |= index.coverers.get((member, g), set())
        cov_group_need[(g_name, g)] = min(pooled, len(reachable))

    # --- input validity ------------------------------------------------------
    for position in positions:
        pos_name = position.get("name")
        missing = [n for n in (position.get("allowedPersons") or []) if n not in persons_by_name]
        if missing:
            issues.append(PreflightIssue(
                "warning", "unknown_allowed_person",
                f"{pos_name} lists people who are not on the roster ({', '.join(map(str, missing))}); they are ignored.",
                {"position": pos_name, "unknown": missing},
            ))
    for w in windows:
        if w.max_persons < w.min_persons:
            issues.append(PreflightIssue(
                "blocking", "max_less_than_min",
                f"{w.position} {_day_label(axis, w.day)} {_time_label(w.start)}-{_time_label(w.end)}: "
                f"the maximum head count ({int(w.max_persons)}) is below the minimum ({w.min_persons}).",
                {"position": w.position, "day": w.day, "minPersons": w.min_persons,
                 "maxPersons": int(w.max_persons)},
            ))

    aux_hull: dict[tuple[str, int], tuple[int, int]] = {}
    for w in windows:
        if w.position in aux_names:
            lo, hi = aux_hull.get((w.position, w.day), (w.start, w.end))
            aux_hull[(w.position, w.day)] = (min(lo, w.start), max(hi, w.end))
    regular_names = [name for name in positions_by_name if name not in aux_names]
    aux_kind = {p.get("name"): p.get("auxiliaryTaskType") for p in positions if p.get("name") in aux_names}

    def usable_coverers(position: str, day: int, g: int) -> set[str]:
        people = index.coverers.get((position, g), set())
        kind = aux_kind.get(position)
        hull = aux_hull.get((position, day))
        if kind is None or hull is None or not people:
            return people
        base = day_base(day)
        if kind == "opening":
            meet = base + hull[1]  # the regular piece starts where the window ends
            return {
                p for p in people
                if any(p in index.starters.get((j, meet), ()) and cap.get((j, meet), float("inf")) >= 1
                       for j in regular_names)
            }
        meet = base + hull[0]  # the regular piece ends where the window starts
        return {
            p for p in people
            if any(p in index.enders.get((j, meet), ()) and cap.get((j, meet - 1), float("inf")) >= 1
                   for j in regular_names)
        }

    uncoverable_slots = 0.0
    for w in windows:
        if w.min_persons <= 0:
            continue
        failing: list[int] = []
        worst = w.min_persons
        for slot in range(w.start, w.end):
            people = usable_coverers(w.position, w.day, day_base(w.day) + slot)
            if len(people) < w.min_persons:
                failing.append(slot)
                worst = min(worst, len(people))
                uncoverable_slots += w.min_persons - len(people)
        if not failing:
            continue
        allowed = [n for n in (positions_by_name.get(w.position, {}).get("allowedPersons") or []) if n in persons_by_name]
        # A reason the owner can act on: no eligible people at all, nobody
        # available at that time, or available people whose shortest allowed
        # shift does not fit (min shift length vs the job's operating hours).
        first_failing = failing[0]
        available_then = [
            n for n in allowed
            if _available_at(persons_by_name[n], data, w.day, first_failing)
        ]
        raw_people = index.coverers.get((w.position, day_base(w.day) + first_failing), set())
        if not allowed:
            reason = "nobody is eligible for this job"
        elif w.position in aux_names and len(raw_people) >= w.min_persons:
            reason = "the regular shift it would extend is capped at 0 people where they meet"
        elif not available_then:
            reason = "nobody eligible is available then"
        elif (data.get("RulesOverview") or {}).get("Bedarfsorientierte Schichtblöcke") == "Aktiv":
            reason = (
                "shifts follow the demand, and none that starts where it rises and ends where it falls fits "
                f"there: it would be longer than {pf.LONGEST_DEMAND_BLOCK_HOURS} h and than the longest shift "
                "allowed, or longer than people are available. Turn that rule off, or raise the longest shift"
            )
        else:
            reason = (
                f"{len(available_then)} eligible {'person is' if len(available_then) == 1 else 'people are'} "
                f"available but no shift of their minimum length fits the job's hours there"
            )
        ranges = ", ".join(f"{_time_label(a)}-{_time_label(b)}" for a, b in _runs(failing))
        issues.append(PreflightIssue(
            "blocking", "demand_slot_uncoverable",
            f"{w.position} {_day_label(axis, w.day)} {_time_label(w.start)}-{_time_label(w.end)} needs "
            f"{w.min_persons}, but at most {worst} {'person' if worst == 1 else 'people'} can be scheduled "
            f"during {ranges} ({reason}).",
            {"position": w.position, "day": w.day, "from": _time_label(w.start), "to": _time_label(w.end),
             "minPersons": w.min_persons, "max_coverable": worst, "reason": reason,
             "uncoverable_ranges": [[_time_label(a), _time_label(b)] for a, b in _runs(failing)],
             "uncoverable_slots": [day_base(w.day) + s for s in failing],
             "available_then": available_then, "allowed": allowed},
        ))

    # --- concurrent demand vs. distinct people (per wall-clock slot) ---------
    # Every position's minimum at a slot needs its own people (a person is on one
    # job at a time); a pooled group at that slot needs `min` distinct people
    # across its members on top of every non-member position's minimum.
    by_global: dict[int, list[str]] = defaultdict(list)
    for (pos_name, g) in cov_need:
        by_global[g].append(pos_name)
    for (g_name, g) in cov_group_need:
        by_global[g]  # ensure the slot exists
    concurrency_failures: dict[int, list[tuple[int, int, int]]] = defaultdict(list)  # day -> (slot, need, people)
    for g, pos_names in by_global.items():
        total_need = sum(cov_need.get((p, g), 0) for p in pos_names)
        for g_name, members in group_members.items():
            pooled = cov_group_need.get((g_name, g), 0)
            if pooled <= 0:
                continue
            outside = sum(cov_need.get((p, g), 0) for p in pos_names if p not in members)
            total_need = max(total_need, pooled + outside)
        if total_need <= 0:
            continue
        people: set[str] = set()
        for pos_name in positions_by_name:
            people |= index.coverers.get((pos_name, g), set())
        if total_need > len(people):
            day = g // slots_per_day + 1
            concurrency_failures[day].append((g - day_base(day), total_need, len(people)))
    for day, entries in sorted(concurrency_failures.items()):
        entries.sort()
        # Report one line per contiguous run, keyed by the worst shortfall.
        runs = _runs(slot for slot, _n, _p in entries)
        for a, b in runs:
            in_run = [e for e in entries if a <= e[0] < b]
            worst_need = max(e[1] for e in in_run)
            fewest = min(e[2] for e in in_run)
            issues.append(PreflightIssue(
                "blocking", "concurrent_demand_exceeds_people",
                f"{_day_label(axis, day)} {_time_label(a)}-{_time_label(b)}: the jobs together need "
                f"{worst_need} people at the same time, but only {fewest} can be on duty then.",
                {"day": day, "from": _time_label(a), "to": _time_label(b), "need": worst_need,
                 "people": fewest, "positions": sorted(positions_by_name),
                 "slots": [day_base(day) + s for s in range(a, b)],
                 # Per slot: [global slot, people needed, people who can be on duty]
                 # — the exact claim the harness checks against real results.
                 "slot_bounds": [[day_base(day) + s, n, p] for (s, n, p) in in_run]},
            ))

    # --- pooled groups: per slot, distinct coverable people and hard caps ----
    for (g_name, members, day, start, end, min_persons) in group_windows:
        base = day_base(day)
        short_slots: list[int] = []
        slot_counts: dict[int, int] = {}
        fewest = min_persons
        cap_short: list[int] = []
        for slot in range(start, end):
            g = base + slot
            candidates: set[str] = set()
            for member in members:
                candidates |= index.coverers.get((member, g), set())
            if len(candidates) < min_persons:
                short_slots.append(slot)
                slot_counts[slot] = len(candidates)
                fewest = min(fewest, len(candidates))
            capacity = 0.0
            for member in members:
                if (member, g) in cap:
                    capacity += cap[(member, g)]
                elif index.coverers.get((member, g)):
                    capacity = float("inf")  # inside the job window, no cap there
            if capacity < min_persons:
                cap_short.append(slot)
        if short_slots:
            ranges = ", ".join(f"{_time_label(a)}-{_time_label(b)}" for a, b in _runs(short_slots))
            issues.append(PreflightIssue(
                "blocking", "group_slot_uncoverable",
                f"Shared staffing '{g_name}' {_day_label(axis, day)} {_time_label(start)}-{_time_label(end)} needs "
                f"{min_persons} across {', '.join(members)}, but at most {fewest} can be on duty during {ranges}.",
                {"group": g_name, "positions": members, "day": day, "minPersons": min_persons,
                 "max_coverable": fewest, "slots": [base + s for s in short_slots],
                 # Per slot: [global slot, people who can be on duty across the members].
                 "slot_bounds": [[base + s, slot_counts[s]] for s in short_slots]},
            ))
        if cap_short:
            ranges = ", ".join(f"{_time_label(a)}-{_time_label(b)}" for a, b in _runs(cap_short))
            issues.append(PreflightIssue(
                "blocking", "group_capacity_shortage",
                f"Shared staffing '{g_name}' {_day_label(axis, day)} needs {min_persons} across "
                f"{', '.join(members)}, but the member jobs' maximum head counts allow fewer during {ranges}.",
                {"group": g_name, "positions": members, "day": day, "minPersons": min_persons,
                 "slots": [base + s for s in cap_short]},
            ))

    for relation in data.get("staffingRelations", []) or []:
        if not isinstance(relation, dict) or relation.get("strength") == "preferred":
            continue
        rel_name = relation.get("name") or "relation"
        op = relation.get("op")
        try:
            rhs = int(relation.get("rhs", 0) or 0)
        except (TypeError, ValueError):
            continue
        terms = [
            (t.get("position"), int(t.get("coef", 0)))
            for t in relation.get("terms") or []
            if isinstance(t, dict) and isinstance(t.get("position"), str) and int(t.get("coef", 0) or 0) != 0
        ]
        if op not in (">=", "<=", "=") or not terms:
            continue
        staffed_only = relation.get("appliesWhen") == "staffed"
        coef_gcd = 0
        for _job, coef in terms:
            coef_gcd = _gcd(coef_gcd, abs(coef))
        failing_by_day: dict[int, list[tuple[int, dict[str, list[Any]]]]] = defaultdict(list)
        for g in pf._relation_scoped_slots(data, relation):
            box: dict[str, list[Any]] = {}
            empty = False
            for job, _coef in terms:
                low = need.get((job, g), 0)
                high = min(cap.get((job, g), float("inf")), float(len(index.coverers.get((job, g), ()))))
                if low > high:
                    empty = True
                box[job] = [low, high]
            if empty:
                continue
            if staffed_only and all(box[job][0] <= 0 for job, _c in terms):
                continue
            highest = sum(c * (box[j][1] if c > 0 else box[j][0]) for j, c in terms)
            lowest = sum(c * (box[j][0] if c > 0 else box[j][1]) for j, c in terms)
            if op == ">=":
                impossible = highest < rhs
            elif op == "<=":
                impossible = lowest > rhs
            else:
                impossible = not (lowest <= rhs <= highest) or rhs % coef_gcd != 0
            if impossible:
                day = g // slots_per_day + 1
                failing_by_day[day].append((g - day_base(day), box))
        for day, entries in sorted(failing_by_day.items()):
            base = day_base(day)
            slots = [slot for slot, _box in entries]
            ranges = ", ".join(f"{_time_label(a)}-{_time_label(b)}" for a, b in _runs(slots))
            first_box = entries[0][1]
            bounds_text = ", ".join(
                f"{job} {int(lo)}-{'any' if hi == float('inf') else int(hi)}" for job, (lo, hi) in first_box.items()
            )
            issues.append(PreflightIssue(
                "blocking", "staffing_relation_impossible",
                f"Staffing ratio '{rel_name}' {_day_label(axis, day)} {ranges}: the head counts the jobs "
                f"allow there ({bounds_text} people) can never satisfy it.",
                {"relation": rel_name, "rule": relation.get("rule") or rel_name, "day": day, "op": op, "rhs": rhs,
                 "terms": [{"position": j, "coef": c} for j, c in terms],
                 "applies_when": "staffed" if staffed_only else "always",
                 "slots": [base + s for s in slots],
                 # Lets the Rules panel turn the global slots back into times.
                 "slot_minutes": pf.MINUTES_PER_SLOT,
                 "slots_per_day": slots_per_day,
                 # Per slot: [global slot, {job: [min, max]}] — the box the proof used.
                 "slot_bounds": [
                     [base + s, {j: [lo, None if hi == float("inf") else int(hi)] for j, (lo, hi) in b.items()}]
                     for s, b in entries
                 ]},
            ))

    # --- demand steps behind a capped window ---------------------------------
    # When the head count rises at t from a window capped BELOW the new level,
    # the extra people cannot have been on duty at t-1, so their pattern must
    # START at t. Fewer such starters than needed = impossible.
    by_position_day: dict[tuple[str, int], list[DemandWindow]] = defaultdict(list)
    for w in windows:
        by_position_day[(w.position, w.day)].append(w)
    for (pos_name, day), pos_windows in by_position_day.items():
        if pos_name in aux_names:
            continue
        for w in pos_windows:
            g = day_base(day) + w.start
            need_here = cov_need.get((pos_name, g), 0)
            if need_here <= 0:
                continue
            before = [b for b in pos_windows if b.end == w.start]
            if not before:
                continue
            cap_before = sum(b.max_persons for b in before)
            if cap_before >= need_here:
                continue
            extra = need_here - int(cap_before)
            starters = index.starters.get((pos_name, g), set())
            if len(starters) < extra:
                issues.append(PreflightIssue(
                    "blocking", "demand_step_starters_shortage",
                    f"{pos_name} {_day_label(axis, day)}: the head count rises to {need_here} at "
                    f"{_time_label(w.start)} behind a window capped at {int(cap_before)}, so {extra} "
                    f"{'person' if extra == 1 else 'people'} would have to start a shift exactly then, "
                    f"but only {len(starters)} can.",
                    {"position": pos_name, "day": day, "step": _time_label(w.start), "need": need_here,
                     "cap_before": int(cap_before), "starters": sorted(starters),
                     "slots": [g]},
                ))

    # --- hours: hard target caps vs. minimum demand ---------------------------
    total_target = sum(target_hours.get(p.get("name"), 0.0) for p in persons)

    def per_slot_totals(position_need: dict[tuple[str, int], int], pooled_need: dict[tuple[str, int], int]) -> dict[int, int]:
        totals: dict[int, int] = {}
        for (pos_name, g), n in position_need.items():
            totals[g] = totals.get(g, 0) + n
        for (g_name, g), pooled in pooled_need.items():
            members = group_members.get(g_name, [])
            outside = sum(position_need.get((p, g), 0) for p in positions_by_name if p not in members)
            totals[g] = max(totals.get(g, 0), pooled + outside)
        return totals

    raw_slot_need = per_slot_totals(need, group_need)
    slot_need = per_slot_totals(cov_need, cov_group_need)
    total_min_demand = sum(raw_slot_need.values()) * hours_per_slot
    coverable_demand = sum(slot_need.values()) * hours_per_slot
    # Target hours are a hard cap only for people WITH target hours; someone
    # at 0 has no cap at all, so the arithmetic proves nothing then.
    uncapped = [name for name, days in index.person_days.items() if days and target_hours.get(name, 0.0) <= 0]
    if not uncapped and total_target + 1e-6 < coverable_demand:
        issues.append(PreflightIssue(
            "blocking", "total_target_vs_min_demand",
            f"The roster's target hours add up to {total_target:.1f}h, but the staffable minimum demand "
            f"alone needs {coverable_demand:.1f}h — {coverable_demand - total_target:.1f}h cannot be "
            f"staffed without raising someone's target hours.",
            {"target_hours": round(total_target, 2), "min_demand_hours": round(total_min_demand, 2),
             "coverable_demand_hours": round(coverable_demand, 2),
             "gap_hours": round(coverable_demand - total_target, 2)},
        ))

    per_position: list[dict[str, Any]] = []
    for position in positions:
        pos_name = position.get("name")
        pos_need_hours = sum(n for (p, _g), n in need.items() if p == pos_name) * hours_per_slot
        pos_coverable_hours = sum(n for (p, _g), n in cov_need.items() if p == pos_name) * hours_per_slot
        workers = [name for name, jobs in index.person_positions.items() if pos_name in jobs]
        allowed_target = sum(target_hours.get(name, 0.0) for name in workers)
        pos_uncapped = [name for name in workers if target_hours.get(name, 0.0) <= 0]
        row = {
            "position": pos_name,
            "allowed_persons": list(position.get("allowedPersons") or []),
            "coverable_by": sorted(workers),
            "allowed_target_hours": round(allowed_target, 2),
            "min_demand_hours": round(pos_need_hours, 2),
            "coverable_demand_hours": round(pos_coverable_hours, 2),
            "gap_hours": round(pos_coverable_hours - allowed_target, 2),
        }
        per_position.append(row)
        if pos_name in aux_names or pos_uncapped or pos_coverable_hours <= 0:
            continue
        if allowed_target + 1e-6 < pos_coverable_hours:
            issues.append(PreflightIssue(
                "blocking", "position_target_vs_min_demand",
                f"{pos_name} needs {pos_coverable_hours:.1f}h of staffable minimum demand, but the people who "
                f"can work it ({', '.join(sorted(workers))}) have only {allowed_target:.1f}h of target hours together.",
                row,
            ))

    # --- day-count capacity ---------------------------------------------------
    # A pattern is attributed to the day it starts on, and it can reach past
    # midnight (availability up to 36:00), so a wall-clock head count at 01:00
    # may be a PREVIOUS-day shift.
    exclusive_start: dict[int, int] = {}
    latest_end: dict[int, int] = {}
    for person in persons:
        for day in range(1, axis.num_days + 1):
            window = _availability_slots(person, data, day)
            if window is not None:
                end = window[1]
                if end * pf.MINUTES_PER_SLOT > su.FORMER_DAY_END_MINUTES:
                    end = index.pattern_ends.get((person.get("name"), day), 0)
                latest_end[day] = max(latest_end.get(day, 0), end)
    for day in range(1, axis.num_days + 1):
        exclusive_start[day] = max(0, latest_end.get(day - 1, 0) - slots_per_day)

    # --- hours of one calendar week vs. that week's minimum demand ------------
    # `weekHours` caps the shifts booked on the week's days. The demand from the
    # week's exclusive start (see above) to its last midnight can only be covered
    # by such shifts, so it is a lower bound of the hours that week takes.
    week_most: dict[tuple[int, int], dict[str, float]] = defaultdict(dict)
    for person in persons:
        for first_day, last_day, most in pf.week_hours(person):
            week_most[first_day, last_day][person.get("name")] = most
    for (first_day, last_day), most_of in sorted(week_most.items()):
        workers = [name for name, days in index.person_days.items()
                   if any(first_day <= day <= last_day for day in days)]
        # The whole window's target binds in the week as well.
        caps = [min((v for v in (most_of.get(name), target_hours.get(name, 0.0) or None) if v is not None),
                    default=None) for name in workers]
        if None in caps:
            continue
        week_need = sum(slot_need.get(g, 0) for g in range(
            day_base(first_day) + exclusive_start[first_day], day_base(last_day) + slots_per_day)) * hours_per_slot
        if sum(caps) + 1e-6 < week_need:
            issues.append(PreflightIssue(
                "blocking", "week_target_vs_min_demand",
                f"The week from {_day_label(axis, first_day)} to {_day_label(axis, last_day)} needs "
                f"{week_need:.1f}h of staffable minimum demand, but the people who are there may work "
                f"{sum(caps):.1f}h in one week together — {week_need - sum(caps):.1f}h cannot be staffed "
                f"without raising someone's weekly hours.",
                {"day": first_day, "last_day": last_day, "week_hours": round(sum(caps), 2),
                 "coverable_demand_hours": round(week_need, 2), "gap_hours": round(week_need - sum(caps), 2)},
            ))

    if True:
        regular_positions = [p for p in positions_by_name if p not in aux_names]
        num_days = axis.num_days
        # Per day: distinct people needed = the largest concurrent minimum over
        # the day's slots (people on duty at one moment are distinct), and in
        # fast mode additionally one per position's peak (one shift per day).
        required_person_days = 0
        per_day_requirement: dict[int, int] = {}
        for day in range(1, num_days + 1):
            base = day_base(day)
            first = base + exclusive_start[day]
            day_need = 0
            for g in range(first, base + slots_per_day):
                day_need = max(day_need, slot_need.get(g, 0))
            if fast_mode:
                peaks = 0
                for pos_name in regular_positions:
                    peaks += max((cov_need.get((pos_name, g), 0) for g in range(first, base + slots_per_day)), default=0)
                day_need = max(day_need, peaks)
            if day_need > 0:
                per_day_requirement[day] = day_need
                required_person_days += day_need

        if fast_mode:
            # Per day, a b-matching: position j needs peak_j DISTINCT people, each
            # owning a pattern covering one of j's peak slots; a person works one
            # position per day, so the sets are disjoint.
            for day in range(1, num_days + 1):
                base = day_base(day)
                first = base + exclusive_start[day]
                capacities: dict[str, int] = {}
                edges: dict[str, set[str]] = defaultdict(set)
                for pos_name in regular_positions:
                    day_slots = [g for g in range(first, base + slots_per_day) if cov_need.get((pos_name, g), 0) > 0]
                    if not day_slots:
                        continue
                    peak = max(cov_need[(pos_name, g)] for g in day_slots)
                    capacities[pos_name] = peak
                    for g in day_slots:
                        if cov_need[(pos_name, g)] == peak:
                            for person in index.coverers.get((pos_name, g), set()):
                                edges[person].add(pos_name)
                if not capacities:
                    continue
                total = sum(capacities.values())
                matched = _max_bmatching(sorted(edges), capacities, edges)
                if matched < total:
                    issues.append(PreflightIssue(
                        "blocking", "day_people_shortage",
                        f"{_day_label(axis, day)}: the jobs need {total} different people that day "
                        f"({', '.join(f'{p} x{c}' for p, c in sorted(capacities.items()))}), but only {matched} "
                        f"can be matched — everyone works at most one shift per day.",
                        {"day": day, "need": total, "matched": matched,
                         "positions": sorted(capacities), "per_position": capacities},
                    ))

        if required_person_days > 0:
            weekend_days = su.get_weekend_day_set(data)
            # The special-day cap counts the manually SELECTED dates only
            # (add_max_special_fairness_days_constraints), not the weekends.
            special_days = pf.get_selected_special_fairness_days(data)
            capacity = 0
            per_person_cap: dict[str, int] = {}
            for person in persons:
                name = person.get("name")
                available = sorted(index.person_days.get(name, set()))
                person_cap = len(available)
                free_days = constraints["enforce_free_days"].get(name)
                if free_days:
                    if constraints.get("fairness_active"):
                        import math
                        min_free = math.ceil(num_days / 7.0 * free_days)
                        person_cap = min(person_cap, max(0, (num_days - min_free) - paid_vacation.get(name, 0)))
                    else:
                        # Exact weekdays off: the best case drops the `free_days`
                        # weekdays with the fewest pattern days.
                        per_weekday: dict[int, int] = defaultdict(int)
                        for d in available:
                            per_weekday[axis.weekday(d)] += 1
                        counts = sorted(per_weekday.get(wd, 0) for wd in range(7))
                        person_cap = min(person_cap, len(available) - sum(counts[:free_days]))
                limit = constraints["enforce_max_consecutive_work"].get(name)
                if limit:
                    person_cap = min(person_cap, num_days - num_days // (limit + 1))
                # Each cap bounds the worked days on ITS day set.
                weekend_cap = constraints["enforce_max_weekend_days"].get(name)
                if weekend_cap is not None:
                    weekend_available = sum(1 for d in available if d in weekend_days)
                    person_cap = min(person_cap, len(available) - max(0, weekend_available - weekend_cap))
                special_cap = constraints["enforce_max_special_fairness_days"].get(name)
                if special_cap is not None:
                    special_available = sum(1 for d in available if d in special_days)
                    person_cap = min(person_cap, len(available) - max(0, special_available - special_cap))
                person_cap = max(0, person_cap)
                per_person_cap[name] = person_cap
                capacity += person_cap
            if required_person_days > capacity:
                issues.append(PreflightIssue(
                    "blocking", "day_capacity_shortage",
                    f"The demand needs {required_person_days} person-days over the window, but the day-count "
                    f"rules (free days, consecutive days, weekend caps) and the availability leave capacity "
                    f"for only {capacity}.",
                    {"required_person_days": required_person_days, "capacity": capacity,
                     "per_person_capacity": per_person_cap,
                     "per_day_requirement": {str(d): n for d, n in sorted(per_day_requirement.items())}},
                ))

            # Weekend caps alone: weekend person-days needed vs. what the caps allow.
            if constraints["enforce_max_weekend_days"]:
                weekend_required = sum(n for d, n in per_day_requirement.items() if d in weekend_days)
                if weekend_required > 0:
                    weekend_capacity = 0
                    for person in persons:
                        name = person.get("name")
                        coverable = sum(1 for d in index.person_days.get(name, set()) if d in weekend_days)
                        wcap = constraints["enforce_max_weekend_days"].get(name)
                        weekend_capacity += coverable if wcap is None else min(wcap, coverable)
                    if weekend_required > weekend_capacity:
                        issues.append(PreflightIssue(
                            "blocking", "weekend_cap_capacity_shortage",
                            f"Weekend demand needs {weekend_required} person-days on Saturdays/Sundays, but the "
                            f"max-weekend-day caps allow only {weekend_capacity}.",
                            {"required_person_days": weekend_required, "capacity": weekend_capacity},
                        ))

    # --- pre-assignments ------------------------------------------------------
    preassigned_hours: dict[str, float] = {}
    realizable_days: dict[tuple[str, int], int] = defaultdict(int)
    day_shapes = pf.DayShapes(data, jobs_available)
    counted: set[tuple[str, int, int]] = set()
    for person in persons:
        name = person.get("name")
        if not name:
            continue
        for pre in person.get("preAssignedShifts") or []:
            if not isinstance(pre, dict):
                continue
            day = pre.get("day")
            try:
                start = su.parse_time_string_to_slot(pre.get("from")) if pre.get("from") else None
                end = su.parse_time_string_to_slot(pre.get("to")) if pre.get("to") else None
            except (TypeError, ValueError, AttributeError):
                start = end = None
            if not isinstance(day, int) or start is None or end is None:
                issues.append(PreflightIssue(
                    "warning", "invalid_preassigned_shift",
                    f"{name}: a pre-assigned shift has an invalid day or time and is ignored.",
                    {"person": name, "shift": pre},
                ))
                continue
            end = su.normalize_end_slot(start, end)
            if end <= start:
                issues.append(PreflightIssue(
                    "warning", "invalid_preassigned_duration",
                    f"{name} {_day_label(axis, day)}: the pre-assigned shift {pre.get('from')}-{pre.get('to')} "
                    f"has no duration and is ignored.",
                    {"person": name, "day": day, "from": pre.get("from"), "to": pre.get("to")},
                ))
                continue
            duration_hours = (end - start) * hours_per_slot
            job = pre.get("job")
            label = f"{name} {_day_label(axis, day)} {_time_label(start)}-{_time_label(end)}"
            if job and job not in positions_by_name:
                issues.append(PreflightIssue(
                    "warning", "preassigned_unknown_job",
                    f"{label}: pre-assigned to unknown job {job!r}; the shift is dropped.",
                    {"person": name, "day": day, "job": job},
                ))
                continue
            if job and name not in (positions_by_name[job].get("allowedPersons") or []):
                issues.append(PreflightIssue(
                    "warning", "preassigned_disallowed_job",
                    f"{label}: pre-assigned to {job}, which {name} is not eligible for; the shift is dropped.",
                    {"person": name, "day": day, "job": job},
                ))
                continue
            if not _available_range(person, data, day, start, end):
                issues.append(PreflightIssue(
                    "warning", "preassigned_outside_availability",
                    f"{label}: the pre-assigned shift lies outside {name}'s availability; the solver drops it.",
                    {"person": name, "day": day, "from": pre.get("from"), "to": pre.get("to")},
                ))
                continue
            # The same hours twice (01:00 on day 2 is 25:00 on day 1) are one shift.
            if (name, day_base(day) + start, end - start) not in counted:
                counted.add((name, day_base(day) + start, end - start))
                preassigned_hours[name] = preassigned_hours.get(name, 0.0) + duration_hours
                booked_day = _booked_day(day_shapes, person, data, jobs_available, job, day, (start, end - start))
                if booked_day is not None:
                    realizable_days[(name, booked_day)] += 1
            min_shift = su.parse_hours_value(person.get("minShiftLength", 0))
            max_shift = su.parse_hours_value(person.get("maxShiftLength", pf.DEFAULT_MAX_SHIFT_LENGTH_HOURS))
            if duration_hours + 1e-6 < min_shift or duration_hours > max_shift + 1e-6:
                issues.append(PreflightIssue(
                    "info", "preassigned_shift_length",
                    f"{label}: the pre-assigned shift is outside {name}'s {min_shift:g}-{max_shift:g}h shift "
                    f"length bounds; it is honoured as pinned.",
                    {"person": name, "day": day, "duration_hours": round(duration_hours, 2),
                     "minShiftLength": min_shift, "maxShiftLength": max_shift},
                ))
    for (name, day), count in realizable_days.items():
        if count > 1:
            severity = "blocking" if fast_mode else "warning"
            issues.append(PreflightIssue(
                severity, "multiple_preassigned_same_day",
                f"{name} {_day_label(axis, day)} has {count} pre-assigned shifts"
                + (" — at most one shift per day is allowed in fast mode." if fast_mode else "."),
                {"person": name, "day": day, "count": count},
            ))
    for name, hours in preassigned_hours.items():
        target = target_hours.get(name, 0.0)
        if target > 0 and target + 1e-6 < hours:
            issues.append(PreflightIssue(
                "blocking", "preassigned_exceeds_target",
                f"{name}'s pre-assigned shifts add up to {hours:.1f}h, above the {target:.1f}h target hours.",
                {"person": name, "target_hours": target, "preassigned_hours": round(hours, 2)},
            ))

    # --- shifts other windows have published (published_neighbours.py) ---------
    given = [shift for shift in data.get("publishedShifts") or [] if isinstance(shift, dict)]
    if given:
        rest = max(float(shift.get("restHours") or 0) for shift in given)
        listed = "; ".join(_given_label(axis, shift) for shift in given[:GIVEN_SHIFTS_LISTED])
        more = f"; and {len(given) - GIVEN_SHIFTS_LISTED} more" if len(given) > GIVEN_SHIFTS_LISTED else ""
        ended = {(shift["person"], day) for shift in given for day in shift.get("daysOff") or []}
        off = (f" {len(ended)} days are off because the days worked there are as many in a row as allowed."
               if ended else "")
        issues.append(PreflightIssue(
            "info", "published_shifts",
            f"{len(given)} {'shift' if len(given) == 1 else 'shifts'} of other published schedules count here: their "
            f"hours are staffed already, and their people rest {rest:g}h before and after them ({listed}{more}).{off}",
            {"shifts": given},
        ))

    # --- qualification rule with nobody to supervise -------------------------
    rules = data.get("RulesOverview") or {}
    if rules.get("Qualifikationslevel", "Aktiv") != "Nicht Aktiv":
        beginners = [p.get("name") for p in persons if str(p.get("skillLevel", "")).strip().lower() == "anfänger"]
        experts = [p.get("name") for p in persons if str(p.get("skillLevel", "")).strip().lower() == "experte"]
        if beginners and not experts:
            issues.append(PreflightIssue(
                "warning", "supervision_no_expert",
                f"The qualification rule is on and {', '.join(map(str, beginners))} "
                f"{'is a beginner' if len(beginners) == 1 else 'are beginners'}, but nobody is an expert — "
                f"beginners will be scheduled unsupervised.",
                {"beginners": beginners},
            ))

    return PreflightReport(
        total_target_hours=total_target,
        total_min_demand_hours=total_min_demand,
        total_gap_hours=total_min_demand - total_target,
        uncoverable_hours=uncoverable_slots * hours_per_slot,
        per_position=per_position,
        issues=issues,
    )


def _booked_day(day_shapes: pf.DayShapes, person: dict, data: dict, jobs_available: dict[str, list[dict]],
                pinned_job: str | None, day: int, shape: tuple[int, int]) -> int | None:
    """The day a shift pinned on `day` counts for, None when that depends on the
    job or on an opening or closing before it."""
    if shape[0] < pf.SLOTS_PER_DAY:
        return day
    if any(p.get("auxiliaryTaskType") for p in data.get("positions") or []):
        return None
    name = person["name"]
    min_slots = int(su.parse_hours_value(person.get("minShiftLength", 0)) * pf.SLOTS_PER_HOUR)
    max_slots = int(su.parse_hours_value(person.get("maxShiftLength", pf.DEFAULT_MAX_SHIFT_LENGTH_HOURS))
                    * pf.SLOTS_PER_HOUR)
    windows = day_shapes.availability(person, data)
    days = {
        day + 1 if day_shapes.left_to_next_day(name, job, day, windows, [shape], min_slots, max_slots) else day
        for job in jobs_available.get(name, []) if pinned_job in (None, "", job["name"])
    }
    return days.pop() if len(days) == 1 else None


def _availability_slots(person: dict, data: dict, day: int) -> tuple[int, int] | None:
    axis = su.get_day_axis(data)
    key = axis.day_to_key.get(day)
    info = (person.get("monthAvailability") or {}).get(key) if key is not None else None
    if not isinstance(info, dict) or info.get("status") in ("Frei", "Urlaub"):
        return None
    try:
        start = su.parse_time_string_to_slot(info.get("from"))
        end = su.parse_time_string_to_slot(info.get("to"))
    except (TypeError, ValueError, AttributeError):
        return None
    if start is None or end is None:
        return None
    end = su.normalize_end_slot(start, end)
    if end <= start:
        return None
    return start, end


def _available_at(person: dict, data: dict, day: int, slot: int) -> bool:
    window = _availability_slots(person, data, day)
    return window is not None and window[0] <= slot < window[1]


def _available_range(person: dict, data: dict, day: int, start: int, end: int) -> bool:
    window = _availability_slots(person, data, day)
    return window is not None and window[0] <= start and end <= window[1]
