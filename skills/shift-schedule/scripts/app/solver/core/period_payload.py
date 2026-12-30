"""Builds the solver's input from people, jobs, availability and rules."""
from __future__ import annotations

import datetime as _dt
import math
import re
from collections import defaultdict
from typing import Any, Iterable

from sqlalchemy.orm import Session

from data.account_settings_store import get_account_settings
from data.models import (
    Availability, DemandGroup, Employee, Job, PlanningPeriod, StaffingRelation,
)
from data.period_dates import period_dates as _period_dates_for
from solver.core import published_neighbours as _published_neighbours
from solver.core import staffing_relations as _staffing_relations
from solver.core.approved_changes import approved_absences, approved_openings
from solver.core.solver_utils import (
    DAY_ROW_LAYOUTS, LOGICAL_DAY_END_MINUTES, DayWindowError, cut_days, day_window, join_availability,
)
from data.preference_settings import (
    coworker_preferences_enabled,
    job_preferences_enabled,
    normalize_preference_settings,
    time_of_day_detail_enabled,
    time_preferences_enabled,
)

TIME_SLOT_INTERVAL_MINUTES = 15
CLOCK_DAY_MINUTES = 24 * 60
TIME_SLOT_COUNT = LOGICAL_DAY_END_MINUTES // TIME_SLOT_INTERVAL_MINUTES  # 144
TIME_SLOT_DAYS = 7
SUPPORTED_SOLVER_TIME_SLOT_MINUTES = {15, 30, 60}
PREFERENCE_MIN = 0  # prefer-only scale (0 = neutral .. 3 = strongly prefer)
PREFERENCE_MAX = 3
STAFFING_MIN = 0
STAFFING_MAX = 99

# For somebody without target hours: 40 h a week over four weeks. The solver never plans anybody
# beyond `hours`, so a longer window gets more (see `_window_hours`).
DEFAULT_TARGET_HOURS = 160
DEFAULT_TARGET_DAYS = 28
DEFAULT_MAX_SHIFT = 8
DEFAULT_MIN_SHIFT = 3
DEFAULT_RUHZEIT = 11
DEFAULT_MAX_CONSECUTIVE = 6


class _WindowJob:

    __slots__ = (
        "id",
        "name",
        "is_unpleasant_job",
        "auxiliary_task_type",
        "authorized_person_ids",
        "work_hours_data",
        "work_hours_mode",
        "work_hours_custom_events",
        "staffing_demand",
        "staffing_demand_scope",
        "staffing_demand_max",
        "staffing_demand_max_scope",
    )

    def __init__(self, job: Job, dates: list[_dt.date]) -> None:
        self.id = job.id
        self.name = job.name
        self.is_unpleasant_job = job.is_unpleasant_job
        self.auxiliary_task_type = job.auxiliary_task_type
        self.authorized_person_ids = job.authorized_person_ids
        self.work_hours_data = job.work_hours_data or default_work_hours()
        self.work_hours_mode = job.work_hours_mode or "basic"
        self.work_hours_custom_events = job.work_hours_custom_events or []
        weekly = job.staffing_demand
        overrides = job.staffing_demand_date_overrides or {}
        matrix, scope = resolve_windowed_matrix(weekly, overrides, dates)
        self.staffing_demand = matrix
        self.staffing_demand_scope = scope
        # The MAX timeline resolves independently of the min timeline (their
        # override dates may differ, so their scopes may differ too).
        max_matrix, max_scope = resolve_windowed_matrix(
            getattr(job, "staffing_demand_max", None),
            getattr(job, "staffing_demand_max_date_overrides", None) or {},
            dates,
        )
        self.staffing_demand_max = max_matrix
        self.staffing_demand_max_scope = max_scope


def resolve_windowed_matrix(
    weekly: list[list[int]] | None,
    overrides: dict[str, Any] | None,
    dates: list[_dt.date],
) -> tuple[list[list[int]] | None, str]:
    """Resolve a weekly matrix + ISO-date override map for a window."""
    override_rows: dict[str, list[int]] = {}
    for key, row in (overrides or {}).items():
        if isinstance(key, str) and isinstance(row, list):
            override_rows[key] = row
    in_window = {
        _iso_for_date(date): override_rows[_iso_for_date(date)]
        for date in dates
        if _iso_for_date(date) in override_rows
    }
    if not in_window:
        return weekly, "weekly"
    weekly_rows = weekly if isinstance(weekly, list) else []
    per_day: list[list[int]] = []
    for date in dates:
        row = in_window.get(_iso_for_date(date))
        if row is None:
            weekday = date.weekday()
            row = weekly_rows[weekday] if weekday < len(weekly_rows) else []
        per_day.append(row if isinstance(row, list) else [])
    return per_day, "dates"


def account_persons(db: Session, account_id: str) -> list[Employee]:
    """All non-archived employees of the account, sorted (created_at, id) for
    deterministic payload ordering."""
    employees = (
        db.query(Employee)
        .filter(Employee.account_id == account_id, Employee.archived.is_(False))
        .all()
    )
    return sorted(employees, key=lambda e: (e.created_at or 0, e.id))


def window_jobs(db: Session, account_id: str, dates: list[_dt.date]) -> list[_WindowJob]:
    """All non-archived jobs of the account, demand resolved for the window,
    sorted (created_at, id) for deterministic payload ordering."""
    jobs = (
        db.query(Job)
        .filter(Job.account_id == account_id, Job.archived.is_(False))
        .all()
    )
    jobs.sort(key=lambda j: (j.created_at or 0, j.id))
    return [_WindowJob(job, dates) for job in jobs]


def _group_requirements_from_row(
    row: list[int],
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
    max_row: list[int] | None = None,
) -> list[dict[str, Any]]:
    """RLE a group's per-slot demand row into {from, to, minPersons[, maxPersons]}
    ranges (a run breaks where either the min or the cap changes; cap 0 =
    unlimited and is omitted)."""
    slots: list[tuple[int, int, int]] = []
    for slot_index, value in enumerate(row):
        demand = value if isinstance(value, int) and value > 0 else 0
        cap_value = max_row[slot_index] if max_row and slot_index < len(max_row) else 0
        cap = cap_value if isinstance(cap_value, int) and cap_value > 0 else 0
        if 0 < cap < demand:
            cap = demand  # a stored max below min reads as "exactly min"
        if demand > 0 or cap > 0:
            slots.append((slot_index, demand, cap))
    return _demand_ranges_from_slots(slots, time_slot_minutes)


def window_demand_groups(
    db: Session,
    account_id: str,
    dates: list[_dt.date],
    jobs: list[_WindowJob],
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[dict[str, Any]]:
    """The account's demand groups as payload `demandGroups` entries, demand
    resolved for the window (weekly rows + ISO-date overrides, exactly like a
    job's demand)."""
    groups = (
        db.query(DemandGroup)
        .filter(DemandGroup.account_id == account_id, DemandGroup.archived.is_(False))
        .all()
    )
    groups.sort(key=lambda g: (g.created_at or 0, g.id))
    job_name_by_id = {job.id: job.name for job in jobs}
    num_days = len(dates)

    entries: list[dict[str, Any]] = []
    for group in groups:
        member_names = [
            job_name_by_id[jid] for jid in (group.job_ids or []) if jid in job_name_by_id
        ]
        if len(member_names) < 2:
            continue
        matrix, scope = resolve_windowed_matrix(
            group.staffing_demand,
            group.staffing_demand_date_overrides or {},
            dates,
        )
        max_matrix, max_scope = resolve_windowed_matrix(
            getattr(group, "staffing_demand_max", None),
            getattr(group, "staffing_demand_max_date_overrides", None) or {},
            dates,
        )
        has_min = isinstance(matrix, list)
        has_max = isinstance(max_matrix, list)
        if not has_min and not has_max:
            continue
        row_count = num_days if scope == "dates" else TIME_SLOT_DAYS
        normalized = _normalize_staffing_matrix(
            matrix if has_min else None, row_count, time_slot_minutes
        )
        max_row_count = num_days if max_scope == "dates" else TIME_SLOT_DAYS
        normalized_max = _normalize_staffing_max_matrix(
            max_matrix if has_max else None, max_row_count, time_slot_minutes
        )
        if not _has_positive_demand(normalized) and not _has_positive_demand(normalized_max):
            continue

        month_days: dict[str, list[dict[str, Any]]] = {}
        any_ranges = False
        for offset, date_obj in enumerate(dates):
            period_day = offset + 1
            row_index = offset if scope == "dates" else date_obj.weekday()
            row = normalized[row_index] if 0 <= row_index < len(normalized) else []
            max_row_index = offset if max_scope == "dates" else date_obj.weekday()
            max_row = (
                normalized_max[max_row_index]
                if 0 <= max_row_index < len(normalized_max)
                else []
            )
            ranges = _group_requirements_from_row(row, time_slot_minutes, max_row)
            month_days[str(period_day)] = ranges
            if ranges:
                any_ranges = True
        if not any_ranges:
            continue

        entries.append({
            "name": group.name,
            "positions": member_names,
            "monthDays": month_days,
        })
    return entries


def window_staffing_relations(
    db: Session,
    account_id: str,
    dates: list[_dt.date],
    jobs: list[_WindowJob],
    positions: list[dict[str, Any]],
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
    open_after_end: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """The account's staffing relations as payload `staffingRelations`
    entries (normalized sides, scope resolved for the window — see
    solver/core/staffing_relations.py:build_payload_entries)."""
    relations = (
        db.query(StaffingRelation)
        .filter(StaffingRelation.account_id == account_id, StaffingRelation.archived.is_(False))
        .all()
    )
    relations.sort(key=lambda r: (r.created_at or 0, r.id))
    stored = [
        {
            "name": r.name,
            "left": list(r.left_json or []),
            "op": r.op,
            "right": list(r.right_json or []),
            "offset": int(r.offset or 0),
            "scope": dict(r.scope_json or {}),
            "appliesWhen": r.applies_when,
            "strength": r.strength,
            "active": bool(r.active),
        }
        for r in relations
    ]
    return _staffing_relations.build_payload_entries(
        stored, {job.id: job.name for job in jobs}, positions, dates, time_slot_minutes,
        open_after_end,
    )


def account_availabilities(db: Session, employee_ids: list[str]) -> dict[str, Availability]:
    """employee_id -> the employee's single global Availability row."""
    if not employee_ids:
        return {}
    rows = (
        db.query(Availability)
        .filter(Availability.employee_id.in_(employee_ids))
        .all()
    )
    return {row.employee_id: row for row in rows}


def _normalize_solver_time_slot_minutes(value: Any = None) -> int:
    if value in (None, ""):
        return TIME_SLOT_INTERVAL_MINUTES
    minutes = int(value)
    if minutes not in SUPPORTED_SOLVER_TIME_SLOT_MINUTES:
        raise ValueError(
            f"Unsupported timeSlotMinutes={value!r}. "
            f"Expected one of {sorted(SUPPORTED_SOLVER_TIME_SLOT_MINUTES)}."
        )
    return minutes


def _solver_time_slot_count(time_slot_minutes: int) -> int:
    return LOGICAL_DAY_END_MINUTES // time_slot_minutes


def _ceil_to_increment(minutes: int, increment: int) -> int:
    return ((minutes + increment - 1) // increment) * increment


def _floor_to_increment(minutes: int, increment: int) -> int:
    return (minutes // increment) * increment


def _align_window_to_solver_grid(
    window: tuple[int, int] | None,
    time_slot_minutes: int,
) -> tuple[int, int] | None:
    if window is None:
        return None
    start_minutes, end_minutes = window
    end_minutes += end_minutes % 60 == 59
    aligned_start = _ceil_to_increment(start_minutes, time_slot_minutes)
    aligned_end = _floor_to_increment(end_minutes, time_slot_minutes)
    if aligned_end <= aligned_start:
        return None
    return aligned_start, aligned_end


def _coarsen_normalized_matrix(
    matrix: list[list[int]],
    time_slot_minutes: int,
    minimum: int,
    maximum: int,
    aggregate: str,
) -> list[list[int]]:
    if time_slot_minutes == TIME_SLOT_INTERVAL_MINUTES:
        return matrix

    factor = time_slot_minutes // TIME_SLOT_INTERVAL_MINUTES
    slot_count = _solver_time_slot_count(time_slot_minutes)
    result: list[list[int]] = []
    for source_row in matrix:
        row: list[int] = []
        for slot_index in range(slot_count):
            start = slot_index * factor
            values = source_row[start:start + factor]
            if not values:
                row.append(0)
                continue
            if aggregate == "max":
                value = max(values)
            elif aggregate == "min_pos":
                # MAX-matrix coarsening: the coarse slot's cap is the TIGHTEST
                # finite cap among its 15-min sub-slots; 0 means "unlimited"
                # and never tightens anything (all-0 stays 0).
                positives = [v for v in values if v > 0]
                value = min(positives) if positives else 0
            else:
                value = int(round(sum(values) / len(values)))
            row.append(max(minimum, min(maximum, int(value))))
        result.append(row)
    return result


def _iso_for_date(date: _dt.date) -> str:
    return f"{date.year:04d}-{date.month:02d}-{date.day:02d}"


def _matrix_is_per_day(matrix: Any, scope: Any) -> bool:
    """Whether a stored matrix is per-period-day (row 0 = start date) rather than
    weekly (7 rows, Mon..Sun)."""
    if scope == "dates":
        return True
    if scope == "weekly":
        return False
    return isinstance(matrix, list) and len(matrix) > TIME_SLOT_DAYS


def _to_minutes(value: str) -> int:
    try:
        h, m = value.split(":")
        return int(h) * 60 + int(m)
    except (ValueError, AttributeError):
        return 0


def _minutes_to_time(minutes: int) -> str:
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}"


def _extract_hhmm(iso: str) -> str:
    if "T" in iso:
        return iso.split("T", 1)[1][:5]
    return iso[:5]


def _date_ordinal(date_str: str) -> int | None:
    match = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", date_str or "")
    if not match:
        return None
    import datetime as _dt
    return _dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3))).toordinal()


def _logical_time_from_owner_datetime(owner_date: str, value: str) -> str:
    match = re.match(r"^(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2})", value or "")
    if not match:
        return _extract_hhmm(value)
    owner_ordinal = _date_ordinal(owner_date)
    target_ordinal = _date_ordinal(match.group(1))
    if owner_ordinal is None or target_ordinal is None:
        return _extract_hhmm(value)
    minutes = (target_ordinal - owner_ordinal) * CLOCK_DAY_MINUTES + int(match.group(2)) * 60 + int(match.group(3))
    return _minutes_to_time(minutes)


def _map_skill(level: str | None) -> str:
    if level == "beginner":
        return "Anfänger"
    if level == "expert":
        return "Experte"
    return "Neutral"


def _active_flag(value: bool | None) -> str:
    return "Aktiv" if value else "Nicht Aktiv"


def _numeric_cap(value: Any) -> int | None:
    if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    return None


def _target_hours_basis(rule: dict[str, Any]) -> str:
    """"weekly" | "window" (default) — the Rule.targetHoursBasis field."""
    return "weekly" if rule.get("targetHoursBasis") == "weekly" else "window"


def window_target_hours(stored_hours: float, basis: str, num_days: int) -> float:
    """The solver's `hours` is a HARD cap on the hours worked inside the solve
    window."""
    if basis == "weekly":
        return stored_hours * num_days / 7
    return stored_hours


def week_hours_of(
    person: Any,
    basis: str,
    dates: list[_dt.date],
    pins: Iterable[dict[str, Any]] = (),
    timetable: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    hours = person.target_hours
    if basis != "weekly" or len(dates) <= TIME_SLOT_DAYS or not isinstance(hours, (int, float)) or hours <= 0:
        return []

    def by_day(shifts: Iterable[tuple[int, str, str]]) -> dict[int, float]:
        worked: dict[int, float] = defaultdict(float)
        for day, start, end in shifts:
            if span := day_window(start, end):
                worked[day] += (span[1] - span[0]) / 60
        return worked

    fixed = by_day((pin["day"], pin["from"], pin["to"]) for pin in pins)
    standing = by_day((int(day), *piece["time"].split("-", 1))
                      for day, pieces in (timetable or {}).items() for piece in pieces or [])
    out = []
    first = 1
    while first <= len(dates):
        last = min(len(dates), first + 6 - dates[first - 1].weekday())
        there = max(sum(worked.get(day, 0.0) for day in range(first, last + 1)) for worked in (fixed, standing))
        out.append({"from": first, "to": last, "hours": max(float(hours), there)})
        first = last + 1
    return out


def _window_hours(person: Any, basis: str, num_days: int) -> float:
    """One person's `hours` for this window."""
    value = person.target_hours
    if isinstance(value, (int, float)) and value >= 0:
        return window_target_hours(float(value), basis, num_days)
    if basis == "weekly":
        return window_target_hours(float(DEFAULT_TARGET_HOURS), basis, num_days)
    return DEFAULT_TARGET_HOURS * max(num_days, DEFAULT_TARGET_DAYS) / DEFAULT_TARGET_DAYS


def window_shift_count(
    stored_min: int, stored_max: int, basis: str, num_days: int
) -> tuple[int, int]:
    """A wanted NUMBER OF SHIFTS, scaled from its basis onto the solve window."""
    if basis != "weekly":
        return int(stored_min), int(stored_max)
    return (
        int(math.floor(stored_min * num_days / 7)),
        int(math.ceil(stored_max * num_days / 7)),
    )


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _iso_date_to_date(value: str) -> _dt.date | None:
    match = _ISO_DATE_RE.match(value or "")
    if not match:
        return None
    try:
        return _dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _is_iso_date_in_range(value: str, start: _dt.date, end: _dt.date) -> bool:
    parsed = _iso_date_to_date(value)
    return parsed is not None and start <= parsed <= end


def _normalize_matrix(
    matrix: list[list[int]] | None,
    minimum: int,
    maximum: int,
    row_count: int = TIME_SLOT_DAYS,
) -> list[list[int]]:
    result: list[list[int]] = []
    for day_index in range(row_count):
        source_row = matrix[day_index] if matrix and day_index < len(matrix) else None
        row_start, cell_minutes = (
            DAY_ROW_LAYOUTS.get(len(source_row), (0, TIME_SLOT_INTERVAL_MINUTES))
            if isinstance(source_row, list)
            else (0, TIME_SLOT_INTERVAL_MINUTES)
        )
        row: list[int] = []
        for slot_index in range(TIME_SLOT_COUNT):
            if not isinstance(source_row, list):
                row.append(0)
                continue
            source_slot_index = (slot_index * TIME_SLOT_INTERVAL_MINUTES - row_start) // cell_minutes
            if source_slot_index < 0 or source_slot_index >= len(source_row):
                row.append(0)
                continue
            value = source_row[source_slot_index]
            if not isinstance(value, (int, float)):
                row.append(0)
                continue
            row.append(max(minimum, min(maximum, int(round(value)))))
        result.append(row)
    return result


def _normalize_preference_matrix(
    matrix: list[list[int]] | None,
    row_count: int = TIME_SLOT_DAYS,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[list[int]]:
    normalized = _normalize_matrix(matrix, PREFERENCE_MIN, PREFERENCE_MAX, row_count)
    return _coarsen_normalized_matrix(
        normalized,
        time_slot_minutes,
        PREFERENCE_MIN,
        PREFERENCE_MAX,
        "avg",
    )


def _resolve_day_preference(
    day_preferences: Any,
    date: _dt.date,
    weekday: int,
) -> int:
    """Return the day-level preference scalar for a given date."""
    if day_preferences is None:
        return 0
    if isinstance(day_preferences, list) and len(day_preferences) == 7:
        v = day_preferences[weekday]
    elif isinstance(day_preferences, dict):
        v = day_preferences.get(_iso_for_date(date), 0)
    else:
        return 0
    if not isinstance(v, (int, float)):
        return 0
    return max(PREFERENCE_MIN, min(PREFERENCE_MAX, int(round(v))))


def _merge_day_preferences_into_matrix(
    time_matrix: list[list[int]],
    day_preferences: Any,
    dates: list[_dt.date],
    date_specific: bool,
) -> list[list[int]]:
    """Apply day-level preference scalars additively onto the time-slot matrix."""
    row_count = len(time_matrix)
    result = [row[:] for row in time_matrix]

    for row_index in range(row_count):
        if date_specific:
            if row_index >= len(dates):
                continue
            date_obj = dates[row_index]
            weekday = date_obj.weekday()
        else:
            weekday = row_index
            date_obj = next((d for d in dates if d.weekday() == weekday), None)
            if date_obj is None:
                continue

        day_pref = _resolve_day_preference(day_preferences, date_obj, weekday)
        if day_pref == 0:
            continue

        for slot_index in range(len(result[row_index])):
            merged = result[row_index][slot_index] + day_pref
            result[row_index][slot_index] = max(PREFERENCE_MIN, min(PREFERENCE_MAX, merged))

    return result


def _normalize_staffing_matrix(
    matrix: list[list[int]] | None,
    row_count: int = TIME_SLOT_DAYS,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[list[int]]:
    normalized = _normalize_matrix(matrix, STAFFING_MIN, STAFFING_MAX, row_count)
    return _coarsen_normalized_matrix(
        normalized,
        time_slot_minutes,
        STAFFING_MIN,
        STAFFING_MAX,
        "max",
    )


def _normalize_staffing_max_matrix(
    matrix: list[list[int]] | None,
    row_count: int = TIME_SLOT_DAYS,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[list[int]]:
    """Like _normalize_staffing_matrix, but coarsening keeps the TIGHTEST finite
    cap (0 = unlimited, so mins coarsen as max-of while caps coarsen as
    min-of-positives — the conservative dual)."""
    normalized = _normalize_matrix(matrix, STAFFING_MIN, STAFFING_MAX, row_count)
    return _coarsen_normalized_matrix(
        normalized,
        time_slot_minutes,
        STAFFING_MIN,
        STAFFING_MAX,
        "min_pos",
    )


def _basic_slot_for_weekday(
    availability: list[dict[str, Any]], python_weekday: int
) -> dict[str, Any] | None:
    if python_weekday < 0 or python_weekday >= len(availability):
        return None
    return availability[python_weekday]


def _custom_event_for_date(events: Iterable[dict[str, Any]], date_str: str) -> dict[str, Any] | None:
    for event in events:
        start = event.get("start", "")
        if isinstance(start, str) and start.startswith(date_str):
            return event
    return None


def _normalize_time_range_for_payload(
    start: str,
    end: str,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> tuple[str, str] | None:
    window = _align_window_to_solver_grid(day_window(start, end), time_slot_minutes)
    if window is None:
        return None
    start_minutes, end_minutes = window
    return _minutes_to_time(start_minutes), _minutes_to_time(end_minutes)


def _build_pre_assigned_shifts(
    pre_assignments: Any,
    employee_id: str,
    start_date: _dt.date,
    end_date: _dt.date,
    time_slot_minutes: int,
    job_by_id: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build one person's preAssignedShifts."""
    if not isinstance(pre_assignments, list):
        return []
    shifts: list[dict[str, Any]] = []
    for item in pre_assignments:
        if not isinstance(item, dict):
            continue
        pid = item.get("employeeId") or item.get("personId")
        date = item.get("date")
        start = item.get("start")
        end = item.get("end")
        if pid != employee_id:
            continue
        if not isinstance(date, str) or not isinstance(start, str) or not isinstance(end, str):
            continue
        parsed = _iso_date_to_date(date)
        if parsed is None or parsed < start_date or parsed > end_date:
            continue
        times = _normalize_time_range_for_payload(start, end, time_slot_minutes)
        if times is None:
            continue
        shift: dict[str, Any] = {
            "day": (parsed - start_date).days + 1,
            "from": times[0],
            "to": times[1],
        }
        job_id = item.get("jobId")
        if isinstance(job_id, str) and job_id:
            job = job_by_id.get(job_id)
            if job is None:
                continue
            shift["job"] = job.name
        shifts.append(shift)
    return shifts


def _slot_start_minutes(
    slot_index: int,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> int:
    return slot_index * time_slot_minutes


def _has_positive_demand(matrix: list[list[int]]) -> bool:
    return any(any(value > 0 for value in row) for row in matrix)


def _staffing_is_per_day(job: Any) -> bool:
    return _matrix_is_per_day(job.staffing_demand, getattr(job, "staffing_demand_scope", None))


def _staffing_row_count(job: Any, num_days: int | None = None) -> int:
    if _staffing_is_per_day(job) and num_days:
        return num_days
    return TIME_SLOT_DAYS


def _staffing_row_index(job: Any, day: int | None, weekday: int) -> int:
    """Demand-matrix row for a day: per-day matrices use the 1-based period-day
    index (row 0 = the period's start date), weekly matrices the weekday."""
    if _staffing_is_per_day(job) and day is not None:
        return day - 1
    return weekday


def _staffing_max_is_per_day(job: Any) -> bool:
    return _matrix_is_per_day(
        getattr(job, "staffing_demand_max", None),
        getattr(job, "staffing_demand_max_scope", None),
    )


def _staffing_max_row_count(job: Any, num_days: int | None = None) -> int:
    if _staffing_max_is_per_day(job) and num_days:
        return num_days
    return TIME_SLOT_DAYS


def _staffing_max_row_index(job: Any, day: int | None, weekday: int) -> int:
    """The MAX matrix resolves its scope independently of the min matrix (their
    override dates may differ), so it gets its own row addressing."""
    if _staffing_max_is_per_day(job) and day is not None:
        return day - 1
    return weekday


def _resolved_max_row(
    job: Any,
    day: int | None,
    weekday: int,
    num_days: int | None,
    time_slot_minutes: int,
) -> list[int]:
    """The normalized per-slot cap row for one period day (all zeros when the
    job has no max configured — 0 = unlimited)."""
    max_row_count = _staffing_max_row_count(job, num_days)
    max_row_index = _staffing_max_row_index(job, day, weekday)
    max_matrix = _normalize_staffing_max_matrix(
        getattr(job, "staffing_demand_max", None), max_row_count, time_slot_minutes
    )
    if 0 <= max_row_index < len(max_matrix):
        return max_matrix[max_row_index]
    return [0] * _solver_time_slot_count(time_slot_minutes)


def _demand_ranges_from_slots(
    slots: list[tuple[int, int, int]],
    time_slot_minutes: int,
) -> list[dict[str, Any]]:
    """RLE contiguous (slot_index, minPersons, cap) runs into requirement dicts."""
    ranges: list[dict[str, Any]] = []
    if not slots:
        return ranges
    range_start_slot, current_min, current_cap = slots[0]
    previous_slot = slots[0][0]

    def close_range() -> None:
        entry: dict[str, Any] = {
            "from": _minutes_to_time(_slot_start_minutes(range_start_slot, time_slot_minutes)),
            "to": _minutes_to_time(_slot_start_minutes(previous_slot, time_slot_minutes) + time_slot_minutes),
            "minPersons": current_min,
        }
        if current_cap > 0:
            entry["maxPersons"] = current_cap
        ranges.append(entry)

    for slot_index, demand, cap in slots[1:]:
        if slot_index != previous_slot + 1 or demand != current_min or cap != current_cap:
            close_range()
            range_start_slot = slot_index
            current_min = demand
            current_cap = cap
        previous_slot = slot_index
    close_range()
    return ranges


def _build_demand_requirements_for_day(
    job: Any,
    python_weekday: int,
    day: int | None = None,
    num_days: int | None = None,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[dict[str, Any]]:
    work_hours = job.work_hours_data or []
    if python_weekday < 0 or python_weekday >= len(work_hours):
        return []
    day_avail = work_hours[python_weekday]
    if not day_avail.get("enabled"):
        return []
    window = _align_window_to_solver_grid(
        day_window(day_avail.get("start", ""), day_avail.get("end", "")),
        time_slot_minutes,
    )
    if window is None:
        return []
    window_start, window_end = window

    row_count = _staffing_row_count(job, num_days)
    row_index = _staffing_row_index(job, day, python_weekday)
    if row_index < 0 or row_index >= row_count:
        return []

    matrix = _normalize_staffing_matrix(job.staffing_demand, row_count, time_slot_minutes)
    explicit_demand = _has_positive_demand(matrix)
    max_row = _resolved_max_row(job, day, python_weekday, num_days, time_slot_minutes)

    slots: list[tuple[int, int, int]] = []
    for slot_index in range(_solver_time_slot_count(time_slot_minutes)):
        slot_start = _slot_start_minutes(slot_index, time_slot_minutes)
        slot_end = slot_start + time_slot_minutes
        if slot_start < window_start or slot_start >= window_end:
            continue
        if slot_end > window_end:
            continue
        demand = matrix[row_index][slot_index] if explicit_demand else 1
        cap = max_row[slot_index] if slot_index < len(max_row) else 0
        if 0 < cap < demand:
            cap = demand  # a stored max below min reads as "exactly min"
        if demand > 0 or cap > 0:
            slots.append((slot_index, demand, cap))

    return _demand_ranges_from_slots(slots, time_slot_minutes)


def _custom_event_workhours_for_date(
    custom_events: list[dict[str, Any]], date_str: str
) -> tuple[int, int] | None:
    event = _custom_event_for_date(custom_events, date_str)
    if event is None:
        return None
    return day_window(
        _logical_time_from_owner_datetime(date_str, event.get("start", "")),
        _logical_time_from_owner_datetime(date_str, event.get("end", "")),
    )


def _build_job_month_days(
    job: Any,
    dates: list[_dt.date],
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> dict[str, list[dict[str, Any]]]:
    """One entry per period day, keyed by the stringified 1-based period-day
    index (dates[0] = day 1). Per-day demand matrices are read by the same
    index."""
    num_days = len(dates)
    month_days: dict[str, list[dict[str, Any]]] = {}
    for offset, date_obj in enumerate(dates):
        period_day = offset + 1
        weekday = date_obj.weekday()  # 0=Mon..6=Sun
        key = str(period_day)
        if job.work_hours_mode == "custom":
            date_str = _iso_for_date(date_obj)
            window = _custom_event_workhours_for_date(job.work_hours_custom_events or [], date_str)
            if window is None:
                month_days[key] = []
                continue
            month_days[key] = _requirements_from_window(
                window, job, weekday, period_day, num_days, time_slot_minutes
            )
        else:
            month_days[key] = _build_demand_requirements_for_day(
                job,
                weekday,
                period_day,
                num_days,
                time_slot_minutes,
            )
    return month_days


def _requirements_from_window(
    window: tuple[int, int],
    job: Any,
    python_weekday: int,
    day: int | None = None,
    num_days: int | None = None,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> list[dict[str, Any]]:
    """Build demand requirements when the work-hours window comes from a custom
    event instead of the basic-mode weekly row. ``day`` is the 1-based period-day
    index used for per-day demand matrices."""
    aligned_window = _align_window_to_solver_grid(window, time_slot_minutes)
    if aligned_window is None:
        return []
    window_start, window_end = aligned_window
    row_count = _staffing_row_count(job, num_days)
    row_index = _staffing_row_index(job, day, python_weekday)
    if row_index < 0 or row_index >= row_count:
        return []

    matrix = _normalize_staffing_matrix(job.staffing_demand, row_count, time_slot_minutes)
    explicit_demand = _has_positive_demand(matrix)
    max_row = _resolved_max_row(job, day, python_weekday, num_days, time_slot_minutes)
    slots: list[tuple[int, int, int]] = []
    for slot_index in range(_solver_time_slot_count(time_slot_minutes)):
        slot_start = _slot_start_minutes(slot_index, time_slot_minutes)
        slot_end = slot_start + time_slot_minutes
        if slot_start < window_start or slot_start >= window_end:
            continue
        if slot_end > window_end:
            continue
        demand = matrix[row_index][slot_index] if explicit_demand else 1
        cap = max_row[slot_index] if slot_index < len(max_row) else 0
        if 0 < cap < demand:
            cap = demand  # a stored max below min reads as "exactly min"
        if demand > 0 or cap > 0:
            slots.append((slot_index, demand, cap))
    return _demand_ranges_from_slots(slots, time_slot_minutes)


def _build_person_month_availability(
    submission: Any | None,
    dates: list[_dt.date],
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
) -> dict[str, dict[str, Any]]:
    """One entry per period day, keyed by the stringified 1-based period-day
    index (dates[0] = day 1)."""
    month_avail: dict[str, dict[str, Any]] = {}
    availability_mode = submission.availability_mode if submission else "basic"
    availability_rows = submission.availability if submission else []
    custom_events = submission.custom_events if submission else []

    for offset, date_obj in enumerate(dates):
        weekday = date_obj.weekday()
        date_str = _iso_for_date(date_obj)
        key = str(offset + 1)
        entry: dict[str, Any] = {
            "status": "Frei",
            "from": "frei",
            "to": "frei",
            "vacationHours (day)": 0,
        }
        if availability_mode == "basic":
            slot = _basic_slot_for_weekday(availability_rows, weekday)
            if slot and slot.get("enabled"):
                times = _normalize_time_range_for_payload(
                    slot.get("start", ""),
                    slot.get("end", ""),
                    time_slot_minutes,
                )
                if times is not None:
                    start, end = times
                    entry = {
                        "status": "Arbeiten",
                        "from": start,
                        "to": end,
                        "vacationHours (day)": 0,
                    }
        else:
            event = _custom_event_for_date(custom_events, date_str)
            if event is not None:
                times = _normalize_time_range_for_payload(
                    _logical_time_from_owner_datetime(date_str, event.get("start", "")),
                    _logical_time_from_owner_datetime(date_str, event.get("end", "")),
                    time_slot_minutes,
                )
                if times is not None:
                    start, end = times
                    entry = {
                        "status": "Arbeiten",
                        "from": start,
                        "to": end,
                        "vacationHours (day)": 0,
                    }
        month_avail[key] = entry
    return month_avail


def _join_open_hours(
    month_days: dict[str, list[dict[str, Any]]],
    day_after: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    out = dict(month_days)
    last_key = str(len(month_days))
    for key, requirements in month_days.items():
        if not requirements or max(_to_minutes(r["to"]) for r in requirements) != CLOCK_DAY_MINUTES:
            continue
        reached = 0
        morning: list[dict[str, Any]] = []
        for requirement in day_after if key == last_key else month_days[str(int(key) + 1)]:
            if _to_minutes(requirement["from"]) != reached or CLOCK_DAY_MINUTES + reached >= LOGICAL_DAY_END_MINUTES:
                break
            reached = _to_minutes(requirement["to"])
            morning.append(requirement)
        if not morning:
            continue
        if key != last_key:
            morning = [{"from": "00:00", "to": morning[-1]["to"], "minPersons": 0}]
        out[key] = requirements + [
            {
                **{field: value for field, value in requirement.items() if field == "maxPersons"},
                "from": _minutes_to_time(CLOCK_DAY_MINUTES + _to_minutes(requirement["from"])),
                "to": _minutes_to_time(
                    min(CLOCK_DAY_MINUTES + _to_minutes(requirement["to"]), LOGICAL_DAY_END_MINUTES)),
                "minPersons": requirement["minPersons"],
            }
            for requirement in morning
        ]
    return out


def _hand_over_groups(
    groups: list[dict[str, Any]],
    after: list[dict[str, Any]],
    handed_over: _published_neighbours.HandedOver,
    num_days: int,
) -> list[dict[str, Any]]:
    """Demand groups with the hours after the last midnight that are this window's to
    staff. `after` = the groups on the day after, people published there taken off."""
    out = {group["name"]: group for group in groups}
    for group in after:
        tail = [
            {
                "from": _minutes_to_time(CLOCK_DAY_MINUTES + _to_minutes(need["from"])),
                "to": _minutes_to_time(CLOCK_DAY_MINUTES + _to_minutes(need["to"])),
                "minPersons": need["minPersons"],
            }
            for need in handed_over.need(group["positions"], group["monthDays"]["1"])
            if need["minPersons"] > 0
        ]
        if tail:
            entry = out.get(group["name"]) or {
                **group, "monthDays": {str(day): [] for day in range(1, num_days + 1)}}
            days = entry["monthDays"]
            out[group["name"]] = {**entry, "monthDays": {**days, str(num_days): days[str(num_days)] + tail}}
    return list(out.values())


def _apply_openings(
    month_availability: dict[str, dict[str, Any]],
    openings: Iterable[dict[str, Any]],
    dates: list[_dt.date],
) -> dict[str, dict[str, Any]]:
    """Open one person's confirmed hours: a blocked day gets them as its window,
    an available day's window grows to include them. A vacation day stays."""
    openings = list(openings)
    if not openings:
        return month_availability
    key_for_iso = {_iso_for_date(day): str(offset + 1) for offset, day in enumerate(dates)}
    out = dict(month_availability)
    for opening in openings:
        key = key_for_iso.get(opening.get("date"))
        info = out.get(key) if key else None
        if not isinstance(info, dict) or info.get("status") == "Urlaub":
            continue
        if info.get("status") == "Arbeiten":
            start = min(_to_minutes(info["from"]), _to_minutes(opening["from"]))
            end = max(_to_minutes(info["to"]), _to_minutes(opening["to"]))
            out[key] = {**info, "from": _minutes_to_time(start), "to": _minutes_to_time(end)}
        else:
            out[key] = {"status": "Arbeiten", "from": opening["from"], "to": opening["to"],
                        "vacationHours (day)": 0}
    return out


def _apply_absences(
    month_availability: dict[str, dict[str, Any]],
    absences: Iterable[Any],
    dates: list[_dt.date],
) -> dict[str, dict[str, Any]]:
    """Take approved absences out of one person's per-day availability. One on the
    day before the first is day 0: only its hours after midnight count."""
    absences = list(absences)
    if not absences:
        return month_availability
    key_for_iso = {
        _iso_for_date(day): str(key) for key, day in enumerate([dates[0] - _dt.timedelta(days=1), *dates])}
    out = month_availability
    for absence in absences:
        key = key_for_iso.get(absence.date)
        if key is not None:
            out = cut_days(out, int(key), absence.from_time, absence.to_time)
    return out


def _rule_flag(rule: dict[str, Any], flag: str, inferred: bool = False) -> bool:
    if flag in rule and rule.get(flag) is not None:
        return bool(rule.get(flag))
    return inferred


def _matrix_has_nonzero(matrix: Any) -> bool:
    return isinstance(matrix, list) and any(
        isinstance(row, list) and any(isinstance(value, (int, float)) and value != 0 for value in row)
        for row in matrix
    )


def _custom_answer_preferred_job_ids(
    questions: list[dict[str, Any]] | None,
    answers: dict[str, Any] | None,
) -> list[str]:
    if not isinstance(answers, dict):
        return []
    preferred_job_ids: list[str] = []
    for question in questions or []:
        if not isinstance(question, dict):
            continue
        question_id = question.get("id")
        raw_answer = answers.get(question_id)
        if isinstance(raw_answer, str):
            selected_option_ids = {raw_answer}
        elif isinstance(raw_answer, list):
            selected_option_ids = {
                option_id for option_id in raw_answer if isinstance(option_id, str)
            }
        else:
            continue
        for option in question.get("options") or []:
            if not isinstance(option, dict) or option.get("id") not in selected_option_ids:
                continue
            preferred_job_ids.extend(
                job_id
                for job_id in option.get("preferredJobIds") or []
                if isinstance(job_id, str)
            )
    return list(dict.fromkeys(preferred_job_ids))


def build_backend_payload_for_period(
    db: Session,
    period: PlanningPeriod,
    time_slot_minutes: int = TIME_SLOT_INTERVAL_MINUTES,
    demand_driven_blocks: bool = False,
    solve_mode: str | None = None,
    participant_ids: set[str] | None = None,
    own_schedule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the BackendPayload dict for the solver by slicing the account's
    GLOBAL timeline (standing availabilities, global job demand, account-level
    rules/pre-assignments) with the solve window's date range."""
    time_slot_minutes = _normalize_solver_time_slot_minutes(time_slot_minutes)
    dates = _period_dates_for(period)
    start_date = dates[0]
    end_date = dates[-1]
    num_days = len(dates)
    settings = get_account_settings(db, period.account_id)
    rule = (settings.rule_data if settings else None) or {}
    target_hours_basis = _target_hours_basis(rule)
    preference_settings = normalize_preference_settings(
        settings.preference_settings if settings else None
    )
    pre_assignments = (settings.pre_assignments if settings else None) or []
    fairness_dates_source = (settings.special_fairness_dates if settings else None) or []
    collect_time_preferences = time_preferences_enabled(preference_settings)
    collect_time_detail = time_of_day_detail_enabled(preference_settings)
    collect_job_preferences = job_preferences_enabled(preference_settings)
    collect_coworker_preferences = coworker_preferences_enabled(
        preference_settings,
        bool(period.show_coworker_names),
    )
    candidate_persons = account_persons(db, period.account_id)
    jobs_list = window_jobs(db, period.account_id, dates)
    custom_preference_questions = (
        settings.custom_preference_questions if settings else None
    ) or []
    direct_job_preferences_enabled = not custom_preference_questions

    job_by_id = {j.id: j for j in jobs_list}

    min_shift = rule.get("minShift") if rule else None
    if not isinstance(min_shift, (int, float)) or min_shift < 0:
        min_shift = DEFAULT_MIN_SHIFT
    ruhzeit = rule.get("restTime") if rule else None
    if not isinstance(ruhzeit, (int, float)) or ruhzeit < 0:
        ruhzeit = DEFAULT_RUHZEIT
    demand_blocks_active = demand_driven_blocks or bool(rule.get("demandBlocksActive") if rule else False)

    consecutive_value = rule.get("consecutiveValue") if rule else None
    if not isinstance(consecutive_value, (int, float)):
        consecutive_value = DEFAULT_MAX_CONSECUTIVE
    consecutive_active = bool(rule.get("consecutiveActive")) if rule else False
    # The solver reads a limit below 1 as its default.
    days_in_row = (int(consecutive_value) if consecutive_value >= 1 else DEFAULT_MAX_CONSECUTIVE
                   ) if consecutive_active else 0

    rest_minutes = math.ceil(ruhzeit * 60)
    given_shifts = _published_neighbours.load(db, period, rest_minutes, days_in_row)
    neighbours = _published_neighbours.Neighbours(
        given_shifts, {job.name: job.id for job in jobs_list}, rest_minutes, time_slot_minutes,
        # Blocks follow the demand, whatever the shortest shift is.
        0 if demand_blocks_active else round(min_shift * 60), own_schedule, days_in_row,
    ) if given_shifts else None
    handed_over = _published_neighbours.load_handed_over(
        db, period, {job.name: job.id for job in jobs_list}, time_slot_minutes)

    submissions_by_person_id: dict[str, Availability] = account_availabilities(
        db, [p.id for p in candidate_persons]
    )

    # Window membership: keep a person iff their standing availability yields at
    # least one "Arbeiten" day inside the window, or a pre-assignment lands in it.
    persons_list: list[Employee] = []
    availability_by_person_id: dict[str, dict[str, dict[str, Any]]] = {}
    preassigned_by_person_id: dict[str, list[dict[str, Any]]] = {}
    candidate_ids = [p.id for p in candidate_persons]
    # With the day after the window: a night on the last day runs into it.
    dates_and_after = [*dates, end_date + _dt.timedelta(days=1)]
    # And the day before: a night off on it reaches the first morning.
    absences_by_person_id = approved_absences(
        db, candidate_ids, [start_date - _dt.timedelta(days=1), *dates_and_after])
    openings_by_person_id = approved_openings(db, candidate_ids, dates_and_after)
    for person in candidate_persons:
        submission = submissions_by_person_id.get(person.id)
        try:
            # Openings first: a later absence on the same day wins.
            own_days = _apply_absences(
                _apply_openings(
                    _build_person_month_availability(submission, dates_and_after, time_slot_minutes),
                    openings_by_person_id.get(person.id, ()),
                    dates_and_after,
                ),
                absences_by_person_id.get(person.id, ()),
                dates_and_after,
            )
            uncut_days = own_days
            if neighbours:
                own_days = neighbours.cut_days(person.id, own_days)
            month_availability = {
                key: join_availability(own_days[key], own_days[str(int(key) + 1)])
                for key in map(str, range(1, len(dates) + 1))
            }
            pre_assigned = _build_pre_assigned_shifts(
                pre_assignments,
                person.id,
                start_date,
                end_date,
                time_slot_minutes,
                job_by_id,
            )
            if neighbours:
                pre_assigned = [pin for pin in pre_assigned if not neighbours.has_worked(person.id, pin)]
                month_availability = neighbours.drop_slivers(uncut_days, own_days, month_availability, pre_assigned)
                month_availability = neighbours.end_runs(person.id, month_availability, pre_assigned)
        except DayWindowError as error:
            raise DayWindowError(f"{person.name}: {error}") from None
        has_available_day = any(
            entry.get("status") == "Arbeiten" for entry in month_availability.values()
        )
        if not has_available_day and not pre_assigned:
            continue
        persons_list.append(person)
        availability_by_person_id[person.id] = month_availability
        preassigned_by_person_id[person.id] = pre_assigned

    person_by_id = {p.id: p for p in persons_list}
    if participant_ids is not None:
        participant_ids.update(person_by_id)

    eligibility_active = _rule_flag(
        rule,
        "eligibilityActive",
        any(job.authorized_person_ids for job in jobs_list),
    )
    job_preferences_active = collect_job_preferences and _rule_flag(
        rule,
        "jobPreferencesActive",
        any(
            (
                direct_job_preferences_enabled
                and (submission.preferred_job_ids or [])
            )
            or _custom_answer_preferred_job_ids(
                custom_preference_questions,
                submission.custom_preference_answers,
            )
            for submission in submissions_by_person_id.values()
        ),
    )
    coworker_preferences_active = collect_coworker_preferences and _rule_flag(
        rule,
        "coworkerPreferencesActive",
        any(
            (submission.preferred_coworker_ids or [])
            for submission in submissions_by_person_id.values()
        ),
    )
    time_preferences_active = collect_time_preferences and _rule_flag(
        rule,
        "timePreferencesActive",
        any(
            (
                collect_time_detail
                and (
                    submission.use_default_preference_curve
                    or _matrix_has_nonzero(submission.time_preferences)
                )
            )
            or submission.day_preferences is not None
            for submission in submissions_by_person_id.values()
        ),
    )
    pre_assignments_active = _rule_flag(rule, "preAssignmentsActive", False)
    unpleasant_jobs_active = _rule_flag(
        rule,
        "unpleasantJobsActive",
        any(job.is_unpleasant_job for job in jobs_list),
    )

    max_shift = rule.get("maxShift") if rule else None
    if not isinstance(max_shift, (int, float)) or max_shift <= 0:
        max_shift = DEFAULT_MAX_SHIFT
    weekend_active = bool(rule.get("weekendActive")) if rule else False
    max_weekend_cap = _numeric_cap(rule.get("maxWeekendDays")) if weekend_active else None
    max_special_cap = _numeric_cap(rule.get("maxSpecialFairnessDays")) if weekend_active else None
    free_days_active = bool(rule.get("freeDaysActive")) if rule else False
    free_days_value = rule.get("freeDaysValue") if rule else None

    backend_persons: list[dict[str, Any]] = []
    for person in persons_list:
        submission = submissions_by_person_id.get(person.id)
        month_availability = availability_by_person_id[person.id]
        time_prefs: list[list[int]] | None = None
        time_prefs_per_day = False
        if submission and time_preferences_active and collect_time_detail:
            # Weekly matrix + ISO-date overrides, resolved for this window the
            # same way as staffing demand (weekly passthrough when no override
            # falls inside the window).
            time_prefs, prefs_scope = resolve_windowed_matrix(
                submission.time_preferences,
                submission.time_preferences_date_overrides,
                dates,
            )
            time_prefs_per_day = prefs_scope == "dates"
        preference_row_count = num_days if time_prefs_per_day else TIME_SLOT_DAYS
        time_preferences = _normalize_preference_matrix(
            time_prefs,
            preference_row_count,
            time_slot_minutes,
        )

        if time_preferences_active:
            day_prefs_raw = submission.day_preferences if submission else None
            if day_prefs_raw is not None:
                time_preferences = _merge_day_preferences_into_matrix(
                    time_preferences, day_prefs_raw, dates, time_prefs_per_day
                )

        workable_job_ids = {
            job.id
            for job in jobs_list
            if not eligibility_active or person.id in (job.authorized_person_ids or [])
        }

        custom_preferred_job_ids = _custom_answer_preferred_job_ids(
            custom_preference_questions,
            submission.custom_preference_answers if submission else None,
        )
        manual_preferred_job_ids = (
            (submission.preferred_job_ids if submission else [])
            if direct_job_preferences_enabled
            else []
        )
        preferred_job_ids = [
            jid for jid in [
                *manual_preferred_job_ids,
                *custom_preferred_job_ids,
            ]
            if jid in workable_job_ids
        ]
        preferred_job_ids = list(dict.fromkeys(preferred_job_ids))
        preferred_jobs = [
            job_by_id[jid].name for jid in preferred_job_ids if jid in job_by_id
        ]

        preferred_coworkers = [
            person_by_id[pid].name
            for pid in (submission.preferred_coworker_ids if submission else [])
            if pid != person.id and pid in person_by_id
        ]

        backend_person: dict[str, Any] = {
            "name": person.name,
            "hours": _window_hours(person, target_hours_basis, num_days),
            "maxShiftLength": float(max_shift),
            "minShiftLength": float(min_shift),
            "ruhzeit": float(ruhzeit),
            "skillLevel": _map_skill(person.qualification_level),
            "Freie Tage pro Woche": free_days_value if (free_days_active and isinstance(free_days_value, (int, float))) else "Egal",
            "Aufeinanderfolgend": "Egal",
            "Max. Wochenend-Arbeitstage": max_weekend_cap if max_weekend_cap is not None else "-",
            "Max. Sondertags-Arbeitstage": max_special_cap if max_special_cap is not None else "-",
            "max arbeitstage in folge": int(consecutive_value),
            "Wochenend präferenz": "Neutral",
            "timePreferences": time_preferences,
            "monthAvailability": month_availability,
            "preAssignedShifts": preassigned_by_person_id[person.id],
        }
        if weeks := week_hours_of(person, target_hours_basis, dates, preassigned_by_person_id[person.id],
                                  (own_schedule or {}).get(person.name)):
            backend_person["weekHours"] = weeks
        if job_preferences_active and preferred_jobs:
            backend_person["preferredJobs"] = preferred_jobs
        if coworker_preferences_active and preferred_coworkers:
            backend_person["preferredCoworkers"] = preferred_coworkers
        # A wanted NUMBER OF SHIFTS. Data-presence-switched like preAssignedShifts
        # (no RulesOverview key): emitted only for a person who stated one, scaled
        # onto the window from the same basis target hours use.
        shifts_min = getattr(person, "desired_shifts_min", None)
        shifts_max = getattr(person, "desired_shifts_max", None)
        if isinstance(shifts_min, int) and isinstance(shifts_max, int):
            low, high = window_shift_count(
                shifts_min, shifts_max, target_hours_basis, num_days
            )
            backend_person["shiftCount"] = {"min": low, "max": high}
        # Stated wishes.
        extra_hours = submission.extra_hours_wanted if submission else None
        if isinstance(extra_hours, int) and extra_hours > 0:
            backend_person["extraHoursWanted"] = window_target_hours(
                float(extra_hours), target_hours_basis, num_days
            )
        if submission and submission.shift_length_preference in ("shorter", "longer"):
            backend_person["shiftLengthPreference"] = submission.shift_length_preference
        backend_persons.append(backend_person)

    backend_positions: list[dict[str, Any]] = []
    # The jobs on the day after, with that day's own demand override.
    day_after = dates_and_after[-1:]
    jobs_after = {job.id: job for job in window_jobs(db, period.account_id, day_after)}
    # Job name -> its days joined over midnight; put in place once the staffing
    # relations have read the jobs' own open hours.
    joined_days: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for job in jobs_list:
        try:
            month_days = _build_job_month_days(job, dates, time_slot_minutes)
            following = _build_job_month_days(jobs_after[job.id], day_after, time_slot_minutes)["1"]
        except DayWindowError as error:
            raise DayWindowError(f"{job.name}: {error}") from None
        if neighbours:
            month_days = neighbours.lower([job.name], month_days)
            following = neighbours.lower([job.name], {"1": following}, first_day=num_days + 1)["1"]
        following = handed_over.need([job.name], following) if handed_over else [
            {**requirement, "minPersons": 0} for requirement in following]
        # An opening or closing piece is one fixed block, never a night to run on.
        if not job.auxiliary_task_type:
            joined_days[job.name] = _join_open_hours(month_days, following)
        allowed_ids = job.authorized_person_ids or []
        if not eligibility_active:
            allowed_ids = [person.id for person in persons_list]
        allowed_persons = [person_by_id[pid].name for pid in allowed_ids if pid in person_by_id]
        backend_positions.append({
            "name": job.name,
            "isUnpleasantJob": unpleasant_jobs_active and bool(job.is_unpleasant_job),
            "auxiliaryTaskType": job.auxiliary_task_type or None,
            # Unpleasant-job fairness balances HOURS on the job (exposure =
            # unpleasant hours / target hours), not the number of shifts.
            "durationMatters": True,
            "allowedPersons": allowed_persons,
            "monthDays": month_days,
        })

    rules_overview: dict[str, str] = {
        "Job-Berechtigungen": _active_flag(eligibility_active),
        "Job-Präferenzen": _active_flag(job_preferences_active),
        "Kollegen-Präferenzen": _active_flag(coworker_preferences_active),
        "Zeit-Präferenzen": _active_flag(time_preferences_active),
        "Vorab-Zuweisungen": _active_flag(pre_assignments_active),
        "Unangenehme Jobs": _active_flag(unpleasant_jobs_active),
        "Freie Tage pro Woche": _active_flag(free_days_active),
        "Qualifikationslevel": _active_flag(bool(rule.get("qualificationsActive")) if rule else False),
        "Wochenendarbeit": _active_flag(weekend_active),
        "Wochenend-Strategie & Fairness": _active_flag(weekend_active),
        "Maximale Arbeitstage in Folge": _active_flag(consecutive_active),
        "Bedarfsorientierte Schichtblöcke": _active_flag(demand_blocks_active),
    }
    if weekend_active and len(backend_persons) > 1:
        rules_overview["-> Fairness Gruppe 1"] = "Aktiv: " + ", ".join(p["name"] for p in backend_persons)

    special_fairness_dates = sorted({
        date for date in fairness_dates_source
        if isinstance(date, str) and _is_iso_date_in_range(date, start_date, end_date)
    })

    payload: dict[str, Any] = {
        "month": start_date.month,
        "year": start_date.year,
        "startDate": _iso_for_date(start_date),
        "numDays": num_days,
        "timeSlotMinutes": time_slot_minutes,
        "persons": backend_persons,
        "positions": backend_positions,
        "specialFairnessDates": special_fairness_dates,
        "RulesOverview": rules_overview,
    }
    demand_group_entries = window_demand_groups(
        db, period.account_id, dates, jobs_list, time_slot_minutes
    )
    if neighbours:
        demand_group_entries = neighbours.lower_groups(demand_group_entries)
    if handed_over:
        groups_after = window_demand_groups(db, period.account_id, day_after, jobs_list, time_slot_minutes)
        if neighbours:
            groups_after = neighbours.lower_groups(groups_after, first_day=num_days + 1)
        demand_group_entries = _hand_over_groups(demand_group_entries, groups_after, handed_over, num_days)
    if demand_group_entries:
        payload["demandGroups"] = demand_group_entries
    # Staffing relations ("at least as many Waiter as Barkeeper"): same
    # data-presence switch.
    relation_entries = window_staffing_relations(
        db, period.account_id, dates, jobs_list, backend_positions, time_slot_minutes,
        # Only the hours the join added; hours a job states itself are in its monthDays.
        {name: _to_minutes(days[str(num_days)][-1]["to"]) for name, days in joined_days.items()
         if days[str(num_days)] and _to_minutes(days[str(num_days)][-1]["from"]) >= CLOCK_DAY_MINUTES},
    )
    if neighbours:
        relation_entries = neighbours.shift_ratios(relation_entries)
    if relation_entries:
        payload["staffingRelations"] = relation_entries
    for position in backend_positions:
        position["monthDays"] = joined_days.get(position["name"], position["monthDays"])
    if solve_mode is not None:
        payload["solveMode"] = solve_mode
    if neighbours and neighbours.used:
        payload["publishedShifts"] = neighbours.payload_entries()
    return payload


def default_work_hours() -> list[dict[str, Any]]:
    """Mon–Fri 08:00–18:00 enabled, Sat/Sun disabled."""
    return [
        {"enabled": i < 5, "start": "08:00", "end": "18:00"}
        for i in range(7)
    ]
