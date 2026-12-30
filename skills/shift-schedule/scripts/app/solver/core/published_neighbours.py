"""Planning windows hand over to each other: the shifts of PUBLISHED schedules next
to, or overlapping, the window being planned are given facts for its payload."""
from __future__ import annotations

import datetime as _dt
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from sqlalchemy.orm import Session

from data import period_dates as pd
from data.models import Employee, Job, PlanningPeriod, PublishedSchedule
from data.published_schedules import live_ids, merged_ids, stored_timetable
from solver.core.solver_utils import (
    LOGICAL_DAY_END_MINUTES, DayWindowError, cut_availability, day_window,
)

CLOCK_DAY_MINUTES = 24 * 60
DAY_OFF = {"status": "Frei", "from": "frei", "to": "frei", "vacationHours (day)": 0}
ALL_DAY = {"status": "Arbeiten", "from": "00:00", "to": "24:00", "vacationHours (day)": 0}


@dataclass(frozen=True)
class GivenShift:
    """One shift of a neighbour; minutes count from 00:00 of the window's first day."""
    start: int
    end: int
    person: str
    person_id: str | None
    job: str
    job_id: str | None
    schedule: str  # the neighbour window's name

    @property
    def who(self) -> str:
        return self.person_id or self.person


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def _requirement_minutes(requirement: dict) -> tuple[int, int]:
    return _minutes(requirement["from"]), _minutes(requirement["to"])


class _Account:
    """Whom the names of an account's timetables stand for."""

    def __init__(self, db: Session, account_id: str):
        self.live = live_ids(db, account_id)
        self.name_of = {kind: {entity_id: name for name, entity_id in names.items()}
                        for kind, names in self.live.items()}
        # Archived ones count: somebody who left still worked their night.
        self.existing = {
            kind: {row.id for row in db.query(model.id).filter(model.account_id == account_id)}
            for kind, model in (("people", Employee), ("jobs", Job))
        }

    def ids(self, stored: Any) -> dict[str, dict[str, str]]:
        stored = stored if isinstance(stored, dict) else {}
        return merged_ids(self.live, {
            kind: {name: entity_id for name, entity_id in (stored.get(kind) or {}).items() if entity_id in existing}
            for kind, existing in self.existing.items()})


def load(db: Session, period: PlanningPeriod, rest_minutes: int, days_in_row: int = 0) -> list[GivenShift]:
    """The published shifts whose hours, rest included, touch `period`, and those within
    `days_in_row` days of it (0 = that rule is off)."""
    first_day = pd.period_start_date(period)
    horizon = (pd.period_num_days(period) - 1) * CLOCK_DAY_MINUTES + LOGICAL_DAY_END_MINUTES
    # A shift ends by 36:00 of its day, and its rest comes on top.
    reach = _dt.timedelta(days=max(days_in_row, -(-(LOGICAL_DAY_END_MINUTES + rest_minutes) // CLOCK_DAY_MINUTES)))
    near = {
        row.id: row
        for row in db.query(PlanningPeriod.id, PlanningPeriod.name, PlanningPeriod.start_date,
                            PlanningPeriod.end_date, PlanningPeriod.year, PlanningPeriod.month)
        .filter(PlanningPeriod.account_id == period.account_id, PlanningPeriod.id != period.id)
        if pd.period_end_date(row) >= first_day - reach
        and pd.period_start_date(row) <= pd.period_end_date(period) + reach
    }
    if not near:
        return []
    rows = (
        db.query(PublishedSchedule.id, PublishedSchedule.planning_period_id, PublishedSchedule.owner_schedule,
                 PublishedSchedule.selected_result_name, PublishedSchedule.entity_ids)
        .filter(PublishedSchedule.planning_period_id.in_(near))
        .all()
    )
    if not rows:
        return []
    account = _Account(db, period.account_id)
    shifts = {
        shift
        for row in rows
        for shift in _shifts_of(db, row, near[row.planning_period_id], first_day, account)
        if not (shift.end + rest_minutes <= 0 or shift.start - rest_minutes >= horizon)
        or -days_in_row <= shift.start // CLOCK_DAY_MINUTES < pd.period_num_days(period) + days_in_row
    }
    return sorted(shifts, key=lambda s: (s.start, s.end, s.person, s.job, s.schedule))


def _shifts_of(db: Session, row: Any, window: Any, first_day: _dt.date,
               account: _Account) -> Iterable[GivenShift]:
    """The published shifts of one window; minutes count from 00:00 of `first_day`."""
    num_days = pd.period_num_days(window)
    offset = (pd.period_start_date(window) - first_day).days
    ids, name_of = account.ids(row.entity_ids), account.name_of
    for person, days in (_timetable(db, row) or {}).items():
        person_id = ids["people"].get(person)
        for day_key, pieces in (days or {}).items():
            if not str(day_key).isdigit() or not 1 <= int(day_key) <= num_days:
                continue
            for piece in pieces or []:
                try:
                    span = day_window(*piece["time"].split("-", 1))
                except (DayWindowError, TypeError, KeyError):
                    continue  # not a time of this app; nothing to go by
                if span is None:
                    continue
                day_start = (offset + int(day_key) - 1) * CLOCK_DAY_MINUTES
                job = piece.get("position") or ""
                job_id = ids["jobs"].get(job)
                yield GivenShift(
                    day_start + span[0], day_start + span[1], name_of["people"].get(person_id, person), person_id,
                    name_of["jobs"].get(job_id, job), job_id, window.name or "")


def _timetable(db: Session, row: Any) -> dict[str, Any] | None:
    """Of a solver batch (megabytes) only the selected schedule is read."""
    if isinstance(row.owner_schedule, dict) and row.owner_schedule:
        return row.owner_schedule
    published = db.query(PublishedSchedule).filter(PublishedSchedule.id == row.id)
    if isinstance(row.selected_result_name, str):
        schedule = published.with_entities(
            PublishedSchedule.results[(row.selected_result_name, "schedule")]).scalar()
        if isinstance(schedule, dict):
            return schedule
    results = published.with_entities(PublishedSchedule.results).scalar()
    return stored_timetable(None, row.selected_result_name, results)


class Neighbours:
    """The given shifts around one window, applied to its payload piece by piece.
    `job_ids` = the payload's jobs, name -> id."""

    def __init__(self, shifts: list[GivenShift], job_ids: dict[str, str], rest_minutes: int, slot_minutes: int,
                 min_shift_minutes: int = 0, own_schedule: dict | None = None, days_in_row: int = 0):
        self.shifts = shifts
        self.job_ids = job_ids
        self.rest = rest_minutes
        self.slot = slot_minutes
        self.min_shift = min_shift_minutes
        self.own_schedule = own_schedule or {}
        self.days_in_row = days_in_row
        self.used: set[int] = set()
        self.days_off: dict[int, set[int]] = defaultdict(set)  # given shift -> period days it keeps free

    # --- people ----------------------------------------------------------------

    def cut_days(self, person_id: str, days: dict[str, dict]) -> dict[str, dict]:
        """One person's days (monthAvailability, not joined over midnight yet) without
        the hours they work for a neighbour and the rest around them. A shift that
        only reaches into a day off counts as given too: the change search may ask
        about that day (given_gaps)."""
        gaps = []
        if_opened = {key: {**info, **ALL_DAY} if info.get("status") == "Frei" else info
                     for key, info in days.items()}
        for index, shift in enumerate(self.shifts):
            if shift.person_id != person_id:
                continue
            gap = _rest_gap(shift.start, shift.end, self.rest, self.slot)
            gaps.append(gap)
            if cut_gaps(if_opened, [gap]) != if_opened:
                self.used.add(index)
        return cut_gaps(days, gaps)

    def drop_slivers(self, before: dict[str, dict], cut: dict[str, dict], joined: dict[str, dict],
                     pinned: Iterable[dict]) -> dict[str, dict]:
        """`joined` with the days a cut left too short for any shift as days off (judged
        once the days are joined: 21:00-24:00 is the beginning of a night). A day with
        an owner's pinned shift stays, that one may be shorter."""
        kept = {str(pin["day"]) for pin in pinned}
        return {
            key: dict(DAY_OFF)
            if cut[key] != before[key] and key not in kept and info.get("status") == "Arbeiten"
            and _minutes(info["to"]) - _minutes(info["from"]) < self.min_shift
            else info
            for key, info in joined.items()
        }

    def end_runs(self, person_id: str, joined: dict[str, dict], pinned: Iterable[dict]) -> dict[str, dict]:
        """`joined` with a day off where the days worked for neighbours already are as
        many in a row as allowed. (Joined: the evening before may still run on.) Such
        a day that is off anyway is noted as well, see cut_days."""
        if self.days_in_row <= 0:
            return joined
        worked: dict[int, list[int]] = defaultdict(list)  # period day -> given shifts
        for index, shift in enumerate(self.shifts):
            if shift.person_id == person_id:
                worked[shift.start // CLOCK_DAY_MINUTES + 1].append(index)
        kept, out = {int(pin["day"]) for pin in pinned}, dict(joined)
        for key, info in joined.items():
            day, run = int(key), []
            if day in worked or day in kept or info.get("status") not in ("Arbeiten", "Frei"):
                continue
            for step in (-1, 1):
                near = day + step
                while near in worked:
                    run.append(near)
                    near += step
            if len(run) >= self.days_in_row:
                out[key] = dict(DAY_OFF)
                for index in (index for near in run for index in worked[near]):
                    self.used.add(index)
                    self.days_off[index].add(day)
        return out

    def has_worked(self, person_id: str, pin: dict) -> bool:
        """Is this pre-assignment (payload shape) one the neighbour has carried out?"""
        base = (pin["day"] - 1) * CLOCK_DAY_MINUTES
        start, end = base + _minutes(pin["from"]), base + _minutes(pin["to"])
        done = {index for index, shift in enumerate(self.shifts)
                if shift.person_id == person_id and shift.start < end and start < shift.end}
        self.used |= done
        return bool(done)

    # --- hours to staff ----------------------------------------------------------

    def _on_duty(self, jobs: set[str]) -> dict[int, tuple[set[str], set[str], set[int]]]:
        """slot -> (who covers all of it, who covers some of it, which given shifts)."""
        out: dict[int, tuple[set[str], set[str], set[int]]] = defaultdict(lambda: (set(), set(), set()))
        wanted = {self.job_ids[name] for name in jobs if name in self.job_ids}
        for index, shift in enumerate(self.shifts):
            if shift.job_id not in wanted:
                continue
            for slot in range(shift.start // self.slot, -(-shift.end // self.slot)):
                whole, part, sources = out[slot]
                part.add(shift.who)
                sources.add(index)
                if shift.start <= slot * self.slot and (slot + 1) * self.slot <= shift.end:
                    whole.add(shift.who)
        return out

    def _own_people(self, jobs: set[str], slot: int) -> int:
        """How many people the window's own timetable has on `jobs` at a slot."""
        moment, count = slot * self.slot, 0
        for days in self.own_schedule.values():
            count += any(
                piece.get("position") in jobs and span[0] <= moment - (int(day) - 1) * CLOCK_DAY_MINUTES < span[1]
                for day, pieces in (days or {}).items() for piece in pieces or []
                if (span := day_window(*piece["time"].split("-", 1)))
            )
        return count

    def lower(self, jobs: Iterable[str], month_days: dict[str, list[dict]], first_day: int = 1,
              open_hours: bool = True) -> dict[str, list[dict]]:
        """Requirements (payload monthDays) minus the people a neighbour already has on
        `jobs`. With `open_hours` an hour nobody is needed for any more stays listed
        (minPersons 0), because the requirements say when a job is open; a demand
        group's do not. `first_day` = the period day of key "1"."""
        jobs = set(jobs)
        on_duty = self._on_duty(jobs)
        if not on_duty:
            return month_days
        out = {}
        for key, requirements in month_days.items():
            base = (first_day + int(key) - 2) * CLOCK_DAY_MINUTES // self.slot
            out[key] = [piece for requirement in requirements
                        for piece in self._lower_one(requirement, base, on_duty, jobs, open_hours)]
        return out

    def _lower_one(self, requirement: dict, base: int, on_duty: dict, jobs: set[str],
                   open_hours: bool) -> list[dict]:
        start, end = (value // self.slot for value in _requirement_minutes(requirement))
        slots = range(base + start, base + end)
        if not any(slot in on_duty for slot in slots):
            return [requirement]
        least, most = requirement["minPersons"], requirement.get("maxPersons")
        runs: list[list] = []  # [first slot, end slot, (min, max)]
        for slot in slots:
            level = (least, most)
            if slot in on_duty:
                whole, part, sources = on_duty[slot]
                if least > 0 or most is not None:
                    self.used |= sources
                low = max(0, least - len(whole))
                if most is not None:
                    floor = min(most, self._own_people(jobs, slot)) if self.own_schedule else 0
                    level = (low, max(low, floor, most - len(part)))
                else:
                    level = (low, None)
            if runs and runs[-1][2] == level:
                runs[-1][1] = slot + 1
            else:
                runs.append([slot, slot + 1, level])
        return [
            {"from": _clock((first - base) * self.slot), "to": _clock((last - base) * self.slot),
             "minPersons": low, **({} if high is None else {"maxPersons": high})}
            for first, last, (low, high) in runs
            if open_hours or low > 0 or high is not None
        ]

    def lower_groups(self, groups: list[dict], first_day: int = 1) -> list[dict]:
        """Demand groups: a neighbour's people count towards the pooled total."""
        out = []
        for group in groups:
            month_days = self.lower(group["positions"], group["monthDays"], first_day, open_hours=False)
            if any(month_days.values()):
                out.append({**group, "monthDays": month_days})
        return out

    def shift_ratios(self, relations: list[dict]) -> list[dict]:
        """Staffing ratios count everybody on duty: `sum(coef * n) op rhs` with a
        neighbour's people on the left is the same rule for the others with a smaller
        rhs. One entry has one rhs, so hours with another one become an entry of their own."""
        out: list[dict] = []
        names = {relation["name"] for relation in relations}
        for relation in relations:
            on_duty = {term["position"]: self._on_duty({term["position"]}) for term in relation["terms"]}
            if not any(on_duty.values()):
                out.append(relation)
                continue
            by_rhs: dict[int, dict[str, list[dict]]] = {}
            changed = False
            for key, windows in relation["monthDays"].items():
                base = (int(key) - 1) * CLOCK_DAY_MINUTES // self.slot
                for window in windows:
                    start, end = (value // self.slot for value in _requirement_minutes(window))
                    for slot in range(start, end):
                        given = 0
                        for term in relation["terms"]:
                            if base + slot in on_duty[term["position"]]:
                                whole, _part, sources = on_duty[term["position"]][base + slot]
                                given += term["coef"] * len(whole)
                                self.used |= sources
                        rhs = _remaining_rhs(relation["op"], relation["rhs"], given)
                        changed = changed or rhs != relation["rhs"]
                        if rhs is None:
                            continue
                        days = by_rhs.setdefault(rhs, {day: [] for day in relation["monthDays"]})
                        text = _clock(slot * self.slot)
                        if days[key] and days[key][-1]["to"] == text:
                            days[key][-1]["to"] = _clock((slot + 1) * self.slot)
                        else:
                            days[key].append({"from": text, "to": _clock((slot + 1) * self.slot)})
            if not changed:
                out.append(relation)
                continue
            # The hours nobody was given for keep the rule's own name.
            for rhs in sorted(by_rhs, key=lambda value: (value != relation["rhs"], value)):
                name, suffix = relation["name"], 2
                while any(entry["name"] == name for entry in out) or (
                        name != relation["name"] and name in names):
                    name = f"{relation['name']} ({suffix})"
                    suffix += 1
                entry = {**relation, "name": name, "rhs": rhs, "monthDays": by_rhs[rhs]}
                if name != relation["name"]:
                    entry.setdefault("rule", relation["name"])  # what the owner calls it
                out.append(entry)
        return out

    # --- what was given ------------------------------------------------------------

    def payload_entries(self) -> list[dict]:
        """The payload's `publishedShifts`: the given shifts that changed something here.
        `day` is a period day like everywhere, 0 = the day before the window."""
        out = []
        for index in sorted(self.used):
            shift = self.shifts[index]
            day, start = divmod(shift.start, CLOCK_DAY_MINUTES)
            out.append({
                "person": shift.person, "job": shift.job, "day": day + 1,
                "from": _clock(start), "to": _clock(start + shift.end - shift.start),
                "schedule": shift.schedule, "restHours": self.rest / 60,
                **({"daysOff": sorted(self.days_off[index])} if index in self.days_off else {}),
            })
        return out


class HandedOver:
    """The hours after a window's last midnight that the published window after it
    left to this one's last night. `counts` = the people there, once as this window's
    own timetable has them and once as that window counted them when it was planned:
    a night that is missing from the timetable by now is still needed there."""

    def __init__(self, counts: list[Neighbours], first_slot: int):
        self.counts = counts
        self.first_slot = first_slot  # 00:00 of the day after

    def need(self, jobs: Iterable[str], day_after: list[dict]) -> list[dict]:
        """`day_after` (what the jobs need on that day, minus the people published for
        it) with minPersons no higher than the people counted on: hours nobody ever
        worked from here are not this window's to staff."""
        on_duty = [count._on_duty(set(jobs)) for count in self.counts]
        out = []
        for requirement in day_after:
            start, end = _requirement_minutes(requirement)
            slot_minutes = self.counts[0].slot
            for slot in range(start // slot_minutes, end // slot_minutes):
                there = max(len(duty[self.first_slot + slot][0]) if self.first_slot + slot in duty else 0
                            for duty in on_duty)
                piece = {**requirement, "from": _clock(slot * slot_minutes), "to": _clock((slot + 1) * slot_minutes),
                         "minPersons": min(requirement["minPersons"], there)}
                if slot * slot_minutes > start and out[-1]["minPersons"] == piece["minPersons"]:
                    out[-1]["to"] = piece["to"]
                else:
                    out.append(piece)
        return out


def load_handed_over(db: Session, period: PlanningPeriod, job_ids: dict[str, str],
                     slot_minutes: int) -> HandedOver | None:
    """None unless this window and one that covers the day after it are published."""
    first_day, day_after = pd.period_start_date(period), pd.period_end_date(period) + _dt.timedelta(days=1)
    columns = (PublishedSchedule.id, PublishedSchedule.owner_schedule, PublishedSchedule.selected_result_name,
               PublishedSchedule.entity_ids)
    own = db.query(*columns).filter(PublishedSchedule.planning_period_id == period.id).first()
    if own is None:
        return None
    after = [
        row for row in db.query(PlanningPeriod.start_date, PlanningPeriod.end_date, PlanningPeriod.year,
                                PlanningPeriod.month, PublishedSchedule.entity_ids,
                                PublishedSchedule.payload_sent["publishedShifts"].label("counted"))
        .join(PublishedSchedule, PublishedSchedule.planning_period_id == PlanningPeriod.id)
        .filter(PlanningPeriod.account_id == period.account_id, PlanningPeriod.id != period.id)
        if pd.period_start_date(row) <= day_after <= pd.period_end_date(row)
    ]
    if not after:
        return None
    account = _Account(db, period.account_id)
    last_midnight = pd.period_num_days(period) * CLOCK_DAY_MINUTES
    counted = set()
    for row in after:
        ids = account.ids(row.entity_ids)
        base = (pd.period_start_date(row) - first_day).days * CLOCK_DAY_MINUTES
        for shift in row.counted or []:
            start = base + (shift["day"] - 1) * CLOCK_DAY_MINUTES
            counted.add(GivenShift(
                start + _minutes(shift["from"]), start + _minutes(shift["to"]), shift["person"],
                ids["people"].get(shift["person"]), shift["job"], ids["jobs"].get(shift["job"]), shift["schedule"]))
    # Only nights of this window: they start on one of its days and end after the last.
    counts = [
        Neighbours([shift for shift in shifts if 0 <= shift.start < last_midnight < shift.end],
                   job_ids, 0, slot_minutes)
        for shifts in (_shifts_of(db, own, period, first_day, account), counted)
    ]
    return HandedOver(counts, last_midnight // slot_minutes)


def _remaining_rhs(op: str, rhs: int, given: int) -> int | None:
    """What is left of a ratio for the others, None = nothing (see shift_ratios)."""
    left = rhs - given
    if given == 0:
        return rhs
    if op == ">=":
        return min(left, max(rhs, 0))
    if op == "<=":
        return max(left, min(rhs, 0))
    return left if left == 0 else None


def _rest_gap(start: int, end: int, rest_minutes: int, slot_minutes: int) -> tuple[int, int]:
    """A shift with the rest around it, out to the solver's grid: rest is never rounded away."""
    return (start - rest_minutes) // slot_minutes * slot_minutes, -(-(end + rest_minutes) // slot_minutes) * slot_minutes


def cut_gaps(days: dict[str, dict], gaps: Iterable[tuple[int, int]]) -> dict[str, dict]:
    """Per-day availability without [start, end) gaps, in minutes from the first day's
    00:00. A day has one window, so it keeps the longer side of a gap."""
    out = dict(days)
    for start, end in gaps:
        for key in days:
            base = (int(key) - 1) * CLOCK_DAY_MINUTES
            if end > base and start < base + LOGICAL_DAY_END_MINUTES:
                out[key] = cut_availability(out[key], _clock(max(0, start - base)), _clock(end - base))
    return out
