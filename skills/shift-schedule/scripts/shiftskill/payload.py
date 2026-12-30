"""The project as rows of the app's database (in memory), and from there the app's own builder:
the solver gets exactly what the website would give it."""
from __future__ import annotations

import copy
import datetime as dt
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from data import models
from data.db import Base
from solver.core.period_payload import build_backend_payload_for_period

from . import project as pj
from . import words
from .words import DAYS

SLOT = 15  # minutes; a day row runs from 00:00 to 36:00
SLOTS = words.LATEST // SLOT
ACCOUNT = "skill"


def split_shifts(project: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """With `shifts_follow_need` every need is one shift with fixed times: each becomes a position of
    its own for the solver ("Ward 06:00-14:00"). Without that, an early, a late and a night shift with
    one person each look like one need from 06:00 to 06:00, and one person would get all 24 hours.
    Returns that project and {position: job}."""
    names = {job["name"]: job["name"] for job in project["jobs"]}
    if not project["rules"].get("shifts_follow_need"):
        return project, names
    split = copy.deepcopy(project)
    split["jobs"] = []
    parts: dict[str, list[str]] = {}
    for job in project["jobs"]:
        times = sorted({(n["from"], n["to"]) for needs in (job["need"], *job["dates"].values()) for n in needs})
        if job.get("kind") or not times:  # an opening or closing task belongs to the shift beside it
            split["jobs"].append(job)
            parts[job["name"]] = [job["name"]]
            continue
        parts[job["name"]] = [f'{job["name"]} {start}-{end}' for start, end in times]
        for (start, end), name in zip(times, parts[job["name"]], strict=True):
            def own(needs: list[dict[str, Any]], start: str = start, end: str = end) -> list[dict[str, Any]]:
                return [n for n in needs if (n["from"], n["to"]) == (start, end)]
            split["jobs"].append({**job, "name": name, "need": own(job["need"]), "dates": {day: own(needs) for day, needs in job["dates"].items()}})
    for person in split["people"]:
        if likes := person.get("likes"):
            likes["jobs"] = [part for job in likes.get("jobs") or [] for part in parts[job]]
    for group in split["shared"]:
        group["jobs"] = [part for job in group["jobs"] for part in parts[job]]
    for ratio in split["ratios"]:
        ratio["left"], ratio["right"] = parts[ratio["left"]], parts[ratio["right"]]
    for row in split["fixed"]:
        if row["job"]:
            row["job"] = _part_for(row, parts[row["job"]]) or parts[row["job"]][0]
    return split, {part: job for job, own in parts.items() for part in own}


def _part_for(shift: dict[str, Any], parts: list[str]) -> str | None:
    if parts == [shift["job"]]:
        return shift["job"]
    return next((part for part in parts if part == f'{shift["job"]} {shift["from"]}-{shift["to"]}'), None)


def for_solver(project: dict[str, Any], schedule: dict[str, Any]) -> dict[str, Any]:
    """The timetable with the solver's positions. A shift whose times are no longer needed is left out."""
    split, names = split_shifts(project)
    fixed = {(f["person"], f["date"], f["from"], f["to"]): f["job"] for f in split["fixed"]}
    shifts = []
    for shift in schedule["shifts"]:
        parts = [part for part, job in names.items() if job == shift["job"]]
        if part := _part_for(shift, parts) or fixed.get((shift["person"], shift["date"], shift["from"], shift["to"])):
            shifts.append({**shift, "job": part})
    return timetable({**schedule, "shifts": shifts})


def build(project: dict[str, Any], grid: int = 15, more_at_once: bool = False) -> dict[str, Any]:
    """`more_at_once`: where the owner gave no maximum, more people than needed may be there."""
    whole, (project, _names) = project, split_shifts(project)
    open_ended = more_at_once or bool(project["rules"].get("fill_hours"))
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        people = {person["name"]: f"p{n}" for n, person in enumerate(project["people"])}
        jobs = {job["name"]: f"j{n}" for n, job in enumerate(project["jobs"])}
        days = pj.period_days(project)
        # One day more on both sides: a night on the last day runs into it.
        around = [days[0] - dt.timedelta(days=1), *days, days[-1] + dt.timedelta(days=1)]
        made = dt.datetime(2020, 1, 1)
        for n, person in enumerate(project["people"]):
            low, high = person["shifts"] or (None, None)
            db.add(models.Employee(id=people[person["name"]], name=person["name"], target_hours=pj.hours_of(person, project),
                                   desired_shifts_min=low, desired_shifts_max=high, account_id=ACCOUNT,
                                   created_at=made + dt.timedelta(seconds=n), qualification_level=pj.LEVELS[person["level"]]))
            db.add(_availability(person, people, jobs, around))
        restricted = any(job["who"] for job in project["jobs"])
        pooled = {job for group in project["shared"] for job in group["jobs"]}
        for n, job in enumerate(project["jobs"]):
            # A shared need may ask for more people than the job's own need.
            db.add(_job(job, open_ended or job["name"] in pooled, jobs, [people[p] for p in job["who"]] if job["who"] else list(people.values()), around,
                        made + dt.timedelta(seconds=n)))
        for n, group in enumerate(project["shared"]):
            least, most = _week_rows(group["need"], open_ended=True)  # the jobs' own needs may add up to more
            db.add(models.DemandGroup(id=f"g{n}", name=group["name"], job_ids=[jobs[j] for j in group["jobs"]],
                                      staffing_demand=least, staffing_demand_max=most, account_id=ACCOUNT))
        for n, (ratio, said) in enumerate(zip(project["ratios"], whole["ratios"], strict=True)):
            db.add(models.StaffingRelation(
                id=f"r{n}", name=f'{said["left"]} {said["op"]} {said["right"]}', op=ratio["op"], offset=ratio["plus"],
                scope_json={"days": list(range(7))},  # without days the app takes it as switched off
                left_json=_jobs_of(ratio["left"], jobs), right_json=_jobs_of(ratio["right"], jobs),
                account_id=ACCOUNT))
        db.add(models.AccountSettings(
            id="s", account_id=ACCOUNT, rule_data=_rules(project, restricted),
            pre_assignments=[{"employeeId": people[f["person"]], "date": f["date"], "start": f["from"], "end": f["to"],
                              **({"jobId": jobs[f["job"]]} if f["job"] else {})} for f in project["fixed"]]))
        for n, old in enumerate(project["earlier"]):
            db.add(_period(f"old{n}", old["start"], old["end"]))
            db.add(models.PublishedSchedule(id=f"old{n}", planning_period_id=f"old{n}", payload_sent={}, results={},
                                            owner_schedule=for_solver(whole, old)))
        period = _period("now", project["period"]["start"], project["period"]["end"])
        db.add(period)
        db.commit()
        payload = build_backend_payload_for_period(
            db, period, time_slot_minutes=grid, demand_driven_blocks=bool(project["rules"].get("shifts_follow_need")))
    if project["rules"].get("hours_per", "week") == "week":
        for person in payload["persons"]:  # the app counts a week as seven days
            person["hours"] *= pj.weeks_of_work(project) * 7 / len(days)
    return payload


def _jobs_of(side: str | list[str], jobs: dict[str, str]) -> list[dict[str, Any]]:
    return [{"jobId": jobs[name], "coef": 1} for name in ([side] if isinstance(side, str) else side)]


def timetable(schedule: dict[str, Any]) -> dict[str, dict[str, list[dict[str, str]]]]:
    """The list of shifts in the project file -> the solver's shape {person: {day: [shift]}}."""
    out: dict[str, dict[str, list[dict[str, str]]]] = {}
    first = words.date_of(schedule["start"])
    for shift in schedule["shifts"]:
        day = str((words.date_of(shift["date"]) - first).days + 1)
        out.setdefault(shift["person"], {}).setdefault(day, []).append(
            {"time": f'{shift["from"]}-{shift["to"]}', "position": shift["job"]})
    return out


def shifts_of(table: dict[str, Any], start: str, names: dict[str, str]) -> list[dict[str, str]]:
    first = words.date_of(start)
    shifts = [{"date": (first + dt.timedelta(days=int(day) - 1)).isoformat(), "person": person, "job": names.get(piece["position"], piece["position"]),
               "from": piece["time"].split("-")[0], "to": piece["time"].split("-")[1]}
              for person, days in table.items() for day, pieces in days.items() for piece in pieces]
    return sorted(shifts, key=lambda s: (s["date"], s["from"], s["job"], s["person"]))


def _period(key: str, start: str, end: str) -> models.PlanningPeriod:
    first = words.date_of(start)
    return models.PlanningPeriod(id=key, name=key, year=first.year, month=first.month, start_date=start, end_date=end,
                                 show_coworker_names=True, account_id=ACCOUNT)


def _availability(person: dict[str, Any], people: dict[str, str], jobs: dict[str, str], around: list[dt.date]) -> models.Availability:
    likes = person.get("likes") or {}
    row = models.Availability(id=f'a{people[person["name"]]}', employee_id=people[person["name"]], 
                              preferred_job_ids=[jobs[j] for j in likes.get("jobs") or []],
                              preferred_coworker_ids=[people[p] for p in likes.get("people") or []])
    if any(day.isoformat() in person["dates"] for day in around):
        row.availability_mode = "custom"
        row.custom_events = [event for day in around if (event := _event(day, pj.window_on(person, day)))]
        row.availability = []
        return row
    row.availability_mode = "basic"
    row.availability = [_weekday(person["week"].get(day)) for day in DAYS]
    return row


def _weekday(window: str | None) -> dict[str, Any]:
    if not window:
        return {"enabled": False, "start": "08:00", "end": "17:00"}
    start, end = window.split("-")
    return {"enabled": True, "start": start, "end": end}


def _event(day: dt.date, window: str) -> dict[str, str] | None:
    if window == "off":
        return None
    start, end = (dt.datetime.combine(day, dt.time()) + dt.timedelta(minutes=m) for m in words.span_of(window))
    return {"id": day.isoformat(), "start": start.isoformat(), "end": end.isoformat()}


def _job(job: dict[str, Any], open_ended: bool, jobs: dict[str, str], allowed: list[str], around: list[dt.date], made: dt.datetime) -> models.Job:
    least, most = _week_rows(job["need"], open_ended)
    row = models.Job(id=jobs[job["name"]], name=job["name"], account_id=ACCOUNT, created_at=made, authorized_person_ids=allowed,
                     is_unpleasant_job=bool(job.get("unpopular")), auxiliary_task_type=job.get("kind"),
                     staffing_demand=least, staffing_demand_max=most,
                     staffing_demand_date_overrides={}, staffing_demand_max_date_overrides={})
    row.work_hours_data = [_weekday(_open_hours([n for n in job["need"] if day in n["days"]])) for day in DAYS]
    if dated := {day: needs for day, needs in job["dates"].items() if any(day == d.isoformat() for d in around)}:
        for day, needs in dated.items():
            row.staffing_demand_date_overrides[day], row.staffing_demand_max_date_overrides[day] = _day_rows(needs, open_ended)
        row.work_hours_mode = "custom"
        row.work_hours_custom_events = []
        for day in around:
            needs = dated.get(day.isoformat(), [n for n in job["need"] if DAYS[day.weekday()] in n["days"]])
            if window := _open_hours(needs):
                row.work_hours_custom_events.append(_event(day, window))
    return row


def _open_hours(needs: list[dict[str, Any]]) -> str | None:
    if not needs:
        return None
    return f'{min(n["from"] for n in needs)}-{max(n["to"] for n in needs)}'


def _day_rows(needs: list[dict[str, Any]], open_ended: bool) -> tuple[list[int], list[int]]:
    """People per quarter of an hour. Needs that overlap add up, like an early and a late shift.
    Without a maximum of the owner's exactly the needed people are there, unless `open_ended`."""
    least, most = [0] * SLOTS, [0] * SLOTS
    no_limit = [False] * SLOTS
    for need in needs:
        for slot in range(words.minutes(need["from"]) // SLOT, -(-words.minutes(need["to"]) // SLOT)):
            least[slot] += need["people"]
            most[slot] += need.get("max", need["people"])
            no_limit[slot] |= open_ended and "max" not in need
    return least, [0 if unlimited else n for n, unlimited in zip(most, no_limit, strict=True)]


def _week_rows(needs: list[dict[str, Any]], open_ended: bool) -> tuple[list[list[int]], list[list[int]]]:
    rows = [_day_rows([n for n in needs if day in n["days"]], open_ended) for day in DAYS]
    return [least for least, _ in rows], [most for _, most in rows]


def _rules(project: dict[str, Any], restricted: bool) -> dict[str, Any]:
    rules = {name: project["rules"].get(name, unset) for name, (_kind, unset) in pj.RULES.items()}
    return {
        "minShift": rules["shortest_shift"], "maxShift": rules["longest_shift"], "restTime": rules["rest_hours"],
        "consecutiveActive": rules["days_in_a_row"] is not None, "consecutiveValue": rules["days_in_a_row"] or 6,
        "freeDaysActive": rules["free_days_a_week"] is not None, "freeDaysValue": rules["free_days_a_week"] or 0,
        "weekendActive": rules["most_weekend_days"] is not None, "maxWeekendDays": rules["most_weekend_days"],
        "qualificationsActive": rules["beginner_needs_expert"], "eligibilityActive": restricted,
        "preAssignmentsActive": bool(project["fixed"]),
        "targetHoursBasis": "window" if rules["hours_per"] == "period" else "weekly",
    }
