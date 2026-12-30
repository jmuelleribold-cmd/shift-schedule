"""Solve, check, compare: always with the app's solver, its settings and its verifier.

A schedule is stored only when the verifier finds nothing wrong with it. If no schedule keeps
every rule, the owner gets the possible ones as choices; nothing is relaxed on its own.
"""
from __future__ import annotations

import contextlib
import copy
import datetime as dt
import json
import os
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from solver.core import engine, preflight, repair, speed_switches, verifier
from solver.core import meta_algorithm as ma
from solver.core.recommended import is_offered_alternative, summarize_result

from . import payload as pl
from . import project as pj
from . import words
from .words import InputError

WHAT_IF_SECONDS = 4

# What a schedule gives up, in plain words, by the verifier's name for it.
GIVEN_UP = {
    "weekly_hours": "Somebody exceeds their calendar-week limit",
    "demand": "Some shifts stay open", "demand_group": "Some shared shifts stay open",
    "target_hours": "Somebody works more than their hours", "rest_time": "Somebody rests less than the rule says",
    "free_days": "Somebody has fewer free days", "consecutive": "Somebody works more days in a row",
    "max_consecutive_work": "Somebody works more days in a row", "max_weekend_days": "Somebody works more weekend days",
    "supervision": "A beginner works without an expert", "shift_count": "Somebody gets another number of shifts",
    "staffing_relation": "A ratio between jobs is broken", "demand_cap": "More people at once than needed",
}


def solve(project: dict[str, Any], work: Path, grid: int) -> dict[str, Any]:
    """{"keeps_every_rule", "conflicts", "choices": [choice]}, the best choice first.

    First with exactly the needed people. If that is impossible and the owner gave no maximum, more
    people may overlap (at a handover, say), and the schedule with the fewest hours is taken."""
    found = _solve(project, work, pl.build(project, grid))
    if not found["keeps_every_rule"] and _may_overlap(project):
        wider = _solve(project, work, pl.build(project, grid, more_at_once=True))
        found = _merged(project, wider, found)
    if found["keeps_every_rule"] and not project["rules"].get("fill_hours"):
        if shared_out := _evenly(found["payload"], found["choices"][0], work):
            found = _merged(project, found, _solve(project, work, found["payload"], shared_out))
    return found


# ---------------------------------------------------------------- hours in every single week

def _hours_by_week(project: dict[str, Any], schedule: dict[str, Any]) -> dict[str, dict[dt.date, float]]:
    """{person: {Monday: hours}}. A night counts for the day it starts."""
    first = words.date_of(project["period"]["start"])
    out: dict[str, dict[dt.date, float]] = {}
    for person, days in schedule.items():
        for day, pieces in days.items():
            date = first + dt.timedelta(days=int(day) - 1)
            week = out.setdefault(person, {})
            monday = date - dt.timedelta(days=date.weekday())
            week[monday] = week.get(monday, 0) + sum(end - start for start, end in (words.span_of(p["time"]) for p in pieces)) / 60
    return out


def weeks_over(project: dict[str, Any], schedule: dict[str, Any]) -> list[tuple[str, dt.date, float]]:
    """(person, Monday, hours) where one calendar week has more than somebody's weekly hours. The solver
    and its checker know this rule (`weekHours`). Counted here once more, from the finished shifts and
    the owner's own numbers, because it may only be broken with the owner's consent."""
    if project["rules"].get("hours_per", "week") != "week":
        return []
    limits = {person["name"]: pj.hours_of(person, project) for person in project["people"]}
    return sorted((person, monday, hours) for person, weeks in _hours_by_week(project, schedule).items()
                  for monday, hours in weeks.items() if hours > limits[person] + 0.01)


def _merged(project: dict[str, Any], wider: dict[str, Any], found: dict[str, Any]) -> dict[str, Any]:
    """Both ways' schedules in one list. The facts of `wider` allow all of them."""
    choices = _different(sorted([*wider["choices"], *found["choices"]], key=_order(project)))
    return {**wider, "choices": choices}


def _evenly(payload: dict[str, Any], best: dict[str, Any], work: Path) -> dict[str, Any] | None:
    """The same facts with lower limits: the smallest share of everybody's hours with which the
    work still gets done. The solver alone stops once it is within a few percent of the best, and
    with many hours to spare that is reached with one person working full time and one not at all."""
    limits = sum(person["hours"] for person in payload["persons"])
    low, high = best["hours"] / limits, best["busiest"]  # below `low` nobody could, `high` is what we have
    smallest = None
    for _step in range(5):
        share = (low + high) / 2
        lower = copy.deepcopy(payload)
        for person in lower["persons"]:
            person["hours"] = round(person["hours"] * share, 2)
        if _is_possible(lower, work):
            smallest, high = lower, share
        else:
            low = share
    return smallest


def _may_overlap(project: dict[str, Any]) -> bool:
    needs = [need for job in project["jobs"] for need in [*job["need"], *(n for dated in job["dates"].values() for n in dated)]]
    return not project["rules"].get("fill_hours") and not project["rules"].get("shifts_follow_need") and any("max" not in need for need in needs)


def _order(project: dict[str, Any]) -> Callable[[dict[str, Any]], tuple[Any, ...]]:
    """Every rule kept, fewest open hours, then hours nobody needs (or wants), then shared out evenly."""
    more_is_better = -1 if project["rules"].get("fill_hours") else 1
    return lambda c: (bool(c["gives_up"]), c["open_hours"], c["offered"], more_is_better * c["hours"], c["unevenness"], c["id"])


def _solve(project: dict[str, Any], work: Path, payload: dict[str, Any], stricter: dict[str, Any] | None = None) -> dict[str, Any]:
    """One run of the app's solver. `stricter`: the same facts with lower hour limits. A schedule that
    keeps those keeps the real ones too, and its own numbers are checked against what it was given."""
    if not payload["persons"] or not payload["positions"]:
        raise InputError("Nobody can work in this period, or there is nothing to staff. Look at `show`.")
    folder = work / "solve"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    source = folder / "input.json"
    source.write_text(json.dumps(stricter or payload, ensure_ascii=False), encoding="utf-8")
    with (folder / "solver.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        statuses = ma.run_meta_algorithm_on_file(str(source), output_root=str(folder / "results")) or {}
    keeps = ma.classify_feasibility_status(statuses.get("check_strict"))
    choices = []
    for path in sorted((folder / "results" / "input").glob("*.json")):
        if choice := _choice(project, payload, path.stem, json.loads(path.read_text(encoding="utf-8")), stricter):
            choices.append(choice)
    choices.sort(key=_order(project))
    return {"keeps_every_rule": any(not c["gives_up"] for c in choices), "proven_impossible": keeps == "infeasible",
            "conflicts": [*_days_too_short(project), *_conflicts(payload)], "choices": _different(choices), "payload": payload}


def _choice(project: dict[str, Any], payload: dict[str, Any], name: str, result: dict[str, Any],
            stricter: dict[str, Any] | None = None) -> dict[str, Any] | None:
    report = verifier.verify_solution(stricter or payload, result)
    summary = summarize_result(name, result, payload["timeSlotMinutes"])
    if report.hard_violations or summary is None or not summary.shifts:
        return None
    gives_up: dict[str, list[str]] = {}
    for violation in report.expected_violations:
        gives_up.setdefault(_category(violation), []).append(violation.message)
    gives_up.pop("weekly_hours", None)  # said below with the owner's numbers
    if over := weeks_over(project, result["schedule"]):
        gives_up["weekly_hours"] = [f"{person}, week of {monday}: {hours:g} hours" for person, monday, hours in over]
    shares = [sum(end - start for pieces in result["schedule"].get(person["name"], {}).values()
                  for start, end in (words.span_of(piece["time"]) for piece in pieces)) / 60 / person["hours"]
              for person in payload["persons"] if person["hours"]]
    return {"id": name, "result": result, "gives_up": gives_up, "offered": is_offered_alternative(result),
            "unevenness": round(sum(share * share for share in shares), 4), "busiest": max(shares, default=1),
            "hours": summary.hours, "open_hours": _hours(open_shifts(payload, result["schedule"]))}


def _category(violation: Any) -> str:
    if violation.constraint == "week_hours":
        return "weekly_hours"  # what the owner reads differs from hours over the whole period
    return verifier.CONSTRAINT_SLACK_CATEGORY.get(violation.constraint) or violation.constraint


def _different(choices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The best of each kind. Seven schedules that give up the same thing are no choice."""
    best: dict[Any, dict[str, Any]] = {}
    for choice in choices:
        best.setdefault((frozenset(choice["gives_up"]), choice["offered"]), choice)
    kinds = list(best.values())
    # Whoever gives up more has to get something for it: fewer open hours.
    return [c for c in kinds if not any(set(o["gives_up"]) < set(c["gives_up"]) and o["open_hours"] <= c["open_hours"] for o in kinds)]


def _days_too_short(project: dict[str, Any]) -> list[str]:
    """Days on which the people who can work have fewer hours than the work needs. One shift a day
    and nobody past midnight: then it is a proof. Days with night work are left out."""
    if project["rules"].get("shifts_follow_need"):
        return []
    longest = project["rules"].get("longest_shift", pj.RULES["longest_shift"][1])
    out = []
    for day in pj.period_days(project):
        before = day - dt.timedelta(days=1)
        if any(window != "off" and words.span_of(window)[1] > 1440
               for person in project["people"] for window in (pj.window_on(person, before), pj.window_on(person, day))):
            continue
        needed, able = 0.0, set()
        for job in project["jobs"]:
            needs = job["dates"].get(day.isoformat(), [n for n in job["need"] if pj.DAYS[day.weekday()] in n["days"]])
            needed += sum(n["people"] * (end - start) / 60 for n in needs for start, end in [words.span_of(f'{n["from"]}-{n["to"]}')])
            able |= {p["name"] for p in project["people"] if needs and (not job["who"] or p["name"] in job["who"])}
        there = {p["name"]: min(longest, (end - start) / 60) for p in project["people"] if p["name"] in able
                 for window in [pj.window_on(p, day)] if window != "off" for start, end in [words.span_of(window)]}
        if needed > sum(there.values()) + 0.01:
            out.append(f'{day.isoformat()}: {needed:g} hours of work, but the people who can work that day ({", ".join(there) or "nobody"}) '
                       f"can do at most {sum(there.values()):g} hours with shifts of up to {longest:g} hours")
    return out


def _conflicts(payload: dict[str, Any]) -> list[str]:
    """Proofs, not guesses: why no schedule can staff everything."""
    report = preflight.run_preflight(ma.normalize_input_payload(copy.deepcopy(payload)))
    return [issue.message for issue in report.issues if issue.severity == "blocking"]


def what_would_help(project: dict[str, Any], work: Path, grid: int) -> list[str]:
    """Single changes that make a schedule possible that keeps all the other rules. Each one was
    tried on the solver; nothing here is a guess, and nothing is changed."""
    if speed_switches.rapid_executable() is None:
        return []  # without the fast solver this would take many minutes
    helpful: list[tuple[str, str]] = []
    for kind, text, changed in _loosened(project):
        if kind in {done for done, _ in helpful}:
            continue
        if _is_possible(pl.build(changed, grid, more_at_once=_may_overlap(changed)), work):
            helpful.append((kind, text))
    return [text for _, text in helpful]


def _is_possible(payload: dict[str, Any], work: Path) -> bool:
    """Whether a schedule that keeps every rule was found in a few seconds."""
    program = speed_switches.rapid_executable()
    if program is None:
        return False
    source = work / "solve" / "what-if.json"
    source.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    task = ("check_strict", ma.build_strict_feasibility_config(ma.load_data(str(source))))
    try:
        return any(line["event"] == "task_finished" and line["status"] in ("optimal", "feasible") for line in
                   list(engine.lines(program, str(source), [task], min(8, os.cpu_count() or 1), seconds=WHAT_IF_SECONDS)))
    except engine.Refused:
        return False


def _loosened(project: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """(kind, in words, the project with it); of a kind only the first that works is reported.
    Never below 11 hours of rest or above 10 hours a day: many countries forbid that."""
    def with_rule(name: str, value: Any) -> dict[str, Any]:
        return {**project, "rules": {**project["rules"], name: value}}

    rules = {name: project["rules"].get(name, unset) for name, (_kind, unset) in pj.RULES.items()}
    named = rules["shifts_follow_need"]  # the owner named every shift, so their length is no rule
    for hours in () if named else range(int(rules["longest_shift"]) + 1, 11):
        yield "length", f"shifts of up to {hours} hours (now {rules['longest_shift']:g})", with_rule("longest_shift", hours)
    if rules["shortest_shift"] > 2 and not named:
        yield "1", f"shifts from 2 hours on (now {rules['shortest_shift']:g})", with_rule("shortest_shift", 2)
    if rules["rest_hours"] > 11:
        yield "2", f"11 hours of rest between shifts (now {rules['rest_hours']:g})", with_rule("rest_hours", 11)
    if rules["days_in_a_row"] is not None and rules["days_in_a_row"] < 6:
        yield "3", f"up to 6 days in a row (now {rules['days_in_a_row']})", with_rule("days_in_a_row", 6)
    if (rules["free_days_a_week"] or 0) > 1:
        yield "4", f"1 free day a week (now {rules['free_days_a_week']})", with_rule("free_days_a_week", 1)
    if rules["most_weekend_days"] is not None:
        yield "5", "no limit on weekend days", with_rule("most_weekend_days", None)
    if rules["beginner_needs_expert"]:
        yield "6", "beginners without an expert beside them", with_rule("beginner_needs_expert", False)
    if any(person["hours"] for person in project["people"]):
        more = [{**p, "hours": p["hours"] + 5 if p["hours"] else p["hours"]} for p in project["people"]]
        yield "7", f"up to 5 hours more for everybody per {rules['hours_per']}", {**project, "people": more}
    helper = {"name": "One more person", "hours": 40 if rules["hours_per"] == "week" else None, "shifts": None, "level": "normal",
              "week": dict.fromkeys(words.DAYS, "00:00-24:00"), "dates": {}}
    jobs = [{**job, "who": [*job["who"], helper["name"]] if job["who"] else []} for job in project["jobs"]]
    yield "8", "one more person who can work at any time and do every job", {**project, "people": [*project["people"], helper], "jobs": jobs}


# ---------------------------------------------------------------- a change to a schedule

def change(project: dict[str, Any], work: Path, grid: int) -> dict[str, Any] | None:
    """The smallest change that makes the current schedule fit the new facts; None when the whole
    schedule has to be made again (a rule changed, or a small change would leave more open)."""
    for more_at_once in (False, True) if _may_overlap(project) else (False,):
        if changed := _change(project, pl.build(project, grid, more_at_once), work):
            return changed
    return None


def _change(project: dict[str, Any], payload: dict[str, Any], work: Path) -> dict[str, Any] | None:
    names = {p["name"] for p in payload["persons"]}
    jobs = {p["name"] for p in payload["positions"]}
    before = pl.for_solver(project, project["schedule"])
    kept: dict[str, Any] = {}
    asked = []
    for person, days in before.items():
        if person not in names:
            continue
        for day, pieces in days.items():
            good = [piece for piece in pieces if piece["position"] in jobs]
            kept.setdefault(person, {})[day] = good
            asked += [_request(person, day, piece) for piece in good if not _still_fits(payload, person, day, piece)]
    kept = {person: {day: pieces for day, pieces in days.items() if pieces} for person, days in kept.items()}
    around = sorted({(words.date_of(o["date"]) - words.date_of(project["period"]["start"])).days + 1
                     for o in open_shifts(payload, kept)})
    if not asked and not around:
        return _finished(project, payload, before, kept, None)
    with (work / "change.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        found = repair.repair_schedule(_with_kept_hours(payload, kept), kept, asked, alternatives=1, max_helpers=None,
                                       max_radius_days=pj.MOST_DAYS, around_days=None if asked else around,
                                       baseline_uncovered_hours=_hours(open_shifts(payload, before)), verify=verifier.verify_solution)
    option = next((o for o in found.get("alternatives") or [] if o["preserved_shifts"] == 0), None)
    return _finished(project, payload, before, option["result"]["schedule"], option["result"]) if option else None


def _with_kept_hours(payload: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
    """The owner may have accepted a week with too many hours. The repair starts from that schedule, so
    nobody's week is limited to less than it has. `_finished` still counts against the real limits."""
    raised = copy.deepcopy(payload)
    for person in raised["persons"]:
        own = {int(day): sum(end - start for start, end in (words.span_of(p["time"]) for p in pieces)) / 60
               for day, pieces in kept.get(person["name"], {}).items()}
        for week in person.get("weekHours") or []:
            week["hours"] = max(week["hours"], sum(hours for day, hours in own.items() if week["from"] <= day <= week["to"]))
    return raised


def _finished(project: dict[str, Any], payload: dict[str, Any], before: dict[str, Any], after: dict[str, Any],
              result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Checked against the NEW facts, from the whole schedule and not from the changed part."""
    open_now = open_shifts(payload, after)
    if _hours(open_now) > _hours(open_shifts(payload, before)):
        return None  # a new schedule may do better
    checked = {**(result or {"status": "feasible"}), "schedule": after, "slack_mode": "protect_workers" if open_now else "none"}
    choice = _choice(project, payload, "changed", checked)
    if choice is None or set(choice["gives_up"]) - {"demand"}:
        return None
    return {**choice, "changes": changes(before, after), "payload": payload}


def _request(person: str, day: str, piece: dict[str, str]) -> dict[str, Any]:
    start, end = piece["time"].split("-")
    return {"person": person, "day": int(day), "from": start, "to": end}


def _still_fits(payload: dict[str, Any], person: str, day: str, piece: dict[str, str]) -> bool:
    row = next(p for p in payload["persons"] if p["name"] == person)["monthAvailability"].get(day) or {}
    allowed = next(p for p in payload["positions"] if p["name"] == piece["position"])["allowedPersons"]
    if row.get("status") != "Arbeiten" or person not in allowed:
        return False
    start, end = words.span_of(piece["time"])
    free_from, free_to = words.span_of(f'{row["from"]}-{row["to"]}')
    return free_from <= start and end <= free_to


def changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    def pieces(table: dict[str, Any]) -> set[tuple[int, str, str, str]]:
        return {(int(day), person, piece["time"], piece["position"])
                for person, days in table.items() for day, own in days.items() for piece in own}

    old, new = pieces(before), pieces(after)
    return [f"{'-' if shift in old else '+'}{shift[0]}|{shift[1]}|{shift[2]}|{shift[3]}" for shift in sorted(old ^ new)]


# ---------------------------------------------------------------- what is open, who works how much

def open_shifts(payload: dict[str, Any], schedule: dict[str, Any]) -> list[dict[str, Any]]:
    """Stretches with fewer people than needed. Counted on the clock: a night covers the next morning."""
    grid = payload["timeSlotMinutes"]
    there: dict[tuple[str, int], int] = {}
    for days in schedule.values():
        for day, pieces in days.items():
            for piece in pieces:
                start, end = words.span_of(piece["time"])
                for minute in range(start, end, grid):
                    key = (piece["position"], (int(day) - 1) * 1440 + minute)
                    there[key] = there.get(key, 0) + 1
    out = []
    pools = [(p["name"], [p["name"]], p["monthDays"]) for p in payload["positions"]]
    pools += [(g["name"], g["positions"], g["monthDays"]) for g in payload.get("demandGroups") or []]
    first = words.date_of(payload["startDate"])
    for name, members, month in pools:
        lacking: dict[int, int] = {}
        for day, needs in month.items():
            for need in needs:
                start, end = words.span_of(f'{need["from"]}-{need["to"]}')
                for minute in range(start, end, grid):
                    at = (int(day) - 1) * 1440 + minute
                    gap = need["minPersons"] - sum(there.get((job, at), 0) for job in members)
                    if gap > 0:
                        lacking[at] = max(gap, lacking.get(at, 0))
        for at in sorted(lacking):
            last = out[-1] if out else None
            if last and last["job"] == name and last["until"] == at and last["people"] == lacking[at] and at % 1440:
                last["until"] = at + grid
            else:
                out.append({"job": name, "since": at, "until": at + grid, "people": lacking[at]})
    for stretch in out:
        since, until = stretch.pop("since"), stretch.pop("until")
        stretch["date"] = (first + dt.timedelta(days=since // 1440)).isoformat()
        stretch["from"], stretch["to"] = words.clock(since % 1440), words.clock((until - 1) % 1440 + 1)
        stretch["hours"] = (until - since) / 60
    return sorted(out, key=lambda o: (o["date"], o["from"], o["job"]))


def _hours(stretches: list[dict[str, Any]]) -> float:
    return sum(stretch["people"] * stretch["hours"] for stretch in stretches)


def keep(project: dict[str, Any], choice: dict[str, Any]) -> None:
    """The chosen schedule becomes the project's."""
    project["schedule"] = {**project["period"], "inputs": pj.inputs_mark(project), "name": choice["id"],
                           "gives_up": {name: len(found) for name, found in choice["gives_up"].items()},
                           "shifts": pl.shifts_of(choice["result"]["schedule"], project["period"]["start"], pl.split_shifts(project)[1])}


def long_runs(project: dict[str, Any], schedule: dict[str, Any]) -> list[tuple[str, dt.date, dt.date]]:
    """(person, first day, last day) of every stretch of more than six working days, if the owner set no limit."""
    if project["rules"].get("days_in_a_row") is not None:
        return []
    start = words.date_of(project["period"]["start"])
    out = []
    for person, days in sorted(schedule.items()):
        worked = sorted(int(day) for day, pieces in days.items() if pieces)
        first = None
        for day in worked:
            first = day if first is None else first
            if day + 1 not in worked:
                if day - first >= 6:
                    out.append((person, start + dt.timedelta(days=first - 1), start + dt.timedelta(days=day - 1)))
                first = None
    return out


def report(project: dict[str, Any], choice: dict[str, Any], payload: dict[str, Any]) -> str:
    schedule = choice["result"]["schedule"]
    names = pl.split_shifts(project)[1]
    open_now = open_shifts(payload, schedule)
    lines = [f'{sum(len(p) for d in schedule.values() for p in d.values())} shifts, {choice["hours"]:g} hours.']
    lines.append("Every shift is staffed." if not open_now else f'OPEN: {choice["open_hours"]:g} hours')
    lines += [f'- {words.day_text(words.date_of(o["date"]))} {o["from"]}-{o["to"]} {names.get(o["job"], o["job"])}: {o["people"]} missing{_night_of(project, o)}' for o in open_now[:20]]
    if len(open_now) > 20:
        lines.append(f"- and {len(open_now) - 20} more")
    for name, found in choice["gives_up"].items():
        if name not in ("demand", "demand_group", "weekly_hours"):
            lines += [f"GIVES UP: {GIVEN_UP.get(name, name)}", *(f"- {_with_dates(project, message)}" for message in found[:8])]
    if over := weeks_over(project, schedule):
        limits = {person["name"]: pj.hours_of(person, project) for person in project["people"]}
        lines.append("WEEKLY HOURS exceeded: " + "; ".join(
            f"{person} {hours:g} instead of {limits[person]:g} hours in the week of {monday.isoformat()}" for person, monday, hours in over[:12]))
    if runs := long_runs(project, schedule):
        lines.append("MANY DAYS IN A ROW, tell the owner (there is no limit so far): " + "; ".join(
            f"{person} {(last - first).days + 1} days from {words.day_text(first)} to {words.day_text(last)}" for person, first, last in runs))
    days = len(pj.period_days(project))
    by_week = _hours_by_week(project, schedule)
    weekly = days > 7 and project["rules"].get("hours_per", "week") == "week"
    lines += ["", f"| Person | Shifts | Hours in all {days} days | At most in all |" + (" Most in one week |" if weekly else ""),
              "|---|---|---|---|" + ("---|" if weekly else "")]
    weeks = pj.weeks_of_work(project) if project["rules"].get("hours_per", "week") == "week" else 1
    for person in project["people"]:
        own = [words.span_of(piece["time"]) for pieces in schedule.get(person["name"], {}).values() for piece in pieces]
        lines.append(f'| {person["name"]} | {len(own)} | {sum(e - s for s, e in own) / 60:g} | {round(pj.hours_of(person, project) * weeks, 2):g} |'
                     + (f' {max(by_week.get(person["name"], {}).values(), default=0):g} |' if weekly else ""))
    return "\n".join(lines)


def _with_dates(project: dict[str, Any], message: str) -> str:
    """The checker numbers the days of the period ("Service d2"); an owner needs the date."""
    first = words.date_of(project["period"]["start"])
    return re.sub(r"\bd(\d{1,2})\b", lambda day: (first + dt.timedelta(days=int(day[1]) - 1)).isoformat(), message)


def _night_of(project: dict[str, Any], stretch: dict[str, Any]) -> str:
    """01:00 on a closed Monday belongs to Sunday's evening; the date alone would look like a mistake."""
    before = words.date_of(stretch["date"]) - dt.timedelta(days=1)
    for job in project["jobs"]:
        for need in job["dates"].get(before.isoformat(), [n for n in job["need"] if pj.DAYS[before.weekday()] in n["days"]]):
            if words.span_of(f'{need["from"]}-{need["to"]}')[1] - 1440 >= words.span_of(f'00:00-{stretch["to"]}')[1]:
                return f" (the night from {pj.DAYS[before.weekday()]} {before.isoformat()})"
    return ""
