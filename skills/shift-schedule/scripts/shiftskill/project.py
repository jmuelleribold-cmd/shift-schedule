"""The project file: everything one business needs for its schedules, in one readable JSON file.

    period  {"start": "2027-01-04", "end": "2027-01-31"}
    people  [{"name", "hours", "shifts": [min, max], "level", "week": {"Mon": "08:00-16:00"},
              "dates": {"2027-01-05": "off"}, "likes": {"jobs": [], "people": []}}]
    jobs    [{"name", "need": [{"days", "from", "to", "people", "max"}], "dates": {date: [need]},
              "who": [names], "kind": "opening" | "closing", "unpopular": true}]
    rules   see RULES
    fixed   [{"person", "date", "from", "to", "job"}]
    shared  [{"name", "jobs": [...], "need": [...]}]   people in total over several jobs
    ratios  [{"left": job, "op": ">=", "right": job, "plus": 0}]
    schedule  the current schedule (written by `solve`, never by hand)
    earlier   schedules of earlier periods; the next one respects their last shifts

`merge` is the only way in for typed facts. It refuses what it does not know instead of ignoring
it, and it changes nothing when one part is wrong.
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from . import words
from .words import DAYS, InputError

VERSION = 1
MOST_DAYS = 34
EVERYBODY = "*"  # as a name in `people`: all who are already there
LEVELS = {"beginner": "beginner", "normal": None, "expert": "expert"}
# name -> (what it is, the value without an entry)
RULES: dict[str, tuple[type, Any]] = {
    "shortest_shift": (float, 3),
    "longest_shift": (float, 8),
    "rest_hours": (float, 11),
    "days_in_a_row": (int, None),
    "free_days_a_week": (int, None),
    "most_weekend_days": (int, None),
    "beginner_needs_expert": (bool, False),
    "shifts_follow_need": (bool, False),
    "hours_per": (str, "week"),
    "usual_hours": (float, 40),  # the most a week for people whose hours nobody gave
    "fill_hours": (bool, False),  # everybody should reach their hours, also with more people than needed
}
PARTS = {"title", "language", "period", "people", "jobs", "rules", "fixed", "shared", "ratios", "remove", "rename"}
PERSON = {"name", "hours", "shifts", "level", "week", "dates", "likes"}
JOB = {"name", "need", "dates", "who", "kind", "unpopular"}
NEED = {"days", "from", "to", "people", "max"}


def empty() -> dict[str, Any]:
    return {"version": VERSION, "title": "", "language": "en", "period": None, "people": [], "jobs": [], "rules": {},
            "fixed": [], "shared": [], "ratios": [], "schedule": None, "earlier": []}


def load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as error:
        raise InputError(f"{path} cannot be read: {error}. The copy from before is {path.with_suffix('.before.json')}.") from None
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise InputError(f"{path} is no project file of this skill, or one of another version.")
    return {**empty(), **data}


def save(path: Path, project: dict[str, Any]) -> None:
    """Written beside the file and then swapped in: a crash never leaves half a file."""
    if path.is_file():
        shutil.copyfile(path, path.with_suffix(".before.json"))
    beside = path.with_suffix(".writing.json")
    beside.write_text(json.dumps(project, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(beside, path)


def inputs_mark(project: dict[str, Any]) -> str:
    """Changes when anything the schedule depends on changes."""
    facts = {key: project[key] for key in ("period", "people", "jobs", "rules", "fixed", "shared", "ratios")}
    return hashlib.sha256(json.dumps(facts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- typed facts

def merge(project: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """A copy of the project with the facts in it. Raises InputError and changes nothing."""
    out = copy.deepcopy(project)
    _known(facts, PARTS, "the input")
    if "title" in facts:
        out["title"] = str(facts["title"])
    if "language" in facts:
        if facts["language"] not in ("en", "de", "fr", "es"):
            raise InputError("language is en, de, fr or es (of the Excel and PDF files).")
        out["language"] = facts["language"]
    if "period" in facts:
        _set_period(out, facts["period"])
    _rename(out, facts.get("rename") or {})
    _remove(out, facts.get("remove") or {})
    for entry in facts.get("jobs") or []:
        _put_job(out, entry)
    for entry in facts.get("people") or []:
        everybody = isinstance(entry, dict) and entry.get("name") == EVERYBODY
        for name in [person["name"] for person in out["people"]] if everybody else [None]:
            _put_person(out, {**entry, "name": name} if everybody else entry)
    if "rules" in facts:
        _put_rules(out, facts["rules"])
    if "fixed" in facts:
        out["fixed"] += [_fixed(entry) for entry in facts["fixed"]]
    if "shared" in facts:
        out["shared"] = [_shared(entry) for entry in facts["shared"]]
    if "ratios" in facts:
        out["ratios"] = [_ratio(entry) for entry in facts["ratios"]]
    _check_names(out)
    return out


def _known(entry: Any, allowed: set[str], where: str) -> None:
    if not isinstance(entry, dict):
        raise InputError(f"{where} has to be a JSON object.")
    if unknown := sorted(set(entry) - allowed):
        raise InputError(f'{where} has the unknown part "{unknown[0]}". Possible: {", ".join(sorted(allowed))}.')


def _set_period(project: dict[str, Any], period: dict[str, Any]) -> None:
    _known(period, {"start", "end"}, "period")
    start, end = words.date_of(period.get("start")), words.date_of(period.get("end"))
    if not 0 <= (end - start).days < MOST_DAYS:
        raise InputError(f"A schedule covers 1 to {MOST_DAYS} days. Make a longer time in several steps.")
    new = {"start": start.isoformat(), "end": end.isoformat()}
    if project["schedule"] and project["period"] != new:
        put_away(project)
    project["period"] = new


def put_away(project: dict[str, Any]) -> None:
    """The current schedule becomes an earlier one, so the next period respects its last shifts."""
    old = project["schedule"]
    kept = [e for e in project["earlier"] if (e["start"], e["end"]) != (old["start"], old["end"])]
    project["earlier"] = [*kept, {key: old[key] for key in ("start", "end", "shifts")}]
    project["schedule"] = None


def _find(entries: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((e for e in entries if e["name"].casefold() == name.casefold()), None)


def _name(entry: dict[str, Any], what: str) -> str:
    name = " ".join(str(entry.get("name") or "").split())
    if not name:
        raise InputError(f"A {what} has no name.")
    return name


def _put_person(project: dict[str, Any], entry: dict[str, Any]) -> None:
    name = _name(entry, "person")
    _known(entry, PERSON, name)
    person = _find(project["people"], name)
    if person is None:
        person = {"name": name, "hours": None, "shifts": None, "level": "normal", "week": {}, "dates": {}}
        project["people"].append(person)
    if "hours" in entry:
        person["hours"] = _number(entry["hours"], f"The hours of {name}", 0, 400)
    if "shifts" in entry:
        person["shifts"] = _pair(entry["shifts"], name)
    if "level" in entry:
        if entry["level"] not in LEVELS:
            raise InputError(f"The level of {name} is beginner, normal or expert.")
        person["level"] = entry["level"]
    if "week" in entry:  # a new week replaces the old one
        person["week"] = _week(entry["week"], name)
    for text, value in (entry.get("dates") or {}).items():
        for day in words.dates_of(text):
            if value is None:
                person["dates"].pop(day.isoformat(), None)
            else:
                person["dates"][day.isoformat()] = _window(value)
    if "likes" in entry:
        _known(entry["likes"], {"jobs", "people"}, f"likes of {name}")
        person["likes"] = entry["likes"]


def _window(value: Any) -> str:
    return "off" if str(value).strip().lower() == "off" else words.span_text(*words.span_of(str(value)))


def _week(value: Any, name: str) -> dict[str, str]:
    if value == "always":  # only when the owner said so
        value = {"daily": "all day"}
    if not isinstance(value, dict):
        raise InputError(f'The week of {name} is like {{"Mon-Fri": "08:00-16:00", "Sat": "off"}}, or "always".')
    week: dict[str, str] = {}
    for text, window in value.items():
        for day in words.days_of(text):
            if DAYS[day] in week:
                raise InputError(f"{name} has two entries for {DAYS[day]}. There is one time a day; ask which one counts.")
            week[DAYS[day]] = _window(window)
    return {day: week[day] for day in DAYS if week.get(day, "off") != "off"}


def _number(value: Any, what: str, low: float, high: float) -> float | int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise InputError(f"{what}: {value!r} is no number from {low} to {high}.")
    return int(value) if float(value).is_integer() else value


def _pair(value: Any, name: str) -> list[int] | None:
    if value is None:
        return None
    pair = value if isinstance(value, list) else [value, value]
    if len(pair) != 2 or not all(isinstance(n, int) and 0 <= n <= 31 for n in pair) or pair[0] > pair[1]:
        raise InputError(f"The number of shifts of {name} is like [3, 5].")
    return pair


def _needs(value: Any, where: str, with_days: bool = True) -> list[dict[str, Any]]:
    out = []
    for need in value or []:
        _known(need, NEED if with_days else NEED - {"days"}, f"The need of {where}")
        if not need.get("from") or not need.get("to"):
            raise InputError(f"The need of {where} has no times. Ask for them.")
        start, end = words.span_of(f'{need["from"]}-{need["to"]}')
        people = _number(need.get("people", 1), f"People at {where}", 0, 99)
        most = _number(need.get("max"), f"The most people at {where}", 1, 99)
        if people == 0 and most is None:
            raise InputError(f"{where}: 0 people needed and no maximum says nothing.")
        if most is not None and most < people:
            raise InputError(f"{where}: at most {most} is less than the {people} needed.")
        kept: dict[str, Any] = {"from": words.clock(start), "to": words.clock(end), "people": people}
        if with_days:
            kept = {"days": [DAYS[d] for d in words.days_of(need["days"] if isinstance(need.get("days"), str)
                                                          else ",".join(need.get("days") or ["daily"]))], **kept}
        if most is not None:
            kept["max"] = most
        out.append(kept)
    return out


def _put_job(project: dict[str, Any], entry: dict[str, Any]) -> None:
    name = _name(entry, "job")
    _known(entry, JOB, name)
    job = _find(project["jobs"], name)
    if job is None:
        job = {"name": name, "need": [], "dates": {}, "who": []}
        project["jobs"].append(job)
    if "need" in entry:
        job["need"] = _needs(entry["need"], name)
    for text, value in (entry.get("dates") or {}).items():
        for day in words.dates_of(text):
            if value is None:
                job["dates"].pop(day.isoformat(), None)
            else:
                job["dates"][day.isoformat()] = [] if value == "closed" else _needs(value, name, with_days=False)
    if "who" in entry:
        job["who"] = [str(person) for person in entry["who"] or []]
    if "kind" in entry:
        if entry["kind"] not in (None, "opening", "closing"):
            raise InputError(f'The kind of {name} is "opening" or "closing" (a task beside a normal shift), or left out.')
        job["kind"] = entry["kind"]
    if "unpopular" in entry:
        job["unpopular"] = bool(entry["unpopular"])


def _put_rules(project: dict[str, Any], rules: dict[str, Any]) -> None:
    _known(rules, set(RULES), "rules")
    for name, value in rules.items():
        kind, _unset = RULES[name]
        if value is None:
            project["rules"].pop(name, None)
        elif kind is bool and isinstance(value, bool):
            project["rules"][name] = value
        elif name == "hours_per":
            if value not in ("week", "period"):
                raise InputError('hours_per is "week" or "period".')
            project["rules"][name] = value
        elif kind is not bool:
            project["rules"][name] = _number(value, name, 0, 34)
        else:
            raise InputError(f"{name} is true or false.")


def _fixed(entry: dict[str, Any]) -> dict[str, Any]:
    _known(entry, {"person", "date", "from", "to", "job"}, "A fixed shift")
    start, end = words.span_of(f'{entry.get("from")}-{entry.get("to")}')
    return {"person": str(entry.get("person")), "date": words.date_of(entry.get("date")).isoformat(),
            "from": words.clock(start), "to": words.clock(end), "job": entry.get("job")}


def _shared(entry: dict[str, Any]) -> dict[str, Any]:
    _known(entry, {"name", "jobs", "need"}, "Shared staffing")
    return {"name": _name(entry, "shared need"), "jobs": list(entry.get("jobs") or []), "need": _needs(entry.get("need"), entry["name"])}


def _ratio(entry: dict[str, Any]) -> dict[str, Any]:
    _known(entry, {"left", "op", "right", "plus"}, "A ratio")
    if entry.get("op") not in (">=", "<=", "="):
        raise InputError('A ratio is like {"left": "Service", "op": ">=", "right": "Bar"}.')
    return {"left": entry.get("left"), "op": entry["op"], "right": entry.get("right"), "plus": int(entry.get("plus") or 0)}


def _remove(project: dict[str, Any], gone: dict[str, Any]) -> None:
    _known(gone, {"people", "jobs", "fixed"}, "remove")
    for kind in ("people", "jobs"):
        for name in gone.get(kind) or []:
            entry = _find(project[kind], name)
            if entry is None:
                raise InputError(f'There is nobody and nothing called "{name}" in {kind}.')
            project[kind].remove(entry)
            for job in project["jobs"]:
                job["who"] = [person for person in job["who"] if person != entry["name"]]
            project["fixed"] = [f for f in project["fixed"] if entry["name"] not in (f["person"], f["job"])]
    if gone.get("fixed") is True:
        project["fixed"] = []


def _rename(project: dict[str, Any], names: dict[str, Any]) -> None:
    """In every place, schedules included: a renamed person keeps their shifts."""
    _known(names, {"people", "jobs"}, "rename")
    for kind in ("people", "jobs"):
        for old, new in (names.get(kind) or {}).items():
            entry = _find(project[kind], old)
            other = _find(project[kind], new)
            if entry is None or (other is not None and other is not entry):
                raise InputError(f'"{old}" cannot become "{new}": the first is unknown or the second is taken.')
            before, entry["name"] = entry["name"], new
            for job in project["jobs"]:
                job["who"] = [new if kind == "people" and p == before else p for p in job["who"]]
            for person in project["people"]:
                likes = person.get("likes") or {}
                likes[kind] = [new if n == before else n for n in likes.get(kind) or []]
                if any(likes.values()):
                    person["likes"] = likes
            for row in project["fixed"]:
                part = "person" if kind == "people" else "job"
                row[part] = new if row[part] == before else row[part]
            for group in project["shared"]:
                group["jobs"] = [new if kind == "jobs" and j == before else j for j in group["jobs"]]
            for ratio in project["ratios"]:
                for side in ("left", "right"):
                    ratio[side] = new if kind == "jobs" and ratio[side] == before else ratio[side]
            for made in [project["schedule"], *project["earlier"]]:
                for shift in (made or {}).get("shifts", []):
                    part = "person" if kind == "people" else "job"
                    shift[part] = new if shift[part] == before else shift[part]


def _check_names(project: dict[str, Any]) -> None:
    people, jobs = ({e["name"].casefold(): e["name"] for e in project[kind]} for kind in ("people", "jobs"))

    def real(name: Any, known: dict[str, str], where: str) -> str:
        found = known.get(str(name).casefold())
        if found is None:
            raise InputError(f'{where} names "{name}", who or what is not in the project. Known: {", ".join(known.values()) or "nobody"}.')
        return found

    for job in project["jobs"]:
        job["who"] = [real(person, people, job["name"]) for person in job["who"]]
    for person in project["people"]:
        if likes := person.get("likes"):
            person["likes"] = {"jobs": [real(j, jobs, person["name"]) for j in likes.get("jobs") or []],
                               "people": [real(p, people, person["name"]) for p in likes.get("people") or []]}
    for row in project["fixed"]:
        row["person"] = real(row["person"], people, "A fixed shift")
        if row["job"]:
            row["job"] = real(row["job"], jobs, "A fixed shift")
    for group in project["shared"]:
        group["jobs"] = [real(j, jobs, group["name"]) for j in group["jobs"]]
    for ratio in project["ratios"]:
        for side in ("left", "right"):
            ratio[side] = real(ratio[side], jobs, "A ratio")


# ---------------------------------------------------------------- what is there, what is missing

def period_days(project: dict[str, Any]) -> list[dt.date]:
    if not project["period"]:
        return []
    start, end = (words.date_of(project["period"][key]) for key in ("start", "end"))
    return [start + dt.timedelta(days=n) for n in range((end - start).days + 1)]


def window_on(person: dict[str, Any], day: dt.date) -> str:
    """"off" or the time somebody can work on that date."""
    return person["dates"].get(day.isoformat()) or person["week"].get(DAYS[day.weekday()], "off")


def hours_of(person: dict[str, Any], project: dict[str, Any]) -> float:
    """The most hours per week (or per period): the given ones, else the usual ones."""
    if person["hours"] is not None:
        return person["hours"]
    usual = project["rules"].get("usual_hours", RULES["usual_hours"][1])
    if project["rules"].get("hours_per") == "period":
        usual = round(usual * len(period_days(project)) / 7)
    return usual


def weeks_of_work(project: dict[str, Any]) -> float:
    """How many times the hours of a week fit into the period. Five days are a whole working week: a
    plan from Monday to Saturday allows 40 hours, not 40 * 6 / 7. Two days of a week count as 2/5."""
    days = period_days(project)
    if len(days) <= 7:
        return min(1, len(days) / 5)
    in_week = Counter(day.isocalendar()[:2] for day in days)
    return sum(min(1, count / 5) for count in in_week.values())


def missing(project: dict[str, Any]) -> list[str]:
    """What nobody said yet and the schedule needs. Never filled in without asking."""
    out = []
    if not project["period"]:
        out.append("From which day to which day is the schedule?")
    if not project["people"]:
        out.append("Who works there, and when can each person work?")
    days = period_days(project)
    unknown = [p["name"] for p in project["people"] if not p["week"] and not any(d.isoformat() in p["dates"] for d in days)
               and (days or not p["dates"])]  # without a period nobody can tell yet whether the dates are enough
    if project["people"] and unknown:
        out.append(f'When can they work: {", ".join(unknown)}? (Nobody is taken as always available without being asked.)')
    if not project["jobs"]:
        out.append("What has to be staffed: which jobs, on which days, from when to when, with how many people?")
    if empty_jobs := [j["name"] for j in project["jobs"] if not j["need"] and not any(j["dates"].values())]:
        out.append(f'When and with how many people is this staffed: {", ".join(empty_jobs)}?')
    return out


def overview(project: dict[str, Any]) -> str:
    lines = []
    if project["period"]:
        lines.append(f'Period: {project["period"]["start"]} to {project["period"]["end"]} ({len(period_days(project))} days)')
    elif dated := sorted(day for person in project["people"] for day in person["dates"]):
        lines.append(f"The single dates go from {dated[0]} to {dated[-1]}. If the owner named no other period, set that one.")
    per = project["rules"].get("hours_per", "week")
    inside = {day.isoformat() for day in period_days(project)}  # last month's holidays only confuse
    if project["people"]:
        lines += ["", f"| Person | Can work | On dates | At most hours a {per} |", "|---|---|---|---|"]
        for person in project["people"]:
            extra = [person["level"]] if person["level"] != "normal" else []
            if person["shifts"]:
                extra.append("{}-{} shifts".format(*person["shifts"]))
            hours = ", ".join([str(hours_of(person, project)), *extra])
            lines.append(f'| {person["name"]} | {_grouped(person["week"], DAYS) or "-"} | {_dates_text({day: window for day, window in person["dates"].items() if not inside or day in inside})} | {hours} |')
    if project["jobs"]:
        lines += ["", "| Job | Days | Time | People | Who |", "|---|---|---|---|---|"]
        for job in project["jobs"]:
            who = ", ".join(job["who"]) or "everybody"
            for need in job["need"]:
                lines.append(f'| {job["name"]} | {_days_text(need["days"])} | {words.spoken(need["from"] + "-" + need["to"])} | '
                             f'{_count(need)} | {who} |')
            for date, needs in sorted((day, needs) for day, needs in job["dates"].items() if not inside or day in inside):
                times = "; ".join(f'{words.spoken(n["from"] + "-" + n["to"])}: {n["people"]}' for n in needs) or "closed"
                lines.append(f'| {job["name"]} | {date} | {times} | | |')
    rules = {name: project["rules"].get(name, unset) for name, (_kind, unset) in RULES.items()}
    if rules["shifts_follow_need"]:
        rules["shortest_shift"] = rules["longest_shift"] = None  # the needs say how long a shift is
    lines += ["", "Rules: " + ", ".join(f"{name} {value}" for name, value in rules.items() if value not in (None, False))]
    if named := _look_like_shifts(project):
        lines.append(f"ARE THESE FIXED SHIFTS? {named}. If the owner named them as shifts (early, late), set the rule "
                     '{"shifts_follow_need": true}. Without it, people start and end at other times in between. '
                     'If they are no shifts, set it to false.')
    for row in project["fixed"]:
        lines.append(f'Fixed: {row["person"]} on {row["date"]} {words.spoken(row["from"] + "-" + row["to"])} {row["job"] or ""}')
    for group in project["shared"]:
        lines.append(f'Together: {" + ".join(group["jobs"])}: ' + "; ".join(
            f'{_days_text(n["days"])} {words.spoken(n["from"] + "-" + n["to"])} {n["people"]}' for n in group["need"]))
    for ratio in project["ratios"]:
        lines.append(f'Ratio: {ratio["left"]} {ratio["op"]} {ratio["right"]}{" + " + str(ratio["plus"]) if ratio["plus"] else ""}')
    if open_questions := missing(project):
        lines += ["", "STILL MISSING (ask all of it in one message):", *(f"- {question}" for question in open_questions)]
    return "\n".join(lines).strip()


def _look_like_shifts(project: dict[str, Any]) -> str:
    """Needs of a job that follow each other without a gap, each as long as a shift: "Service 09:00-15:00, 15:00-22:00"."""
    if "shifts_follow_need" in project["rules"]:
        return ""  # said already, one way or the other
    out = []
    for job in project["jobs"]:
        spans = {words.span_of(f'{need["from"]}-{need["to"]}') for need in job["need"]}
        shifts = {span for span in spans if 180 <= span[1] - span[0] <= 600}
        in_a_row = sorted(span for span in shifts if any(span[1] == other[0] or span[0] == other[1] for other in shifts))
        if in_a_row:
            out.append(f'{job["name"]} ' + ", ".join(f"{words.clock(start)}-{words.clock((end - 1) % 1440 + 1)}" for start, end in in_a_row))
    return "; ".join(out)


def _count(need: dict[str, Any]) -> str:
    return f'{need["people"]} to {need["max"]}' if need.get("max", need["people"]) != need["people"] else str(need["people"])


def _days_text(days: list[str]) -> str:
    if len(days) == 7:
        return "daily"
    numbers = [DAYS.index(day) for day in days]
    if len(days) > 2 and numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"{days[0]}-{days[-1]}"
    return ", ".join(days)


def _grouped(week: dict[str, str], order: list[str]) -> str:
    by_window: dict[str, list[str]] = {}
    for day in order:
        if day in week:
            by_window.setdefault(week[day], []).append(day)
    return "; ".join(f"{_days_text(days)} {words.spoken(window)}" for window, days in by_window.items())


def _dates_text(dates: dict[str, str]) -> str:
    """Neighbouring dates with the same time in one, so that nothing has to be cut off."""
    runs: list[list[Any]] = []
    for date, window in sorted(dates.items()):
        if runs and runs[-1][2] == window and words.date_of(date) - words.date_of(runs[-1][1]) == dt.timedelta(days=1):
            runs[-1][1] = date
        else:
            runs.append([date, date, window])
    return "; ".join((first if first == last else f"{first}..{last}") + f" {words.spoken(window)}" for first, last, window in runs) or "-"
