"""Runs the skill, and checks its schedules without using any of its code.

A mistake that the solver and the skill's own checker share cannot hide from `broken_facts`: it knows
only what the owner said and the finished schedule.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import schedule

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ENGINE = schedule.engine_path()
needs_engine = pytest.mark.skipif(ENGINE is None, reason="there is no fast solver for this system")


def run(skill: Path, folder: Path, *steps):
    """Each step is a command line, or facts for `set`. One process, because starting costs seconds."""
    lines = []
    for number, step in enumerate(steps):
        if isinstance(step, dict):
            (folder / f"facts{number}.json").write_text(json.dumps(step), encoding="utf-8")
            step = f"set facts{number}.json"
        lines.append(step.split())
    driver = (
        "import contextlib, io, json, sys; from pathlib import Path\n"
        f"sys.path[:0] = {[str(skill / 'scripts'), str(skill / 'scripts' / 'app')]!r}\n"
        "import schedule\nfrom shiftskill import commands\nfrom shiftskill.words import InputError\nout = []\n"
        "for line in json.loads(sys.argv[1]):\n"
        "    sys.argv = ['schedule.py', *line]; said = io.StringIO()\n"
        "    with contextlib.redirect_stdout(said):\n"
        "        try: code = commands.run(schedule.arguments(), Path('.shift-schedule'))\n"
        "        except InputError as error: code = 1; print('NOT DONE:', error)\n"
        "    out.append([code, said.getvalue()])\n"
        "Path('said.json').write_text(json.dumps(out), encoding='utf-8')\n")
    settings = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    if ENGINE:
        settings["SCHEDULING_SOLVER_RAPID_PATH"] = str(ENGINE)
    done = subprocess.run([sys.executable, "-X", "utf8", "-c", driver, json.dumps(lines)], cwd=folder, env=settings,
                          capture_output=True, text=True, encoding="utf-8", timeout=240)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads((folder / "said.json").read_text(encoding="utf-8"))


def project_in(folder: Path) -> dict:
    return json.loads((folder / "shift-schedule.json").read_text(encoding="utf-8"))


def span(start: str, end: str) -> tuple[int, int]:
    a, b = (int(t.split(":")[0]) * 60 + int(t.split(":")[1]) for t in (start, end))
    return a, b if b > a else b + 1440


def window_on(person: dict, date: dt.date) -> str:
    return person["dates"].get(date.isoformat()) or person["week"].get(DAYS[date.weekday()], "off")


def broken_facts(project: dict, open_is_fine: bool = False) -> list[str]:
    """Everything the schedule breaks of what the owner said."""
    first = dt.date.fromisoformat(project["period"]["start"])
    length = (dt.date.fromisoformat(project["period"]["end"]) - first).days + 1
    rules, wrong = project["rules"], []
    people = {p["name"]: p for p in project["people"]}
    jobs = {j["name"]: j for j in project["jobs"]}
    own: dict[str, list[tuple[int, int, str]]] = {name: [] for name in people}
    for shift in project["schedule"]["shifts"]:
        date = dt.date.fromisoformat(shift["date"])
        start, end = span(shift["from"], shift["to"])
        person = people[shift["person"]]
        window = window_on(person, date)
        free = window != "off" and span(*window.split("-"))[0] <= start and end <= span(*window.split("-"))[1]
        if end > 1440 and window == "00:00-24:00":  # always there: the night goes on in the next day's time
            free = end - 1440 <= span(*tomorrow.split("-"))[1] if (tomorrow := window_on(person, date + dt.timedelta(days=1))).startswith("00:00") else False
        if not free:
            wrong.append(f"{shift} is outside {window}")
        if jobs[shift["job"]]["who"] and shift["person"] not in jobs[shift["job"]]["who"]:
            wrong.append(f"{shift['person']} may not do {shift['job']}")
        since = (date - first).days * 1440
        own[shift["person"]].append((since + start, since + end, shift["job"]))
    for name, shifts in own.items():
        shifts.sort()
        for (_, end, _j), (start, _, _k) in itertools.pairwise(shifts):
            if start - end < rules.get("rest_hours", 11) * 60:
                wrong.append(f"{name} rests {(start - end) / 60} hours")
        for start, end, _job in shifts:
            if rules.get("shifts_follow_need"):
                if not any(span(n["from"], n["to"]) == (start % 1440, start % 1440 + end - start) for n in jobs[_job]["need"]):
                    wrong.append(f"{name} has a shift nobody named: {start % 1440} to {end - start} minutes later")
            elif not rules.get("shortest_shift", 3) * 60 <= end - start <= rules.get("longest_shift", 8) * 60:
                wrong.append(f"{name} works {(end - start) / 60} hours at once")
        most = people[name]["hours"] if people[name]["hours"] is not None else rules.get("usual_hours", 40)
        weeks: dict[int, int] = {}  # every calendar week by itself, not the average of the period
        for start, end, _ in shifts:
            week = (first.weekday() * 1440 + start) // (7 * 1440)
            weeks[week] = weeks.get(week, 0) + end - start
        if max(weeks.values(), default=0) > most * 60 + 0.01:
            wrong.append(f"{name} works more than {most} hours a week: {weeks}")
    if not open_is_fine:
        def there(minute: int, members: list[str]) -> int:
            return sum(start <= minute < end and job in members for shifts in own.values() for start, end, job in shifts)

        for number in range(length):
            date = first + dt.timedelta(days=number)
            for name, job in jobs.items():
                needs = job["dates"].get(date.isoformat(), [n for n in job["need"] if DAYS[date.weekday()] in n["days"]])
                pooled = any(name in group["jobs"] for group in project["shared"])
                for minute in sorted({m for n in needs for m in range(*span(n["from"], n["to"]), 15)}):
                    asked = sum(n["people"] for n in needs if span(n["from"], n["to"])[0] <= minute < span(n["from"], n["to"])[1])
                    found = there(number * 1440 + minute, [name])
                    if found < asked or (found > asked and not pooled and all("max" not in n for n in needs)):
                        wrong.append(f"{name} {date} minute {minute}: {found} instead of {asked}")
            for group in project["shared"]:
                for need in (n for n in group["need"] if DAYS[date.weekday()] in n["days"]):
                    for minute in range(*span(need["from"], need["to"]), 15):
                        if there(number * 1440 + minute, group["jobs"]) < need["people"]:
                            wrong.append(f"{group['name']} {date} minute {minute}")
    return wrong


CAFE = {
    "language": "de", "period": {"start": "2027-01-04", "end": "2027-01-10"},
    "jobs": [{"name": "Service", "need": [{"days": "Mon-Sat", "from": "08:00", "to": "16:00", "people": 1}]},
             {"name": "Bar", "need": [{"days": "Mon-Sat", "from": "10:00", "to": "16:00", "people": 1}], "who": ["Ben", "Cleo"]}],
    "people": [{"name": "Anna", "hours": 30, "week": {"Mon-Fri": "08:00-16:00"}}, {"name": "Ben", "hours": 40, "week": "always"},
               {"name": "Cleo", "hours": 30, "week": "always"}, {"name": "Dora", "week": {"daily": "07:00-18:00"}}],
}
