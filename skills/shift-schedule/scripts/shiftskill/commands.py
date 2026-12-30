"""What each command of schedule.py does and prints. The assistant reads these texts."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import project as pj
from . import words
from .words import InputError


NOT_STORED = "read-not-stored.txt"


def run(options: argparse.Namespace, work: Path) -> int:
    logging.disable(logging.CRITICAL)  # the app's modules log for a server
    work.mkdir(exist_ok=True)
    if options.command == "set":
        # utf-8-sig: Windows editors and PowerShell put a mark in front of the text.
        text = sys.stdin.buffer.read().decode("utf-8-sig") if options.facts == "-" else _text_of(Path(options.facts))
        try:
            facts = json.loads(text)
        except ValueError as error:
            raise InputError(f"This is no JSON: {error}") from None
        return _saved(options.project, pj.merge(pj.load(options.project), facts))
    if options.command == "show":
        project = pj.load(options.project)
        print(pj.overview(project))
        if project["schedule"]:
            print("\n" + _state(project))
        return 0
    return {"read": _read, "take": _take, "solve": _solve, "choose": _choose, "export": _export}[options.command](options, work)


def _text_of(path: Path) -> str:
    if not path.is_file():
        raise InputError(f"There is no file {path}.")
    return path.read_text(encoding="utf-8-sig")


def _saved(path: Path, project: dict[str, Any]) -> int:
    pj.save(path, project)
    print("SAVED.\n" + pj.overview(project))
    if project["schedule"] and not _is_current(project):
        print("\nThe schedule was made before this change. Run `solve` to bring it up to date.")
    return 0


def _is_current(project: dict[str, Any]) -> bool:
    schedule = project["schedule"]
    if not schedule or schedule["inputs"] != pj.inputs_mark(project):
        return False
    # Older builds saved unapproved overages as strict successes.
    from . import payload, solving
    return "weekly_hours" in schedule.get("gives_up", {}) or not solving.weeks_over(project, payload.timetable(schedule))


def _state(project: dict[str, Any]) -> str:
    schedule = project["schedule"]
    return (f'Schedule: {len(schedule["shifts"])} shifts, {schedule["start"]} to {schedule["end"]}, '
            + ("up to date." if _is_current(project) else "OLDER than the latest changes; run `solve`."))


# ---------------------------------------------------------------- files

def _reading(options: argparse.Namespace, work: Path) -> dict[str, Any] | None:
    from . import questions, reading
    result = reading.read(options.file, work, options.as_availability)
    if result is None:
        print("QUESTIONS about where things stand in the file. Read each file, write the JSON answer it asks for, "
              "then run the same command again:")
        for path in questions.still_open():
            print(f"- {path}")
    return result


def _read(options: argparse.Namespace, work: Path) -> int:
    from . import reading
    result = _reading(options, work)
    if result is None:
        return 3
    print(reading.report(result))
    if result["records"]:  # until `take`, so that `solve` can notice when that step was forgotten
        step = f'take "{options.file}" --people' + (" --as-availability" if options.as_availability else "")
        (work / NOT_STORED).write_text(step, encoding="utf-8")
        print(f"NEXT: nothing is stored yet. `{step}` stores these people and their times.")
    return 0


def _take(options: argparse.Namespace, work: Path) -> int:
    from . import reading
    if not options.people and not options.jobs:
        raise InputError("Say what to take: --people, --jobs or both.")
    result = _reading(options, work)
    if result is None:
        return 3
    facts = reading.facts(result, options.people, options.jobs)
    if not any(facts.values()):
        raise InputError("There is nothing of that kind in the file. Look at `read`.")
    # Jobs name their people, so both have to go in together or the people have to be there.
    code = _saved(options.project, pj.merge(pj.load(options.project), facts))
    if options.people:
        (work / NOT_STORED).unlink(missing_ok=True)
    return code


# ---------------------------------------------------------------- the schedule

def _solve(options: argparse.Namespace, work: Path) -> int:
    from . import payload as pl
    from . import solving
    project = pj.load(options.project)
    if (work / NOT_STORED).is_file():
        step = (work / NOT_STORED).read_text(encoding="utf-8")
        (work / NOT_STORED).unlink()  # said once: the owner may not want the file after all
        print("NOT YET. A file was read, but the people and times in it were not stored. "
              f"Run `{step}`, then `solve`. Only if the owner does not want them from this file, run `solve` again.")
        return 2
    if questions := pj.missing(project):
        print("NOT YET. Ask all of this in one message:")
        print("\n".join(f"- {question}" for question in questions))
        return 2
    before = pl.for_solver(project, project["schedule"]) if project["schedule"] else None
    if before is not None and not options.new:
        if _is_current(project):
            print("The schedule is up to date. " + _state(project))
            return 0
        if changed := solving.change(project, work, options.grid):
            solving.keep(project, changed)
            pj.save(options.project, project)
            print("CHANGED as little as possible, checked and saved.\n" + _changes_text(project, changed["changes"]))
            print(solving.report(project, changed, changed["payload"]))
            return 0
    found = solving.solve(project, work, options.grid)
    choices = found["choices"]
    if found["keeps_every_rule"]:
        best = choices[0]
        solving.keep(project, best)
        pj.save(options.project, project)
        print("SOLVED. The schedule keeps every rule, was checked and saved.")
        if before is not None and not options.new:
            print("A small change was not enough, so it was made again.\n"
                  + _changes_text(project, solving.changes(before, best["result"]["schedule"])))
        print(solving.report(project, best, found["payload"]))
        return 0
    print("NO SCHEDULE KEEPS EVERY RULE" + (" (proven)." if found["proven_impossible"] or found["conflicts"] else
                                            " that was found in the time given.") + " Nothing was saved.")
    if found["conflicts"]:
        print("Why:\n" + "\n".join(f"- {line}" for line in found["conflicts"][:12]))
    if helpful := solving.what_would_help(project, work, options.grid):
        print("\nEach of these alone would be enough to keep all the other rules (tried out):\n" + "\n".join(f"- {line}" for line in helpful))
    if not choices:
        print("There is not even one that gives something up. Ask the owner which rule or need can change.")
        return 4
    kept = {"inputs": pj.inputs_mark(project), "payload": found["payload"], "choices": choices[:4]}
    (work / "choices.json").write_text(json.dumps(kept, ensure_ascii=False), encoding="utf-8")
    print("\nPOSSIBLE SCHEDULES. Tell the owner what each gives up and let them decide, then `choose` it:")
    for choice in choices[:4]:
        gives = "; ".join(solving.GIVEN_UP.get(name, name) for name in choice["gives_up"])
        print(f'\n[{choice["id"]}] {gives}.\n{solving.report(project, choice, found["payload"])}')
    return 4


def _choose(options: argparse.Namespace, work: Path) -> int:
    from . import solving
    project = pj.load(options.project)
    path = work / "choices.json"
    kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"inputs": "", "choices": []}
    if kept["inputs"] != pj.inputs_mark(project):
        raise InputError("There are no choices for the current facts. Run `solve` first.")
    choice = next((c for c in kept["choices"] if c["id"] == options.id), None)
    if choice is None:
        raise InputError(f'Possible: {", ".join(c["id"] for c in kept["choices"])}.')
    if "weekly_hours" not in choice["gives_up"] and solving.weeks_over(project, choice["result"]["schedule"]):
        raise InputError("This older option exceeds weekly hours. Run `solve` again to review the overage.")
    solving.keep(project, choice)
    pj.save(options.project, project)
    print("SAVED.\n" + solving.report(project, choice, kept["payload"]))
    return 0


def _changes_text(project: dict[str, Any], changes: list[str]) -> str:
    if not changes:
        return "No shift changed."
    from . import payload as pl
    names = pl.split_shifts(project)[1]
    first = words.date_of(project["period"]["start"])
    lines = [f"What changed ({len(changes)} lines, - was, + is now):"]
    for change in changes[:60]:
        day, person, time, job = change[1:].split("|")
        lines.append(f"{change[0]} {words.day_text(first + dt.timedelta(days=int(day) - 1))} {person} {words.spoken(time)} {names.get(job, job)}")
    if len(changes) > 60:
        lines.append(f"and {len(changes) - 60} more")
    return "\n".join(lines)


def _export(options: argparse.Namespace, _work: Path) -> int:
    from api import schedule_export

    from . import payload as pl
    project = pj.load(options.project)
    schedule = project["schedule"]
    if not schedule:
        raise InputError("There is no schedule yet. Run `solve`.")
    if not _is_current(project):
        raise InputError("The schedule is older than the latest changes. Run `solve` first.")
    # The table is for people: jobs as the owner calls them, not split into shifts.
    as_said = {**project, "rules": {**project["rules"], "shifts_follow_need": False}}
    first = words.date_of(schedule["start"])
    word = schedule_export.SHEET_WORDS[project["language"]].title  # the file name starts with it anyway
    title = project["title"] or ""
    if title.casefold().startswith(word.casefold() + " "):
        title = title[len(word):].strip()
    period = SimpleNamespace(
        id="schedule", name=title, start_date=schedule["start"], end_date=schedule["end"], year=first.year, month=first.month,
        published=SimpleNamespace(payload_sent=pl.build(as_said), results={}, selected_result_name=None,
                                  owner_schedule=pl.timetable(schedule)))
    for name in options.formats:
        found = schedule_export.resolve_export_format(name)
        if found is None:
            raise InputError(f'"{name}" is no format. Possible: {", ".join(schedule_export.EXPORT_FORMATS)}.')
        path = options.project.resolve().parent / schedule_export.export_filename(period, found.key, project["language"])
        path.write_bytes(found.build(period, project["language"]))
        print(f"WRITTEN: {path}")
    return 0
