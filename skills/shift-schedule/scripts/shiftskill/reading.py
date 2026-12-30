"""Files, read with the app's own code. The assistant describes the layout, code copies the values."""
from __future__ import annotations

import datetime as dt
import functools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai.core import document_kind, file_intake

from . import questions, words
from .words import DAYS, InputError

BIGGEST = 20 * 1024 * 1024


class _WhenNeeded:
    """The app starts some readings ahead of time to be faster. Here each one would cost the
    assistant an answer, so it starts only when its result is used."""

    def submit(self, function: Callable[..., Any], *arguments: Any) -> _WhenNeeded:
        waiting = _WhenNeeded()
        waiting.result = functools.cache(lambda: function(*arguments))
        return waiting


file_intake._WORKERS = _WhenNeeded()


def read(path: Path, work: Path, as_availability: bool) -> dict[str, Any] | None:
    """What stands in the file, or None while questions about its layout are open."""
    if not path.is_file():
        raise InputError(f"There is no file {path}.")
    if path.stat().st_size > BIGGEST:
        raise InputError("The file is larger than 20 MB. Ask for a smaller one, for example a single month.")
    questions.start(work)
    if as_availability:  # what the headings call the file no longer matters
        questions.settled[document_kind._STATEMENT_SYSTEM] = '{"kind": null}'
    result = file_intake.read_file(path.read_bytes(), path.name, "availability" if as_availability else "")
    return None if questions.still_open() else result


def facts(result: dict[str, Any], people: bool, jobs: bool) -> dict[str, Any]:
    """The reading as input for project.merge."""
    out: dict[str, Any] = {}
    roster = result.get("roster") or {}
    if people:
        out["people"] = [_person(record) for record in result["records"] or roster.get("records") or []]
    if jobs:
        if open_times := [job["name"] for job in roster.get("jobs") or [] if any("<" in d["from"] for d in job["weekly_demand"])]:
            raise InputError(f'The file does not say when these shifts start and end: {", ".join(open_times)}. Ask, then enter the jobs with `set`.')
        out["jobs"] = [_job(job) for job in roster.get("jobs") or []]
    return out


def _person(record: dict[str, Any]) -> dict[str, Any]:
    person: dict[str, Any] = {"name": record["name"]}
    if record.get("target_hours") is not None:
        person["hours"] = record["target_hours"]
    if record.get("qualification_level"):
        person["level"] = record["qualification_level"]
    if shifts := record.get("desired_shifts"):
        person["shifts"] = [shifts["min"], shifts["max"]]
    if record.get("availabilityMode") == "custom":
        # The file lists dates, so a date it does not list is no date on which somebody can work.
        person["week"] = {}
        person["dates"] = {}
        for event in record.get("customEvents") or []:
            start, end = (dt.datetime.fromisoformat(event[key]) for key in ("start", "end"))
            midnight = dt.datetime.combine(start.date(), dt.time(), start.tzinfo)
            first, last = (int((moment - midnight).total_seconds() // 60) for moment in (start, end))
            person["dates"][start.date().isoformat()] = words.span_text(first, last)
    elif record.get("availability"):
        person["week"] = {DAYS[n]: f'{day["start"]}-{day["end"]}' for n, day in enumerate(record["availability"]) if day["enabled"]}
    return person


def _job(job: dict[str, Any]) -> dict[str, Any]:
    needs = [{"days": ",".join(block["days"]), "from": block["from"], "to": block["to"],
              "people": block["min_persons"], "max": max(1, block["max_persons"])} for block in job["weekly_demand"]]
    return {"name": job["name"], "need": needs, **({"who": job["eligible_people"]} if job.get("eligible_people") else {})}


def count_line(records: list[dict[str, Any]]) -> str:
    """Counted by code from what was copied, so the owner can notice a mistake."""
    if not records or not all(record.get("entries") for record in records):
        return ""
    total = {kind: sum(record["entries"].get(kind, 0) for record in records) for kind in ("available", "off", "empty")}
    dates = sorted(record["entries"][end] for record in records for end in ("first", "last") if record["entries"].get(end))
    span = f"{dates[0]} to {dates[-1]}: " if dates else ""
    return f'{span}{total["available"]} of {sum(total.values())} entries available, {total["off"]} off, {total["empty"]} empty'


def report(result: dict[str, Any]) -> str:
    kind = result.get("kind") or result.get("entity")
    lines = [f"KIND: {kind}" + (f' ({result["kindReasons"]})' if result.get("kindReasons") else "")]
    if result["records"]:
        lines.append(f'READ: {len(result["records"])} people. {count_line(result["records"])}')
        for record in result["records"]:
            person = _person(record)
            times = person.get("dates") or person.get("week") or {}
            some = "; ".join(f"{day} {words.spoken(window)}" for day, window in list(times.items())[:7])
            more = f" ... {len(times)} days in all" if len(times) > 7 else ""
            lines.append(f'- {person["name"]}: {some or "no times"}{more}' + (f', {person["hours"]} hours' if "hours" in person else ""))
    if roster := result.get("roster"):
        lines += _old_schedule(roster["report"])
    if text := result.get("report"):
        held, sentences, _ = text.partition("WHAT TO DO WITH IT")
        lines.append(held.strip())
        if sentences:
            lines.append("NEXT: these are sentences, so there is no layout to describe. Enter the facts in them with `set`, "
                         "check every line once more, and name each line you could not use.")
    lines += [f"NOTE: {warning}" for warning in result["warnings"]]
    return _for_the_skill("\n".join(lines))


def _old_schedule(text: str) -> list[str]:
    """What the reader counted. Its next steps are the app's; the skill has its own."""
    counted, _, steps = text.partition("NEXT STEPS")
    lines = [counted.strip(), "NEXT: `take FILE --people --jobs`. Then ask when each person can work: this file shows when "
             "they worked, not when they can. Hours worked are no wish and no limit."]
    if "min_shift_hours=" in steps:
        lines.append('For the same shifts as before set the rule {"shifts_follow_need": true}.')
    return lines


# A tool of the app's assistant -> the command that does the same here.
COMMAND_FOR = {"After the import store": "After `take` store", "import_spreadsheet": "`read`", "apply_import": "`take`", "run_solve": "`solve`",
               **dict.fromkeys(("set_availability", "set_target_hours", "set_rules", "set_planning_window", "add_people", "create_job", "update_job"), "`set`"),
               "ask_owner": "a question to the owner"}


def _for_the_skill(text: str) -> str:
    """The reader's notes speak to the app's assistant about tools that do not exist here."""
    text = text.replace(" — check and adjust them in review", "").replace("set that planning window without asking", "set that period without asking")
    text = re.sub(r"(?:with|use|through) read_spreadsheet", "in the file itself", text).replace("read_spreadsheet", "the file itself")
    return re.sub("|".join(COMMAND_FOR), lambda tool: COMMAND_FOR[tool.group(0)], text)
