"""The setup questions, and the code and link that carry their answers to the website.

decision_tree.json is the website's own question file. The code holds one letter per question in
the file's "codeOrder", which stays the same when the questions change their order,
so no name, file or key fits into it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .words import InputError

TREE = json.loads((Path(__file__).resolve().parents[2] / "assets" / "decision_tree.json").read_text(encoding="utf-8"))
WEBSITE = "https://jakes-scheduler.duckdns.org"
FIELDS = [field for step in TREE["steps"] for field in step["fields"]]
CODE_ORDER = TREE["codeOrder"]
LANGUAGES = [option["id"] for option in TREE["fields"]["language"]["options"]]


def options(field: str) -> list[dict]:
    return TREE["fields"][field]["options"]


def checked(answers: dict) -> dict:
    for field, answer in answers.items():
        if field not in FIELDS:
            raise InputError(f'There is no question "{field}". The questions are: {", ".join(FIELDS)}.')
        if answer not in [option["id"] for option in options(field)]:
            raise InputError(f'"{answer}" is no answer to "{field}". Possible: '
                             f'{", ".join(option["id"] for option in options(field))}.')
    return answers


def default_of(field: str, language: str = "") -> str:
    """The answer marked as default. The website starts in the language the owner speaks here."""
    return language if field == "language" and language in LANGUAGES else TREE["fields"][field]["default"]


def with_defaults(answers: dict, language: str = "") -> dict:
    return {field: answers.get(field) or default_of(field, language) for field in FIELDS}


def code_of(answers: dict) -> str:
    checked(answers)
    letters = [next((o["code"] for o in options(field) if o["id"] == answers.get(field)), "0") for field in CODE_ORDER]
    return f'{TREE["prefix"]}{TREE["version"]}-{"".join(letters)}'


def read_code(text: str) -> dict:
    """The valid answers in a code or link; what is damaged or unknown is simply open."""
    match = re.search(r"SETUP\d{1,3}-([A-Z0-9]{1,40})", text[:2000].upper())
    answers = {}
    for field, letter in zip(CODE_ORDER, match[1] if match else "", strict=False):
        found = next((o["id"] for o in options(field) if o["code"] == letter), None)
        if found:
            answers[field] = found
    return answers


def link_of(answers: dict) -> str:
    return f"{WEBSITE}/#setup={code_of(answers)}"


def next_step(answers: dict) -> tuple[int, dict] | None:
    """The first step with an open question and its number; None when all are answered."""
    for number, step in enumerate(TREE["steps"], start=1):
        if any(field not in answers for field in step["fields"]):
            return number, step
    return None


def interview_text(answers: dict, language: str) -> str:
    checked(answers)
    language = language if language in LANGUAGES else "en"
    step = next_step(answers)
    if step is None:
        chosen = [f'- {_step_title(field, language)}: {_answer_title(field, answers[field], language)}' for field in FIELDS]
        return "\n".join(["ALL ANSWERED", *chosen, f"Link: {link_of(answers)}", f"Setup code: {code_of(answers)}"])
    number, question = step
    lines = [f'QUESTION {number} of {len(TREE["steps"])}: {question["title"][language]}']
    for field in question["fields"]:
        if field in answers:
            continue
        lines.append(f'{field}: {TREE["fields"][field].get("title", question["title"])[language]}')
        for option in options(field):
            default = " (default)" if option["id"] == default_of(field, language) else ""
            text = option.get("text", {}).get(language, "")
            lines.append(f'  - {option["id"]}: {option["title"][language]}{default}{" - " + text if text else ""}')
    lines.append(f'Also offer: {TREE["words"]["defaults"][language]}')
    return "\n".join(lines)


def _step_title(field: str, language: str) -> str:
    step = next(s for s in TREE["steps"] if field in s["fields"])
    return TREE["fields"][field].get("title", step["title"])[language]


def _answer_title(field: str, answer: str, language: str) -> str:
    return next(o["title"][language] for o in options(field) if o["id"] == answer)
