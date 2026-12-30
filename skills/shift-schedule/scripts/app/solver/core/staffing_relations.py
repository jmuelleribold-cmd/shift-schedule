"""Staffing relations: a per-slot linear rule between jobs' head counts."""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Iterable

from solver.core.solver_utils import LOGICAL_DAY_END_MINUTES

OPS = (">=", "<=", "=")
APPLIES_WHEN = ("always", "staffed")
STRENGTHS = ("hard", "preferred")
MAX_COEF = 99
MAX_OFFSET = 99
CLOCK_DAY_MINUTES = 24 * 60

# The relaxed-relations alternative (meta_algorithm): hard relations become
# soft there, and the result is kept only when one was actually broken.
TASK_NAME = "opt_relaxed_relations"


# Normal form

def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value == int(value):
        return int(value)
    return None


def normalize_relation(
    left: Iterable[dict] | None,
    op: Any,
    right: Iterable[dict] | None,
    offset: Any = 0,
    *,
    key: str = "job",
) -> dict | None:
    """Two owner-facing sides -> {terms: [{<key>, coef}], op, rhs}."""
    if op not in OPS:
        return None
    rhs = 0 if offset in (None, "") else _int_or_none(offset)
    if rhs is None or abs(rhs) > MAX_OFFSET:
        return None
    coefs: dict[str, int] = {}
    order: list[str] = []
    for sign, side in ((1, left), (-1, right)):
        for item in side or []:
            if not isinstance(item, dict):
                return None
            name = item.get(key)
            if not isinstance(name, str) or not name:
                return None
            raw = item.get("coef", 1)
            coef = 1 if raw in (None, "") else _int_or_none(raw)
            if coef is None or coef < 1 or coef > MAX_COEF:
                return None
            if name not in coefs:
                coefs[name] = 0
                order.append(name)
            coefs[name] += sign * coef
    terms = [{key: name, "coef": coefs[name]} for name in order if coefs[name] != 0]
    if not terms:
        return None
    return {"terms": terms, "op": op, "rhs": rhs}


def evaluate(terms: Iterable[dict], op: str, rhs: int, counts: dict[str, int],
             applies_when: str = "always", key: str = "position") -> int:
    """The shortfall of one slot: 0 when the relation holds there, else how
    many coefficient units it misses by (|lhs - rhs| on the wrong side).
    `counts` maps job -> people on it at that slot. With appliesWhen
    "staffed" a slot where nobody from the relation's jobs works is exempt."""
    terms = list(terms)
    if applies_when == "staffed" and sum(counts.get(t[key], 0) for t in terms) <= 0:
        return 0
    lhs = sum(t["coef"] * counts.get(t[key], 0) for t in terms)
    if op == ">=":
        return max(0, rhs - lhs)
    if op == "<=":
        return max(0, lhs - rhs)
    return abs(lhs - rhs)


# Scope resolution (payload monthDays)

def _parse_minutes(value: Any) -> int | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    hours, _, minutes = value.partition(":")
    if not hours.isdigit() or not minutes.isdigit() or len(minutes) != 2:
        return None
    total = int(hours) * 60 + int(minutes)
    if int(minutes) >= 60 or total > LOGICAL_DAY_END_MINUTES:
        return None
    return total


def _minutes_to_time(minutes: int) -> str:
    hours, mins = divmod(int(minutes), 60)
    return f"{hours:02d}:{mins:02d}"


def _explicit_window(window: Any, slot_minutes: int) -> tuple[int, int] | None:
    """An owner window -> (start, end) minutes on the solve grid."""
    if not isinstance(window, dict):
        return None
    start = _parse_minutes(window.get("from"))
    end = _parse_minutes(window.get("to"))
    if start is None or end is None or start >= CLOCK_DAY_MINUTES:
        return None
    if end <= start:
        end += CLOCK_DAY_MINUTES
    end = min(end, LOGICAL_DAY_END_MINUTES)
    start = -(-start // slot_minutes) * slot_minutes
    end = (end // slot_minutes) * slot_minutes
    if end <= start:
        return None
    return start, end


def _merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def _open_hours(position: dict | None, day_key: str) -> tuple[int, int] | None:
    """The span a job can be staffed on one period day = min start .. max end
    of its emitted requirement windows (exactly the span the solver generates
    shift patterns in)."""
    if not isinstance(position, dict):
        return None
    starts: list[int] = []
    ends: list[int] = []
    for req in (position.get("monthDays") or {}).get(day_key) or []:
        if not isinstance(req, dict):
            continue
        start = _parse_minutes(req.get("from"))
        end = _parse_minutes(req.get("to"))
        if start is None or end is None:
            continue
        if end <= start:
            end += CLOCK_DAY_MINUTES
        starts.append(start)
        ends.append(end)
    if not starts:
        return None
    return min(starts), max(ends)


def _iso(date: _dt.date) -> str:
    return f"{date.year:04d}-{date.month:02d}-{date.day:02d}"


def resolve_month_days(
    scope: dict | None,
    positions_by_name: dict[str, dict],
    term_positions: list[str],
    dates: list[_dt.date],
    slot_minutes: int,
) -> dict[str, list[dict]]:
    """The relation's scope for one solve window: {"<period day>": [{from, to}]}
    (every period day present, [] = not in scope that day)."""
    scope = scope if isinstance(scope, dict) else {}
    days = {d for d in (scope.get("days") or []) if isinstance(d, int) and 0 <= d <= 6}
    rule_windows = scope.get("windows") or []
    overrides = scope.get("dateOverrides") or {}
    out: dict[str, list[dict]] = {}
    for offset, date in enumerate(dates):
        day_key = str(offset + 1)
        override = overrides.get(_iso(date)) if isinstance(overrides, dict) else None
        if override is False:
            windows = None
        elif override is True:
            windows = rule_windows
        elif isinstance(override, list):
            windows = override
        else:
            windows = rule_windows if date.weekday() in days else None
        if windows is None:
            out[day_key] = []
            continue
        intervals: list[tuple[int, int]] = []
        if windows:
            for window in windows:
                aligned = _explicit_window(window, slot_minutes)
                if aligned is not None:
                    intervals.append(aligned)
        else:
            for name in term_positions:
                span = _open_hours(positions_by_name.get(name), day_key)
                if span is not None:
                    intervals.append(span)
        out[day_key] = [
            {"from": _minutes_to_time(a), "to": _minutes_to_time(b)} for a, b in _merge(intervals)
        ]
    return out


def build_payload_entries(
    relations: Iterable[dict],
    job_name_by_id: dict[str, str],
    positions: Iterable[dict],
    dates: list[_dt.date],
    slot_minutes: int,
    open_after_end: dict[str, int] | None = None,
) -> list[dict]:
    """Stored relations -> payload `staffingRelations` entries for one window."""
    positions_by_name = {
        p.get("name"): p for p in positions if isinstance(p, dict) and p.get("name")
    }
    entries: list[dict] = []
    used_names: set[str] = set()
    for relation in relations:
        if not isinstance(relation, dict) or relation.get("active") is False or relation.get("archived"):
            continue
        sides: list[list[dict]] = []
        live = True
        for side_key in ("left", "right"):
            side: list[dict] = []
            for item in relation.get(side_key) or []:
                job_id = item.get("jobId") if isinstance(item, dict) else None
                name = job_name_by_id.get(job_id) if isinstance(job_id, str) else None
                if name is None:
                    live = False
                    break
                side.append({"position": name, "coef": item.get("coef", 1)})
            sides.append(side)
        if not live:
            continue
        normal = normalize_relation(sides[0], relation.get("op"), sides[1],
                                    relation.get("offset", 0), key="position")
        if normal is None:
            continue
        term_positions = [t["position"] for t in normal["terms"]]
        month_days = resolve_month_days(relation.get("scope"), positions_by_name,
                                        term_positions, dates, slot_minutes)
        tail = _hours_after_the_end(relation.get("scope"), open_after_end or {}, term_positions, dates[-1])
        if not any(month_days.values()) and not tail:
            continue
        base = str(relation.get("name") or "").strip() or "Staffing ratio"
        name = base
        suffix = 2
        while name in used_names:
            name = f"{base} ({suffix})"
            suffix += 1
        used_names.add(name)
        applies_when = relation.get("appliesWhen")
        strength = relation.get("strength")
        entry = {
            "name": name,
            "terms": normal["terms"],
            "op": normal["op"],
            "rhs": normal["rhs"],
            "appliesWhen": applies_when if applies_when in APPLIES_WHEN else "always",
            "strength": strength if strength in STRENGTHS else "hard",
            "monthDays": month_days,
        }
        last_key = str(len(dates))
        if tail and entry["appliesWhen"] == "always" and evaluate(entry["terms"], entry["op"], entry["rhs"], {}):
            # Nobody there breaks it: those hours are an entry of their own.
            if any(month_days.values()):
                entries.append(entry)
            # Without the rule's own hours after midnight (a job may state a night of
            # its own): an hour in both entries would be judged and counted twice.
            for window in month_days[last_key]:
                tail = [
                    {"from": start, "to": end}
                    for piece in tail
                    for start, end in ((piece["from"], min(piece["to"], window["from"])),
                                       (max(piece["from"], window["to"]), piece["to"]))
                    if start < end
                ]
            if not tail:
                continue
            tail_name = f"{name} (24:00+)"
            used_names.add(tail_name)
            # `rule` = the owner's name for it, where the pre-check reports it.
            entries.append({**entry, "name": tail_name, "rule": name, "appliesWhen": "staffed",
                            "monthDays": {key: tail if key == last_key else [] for key in month_days}})
            continue
        if tail:
            entry["monthDays"] = {**month_days, last_key: _join_windows(month_days[last_key], tail)}
        entries.append(entry)
    return entries


def _hours_after_the_end(scope: dict | None, open_after_end: dict[str, int], term_positions: list[str],
                         last_date: _dt.date) -> list[dict]:
    """The window [24:00, end) of the last day for a relation without hours of its own."""
    end = max((open_after_end.get(name, 0) for name in term_positions), default=0)
    if end <= CLOCK_DAY_MINUTES:
        return []
    morning = {"monthDays": {"1": [{"from": "00:00", "to": _minutes_to_time(end - CLOCK_DAY_MINUTES)}]}}
    following = last_date + _dt.timedelta(days=1)
    override = ((scope or {}).get("dateOverrides") or {}).get(_iso(following))
    if override if isinstance(override, list) else (scope or {}).get("windows"):
        return []  # hours of its own say themselves how far they reach
    if not resolve_month_days(scope, {"job": morning}, ["job"], [following], 1)["1"]:
        return []
    return [{"from": "24:00", "to": _minutes_to_time(end)}]


def _join_windows(windows: list[dict], tail: list[dict]) -> list[dict]:
    if not windows or windows[-1]["to"] < tail[0]["from"]:
        return [*windows, *tail]
    return [*windows[:-1], {**windows[-1], "to": max(windows[-1]["to"], tail[0]["to"])}]


# Meta-algorithm helpers: the relaxed-relations alternative

def payload_relations(payload: dict) -> list[dict]:
    return [r for r in (payload.get("staffingRelations") or []) if isinstance(r, dict)] \
        if isinstance(payload, dict) else []


def can_limit_hours(relation: dict) -> bool:
    """Can this relation keep someone from working? A pure lower bound
    ("at least 2 on A+B" = all coefficients positive with >=) only ever asks
    for MORE people; a term on the limiting side (a negative coef under >=, a
    positive one under <=, anything under =) caps one job by another."""
    coefs = [t.get("coef", 0) for t in relation.get("terms") or [] if isinstance(t, dict)]
    op = relation.get("op")
    if op == "=":
        return bool(coefs)
    if op == ">=":
        return any(c < 0 for c in coefs)
    if op == "<=":
        return any(c > 0 for c in coefs)
    return False


def _hours(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", ".") or 0)
        except ValueError:
            return 0.0
    return 0.0


def should_offer_relaxed_relations(payload: dict) -> bool:
    """True when a HARD relation could be what keeps someone below target
    hours: it can cap one job by another (`can_limit_hours`) and someone with
    target hours may work one of its jobs. Otherwise bending it could not
    give anyone an hour, and the extra task is not run."""
    if not isinstance(payload, dict):
        return False
    with_target = {
        person.get("name")
        for person in payload.get("persons", []) or []
        if isinstance(person, dict) and _hours(person.get("hours", 0)) > 0
    }
    if not with_target:
        return False
    allowed_by_job = {
        p.get("name"): set(p.get("allowedPersons") or [])
        for p in payload.get("positions", []) or []
        if isinstance(p, dict)
    }
    for relation in payload_relations(payload):
        if relation.get("strength", "hard") != "hard" or not can_limit_hours(relation):
            continue
        for term in relation.get("terms") or []:
            if allowed_by_job.get(term.get("position"), set()) & with_target:
                return True
    return False


def summarize_breaches(rows: Iterable[tuple], slot_minutes: int) -> dict:
    """Solver rows -> the result's `staffing_relations` block."""
    minutes = max(1, int(slot_minutes or 15))
    by_key: dict[tuple, list[tuple[int, int]]] = {}
    breached_hours = 0.0
    for name, day, slot, shortfall in rows:
        if shortfall <= 0:
            continue
        by_key.setdefault((name, int(day)), []).append((int(slot), int(shortfall)))
        breached_hours += shortfall * minutes / 60.0
    breaches: list[dict] = []
    for (name, day), slots in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        slots.sort()
        run_start, run_short = slots[0]
        previous = run_start
        for slot, shortfall in slots[1:] + [(None, None)]:
            if slot is not None and slot == previous + 1 and shortfall == run_short:
                previous = slot
                continue
            breaches.append({
                "relation": name,
                "day": day,
                "from": _minutes_to_time(run_start * minutes),
                "to": _minutes_to_time((previous + 1) * minutes),
                "shortfall": run_short,
            })
            if slot is not None:
                run_start, run_short, previous = slot, shortfall, slot
    return {
        "mode": "relaxed",
        "breaches": breaches,
        "breached_hours": round(breached_hours, 2),
    }
