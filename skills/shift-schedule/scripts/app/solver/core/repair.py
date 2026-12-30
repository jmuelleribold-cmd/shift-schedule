"""Repair a published schedule after a change, touching as few people as possible."""
from __future__ import annotations

import copy
import time
from typing import Any, Callable

from solver.core import engine
from solver.core import flexible_pattern_formulation_solver as pf
from solver.core import meta_algorithm as ma
from solver.core import solver_utils as su

REQUEST_TYPES = ("unavailable",)
DEFAULT_ALTERNATIVES = 3
# Days on each side of a request day whose shifts may change.
DEFAULT_RADIUS_DAYS = 1
DEFAULT_MAX_RADIUS_DAYS = 4
DEFAULT_TIME_LIMIT_SECONDS = 10.0
# People besides the requester one proposal may ask to change (see REPAIR MODE).
DEFAULT_MAX_HELPERS = 3


def _minutes(value: str) -> int:
    hours, minutes = value.split(":")
    return int(hours) * 60 + int(minutes)


def apply_requests(payload: dict, requests: list[dict], baseline_schedule: dict | None = None) -> dict:
    """A copy of `payload` with every request written into the availability."""
    changed = copy.deepcopy(payload)
    persons = {person["name"]: person for person in changed.get("persons", [])}
    for request in requests:
        kind = request.get("type", "unavailable")
        if kind not in REQUEST_TYPES:
            raise ValueError(f"Unknown repair request type {kind!r}")
        person = persons.get(request.get("person"))
        if person is None:
            raise ValueError(f"Unknown person {request.get('person')!r}")
        day = int(request["day"])
        before = person.get("monthAvailability") or {}
        person["monthAvailability"] = after = su.cut_days(before, day, request.get("from"), request.get("to"))
        eve = str(day - 1)
        if eve in before and str(day) in before:
            window = su.join_availability(su.part_availability(before[eve], before[str(day)]), after[str(day)])
            if window != before[eve]:
                nights = ((baseline_schedule or {}).get(person["name"]) or {}).get(eve) or []
                end = max([_minutes(window["to"]), *(_span(piece["time"])[1] for piece in nights)])
                window = {**window, "to": f"{end // 60:02d}:{end % 60:02d}"}
            after[eve] = window
    return changed


def asked_off_check(requests: list[dict]) -> Callable[[str, int, str], bool]:
    """Is this piece (person, day, time) what somebody asked off? Everything on the
    request's day, and what the hours asked off reach after midnight."""
    days = {(request["person"], int(request["day"])) for request in requests}
    nights = [
        (request["person"], _wall_clock(int(request["day"]), f"{request['from']}-{request['to']}"))
        for request in requests if request.get("from") and request.get("to")
    ]

    def asked_off(person: str, day: int, time_range: str) -> bool:
        start, end = _wall_clock(day, time_range)
        return (person, day) in days or any(
            person == who and day * 24 * 60 <= start < gap_end and end > gap_start
            and (who, day - 1) in days for who, (gap_start, gap_end) in nights)

    return asked_off


def neighbourhood_days(requests: list[dict], num_days: int, radius: int) -> list[int]:
    days: set[int] = set()
    for request in requests:
        day = int(request["day"])
        days.update(range(max(1, day - radius), min(num_days, day + radius) + 1))
    return sorted(days)


def baseline_index(data: dict, schedule: dict) -> dict[tuple, list[tuple[str, int, str, str]]]:
    aux_types = {
        position["name"]: position.get("auxiliaryTaskType")
        for position in data.get("positions", [])
        if position.get("auxiliaryTaskType") in ("opening", "closing")
    }
    index: dict[tuple, list[tuple[str, int, str, str]]] = {}
    for person, days in (schedule or {}).items():
        for day_key, pieces in (days or {}).items():
            day = int(day_key)
            day_base = (day - 1) * pf.SLOTS_PER_DAY
            parsed = []
            for piece in pieces or []:
                start_text, end_text = piece["time"].split("-")
                start = su.parse_time_string_to_slot(start_text)
                end = su.normalize_end_slot(start, su.parse_time_string_to_slot(end_text))
                parsed.append((start, end, piece["position"], piece["time"]))
            aux_pieces = [piece for piece in parsed if piece[2] in aux_types]
            for start, end, job, span in sorted(piece for piece in parsed if piece[2] not in aux_types):
                job_key, key_start, key_end = job, start, end
                stands_for = [(person, day, span, job)]
                for i, (aux_start, aux_end, aux_job, aux_span) in enumerate(aux_pieces):
                    if aux_types[aux_job] == "opening" and aux_end == start:
                        key_start = aux_start
                    elif aux_types[aux_job] == "closing" and aux_start == end:
                        key_end = aux_end
                    else:
                        continue
                    job_key = f"{pf.AUX_COMBINED_PREFIX}{aux_job}{pf.AUX_COMBINED_SEP}{job}"
                    stands_for.append((person, day, aux_span, aux_job))
                    aux_pieces.pop(i)
                    break
                index[(person, job_key, day_base + key_start, key_end - key_start)] = stands_for
    return index


def baseline_keys(data: dict, schedule: dict) -> list[tuple]:
    """The pattern keys of a schedule (see baseline_index)."""
    return list(baseline_index(data, schedule))


def _wall_clock(day: int, time_range: str) -> tuple[int, int]:
    """(start, end) in minutes on the wall clock: 25:00-31:00 on day 1 is the same
    shift as 01:00-07:00 on day 2, whichever of the two days it is booked on."""
    start, end = _span(time_range)
    return day * 24 * 60 + start, day * 24 * 60 + end


def _pieces(schedule: dict, person: str) -> set[tuple[int, str, str]]:
    return {
        (int(day), piece["time"], piece["position"])
        for day, pieces in (schedule.get(person) or {}).items()
        for piece in pieces or []
    }


def schedule_diff(baseline: dict, schedule: dict,
                  keep: set[tuple[str, int, str, str]] = frozenset()) -> dict[str, dict[str, list[dict]]]:
    """Per person whose shifts differ: the pieces removed and the pieces added.
    A baseline piece in `keep` (person, day, time, position) never counts as
    removed — see repair_schedule's preserved shifts."""
    changes = {}
    for person in sorted(set(baseline) | set(schedule)):
        before, after = (
            {(*_wall_clock(day, span), job): (day, span, job) for day, span, job in _pieces(source, person)}
            for source in (baseline, schedule)
        )
        removed = {before[key] for key in before.keys() - after.keys() if (person, *before[key]) not in keep}
        added = {after[key] for key in after.keys() - before.keys()}
        if removed or added:
            changes[person] = {
                side: [{"day": day, "time": span, "job": job} for day, span, job in sorted(pieces)]
                for side, pieces in (("removed", removed), ("added", added))
            }
    return changes


def person_shifts(schedule: dict, person: str) -> list[dict]:
    """One person's pieces as sorted {day, time, job} rows (the diff's shape)."""
    return [{"day": day, "time": span, "job": job} for day, span, job in sorted(_pieces(schedule, person))]


def _span(time_range: str) -> tuple[int, int]:
    start, end = (_minutes(part) for part in time_range.split("-"))
    return start, end if end > start else end + 24 * 60


def classify(changes: dict, requesters: list[str], uncovered_hours: float) -> str:
    """cover | shift move | split cover | swap | chain | moved | uncovered | dropped"""
    helpers = [person for person in changes if person not in requesters]
    gave_up = [person for person in helpers if changes[person]["removed"]]
    requester_takes = any(changes.get(person, {}).get("added") for person in requesters)
    if not helpers:
        if requester_takes:
            return "moved"
        return "uncovered" if uncovered_hours > 0 else "dropped"
    if len(helpers) == 1 and not requester_takes:
        return "shift move" if gave_up else "cover"
    if not gave_up and not requester_takes:
        return "split cover"
    return "swap" if len(helpers) + requester_takes == 2 else "chain"


def uncovered_hours(solver_results: dict) -> float:
    slack = solver_results.get("slack_values") or {}
    slots = sum(sum(slack.get(category, {}).values()) for category in ("demand", "demand_group"))
    return round(slots * pf.HOURS_PER_SLOT, 2)


def repair_task_config(payload: dict, optimization_mode: str, time_limit: float) -> dict:
    """The demand-relaxed twin of the normal profile. A relative gap would leave
    room for needless changes (5% of a demand-dominated objective is many
    people), so it stops on an ABSOLUTE gap below half a shift change: coverage
    and the number of changes are proven, the last preference points are not."""
    base = ma.build_optimization_config(optimization_mode, payload)
    task = ("opt_repair", ma.with_strategy(base, "opt_repair", "Repair"), "result_opt_repair.json")
    _name, config, _file = ma.as_demand_relaxed_optimization_task(task, payload)
    config["time_limit_seconds"] = time_limit
    config["optimality_gap"] = 0.0
    config["absolute_gap"] = pf.REPAIR_SHIFT_CHANGE_WEIGHT / 2
    return ma.with_strategy(
        config, "repair", "Minimal-change repair",
        "Keeps the published schedule and changes as few people and shifts as possible.",
    )


def _prepare(payload: dict) -> tuple[dict, dict]:
    """The payload in the solver's preprocessed form (meta_algorithm.solve does the same)."""
    data = ma.normalize_input_payload(copy.deepcopy(payload))
    jobs, targets, max_daily, ruhzeit, paid_vacation_count = ma.preprocess_data(data)
    data.update({
        "jobs_available": jobs,
        "target_hours_per_person": targets,
        "max_daily_hours_per_person": max_daily,
        "ruhzeit_per_person": ruhzeit,
        "paid_vacation_count": paid_vacation_count,
    })
    return data, targets


def _pinned_on_the_engine(data: dict, config: dict, baseline: list[tuple]) -> dict | None:
    """The baseline as it stands, in the SCIP model's answer shape; None = ask SCIP."""
    try:
        with engine.Repairs(data, config, baseline) as opened:
            ready = opened.ready
    except engine.Refused:
        return None
    return {
        "objective_value": None if ready["hard"] else 0.0,
        "slack_values": engine.slack_values(ready["slacks"]),
        "repair": {"lost_baseline": sorted(baseline[i] for i in ready["lost"])},
    }


class _Solver:

    def __init__(self, data: dict, config: dict, baseline: list[tuple], asked_off: Callable[[tuple], bool]):
        self.data, self.config, self.baseline = data, config, baseline
        self.opened, self.lost, self.asked = None, [], []
        try:
            self.opened = engine.Repairs(data, config, baseline)
        except engine.Refused:
            return
        if self.opened.ready.get("undecided"):
            self.close()
            return
        self.lost = sorted(baseline[i] for i in self.opened.ready["lost"])
        self.asked = [[job, start, duration] for person, job, start, duration in self.lost
                      if asked_off((person, job, start, duration))]

    def close(self) -> None:
        if self.opened is not None:
            self.opened.close()
            self.opened = None

    def on_the_engine(self, spec: dict, max_open: int | None) -> dict | None:
        """The solver's results, or None when SCIP has to answer."""
        if self.opened is None:
            return None
        seconds = self.config["time_limit_seconds"]
        try:
            line = self.opened.ask(
                seconds, free_days=spec["free_days"], frozen=spec["frozen_people"], requesters=spec["requesters"],
                exclude=spec["exclude_people_sets"], max_helpers=spec.get("max_helpers"),
                give_away=spec.get("give_away"), trade=spec.get("trade"), requester_takes=spec.get("requester_takes"),
                exact_helpers=spec.get("exact_helpers"), max_open=max_open, asked=self.asked,
                person_cost=pf.REPAIR_PERSON_CHANGE_WEIGHT, shift_cost=pf.REPAIR_SHIFT_CHANGE_WEIGHT)
        except engine.Refused:
            self.close()
            return None
        if line.get("assigned") is None:
            return {"status": "infeasible"} if line["complete"] else None
        if line["hard"]:
            return None
        return {
            "status": "optimal" if line["complete"] else "timelimit",
            "objective_value": line["objective"],
            "solve_time": line["seconds"],
            "assigned_vars": [tuple(row) for row in line["assigned"]],
            "slack_values": engine.slack_values(line["slacks"]),
            "num_variables": self.opened.ready["patterns"],
            "repair": {"changed_people": line["changed"], "lost_baseline": [list(key) for key in self.lost],
                       "pinned": line["pinned"], "free_vars": line["free_vars"]},
        }

    def on_scip(self, spec: dict) -> dict:
        return pf.build_and_solve_model(data=self.data, config={**copy.deepcopy(self.config), "repair": spec})


def baseline_check(
    payload: dict,
    baseline_schedule: dict,
    *,
    optimization_mode: str = "minimize_undertime",
    time_limit: float = DEFAULT_TIME_LIMIT_SECONDS,
) -> tuple[float, list[str]]:
    open_hours, unseen, _by_day = baseline_gaps(
        payload, baseline_schedule, optimization_mode=optimization_mode, time_limit=time_limit)
    return open_hours, unseen


def baseline_gaps(
    payload: dict,
    baseline_schedule: dict,
    *,
    optimization_mode: str = "minimize_undertime",
    time_limit: float = DEFAULT_TIME_LIMIT_SECONDS,
) -> tuple[float, list[str], dict[int, float]]:
    """baseline_check, plus the open demand hours per (wall-clock) day."""
    unchanged, _targets = _prepare(payload)
    config = repair_task_config(payload, optimization_mode, time_limit)
    baseline = baseline_keys(unchanged, baseline_schedule)
    pinned = _pinned_on_the_engine(unchanged, config, baseline)
    if pinned is None:
        config["repair"] = {"baseline": baseline, "free_days": []}
        pinned = pf.build_and_solve_model(data=unchanged, config=config)
    if pinned.get("objective_value") is None:
        return 0.0, [], {}
    unseen = sorted({key[0] for key in (pinned.get("repair") or {}).get("lost_baseline", [])})
    by_day: dict[int, float] = {}
    for category in ("demand", "demand_group"):
        for (_pool, day, _slot), slots in (pinned.get("slack_values") or {}).get(category, {}).items():
            by_day[day] = round(by_day.get(day, 0.0) + slots * pf.HOURS_PER_SLOT, 2)
    return uncovered_hours(pinned), unseen, by_day


def repair_schedule(
    payload: dict,
    baseline_schedule: dict,
    requests: list[dict],
    *,
    alternatives: int = DEFAULT_ALTERNATIVES,
    radius_days: int = DEFAULT_RADIUS_DAYS,
    max_radius_days: int = DEFAULT_MAX_RADIUS_DAYS,
    max_helpers: int | None = DEFAULT_MAX_HELPERS,
    time_limit: float = DEFAULT_TIME_LIMIT_SECONDS,
    optimization_mode: str = "minimize_undertime",
    exclude_people: tuple[str, ...] = (),
    baseline_uncovered_hours: float | None = None,
    unseen_people: list[str] | None = None,
    shape: dict | None = None,
    accept: Callable[[dict], bool] | None = None,
    max_attempts: int | None = None,
    verify: Callable[[dict, dict], Any] | None = None,
    around_days: list[int] | None = None,
) -> dict:
    """Up to `alternatives` minimal-change repairs of `baseline_schedule`."""
    started = time.perf_counter()
    if not requests and not around_days:
        raise ValueError("repair_schedule needs a request or days to work around")
    centres = requests or [{"day": day} for day in around_days or []]
    changed_payload = apply_requests(payload, requests, baseline_schedule)
    data, targets = _prepare(changed_payload)
    num_days = pf.get_day_axis(data).num_days
    requesters = sorted({request["person"] for request in requests})
    asked_off = asked_off_check(requests)
    frozen = sorted({request["person"] for request in requests if not request.get("swap")}
                    | set(exclude_people))
    index = baseline_index(data, baseline_schedule)
    baseline = list(index)
    config = repair_task_config(changed_payload, optimization_mode, time_limit)

    # Whoever has a shift the model cannot represent gets no new one: the model
    # cannot see their real hours or rest.
    if baseline_uncovered_hours is None or unseen_people is None:
        measured_open, measured_unseen = baseline_check(
            payload, baseline_schedule, optimization_mode=optimization_mode, time_limit=time_limit)
        if baseline_uncovered_hours is None:
            baseline_uncovered_hours = measured_open
        if unseen_people is None:
            unseen_people = measured_unseen
    unseen_people = sorted(unseen_people)
    frozen = sorted(set(frozen) | set(unseen_people))

    solver = _Solver(data, config, baseline,
                     lambda key: any(asked_off(*piece[:3]) and piece[0] in requesters for piece in index.get(key, ())))
    # Whoever judges the alternatives wants the shift covered: others need no search.
    max_open = None if accept is None else round(baseline_uncovered_hours / pf.HOURS_PER_SLOT)

    def solve_one(radius: int, free_days: list[int], exclude_sets: list[list[str]], rank: int) -> dict:
        spec = {
            "baseline": baseline,
            "free_days": free_days,
            "frozen_people": frozen,
            "exclude_people_sets": exclude_sets,
            "requesters": requesters,
            "max_helpers": max_helpers,
            **(shape or {}),
        }
        solve_started = time.perf_counter()
        results = solver.on_the_engine(spec, max_open)
        by_engine = results is not None
        if not by_engine:
            results = solver.on_scip(spec)
        alternative = described(radius, free_days, rank, spec, results, solve_started)
        if by_engine and not alternative.get("verification", {"passed": True})["passed"]:
            alternative = described(radius, free_days, rank, spec, solver.on_scip(spec), solve_started)
        return alternative

    def described(radius: int, free_days: list[int], rank: int, spec: dict, results: dict, solve_started: float) -> dict:
        task_config = {**copy.deepcopy(config), "repair": spec}
        wall = time.perf_counter() - solve_started
        if results.get("objective_value") is None:
            return {"status": results.get("status")}
        document = ma.process_and_save_results(
            results["status"], results["objective_value"], results["solve_time"],
            results["assigned_vars"], results["slack_values"], data, targets,
            task_config["optimization_mode"], task_config["slack_mode"], None,
            solver_metrics=ma.extract_solver_metrics(results), config=task_config,
        )
        preserved = {
            piece
            for key in results["repair"]["lost_baseline"]
            for piece in index.get(tuple(key), ())
            if not asked_off(*piece[:3])
        }
        changes = schedule_diff(baseline_schedule, document["schedule"], keep=preserved)
        uncovered = uncovered_hours(results)
        document["unchanged_people"] = [p["name"] for p in data["persons"] if p["name"] not in changes]
        alternative = {
            "rank": rank,
            "neighbourhood": {"radius_days": radius, "days": [free_days[0], free_days[-1]]},
            "kind": classify(changes, requesters, uncovered - baseline_uncovered_hours),
            "helpers": sorted(person for person in changes if person not in requesters),
            "model_helpers": [p for p in results["repair"]["changed_people"] if p not in requesters],
            "changes": changes,
            # What the changed people had before: applying is safe while these
            # are still exactly their shifts (every worker rule is per person).
            "baseline_of_changed": {person: person_shifts(baseline_schedule, person) for person in changes},
            "preserved_shifts": len(preserved),
            "changed_shifts": sum(len(c["removed"]) + len(c["added"]) for c in changes.values()),
            "uncovered_hours": uncovered,
            "covers_request": uncovered <= baseline_uncovered_hours + 1e-6,
            "status": results["status"],
            "timing": {
                "solve_seconds": round(wall, 3),
                "scip_seconds": round(results.get("solve_time") or 0.0, 3),
            },
            "model": {
                "variables": results.get("num_variables"),
                "free_variables": results["repair"]["free_vars"],
                "pinned_shifts": results["repair"]["pinned"],
                "lost_baseline_shifts": results["repair"]["lost_baseline"],
            },
            "result": document,
        }
        if verify is not None:
            verify_started = time.perf_counter()
            report = verify(changed_payload, document)
            alternative["timing"]["verify_seconds"] = round(time.perf_counter() - verify_started, 3)
            alternative["verification"] = {
                "passed": not report.hard_violations,
                "hard": [v.message for v in report.hard_violations],
                "expected": len(report.expected_violations),
            }
        return alternative

    try:
        # 1. Widen the neighbourhood while the best repair leaves the request uncovered.
        radius = max(0, radius_days)
        pass_bests = []
        passes = []
        while True:
            free_days = neighbourhood_days(centres, num_days, radius)
            best = solve_one(radius, free_days, [], 1)
            if "kind" in best:
                passes.append({"radius_days": radius, "days": len(free_days),
                               "uncovered_hours": best["uncovered_hours"],
                               "covers_request": best["covers_request"]})
                pass_bests.append((radius, free_days, best))
            elif shape is None:
                raise RuntimeError(f"repair found no schedule at radius {radius}: {best}")
            else:
                passes.append({"radius_days": radius, "days": len(free_days), "status": best.get("status")})
            wider = min(max_radius_days, max(1, radius * 2))
            if best.get("covers_request") or len(free_days) >= num_days or wider <= radius:
                break
            radius = wider

        out: list[dict] = []
        stop_reason = "alternatives_reached"
        if not pass_bests:
            stop_reason = "no_option_of_this_shape"
        else:
            # 2. More alternatives in the narrowest best-covering neighbourhood, each
            # with other helpers.
            radius, free_days, best = min(pass_bests, key=lambda p: (p[2]["uncovered_hours"], p[0]))
            exclude_sets: list[list[str]] = []
            attempts, limit = 1, max_attempts or alternatives * 3
            candidate = best
            while True:
                if accept is None or accept(candidate):
                    candidate["rank"] = len(out) + 1
                    out.append(candidate)
                if len(out) >= alternatives:
                    break
                if not candidate["model_helpers"]:
                    # Nobody else changes (the shift is dropped or left open): any other
                    # alternative would bring someone in for no coverage gain.
                    stop_reason = "no_helpers"
                    break
                if attempts >= limit:
                    stop_reason = "attempts_used"
                    break
                exclude_sets.append(candidate["model_helpers"])
                candidate = solve_one(radius, free_days, exclude_sets, len(out) + 1)
                attempts += 1
                if "kind" not in candidate:
                    stop_reason = f"no_further_alternative ({candidate.get('status')})"
                    break

            # 3. Other passes' best repairs that trade coverage for fewer helpers
            # (an unshaped repair only: a search wants covering options).
            for _radius, _days, other in pass_bests if accept is None else ():
                if other is best or any(other["changes"] == alt["changes"] for alt in out):
                    continue
                dominated = any(
                    alt["uncovered_hours"] <= other["uncovered_hours"]
                    and len(alt["helpers"]) <= len(other["helpers"])
                    for alt in out
                )
                if not dominated:
                    other["rank"] = len(out) + 1
                    out.append(other)
    finally:
        solver.close()

    return {
        "requests": requests,
        "requesters": requesters,
        "passes": passes,
        "free_days": free_days,
        "baseline_shifts": len(baseline),
        "baseline_uncovered_hours": baseline_uncovered_hours,
        "unseen_people": unseen_people,
        "alternatives": out,
        "stop_reason": stop_reason,
        "payload": changed_payload,
        "total_seconds": round(time.perf_counter() - started, 3),
    }
