"""The exact model for SCIP: one yes/no variable for every shift a person could work."""
from pyscipopt import Eventhdlr, Model, SCIP_EVENTTYPE, quicksum
from collections import defaultdict
import heapq
import math
import threading
import time

from solver.core import demand_caps
from solver.core import matrix_memo
from solver.core import solver_utils
from solver.core import speed_switches
from solver.core.solver_utils import (
    FORMER_DAY_END_MINUTES,
    LOGICAL_DAY_END_MINUTES,
    day_row_cells,
    grid,
    parse_time_string_to_slot,
    normalize_end_slot,
    parse_hours_value,
    get_weekend_days,
    get_day_axis,
    day_index_from_key,
    _parse_iso_date,
)


# ======================= CONSTANTS ===========================
# Time slot configuration.
SUPPORTED_MINUTES_PER_SLOT = {15, 30, 60}
DEFAULT_MINUTES_PER_SLOT = 15
PREFERENCE_MIN = 0  # prefer-only scale (0 = neutral .. 3 = strongly prefer)
PREFERENCE_MAX = 3

DEFAULT_MAX_SHIFT_LENGTH_HOURS = 8
LONGEST_DEMAND_BLOCK_HOURS = 16
DEFAULT_REST_TIME_HOURS = 11

# Staffing-relation slack weights per person-hour of breach (used when the
# task's penalty_weights do not name them). Relaxing a HARD relation in the
# demand-relaxed tasks: far below one empty demand slot (1e6), far above every
# soft preference. A PREFERRED relation: a moderate, bendable preference.
STAFFING_RELATION_RELAX_WEIGHT = 1000.0
STAFFING_RELATION_PREFERRED_WEIGHT = 10.0


def configure_time_slot_minutes(value=None):
    """Set the slot grid of the calling thread (15 minutes until this runs)."""
    minutes = DEFAULT_MINUTES_PER_SLOT if value in (None, "") else int(value)
    if minutes not in SUPPORTED_MINUTES_PER_SLOT:
        raise ValueError(
            f"Unsupported timeSlotMinutes={value!r}. "
            f"Expected one of {sorted(SUPPORTED_MINUTES_PER_SLOT)}."
        )

    grid.set(minutes)


def __getattr__(name):
    """`pf.SLOTS_PER_DAY` and the like: the calling thread's grid."""
    if name in ("MINUTES_PER_SLOT", "SLOTS_PER_HOUR", "SLOTS_PER_DAY", "LOGICAL_SLOTS_PER_DAY",
                "HOURS_PER_SLOT", "PREFERENCE_SLOT_COUNT"):
        return getattr(grid, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def to_global_slot(day, local_slot):
    """Global timeline slot for a 1-based period day + within-day slot."""
    return (day - 1) * grid.SLOTS_PER_DAY + local_slot


def derive_start_day(global_start):
    """Day containing a global slot. Matches the attribution day only for
    patterns starting before midnight (local slot < SLOTS_PER_DAY); use the
    `pattern_day` map for authoritative attribution."""
    return global_start // grid.SLOTS_PER_DAY + 1


def _person_day_local_patterns(pattern_vars, pattern_day):
    """Group pattern vars by person -> attribution day, in WITHIN-DAY local
    slot coordinates relative to that day (local start may exceed
    SLOTS_PER_DAY for overnight tails, exactly like the historical per-day
    formulation)."""
    grouped = defaultdict(lambda: defaultdict(list))
    for key, var in pattern_vars.items():
        person_name, job_name, global_start, duration = key
        day = pattern_day[key]
        local_start = global_start - (day - 1) * grid.SLOTS_PER_DAY
        grouped[person_name][day].append({
            'job': job_name,
            'duration': duration,
            'start': local_start,
            'end': local_start + duration,
            'var': var,
            'key': key,
        })
    return grouped


AUX_COMBINED_PREFIX = "__AUX__"
AUX_COMBINED_SEP = "||"

def is_combined_aux_var(job_name: str) -> bool:
    return job_name.startswith(AUX_COMBINED_PREFIX)

def decode_combined_aux_var(job_name: str):
    inner = job_name[len(AUX_COMBINED_PREFIX):]
    aux_part, reg_part = inner.split(AUX_COMBINED_SEP, 1)
    return aux_part, reg_part  # (aux_job_name, regular_job_name)

def _aux_window_for_day(aux_job: dict, day: int, data: dict):
    """Returns (start_slot, end_slot) or None if aux job is not active on this day."""
    day_key = get_day_axis(data).day_to_key.get(day)
    reqs = aux_job.get("monthDays", {}).get(day_key, []) if day_key else []
    if not reqs:
        return None
    starts, ends = [], []
    for req in reqs:
        s = parse_time_string_to_slot(req["from"])
        e = parse_time_string_to_slot(req["to"])
        if s is None or e is None:
            continue
        e = normalize_end_slot(s, e)
        starts.append(s)
        ends.append(e)
    return (min(starts), max(ends)) if starts else None


def _demand_boundaries(job_day_requirements):
    """Return (starts, ends) slot sets for demand-aligned shift blocks."""
    level_at, points = _demand_levels(job_day_requirements)
    starts, ends = set(), set()
    prev = 0
    for t in points:
        cur = level_at(t)
        if cur > prev:
            starts.add(t)
        elif cur < prev:
            ends.add(t)
        prev = cur
    return starts, ends


def _demand_levels(job_day_requirements):
    """(required staffing at a slot, the slots where it may change)."""
    ranges = []
    for req in job_day_requirements or []:
        s = parse_time_string_to_slot(req.get('from'))
        e = parse_time_string_to_slot(req.get('to'))
        if s is None or e is None:
            continue
        e = normalize_end_slot(s, e)
        if e <= s:
            continue
        try:
            level = int(req.get('minPersons', 1) or 0)
        except (TypeError, ValueError):
            level = 1
        ranges.append((s, e, max(0, level)))

    def level_at(slot):
        lvl = 0
        for rs, re_, rl in ranges:
            if rs <= slot < re_:
                lvl = max(lvl, rl)
        return lvl

    return level_at, sorted({r[0] for r in ranges} | {r[1] for r in ranges})


def _night_block_candidates(requirements, following_requirements, window_start, window_end):
    """(start_slot, duration) of the blocks that run over midnight although the demand
    is stated on two calendar days: staffed until 24:00 and again from 00:00 is one
    stretch on the wall clock (23:00-24:00 and 00:00-07:00 are 23:00-31:00). They
    start and end at the steps of that one stretch, up to the first pause."""
    if window_end <= grid.SLOTS_PER_DAY:
        return []
    if following_requirements is None:
        last = max((normalize_end_slot(0, parse_time_string_to_slot(req['to'])) for req in requirements), default=0)
        if last * grid.MINUTES_PER_SLOT >= LOGICAL_DAY_END_MINUTES:
            return []  # cut there, the demand does not fall
        following_requirements = [{'from': '00:00', 'to': solver_utils.slot_to_time_string(last - grid.SLOTS_PER_DAY),
                                   'minPersons': 1}]
    tonight, evening_points = _demand_levels(requirements)
    tomorrow, morning_points = _demand_levels(following_requirements)
    if tonight(grid.SLOTS_PER_DAY) or not tonight(grid.SLOTS_PER_DAY - 1) or not tomorrow(0):
        return []  # its own demand goes on after midnight, or it stops there
    starts, ends = _demand_boundaries(requirements)[0], _demand_boundaries(following_requirements)[1]
    begin = max((t for t in evening_points if t < grid.SLOTS_PER_DAY and not tonight(t - 1) and tonight(t)), default=0)
    end = min(t for t in morning_points if t > 0 and not tomorrow(t))
    return [(s, grid.SLOTS_PER_DAY + e - s) for s in sorted(starts) for e in sorted(ends)
            if max(begin, window_start) <= s < grid.SLOTS_PER_DAY and e <= end and grid.SLOTS_PER_DAY + e <= window_end]


def _demand_block_candidates(job_day_requirements, window_start, window_end,
                             extra_boundary_requirement_lists=None):
    """(start_slot, duration) blocks aligned to demand boundaries and fully
    inside the feasible window [window_start, window_end]. The shortest shift does
    not matter here; DayShapes.shapes drops what is longer than longest_demand_block."""
    starts, ends = _demand_boundaries(job_day_requirements)
    for extra in (extra_boundary_requirement_lists or []):
        extra_starts, extra_ends = _demand_boundaries(extra)
        starts |= extra_starts
        ends |= extra_ends
    candidates = []
    for s in sorted(starts):
        if s < window_start or s >= window_end:
            continue
        for e in sorted(ends):
            if e <= s or e > window_end:
                continue
            candidates.append((s, e - s))
    return candidates


def longest_demand_block(max_slots):
    """The longest shift (in slots) that may follow the demand, for a person whose
    longest shift is `max_slots`."""
    return max(LONGEST_DEMAND_BLOCK_HOURS * grid.SLOTS_PER_HOUR, max_slots)


class DayShapes:
    """Which shifts the windows of ONE day allow a person on a job, as
    (start_slot, duration) shapes in that day's slots. Pattern generation and the
    pre-check's coverage index both ask it, so they cannot disagree about who can
    work when."""

    def __init__(self, data, jobs_available):
        self.day_to_key = get_day_axis(data).day_to_key

        # When active, generate only demand-boundary-aligned shift blocks (start at a
        # demand increase, end at a demand decrease) instead of the full start×duration
        # grid.
        self.block_mode = (data.get('RulesOverview') or {}).get('Bedarfsorientierte Schichtblöcke') == 'Aktiv'

        # Demand groups (pooled cross-job demand): in block mode a member job's
        # shift boundaries must also align with the steps of every group it belongs
        # to — pooled demand can rise/fall where the job's own demand is flat.
        self.groups_by_job = defaultdict(list)
        if self.block_mode:
            for group in data.get('demandGroups', []) or []:
                if not isinstance(group, dict):
                    continue
                for member in group.get('positions', []) or []:
                    self.groups_by_job[member].append(group)

        self.pinned = defaultdict(set)
        for (p_name, pre_day, pre_job, pre_dur, pre_start) in (data.get('preassign_specific_keys') or ()):
            self.pinned[(p_name, pre_day, pre_job)].add((pre_start, pre_dur))
        for (p_name, pre_day, pre_dur, pre_start) in (data.get('preassign_flexible') or ()):
            for pre_job in jobs_available.get(p_name, []):
                self.pinned[(p_name, pre_day, pre_job['name'])].add((pre_start, pre_dur))

        # Shapes left_to_next_day already worked out for the day after.
        self._ahead = {}

    @staticmethod
    def availability(person, data):
        """{day: (start_slot, end_slot)} of the days the person can work, in the
        order of the days: of two days that allow a shift the first one seen gets it."""
        windows = {}
        for day_str, info in (person.get('monthAvailability') or {}).items():
            if not isinstance(info, dict) or info.get('status') in ("Frei", "Urlaub"):
                continue
            start_slot = parse_time_string_to_slot(info['from'])
            end_slot = parse_time_string_to_slot(info['to'])
            if start_slot is None or end_slot is None:
                continue
            end_slot = normalize_end_slot(start_slot, end_slot)
            if end_slot > start_slot:
                windows[day_index_from_key(data, day_str)] = (start_slot, end_slot)
        return dict(sorted(windows.items()))

    def left_to_next_day(self, person_name, job, day, windows, candidates, min_slots, max_slots):
        """Those of the day's `candidates` that start after midnight and are booked
        on the next day (see the class docstring)."""
        if day + 1 not in windows or windows[day][1] * grid.MINUTES_PER_SLOT <= FORMER_DAY_END_MINUTES:
            return frozenset()
        late = [shape for shape in candidates if shape[0] >= grid.SLOTS_PER_DAY]
        if not late:
            return frozenset()
        ahead = self.shapes(person_name, job, day + 1, windows[day + 1], min_slots, max_slots)
        self._ahead[(person_name, job['name'], day + 1)] = ahead
        next_day = set(ahead or ())
        return frozenset(shape for shape in late if (shape[0] - grid.SLOTS_PER_DAY, shape[1]) in next_day)

    def shapes(self, person_name, job, day, window, min_slots, max_slots):
        """The shapes `window` (the person's availability on `day`) and the job's
        hours allow; None when the job is not staffed that day."""
        p_start_slot, p_end_slot = window
        job_name = job['name']
        if (person_name, job_name, day) in self._ahead:
            return self._ahead.pop((person_name, job_name, day))
        pinned_shapes = self.pinned.get((person_name, day, job_name), ())

        # Find job operating hours for this day (keys are stringified
        # period-day indices).
        day_key = self.day_to_key.get(day)
        job_day_requirements = (job.get('monthDays', {}) or {}).get(day_key) or []

        # Determine Job Start/End (min start of reqs, max end of reqs)
        j_starts = []
        j_ends = []
        for req in job_day_requirements:
            s = parse_time_string_to_slot(req['from'])
            e = parse_time_string_to_slot(req['to'])
            if s is None or e is None:
                continue
            e = normalize_end_slot(s, e)
            j_starts.append(s)
            j_ends.append(e)

        if j_starts:
            # Feasible Window
            window_start = max(p_start_slot, min(j_starts))
            window_end = min(p_end_slot, max(j_ends))

            # Pattern Generation: the full start×duration grid, or — when the
            # "Bedarfsorientierte Schichtblöcke" rule is active — only the
            # demand-boundary-aligned blocks that fit inside the feasible window.
            if self.block_mode:
                group_day_requirements = [
                    (group.get('monthDays', {}) or {}).get(day_key) or []
                    for group in self.groups_by_job.get(job_name, [])
                ]
                candidates = _demand_block_candidates(
                    job_day_requirements, window_start, window_end,
                    extra_boundary_requirement_lists=group_day_requirements)
                next_key = self.day_to_key.get(day + 1)
                for holder in (job, *self.groups_by_job.get(job_name, ())):
                    days = holder.get('monthDays', {}) or {}
                    if next_key is None and holder is not job:
                        continue  # a group's days are never joined over midnight
                    candidates.extend(shape for shape in _night_block_candidates(
                        days.get(day_key) or [], None if next_key is None else days.get(next_key) or [],
                        window_start, window_end) if shape not in candidates)
                longest = longest_demand_block(max_slots)
                candidates = [shape for shape in candidates if shape[1] <= longest]
            else:
                candidates = []
                for duration in range(min_slots, max_slots + 1):
                    latest_possible_start = window_end - duration
                    if latest_possible_start < window_start:
                        continue
                    for start_time in range(window_start, latest_possible_start + 1):
                        candidates.append((start_time, duration))
        elif pinned_shapes:
            # The job has no operating window today: only the owner's
            # pinned shift(s) may exist for it.
            candidates = []
        else:
            return None

        for pinned_start, pinned_duration in sorted(pinned_shapes):
            fits = (p_start_slot <= pinned_start
                    and pinned_start + pinned_duration <= p_end_slot)
            if fits and (pinned_start, pinned_duration) not in candidates:
                candidates.append((pinned_start, pinned_duration))
        return candidates


def generate_patterns(model, data, jobs_available, keep=None):
    """Generate all feasible shift pattern variables for the model."""
    count = 0

    day_shapes = DayShapes(data, jobs_available)

    # Classify auxiliary jobs (these get no standalone patterns)
    aux_opening = {p["name"]: p for p in data.get("positions", [])
                   if p.get("auxiliaryTaskType") == "opening"}
    aux_closing  = {p["name"]: p for p in data.get("positions", [])
                   if p.get("auxiliaryTaskType") == "closing"}

    # Dictionary to store all pattern variables for efficient lookup
    # Key: (person_name, job_name, global_start, duration) -> Variable
    pattern_vars = {}

    # Attribution: key -> the 1-based period day the pattern belongs to (the
    # availability day it was generated for = the day the shift starts on).
    pattern_day = {}

    # Index: (job_name, global_slot) -> list of 4-tuples
    # (person_name, duration, global_start, var_key). One pool per wall-clock
    # slot — an overnight pattern covers next-morning demand automatically.
    slot_to_patterns = defaultdict(list)

    for person in data['persons']:
        person_name = person['name']

        # Shift length handling (convert to slots, input is hours)
        max_daily_hours = parse_hours_value(person['maxShiftLength'])
        min_shift_hours = parse_hours_value(person['minShiftLength'])
        max_daily_slots = int(max_daily_hours * grid.SLOTS_PER_HOUR)
        min_duration_slots = int(min_shift_hours * grid.SLOTS_PER_HOUR)

        availability = day_shapes.availability(person, data)

        # Iterate over available days
        for day, (p_start_slot, p_end_slot) in availability.items():
            # Iterate jobs (positions) allowed for this person
            for job in jobs_available[person_name]:
                job_name = job['name']

                # Aux jobs have no standalone patterns — combined vars are created below
                if job_name in aux_opening or job_name in aux_closing:
                    continue

                candidate_patterns = day_shapes.shapes(
                    person_name, job, day, (p_start_slot, p_end_slot), min_duration_slots, max_daily_slots)
                if candidate_patterns is None:
                    continue
                left_to_next_day = day_shapes.left_to_next_day(
                    person_name, job, day, availability, candidate_patterns, min_duration_slots, max_daily_slots)

                def combination_left_to_next_day(shape, shift_start, aux_job, aux_window):
                    """The same for a combined pattern (auxiliary piece + shift):
                    the next day has it only if the piece fits there as well."""
                    if shape not in left_to_next_day or shift_start < grid.SLOTS_PER_DAY:
                        return False
                    there = _aux_window_for_day(aux_job, day + 1, data)
                    first, last = availability[day + 1]
                    return (there == (aux_window[0] - grid.SLOTS_PER_DAY, aux_window[1] - grid.SLOTS_PER_DAY)
                            and first <= there[0] and there[1] <= last)

                day_base = (day - 1) * grid.SLOTS_PER_DAY

                for start_time, duration in candidate_patterns:
                    global_start = day_base + start_time
                    reg_key = (person_name, job_name, global_start, duration)

                    if (reg_key not in pattern_vars and (start_time, duration) not in left_to_next_day
                            and (keep is None or keep(reg_key, day))):
                        var_name = f"x_{person_name}_{day}_{job_name}_{duration}_{start_time}"
                        var = model.addVar(vtype="B", name=var_name)
                        pattern_vars[reg_key] = var
                        pattern_day[reg_key] = day

                        # Index by (job, global slot) — full var_key as 4th element
                        for slot in range(global_start, global_start + duration):
                            slot_to_patterns[(job_name, slot)].append(
                                (person_name, duration, global_start, reg_key)
                            )

                        count += 1

                    # --- Opening combined vars ---
                    for aux_name, aux_job in aux_opening.items():
                        if person_name not in aux_job.get("allowedPersons", []):
                            continue
                        win = _aux_window_for_day(aux_job, day, data)
                        if win is None:
                            continue
                        aux_start, aux_end = win
                        aux_dur = aux_end - aux_start
                        if aux_end != start_time:
                            continue
                        if aux_start < p_start_slot:
                            continue
                        comb_job = f"{AUX_COMBINED_PREFIX}{aux_name}{AUX_COMBINED_SEP}{job_name}"
                        comb_dur = duration + aux_dur
                        if comb_dur > max_daily_slots:
                            continue
                        comb_start = aux_start
                        comb_key = (person_name, comb_job, day_base + comb_start, comb_dur)
                        if comb_key in pattern_vars or (keep is not None and not keep(comb_key, day)):
                            continue
                        if combination_left_to_next_day((start_time, duration), comb_start, aux_job, win):
                            continue
                        comb_var = model.addVar(vtype="B",
                            name=f"x_{person_name}_{day}_{comb_job}_{comb_dur}_{comb_start}")
                        pattern_vars[comb_key] = comb_var
                        pattern_day[comb_key] = day
                        count += 1
                        for slot in range(aux_start, aux_end):
                            slot_to_patterns[(aux_name, day_base + slot)].append(
                                (person_name, comb_dur, day_base + comb_start, comb_key))
                        for slot in range(start_time, start_time + duration):
                            slot_to_patterns[(job_name, day_base + slot)].append(
                                (person_name, comb_dur, day_base + comb_start, comb_key))

                    # --- Closing combined vars ---
                    for aux_name, aux_job in aux_closing.items():
                        if person_name not in aux_job.get("allowedPersons", []):
                            continue
                        win = _aux_window_for_day(aux_job, day, data)
                        if win is None:
                            continue
                        aux_start, aux_end = win
                        aux_dur = aux_end - aux_start
                        if aux_start != start_time + duration:
                            continue
                        if aux_end > p_end_slot:
                            continue
                        comb_job = f"{AUX_COMBINED_PREFIX}{aux_name}{AUX_COMBINED_SEP}{job_name}"
                        comb_dur = duration + aux_dur
                        if comb_dur > max_daily_slots:  # see the opening branch
                            continue
                        comb_start = start_time
                        comb_key = (person_name, comb_job, day_base + comb_start, comb_dur)
                        if comb_key in pattern_vars or (keep is not None and not keep(comb_key, day)):
                            continue
                        if combination_left_to_next_day((start_time, duration), comb_start, aux_job, win):
                            continue
                        comb_var = model.addVar(vtype="B",
                            name=f"x_{person_name}_{day}_{comb_job}_{comb_dur}_{comb_start}")
                        pattern_vars[comb_key] = comb_var
                        pattern_day[comb_key] = day
                        count += 1
                        for slot in range(start_time, start_time + duration):
                            slot_to_patterns[(job_name, day_base + slot)].append(
                                (person_name, comb_dur, day_base + comb_start, comb_key))
                        for slot in range(aux_start, aux_end):
                            slot_to_patterns[(aux_name, day_base + slot)].append(
                                (person_name, comb_dur, day_base + comb_start, comb_key))

    return pattern_vars, slot_to_patterns, pattern_day, count

def pattern_covers(anf_day, anf_start, anf_duration, exp_day, exp_start, exp_duration, threshold):
    """Check if expert pattern provides sufficient coverage for anfänger pattern."""
    # Days must match
    if anf_day != exp_day:
        return False

    # Calculate time ranges (in slots)
    anf_end = anf_start + anf_duration
    exp_end = exp_start + exp_duration

    # Calculate overlap
    overlap_start = max(anf_start, exp_start)
    overlap_end = min(anf_end, exp_end)
    overlap_duration = max(0, overlap_end - overlap_start)

    # Check if overlap meets threshold
    if anf_duration == 0:
        return False
    coverage_percentage = overlap_duration / anf_duration

    return coverage_percentage >= threshold

# get_weekend_days now lives in solver_utils.py and is imported at the top of
# this module.


def _expert_coverage_index(expert_patterns, threshold):
    """Answer "which expert patterns cover this Anfänger shape?" without rescanning."""
    shapes = defaultdict(list)
    for pattern in expert_patterns:
        shapes[(pattern['start'], pattern['duration'])].append(pattern['key'])
    shape_items = list(shapes.items())
    cache = {}

    def covering_keys(anf_start, anf_duration):
        shape = (anf_start, anf_duration)
        cached = cache.get(shape)
        if cached is None:
            keys = []
            for (exp_start, exp_duration), exp_keys in shape_items:
                # Day is equal by construction (we only ever index one day), so
                # pass it for both sides and keep the shared predicate authoritative.
                if pattern_covers(0, anf_start, anf_duration, 0, exp_start, exp_duration, threshold):
                    keys.extend(exp_keys)
            cached = frozenset(keys)
            cache[shape] = cached
        return cached

    return covering_keys


def _supervision_day_index(person_day_patterns, expert_workers, overlap_threshold):
    """Lazily build (and reuse) one _expert_coverage_index per day."""
    day_indexes = {}
    former_day_end = FORMER_DAY_END_MINUTES // grid.MINUTES_PER_SLOT

    def neighbours(day, offset):
        return [
            {**pattern, 'start': pattern['start'] + offset * grid.SLOTS_PER_DAY}
            for expert_name in expert_workers
            for pattern in person_day_patterns[expert_name].get(day + offset, [])
            if offset > 0 or pattern['start'] + pattern['duration'] > former_day_end
        ]

    def index_for_day(day):
        index = day_indexes.get(day)
        if index is None:
            expert_patterns = [
                pattern
                for expert_name in expert_workers
                for pattern in person_day_patterns[expert_name].get(day, [])
            ]
            expert_patterns += neighbours(day, -1)
            own = index = _expert_coverage_index(expert_patterns, overlap_threshold)
            next_day = neighbours(day, 1)
            if next_day:
                late = _expert_coverage_index(expert_patterns + next_day, overlap_threshold)

                def index(start, duration):
                    return (late if start + duration > former_day_end else own)(start, duration)
            day_indexes[day] = index
        return index

    return index_for_day


def _supervision_coverage_groups(anfänger_patterns, covering_keys):
    """Group one Anfänger-day's patterns by their covering-expert set."""
    coverage_groups = defaultdict(list)
    for anf_pattern in anfänger_patterns:
        coverage_set = covering_keys(anf_pattern['start'], anf_pattern['duration'])
        coverage_groups[coverage_set].append(anf_pattern)
    return coverage_groups


def get_selected_special_fairness_days(data):
    """Return manually selected special fairness dates as period-day indices."""
    axis = get_day_axis(data)
    date_to_day = {date: index for index, date in enumerate(axis.dates, start=1)}
    selected_days = set()

    for raw_date in data.get('specialFairnessDates', []) or []:
        parsed = _parse_iso_date(raw_date)
        if parsed is None:
            continue
        day = date_to_day.get(parsed)
        if day is not None:
            selected_days.add(day)

    return selected_days


def get_special_fairness_days(data):
    """Return the combined fairness-day set (period-day indices): weekend days plus
    manually selected exact dates inside the planning span."""
    fairness_days = {
        day
        for pair in get_weekend_days(data)
        for day in pair
    }
    fairness_days.update(get_selected_special_fairness_days(data))

    return fairness_days


def normalize_time_preference_matrix(matrix):
    normalized = []
    row_count = len(matrix) if isinstance(matrix, list) and len(matrix) > 7 else 7
    if not isinstance(matrix, list):
        matrix = []

    def normalized_source_value(value):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            return 0
        return max(PREFERENCE_MIN, min(PREFERENCE_MAX, float(value)))

    def value_for_solver_slot(source_day, solver_slot):
        if not source_day:
            return 0
        solver_start = solver_slot * grid.MINUTES_PER_SLOT
        values = [
            normalized_source_value(raw_value)
            for raw_value in day_row_cells(source_day, solver_start, solver_start + grid.MINUTES_PER_SLOT)
        ]
        if not values:
            return 0
        return round(sum(values) / len(values))

    for day_index in range(row_count):
        source_day = matrix[day_index] if day_index < len(matrix) and isinstance(matrix[day_index], list) else []
        row = []
        for slot_index in range(grid.PREFERENCE_SLOT_COUNT):
            row.append(max(PREFERENCE_MIN, min(PREFERENCE_MAX, value_for_solver_slot(source_day, slot_index))))
        normalized.append(row)

    return normalized


normalize_time_preference_matrix = matrix_memo.remembered(
    normalize_time_preference_matrix, lambda: grid.MINUTES_PER_SLOT)


def build_time_preference_lookup(data):
    lookup = {}
    for person in data.get('persons', []):
        person_name = person.get('name')
        if not person_name:
            continue
        matrix = normalize_time_preference_matrix(person.get('timePreferences'))
        if any(value != 0 for row in matrix for value in row):
            lookup[person_name] = matrix
    return lookup


def preference_value_for_solver_slot(preference_matrix, weekday, solver_slot, day=None):
    row_index = day - 1 if day is not None and len(preference_matrix) > 7 else weekday
    if row_index < 0 or row_index >= len(preference_matrix) or solver_slot < 0 or solver_slot >= grid.PREFERENCE_SLOT_COUNT:
        return 0
    return preference_matrix[row_index][solver_slot]


def pattern_time_preference_score_from_lookup(data, preference_lookup, person_name, day, duration, start_slot):
    preference_matrix = preference_lookup.get(person_name)
    if not preference_matrix:
        return 0

    weekday = get_day_axis(data).weekday(day)

    score = 0
    for slot in range(start_slot, start_slot + duration):
        score += preference_value_for_solver_slot(preference_matrix, weekday, slot, day) * grid.HOURS_PER_SLOT
    return score


# ============================= VARIABLE FUNCTIONS ======================================

def create_consecutive_block_variables(model, person_name):
    """Create auxiliary variables for each possible starting weekday.
    block_starts[wd] = 1 if a consecutive block starts on weekday wd."""
    block_starts = {}
    for start_wd in range(7):
        block_starts[start_wd] = model.addVar(
            vtype="B",
            name=f"consec_block_{person_name}_starts_wd{start_wd}"
        )
    return block_starts

def create_weekday_off_variables(model, data):
    """Create binary variables indicating if a weekday is a free day for a person.
    weekday_is_off[(person_name, wd)] = 1 if weekday wd is OFF."""
    weekday_is_off = {}
    for person in data['persons']:
        person_name = person['name']
        for weekday in range(7):
            weekday_is_off[(person_name, weekday)] = model.addVar(
                vtype="B",
                name=f"off_{person_name}_wd{weekday}"
            )
    return weekday_is_off

def create_undertime_variables(model, person_pattern_vars, target_hours_per_person):
    """Create undertime variables for persons with target hours."""
    undertime = {}
    for person_name, patterns in person_pattern_vars.items():
        target_hours = target_hours_per_person.get(person_name, 0)

        if target_hours > 0 and patterns:
            undertime[person_name] = model.addVar(
                vtype="C", lb=0,
                name=f"undertime_{person_name}"
            )
    return undertime

def create_target_hours_slack_variables(model, data, slack_mode="none"):
    """Create slack variables for overtime if required by SLACK_MODE."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    for person in data['persons']:
        person_name = person['name']
        target_hours = parse_hours_value(person.get('hours', 0))
        if target_hours > 0:
            slack_vars[person_name] = model.addVar(
                vtype="C", lb=0,
                name=f"slack_overtime_{person_name}"
            )
    return slack_vars

def week_hours(person):
    """The most hours of single calendar weeks -> [(first day, last day, hours)]."""
    out = []
    for week in person.get('weekHours') or ():
        try:
            out.append((int(week['from']), int(week['to']), float(week['hours'])))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def add_week_hours_constraints(model, data, pattern_vars, pattern_day, slack_mode="none"):
    """Hold everybody to their hours in every single calendar week (`weekHours`)."""
    weeks = {person['name']: found for person in data['persons'] if (found := week_hours(person))}
    if not weeks:
        return {}
    worked = defaultdict(list)
    for key, var in pattern_vars.items():
        for first, last, _most in weeks.get(key[0], ()):
            if first <= pattern_day[key] <= last:
                worked[key[0], first].append(key[3] * grid.HOURS_PER_SLOT * var)
    slack = {}
    for person_name, own in weeks.items():
        for first, _last, most in own:
            terms = worked.get((person_name, first))
            if not terms:
                continue
            limit = most
            if slack_mode in ("cover_demand", "balanced"):
                slack[person_name, first] = model.addVar(
                    vtype="C", lb=0, name=f"slack_week_hours_{person_name}_{first}")
                limit = most + slack[person_name, first]
            model.addCons(quicksum(terms) <= limit, name=f"week_hours_{person_name}_{first}")
    return slack


def parse_shift_count(person):
    """A person's wanted NUMBER OF SHIFTS for this window -> (min, max) or None."""
    raw = person.get('shiftCount')
    if not isinstance(raw, dict):
        return None
    try:
        low = int(raw.get('min'))
        high = int(raw.get('max'))
    except (TypeError, ValueError):
        return None
    if low < 0 or high < 0:
        return None
    return (low, max(low, high))


def create_shift_count_slack_variables(model, data, slack_mode="none"):
    """Slack for the wanted shift COUNT, in the two directions the slack modes mean."""
    over_vars, under_vars = {}, {}
    for person in data['persons']:
        wanted = parse_shift_count(person)
        if wanted is None:
            continue
        name = person['name']
        if slack_mode in ("cover_demand", "balanced"):
            over_vars[name] = model.addVar(vtype="C", lb=0, name=f"slack_shifts_over_{name}")
        if slack_mode in ("protect_workers", "balanced") and wanted[0] > 0:
            under_vars[name] = model.addVar(vtype="C", lb=0, name=f"slack_shifts_under_{name}")
    return over_vars, under_vars


def add_shift_count_constraints(model, data, pattern_vars, over_slack, under_slack):
    """Hold each person to the number of shifts they asked for."""
    person_vars = defaultdict(list)
    for (person_name, _job, _start, _duration), var in pattern_vars.items():
        person_vars[person_name].append(var)

    count = 0
    for person in data['persons']:
        wanted = parse_shift_count(person)
        name = person['name']
        patterns = person_vars.get(name)
        if wanted is None or not patterns:
            continue
        low, high = wanted
        total = quicksum(patterns)
        over = over_slack.get(name)
        model.addCons(total <= high + over if over is not None else total <= high,
                      name=f"shift_count_max_{name}")
        if low > 0:
            under = under_slack.get(name)
            model.addCons(total >= low - under if under is not None else total >= low,
                          name=f"shift_count_min_{name}")
        count += 1
    return count


def create_free_days_slack_variables(model, data, slack_mode="none"):
    """Create slack variables for free days violations if required."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    for person in data['persons']:
        person_name = person['name']
        free_days_raw = person.get('Freie Tage pro Woche', 0)
        try:
            free_days_per_week = int(free_days_raw)
        except (ValueError, TypeError):
            continue

        if free_days_per_week > 0:
            slack_vars[person_name] = model.addVar(
                vtype="I", lb=0, ub=free_days_per_week,
                name=f"slack_free_days_{person_name}"
            )
    return slack_vars

def create_consecutive_slack_variables(model, data, slack_mode="none"):
    """Create slack variables for consecutive free days violations."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    for person in data['persons']:
        person_name = person['name']
        consecutive_required = person.get('Aufeinanderfolgend', '') == 'Ja'
        if not consecutive_required:
            continue

        # Check if they have enough free days to matter
        free_days_raw = person.get('Freie Tage pro Woche', 0)
        try:
             # Basic check, detailed check in constraint
             if int(free_days_raw) > 1:
                 slack_vars[person_name] = model.addVar(
                    vtype="B",
                    name=f"slack_consecutive_{person_name}"
                 )
        except (ValueError, TypeError):
            pass
    return slack_vars

def create_demand_slack_variables(model, data, slack_mode="none"):
    """Create slack variables for demand under-coverage."""
    slack_vars = {}
    if slack_mode not in ["protect_workers", "balanced"]:
        return slack_vars

    for job in data.get('positions', []):
        job_name = job['name']
        for day_key, requirements in job.get('monthDays', {}).items():
            day = day_index_from_key(data, day_key)
            day_base = (day - 1) * grid.SLOTS_PER_DAY
            for req in requirements:
                req_start_slot = parse_time_string_to_slot(req['from'])
                req_end_slot = parse_time_string_to_slot(req['to'])

                if req_start_slot is None or req_end_slot is None:
                    continue
                req_end_slot = normalize_end_slot(req_start_slot, req_end_slot)
                if req_end_slot <= req_start_slot:
                    continue

                min_persons = req.get('minPersons', 0)
                if min_persons > 0:
                    for slot in range(req_start_slot, req_end_slot):
                        # One slack var per wall-clock slot.
                        g = day_base + slot
                        existing = slack_vars.get((job_name, g))
                        if existing is None:
                            slack_vars[(job_name, g)] = model.addVar(
                                 vtype="C", lb=0, ub=min_persons,
                                 name=f"slack_demand_{job_name}_{day}_{slot}"
                            )
                        elif existing.getUbOriginal() < min_persons:
                            model.chgVarUb(existing, min_persons)
    return slack_vars


def create_demand_group_slack_variables(model, data, slack_mode="none"):
    """Slack for POOLED demand-group under-coverage (payload key `demandGroups`)."""
    slack_vars = {}
    if slack_mode not in ["protect_workers", "balanced"]:
        return slack_vars

    for group in data.get('demandGroups', []) or []:
        if not isinstance(group, dict):
            continue
        group_name = group.get('name') or 'group'
        for day_key, requirements in (group.get('monthDays', {}) or {}).items():
            day = day_index_from_key(data, day_key)
            day_base = (day - 1) * grid.SLOTS_PER_DAY
            for req in requirements or []:
                req_start_slot = parse_time_string_to_slot(req.get('from'))
                req_end_slot = parse_time_string_to_slot(req.get('to'))
                if req_start_slot is None or req_end_slot is None:
                    continue
                req_end_slot = normalize_end_slot(req_start_slot, req_end_slot)
                if req_end_slot <= req_start_slot:
                    continue

                min_persons = req.get('minPersons', 0)
                if min_persons > 0:
                    for slot in range(req_start_slot, req_end_slot):
                        # Same wall-clock aliasing rule as per-job demand:
                        # shared var, ub = max of the aliased minima.
                        g = day_base + slot
                        existing = slack_vars.get((group_name, g))
                        if existing is None:
                            slack_vars[(group_name, g)] = model.addVar(
                                 vtype="C", lb=0, ub=min_persons,
                                 name=f"slack_demand_group_{group_name}_{day}_{slot}"
                            )
                        elif existing.getUbOriginal() < min_persons:
                            model.chgVarUb(existing, min_persons)
    return slack_vars

def _rest_conflict_rows(days_dict, rest_time_slots):
    """The rest rows of one person: (day, later_day, S, critical_E) for every
    start slot S of `later_day` that some shift of `day` could still end too
    close to. A shift of `day` ending at critical_E or later (its own local slots)
    leaves less than the rest before S."""
    all_days = sorted(days_dict.keys())
    for i, current_day in enumerate(all_days):
        latest_end = max(p['end'] for p in days_dict[current_day])
        for later_day in all_days[i + 1:]:
            offset = (later_day - current_day) * grid.SLOTS_PER_DAY
            max_conflicting_start = rest_time_slots - offset + latest_end
            if max_conflicting_start <= 0:
                break
            for S in sorted({p['start'] for p in days_dict[later_day] if p['start'] < max_conflicting_start}):
                yield current_day, later_day, S, offset - rest_time_slots + S + 1


def create_rest_time_slack_variables(model, data, pattern_vars, pattern_day, slack_mode="none"):
    """Create slack variables for rest time violations if required by SLACK_MODE."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars


    # Step 1: Organize patterns by person and attribution day (local slots)
    person_day_patterns = _person_day_local_patterns(pattern_vars, pattern_day)

    # Step 2: For each person, one slack per row add_rest_time_constraints will add
    for person in data['persons']:
        person_name = person['name']
        rest_hours = parse_hours_value(person.get('ruhzeit', DEFAULT_REST_TIME_HOURS))
        rest_time_slots = int(rest_hours * grid.SLOTS_PER_HOUR)

        days_dict = person_day_patterns.get(person_name, {})
        for current_day, later_day, S, _ in _rest_conflict_rows(days_dict, rest_time_slots):
            slack_vars[(person_name, current_day, later_day, S)] = model.addVar(
                vtype="B",
                name=f"slack_rest_{person_name}_d{current_day}_d{later_day}_s{S}"
            )

    return slack_vars

def create_supervision_slack_variables(model, data, pattern_vars, pattern_day, overlap_threshold):
    """Create slack variables for supervision constraints."""

    anfänger_workers = [p['name'] for p in data['persons'] if solver_utils.skill_level(p) == 'anfänger']
    expert_workers = [p['name'] for p in data['persons'] if solver_utils.skill_level(p) == 'experte']

    if not anfänger_workers or not expert_workers:
        return {}

    slack_vars = {}

    person_day_patterns = _person_day_local_patterns(pattern_vars, pattern_day)

    index_for_day = _supervision_day_index(person_day_patterns, expert_workers, overlap_threshold)

    for anfänger_name in anfänger_workers:
        for day, anfänger_patterns in person_day_patterns[anfänger_name].items():
            coverage_groups = _supervision_coverage_groups(anfänger_patterns, index_for_day(day))

            for group_idx in range(len(coverage_groups)):
                slack_var = model.addVar(
                    vtype="C",
                    lb=0,
                    name=f"slack_supervision_{anfänger_name}_day{day}_group{group_idx}"
                )
                slack_vars[(anfänger_name, day, group_idx)] = slack_var

    return slack_vars

def create_max_weekend_days_slack_variables(model, data, people_max_weekend_days, slack_mode="none"):
    """Create slack variables for max weekend days violations."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    if not people_max_weekend_days:
        return slack_vars

    weekend_pairs = get_weekend_days(data)
    weekend_day_count = len({day for pair in weekend_pairs for day in pair})
    if weekend_day_count == 0:
        return slack_vars

    for person_name, limit in people_max_weekend_days.items():
        # Worst case: the person works every weekend day while the limit is 0.
        slack_vars[person_name] = model.addVar(
            vtype="I", lb=0, ub=weekend_day_count,
            name=f"slack_weekend_days_{person_name}"
        )

    return slack_vars


def create_max_special_fairness_days_slack_variables(model, data, people_max_special_fairness_days, slack_mode="none"):
    """Create slack variables for selected special-day cap violations."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    special_days = get_selected_special_fairness_days(data)
    if not people_max_special_fairness_days or not special_days:
        return slack_vars

    max_possible_slack = len(special_days)
    for person_name, limit in people_max_special_fairness_days.items():
        slack_vars[person_name] = model.addVar(
            vtype="I",
            lb=0,
            ub=max_possible_slack,
            name=f"slack_special_fairness_days_{person_name}",
        )

    return slack_vars


def create_max_consecutive_work_slack_variables(model, data, people_max_consecutive_work, slack_mode="none"):
    """Create binary slack variables for max consecutive work day violations."""
    slack_vars = {}
    if slack_mode not in ["cover_demand", "balanced"]:
        return slack_vars

    if not people_max_consecutive_work:
        return slack_vars

    num_days = get_day_axis(data).num_days

    for person_name, max_consecutive_days in people_max_consecutive_work.items():
        if max_consecutive_days <= 0:
            continue

        for start_day in range(1, num_days - max_consecutive_days + 1):
            slack_vars[(person_name, start_day)] = model.addVar(
                vtype="B",
                name=f"slack_max_consec_work_{person_name}_d{start_day}"
            )

    return slack_vars


# ======================= CONSTRAINT FUNCTIONS ===========================

def add_one_shift_per_day_constraints(model, pattern_vars, pattern_day):
    """Add constraints ensuring each person works at most one shift per day."""
    one_shift_count = 0

    # Build an index: (person_name, attribution day) -> list of pattern vars
    person_day_vars = defaultdict(list)
    for key, var in pattern_vars.items():
        person_day_vars[(key[0], pattern_day[key])].append(var)

    # Add constraint: for each person and day, at most one shift
    for (person_name, day), vars_list in person_day_vars.items():
        if vars_list:
            model.addCons(
                quicksum(vars_list) <= 1,
                name=f"one_shift_{person_name}_{day}"
            )
            one_shift_count += 1

    return one_shift_count, person_day_vars


def add_shift_separation_cliques(model, pattern_vars, ruhzeit_per_person, enforce_rest_time):
    """Accurate-mode ("rest_time_only") shift separation on the global timeline."""
    constraint_count = 0

    by_person = defaultdict(list)
    for key, var in pattern_vars.items():
        by_person[key[0]].append((key[2], key[3], var))

    for person_name, plist in by_person.items():
        if enforce_rest_time:
            rest_hours = ruhzeit_per_person.get(person_name, DEFAULT_REST_TIME_HOURS)
            rest_slots = max(0, int(parse_hours_value(rest_hours) * grid.SLOTS_PER_HOUR))
        else:
            rest_slots = 0

        plist.sort(key=lambda t: (t[0], t[1]))
        starts = sorted({gs for gs, _dur, _var in plist})

        heap = []  # (block_end, tiebreak, var) — patterns whose block covers the current start
        tiebreak = 0
        idx = 0
        for start_pos, s in enumerate(starts):
            while idx < len(plist) and plist[idx][0] <= s:
                gs, dur, var = plist[idx]
                heapq.heappush(heap, (gs + dur + rest_slots, tiebreak, var))
                tiebreak += 1
                idx += 1
            while heap and heap[0][0] <= s:
                heapq.heappop(heap)
            if len(heap) < 2:
                continue
            # Redundancy skip: if every current member also blocks the next
            # start point, this clique is a subset of the next one.
            if start_pos + 1 < len(starts) and heap[0][0] > starts[start_pos + 1]:
                continue
            model.addCons(
                quicksum(var for _end, _tb, var in heap) <= 1,
                name=f"shift_sep_{person_name}_g{s}"
            )
            constraint_count += 1

    return constraint_count


def create_worked_day_variables(model, pattern_vars, pattern_day):
    """Accurate-mode worked-day indicators."""
    groups = defaultdict(list)
    for key, var in pattern_vars.items():
        groups[(key[0], pattern_day[key])].append(var)

    worked_day_vars = {}
    for (person_name, day), vars_list in groups.items():
        y = model.addVar(vtype="B", name=f"works_{person_name}_{day}")
        model.addCons(
            quicksum(vars_list) <= len(vars_list) * y,
            name=f"works_link_{person_name}_{day}"
        )
        worked_day_vars[(person_name, day)] = [y]
    return worked_day_vars


class CapRaise:
    """Soft maxPersons caps for the raised-caps alternative (solver/core/demand_caps.py)."""

    def __init__(self, model, allowance):
        self.model = model
        self.allowance = allowance
        self.over_vars = {}
        self.watched = {}

    def over_var(self, kind, name, g, cap, day, slot):
        extra = self.allowance(cap)
        if extra <= 0:
            return None
        key = (kind, name, g)
        var = self.over_vars.get(key)
        if var is None:
            var = self.model.addVar(vtype="C", lb=0, ub=extra, name=f"over_cap_{kind}_{name}_{day}_{slot}")
            self.over_vars[key] = var
        elif var.getUbOriginal() > extra:
            # Aliased windows (a >24:00 tail and the next day's early window)
            # share the slot: the smaller allowance keeps every window within
            # its own cap + allowance.
            self.model.chgVarUb(var, extra)
        return var

    def watch(self, kind, name, g, cap, covering_vars):
        key = (kind, name, g)
        previous = self.watched.get(key)
        if previous is None or cap < previous[0]:
            self.watched[key] = (cap, covering_vars)

    def rows(self, model):
        """(kind, name, day, slot, cap, staffed) for every slot staffed above its cap."""
        out = []
        for (kind, name, g), (cap, covering_vars) in self.watched.items():
            staffed = sum(1 for var in covering_vars if model.getVal(var) > 0.5)
            if staffed > cap:
                out.append((kind, name, g // grid.SLOTS_PER_DAY + 1, g % grid.SLOTS_PER_DAY, cap, staffed))
        return out


def _add_max_constraint(model, covering_vars, max_persons, name, cap_raise, kind, pool_name, g, day, slot):
    """`covering <= max`, or `covering <= max + over` in the raised-caps task."""
    over = cap_raise.over_var(kind, pool_name, g, max_persons, day, slot) if cap_raise else None
    if over is not None:
        model.addCons(quicksum(covering_vars) <= max_persons + over, name=name)
        cap_raise.watch(kind, pool_name, g, max_persons, covering_vars)
    else:
        model.addCons(quicksum(covering_vars) <= max_persons, name=name)


def add_demand_constraints(model, data, pattern_vars, slot_to_patterns, demand_slack_vars, cap_raise=None):
    """Add demand constraints ensuring each job has the required number of people per timeslot.
    Uses provided slack variables if available."""
    constraint_count = 0
    uncoverable = []
    marker_cache = {}

    for job in data.get('positions', []):
        job_name = job['name']

        for day_key, requirements in job.get('monthDays', {}).items():
            day = day_index_from_key(data, day_key)
            day_base = (day - 1) * grid.SLOTS_PER_DAY

            for req in requirements:
                req_start_slot = parse_time_string_to_slot(req['from'])
                req_end_slot = parse_time_string_to_slot(req['to'])

                if req_start_slot is None or req_end_slot is None:
                    continue

                req_end_slot = normalize_end_slot(req_start_slot, req_end_slot)
                if req_end_slot <= req_start_slot:
                    continue

                min_persons = req.get('minPersons', 0)
                max_persons = req.get('maxPersons', float('inf'))

                if (req_start_slot >= grid.SLOTS_PER_DAY and min_persons <= 0 and max_persons == float('inf')
                        and req_end_slot * grid.MINUTES_PER_SLOT > FORMER_DAY_END_MINUTES):
                    continue

                for slot in range(req_start_slot, req_end_slot):
                    g = day_base + slot
                    covering_vars = []
                    for (person_name, duration, global_start, var_key) in slot_to_patterns.get((job_name, g), []):
                        if global_start <= g < global_start + duration:
                            if var_key in pattern_vars:
                                covering_vars.append(pattern_vars[var_key])

                    slack_var = demand_slack_vars.get((job_name, g))

                    if covering_vars:
                        # Min constraint
                        if slack_var:
                            model.addCons(
                                quicksum(covering_vars) + slack_var >= min_persons,
                                name=f"demand_min_{job_name}_{day}_{slot}"
                            )
                        else:
                            model.addCons(
                                quicksum(covering_vars) >= min_persons,
                                name=f"demand_min_{job_name}_{day}_{slot}"
                            )

                        # Max constraint (soft only in the raised-caps task)
                        if max_persons < float('inf'):
                            _add_max_constraint(
                                model, covering_vars, max_persons,
                                f"demand_max_{job_name}_{day}_{slot}",
                                cap_raise, "job", job_name, g, day, slot,
                            )

                        constraint_count += 2 if max_persons < float('inf') else 1
                    elif min_persons > 0:
                        if slack_var:
                            model.addCons(
                                slack_var >= min_persons,
                                name=f"demand_missing_{job_name}_{day}_{slot}"
                            )
                        else:
                            # No pattern can reach a demanded slot.
                            uncoverable.append((job_name, day, slot, min_persons))
                            model.addCons(
                                _uncoverable_marker(model, marker_cache) >= min_persons,
                                name=f"demand_uncoverable_{job_name}_{day}_{slot}"
                            )
                        constraint_count += 1

    _report_uncoverable("demand", uncoverable)
    return constraint_count


def _uncoverable_marker(model, cache):
    """One binary fixed to 0 per model; `marker >= min_persons` is then an
    explicit, named proof of infeasibility for a slot no pattern reaches."""
    var = cache.get("marker")
    if var is None:
        var = model.addVar(vtype="B", lb=0.0, ub=0.0, name="uncoverable_demand_marker")
        cache["marker"] = var
    return var


def _report_uncoverable(kind, uncoverable):
    if not uncoverable:
        return
    first = uncoverable[0]
    print(
        f"  [{kind}] {len(uncoverable)} demanded slot(s) have no reachable shift pattern "
        f"(first: {first[0]} day {first[1]} {solver_utils.slot_to_time_string(first[2])}, min={first[3]}); "
        f"without demand slack this model is infeasible.",
        flush=True,
    )


def add_demand_group_constraints(model, data, pattern_vars, slot_to_patterns, group_slack_vars, cap_raise=None):
    constraint_count = 0
    uncoverable = []
    marker_cache = {}

    for group in data.get('demandGroups', []) or []:
        if not isinstance(group, dict):
            continue
        group_name = group.get('name') or 'group'
        member_jobs = [m for m in (group.get('positions') or []) if isinstance(m, str)]
        if not member_jobs:
            continue

        for day_key, requirements in (group.get('monthDays', {}) or {}).items():
            day = day_index_from_key(data, day_key)
            day_base = (day - 1) * grid.SLOTS_PER_DAY

            for req in requirements or []:
                req_start_slot = parse_time_string_to_slot(req.get('from'))
                req_end_slot = parse_time_string_to_slot(req.get('to'))
                if req_start_slot is None or req_end_slot is None:
                    continue
                req_end_slot = normalize_end_slot(req_start_slot, req_end_slot)
                if req_end_slot <= req_start_slot:
                    continue

                min_persons = req.get('minPersons', 0)
                max_persons = req.get('maxPersons', float('inf'))
                if min_persons <= 0 and max_persons >= float('inf'):
                    continue

                for slot in range(req_start_slot, req_end_slot):
                    g = day_base + slot
                    covering_vars = []
                    seen_keys = set()
                    for job_name in member_jobs:
                        for (person_name, duration, global_start, var_key) in slot_to_patterns.get((job_name, g), []):
                            if global_start <= g < global_start + duration:
                                if var_key in pattern_vars and var_key not in seen_keys:
                                    seen_keys.add(var_key)
                                    covering_vars.append(pattern_vars[var_key])

                    slack_var = group_slack_vars.get((group_name, g))

                    if covering_vars:
                        if min_persons > 0:
                            if slack_var:
                                model.addCons(
                                    quicksum(covering_vars) + slack_var >= min_persons,
                                    name=f"demand_group_min_{group_name}_{day}_{slot}"
                                )
                            else:
                                model.addCons(
                                    quicksum(covering_vars) >= min_persons,
                                    name=f"demand_group_min_{group_name}_{day}_{slot}"
                                )
                            constraint_count += 1
                        # Max constraint — HARD under every slack mode, exactly
                        # like the per-job demand_max; soft (bounded, paid)
                        # only in the raised-caps task.
                        if max_persons < float('inf'):
                            _add_max_constraint(
                                model, covering_vars, max_persons,
                                f"demand_group_max_{group_name}_{day}_{slot}",
                                cap_raise, "group", group_name, g, day, slot,
                            )
                            constraint_count += 1
                    elif min_persons > 0:
                        # No member pattern can reach this slot at all.
                        if slack_var:
                            model.addCons(
                                slack_var >= min_persons,
                                name=f"demand_group_missing_{group_name}_{day}_{slot}"
                            )
                        else:
                            uncoverable.append((group_name, day, slot, min_persons))
                            model.addCons(
                                _uncoverable_marker(model, marker_cache) >= min_persons,
                                name=f"demand_group_uncoverable_{group_name}_{day}_{slot}"
                            )
                        constraint_count += 1

    _report_uncoverable("demand_group", uncoverable)
    return constraint_count


def _relation_scoped_slots(data, relation):
    """Sorted wall-clock global slots in a relation's scope. Two declared
    windows naming the same wall-clock slot (a day-d >24:00 tail and day d+1's
    early window) yield it once — one constraint per slot, like one pool."""
    slots = set()
    for day_key, windows in (relation.get('monthDays', {}) or {}).items():
        day = day_index_from_key(data, day_key)
        day_base = (day - 1) * grid.SLOTS_PER_DAY
        for window in windows or []:
            if not isinstance(window, dict):
                continue
            start = parse_time_string_to_slot(window.get('from'))
            end = parse_time_string_to_slot(window.get('to'))
            if start is None or end is None:
                continue
            end = normalize_end_slot(start, end)
            if end <= start:
                continue
            slots.update(range(day_base + start, day_base + end))
    return sorted(slots)


def add_staffing_relation_constraints(model, data, pattern_vars, slot_to_patterns,
                                      relax_hard=False, record_breaches=False):
    """Staffing relations (payload key `staffingRelations`, normalized by
    solver/core/staffing_relations.py): at every slot t in a relation's scope"""
    hard_slack = {}
    preferred_slack = {}
    breach_watch = []
    uncoverable = []
    marker_cache = {}

    for relation in data.get('staffingRelations', []) or []:
        if not isinstance(relation, dict):
            continue
        name = relation.get('name') or 'relation'
        op = relation.get('op')
        if op not in ('>=', '<=', '='):
            continue
        try:
            rhs = int(relation.get('rhs', 0) or 0)
        except (TypeError, ValueError):
            continue
        terms = []
        for term in relation.get('terms') or []:
            if not isinstance(term, dict) or not isinstance(term.get('position'), str):
                continue
            try:
                coef = int(term.get('coef', 0))
            except (TypeError, ValueError):
                continue
            if coef != 0:
                terms.append((term['position'], coef))
        if not terms:
            continue
        staffed_only = relation.get('appliesWhen') == 'staffed'
        preferred = relation.get('strength') == 'preferred'
        with_slack = preferred or relax_hard
        target = preferred_slack if preferred else hard_slack

        for g in _relation_scoped_slots(data, relation):
            day, slot = g // grid.SLOTS_PER_DAY + 1, g % grid.SLOTS_PER_DAY
            weighted = []
            all_vars = []
            for job_name, coef in terms:
                seen = set()
                for (_person, duration, global_start, var_key) in slot_to_patterns.get((job_name, g), []):
                    if global_start <= g < global_start + duration and var_key in pattern_vars and var_key not in seen:
                        seen.add(var_key)
                        weighted.append((coef, pattern_vars[var_key]))
                        all_vars.append(pattern_vars[var_key])

            if not all_vars:
                # Nobody can work any of the relation's jobs here: every n_j is 0.
                if staffed_only:
                    continue  # nobody on duty -> the rule does not apply
                holds = (0 >= rhs) if op == '>=' else (0 <= rhs) if op == '<=' else (rhs == 0)
                if holds:
                    continue
                if with_slack:
                    var = model.addVar(vtype="C", lb=0, name=f"slack_relation_{name}_{day}_{slot}_const")
                    model.addCons(var >= abs(rhs), name=f"relation_missing_{name}_{day}_{slot}")
                    target[(name, g, 'under' if rhs > 0 else 'over')] = var
                else:
                    uncoverable.append((name, day, slot, abs(rhs)))
                    model.addCons(_uncoverable_marker(model, marker_cache) >= abs(rhs),
                                  name=f"relation_uncoverable_{name}_{day}_{slot}")
                if record_breaches and not preferred:
                    breach_watch.append((name, op, rhs, staffed_only, day, slot, [], []))
                continue

            lhs = quicksum(coef * var for coef, var in weighted)
            if staffed_only and rhs != 0:
                y = model.addVar(vtype="B", name=f"relation_staffed_{name}_{day}_{slot}")
                total = quicksum(all_vars)
                model.addCons(total <= len(all_vars) * y, name=f"relation_staffed_ub_{name}_{day}_{slot}")
                model.addCons(total >= y, name=f"relation_staffed_lb_{name}_{day}_{slot}")
                bound = rhs * y
            else:
                bound = rhs

            under = over = None
            if with_slack:
                if op in ('>=', '='):
                    under = model.addVar(vtype="C", lb=0, name=f"slack_relation_{name}_{day}_{slot}_under")
                    target[(name, g, 'under')] = under
                if op in ('<=', '='):
                    over = model.addVar(vtype="C", lb=0, name=f"slack_relation_{name}_{day}_{slot}_over")
                    target[(name, g, 'over')] = over
            if op in ('>=', '='):
                model.addCons(lhs + (under if under is not None else 0) >= bound,
                              name=f"relation_ge_{name}_{day}_{slot}")
            if op in ('<=', '='):
                model.addCons(lhs - (over if over is not None else 0) <= bound,
                              name=f"relation_le_{name}_{day}_{slot}")
            if record_breaches and not preferred:
                breach_watch.append((name, op, rhs, staffed_only, day, slot, weighted, all_vars))

    _report_uncoverable("staffing_relation", uncoverable)
    return hard_slack, preferred_slack, breach_watch


def relation_breach_rows(model, breach_watch):
    """(name, day, slot, shortfall) for every watched slot the SELECTED
    patterns leave in breach — read from the solution, not the slack."""
    rows = []
    for (name, op, rhs, staffed_only, day, slot, weighted, all_vars) in breach_watch:
        on_duty = sum(1 for var in all_vars if model.getVal(var) > 0.5)
        if staffed_only and on_duty == 0:
            continue
        lhs = sum(coef for coef, var in weighted if model.getVal(var) > 0.5)
        if op == '>=':
            shortfall = max(0, rhs - lhs)
        elif op == '<=':
            shortfall = max(0, lhs - rhs)
        else:
            shortfall = abs(lhs - rhs)
        if shortfall > 0:
            rows.append((name, day, slot, shortfall))
    return rows


def add_target_hours_constraints(model, pattern_vars, target_hours_per_person, overtime_slack_vars):
    """Add constraints ensuring each person does not exceed their target hours.
    Uses provided overtime slack variables if available."""
    target_hours_count = 0

    # Build an index: person_name -> list of (duration, var) tuples
    person_pattern_vars = defaultdict(list)
    for (person_name, _job_name, _global_start, duration), var in pattern_vars.items():
        person_pattern_vars[person_name].append((duration, var))

    for person_name, patterns in person_pattern_vars.items():
        target_hours = target_hours_per_person.get(person_name, 0)

        if target_hours > 0 and patterns:
            total_hours_expr = quicksum(duration * grid.HOURS_PER_SLOT * var for duration, var in patterns)

            slack_var = overtime_slack_vars.get(person_name)

            if slack_var:
                model.addCons(
                    total_hours_expr <= target_hours + slack_var,
                    name=f"target_hours_{person_name}"
                )
            else:
                model.addCons(
                    total_hours_expr <= target_hours,
                    name=f"target_hours_{person_name}"
                )
            target_hours_count += 1

    return target_hours_count, person_pattern_vars


def add_undertime_constraints(model, undertime, person_pattern_vars, target_hours_per_person):
    """Add constraints defining undertime: 
    undertime[p] >= target_hours - actual_hours_worked"""
    constraint_count = 0

    for person_name, patterns in person_pattern_vars.items():
        if person_name in undertime:
            target_hours = target_hours_per_person.get(person_name, 0)

            total_hours_expr = quicksum(duration * grid.HOURS_PER_SLOT * var for duration, var in patterns)

            model.addCons(
                undertime[person_name] >= target_hours - total_hours_expr,
                name=f"undertime_def_{person_name}"
            )
            constraint_count += 1

    return constraint_count


def add_no_overlap_boundary_constraints(model, pattern_vars, pattern_day):
    """Fast-mode physical no-overlap across the day boundary — ALWAYS hard."""
    zero_rest = {key[0]: 0.0 for key in pattern_vars}
    return add_rest_time_constraints(
        model, pattern_vars, pattern_day, zero_rest, {}, name_prefix="no_overlap"
    )


def add_rest_time_constraints(model, pattern_vars, pattern_day, ruhzeit_per_person, rest_slack_vars,
                              name_prefix="rest"):
    """Add rest time constraints using slot-boundary based grouping.
    Uses provided slack variables if available."""
    constraint_count = 0

    # Step 1: Organize patterns by person and attribution day (local slots,
    # shared with create_rest_time_slack_variables so the two passes cannot
    # diverge)
    person_day_patterns = _person_day_local_patterns(pattern_vars, pattern_day)

    # Step 2: For each person, one constraint per conflicting start slot S
    for person_name, days_dict in person_day_patterns.items():

        rest_hours = ruhzeit_per_person.get(person_name, DEFAULT_REST_TIME_HOURS)
        rest_time_slots = int(rest_hours * grid.SLOTS_PER_HOUR)

        for current_day, later_day, S, critical_E in _rest_conflict_rows(days_dict, rest_time_slots):
            late_patterns = [p['var'] for p in days_dict[current_day] if p['end'] >= critical_E]
            early_patterns = [p['var'] for p in days_dict[later_day] if p['start'] <= S]
            slack_var = rest_slack_vars.get((person_name, current_day, later_day, S))

            if slack_var:
                # Constraint with slack: sum(late) + sum(early) <= 1 + slack
                model.addCons(
                    quicksum(late_patterns) + quicksum(early_patterns) <= 1 + slack_var,
                    name=f"{name_prefix}_{person_name}_d{current_day}_d{later_day}_s{S}"
                )
            else:
                # Hard constraint (no slack)
                model.addCons(
                    quicksum(late_patterns) + quicksum(early_patterns) <= 1,
                    name=f"{name_prefix}_{person_name}_d{current_day}_d{later_day}_s{S}"
                )
            constraint_count += 1

    return constraint_count


def add_free_days_constraints(model, data, person_day_vars, weekday_is_off, free_days_slack_vars, person_name, free_days_per_week):
    """Add constraints for EXACT free days per week for a specific person."""
    constraint_count = 0

    # Build mapping: period-day index -> weekday (0=Monday, 6=Sunday)
    axis = get_day_axis(data)
    num_days = axis.num_days
    day_to_weekday = {day: axis.weekday(day) for day in range(1, num_days + 1)}

    banned_weekdays = set()
    person_data = next((p for p in data['persons'] if p['name'] == person_name), None)

    if person_data:
        for day_str, info in person_data.get('monthAvailability', {}).items():
            if info.get('vacationHours (day)', 0) > 0:
                try:
                    wd = day_to_weekday.get(day_index_from_key(data, day_str))
                except ValueError:
                    continue
                if wd is not None:
                    banned_weekdays.add(wd)

    # Apply Ban Constraints
    for wd in banned_weekdays:
        model.addCons(weekday_is_off[(person_name, wd)] == 0, name=f"ban_vacation_wd_{person_name}_{wd}")

    if free_days_per_week > 0:
        slack_var = free_days_slack_vars.get(person_name)

        if slack_var:
            # Constraint with slack: sum(off days) + slack >= required
            model.addCons(
                quicksum(weekday_is_off[(person_name, wd)] for wd in range(7)) + slack_var >= free_days_per_week,
                name=f"min_free_days_{person_name}"
            )
            # Also add max constraint to prevent more free days
            model.addCons(
                quicksum(weekday_is_off[(person_name, wd)] for wd in range(7)) <= free_days_per_week,
                name=f"max_free_days_{person_name}"
            )
            constraint_count += 2
        else:
            # Hard constraint
            model.addCons(
                quicksum(weekday_is_off[(person_name, wd)] for wd in range(7)) == free_days_per_week,
                name=f"exact_free_days_{person_name}"
            )
            constraint_count += 1

    # Link weekday_is_off to pattern selection
    for day in range(1, num_days + 1):
        wd = day_to_weekday[day]
        patterns_on_day = person_day_vars.get((person_name, day), [])

        if patterns_on_day:
            model.addCons(
                quicksum(patterns_on_day) <= 1 - weekday_is_off[(person_name, wd)],
                name=f"link_off_{person_name}_day{day}_wd{wd}"
            )
            constraint_count += 1

    return constraint_count


def add_consecutive_free_days_constraints(model, weekday_is_off, consecutive_slack_vars, person_name, num_consecutive):
    """Add constraints ensuring free days are consecutive for a specific person.
    Uses provided slack variables if available."""
    constraint_count = 0

    if num_consecutive <= 1:
        return 0

    # Create auxiliary variables using helper
    block_starts = create_consecutive_block_variables(model, person_name)

    for start_wd in range(7):
        for offset in range(num_consecutive):
            wd = (start_wd + offset) % 7
            model.addCons(
                block_starts[start_wd] <= weekday_is_off[(person_name, wd)],
                name=f"consec_{person_name}_start{start_wd}_offset{offset}"
            )
            constraint_count += 1

    slack_var = consecutive_slack_vars.get(person_name)
    if slack_var:
        model.addCons(
            quicksum(block_starts[wd] for wd in range(7)) + slack_var >= 1,
            name=f"consec_exists_{person_name}"
        )
    else:
        model.addCons(
            quicksum(block_starts[wd] for wd in range(7)) >= 1,
            name=f"consec_exists_{person_name}"
        )
    constraint_count += 1

    return constraint_count


def add_supervision_constraints(model, data, pattern_vars, pattern_day, supervision_slack_vars, overlap_threshold):
    """Add supervision constraints ensuring Anfänger workers are supervised by Experts."""
    is_soft_mode = len(supervision_slack_vars) > 0


    anfänger_workers = []
    expert_workers = []

    for person in data['persons']:
        skill_level = solver_utils.skill_level(person)
        if skill_level == 'anfänger':
            anfänger_workers.append(person['name'])
        elif skill_level == 'experte':
            expert_workers.append(person['name'])

    if not anfänger_workers:
        return 0

    if not expert_workers:
        return 0


    constraint_count = 0

    person_day_patterns = _person_day_local_patterns(pattern_vars, pattern_day)

    index_for_day = _supervision_day_index(person_day_patterns, expert_workers, overlap_threshold)

    for anfänger_name in anfänger_workers:
        anfänger_days = person_day_patterns[anfänger_name]

        for day, anfänger_patterns in anfänger_days.items():
            coverage_groups = _supervision_coverage_groups(anfänger_patterns, index_for_day(day))

            for group_idx, (coverage_set, anf_pattern_group) in enumerate(coverage_groups.items()):
                anf_var_sum = quicksum(p['var'] for p in anf_pattern_group)
                slack_key = (anfänger_name, day, group_idx)
                slack_var = supervision_slack_vars.get(slack_key)

                if not coverage_set:
                    if is_soft_mode and slack_var:
                        model.addCons(
                            anf_var_sum <= slack_var,
                            name=f"supervision_no_coverage_{anfänger_name}_day{day}_group{group_idx}"
                        )
                    else:
                        model.addCons(
                            anf_var_sum <= 0,
                            name=f"supervision_no_coverage_{anfänger_name}_day{day}_group{group_idx}"
                        )
                    constraint_count += 1
                else:
                    exp_var_sum = quicksum(pattern_vars[key] for key in coverage_set)

                    if is_soft_mode and slack_var:
                        model.addCons(
                            anf_var_sum <= exp_var_sum + slack_var,
                            name=f"supervision_{anfänger_name}_day{day}_group{group_idx}"
                        )
                    else:
                        model.addCons(
                            anf_var_sum <= exp_var_sum,
                            name=f"supervision_{anfänger_name}_day{day}_group{group_idx}"
                        )
                    constraint_count += 1

    return constraint_count


def pattern_job_parts(key, pattern_day, data, aux_positions_by_name):
    person_name, job_key, global_start, duration = key
    if not is_combined_aux_var(job_key):
        return [(job_key, duration)]
    aux_name, reg_name = decode_combined_aux_var(job_key)
    day = pattern_day.get(key) if pattern_day else derive_start_day(global_start)
    window = _aux_window_for_day(aux_positions_by_name.get(aux_name, {}), day, data)
    aux_duration = (window[1] - window[0]) if window else 0
    return [(aux_name, aux_duration), (reg_name, duration - aux_duration)]


def add_unpopular_job_distribution_constraint(model, data, pattern_vars, job_name,
                                           target_hours_per_person, by_duration=False,
                                           base_penalty=100.0, pattern_day=None):
    """Add constraints to fairly distribute unpleasant job assignments across workers."""

    constraint_count = 0

    # Get list of all persons
    all_persons = [p['name'] for p in data['persons']]
    aux_positions_by_name = {
        p['name']: p for p in data.get('positions', [])
        if p.get('auxiliaryTaskType') in ('opening', 'closing')
    }

    # Create the minimax variable: this will be >= all normalized exposures
    max_exposure_var = model.addVar(
        vtype="C", lb=0,
        name=f"max_unpopular_exposure_{job_name}"
    )

    persons_with_patterns = 0

    for person_name in all_persons:
        # Every pattern of this person that spends time on the job — plain
        # patterns AND combined auxiliary vars whose aux or regular piece is
        # the job — with the slots it spends there.
        person_job_patterns = []
        for key, var in pattern_vars.items():
            if key[0] != person_name:
                continue
            job_slots = sum(
                part_duration
                for part_job, part_duration in pattern_job_parts(key, pattern_day, data, aux_positions_by_name)
                if part_job == job_name
            )
            if job_slots > 0:
                person_job_patterns.append((key, var, job_slots))

        if not person_job_patterns:
            continue  # Person can't work this job

        persons_with_patterns += 1

        # Build the expression for exposure
        if by_duration:
            # Exposure = sum of (pattern_var * hours spent on the job)
            exposure_expr = quicksum(
                var * job_slots * grid.HOURS_PER_SLOT
                for _key, var, job_slots in person_job_patterns
            )
        else:
            # Exposure = count of shifts (sum of binary pattern vars)
            exposure_expr = quicksum(var for _key, var, _job_slots in person_job_patterns)

        # Normalize by target hours: exposure_rate = exposure / target_hours
        # This makes a part-time worker (43h) working 10h on unpopular job
        # equivalent to a full-time worker (178h) working ~41h
        person_target = target_hours_per_person.get(person_name, 1)
        if person_target <= 0:
            person_target = 1

        # Minimax constraint: max_exposure >= exposure / target_hours
        # Rearranged: max_exposure * target_hours >= exposure
        model.addCons(
            max_exposure_var * person_target >= exposure_expr,
            name=f"unpopular_minimax_{person_name}_{job_name}"
        )
        constraint_count += 1


    # Return the max_exposure_var and the penalty weight to use in objective
    return (max_exposure_var, base_penalty), constraint_count


def add_max_weekend_days_constraints(model, data, pattern_vars, people_max_weekend_days, person_day_vars, slack_vars):
    """Add a numeric cap on how many weekend days a person can work in TOTAL
    across the whole solved period."""
    constraint_count = 0
    if not people_max_weekend_days:
        return 0

    weekend_pairs = get_weekend_days(data)
    weekend_days = sorted({day for pair in weekend_pairs for day in pair})
    if not weekend_days:
        return 0

    for person_name, limit in people_max_weekend_days.items():
        # One pattern variable per (person, day) is selected at most — so the
        # sum of all weekend-day variables equals the number of worked weekend days.
        weekend_day_vars = []
        for day in weekend_days:
            weekend_day_vars.extend(person_day_vars.get((person_name, day), []))

        if not weekend_day_vars:
            continue

        slack = slack_vars.get(person_name) if slack_vars else None
        if slack:
            model.addCons(
                quicksum(weekend_day_vars) <= limit + slack,
                name=f"max_weekend_days_{person_name}"
            )
        else:
            model.addCons(
                quicksum(weekend_day_vars) <= limit,
                name=f"max_weekend_days_{person_name}"
            )
        constraint_count += 1

    return constraint_count


def add_max_special_fairness_days_constraints(model, data, pattern_vars, people_max_special_fairness_days, person_day_vars, slack_vars):
    """Add a numeric cap on how many manually selected special fairness dates a person can work."""
    constraint_count = 0
    if not people_max_special_fairness_days:
        return 0

    special_days = sorted(get_selected_special_fairness_days(data))
    if not special_days:
        return 0

    for person_name, limit in people_max_special_fairness_days.items():
        special_day_vars = []
        for day in special_days:
            special_day_vars.extend(person_day_vars.get((person_name, day), []))

        if not special_day_vars:
            continue

        slack = slack_vars.get(person_name) if slack_vars else None
        if slack:
            model.addCons(
                quicksum(special_day_vars) <= limit + slack,
                name=f"max_special_fairness_days_{person_name}"
            )
        else:
            model.addCons(
                quicksum(special_day_vars) <= limit,
                name=f"max_special_fairness_days_{person_name}"
            )
        constraint_count += 1

    return constraint_count


def add_flexible_free_days_constraints(model, data, person_day_vars, free_days_slack_vars, person_name, free_days_per_week):
    """Add flexible free days constraints (total monthly count)."""
    if free_days_per_week <= 0:
        return 0

    num_days = get_day_axis(data).num_days

    # Calculate required free days for the month
    min_free_days_month = math.ceil((num_days / 7.0) * free_days_per_week)

    # PAID VACATION LOGIC:
    # If vacationHours > 0, this day counts as a "Working Day" for the quota.
    # So we reduce the allowed actual work days by the number of vacation days.
    # This forces the solver to find 'min_free_days_month' OTHER free days.
    vacation_count = data.get('paid_vacation_count', {}).get(person_name, 0)

    allowed_work_days = max(0, (num_days - min_free_days_month) - vacation_count)

    # Sum all work variables for this person
    person_work_vars = []
    for day in range(1, num_days + 1):
        vars_on_day = person_day_vars.get((person_name, day), [])
        person_work_vars.extend(vars_on_day)

    if not person_work_vars:
        return 0 # just for safety

    constraint_name = f"flex_free_days_{person_name}"
    slack_var = free_days_slack_vars.get(person_name)

    if slack_var:
        model.addCons(
            quicksum(person_work_vars) <= allowed_work_days + slack_var,
            name=constraint_name
        )
    else:
        model.addCons(
            quicksum(person_work_vars) <= allowed_work_days,
            name=constraint_name
        )

    return 1 # just for safety


def add_max_consecutive_work_constraints(model, data, person_day_vars, person_name, max_consecutive_days, slack_vars=None):
    """Prevent working more than N consecutive days."""
    if max_consecutive_days <= 0:
        return 0

    num_days = get_day_axis(data).num_days

    window_size = max_consecutive_days + 1
    constraint_count = 0

    for start_day in range(1, num_days - max_consecutive_days + 1):
        # Window of size limit + 1
        window_vars = []
        for offset in range(window_size):
            day = start_day + offset
            vars_on_day = person_day_vars.get((person_name, day), [])
            window_vars.extend(vars_on_day)

        if not window_vars:
            continue

        slack_var = slack_vars.get((person_name, start_day)) if slack_vars else None

        # Constraint: Sum of work days in window <= max_consecutive [+ slack]
        if slack_var is not None:
            model.addCons(
                quicksum(window_vars) <= max_consecutive_days + slack_var,
                name=f"max_consec_work_{person_name}_d{start_day}"
            )
        else:
            model.addCons(
                quicksum(window_vars) <= max_consecutive_days,
                name=f"max_consec_work_{person_name}_d{start_day}"
            )
        constraint_count += 1

    return constraint_count


def add_weekend_fairness_constraints(model, data, pattern_vars, pattern_day, fairness_groups, fairness_slack_vars=None):
    """Add fairness constraints to equalize weekend/special-day work hours within defined groups.
    Uses Minimax Range formulation: Minimize (MaxLoad - MinLoad)."""
    if not fairness_groups:
        return 0

    constraint_count = 0

    fairness_days = get_special_fairness_days(data)

    # Pre-calculate fairness-day pattern variables for each person.
    # Map: PersonName -> list of (duration, var) tuples for relevant shifts.
    person_fairness_vars = defaultdict(list)
    for key, var in pattern_vars.items():
        if pattern_day[key] in fairness_days:
            person_fairness_vars[key[0]].append((key[3], var))

    for group_id, members in fairness_groups.items():
        # Filter members who actually exist in the data/solution
        active_members = [m for m in members if m in person_fairness_vars or any(p['name'] == m for p in data['persons'])]

        if len(active_members) < 2:
             continue # Need at least 2 people to compare

        # Create auxiliary variables for Max and Min load of this group
        max_load = model.addVar(vtype="C", lb=0, name=f"fairness_max_{group_id}")
        min_load = model.addVar(vtype="C", lb=0, name=f"fairness_min_{group_id}")

        for person in active_members:
            # Build expression for this person's total weekend/special-day hours.
            # Duration is in slots, so multiply by HOURS_PER_SLOT
            p_vars = person_fairness_vars.get(person, [])
            if p_vars:
                hours_expr = quicksum(var * duration * grid.HOURS_PER_SLOT for (duration, var) in p_vars)
            else:
                hours_expr = 0

            # Constraints: max_load >= p_hours, min_load <= p_hours
            model.addCons(max_load >= hours_expr, name=f"fairness_max_bound_{group_id}_{person}")
            model.addCons(min_load <= hours_expr, name=f"fairness_min_bound_{group_id}_{person}")
            constraint_count += 2

        # Add the soft constraint: max - min <= slack
        if fairness_slack_vars is not None:
            slack_var = model.addVar(vtype="C", lb=0, name=f"slack_fairness_range_{group_id}")
            fairness_slack_vars[group_id] = slack_var

            model.addCons(
                max_load - min_load <= slack_var,
                name=f"fairness_range_soft_{group_id}"
            )
            constraint_count += 1

    return constraint_count


def add_weekend_preference_objective(model, data, pattern_vars, pattern_day, weekend_preferences, weight=10.0):
    """Add objective terms for weekend work preferences.
    "Arbeiten" -> Reward (minimize negative hours)
    "Frei" -> Penalty (minimize hours)"""
    if not weekend_preferences:
        return 0

    weekend_days = {day for group in get_weekend_days(data) for day in group}

    objective_contribution = 0
    quick = speed_switches.enabled("QUICKSUM_OBJECTIVE")
    terms = []

    # Pre-calculate weekend pattern variables for each person
    person_weekend_vars = defaultdict(list)
    for key, var in pattern_vars.items():
        if pattern_day[key] in weekend_days:
            person_weekend_vars[key[0]].append((key[3], var))

    for person_name, pref in weekend_preferences.items():
        p_vars = person_weekend_vars.get(person_name, [])
        if not p_vars:
            continue

        # Sum of hours worked on weekends
        hours_expr = quicksum(var * duration * grid.HOURS_PER_SLOT for (duration, var) in p_vars)

        if pref == "Arbeiten":
            # REWARD: Minimize negative hours (Maximize hours)
            if quick:
                terms.append(-(hours_expr * weight))
            else:
                objective_contribution -= hours_expr * weight
        elif pref == "Frei":
            # PENALTY: Minimize hours
            if quick:
                terms.append(hours_expr * weight)
            else:
                objective_contribution += hours_expr * weight

    if quick:
        return quicksum(terms) if terms else 0
    return objective_contribution


def add_time_preference_objective(model, data, pattern_vars, pattern_day, weight=1.0):
    """Reward assignments in preferred timeslots. Preference values are prefer-only
    (0 = neutral .. 3 = strongly prefer); higher values reduce the minimization
    objective. The score is weighted by assigned hours."""
    if not weight:
        return 0

    preference_lookup = build_time_preference_lookup(data)
    if not preference_lookup:
        return 0

    quick = speed_switches.enabled("QUICKSUM_OBJECTIVE")
    objective_contribution = 0
    rewards = []
    for key, var in pattern_vars.items():
        person_name, _job_name, global_start, duration = key
        day = pattern_day[key]
        # Score columns are relative to the pattern's START day: an overnight
        # tail indexes columns >= SLOTS_PER_DAY of that day's row, exactly as
        # in the historical per-day formulation.
        local_start = global_start - (day - 1) * grid.SLOTS_PER_DAY
        score = pattern_time_preference_score_from_lookup(
            data,
            preference_lookup,
            person_name,
            day,
            duration,
            local_start,
        )
        if score:
            if quick:
                rewards.append(var * score * weight)
            else:
                objective_contribution -= var * score * weight

    if quick:
        return -quicksum(rewards) if rewards else 0
    return objective_contribution


def job_preference_value(job_pref_map, person_name, job_name):
    prefs = job_pref_map.get(person_name) if isinstance(job_pref_map, dict) else None
    if not isinstance(prefs, dict):
        return 0

    prefer = set(prefs.get('prefer', []) or [])
    if job_name in prefer:
        return 1
    return 0


def pattern_job_preference_score(job_pref_map, person_name, job_name, duration):
    return job_preference_value(job_pref_map, person_name, job_name) * duration * grid.HOURS_PER_SLOT


def add_job_preference_objective(pattern_vars, job_pref_map, weight=1.0):
    """Reward assignments to preferred jobs (prefer-only)."""
    if not weight or not job_pref_map:
        return 0

    quick = speed_switches.enabled("QUICKSUM_OBJECTIVE")
    objective_contribution = 0
    rewards = []
    for (person_name, job_name, _global_start, duration), var in pattern_vars.items():
        score = pattern_job_preference_score(job_pref_map, person_name, job_name, duration)
        if score:
            if quick:
                rewards.append(var * score * weight)
            else:
                objective_contribution -= var * score * weight

    if quick:
        return -quicksum(rewards) if rewards else 0
    return objective_contribution


def add_coworker_preference_objective(model, pattern_vars, pattern_day, coworker_pref_map, weight):
    """Soft objective for unilateral coworker preferences (prefer-only)."""
    if not weight or not coworker_pref_map:
        return 0

    # person -> attributed day -> global slot -> [pattern vars covering it]
    coverage = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, var in pattern_vars.items():
        person_name, _job_name, global_start, duration = key
        day_slots = coverage[person_name][pattern_day[key]]
        for g in range(global_start, global_start + duration):
            day_slots[g].append(var)

    objective_contribution = 0
    counter = 0
    for person_a, prefs in coworker_pref_map.items():
        prefer_set = set(prefs.get('prefer', []) or [])
        avoid_set = set(prefs.get('avoid', []) or []) - prefer_set
        a_days = coverage.get(person_a)
        if not a_days:
            continue
        for other_name in sorted(prefer_set | avoid_set):
            if other_name == person_a:
                continue
            b_days = coverage.get(other_name)
            if not b_days:
                continue
            is_avoid = other_name in avoid_set
            for day in sorted(set(a_days.keys()) & set(b_days.keys())):
                a_slots = a_days[day]
                b_slots = b_days[day]
                for g in sorted(set(a_slots.keys()) & set(b_slots.keys())):
                    together = model.addVar(
                        vtype="C", lb=0.0, ub=1.0,
                        name=f"coworker_{'avoid' if is_avoid else 'prefer'}_{person_a}_{other_name}_d{day}_{counter}"
                    )
                    counter += 1
                    if is_avoid:
                        # together >= presence_a + presence_b - 1, penalized
                        model.addCons(together >= quicksum(a_slots[g]) + quicksum(b_slots[g]) - 1)
                        objective_contribution += weight * grid.HOURS_PER_SLOT * together
                    else:
                        model.addCons(together <= quicksum(a_slots[g]))
                        model.addCons(together <= quicksum(b_slots[g]))
                        # prefer → reward → subtract from minimization
                        objective_contribution += -weight * grid.HOURS_PER_SLOT * together

    return objective_contribution


REPAIR_PERSON_CHANGE_WEIGHT = 10_000.0
REPAIR_SHIFT_CHANGE_WEIGHT = 1_000.0


def normalize_repair_config(repair):
    return {
        'baseline': {tuple(key) for key in repair.get('baseline') or ()},
        'free_days': {int(day) for day in repair.get('free_days') or ()},
        'frozen_people': set(repair.get('frozen_people') or ()),
        'exclude_people_sets': [list(people) for people in repair.get('exclude_people_sets') or ()],
        'requesters': set(repair.get('requesters') or ()),
        'max_helpers': repair.get('max_helpers'),
        'give_away': bool(repair.get('give_away')),
        'trade': bool(repair.get('trade')),
        'requester_takes': repair.get('requester_takes'),
        'exact_helpers': repair.get('exact_helpers'),
        'person_weight': float(repair.get('person_change_weight', REPAIR_PERSON_CHANGE_WEIGHT)),
        'shift_weight': float(repair.get('shift_change_weight', REPAIR_SHIFT_CHANGE_WEIGHT)),
    }


def repair_pattern_filter(spec):
    """generate_patterns' keep predicate: every baseline pattern, plus every
    pattern on a neighbourhood day of a person who is not frozen."""
    baseline = spec['baseline']
    free_days = spec['free_days']
    frozen = spec['frozen_people']

    def keep(key, day):
        if key in baseline:
            return True
        return day in free_days and key[0] not in frozen

    return keep


def restricted_pattern_filter(spec, data):
    """generate_patterns' keep predicate for config['pattern_restriction']."""
    step = max(1, int(spec.get('step_minutes') or 60) // grid.MINUTES_PER_SLOT)
    axis = get_day_axis(data)
    positions = {p['name']: p for p in data.get('positions', []) or []}
    persons = {p['name']: p for p in data.get('persons', []) or []}
    groups_by_job = defaultdict(list)
    for group in data.get('demandGroups', []) or []:
        if isinstance(group, dict):
            for member in group.get('positions', []) or []:
                groups_by_job[member].append(group)
    pinned = set()
    for (p_name, day, job_name, dur, start) in (data.get('preassign_specific_keys') or ()):
        pinned.add((p_name, job_name, day, start, dur))
    flexible_pinned = {(p_name, day, start, dur) for (p_name, day, dur, start) in (data.get('preassign_flexible') or ())}
    cache = {}

    def _bounds(requirements, out):
        for req in requirements or []:
            s = parse_time_string_to_slot(req.get('from'))
            e = parse_time_string_to_slot(req.get('to'))
            if s is None or e is None:
                continue
            out.add(s)
            out.add(normalize_end_slot(s, e))

    def boundaries(person_name, job_name, day):
        cache_key = (person_name, job_name, day)
        if cache_key in cache:
            return cache[cache_key]
        day_key = axis.day_to_key.get(day)
        points = set()
        person = persons.get(person_name) or {}
        info = (person.get('monthAvailability') or {}).get(day_key) or {}
        p_start = parse_time_string_to_slot(info['from']) if info.get('from') else None
        p_end = parse_time_string_to_slot(info['to']) if info.get('to') else None
        if p_start is not None and p_end is not None:
            p_end = normalize_end_slot(p_start, p_end)
            points.update((p_start, p_end))
        requirements = ((positions.get(job_name) or {}).get('monthDays') or {}).get(day_key) or []
        job_points = set()
        _bounds(requirements, job_points)
        points |= job_points
        for group in groups_by_job.get(job_name, []):
            _bounds((group.get('monthDays') or {}).get(day_key) or [], points)
        # A night of somebody whose window runs on through the next morning ends
        # where the NEXT day's demand changes (a 07:15 handover).
        if p_end is not None and p_end * grid.MINUTES_PER_SLOT > FORMER_DAY_END_MINUTES:
            morning = set()
            next_key = axis.day_to_key.get(day + 1)
            _bounds(((positions.get(job_name) or {}).get('monthDays') or {}).get(next_key) or [], morning)
            points.update(point + grid.SLOTS_PER_DAY for point in morning)
        existence = None
        job_slots = sorted(job_points)
        if p_start is not None and p_end is not None and job_slots:
            window_start, window_end = max(p_start, job_slots[0]), min(p_end, job_slots[-1])
            points.update((window_start, window_end))
            max_slots = int(parse_hours_value(person.get('maxShiftLength')) * grid.SLOTS_PER_HOUR)
            existence = (window_start, min(window_end - window_start, max_slots))
        cache[cache_key] = (points, existence)
        return cache[cache_key]

    def keep(key, day):
        person_name, job_name, global_start, duration = key
        if is_combined_aux_var(job_name):
            return True
        start = global_start - (day - 1) * grid.SLOTS_PER_DAY
        if (person_name, job_name, day, start, duration) in pinned or \
                (person_name, day, start, duration) in flexible_pinned:
            return True
        points, existence = boundaries(person_name, job_name, day)
        if existence == (start, duration):
            return True
        end = start + duration
        return (start % step == 0 or start in points) and (end % step == 0 or end in points)

    return keep


def add_repair_terms(model, spec, pattern_vars, pattern_day, solve_mode):
    """Pin the baseline outside the neighbourhood and price every change inside it."""
    free_days = spec['free_days']
    baseline = spec['baseline']
    kept = defaultdict(list)                        # person -> baseline vars on free days
    kept_by_day = defaultdict(lambda: defaultdict(list))
    new = defaultdict(lambda: defaultdict(list))    # person -> day -> non-baseline vars
    pinned = 0
    for key, var in pattern_vars.items():
        day = pattern_day[key]
        if key in baseline:
            if day in free_days:
                kept[key[0]].append(var)
                kept_by_day[key[0]][day].append(var)
            else:
                model.fixVar(var, 1.0)
                pinned += 1
        elif day in free_days:
            new[key[0]][day].append(var)
        else:
            # repair_pattern_filter never creates these; keep the model honest anyway.
            model.fixVar(var, 0.0)

    changed = {}
    objective = 0
    for person in sorted(set(kept) | set(new)):
        flag = model.addVar(vtype="B", name=f"repair_changed_{person}")
        changed[person] = flag
        for var in kept[person]:
            model.addCons(flag >= 1 - var, name=f"repair_keep_{person}")
        new_vars = []
        for day, day_vars in sorted(new[person].items()):
            new_vars.extend(day_vars)
            if solve_mode == 'rest_time_only':
                for var in day_vars:
                    model.addCons(flag >= var, name=f"repair_new_{person}_d{day}")
            else:
                # Fast mode allows one shift per person-day, so one row per day is exact.
                model.addCons(quicksum(day_vars) <= flag, name=f"repair_new_{person}_d{day}")
        objective += spec['person_weight'] * flag
        objective += spec['shift_weight'] * (len(kept[person]) - quicksum(kept[person]) + quicksum(new_vars))

    for index, people in enumerate(spec['exclude_people_sets']):
        flags = [changed.get(person) for person in people]
        # Someone without a flag cannot change at all, so that set cannot recur.
        if flags and all(flag is not None for flag in flags):
            model.addCons(quicksum(flags) <= len(flags) - 1, name=f"repair_exclude_{index}")

    if spec['max_helpers'] is not None:
        helper_flags = [flag for person, flag in changed.items() if person not in spec['requesters']]
        if len(helper_flags) > spec['max_helpers']:
            model.addCons(quicksum(helper_flags) <= spec['max_helpers'], name="repair_max_helpers")

    _add_repair_shape(model, spec, changed, kept, kept_by_day, new)

    info = {
        'changed': changed,
        'lost': sorted(key for key in baseline if key not in pattern_vars),
        'pinned': pinned,
        'free_vars': sum(len(v) for v in kept.values())
                     + sum(len(v) for days in new.values() for v in days.values()),
    }
    return objective, info


def _add_repair_shape(model, spec, changed, kept, kept_by_day, new):
    """The optional shape keys (see REPAIR MODE). A shape no person can meet
    makes the model infeasible on purpose: there is no such option."""
    requesters = spec['requesters']

    def impossible(name):
        blocker = model.addVar(vtype="B", ub=0.0, name=f"{name}_blocker")
        model.addCons(blocker >= 1, name=name)

    def all_new(person):
        return [var for day_vars in new[person].values() for var in day_vars]

    if spec['requester_takes'] is not None:
        for person in sorted(requesters):
            takes = all_new(person)
            if len(takes) < spec['requester_takes']:
                impossible(f"repair_takes_{person}")
            else:
                model.addCons(quicksum(takes) == spec['requester_takes'], name=f"repair_takes_{person}")

    helpers = sorted(person for person in changed if person not in requesters)
    if spec['trade']:
        for person in sorted(requesters):
            if kept[person]:
                model.addCons(quicksum(kept[person]) == len(kept[person]), name=f"repair_trade_keep_{person}")
        for person in helpers:
            flag = changed[person]
            # Gives exactly one shift (one baseline shift not kept) and takes exactly one.
            model.addCons(quicksum(kept[person]) + flag == len(kept[person]), name=f"repair_trade_give_{person}")
            model.addCons(quicksum(all_new(person)) == flag, name=f"repair_trade_take_{person}")
            for day in sorted(set(kept_by_day[person]) | set(new[person])):
                day_kept = kept_by_day[person][day]
                model.addCons(
                    quicksum(new[person][day]) + len(day_kept) - quicksum(day_kept) <= 1,
                    name=f"repair_trade_day_{person}_d{day}",
                )
    if spec['give_away']:
        for person in helpers:
            if kept[person]:
                model.addCons(quicksum(kept[person]) == len(kept[person]), name=f"repair_give_keep_{person}")
            model.addCons(quicksum(all_new(person)) == changed[person], name=f"repair_give_take_{person}")

    if spec['exact_helpers'] is not None:
        if len(helpers) < spec['exact_helpers']:
            impossible("repair_exact_helpers")
        else:
            model.addCons(quicksum(changed[person] for person in helpers) == spec['exact_helpers'],
                          name="repair_exact_helpers")


# ============================ MODEL CREATION AND SOLVING ============================
class IncumbentTrace(Eventhdlr):
    """Records every new best solution SCIP finds: (seconds since optimize()
    was called, SCIP's own solving time, objective, dual bound at that moment)."""

    def __init__(self, sink=None, extract=None):
        self.started = None   # perf_counter() just before optimize()
        self.points = []
        # Two one-off marks splitting optimize(): the first node focused (presolve
        # is over, the tree search starts) and the root LP first solved.
        self.first_node_seconds = None
        self.first_lp_seconds = None
        self._watching_nodes = False
        self.sink = sink
        self.extract = extract
        self._pending = False

    def eventinit(self):
        self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.model.catchEvent(SCIP_EVENTTYPE.FIRSTLPSOLVED, self)
        self.model.catchEvent(SCIP_EVENTTYPE.NODEFOCUSED, self)
        self._watching_nodes = True

    def eventexit(self):
        self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)
        self.model.dropEvent(SCIP_EVENTTYPE.FIRSTLPSOLVED, self)
        if self._watching_nodes:
            self.model.dropEvent(SCIP_EVENTTYPE.NODEFOCUSED, self)
            self._watching_nodes = False

    def _sink_failed(self, exc):
        print(f"  [interim] drafts off for this task: {exc!r}", flush=True)
        self.sink = None
        self._pending = False

    def _watch_nodes(self, wanted):
        if wanted and not self._watching_nodes:
            self.model.catchEvent(SCIP_EVENTTYPE.NODEFOCUSED, self)
            self._watching_nodes = True
        elif not wanted and self._watching_nodes:
            self.model.dropEvent(SCIP_EVENTTYPE.NODEFOCUSED, self)
            self._watching_nodes = False

    def flush_pending(self):
        """After optimize() (a stop): write the pending schedule, if any."""
        if self.sink is None or not self._pending:
            return
        try:
            self.sink.flush(self.extract)
        except Exception as exc:  # never let a draft break the solve
            self._sink_failed(exc)
        self._pending = False

    def eventexec(self, event):
        wall = time.perf_counter() - self.started if self.started is not None else None
        kind = event.getType()
        if kind == SCIP_EVENTTYPE.NODEFOCUSED:
            if self.first_node_seconds is None and wall is not None:
                self.first_node_seconds = round(wall, 4)
            if self._pending and self.sink is not None:
                try:
                    if self.sink.due():
                        self.sink.flush(self.extract)
                        self._pending = False
                except Exception as exc:
                    self._sink_failed(exc)
            # Stop paying one Python call per node once nothing needs it.
            self._watch_nodes(self._pending)
            return
        if kind == SCIP_EVENTTYPE.FIRSTLPSOLVED:
            if self.first_lp_seconds is None and wall is not None:
                self.first_lp_seconds = round(wall, 4)
            return
        try:
            objective = self.model.getSolObjVal(self.model.getBestSol())
        except Exception:
            objective = None
        try:
            dual = self.model.getDualbound()
            dual = dual if math.isfinite(dual) else None
        except Exception:
            dual = None
        self.points.append([
            round(wall, 4) if wall is not None else None,
            round(self.model.getSolvingTime(), 4),
            objective,
            dual,
        ])
        if self.sink is not None:
            try:
                self._pending = bool(self.sink.on_incumbent(objective, wall, self.extract))
            except Exception as exc:
                self._sink_failed(exc)
            self._watch_nodes(self._pending or self.first_node_seconds is None)


def add_warm_start(model, pattern_vars, warm_start):
    if not warm_start or not warm_start.get('patterns'):
        return None
    wanted = set()
    for person, day, job, duration, local_start in warm_start['patterns']:
        wanted.add((person, job, to_global_slot(day, local_start), duration))
    missing = len(wanted - set(pattern_vars))
    record = {'source': warm_start.get('source'), 'patterns': len(wanted), 'missing_patterns': missing}
    if missing:
        # A shift this task cannot build: the schedule is not a solution here.
        record['stored'] = False
        return record
    solution = model.createPartialSol()
    for key, var in pattern_vars.items():
        model.setSolVal(solution, var, 1.0 if key in wanted else 0.0)
    record['stored'] = bool(model.addSol(solution))
    return record


def warm_start_outcome(model, record):
    """After optimize(): did SCIP complete and accept the start? Read from the
    completesol heuristic's statistics (solutions it found / found as best)."""
    if not record or not record.get('stored'):
        return record
    import json as _json
    import os as _os
    import tempfile as _tempfile
    handle, path = _tempfile.mkstemp(suffix='.json', prefix='scip_stats_')
    _os.close(handle)
    try:
        model.writeStatisticsJson(path)
        with open(path, encoding='utf-8') as f:
            plugin = (_json.load(f).get('heuristics') or {}).get('plugins', {}).get('completesol') or {}
        record['completed'] = int(plugin.get('solutions_found') or 0)
        record['completed_best'] = int(plugin.get('best_solutions_found') or 0)
        record['complete_seconds'] = plugin.get('time')
        record['accepted'] = record['completed'] > 0
    except Exception as exc:  # statistics are diagnostics only
        record['accepted'] = None
        record['error'] = repr(exc)
    finally:
        try:
            _os.remove(path)
        except OSError:
            pass
    return record


STOPPED_STATUS = "stopped"   # the owner asked to stop early (config '_stop_event')


def _objective_bounded_below_by_zero(model):
    """True when 0 is a lower bound of the objective: every variable with a
    non-zero objective coefficient has a coefficient > 0 and a lower bound >= 0
    (minimisation, no constant offset)."""
    try:
        if abs(model.getObjoffset()) > 1e-12:
            return False
        for var in model.getVars():
            coefficient = var.getObj()
            if coefficient != 0 and (coefficient < 0 or var.getLbOriginal() < 0):
                return False
        return True
    except Exception:
        return False


def solution_values(value_of, pattern_vars, pattern_day, slack_vars):
    """(assigned_vars, slack_values) of one solution, `value_of(var)` its value."""
    assigned_vars = []
    for key, var in pattern_vars.items():
        if value_of(var) > 0.5:
            person_name, job_name, global_start, duration = key
            day = pattern_day[key]
            local_start = global_start - (day - 1) * grid.SLOTS_PER_DAY
            assigned_vars.append((person_name, day, job_name, duration, local_start))

    # Non-zero slack variable values, for constraint violation reporting.
    slack_values = {}
    for category, var_dict in slack_vars.items():
        slack_values[category] = {}
        for key, var in var_dict.items():
            val = value_of(var)
            if val > 1e-4:  # Small tolerance to ignore numerical noise
                if category in ('demand', 'demand_group'):
                    pool_name, g = key
                    key = (pool_name, g // grid.SLOTS_PER_DAY + 1, g % grid.SLOTS_PER_DAY)
                elif category in ('staffing_relation', 'staffing_relation_preferred'):
                    # (name, global_slot, direction) -> (name, day, slot, direction)
                    relation_name, g, direction = key
                    key = (relation_name, g // grid.SLOTS_PER_DAY + 1, g % grid.SLOTS_PER_DAY, direction)
                slack_values[category][key] = val
    return assigned_vars, slack_values


def build_and_solve_model(data, config, incumbent_sink=None):
    """Build and solve the scheduling model."""
    configure_time_slot_minutes(data.get('timeSlotMinutes') if isinstance(data, dict) else None)

    # 1. CONFIG EXTRACTION AND VALIDATION
    optimization_mode = config.get('optimization_mode')
    slack_mode = config.get('slack_mode')
    objective_config = config.get('objective', {})
    penalty_weights = objective_config.get('penalty_weights', {})

    # RESTORED: Input validation - fail fast on invalid config
    valid_optimization_modes = ['minimize_undertime', 'minimize_total_hours', 'none']
    if optimization_mode not in valid_optimization_modes:
        raise ValueError(
            f"Invalid optimization_mode: '{optimization_mode}'. "
            f"Must be one of {valid_optimization_modes}"
        )

    valid_slack_modes = ['none', 'cover_demand', 'protect_workers', 'balanced', 'relax_supervision']
    if slack_mode not in valid_slack_modes:
        raise ValueError(
            f"Invalid slack_mode: '{slack_mode}'. "
            f"Must be one of {valid_slack_modes}"
        )

    # Shift-separation mode: 'one_shift_per_day' (fast, default — at most one
    # shift per person per day) or 'rest_time_only' (accurate — split shifts
    # legal, only overlap + rest time separate a person's shifts).
    solve_mode = config.get('solve_mode', 'one_shift_per_day')
    valid_solve_modes = ['one_shift_per_day', 'rest_time_only']
    if solve_mode not in valid_solve_modes:
        raise ValueError(
            f"Invalid solve_mode: '{solve_mode}'. "
            f"Must be one of {valid_solve_modes}"
        )

    # Extract preprocessed data
    jobs_available = data['jobs_available']
    target_hours_per_person = data['target_hours_per_person']
    ruhzeit_per_person = data['ruhzeit_per_person']

    build_started = time.perf_counter()
    model = Model("Workforce_Scheduling")
    all_variables = {}
    slack_vars = {}
    objective_expression = 0

    # 3. CORE VARIABLES - Generate all shift pattern variables
    # Repair mode (see REPAIR MODE above) builds only its neighbourhood's
    # patterns plus the baseline schedule.
    repair_spec = normalize_repair_config(config['repair']) if config.get('repair') else None
    if repair_spec:
        keep = repair_pattern_filter(repair_spec)
    elif config.get('pattern_restriction'):
        keep = restricted_pattern_filter(config['pattern_restriction'], data)
    else:
        keep = None
    pattern_vars, slot_to_patterns, pattern_day, pattern_count = generate_patterns(
        model=model,
        data=data,
        jobs_available=jobs_available,
        keep=keep,
    )
    patterns_done = time.perf_counter()
    all_variables['pattern_vars'] = pattern_vars
    all_variables['slot_to_patterns'] = slot_to_patterns
    all_variables['pattern_day'] = pattern_day

    # 3b.
    aux_positions_by_name = {
        p['name']: p for p in data.get('positions', [])
        if p.get('auxiliaryTaskType') in ('opening', 'closing')
    }

    def pin_realizations(p_name, day, job_name, dur, start):
        """Variables whose REGULAR piece is (job_name, start, dur) on `day`
        for `p_name`; job_name None matches every job (flexible pin)."""
        gs = to_global_slot(day, start)
        out = []
        for key, var in pattern_vars.items():
            person_name, job_key, global_start, duration = key
            if person_name != p_name:
                continue
            if is_combined_aux_var(job_key):
                aux_name, reg_name = decode_combined_aux_var(job_key)
                aux_position = aux_positions_by_name.get(aux_name, {})
                window = _aux_window_for_day(aux_position, pattern_day[key], data)
                aux_duration = (window[1] - window[0]) if window else 0
                reg_duration = duration - aux_duration
                reg_start = (global_start + aux_duration
                             if aux_position.get('auxiliaryTaskType') == 'opening'
                             else global_start)
                if (job_name is None or reg_name == job_name) and reg_start == gs and reg_duration == dur:
                    out.append(var)
            elif (job_name is None or job_key == job_name) and global_start == gs and duration == dur:
                out.append(var)
        return out

    # Specific (person + day + job + duration + start) -> exactly one realization
    specific_keys = data.get('preassign_specific_keys', set())
    if specific_keys:
        for legacy_key in sorted(specific_keys):
            p_name, day, job_name, dur, start = legacy_key
            matching = pin_realizations(p_name, day, job_name, dur, start)
            if not matching:
                print(
                    f"  [WARN] Specific pre-assignment {p_name} day {day} job {job_name} "
                    f"start={start} dur={dur} has no matching variable; skipping fix.",
                    flush=True,
                )
                continue
            if len(matching) == 1:
                model.fixVar(matching[0], 1.0)
            else:
                model.addCons(
                    quicksum(matching) == 1,
                    name=f"preassign_{p_name}_d{day}_{job_name}_s{start}_dur{dur}"
                )
    # Flexible (person + day + duration + start) -> exactly one job's realization
    flexible_list = data.get('preassign_flexible', [])
    for (p_name, day, dur, start) in flexible_list:
        matching = pin_realizations(p_name, day, None, dur, start)
        if not matching:
            print(
                f"  [WARN] Flexible pre-assignment {p_name} day {day} start={start} "
                f"dur={dur} has no matching variable; constraint skipped.",
                flush=True,
            )
            continue
        model.addCons(
            quicksum(matching) == 1,
            name=f"flex_preassign_{p_name}_d{day}_s{start}_dur{dur}"
        )

    # 3c. REPAIR MODE - pin the baseline outside the neighbourhood, price changes
    repair_info = None
    if repair_spec:
        repair_objective, repair_info = add_repair_terms(
            model, repair_spec, pattern_vars, pattern_day, solve_mode)
        objective_expression += repair_objective

    # Build person -> patterns mapping for later use
    person_pattern_vars = defaultdict(list)
    for (person_name, _job_name, _global_start, duration), var in pattern_vars.items():
        person_pattern_vars[person_name].append((duration, var))
    all_variables['person_pattern_vars'] = person_pattern_vars

    # 4. OBJECTIVE BASE - Set up base objective depending on mode
    if optimization_mode == 'minimize_total_hours':
        # Minimize total hours worked across all people
        objective_expression += quicksum(
            pattern_vars[key] * key[3] * grid.HOURS_PER_SLOT
            for key in pattern_vars.keys()
        )

    # 5. CORE CONSTRAINTS - Shift separation (mode-dependent)
    if solve_mode == 'rest_time_only':
        # Accurate mode: no per-day cap. Occupancy cliques enforce no-overlap
        # + rest between ANY two shifts; worked-day indicator vars replace
        # raw per-day pattern sums for every day-counting rule.
        add_shift_separation_cliques(
            model, pattern_vars, ruhzeit_per_person,
            enforce_rest_time=bool(config.get('enforce_rest_time')),
        )
        person_day_vars = create_worked_day_variables(model, pattern_vars, pattern_day)
    else:
        _, person_day_vars = add_one_shift_per_day_constraints(model, pattern_vars, pattern_day)
    all_variables['person_day_vars'] = person_day_vars

    # 6. DEMAND CONSTRAINTS
    demand_slack = {}
    if slack_mode in ['protect_workers', 'balanced']:
        demand_slack = create_demand_slack_variables(model, data, slack_mode)
        slack_vars['demand'] = demand_slack
        if 'demand_under_coverage' in penalty_weights:
            objective_expression += quicksum(demand_slack.values()) * penalty_weights['demand_under_coverage']

    # The raised-caps alternative (solver/core/demand_caps.py): maxPersons caps
    # become soft up to their allowance, paid per person-hour over the cap.
    # Every other task leaves cap_raise None and keeps the caps hard.
    cap_raise = CapRaise(model, demand_caps.raise_allowance) if config.get('raise_demand_caps') else None

    add_demand_constraints(model, data, pattern_vars, slot_to_patterns, demand_slack, cap_raise)

    # Pooled cross-job demand (demandGroups): same slack modes, same objective
    # weight — pooled under-coverage IS demand under-coverage. Absent key = no-op.
    group_slack = {}
    if slack_mode in ['protect_workers', 'balanced']:
        group_slack = create_demand_group_slack_variables(model, data, slack_mode)
        if group_slack:
            slack_vars['demand_group'] = group_slack
            if 'demand_under_coverage' in penalty_weights:
                objective_expression += quicksum(group_slack.values()) * penalty_weights['demand_under_coverage']

    add_demand_group_constraints(model, data, pattern_vars, slot_to_patterns, group_slack, cap_raise)

    if cap_raise is not None and cap_raise.over_vars:
        over_weight = penalty_weights.get('demand_over_cap', 1.0)
        objective_expression += quicksum(cap_raise.over_vars.values()) * over_weight * grid.HOURS_PER_SLOT

    relax_relations = bool(config.get('relax_staffing_relations'))
    relation_hard_slack, relation_preferred_slack, relation_watch = add_staffing_relation_constraints(
        model, data, pattern_vars, slot_to_patterns,
        relax_hard=relax_relations or slack_mode in ['protect_workers', 'balanced'],
        record_breaches=relax_relations,
    )
    if relation_hard_slack:
        slack_vars['staffing_relation'] = relation_hard_slack
        weight = penalty_weights.get('staffing_relation_violation', STAFFING_RELATION_RELAX_WEIGHT)
        objective_expression += quicksum(relation_hard_slack.values()) * weight * grid.HOURS_PER_SLOT
    if relation_preferred_slack:
        slack_vars['staffing_relation_preferred'] = relation_preferred_slack
        weight = penalty_weights.get('staffing_relation_preferred', STAFFING_RELATION_PREFERRED_WEIGHT)
        objective_expression += quicksum(relation_preferred_slack.values()) * weight * grid.HOURS_PER_SLOT

    # 7. TARGET HOURS CONSTRAINTS
    overtime_slack = {}
    if slack_mode in ['cover_demand', 'balanced']:
        overtime_slack = create_target_hours_slack_variables(model, data, slack_mode)
        slack_vars['target_hours'] = overtime_slack
        if 'target_hours_overtime' in penalty_weights:
            objective_expression += quicksum(overtime_slack.values()) * penalty_weights['target_hours_overtime']

    add_target_hours_constraints(model, pattern_vars, target_hours_per_person, overtime_slack)

    # The same hours in every single calendar week.
    week_slack = add_week_hours_constraints(model, data, pattern_vars, pattern_day, slack_mode)
    if week_slack:
        slack_vars['week_hours'] = week_slack
        objective_expression += quicksum(week_slack.values()) * penalty_weights.get('target_hours_overtime', 0)

    # 7b. WANTED SHIFT COUNT ("5 shifts a week") — hard, data-presence-switched
    shift_over_slack, shift_under_slack = create_shift_count_slack_variables(model, data, slack_mode)
    if shift_over_slack:
        slack_vars['shift_count_over'] = shift_over_slack
        objective_expression += quicksum(shift_over_slack.values()) * penalty_weights.get('shift_count_violation', 10)
    if shift_under_slack:
        slack_vars['shift_count_under'] = shift_under_slack
        objective_expression += quicksum(shift_under_slack.values()) * penalty_weights.get('shift_count_violation', 10)
    add_shift_count_constraints(model, data, pattern_vars, shift_over_slack, shift_under_slack)

    # 8. UNDERTIME VARIABLES AND CONSTRAINTS (for minimize_undertime mode)
    if optimization_mode == 'minimize_undertime':
        undertime = create_undertime_variables(model, person_pattern_vars, target_hours_per_person)
        all_variables['undertime'] = undertime
        add_undertime_constraints(model, undertime, person_pattern_vars, target_hours_per_person)
        # Add undertime to objective
        undertime_weight = penalty_weights.get('target_hours_undertime', 1.0)
        objective_expression += quicksum(undertime.values()) * undertime_weight

        share_weight = penalty_weights.get('target_hours_undertime_max', 0) or 0
        if share_weight and undertime:
            max_undertime_share = model.addVar(vtype="C", lb=0, name="max_undertime_share")
            for person_name, undertime_var in undertime.items():
                person_target = target_hours_per_person.get(person_name, 0)
                if person_target > 0:
                    model.addCons(
                        max_undertime_share * person_target >= undertime_var,
                        name=f"undertime_share_{person_name}"
                    )
            objective_expression += max_undertime_share * share_weight

    if solve_mode != 'rest_time_only':
        rest_slack = {}
        rest_enforced = bool(config.get('enforce_rest_time'))
        if rest_enforced:
            if slack_mode in ['cover_demand', 'balanced']:
                rest_slack = create_rest_time_slack_variables(model, data, pattern_vars, pattern_day, slack_mode)
                slack_vars['rest_time'] = rest_slack
                if 'rest_time_violation' in penalty_weights:
                    objective_expression += quicksum(rest_slack.values()) * penalty_weights['rest_time_violation']

            add_rest_time_constraints(model, pattern_vars, pattern_day, ruhzeit_per_person, rest_slack)

        # Physical no-overlap across the day boundary stays HARD whatever the
        # rest-time setting or slack mode. A hard rest constraint already
        # implies it, so the pass is only needed when rest is disabled or
        # slackened (see add_no_overlap_boundary_constraints).
        if not rest_enforced or rest_slack:
            add_no_overlap_boundary_constraints(model, pattern_vars, pattern_day)

    # 10. FREE DAYS CONSTRAINTS
    enforce_free_days_map = config.get('enforce_free_days')
    fairness_is_active = config.get('fairness_active', False)

    if enforce_free_days_map:

        if not fairness_is_active:
            # -------------------- 10.1 USING WEEKDAY OFF VARIABLES --------------------
            # More efficient approach: assigns specific weekdays as "off days"
            # Not compatible with fairness constraints (which need flexible scheduling)

            weekday_is_off = create_weekday_off_variables(model, data)
            all_variables['weekday_off'] = weekday_is_off

            free_days_slack = {}
            if slack_mode in ['cover_demand', 'balanced']:
                free_days_slack = create_free_days_slack_variables(model, data, slack_mode)
                slack_vars['free_days'] = free_days_slack
                if 'free_days_violation' in penalty_weights:
                    objective_expression += quicksum(free_days_slack.values()) * penalty_weights['free_days_violation']

            consecutive_slack = {}
            enforce_consecutive_map = config.get('enforce_consecutive_free', {})
            if enforce_consecutive_map and slack_mode in ['cover_demand', 'balanced']:
                consecutive_slack = create_consecutive_slack_variables(model, data, slack_mode)
                slack_vars['consecutive'] = consecutive_slack
                if 'consecutive_days_violation' in penalty_weights:
                    objective_expression += quicksum(consecutive_slack.values()) * penalty_weights['consecutive_days_violation']

            for person_name, num_free_days in enforce_free_days_map.items():
                add_free_days_constraints(
                    model, data, person_day_vars, weekday_is_off,
                    free_days_slack, person_name, num_free_days
                )

                if enforce_consecutive_map.get(person_name):
                    add_consecutive_free_days_constraints(
                        model, weekday_is_off, consecutive_slack,
                        person_name, num_free_days
                    )

        else:

            free_days_slack = {}
            if slack_mode in ['cover_demand', 'balanced']:
                free_days_slack = create_free_days_slack_variables(model, data, slack_mode)
                slack_vars['free_days'] = free_days_slack
                if 'free_days_violation' in penalty_weights:
                    objective_expression += quicksum(free_days_slack.values()) * penalty_weights['free_days_violation']

            for person_name, num_free_days in enforce_free_days_map.items():
                add_flexible_free_days_constraints(
                    model, data, person_day_vars, free_days_slack, person_name, num_free_days
                )

    enforce_max_consecutive_map = config.get('enforce_max_consecutive_work', {})
    if enforce_max_consecutive_map:
        max_consecutive_work_slack = {}
        if slack_mode in ['cover_demand', 'balanced']:
            max_consecutive_work_slack = create_max_consecutive_work_slack_variables(
                model, data, enforce_max_consecutive_map, slack_mode
            )
            slack_vars['max_consecutive_work'] = max_consecutive_work_slack
            if max_consecutive_work_slack:
                penalty = penalty_weights.get('max_consecutive_work_violation', 100.0)
                objective_expression += quicksum(max_consecutive_work_slack.values()) * penalty

        for person_name, limit in enforce_max_consecutive_map.items():
            add_max_consecutive_work_constraints(
                model, data, person_day_vars, person_name, limit, max_consecutive_work_slack
            )

    # 11. SUPERVISION CONSTRAINTS
    if config.get('enforce_supervision'):
        overlap_threshold = config['supervision_overlap_threshold']
        supervision_slack = {}
        if slack_mode in ['cover_demand', 'balanced', 'relax_supervision']:
            supervision_slack = create_supervision_slack_variables(model, data, pattern_vars, pattern_day, overlap_threshold)
            slack_vars['supervision'] = supervision_slack
            if 'supervision_violation' in penalty_weights:
                objective_expression += quicksum(supervision_slack.values()) * penalty_weights['supervision_violation']

        add_supervision_constraints(model, data, pattern_vars, pattern_day, supervision_slack, overlap_threshold)

    # 11.5 COWORKER PREFERENCES (soft objective term)
    # When `coworker_preferences` is empty, this entire block is skipped and
    # no variables or constraints are added — keeps the solver fast for
    # users who don't use the feature.
    coworker_pref_map = config.get('coworker_preferences', {})
    if coworker_pref_map and optimization_mode != 'none':
        coworker_weight = penalty_weights.get('coworker_preference_weight', 1.0)
        if coworker_weight:
            objective_expression += add_coworker_preference_objective(
                model, pattern_vars, pattern_day, coworker_pref_map, coworker_weight
            )

    # 11.6 JOB PREFERENCES (soft objective term)
    job_pref_map = config.get('job_preferences', {})
    if job_pref_map and optimization_mode != 'none':
        job_weight = penalty_weights.get('job_preference_weight', 1.0)
        if job_weight:
            objective_expression += add_job_preference_objective(
                pattern_vars, job_pref_map, job_weight
            )

    # 12. UNPOPULAR JOB FAIR DISTRIBUTION
    if config.get('unpopular_job') and optimization_mode != 'none':
        unpleasant_jobs = [pos for pos in data.get('positions', []) if pos.get('isUnpleasantJob')]
        for job in unpleasant_jobs:
            job_name = job.get('name', 'Unknown')
            duration_matters = job.get('durationMatters')

            # Allow penalty weight configuration.
            unpopular_penalty = penalty_weights.get('unpopular_job_violation') or 1.0

            job_vars, _ = add_unpopular_job_distribution_constraint(
                model, data, pattern_vars, job_name, target_hours_per_person,
                by_duration=duration_matters,
                base_penalty=unpopular_penalty,
                pattern_day=pattern_day,
            )
            max_exposure_var, weight = job_vars
            objective_expression += max_exposure_var * weight

    # 13. MAX WEEKEND DAYS CONSTRAINTS
    if config.get('enforce_max_weekend_days'):
        max_weekend_days_slack = {}
        if slack_mode in ['cover_demand', 'balanced']:
            max_weekend_days_slack = create_max_weekend_days_slack_variables(
                model, data, config['enforce_max_weekend_days'], slack_mode
            )
            slack_vars['max_weekend_days'] = max_weekend_days_slack

            # Add to objective if penalty defined (defaulting to a high value if not specified)
            if max_weekend_days_slack:
                penalty = penalty_weights.get('max_weekend_days_violation', 1000.0)
                objective_expression += quicksum(max_weekend_days_slack.values()) * penalty

        add_max_weekend_days_constraints(
            model, data, pattern_vars,
            config['enforce_max_weekend_days'],
            person_day_vars,
            max_weekend_days_slack
        )

    # 13.5 MAX SELECTED SPECIAL-DAY CONSTRAINTS
    if config.get('enforce_max_special_fairness_days'):
        max_special_fairness_days_slack = {}
        if slack_mode in ['cover_demand', 'balanced']:
            max_special_fairness_days_slack = create_max_special_fairness_days_slack_variables(
                model, data, config['enforce_max_special_fairness_days'], slack_mode
            )
            slack_vars['max_special_fairness_days'] = max_special_fairness_days_slack

            if max_special_fairness_days_slack:
                penalty = penalty_weights.get(
                    'max_special_fairness_days_violation',
                    penalty_weights.get('max_weekend_days_violation', 1000.0)
                )
                objective_expression += quicksum(max_special_fairness_days_slack.values()) * penalty

        add_max_special_fairness_days_constraints(
            model, data, pattern_vars,
            config['enforce_max_special_fairness_days'],
            person_day_vars,
            max_special_fairness_days_slack
        )

    # 14. WEEKEND / SPECIAL-DAY FAIRNESS CONSTRAINTS
    if config.get('fairness_groups') and optimization_mode != 'none':
        fairness_slack = {}

        # We pass the dict to be populated with slack variables
        add_weekend_fairness_constraints(
            model, data, pattern_vars, pattern_day,
            config['fairness_groups'],
            fairness_slack
        )

        if fairness_slack:
            slack_vars['fairness'] = fairness_slack
            # Add to objective using the configured weight
            penalty = penalty_weights.get('fairness_violation')
            objective_expression += quicksum(var * penalty for var in fairness_slack.values())

    # 15. WEEKEND PREFERENCES (Arbeiten/Frei)
    weekend_preferences = config.get('weekend_preferences')
    if weekend_preferences and optimization_mode != 'none':
        # Default weight is 10.0, but can be overridden if we add it to config later
        pref_weight = penalty_weights.get('weekend_preference_weight', 10.0)

        objective_expression += add_weekend_preference_objective(
            model, data, pattern_vars, pattern_day, weekend_preferences, weight=pref_weight
        )

    # 15.1 TIMESLOT PREFERENCES
    if optimization_mode != 'none':
        time_pref_weight = penalty_weights.get('time_preference_weight', 0)
        if time_pref_weight:
            objective_expression += add_time_preference_objective(
                model, data, pattern_vars, pattern_day, weight=time_pref_weight
            )

    # 16. SOLVE THE MODEL
    all_variables['slack_vars'] = slack_vars
    model.setObjective(objective_expression, sense="minimize")

    # Extract solver parameters from config
    time_limit = config.get('time_limit_seconds')
    optimality_gap = config.get('optimality_gap')
    feasibility_mode = config.get('feasibility_mode')

    # If feasibility mode, stop after finding first solution
    if feasibility_mode:
        model.setParam('limits/solutions', 1)

    # SCIP verbosity: default to 0 (silent) for cleaner parallel output
    # Set to 1 or higher in config if you want solver progress messages
    scip_verbose = config.get('scip_verbose', 0)
    model.setParam('display/verblevel', scip_verbose)
    model.setParam('limits/time', time_limit)
    model.setParam('limits/gap', optimality_gap)
    # Optional absolute gap (repair mode: stop once the changes are proven
    # minimal, without proving the last preference point).
    if config.get('absolute_gap') is not None:
        model.setParam('limits/absgap', config['absolute_gap'])
    scip_params = config.get('scip_params') or {}
    if scip_params and len(pattern_vars) >= int(config.get('scip_params_min_patterns') or 0):
        for param_name, param_value in scip_params.items():
            model.setParam(param_name, param_value)
        applied_scip_params = dict(scip_params)
    else:
        applied_scip_params = None

    # A multiprocessing-manager Event is supplied by async solve jobs. SCIP's
    # interruptSolve() is deliberately called from a watcher in this worker so
    # a running native solve is interrupted instead of merely ignoring its
    # eventual result in the parent process.
    cancel_event = config.get('_cancel_event')
    stop_event = config.get('_stop_event')
    watcher_done = threading.Event()

    def interrupt_on_cancel():
        while not watcher_done.wait(0.1):
            try:
                if cancel_event is not None and cancel_event.is_set():
                    model.interruptSolve()
                    return
                if stop_event is not None and stop_event.is_set():
                    # Repeated until optimize() returns: a stop that arrives
                    # while the model is still being built must still reach
                    # the solve once it starts.
                    model.interruptSolve()
            except (EOFError, BrokenPipeError, OSError):
                return
            except Exception:  # e.g. a stage SCIP does not interrupt in; try again
                continue

    def stop_requested():
        try:
            return stop_event is not None and stop_event.is_set()
        except (EOFError, BrokenPipeError, OSError):
            return False

    cancel_watcher = None
    if cancel_event is not None or stop_event is not None:
        cancel_watcher = threading.Thread(target=interrupt_on_cancel, daemon=True)
        cancel_watcher.start()

    def extract_best():
        """The current best solution's (assigned_vars, slack_values)."""
        best = model.getBestSol()
        return solution_values(lambda var: model.getSolVal(best, var), pattern_vars, pattern_day, slack_vars)

    # Incumbent timeline (on unless the config says trace_incumbents=False,
    # which only the identity test does). A draft sink needs it.
    incumbent_trace = None
    if config.get('trace_incumbents', True) or incumbent_sink is not None:
        incumbent_trace = IncumbentTrace(sink=incumbent_sink,
                                         extract=extract_best if incumbent_sink is not None else None)
        model.includeEventhdlr(incumbent_trace, "incumbent_trace", "records new best solutions")
    warm_record = add_warm_start(model, pattern_vars, config.get('warm_start')) if config.get('warm_start') else None
    optimize_started = time.perf_counter()
    if incumbent_trace is not None:
        incumbent_trace.started = optimize_started
    try:
        model.optimize()
    finally:
        watcher_done.set()
        if cancel_watcher is not None:
            cancel_watcher.join(timeout=1)
    optimize_done = time.perf_counter()
    incumbents = incumbent_trace.points if incumbent_trace is not None else None
    timing = {
        # generate_patterns: one binary variable per (person, job, start, length).
        'patterns_seconds': round(patterns_done - build_started, 4),
        # Everything else before the solve: pins, constraints, objective, parameters.
        'build_seconds': round(optimize_started - patterns_done, 4),
        'optimize_seconds': round(optimize_done - optimize_started, 4),
        'presolve_seconds': None,
        # The model as built (num_variables counts patterns only; num_constraints
        # is SCIP's count AFTER presolve, often 0 on small models).
        'model_variables': model.getNVars(transformed=False),
        'model_constraints': model.getNConss(transformed=False),
        # [seconds since optimize() started, SCIP solving time, objective, dual bound]
        'incumbents': incumbents,
        # Since optimize() started: presolve over (first node), root LP solved.
        'first_node_seconds': incumbent_trace.first_node_seconds if incumbent_trace is not None else None,
        'first_lp_seconds': incumbent_trace.first_lp_seconds if incumbent_trace is not None else None,
        'first_incumbent_seconds': incumbents[0][0] if incumbents else None,
        'last_incumbent_seconds': incumbents[-1][0] if incumbents else None,
    }
    try:
        timing['presolve_seconds'] = round(model.getPresolvingTime(), 4)
    except Exception:
        pass
    if warm_record is not None:
        timing['warm_start'] = warm_start_outcome(model, warm_record)
    if applied_scip_params:
        timing['scip_params'] = applied_scip_params

    if incumbent_sink is not None:
        timing['interim'] = incumbent_sink.stats()

    if cancel_event is not None and cancel_event.is_set():
        return {
            "status": "cancelled",
            "objective_value": None,
            "solve_time": model.getSolvingTime(),
            "gap": None,
            "primal_bound": None,
            "dual_bound": None,
            "num_solutions": None,
            "num_nodes": None,
            "num_variables": len(pattern_vars),
            "num_constraints": None,
            "pattern_count": pattern_count,
            "time_limit_seconds": time_limit,
            "target_gap": optimality_gap,
            "assigned_vars": [],
            "slack_values": {},
            "timing": timing,
        }

    # 17. EXTRACT RESULTS INTO A PICKLABLE DICTIONARY
    # We return a plain dictionary instead of the model object because:
    # - PySCIP Model objects cannot be pickled (required for multiprocessing)
    # - This makes the return value serializable and safe to pass between processes

    results = {
        "status": model.getStatus(),
        "objective_value": None,
        "solve_time": model.getSolvingTime(),
        "gap": None,
        "primal_bound": None,
        "dual_bound": None,
        "num_solutions": None,
        "num_nodes": None,
        "num_variables": len(pattern_vars),
        "num_constraints": None,
        "pattern_count": pattern_count,
        "time_limit_seconds": time_limit,
        "target_gap": optimality_gap,
        "assigned_vars": [],      # List of pattern keys that are selected (value > 0.5)
        "slack_values": {},       # Dict of non-zero slack variable values
        # Raised-caps task only: (kind, name, day, slot, cap, staffed) for every
        # wall-clock slot staffed above its cap (demand_caps.summarize_raises).
        "cap_raise_rows": [],
        # Relaxed-relations task only: (name, day, slot, shortfall) for every
        # slot the schedule breaks a HARD relation (staffing_relations.summarize_breaches).
        "relation_breach_rows": [],
        "timing": timing,
    }

    def safe_metric(method_name, default=None):
        try:
            method = getattr(model, method_name, None)
            if method is None:
                return default
            value = method()
            if isinstance(value, float) and not math.isfinite(value):
                return default
            return value
        except Exception:
            return default

    if results["status"] == "userinterrupt" and stop_requested():
        # Stopped by the owner: the task has no final result, but its best
        # schedule so far is written as a draft if the throttle still held it.
        results["status"] = STOPPED_STATUS
        if incumbent_trace is not None:
            incumbent_trace.flush_pending()
            if incumbent_sink is not None:
                timing['interim'] = incumbent_sink.stats()

    results["gap"] = safe_metric("getGap")
    results["primal_bound"] = safe_metric("getPrimalbound")
    results["dual_bound"] = safe_metric("getDualbound")
    results["num_solutions"] = safe_metric("getNSols")
    results["num_nodes"] = safe_metric("getNNodes")
    results["num_constraints"] = safe_metric("getNConss")

    # Only extract solution values if we actually found a feasible solution
    # SAFETY CHECK: model.getNSols() > 0 ensures we don't crash on timelimit/gaplimit
    # with no solution found
    if results["status"] in ['optimal', 'feasible', 'bestsollimit', 'sollimit', 'timelimit', 'gaplimit']:

        # Check that we actually have at least one solution
        if model.getNSols() > 0:
            results["objective_value"] = model.getObjVal()

            # Which pattern variables are selected (binary = 1) and the non-zero
            # slack values, in the shape solution_values documents.
            results["assigned_vars"], results["slack_values"] = solution_values(
                model.getVal, pattern_vars, pattern_day, slack_vars)

            if cap_raise is not None:
                results["cap_raise_rows"] = cap_raise.rows(model)
            if relation_watch:
                results["relation_breach_rows"] = relation_breach_rows(model, relation_watch)
            if (config.get('zero_bound_optimal') and results["status"] == "sollimit"
                    and abs(results["objective_value"]) <= 1e-9 and _objective_bounded_below_by_zero(model)):
                results["status"] = "optimal"
                results["gap"] = 0.0
                results["dual_bound"] = 0.0
                timing['zero_bound_optimal'] = True
            if repair_info is not None:
                results["repair"] = {
                    "changed_people": sorted(
                        person for person, flag in repair_info['changed'].items()
                        if model.getVal(flag) > 0.5),
                    "lost_baseline": [list(key) for key in repair_info['lost']],
                    "pinned": repair_info['pinned'],
                    "free_vars": repair_info['free_vars'],
                }
        else:
            # Time/gap limit was hit but no feasible solution was found
            results["status"] = "no_solution_found"
            results["objective_value"] = None

    timing['extract_seconds'] = round(time.perf_counter() - optimize_done, 4)
    return results
