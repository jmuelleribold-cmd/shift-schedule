"""Runs a whole solve: the strict plan first, then different aims, or relaxed rules when no plan keeps them all."""
import json
import copy
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import argparse
import pathlib

from solver.core import demand_caps  # the raised-caps alternative (pure rules + result summary)
from solver.core import staffing_relations  # the relaxed-relations alternative (pure rules + result summary)
from solver.core import flexible_pattern_formulation_solver as pf
from solver.core import solver_utils as su
from solver.core import solver_runtime
from solver.core import speed_switches
from solver.core import solve_events
from solver.core import preflight as pfl  # the solver pre-check (imports this module lazily, no cycle at load)

SUCCESS_STATUSES = ["optimal", "feasible", "bestsollimit", "sollimit", "timelimit", "gaplimit"]

# Statuses that PROVE no feasible schedule exists.
PROVEN_INFEASIBLE_STATUSES = ["infeasible", "inforunbd", "skipped_preflight_infeasible"]

# Budget for the strict feasibility check.
STRICT_CHECK_BASE_SECONDS = 60
STRICT_CHECK_MAX_SECONDS = 900


def strict_feasibility_time_limit(input_data):
    """Seconds to give the strict check, scaled by persons x positions x days."""
    persons = len(input_data.get('persons') or [])
    positions = len(input_data.get('positions') or [])
    num_days = int(input_data.get('numDays') or 0)
    size = persons * positions * num_days
    limit = STRICT_CHECK_BASE_SECONDS + size // 10
    return max(STRICT_CHECK_BASE_SECONDS, min(limit, STRICT_CHECK_MAX_SECONDS))


# Budget for every RELAXATION task (the relax_demand_* twins, the worker /
# supervision / balanced relaxations).
RELAXATION_BASE_SECONDS = 180
RELAXATION_MAX_SECONDS = 600


def relaxation_time_limit(input_data):
    """Seconds to give one relaxation task, scaled by persons x positions x days."""
    if not isinstance(input_data, dict):
        return RELAXATION_MAX_SECONDS
    persons = len(input_data.get('persons') or [])
    positions = len(input_data.get('positions') or [])
    num_days = int(input_data.get('numDays') or 0)
    size = persons * positions * num_days
    limit = RELAXATION_BASE_SECONDS + size // 10
    return max(RELAXATION_BASE_SECONDS, min(limit, RELAXATION_MAX_SECONDS))


def classify_feasibility_status(status):
    """Map a strict-check status onto 'feasible' | 'infeasible' | 'undetermined'."""
    if status in SUCCESS_STATUSES:
        return 'feasible'
    if status in PROVEN_INFEASIBLE_STATUSES:
        return 'infeasible'
    return 'undetermined'

# 1. DATA & SOLVER HELPERS (Standard)

def load_data(filename):
    if os.path.exists(filename):
        with open(filename, "r", encoding="utf-8") as f:
            return normalize_input_payload(json.load(f))
    return {"persons": [], "positions": [], "month": 1}

def normalize_input_payload(data):
    pf.configure_time_slot_minutes(data.get('timeSlotMinutes') if isinstance(data, dict) else None)
    if isinstance(data, dict):
        su.name_relations_apart(data)
        for person in data.get('persons') or []:
            if isinstance(person, dict) and isinstance(person.get('skillLevel'), str):
                person['skillLevel'] = person['skillLevel'].strip()
    return su.normalize_payload_time_ranges(data)

def preprocess_data(data):
    pf.configure_time_slot_minutes(data.get('timeSlotMinutes') if isinstance(data, dict) else None)
    jobs_available = defaultdict(list)
    for pos in data.get('positions', []):
        for p_name in pos.get('allowedPersons', []):
            jobs_available[p_name].append(pos)

    target_hours = {}
    max_daily = {}
    ruhzeit = {}
    paid_vacation_count = {}

    for person in data['persons']:
        p_name = person['name']
        target_hours[p_name] = su.parse_hours_value(person.get('hours', 0))
        max_daily[p_name] = su.parse_hours_value(person.get('maxShiftLength', pf.DEFAULT_MAX_SHIFT_LENGTH_HOURS))
        ruhzeit[p_name] = su.parse_hours_value(person.get('ruhzeit', pf.DEFAULT_REST_TIME_HOURS))

        # Count PAID vacation days (vacationHours > 0)
        # These are treated as "Working Days" for Free Day calculations (i.e., reduced from allowed work)
        vac_days = 0
        for day_info in person.get('monthAvailability', {}).values():
            if day_info.get('vacationHours (day)', 0) > 0:
                vac_days += 1
        paid_vacation_count[p_name] = vac_days

    # Pre-assigned shifts: extract specific (person, day, job, duration, start) tuples
    # and flexible (person, day, duration, start) tuples for hard-fixing in the solver.
    preassign_specific = set()
    preassign_flexible = []
    for person in data['persons']:
        p_name = person['name']
        for shift in person.get('preAssignedShifts', []) or []:
            from_str = shift.get('from')
            to_str = shift.get('to')
            day = shift.get('day')
            if not from_str or not to_str or not isinstance(day, int):
                continue
            try:
                start_slot = su.parse_time_string_to_slot(from_str)
                end_slot = su.parse_time_string_to_slot(to_str)
            except Exception:
                continue
            end_slot = su.normalize_end_slot(start_slot, end_slot)
            if end_slot <= start_slot:
                continue
            duration = end_slot - start_slot
            job_name = shift.get('job')
            if job_name:
                preassign_specific.add((p_name, day, job_name, duration, start_slot))
            else:
                preassign_flexible.append((p_name, day, duration, start_slot))
    data['preassign_specific_keys'] = preassign_specific
    data['preassign_flexible'] = preassign_flexible

    return jobs_available, target_hours, max_daily, ruhzeit, paid_vacation_count

def process_peak_rss_mb():
    """Peak resident memory of THIS process so far, in MB (stdlib only), or None."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            # Own WinDLL handles with full prototypes: the default int return
            # type truncates the 64-bit process handle and the call fails.
            kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return round(counters.PeakWorkingSetSize / 2**20, 1)
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB on Linux, bytes on macOS
        return round(peak / (2**20 if sys.platform == "darwin" else 1024), 1)
    except Exception:
        return None


INTERIM_THROTTLE_SECONDS = 5.0
INTERIM_MIN_TASK_SECONDS = 2.0      # no draft from a task younger than this
INTERIM_POLL_SECONDS = 0.5          # how often run_batch looks for new interim files
INTERIM_SUFFIX = ".interim"
INTERIM_STATUS = "feasible"         # a draft is a feasible schedule, not proven optimal


# A pool worker runs several tasks of a batch one after another, all on the
# same payload file: the time-preference lookup a draft needs (0.2 s on the
# 15-person 28-day roster) is built once per worker process and payload.
_PREFERENCE_LOOKUP_CACHE: dict = {}


def _preference_lookup_for(input_key, data):
    if input_key is None:
        return pf.build_time_preference_lookup(data)
    lookup = _PREFERENCE_LOOKUP_CACHE.get(input_key)
    if lookup is None:
        _PREFERENCE_LOOKUP_CACHE.clear()
        lookup = _PREFERENCE_LOOKUP_CACHE[input_key] = pf.build_time_preference_lookup(data)
    return lookup


class InterimWriter:
    """The worker side of interim drafts: an IncumbentTrace sink."""

    def __init__(self, spec, data, targets, config, clock=time.monotonic, task_started=None):
        self.task_started = task_started if task_started is not None else time.time()
        self.dir = spec['dir']
        self.stem = spec['stem']
        self.task = spec.get('task') or spec['stem']
        self.throttle = float(spec.get('throttle', INTERIM_THROTTLE_SECONDS))
        self.min_age = float(spec.get('min_age', INTERIM_MIN_TASK_SECONDS))
        self.data, self.targets, self.config = data, targets, config
        self.clock = clock
        self.born = clock()
        self.input_key = spec.get('input_key')
        self.offered = 0
        self.written = 0
        self.seconds = 0.0
        self.extract_seconds = 0.0
        self.last_write = None
        self.pending = None      # (objective, seconds, count, since task start) not written yet
        self.preference_lookup = None   # built on the first write, reused by every later one

    def on_incumbent(self, objective, seconds, extract):
        """A new best solution (`seconds` since optimize() started). Returns True
        when it is kept pending (throttled)."""
        self.offered += 1
        self.pending = (objective, seconds, self.offered, time.time() - self.task_started)
        if self.due():
            self.flush(extract)
            return False
        return True

    def due(self):
        if self.pending is None:
            return False
        now = self.clock()
        if self.last_write is None:
            return now - self.born >= self.min_age
        return now - self.last_write >= self.throttle

    def flush(self, extract):
        if self.pending is None:
            return
        objective, seconds, count, since_task_start = self.pending
        started = time.perf_counter()
        assigned_vars, slack_values = extract()
        extracted = time.perf_counter()
        if self.preference_lookup is None:
            self.preference_lookup = _preference_lookup_for(self.input_key, self.data)
        result = process_and_save_results(
            INTERIM_STATUS, objective, seconds, assigned_vars, slack_values, self.data, self.targets,
            self.config.get('optimization_mode'), self.config.get('slack_mode'), None,
            solver_metrics={'solve_time': seconds, 'interim': True}, config=self.config,
            preference_lookup=self.preference_lookup,
        )
        result['interim'] = True
        # seconds: since the task (its worker) started, as the `incumbent` event reports it.
        result['interim_meta'] = {'task': self.task, 'seq': self.written + 1, 'objective': objective,
                                  'seconds': round(since_task_start, 4), 'count': count}
        os.makedirs(self.dir, exist_ok=True)
        final_path = os.path.join(self.dir, f"{self.stem}.{self.written + 1:05d}.json")
        temp_path = final_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        os.replace(temp_path, final_path)   # a new name: never replaces a file a reader holds
        self.written += 1
        self.pending = None
        self.last_write = self.clock()
        self.extract_seconds += extracted - started
        self.seconds += time.perf_counter() - started

    def stats(self):
        return {'offered': self.offered, 'written': self.written, 'seconds': round(self.seconds, 4),
                'extract_seconds': round(self.extract_seconds, 4)}


def solve(input_file, config, output_filename="ergebnis.json"):
    task_started = time.time()
    try:
        data = load_data(input_file)
        task_label = os.path.splitext(os.path.basename(output_filename))[0]
        print(
            f"  [{task_label}] Worker started: mode={config.get('optimization_mode')}, "
            f"slack={config.get('slack_mode')}, time_limit={config.get('time_limit_seconds')}s, "
            f"target_gap={config.get('optimality_gap')}",
            flush=True,
        )
        jobs, targets, max_daily, ruhzeit, paid_vacation_count = preprocess_data(data)
        data.update({
            'jobs_available': jobs,
            'target_hours_per_person': targets,
            'max_daily_hours_per_person': max_daily,
            'ruhzeit_per_person': ruhzeit,
            'paid_vacation_count': paid_vacation_count
        })
        load_seconds = time.time() - task_started

        interim_writer = (InterimWriter(config['_interim'], data, targets, config, task_started=task_started)
                          if config.get('_interim') else None)
        solver_results = pf.build_and_solve_model(data=data, config=config, incumbent_sink=interim_writer)
        solved_at = time.time()
        solver_metrics = extract_solver_metrics(solver_results)
        print(
            f"  [{task_label}] SCIP finished: status={solver_results['status']}, "
            f"solve_time={solver_results.get('solve_time', 0):.2f}s, "
            f"gap={solver_results.get('gap')}",
            flush=True,
        )

        # The raised-caps alternative is only worth showing where it went over
        # a cap; without a raise it is just another cap-respecting schedule
        # (the "Target hours priority" one, near enough), so it is not kept.
        raised_caps = bool(config.get('raise_demand_caps'))
        keep_result = not raised_caps or bool(solver_results.get('cap_raise_rows'))
        if raised_caps and solver_results.get('objective_value') is not None and not keep_result:
            print(
                f"  [{task_label}] No maximum raised: going over a cap would give nobody "
                f"more hours toward their target, so this result is not kept.",
                flush=True,
            )
        # Same rule for the relaxed-relations alternative: kept only where it
        # actually broke a staffing relation.
        relaxed_relations = bool(config.get('relax_staffing_relations'))
        if relaxed_relations and not solver_results.get('relation_breach_rows'):
            if solver_results.get('objective_value') is not None and keep_result:
                print(
                    f"  [{task_label}] No staffing ratio bent: breaking one would give nobody "
                    f"more hours toward their target, so this result is not kept.",
                    flush=True,
                )
            keep_result = False

        warm = (solver_results.get('timing') or {}).get('warm_start')
        if warm:
            print(
                f"  [{task_label}] Warm start from {warm.get('source')}: "
                + ("accepted by SCIP" if warm.get('accepted')
                   else f"NOT used (stored={warm.get('stored')}, missing patterns={warm.get('missing_patterns')}, "
                        f"completed={warm.get('completed')})"),
                flush=True,
            )
        saved = None
        if solver_results['status'] in ["optimal", "feasible", "bestsollimit", "sollimit", "timelimit", "gaplimit"]:
            if solver_results['objective_value'] is not None and keep_result:
                saved = process_and_save_results(
                    solver_results['status'], solver_results['objective_value'],
                    solver_results['solve_time'], solver_results['assigned_vars'],
                    solver_results['slack_values'], data, targets,
                    config.get('optimization_mode'), config.get('slack_mode'), output_filename,
                    solver_metrics=solver_metrics,
                    config=config,
                    cap_raise_rows=solver_results.get('cap_raise_rows') if raised_caps else None,
                    relation_breach_rows=(solver_results.get('relation_breach_rows')
                                          if relaxed_relations else None),
                )
        task_finished = time.time()

        return {
            'status': solver_results['status'],
            'objective_value': solver_results['objective_value'],
            'solve_time': solver_results.get('solve_time'),
            'gap': solver_results.get('gap'),
            'primal_bound': solver_results.get('primal_bound'),
            'dual_bound': solver_results.get('dual_bound'),
            'num_solutions': solver_results.get('num_solutions'),
            'num_nodes': solver_results.get('num_nodes'),
            'time_limit_seconds': solver_results.get('time_limit_seconds'),
            'target_gap': solver_results.get('target_gap'),
            'output_filename': output_filename,
            'selected_patterns': list(solver_results.get('assigned_vars') or []) if saved is not None else None,
            'undertime_total': (round(sum(s.get('undertime', 0) for s in saved['statistics'].values()), 4)
                                if saved is not None else None),
            'num_variables': solver_results.get('num_variables'),
            'num_constraints': solver_results.get('num_constraints'),
            'timing': {
                **(solver_results.get('timing') or {}),
                'load_seconds': round(load_seconds, 4),
                'save_seconds': round(task_finished - solved_at, 4),
                'wall_start': task_started,
                'wall_end': task_finished,
                'pid': os.getpid(),
                'process_peak_rss_mb': process_peak_rss_mb(),
            },
        }
    except MemoryError as e:
        message = solver_runtime.memory_error_message(e)
        print(f"!!! [{os.path.splitext(os.path.basename(output_filename))[0]}] {message}", flush=True)
        raise MemoryError(message) from e
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'status': 'error', 'error_message': str(e)}

def solve_wrapper(args):
    return solve(args['input_file'], args['config'], args['output_filename'])

def extract_solver_metrics(solver_results):
    keys = [
        'solve_time',
        'gap',
        'primal_bound',
        'dual_bound',
        'num_solutions',
        'num_nodes',
        'num_variables',
        'num_constraints',
        'pattern_count',
        'time_limit_seconds',
        'target_gap',
        'timing',
    ]
    return {key: solver_results.get(key) for key in keys}

def describe_task_for_log(name, config):
    return (
        f"{name}: mode={config.get('optimization_mode')}, "
        f"slack={config.get('slack_mode')}, "
        f"solve_mode={config.get('solve_mode', 'one_shift_per_day')}, "
        f"time_limit={config.get('time_limit_seconds')}s, "
        f"target_gap={config.get('optimality_gap')}, "
        f"feasibility_mode={config.get('feasibility_mode')}"
    )

def print_task_plan(task_list, worker_settings):
    print(f"Effective solver workers for this batch: {worker_settings.log_summary()}", flush=True)
    for name, config, _ in task_list:
        print(f"  queued -> {describe_task_for_log(name, config)}", flush=True)

def process_and_save_results(status, objective_value, solve_time, assigned_vars, slack_values,
                              data, target_hours_per_person, objective_mode, slack_mode,
                              output_filename, solver_metrics=None, config=None, cap_raise_rows=None,
                              relation_breach_rows=None, preference_lookup=None):
    axis = pf.get_day_axis(data)
    persons = [p["name"] for p in data["persons"]]
    days = list(range(1, axis.num_days + 1))

    schedule = {p: {str(d): [] for d in days} for p in persons}

    assignment_rows = []
    unpleasant_jobs = {
        pos.get('name')
        for pos in data.get('positions', [])
        if pos.get('isUnpleasantJob') is True
    }
    aux_positions_by_name = {
        pos["name"]: pos
        for pos in data.get("positions", [])
        if pos.get("auxiliaryTaskType") in ("opening", "closing")
    }
    job_preferences = config.get('job_preferences', {}) if isinstance(config, dict) else {}
    weekend_days = {
        day
        for pair in su.get_weekend_days(data)
        for day in pair
    }
    special_fairness_days = pf.get_special_fairness_days(data)
    # Built once: re-normalizing every person's preference matrix per shift
    # piece (pattern_time_preference_score) cost ~0.1 s a piece. An interim
    # writer passes its own copy (the same for every draft of a task: 0.2 s of
    # a 0.25 s draft on the 15-person 28-day roster).
    if preference_lookup is None:
        preference_lookup = pf.build_time_preference_lookup(data)

    for (p, d, job, dur, start) in assigned_vars:
        if pf.is_combined_aux_var(job):
            aux_name, reg_name = pf.decode_combined_aux_var(job)
            aux_pos = aux_positions_by_name.get(aux_name, {})
            aux_type = aux_pos.get("auxiliaryTaskType", "opening")
            day_key = axis.day_to_key.get(d)
            reqs = aux_pos.get("monthDays", {}).get(day_key, []) if day_key else []
            aux_starts = []
            aux_ends = []
            for r in reqs:
                if not r.get("from") or not r.get("to"):
                    continue
                aux_start = su.parse_time_string_to_slot(r["from"])
                aux_end = su.parse_time_string_to_slot(r["to"])
                if aux_start is None or aux_end is None:
                    continue
                aux_starts.append(aux_start)
                aux_ends.append(su.normalize_end_slot(aux_start, aux_end))
            aux_dur = (max(aux_ends) - min(aux_starts)) if aux_starts and aux_ends else 4
            if aux_type == "opening":
                aux_s, aux_e = start, start + aux_dur
                reg_s, reg_e = aux_e, start + dur
            else:
                reg_s, reg_e = start, start + dur - aux_dur
                aux_s, aux_e = reg_e, start + dur
            schedule[p][str(d)].append({
                "time": f"{su.slot_to_time_string(aux_s)}-{su.slot_to_time_string(aux_e)}",
                "position": aux_name
            })
            schedule[p][str(d)].append({
                "time": f"{su.slot_to_time_string(reg_s)}-{su.slot_to_time_string(reg_e)}",
                "position": reg_name
            })
            # One statistics row per PIECE.
            pieces = [(aux_name, aux_s, aux_e), (reg_name, reg_s, reg_e)]
        else:
            start_time = su.slot_to_time_string(start)
            end_time = su.slot_to_time_string(start + dur)
            schedule[p][str(d)].append({
                "time": f"{start_time}-{end_time}",
                "position": job
            })
            pieces = [(job, start, start + dur)]
        for piece_job, piece_start, piece_end in pieces:
            piece_dur = piece_end - piece_start
            if piece_dur <= 0:
                continue
            assignment_rows.append({
                "person": p,
                "day": d,
                "job": piece_job,
                "hours": piece_dur * pf.HOURS_PER_SLOT,
                "is_weekend": d in weekend_days,
                "is_special_fairness_day": d in special_fairness_days,
                "is_unpleasant": piece_job in unpleasant_jobs,
                "time_preference_score": pf.pattern_time_preference_score_from_lookup(
                    data, preference_lookup, p, d, piece_dur, piece_start),
                "job_preference_score": pf.pattern_job_preference_score(job_preferences, p, piece_job, piece_dur),
            })

    # How many SHIFTS each person works. One selected pattern IS one shift, so a
    # combined auxiliary pattern counts once even though it is emitted as two
    # schedule pieces — the same unit `persons[].shiftCount` is stated in.
    shifts_by_person: dict[str, int] = {p: 0 for p in persons}
    for (p, _d, _job, _dur, _start) in assigned_vars:
        if p in shifts_by_person:
            shifts_by_person[p] += 1

    stats = {}
    for p in persons:
        rows = [row for row in assignment_rows if row["person"] == p]
        total = sum(row["hours"] for row in rows)
        target = target_hours_per_person.get(p, 0)
        preference_score = sum(row["time_preference_score"] for row in rows)
        preference_penalty = sum(max(0, -row["time_preference_score"]) for row in rows)
        job_preference_score = sum(row["job_preference_score"] for row in rows)
        job_preference_penalty = sum(max(0, -row["job_preference_score"]) for row in rows)
        weekend_hours = sum(row["hours"] for row in rows if row["is_weekend"])
        special_day_hours = sum(row["hours"] for row in rows if row["is_special_fairness_day"])
        unpleasant_hours = sum(row["hours"] for row in rows if row["is_unpleasant"])
        unpleasant_shifts = sum(1 for row in rows if row["is_unpleasant"])
        stats[p] = {
            "target": target, "worked": round(total, 2),
            "undertime": round(max(0, target - total), 2),
            "overtime": round(max(0, total - target), 2),
            "target_gap": round(abs(target - total), 2),
            "time_preference_score": round(preference_score, 2),
            "time_preference_penalty": round(preference_penalty, 2),
            "job_preference_score": round(job_preference_score, 2),
            "job_preference_penalty": round(job_preference_penalty, 2),
            "weekend_hours": round(weekend_hours, 2),
            "special_day_hours": round(special_day_hours, 2),
            "unpleasant_hours": round(unpleasant_hours, 2),
            "unpleasant_shifts": unpleasant_shifts,
            "shifts": shifts_by_person.get(p, 0)
        }


    def stringify_keys(d):
        if isinstance(d, dict):
            return {str(k): stringify_keys(v) for k, v in d.items()}
        return d

    final_slack_violations = stringify_keys(slack_values) if slack_mode != 'none' else None
    score_breakdown = build_score_breakdown(stats, slack_values or {})
    objective = config.get('objective', {}) if isinstance(config, dict) else {}
    strategy = config.get('strategy', {}) if isinstance(config, dict) else {}

    result = {
        "status": status,
        "objective_value": objective_value,
        "solve_time": solve_time,
        "optimization_mode": objective_mode,
        "slack_mode": slack_mode,
        "solve_mode": (config.get('solve_mode', 'one_shift_per_day')
                       if isinstance(config, dict) else 'one_shift_per_day'),
        "strategy": strategy,
        "objective_weights": objective.get('penalty_weights', {}),
        "supervision_overlap_threshold": config.get('supervision_overlap_threshold') if isinstance(config, dict) else None,
        "time_slot_minutes": data.get('timeSlotMinutes', pf.MINUTES_PER_SLOT),
        "solver_metrics": solver_metrics or {},
        "score_breakdown": score_breakdown,
        "schedule": schedule,
        "statistics": stats,
        "slack_violations": final_slack_violations
    }
    if cap_raise_rows is not None:
        # Raised-caps alternative: where it went over the owner's maximum
        # (merged segments), how far, and the rule it was allowed — the
        # verifier checks every head count against exactly this rule.
        result["demand_caps"] = demand_caps.summarize_raises(cap_raise_rows, pf.MINUTES_PER_SLOT)
    if relation_breach_rows is not None:
        # Relaxed-relations alternative: where it broke a HARD staffing
        # relation and by how much — read from the selected shifts; the
        # verifier re-derives every breach from the schedule.
        result["staffing_relations"] = staffing_relations.summarize_breaches(
            relation_breach_rows, pf.MINUTES_PER_SLOT)
    # output_filename None = in-memory only (the repair driver, solver/core/repair.py).
    if output_filename is not None:
        with open(output_filename, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def numeric_stat_values(stats, key):
    return [
        value.get(key, 0)
        for value in stats.values()
        if isinstance(value, dict) and isinstance(value.get(key, 0), (int, float))
    ]


def range_of(values):
    if not values:
        return 0
    return max(values) - min(values)


def slack_sum(slack_values, category):
    category_values = slack_values.get(category, {}) if isinstance(slack_values, dict) else {}
    if not isinstance(category_values, dict):
        return 0
    total = 0
    for value in category_values.values():
        if isinstance(value, (int, float)):
            total += value
    return total


def build_score_breakdown(stats, slack_values):
    target_gaps = numeric_stat_values(stats, "target_gap")
    preference_penalties = numeric_stat_values(stats, "time_preference_penalty")
    job_preference_penalties = numeric_stat_values(stats, "job_preference_penalty")
    weekend_hours = numeric_stat_values(stats, "weekend_hours")
    special_day_hours = numeric_stat_values(stats, "special_day_hours")
    unpleasant_hours = numeric_stat_values(stats, "unpleasant_hours")

    return {
        "target_hours_gap_total": round(sum(target_gaps), 2),
        "target_hours_gap_max": round(max(target_gaps) if target_gaps else 0, 2),
        "time_preference_penalty_total": round(sum(preference_penalties), 2),
        "time_preference_penalty_max": round(max(preference_penalties) if preference_penalties else 0, 2),
        "job_preference_penalty_total": round(sum(job_preference_penalties), 2),
        "job_preference_penalty_max": round(max(job_preference_penalties) if job_preference_penalties else 0, 2),
        "weekend_hours_range": round(range_of(weekend_hours), 2),
        "weekend_hours_max": round(max(weekend_hours) if weekend_hours else 0, 2),
        "special_day_hours_range": round(range_of(special_day_hours), 2),
        "special_day_hours_max": round(max(special_day_hours) if special_day_hours else 0, 2),
        "unpleasant_hours_range": round(range_of(unpleasant_hours), 2),
        "unpleasant_hours_max": round(max(unpleasant_hours) if unpleasant_hours else 0, 2),
        # Pooled demand-group slack IS demand under-coverage (same objective
        # weight in the solver), so the two categories are summed here.
        "demand_under_coverage_total": round(
            slack_sum(slack_values, "demand") + slack_sum(slack_values, "demand_group"), 2
        ),
        "supervision_violation_total": round(slack_sum(slack_values, "supervision"), 2),
        # Staffing relations: breach in coefficient units per slot, hard
        # (relaxed tasks / the alternative) and preferred relations together.
        "staffing_relation_violation_total": round(
            slack_sum(slack_values, "staffing_relation")
            + slack_sum(slack_values, "staffing_relation_preferred"), 2
        ),
    }


# 2. CONFIGURATION BUILDERS

def _normalize_solve_mode(value):
    """Payload 'solveMode' -> internal solver solve_mode."""
    if value in (None, ""):
        return 'one_shift_per_day'
    aliases = {
        'fast': 'one_shift_per_day',
        'accurate': 'rest_time_only',
        'one_shift_per_day': 'one_shift_per_day',
        'rest_time_only': 'rest_time_only',
    }
    normalized = aliases.get(str(value))
    if normalized is None:
        raise ValueError(
            f"Unknown solveMode {value!r}. Expected 'fast'/'one_shift_per_day' "
            f"or 'accurate'/'rest_time_only'."
        )
    return normalized


def get_auto_filled_constraints(input_data):
    """Automatically determine constraint flags based on input data.
    Generates detailed per-person configuration maps where applicable."""
    persons = input_data.get('persons', [])
    positions = input_data.get('positions', [])
    rules_overview = input_data.get('RulesOverview', {})

    # 1. Rest Time
    # Logic: Enabled if ANY person has ruhzeit > 0
    has_rest_time = any(su.parse_hours_value(p.get('ruhzeit', 0)) > 0 for p in persons)

    # 2. Free Days & Consecutive Free Days
    # Logic:
    # - Gated by RulesOverview['Freie Tage pro Woche'] == "Aktiv"
    # - If Active, parse individual requirements into maps
    free_days_global_active = rules_overview.get('Freie Tage pro Woche', 'Aktiv') == 'Aktiv'

    # Maps to store specific requirements: { 'PersonName': Value }
    people_min_free_days = {}
    people_conc_free_days = {}

    if free_days_global_active:
        for p in persons:
            p_name = p['name']

            # Free Days: Parse "Freie Tage pro Woche"
            freeDay_val = p.get('Freie Tage pro Woche', 'Egal')
            if str(freeDay_val) != 'Egal':
                if (val := int(freeDay_val)) > 0:
                    people_min_free_days[p_name] = val

            # Consecutive: Parse "Aufeinanderfolgend"
            # Only relevant if they have free days, but we capture the preference specifically
            cons_val = p.get('Aufeinanderfolgend', 'Egal')
            if cons_val == 'Ja':
                people_conc_free_days[p_name] = True

    # 3. Supervision
    # Logic:
    # - Gated by RulesOverview['Qualifikationslevel'] == "Aktiv" (optional check)
    # - If Active, enabled if BOTH Beginners and Experts exist
    quals_global_active = rules_overview.get('Qualifikationslevel', 'Aktiv') != 'Nicht Aktiv'

    has_supervision = False
    if quals_global_active:
        has_anf = any(su.skill_level(p) == 'anfänger' for p in persons)
        has_exp = any(su.skill_level(p) == 'experte' for p in persons)
        has_supervision = has_anf and has_exp

    # 4. Unpleasant Job (Unpopular Job)
    # Logic: Enabled if any position is flagged
    has_unpopular_job = any(pos.get('isUnpleasantJob', False) is True for pos in positions)

    # 5. Weekend / Special-Day Fairness Groups
    # Logic:
    # - Check "Wochenend-Strategie & Fairness" == "Aktiv"
    # - Parse any key starting with " -> Fairness Gruppe" to get lists of names
    fairness_active = (rules_overview.get('Wochenend-Strategie & Fairness', 'Nicht Aktiv') == 'Aktiv') or \
                      (rules_overview.get('Wochenend-Fairness', 'Nicht Aktiv') == 'Aktiv')
    fairness_groups = {}

    if fairness_active:
        # Iterate all keys to find groups
        for key, value in rules_overview.items():
            if key.strip().startswith("-> Fairness Gruppe"):
                # Value format expected: "Aktiv: Name1, Name2, ..."
                if value.startswith("Aktiv:"):
                    names_str = value.replace("Aktiv:", "").strip()
                    if names_str:
                        # Split by comma and strip whitespace
                        group_members = [name.strip() for name in names_str.split(',') if name.strip()]
                        if group_members:
                            # Use the full key as identifier or clean it up?
                            # Let's clean it up slightly: "-> Fairness Gruppe 1 (Gruppe 1)" -> "Fairness Gruppe 1 (Gruppe 1)"
                            group_id = key.strip().lstrip("- >").strip()
                            fairness_groups[group_id] = group_members

    weekend_work_active = rules_overview.get('Wochenendarbeit', 'Nicht Aktiv') == 'Aktiv'
    people_max_weekend_days = {}
    people_max_special_fairness_days = {}

    if weekend_work_active:
        for p in persons:
            p_name = p['name']
            limit_val = p.get('Max. Wochenend-Arbeitstage', '-')

            # Check if it's a number (string or int/float)
            try:
                # Standardize check: could be int, float, or string number
                if str(limit_val).strip() not in ['-', '', 'None']:
                    limit = int(float(limit_val))
                    if limit >= 0:
                        people_max_weekend_days[p_name] = limit
            except (ValueError, TypeError):
                # Ignore non-numeric values like "-"
                pass

            special_limit_val = p.get('Max. Sondertags-Arbeitstage', '-')
            try:
                if str(special_limit_val).strip() not in ['-', '', 'None']:
                    special_limit = int(float(special_limit_val))
                    if special_limit >= 0:
                        people_max_special_fairness_days[p_name] = special_limit
            except (ValueError, TypeError):
                pass

    consecutive_work_active = rules_overview.get('Maximale Arbeitstage in Folge', 'Nicht Aktiv') == 'Aktiv'
    people_max_consecutive_work = {}

    if consecutive_work_active:
        for p in persons:
            p_name = p['name']
            limit_val = p.get('max arbeitstage in folge', 6)

            try:
                val = int(limit_val)
                if val > 0:
                    people_max_consecutive_work[p_name] = val
                else:
                    people_max_consecutive_work[p_name] = 6
            except (ValueError, TypeError):
                people_max_consecutive_work[p_name] = 6

    weekend_preferences = {}
    for p in persons:
        p_name = p['name']
        # Check both possible key names (new format uses "Wochenend präferenz")
        pref = p.get('Wochenend präferenz', p.get('Wochenendarbeit', 'Neutral'))
        # Normalize to title case for comparison
        pref_normalized = pref.strip().title() if isinstance(pref, str) else 'Neutral'
        # Check against valid preference strings
        if pref_normalized in ["Arbeiten", "Frei"]:
            weekend_preferences[p_name] = pref_normalized

    # 9. Coworker preferences (per-person prefer lists by other-person name)
    # Only populated for persons who actually set at least one preference; if
    # no person has any, the dict is empty and the solver skips the entire
    # constraint block (no variables created).
    coworker_preferences = {}
    person_names = {p.get('name') for p in persons}
    for p in persons:
        p_name = p.get('name')
        prefer = [n for n in (p.get('preferredCoworkers') or []) if n in person_names and n != p_name]
        avoid = [
            n for n in (p.get('avoidedCoworkers') or [])
            if n in person_names and n != p_name and n not in prefer
        ]
        entry = {}
        if prefer:
            entry['prefer'] = prefer
        if avoid:
            entry['avoid'] = avoid
        if entry:
            coworker_preferences[p_name] = entry

    # 10. Job preferences (per-person prefer lists by job name)
    job_preferences = {}
    job_names = {pos.get('name') for pos in positions}
    allowed_jobs_by_person = defaultdict(set)
    for pos in positions:
        job_name = pos.get('name')
        if not job_name:
            continue
        for p_name in pos.get('allowedPersons', []) or []:
            allowed_jobs_by_person[p_name].add(job_name)

    for p in persons:
        p_name = p.get('name')
        allowed_jobs = allowed_jobs_by_person.get(p_name, set())
        prefer = [
            n for n in (p.get('preferredJobs') or [])
            if n in job_names and n in allowed_jobs
        ]
        if prefer:
            job_preferences[p_name] = {'prefer': prefer}

    return {
        # Shift-separation mode, threaded into EVERY task config (all batch
        # builders spread this dict): 'one_shift_per_day' (fast, default) or
        # 'rest_time_only' (accurate, split shifts legal).
        'solve_mode': _normalize_solve_mode(input_data.get('solveMode')),
        'enforce_rest_time': has_rest_time,
        'enforce_free_days': people_min_free_days,
        'enforce_consecutive_free': people_conc_free_days,
        'enforce_supervision': has_supervision,
        'unpopular_job': has_unpopular_job,
        'fairness_groups': fairness_groups,
        'fairness_active': fairness_active,
        'enforce_max_weekend_days': people_max_weekend_days,
        'enforce_max_special_fairness_days': people_max_special_fairness_days,
        'enforce_max_consecutive_work': people_max_consecutive_work,
        'weekend_preferences': weekend_preferences,
        'coworker_preferences': coworker_preferences,
        'job_preferences': job_preferences,
    }

def build_strict_feasibility_config(input_data):
    """Build config for strict feasibility test (no slack variables)."""
    return with_strategy({
        'optimization_mode': 'none',
        'slack_mode': 'none',
        **get_auto_filled_constraints(input_data),
        'supervision_overlap_threshold': 1.0,
        'time_limit_seconds': strict_feasibility_time_limit(input_data),
        'optimality_gap': 0.05,
        'feasibility_mode': True,
        'objective': {
            'penalty_weights': {
            }
        }
    }, "check_strict", "Strict feasibility")

def with_strategy(config, strategy_id, label, description=None):
    weights = config.get('objective', {}).get('penalty_weights', {})
    config['strategy'] = {
        'id': strategy_id,
        'label': label,
        'description': description or label,
        'weights': weights,
        'supervision_overlap_threshold': config.get('supervision_overlap_threshold'),
    }
    return config


def build_optimization_config(optimization_mode, input_data, custom_weights=None, supervision_overlap_threshold=1.0):
    """Build config for optimization after feasibility is confirmed."""
    base_weights = {
        'fairness_violation': 1.0,
        'unpopular_job_violation': 1.0,
        'weekend_preference_weight': 10.0,
        'time_preference_weight': 1.0,
        'target_hours_undertime': 1.0,
        'coworker_preference_weight': 1.0,
        'job_preference_weight': 1.0,
        'max_special_fairness_days_violation': 1000.0,
        # A PREFERRED staffing relation, per person-hour of breach. The
        # hours-first profiles scale it down (they may bend it for hours).
        'staffing_relation_preferred': STAFFING_RELATION_PREFERRED_BASE_WEIGHT,
    }

    if custom_weights:
        base_weights.update(custom_weights)

    return {
        'optimization_mode': optimization_mode,
        'slack_mode': 'none',
        **get_auto_filled_constraints(input_data),
        'supervision_overlap_threshold': supervision_overlap_threshold,
        'time_limit_seconds': 1200, 'optimality_gap': 0.05,
        'feasibility_mode': False,
        'objective': {
            'penalty_weights': base_weights
        }
    }

# When demand can't be fully met, the relaxation batch mirrors the optimization
# batch under demand slack (see get_demand_relaxation_optimization_batch).
DEMAND_RELAX_DOMINANT_WEIGHT = 1_000_000.0

def build_worker_relaxation_config(input_data):
    """Config: Relax WORKER rules, keep demand strict."""
    return with_strategy({
        'optimization_mode': 'none',
        'slack_mode': 'cover_demand', # Allow worker slack (overtime, rest, etc.)
        **get_auto_filled_constraints(input_data),
        'supervision_overlap_threshold': 1.0,
        'time_limit_seconds': relaxation_time_limit(input_data), 'optimality_gap': 0.05,
        'feasibility_mode': False,
        'objective': {
            'penalty_weights': {
                'rest_time_violation': 100000,       # CRITICAL
                'free_days_violation': 1000,         # IMPORTANT
                'consecutive_days_violation': 100,   # PREFERRED
                'max_consecutive_work_violation': 100, # PREFERRED
                'max_weekend_days_violation': 100,   # PREFERRED
                'fairness_violation': 10,            # OPTIMIZATION
                'unpopular_job_violation': 10,         # OPTIMIZATION (Load Balancing)
                'target_hours_overtime': 10          # LOWEST
            }
        }
    }, "relax_worker_constraints", "Relax worker constraints")

def build_balanced_relaxation_config(input_data):
    """Config: last-resort fallback — relax DEMAND and the WORKER rules together."""
    return with_strategy({
        'optimization_mode': 'none',
        'slack_mode': 'balanced',
        **get_auto_filled_constraints(input_data),
        'supervision_overlap_threshold': 1.0,
        'time_limit_seconds': relaxation_time_limit(input_data), 'optimality_gap': 0.05,
        'feasibility_mode': False,
        'objective': {
            'penalty_weights': {
                'demand_under_coverage': DEMAND_RELAX_DOMINANT_WEIGHT,
                'staffing_relation_violation': STAFFING_RELATION_RELAX_WEIGHT,
                'rest_time_violation': 100000,
                'free_days_violation': 1000,
                'consecutive_days_violation': 100,
                'max_consecutive_work_violation': 100,
                'max_weekend_days_violation': 100,
                'supervision_violation': 100.0,
                'fairness_violation': 10,
                'unpopular_job_violation': 10,
                'target_hours_overtime': 10,
            }
        }
    }, "relax_balanced", "Relax demand and worker rules together",
       "Last resort when no single-sided relaxation has a schedule: unfilled demand is minimised first, then the worker-rule violations.")

def build_dropped_supervision_constraint_config(supervision_overlap_threshold, input_data=None):
    """Config: Relax SUPERVISION threshold."""
    return with_strategy({
        'optimization_mode': 'none',
        'slack_mode': 'relax_supervision',
        **get_auto_filled_constraints(input_data),
        'supervision_overlap_threshold': supervision_overlap_threshold,
        'time_limit_seconds': relaxation_time_limit(input_data), 'optimality_gap': 0.05,
        'feasibility_mode': False,
        'objective': {
            'penalty_weights': {
                'supervision_violation': 100.0,
                'fairness_violation': 1.0
            }
        }
    }, f"relax_supervision_{int(supervision_overlap_threshold * 100)}", f"Relax supervision to {int(supervision_overlap_threshold * 100)}% overlap")


# 3. BATCH DEFINITIONS

def get_optimization_batch(input_data):
    """Tasks to run if strict checks PASS."""
    batch = []

    batch.append((
        'opt_min_total_hours',
        with_strategy(
            build_optimization_config('minimize_total_hours', input_data),
            'opt_min_total_hours',
            'Minimum assigned hours',
            'Prefers the shortest feasible coverage.'
        ),
        'result_opt_total_hours.json'
    ))

    batch.append((
        'opt_min_undertime',
        with_strategy(
            build_optimization_config('minimize_undertime', input_data),
            'opt_min_undertime',
            'Target hours baseline',
            'Balances target-hour coverage with the standard soft preference weights.'
        ),
        'result_opt_undertime.json'
    ))

    batch.append((
        'opt_hours_fit',
        with_strategy(
            build_optimization_config(
                'minimize_undertime',
                input_data,
                custom_weights={'target_hours_undertime': 5.0, 'time_preference_weight': 0.5,
                                'staffing_relation_preferred': STAFFING_RELATION_PREFERRED_HOURS_WEIGHT},
            ),
            'opt_hours_fit',
            'Target hours priority',
            'Strongly prefers people reaching their desired monthly hours.'
        ),
        'result_opt_hours_fit.json'
    ))

    batch.append((
        'opt_hours_fair',
        with_strategy(
            build_optimization_config(
                'minimize_undertime',
                input_data,
                custom_weights={'target_hours_undertime': 1.0, 'target_hours_undertime_max': 200.0,
                                'staffing_relation_preferred': STAFFING_RELATION_PREFERRED_HOURS_WEIGHT},
            ),
            'opt_hours_fair',
            'Fair hours shortfall',
            'Spreads any shortfall against target hours evenly: minimises the largest undertime share.'
        ),
        'result_opt_hours_fair.json'
    ))

    batch.append((
        'opt_preferred_timeslots',
        with_strategy(
            build_optimization_config(
                'minimize_undertime',
                input_data,
                custom_weights={'time_preference_weight': 8.0, 'target_hours_undertime': 0.5},
            ),
            'opt_preferred_timeslots',
            'Preferred timeslots priority',
            'Strongly prioritizes assigning people to their preferred timeslots.'
        ),
        'result_opt_preferred_timeslots.json'
    ))

    batch.append((
        'opt_weekend_fairness',
        with_strategy(
            build_optimization_config('minimize_undertime', input_data,
                                      custom_weights={'fairness_violation': 75.0, 'weekend_preference_weight': 10.0}),
            'opt_weekend_fairness',
            'Weekend / special-day fairness priority',
            'Minimizes differences in weekend plus selected special-day work across the fairness group.'
        ),
        'result_opt_weekend_fairness.json'
    ))

    batch.append((
        'opt_balanced_weekend',
        with_strategy(
            build_optimization_config('minimize_undertime', input_data,
                                      custom_weights={'weekend_preference_weight': 50.0, 'time_preference_weight': 2.0}),
            'opt_balanced_weekend',
            'Weekend preference priority',
            'Prioritizes explicit weekend work/free preferences.'
        ),
        'result_opt_balanced_weekend.json'
    ))

    batch.append((
        'opt_unpleasant_fairness',
        with_strategy(
            build_optimization_config('minimize_undertime', input_data,
                                      custom_weights={'unpopular_job_violation': 75.0, 'target_hours_undertime': 1.5}),
            'opt_unpleasant_fairness',
            'Unpleasant job fairness priority',
            'Spreads unpleasant work as evenly as possible.'
        ),
        'result_opt_unpleasant_fairness.json'
    ))

    batch.append((
        'opt_balanced_mixed',
        with_strategy(
            build_optimization_config('minimize_undertime', input_data,
                                      custom_weights={
                                          'fairness_violation': 30.0,
                                          'weekend_preference_weight': 30.0,
                                          'unpopular_job_violation': 30.0,
                                          'time_preference_weight': 3.0,
                                          'target_hours_undertime': 2.0,
                                      }),
            'opt_balanced_mixed',
            'Balanced mixed priorities',
            'Uses a broad weighting mix across hours, preferences, fairness days, and unpleasant work.'
        ),
        'result_opt_balanced_mixed.json'
    ))

    constraints = get_auto_filled_constraints(input_data)
    if constraints.get('enforce_supervision', False):
        for threshold in [0.75, 0.5]:
            label_percent = int(threshold * 100)
            batch.append((
                f'opt_supervision_overlap_{label_percent}',
                with_strategy(
                    build_optimization_config(
                        'minimize_undertime',
                        input_data,
                        custom_weights={'time_preference_weight': 2.0, 'target_hours_undertime': 2.0},
                        supervision_overlap_threshold=threshold,
                    ),
                    f'opt_supervision_overlap_{label_percent}',
                    f'Supervision {label_percent}% overlap',
                    'Allows a lower expert overlap threshold while keeping demand strict.'
                ),
                f'result_opt_supervision_overlap_{label_percent}.json'
            ))

    if demand_caps.should_offer_raised_caps(input_data):
        batch.append((demand_caps.TASK_NAME, build_raised_caps_config(input_data), 'result_opt_raised_caps.json'))

    if staffing_relations.should_offer_relaxed_relations(input_data):
        batch.append((staffing_relations.TASK_NAME, build_relaxed_relations_config(input_data),
                      'result_opt_relaxed_relations.json'))

    return batch


# The raised-caps alternative's weights.
RAISED_CAPS_UNDERTIME_WEIGHT = 12.0
DEMAND_OVER_CAP_WEIGHT = 4.0


def build_raised_caps_config(input_data):
    config = build_optimization_config(
        'minimize_undertime',
        input_data,
        custom_weights={
            'target_hours_undertime': RAISED_CAPS_UNDERTIME_WEIGHT,
            'demand_over_cap': DEMAND_OVER_CAP_WEIGHT,
            'time_preference_weight': 0.5,
            'weekend_preference_weight': 1.0,
            'job_preference_weight': 0.5,
            'coworker_preference_weight': 0.5,
        },
    )
    config['raise_demand_caps'] = True
    share = int(demand_caps.RAISE_SHARE * 100)
    return with_strategy(
        config,
        demand_caps.TASK_NAME,
        'More hours: maximum raised',
        f'Goes over your maximum head count (by up to {share}%, at least one person) '
        f'where that gives people hours they want toward their target.',
    )

# Staffing relations (solver/core/staffing_relations.py).
STAFFING_RELATION_PREFERRED_BASE_WEIGHT = 10.0
STAFFING_RELATION_PREFERRED_HOURS_WEIGHT = 2.0
STAFFING_RELATION_RELAX_WEIGHT = 1000.0
# The relaxed-relations alternative: like the raised caps, hours dominate
# (12 per undertime hour) and a breach costs 4 per person-hour, so a ratio is
# only bent where that buys someone hours toward their target — never for a
# preference swap (the preferences are turned down below one breach-hour).
RELAXED_RELATIONS_UNDERTIME_WEIGHT = 12.0
STAFFING_RELATION_ALT_WEIGHT = 4.0


def build_relaxed_relations_config(input_data):
    config = build_optimization_config(
        'minimize_undertime',
        input_data,
        custom_weights={
            'target_hours_undertime': RELAXED_RELATIONS_UNDERTIME_WEIGHT,
            'staffing_relation_violation': STAFFING_RELATION_ALT_WEIGHT,
            'time_preference_weight': 0.5,
            'weekend_preference_weight': 1.0,
            'job_preference_weight': 0.5,
            'coworker_preference_weight': 0.5,
        },
    )
    config['relax_staffing_relations'] = True
    return with_strategy(
        config,
        staffing_relations.TASK_NAME,
        'More hours: staffing ratio bent',
        'Breaks a staffing ratio you set where that gives people hours they want toward their target.',
    )


def as_demand_relaxed_optimization_task(task, input_data=None):
    """Mirror one strict optimization task as a demand-relaxed task."""
    name, config, output_filename = task
    relaxed = copy.deepcopy(config)
    relaxed['slack_mode'] = 'protect_workers'
    relaxed['time_limit_seconds'] = relaxation_time_limit(input_data)
    weights = relaxed.setdefault('objective', {}).setdefault('penalty_weights', {})
    weights['demand_under_coverage'] = DEMAND_RELAX_DOMINANT_WEIGHT
    weights['staffing_relation_violation'] = STAFFING_RELATION_RELAX_WEIGHT

    suffix = name[len('opt_'):] if name.startswith('opt_') else name
    relaxed_name = f"relax_demand_{suffix}"
    file_suffix = (
        output_filename[len('result_opt_'):]
        if output_filename.startswith('result_opt_')
        else output_filename
    )
    relaxed_filename = f"result_relax_demand_{file_suffix}"

    base_strategy = config.get('strategy') if isinstance(config.get('strategy'), dict) else {}
    label = base_strategy.get('label', name)
    description = base_strategy.get('description', name)
    # Re-stamp strategy metadata so label/weights/slack reflect the relaxed config.
    relaxed = with_strategy(
        relaxed,
        relaxed_name,
        label,
        f"{description} Demand may be left under-covered (minimised first) to keep worker rules intact.",
    )
    return (relaxed_name, relaxed, relaxed_filename)

def get_demand_relaxation_optimization_batch(input_data):
    """Demand-relaxed twin of the full optimization batch."""
    # The relaxed-relations alternative has no twin: every demand-relaxed task
    # already softens the hard relations.
    return [
        as_demand_relaxed_optimization_task(task, input_data)
        for task in get_optimization_batch(input_data)
        if task[0] != staffing_relations.TASK_NAME
    ]

def get_relaxation_batch(input_data):
    """Tasks to run if strict checks FAIL."""
    tasks = list(get_demand_relaxation_optimization_batch(input_data))

    # Relax worker constraints (keep demand strict) — covers worker-rule infeasibility.
    tasks.append(('relax_worker_constraints', build_worker_relaxation_config(input_data), 'result_relax_worker_constraints.json'))

    # Relax supervision (grid search: 50%, 25%, 0%) — only if supervision is active.
    constraints = get_auto_filled_constraints(input_data)
    if constraints.get('enforce_supervision', False):
        for threshold in [0.5, 0.25, 0.0]:
            name = f"relax_supervision_{int(threshold*100)}"
            config = build_dropped_supervision_constraint_config(threshold, input_data)
            tasks.append((name, config, f"result_{name}.json"))

    return tasks


# 3b.

_CONSTRAINT_SLACK = ('cover_demand', 'balanced')


def payload_facts(data):
    """The data-presence facts the in-play rules read, computed once per
    payload (the time-preference lookup normalises every person's matrix)."""
    relations = [r for r in (data or {}).get('staffingRelations') or [] if isinstance(r, dict)]
    return {
        'hard_relations': any(r.get('strength') != 'preferred' for r in relations),
        'preferred_relations': any(r.get('strength') == 'preferred' for r in relations),
        'shift_counts': any(isinstance(p, dict) and p.get('shiftCount') for p in (data or {}).get('persons') or []),
        'time_preferences': bool(pf.build_time_preference_lookup(data or {})),
    }


def _optimizing(config):
    return config.get('optimization_mode') != 'none'


# key -> (default weight, in_play(config, facts)); see the comment above. The
# conditions are build_and_solve_model's own gates (section numbers there);
# `facts` is payload_facts(data).
OBJECTIVE_TERMS = {
    # 6. demand under-coverage (demand + pooled demand-group slack)
    'demand_under_coverage': (None, lambda c, d: c.get('slack_mode') in ('protect_workers', 'balanced')),
    # 6. the raised-caps task's over-cap person-hours (raise_demand_caps is in the signature)
    'demand_over_cap': (1.0, lambda c, d: bool(c.get('raise_demand_caps'))),
    # 6. HARD staffing relations, slackened in the demand-relaxed tasks / the alternative
    'staffing_relation_violation': (
        pf.STAFFING_RELATION_RELAX_WEIGHT,
        lambda c, d: d['hard_relations'] and (
            bool(c.get('relax_staffing_relations')) or c.get('slack_mode') in ('protect_workers', 'balanced'))),
    # 6. PREFERRED staffing relations (always soft)
    'staffing_relation_preferred': (pf.STAFFING_RELATION_PREFERRED_WEIGHT,
                                    lambda c, d: d['preferred_relations']),
    # 7. overtime slack
    'target_hours_overtime': (None, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK),
    # 7b. wanted shift count slack
    'shift_count_violation': (10, lambda c, d: c.get('slack_mode') != 'none' and d['shift_counts']),
    # 8. undertime (minimize_undertime only)
    'target_hours_undertime': (1.0, lambda c, d: c.get('optimization_mode') == 'minimize_undertime'),
    # 8. the fair-shortfall minimax (weight `or 0`)
    'target_hours_undertime_max': (0, lambda c, d: c.get('optimization_mode') == 'minimize_undertime'),
    # 9. rest slack (fast mode only; accurate mode keeps rest hard)
    'rest_time_violation': (None, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                            and bool(c.get('enforce_rest_time'))
                            and c.get('solve_mode', 'one_shift_per_day') != 'rest_time_only'),
    # 10. free days slack
    'free_days_violation': (None, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                            and bool(c.get('enforce_free_days'))),
    # 10.1 consecutive free days slack (weekday-off formulation only)
    'consecutive_days_violation': (None, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                                   and bool(c.get('enforce_free_days'))
                                   and not c.get('fairness_active', False)
                                   and bool(c.get('enforce_consecutive_free'))),
    # 10.3 max consecutive work days slack
    'max_consecutive_work_violation': (100.0, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                                       and bool(c.get('enforce_max_consecutive_work'))),
    # 11. supervision slack
    'supervision_violation': (None, lambda c, d: bool(c.get('enforce_supervision')) and c.get('slack_mode') in (
        'cover_demand', 'balanced', 'relax_supervision')),
    # 11.5 coworker preferences
    'coworker_preference_weight': (1.0, lambda c, d: _optimizing(c) and bool(c.get('coworker_preferences'))),
    # 11.6 job preferences
    'job_preference_weight': (1.0, lambda c, d: _optimizing(c) and bool(c.get('job_preferences'))),
    # 12. unpleasant-job minimax (weight `or 1.0`, see _effective_weight)
    'unpopular_job_violation': (1.0, lambda c, d: _optimizing(c) and bool(c.get('unpopular_job'))),
    # 13. max weekend days slack
    'max_weekend_days_violation': (1000.0, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                                   and bool(c.get('enforce_max_weekend_days'))),
    # 13.5 max special days slack (falls back to the weekend weight, see _effective_weight)
    'max_special_fairness_days_violation': (1000.0, lambda c, d: c.get('slack_mode') in _CONSTRAINT_SLACK
                                            and bool(c.get('enforce_max_special_fairness_days'))),
    # 14. weekend / special-day fairness groups
    'fairness_violation': (None, lambda c, d: _optimizing(c) and bool(c.get('fairness_groups'))),
    # 15. weekend preferences
    'weekend_preference_weight': (10.0, lambda c, d: _optimizing(c) and bool(c.get('weekend_preferences'))),
    # 15.1 time preferences (default 0: no term unless the task names a weight)
    'time_preference_weight': (0, lambda c, d: _optimizing(c) and d['time_preferences']),
}

# Config keys that do not change the optimisation problem (metadata, runtime
# hooks, and the warm start, which only hands SCIP a starting point).
_SIGNATURE_IGNORED_KEYS = {'objective', 'strategy', '_cancel_event', 'scip_verbose', 'trace_incumbents',
                           'warm_start', 'scip_params', 'scip_params_min_patterns',
                           '_stop_event', '_interim'}


def _effective_weight(key, weights):
    default = OBJECTIVE_TERMS[key][0]
    if key == 'unpopular_job_violation':
        return weights.get(key) or 1.0
    if key == 'max_special_fairness_days_violation' and key not in weights:
        return weights.get('max_weekend_days_violation', 1000.0)
    if key == 'target_hours_undertime_max':
        return weights.get(key, 0) or 0
    if default is None:
        return weights[key] if key in weights else 0.0
    return weights.get(key, default)


def objective_vector(config, data, facts=None):
    """{weight key: effective weight} of the objective terms in play for this
    payload (zero weights dropped: a zero-weight term adds nothing).
    Raises KeyError for a weight key the table does not know."""
    facts = facts if facts is not None else payload_facts(data)
    weights = (config.get('objective') or {}).get('penalty_weights') or {}
    unknown = set(weights) - set(OBJECTIVE_TERMS)
    if unknown:
        raise KeyError(f"objective weight key(s) {sorted(unknown)} unknown to meta_algorithm.OBJECTIVE_TERMS")
    vector = {}
    if config.get('optimization_mode') == 'minimize_total_hours':
        vector['total_hours'] = 1.0  # section 4, a fixed weight of 1
    for key, (_default, in_play) in OBJECTIVE_TERMS.items():
        if not in_play(config, facts):
            continue
        value = float(_effective_weight(key, weights) or 0.0)
        if value:
            vector[key] = value
    return vector


def constraint_signature(config):
    """The task configuration without its objective weights and metadata: two
    tasks with equal signatures build the same variables and constraints."""
    reduced = {k: v for k, v in config.items() if k not in _SIGNATURE_IGNORED_KEYS}
    if not reduced.get('enforce_supervision'):
        reduced.pop('supervision_overlap_threshold', None)  # only read with supervision on
    return json.dumps(reduced, sort_keys=True, default=str)


def positive_multiple(vector_a, vector_b, rel_tol=1e-12):
    """The factor c > 0 with vector_a == c * vector_b, or None."""
    if set(vector_a) != set(vector_b):
        return None
    if not vector_a:
        return 1.0
    key = next(iter(sorted(vector_a)))
    if vector_b[key] == 0:
        return None
    factor = vector_a[key] / vector_b[key]
    if factor <= 0:
        return None
    for k, value in vector_a.items():
        if abs(value - factor * vector_b[k]) > rel_tol * max(abs(value), 1e-300):
            return None
    return factor


def find_duplicate_tasks(task_list, data):
    """{skipped task name: (canonical task name, factor)} for every task that is
    the same problem as an EARLIER task of `task_list` (factor: this task's
    objective = factor x the canonical's). Earlier tasks win, so the batch
    order decides which name keeps the schedule."""
    duplicates = {}
    facts = payload_facts(data)
    kept = []  # (name, signature, vector)
    for name, config, _filename in task_list:
        if config.get('repair'):
            kept.append((name, None, None))
            continue
        signature = constraint_signature(config)
        vector = objective_vector(config, data, facts)
        match = None
        for kept_name, kept_signature, kept_vector in kept:
            if kept_signature != signature:
                continue
            factor = positive_multiple(vector, kept_vector)
            if factor is not None:
                match = (kept_name, factor)
                break
        if match is not None:
            duplicates[name] = match
        else:
            kept.append((name, signature, vector))
    return duplicates


# 4. EXECUTION ENGINE

def _cancelled(cancel_event):
    return cancel_event is not None and cancel_event.is_set()


def stop_requested(stop_event):
    """The owner asked to stop early (keep what was found). Never raises: a
    manager that went away reads as "not stopped"."""
    try:
        return stop_event is not None and stop_event.is_set()
    except (EOFError, BrokenPipeError, OSError):
        return False


SKIPPED_DUPLICATE_STATUS = "skipped_duplicate"
SKIPPED_CANNOT_PAY_STATUS = "skipped_cannot_pay"
STOPPED_STATUS = pf.STOPPED_STATUS                 # a running task the owner's stop interrupted
SKIPPED_STOPPED_STATUS = "skipped_stopped"         # a task that had not started when the owner stopped


class _EventSink:

    def __init__(self, on_event, started=None):
        self.on_event = on_event
        self.started = started if started is not None else time.monotonic()

    def __bool__(self):
        return self.on_event is not None

    def emit(self, kind, **fields):
        if self.on_event is None:
            return
        try:
            event = solve_events.make_event(kind, time.monotonic() - self.started, **fields)
            self.on_event(event)
        except Exception as exc:  # the caller's problem must not end the solve
            print(f"  [events] on_event failed for {kind}: {exc!r}", flush=True)


def _input_key(input_file):
    """Identifies one payload file's content for the worker's lookup cache."""
    try:
        stat = os.stat(input_file)
        return (os.path.abspath(input_file), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None


def _result_stem(filename):
    return os.path.splitext(os.path.basename(filename))[0]


def _streams_incumbents(config):
    """Does this task stream interim drafts?"""
    return not (config.get('raise_demand_caps') or config.get('relax_staffing_relations')
                or config.get('feasibility_mode') or config.get('draft_only'))


class _InterimWatcher:
    """The parent side of interim drafts: finds the files the workers wrote in
    the interim folder, reports each new one as an `incumbent` event and
    deletes the ones a newer file (or the task's end) replaced."""

    def __init__(self, interim_dir, events, batch, stems):
        self.dir = interim_dir
        self.events = events
        self.batch = batch
        self.stems = stems                    # result stem -> task name
        self.seen = {}                        # stem -> highest seq reported

    def _files(self):
        found = {}
        try:
            names = os.listdir(self.dir)
        except OSError:
            return found
        for fname in names:
            if not fname.endswith(".json"):
                continue                      # *.tmp: a write in progress
            parts = fname[:-len(".json")].rsplit(".", 1)
            if len(parts) != 2 or not parts[1].isdigit() or parts[0] not in self.stems:
                continue
            found.setdefault(parts[0], []).append((int(parts[1]), os.path.join(self.dir, fname)))
        return found

    def _remove(self, path):
        try:
            os.remove(path)
        except OSError:
            pass

    def poll(self, only=None, report=True):
        """Report the newest unreported file of every task (or of `only`)."""
        for stem, files in self._files().items():
            if only is not None and stem != only:
                continue
            files.sort()
            seq, path = files[-1]
            if report and seq > self.seen.get(stem, 0):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        meta = (json.load(f) or {}).get('interim_meta') or {}
                except (OSError, ValueError):
                    continue                  # retried on the next poll
                self.seen[stem] = seq
                self.events.emit(
                    solve_events.INCUMBENT, task=self.stems[stem], batch=self.batch, result_name=stem,
                    interim_file=path, objective=meta.get('objective'),
                    seconds=float(meta.get('seconds') or 0.0), count=int(meta.get('count') or seq),
                )
            for older_seq, older in files[:-1]:
                if older_seq <= self.seen.get(stem, 0):
                    self._remove(older)

    def finish(self, stem, has_result):
        """The task ended: report a last draft only when it left no final
        result (a stopped task), then delete all of its files."""
        if not has_result:
            self.poll(only=stem)
        for _seq, path in self._files().get(stem, []):
            self._remove(path)


def skipped_duplicate_result(canonical, factor):
    """run_batch's entry for a task skipped as a duplicate (no result file)."""
    return {'status': SKIPPED_DUPLICATE_STATUS, 'duplicate_of': canonical, 'objective_scale': factor}


OPTIMIZATION_ORDER = [
    'opt_min_undertime', 'opt_balanced_mixed', 'opt_hours_fit', 'opt_hours_fair',
    'opt_preferred_timeslots', 'opt_weekend_fairness', 'opt_balanced_weekend',
    'opt_unpleasant_fairness', 'opt_min_total_hours',
    'opt_supervision_overlap_75', 'opt_supervision_overlap_50',
]
RELAXATION_ORDER = ['relax_worker_constraints'] + [
    'relax_demand_' + name[len('opt_'):] for name in OPTIMIZATION_ORDER
] + ['relax_supervision_50', 'relax_supervision_25', 'relax_supervision_0']
_ALTERNATIVE_TASKS = {demand_caps.TASK_NAME, staffing_relations.TASK_NAME,
                      'relax_demand_' + demand_caps.TASK_NAME[len('opt_'):]}


def order_batch(task_list):
    """task_list in run order (stable for names neither list knows; the
    raised-caps / relaxed-relations alternatives always last)."""
    rank = {name: i for i, name in enumerate(OPTIMIZATION_ORDER + RELAXATION_ORDER)}

    def key(item):
        index, (name, _config, _filename) = item
        return (name in _ALTERNATIVE_TASKS, rank.get(name, len(rank)), index)

    return [task for _i, task in sorted(enumerate(task_list), key=key)]


RAISED_CAPS_WITNESSES = ('opt_min_undertime', 'opt_hours_fit')


def _is_hard_cap_witness(config):
    return (isinstance(config, dict) and config.get('slack_mode') == 'none'
            and not config.get('raise_demand_caps') and not config.get('relax_staffing_relations'))


def raised_caps_exclusion(config, data):
    """Why the skip rule cannot apply to this raised-caps task, or None."""
    if config.get('slack_mode') != 'none':
        return "demand-relaxed twin (a raise can buy demand coverage)"
    if config.get('fairness_groups'):
        return "a fairness group is in play"
    if config.get('unpopular_job'):
        return "an unpleasant job is in play"
    if payload_facts(data)['preferred_relations']:
        return "a preferred staffing relation is in play"
    if any((entry or {}).get('prefer') for entry in (config.get('coworker_preferences') or {}).values()):
        return "coworker preferences are in play"
    return None


def raised_caps_decision(config, data, finished, batch_names):
    """('skip', witness) | ('run', reason) | ('wait', [witnesses still running]).
    `finished`: {task name: (config, solve() result)} of this job so far."""
    exclusion = raised_caps_exclusion(config, data)
    if exclusion:
        return 'run', exclusion
    for name, (task_config, res) in finished.items():
        if (_is_hard_cap_witness(task_config) and isinstance(res, dict)
                and res.get('status') in SUCCESS_STATUSES
                and res.get('undertime_total') is not None and res['undertime_total'] <= 1e-9):
            return 'skip', name
    waiting = [w for w in RAISED_CAPS_WITNESSES if w in batch_names and w not in finished]
    if waiting:
        return 'wait', waiting
    return 'run', "no finished hard-cap schedule gives everyone their target hours"


PRESOLVE_LIGHT_PARAMS = {
    'constraints/linear/presolpairwise': False,
    'constraints/linear/dualpresolving': False,
}
PRESOLVE_LIGHT_MIN_PATTERNS = 20000


def presolve_settings_for(config):
    """{'scip_params', 'scip_params_min_patterns'} to merge into a task config, or {}."""
    if not speed_switches.enabled("PRESOLVE_SETTINGS") or config.get('slack_mode') != 'none':
        return {}
    if config.get('raise_demand_caps') or config.get('relax_staffing_relations'):
        return {}
    return {'scip_params': dict(PRESOLVE_LIGHT_PARAMS), 'scip_params_min_patterns': PRESOLVE_LIGHT_MIN_PATTERNS}


def _successful_schedule(res):
    return (isinstance(res, dict) and res.get('status') in SUCCESS_STATUSES
            and res.get('selected_patterns') is not None)


def warm_start_for(name, config, finished):
    """{'source', 'patterns'} for this task, or None (cold start)."""
    if not (config.get('raise_demand_caps') or config.get('relax_staffing_relations')):
        return None
    if config.get('slack_mode') != 'none' or not speed_switches.enabled("WARM_START_ALTERNATIVES"):
        return None
    baseline = finished.get('opt_min_undertime')
    if baseline and _successful_schedule(baseline[1]):
        return {'source': 'opt_min_undertime', 'patterns': baseline[1]['selected_patterns']}
    return None


QUICK_TASK_NAME = 'quick_schedule'
QUICK_RESULT_NAME = 'result_quick'
QUICK_STEP_MINUTES = 60
QUICK_MIN_PATTERNS = 20000
QUICK_TIME_LIMIT_SECONDS = 20


def estimated_pattern_count(data):
    """generate_patterns' variable count, estimated from the payload (solve_estimate's mirror)."""
    from solver.core import solve_estimate
    workload = solve_estimate.pattern_workload(data)
    return int(round(workload.active_pair_days * workload.mean_patterns))


def quick_schedule_task(data, folder):
    """(QUICK_TASK_NAME, config, file in `folder`) or None when it does not run."""
    if not speed_switches.enabled("QUICK_SCHEDULE"):
        return None
    if int(data.get('timeSlotMinutes') or pf.DEFAULT_MINUTES_PER_SLOT) >= QUICK_STEP_MINUTES:
        return None
    if estimated_pattern_count(data) < QUICK_MIN_PATTERNS:
        return None
    config = with_strategy(build_optimization_config('minimize_undertime', data), QUICK_TASK_NAME,
                           'Quick first schedule',
                           "Target hours baseline over shifts on the hour or on a demand boundary: "
                           "a first schedule while the exact strategies run.")
    config['pattern_restriction'] = {'step_minutes': QUICK_STEP_MINUTES}
    config['time_limit_seconds'] = QUICK_TIME_LIMIT_SECONDS
    config['draft_only'] = True
    return (QUICK_TASK_NAME, config, os.path.join(folder, QUICK_RESULT_NAME + '.json'))


HUNG_WORKER_SECONDS = 60
HUNG_AFTER_CANCEL_SECONDS = 10
HUNG_STATUS = 'no_solution_found'


def _end_workers(executor):
    """Kill the pool's processes (a hung SCIP answers to nothing else)."""
    for process in list((getattr(executor, '_processes', None) or {}).values()):
        process.kill()
    executor.shutdown(wait=True, cancel_futures=True)


def run_batch(input_file, task_list, max_workers=None, cancel_event=None, data=None, prior=None,
              on_event=None, batch="optimize", stop_event=None, interim_dir=None):
    """Run one batch of tasks, each in its own worker process."""
    worker_settings = solver_runtime.resolve_worker_settings(max_workers)
    results = {}
    events = on_event if isinstance(on_event, _EventSink) else _EventSink(on_event)
    if data is None:
        data = load_data(input_file)
    if speed_switches.enabled("TASK_ORDER"):
        task_list = order_batch(task_list)
    if speed_switches.enabled("SKIP_DUPLICATES") and len(task_list) > 1:
        duplicates = find_duplicate_tasks(task_list, data)
        stems = {name: _result_stem(fname) for name, _c, fname in task_list}
        for name, (canonical, factor) in duplicates.items():
            results[name] = skipped_duplicate_result(canonical, factor)
            print(
                f"  [{name}] Skipped. Status: {SKIPPED_DUPLICATE_STATUS}; gap=n/a "
                f"(same problem as {canonical} for these inputs: same constraints, "
                f"objective {factor:g} x {canonical}'s once the terms not in play are left out)",
                flush=True,
            )
            events.emit(solve_events.TASK_FINISHED, task=name, batch=batch, result_name=stems[name],
                        status=SKIPPED_DUPLICATE_STATUS, result_file=None, duplicate_of=canonical)
        task_list = [task for task in task_list if task[0] not in duplicates]
    print(f"--- Running batch of {len(task_list)} tasks (Relaxation/Standard) ---", flush=True)
    print(f"Tasks: {', '.join([t[0] for t in task_list])}", flush=True)
    print_task_plan(task_list, worker_settings)

    configs = {name: conf for name, conf, _ in task_list}
    filenames = {name: fname for name, _, fname in task_list}
    batch_names = set(configs) | set(results)
    # Finished tasks of this job with their configs: warm-start sources and
    # raised-caps witnesses. A skipped duplicate counts as finished (the task
    # it equals carries the schedule).
    finished = dict(prior or {})
    for name in results:
        finished[name] = (None, results[name])
    hold_raised = speed_switches.enabled("SKIP_RAISED_CAPS")
    pending = [name for name, _, _ in task_list]
    stems = {name: _result_stem(fname) for name, fname in filenames.items()}
    # Interim drafts only when someone listens (an on_event) and has a folder for them.
    streaming = bool(events) and bool(interim_dir) and speed_switches.enabled("INTERIM_DRAFTS")
    watcher = None
    if streaming:
        os.makedirs(interim_dir, exist_ok=True)
        watcher = _InterimWatcher(interim_dir, events, batch,
                                  {stems[n]: n for n in configs if _streams_incumbents(configs[n])})

    executor = ProcessPoolExecutor(max_workers=worker_settings.effective)
    try:
        future_to_name = {}
        deadlines = {}

        def submit(name, again=False):
            conf = {**configs[name], '_cancel_event': cancel_event, **presolve_settings_for(configs[name])}
            if stop_event is not None:
                conf['_stop_event'] = stop_event
            if watcher is not None and stems[name] in watcher.stems:
                conf['_interim'] = {'dir': interim_dir, 'stem': stems[name], 'task': name,
                                    'throttle': INTERIM_THROTTLE_SECONDS, 'min_age': INTERIM_MIN_TASK_SECONDS,
                                    'input_key': _input_key(input_file)}
            warm = warm_start_for(name, conf, finished)
            if warm is not None:
                conf['warm_start'] = warm
                print(f"  [{name}] warm start from {warm['source']} ({len(warm['patterns'])} shifts)", flush=True)
            args = {'input_file': input_file, 'config': conf, 'output_filename': filenames[name]}
            future_to_name[executor.submit(solve_wrapper, args)] = name
            limit = conf.get('time_limit_seconds')
            deadlines[name] = time.monotonic() + limit + HUNG_WORKER_SECONDS if limit else float('inf')
            if again:
                return
            events.emit(solve_events.TASK_STARTED, task=name, batch=batch, result_name=stems[name])

        def fill_worker_slots():
            index = 0
            while (index < len(pending) and len(future_to_name) < worker_settings.effective
                   and not _cancelled(cancel_event) and not stop_requested(stop_event)):
                name = pending[index]
                if hold_raised and configs[name].get('raise_demand_caps'):
                    verdict, why = raised_caps_decision(configs[name], data, finished, batch_names)
                    if (verdict == 'wait' and not future_to_name
                            and all(configs[p].get('raise_demand_caps') for p in pending)):
                        # Nothing runs and only held tasks are left: never leave the
                        # pool idle on a hold (a held task would otherwise never run).
                        verdict, why = 'run', f"waited for {why}, nothing else to run"
                    if verdict == 'wait':
                        index += 1
                        continue
                    if verdict == 'skip':
                        pending.pop(index)
                        results[name] = {'status': SKIPPED_CANNOT_PAY_STATUS, 'witness': why}
                        print(
                            f"  [{name}] Skipped. Status: {SKIPPED_CANNOT_PAY_STATUS}; gap=n/a "
                            f"({why}'s schedule already gives everyone with target hours their full "
                            f"target, and target hours are a hard limit: no raise can give anyone more)",
                            flush=True,
                        )
                        events.emit(solve_events.TASK_FINISHED, task=name, batch=batch, result_name=stems[name],
                                    status=SKIPPED_CANNOT_PAY_STATUS, result_file=None, witness=why)
                        continue
                pending.pop(index)
                submit(name)

        fill_worker_slots()
        while future_to_name:
            if _cancelled(cancel_event):
                for running in future_to_name:
                    running.cancel()
                # The workers watch the cancel themselves; a hung one does not.
                if wait(tuple(future_to_name), timeout=HUNG_AFTER_CANCEL_SECONDS).not_done:
                    _end_workers(executor)
                raise solver_runtime.SolverCancelledError("Solve cancelled.")
            # Streaming: wake up every INTERIM_POLL_SECONDS to pick up new drafts.
            done, _ = wait(tuple(future_to_name), return_when=FIRST_COMPLETED,
                           timeout=INTERIM_POLL_SECONDS)
            if stop_requested(stop_event):
                latest = time.monotonic() + HUNG_AFTER_CANCEL_SECONDS
                deadlines = {name: min(at, latest) for name, at in deadlines.items()}
            hung = [] if done else [n for n in future_to_name.values() if time.monotonic() > deadlines[n]]
            if hung:
                _end_workers(executor)
                executor = ProcessPoolExecutor(max_workers=worker_settings.effective)
                running = list(future_to_name.values())
                future_to_name.clear()
                for name in running:
                    if name not in hung:
                        submit(name, again=True)
                        continue
                    # After a stop it is a stopped task like any other: the job ends with the
                    # schedules verified so far instead of failing (DraftKeeper, _run_solver_for_job).
                    ignored, status = (("the stop", STOPPED_STATUS) if stop_requested(stop_event)
                                       else ("its time limit", HUNG_STATUS))
                    print(f"  [{name}] Finished. Status: {status}; gap=None (SCIP ignored {ignored} and was ended)",
                          flush=True)
                    results[name] = {'status': status, 'error_message': f'SCIP ignored {ignored}'}
                    finished[name] = (configs[name], results[name])
                    if watcher is not None and stems[name] in watcher.stems:
                        watcher.finish(stems[name], has_result=False)
                    events.emit(solve_events.TASK_FINISHED, task=name, batch=batch, result_name=stems[name],
                                status=status, result_file=None, draft_file=None)
            # Finished tasks first (a draft their final result replaced is not
            # reported), then the drafts of the tasks still running.
            for future in done:
                name = future_to_name.pop(future)
                try:
                    res = future.result()
                except BrokenProcessPool as e:
                    message = solver_runtime.process_termination_error_message(e)
                    print(f"!!! [{name}] {message}", flush=True)
                    raise solver_runtime.SolverProcessTerminatedError(message) from e
                except Exception as e:
                    if solver_runtime.is_process_termination_error(e):
                        message = solver_runtime.process_termination_error_message(e)
                        print(f"!!! [{name}] {message}", flush=True)
                        raise solver_runtime.SolverProcessTerminatedError(message) from e
                    res = {'status': 'error', 'error_message': str(e)}
                results[name] = res
                finished[name] = (configs[name], res)
                gap = res.get('gap')
                solve_time = res.get('solve_time')
                print(
                    f"  [{name}] Finished. Status: {res['status']}; "
                    f"solve_time={solve_time:.2f}s; gap={gap}" if isinstance(solve_time, (int, float))
                    else f"  [{name}] Finished. Status: {res['status']}; gap={gap}",
                    flush=True,
                )
                # solve() wrote a result file iff it returned the schedule's patterns.
                result_file = filenames[name] if res.get('selected_patterns') is not None else None
                draft_file = None
                if configs[name].get('draft_only'):
                    draft_file, result_file = result_file, None
                if watcher is not None and stems[name] in watcher.stems:
                    watcher.finish(stems[name], has_result=result_file is not None)
                events.emit(solve_events.TASK_FINISHED, task=name, batch=batch, result_name=stems[name],
                            status=str(res.get('status')), result_file=result_file, draft_file=draft_file)
            if watcher is not None:
                watcher.poll()
            fill_worker_slots()
    finally:
        executor.shutdown(wait=True)

    if _cancelled(cancel_event):
        raise solver_runtime.SolverCancelledError("Solve cancelled.")
    if stop_requested(stop_event):
        for name in pending:
            results[name] = {'status': SKIPPED_STOPPED_STATUS}
            print(f"  [{name}] Skipped. Status: {SKIPPED_STOPPED_STATUS}; gap=n/a (stopped early)", flush=True)
            events.emit(solve_events.TASK_FINISHED, task=name, batch=batch, result_name=stems[name],
                        status=SKIPPED_STOPPED_STATUS, result_file=None)
    return results


def _task_statuses(batch_results):
    """{task_name: scip_status} from a run_batch() return, skipping anything
    that reported no status."""
    out = {}
    for name, res in (batch_results or {}).items():
        if isinstance(res, dict) and res.get('status'):
            out[name] = res['status']
    return out


def interim_dir_for(output_dir):
    """Where a run's interim drafts go: a SIBLING of the result folder, so no
    reader of final results (they glob *.json inside it) ever sees one."""
    return os.path.normpath(output_dir) + INTERIM_SUFFIX


def run_meta_algorithm(input_file, output_dir=None, max_workers=None, cancel_event=None,
                       preflight=None, skip_strict_on_preflight=True, on_event=None, stop_event=None):
    """Run the pre-check, the strict check, then either the optimization or the
    relaxation batch, reporting progress to `on_event` and stopping early on
    `stop_event` (see below and solve_events.py)."""
    events = _EventSink(on_event)
    interim_dir = None
    if events and speed_switches.enabled("INTERIM_DRAFTS"):
        interim_dir = interim_dir_for(output_dir) if output_dir else tempfile.mkdtemp(prefix="solve_interim_")
        os.makedirs(interim_dir, exist_ok=True)
    quick_dir = None
    if speed_switches.enabled("QUICK_SCHEDULE"):
        quick_dir = interim_dir or tempfile.mkdtemp(prefix="solve_quick_")
    try:
        return _run_meta_algorithm(input_file, output_dir, max_workers, cancel_event, preflight,
                                   skip_strict_on_preflight, events, stop_event, interim_dir, quick_dir)
    finally:
        for folder in {interim_dir, quick_dir} - {None}:
            shutil.rmtree(folder, ignore_errors=True)


def _run_meta_algorithm(input_file, output_dir, max_workers, cancel_event, preflight,
                        skip_strict_on_preflight, events, stop_event, interim_dir, quick_dir=None):
    batch_kwargs = {'on_event': events, 'stop_event': stop_event, 'interim_dir': interim_dir}
    data = load_data(input_file)
    worker_settings = solver_runtime.resolve_worker_settings(max_workers)
    print(f"\n=== Starting Meta-Algorithm for {input_file} ===", flush=True)
    print(f"=== Solver Workers: {worker_settings.log_summary()} ===", flush=True)
    print("=== Auto-filled active constraints ===", flush=True)
    print(json.dumps(get_auto_filled_constraints(data), indent=4), flush=True)

    if preflight is None:
        try:
            preflight = pfl.run_preflight(data)
        except Exception as exc:
            print(f"[Pre-check] could not run: {exc!r}", flush=True)
            preflight = None
    if preflight is not None:
        for line in preflight.log_lines():
            print(line, flush=True)
        if output_dir:
            preflight_path = os.path.normpath(output_dir) + ".preflight.json"
            try:
                with open(preflight_path, "w", encoding="utf-8") as f:
                    json.dump(preflight.to_dict(), f, ensure_ascii=False, indent=2)
            except OSError as exc:
                print(f"[Pre-check] could not write {preflight_path}: {exc!r}", flush=True)

    print("\n[Step 1] Running Strict Check...", flush=True)

    # 1. Strict Check Task
    check_task_file = "check_strict.json"
    if output_dir:
        check_task_file = os.path.join(output_dir, check_task_file)

    strict_tasks = [('check_strict', build_strict_feasibility_config(data), check_task_file)]

    # 2. Optimization Tasks
    opt_tasks = get_optimization_batch(data)
    if output_dir:
        opt_tasks = [
            (t[0], t[1], os.path.join(output_dir, t[2]))
            for t in opt_tasks
        ]

    preflight_infeasible = (preflight is not None and preflight.proves_strict_infeasible
                            and skip_strict_on_preflight)
    if speed_switches.engine() == "rapid":
        # The Rust engine runs the whole job; None = SCIP has to (engine.py).
        from solver.core import engine
        statuses = engine.run_job(sys.modules[__name__], input_file, data, opt_tasks, strict_tasks[0], output_dir,
                                  max_workers, cancel_event, preflight_infeasible, events, stop_event, interim_dir)
        if statuses is not None:
            return statuses

    if preflight_infeasible:
        # Every blocking pre-check issue is a proof that the slack-free model
        # is infeasible; running SCIP to rediscover that costs the strict
        # budget for nothing. The synthetic status line keeps the terminal's
        # per-task list (and the harness's status map) complete.
        strict_status = "skipped_preflight_infeasible"
        print(
            f"  [check_strict] Skipped. Status: {strict_status}; gap=n/a "
            f"({preflight.blocking_count} blocking pre-check issue(s) prove the inputs "
            f"cannot be fully staffed)",
            flush=True,
        )
        task_statuses = {'check_strict': strict_status}
        events.emit(solve_events.TASK_FINISHED, task='check_strict', batch='strict',
                    result_name=_result_stem(check_task_file), status=strict_status, result_file=None)
        prior = {}
    else:
        task_statuses = {}
        quick = quick_schedule_task(data, quick_dir) if quick_dir else None
        if quick is not None:
            print("\n[Step 0] Quick first schedule (restricted pattern set)...", flush=True)
            quick_results = run_batch(input_file, [quick], max_workers=max_workers, cancel_event=cancel_event,
                                      data=data, batch='strict', **batch_kwargs)
            task_statuses.update(_task_statuses(quick_results))
            if stop_requested(stop_event):
                task_statuses['check_strict'] = SKIPPED_STOPPED_STATUS
                print(f"  [check_strict] Skipped. Status: {SKIPPED_STOPPED_STATUS}; gap=n/a (stopped early)",
                      flush=True)
                events.emit(solve_events.TASK_FINISHED, task='check_strict', batch='strict',
                            result_name=_result_stem(check_task_file), status=SKIPPED_STOPPED_STATUS,
                            result_file=None)
                print(">>> Stopped early by the owner (keeping what was found).", flush=True)
                return task_statuses
            quick_res = quick_results.get(QUICK_TASK_NAME)
            if not _successful_schedule(quick_res):
                print(f"  [{QUICK_TASK_NAME}] no quick schedule (status {(quick_res or {}).get('status')}): "
                      f"that proves nothing, the strict check runs as usual.", flush=True)
            elif speed_switches.enabled("STRICT_FROM_QUICK"):
                strict_tasks[0][1]['warm_start'] = {'source': QUICK_TASK_NAME,
                                                    'patterns': quick_res['selected_patterns']}
                strict_tasks[0][1]['zero_bound_optimal'] = True
        strict_results = run_batch(input_file, strict_tasks, max_workers=max_workers, cancel_event=cancel_event,
                                   data=data, batch='strict', **batch_kwargs)
        strict_status = strict_results.get('check_strict', {}).get('status')
        task_statuses.update(_task_statuses(strict_results))
        # The strict check's schedule: a warm start for the optimise tasks and a
        # witness for the raised-caps rule (run_batch's `prior`).
        prior = {'check_strict': (strict_tasks[0][1], strict_results.get('check_strict'))}
        if stop_requested(stop_event):
            print(">>> Stopped early by the owner (keeping what was found).", flush=True)
            return task_statuses

    verdict = classify_feasibility_status(strict_status)
    optimization_succeeded = False

    if verdict == 'feasible':
        print(">>> Strict feasibility passed.", flush=True)
    elif verdict == 'undetermined':
        print(
            f">>> Strict feasibility UNDETERMINED (status: {strict_status}). The check "
            f"hit a limit without finding a schedule AND without proving there is none, "
            f"so the instance is NOT treated as infeasible. Running the optimization "
            f"batch, which has a far larger budget per task.",
            flush=True,
        )
    else:
        print(f">>> Strict feasibility PROVED infeasible (status: {strict_status}).", flush=True)

    if verdict in ('feasible', 'undetermined'):
        print("\n[Step 2] Running Optimization Batch...", flush=True)
        opt_results = run_batch(input_file, opt_tasks, max_workers=max_workers, cancel_event=cancel_event,
                                data=data, prior=prior, batch='optimize', **batch_kwargs)
        task_statuses.update(_task_statuses(opt_results))
        optimization_succeeded = any(
            (res or {}).get('status') in SUCCESS_STATUSES for res in opt_results.values()
        )
        print(">>> Optimization tasks finished.", flush=True)
        print("\n[Step 1] Completed.", flush=True)
        if stop_requested(stop_event):
            print(">>> Stopped early by the owner (keeping what was found).", flush=True)
            return task_statuses
    else:
        for name, _, filename in opt_tasks:
            task_statuses.setdefault(name, "skipped_strict_infeasible")
            print(
                f"  [{name}] Skipped. Status: skipped_strict_infeasible; gap=n/a",
                flush=True,
            )
            events.emit(solve_events.TASK_FINISHED, task=name, batch='optimize', result_name=_result_stem(filename),
                        status="skipped_strict_infeasible", result_file=None)

    # Relaxation runs when infeasibility was PROVEN, and as the safety net when an
    # undetermined check was followed by an optimization batch that produced
    # nothing usable. A feasible verdict never falls through to relaxation.
    if verdict == 'infeasible' or (verdict == 'undetermined' and not optimization_succeeded):
        if verdict == 'undetermined':
            print(
                ">>> No optimization task produced a schedule either — falling back "
                "to the Relaxation Batch.",
                flush=True,
            )
        print(">>> Proceeding to Relaxation Batch (Shotgun Approach).", flush=True)

        # We assume standard run_batch (wait for all) for relaxation,
        # because we want to see ALL best-effort results.
        relaxation_tasks = get_relaxation_batch(data)
        if output_dir:
             relaxation_tasks = [
                (t[0], t[1], os.path.join(output_dir, t[2]))
                for t in relaxation_tasks
            ]

        relaxation_results = run_batch(input_file, relaxation_tasks, max_workers=max_workers,
                                       cancel_event=cancel_event, data=data, batch='relax', **batch_kwargs)
        task_statuses.update(_task_statuses(relaxation_results))
        print("\n[Step 2] Relaxation Batch Completed.", flush=True)
        if stop_requested(stop_event):
            print(">>> Stopped early by the owner (keeping what was found).", flush=True)
            return task_statuses

        # Last resort: every single-sided relaxation came back without a
        # schedule (demand AND worker rules both need to give). Run ONE
        # balanced task so the owner gets a best-effort timetable instead of
        # nothing (see build_balanced_relaxation_config).
        relaxation_succeeded = any(
            (res or {}).get('status') in SUCCESS_STATUSES for res in relaxation_results.values()
        )
        if not relaxation_succeeded:
            print(">>> No single-sided relaxation produced a schedule — running the balanced fallback.", flush=True)
            fallback_file = "result_relax_balanced.json"
            if output_dir:
                fallback_file = os.path.join(output_dir, fallback_file)
            fallback_tasks = [('relax_balanced', build_balanced_relaxation_config(data), fallback_file)]
            task_statuses.update(
                _task_statuses(run_batch(input_file, fallback_tasks, max_workers=max_workers,
                                         cancel_event=cancel_event, data=data, batch='fallback',
                                         **batch_kwargs))
            )
            print("\n[Step 3] Balanced Fallback Completed.", flush=True)

    return task_statuses

def run_meta_algorithm_on_file(input_file, output_root="results", max_workers=None, cancel_event=None,
                               preflight=None, skip_strict_on_preflight=True, on_event=None, stop_event=None):
    """Wrapper to run the algorithm on a single file but directing output
    to value-add subfolders."""
    base_name = os.path.splitext(os.path.basename(input_file))[0]
    instance_output_dir = os.path.join(output_root, base_name)

    # NEW PRINT STATEMENT:
    print(f"Output will be saved to: {os.path.abspath(instance_output_dir)}", flush=True)

    if not os.path.exists(instance_output_dir):
        os.makedirs(instance_output_dir)

    return run_meta_algorithm(
        input_file,
        output_dir=instance_output_dir,
        max_workers=max_workers,
        cancel_event=cancel_event,
        preflight=preflight,
        skip_strict_on_preflight=skip_strict_on_preflight,
        on_event=on_event,
        stop_event=stop_event,
    )

def process_folder(input_folder, output_folder, max_workers=None):
    """Process all JSON files in the input folder."""
    input_path = pathlib.Path(input_folder)
    files = list(input_path.glob("*.json"))

    if not files:
        print(f"No .json files found in {input_folder}")
        return

    print(f"Found {len(files)} instances in {input_folder}. Processing...")

    for i, fpath in enumerate(files, 1):
        print(f"\n\n{'='*60}")
        print(f"PROCESSING INSTANCE {i}/{len(files)}: {fpath.name}")
        print(f"{'='*60}")

        try:
            run_meta_algorithm_on_file(str(fpath), output_folder, max_workers=max_workers)
        except Exception as e:
            print(f"ERROR processing {fpath.name}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Meta-Algorithm on Test Instances")
    parser.add_argument("--input", "-i", type=str, default="benchmark_instances", help="Input file or directory")
    parser.add_argument("--output", "-o", type=str, default="results", help="Output root directory")
    parser.add_argument(
        "--parallelism",
        "-p",
        type=int,
        default=None,
        help="Requested worker processes, capped by MAX_SOLVER_WORKERS. Defaults to MAX_SOLVER_WORKERS or 1.",
    )

    args = parser.parse_args()

    if os.path.isdir(args.input):
        process_folder(args.input, args.output, max_workers=args.parallelism)
    elif os.path.isfile(args.input):
        run_meta_algorithm_on_file(args.input, args.output, max_workers=args.parallelism)
    else:
        print(f"Input path not found: {args.input}")
