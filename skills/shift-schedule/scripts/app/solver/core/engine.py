"""Runs a solve job on the Rust engine (engine, executable `rapid`)."""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import traceback

from solver.core import flexible_pattern_formulation_solver as pf
from solver.core import solve_estimate
from solver.core import solve_events
from solver.core import solver_runtime
from solver.core import speed_switches
from solver.core import verifier

BATCH_SECONDS = solve_estimate.RAPID_BATCH_SECONDS
SEED = 1
# Cores one job may use; the same input, seed and thread count give the same result.
MAX_THREADS = 4
THREADS_ENV = "SCHEDULING_SOLVER_THREADS"
SCIP_SECONDS_ENV = "SCHEDULING_SOLVER_SCIP_SECONDS"
# How long SCIP may look for a fully staffed schedule the engine neither found
# nor ruled out.
STRICT_FALLBACK_SECONDS = 30
# The engine watches its own time limit. Silent for this much longer than that, it
# hangs: it is killed and SCIP solves the job.
HANG_GRACE_SECONDS = 10.0
# The first schedule of a batch is offered as a draft at once, later ones only
# after this pause: most strategies start from the same schedule.
DRAFT_PAUSE_SECONDS = 1.0

NOT_FOUND = "no_solution_found"


class Refused(Exception):
    """The engine does not take this payload (or could not be started)."""


def _threads():
    """Search threads of the one engine process. MAX_SOLVER_WORKERS does not apply:
    it limits SCIP processes because of their memory; these threads share a few MB."""
    configured = os.environ.get(THREADS_ENV, "").strip()
    if configured.isdigit() and int(configured) > 0:
        return int(configured)
    return min(MAX_THREADS, os.cpu_count() or 1)


def _scip_seconds():
    """How long SCIP goes on with a task the engine left unproven; 0 = not at all."""
    try:
        return max(0.0, float(os.environ.get(SCIP_SECONDS_ENV) or 0))
    except ValueError:
        return 0.0


def batch_budget(payload):
    """(seconds, patience) of one batch."""
    size = len(payload.get("persons") or []) * len(payload.get("positions") or []) * int(payload.get("numDays") or 0)
    seconds = max(BATCH_SECONDS, solve_estimate.rapid_batch_seconds(size))
    longer = seconds > solve_estimate.RAPID_BATCH_SECONDS
    return seconds, max(1, round(0.8 * seconds)) if longer else 1


def _temp_json(value):
    handle, path = tempfile.mkstemp(prefix="engine_", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, default=sorted)  # sets: what preprocessing adds
    return path


def lines(exe, input_file, tasks, threads, seconds=BATCH_SECONDS, cancel_event=None, stop_event=None, start=None,
          patience=1):
    """The engine's JSON lines for tasks = [(name, config)], as they come.
    `start`: a schedule (assigned_vars) to begin from."""
    spec = [{"name": name, "config": {k: v for k, v in config.items() if not k.startswith("_")}}
            for name, config in tasks]
    process, temporary = None, []
    try:
        temporary.append(_temp_json(spec))
        command = [exe, "--input", input_file, "--tasks", temporary[0], "--time-limit", str(seconds),
                   "--threads", str(threads), "--seed", str(SEED), "--patience", str(patience), "--stop-on-stdin"]
        if start is not None:
            temporary.append(_temp_json([list(row) for row in start]))
            command += ["--start", temporary[1]]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            raise Refused(f"could not be started: {exc}") from exc
        # Pipes cannot be polled on Windows: a thread each, so neither can fill up.
        incoming = queue.Queue()
        errors = []

        def read():
            for raw in process.stdout:
                incoming.put(raw)
            incoming.put(None)

        for work in (read, lambda: errors.append(process.stderr.read())):
            threading.Thread(target=work, daemon=True).start()
        asked_to_stop = False
        heard = time.monotonic()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise solver_runtime.SolverCancelledError("Solve cancelled.")
            if not asked_to_stop and stop_event is not None and stop_event.is_set():
                asked_to_stop = True
                try:
                    process.stdin.write(b"stop\n")
                    process.stdin.flush()
                except OSError:
                    pass  # it is already finishing
            try:
                raw = incoming.get(timeout=0.05)
            except queue.Empty:
                if time.monotonic() - heard > seconds + HANG_GRACE_SECONDS:
                    raise Refused(f"silent for {time.monotonic() - heard:.0f} s") from None
                continue
            if raw is None:
                break
            line = json.loads(raw)
            if line["event"] == "refused":
                raise Refused(line["reason"])
            yield line
            heard = time.monotonic()
        code = process.wait()
        if code:
            tail = (errors[0] if errors else b"").decode("utf-8", "replace").strip()[-400:]
            raise Refused(f"ended with code {code}: {tail}")
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            for pipe in (process.stdin, process.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
        for path in temporary:
            try:
                os.remove(path)
            except OSError:
                pass


def slack_values(slacks):
    """The engine's {category: [[key parts..., value]]} in solution_values' shape."""
    return {category: {(row[0] if len(row) == 2 else tuple(row[:-1])): row[-1] for row in rows}
            for category, rows in slacks.items()}


def status_of(line):
    """The engine's verdict in the solver's status words."""
    if line["status"] == "optimal":
        # Proven best, or proven to lie within the task's optimality gap.
        return "optimal" if (line.get("gap") or 0.0) <= 1e-9 else "gaplimit"
    return {"feasible": "timelimit", "infeasible": "infeasible"}.get(line["status"], NOT_FOUND)


class _Job:
    def __init__(self, meta, exe, input_file, data, events, max_workers, cancel_event, stop_event, interim_dir):
        self.meta, self.exe, self.input_file, self.events = meta, exe, input_file, events
        self.max_workers, self.threads = max_workers, _threads()
        with open(input_file, "r", encoding="utf-8") as f:
            self.payload = json.load(f)  # as sent: what the verifier checks against
        self.cancel_event, self.stop_event, self.interim_dir = cancel_event, stop_event, interim_dir
        # As solve() prepares it in a worker process.
        jobs, targets, max_daily, ruhzeit, paid_vacation_count = meta.preprocess_data(data)
        self.data = {**data, "jobs_available": jobs, "target_hours_per_person": targets,
                     "max_daily_hours_per_person": max_daily, "ruhzeit_per_person": ruhzeit,
                     "paid_vacation_count": paid_vacation_count}
        self.targets = targets
        self.preferences = pf.build_time_preference_lookup(self.data)
        self.finished = {}
        self.statuses = {}
        self.rejected = []
        self.scip_seconds = _scip_seconds()

    def stopped(self):
        return self.meta.stop_requested(self.stop_event)

    def forget(self):
        """Remove the result files saved so far: another solver starts over."""
        for _config, result in self.finished.values():
            try:
                os.remove(result["output_filename"])
            except (KeyError, TypeError, OSError):
                pass  # never written, or the caller keeps no files

    # ------------------------------------------------------------ one batch

    def run(self, task_list, batch_of, start=None):
        """Solve (name, config, file) tasks together; {name: result} like run_batch.
        None when the strict check is among them and stays undecided: nothing is
        saved or reported then, the caller lets SCIP decide."""
        meta = self.meta
        seconds, patience = batch_budget(self.data)
        files = {name: fname for name, _c, fname in task_list}
        configs = {name: config for name, config, _f in task_list}
        stems = {name: meta._result_stem(fname) for name, fname in files.items()}
        duplicates = {}
        if meta.speed_switches.enabled("SKIP_DUPLICATES"):
            duplicates = meta.find_duplicate_tasks([t for t in task_list if t[0] != "check_strict"], self.data)
        todo = [(name, configs[name]) for name in configs if name not in duplicates]
        results = {}
        patterns = None
        draft_at = None
        drafts = 0
        held = []
        unproven = []

        def announce():
            print(f"--- Running batch of {len(todo)} tasks on the rapid engine ---", flush=True)
            print(f"Tasks: {', '.join(name for name, _ in todo)}", flush=True)
            for name, (canonical, factor) in duplicates.items():
                results[name] = meta.skipped_duplicate_result(canonical, factor)
                print(f"  [{name}] Skipped. Status: {meta.SKIPPED_DUPLICATE_STATUS}; gap=n/a "
                      f"(same problem as {canonical} for these inputs: same constraints, "
                      f"objective {factor:g} x {canonical}'s once the terms not in play are left out)", flush=True)
                self.events.emit(solve_events.TASK_FINISHED, task=name, batch=batch_of(name),
                                 result_name=stems[name], status=meta.SKIPPED_DUPLICATE_STATUS,
                                 result_file=None, duplicate_of=canonical)
            for name, config in todo:
                print(f"  queued -> {meta.describe_task_for_log(name, config)}", flush=True)
                if not config.get("raise_demand_caps"):
                    started(name)

        def started(name):
            self.events.emit(solve_events.TASK_STARTED, task=name, batch=batch_of(name), result_name=stems[name])

        # Until the strict check has its verdict nothing is reported: when it stays
        # open, SCIP decides it and all tasks run again.
        waiting = [] if "check_strict" in configs else None
        stream = lines(self.exe, self.input_file, todo, self.threads, seconds, self.cancel_event, self.stop_event, start,
                       patience)

        def decided():
            nonlocal waiting, patterns
            for line in stream:
                if line["event"] == "log":
                    patterns = line.get("patterns")
                    if waiting is None:
                        announce()
                    continue
                if waiting is not None:
                    waiting.append(line)
                    if line["event"] != "task_finished" or line["task"] != "check_strict":
                        continue
                    if line["status"] == "not_found" and not self.stopped():
                        return
                    announce()
                    waiting, early = None, waiting
                    yield from early
                else:
                    yield line

        for line in decided():
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise solver_runtime.SolverCancelledError("Solve cancelled.")
            name = line["task"]
            if line["event"] == "incumbent":
                if (self.events and self.interim_dir and meta.speed_switches.enabled("INTERIM_DRAFTS")
                        and meta._streams_incumbents(configs[name])
                        and (draft_at is None or line["seconds"] - draft_at >= DRAFT_PAUSE_SECONDS)):
                    draft_at = line["seconds"]
                    drafts += 1
                    self.draft(name, configs[name], stems[name], batch_of(name), line, drafts)
                continue
            if configs[name].get("raise_demand_caps"):
                held.append(line)  # its skip rule asks what the others found
                continue
            if self.scip_seconds and line["status"] == "feasible":
                unproven.append(line)
                drafts += 1
                if self.events and self.interim_dir and meta._streams_incumbents(configs[name]):
                    self.draft(name, configs[name], stems[name], batch_of(name), line, drafts)
                continue
            results[name] = self.finish(name, configs[name], files[name], batch_of(name), line, patterns, seconds)
        stream.close()  # an undecided batch is left early
        if waiting is not None:
            return None
        for line in held:
            name = line["task"]
            verdict, why = meta.raised_caps_decision(configs[name], self.data, self.finished, set(configs))
            if verdict == "skip" and meta.speed_switches.enabled("SKIP_RAISED_CAPS"):
                results[name] = {"status": meta.SKIPPED_CANNOT_PAY_STATUS, "witness": why}
                print(f"  [{name}] Skipped. Status: {meta.SKIPPED_CANNOT_PAY_STATUS}; gap=n/a "
                      f"({why}'s schedule already gives everyone with target hours their full "
                      f"target, and target hours are a hard limit: no raise can give anyone more)", flush=True)
                self.events.emit(solve_events.TASK_FINISHED, task=name, batch=batch_of(name),
                                 result_name=stems[name], status=meta.SKIPPED_CANNOT_PAY_STATUS,
                                 result_file=None, witness=why)
            else:
                started(name)
                if self.scip_seconds and line["status"] == "feasible":
                    unproven.append(line)
                    continue
                results[name] = self.finish(name, configs[name], files[name], batch_of(name), line, patterns, seconds)
        if unproven:
            self.go_on_with_scip(unproven, configs, files, batch_of, patterns, seconds, results)
        missing = [name for name in configs if name not in results]
        if missing:
            raise Refused(f"no answer for {', '.join(missing)}")
        self.solve_rejected(task_list, batch_of, results)
        self.statuses.update(meta._task_statuses(results))
        return results

    def go_on_with_scip(self, unproven, configs, files, batch_of, patterns, seconds, results):
        """SCIP goes on from the engine's schedules; each task keeps the better one."""
        print(f"[Engine] SCIP goes on with {len(unproven)} task(s), up to {self.scip_seconds:g} s each.", flush=True)
        folder = tempfile.mkdtemp(prefix="engine_scip_")
        try:
            tasks = [(line["task"], {**configs[line["task"]], "time_limit_seconds": self.scip_seconds,
                                     "warm_start": {"source": "rapid",
                                                    "patterns": [tuple(row) for row in line["assigned"]]}},
                      os.path.join(folder, os.path.basename(files[line["task"]]))) for line in unproven]
            found = self.meta.run_batch(self.input_file, tasks, max_workers=self.max_workers,
                                        cancel_event=self.cancel_event, data=self.data, prior=dict(self.finished),
                                        stop_event=self.stop_event)
            for line in unproven:
                name = line["task"]
                scip = found.get(name) or {}
                value, path = scip.get("objective_value"), os.path.join(folder, os.path.basename(files[name]))
                if (scip.get("selected_patterns") is not None and value is not None
                        and value < line["objective"] - 1e-6 * max(1.0, abs(line["objective"])) and self.valid(path)):
                    shutil.move(path, files[name])
                    print(f"  [{name}] SCIP found a better schedule: {value:g} instead of {line['objective']:g}", flush=True)
                    results[name] = {**scip, "output_filename": files[name]}
                    self.finished[name] = (configs[name], results[name])
                    self.events.emit(solve_events.TASK_FINISHED, task=name, batch=batch_of(name),
                                     result_name=self.meta._result_stem(files[name]), status=str(scip["status"]),
                                     result_file=files[name])
                else:
                    results[name] = self.finish(name, configs[name], files[name], batch_of(name), line, patterns, seconds)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def valid(self, path):
        with open(path, encoding="utf-8") as f:
            return not verifier.verify_solution(self.payload, json.load(f)).hard_violations

    def solve_rejected(self, task_list, batch_of, results):
        """SCIP solves the tasks whose engine schedule the verifier did not accept."""
        names, self.rejected = self.rejected, []
        for name in names:
            again = self.meta.run_batch(
                self.input_file, [task for task in task_list if task[0] == name], max_workers=self.max_workers,
                cancel_event=self.cancel_event, data=self.data, prior=dict(self.finished), batch=batch_of(name),
                on_event=self.events, stop_event=self.stop_event, interim_dir=self.interim_dir)
            results.update(again)

    # ------------------------------------------------------------ one schedule

    def result(self, status, config, line, filename, metrics, raises=None, breaches=None):
        # The grid is the thread's (solver_utils.grid); whatever ran in between on
        # this one may have read a payload on another.
        pf.configure_time_slot_minutes(self.data.get("timeSlotMinutes"))
        return self.meta.process_and_save_results(
            status, line["objective"], line["seconds"], [tuple(row) for row in line["assigned"]],
            slack_values(line["slacks"]), self.data, self.targets, config.get("optimization_mode"),
            config.get("slack_mode"), filename, solver_metrics=metrics, config=config,
            cap_raise_rows=raises, relation_breach_rows=breaches, preference_lookup=self.preferences)

    def draft(self, name, config, stem, batch, line, seq):
        """Offer a first schedule while the engine goes on."""
        result = self.result(self.meta.INTERIM_STATUS, config, line, None,
                             {"solve_time": line["seconds"], "interim": True})
        result["interim"] = True
        result["interim_meta"] = {"task": name, "seq": seq, "objective": line["objective"],
                                  "seconds": round(line["seconds"], 4), "count": 1}
        os.makedirs(self.interim_dir, exist_ok=True)
        path = os.path.join(self.interim_dir, f"{stem}.{seq:05d}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
        self.events.emit(solve_events.INCUMBENT, task=name, batch=batch, result_name=stem, interim_file=path,
                         objective=line["objective"], seconds=round(line["seconds"], 4), count=1)

    def finish(self, name, config, filename, batch, line, patterns, seconds):
        """One task's answer: its result file, its event, its entry in the job."""
        status, found = status_of(line), line.get("assigned") is not None
        stopped = self.stopped()
        if stopped and not found:
            status = self.meta.SKIPPED_STOPPED_STATUS
        gap = line.get("gap") if found else None
        metrics = {"solve_time": line["seconds"], "gap": gap, "primal_bound": line["objective"],
                   "dual_bound": line["bound"], "num_solutions": None, "num_nodes": None,
                   "num_variables": patterns, "num_constraints": None, "pattern_count": patterns,
                   "time_limit_seconds": seconds, "target_gap": config.get("optimality_gap"),
                   "timing": {"engine": "rapid", "rounds": line.get("rounds")}}
        # The wording solver_stream.parse_task_update reads (the terminal's counter).
        print(f"  [{name}] Finished. Status: {status}; solve_time={line['seconds']:.2f}s; gap={gap}", flush=True)
        raises = line.get("cap_raise_rows") if config.get("raise_demand_caps") else None
        breaches = line.get("relation_breach_rows") if config.get("relax_staffing_relations") else None
        # An offered-only alternative is kept only where it bent its rule (solve()).
        if found and raises is not None and not raises:
            print(f"  [{name}] No maximum raised: going over a cap would give nobody more hours toward "
                  f"their target, so this result is not kept.", flush=True)
            found = False
        elif found and breaches is not None and not breaches:
            print(f"  [{name}] No staffing ratio bent: breaking one would give nobody more hours toward "
                  f"their target, so this result is not kept.", flush=True)
            found = False
        saved = None
        if found:
            saved = self.result(status, config, line, None, metrics, raises, breaches)
            broken = verifier.verify_solution(self.payload, saved).hard_violations
            if broken:
                print(f"!!! [{name}] the verifier rejects this schedule ({broken[0].message}; "
                      f"{len(broken)} in all). It is not saved; SCIP solves this task.", flush=True)
                self.rejected.append(name)
                return {"status": "error", "error_message": broken[0].message}
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(saved, f, ensure_ascii=False)
        result = {"status": status, "objective_value": line["objective"], **metrics, "output_filename": filename,
                  "selected_patterns": [tuple(row) for row in line["assigned"]] if saved else None,
                  "undertime_total": (round(sum(s.get("undertime", 0) for s in saved["statistics"].values()), 4)
                                      if saved else None)}
        self.finished[name] = (config, result)
        self.events.emit(solve_events.TASK_FINISHED, task=name, batch=batch,
                         result_name=self.meta._result_stem(filename), status=status,
                         result_file=filename if saved else None)
        return result


# ---------------------------------------------------------------- shift changes

class Repairs:

    def __init__(self, data, config, baseline):
        exe = speed_switches.rapid_executable() if speed_switches.engine() == "rapid" else None
        if exe is None:
            raise Refused("not in use")
        self.process, self.files, self.lines = None, [], queue.Queue()
        try:
            task = {"name": "repair", "config": {k: v for k, v in config.items()
                                                 if not k.startswith("_") and k not in ("repair", "absolute_gap")}}
            for value in (data, [task], [[person, 1, job, duration, start] for person, job, start, duration in baseline]):
                self.files.append(_temp_json(value))
            self.process = subprocess.Popen(
                [exe, "--input", self.files[0], "--tasks", self.files[1], "--repair", self.files[2]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            threading.Thread(target=self._read, args=(self.process.stdout,), daemon=True).start()
            self.ready = self._answer(HANG_GRACE_SECONDS)
        except OSError as exc:
            self.close()
            raise Refused(f"could not be started: {exc}") from exc
        except BaseException:
            self.close()
            raise

    def _read(self, pipe):
        try:
            for raw in pipe:
                self.lines.put(raw)
        except (OSError, ValueError):
            pass  # closed
        self.lines.put(None)

    def _answer(self, seconds):
        try:
            raw = self.lines.get(timeout=seconds)
        except queue.Empty:
            raise Refused(f"silent for {seconds:.0f} s") from None
        if raw is None:
            raise Refused("ended early")
        line = json.loads(raw)
        if line["event"] == "refused":
            raise Refused(line["reason"])
        return line

    def ask(self, seconds, **question):
        try:
            self.process.stdin.write(json.dumps({**question, "seconds": seconds}).encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except OSError as exc:
            raise Refused(f"ended early: {exc}") from exc
        return self._answer(seconds + HANG_GRACE_SECONDS)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            for pipe in (self.process.stdin, self.process.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
        for path in self.files:
            try:
                os.remove(path)
            except OSError:
                pass
        self.files = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


# ---------------------------------------------------------------- the whole job

def run_job(meta, input_file, data, opt_tasks, strict_task, output_dir, max_workers, cancel_event,
            preflight_infeasible, events, stop_event, interim_dir):
    """The strict check, then the strategies or the relaxations, on the engine.
    Returns the task statuses, or None when SCIP has to run the whole job."""
    exe = speed_switches.rapid_executable()
    if exe is None:
        print("[Engine] rapid is not built on this machine: SCIP solves this job.", flush=True)
        return None
    job = None
    try:
        job = _Job(meta, exe, input_file, data, events, max_workers, cancel_event, stop_event, interim_dir)
        return _run_job(job, opt_tasks, strict_task, output_dir, preflight_infeasible)
    except solver_runtime.SolverCancelledError:
        raise
    except Refused as exc:
        print(f"[Engine] rapid cannot solve this job ({exc}): SCIP solves it.", flush=True)
    except Exception:
        # A bug on this side must not cost the owner the schedule either.
        print(f"[Engine] failed, SCIP solves this job:\n{traceback.format_exc()}", flush=True)
    if job is not None:
        job.forget()
    return None


def _run_job(job, opt_tasks, strict_task, output_dir, preflight_infeasible):
    meta = job.meta
    strict_name, strict_config, strict_file = strict_task

    def skip(tasks, status, batch, why=""):
        for name, _config, filename in tasks:
            job.statuses[name] = status
            print(f"  [{name}] Skipped. Status: {status}; gap=n/a{why}", flush=True)
            job.events.emit(solve_events.TASK_FINISHED, task=name, batch=batch,
                            result_name=meta._result_stem(filename), status=status, result_file=None)

    def succeeded(results):
        return any((res or {}).get("status") in meta.SUCCESS_STATUSES for res in results.values())

    def batch_of(name):
        return "strict" if name == strict_name else "optimize"

    if preflight_infeasible:
        skip([strict_task], "skipped_preflight_infeasible", "strict",
             " (blocking pre-check issues prove the inputs cannot be fully staffed)")
        relax = True
    else:
        print("\n[Step 1] Strict check and optimization together...", flush=True)
        tasks = [strict_task] + meta.order_batch(opt_tasks)
        results = job.run(tasks, batch_of)
        if results is None:
            results = _let_scip_decide(job, strict_task, tasks, batch_of, skip, opt_tasks)
        verdict = meta.classify_feasibility_status(job.statuses.get(strict_name))
        relax = not job.stopped() and (verdict == "infeasible" or not succeeded(results))
        print({"feasible": ">>> Strict feasibility passed.",
               "infeasible": f">>> Strict feasibility PROVED infeasible (status: {job.statuses.get(strict_name)})."}
              .get(verdict, f">>> Strict feasibility UNDETERMINED (status: {job.statuses.get(strict_name)})."), flush=True)
    if not relax:
        if job.stopped():
            print(">>> Stopped early by the owner (keeping what was found).", flush=True)
        return job.statuses
    if preflight_infeasible:
        skip(opt_tasks, "skipped_strict_infeasible", "optimize")

    print(">>> Proceeding to Relaxation Batch.", flush=True)

    def placed(tasks):
        return [(t[0], t[1], os.path.join(output_dir, t[2]) if output_dir else t[2]) for t in tasks]

    results = job.run(meta.order_batch(placed(meta.get_relaxation_batch(job.data))), lambda _name: "relax")
    if succeeded(results) or job.stopped():
        return job.statuses
    print(">>> No single-sided relaxation produced a schedule — running the balanced fallback.", flush=True)
    balanced = placed([("relax_balanced", meta.build_balanced_relaxation_config(job.data), "result_relax_balanced.json")])
    results = job.run(balanced, lambda _name: "fallback")
    if not succeeded(results) and not job.stopped():
        results = meta.run_batch(job.input_file, balanced, max_workers=job.max_workers, cancel_event=job.cancel_event,
                                 data=job.data, batch="fallback", on_event=job.events, stop_event=job.stop_event,
                                 interim_dir=job.interim_dir)
        job.statuses.update(meta._task_statuses(results))
    return job.statuses


def _let_scip_decide(job, strict_task, tasks, batch_of, skip, opt_tasks):
    """The engine found no fully staffed schedule and no proof that none exists."""
    meta = job.meta
    name, config, filename = strict_task
    print(f"[Engine] no fully staffed schedule found, none ruled out: SCIP decides "
          f"(up to {STRICT_FALLBACK_SECONDS} s).", flush=True)
    limited = {**config, "time_limit_seconds": min(STRICT_FALLBACK_SECONDS,
                                                   config.get("time_limit_seconds") or STRICT_FALLBACK_SECONDS)}
    results = meta.run_batch(job.input_file, [(name, limited, filename)], max_workers=job.max_workers,
                             cancel_event=job.cancel_event, data=job.data, batch="strict", on_event=job.events,
                             stop_event=job.stop_event, interim_dir=None)
    job.statuses.update(meta._task_statuses(results))
    found = results.get(name) or {}
    verdict = meta.classify_feasibility_status(found.get("status"))
    if job.stopped():
        skip(opt_tasks, meta.SKIPPED_STOPPED_STATUS, "optimize", " (stopped early)")
        return {}
    if verdict == "feasible" and found.get("selected_patterns"):
        job.finished[name] = (config, found)
        return job.run([task for task in tasks if task[0] != name], batch_of, start=found["selected_patterns"])
    skip(opt_tasks, "skipped_strict_infeasible" if verdict == "infeasible" else NOT_FOUND, "optimize")
    return {}
