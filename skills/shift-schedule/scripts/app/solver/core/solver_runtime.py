"""Runtime resource controls shared by all solver entry points."""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MAX_SOLVER_WORKERS = 1
MAX_SOLVER_WORKERS_ENV = "MAX_SOLVER_WORKERS"

PROCESS_TERMINATION_MESSAGE = (
    "Solver worker process terminated unexpectedly. This usually means the OS "
    "killed SCIP/PySCIPOpt because it ran out of memory. Keep "
    "MAX_SOLVER_WORKERS=1 for production on small servers, reduce the input "
    "size, or add more memory/swap before retrying."
)


class SolverProcessTerminatedError(RuntimeError):
    """Raised when a child SCIP worker exits abruptly, for example after OOM."""


class SolverCancelledError(RuntimeError):
    """Raised when an owner-requested cancellation interrupts a solve."""


@dataclass(frozen=True)
class SolverWorkerSettings:
    requested: int | None
    configured: int
    cpu_count: int
    effective: int

    @property
    def requested_label(self) -> str:
        return str(self.requested) if self.requested is not None else "env/default"

    def log_summary(self) -> str:
        return (
            f"effective={self.effective}, requested={self.requested_label}, "
            f"{MAX_SOLVER_WORKERS_ENV}={self.configured}, cpu={self.cpu_count}"
        )


def _parse_positive_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"Invalid {name}={raw!r}; using {default}.", flush=True)
        return default
    if value < 1:
        print(f"Invalid {name}={raw!r}; using {default}.", flush=True)
        return default
    return value


def configured_max_solver_workers() -> int:
    return _parse_positive_int(
        os.environ.get(MAX_SOLVER_WORKERS_ENV),
        DEFAULT_MAX_SOLVER_WORKERS,
        MAX_SOLVER_WORKERS_ENV,
    )


def resolve_worker_settings(requested: int | None = None) -> SolverWorkerSettings:
    configured = configured_max_solver_workers()
    cpu_count = os.cpu_count() or 1
    normalized_requested = None
    if requested is not None:
        try:
            normalized_requested = int(requested)
        except (TypeError, ValueError):
            normalized_requested = configured
        if normalized_requested < 1:
            normalized_requested = configured

    requested_limit = normalized_requested if normalized_requested is not None else configured
    effective = max(1, min(requested_limit, configured, cpu_count))
    return SolverWorkerSettings(
        requested=normalized_requested,
        configured=configured,
        cpu_count=cpu_count,
        effective=effective,
    )


def is_process_termination_error(exc: BaseException) -> bool:
    exc_name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "brokenprocesspool" in exc_name
        or "terminated abruptly" in text
        or ("process pool" in text and "terminated" in text)
        or "killed" in text
        or "out of memory" in text
        or "oom" in text
    )


def process_termination_error_message(exc: BaseException | None = None) -> str:
    if exc is None:
        return PROCESS_TERMINATION_MESSAGE
    return f"{PROCESS_TERMINATION_MESSAGE} Original error: {type(exc).__name__}: {exc}"


def memory_error_message(exc: BaseException | None = None) -> str:
    if exc is None:
        return PROCESS_TERMINATION_MESSAGE
    return f"{PROCESS_TERMINATION_MESSAGE} Original error: {type(exc).__name__}: {exc}"
