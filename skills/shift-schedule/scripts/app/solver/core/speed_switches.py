"""Which solver runs, and the switches that make SCIP faster."""
from __future__ import annotations

import os

PREFIX = "SCHEDULING_SOLVER_"

# name -> default. A switch that did not pay was removed together with its code;
# its numbers stay in the plan.
DEFAULTS: dict[str, bool] = {
    "QUICKSUM_OBJECTIVE": True,
    "PRESOLVE_SETTINGS": True,
    "SKIP_DUPLICATES": True,
    "SKIP_RAISED_CAPS": True,
    "WARM_START_ALTERNATIVES": True,
    "TASK_ORDER": True,
    "INTERIM_DRAFTS": True,
    "QUICK_SCHEDULE": True,
    "STRICT_FROM_QUICK": True,
}

_OFF = {"0", "false", "no", "off"}
_ON = {"1", "true", "yes", "on"}


def enabled(name: str) -> bool:
    """Is speed-up `name` on? Unknown names raise (a typo must not silently
    measure the wrong thing)."""
    if name not in DEFAULTS:
        raise KeyError(f"unknown solver speed switch {name!r}; known: {sorted(DEFAULTS)}")
    raw = os.environ.get(PREFIX + name)
    if raw is None or raw.strip() == "":
        return DEFAULTS[name]
    value = raw.strip().lower()
    if value in _OFF:
        return False
    if value in _ON:
        return True
    raise ValueError(f"{PREFIX + name}={raw!r}: expected 0 or 1")


ENGINES = ("rapid", "scip")
DEFAULT_ENGINE = "rapid"
# Where the Rust engine's executable is, when not in its usual place.
RAPID_PATH_ENV = PREFIX + "RAPID_PATH"


def engine() -> str:
    """Who solves: "rapid" or "scip"."""
    value = (os.environ.get(PREFIX + "ENGINE") or DEFAULT_ENGINE).strip().lower()
    if value not in ENGINES:
        raise ValueError(f"{PREFIX}ENGINE={value!r}: expected one of {ENGINES}")
    return value


def rapid_executable() -> str | None:
    """Path of the Rust engine, or None when this machine has none (SCIP solves then)."""
    chosen = os.environ.get(RAPID_PATH_ENV)
    name = "rapid.exe" if os.name == "nt" else "rapid"
    crate = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
    paths = [chosen] if chosen else [os.path.join(crate, "bin", name), os.path.join(crate, "target", "release", name)]
    return next((path for path in paths if os.path.isfile(path)), None)
