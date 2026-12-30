"""What a running solve reports: started, finished, a better schedule."""
from __future__ import annotations

from typing import Any

TASK_STARTED = "task_started"
TASK_FINISHED = "task_finished"
INCUMBENT = "incumbent"
IMPROVEMENT_STEP = "improvement_step"

BATCHES = ("strict", "optimize", "relax", "fallback")

# kind -> (required fields, optional fields); `event` and `elapsed` are always required.
EVENT_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    TASK_STARTED: (("task", "batch", "result_name"), ()),
    TASK_FINISHED: (("task", "batch", "result_name", "status", "result_file"),
                    ("duplicate_of", "witness", "draft_file")),
    INCUMBENT: (("task", "batch", "result_name", "interim_file", "objective", "seconds", "count"), ()),
    IMPROVEMENT_STEP: (("source", "step", "result_name", "result_file", "objective", "seconds"), ("base",)),
}

_NUMBER = (int, float)


def _check_types(kind: str, event: dict[str, Any]) -> None:
    def need(field, types, allow_none=False):
        value = event.get(field)
        if value is None and allow_none:
            return
        if isinstance(value, bool) or not isinstance(value, types):
            raise ValueError(f"{kind}.{field} must be {types}, got {value!r}")

    need("elapsed", _NUMBER)
    if "batch" in event and event["batch"] not in BATCHES:
        raise ValueError(f"{kind}.batch must be one of {BATCHES}, got {event['batch']!r}")
    for field in ("task", "result_name", "status", "source", "duplicate_of", "witness", "base", "draft_file"):
        if field in event:
            need(field, str)
    if kind == TASK_FINISHED:
        need("result_file", str, allow_none=True)
    if kind == INCUMBENT:
        need("interim_file", str)
        need("objective", _NUMBER, allow_none=True)
        need("seconds", _NUMBER)
        need("count", int)
    if kind == IMPROVEMENT_STEP:
        need("result_file", str)
        need("objective", _NUMBER, allow_none=True)
        need("seconds", _NUMBER)
        need("step", int)
        if event["step"] < 1:
            raise ValueError(f"{kind}.step starts at 1, got {event['step']!r}")


def validate_event(event: Any) -> dict[str, Any]:
    """`event` if it is a well-formed event of a known kind, else ValueError."""
    if not isinstance(event, dict):
        raise ValueError(f"an event is a dict, got {type(event).__name__}")
    kind = event.get("event")
    if kind not in EVENT_FIELDS:
        raise ValueError(f"unknown event kind {kind!r}; known: {sorted(EVENT_FIELDS)}")
    required, optional = EVENT_FIELDS[kind]
    missing = [f for f in ("event", "elapsed") + required if f not in event]
    if missing:
        raise ValueError(f"{kind} is missing {missing}")
    unknown = sorted(set(event) - {"event", "elapsed"} - set(required) - set(optional))
    if unknown:
        raise ValueError(f"{kind} has unknown fields {unknown}")
    _check_types(kind, event)
    return event


def make_event(kind: str, elapsed: float, **fields: Any) -> dict[str, Any]:
    """A checked event dict (None-valued optional fields are left out)."""
    event = {"event": kind, "elapsed": round(float(elapsed), 4)}
    _required, optional = EVENT_FIELDS.get(kind, ((), ()))
    for name, value in fields.items():
        if value is None and name in optional:
            continue
        event[name] = value
    return validate_event(event)
