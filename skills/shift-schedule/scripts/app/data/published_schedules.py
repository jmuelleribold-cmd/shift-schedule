"""What a published timetable says, and who its names are."""
from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from data.models import Employee, Job


def stored_timetable(owner_schedule: Any, selected: Any, results: Any) -> dict[str, Any] | None:
    """The timetable employees see: the owner-edited one, else the selected solver
    result ({person: {period day: [{time, position}]}})."""
    if isinstance(owner_schedule, dict) and owner_schedule:
        return owner_schedule
    results = results or {}
    chosen = results.get(selected) if isinstance(selected, str) else None
    if not isinstance(chosen, dict):
        chosen = next((value for value in results.values() if isinstance(value, dict)), None)
    schedule = chosen.get("schedule") if isinstance(chosen, dict) else None
    return schedule if isinstance(schedule, dict) else None


def live_ids(db: Session, account_id: str) -> dict[str, dict[str, str]]:
    """The account's current names (not archived), the oldest first on a tie."""
    out: dict[str, dict[str, str]] = {}
    for kind, model in (("people", Employee), ("jobs", Job)):
        names = out[kind] = {}
        for row in (
            db.query(model.id, model.name)
            .filter(model.account_id == account_id, model.archived.is_(False))
            .order_by(model.created_at, model.id)
        ):
            names.setdefault(row.name, row.id)
    return out


def merged_ids(current: dict[str, dict[str, str]], stored: Any) -> dict[str, dict[str, str]]:
    """Whom the names of a timetable stand for: what was kept for it wins over today's names."""
    stored = stored if isinstance(stored, dict) else {}
    return {kind: {**names, **(stored.get(kind) or {})} for kind, names in current.items()}
