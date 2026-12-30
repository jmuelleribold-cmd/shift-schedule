"""Date-range helpers for flexible planning periods (solve windows)."""
from __future__ import annotations

import calendar
import datetime as _dt
import re


_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def parse_iso_date(value: object) -> _dt.date | None:
    """Parse a strict "YYYY-MM-DD" string; None for anything else."""
    if isinstance(value, _dt.date) and not isinstance(value, _dt.datetime):
        return value
    if not isinstance(value, str):
        return None
    match = _ISO_DATE_RE.match(value.strip())
    if not match:
        return None
    try:
        return _dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def iso_date(value: _dt.date) -> str:
    return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"


def month_range(year: int, month: int) -> tuple[_dt.date, _dt.date]:
    """First and last day of a calendar month."""
    last = calendar.monthrange(year, month)[1]
    return _dt.date(year, month, 1), _dt.date(year, month, last)


def period_start_date(period) -> _dt.date:
    """The period's start date (falls back to the 1st of its anchor month)."""
    parsed = parse_iso_date(getattr(period, "start_date", None))
    if parsed is not None:
        return parsed
    return _dt.date(int(period.year), int(period.month), 1)


def period_end_date(period) -> _dt.date:
    """The period's end date (falls back to the last day of its anchor month)."""
    parsed = parse_iso_date(getattr(period, "end_date", None))
    if parsed is not None:
        return parsed
    return month_range(int(period.year), int(period.month))[1]


def period_num_days(period) -> int:
    return (period_end_date(period) - period_start_date(period)).days + 1


def period_dates(period) -> list[_dt.date]:
    """Every date in the period, in order. Index i corresponds to period-day i+1."""
    start = period_start_date(period)
    return [start + _dt.timedelta(days=i) for i in range(period_num_days(period))]
