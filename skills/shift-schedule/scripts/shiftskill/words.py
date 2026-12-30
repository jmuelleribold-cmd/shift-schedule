"""Days, dates and times as people write them in the project file."""
from __future__ import annotations

import datetime as dt
import re

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LATEST = 36 * 60  # a shift belongs to the day it starts on and ends by 12:00 the next day


class InputError(Exception):
    """Something in the input that the assistant has to correct. The text says what."""


def days_of(text: str) -> list[int]:
    """"Mon-Fri", "Sat,Sun", "Fri-Mon" or "daily" -> 0 (Monday) to 6."""
    if text.strip().lower() in ("daily", "every day", "all"):
        return list(range(7))
    found: list[int] = []
    for part in text.split(","):
        ends = [_day(word) for word in part.split("-")]
        if len(ends) > 2:
            raise InputError(f'"{text}" is no list of days. Write "Mon-Fri" or "Mon,Wed".')
        day = ends[0]
        found.append(day)
        while day != ends[-1]:
            day = (day + 1) % 7
            found.append(day)
    return sorted(set(found))


def _day(word: str) -> int:
    name = word.strip()[:3].title()
    if name not in DAYS:
        raise InputError(f'"{word.strip()}" is no day. Use {", ".join(DAYS)}.')
    return DAYS.index(name)


def minutes(text: str) -> int:
    match = re.fullmatch(r"\s*(\d{1,2}):([0-5]\d)\s*", str(text))
    if not match or int(match[1]) * 60 + int(match[2]) > LATEST:
        raise InputError(f'"{text}" is no time. Write it like 09:30.')
    return int(match[1]) * 60 + int(match[2])


def day_text(date: dt.date) -> str:
    """"Fri 2027-01-08": with the weekday, because an assistant that has to work it out can get it wrong."""
    return f"{DAYS[date.weekday()]} {date.isoformat()}"


def clock(value: int) -> str:
    return f"{value // 60:02d}:{value % 60:02d}"


def span_of(text: str) -> tuple[int, int]:
    """"22:00-06:00" -> minutes from 00:00 of its day (1320, 1800)."""
    if text.strip().lower() == "all day":
        return 0, 24 * 60
    parts = text.split("-")
    if len(parts) != 2:
        raise InputError(f'"{text}" is no time range. Write "09:00-17:00", "all day" or "off".')
    start, end = minutes(parts[0]), minutes(parts[1])
    if end <= start:
        end += 24 * 60
    if end > LATEST:
        raise InputError(f'"{text}" ends later than 12:00 the next day. That is the latest a shift can end.')
    return start, end


def span_text(start: int, end: int) -> str:
    return f"{clock(start)}-{clock(end)}"


def spoken(text: str) -> str:
    """A stored range as people read it: "22:00-30:00" -> "22:00-06:00"."""
    if "-" not in text:
        return text
    start, end = span_of(text)
    if (start, end) == (0, 24 * 60):
        return "all day"
    if end - start > 24 * 60:  # "00:00-06:00" would read as six hours, and mean them when typed back
        return f"{clock(start)}-{clock(end)} (all day and on until {clock(end - 24 * 60)} the next morning)"
    return f"{clock(start)}-{clock(end if end <= 24 * 60 else end - 24 * 60)}"


def date_of(text: str) -> dt.date:
    try:
        return dt.date.fromisoformat(str(text).strip())
    except ValueError:
        raise InputError(f'"{text}" is no date. Write it like 2027-01-31.') from None


def dates_of(text: str) -> list[dt.date]:
    """"2027-01-05" or "2027-01-05..2027-01-09"."""
    first, _, last = text.partition("..")
    start = date_of(first)
    end = date_of(last) if last else start
    if end < start or (end - start).days > 400:
        raise InputError(f'"{text}": the last day has to come after the first.')
    return [start + dt.timedelta(days=n) for n in range((end - start).days + 1)]
