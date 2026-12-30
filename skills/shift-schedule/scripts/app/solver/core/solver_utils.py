"""Shared solver helper functions."""

import datetime as _dt
import threading
from typing import Dict, Tuple

LOGICAL_DAY_END_MINUTES = 36 * 60
FORMER_DAY_END_MINUTES = 28 * 60


class SlotGrid(threading.local):
    """The time slots the calling thread works on."""

    def __init__(self):
        self.set(15)

    def set(self, minutes):
        self.MINUTES_PER_SLOT = minutes
        self.SLOTS_PER_HOUR = 60 // minutes
        self.SLOTS_PER_DAY = 24 * self.SLOTS_PER_HOUR
        self.LOGICAL_SLOTS_PER_DAY = LOGICAL_DAY_END_MINUTES // minutes
        self.HOURS_PER_SLOT = minutes / 60
        self.PREFERENCE_SLOT_COUNT = self.LOGICAL_SLOTS_PER_DAY


grid = SlotGrid()

# Cells of one day's row (demand, wishes) -> (minute the row starts at, minutes per cell).
# Looked up, never computed as day length / row length: that would shift every cell of a
# row stored while the day ended at 28:00.
DAY_ROW_LAYOUTS = {
    144: (0, 15), 72: (0, 30), 36: (0, 60),  # the whole logical day
    112: (0, 15), 56: (0, 30), 28: (0, 60),  # its first 28 hours; the rest is 0
    64: (6 * 60, 15),                        # older still: 06:00-22:00
}


class DayWindowError(ValueError):
    """A window that ends after the logical day."""


def day_window(start: str, end: str):
    """"HH:MM" clock times of one day -> (start, end) minutes, or None when empty."""
    def minutes(value):
        try:
            return _clock_minutes(value)
        except (ValueError, AttributeError):
            return 0

    start_minutes, end_minutes = minutes(start), minutes(end)
    if end_minutes == 0 and start_minutes > 0:
        end_minutes = 24 * 60
    elif end_minutes < start_minutes:
        end_minutes += 24 * 60
    if end_minutes <= start_minutes:
        return None
    if end_minutes > LOGICAL_DAY_END_MINUTES:
        raise DayWindowError(f"{start}-{end} ends later than 12:00 the next day, the latest a shift can end")
    return start_minutes, end_minutes


def day_row_layout(cells: int) -> Tuple[int, int]:
    """(start minute, minutes per cell) of a day row with `cells` cells."""
    if cells not in DAY_ROW_LAYOUTS:
        raise ValueError(
            f"A day row has {sorted(DAY_ROW_LAYOUTS)} cells, not {cells}: "
            "its cell width is unknown."
        )
    return DAY_ROW_LAYOUTS[cells]


def day_row_cells(row, start_minute: int, end_minute: int) -> list:
    """The cells of a day row that touch [start_minute, end_minute); [] outside the row."""
    if not row:
        return []
    row_start, cell = day_row_layout(len(row))
    first = max(0, (start_minute - row_start) // cell)
    last = -(-(end_minute - row_start) // cell)
    return list(row[first:max(first, last)])


def parse_time_string_to_slot(time_string: str):
    """Convert "HH:MM" to the configured solver slot index."""
    if time_string == "frei":
        return None
    # Bereinigung: Trennt auch bei Zeitangaben > 23:59
    if ":" in time_string:
        hour_str, minute_str = time_string.split(":")
        hour = int(hour_str)
        minute = int(minute_str)
        if minute % grid.MINUTES_PER_SLOT != 0:
            raise ValueError(
                f"Time {time_string!r} is not aligned to the "
                f"{grid.MINUTES_PER_SLOT}-minute solver grid."
            )
        return hour * grid.SLOTS_PER_HOUR + minute // grid.MINUTES_PER_SLOT
    return 0 # Fallback

def normalize_end_slot(start_slot, end_slot):
    """Normalize a parsed end slot for solver windows."""
    if start_slot is None or end_slot is None:
        return end_slot
    if end_slot == 0 and start_slot > 0:
        return grid.SLOTS_PER_DAY
    if end_slot < start_slot:
        return end_slot + grid.SLOTS_PER_DAY
    return end_slot

def normalize_time_range_strings(start_time_string: str, end_time_string: str):
    """Return canonical solver time strings for a window."""
    try:
        start_slot = parse_time_string_to_slot(start_time_string)
        end_slot = parse_time_string_to_slot(end_time_string)
    except Exception:
        return start_time_string, end_time_string

    if start_slot is None or end_slot is None:
        return start_time_string, end_time_string

    end_slot = normalize_end_slot(start_slot, end_slot)
    if end_slot <= start_slot:
        return start_time_string, end_time_string

    return slot_to_time_string(start_slot), slot_to_time_string(end_slot)

def skill_level(person) -> str:
    """"anfänger", "experte", ...: however the payload spaces and capitalises it."""
    return str(person.get('skillLevel') or '').strip().lower()


def name_relations_apart(data):
    """Staffing relations are told apart by their name (slack, breaches): a second
    "Ratio" of a hand-made payload becomes "Ratio (2)", as the payload builder has it."""
    relations = [r for r in (data.get('staffingRelations') or []) if isinstance(r, dict)]
    taken = {r.get('name') or 'relation' for r in relations}
    seen = set()
    for relation in relations:
        base = name = relation.get('name') or 'relation'
        suffix = 2
        while name in seen or (name != base and name in taken):
            name = f"{base} ({suffix})"
            suffix += 1
        seen.add(name)
        if name != base:
            relation['name'] = name


def normalize_payload_time_ranges(data: dict):
    """Normalize all time-window strings in the backend payload in-place. A window
    that ends later than 12:00 the next day raises DayWindowError (a payload file
    has not been through the payload builder, which refuses it already)."""
    if not isinstance(data, dict):
        return data

    def normalized(start, end, holder, day):
        start, end = normalize_time_range_strings(start, end)
        try:
            too_late = _clock_minutes(end) > LOGICAL_DAY_END_MINUTES
        except (ValueError, AttributeError):
            too_late = False  # no time at all: the pre-check names it
        if too_late:
            raise DayWindowError(f"{holder.get('name')}, day {day}: {start}-{end} ends later than 12:00 the next "
                                 "day, the latest a shift can end")
        return start, end

    for person in data.get('persons', []) or []:
        if not isinstance(person, dict):
            continue

        for day, info in (person.get('monthAvailability', {}) or {}).items():
            if not isinstance(info, dict):
                continue
            if info.get('status') in ("Frei", "Urlaub"):
                continue
            start = info.get('from')
            end = info.get('to')
            if isinstance(start, str) and isinstance(end, str):
                info['from'], info['to'] = normalized(start, end, person, day)

        for shift in person.get('preAssignedShifts', []) or []:
            if not isinstance(shift, dict):
                continue
            start = shift.get('from')
            end = shift.get('to')
            if isinstance(start, str) and isinstance(end, str):
                shift['from'], shift['to'] = normalized(start, end, person, shift.get('day'))

    # Positions and demand groups share the monthDays requirement shape.
    for holder in list(data.get('positions', []) or []) + list(data.get('demandGroups', []) or []):
        if not isinstance(holder, dict):
            continue
        for day, requirements in (holder.get('monthDays', {}) or {}).items():
            if not isinstance(requirements, list):
                continue
            for req in requirements:
                if not isinstance(req, dict):
                    continue
                start = req.get('from')
                end = req.get('to')
                if isinstance(start, str) and isinstance(end, str):
                    req['from'], req['to'] = normalized(start, end, holder, day)

    return data

def slot_to_time_string(slot: int) -> str:
    """Convert a configured solver slot index back to "HH:MM"."""
    hour = slot // grid.SLOTS_PER_HOUR
    minute = (slot % grid.SLOTS_PER_HOUR) * grid.MINUTES_PER_SLOT
    return f"{hour:02d}:{minute:02d}"

def parse_hours_value(hours_value):
    """Parse hours value which can be number, string, or ""."""
    if isinstance(hours_value, (int, float)):
        return float(hours_value)
    if isinstance(hours_value, str):
        cleaned_value = hours_value.strip().replace(',', '.')
        if cleaned_value == "":
            return 0.0
        try:
            return float(cleaned_value)
        except ValueError:
            return 0.0
    return 0.0

# ======================= DAY AXIS ===========================
# A payload describes a planning span of 1..N days, defined by the required
# top-level "startDate" (ISO) + "numDays". Internally every day is the 1-based
# PERIOD-DAY index (day 1 = the span's first date).

# Per-day dict keys ("monthAvailability", "monthDays") are stringified
# period-day indices ("1".."numDays"); the axis maps keys <-> indices <->
# real dates.

class DayAxis:
    __slots__ = ("dates", "num_days", "key_to_day", "day_to_key")

    def __init__(self, dates):
        self.dates = list(dates)
        self.num_days = len(self.dates)
        self.day_to_key = {}
        self.key_to_day = {}
        for index in range(1, self.num_days + 1):
            key = str(index)
            self.day_to_key[index] = key
            self.key_to_day[key] = index

    def weekday(self, day):
        """0=Mon..6=Sun for a 1-based period-day index."""
        return self.dates[day - 1].weekday()


_DAY_AXIS_CACHE: Dict[Tuple, DayAxis] = {}


def _parse_iso_date(value):
    if not isinstance(value, str):
        return None
    parts = value.split("-")
    if len(parts) != 3:
        return None
    try:
        return _dt.date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def get_day_axis(data) -> DayAxis:
    """The day axis for a payload (cached per span definition)."""
    if not isinstance(data, dict):
        data = {}
    cache_key = (data.get('startDate'), data.get('numDays'))
    axis = _DAY_AXIS_CACHE.get(cache_key)
    if axis is not None:
        return axis

    start = _parse_iso_date(data.get('startDate'))
    num_days = data.get('numDays')
    if start is None or not isinstance(num_days, int) or num_days < 1:
        raise ValueError(
            "Payload is missing a valid planning span: expected top-level "
            f"'startDate' (ISO date) and 'numDays' (int >= 1), got "
            f"startDate={data.get('startDate')!r}, numDays={num_days!r}."
        )
    dates = [start + _dt.timedelta(days=i) for i in range(num_days)]

    axis = DayAxis(dates)
    _DAY_AXIS_CACHE[cache_key] = axis
    return axis


def day_index_from_key(data, day_key) -> int:
    """Resolve a per-day dict key (a stringified period-day index, "1"..
    "numDays") to the 1-based period-day index. Any other key — including the
    former German "D.MonthName" format — is rejected."""
    axis = get_day_axis(data)
    day = axis.key_to_day.get(day_key)
    if day is None:
        raise ValueError(
            f"Unknown per-day key {day_key!r}: expected a stringified "
            f"period-day index between '1' and '{axis.num_days}'. "
            "(German 'D.MonthName' day keys are no longer supported.)"
        )
    return day


def get_weekend_days(data):
    """Returns the weekend days of the planning span as a list of period-day-index
    tuples: every (Saturday, Sunday) pair, plus a 1-tuple for a Saturday on
    the last span day or a Sunday on the first one. Consumers flatten the
    tuples into a day set, so the grouping is only informational."""
    axis = get_day_axis(data)
    weekend_groups = []
    day = 1
    while day <= axis.num_days:
        weekday = axis.weekday(day)
        if weekday == 5:  # Saturday (+ its Sunday when inside the span)
            if day + 1 <= axis.num_days:
                weekend_groups.append((day, day + 1))
                day += 2
                continue
            weekend_groups.append((day,))
        elif weekday == 6:  # a Sunday without its Saturday (span starts on Sunday)
            weekend_groups.append((day,))
        day += 1
    return weekend_groups


def get_weekend_day_set(data):
    """Set of every weekend period-day index inside the span."""
    return {day for group in get_weekend_days(data) for day in group}


def _clock_minutes(value):
    hours, minutes = str(value).split(":")
    return int(hours) * 60 + int(minutes)


def _clock_text(minutes):
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def cut_availability(info, cut_from=None, cut_to=None):
    """One payload availability day (`monthAvailability[day]`) with an absence taken out."""
    if not isinstance(info, dict) or info.get("status") in ("Frei", "Urlaub"):
        return info
    if cut_from and cut_to:
        avail_from, avail_to = _clock_minutes(info["from"]), _clock_minutes(info["to"])
        if avail_to <= avail_from:
            avail_to += 24 * 60
        gap_from, gap_to = _clock_minutes(cut_from), _clock_minutes(cut_to)
        if gap_to <= gap_from:
            gap_to += 24 * 60
        before = max(0, min(gap_from, avail_to) - avail_from)
        after = max(0, avail_to - max(gap_to, avail_from))
        if before >= after and before > 0:
            return {**info, "to": _clock_text(min(gap_from, avail_to))}
        if after > 0:
            return {**info, "from": _clock_text(max(gap_to, avail_from))}
    return {**info, "status": "Frei", "from": "frei", "to": "frei"}


def cut_days(month_availability, day, cut_from=None, cut_to=None):
    """Somebody's days with an absence on `day` taken out (cut_availability). Hours
    of it after midnight ("22:00"-"30:00") are the next day's morning too."""
    out = dict(month_availability)
    key, following = str(day), str(day + 1)
    if key in out:
        out[key] = cut_availability(out[key], cut_from, cut_to)
    window = day_window(cut_from, cut_to) if cut_from and cut_to else None
    if window and window[1] > 24 * 60 and following in out:
        out[following] = cut_availability(
            out[following], _clock_text(max(0, window[0] - 24 * 60)), _clock_text(window[1] - 24 * 60))
    return out


def join_availability(info, following):
    """One availability day that goes on into the next: available until 24:00 and
    again from 00:00, or until 06:00 and again from 06:00, is available all through,
    up to the end of the logical day. A day off, a holiday or a gap ends the window."""
    if not (isinstance(info, dict) and isinstance(following, dict)
            and info.get("status") == following.get("status") == "Arbeiten"
            and _clock_minutes(info["to"]) >= 24 * 60 + _clock_minutes(following["from"])):
        return info
    end = max(_clock_minutes(info["to"]),
              min(24 * 60 + _clock_minutes(following["to"]), LOGICAL_DAY_END_MINUTES))
    return {**info, "to": _clock_text(end)}


def part_availability(info, following):
    """The inverse: `info` without what join_availability added from `following`, which
    is everything after `following` begins (where they overlap, nobody can tell)."""
    if not isinstance(info, dict) or info.get("status") != "Arbeiten" or _clock_minutes(info["from"]) >= 24 * 60:
        return info
    if not isinstance(following, dict) or following.get("status") != "Arbeiten":
        return info
    alone = {**info, "to": _clock_text(24 * 60 + _clock_minutes(following["from"]))}
    return alone if join_availability(alone, following) == info else info
