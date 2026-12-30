"""Spreadsheet / Excel import — read an attached roster/employee sheet in ANY layout and
return structured records for the owner to review."""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from datetime import date, datetime, timedelta
from typing import Any

from . import day_labels
from .day_labels import find_month, find_month_name, read_line
from .document_intake import Sheet, flat
from .file_opener import open_document
from .intake_models import ask_text, quickest
from .llm_client import (
    COLUMN_LLM_MODEL,
    COLUMN_LLM_PROVIDER,
    ORCHESTRATOR_MODEL_NAME,
    ORCHESTRATOR_PROVIDER,
    ask_model_json,
)
from .schemas import ImportMapInput
from .table_blocks import (
    bare_dates, cards_as_list, legend_rows, on_date, forms_as_list, one_cell_per_day, one_line_per_person, parts_of_the_day, plain_range, side_by_side, ticks_with_hours, turned, without_changes,
)

logger = logging.getLogger("ai_assistant")

MAX_SAMPLE_ROWS = 5  # rows shown to the (fallback) mapping agent
MAX_ROWS = 5000  # safety cap on an absurdly large sheet

# The PRIMARY importer hands the whole (small) sheet to a CAPABLE model so it can read
# ANY layout / language / shift vocabulary the way a human would.
IMPORT_LLM_PROVIDER = ORCHESTRATOR_PROVIDER
IMPORT_LLM_MODEL = ORCHESTRATOR_MODEL_NAME
# Bound the prompt so a pathological file can't blow it up — a bigger sheet is only
# CLASSIFIED from a sample and then read by the deterministic parser.
MAX_LLM_ROWS = 2000
MAX_LLM_CELLS = 15_000
# Columns read per row: a transposed roster carries one PERSON per column.
MAX_LLM_COLS = 400
# The sample an OVERSIZED sheet is classified from (only its kind is used).
MAX_SAMPLE_CELLS = 4000


def _filled(row: list) -> int:
    """Cells of a row that hold something (what the model is actually shown)."""
    return sum(1 for value in row if str(value if value is not None else "").strip())

# Built-in multilingual level synonyms — a backstop for the agent's
# qualification_value_map. The owner reviews every row regardless.
_BEGINNER_WORDS = {
    "beginner", "junior", "trainee", "apprentice", "new", "entry", "intern", "novice",
    "anfänger", "anfaenger", "auszubildende", "azubi", "débutant", "debutant",
    "principiante", "novato", "aprendiz",
}
_EXPERT_WORDS = {
    "expert", "senior", "supervisor", "lead", "manager", "experienced", "chief",
    "experte", "leiter", "leitung", "responsable", "experto", "jefe", "chef",
}
_NEUTRAL_WORDS = {
    "neutral", "regular", "standard", "ordinary", "staff", "worker", "normal", "mittel", "employee",
    "mitarbeiter", "mitarbeiterin", "employé", "employée", "empleado", "empleada", "dipendente", "pracownik", "çalışan",
}

Result = dict[str, Any]

_WEEKDAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

# The window a plain "available" mark (a checkmark / "x" / "yes") expands to, since
# such a cell carries no times.
_DEFAULT_AVAIL_START = "08:00"
_DEFAULT_AVAIL_END = "17:00"

def _deaccent(text: str) -> str:
    """'Früh' -> 'Fruh', 'Miércoles' -> 'Miercoles' — so accents never block a match."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _norm(value: Any) -> str:
    """Deaccent + lowercase + keep only letters/digits, so 'Full Name' -> 'fullname',
    'Weekly Hours' -> 'weeklyhours', 'Früh' -> 'fruh' all compare cleanly."""
    return re.sub(r"[^0-9a-z]+", "", _deaccent(str(value or "").strip().lower()))


_WEEKDAY_TOKENS: dict[str, str] = {}
for _key, _toks in {
    "mon": ["mon", "monday", "mo", "montag", "lundi", "lun", "lunes"],
    "tue": ["tue", "tues", "tuesday", "di", "dienstag", "mardi", "mar", "martes"],
    "wed": ["wed", "weds", "wednesday", "mi", "mittwoch", "mercredi", "mer", "mier", "miercoles"],
    "thu": ["thu", "thur", "thurs", "thursday", "do", "donnerstag", "jeudi", "jeu", "jueves"],
    "fri": ["fri", "friday", "fr", "freitag", "vendredi", "ven", "viernes"],
    "sat": ["sat", "saturday", "sa", "sam", "samstag", "sonnabend", "samedi", "sabado"],
    "sun": ["sun", "sunday", "so", "sonntag", "dimanche", "dim", "domingo"],
}.items():
    for _t in _toks:
        _WEEKDAY_TOKENS[_norm(_t)] = _key

_NAME_HEADER_TOKENS = {
    "name", "names", "employee", "employees", "fullname", "staff", "person", "people",
    "worker", "mitarbeiter", "mitarbeiterin", "mitarbeitende", "nom", "prenom", "nombre",
    "empleado", "personal", "teammember", "member",
}
_HOURS_HEADER_TOKENS = {
    "hours", "hour", "hrs", "weeklyhours", "targethours", "stunden", "wochenstunden",
    "sollstunden", "heures", "horas", "target",
}

# A wanted NUMBER OF SHIFTS is not a number of hours — a sheet may carry either or both.
_SHIFTS_HEADER_TOKENS = {
    "shifts", "shift", "shiftsperweek", "numberofshifts", "schichten", "schicht",
    "shichten", "anzahlschichten", "schichtenprowoche", "dienste", "anzahldienste",
    "postes", "turnos", "turnosporsemana",
}
_LEVEL_HEADER_TOKENS = {
    "level", "skill", "skills", "seniority", "role", "qualification", "qualifikation",
    "niveau", "nivel", "grade", "erfahrung", "experience",
}


def _weekday_key(cell: Any) -> str | None:
    """Which weekday (mon..sun) a cell names, in any language — or None. Exact match on
    the whole cell (letters only, so 'Mon 20.07' -> 'mon') or its first word."""
    s = _deaccent(str(cell or "").strip().lower())
    if not s:
        return None
    whole = re.sub(r"[^a-z]", "", s)
    if whole in _WEEKDAY_TOKENS:
        return _WEEKDAY_TOKENS[whole]
    first = re.match(r"[a-z]+", s)
    return _WEEKDAY_TOKENS.get(first.group(0)) if first else None


# A cell whose (lowercased) text is one of these means the person is OFF that day.
_OFF_WORDS = {
    "-", "–", "—", "/", "0", "off", "no", "n", "nein", "non", "nope",
    "frei", "free", "urlaub", "vacation", "holiday", "ferien", "closed",
    "zu", "geschlossen", "unavailable", "nicht", "x-", "na", "n/a",
}

# start[:min][am/pm] (– | to | bis | …) end[:min][am/pm] — e.g. "9-17", "09:00-17:00",
# "9am-5pm", "13:00–21:00", "10 bis 18".
_TIME_RANGE_RE = re.compile(
    r"(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm|a\.?m\.?|p\.?m\.?)?\s*"
    r"(?:-|–|—|to|bis|until|till|hasta|·|/|\.\.+)\s*"
    r"(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm|a\.?m\.?|p\.?m\.?)?",
    re.IGNORECASE,
)


def _fmt_time(hour: int, minute: int, ampm: str | None) -> str:
    ap = (ampm or "").lower().replace(".", "")
    if ap == "pm" and hour < 12:
        hour += 12
    elif ap == "am" and hour == 12:
        hour = 0
    minute = max(0, min(59, minute))
    hour = max(0, min(24, hour))
    return f"{hour:02d}:{minute:02d}"


# Shift-name vocabulary → an approximate (start, end) window.
_SHIFT_WINDOWS: dict[str, tuple[str, str]] = {
    "egal": ("11:00", "24:00"), "any": ("11:00", "24:00"), "flex": ("11:00", "24:00"),
    "flexibel": ("11:00", "24:00"), "immer": ("11:00", "24:00"),
    "tags": ("11:00", "18:00"), "tag": ("11:00", "18:00"), "tagsuber": ("11:00", "18:00"),
    "day": ("11:00", "18:00"), "daytime": ("11:00", "18:00"), "mittag": ("11:00", "18:00"),
    "fruh": ("08:00", "14:00"), "morning": ("08:00", "14:00"), "vormittag": ("08:00", "14:00"),
    "abends": ("18:00", "24:00"), "abend": ("18:00", "24:00"), "evening": ("18:00", "24:00"),
    "spat": ("16:00", "24:00"), "late": ("16:00", "24:00"), "nachmittag": ("14:00", "20:00"),
    "nacht": ("20:00", "08:00"), "nachts": ("20:00", "08:00"), "nachtdienst": ("20:00", "08:00"),
    "night": ("20:00", "08:00"), "nights": ("20:00", "08:00"), "nuit": ("20:00", "08:00"), "noche": ("20:00", "08:00"),
    "buffer": ("11:00", "24:00"), "standby": ("11:00", "24:00"), "springer": ("11:00", "24:00"),
}
_AB_FROM_RE = re.compile(r"\b(?:ab|from|nach|desde)\s*(\d{1,2})", re.IGNORECASE)
_UNTIL_RE = re.compile(r"\b(?:bis|until|till|hasta|jusqu)\S*\s*(\d{1,2})", re.IGNORECASE)
_AFFIRM_MARKS = {"x", "✓", "✔", "o", "ok", "yes", "y", "ja", "j", "oui", "si", "1", "true"}


def _parse_avail_cell(raw: Any) -> tuple[dict, str]:
    """Parse one grid cell into a DayAvailability dict + a 'kind' tag
    ('off' | 'timed' | 'shift' | 'default') for warning aggregation. Understands time
    ranges ('9-17'), 'ab 19 uhr' / 'bis 18', shift words ('Tags'/'Abends'/'Egal'),
    plain marks, and off words ('-', 'frei')."""
    text = "" if raw is None else str(raw).strip()
    off = {"enabled": False, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}
    if not text or text.lower() in _OFF_WORDS:
        return off, "off"

    match = _TIME_RANGE_RE.search(text)
    if match:
        start = _fmt_time(int(match.group(1)), int(match.group(2) or 0), match.group(3))
        end = _fmt_time(int(match.group(4)), int(match.group(5) or 0), match.group(6))
        return {"enabled": True, "start": start, "end": end}, "timed"
    if _means_any_time(text):  # shifts are only planned while the jobs are open
        return {"enabled": True, "start": "00:00", "end": "24:00"}, "shift"

    ab = _AB_FROM_RE.search(text)
    if ab:
        return {"enabled": True, "start": _fmt_time(int(ab.group(1)), 0, None), "end": "24:00"}, "timed"
    until = _UNTIL_RE.search(text)
    if until:
        return {"enabled": True, "start": _DEFAULT_AVAIL_START, "end": _fmt_time(int(until.group(1)), 0, None)}, "timed"

    # Shift word — the whole cell, or its first word ("Abends 🙂" -> "abends").
    win = _SHIFT_WINDOWS.get(_norm(text))
    if win is None:
        first = re.match(r"[a-zà-ÿ]+", text.lower())
        if first:
            win = _SHIFT_WINDOWS.get(_norm(first.group(0)))
    if win:
        return {"enabled": True, "start": win[0], "end": win[1]}, "shift"

    # A plain affirmative mark ("x"/"✓"/"ja"): available, but hours unknown -> default window.
    if text.lower() in _AFFIRM_MARKS:
        return {"enabled": True, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}, "default"
    # Any other WORD (an unrecognized availability note) -> available on the default
    # window. A pure symbol (an unreadable glyph, ✗, …) -> off: don't over-schedule on
    # a mark we can't read.
    if re.search(r"[a-zà-ÿ]", text.lower()):
        return {"enabled": True, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}, "default"
    return off, "off"


# Deterministic value normalization
def _parse_hours(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw >= 0 else None
    match = re.search(r"\d+(?:[.,]\d+)?", str(raw))
    if not match:
        return None
    try:
        value = float(match.group(0).replace(",", "."))
    except ValueError:
        return None
    return value if value >= 0 else None


def _parse_shift_count(raw: Any) -> tuple[int, int] | None:
    """A cell of the sheet's "how many shifts per week?" row -> (min, max) shifts."""
    if raw is None:
        return None
    if isinstance(raw, (datetime, date)):
        low, high = raw.day, raw.month
        return (low, high) if 1 <= low <= high <= 14 else None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        value = int(round(float(raw)))
        return (value, value) if 0 <= value <= 30 else None
    text = str(raw).strip()
    if not text:
        return None
    parsed = _parse_date(text)
    if parsed is not None:
        low, high = parsed.day, parsed.month
        return (low, high) if 1 <= low <= high <= 14 else None
    numbers = [int(round(float(n.replace(",", ".")))) for n in re.findall(r"\d+(?:[.,]\d+)?", text)]
    numbers = [n for n in numbers if 0 <= n <= 30]
    if not numbers:
        return None
    return (min(numbers), max(numbers))


def _norm_level(raw: Any, value_map: dict[str, str]) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    mapped = value_map.get(text)
    if mapped is None:
        mapped = {k.lower(): v for k, v in value_map.items()}.get(text.lower())
    if mapped in ("beginner", "neutral", "expert"):
        return mapped
    low = text.lower()
    if low in _BEGINNER_WORDS:
        return "beginner"
    if low in _EXPERT_WORDS:
        return "expert"
    if low in _NEUTRAL_WORDS:
        return "neutral"
    return None  # unknown — the owner sets it in review


def _cell(row: list, idx: int | None) -> str:
    if idx is None or idx < 0 or idx >= len(row):
        return ""
    value = row[idx]
    return "" if value is None else str(value).strip()


# Parsing (.xlsx via openpyxl read-only, .csv via stdlib)
def rows_of(sheet: Sheet) -> list[list[str]]:
    """One tab as plain rows for the readers below: rows without content left out, a line
    break inside a cell as a space."""
    by_row: dict[int, dict[int, str]] = {}
    for (r, c), text in sheet.cells.items():
        if r <= MAX_ROWS + 1:
            by_row.setdefault(r, {})[c] = flat(text)
    width = max((max(cells) for cells in by_row.values()), default=0)
    return [[by_row[r].get(c, "") for c in range(1, width + 1)] for r in sorted(by_row)]


def _parse_bytes(file_bytes: bytes, file_name: str) -> tuple[list[list[str]], list[str]]:
    """The first filled tab of a file as rows, and what the owner should know about the file.
    Raises IntakeError when it cannot be opened. Pictures are read by file_intake.py."""
    document = open_document(file_bytes, file_name)
    filled = [s for s in document.sheets if s.cells]
    if not filled:
        return [], list(document.notes)
    warnings = list(document.notes)
    if len(document.sheets) > 1:
        warnings.append(f'The file has {len(document.sheets)} sheets; imported the first one ("{filled[0].title}").')
    if filled[0].max_row > MAX_ROWS:
        warnings.append(f"Only the first {MAX_ROWS} rows were read.")
    return rows_of(filled[0]), warnings


# Mapping + extraction
def _row_signal(row: list) -> tuple[int, int, int]:
    non_empty = sum(1 for c in row if str(c or "").strip())
    tokens = 0
    weekdays = 0
    for c in row:
        n = _norm(c)
        if not n:
            continue
        if _weekday_key(c):
            weekdays += 1
            tokens += 1
        elif n in _NAME_HEADER_TOKENS or n in _HOURS_HEADER_TOKENS or n in _LEVEL_HEADER_TOKENS:
            tokens += 1
    return non_empty, tokens, weekdays


def _detect_header_row(rows: list[list[str]]) -> int:
    """Index of the row that looks most like the header. Skips title/preamble rows
    (a big title cell, blank rows, notes) that would otherwise be mistaken for it.
    Scans only the top of the sheet; falls back to the first non-trivial row."""
    best_idx, best_score = 0, -1
    for i, row in enumerate(rows[:15]):
        non_empty, tokens, weekdays = _row_signal(row)
        if non_empty < 2:
            continue  # a lone title cell / near-blank row is not a header
        score = tokens * 100 + weekdays * 40 + non_empty - i
        if score > best_score:
            best_idx, best_score = i, score
    if best_score < 0:
        # No row had >=2 cells (very sparse sheet) — use the first non-empty row.
        for i, row in enumerate(rows):
            if any(str(c or "").strip() for c in row):
                return i
        return 0
    return best_idx


def _weekday_columns_present(header: list[str]) -> int:
    keys = {_weekday_key(h) for h in header}
    keys.discard(None)
    return len(keys)


def _name_column_present(header: list[str]) -> bool:
    return any(_norm(h) in _NAME_HEADER_TOKENS for h in header)


def _guess_name_column(header: list[str]) -> int:
    """Best guess at the name column: an explicit name header, else the first column
    that isn't a weekday/hours/level column, else column 0."""
    for i, h in enumerate(header):
        if _norm(h) in _NAME_HEADER_TOKENS:
            return i
    for i, h in enumerate(header):
        n = _norm(h)
        if not n:
            continue  # a blank leading/formatting column is not the name column
        if _weekday_key(h) is None and n not in _HOURS_HEADER_TOKENS and n not in _LEVEL_HEADER_TOKENS:
            return i
    return 0


def _heuristic_entity(header: list[str]) -> str:
    """Classify a sheet from its header alone (a backstop when the agent is unsure).
    Two or more weekday columns => availability grid; a name column => people."""
    if _weekday_columns_present(header) >= 2:
        return "availability"
    if _name_column_present(header):
        return "people"
    return "unknown"


# Transposed rosters: people ACROSS the top, one row PER DAY (dates or weekday
# names down a leading column). A very common real-world "Schichtzettel" shape.
_LABEL_TOKENS = {
    "tag", "tage", "day", "days", "date", "datum", "wochentag", "weekday", "kw",
    "week", "woche", "legende", "legend", "name", "nr", "no", "datum",
}


def _parse_date(cell: Any) -> date | None:
    """Parse a cell into a date (handles datetime objects, ISO 'YYYY-MM-DD [time]',
    and 'DD.MM.YYYY' / 'DD/MM/YY'). Returns None if it isn't a date."""
    if isinstance(cell, datetime):
        return cell.date()
    if isinstance(cell, date):
        return cell
    s = str(cell or "").strip()
    m = re.match(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"(\d{1,2})[./](\d{1,2})[./](\d{2,4})", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y += 2000 if y < 100 else 0
        try:
            return date(y, mo, d)
        except ValueError:
            return None
    return None


def _day_axis_column(data_rows: list[list]) -> tuple[int | None, str | None]:
    """If a leading column (0 or 1) is a vertical DAY axis — mostly dates or weekday
    names down the rows — return (column_index, 'weekday' | 'date'); else (None, None).
    A weekday-name axis is preferred (it's unambiguous)."""
    best_col, best_mode, best_score = None, None, -1
    for col in (0, 1):
        wk = da = tot = 0
        for row in data_rows[:25]:
            if _day_labels_in_line(row):
                continue
            cell = _cell(row, col)
            if not cell:
                continue
            tot += 1
            if _weekday_key(cell):
                wk += 1
            elif _parse_date(cell):
                da += 1
        hits = wk + da
        if tot >= 2 and hits >= max(2, int(0.6 * tot)):
            score = hits + (100 if wk >= da else 0)  # prefer a weekday-name axis
            if score > best_score:
                best_col, best_mode, best_score = col, ("weekday" if wk >= da else "date"), score
    return best_col, best_mode


def _row_weekday(row: list, axis_col: int, axis_mode: str) -> str | None:
    cell = _cell(row, axis_col)
    if axis_mode == "weekday":
        return _weekday_key(cell)
    parsed = _parse_date(cell)
    return _WEEKDAY_KEYS[parsed.weekday()] if parsed else None


def _extract_transposed(
    header: list[str], data_rows: list[list], axis_col: int, axis_mode: str, warnings: list[str]
) -> Result:
    """Extract a transposed roster: each non-label header column is a person, each data
    row is a day. A WEEKDAY-name axis is a repeating weekly pattern. A REAL-DATE axis
    becomes DATED availability (custom events on exactly those days) — never a weekly
    pattern extrapolated onto weeks the sheet says nothing about."""
    off_day = {"enabled": False, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}
    people_cols = [
        i for i, h in enumerate(header)
        if i != axis_col and str(h or "").strip() and _norm(h) not in _LABEL_TOKENS and not _weekday_key(h)
        and not _is_non_person_name(h)
    ]
    if not people_cols:
        return _unsupported("availability", 0, warnings + ["Couldn't find employee columns in the roster."])

    used_default = used_shift = False
    records: list[dict] = []
    for p in people_cols:
        name = str(header[p]).strip()
        if axis_mode == "date":
            events: list[dict] = []
            for row in data_rows:
                day_date = _parse_date(_cell(row, axis_col))
                if day_date is None:
                    continue
                day, kind = _parse_avail_cell(_cell(row, p))
                if kind == "default":
                    used_default = True
                elif kind == "shift":
                    used_shift = True
                if day["enabled"]:
                    events.append(_custom_event(day_date, day["start"], day["end"], len(events)))
            records.append({
                "name": name, "target_hours": None, "qualification_level": None,
                "availability": [dict(off_day) for _ in _WEEKDAY_KEYS],
                "availabilityMode": "custom", "customEvents": events,
            })
            continue
        slots: dict[str, dict | None] = {k: None for k in _WEEKDAY_KEYS}
        for row in data_rows:
            key = _row_weekday(row, axis_col, axis_mode)
            if key is None:
                continue
            day, kind = _parse_avail_cell(_cell(row, p))
            if kind == "default":
                used_default = True
            elif kind == "shift":
                used_shift = True
            cur = slots[key]
            if cur is None or (not cur["enabled"] and day["enabled"]):
                slots[key] = day
        availability = [slots[k] if slots[k] is not None else dict(off_day) for k in _WEEKDAY_KEYS]
        records.append({
            "name": name, "target_hours": None, "qualification_level": None,
            "availability": availability, "availabilityMode": "basic", "customEvents": [],
        })

    warnings.append(f"Read as a transposed roster — {len(records)} people across the top, one row per day.")
    if axis_mode == "date":
        warnings.append(
            "The sheet names real dates, so availability was imported as DATED entries on "
            "exactly those days (not a repeating weekly pattern)."
        )
    if used_shift:
        warnings.append(
            "Shift words (Tags/Abends/Egal/…) were mapped to approximate time windows — "
            "check and adjust them in review."
        )
    if used_default:
        warnings.append(f"Entries without a clear time used a default {_DEFAULT_AVAIL_START}–{_DEFAULT_AVAIL_END} window.")
    return {"entity": "availability", "supported": bool(records),
            "records": records, "rowCount": len(records), "warnings": warnings,
            "nameSource": _name_source("col", None, people_cols)}


_IMPORT_MAP_INSTRUCTIONS = (
    "You are given the HEADER ROW and a few SAMPLE ROWS of a spreadsheet the owner "
    "attached. Decide what the sheet is a list of and, for employee lists, which column "
    "feeds each field. Set `entity`: 'people' when each row is a person/employee (there is "
    "a name column); 'jobs' when rows are positions/roles to staff; 'availability' when each "
    "row is a person and the OTHER columns are weekdays holding when they can work (times "
    "like '9-17', a checkmark, or words like 'off'/'frei'); 'unknown' otherwise. For "
    "'availability', fill `column_mapping.name` with the name column's header AND fill "
    "`day_columns` mapping each weekday column to 'mon'..'sun' (match Mon/Mo/Montag/Lundi/Lun "
    "→ 'mon', in any language); do NOT try to read the cell values — they are parsed "
    "automatically. For 'people', fill "
    "`column_mapping` with the EXACT header text for 'name' (required), and for "
    "'target_hours' and 'qualification_level' ONLY if such a column exists — omit a field "
    "when the sheet has no column for it; never invent one. Match by MEANING, in any "
    "language: a name column may be headed 'Name', 'Employee', 'Full name', 'Mitarbeiter', "
    "'Nom', 'Nombre'; hours 'Weekly hours', 'Hours', 'Stunden', 'Heures', 'Horas'; level "
    "'Level', 'Skill', 'Seniority', 'Role', 'Qualifikation', 'Niveau', 'Nivel'. If a level "
    "column exists, also fill `qualification_value_map`: map each distinct value you see in "
    "that column to 'beginner' (junior/trainee/new/needs supervision), 'expert' "
    "(senior/supervisor/lead/can supervise) or 'neutral' (ordinary). Copy header text "
    "verbatim so it can be matched back to the column."
)

_IMPORT_MAP_EXAMPLES: list[tuple[str, dict]] = [
    (
        'Spreadsheet: team.xlsx\nHeader row: ["Name", "Weekly Hours", "Level"]\nSample rows:\n1) ["Anna Cole", "120", "Senior"]\n2) ["Ben Ray", "80", "Junior"]\n3) ["Carla Vin", "100", "Team lead"]',
        {'entity': 'people',
         'column_mapping': {'name': 'Name',
                            'target_hours': 'Weekly Hours',
                            'qualification_level': 'Level'},
         'qualification_value_map': {'Senior': 'expert', 'Junior': 'beginner', 'Team lead': 'expert'}},
    ),
    (
        'Spreadsheet: mitarbeiter.csv\nHeader row: ["Mitarbeiter", "Stunden"]\nSample rows:\n1) ["Jonas Weber", "150"]\n2) ["Lena Fischer", "150"]',
        {'entity': 'people',
         'column_mapping': {'name': 'Mitarbeiter', 'target_hours': 'Stunden'},
         'qualification_value_map': {}},
    ),
    (
        'Spreadsheet: shifts.xlsx\nHeader row: ["Position", "Opens", "Closes", "Staff needed"]\nSample rows:\n1) ["Bar", "08:00", "16:00", "2"]\n2) ["Kitchen", "10:00", "22:00", "3"]',
        {'entity': 'jobs', 'column_mapping': {}, 'qualification_value_map': {}},
    ),
    (
        'Spreadsheet: availability.xlsx\nHeader row: ["Name", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]\nSample rows:\n1) ["Anna Cole", "09:00-17:00", "09:00-17:00", "", "13:00-21:00", "", "", ""]\n2) ["Ben Ray", "", "off", "10-18", "10-18", "10-18", "", ""]',
        {'entity': 'availability',
         'column_mapping': {'name': 'Name'},
         'qualification_value_map': {},
         'day_columns': {'mon': 'Mon',
                         'tue': 'Tue',
                         'wed': 'Wed',
                         'thu': 'Thu',
                         'fri': 'Fri',
                         'sat': 'Sat',
                         'sun': 'Sun'}},
    ),
    (
        'Spreadsheet: verfügbarkeit.csv\nHeader row: ["Mitarbeiter", "Mo", "Di", "Mi", "Do", "Fr"]\nSample rows:\n1) ["Jonas Weber", "x", "x", "", "x", "x"]\n2) ["Lena Fischer", "", "x", "x", "x", ""]',
        {'entity': 'availability',
         'column_mapping': {'name': 'Mitarbeiter'},
         'qualification_value_map': {},
         'day_columns': {'mon': 'Mo', 'tue': 'Di', 'wed': 'Mi', 'thu': 'Do', 'fri': 'Fr'}},
    ),
]

_IMPORT_MAP_SYSTEM = (
    _IMPORT_MAP_INSTRUCTIONS
    + "\n\nReply with ONE JSON object that validates against this schema:\n"
    + json.dumps(ImportMapInput.model_json_schema(), indent=2)
    + "\n\n"
    + "\n\n".join(
        f"Sheet:\n{sheet_text}\n\nJSON:\n{json.dumps(filled_data, indent=2)}"
        for sheet_text, filled_data in _IMPORT_MAP_EXAMPLES
    )
)


def _ask_import_map(prompt_text: str) -> dict:
    """The model's column mapping for a sheet, validated against ImportMapInput. Up to two
    attempts (the second shows the model what was wrong with the first); {} when both fail.
    Never raises: the caller falls back to header synonyms."""
    prompt = prompt_text
    for attempt in (1, 2):
        try:
            raw = ask_model_json(
                _IMPORT_MAP_SYSTEM,
                prompt,
                provider=COLUMN_LLM_PROVIDER,
                model=COLUMN_LLM_MODEL,
                max_tokens=1024,
            )
            return ImportMapInput.model_validate(json.loads(raw)).model_dump()
        except Exception as error:
            logger.warning("Import column mapping attempt %d failed: %s", attempt, error)
            prompt = (
                f"{prompt_text}\n\nIMPORTANT: your previous reply could not be used. The problem was:\n"
                f"{error}\n\nReply again with ONLY a single valid JSON object that matches the schema."
            )
    return {}


def _mapping_prompt(file_name: str, header: list[str], data_rows: list[list[str]]) -> str:
    lines = [
        f"Spreadsheet: {file_name or 'attached file'}",
        f"Header row: {json.dumps(header, ensure_ascii=False)}",
        "Sample rows:",
    ]
    for i, row in enumerate(data_rows[:MAX_SAMPLE_ROWS], 1):
        lines.append(f"{i}) {json.dumps(row, ensure_ascii=False)}")
    return "\n".join(lines)


def _match_header_index(header: list[str], lower: list[str], want_text: str) -> int | None:
    """Match a header TEXT back to a column index (exact → case-insensitive → substring)."""
    text = str(want_text or "").strip()
    if not text:
        return None
    if text in header:
        return header.index(text)
    if text.lower() in lower:
        return lower.index(text.lower())
    for i, h in enumerate(lower):
        if h and (text.lower() in h or h in text.lower()):
            return i
    return None


def _resolve_columns(header: list[str], column_mapping: dict[str, str]) -> dict[str, int | None]:
    """Match each mapped header TEXT back to a column index (exact → case-insensitive
    → substring)."""
    lower = [str(h).strip().lower() for h in header]
    return {
        field: _match_header_index(header, lower, column_mapping.get(field, ""))
        for field in ("name", "target_hours", "qualification_level")
    }


def _resolve_day_columns(
    header: list[str], day_columns: dict[str, str], name_idx: int
) -> dict[str, int]:
    """Resolve weekday-key → column index, preferring the agent's `day_columns`
    mapping and falling back to a built-in weekday-synonym scan of the headers."""
    lower = [str(h).strip().lower() for h in header]
    out: dict[str, int] = {}
    used = {name_idx}
    for key in _WEEKDAY_KEYS:
        idx = _match_header_index(header, lower, (day_columns or {}).get(key, ""))
        if idx is not None and idx not in used:
            out[key] = idx
            used.add(idx)
    # Fallback for weekdays the agent didn't map: recognize the header ourselves.
    for i, h in enumerate(header):
        if i in used:
            continue
        key = _weekday_key(h)
        if key and key not in out:
            out[key] = i
            used.add(i)
    return out


def _extract_availability(
    header: list[str], data_rows: list[list], name_idx: int, day_idx: dict[str, int]
) -> tuple[list[dict], int, bool]:
    """Build a per-employee weekly availability record from a grid. Returns
    (records, skipped_blank_names, used_default_window)."""
    records: list[dict] = []
    skipped = 0
    used_default = False
    for row in data_rows:
        name = _cell(row, name_idx)
        if not name:
            skipped += 1
            continue
        if _is_non_person_name(name):
            continue
        avail: list[dict] = []
        entries: dict[str, Any] = {"available": 0, "off": 0, "empty": 0}
        for key in _WEEKDAY_KEYS:
            idx = day_idx.get(key)
            if idx is None:
                avail.append({"enabled": False, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END})
                continue
            day, kind = _parse_avail_cell(_cell(row, idx))
            if kind == "default":
                used_default = True
            count_entry(entries, _cell(row, idx), day["enabled"])
            avail.append(day)
        records.append(
            {
                "name": name,
                "target_hours": None,
                "qualification_level": None,
                "availability": avail,
                "availabilityMode": "basic",
                "customEvents": [],
                "entries": entries,
            }
        )
    return records, skipped, used_default


def _beyond_the_simple_reading(header: list[str], data_rows: list[list], name_idx: int, day_idx: dict[str, int]) -> str:
    """Why this grid needs the model's reading, or "". Without the model (no connection, no credit)
    nobody knows what "P" stands for, and a wrong time that is stored looks like a right one."""
    entries = [text for row in data_rows if (who := _cell(row, name_idx)) and not _is_non_person_name(who) for idx in day_idx.values() if (text := _cell(row, idx))]
    unknown = [text for text in entries if _day_cell_kind(text, frozenset()) == "word"]
    weeks = len(_day_labels_in_line(header)) > len(day_idx)
    if not weeks and 5 * len(unknown) <= len(entries):
        return ""
    why = "it has more than one week" if weeks else "its entries are codes or words, for example " + ", ".join(f'"{text[:20]}"' for text in dict.fromkeys(unknown[:40]))[:80]
    return (f"NOTHING was stored: the file could not be read properly just now ({why}). Say so in one sentence and call import_spreadsheet "
            "again once; if it fails again, ask the owner to try later. Never fill in times yourself.")


def _availability_result(header: list[str], data_rows: list[list], mapping: dict, warnings: list[str]) -> Result:
    """Extract an availability grid into per-employee weekly-pattern records. Falls
    back to names-only if the weekday columns can't be identified."""
    lower = [str(h).strip().lower() for h in header]
    name_idx = _match_header_index(header, lower, (mapping.get("column_mapping") or {}).get("name", ""))
    if name_idx is None:
        name_idx = _guess_name_column(header)
        warnings.append(f'Assumed "{_cell(header, name_idx) or "the first column"}" holds the employee names.')

    day_idx = _resolve_day_columns(header, mapping.get("day_columns") or {}, name_idx)
    if not day_idx:
        records = [{"name": n, "target_hours": None, "qualification_level": None}
                   for n in (_cell(r, name_idx) for r in data_rows) if n and not _is_non_person_name(n)]
        warnings.append(
            "Couldn't detect the weekday columns — imported the names only; "
            "set each person's availability in their panel."
        )
        return {"entity": "availability", "supported": bool(records),
                "records": records, "rowCount": len(records), "warnings": warnings,
                "nameSource": f"names read from column {_col_letter(name_idx)}"}

    beyond = _beyond_the_simple_reading(header, data_rows, name_idx, day_idx)
    records, skipped, used_default = _extract_availability(header, data_rows, name_idx, day_idx)
    if skipped:
        warnings.append(f"Skipped {skipped} row(s) with no name.")
    missing = [k for k in _WEEKDAY_KEYS if k not in day_idx]
    if missing:
        warnings.append(f"No column for {', '.join(missing)} — left as not available.")
    if used_default:
        warnings.append(
            f"Days marked without a time used a default {_DEFAULT_AVAIL_START}–{_DEFAULT_AVAIL_END} "
            "window — adjust in review."
        )
    return {"entity": "availability", "supported": bool(records), "_beyond": beyond,
            "records": records, "rowCount": len(records), "warnings": warnings,
            "nameSource": f"names read from column {_col_letter(name_idx)}"}


_LAYOUT_SYSTEM = (
    "You interpret the LAYOUT of a spreadsheet the owner attached to a SHIFT-SCHEDULING app, "
    "so that a program can then read the cells exactly. You do NOT copy cell values yourself "
    "— you only say WHERE things are (row/column indices) and WHAT the sheet's words MEAN. "
    "The sheet may be in ANY shape, language or style — read it like a human would.\n\n"
    "The grid is given row by row (R<row>); each NON-EMPTY cell is shown as `C<col>=<value>`. "
    "Row and column indices are 0-based and are the ONLY way to point at things.\n\n"
    "Work out:\n"
    "1. entity: 'availability' (who can work when), 'people' (a plain employee list — names, "
    "maybe hours/level, no days), 'jobs' (positions/roles, NOT people), 'schedule' (a worked or "
    "planned SHIFT ROSTER whose CELLS hold the employees' names — its rows/columns are shift "
    "times, positions or days, so NO row or column belongs to one person; it says who worked, "
    "not who is available), or 'unknown'. For 'schedule', 'jobs' or 'unknown' STOP HERE: output "
    "only {\"entity\":...,\"notes\":...} — nothing else is read for such a sheet.\n"
    "2. layout: 'people_in_columns' (one PERSON per column, the days run DOWN the rows — a "
    "transposed roster) or 'people_in_rows' (one person per row; days, if any, run ACROSS "
    "the columns).\n"
    "3. people: EVERY real employee with the index of THEIR column (people_in_columns) or "
    "THEIR row (people_in_rows). Skip label cells ('Tag', 'Name', 'Datum', 'Legende', weekday "
    "names, shift words), legend/notes/total rows, and empty columns. NEVER invent a person.\n"
    "4. name_row (people_in_columns: the row holding the names) or name_col (people_in_rows: "
    "the column holding the names).\n"
    "5. days: kind 'date' (real dates -> DATED availability), 'weekday' (weekday names only -> "
    "a repeating weekly pattern), or 'none'; plus col (people_in_columns: the column whose "
    "cells label each row with its date/weekday) or row (people_in_rows: the row labelling "
    "each column). When the sheet has BOTH a date column and a weekday-name column, point "
    "at the DATE column (kind 'date'). The program reads weekday names in any language, dates "
    "('Mo 3.8.') and day numbers under a month title itself; only labels of another kind (e.g. "
    "'KW35 Di') you list explicitly in labels: "
    "[{\"index\": <row or col>, \"value\": \"YYYY-MM-DD\" | \"mon\"..\"sun\"}].\n"
    "6. hours_row/level_row (people_in_columns) or hours_col/level_col (people_in_rows): where "
    "target hours / qualification level live, if the sheet has them, else null. A function column "
    "that tells beginners and leaders apart ('Azubi', 'Schichtleitung') is a level.\n"
    "6b. shifts_row (people_in_columns) or shifts_col (people_in_rows): where a wanted "
    "NUMBER OF SHIFTS per person lives ('Wie viele Schichten in der Woche?', 'shifts per "
    "week', 'Anzahl Dienste', 'turnos por semana'), else null. This is a COUNT OF SHIFTS, "
    "NOT hours — never point hours_row/hours_col at it, and never point this at an hours "
    "row. Its cells may hold one number, a range ('3-4'), or the date Excel made of a "
    "typed range — point at the row/column, the program reads the cells.\n"
    "6c. shifts_period: 'week' when that number is per week (the usual), 'total' when it "
    "covers the sheet's whole span, else null.\n"
    "7. vocabulary: for EVERY entry under 'Distinct cell texts' that is an availability value, "
    "its meaning: {\"start\":\"HH:MM\",\"end\":\"HH:MM\"} for an available window, or null for "
    "NOT available ('-', 'frei', 'off', 'urlaub', '0', a reason for being away like 'school' or 'Arzt', also misspelt), or "
    "\"unclear\" when the text does not say whether or when the person can work and only the owner can know ('?', 'mal sehen', "
    "'as discussed', 'see message', 'half', a start without an end like '12 or so'), or makes it depend on something ('9-17 if the bus "
    "runs', 'F, maybe'): never choose one of the other two for it. USE the sheet's "
    "LEGEND when it has one (e.g. 'Tags 11 - 18 uhr' -> tags = 11:00-18:00; 'Abends 18 - Ende' "
    "-> 18:00-24:00; 'Egal: kannst Tags und Abends' -> 11:00-24:00). A title or a "
    "sentence that gives the hours of a mark or of all entries ('X = yes, 9 to 18') is a legend too. "
    "A word the legend leaves out but that means the same part of the day as one in it takes THAT window (legend "
    "'Abends 17 - Ende': Spaet, late = 17:00-24:00; legend 'Tags 11 - 17': Frueh, early = 11:00-17:00). "
    "Without one choose a sensible window (German Tags/Tag ~ 11:00-18:00, Abends/Abend ~ 18:00-24:00, Egal ~ "
    "11:00-24:00, Frueh ~ 08:00-14:00, Spaet ~ 16:00-24:00, Nacht/night/nuit/noche ~ 20:00-08:00; plain marks x / ok / ja ~ 08:00-17:00; "
    "time ranges exactly as written, also over midnight ('22-6' = 22:00-06:00), '24:00' for midnight/end-of-day; 'ab 19' = 19:00-24:00; standby words like Buffer/Springer/Standby = available all day ~ 11:00-24:00). "
    "Treat spelling/case variants the same ('Abend', 'Abends ', 'abends'). Leave out names, "
    "dates, weekday names and labels.\n"
    "8. level_values: EVERY different word in the level place -> 'beginner' | 'neutral' | 'expert' "
    "(an ordinary employee, 'Mitarbeiter', is 'neutral').\n"
    "9. notes: one short sentence on how you read the sheet (+ any assumption).\n\n"
    "Output ONLY this JSON (no prose, no code fences):\n"
    '{"entity":"people|availability|jobs|schedule|unknown",'
    '"notes":"<one sentence>",'
    '"layout":"people_in_columns|people_in_rows",'
    '"people":[{"name":"<name>","col":<int or null>,"row":<int or null>}],'
    '"name_row":<int or null>,"name_col":<int or null>,'
    '"days":{"kind":"date|weekday|none","col":<int or null>,"row":<int or null>,'
    '"labels":[{"index":<int>,"value":"YYYY-MM-DD or mon..sun"}]},'
    '"hours_row":<int or null>,"hours_col":<int or null>,'
    '"shifts_row":<int or null>,"shifts_col":<int or null>,'
    '"shifts_period":"week|total|null",'
    '"level_row":<int or null>,"level_col":<int or null>,'
    '"vocabulary":{"<cell text>":{"start":"HH:MM","end":"HH:MM"} or null or "unclear"},'
    '"level_values":{"<cell text>":"beginner|neutral|expert"}}'
)

LAYOUT_MAX_TOKENS = 12000
MANY_PEOPLE = 16
_MANY_PEOPLE_NOTE = (
    "\n\nThis sheet has MANY people: leave `people` an empty list, give name_row / name_col, and add "
    "`not_people`: every text on that name line that is NOT an employee (headings, sums, notes, legends). "
    "The program takes all other texts on the line as the employees."
)
_ENTITIES = ("people", "availability", "jobs", "schedule", "unknown")

MAX_DISTINCT_TEXTS = 150


def _col_letter(index: int) -> str:
    """0-based column index -> spreadsheet letter (0 -> A, 26 -> AA)."""
    letters = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _name_source(axis: str, fixed: int | None, indices: list[int]) -> str:
    if not indices:
        return ""
    lo, hi = min(indices), max(indices)
    if axis == "col":
        where = f"row {fixed + 1}" if fixed is not None else "the header row"
        span = f"column {_col_letter(lo)}" if lo == hi else f"columns {_col_letter(lo)}–{_col_letter(hi)}"
        return f"names read from {where}, {span}"
    where = f"column {_col_letter(fixed)}" if fixed is not None else "the first column"
    span = f"row {lo + 1}" if lo == hi else f"rows {lo + 1}–{hi + 1}"
    return f"names read from {where}, {span}"


def _oversized(rows: list[list]) -> bool:
    return len(rows) > MAX_LLM_ROWS or sum(_filled(r) for r in rows) > MAX_LLM_CELLS


def _sample_rows(rows: list[list]) -> list[list]:
    """The first rows of a large sheet that fit the model's cell budget — enough to say
    WHAT the sheet is (a roster with names in the cells, a jobs list, an availability
    grid), which is all the classification pass uses."""
    out: list[list] = []
    cells = 0
    for row in rows[:MAX_LLM_ROWS]:
        cells += _filled(row)
        if cells > MAX_SAMPLE_CELLS:
            break
        out.append(row)
    return out


def _llm_classify_oversized(rows: list[list], file_name: str) -> str | None:
    sample = _sample_rows(rows)
    if len(sample) < 2:
        return None
    user_prompt = (
        f"File name: {file_name or 'attached sheet'}\n"
        f"This is only the FIRST PART of a larger sheet ({len(sample)} of {len(rows)} rows); "
        "only your `entity` classification will be used.\n"
        f"Spreadsheet grid (R<row>: C<col>=<value>):\n{_grid_text_for_llm(sample)}\n\n"
        "Return ONLY the JSON described."
    )
    try:
        raw = ask_model_json(_LAYOUT_SYSTEM, user_prompt, provider=IMPORT_LLM_PROVIDER,
                             model=IMPORT_LLM_MODEL, max_tokens=1200)
    except Exception as exc:
        logger.warning("spreadsheet classification failed: %s", exc)
        return None
    data = _parse_layout_reply(raw)
    if not isinstance(data, dict):
        return None
    entity = str(data.get("entity") or "").strip().lower()
    return entity if entity in _ENTITIES else None


def _vocab_key(text: Any) -> str:
    """The vocabulary key for a cell: trimmed, lowercased, inner whitespace collapsed —
    so 'Abends ', 'abends' and 'ABENDS' share one entry, while a time range like '9-17'
    keeps its digits (unlike `_norm`, which is for header/name matching)."""
    return re.sub(r"\s+", " ", str(text if text is not None else "").strip().lower())


def _distinct_cell_texts(rows: list[list]) -> list[str]:
    """The distinct short texts in the grid (most frequent first), minus things that are
    obviously not availability values: dates, weekday names, numbers. Names and labels
    slip through on purpose — the model is told to leave those out of the vocabulary, and
    transcription never consults the vocabulary for them anyway."""
    counts: dict[str, int] = {}
    for row in rows[:MAX_LLM_ROWS]:
        for val in row[:MAX_LLM_COLS]:
            key = _vocab_key(val)
            if not key or len(key) > 40:
                continue
            if _parse_date(val) or _weekday_key(val) or re.fullmatch(r"[\d.,]+", key):
                continue
            counts[key] = counts.get(key, 0) + 1
    ordered = sorted(counts, key=lambda k: (-counts[k], k))
    return ordered[:MAX_DISTINCT_TEXTS]


def _grid_text_for_llm(rows: list[list]) -> str:
    """Coordinate-tagged rendering: every non-empty cell as `C<col>=<value>`. Tagging each
    cell with its column index stops a capable model from drifting values to the wrong
    column on a sparse grid (which plain ' | ' separation caused)."""
    lines = []
    for r, row in enumerate(rows[:MAX_LLM_ROWS]):
        cells = []
        # MAX_LLM_COLS, not fewer: a transposed roster carries one PERSON per column,
        # and a tighter cap silently dropped everyone past it (MAX_LLM_CELLS still
        # bounds the overall prompt).
        for c, val in enumerate(row[:MAX_LLM_COLS]):
            s = str(val if val is not None else "").strip().replace("\n", " ")
            if not s:
                continue
            cells.append(f"C{c}={s[:300] + '…' if len(s) > 300 else s}")  # a legend is often one long cell
        if cells:
            lines.append(f"R{r}: " + "  ".join(cells))
    return "\n".join(lines)


def _loads_json_object(text: str) -> Any:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
        return None


def _parse_layout_reply(raw: str) -> dict | None:
    """The model's layout reply as a dict."""
    data = _loads_json_object(raw)
    if isinstance(data, dict):
        return data
    head = re.search(r'"entity"\s*:\s*"([a-z]+)"', raw or "")
    if head and head.group(1) in _ENTITIES:
        salvaged: dict[str, Any] = {"entity": head.group(1), "truncated": True}
        note = re.search(r'"notes"\s*:\s*"((?:[^"\\]|\\.)*)"', raw or "")
        if note:
            salvaged["notes"] = note.group(1)
        return salvaged
    return None


_NON_PERSON_NAMES = {
    "legende", "legend", "total", "summe", "gesamt", "notes", "notizen", "note",
    "hinweis", "hinweise", "name", "mitarbeiter", "team", "woche", "week", "kw",
    # the same words in the other languages rosters arrive in
    "employee", "employees", "nom", "nombre", "nome", "nazwisko", "isim", "calisan", "legende", "leyenda",
    "leggenda", "legenda", "totale", "totaal", "suma", "razem", "toplam", "remarques", "observaciones",
    "bemerkung", "bemerkungen", "uwagi", "notlar",
}

# A week label standing where a name would ("KW 37", "Week 3", "37. KW").
_WEEK_LABEL_RE = re.compile(
    r"^(?:kw|wk|week|woche|kalenderwoche|semaine|semana)\s*\.?\s*\d{1,2}$|^\d{1,2}\s*\.?\s*(?:kw|week|woche)$"
)


# "B: 8-20", "F - 6 bis 14 Uhr": a code, a sign, and the hours it stands for.
_LEGEND_LINE_RE = re.compile(r"^\s*(\S{1,12})\s*(?::|–|-|→)\s*\D{0,6}\d")


def _is_non_person_name(name: str) -> bool:
    """A label, not a person: a known label word ("Legende", "Summe"), a week label
    ("KW 37"), a cell ending in a colon ("Diese Woche:", "Name:") — a colon introduces
    what follows, a person's name never ends in one — or a question ("Wie viele
    Schichten in der Woche?", the shift-count row's label)."""
    text = str(name or "").strip()
    if text.endswith(":") or "?" in text or "=" in text:  # "B = 8 bis 20 Uhr" explains a code
        return True
    if _WEEK_LABEL_RE.match(_deaccent(text).lower()):
        return True
    return _norm(text) in _NON_PERSON_NAMES


def _custom_event(day: date, start: str, end: str, idx: int) -> dict:
    try:
        eh, em = (int(x) for x in end.split(":"))
    except ValueError:
        eh, em = 17, 0
    end_day = day
    if eh >= 24 or end <= start:
        end_day = day + timedelta(days=1)
        if eh >= 24:
            eh -= 24
    return {
        "id": f"import-{day.isoformat()}-{idx}",
        "title": "",
        "start": f"{day.isoformat()}T{start}:00",
        "end": f"{end_day.isoformat()}T{eh:02d}:{em:02d}:00",
        "allDay": False,
        "color": "#8b7e74",
    }


def _coerce_time(value: Any, default: str) -> str:
    if value is None:
        return default
    match = re.match(r"(\d{1,2})(?:[:.h](\d{2}))?\s*(am|pm)?", str(value).strip(), re.IGNORECASE)
    return _fmt_time(int(match.group(1)), int(match.group(2) or 0), match.group(3)) if match else default


def _as_index(value: Any) -> int | None:
    try:
        idx = int(value)
    except (TypeError, ValueError):
        return None
    return idx if idx >= 0 else None


def _parse_day_label(value: Any) -> tuple[str, str] | None:
    """('date', 'YYYY-MM-DD') | ('weekday', 'mon') | None for a row/column label."""
    day = _parse_date(value)
    if day is not None:
        return "date", day.isoformat()
    key = _weekday_key(value)
    if key:
        return "weekday", key
    return None


def _unclear_texts(raw: Any) -> set[str]:
    """The entries the reading itself does not understand: only the owner knows what they mean."""
    return {_vocab_key(k) for k, v in raw.items() if isinstance(v, str) and v.strip().lower() == "unclear"} if isinstance(raw, dict) else set()


def _says_nothing(text: str, unclear: set[str]) -> bool:
    """Somebody who writes a question mark into an entry ("F? dentist") is not sure of it."""
    return _vocab_key(text) in unclear or "?" in text


def _layout_vocabulary(raw: Any) -> dict[str, tuple[str, str] | None]:
    """Validate the model's vocabulary: key -> (start, end) window, or None = off.
    Entries that aren't a window or null are dropped (the deterministic cell parser
    then handles that text)."""
    vocab: dict[str, tuple[str, str] | None] = {}
    if not isinstance(raw, dict):
        return vocab
    for key, value in raw.items():
        k = _vocab_key(key)
        if not k:
            continue
        if value is None or (isinstance(value, str) and value.strip().lower() in ("off", "no", "none", "null", "", "unclear")):
            vocab[k] = None
        elif isinstance(value, dict) and (value.get("start") or value.get("end")):
            vocab[k] = (
                _coerce_time(value.get("start"), _DEFAULT_AVAIL_START),
                _coerce_time(value.get("end"), _DEFAULT_AVAIL_END),
            )
    return vocab


_PLAIN_RANGE_RE = re.compile(r"(\d{1,2})(?:[:.,]\d\d)?\s*(?:-|–|bis)\s*(\d{1,2})(?:[:.,]\d\d)?(?:\s*uhr)?")


def _on_a_24_hour_clock(vocab: dict[str, tuple[str, str] | None]) -> dict[str, tuple[str, str] | None]:
    """Beside "6-22", "6-4" ends at four in the morning: whoever writes 22 would have written 16.
    The model sometimes makes it the afternoon."""
    if any(re.search(r"\d\s*[ap]\.?m\b", key) for key in vocab):  # who writes 8am somewhere means 5 pm by "9-5"
        return {key: _in_the_afternoon(key, window) for key, window in vocab.items()}
    plain = {key: found for key in vocab if (found := _PLAIN_RANGE_RE.fullmatch(key))}
    if not any(12 < int(hour) <= 24 for found in plain.values() for hour in found.groups()):
        return vocab
    out = dict(vocab)
    for key, found in plain.items():
        if window := vocab[key]:
            out[key] = (_as_written(window[0], found.group(1)), _as_written(window[1], found.group(2)))
    return out


_EARLY_WORDS = {"früh", "frueh", "morgens", "vormittag", "vormittags", "tags", "tag", "early", "morning", "day", "matin", "jour", "mañana", "manana", "mattina"}
_WHOLE_DAY_WORDS = {_vocab_key(w) for w in ("ganzer Tag", "ganzen Tag", "ganztags", "ganztägig", "all day", "whole day", "full day",
                                            "toute la journée", "todo el día", "tutto il giorno", "o dia todo")}
_OPENING_HOURS_RE = re.compile(r"\b(?:ge[öo]ffnet|offen|[öo]ffnungszeiten|open|opening|hours|ouvert|horaires|abierto|aperto|aberto)\b", re.IGNORECASE)
_LATE_WORDS = {"spät", "spaet", "abend", "abends", "late", "evening", "soir", "noche", "sera"}


# "Any time" and what people write around it. Every word must be known: "any time except Monday" or
# "always, but only evenings" is no whole day, and too many hours are worse than a question.
_ANY_TIME_RE = re.compile(
    r"\bany ?time\b|\bat all times\b|\balways\b|\bwhenever\b|\bflexib(?:le|el)\b|\b(?:all|whole|full) day\b|\bjederzeit\b|\bimmer\b|\begal\b"
    r"|\bganz(?:er|en) tag\b|\bganzt(?:ags|agig|agiger)\b|\bzu jeder zeit\b|\bn'importe quand\b|\btout le temps\b|\btoujours\b"
    r"|\btoute la journee\b|\ba cualquier hora\b|\bcualquier hora\b|\bsiempre\b|\btodo el dia\b|\ba qualsiasi ora\b|\bsempre\b"
    r"|\btutto il giorno\b|\ba qualquer hora\b|\bo dia todo\b")
_AROUND_ANY_TIME = set(
    "i am is im can could work working available free possible at ok okay yes fine good happy to and or the that day this "
    "ich bin kann konnte arbeiten verfugbar frei moglich ja passt gerne gern und oder an dem diesem tag zeitlich wann "
    "je peux travailler disponible oui et ou ce jour puedo trabajar si y o ese dia posso lavorare disponibile e "
    "trabalhar disponivel sim".split())


def _means_any_time(text: Any) -> bool:
    """"any time", "Egal", "kann jederzeit arbeiten": the whole day, and nothing beside it that limits it."""
    said = _deaccent(_vocab_key(text)).replace("’", "'")
    rest, found = _ANY_TIME_RE.subn(" ", said)
    return bool(found) and not re.search(r"[\d?]", rest) and all(
        word in _AROUND_ANY_TIME for word in re.findall(r"[^\W\d_]+", rest))


_CROSS_NAMES = {"cross", "kreuz", "croix", "cruz", "croce"}
_TICK_NAMES = {"tick", "check", "checkmark", "check mark", "haken", "häkchen", "coche", "visto", "spunta"}


def _any_time_entries(vocab: dict[str, tuple[str, str] | None], rows: list[list]) -> set[str]:
    """The entries that mean "any time": the words themselves unless the file explains them otherwise
    ("Egal | Kannst Tags und Abends"), and marks the file explains that way ("x = any time")."""
    explained = {about for about, _meaning in _legend(rows) if about}
    used: set[str] = set()
    for row in rows:
        cells = [_vocab_key(cell) for cell in row]
        used.update(cells)
        for word, beside in zip(cells, cells[1:]):  # a legend in the margin: the word, its meaning beside it
            if len(beside.split()) > 1 and beside not in vocab and not re.fullmatch(r"[\d.: -]+", beside):
                explained.add(word)
    out = {word for word in used - explained if _means_any_time(word)}
    marks = [k for k in vocab if k in _AFFIRM_MARKS | _CROSSES]
    for about, meaning in _legend(rows):
        if not about and (line := re.match(r"\s*(\S{1,12})\s+[–-]\s+(.+)$", meaning)):
            about, meaning = _vocab_key(line.group(1)), line.group(2)
        if not _means_any_time(meaning):
            continue
        if about in used or about in vocab:
            out.add(about)
        elif about in _CROSS_NAMES | _TICK_NAMES:
            named = [k for k in marks if (k in _CROSSES) == (about in _CROSS_NAMES)] or marks
            out.update(named if len(named) == 1 else ())
    return out


def _legend(rows: list[list]) -> list[tuple[str, str]]:
    """What the file explains, as (what it is about, the explanation): "F = early, 11 to 18", several of
    them in one cell, or the mark alone in one cell and its meaning in the next. ("", text) for the rest."""
    found: list[tuple[str, str]] = []
    for row in rows:
        filled = [str(cell).strip() for cell in row if cell not in (None, "") and str(cell).strip()]
        if len(filled) == 2 and not re.search(r"[=:]", filled[1]) and len(filled[0].split()) <= 3:
            found.append((_vocab_key(filled[0]), filled[1]))
            continue
        for text in filled:
            # a new explanation starts at "word =" (or "word:", but not inside "10:00")
            starts = [m.start(1) for m in re.finditer(r"(?:^|[,;|\n/(])\s*([^\s=:,;|/()]{1,20}(?:\s*\([^)]*\))?)\s*(?:=|:(?!\d)|→)", text)]
            if not starts:
                found.append(("", text))
            for begin, end in zip(starts, [*starts[1:], len(text)]):
                label, meaning = re.split(r"\s*(?:=|:(?!\d)|→)\s*", text[begin:end], maxsplit=1)
                found.append((_vocab_key(label.split("(")[0]), meaning))
    return found


def _like_the_file_says(vocab: dict[str, tuple[str, str] | None], rows: list[list]) -> dict[str, tuple[str, str] | None]:
    """A file that says "Tags 11-17, Abends 17 to close" and has one "Spät" in it means its evening, not
    some 16:00 out of a dictionary: a rare word takes the hours of the file's own usual word."""
    used = Counter(_vocab_key(cell) for row in rows for cell in row if cell)
    out = dict(vocab)
    any_time = _any_time_entries(vocab, rows)
    for word in _WHOLE_DAY_WORDS | any_time:  # never "off": from opening to closing time where the file names them
        # Too long a day does no harm: shifts are only planned while the jobs are open.
        if used[word] and (word in any_time or out.get(word) is None):
            opening = [str(cell) for row in rows for cell in row if cell and _OPENING_HOURS_RE.search(str(cell))]
            hours = next((_TIME_RANGE_RE.search(text) for text in opening if _TIME_RANGE_RE.search(text)), None)
            out[word] = (_fmt_time(int(hours.group(1)), int(hours.group(2) or 0), hours.group(3)),
                         _fmt_time(int(hours.group(4)), int(hours.group(5) or 0), hours.group(6))) if hours else ("00:00", "24:00")
    for family in (_EARLY_WORDS, _LATE_WORDS):
        known = [word for word in family if vocab.get(word)]
        if not known:
            continue
        usual = max(known, key=lambda word: used[word])
        explained = {about for about, meaning in _legend(rows) if re.search(r"\d", meaning)}
        for word in family - {usual} - explained:
            if used[word] and 10 * used[word] <= used[usual]:
                out[word] = vocab[usual]
    return out


def _in_the_afternoon(key: str, window: tuple[str, str] | None) -> tuple[str, str] | None:
    """"9-5" as 09:00-17:00 and "1-6" as 13:00-18:00 on a clock with twelve hours."""
    found = _PLAIN_RANGE_RE.fullmatch(key)
    if window is None or not found or any(int(hour) > 12 for hour in found.groups()):
        return window
    start, end = (int(hour) % 12 for hour in found.groups())
    start += 12 if start < 6 else 0
    end += 12 if end <= start else 0
    end += 12 if end <= start else 0
    return f"{start:02d}{window[0][2:]}", f"{end:02d}{window[1][2:]}"


def _as_written(time: str, hour: str) -> str:
    """"16:00" read from a 4 is 04:00; every other reading stays."""
    return f"{int(hour):02d}{time[2:]}" if int(time[:2]) == int(hour) + 12 else time


def _cell_window(text: str, vocab: dict[str, tuple[str, str] | None]) -> tuple[dict, str]:
    """One availability cell -> (DayAvailability, kind). The model's vocabulary wins
    (it saw the legend); anything it didn't cover goes through the deterministic
    parser (time ranges, marks, built-in shift words, off words)."""
    key = _vocab_key(text)
    off = {"enabled": False, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}
    if not key:
        return off, "off"
    hit = key if key in vocab else None
    if hit is None:
        # "Abends :)" -> "abends": the first word of the cell before giving up on the vocabulary.
        first = re.match(r"[^\s]+", key)
        if first and first.group(0) in vocab:
            hit = first.group(0)
    if hit is not None:
        win = vocab[hit] or (plain_range(text) if hit == key else None)
        if win is None:
            return off, "off"
        return {"enabled": True, "start": win[0], "end": win[1]}, "shift"
    if win := plain_range(text):
        return {"enabled": True, "start": win[0], "end": win[1]}, "shift"
    return _parse_avail_cell(text)


def count_entry(entries: dict[str, Any], text: str, enabled: bool, day: str | None = None) -> None:
    kind = "available" if enabled else "off" if text.strip() else "empty"
    entries[kind] = entries.get(kind, 0) + 1
    if day:
        entries["first"], entries["last"] = min(day, entries.get("first") or day), max(day, entries.get("last") or day)


def add_entries(base: dict, more: dict) -> None:
    """Two rows (or tabs) of one person become one count, or none if one of them has none."""
    one, two = base.get("entries"), more.get("entries")
    if not one or not two:
        base.pop("entries", None)
        return
    total: dict[str, Any] = {kind: one[kind] + two[kind] for kind in ("available", "off", "empty")}
    if days := [entries[end] for entries in (one, two) for end in ("first", "last") if entries.get(end)]:
        total |= {"first": min(days), "last": max(days)}
    base["entries"] = total


def _only_counts(cells: list) -> bool:
    """A line of totals: a small number under every day."""
    filled = [text for cell in cells if (text := str(cell or "").strip())]
    return len(filled) >= 5 and all(re.fullmatch(r"\d{1,2}", text) for text in filled)


def _is_heading_line(cells: list[str], own_text: str) -> bool:
    """Is what stands beside this "name" no person's days? A line of dates or weekdays ("SALA | Mon 2/8 |
    Tue 3/8"), or nothing at all beside a title with numbers in it ("SALA, 2 to 8 August")."""
    filled = [text for text in cells if text.strip()]
    if not filled:
        return bool(re.search(r"\d", own_text))
    days = [text for text in filled if not _TIME_RANGE_RE.fullmatch(text.strip()) and (_parse_day_label(text) or on_date(text))]
    return len(filled) >= 2 and len(days) >= 0.8 * len(filled)


def _is_sentence(text: str) -> bool:
    return bool(re.match(r"\s*[•*·‣]", text)) or ": " in text or len(re.findall(r"[^\W\d_]{2,}", text)) >= 5


def _locate_people(
    rows: list[list], people: Any, axis: str, fixed: int | None, warnings: list[str],
    not_people: list[str] | None = None,
) -> list[tuple[str, int]]:
    """Pin every person to the index of their column (`axis == "col"`, names along row
    `fixed`) or row (`axis == "row"`, names down column `fixed`)."""
    found: dict[int, str] = {}
    missing: list[str] = []

    def name_at(index: int) -> str:
        if fixed is None:
            return ""
        if axis == "col":
            return _cell(rows[fixed], index) if fixed < len(rows) else ""
        return _cell(rows[index], fixed) if index < len(rows) else ""

    def beside(index: int) -> list[str]:
        """Everything in this person's row (or column) but the name."""
        if axis == "col":
            return [_cell(row, index) for r, row in enumerate(rows) if r != fixed]
        return [_cell(rows[index], c) for c in range(len(rows[index])) if c != fixed]

    def line_indices() -> range:
        if fixed is None:
            return range(0)
        if axis == "col":
            return range(len(rows[fixed])) if fixed < len(rows) else range(0)
        return range(len(rows))

    for person in people if isinstance(people, list) else []:
        if not isinstance(person, dict):
            continue
        name = str(person.get("name") or "").strip()
        if not name or _is_non_person_name(name):
            continue
        index = _as_index(person.get(axis))
        if index is not None and _norm(name_at(index)) == _norm(name):
            found.setdefault(index, name_at(index).strip() or name)
            continue
        if fixed is None:
            # No name line to verify against — take the model's word.
            if index is not None:
                found.setdefault(index, name)
            else:
                missing.append(name)
            continue
        # The model's index is off (or missing): find the name on the name line.
        hit = next((i for i in line_indices() if _norm(name_at(i)) == _norm(name)), None)
        if hit is None:
            missing.append(name)
            continue
        found.setdefault(hit, name_at(hit).strip() or name)

    # Anyone on the name line the model skipped? Add them: a dropped employee is the
    # costlier mistake, and the owner reviews every row anyway.
    if fixed is not None:
        extra: list[str] = []
        others = {_norm(text) for text in not_people or []}
        legend = legend_rows(rows) if axis == "row" else set()
        for i in line_indices():
            if i in found or i in legend or (axis == "row" and i == fixed):
                continue
            text = name_at(i).strip()
            if (
                not text
                or _norm(text) in others
                or len(text) > 40
                or _norm(text) in _LABEL_TOKENS
                or _weekday_key(text)
                or _parse_date(text)
                or _is_non_person_name(text)
                or not re.search(r"[a-zà-ÿ]", text.lower())
                or _is_sentence(text)
                or _is_heading_line(beside(i), text)
                or _day_labels_in_line(beside(i))
                or _only_counts(beside(i))
            ):
                continue
            found[i] = text
            extra.append(text)
        if extra and not_people is None:
            warnings.append(
                f"Also found {', '.join(extra[:6])}{'…' if len(extra) > 6 else ''} among the name "
                f"cells that the reading had skipped — included them (remove any that aren't people)."
            )
    if missing:
        warnings.append(
            f"Couldn't locate {', '.join(missing[:6])}{'…' if len(missing) > 6 else ''} in the "
            "sheet's name cells — left out rather than read from a guessed position."
        )
    return [(found[i], i) for i in sorted(found)]


_MARK_DEFAULTS = {(_DEFAULT_AVAIL_START, _DEFAULT_AVAIL_END), ("00:00", "24:00")}


def _read_marks_as_stated(rows: list[list], vocab: dict[str, tuple[str, str] | None]) -> str:
    """A tick carries no hours."""
    ticks = [k for k, window in vocab.items() if window in _MARK_DEFAULTS and not re.search(r"\d", k)
             and (len(k) <= 2 or k in _AFFIRM_MARKS)]
    if not ticks or len({vocab[k] for k in ticks}) != 1:
        return ""
    legend = _legend(rows)
    old = vocab[ticks[0]]
    own_only = old == ("00:00", "24:00") and any(about in ticks for about, _ in legend)
    stated: dict[tuple[str, str], str] = {}
    for about, text in legend:
        first = about or _vocab_key(text.split()[0] if text.split() else "")
        if about not in ticks and (own_only or first in vocab.keys() - set(ticks) or (about and len(about) <= 2)):
            continue
        whole = f"{about} {text}"
        if len(re.findall(r"[^\W\d_]{2,}", whole)) >= (2 if about in ticks else 3) and (hit := _TIME_RANGE_RE.search(text)):
            window = (_fmt_time(int(hit.group(1)), int(hit.group(2) or 0), hit.group(3)),
                      _fmt_time(int(hit.group(4)), int(hit.group(5) or 0), hit.group(6)))
            if (int(window[1][:2]) - int(window[0][:2])) % 24 >= 3:  # "1-2 or 1 plus buffer" counts shifts
                stated.setdefault(window, whole.strip())
    if len(stated) != 1:
        return ""
    window, sentence = next(iter(stated.items()))
    if window == old:
        return ""
    for k in ticks:
        vocab[k] = window
    return f"A plain mark was read as {window[0]}–{window[1]}, because the file says: '{sentence[:120]}'."


_CROSSES = {"x", "×", "✗", "✘", "✕", "✖", "❌"}
# The sheet says itself what a cross is ("x = kann"): then the reading of that legend counts.
_CROSS_LEGEND_RE = re.compile(r"^\W*[x×✗✘✕✖❌]\W*\s*(?:=|:|–|-|heißt|bedeutet|means)\s*\D")


def _crosses_are_no(rows: list[list], vocab: dict[str, tuple[str, str] | None]) -> str:
    seen = Counter(_vocab_key(cell) for row in rows for cell in row)
    crosses = [k for k in vocab if k in _CROSSES and vocab[k] is not None]
    words = sum(seen[k] for k, window in vocab.items() if window is not None and len(re.findall(r"[^\W\d_]", k)) >= 3)
    times = sum(seen[k] for k, window in vocab.items() if window is not None and re.search(r"\d", k))
    count = sum(seen[k] for k in crosses)
    if not count or any(_CROSS_LEGEND_RE.search(k) for k in seen):
        return ""
    if words + times < (3 if times > words and not _gaps_between_entries(rows, vocab) else 10) * count:
        return ""
    for k in crosses:
        vocab[k] = None
    return f"A cross ({count}×) was read as NOT available: everybody who can work wrote when. Say so in one sentence."


def _gaps_between_entries(rows: list[list], vocab: dict[str, tuple[str, str] | None]) -> bool:
    """Whether people left days empty: more than a few empty cells between two entries of a line."""
    empty = entries = 0
    for row in rows:
        at = [i for i, cell in enumerate(row) if _vocab_key(cell) in vocab]
        if len(at) >= 3:
            entries += len(at)
            empty += sum(1 for i in range(at[0], at[-1]) if not str(row[i] or "").strip())
    return empty > 0.05 * entries


def _shift_counts_note(people: int, per: str) -> str:
    """How many shifts somebody wants is a number the solver can hold them to: nothing to ask."""
    return (f"The sheet also says how many SHIFTS {people} of these people want ({per}). apply_import keeps them as each "
            "person's number of shifts. Do NOT ask the owner about it: say it in one short sentence. Only if the owner "
            "wants target hours instead, pass shifts_as=\"hours\".")


def _coming(month: int, today: date | None = None) -> tuple[int, int]:
    """(year, month) of the next such month: people hand in availability for the future."""
    now = today or day_labels.current_day()
    return (now.year if month >= now.month else now.year + 1), month


def _whose(entries: dict[str, list[str]]) -> str:
    return "; ".join(f'"{text}" for {", ".join(whose[:4])}' + (f" and {len(whose) - 4} more" if len(whose) > 4 else "")
                     for text, whose in list(entries.items())[:6]) + (f"; and {len(entries) - 6} other words" if len(entries) > 6 else "")


def _transcribe(rows: list[list], layout: dict, file_name: str = "") -> Result | None:
    """Read the cells EXACTLY according to an interpreted layout — pure, deterministic,
    testable without a model. Returns None when the layout is unusable (the caller then
    falls back to the fully deterministic parser)."""
    if not isinstance(layout, dict) or not rows:
        return None
    entity = str(layout.get("entity") or "unknown").lower()
    if entity == "jobs":
        return _unsupported("jobs", 0, ["This looks like a list of jobs/positions, which isn't supported yet."])
    if entity == "schedule":
        note = str(layout.get("notes") or "").strip()
        return _unsupported("schedule", 0, [note] if note else [])
    orientation = str(layout.get("layout") or "").lower()
    if orientation not in ("people_in_columns", "people_in_rows"):
        return None
    warnings: list[str] = []
    vocab = _like_the_file_says(_on_a_24_hour_clock(_layout_vocabulary(layout.get("vocabulary"))), rows)
    any_time = _any_time_entries(vocab, rows)
    unclear = _unclear_texts(layout.get("vocabulary")) - any_time
    raw_levels = layout.get("level_values") if isinstance(layout.get("level_values"), dict) else {}
    level_values = {
        _norm(k): str(v).strip().lower()
        for k, v in raw_levels.items()
        if str(v).strip().lower() in ("beginner", "neutral", "expert")
    }
    days = layout.get("days") if isinstance(layout.get("days"), dict) else {}
    kind = str(days.get("kind") or "none").lower()
    explicit_labels: dict[int, tuple[str, str]] = {}
    for entry in days.get("labels") if isinstance(days.get("labels"), list) else []:
        if not isinstance(entry, dict):
            continue
        idx = _as_index(entry.get("index"))
        parsed = _parse_day_label(entry.get("value"))
        if idx is not None and parsed:
            explicit_labels[idx] = parsed

    transposed = orientation == "people_in_columns"
    name_line = _as_index(layout.get("name_row") if transposed else layout.get("name_col"))
    if transposed and name_line is None:
        name_line = 0
    others = layout.get("not_people")
    people = _locate_people(rows, layout.get("people"), "col" if transposed else "row", name_line, warnings,
                            [str(t) for t in others] if isinstance(others, list) else None)
    # A legend written with a colon or a dash: "B: 8-20" is nobody when B stands in the cells.
    codes = {_vocab_key(cell) for row in rows for cell in row}
    people = [(name, index) for name, index in people
              if not ((legend := _LEGEND_LINE_RE.match(name)) and _vocab_key(legend.group(1)) in codes)]
    if not people:
        return None

    # The day axis: for each row (transposed) / column (normal), its day label. What the
    # cells say comes first; the model's own list only fills what code cannot read.
    axis_index = _as_index(days.get("col") if transposed else days.get("row"))
    day_labels: dict[int, tuple[str, str]] = {}
    if kind in ("date", "weekday") and axis_index is not None:
        width = max((len(r) for r in rows), default=0)

        def line(index: int) -> dict[int, str]:
            if index < 0:
                return {}
            found = ({r: _cell(row, index) for r, row in enumerate(rows)} if transposed
                     else {c: _cell(rows[index], c) for c in range(width)} if index < len(rows) else {})
            return {pos: text for pos, text in found.items() if text and pos != name_line}

        labels = line(axis_index)
        day_labels = {pos: parsed for pos, text in labels.items() if (parsed := _parse_day_label(text))}
        if len(day_labels) < len(labels) or any(k == "weekday" for k, _ in day_labels.values()):
            # "Fr 1", "3.4.", Italian weekdays, "1 2 3" under a month title
            texts = [file_name, *(str(cell) for row in rows[:4] for cell in row if cell)]
            beside = [line(axis_index - 1), line(axis_index + 1)]
            month, named = find_month(texts), find_month_name(texts)
            read = read_line(labels, beside=beside, month=month or ((0, named) if named else None))
            if month is None and named and not any(day.date for day in read.values()):
                month = _coming(named)
                read = read_line(labels, beside=beside, month=month)
                if any(day.date for day in read.values()):
                    warnings.append(f"No year is written in the file; its month was read as {month[1]:02d}/{month[0]}.")
            if 2 * len(read) >= len(labels) - 2:
                for pos, day in read.items():
                    if day.date is not None:
                        day_labels[pos] = ("date", day.date.isoformat())
                    elif day.weekday is not None:
                        day_labels.setdefault(pos, ("weekday", _WEEKDAY_KEYS[day.weekday]))
            if not day_labels and (bare := bare_dates([labels.get(pos, "") for pos in range(max(labels, default=-1) + 1)])):
                # "3.5. | 4.5. | 5.5.": no weekday and no year to go by
                written = re.search(r"\b(20\d\d)\b", " ".join(texts))
                on = {pos: found for pos, (_kind, text) in bare.items() if (found := on_date(text))}
                first = next(iter(on.values()))[0]
                year = int(written.group(1)) if written else _coming(first)[0]
                for pos, (month_, day_) in on.items():
                    try:
                        day_labels[pos] = ("date", date(year + (month_ < first), month_, day_).isoformat())
                    except ValueError:  # 29.2. in a year without one
                        continue
                if not written:
                    warnings.append(f"No year is written in the file; its month was read as {first:02d}/{year}.")
    for pos, parsed in explicit_labels.items():
        day_labels.setdefault(pos, parsed)
    if kind in ("date", "weekday") and not day_labels:
        kind = "none"
    if kind != "none":
        dated = sum(1 for k, _ in day_labels.values() if k == "date")
        # Dates dominate → dated availability (never a weekly pattern extrapolated across
        # weeks the sheet distinguishes); weekday names only → a weekly pattern.
        kind = "date" if dated >= len(day_labels) / 2 and dated > 0 else "weekday"

    hours_pos = _as_index(layout.get("hours_row") if transposed else layout.get("hours_col"))
    shifts_pos = _as_index(layout.get("shifts_row") if transposed else layout.get("shifts_col"))
    shifts_period = str(layout.get("shifts_period") or "week").lower()
    if shifts_period not in ("week", "total"):
        shifts_period = "week"
    level_pos = _as_index(layout.get("level_row") if transposed else layout.get("level_col"))
    off_day = {"enabled": False, "start": _DEFAULT_AVAIL_START, "end": _DEFAULT_AVAIL_END}
    if crossed := _crosses_are_no(rows, vocab):
        warnings.append(crossed)
    marks = _read_marks_as_stated([[cell for c, cell in enumerate(row) if (r if transposed else c) != shifts_pos]
                                   for r, row in enumerate(rows)], vocab)
    if marks:
        warnings.append(marks)

    def value_at(person_index: int, other: int) -> str:
        # transposed: person = column, other = row; normal: person = row, other = column
        row_i, col_i = (other, person_index) if transposed else (person_index, other)
        return _cell(rows[row_i], col_i) if row_i < len(rows) else ""

    used_shift = used_default = False
    unread: dict[str, list[str]] = {}  # words nobody explained -> whose entries they are
    not_understood: dict[str, list[str]] = {}  # entries that say neither yes nor no -> whose they are
    stated: dict[tuple[str, str], tuple[str, str]] = {}  # (person, date) -> (what it means, as written)
    contradictions: list[str] = []

    def compare(name: str, day: str, text: str, window: dict) -> None:
        """Somebody who stands in the list twice may say two things about one date."""
        if not text.strip():
            return
        means = f'{window["start"]}-{window["end"]}' if window["enabled"] else "off"
        first = stated.setdefault((_norm(name), day), (means, text))
        if first[0] != means:
            contradictions.append(f'{name} ({day}): "{first[1].strip()[:40]}" and "{text.strip()[:40]}"')

    def note_guess(name: str, day: str, text: str) -> None:
        nonlocal used_default
        if text.strip().lower() in _AFFIRM_MARKS:  # a cross says "can work", only without hours
            used_default = True
        else:
            unread.setdefault(" ".join(text.split())[:40], []).append(f"{name} ({day})")

    shift_counts = 0
    mangled_range = False
    weeks_differ = 0
    records: list[dict] = []
    for name, index in people:
        record: dict[str, Any] = {"name": name, "target_hours": None, "qualification_level": None}
        if hours_pos is not None:
            record["target_hours"] = _parse_hours(value_at(index, hours_pos))
        if shifts_pos is not None:
            raw_shifts = value_at(index, shifts_pos)
            wanted = _parse_shift_count(raw_shifts)
            if wanted is not None:
                record["desired_shifts"] = {
                    "min": wanted[0], "max": wanted[1], "period": shifts_period,
                }
                shift_counts += 1
                mangled_range |= wanted[0] != wanted[1] and _parse_date(raw_shifts) is not None
        if level_pos is not None:
            raw_level = value_at(index, level_pos)
            record["qualification_level"] = level_values.get(_norm(raw_level)) or _norm_level(raw_level, {})
        if kind == "date":
            events: list[dict] = []
            entries: dict[str, Any] = {"available": 0, "off": 0, "empty": 0}
            for pos, (lk, label) in sorted(day_labels.items()):
                if lk != "date" or pos == name_line:
                    continue
                day, ck = _cell_window(value_at(index, pos), vocab)
                if _says_nothing(value_at(index, pos), unclear):
                    day, ck = dict(off_day), "off"
                    not_understood.setdefault(" ".join(value_at(index, pos).split())[:40], []).append(f"{name} ({label})")
                compare(name, label, value_at(index, pos), day)
                count_entry(entries, value_at(index, pos), day["enabled"], label)
                used_shift |= ck == "shift"
                if ck == "default":
                    note_guess(name, label, value_at(index, pos))
                if day["enabled"]:
                    events.append(_custom_event(date.fromisoformat(label), day["start"], day["end"], len(events)))
            record.update({"availability": [dict(off_day) for _ in _WEEKDAY_KEYS],
                           "availabilityMode": "custom", "customEvents": events, "entries": entries})
        elif kind == "weekday":
            slots: dict[str, dict | None] = {k: None for k in _WEEKDAY_KEYS}
            seen_days: dict[str, set[str]] = {}
            entries = {"available": 0, "off": 0, "empty": 0}
            for pos, (lk, label) in sorted(day_labels.items()):
                if lk != "weekday" or pos == name_line:
                    continue
                day, ck = _cell_window(value_at(index, pos), vocab)
                if _says_nothing(value_at(index, pos), unclear):
                    day, ck = dict(off_day), "off"
                    not_understood.setdefault(" ".join(value_at(index, pos).split())[:40], []).append(f"{name} ({label})")
                used_shift |= ck == "shift"
                if ck == "default":
                    note_guess(name, label, value_at(index, pos))
                count_entry(entries, value_at(index, pos), day["enabled"])
                seen_days.setdefault(label, set()).add(f"{day['start']}-{day['end']}" if day["enabled"] else "")
                cur = slots[label]
                if cur is None or (not cur["enabled"] and day["enabled"]):
                    slots[label] = day
            weeks_differ += any(len(kinds) > 1 for kinds in seen_days.values())
            record.update({
                "availability": [slots[k] if slots[k] is not None else dict(off_day) for k in _WEEKDAY_KEYS],
                "availabilityMode": "basic", "customEvents": [], "entries": entries,
            })
        records.append(record)

    result_entity = "people" if kind == "none" else "availability"
    note = str(layout.get("notes") or "").strip()
    if note:
        warnings.insert(0, note)
    if kind == "date":
        dates = sorted(label for k, label in day_labels.values() if k == "date")
        warnings.append(
            f"The sheet names real dates, {dates[0]} to {dates[-1]}, so availability was imported as DATED entries on "
            "exactly those days (not a repeating weekly pattern). A month the owner names without a year is the one in the "
            "sheet: set that planning window without asking."
        )
        down, across = _day_header_lines(rows)
        labelled = [_cell(rows[r], c) for r, line in down.items() for c in line] + [_cell(rows[r], c) for c, line in across.items() for r in line]
        read_dates = {(int(day[5:7]), int(day[8:])) for day in dates}
        read_labels = {_cell(rows[pos], axis_index) if transposed else _cell(rows[axis_index], pos)
                       for pos in day_labels} if axis_index is not None else set()
        left_out = list(dict.fromkeys(text for text in labelled if text not in read_labels and (on := on_date(text)) and on not in read_dates))
        if left_out:
            warnings.append(
                f"NOT READ: the sheet also has {len(left_out)} other date(s), {left_out[0]} to {left_out[-1]}, whose entries are missing "
                "above. Do not say that the file lacks them: read them with read_spreadsheet and store them with set_availability."
            )
    if weeks_differ:
        warnings.append(
            f"The sheet shows several weeks without dates, and for {weeks_differ} people they differ: only the first entry "
            "of each weekday was taken. Ask the owner which dates the weeks stand for before applying this.")
    if whole := sorted(k for k in any_time if vocab.get(k) == ("00:00", "24:00"))[:6]:
        warnings.append(f"{', '.join(repr(k) for k in whole)} means any time and was stored as the whole day. Shifts are only planned "
                        "while the jobs are open, so there is nothing to ask or to correct.")
    if used_shift and vocab:
        shown = ", ".join(
            f"{k}={v[0]}–{v[1]}" if v else f"{k}=off"
            for k, v in list(vocab.items())[:8]
        )
        warnings.append(f"Shift words were read as: {shown} — check and adjust them in review. When the owner speaks of a day, "
                        "evening or night shift, these are its hours: use them for the jobs, never ask for them.")
    if not_understood:
        warnings.append(f"ASK THE OWNER, in one question that names these entries, whether and when they can work: {_whose(not_understood)}. "
                        "Until then they count as NOT available. Everything else is clear: store it without waiting.")
    if contradictions:
        warnings.append(f"ASK THE OWNER, in one question, which entry counts, because the file says two things: {'; '.join(contradictions[:8])}"
                        + (f"; and {len(contradictions) - 8} more" if len(contradictions) > 8 else "")
                        + ". Until then the first one was taken, or the only one with times.")
    if unread:
        shown = _whose(unread)
        warnings.append(f"ASK THE OWNER, in one question that names these entries, what they mean: {shown}. Until then they count as "
                        f"{_DEFAULT_AVAIL_START}–{_DEFAULT_AVAIL_END}, which is only a guess. Everything else is clear: store it without waiting.")
    if used_default:
        warnings.append(f"Entries without a clear time used a default {_DEFAULT_AVAIL_START}–{_DEFAULT_AVAIL_END} window.")
    if shift_counts:
        per = "per week" if shifts_period == "week" else "over the sheet's whole span"
        warnings.append(_shift_counts_note(shift_counts, per))
    if mangled_range:
        warnings.append(
            "Some shift numbers were stored by Excel as dates because a range was typed "
            "(\"3-4\" became 2026-04-03) — they were read back as the range 3–4."
        )
    return {"entity": result_entity, "supported": True, "records": records,
            "rowCount": len(records), "warnings": warnings,
            "nameSource": _name_source("col" if transposed else "row", name_line, [i for _, i in people]),
            # Internal (popped by `_guard_reading`): every text the model gave a meaning
            # (an available window or "off"), so the names-in-the-cells check never takes
            # this sheet's own shift or absence words for names.
            "_valueTexts": list(vocab)}


def _llm_interpret_layout(rows: list[list], file_name: str, effort: str = "low") -> dict | None:
    """Ask the model for the layout + vocabulary of a (small) sheet. None on any failure."""
    if _oversized(rows):
        return None  # too large to send — see _llm_classify_oversized + the fallback
    distinct = _distinct_cell_texts(rows)
    many = (people_in(rows) or 0) >= MANY_PEOPLE
    user_prompt = (
        f"File name: {file_name or 'attached sheet'}\n"
        f"Spreadsheet grid (R<row>: C<col>=<value>):\n{_grid_text_for_llm(rows)}\n\n"
        "Distinct cell texts (map each availability value in `vocabulary`; skip names/labels):\n"
        + "\n".join(f"- {t}" for t in distinct)
        + (_MANY_PEOPLE_NOTE if many else "")
        + "\n\nReturn ONLY the JSON described."
    )
    try:
        if effort == "low":
            raw = quickest(lambda: ask_model_json(_LAYOUT_SYSTEM, user_prompt, provider=IMPORT_LLM_PROVIDER,
                                                  model=IMPORT_LLM_MODEL, max_tokens=LAYOUT_MAX_TOKENS), 15.0, 60.0)
        else:
            raw = ask_text(_LAYOUT_SYSTEM, user_prompt, provider=IMPORT_LLM_PROVIDER, model=IMPORT_LLM_MODEL,
                           effort=effort, max_tokens=LAYOUT_MAX_TOKENS)
    except Exception as exc:
        logger.warning("spreadsheet layout interpretation failed: %s", exc)
        return None
    data = _parse_layout_reply(raw)
    if isinstance(data, dict) and data.get("truncated"):
        logger.warning("spreadsheet layout reply was cut off; kept only its entity (%s)", data.get("entity"))
    return data if isinstance(data, dict) else None


def _llm_extract(rows: list[list], file_name: str, effort: str = "low") -> Result | None:
    """PRIMARY path: the model interprets (layout + vocabulary), code transcribes. Returns
    records in the standard shape, or None to fall back to the deterministic parser."""
    layout = _llm_interpret_layout(rows, file_name) if effort == "low" else _llm_interpret_layout(rows, file_name, effort)
    if layout is None:
        return None
    try:
        return _transcribe(rows, layout, file_name)
    except Exception as exc:
        logger.warning("spreadsheet transcription failed: %s", exc)
        return None


def people_in(rows: list[list]) -> int | None:
    """A deterministic lower-bound-ish estimate of how many DISTINCT people the raw
    grid holds, used only to cross-check the LLM extraction (which has been seen to
    silently drop names)."""
    if len(rows) < 2:
        return None
    for h in (0, 1):
        if h >= len(rows) - 1:
            break
        axis_col, _mode = _day_axis_column(rows[h + 1:])
        if axis_col is not None:
            header = rows[h]
            count = sum(
                1 for i, cell in enumerate(header)
                if i != axis_col and str(cell or "").strip()
                and _norm(cell) not in _LABEL_TOKENS and not _weekday_key(cell)
            )
            return count or None
    hidx = _detect_header_row(rows)
    header, data_rows = rows[hidx], rows[hidx + 1:]
    if not data_rows:
        return None
    name_idx = _guess_name_column(header)
    legend = legend_rows(rows)
    names = {_norm(text) for r, row in enumerate(data_rows, hidx + 1) if r not in legend and (text := _cell(row, name_idx)) and not _is_sentence(text) and not _is_non_person_name(text)
             and not _is_heading_line([_cell(row, c) for c in range(len(row)) if c != name_idx], text)}
    return len(names) or None


def _merge_duplicate_records(result: Result) -> Result:
    """Collapse records that share a name (multi-week sheets often list every person once
    PER WEEK) into one record each. Availability merges by UNION per weekday — available if
    available in any duplicate, with the widest window — matching the multi-week semantics
    the extraction paths already promise. First non-null hours/level wins."""
    records = result.get("records") or []
    if len(records) < 2:
        return result
    merged: dict[str, dict] = {}
    order: list[str] = []
    dupe_names: list[str] = []
    for rec in records:
        key = _norm(rec.get("name"))
        if not key:
            key = f"__blank{len(order)}"
        if key not in merged:
            merged[key] = rec
            order.append(key)
            continue
        base = merged[key]
        if base.get("name") not in dupe_names:
            dupe_names.append(str(base.get("name")))
        add_entries(base, rec)
        for field in ("target_hours", "qualification_level", "desired_shifts"):
            if base.get(field) is None and rec.get(field) is not None:
                base[field] = rec[field]
        # Dated availability merges by date: the duplicates are different weeks of the
        # same person, so their events concatenate (first occurrence wins a same-day
        # clash). Either record being "custom" makes the merged one custom — dated
        # info must never be silently downgraded to a weekly pattern.
        cb = rec.get("customEvents")
        if isinstance(cb, list) and cb:
            ca = base.get("customEvents") if isinstance(base.get("customEvents"), list) else []
            seen_days = {str(e.get("start", ""))[:10] for e in ca if isinstance(e, dict)}
            ca.extend(e for e in cb if isinstance(e, dict) and str(e.get("start", ""))[:10] not in seen_days)
            base["customEvents"] = ca
            base["availabilityMode"] = "custom"
            if not isinstance(base.get("availability"), list):
                base["availability"] = rec.get("availability")
        a, b = base.get("availability"), rec.get("availability")
        if isinstance(b, list) and not isinstance(a, list):
            base["availability"] = b
            base.setdefault("availabilityMode", rec.get("availabilityMode", "basic"))
            base.setdefault("customEvents", rec.get("customEvents", []))
        elif isinstance(a, list) and isinstance(b, list):
            for i in range(min(len(a), len(b))):
                da, db = a[i], b[i]
                if not isinstance(da, dict) or not isinstance(db, dict):
                    continue
                if db.get("enabled") and not da.get("enabled"):
                    a[i] = db
                elif da.get("enabled") and db.get("enabled"):
                    # Zero-padded HH:MM compares correctly as a string ("24:00" included).
                    da["start"] = min(str(da.get("start") or ""), str(db.get("start") or "")) or da.get("start")
                    da["end"] = max(str(da.get("end") or ""), str(db.get("end") or "")) or da.get("end")
    if dupe_names:
        result["records"] = [merged[k] for k in order]
        result["rowCount"] = len(result["records"])
        shown = ", ".join(dupe_names[:8]) + ("…" if len(dupe_names) > 8 else "")
        result["warnings"].append(
            f"The sheet listed {len(dupe_names)} name(s) more than once ({shown}) — "
            "merged each into one person (availability combined across the duplicates)."
        )
    return result


def _has_any_availability(record: dict) -> bool:
    events = record.get("customEvents")
    if isinstance(events, list) and events:
        return True
    week = record.get("availability")
    return isinstance(week, list) and any(isinstance(d, dict) and d.get("enabled") for d in week)


_GUARD_MAX_ROWS = 400
_GUARD_MAX_COLS = 120
# Brackets hold side notes beside a name or a value ("Jo (Abruf)", "x (ab 18)").
_SIDE_NOTE_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def _day_labels_in_line(cells: list) -> dict[int, tuple[str, str]]:
    """{position: day label} when this row (or column) is a DAY HEADER — at least three
    weekday names / dates, and at least half of its filled cells — else {}."""
    labels: dict[int, tuple[str, str]] = {}
    filled = 0
    for i, cell in enumerate(cells):
        if not str(cell or "").strip():
            continue
        filled += 1
        parsed = _parse_day_label(cell)
        if parsed:
            labels[i] = parsed
    # "Lun 7 jun", "gio 15/07": a day only beside its neighbours
    worded = {i: str(cell) for i, cell in enumerate(cells) if re.search(r"[^\W\d_]{2,}", str(cell or "")) and re.search(r"\d", str(cell))}
    if len(labels) < filled and len(worded) >= 3:
        for i, day in read_line(worded).items():
            if day.date or day.weekday is not None:
                labels.setdefault(i, ("date", day.date.isoformat()) if day.date else ("weekday", _WEEKDAY_KEYS[day.weekday]))
    return labels if len(labels) >= 3 and 2 * len(labels) >= filled else {}


def _day_header_lines(rows: list[list]) -> tuple[dict[int, dict[int, tuple]], dict[int, dict[int, tuple]]]:
    """(header rows {row: {col: label}}, header columns {col: {row: label}}). Cells of a
    header ROW are left out of the column scan: a row of dates across puts one date into
    every column, which would otherwise make each of them a column of days."""
    grid = [row[:_GUARD_MAX_COLS] for row in rows[:_GUARD_MAX_ROWS]]
    header_rows = {r: labels for r, row in enumerate(grid) if (labels := _day_labels_in_line(row))}
    header_cols: dict[int, dict[int, tuple]] = {}
    for c in range(max((len(row) for row in grid), default=0)):
        labels = _day_labels_in_line(["" if r in header_rows else _cell(row, c) for r, row in enumerate(grid)])
        if labels:
            header_cols[c] = labels
    return header_rows, header_cols


def _day_cell_kind(text: str, value_texts: set[str] | frozenset[str]) -> str | None:
    """What one cell under a day label holds: 'value' (an availability value — a time, a
    shift word, a mark, an off word, or a text the model read as an available window),
    'word' (any other text with letters — on a worked roster, a name) or None (empty, a
    number, a day label)."""
    base = _SIDE_NOTE_RE.sub(" ", str(text or "")).strip() or str(text or "").strip()
    key, base_key = _vocab_key(text), _vocab_key(base)
    if not base_key or _parse_day_label(base):
        return None
    if {key, base_key, base_key.split(" ")[0]} & set(value_texts):
        return "value"
    if base_key in _OFF_WORDS or base_key in _AFFIRM_MARKS:
        return "value"
    _day, kind = _parse_avail_cell(base)
    if kind in ("timed", "shift"):
        return "value"
    return "word" if re.search(r"[^\W\d_]", base_key) else None


def _names_in_cells(rows: list[list], value_texts: set[str] | frozenset[str] = frozenset()) -> str | None:
    """An observation when the cells under the sheet's day headers hold NAMES rather than
    availability — a roster of who worked which shift — else None."""
    header_rows, header_cols = _day_header_lines(rows)
    if not header_rows and not header_cols:
        return None
    grid = [row[:_GUARD_MAX_COLS] for row in rows[:_GUARD_MAX_ROWS]]
    under: list[tuple[tuple, str]] = []  # (day position, cell text)
    for h, labels in header_rows.items():
        for c in labels:
            for r in range(h + 1, len(grid)):
                if c in header_rows.get(r, {}):
                    break  # the next block's header
                if text := _cell(grid[r], c):
                    under.append((("row", h, c), text))
    for v, labels in header_cols.items():
        for r in labels:
            for c in range(v + 1, len(grid[r])):
                if r in header_cols.get(c, {}):
                    break
                if text := _cell(grid[r], c):
                    under.append((("col", v, r), text))

    by_day: dict[tuple, list[str]] = {}
    shown: dict[str, str] = {}
    values = 0
    for pos, text in under:
        kind = _day_cell_kind(text, value_texts)
        if kind == "value":
            values += 1
        elif kind == "word":
            base = _SIDE_NOTE_RE.sub(" ", text).strip() or text
            by_day.setdefault(pos, []).append(_norm(base))
            shown.setdefault(_norm(base), base)
    words = sum(len(keys) for keys in by_day.values())
    distinct = {k for keys in by_day.values() for k in keys}
    if words < 6 or words < 2 * values or len(distinct) < 4:
        return None
    once_a_day = sum(len(set(keys)) for keys in by_day.values())
    if once_a_day < 0.9 * words:
        return None

    days_seen = {k: sum(1 for keys in by_day.values() if k in keys) for k in distinct}
    examples = ", ".join(f'"{shown[k]}"' for k in sorted(distinct, key=lambda k: (-days_seen[k], k))[:4])
    recurring = sum(1 for n in days_seen.values() if n > 1)
    where = []
    if header_rows:
        shown_rows = sorted(header_rows)
        where.append("rows " + ", ".join(str(r + 1) for r in shown_rows[:4]) + ("…" if len(shown_rows) > 4 else "")
                     if len(shown_rows) > 1 else f"row {shown_rows[0] + 1}")
    if header_cols:
        where.append("column" + ("s " if len(header_cols) > 1 else " ") + ", ".join(_col_letter(c) for c in sorted(header_cols)[:4]))
    return (
        f"The cells under this sheet's weekday/date headers ({' and '.join(where)}) hold {len(distinct)} "
        f"different entries that are no availability value (e.g. {examples}), nearly each at most once "
        f"per day{', most of them again on other days' if recurring * 2 >= len(distinct) else ''}, and "
        f"{'no' if not values else 'hardly any'} times or shift words: the names are INSIDE the cells, "
        "a roster of who worked which shift where no row or column belongs to one person — so there is "
        "nothing in it to import as people or availability."
    )


def _one_week_after_the_other(rows: list[list], file_name: str) -> list[list]:
    """Blocks of days with the same people in them as one wide table (table_blocks.py): weeks
    below each other, or, with the people across the top, beside each other."""
    rows = one_line_per_person(cards_as_list(forms_as_list(rows)))
    if len(rows) > _GUARD_MAX_ROWS or _names_in_cells(rows):
        return rows
    rows = one_cell_per_day(rows)
    down, across = _day_header_lines(rows)
    if (one_table := ticks_with_hours(rows, down)) is not rows:
        return one_table
    if (whole_days := parts_of_the_day(rows, down)) is not rows:
        rows = whole_days
        down, across = _day_header_lines(rows)
    rows, _told = without_changes(rows, down)
    if down or not across:
        return side_by_side(rows, down, file_name)
    grid = turned(rows)
    joined = side_by_side(grid, across, file_name)
    return rows if joined is grid else turned(joined)


def _is_title_cell(grid: list[list], header_rows: dict[int, dict[int, tuple]], r: int, c: int) -> bool:
    """Cell (r, c) heads a block: the next row is a day header whose run of day labels
    starts at or just right of it, and its own row holds no availability value over that
    run. A person listed last above the NEXT week's header row has their days beside
    their name, so they are not a title."""
    labels = header_rows.get(r + 1)
    if not labels or r in header_rows:
        return False
    run = sorted(col for col in labels if col >= c)
    if not run or run[0] - c > 2:
        return False
    block = [run[0]]
    for col in run[1:]:
        if col != block[-1] + 1:
            break
        block.append(col)
    return not any(
        _day_cell_kind(_cell(grid[r], col), frozenset()) == "value" for col in block if col != c
    )


def _title_names(rows: list[list], names: list[str]) -> list[str]:
    """The names that appear in the sheet ONLY as block titles (`_is_title_cell`) — e.g.
    "Hier Schon" written over a week's row of dates."""
    header_rows, _cols = _day_header_lines(rows)
    if not header_rows:
        return []
    grid = [row[:_GUARD_MAX_COLS] for row in rows[:_GUARD_MAX_ROWS]]
    wanted = {_norm(n): n for n in names if _norm(n)}
    spots: dict[str, list[tuple[int, int]]] = {}
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if (key := _norm(cell)) in wanted:
                spots.setdefault(key, []).append((r, c))
    return [wanted[k] for k, where in spots.items() if all(_is_title_cell(grid, header_rows, r, c) for r, c in where)]


def _guard_reading(rows: list[list], result: Result, file_warnings: list[str]) -> Result:
    """Apply the structural checks to a finished reading (model or fallback):
    - names inside the day cells → the sheet is a worked roster: nothing to import,
      whatever the reading said (reported, with what the discarded reading had found);
    - a name that is only a block title → left out of the records (reported)."""
    value_texts = set(result.pop("_valueTexts", None) or [])
    entity = result.get("entity")
    if entity == "schedule":
        evidence = _names_in_cells(rows, value_texts)
        if evidence:
            result["warnings"] = [evidence] + [w for w in result.get("warnings") or [] if w != evidence]
        return result
    if entity not in ("people", "availability") or not result.get("supported"):
        return result
    records = [r for r in result.get("records") or [] if isinstance(r, dict)]
    evidence = _names_in_cells(rows, value_texts)
    if evidence:
        found = ", ".join(str(r.get("name")) for r in records[:6]) + ("…" if len(records) > 6 else "")
        return _unsupported(
            "schedule", 0, [evidence, f"(A reading of it as a list of people had found: {found} — discarded.)"] + file_warnings
        )
    titles = set(_title_names(rows, [str(r.get("name") or "") for r in records]))
    if titles:
        kept = [r for r in records if str(r.get("name") or "") not in titles]
        result["records"], result["rowCount"] = kept, len(kept)
        result["warnings"].append(
            f"Left out {', '.join(sorted(titles))}: written as a title right above a row of weekday/date "
            "headers, with no days of its own — not a person."
        )
        if not kept:
            return _unsupported("unknown", 0, result["warnings"])
    return result


def import_spreadsheet(file_bytes: bytes, file_name: str, ui_language: str = "en") -> Result:
    """Parse a spreadsheet and return `{entity, supported, records, rowCount, warnings}`.
    Never raises — every failure returns a safe result with an explanatory warning."""
    if not file_bytes:
        return _unsupported("unknown", 0, ["The attached file was empty."])
    try:
        rows, warnings = _parse_bytes(file_bytes, file_name)
    except Exception as exc:
        logger.warning("spreadsheet parse failed: %s", type(exc).__name__)
        return _unsupported("unknown", 0, [f"Could not read the file ({exc})."])
    return import_rows(rows, warnings, file_name)


def import_rows(rows: list[list[str]], warnings: list[str], file_name: str, effort: str = "low") -> Result:
    """`import_spreadsheet` for a tab that is already open (see rows_of)."""
    result = _import_rows(rows, warnings, file_name, effort)
    records = result.get("records") or []
    if (
        result.get("supported")
        and result.get("entity") == "availability"
        and records
        and not any(_has_any_availability(r) for r in records if isinstance(r, dict))
    ):
        names = ", ".join(str(r.get("name")) for r in records[:6] if isinstance(r, dict))
        return _unsupported(
            "unknown",
            len(records),
            [f"No availability could be read from this sheet (the reading found only: {names} — with no available day at all)."],
        )
    return result


def _import_rows(rows: list[list[str]], warnings: list[str], file_name: str, effort: str) -> Result:
    if len(rows) < 2:
        return _unsupported("unknown", max(0, len(rows) - 1), ["The sheet has a header but no data rows."])

    rows = _one_week_after_the_other(rows, file_name)
    file_warnings = list(warnings)  # the readings below append their own notes to `warnings`
    reading = _read_rows(rows, warnings, file_name, effort)
    beyond = reading.pop("_beyond", "")
    result = _guard_reading(rows, reading, file_warnings)
    if beyond and result["supported"]:  # what the guard knows better (a past roster) stays as it is
        return _unsupported("unknown", result["rowCount"], [*(w for w in result["warnings"] if "used a default" not in w), beyond])
    return result


def _read_rows(rows: list[list], warnings: list[str], file_name: str, effort: str = "low") -> Result:
    """One reading of the parsed grid: the model's (interpret + transcribe), or the
    deterministic fallback's. `_guard_reading` checks whichever comes back."""
    # PRIMARY: hand the whole (small) sheet to a capable model to interpret — ANY layout,
    # language, shift vocabulary or legend, read the way a human would. Everything below is
    # a deterministic FALLBACK for when the model is unavailable or the sheet is too large.
    extracted = _llm_extract(rows, file_name) if effort == "low" else _llm_extract(rows, file_name, effort)
    if extracted is not None:
        for w in warnings:
            if w not in extracted["warnings"]:
                extracted["warnings"].append(w)
        merged = _merge_duplicate_records(extracted)
        estimate = people_in(rows)
        if (
            merged.get("supported")
            and merged.get("entity") in ("people", "availability")
            and estimate is not None
            and estimate > merged["rowCount"]
        ):
            merged["warnings"].append(
                f"CHECK COMPLETENESS: the grid looks like it contains about {estimate} distinct "
                f"people, but only {merged['rowCount']} were extracted — names may be missing. "
                "Call import_spreadsheet again to re-read the sheet, or list the extracted names "
                "to the owner and ask whether anyone is missing BEFORE applying."
            )
        return merged

    if _oversized(rows):
        entity = _llm_classify_oversized(rows, file_name)
        if entity == "schedule":
            return _unsupported("schedule", 0, warnings)
        if entity == "jobs":
            return _unsupported("jobs", 0, warnings + ["This looks like a list of jobs/positions, which isn't supported yet."])
        warnings.append(
            f"The sheet is large ({len(rows)} rows), so it was read by the simpler parser "
            "(name column or day grid only) — check the names and the days it found."
        )

    # TRANSPOSED roster? People across the top, one row per day (dates / weekday names
    # down a leading column). Detect this BEFORE the normal header logic, which a
    # vertical day-axis confuses, and extract it deterministically (no model needed).
    for _h in (0, 1):
        if _h >= len(rows) - 1:
            break
        axis_col, axis_mode = _day_axis_column(rows[_h + 1:])
        if axis_col is not None:
            pre = [f"Skipped {_h} row(s) above the header."] if _h else []
            return _merge_duplicate_records(
                _extract_transposed(rows[_h], rows[_h + 1:], axis_col, axis_mode, warnings + pre)
            )

    # Don't assume row 0 is the header — skip title/preamble/blank rows and find it.
    hidx = _detect_header_row(rows)
    header, data_rows = rows[hidx], rows[hidx + 1:]
    if hidx > 0:
        warnings.append(f"Skipped {hidx} row(s) above the header (title/notes).")
    if not data_rows:
        return _unsupported("unknown", 0, warnings + ["Found a header but no data rows beneath it."])

    # The ONLY thing the model sees: the (detected) header + a few sample rows.
    mapping = _ask_import_map(_mapping_prompt(file_name, header, data_rows))
    entity = mapping.get("entity", "unknown")

    # Backstop the model's classification with header synonyms: a name column + two or
    # more weekday columns is an availability grid regardless of what the model guessed;
    # an unrecognized sheet still imports if the header clearly names people/weekdays.
    has_weekdays = _weekday_columns_present(header)
    if entity == "unknown" or (entity == "jobs" and has_weekdays >= 2):
        entity = _heuristic_entity(header)

    if entity == "availability" or has_weekdays >= 2:
        return _merge_duplicate_records(_availability_result(header, data_rows, mapping, warnings))

    if entity != "people":
        # Give the owner (and us) something to act on instead of a blind "no".
        cols = ", ".join(h for h in header[:10] if h) or "(no column headers found)"
        return _unsupported(
            "jobs" if entity == "jobs" else "unknown",
            len(data_rows),
            warnings + [f"Detected columns: {cols}."],
        )

    column_mapping = mapping.get("column_mapping") or {}
    value_map = mapping.get("qualification_value_map") or {}
    idx = _resolve_columns(header, column_mapping)
    if idx.get("name") is None:
        # The model didn't map a name column — guess it rather than giving up.
        idx["name"] = _guess_name_column(header)
        warnings.append(f'Assumed "{_cell(header, idx["name"]) or "the first column"}" holds the names.')
    # Backfill hours / level from header synonyms when the model under-mapped them.
    header_norm = [_norm(h) for h in header]
    if idx.get("target_hours") is None:
        idx["target_hours"] = next((i for i, n in enumerate(header_norm) if n in _HOURS_HEADER_TOKENS), None)
    if idx.get("qualification_level") is None:
        idx["qualification_level"] = next((i for i, n in enumerate(header_norm) if n in _LEVEL_HEADER_TOKENS), None)
    shifts_idx = next((i for i, n in enumerate(header_norm) if n in _SHIFTS_HEADER_TOKENS), None)

    records: list[dict] = []
    skipped = 0
    wanted_shifts = 0
    for row in data_rows:
        name = _cell(row, idx["name"])
        if not name:
            skipped += 1
            continue
        if _is_non_person_name(name):
            continue
        record = {
            "name": name,
            "target_hours": _parse_hours(_cell(row, idx["target_hours"])) if idx.get("target_hours") is not None else None,
            "qualification_level": _norm_level(_cell(row, idx["qualification_level"]), value_map) if idx.get("qualification_level") is not None else None,
        }
        wanted = _parse_shift_count(_cell(row, shifts_idx)) if shifts_idx is not None else None
        if wanted is not None:
            record["desired_shifts"] = {"min": wanted[0], "max": wanted[1], "period": "week"}
            wanted_shifts += 1
        records.append(record)
    if wanted_shifts:
        warnings.append(_shift_counts_note(wanted_shifts, "per week"))

    if skipped:
        warnings.append(f"Skipped {skipped} row(s) with no name.")
    mapped = {column_mapping.get(k) for k in ("name", "target_hours", "qualification_level")}
    unmapped = [h for h in header if h and h not in mapped]
    if unmapped:
        shown = ", ".join(unmapped[:8]) + ("…" if len(unmapped) > 8 else "")
        warnings.append(f"Columns not imported: {shown}.")

    return _merge_duplicate_records(
        {"entity": "people", "supported": True, "records": records, "rowCount": len(records), "warnings": warnings}
    )


def _unsupported(entity: str, row_count: int, warnings: list[str]) -> Result:
    return {"entity": entity, "supported": False, "records": [], "rowCount": row_count, "warnings": warnings}
