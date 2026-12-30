"""Tables that spread one entry or one person over several places, put into one plain table."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from datetime import date

from . import day_labels

DayLabels = dict[int, tuple[str, str]]  # position in the line -> ("date" | "weekday", value)
DayHeaders = dict[int, DayLabels]  # row -> its days

# Only a calendar week can be turned into dates; "Week 3" may be the third week of anything.
_CALENDAR_WEEK = re.compile(r"\b(?:kw|cw|kalenderwoche|calendar week)\W{0,2}(\d{1,2})\b|\b(\d{1,2})\W{0,2}kw\b", re.IGNORECASE)
# "3.5." without a weekday or a year. The second dot (or a slash) tells it from a time.
_BARE_DATE = re.compile(r"^(\d{1,2})(?:\.\s?(\d{1,2})\.|/(\d{1,2}))$")
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def fold(text: str) -> str:
    """Lower case without accents: "À" and "a" are one word."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(ch)).strip(" :.")


def _text(row: list, col: int) -> str:
    return re.sub(r"\s+", " ", str(row[col] or "")).strip() if 0 <= col < len(row) else ""


def _key(text: str) -> str:
    return text.casefold()


def turned(rows: list[list]) -> list[list]:
    width = max((len(row) for row in rows), default=0)
    return [[row[c] if c < len(row) else "" for row in rows] for c in range(width)]


_FROM_TO = {"von": "bis", "from": "to", "start": "end", "beginn": "ende", "anfang": "ende", "de": "a", "du": "au",
            "desde": "hasta", "debut": "fin", "inicio": "fin", "van": "tot", "dalle": "alle", "da": "a", "dal": "al", "in": "out"}
_CLOCK = re.compile(r"\d{1,2}(?:[:.,h]\d{2})?(?::00)?h?")
_CLOCK_WORDS = {"mitternacht": "24:00", "midnight": "24:00", "minuit": "24:00", "medianoche": "24:00", "mezzanotte": "24:00",
                "mittag": "12:00", "noon": "12:00", "midi": "12:00", "mediodia": "12:00", "mezzogiorno": "12:00"}


def _time(text: str) -> str:
    """"minuit" is a time as well. """
    return _CLOCK_WORDS.get(fold(text), text)


def one_cell_per_day(rows: list[list]) -> list[list]:
    """"von | bis" under every person (or every day) becomes one cell "11:00-22:00". A table with
    one such pair is a list with a line per day and stays, and so does one with any other entry."""
    for r, row in enumerate(rows):
        word = {c: fold(text) for c in range(len(row)) if (text := _text(row, c))}
        ends = {c + 1: c for c, text in word.items() if text in _FROM_TO and word.get(c + 1) == _FROM_TO[text]}
        if len(ends) >= 2:
            break
    else:
        return rows
    out = []
    pairs = odd = 0
    for at, row in enumerate(rows):
        line = [*row, *[""] * (max(ends) + 1 - len(row))]
        for end, start in ends.items():
            a, b = _tidy(_text(line, start)), _tidy(_text(line, end))
            pairs += at > r and bool(a or b)
            if at < r:
                if b not in ("", a):
                    return rows
            elif at == r:
                line[start] = ""
            elif a and b and _CLOCK.fullmatch(a) and _CLOCK.fullmatch(b):
                line[start] = f"{a}-{b}"
            elif b not in ("", a) or _CLOCK.fullmatch(a):
                odd += 1  # half a pair, or words
                line[start] = f"{a or '?'} - {b or '?'}"
        out.append([cell for c, cell in enumerate(line) if c not in ends])
    if 5 * odd > pairs:
        return rows  # these columns hold something else: leave it to the reading
    return [line for at, line in enumerate(out) if at != r or any(_text(line, c) for c in range(len(line)))]


_RANGE = re.compile(rf"(?:von )?{_CLOCK.pattern}\s*(?:-|–|bis|to|à)\s*{_CLOCK.pattern}(?: uhr)?", re.IGNORECASE)


_ONE_TIME = r"(\d{1,2})(?:\s*[:.,;h]+\s*(\d{2}))?\s*(?:uhr|uur|hrs|hs|h|u)?"
_TYPED_RANGE = re.compile(rf"(?:(?:von|from|between|de|van|dalle|dale|das|entre)\s+)?{_ONE_TIME}\s*"
                          rf"(?:[-–—~/>]+|bis|to|til|till|until|a|alle|ale|tot|hasta|as)\s*{_ONE_TIME}[\s.]*")


def plain_range(text: str) -> tuple[str, str] | None:
    """The hours of an entry that is nothing but hours, however it was typed ("7--13", "dalle 13 alle 20",
    "12h - 19h3O"), as ("07:00", "13:00"). None for "9-5", which may be the afternoon."""
    bare = fold(text)
    for word, time in _CLOCK_WORDS.items():
        bare = re.sub(rf"\b{word}\b", time, bare)
    bare = re.sub(r"(?<=[\d:;,.])o{1,2}|o(?=\d)", lambda m: "0" * len(m.group()), re.sub(r"(?<=\d)l|l(?=\d)", "1", bare))
    found = _TYPED_RANGE.fullmatch(bare)
    if not found:
        return None
    start, end = (int(found.group(n)) * 60 + int(found.group(n + 1) or 0) for n in (1, 3))
    if start >= 1440 or end > 36 * 60 or start == end or (end < start <= 720) or any(int(found.group(n) or 0) > 59 for n in (2, 4)):
        return None
    if end > 1440:
        end -= 1440
    return f"{start // 60:02d}:{start % 60:02d}", f"{end // 60:02d}:{end % 60:02d}"


def _tidy(text: str) -> str:
    """A time as somebody typed it ("18;00", "24:0O", "1130", "ab 17", "10 Uhr") as "18:00"; any other text unchanged."""
    if _CLOCK.fullmatch(text := _time(text)):
        return text
    bare = re.sub(r"(?<=[\d:;,.])o{1,2}|o(?=\d)", lambda m: "0" * len(m.group()), fold(text))
    bare = re.sub(r"^(?:ab|von|bis|from|to|until|till|de|des|a|desde|hasta|dalle|alle|van|tot)\s+(?=\d)", "", bare)
    bare = re.sub(r"(?<=\d)l|l(?=\d)", "1", bare)
    if half := re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?m\.?", bare):
        hour = int(half.group(1)) % 12 + (12 if half.group(3) == "p" else 0)
        return f"{hour:02d}:{half.group(2) or '00'}" if int(half.group(1)) <= 12 else text
    bare = re.sub(r"\s*(?:uhr|uur|hs|hrs|h|u)$", "", bare)
    bare = re.sub(r"\s*[;:,.]+\s*", ":", bare)
    if short := re.fullmatch(r"(\d{1,2})(\d{2})", bare):
        bare = f"{short.group(1)}:{short.group(2)}"
    found = re.fullmatch(r"(\d{1,2})(?::([0-5]\d))?", bare)
    return bare if found and int(found.group(1)) <= 36 else text


def _filled(row: list) -> int:
    return sum(1 for cell in row if str(cell or "").strip())


def _is_date(text: str) -> bool:
    return bool(re.search(r"\d", text)) and on_date(text) is not None


def _filled_down(rows: list[list]) -> list[list]:
    """A date (or a name) that stands only in the first of its lines, or in one merged cell, in all of them."""
    lines = [row for row in rows if _filled(row) >= 2]
    first = next((n for n, row in enumerate(lines) if any(_is_date(_text(row, c)) for c in (0, 1))), None)
    if first is None:
        return rows
    lines = lines[first:]
    dates = [c for c in (0, 1) if any(_text(row, c) for row in lines) and all(_is_date(t) for row in lines if (t := _text(row, c)))]
    gaps = [c for c in (0, 1) if any(not _text(row, c) for row in lines) and _text(lines[0], c)]
    if len(dates) != 1 or len(gaps) != 1:
        return rows
    col, last, out = gaps[0], "", []
    started = False
    for row in rows:
        started = started or row is lines[0]
        if started and _filled(row) >= 2:
            last = _text(row, col) or last
            row = [*row[:col], last, *row[col + 1:]]
        out.append(row)
    return out


def one_line_per_person(rows: list[list]) -> list[list]:
    return line_list(rows)[0]


def line_list(rows: list[list]) -> tuple[list[list], list[tuple[str, str, str]]]:
    """(the table, what else stands beside the times as (person, date, words)). A list with one line
    per person and day ("Date | Name | From | To") as a table of people and days. What is the same in every line of a person (a phone number) is left out; with a job that
    is not, the list stays what it is. Titles and notes stay above and below the table."""
    full = _filled_down(rows)
    # The headings hold no digit; a list over several pages may repeat them on each.
    in_body = [_filled(row) >= 2 and any(re.search(r"\d", str(cell or "")) for cell in row) for row in full]
    body = [row for row, inside in zip(full, in_body, strict=True) if inside]
    heads = {tuple(_text(row, c) for c in range(len(row))) for row, inside in zip(full, in_body, strict=True) if not inside and _filled(row) >= 2}
    if len(body) < 6 or len(heads) > 1:
        return rows, []
    kinds: dict[int, str] = {}
    for c in range(max(map(len, body))):
        texts = [_tidy(_text(row, c)) for row in body]
        filled = [t for t in texts if t]
        if not filled:
            continue
        clocks = sum(1 for t in filled if _CLOCK.fullmatch(t))
        if clocks >= 0.8 * len(filled) or clocks >= 0.3 * len(filled) and not any(re.search(r"\d", t) for t in filled if not _CLOCK.fullmatch(t)):
            kinds[c] = "clock"  # "OFF" may stand among the times
        elif sum(1 for t in filled if _RANGE.fullmatch(t) or plain_range(t)) >= 0.4 * len(filled):
            kinds[c] = "range"
        elif len(filled) < len(texts) and (not any(re.search(r"\d", t) for t in filled)
                                           or all(re.search(r"[^\W\d_]{3,}", t) and not on_date(t) for t in filled)):
            kinds[c] = "remark"  # "off" where no time stands, or a word beside the times
        elif len(filled) < len(texts):
            return rows, []
        elif all(day_labels.read_line({0: t}).get(0) for t in set(texts)):
            kinds[c] = "date" if all(on_date(t) for t in set(texts)) else "weekday"
        else:
            kinds[c] = "word"
    where = {kind: [c for c, k in kinds.items() if k == kind] for kind in ("date", "word", "clock", "range", "weekday", "remark")}
    names = [c for c in where["word"] if all(re.search(r"[^\W\d_]", _text(row, c)) for row in body)]
    if len(where["date"]) != 1 or not names or (len(where["clock"]), len(where["range"])) not in ((2, 0), (0, 1)) \
            or len(where["remark"]) > 1:
        return rows, []
    day, name = where["date"][0], max(names, key=lambda c: len({_text(row, c) for row in body}))
    for c in where["word"]:
        told = {(_text(row, name), _text(row, c)) for row in body}
        if c != name and (len(told) != len({who for who, _ in told}) or len({what for _, what in told}) < 2):
            return rows, []
    table: dict[str, dict[str, str]] = {}
    beside: list[tuple[str, str, str]] = []
    again: list[tuple[str, dict[str, str]]] = []  # a second line for a day that contradicts the first
    empty_lines, splits = False, 0
    for row in body:
        days = table.setdefault(_text(row, name), {})
        times = [_tidy(_text(row, c)) for c in where["clock"] or where["range"]]
        remark = _text(row, where["remark"][0]) if where["remark"] else ""
        if len(times) == 2 and any(times):
            if all(_CLOCK.fullmatch(t) for t in times):
                times = ["-".join(times)]
            elif any(_CLOCK.fullmatch(t) for t in times):
                times = [f"{times[0] or '?'} - {times[1] or '?'}"]  # half a pair
        entry = " ".join(part for part in times if part) or remark
        if remark and entry != remark and re.search(r"\d", entry):  # a reason for "off" changes nothing
            beside.append((_text(row, name), _text(row, day), remark))
        empty_lines = empty_lines or not entry
        on = _text(row, day)
        if on not in days:
            days[on] = entry
        elif any(times) and _RANGE_START.match(days[on]) and not _overlap(days[on], entry):
            splits += 1  # two shifts on one day
            again.append((_text(row, name), {on: entry}))
        elif days[on] != entry:
            again.append((_text(row, name), {on: entry}))
    dates = {text: found.date for days in table.values() for text in days if (found := day_labels.read_line({0: text}).get(0))}
    if len(table) < 2 or len(table) == len(body) or 20 * splits > len(body):
        return rows, []  # one second line is a correction or a slip; many are split shifts
    if empty_lines and any(len(days) < len(dates) for days in table.values()):
        return rows, []  # a line without times says "not that day" only where everybody has a line for every day
    order = sorted(dates, key=lambda text: dates[text] or date.max)
    notes = [(r, row) for r, row in enumerate(full) if _filled(row) == 1]
    if any(_text(row, c) in table for _r, row in notes for c in range(len(row))):
        return rows, []  # a list of names stands beside it
    start = in_body.index(True)
    return [*(row for r, row in notes if r < start), ["Name", *order],
            *([person, *(days.get(text, "") for text in order)] for person, days in [*table.items(), *again]),
            *(row for r, row in notes if r > start)], beside


_TICKS = {"✓", "✔", "☑", "✅", "√"}
_NOT_TICKED = {"-", "–", "—", "✗", "✘", "no", "non", "nein", "nee"}
_HOURS_IN_TITLE = re.compile(r"(\d{1,2})(?:[:.h](\d{2}))?\s*(?:uhr|h)?\s*(?:-|–|—|bis|to|à|a|alle|tot)\s*(\d{1,2})(?:[:.h](\d{2}))?(?!\s*[/.]\s*\d)", re.IGNORECASE)


def hours_in(text: str) -> bool:
    """Does a sentence name hours ("open from 11 to 23")? A bare "10-15" may be anything."""
    found = _HOURS_IN_TITLE.search(text)
    return bool(found and (found.group(2) or found.group(4) or re.search(r"uhr|open|auf|geöffnet|ouvert|abiert|apert|dalle|turno", text, re.IGNORECASE)))


def ticks_with_hours(rows: list[list], headers: dict[int, DayLabels]) -> list[list]:
    """One table per part of the day ("MORNING 10:00-16:00", "EVENING 16:00-23:00") with ticks under
    the same days: every tick becomes the hours of its title, and the tables become one."""
    tops = sorted(headers)
    if len(tops) < 2 or any(top == 0 or _filled(rows[top - 1]) != 1 for top in tops):
        return rows
    titles = [next(_text(rows[top - 1], c) for c in range(len(rows[top - 1])) if _text(rows[top - 1], c)) for top in tops]
    found = [_HOURS_IN_TITLE.search(title) for title in titles]
    # `headers` knows a label by itself; "gio 15/07" is a day only beside its neighbours
    days_of = [sorted({*headers[top], *day_labels.read_line({c: text for c in range(len(rows[top])) if (text := _text(rows[top], c))})}) for top in tops]
    cols = days_of[0]
    heads = [[_text(rows[top], c) for c in cols] for top in tops]
    if not all(found) or any(head != heads[0] for head in heads) or any(own != cols for own in days_of):
        return rows
    spans = []
    for hours in found:
        start, end = int(hours.group(1)) * 60 + int(hours.group(2) or 0), int(hours.group(3)) * 60 + int(hours.group(4) or 0)
        spans.append((start, end if end > start else end + 1440))
    ends = [top - 1 for top in tops[1:]] + [len(rows)]
    blocks = [[row for row in rows[top + 1:end] if _filled(row) > 1 or _filled(row) and n + 1 < len(tops)] for n, (top, end) in enumerate(zip(tops, ends, strict=True))]
    names = {_text(row, 0) for block in blocks for row in block}
    entries = {_text(row, c).casefold() for block in blocks for row in block for c in cols}
    marks = {"x"}
    if entries & _TICKS:  # beside ticks a cross is one more tick only where the table says so
        said = any(re.search(r"\bx\s*(?:=|:|heißt|means|is)\s*(?!no|nein|non|nicht|kein)", _text(row, c).casefold())
                   for row in rows for c in range(len(row)))
        marks = _TICKS | {tick * n for tick in _TICKS for n in (2, 3)} | ({"x"} if said else set())
    if not names - {""} or not entries & marks:
        return rows
    people: dict[str, list[list[tuple[int, int] | str]]] = {}
    for block, span in zip(blocks, spans, strict=True):
        for row in block:
            days = people.setdefault(_text(row, 0), [[] for _ in cols])
            for at, c in enumerate(cols):
                text = _text(row, c)
                if text.casefold() in marks:
                    days[at].append(span)
                elif text and text.casefold() not in _NOT_TICKED:
                    days[at].append(text)

    def entry(parts: list[tuple[int, int] | str]) -> str:
        spans = _spans([part for part in parts if not isinstance(part, str)])
        return " + ".join([*(part for part in parts if isinstance(part, str)), *([spans] if spans else [])])

    tail = [row for row in rows[tops[-1] + 1:] if _filled(row) == 1 and _text(row, 0) not in people]
    return [*rows[:tops[0] - 1], [_text(rows[tops[0]], 0), *heads[0]], *([who, *map(entry, days)] for who, days in people.items()), *tail]


_FORM_NAME = re.compile(r"^(?:name|nom|nombre|nome|naam|mitarbeiter(?:in)?|employee|staff)\s*:\s*(.+?)"
                        r"(?:\s+(?:mobile|phone|tel|telefon|telefono|handy|móvil|cell|cellulare|gsm|mail|e-mail)\b.*)?$", re.IGNORECASE)


def forms_as_list(rows: list[list]) -> list[list]:
    """One small form per person ("Name: Ada" above "Day | From | To") as one list with the name in every line."""
    called = {r: found.group(1).strip() for r, row in enumerate(rows) for c in range(len(row))
              if _filled(row) <= 3 and (found := _FORM_NAME.match(_text(row, c)))}
    if len(called) < 2 or len(set(called.values())) != len(called):
        return rows
    first = min(called)
    heads = [row for r, row in enumerate(rows) if r > first and r not in called and _filled(row) >= 2 and not any(re.search(r"\d", str(c or "")) for c in row)
             and (r - 1 in called or r - 2 in called)]
    if len(heads) != len(called) or any([_key(str(c or "")) for c in head] != [_key(str(c or "")) for c in heads[0]] for head in heads):
        return rows
    out, who = [*rows[:first], ["Name", *heads[0]]], ""
    for r, row in enumerate(rows[first:], first):
        if r in called:
            who = called[r]
        elif row not in heads and _filled(row):
            out.append([who, *row] if on_date(_text(row, 0)) else row)
    return out


def cards_as_list(rows: list[list]) -> list[list]:
    """Small cards beside and below each other, a name above its own days ("Ada" over "Tue 27/4 | 13-19"):
    one list with the name in every line."""
    lines: list[list[str]] = []
    cards: set[str] = set()
    used: set[tuple[int, int]] = set()
    for r, row in enumerate(rows):
        for c in range(len(row)):
            name = _text(row, c)
            if not name or re.search(r"\d", name) or r + 1 >= len(rows) or not on_date(_text(rows[r + 1], c)):
                continue
            below = []
            for at in range(r + 1, len(rows)):
                if not on_date(_text(rows[at], c)):
                    break
                below.append((at, _text(rows[at], c), _text(rows[at], c + 1)))
            if len(below) < 2 or name in cards or sum(1 for _at, _day, entry in below if entry) < 0.5 * len(below):
                return rows
            cards.add(name)
            used |= {(r, c), *((at, col) for at, _day, _entry in below for col in (c, c + 1))}
            lines += [[name, day, entry] for _at, day, entry in below]
    around = [row for r, row in enumerate(rows) if _filled(row) and not any((r, c) in used for c in range(len(row)))]
    loose = [(r, c) for r, row in enumerate(rows) for c in range(len(row)) if _text(row, c) and (r, c) not in used and any((r, x) in used for x in range(len(row)))]
    if len(cards) < 3 or loose:
        return rows
    return [*around, ["Name", "Date", "Time"], *lines]


def parts_of_the_day(rows: list[list], headers: DayHeaders) -> list[list]:
    """Two or three columns under every day ("M | T"), ticked, with the hours of each letter in a
    legend ("M = morning (7:00 to 14:00)"): one column per day with the hours that were ticked."""
    out, bounds = rows, [*sorted(headers), len(rows)]
    if len(headers) > 1:  # the rest of the week in a second table: each by itself, then side_by_side joins them
        out = rows[:bounds[0]]
        for top, end in zip(bounds, bounds[1:], strict=False):
            block = _parts_of_one_table(rows[top:end], 0, headers[top], rows)
            if len(block) != end - top - 1:
                return rows
            used = [c for c in range(max(map(len, block))) if any(_text(row, c) for row in block if _filled(row) > 1)]
            out = [*out, *([_text(row, c) for c in used] if _filled(row) > 1 else row for row in block)]
        return out
    return _parts_of_one_table(rows, bounds[0], headers[bounds[0]], rows) if headers else rows


def _parts_of_one_table(rows: list[list], top: int, labels: DayLabels, whole: list[list]) -> list[list]:
    days = sorted(labels)
    if top + 1 >= len(rows) or len(days) < 2:
        return rows
    parts = {c: _text(rows[top + 1], c) for c in range(days[0], len(rows[top + 1])) if _text(rows[top + 1], c)}
    letters = {_key(text) for text in parts.values()}
    said = " ".join(_text(row, c) for row in whole for c in range(len(row)) if "=" in _text(row, c) or ":" in _text(row, c))
    hours: dict[str, tuple[int, int]] = {}
    for letter in letters:
        found = re.search(rf"(?<!\w){re.escape(letter)}\s*[=:](?:(?!=).)*?{_HOURS_IN_TITLE.pattern}", said, re.IGNORECASE)
        if found:
            start, end = int(found.group(1)) * 60 + int(found.group(2) or 0), int(found.group(3)) * 60 + int(found.group(4) or 0)
            hours[letter] = (start, end if end > start else end + 1440)
    # Between the columns of a day there may be empty ones (a PDF without lines).
    under = {day: [c for c in range(day, after) if c in parts] for day, after in zip(days, [*days[1:], max(parts, default=0) + 1], strict=True)}
    if not 2 <= len(letters) <= 4 or len(hours) != len(letters) or any({_key(parts[c]) for c in cols} != letters or len(cols) != len(letters) for cols in under.values()):
        return rows
    body = rows[top + 2:]
    inside = list(range(days[0], max(parts) + 1))
    entries = {_text(row, c).casefold() for row in body if _filled(row) > 1 for c in inside} - {""} - _NOT_TICKED
    if not entries or not entries <= _TICKS | {"x"}:
        return rows
    out = [*rows[:top], [cell for c, cell in enumerate(rows[top]) if c not in inside or c in days]]
    for row in body:
        line = [*row, *[""] * (max(inside) + 1 - len(row))]
        if _filled(row) > 1:
            for day, cols in under.items():
                line[day] = _spans([hours[_key(parts[c])] for c in cols if _text(row, c).casefold() in _TICKS | {"x"}])
        out.append([cell for c, cell in enumerate(line) if c not in inside or c in days])
    return out


def _spans(spans: list[tuple[int, int]]) -> str:
    """Hours of a day as text, those that touch or overlap as one."""
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(end, joined[-1][1]))
        else:
            joined.append((start, end))
    return " + ".join(f"{a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for a, b in joined)


def without_changes(rows: list[list], headers: DayHeaders) -> tuple[list[list], list[str]]:
    """A usual week with a list of changes below it ("Ada | Tue 13 July | can't"): the week alone, and
    the changes as sentences. Read as part of the table they would overwrite the week."""
    if len(headers) != 1:
        return rows, []
    top = next(iter(headers))
    if any(kind != "weekday" for kind, _value in headers[top].values()):
        return rows, []

    def dated(row: list) -> bool:  # "Tue 13 July", "Mon 12 - Wed 14 July"
        return any(on_date(part.strip()) for part in re.split(r"\s[-–—]\s|\s(?:to|bis|al|au)\s", _text(row, 1)))

    people = {_key(_text(row, 0)) for row in rows[top + 1:] if _filled(row) >= 2 and not dated(row)}
    changes = [row for row in rows[top + 1:] if _filled(row) >= 3 and _key(_text(row, 0)) in people and dated(row)]
    if not changes:
        return rows, []
    told = [f"{_text(row, 0)}, {_text(row, 1)}: " + " ".join(text for c in range(2, len(row)) if (text := _text(row, c))) for row in changes]
    above = rows.index(changes[0]) - 1  # "CHANGES" is their title, nobody's name
    title = [rows[above]] if above > top and _filled(rows[above]) == 1 else []
    return [row for row in rows if row not in changes and row not in title], told


def legend_rows(rows: list[list], others: list[list] | None = None) -> set[int]:
    """The lines of a legend ("M | midday 10-15"): a code that stands in the cells of the table, and one
    text beside it. `others`: the table, when the legend stands on a tab of its own."""
    table = rows if others is None else others
    used = Counter(_key(_text(row, c)) for row in table for c in range(len(row)) if _text(row, c) and (c or others is not None))
    lines = set()
    for r, row in enumerate(rows):
        filled = [_text(row, c) for c in range(len(row)) if _text(row, c)]
        if len(filled) == 2 and len(filled[0]) <= 12 and used[_key(filled[0])] >= 1 and _key(filled[1]) != _key(filled[0]) \
                and re.search(r"[^\W\d_]{2,}|\d", filled[1]):
            lines.add(r)
    return lines if len(lines) >= 2 else set()


_RANGE_START = re.compile(rf"(?:von )?({_CLOCK.pattern})\s*(?:-|–|bis|to|à)\s*({_CLOCK.pattern})", re.IGNORECASE)


def _overlap(one: str, two: str) -> bool:
    """Do two entries like "7h-13h" and "11h-19h" share some hours?"""
    spans = []
    for text in (one, two):
        found = _RANGE_START.match(text)
        if not found:
            return True
        start, end = (int((parts := re.findall(r"\d+", t))[0]) * 60 + int(parts[1] if len(parts) > 1 else 0) for t in found.groups())
        spans.append((start, end if end > start else end + 1440))
    return max(spans[0][0], spans[1][0]) < min(spans[0][1], spans[1][1])


def on_date(text: str) -> tuple[int, int] | None:
    """(month, day) when this one label is a date, with or without its weekday and year."""
    if bare := _BARE_DATE.match(text.strip()):
        day, month = int(bare.group(1)), int(bare.group(2) or bare.group(3))
        return (month, day) if 1 <= month <= 12 and 1 <= day <= 31 else None
    found = day_labels.read_line({0: text}).get(0) if re.search(r"\d", text) else None
    return (found.date.month, found.date.day) if found and found.date else None


def bare_dates(row: list) -> DayLabels:
    """The labels of a row like "3.5. | 4.5. | 5.5.": at least three dates, one day after the other."""
    at = {c: got for c in range(len(row)) if _BARE_DATE.match(_text(row, c)) and (got := on_date(_text(row, c)))}
    days = [day for _month, day in at.values()]
    if len(days) < 3 or any(b != a + 1 and b != 1 for a, b in zip(days, days[1:], strict=False)):
        return {}
    return {c: ("date", _text(row, c)) for c in at}


def _date_in_week(week: int, weekday: str, texts: list[str]) -> str:
    """The ISO date of a weekday in a calendar week: in the year the sheet names, else the coming one."""
    today = day_labels.current_day()
    named = re.search(r"\b(20\d\d)\b", " ".join(texts))
    try:
        found = date.fromisocalendar(int(named.group(1)) if named else today.year, week, _WEEKDAYS.index(weekday) + 1)
        if not named and (today - found).days > 60:
            found = date.fromisocalendar(today.year + 1, week, _WEEKDAYS.index(weekday) + 1)
    except ValueError:
        return ""
    return found.isoformat()


def _name_column(rows: list[list], headers: list[int], before: int) -> int | None:
    """The column left of the days whose texts come back in several blocks."""
    best: tuple[int, int] | None = None
    for col in range(before):
        seen: dict[str, set[int]] = {}
        for r, row in enumerate(rows):
            block = sum(1 for h in headers if h < r)
            if r not in headers and block and re.search(r"[^\W\d_]", text := _text(row, col)):
                seen.setdefault(_key(text), set()).add(block)
        again = sum(1 for blocks in seen.values() if len(blocks) > 1)
        if again and (best is None or again > best[0]):
            best = (again, col)
    return best[1] if best else None


def side_by_side(rows: list[list], headers: dict[int, DayLabels], file_name: str = "") -> list[list]:
    """`headers`: the rows that hold days (spreadsheet_import._day_header_lines)."""
    labels = {r: dict(found) for r, found in headers.items()}
    labels |= {r: found for r, row in enumerate(rows) if r not in labels and (found := bare_dates(row))}
    if not labels:
        return rows
    # A week of one or two days (the end of a month) is too short to be recognised by itself:
    # apart from its first cell it holds nothing but dates no other row has.
    seen = {on_date(_text(rows[r], c)) for r, found in labels.items() for c in found}
    first_day = min(min(found) for found in labels.values())
    for r, row in enumerate(rows):
        filled = [c for c in range(first_day, len(row)) if _text(row, c)]
        if r in labels or not filled:
            continue
        dates = {c: on for c in filled if (on := on_date(_text(row, c)))}
        if len(dates) == len(filled) and not set(dates.values()) & seen:
            labels[r] = {c: ("date", _text(row, c)) for c in dates}
    if len(labels) < 2:
        return rows
    name_col = _name_column(rows, sorted(labels), min(min(found) for found in labels.values()))
    if name_col is None:
        return rows
    known = Counter(_key(_text(row, name_col)) for r, row in enumerate(rows) if r not in labels)

    # A block may have two rows of days: the weekdays above the dates.
    tops = [r for r in sorted(labels) if r - 1 not in labels]
    heights = {next(n for n in range(1, len(rows) + 1) if top + n not in labels) for top in tops}
    if len(tops) < 2 or len(heights) != 1:
        return rows
    height = heights.pop()

    people: list[tuple[str, int]] = []  # (name, how often it stood in its block before), in the sheet's order
    lines: list[dict[tuple[str, int], int]] = []  # per block: person -> row
    titles: list[str] = [""]
    for n, top in enumerate(tops):
        end = tops[n + 1] if n + 1 < len(tops) else len(rows)
        body: dict[tuple[str, int], int] = {}
        times: Counter[str] = Counter()
        name = ""
        title = ""
        for r in range(top + height, end):
            filled = sum(1 for cell in rows[r] if str(cell or "").strip())
            here = _key(_text(rows[r], name_col))
            if not filled:
                continue
            if n + 1 < len(tops) and r == end - 1 and filled == 1 and known[here] < 2:
                title = next(str(cell) for cell in rows[r] if str(cell or "").strip())  # "Week 2", above the next days
                continue
            name = here or name  # a second line of somebody has no name of its own
            person = (name, times[name])
            times[name] += 1
            body[person] = r
            if person not in people:
                people.append(person)
        lines.append(body)
        titles.append(title)
    first = {name for name, _ in lines[0]}
    for body in lines[1:]:
        names = {name for name, _ in body}
        if not names or 2 * len(first & names) < min(len(first), len(names)):
            return rows  # another team, or no people at all: these blocks do not belong together

    width = max(len(row) for row in rows)
    days: list[list[int]] = []
    for top in tops:
        own = {c for r in range(top, top + height) for c in labels[r]}
        if not days:
            usual = own
        # a day whose label cannot be read ("Himmelfahrt") still stands where a day stands
        days.append(sorted(own | {c for c in usual if c > min(own) and any(_text(rows[top + i], c) for i in range(height))}))
    left = [c for c in range(width) if c < days[0][0]]
    right = [c for c in range(width) if c > days[0][0] and c not in days[0]]
    around = [file_name, *(str(cell) for row in rows[:tops[0]] for cell in row if cell)]

    def day_text(n: int, i: int, col: int) -> str:
        row = rows[tops[n] + i]
        text = _text(row, col)
        day = labels[tops[n] + i].get(col)
        corner = f"{_text(row, name_col)} {titles[n]}"
        if day is None or day[0] != "weekday" or re.search(r"\d", text) or height > 1:
            return text
        week = _CALENDAR_WEEK.search(corner)
        if week and (on := _date_in_week(int(week.group(1) or week.group(2)), day[1], [corner, *around])):
            return on
        return text

    out = [list(row) for row in rows[:tops[0]]]
    if titles[0] == "" and tops[0] and sum(1 for cell in rows[tops[0] - 1] if str(cell or "").strip()) == 1:
        titles[0] = next(str(cell) for cell in rows[tops[0] - 1] if str(cell or "").strip())
    for i in range(height):
        head = rows[tops[0] + i]
        out.append([*(_text(head, c) for c in left), *(day_text(n, i, c) for n in range(len(tops)) for c in days[n]),
                    *(_text(head, c) for c in right)])
    for person in people:
        own_rows = [body.get(person) for body in lines]

        def beside(col: int) -> str:
            return next((text for r in own_rows if r is not None and (text := _text(rows[r], col))), "")

        out.append([*(beside(c) for c in left),
                    *(_text(rows[r], c) if r is not None else "" for r, cols in zip(own_rows, days, strict=True) for c in cols),
                    *(beside(c) for c in right)])
    return out
