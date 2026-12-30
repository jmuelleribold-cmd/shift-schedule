"""Any file an owner drops -> cells with positions (or numbered lines of text)."""
from __future__ import annotations

import ctypes
import csv
import io
import json
import logging
import math
import re
import threading
import time as clock
import zipfile
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from itertools import accumulate
from typing import Any
from xml.etree import ElementTree

logger = logging.getLogger("ai_assistant")

# --- limits ----------------------------------------------------------------
MAX_FILE_BYTES = 10_500_000
MAX_UNZIPPED_BYTES = 150_000_000  # everything a zip container unpacks to
MAX_ZIP_MEMBERS = 3_000
MAX_ZIP_RATIO = 250
MAX_SHEETS = 40
MAX_SHEET_ROWS = 20_000
MAX_SHEET_COLS = 1_000
MAX_CELLS = 400_000
MAX_CELL_CHARS = 2_000  # one cell; nobody writes more into one
MAX_SHEET_CHARS = 5_000_000  # all cells of a file together
MAX_TEXT_CHARS = 200_000
MAX_LINES = 4_000
MAX_PDF_PAGES = 25
MAX_PICTURE_PAGES = 8  # pages of a scan that go to a vision model
MAX_PIXELS = 60_000_000  # a 48-megapixel phone photo passes
PICTURE_SIDE = 2_200  # what a vision model gets: enough for 8 pt text on a full page
MAX_COLOUR_XML_BYTES = 8_000_000  # above this a workbook is read without its colours
MAX_WORD_XML_BYTES = 10_000_000
MAX_SHARED_TEXT_BYTES = 30_000_000  # an Excel file's shared texts and styles, unpacked
MAX_MERGED_CELLS = 200_000  # cells under merged areas; above it they are not followed
MAX_MERGES = 5_000
MAX_XML_PROLOG_BYTES = 256_000
MAX_PAGE_PHRASES = 6_000  # above these a PDF page is read by the gaps between its words
MAX_PAGE_LINES = 4_000
MAX_PATH_POINTS = 150_000  # points of drawn objects looked at one by one on a page
MAX_COLUMNS_FOUND = 200
PDF_SECONDS = 6.0  # no further page is begun after this

PICTURE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".gif", ".bmp", ".tif", ".tiff")


class IntakeError(ValueError):
    """The file cannot be read. The message says why in plain words."""


@dataclass
class Sheet:
    """One tab, page or table: its non-empty cells keyed by 1-based (row, col)."""

    title: str
    cells: dict[tuple[int, int], str] = field(default_factory=dict)
    # Background colours that differ from the plain page, by name ("yellow"), and merged areas
    # as (row1, col1, row2, col2). Both only where the format has them.
    fills: dict[tuple[int, int], str] = field(default_factory=dict)
    merges: list[tuple[int, int, int, int]] = field(default_factory=list)
    # Cells a picture reader was not sure about: (row, col) -> confidence 0..1
    unsure: dict[tuple[int, int], float] = field(default_factory=dict)

    @property
    def max_row(self) -> int:
        return max((r for r, _ in self.cells), default=0)

    @property
    def max_col(self) -> int:
        return max((c for _, c in self.cells), default=0)

    @property
    def is_text(self) -> bool:
        """Lines of prose rather than a table: nearly every row fills only its first cell."""
        rows = Counter(r for r, _ in self.cells)
        single = sum(1 for (r, c) in self.cells if c == 1 and rows[r] == 1)
        return bool(rows) and single >= 0.85 * len(rows)


@dataclass
class Document:
    sheets: list[Sheet]
    source: str  # xlsx | xls | ods | csv | pdf | docx | text | ics | picture | grid
    notes: list[str] = field(default_factory=list)  # what was cut or left out, for the owner
    pictures: list[bytes] = field(default_factory=list)  # JPEG pages still to be read

    @property
    def is_text(self) -> bool:
        filled = [s for s in self.sheets if s.cells]
        return bool(filled) and all(s.is_text for s in filled)


# Small shared helpers
def col_letters(col: int) -> str:
    """1 -> 'A', 27 -> 'AA'."""
    out = ""
    while col > 0:
        col, rem = divmod(col - 1, 26)
        out = chr(ord("A") + rem) + out
    return out


# A line break inside a cell ("Anna 8-14<break>Ben 14-20") separates entries, so it is kept,
# as a visible sign on one line. `flat` turns it into a space for readers that do not care.
BREAK = " ⏎ "


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("⏎", " ")).strip()


def with_breaks(text: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in re.split(r"[\r\n\v\u2028]+", text)]
    return BREAK.join(line for line in lines if line)


def cell_text(value: Any) -> str:
    """A cell as the owner reads it: dates without a fake midnight, 5.0 as 5."""
    if value is None:
        return ""
    if isinstance(value, datetime):
        if value.time() == time(0, 0):
            return value.date().isoformat()
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.strftime("%H:%M")
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return repr(round(value, 6)).rstrip("0").rstrip(".")
    return with_breaks(str(value)[:MAX_CELL_CHARS])


class _Budget:
    """What a file may still fill: cells, and characters in them."""

    def __init__(self) -> None:
        self.cells, self.chars = MAX_CELLS, MAX_SHEET_CHARS

    @property
    def spent(self) -> bool:
        return self.cells <= 0 or self.chars <= 0

    def take(self, text: str) -> None:
        self.cells -= 1
        self.chars -= len(text)


def _add_rows(sheet: Sheet, rows: Any, budget: _Budget, notes: list[str], first_row: int = 1, first_col: int = 1) -> None:
    """Rows of raw values into `sheet`, within the row / column / cell / text limits."""
    for r, row in enumerate(rows, start=first_row):
        if r - first_row >= MAX_SHEET_ROWS or budget.spent:
            notes.append(f'"{sheet.title}" is very large; only its first {r - first_row} rows were read.')
            return
        for c, value in enumerate(row, start=first_col):
            if c > MAX_SHEET_COLS:
                break
            text = cell_text(value)
            if text:
                sheet.cells[(r, c)] = text
                budget.take(text)


# Zip containers (xlsx, docx, ods): checked before anything unpacks them
def _checked_zip(file_bytes: bytes) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(file_bytes))
        members = archive.infolist()
    except Exception as error:
        raise IntakeError("The file is damaged and could not be opened.") from error
    unpacked = sum(m.file_size for m in members)
    if len(members) > MAX_ZIP_MEMBERS or unpacked > MAX_UNZIPPED_BYTES:
        raise IntakeError("The file unpacks to far more than a roster ever needs, so it was not opened.")
    if unpacked > 20_000_000 and unpacked > MAX_ZIP_RATIO * max(len(file_bytes), 1):
        raise IntakeError("The file unpacks to far more than a roster ever needs, so it was not opened.")
    if any(m.flag_bits & 0x1 for m in members):
        raise IntakeError("The file is protected with a password. Remove the password and attach it again.")
    for member in members:
        if member.filename.lower().endswith((".xml", ".rels")):
            _refuse_doctype(archive, member)
    return archive


class _FirstElement(Exception):
    """The XML file's own content begins."""


def _refuse_doctype(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> None:
    from xml.parsers import expat

    def refuse(*_: Any) -> None:
        raise IntakeError("The file contains a document type definition and was not opened.")

    def begun(*_: Any) -> None:
        raise _FirstElement

    parser = expat.ParserCreate()
    parser.StartDoctypeDeclHandler, parser.StartElementHandler = refuse, begun
    try:
        with archive.open(member) as handle:
            for _ in range(MAX_XML_PROLOG_BYTES // 4_096):
                part = handle.read(4_096)
                # Expat 2.6 and later holds back a long comment and what follows it until more
                # comes, so only the final call makes it report everything it has read.
                parser.Parse(part, not part)
                if not part:
                    return
    except (_FirstElement, expat.ExpatError):  # what is broken is said by whoever needs it
        return
    raise IntakeError("The file is damaged and could not be opened.")


def _zip_kind(archive: zipfile.ZipFile) -> str:
    names = set(archive.namelist())
    if "word/document.xml" in names:
        return "docx"
    if "xl/workbook.bin" in names:
        return "xlsb"
    if any(n.startswith("xl/") for n in names):
        return "xlsx"
    if "content.xml" in names and "mimetype" in names:
        return "ods" if b"spreadsheet" in archive.read("mimetype")[:120] else "odt"
    return "unknown"


# Excel and OpenDocument
_BASE_COLOURS = {
    "white": (255, 255, 255), "black": (0, 0, 0), "grey": (165, 165, 165), "light grey": (222, 222, 222),
    "red": (235, 40, 40), "light red": (250, 175, 175), "orange": (255, 165, 40), "light orange": (250, 205, 165),
    "yellow": (255, 240, 60), "light yellow": (255, 248, 190), "green": (75, 175, 75), "light green": (190, 228, 175),
    "blue": (60, 115, 205), "light blue": (180, 210, 240), "purple": (135, 75, 165), "light purple": (212, 195, 232),
    "pink": (245, 135, 200), "brown": (140, 90, 50), "turquoise": (70, 200, 200),
}
# The Office default palette behind "theme" colours (index -> RGB).
_THEME = {0: "FFFFFF", 1: "000000", 2: "E7E6E6", 3: "44546A", 4: "4472C4", 5: "ED7D31",
          6: "A5A5A5", 7: "FFC000", 8: "5B9BD5", 9: "70AD47"}


def _rgb_of(colour: Any) -> tuple[int, int, int] | None:
    """An openpyxl fill colour -> RGB; None when it states none we can resolve."""
    kind = getattr(colour, "type", None)
    text = ""
    if kind == "rgb":
        text = str(colour.rgb or "")[-6:]
        if str(colour.rgb or "") == "00000000":
            return None
    elif kind == "theme":
        text = _THEME.get(int(colour.theme), "")
    elif kind == "indexed":
        from openpyxl.styles.colors import COLOR_INDEX

        index = int(colour.indexed)
        text = COLOR_INDEX[index][-6:] if 0 <= index < len(COLOR_INDEX) else ""
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", text):
        return None
    rgb = [int(text[i:i + 2], 16) for i in (0, 2, 4)]
    tint = float(getattr(colour, "tint", 0) or 0)
    rgb = [int(v + (255 - v) * tint) if tint > 0 else int(v * (1 + tint)) for v in rgb]
    return rgb[0], rgb[1], rgb[2]


class _ColourNames:
    """RGB -> a word. Two different colours that look alike stay two names ("green 2")."""

    def __init__(self) -> None:
        self._names: dict[tuple[int, int, int], str] = {}

    def name(self, rgb: tuple[int, int, int]) -> str:
        if rgb not in self._names:
            base = min(_BASE_COLOURS, key=lambda k: sum((a - b) ** 2 for a, b in zip(rgb, _BASE_COLOURS[k])))
            same = sum(1 for n in self._names.values() if n.rstrip(" 0123456789") == base)
            self._names[rgb] = base if not same else f"{base} {same + 1}"
        return self._names[rgb]


def _open_xlsx(file_bytes: bytes, archive: zipfile.ZipFile) -> Document:
    from openpyxl import load_workbook

    sheets_in = [m for m in archive.infolist() if m.filename.startswith("xl/worksheets/")]
    shared = sum(m.file_size for m in archive.infolist() if m.filename in ("xl/sharedStrings.xml", "xl/styles.xml"))
    if shared > MAX_SHARED_TEXT_BYTES:
        raise IntakeError("The file unpacks to far more than a roster ever needs, so it was not opened.")
    # openpyxl keeps every cell of a file it reads with colours, and creates one for every cell
    # under a merged area, before any limit here could stop it.
    large = sum(m.file_size for m in sheets_in) + shared > MAX_COLOUR_XML_BYTES
    wide_merges = not large and _merges_too_much(archive, sheets_in)
    plain = large or wide_merges
    try:
        book = load_workbook(io.BytesIO(file_bytes), read_only=plain, data_only=True, keep_links=False)
    except Exception as error:
        raise IntakeError("The Excel file is damaged and could not be opened.") from error
    notes: list[str] = []
    colours = _ColourNames()
    sheets: list[Sheet] = []
    budget = _Budget()
    try:
        for ws in book.worksheets[:MAX_SHEETS]:
            sheet = Sheet(title=str(ws.title))
            if plain:
                _add_rows(sheet, ws.iter_rows(values_only=True), budget, notes)
            else:
                _read_styled(ws, sheet, budget, notes, colours)
            sheets.append(sheet)
        if len(book.worksheets) > MAX_SHEETS:
            notes.append(f"The file has {len(book.worksheets)} tabs; the first {MAX_SHEETS} were read.")
    except IntakeError:
        raise
    except Exception as error:
        raise IntakeError("The Excel file is damaged and could not be read.") from error
    finally:
        book.close()
    if large:
        notes.append("The file is large, so its cell colours and merged cells were not read.")
    elif wide_merges:
        notes.append("The file merges far more cells than its table has, so its cell colours and merged cells were not read.")
    return Document(sheets, "xlsx", notes)


_MERGE_RE = re.compile(rb"<(?:[\w.-]+:)?mergeCell\b[^>]*?\bref\s*=\s*[\"']\$?([A-Za-z]{1,3})\$?(\d{1,7}):\$?([A-Za-z]{1,3})\$?(\d{1,7})")


def _merges_too_much(archive: zipfile.ZipFile, sheets_in: list[zipfile.ZipInfo]) -> bool:
    count = area = 0
    for member in sheets_in:
        for left, top, right, bottom in _MERGE_RE.findall(archive.read(member)):
            count += 1
            area += (abs(_col_number(right) - _col_number(left)) + 1) * (abs(int(bottom) - int(top)) + 1)
            if count > MAX_MERGES or area > MAX_MERGED_CELLS:
                return True
    return False


def _col_number(letters: bytes) -> int:
    out = 0
    for letter in letters.upper():
        out = out * 26 + letter - 64
    return out


def _read_styled(ws: Any, sheet: Sheet, budget: _Budget, notes: list[str], colours: _ColourNames) -> None:
    """Values plus fills and merges. Only cells the file really stores are visited, so a
    used range padded with a million empty cells costs nothing."""
    seen_rgb: dict[int, str | None] = {}  # style index -> colour name
    stored = getattr(ws, "_cells", {})
    for (r, c), cell in stored.items():
        if r > MAX_SHEET_ROWS or c > MAX_SHEET_COLS:
            continue
        if budget.spent:
            notes.append(f'"{sheet.title}" is very large; only its first rows were read.')
            break
        text = cell_text(cell.value)
        if text:
            sheet.cells[(r, c)] = text
            budget.take(text)
        if cell.has_style:
            style = cell._style.fillId
            if style not in seen_rgb:
                fill = cell.fill
                rgb = _rgb_of(fill.start_color) if getattr(fill, "fill_type", None) == "solid" else None
                name = colours.name(rgb) if rgb else None
                seen_rgb[style] = None if name in (None, "white") else name
            if seen_rgb[style]:
                sheet.fills[(r, c)] = seen_rgb[style]
    for area in list(ws.merged_cells.ranges)[:MAX_MERGES]:
        sheet.merges.append((area.min_row, area.min_col, area.max_row, area.max_col))


def _open_calamine(file_bytes: bytes, source: str) -> Document:
    """.xls, .xlsb and .ods, through the Rust reader (values only)."""
    from python_calamine import CalamineWorkbook

    notes: list[str] = []
    sheets: list[Sheet] = []
    budget = _Budget()
    try:
        book = CalamineWorkbook.from_filelike(io.BytesIO(file_bytes))
        for name in book.sheet_names[:MAX_SHEETS]:
            page = book.get_sheet_by_name(name)
            if page.total_height * page.total_width > 20_000_000:
                raise IntakeError("The spreadsheet's used area is far larger than a roster ever needs.")
            sheet = Sheet(title=str(name))
            _add_rows(sheet, page.to_python(skip_empty_area=False, nrows=MAX_SHEET_ROWS + 1), budget, notes)
            sheets.append(sheet)
    except (KeyboardInterrupt, SystemExit, IntakeError):
        raise
    except BaseException as error:
        raise IntakeError("The spreadsheet is damaged and could not be opened.") from error
    return Document(sheets, source, notes)


# Text, CSV, Markdown
def decode_text(file_bytes: bytes) -> str:
    """Bytes -> text: UTF-8 / UTF-16 when it is that, else the Windows code page whose
    letters make sense (Western, Turkish, Central European)."""
    if file_bytes[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return file_bytes.decode("utf-16", errors="replace")
    try:
        return file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    western = file_bytes.decode("cp1252", errors="replace")
    # Polish / Czech bytes read as Western give signs in the middle of words ("p³atek").
    if re.search(r"[A-Za-zÀ-ÿ][³¹¿œŸ¼¾][a-zà-ÿ]|\b[œŒ][a-z]", western) and not re.search(r"[cs]œur|œuvre|vœu", western):
        return file_bytes.decode("cp1250", errors="replace")
    # Icelandic letters in a roster are Turkish ones in the wrong code page.
    if re.search(r"[ðýþÝÐÞ]", western):
        return file_bytes.decode("cp1254", errors="replace")
    return western


def _csv_rows(text: str, delimiters: str) -> tuple[list[list[str]], str] | None:
    """The text as delimited rows, or None when no delimiter gives steady columns."""
    lines = [line for line in text.splitlines()[:60] if line.strip()]
    best: tuple[float, str] | None = None
    for mark in delimiters:
        try:
            counts = [len(row) - 1 for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=mark)]
        except csv.Error:
            continue
        having = [n for n in counts if n > 0]
        if not having:
            continue
        common, times = Counter(having).most_common(1)[0]
        score = times / max(len(counts), 1) + min(common, 10) / 100
        if best is None or score > best[0]:
            best = (score, mark)
    if best is None or best[0] < 0.5:
        return None
    try:
        return list(csv.reader(io.StringIO(text), delimiter=best[1])), best[1]
    except csv.Error:
        return None


def _spaced_rows(lines: list[str]) -> list[list[str]] | None:
    """Columns lined up with spaces, as cells, or None when the text is no such table. A column
    ends where EVERY line of the table has a blank, so an empty entry stays an empty cell."""
    lines = [line.expandtabs(8).rstrip() for line in lines[:MAX_LINES]]
    table = [line for line in lines if len(re.findall(r"\S {2,}(?=\S)", line)) >= 2]
    if len(table) < 3 or len(table) < 0.6 * sum(1 for line in lines if line.strip()):
        return None
    width = max(map(len, table))
    if width > 10 * MAX_CELL_CHARS:
        return None
    blank = [all(at >= len(line) or line[at] == " " for line in table) for at in range(width)] + [True]
    starts = [at for at in range(width) if not blank[at] and (at == 0 or blank[at - 1])]
    # One blank in every line may also stand inside the entries ("Mo 3.5." over "11 - 24"):
    # a column needs two, the way the lines are written.
    starts = [at for at in starts if at == starts[0] or all(blank[max(0, at - 2):at])]
    ends = [*starts[1:], width]
    rows = [[line[a:b].strip() for a, b in zip(starts, ends, strict=True)] for line in table]
    if len(starts) < 3 or sum(1 for row in rows if sum(map(bool, row)) >= 3) < 0.7 * len(rows):
        return None
    cells = iter(rows)
    # Lines beside the table (a title, a remark, somebody without any entry) keep their place.
    return [next(cells) if line in table else [line.strip()] for line in lines]


def _open_text(file_bytes: bytes, name: str) -> Document:
    if b"\x00" in file_bytes[:4_096] and file_bytes[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        raise IntakeError("This kind of file cannot be read. Attach a spreadsheet, PDF, Word file, picture or text.")
    text = decode_text(file_bytes)
    notes: list[str] = []
    if len(text) > MAX_TEXT_CHARS * 20:
        text = text[:MAX_TEXT_CHARS * 20]
        notes.append("The file is very long; only its beginning was read.")
    is_csv = name.endswith((".csv", ".tsv"))
    parsed = _csv_rows(text, ",;\t|" if is_csv else "\t;|")
    if parsed is None and is_csv:
        parsed = (list(csv.reader(io.StringIO(text))), ",")
    if parsed is not None:
        rows, mark = parsed
        if mark == "|":  # a Markdown table: no outer bars, no ruler row
            rows = [[c.strip() for c in row[1:-1]] if row and not row[0].strip() and not row[-1].strip() else row
                    for row in rows]
            rows = [row for row in rows if not row or not all(re.fullmatch(r"\s*:?-{2,}:?\s*", c) for c in row)]
        sheet = Sheet("Sheet1")
        _add_rows(sheet, rows, _Budget(), notes)
        return Document([sheet], "csv", notes)
    if spaced := _spaced_rows(text.splitlines()):
        sheet = Sheet("Text")
        _add_rows(sheet, spaced, _Budget(), notes)
        return Document([sheet], "text", notes)
    return Document([_text_sheet("Text", text.splitlines(), notes)], "text", notes)


def _text_sheet(title: str, lines: list[str], notes: list[str]) -> Sheet:
    sheet = Sheet(title)
    used = 0
    for number, line in enumerate(lines, start=1):
        clean = re.sub(r"\s+", " ", line[:10 * MAX_CELL_CHARS]).strip()  # a whole message may be one line
        if number > MAX_LINES or used > MAX_TEXT_CHARS:
            notes.append(f"The text is very long; its first {number - 1} lines were read.")
            break
        if clean:
            sheet.cells[(number, 1)] = clean
            used += len(clean)
    return sheet


# Word
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _open_docx(archive: zipfile.ZipFile) -> Document:
    if archive.getinfo("word/document.xml").file_size > MAX_WORD_XML_BYTES:
        raise IntakeError("The file unpacks to far more than a roster ever needs, so it was not opened.")
    try:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    except Exception as error:
        raise IntakeError("The Word file is damaged and could not be read.") from error
    body = root.find(f"{_W}body")
    lines: list[str] = []
    tables: list[Sheet] = []
    notes: list[str] = []
    budget = _Budget()

    def paragraph(node: ElementTree.Element) -> str:
        out: list[str] = []
        for part in node.iter():
            if part.tag == f"{_W}t":
                out.append(part.text or "")
            elif part.tag == f"{_W}tab":
                out.append("\t")
            elif part.tag in (f"{_W}br", f"{_W}cr"):
                out.append("\n")
        return "".join(out)

    def table(node: ElementTree.Element, title: str) -> Sheet:
        sheet = Sheet(title)
        open_merge: dict[int, tuple[int, int]] = {}  # col -> (first row, last col)
        for r, row in enumerate(node.findall(f"{_W}tr"), start=1):
            c = 1
            for cell in row.findall(f"{_W}tc"):
                span = cell.find(f"{_W}tcPr/{_W}gridSpan")
                width = max(1, int(span.get(f"{_W}val") or 1)) if span is not None else 1
                down = cell.find(f"{_W}tcPr/{_W}vMerge")
                text = cell_text("\n".join(paragraph(p) for p in cell.iter(f"{_W}p")))
                going_on = down is not None and down.get(f"{_W}val") != "restart"
                if text and not going_on:
                    sheet.cells[(r, c)] = text
                    budget.take(text)
                if down is not None and not going_on:
                    open_merge[c] = (r, c + width - 1)
                elif going_on and c in open_merge:
                    first, last = open_merge[c]
                    sheet.merges = [m for m in sheet.merges if (m[0], m[1]) != (first, c)] + [(first, c, r, last)]
                elif width > 1:
                    sheet.merges.append((r, c, r, c + width - 1))
                c += width
                if c > MAX_SHEET_COLS:
                    break
            if r >= MAX_SHEET_ROWS or budget.spent:
                notes.append(f'"{title}" is very large; only its first {r} rows were read.')
                break
        return sheet

    for node in list(body if body is not None else []):
        if node.tag == f"{_W}tbl":
            tables.append(table(node, f"Table {len(tables) + 1}"))
            if len(tables) >= MAX_SHEETS:
                notes.append(f"Only the first {MAX_SHEETS} tables were read.")
                break
        else:
            lines += paragraph(node).split("\n")
    text = "\n".join(lines)
    columns = _csv_rows(text, "\t") if "\t" in text else None
    if columns is not None and not tables:  # columns made with the tab key
        sheet = Sheet("Text")
        _add_rows(sheet, columns[0], _Budget(), notes)
        return Document([sheet], "docx", notes)
    if not tables and (spaced := _spaced_rows(lines)):  # columns made with the space bar
        sheet = Sheet("Text")
        _add_rows(sheet, spaced, _Budget(), notes)
        return Document([sheet], "docx", notes)
    sheets = ([_text_sheet("Text", lines, notes)] if text.strip() else []) + tables
    return Document(sheets, "docx", notes)


# Calendar files
ICS_HEADER = ["Date", "Start", "End", "Title", "Location", "People", "Notes"]
_ICS_DAYS = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}


def _open_ics(file_bytes: bytes) -> Document:
    text = decode_text(file_bytes)
    folded: list[list[str]] = []  # a long line goes on in lines that begin with a space
    for raw in text.splitlines():
        if raw[:1] in (" ", "\t") and folded:
            folded[-1].append(raw[1:])
        else:
            folded.append([raw])
    lines = ["".join(pieces) for pieces in folded]
    zone = None
    events: list[dict[str, tuple[str, str]]] = []
    current: dict[str, tuple[str, str]] | None = None
    guests: list[str] = []
    for line in lines:
        head, _, value = line.partition(":")
        name, _, params = head.partition(";")
        name = name.upper()
        if name == "X-WR-TIMEZONE":
            zone = value.strip()
        elif name == "BEGIN" and value.strip().upper() == "VEVENT":
            current, guests = {}, []
        elif name == "END" and value.strip().upper() == "VEVENT" and current is not None:
            current["ATTENDEE"] = ("", ", ".join(guests))
            events.append(current)
            current = None
            if len(events) >= 5_000:
                break
        elif current is not None and name == "ATTENDEE":
            called = re.search(r"CN=\"?([^\";:]+)", params)
            guests.append(called.group(1) if called else value.rsplit(":", 1)[-1])
        elif current is not None and name not in current:
            current[name] = (params, value)

    notes: list[str] = []
    rows: list[list[Any]] = []
    events.sort(key=lambda event: event.get("DTSTART", ("", ""))[1])
    for event in events:
        rows += _ics_rows(event, zone, notes)
        if len(rows) >= MAX_SHEET_ROWS:
            notes.append(f"The calendar is very long; its first {MAX_SHEET_ROWS:,} entries were read.")
            break
    if not rows:
        raise IntakeError("The calendar file holds no events.")
    rows.sort(key=lambda row: (str(row[0]), str(row[1])))
    sheet = Sheet("Calendar")
    _add_rows(sheet, [ICS_HEADER, *rows[:MAX_SHEET_ROWS - 1]], _Budget(), notes)
    return Document([sheet], "ics", notes)


def _ics_time(params: str, value: str, zone: str | None, notes: list[str]) -> tuple[datetime | None, bool]:
    """(local moment, whole day?)"""
    match = re.match(r"(\d{4})(\d{2})(\d{2})(?:T(\d{2})(\d{2})(\d{2})?(Z)?)?", value.strip())
    if not match:
        return None, False
    y, mo, d, h, mi, _s, utc = match.groups()
    try:
        moment = datetime(int(y), int(mo), int(d), int(h or 0), int(mi or 0))
    except ValueError:
        return None, False
    if utc:
        try:
            from zoneinfo import ZoneInfo

            moment = moment.replace(tzinfo=ZoneInfo("UTC")).astimezone(ZoneInfo(zone or "")).replace(tzinfo=None)
        except Exception:
            note = "The calendar gives some times in UTC; they are shown as written."
            if note not in notes:
                notes.append(note)
    return moment, h is None


def _ics_rows(event: dict[str, tuple[str, str]], zone: str | None, notes: list[str]) -> list[list[Any]]:
    start, whole_day = _ics_time(*event.get("DTSTART", ("", "")), zone, notes)
    if start is None:
        return []
    end, _ = _ics_time(*event.get("DTEND", ("", "")), zone, notes)
    end = end or (start + timedelta(days=1) if whole_day else start)

    def plain(key: str) -> str:
        value = event.get(key, ("", ""))[1]
        return re.sub(r"\\([,;\\])", r"\1", value.replace("\\n", " ").replace("\\N", " ")).strip()

    rest = [plain("SUMMARY"), plain("LOCATION"), plain("ATTENDEE"), plain("DESCRIPTION")[:300]]
    starts = [start + timedelta(days=n) for n in _ics_repeats(start, event.get("RRULE", ("", ""))[1], notes)]
    rows: list[list[Any]] = []
    for first in starts:
        if whole_day:
            for n in range(max(1, min((end - start).days, 62))):
                rows.append([(first + timedelta(days=n)).date(), "", "", *rest])
        else:
            last = first + (end - start)
            rows.append([first.date(), first.strftime("%H:%M"), last.strftime("%H:%M"), *rest])
    return rows


def _ics_repeats(start: datetime, rule: str, notes: list[str]) -> list[int]:
    """Day offsets of a daily / weekly repeating event, at most eight weeks of them."""
    parts = dict(p.split("=", 1) for p in rule.upper().split(";") if "=" in p)
    if parts.get("FREQ") not in ("DAILY", "WEEKLY"):
        if rule:
            notes.append("A repeating event was read only on its first date.")
        return [0]
    every = max(1, int(parts["INTERVAL"])) if parts.get("INTERVAL", "").isdigit() else 1
    count = int(parts["COUNT"]) if parts.get("COUNT", "").isdigit() else 10_000
    until = re.match(r"(\d{4})(\d{2})(\d{2})", parts.get("UNTIL", ""))
    last = 56
    if until:
        last = min(last, (date(*(int(g) for g in until.groups())) - start.date()).days)
    elif count == 10_000:
        note = "Events that repeat without an end were read for eight weeks."
        if note not in notes:
            notes.append(note)
    days = {_ICS_DAYS[d[-2:]] for d in parts.get("BYDAY", "").split(",") if d[-2:] in _ICS_DAYS} or {start.weekday()}
    monday = start.date() - timedelta(days=start.weekday())
    out = []
    for n in range(0, last + 1):
        day = start.date() + timedelta(days=n)
        fits = n % every == 0 if parts["FREQ"] == "DAILY" else (
            day.weekday() in days and ((day - monday).days // 7) % every == 0)
        if fits:
            out.append(n)
        if len(out) >= min(count, 400):
            break
    return out or [0]


# Pictures
def prepare_picture(file_bytes: bytes) -> bytes:
    """A photo as a vision model needs it: upright, at most PICTURE_SIDE pixels long, a plain
    JPEG without the camera's data (place, time, device)."""
    from PIL import Image, ImageOps

    try:
        if file_bytes[4:8] == b"ftyp":
            import pi_heif

            pi_heif.register_heif_opener()
        image = Image.open(io.BytesIO(file_bytes))
        # With transparency every pixel is held three times while it is made smaller.
        if image.width * image.height > (MAX_PIXELS // 2 if image.mode == "RGBA" else MAX_PIXELS):
            raise IntakeError("The picture has too many pixels. Take a smaller photo or a screenshot.")
        if min(image.size) < 40:
            raise IntakeError("The picture is too small to read.")
        if image.format == "JPEG":
            image.draft("RGB", (PICTURE_SIDE, PICTURE_SIDE))  # decode small at once
        # Made small before anything copies it: a full-size copy with transparency is 240 MB.
        see_through = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
        if max(image.size) > PICTURE_SIDE:
            if image.mode not in ("L", "RGB", "RGBA"):
                image = image.convert("RGBA" if see_through else "RGB")
            image.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
        image = ImageOps.exif_transpose(image)
        if see_through:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return _as_jpeg(image.convert("RGB"))
    except IntakeError:
        raise
    except Exception as error:
        raise IntakeError("The picture is damaged or in a format that cannot be read.") from error


def _as_jpeg(image: Any) -> bytes:
    if max(image.size) > PICTURE_SIDE:
        image.thumbnail((PICTURE_SIDE, PICTURE_SIDE))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=82)
    return out.getvalue()


# PDF: text by position, tables from their ruling lines or from the gaps between words
# The widest gap, in line heights, that is still a space between two words. A space is about a
# quarter; the columns of a tight table without lines can stand only two thirds apart.
WIDEST_SPACE = 0.55
_PDFIUM = threading.Lock()


@dataclass
class _Phrase:
    x0: float
    x1: float
    y0: float  # distance from the top of the page
    y1: float
    text: str

    @property
    def mid(self) -> float:
        return (self.y0 + self.y1) / 2


def _open_pdf(file_bytes: bytes) -> Document:
    import pypdfium2 as pdfium

    notes: list[str] = []
    pages_read: list[tuple] = []  # (title, phrases, vertical lines, horizontal lines)
    pictures: list[bytes] = []
    until = clock.monotonic() + PDF_SECONDS
    with _PDFIUM:  # only what needs PDFium; finding the tables is done outside
        try:
            pdf = pdfium.PdfDocument(file_bytes)
            pages = len(pdf)
        except Exception as error:
            if "password" in str(error).lower():
                raise IntakeError("The PDF is protected with a password. Remove it and attach the file again.") from error
            raise IntakeError("The PDF is damaged and could not be opened.") from error
        try:
            for index in range(min(pages, MAX_PDF_PAGES)):
                if clock.monotonic() > until:
                    notes.append(f"The PDF holds far more than a roster; only its first {index} pages were read.")
                    break
                page = pdf[index]
                phrases, xs, ys, garbled = _pdf_page(page)
                if phrases and not garbled:
                    pages_read.append((f"Page {index + 1}", phrases, xs, ys))
                elif len(pictures) < MAX_PICTURE_PAGES:
                    width, height = page.get_size()
                    scale = min(PICTURE_SIDE / max(width, height, 1), 4.0)
                    pictures.append(_as_jpeg(page.render(scale=scale).to_pil().convert("RGB")))
                else:
                    notes.append(f"Only the first {MAX_PICTURE_PAGES} scanned pages were read.")
                    break
        except IntakeError:
            raise
        except Exception as error:
            raise IntakeError("The PDF is damaged and could not be read.") from error
        finally:
            pdf.close()
    if pages > MAX_PDF_PAGES:
        notes.append(f"The PDF has {pages} pages; the first {MAX_PDF_PAGES} were read.")
    return Document([_pdf_sheet(*page) for page in pages_read], "pdf", notes, pictures)


def _pdf_page(page: Any) -> tuple[list[_Phrase], list[tuple], list[tuple], bool]:
    """(phrases, vertical lines (x, top, bottom), horizontal lines (y, left, right), garbled?)"""
    import pypdfium2.raw as raw

    height = page.get_height()
    text_page = page.get_textpage()
    total = min(text_page.count_chars(), 60_000)
    text = text_page.get_text_range(0, total) if total else ""
    if len(text) != total:  # characters outside the basic plane shift the positions
        text = "".join(chr(raw.FPDFText_GetUnicode(text_page, i)) for i in range(total))
    strange = sum(1 for ch in text if ch == "\ufffd" or "\ue000" <= ch <= "\uf8ff" or (ch < " " and ch not in "\r\n\t\x02"))
    garbled = len(text.strip()) < 8 or strange > 0.2 * len(text)

    lines_v: list[tuple[float, float, float]] = []
    lines_h: list[tuple[float, float, float]] = []
    points_left = MAX_PATH_POINTS
    for count, item in enumerate(page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=3)):
        if count > 20_000:
            break
        parts, points_left = _drawn_parts(item, points_left)
        for left, bottom, right, top in parts:
            top, bottom = height - top, height - bottom
            w, h = right - left, bottom - top
            if w <= 2.5 and h > 4:
                lines_v.append(((left + right) / 2, top, bottom))
            elif h <= 2.5 and w > 4:
                lines_h.append(((top + bottom) / 2, left, right))
            elif w > 4 and h > 4:  # a box drawn around a cell or the table
                lines_v += [(left, top, bottom), (right, top, bottom)]
                lines_h += [(top, left, right), (bottom, left, right)]

    lines_v, lines_h = _joined_lines(lines_v), _joined_lines(lines_h)
    walls = sorted(lines_v[:MAX_PAGE_LINES])
    boxes = _boxes_on_the_page(text, text_page, 1.2 * max(page.get_width(), height))
    phrases: list[_Phrase] = []
    current: _Phrase | None = None
    gap_before = False
    for i, ch in enumerate(text):
        if ch in "\r\n\x02":
            current = None
            continue
        if ch.isspace():
            gap_before = True
            continue
        if i not in boxes:
            continue
        x0, y_low, x1, y_high = boxes[i]
        y0, y1 = height - y_high, height - y_low
        size = max(y1 - y0, 1.0)
        if current is not None and abs((y0 + y1) / 2 - current.mid) < 0.5 * size:
            gap = x0 - current.x1
            if -0.6 * size < gap < WIDEST_SPACE * size and not (gap > 0.15 * size and _wall_between(walls, current, x0)):
                current.text += (" " if gap_before else "") + ch
                current.x1 = max(current.x1, x1)
                gap_before = False
                continue
        current = _Phrase(x0, x1, y0, y1, ch)
        phrases.append(current)
        gap_before = False
    return phrases, lines_v, lines_h, garbled


Box = tuple[float, float, float, float]


def _drawn_parts(item: Any, points_left: int) -> tuple[list[Box], int]:
    """(left, bottom, right, top) of each separate figure in one drawn object."""
    import pypdfium2.raw as raw

    count = raw.FPDFPath_CountSegments(item)
    if count <= 5 or count > points_left:  # one line or one box
        return [item.get_bounds()], points_left
    matrix = item.get_matrix()
    x, y = ctypes.c_float(), ctypes.c_float()
    figures: list[list[tuple[float, float]]] = []
    for i in range(count):
        segment = raw.FPDFPath_GetPathSegment(item, i)
        if not segment or not raw.FPDFPathSegment_GetPoint(segment, x, y):
            continue
        if not figures or raw.FPDFPathSegment_GetType(segment) == raw.FPDF_SEGMENT_MOVETO:
            figures.append([])
        figures[-1].append(matrix.on_point(x.value, y.value))
    if len(figures) < 2:
        return [item.get_bounds()], points_left - count
    return [(min(x for x, _ in f), min(y for _, y in f), max(x for x, _ in f), max(y for _, y in f))
            for f in figures], points_left - count


def _joined_lines(lines: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Pieces of one ruling line, drawn cell by cell, as one line."""
    out: list[tuple[float, float, float]] = []
    for at, start, end in sorted((round(at, 1), start, end) for at, start, end in lines):
        if out and out[-1][0] == at and start <= out[-1][2] + 1.5:
            out[-1] = (at, out[-1][1], max(out[-1][2], end))
        else:
            out.append((at, start, end))
    return out


def _boxes_on_the_page(text: str, text_page: Any, reach: float) -> dict[int, Box]:
    """Where every sign stands. One placed far off the page (a trick, or a broken producer) is
    left out: the width of the text decides how much work finding the columns is."""
    boxes = {i: text_page.get_charbox(i, loose=True) for i, ch in enumerate(text) if not ch.isspace() and ch != "\x02"}
    boxes = {i: box for i, box in boxes.items() if all(math.isfinite(v) for v in box)}
    if not boxes:
        return {}
    middle_x = sorted(box[0] for box in boxes.values())[len(boxes) // 2]
    middle_y = sorted(box[1] for box in boxes.values())[len(boxes) // 2]
    return {i: box for i, box in boxes.items() if max(abs(box[0] - middle_x), abs(box[2] - middle_x),
                                                      abs(box[1] - middle_y), abs(box[3] - middle_y)) <= reach}


def _wall_between(walls: list[tuple[float, float, float]], before: _Phrase, x: float) -> bool:
    first = bisect_left(walls, (before.x1 - 0.5,))
    return any(top <= before.mid <= bottom for _x, top, bottom in walls[first:bisect_right(walls, (x + 0.5, math.inf))])


def _positions(values: list[float], tolerance: float = 2.0) -> list[float]:
    """Nearly equal coordinates -> one each, in order."""
    out: list[list[float]] = []
    for value in sorted(values):
        if out and value - out[-1][-1] <= tolerance:
            out[-1].append(value)
        else:
            out.append([value])
    return [sum(group) / len(group) for group in out]


_DATE_IN_TEXT_RE = re.compile(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")


def _pdf_sheet(title: str, phrases: list[_Phrase], lines_v: list[tuple], lines_h: list[tuple]) -> Sheet:
    if len(phrases) > MAX_PAGE_PHRASES or len(lines_v) + len(lines_h) > MAX_PAGE_LINES:
        return _spaced_sheet(title, phrases)
    xs = _positions([x for x, _t, _b in lines_v])
    ys = _positions([y for y, _l, _r in lines_h])
    if len(xs) >= 3 and len(ys) >= 3:
        inside = [p for p in phrases if ys[0] - 2 <= p.mid <= ys[-1] + 2 and xs[0] - 2 <= (p.x0 + p.x1) / 2 <= xs[-1] + 2]
        if len(inside) >= 0.5 * len(phrases):
            ruled = _ruled_sheet(title, phrases, inside, xs, ys, lines_v, lines_h)
            if not any(len(_DATE_IN_TEXT_RE.findall(text)) >= 4 for text in ruled.cells.values()):
                return ruled
            # Several dates in one cell: these lines are not the ones of the table.
    return _spaced_sheet(title, phrases)


def _ruled_sheet(title: str, phrases: list[_Phrase], inside: list[_Phrase], xs: list[float], ys: list[float],
                 lines_v: list[tuple], lines_h: list[tuple]) -> Sheet:
    """Cells between ruling lines. Where a line is missing between two cells they are one
    merged cell, whose text belongs to its first row and column."""
    def slot(edges: list[float], value: float) -> int:
        return max(0, min(bisect_right(edges, value) - 1, len(edges) - 2))

    # The lines that lie on each edge of the table, so that a cell looks only at its own.
    on_x = {x: [(top, bottom) for lx, top, bottom in lines_v if abs(lx - x) <= 2] for x in xs}
    on_y = {y: [(left, right) for ly, left, right in lines_h if abs(ly - y) <= 2] for y in ys}

    def has_v(x: float, y: float) -> bool:
        return any(top - 1 <= y <= bottom + 1 for top, bottom in on_x[x])

    def has_h(y: float, x: float) -> bool:
        return any(left - 1 <= x <= right + 1 for left, right in on_y[y])

    in_table = {id(p) for p in inside}
    above = sorted((p for p in phrases if id(p) not in in_table and p.mid < ys[0]), key=lambda p: (p.mid, p.x0))
    below = sorted((p for p in phrases if id(p) not in in_table and p.mid >= ys[0]), key=lambda p: (p.mid, p.x0))
    sheet = Sheet(title)
    row = _loose_lines(sheet, above, 1)
    placed: list[tuple[_Phrase, int, int, tuple[int, int, int, int]]] = []
    for p in inside:
        # A text may spill over its cell; its start says where it belongs.
        r, c = slot(ys, p.mid), slot(xs, min(p.x0 + 2, (p.x0 + p.x1) / 2))
        mid_x = (xs[c] + xs[c + 1]) / 2
        r1, c1, r2, c2 = r, c, r, c
        while c1 > 0 and not has_v(xs[c1], p.mid):
            c1 -= 1
        while c2 < len(xs) - 2 and not has_v(xs[c2 + 1], p.mid):
            c2 += 1
        while r1 > 0 and not has_h(ys[r1], mid_x):
            r1 -= 1
        while r2 < len(ys) - 2 and not has_h(ys[r2 + 1], mid_x):
            r2 += 1
        placed.append((p, r, c, (r1, c1, r2, c2)))
    taken: dict[tuple[int, int], list[_Phrase]] = {}
    merged: dict[tuple[int, int, int, int], None] = {}
    for (p, r, c, _), (r1, c1, r2, c2) in zip(placed, _without_painted_over(placed, xs, ys), strict=True):
        taken.setdefault((r1, c1), []).append(p)
        if (r1, c1, r2, c2) != (r, c, r, c):
            merged[(r1 + row, c1 + 1, r2 + row, c2 + 1)] = None
    sheet.merges = list(merged)[:MAX_MERGES]
    for (r, c), group in taken.items():
        group.sort(key=lambda p: (round(p.mid / 3), p.x0))
        sheet.cells[(r + row, c + 1)] = " ".join(p.text for p in group)
    _loose_lines(sheet, below, row + len(ys))
    return sheet


def _without_painted_over(placed: list[tuple[_Phrase, int, int, tuple[int, int, int, int]]],
                          xs: list[float], ys: list[float]) -> list[tuple[int, int, int, int]]:
    """The cells each text covers."""
    columns: dict[tuple[int, int, int], set[int]] = {}
    rows: dict[tuple[int, int, int], dict[int, list[float]]] = {}
    for p, r, c, (r1, c1, r2, c2) in placed:
        columns.setdefault((r, c1, c2), set()).add(c)
        rows.setdefault((c, r1, r2), {}).setdefault(r, []).append((p.mid - ys[r]) / max(ys[r + 1] - ys[r], 1.0))

    def in_own_rows(heights: dict[int, list[float]]) -> bool:
        where = [v for at in heights.values() for v in at]
        return len(heights) > 1 and all(len(at) == 1 for at in heights.values()) and max(where) - min(where) < 0.12

    usual = sorted(v for (_c, first, last), heights in rows.items() if first < last and in_own_rows(heights)
                   for at in heights.values() for v in at)
    one_column = {(p.text, round(p.x0 - xs[c])) for p, r, c, (_r1, c1, _r2, c2) in placed if c1 < c2 and len(columns[(r, c1, c2)]) > 1}
    out = []
    for p, r, c, (r1, c1, r2, c2) in placed:
        if c1 < c2:
            left, right = p.x0 - xs[c1], xs[c2 + 1] - p.x1
            block = left < 6 or right < 6 or abs(left - right) < 8
            if len(columns[(r, c1, c2)]) > 1 or not block or (p.text, round(p.x0 - xs[c])) in one_column:
                c1 = c2 = c
        if r1 < r2:
            heights = rows[(c, r1, r2)]
            alone = len(heights) == 1 and len(heights[r]) == 1 and usual and abs(heights[r][0] - usual[len(usual) // 2]) < 0.12
            if alone or in_own_rows(heights):
                r1 = r2 = r
        out.append((r1, c1, r2, c2))
    return out


def _loose_lines(sheet: Sheet, phrases: list[_Phrase], row: int) -> int:
    """Text outside a table, one line per row in column A. Returns the next free row."""
    for line in _text_lines(phrases):
        sheet.cells[(row, 1)] = " ".join(p.text for p in line)
        row += 1
    return row


def _text_lines(phrases: list[_Phrase]) -> list[list[_Phrase]]:
    lines: list[list[_Phrase]] = []
    for p in sorted(phrases, key=lambda p: (p.mid, p.x0)):
        if lines and abs(p.mid - lines[-1][0].mid) < 0.5 * max(p.y1 - p.y0, 1.0):
            lines[-1].append(p)
        else:
            lines.append([p])
    for line in lines:
        line.sort(key=lambda p: p.x0)
    return lines


def _strip_columns(wide: list[list[_Phrase]]) -> list[tuple[float, float]]:
    """Columns as the strips that text covers, gutters as what hardly any line touches."""
    left = min(p.x0 for line in wide for p in line)
    size = int(max(p.x1 for line in wide for p in line) - left) + 2
    if size > 40_000:  # points; the largest page a PDF can have is 14,400
        return _fullest_columns(wide)
    steps = [0] * (size + 1)
    for line in wide:
        for p in line:
            first, last = int(p.x0 - left), min(size, int(p.x1 - left) + 1)
            if last > first:
                steps[first] += 1
                steps[last] -= 1
    cover = list(accumulate(steps))[:size]
    allowed = int(0.04 * len(wide))
    columns: list[tuple[float, float]] = []
    start: int | None = None
    for x, count in enumerate([*cover, 0]):
        if count > allowed and start is None:
            start = x
        elif count <= allowed and start is not None:
            columns.append((left + start, left + x))
            start = None
    return columns if len(columns) <= MAX_COLUMNS_FOUND else _fullest_columns(wide)


def _fullest_columns(wide: list[list[_Phrase]]) -> list[tuple[float, float]]:
    """Columns as the fullest lines show them: their first text is column one, and so on."""
    most = max(len(line) for line in wide)
    full = [line for line in wide if len(line) == most]
    columns = [(min(line[k].x0 for line in full), max(line[k].x1 for line in full)) for k in range(most)]
    for k in range(most - 1):
        if columns[k][1] > columns[k + 1][0]:
            cut = (columns[k][1] + columns[k + 1][0]) / 2
            columns[k], columns[k + 1] = (columns[k][0], cut), (cut, columns[k + 1][1])
    return columns


def _column_of(columns: list[tuple[float, float]], x: float) -> int:
    return min(range(len(columns)), key=lambda i: max(columns[i][0] - x, x - columns[i][1], 0.0))


def _spaced_sheet(title: str, phrases: list[_Phrase]) -> Sheet:
    """No ruling lines: find the columns from where the text stands. Two readings are tried;
    the one that puts fewer neighbours of a line into the same column wins."""
    lines = _text_lines(phrases)
    wide = [line for line in lines if len(line) >= 3]
    sheet = Sheet(title)
    # Finding columns takes lines x columns; no roster has more of either.
    lines = lines[:MAX_LINES]
    if len(wide) < 3 or len(phrases) > 4 * MAX_PAGE_PHRASES or max(len(line) for line in wide) > MAX_COLUMNS_FOUND:
        for r, line in enumerate(lines, start=1):
            sheet.cells[(r, 1)] = " ".join(p.text for p in line)
        return sheet

    def clashes(columns: list[tuple[float, float]]) -> int:
        return sum(len(line) - len({_column_of(columns, (p.x0 + p.x1) / 2) for p in line}) for line in wide)

    columns = min((_strip_columns(wide), _fullest_columns(wide)), key=clashes)
    for r, line in enumerate(lines, start=1):
        for p in line:
            anchor = p.x0 + min(2.0, (p.x1 - p.x0) / 2) if len(line) < 3 else (p.x0 + p.x1) / 2
            key = (r, _column_of(columns, anchor) + 1)
            sheet.cells[key] = f"{sheet.cells[key]} {p.text}" if key in sheet.cells else p.text
    return sheet


GRID_MARK = b'{"intake_grid":'


def to_grid_file(document: Document) -> str:
    """The document's cells as text."""
    return json.dumps({"intake_grid": 1, "source": document.source, "notes": document.notes, "sheets": [
        {"title": s.title, "cells": [[r, c, t] for (r, c), t in sorted(s.cells.items())],
         "merges": s.merges, "unsure": [[r, c, round(v, 2)] for (r, c), v in sorted(s.unsure.items())]}
        for s in document.sheets]}, ensure_ascii=False, separators=(",", ":"))


def _open_grid(file_bytes: bytes) -> Document:
    try:
        data = json.loads(file_bytes)
        sheets = []
        budget = _Budget()
        for part in data["sheets"][:MAX_SHEETS]:
            sheet = Sheet(str(part.get("title") or "Page")[:120])
            for r, c, text in part.get("cells") or []:
                if not budget.spent and 1 <= int(r) <= MAX_SHEET_ROWS and 1 <= int(c) <= MAX_SHEET_COLS:
                    sheet.cells[(int(r), int(c))] = str(text)[:MAX_CELL_CHARS]
                    budget.take(sheet.cells[(int(r), int(c))])
            sheet.merges = [tuple(int(v) for v in m) for m in part.get("merges") or [] if len(m) == 4][:MAX_MERGES]
            sheet.unsure = {(int(r), int(c)): float(v) for r, c, v in part.get("unsure") or []}
            sheets.append(sheet)
        return Document(sheets, "grid", [str(n)[:300] for n in data.get("notes") or []][:10])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise IntakeError("The file could not be read.") from error


# The one entry point
def open_document(file_bytes: bytes, file_name: str) -> Document:
    """Open a file by what it IS (its first bytes), with its name only as a tie-breaker."""
    try:
        return _open(file_bytes, file_name)
    except (IntakeError, MemoryError):  # MemoryError: said by file_opener
        raise
    except Exception as error:
        logger.warning("a file could not be opened: %s", type(error).__name__)
        raise IntakeError("The file could not be read. It may be damaged or protected.") from error


def _open(file_bytes: bytes, file_name: str) -> Document:
    if not file_bytes:
        raise IntakeError("The attached file was empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise IntakeError("The file is larger than 10 MB.")
    name = (file_name or "").lower()
    head = file_bytes[:1_024]
    if head.startswith(GRID_MARK):
        return _open_grid(file_bytes)
    if b"%PDF-" in head:
        return _open_pdf(file_bytes)
    if head.startswith(b"PK"):
        with _checked_zip(file_bytes) as archive:
            kind = _zip_kind(archive)
            if kind == "xlsx":
                return _open_xlsx(file_bytes, archive)
            if kind == "docx":
                return _open_docx(archive)
            if kind in ("ods", "xlsb"):
                return _open_calamine(file_bytes, kind)
        raise IntakeError("This kind of file cannot be read. Attach a spreadsheet, PDF, Word file, picture or text.")
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        if name.endswith((".doc", ".ppt", ".msg")):
            raise IntakeError("Old Word files (.doc) cannot be read. Save it as .docx or PDF and attach it again.")
        return _open_calamine(file_bytes, "xls")
    if _is_picture(head) or name.endswith(PICTURE_EXTENSIONS):
        return Document([], "picture", [], [prepare_picture(file_bytes)])
    if b"BEGIN:VCALENDAR" in head.upper():
        return _open_ics(file_bytes)
    return _open_text(file_bytes, name)


def _is_picture(head: bytes) -> bool:
    return (
        head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF8", b"II*\x00", b"MM\x00*"))
        or (head.startswith(b"RIFF") and head[8:12] == b"WEBP")
        or (head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1", b"avif"))
    )
