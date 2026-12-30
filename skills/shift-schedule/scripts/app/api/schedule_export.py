"""Export a period's published timetable in several file formats."""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date as date_cls, timedelta
from io import BytesIO
from typing import Any

from data import period_dates as pd

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

GERMAN_MONTHS = [
    "Januar", "Februar", "März", "April", "Mai", "Juni",
    "Juli", "August", "September", "Oktober", "November", "Dezember",
]
GERMAN_WEEKDAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
# Interchange formats (csv/ics) never speak the presentation language.
ENGLISH_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Cell colours encode demand vs. coverage for a shift group on a day:
# green  = demand exists and is fully met
# orange = demand exists but is NOT fully met (an under-covered slot)
# red    = no demand at all (closed)
_GREEN_HEX = "57BB63"
_ORANGE_HEX = "F0A23C"
_RED_HEX = "E0584F"
_JOB_HEX = "EAEAEA"
# Days a boundary week reaches outside the planning window: neutral, because
# the window did not plan them — a demand colour there reads as "covered".
_OUTSIDE_HEX = "F4F4F4"

_GREEN = PatternFill("solid", fgColor=_GREEN_HEX)
_ORANGE = PatternFill("solid", fgColor=_ORANGE_HEX)
_RED = PatternFill("solid", fgColor=_RED_HEX)
_OUTSIDE = PatternFill("solid", fgColor=_OUTSIDE_HEX)
_JOB_FILL = PatternFill("solid", fgColor=_JOB_HEX)
_STATUS_FILL = {"met": _GREEN, "unmet": _ORANGE, "none": _RED, "outside": _OUTSIDE}
_THIN = Side(style="thin", color="000000")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_FONT = Font(name="Arial", size=10)
_BOLD = Font(name="Arial", size=10, bold=True)
_CENTER = Alignment(horizontal="center", vertical="center")
_LEFT = Alignment(horizontal="left", vertical="center")

_LABEL_COL = 1
_DAY_COLS = list(range(2, 9))  # B..H => Mon..Sun


# The text label printed for the combined late-shift block.
LATE_SHIFT_GROUP_LABEL = "Spätschicht"
# The text label printed for the combined early / midday-shift block.
EARLY_SHIFT_GROUP_LABEL = "Frühschicht"


def shift_group_for_position(position_name: str) -> str:
    """Return the label of the shift block a single position belongs to."""
    if "Spät" in position_name:
        return LATE_SHIFT_GROUP_LABEL
    return EARLY_SHIFT_GROUP_LABEL


def _time_to_min(value: Any) -> int | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    h, _, m = value.strip().partition(":")
    try:
        return int(h) * 60 + int(m)
    except ValueError:
        return None


def _min_to_time(value: int) -> str:
    return f"{value // 60:02d}:{value % 60:02d}"


def _window(frm: Any, to: Any) -> tuple[int, int] | None:
    """Normalize an [from, to] time window to minutes on the 0-36h logical day
    (mirrors normalize_end_slot / normalizeWindow so overnight shifts work)."""
    start = _time_to_min(frm)
    end = _time_to_min(to)
    if start is None or end is None:
        return None
    if end == 0 and start > 0:
        end = 24 * 60
    elif end <= start:
        end += 24 * 60
    return (start, end) if end > start else None


def _authoritative_schedule(published: Any) -> dict[str, Any]:
    owner = getattr(published, "owner_schedule", None)
    if isinstance(owner, dict) and owner:
        return owner
    results = published.results or {}
    selected = published.selected_result_name
    if isinstance(selected, str) and isinstance(results.get(selected), dict):
        sched = results[selected].get("schedule")
        if isinstance(sched, dict):
            return sched
    for value in results.values():
        if isinstance(value, dict) and isinstance(value.get("schedule"), dict):
            return value["schedule"]
    return {}


# Model 1 — the flat shift list (csv / ics)


@dataclass(frozen=True)
class ShiftRow:
    """One assigned shift, exactly as the authoritative schedule states it."""

    date: date_cls
    day_index: int  # 1-based period-day index (day 1 = the period's start date)
    person: str
    position: str  # the ORIGINAL position name, never the merged group label
    start: str
    end: str
    start_min: int
    end_min: int

    @property
    def hours(self) -> float:
        return round((self.end_min - self.start_min) / 60.0, 2)

    @property
    def start_date(self) -> date_cls:
        return self.date + timedelta(days=self.start_min // (24 * 60))

    @property
    def end_date(self) -> date_cls:
        return self.date + timedelta(days=self.end_min // (24 * 60))


def build_shift_rows(period: Any) -> list[ShiftRow]:
    """Every assigned shift of the published timetable, chronologically."""
    published = period.published
    schedule = _authoritative_schedule(published)
    period_days = pd.period_dates(period)
    rows: list[ShiftRow] = []
    for person, days in (schedule or {}).items():
        if not isinstance(days, dict):
            continue
        for day_key, shifts in days.items():
            try:
                day = int(day_key)
            except (TypeError, ValueError):
                continue
            if not (1 <= day <= len(period_days)) or not isinstance(shifts, list):
                continue
            date = period_days[day - 1]
            for shift in shifts:
                if not isinstance(shift, dict):
                    continue
                time_str = shift.get("time")
                if not isinstance(time_str, str) or "-" not in time_str:
                    continue
                frm, _, to = time_str.partition("-")
                win = _window(frm.strip(), to.strip())
                if not win:
                    continue
                rows.append(
                    ShiftRow(
                        date=date,
                        day_index=day,
                        person=str(person),
                        position=(shift.get("position") or "").strip(),
                        start=_min_to_time(win[0]),
                        end=_min_to_time(win[1]),
                        start_min=win[0],
                        end_min=win[1],
                    )
                )
    rows.sort(key=lambda r: (r.date, r.start_min, r.person, r.position))
    return rows


# Model 2 — the weekly wall-planner grid (xlsx / pdf)


@dataclass
class GridCell:
    """One day-column cell of one shift row."""

    name: str = ""
    status: str = "none"
    in_period: bool = True


@dataclass
class GridRow:
    """One staffing slot of one shift window (start–end), across the week's days."""

    start: str
    end: str
    label: str
    show_label: bool  # only the first slot of a window prints its time
    cells: list[GridCell] = field(default_factory=list)


@dataclass
class GridGroup:
    label: str
    rows: list[GridRow] = field(default_factory=list)


@dataclass
class GridWeek:
    iso_week: int
    dates: list[date_cls] = field(default_factory=list)  # Mon..Sun
    groups: list[GridGroup] = field(default_factory=list)


@dataclass
class GridModel:
    weeks: list[GridWeek] = field(default_factory=list)
    show_group_labels: bool = False  # only when more than one shift group exists
    start_date: date_cls | None = None
    end_date: date_cls | None = None


def _grid_time(minutes: int) -> str:
    """A shift boundary as a wall planner prints it: real clock time."""
    if minutes == 24 * 60:
        return "24:00"
    return _min_to_time(minutes % (24 * 60))


def _shift_label(start_min: int, end_min: int) -> str:
    """"23:00–07:00 +1d": clock times, and the mark for an end on the next day.
    Without it a 24-hour duty (08:00–08:00) or a shift that starts after
    midnight (01:00–07:00 of the next day) could not be told apart."""
    start = _min_to_time(start_min % (24 * 60))
    return f"{start}–{_grid_time(end_min)}{' +1d' if end_min > 24 * 60 else ''}"


def uses_early_late_naming(position_names: list[str]) -> bool:
    """Does this account name its jobs by the Früh/Spät convention?"""
    return any(("Früh" in name) or ("Spät" in name) for name in position_names)


def build_grid_model(period: Any) -> GridModel:
    """The weekly wall-planner view of the published timetable."""
    published = period.published
    period_days = pd.period_dates(period)
    date_to_day = {date: index for index, date in enumerate(period_days, start=1)}
    payload = getattr(published, "payload_sent", None) or {}
    raw_positions = [p for p in (payload.get("positions", []) or []) if isinstance(p, dict)]
    shift_rows = build_shift_rows(period)

    merge_early_late = uses_early_late_naming(
        [p.get("name", "") or "" for p in raw_positions] + [r.position for r in shift_rows]
    )

    def group_for(position_name: str) -> str:
        if not position_name:
            return "—"
        return shift_group_for_position(position_name) if merge_early_late else position_name

    # --- Group the individual positions into display blocks ---------------
    # group_members maps each block label (a job name, or "Frühschicht" /
    # "Spätschicht" under the merge) to the original position dicts that
    # belong to it, in payload order.
    group_members: dict[str, list[dict]] = {}
    group_order: list[str] = []
    for position in raw_positions:
        group_label = group_for(position.get("name", "") or "")
        if group_label not in group_members:
            group_members[group_label] = []
            group_order.append(group_label)
        group_members[group_label].append(position)

    def _month_days_for_date(position_dict: dict, date: date_cls) -> list:
        """Demand windows of one position on one date."""
        month_days = position_dict.get("monthDays", {}) or {}
        day = date_to_day.get(date)
        if day is not None and str(day) in month_days:
            return month_days[str(day)] or []
        legacy_key = f"{date.day}.{GERMAN_MONTHS[date.month - 1]}"
        return month_days.get(legacy_key) or []

    # assignments[group][period_day_index][(start_min, end_min)] = [person, ...]
    assignments: dict[str, dict[int, dict[tuple[int, int], list[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    coverage: dict[str, dict[int, list[tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    for row in shift_rows:
        # Store the shift under its display block (its job, or its MERGED
        # early/late group), keyed by its full window.
        job = group_for(row.position)
        assignments[job][row.day_index][(row.start_min, row.end_min)].append(row.person)
        if row.position:
            coverage[row.position][row.day_index].append((row.start_min, row.end_min))

    # Show the blocks in the order their positions first appeared in the
    # payload, then append any block that somehow only exists in the schedule
    # (a safety net so a shift can never be silently dropped).
    jobs: list[str] = list(group_order)
    jobs += [group_label for group_label in assignments if group_label not in jobs]
    if not jobs:
        jobs = sorted(assignments.keys())

    def _position_demand_met(position: dict, date: date_cls) -> tuple[bool, bool]:
        """(has_demand, fully_covered) for one ORIGINAL position on one date."""
        reqs = _month_days_for_date(position, date)
        day = date_to_day.get(date)
        by_day = coverage.get(position.get("name"), {}) if day else {}
        intervals = [
            (start + offset * 24 * 60, end + offset * 24 * 60)
            for offset in (-1, 0, 1)
            for start, end in by_day.get((day or 0) + offset, [])
        ]
        has_demand = False
        for req in reqs:
            try:
                min_persons = int(req.get("minPersons", 0) or 0)
            except (TypeError, ValueError):
                min_persons = 0
            if min_persons <= 0:
                continue
            win = _window(req.get("from"), req.get("to"))
            if not win:
                continue
            has_demand = True
            for slot in range(win[0], win[1], 15):
                covering = sum(1 for (s, e) in intervals if s <= slot < e)
                if covering < min_persons:
                    return (True, False)
        return (has_demand, True)

    def demand_status(job: str, date: date_cls) -> str:
        """'none' (no demand / red), 'unmet' (orange) or 'met' (green)."""
        members = group_members.get(job)
        if not members:
            day = date_to_day.get(date)
            return "met" if (day and assignments.get(job, {}).get(day)) else "none"
        has_any = False
        for member in members:
            has_demand, fully = _position_demand_met(member, date)
            if has_demand:
                has_any = True
                if not fully:
                    return "unmet"
        return "met" if has_any else "none"

    # Weeks covering the period's date range (Mon..Sun).
    first = period_days[0]
    monday = first - timedelta(days=first.weekday())
    last = period_days[-1]
    final_sunday = last + timedelta(days=(6 - last.weekday()))
    model = GridModel(
        show_group_labels=len(jobs) > 1,
        start_date=first,
        end_date=last,
    )
    cursor = monday
    while cursor <= final_sunday:
        week_dates = [cursor + timedelta(days=i) for i in range(7)]
        week_days = [date_to_day.get(day) for day in week_dates]  # None = outside
        week = GridWeek(iso_week=week_dates[0].isocalendar()[1], dates=week_dates)
        for job in jobs:
            statuses = [demand_status(job, day) if pday is not None else "outside"
                        for day, pday in zip(week_dates, week_days)]
            heights: dict[tuple[int, int], int] = {}
            for pday in week_days:
                if pday is None:
                    continue
                for window, names in assignments.get(job, {}).get(pday, {}).items():
                    heights[window] = max(heights.get(window, 0), len(names))
            group = GridGroup(label=job)
            if not heights:
                # Nobody assigned this week. If the block is open on any day,
                # keep ONE empty row so its (orange) coverage gap stays visible
                # instead of the whole block silently vanishing from the week.
                if any(status in ("met", "unmet") for status in statuses):
                    group.rows.append(
                        GridRow(
                            start="",
                            end="",
                            label="",
                            show_label=False,
                            cells=[GridCell(status=s, in_period=s != "outside") for s in statuses],
                        )
                    )
                    week.groups.append(group)
                continue
            for window in sorted(heights):
                for slot in range(heights[window]):
                    row = GridRow(
                        start=_min_to_time(window[0]),
                        end=_min_to_time(window[1]),
                        label=_shift_label(*window),
                        show_label=slot == 0,
                    )
                    for pday, status in zip(week_days, statuses):
                        if pday is None:
                            row.cells.append(GridCell(name="", status="outside", in_period=False))
                            continue
                        names = sorted(assignments.get(job, {}).get(pday, {}).get(window, []))
                        row.cells.append(
                            GridCell(
                                name=names[slot] if slot < len(names) else "",
                                status=status,
                                in_period=True,
                            )
                        )
                    group.rows.append(row)
            week.groups.append(group)
        model.weeks.append(week)
        cursor += timedelta(days=7)
    return model


# Renderer — .xlsx (the owner's weekly wall planner)


@dataclass(frozen=True)
class SheetWords:
    """What the xlsx and the pdf print besides names and times."""
    title: str
    time: str
    weekdays: list[str]
    legend: tuple[str, str, str, str]  # green, orange, red, grey
    nothing: str
    date: str = "%d/%m/%Y"


SHEET_WORDS = {
    "de": SheetWords("Dienstplan", "Uhrzeit", GERMAN_WEEKDAYS,
                     ("Grün = Bedarf gedeckt", "Orange = Bedarf nicht gedeckt", "Rot = kein Bedarf", "Grau = außerhalb des Zeitraums"),
                     "Kein Dienstplan vorhanden.", "%d.%m.%Y"),
    "en": SheetWords("Schedule", "Time", ENGLISH_WEEKDAYS,
                     ("Green = fully staffed", "Orange = not fully staffed", "Red = nobody needed", "Grey = outside the period"),
                     "There is no schedule.", "%Y-%m-%d"),  # 03/04 would be read differently in the UK and the US
    "fr": SheetWords("Planning", "Horaire", ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"],
                     ("Vert = effectif complet", "Orange = effectif incomplet", "Rouge = aucun besoin", "Gris = hors période"),
                     "Aucun planning."),
    "es": SheetWords("Horario", "Hora", ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"],
                     ("Verde = cubierto", "Naranja = no cubierto", "Rojo = sin necesidad", "Gris = fuera del periodo"),
                     "No hay horario."),
}


def build_schedule_workbook(period: Any, language: str = "de") -> bytes:
    text = SHEET_WORDS[language]
    model = build_grid_model(period)

    wb = Workbook()
    ws = wb.active
    ws.title = text.title
    ws.column_dimensions[get_column_letter(_LABEL_COL)].width = 17
    for col in _DAY_COLS:
        ws.column_dimensions[get_column_letter(col)].width = 16

    row = 1

    def header_cell(r: int, c: int, value: Any) -> None:
        cell = ws.cell(r, c, value)
        cell.font = _BOLD
        cell.alignment = _CENTER
        cell.border = _BORDER

    for week in model.weeks:
        header_cell(row, _LABEL_COL, week.iso_week)
        for i, day in enumerate(week.dates):
            header_cell(row, _DAY_COLS[i], day.strftime(text.date))
        row += 1

        header_cell(row, _LABEL_COL, text.time)
        for i in range(7):
            header_cell(row, _DAY_COLS[i], text.weekdays[i])
        row += 1

        for group in week.groups:
            if model.show_group_labels:
                jc = ws.cell(row, _LABEL_COL, group.label)
                jc.font = _BOLD
                jc.alignment = _LEFT
                jc.fill = _JOB_FILL
                jc.border = _BORDER
                for i in range(7):
                    c = ws.cell(row, _DAY_COLS[i])
                    c.fill = _JOB_FILL
                    c.border = _BORDER
                row += 1

            for grid_row in group.rows:
                label = ws.cell(row, _LABEL_COL, grid_row.label if grid_row.show_label else "")
                label.font = _FONT
                label.alignment = _LEFT
                label.border = _BORDER
                for i, cell_model in enumerate(grid_row.cells):
                    cell = ws.cell(row, _DAY_COLS[i])
                    cell.font = _FONT
                    cell.alignment = _LEFT
                    cell.border = _BORDER
                    cell.fill = _STATUS_FILL.get(cell_model.status, _RED)
                    if cell_model.name:
                        cell.value = cell_model.name
                row += 1
        row += 1  # spacer between weeks

    ws.freeze_panes = "B1"
    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


# Renderer — .pdf (the print twin of the .xlsx grid)

_PDF_STATUS_HEX = {"met": _GREEN_HEX, "unmet": _ORANGE_HEX, "none": _RED_HEX, "outside": _OUTSIDE_HEX}


def build_schedule_pdf(period: Any, language: str = "de") -> bytes:
    """The weekly grid, A4 landscape, ready to print or pin up."""
    # Imported lazily: reportlab is only needed for this one format, and the
    # rest of the export family must keep working if it is ever unavailable.
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    text = SHEET_WORDS[language]
    model = build_grid_model(period)

    page_size = landscape(A4)
    margin = 10 * mm
    usable = page_size[0] - 2 * margin
    label_width = 22 * mm
    day_width = (usable - label_width) / 7.0

    name_style = ParagraphStyle(
        "cell", fontName="Helvetica", fontSize=7, leading=8.4, alignment=TA_LEFT
    )
    title_style = ParagraphStyle(
        "title", fontName="Helvetica-Bold", fontSize=14, leading=17, spaceAfter=2
    )
    sub_style = ParagraphStyle("sub", fontName="Helvetica", fontSize=8.5, leading=11, spaceAfter=6)

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=page_size,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
        title=text.title,
        author="Scheduling",
    )

    story: list[Any] = []
    span = ""
    if model.start_date and model.end_date:
        span = f"{model.start_date.strftime(text.date)} – {model.end_date.strftime(text.date)}"
    story.append(Paragraph(text.title, title_style))
    story.append(
        Paragraph(
            (f"{span} &nbsp;·&nbsp; " if span else "")
            + " &nbsp;·&nbsp; ".join(text.legend),
            sub_style,
        )
    )

    for week_index, week in enumerate(model.weeks):
        data: list[list[Any]] = []
        style: list[tuple] = [
            ("GRID", (0, 0), (-1, -1), 0.4, colors.black),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("ALIGN", (0, 0), (-1, 1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 1.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ]

        data.append([str(week.iso_week)] + [d.strftime(text.date) for d in week.dates])
        data.append([text.time] + text.weekdays)

        for group in week.groups:
            if model.show_group_labels:
                r = len(data)
                data.append([group.label] + [""] * 7)
                style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#" + _JOB_HEX)))
                style.append(("FONTNAME", (0, r), (0, r), "Helvetica-Bold"))
                # The job name gets the whole row: a long one ("Kellner
                # Frühschicht") would otherwise spill out of the time column.
                style.append(("SPAN", (0, r), (-1, r)))
            for grid_row in group.rows:
                r = len(data)
                cells: list[Any] = [grid_row.label if grid_row.show_label else ""]
                for col, cell_model in enumerate(grid_row.cells):
                    cells.append(
                        Paragraph(_pdf_escape(cell_model.name), name_style)
                        if cell_model.name
                        else ""
                    )
                    style.append(
                        (
                            "BACKGROUND",
                            (col + 1, r),
                            (col + 1, r),
                            colors.HexColor("#" + _PDF_STATUS_HEX.get(cell_model.status, _RED_HEX)),
                        )
                    )
                data.append(cells)

        table = Table(
            data,
            colWidths=[label_width] + [day_width] * 7,
            repeatRows=2,
        )
        table.setStyle(TableStyle(style))
        # One week per page-chunk: a week split mid-block left its continuation
        # rows on the next page with no time label and no job above them. A
        # week taller than a whole page still splits (KeepTogether falls back),
        # and repeatRows keeps the date + weekday header on every page.
        story.append(KeepTogether([table]))
        if week_index < len(model.weeks) - 1:
            story.append(Spacer(1, 5 * mm))

    if not story:
        story.append(Paragraph(text.nothing, sub_style))
    doc.build(story)
    return buffer.getvalue()


def _pdf_escape(text: str) -> str:
    """Escape the three characters reportlab's mini-markup treats specially."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# Renderer — .csv (one row per shift; Excel / Google Sheets / payroll)

CSV_HEADER = ["date", "weekday", "start", "end", "hours", "employee", "job"]


def build_schedule_csv(period: Any, _language: str = "") -> bytes:
    """The flat shift list as CSV."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, delimiter=",", lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(CSV_HEADER)
    for row in build_shift_rows(period):
        writer.writerow(
            [
                pd.iso_date(row.date),
                ENGLISH_WEEKDAYS[row.date.weekday()],
                row.start,
                row.end,
                f"{row.hours:g}",
                row.person,
                row.position,
            ]
        )
    return b"\xef\xbb\xbf" + out.getvalue().encode("utf-8")


# Renderer — .ics (iCalendar: one VEVENT per shift)


def _ics_escape(value: str) -> str:
    """RFC 5545 §3.3.11 TEXT escaping."""
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
        .replace("\r", "\\n")
    )


def _ics_fold(line: str) -> str:
    """RFC 5545 §3.1 content-line folding: 75 OCTETS max, continuations start
    with one space. Folding must count bytes, not characters, or a line full of
    umlauts silently exceeds the limit."""
    raw = line.encode("utf-8")
    if len(raw) <= 75:
        return line
    chunks: list[bytes] = []
    start = 0
    limit = 75
    while start < len(raw):
        end = min(start + limit, len(raw))
        # Never split a multi-byte UTF-8 sequence.
        while end > start and end < len(raw) and (raw[end] & 0xC0) == 0x80:
            end -= 1
        chunks.append(raw[start:end])
        start = end
        limit = 74  # continuation lines carry a leading space
    return "\r\n ".join(chunk.decode("utf-8") for chunk in chunks)


def _ics_uid_part(value: str) -> str:
    """A conservative, stable slug for the UID (ASCII word characters only)."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in value).strip("-")
    return slug or "x"


def build_schedule_ics(period: Any, _language: str = "") -> bytes:
    """The published timetable as an iCalendar file — one VEVENT per shift."""
    period_id = _ics_uid_part(str(getattr(period, "id", "") or "period"))
    stamp = "19700101T000000Z"  # stable DTSTAMP: two exports of one schedule
    # must be byte-identical (a changing timestamp would make every re-import
    # look like an edit and defeat the stable-UID de-duplication above).

    lines: list[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Scheduling//Shift Plan//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_ics_escape(str(getattr(period, 'name', '') or 'Schedule'))}",
    ]
    for index, row in enumerate(build_shift_rows(period), start=1):
        start_real = _min_to_time(row.start_min % (24 * 60)).replace(":", "")
        start_dt = f"{pd.iso_date(row.start_date).replace('-', '')}T{start_real}00"
        end_real_minutes = row.end_min % (24 * 60)
        end_dt = (
            f"{pd.iso_date(row.end_date).replace('-', '')}"
            f"T{end_real_minutes // 60:02d}{end_real_minutes % 60:02d}00"
        )
        summary = f"{row.person} — {row.position}" if row.position else row.person
        uid = (
            f"{period_id}-{row.day_index}-{_ics_uid_part(row.person)}"
            f"-{row.start.replace(':', '')}-{_ics_uid_part(row.position)}-{index}"
            "@scheduling"
        )
        lines += [
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{stamp}",
            f"DTSTART:{start_dt}",
            f"DTEND:{end_dt}",
            f"SUMMARY:{_ics_escape(summary)}",
            f"DESCRIPTION:{_ics_escape(f'{_shift_label(row.start_min, row.end_min)} ({row.hours:g} h)')}",
        ]
        if row.position:
            lines.append(f"CATEGORIES:{_ics_escape(row.position)}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return ("\r\n".join(_ics_fold(line) for line in lines) + "\r\n").encode("utf-8")


EXPORT_FILENAME_LANGUAGES = ("en", "de", "fr", "es")

_FILE_TITLE = {"en": "Schedule", "de": "Dienstplan", "fr": "Planning", "es": "Horario"}
_MONTHS_LONG = {
    "en": ["January", "February", "March", "April", "May", "June", "July",
           "August", "September", "October", "November", "December"],
    "de": GERMAN_MONTHS,
    "fr": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
           "août", "septembre", "octobre", "novembre", "décembre"],
    "es": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
           "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
}
_MONTHS_SHORT = {
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "fr": ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.",
           "oct.", "nov.", "déc."],
    "es": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic"],
}
_AUTO_NAME_MONTHS = _MONTHS_SHORT["en"]


def _normalize_export_language(value: Any) -> str:
    text = str(value or "").strip().lower()[:2]
    return text if text in EXPORT_FILENAME_LANGUAGES else "en"


def _auto_period_name(start: date_cls, end: date_cls) -> str:
    start_label = f"{_AUTO_NAME_MONTHS[start.month - 1]} {start.day}"
    if (start.year, start.month) == (end.year, end.month):
        return start_label if start.day == end.day else f"{start_label}–{end.day}"
    return f"{start_label} – {_AUTO_NAME_MONTHS[end.month - 1]} {end.day}"


def _format_export_range(start: date_cls, end: date_cls, lang: str) -> str:
    """The covered dates, the way a person writes them in that language."""
    full_month = (
        start.day == 1
        and (start.year, start.month) == (end.year, end.month)
        and (end + timedelta(days=1)).month != end.month
    )
    if full_month:
        return f"{_MONTHS_LONG[lang][start.month - 1]} {start.year}"
    same_year = start.year == end.year
    same_month = same_year and start.month == end.month
    if lang == "de":
        if start == end:
            return f"{start:%d.%m.%Y}"
        if same_month:
            return f"{start:%d}.–{end:%d.%m.%Y}"
        if same_year:
            return f"{start:%d.%m.}–{end:%d.%m.%Y}"
        return f"{start:%d.%m.%Y}–{end:%d.%m.%Y}"
    if lang == "en":
        s_mon, e_mon = _MONTHS_SHORT["en"][start.month - 1], _MONTHS_SHORT["en"][end.month - 1]
        if start == end:
            return f"{s_mon} {start.day}, {start.year}"
        if same_month:
            return f"{s_mon} {start.day}–{end.day}, {end.year}"
        if same_year:
            return f"{s_mon} {start.day} – {e_mon} {end.day}, {end.year}"
        return f"{s_mon} {start.day}, {start.year} – {e_mon} {end.day}, {end.year}"
    # fr / es: day before month, lower-case month abbreviations.
    s_mon, e_mon = _MONTHS_SHORT[lang][start.month - 1], _MONTHS_SHORT[lang][end.month - 1]
    if start == end:
        return f"{start.day} {s_mon} {start.year}"
    if same_month:
        return f"{start.day}–{end.day} {e_mon} {end.year}"
    if same_year:
        return f"{start.day} {s_mon} – {end.day} {e_mon} {end.year}"
    return f"{start.day} {s_mon} {start.year} – {end.day} {e_mon} {end.year}"


_FILENAME_FORBIDDEN = set('<>:"/\\|?*')


def _clean_filename_part(text: str, limit: int = 60) -> str:
    """Keep a name safe on Windows, macOS and Linux: no path separators or the
    characters Windows forbids, no control characters, collapsed whitespace,
    no trailing dot/space (Windows strips those and the extension breaks)."""
    kept = "".join(" " if (ch in _FILENAME_FORBIDDEN or ord(ch) < 32) else ch for ch in text)
    kept = " ".join(kept.split())
    return kept[:limit].rstrip(" .")


def export_filename(period: Any, format_key: str, lang: Any = "en") -> str:
    lang = _normalize_export_language(lang)
    fmt = EXPORT_FORMATS[format_key]
    start, end = pd.period_start_date(period), pd.period_end_date(period)
    dates = _format_export_range(start, end, lang)
    custom = (getattr(period, "name", "") or "").strip()
    if custom and custom != _auto_period_name(start, end):
        custom = _clean_filename_part(custom)
    else:
        custom = ""
    stem = f"{_FILE_TITLE[lang]} {custom} ({dates})" if custom else f"{_FILE_TITLE[lang]} {dates}"
    return f"{_clean_filename_part(stem, limit=120)}.{fmt.extension}"


@dataclass(frozen=True)
class ExportFormat:
    key: str
    extension: str
    media_type: str
    build: Any  # (period, language of the xlsx and pdf) -> bytes


EXPORT_FORMATS: dict[str, ExportFormat] = {
    "xlsx": ExportFormat(
        "xlsx",
        "xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        build_schedule_workbook,
    ),
    "pdf": ExportFormat("pdf", "pdf", "application/pdf", build_schedule_pdf),
    "csv": ExportFormat("csv", "csv", "text/csv; charset=utf-8", build_schedule_csv),
    "ics": ExportFormat("ics", "ics", "text/calendar; charset=utf-8", build_schedule_ics),
}


def resolve_export_format(value: Any) -> ExportFormat | None:
    """Look up a requested format key, case- and dot-insensitively."""
    if not isinstance(value, str):
        return None
    key = value.strip().lower().lstrip(".")
    aliases = {"excel": "xlsx", "xls": "xlsx", "spreadsheet": "xlsx", "ical": "ics", "icalendar": "ics"}
    key = aliases.get(key, key)
    return EXPORT_FORMATS.get(key)
