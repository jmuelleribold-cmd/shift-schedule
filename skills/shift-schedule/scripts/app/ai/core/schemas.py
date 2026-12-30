"""The shape of an answer about a table's columns."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# The SPREADSHEET IMPORT column-mapper's reply schema. Given only a
# spreadsheet's header row + a few sample rows (never the whole file), it says
# WHAT the sheet is a list of and WHICH column feeds each field. A deterministic
# pass then extracts every row using this mapping.
class ImportMapInput(BaseModel):
    """The column-mapping for an attached spreadsheet."""

    entity: Literal["people", "jobs", "availability", "unknown"] = Field(
        ...,
        description=(
            "What the spreadsheet is a list of: 'people' = employees/staff (one row per "
            "person, with a name column); 'jobs' = positions/roles to staff; 'availability' "
            "= a grid of who can work which days/times; 'unknown' if it is none of these or "
            "you cannot tell."
        ),
    )
    column_mapping: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "ONLY for entity 'people'. Map each field to the EXACT header text of the column "
            "that feeds it: 'name' (required — the person's name / full name), 'target_hours' "
            "(their weekly or period target working hours, if such a column exists), "
            "'qualification_level' (their skill / seniority / supervision level, if such a "
            "column exists). Include a key ONLY when a matching column truly exists — omit "
            "'target_hours' / 'qualification_level' when the sheet has no such column. Copy the "
            "header text verbatim so it can be matched back to the column. Leave empty for "
            "non-people sheets."
        ),
    )
    qualification_value_map: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "If a level/skill column exists, map each DISTINCT value you see in it to one of "
            "'beginner' / 'neutral' / 'expert' (e.g. {'Junior':'beginner', 'Senior':'expert', "
            "'Trainee':'beginner'}). Works for any language or wording. Empty if there is no "
            "level column."
        ),
    )
    day_columns: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "ONLY for entity 'availability' (a grid of who works which weekdays). Also fill "
            "`column_mapping.name` with the header text of the name column. Then map each "
            "weekday to the EXACT header text of its column, using the lowercase 3-letter keys "
            "'mon','tue','wed','thu','fri','sat','sun'. Match weekday headers in ANY language or "
            "abbreviation: Monday/Mon/Mo/Montag/Lundi/Lun all mean 'mon'. Include only the "
            "weekdays that have a column. Leave empty for non-availability sheets. (The cells "
            "themselves — e.g. '9-17', a checkmark, or 'off' — are parsed automatically; you "
            "only identify which column is which day.)"
        ),
    )
