"""Reading an owner's file, and where the skill puts its own."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from helpers import project_in, run


def test_notes_about_a_file_name_only_commands_of_the_skill(parts):
    from shiftskill import reading

    note = ("After the import store what one of them clearly changes with set_availability. apply_import keeps them, "
            "call import_spreadsheet again, look at it with read_spreadsheet, then create_job")
    said = reading._for_the_skill(note)
    assert said.startswith("After `take` store what one of them clearly changes with `set`.")
    assert "_" not in said


def test_temporary_files_stay_in_the_owners_folder(skill, tmp_path):
    code = (f"import sys; sys.path.insert(0, {str(skill / 'scripts')!r}); import schedule, tempfile; "
            "schedule._stay_in_this_folder(); print(tempfile.gettempdir())")
    said = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.strip()
    assert Path(said) == (tmp_path / ".shift-schedule" / "temp").resolve()


def test_the_program_copies_what_stands_in_a_file(skill, tmp_path):
    (tmp_path / "times.csv").write_text("Name;04.01.2027;05.01.2027\nAnna;F;S\nBen;-;F\n", encoding="utf-8")
    question = run(skill, tmp_path, "read --as-availability times.csv")[0]
    assert question[0] == 3
    asked = list((tmp_path / ".shift-schedule" / "questions").glob("*.question.txt"))
    assert len(asked) == 1 and "Anna" in asked[0].read_text(encoding="utf-8")
    asked[0].with_name(asked[0].name.replace(".question.txt", ".answer.json")).write_text(json.dumps({
        "entity": "availability", "notes": "", "layout": "people_in_rows", "name_row": None, "name_col": 0,
        "people": [{"name": "Anna", "col": None, "row": 1}, {"name": "Ben", "col": None, "row": 2}],
        "days": {"kind": "date", "col": None, "row": 0, "labels": []},
        "hours_row": None, "hours_col": None, "shifts_row": None, "shifts_col": None, "shifts_period": None, "level_row": None, "level_col": None,
        "vocabulary": {"F": {"start": "06:00", "end": "14:00"}, "S": {"start": "14:00", "end": "22:00"}, "-": None}, "level_values": {}}), encoding="utf-8")
    # The second question, what kind of file it is, comes only when the first is answered.
    assert run(skill, tmp_path, "read --as-availability times.csv")[0][0] == 3
    second = next(p for p in asked[0].parent.glob("*.question.txt") if p != asked[0])
    second.with_name(second.name.replace(".question.txt", ".answer.json")).write_text(json.dumps({
        "kind": "availability", "title": None, "day": "row 1", "person": "col A", "shift": "cell", "job": None, "start": None, "end": None,
        "month": "2027-01", "codes": {"F": {"from": "06:00", "to": "14:00", "name": ""}, "S": {"from": "14:00", "to": "22:00", "name": ""}, "-": "off"},
        "not_people": []}), encoding="utf-8")
    # A file that was read and forgotten must not end in a schedule without its people.
    said = run(skill, tmp_path, "read --as-availability times.csv", "solve", "solve")
    assert said[1][0] == 2 and "were not stored" in said[1][1] and 'take "times.csv" --people --as-availability' in said[1][1]
    assert "were not stored" not in said[2][1]  # said once, the owner may not want the file
    said = run(skill, tmp_path, "read --as-availability times.csv", "take --people --as-availability times.csv", "solve")
    assert "nothing is stored yet" in said[0][1] and "were not stored" not in said[2][1]
    assert said[0][0] == 0 and "3 of 4" in said[0][1], said[0][1]
    for word in ("read_spreadsheet", "apply_import", "run_solve", "set_availability"):
        assert word not in said[0][1]
    people = {p["name"]: p["dates"] for p in project_in(tmp_path)["people"]}
    assert people["Anna"] == {"2027-01-04": "06:00-14:00", "2027-01-05": "14:00-22:00"}
    assert people["Ben"]["2027-01-05"] == "06:00-14:00"
