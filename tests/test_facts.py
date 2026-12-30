"""What the owner types: what is refused, what is asked, how it is shown."""
from __future__ import annotations

import json

import pytest
from helpers import CAFE


@pytest.mark.parametrize(("facts", "said"), [
    ({"staff": []}, "unknown part"),
    ({"period": {"start": "2027-01-01", "end": "2027-03-01"}}, "34 days"),
    ({"people": [{"name": "Anna", "week": {"Mon-Fri": "08:00-12:00", "Mon": "16:00-20:00"}}]}, "two entries"),
    ({"people": [{"name": "Anna", "phone": "1"}]}, "unknown part"),
    ({"jobs": [{"name": "Bar", "need": [{"days": "Mon", "people": 1}]}]}, "no times"),
    ({"jobs": [{"name": "Bar", "need": [{"days": "Mon", "from": "08:00", "to": "12:00", "people": 3, "max": 2}]}]}, "less than"),
    ({"jobs": [{"name": "Bar", "who": ["Nobody"]}]}, "Nobody"),
    ({"rules": {"lunch": 1}}, "unknown part"),
    ({"remove": {"people": ["Nobody"]}}, "Nobody"),
])
def test_wrong_facts_are_refused_and_change_nothing(parts, facts, said):
    _handover, project, words = parts
    before = project.merge(project.empty(), CAFE)
    copy = json.dumps(before)
    with pytest.raises(words.InputError, match=said):
        project.merge(before, facts)
    assert json.dumps(before) == copy


def test_missing_times_are_asked_and_never_assumed(parts):
    _handover, project, _words = parts
    known = project.merge(project.empty(), {**CAFE, "people": [*CAFE["people"], {"name": "Emil"}]})
    assert [q for q in project.missing(known) if "Emil" in q]
    everybody = project.merge(known, {"people": [{"name": "*", "week": "always"}]})
    assert project.missing(everybody) == []


def test_a_renamed_person_keeps_shifts_and_jobs(parts):
    _handover, project, _words = parts
    known = project.merge(project.empty(), CAFE)
    known["schedule"] = {**known["period"], "inputs": "x", "shifts": [
        {"date": "2027-01-04", "person": "Ben", "job": "Bar", "from": "10:00", "to": "16:00"}]}
    new = project.merge(known, {"rename": {"people": {"Ben": "Benno"}, "jobs": {"Bar": "Theke"}}})
    assert new["schedule"]["shifts"][0]["person"] == "Benno" and new["schedule"]["shifts"][0]["job"] == "Theke"
    assert next(j for j in new["jobs"] if j["name"] == "Theke")["who"] == ["Benno", "Cleo"]


def test_needs_that_look_like_shifts_are_asked_about(parts):
    _handover, pj, _words = parts
    shifts = [{"days": "daily", "from": "09:00", "to": "15:00", "people": 2}, {"days": "daily", "from": "15:00", "to": "22:00", "people": 2}]

    def said(need: list, rules: dict) -> bool:
        return "FIXED SHIFTS?" in pj.overview(pj.merge(pj.empty(), {"jobs": [{"name": "Service", "need": need}], "rules": rules}))

    assert said(shifts, {})
    assert not said(shifts, {"shifts_follow_need": True}) and not said(shifts, {"shifts_follow_need": False})
    assert not said([{"days": "daily", "from": "09:00", "to": "22:00", "people": 1}, {"days": "daily", "from": "14:00", "to": "20:00", "people": 1}], {})


def test_a_whole_day_until_close_does_not_look_like_six_hours(parts):
    from shiftskill import words
    said = words.spoken("00:00-30:00")
    assert said.startswith("00:00-30:00") and "06:00 the next morning" in said
    assert words.span_of(said.split(" ")[0]) == (0, 1800)
    assert (words.spoken("22:00-30:00"), words.spoken("00:00-24:00")) == ("22:00-06:00", "all day")
