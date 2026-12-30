"""Whole schedules, from the facts to the finished plan."""
from __future__ import annotations

import openpyxl
import pytest
from helpers import CAFE, broken_facts, needs_engine, project_in, run, span


@needs_engine
def test_a_schedule_a_small_change_and_the_next_week(skill, tmp_path):
    said = run(skill, tmp_path, CAFE, "solve", "export xlsx pdf csv ics")
    assert said[1][1].startswith("SOLVED"), said[1][1]
    first = project_in(tmp_path)
    assert broken_facts(first) == []
    assert len([p for p in tmp_path.iterdir() if p.suffix in (".xlsx", ".pdf", ".csv", ".ics")]) == 4

    shift = next(s for s in first["schedule"]["shifts"] if s["job"] == "Service")
    said = run(skill, tmp_path, {"people": [{"name": shift["person"], "dates": {shift["date"]: "off"}}]}, "export", "solve", "solve")
    assert "NOT DONE" in said[1][1]  # an outdated schedule is not handed out
    assert said[2][1].startswith("CHANGED"), said[2][1]
    assert "up to date" in said[3][1]
    second = project_in(tmp_path)
    assert broken_facts(second) == []
    as_set = [{tuple(s.values()) for s in made["schedule"]["shifts"]} for made in (first, second)]
    assert len(as_set[0] ^ as_set[1]) <= 6

    said = run(skill, tmp_path, {"period": {"start": "2027-01-11", "end": "2027-01-17"}}, "solve")
    third = project_in(tmp_path)
    assert said[1][1].startswith("SOLVED") and broken_facts(third) == []
    assert third["earlier"][0]["shifts"] == second["schedule"]["shifts"]


@needs_engine
def test_an_impossible_wish_saves_nothing_until_the_owner_chooses(skill, tmp_path):
    alone = {**CAFE, "people": [CAFE["people"][1], {**CAFE["people"][2], "week": {"Mon": "08:00-16:00"}}]}
    said = run(skill, tmp_path, alone, "solve")
    code, text = said[1]
    assert code == 4 and text.startswith("NO SCHEDULE KEEPS EVERY RULE") and "tried out" in text
    assert project_in(tmp_path)["schedule"] is None
    name = text.split("POSSIBLE SCHEDULES")[1].split("[")[1].split("]")[0]
    said = run(skill, tmp_path, "choose nonsense", f"choose {name}")
    assert said[0][0] == 1 and said[1][0] == 0
    chosen = project_in(tmp_path)
    assert chosen["schedule"]["gives_up"]
    if set(chosen["schedule"]["gives_up"]) == {"demand"}:
        assert broken_facts(chosen, open_is_fine=True) == []


@pytest.mark.parametrize("engine", [pytest.param("rapid", marks=needs_engine), "scip"])
def test_weekly_hours_use_real_mondays_and_account_for_nights(skill, tmp_path, monkeypatch, engine):
    monkeypatch.setenv("SCHEDULING_SOLVER_ENGINE", engine)
    # Days 5 and 6 straddle Monday. The Sunday night belongs wholly to Sunday.
    # Sam alone can work Monday, so Lee must take Tuesday despite spare period hours.
    facts = {"period": {"start": "2027-02-03", "end": "2027-02-23"},
             "jobs": [{"name": "Desk", "need": [
                 {"days": "Sun", "from": "22:00", "to": "06:00", "people": 1},
                 {"days": "Mon,Tue", "from": "18:00", "to": "02:00", "people": 1}],
                 "dates": {day: "closed" for day in ("2027-02-14", "2027-02-15", "2027-02-16",
                                                     "2027-02-21", "2027-02-22", "2027-02-23")}}],
             "rules": {"shifts_follow_need": True},
             "people": [{"name": "Sam", "week": "always", "hours": 8},
                        {"name": "Lee", "week": {"Tue": "18:00-02:00"}, "hours": 8}]}
    code, text = run(skill, tmp_path, facts, "solve")[1]
    assert code == 0 and text.startswith("SOLVED"), text
    chosen = project_in(tmp_path)
    assert broken_facts(chosen) == [] and chosen["schedule"]["gives_up"] == {}
    worked = {(x["person"], x["date"]) for x in chosen["schedule"]["shifts"]}
    assert {("Sam", "2027-02-07"), ("Sam", "2027-02-08"), ("Lee", "2027-02-09")} <= worked


@pytest.mark.parametrize("engine", [pytest.param("rapid", marks=needs_engine), "scip"])
def test_weekly_overage_requires_consent_but_period_hours_do_not(skill, tmp_path, monkeypatch, engine):
    monkeypatch.setenv("SCHEDULING_SOLVER_ENGINE", engine)
    # A Wednesday start places days 6 and 7 together in the second calendar week.
    # Both shifts fit the 16-hour period budget but only one fits an 8-hour week.
    facts = {"period": {"start": "2027-02-03", "end": "2027-02-16"},
             "jobs": [{"name": "Desk", "need": [{"days": "Mon,Tue", "from": "08:00", "to": "16:00", "people": 1}],
                       "dates": {"2027-02-15": "closed", "2027-02-16": "closed"}}],
             "rules": {"shifts_follow_need": True},
             "people": [{"name": "Sam", "week": "always", "hours": 8}]}
    code, text = run(skill, tmp_path, facts, "solve")[1]
    assert code == 4 and "Sam 16 instead of 8 hours in the week of 2027-02-08" in text
    assert project_in(tmp_path)["schedule"] is None
    option = text.split("POSSIBLE SCHEDULES")[1].split("[")[1].split("]")[0]
    assert run(skill, tmp_path, f"choose {option}")[0][0] == 0
    assert project_in(tmp_path)["schedule"]["gives_up"] == {"weekly_hours": 1}
    # A later change starts from that schedule; the accepted week must neither stop it nor pass unseen.
    code, text = run(skill, tmp_path, {"people": [{"name": "Kim", "week": "always", "hours": 8, "dates": {"2027-02-09": "off"}},
                                                  {"name": "Sam", "dates": {"2027-02-08": "off"}}]}, "solve")[1]
    assert code == 0 and "WEEKLY HOURS" not in text, text
    assert broken_facts(project_in(tmp_path)) == []
    run(skill, tmp_path, {"remove": {"people": ["Kim"]}, "people": [{"name": "Sam", "dates": {"2027-02-08": None}}]})

    period = {"rules": {"hours_per": "period"}, "people": [{"name": "Sam", "hours": 16}]}
    assert run(skill, tmp_path, period, "solve --new")[1][0] == 0
    assert project_in(tmp_path)["schedule"]["gives_up"] == {}


@needs_engine
def test_weekly_hours_hold_in_every_single_week(skill, tmp_path):
    """38 hours a week were 76 in two weeks for the solver: Kim, away in the second, got 48 in the first."""
    early, late, night = ({"days": "daily", "from": a, "to": b, "people": n} for a, b, n in
                          (("06:00", "14:00", 2), ("14:00", "22:00", 1), ("22:00", "06:00", 1)))
    facts = {"title": "Ward", "language": "en", "period": {"start": "2027-02-01", "end": "2027-02-14"},
             "jobs": [{"name": "Ward", "need": [early, late, night]}], "rules": {"days_in_a_row": 5, "shifts_follow_need": True},
             "people": [{"name": n, "hours": 38, "week": "always"} for n in ("Kim", "Lee", "Max", "Nora", "Pat", "Quin", "Rae")]
             + [{"name": "Olu", "hours": 38, "week": {"daily": "06:00-22:00"}}]}
    facts["people"][0]["dates"] = {"2027-02-08..2027-02-14": "off"}
    said = run(skill, tmp_path, facts, "solve", "export")
    assert said[1][1].startswith("SOLVED") and "on average" not in said[1][1]
    assert broken_facts(project_in(tmp_path)) == []
    sheet = openpyxl.load_workbook(next(tmp_path.glob("Schedule*.xlsx"))).active
    assert sheet.title == "Schedule" and [c.value for c in sheet[2]][:2] == ["Time", "Monday"]
    # Somebody falls ill: the replacement must not get too much in that week either.
    ill = next(x for x in project_in(tmp_path)["schedule"]["shifts"] if x["date"] == "2027-02-04")
    said = run(skill, tmp_path, {"people": [{"name": ill["person"], "dates": {"2027-02-04": "off", "2027-02-06": "off"}}]}, "solve")
    assert said[1][1].startswith(("CHANGED", "SOLVED")) and "on average" not in said[1][1], said[1][1]
    assert broken_facts(project_in(tmp_path)) == []


@needs_engine
def test_an_impossible_day_is_named_with_its_date(skill, tmp_path):
    facts = {"period": {"start": "2027-01-04", "end": "2027-01-10"},
             "jobs": [{"name": "Service", "need": [{"days": "Tue-Sun", "from": "09:00", "to": "18:00", "people": 2}]}],
             "people": [{"name": n, "week": "always"} for n in ("Tom", "Jonas")]
             + [{"name": n, "week": {"Tue": "00:00-24:00", "Thu-Sun": "00:00-24:00"}} for n in ("Lena", "Sara", "Mia")]}
    text = run(skill, tmp_path, facts, "solve")[1][1]
    assert "- 2027-01-06: 18 hours of work" in text and "Tom, Jonas" in text and "shifts of up to 9 hours" in text
    assert "demand_cap" not in text and " d3 " not in text


@needs_engine
def test_nights_fixed_shifts_shared_needs_and_ratios(skill, tmp_path):
    facts = {
        "period": {"start": "2027-01-04", "end": "2027-01-10"},
        "jobs": [{"name": "Ward", "need": [{"days": "daily", "from": "06:00", "to": "14:00", "people": 1}, {"days": "daily", "from": "14:00", "to": "22:00", "people": 1},
                                           {"days": "daily", "from": "22:00", "to": "06:00", "people": 1}]},
                 {"name": "Desk", "need": [{"days": "Mon-Fri", "from": "08:00", "to": "12:00", "people": 1}], "dates": {"2027-01-06": "closed"}},
                 {"name": "Kitchen", "need": [{"days": "Mon-Fri", "from": "08:00", "to": "12:00", "people": 0, "max": 3}]}],
        "people": [{"name": f"P{n}", "hours": 40, "week": "always"} for n in range(9)],
        "rules": {"shifts_follow_need": True, "days_in_a_row": 5},
        "fixed": [{"person": "P3", "date": "2027-01-05", "from": "22:00", "to": "06:00", "job": "Ward"}],
        "ratios": [{"left": "Kitchen", "op": ">=", "right": "Desk"}],
    }
    said = run(skill, tmp_path, facts, "solve")
    assert said[1][1].startswith("SOLVED"), said[1][1]
    made = project_in(tmp_path)
    assert broken_facts(made) == []
    shifts = made["schedule"]["shifts"]
    assert any(s["person"] == "P3" and s["date"] == "2027-01-05" and span(s["from"], s["to"]) == (22 * 60, 30 * 60) for s in shifts)
    assert not [s for s in shifts if s["job"] == "Desk" and s["date"] == "2027-01-06"]
    # Nobody has to be in the kitchen, except that it never has fewer people than the desk.
    assert {s["date"] for s in shifts if s["job"] == "Kitchen"} >= {"2027-01-04", "2027-01-05", "2027-01-07", "2027-01-08"}

    # A change keeps the named shifts too, and the texts and tables speak of jobs as the owner does.
    nurse = next(s for s in shifts if s["job"] == "Ward" and s["person"] != "P3")
    said = run(skill, tmp_path, {"people": [{"name": nurse["person"], "dates": {nurse["date"]: "off"}}]}, "solve", "export csv")
    assert said[1][1].startswith("CHANGED") and "Ward 06:00" not in said[1][1], said[1][1]
    assert broken_facts(project_in(tmp_path)) == []
    assert "Ward 06:00" not in next(tmp_path.glob("*.csv")).read_text(encoding="utf-8-sig")

    said = run(skill, tmp_path, {"shared": [{"name": "Floor", "jobs": ["Desk", "Kitchen"], "need": [{"days": "Mon,Tue", "from": "08:00", "to": "12:00", "people": 3}]}]},
               "solve")
    assert said[1][0] == 0, said[1][1]
    assert broken_facts(project_in(tmp_path)) == []


@needs_engine
def test_work_is_shared_out_when_there_are_many_people(skill, tmp_path, monkeypatch):
    # Also where a CI job switches everything to SCIP: that needs more than four minutes for 18 people.
    monkeypatch.setenv("SCHEDULING_SOLVER_ENGINE", "rapid")
    many = {"period": {"start": "2027-01-04", "end": "2027-01-10"},
            "jobs": [{"name": "Shop", "need": [{"days": "Mon-Sat", "from": "08:00", "to": "20:00", "people": 3}]}],
            "people": [{"name": f"P{n}", "week": {"Mon-Sat": "08:00-20:00"}} for n in range(18)]}
    said = run(skill, tmp_path, many, "solve")
    assert said[1][1].startswith("SOLVED"), said[1][1]
    made = project_in(tmp_path)
    assert broken_facts(made) == []
    hours = {f"P{n}": 0.0 for n in range(18)}
    for shift in made["schedule"]["shifts"]:
        start, end = span(shift["from"], shift["to"])
        hours[shift["person"]] += (end - start) / 60
    assert sum(hours.values()) == 216  # exactly what is needed
    assert max(hours.values()) <= 1.5 * 12  # 12 hours each would be perfectly even


@needs_engine
def test_a_week_without_its_sunday_is_a_whole_working_week(skill, tmp_path):
    """Forty hours were 34.3 in a plan from Monday to Saturday, and a bakery got no schedule."""
    facts = {"period": {"start": "2027-01-04", "end": "2027-01-09"},
             "jobs": [{"name": "Counter", "need": [{"days": "Mon-Sat", "from": "06:00", "to": "14:00", "people": 2}]},
                      {"name": "Bakery", "need": [{"days": "Mon-Sat", "from": "06:00", "to": "14:00", "people": 1}], "who": ["Paul", "Deniz"]}],
             "people": [{"name": "Paul", "week": "always"}, {"name": "Deniz", "week": "always"},
                        {"name": "Mia", "week": {"Mon,Tue,Thu-Sun": "00:00-24:00"}}, {"name": "Jana", "week": "always", "hours": 30},
                        {"name": "Sara", "week": {"daily": "08:00-12:00"}}]}
    said = run(skill, tmp_path, facts, "solve")[1][1]
    assert said.startswith("SOLVED") and "| Jana |" in said and "| 30 |" in said, said
    assert broken_facts(project_in(tmp_path)) == []


@needs_engine
def test_many_days_in_a_row_are_said_and_a_limit_ends_them(skill, tmp_path):
    alone = {"period": {"start": "2027-01-04", "end": "2027-01-13"}, "people": [{"name": "Ben", "week": "always", "hours": 60}],
             "jobs": [{"name": "Desk", "need": [{"days": "daily", "from": "09:00", "to": "13:00", "people": 1}]}]}
    said = run(skill, tmp_path, alone, "solve", {"rules": {"days_in_a_row": 5}, "people": [{"name": "Eva", "week": "always"}]}, "solve")
    assert "MANY DAYS IN A ROW" in said[1][1] and "Ben 10 days from Mon 2027-01-04 to Wed 2027-01-13" in said[1][1], said[1][1]
    assert "MANY DAYS" not in said[3][1], said[3][1]
