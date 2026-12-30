//! Night shifts with answers
//! worked out by hand, independent of the engine's own helpers.

mod common;

use common::{config, problem, task};
use rapid::eval::evaluate;
use rapid::payload::Instance;
use rapid::problem::Problem;
use rapid::rng::Rng;
use serde_json::{json, Map, Value};

/// One person, one job without demand, the given window every day.
fn alone(days: usize, window: (&str, &str), lengths: (u32, u32), rest: u32, wishes: Vec<u32>) -> Value {
    let per_day = |make: &dyn Fn() -> Value| -> Map<String, Value> { (1..=days).map(|d| (d.to_string(), make())).collect() };
    let open = per_day(&|| json!([{"from": window.0, "to": window.1, "minPersons": 0, "maxPersons": 1}]));
    let free = per_day(&|| json!({"status": "Arbeiten", "from": window.0, "to": window.1, "vacationHours (day)": 0}));
    json!({
        "month": 2, "year": 2027, "startDate": "2027-02-01", "numDays": days, "timeSlotMinutes": 60,
        "specialFairnessDates": [], "solveMode": "one_shift_per_day", "RulesOverview": {},
        "persons": [{
            "name": "P0", "hours": 200, "minShiftLength": lengths.0, "maxShiftLength": lengths.1, "ruhzeit": rest,
            "skillLevel": "Neutral", "Freie Tage pro Woche": "Egal", "Aufeinanderfolgend": "Egal",
            "Max. Wochenend-Arbeitstage": "-", "Max. Sondertags-Arbeitstage": "-", "max arbeitstage in folge": "-",
            "Wochenend präferenz": "Neutral", "timePreferences": vec![wishes; 7], "monthAvailability": free,
            "preAssignedShifts": []
        }],
        "positions": [{"name": "Desk", "isUnpleasantJob": false, "auxiliaryTaskType": null, "durationMatters": true,
                       "allowedPersons": ["P0"], "monthDays": open}]
    })
}

/// The pattern that starts at the clock hour counted from the first midnight.
fn shift(pb: &Problem, from: u16, to: u16) -> u32 {
    let found: Vec<u32> = (0..pb.patterns.len() as u32).filter(|i| pb.patterns[*i as usize].gs == from && pb.patterns[*i as usize].ge == to).collect();
    assert_eq!(found.len(), 1, "{from}-{to} has to exist exactly once");
    found[0]
}

fn day_of(pb: &Problem, from: u16, to: u16) -> u16 {
    pb.patterns[shift(pb, from, to) as usize].day + 1
}

/// Broken hard rules of the shifts, rest time switched on.
fn broken(pb: &Problem, shifts: &[(u16, u16)]) -> Vec<&'static str> {
    let mut raw = config(&mut Rng::new(1), 1, "none");
    raw["enforce_rest_time"] = json!(true);
    for rule in ["enforce_free_days", "enforce_max_weekend_days", "enforce_max_consecutive_work"] {
        raw[rule] = json!({});
    }
    let ids: Vec<u32> = shifts.iter().map(|s| shift(pb, s.0, s.1)).collect();
    let mut rules: Vec<&'static str> = evaluate(pb, &task("t", &raw, pb), &ids).hard.iter().map(|h| h.0).collect();
    rules.dedup();
    rules
}

#[test]
fn a_shift_two_days_allow_belongs_to_one_of_them() {
    // The window ends by 28:00: 25:00-28:00 stays with the evening it follows.
    let pb = problem(&alone(3, ("01:00", "28:00"), (3, 3), 0, vec![]));
    assert_eq!(day_of(&pb, 25, 28), 1);
    assert_eq!(day_of(&pb, 26, 29), 2, "only day 2 allows 02:00-05:00");
    // It ends later: the calendar day the shift starts on.
    let pb = problem(&alone(3, ("00:00", "36:00"), (3, 8), 0, vec![]));
    assert_eq!(day_of(&pb, 25, 28), 2);
    assert_eq!(day_of(&pb, 24, 32), 2);
    assert_eq!(day_of(&pb, 23, 31), 1, "the night begins before midnight");
    // After the last day there is no other day.
    assert_eq!(day_of(&pb, 73, 76), 3);
}

#[test]
fn rest_reaches_the_day_after_next() {
    // Day 1 from 23:00 to 35:00, then 24 hours of rest: until 59:00, day 3 at 11:00.
    let pb = problem(&alone(4, ("00:00", "36:00"), (8, 12), 24, vec![]));
    assert_eq!(broken(&pb, &[(23, 35), (58, 66)]), ["rest"]);
    assert!(broken(&pb, &[(23, 35), (59, 67)]).is_empty());
    // The same with a rest that ends before the day after next begins.
    let pb = problem(&alone(4, ("00:00", "36:00"), (8, 12), 11, vec![]));
    assert!(broken(&pb, &[(23, 35), (48, 56)]).is_empty());
    assert_eq!(broken(&pb, &[(23, 35), (45, 53)]), ["rest"]);
}

#[test]
fn a_night_cannot_overlap_the_next_day_even_without_rest() {
    let pb = problem(&alone(3, ("00:00", "36:00"), (8, 12), 0, vec![]));
    // Two people's worth of hours at 30:00, too: the maximum of one is broken as well.
    assert!(broken(&pb, &[(23, 31), (30, 38)]).contains(&"overlap"));
    assert!(broken(&pb, &[(23, 31), (31, 39)]).is_empty());
}

#[test]
fn a_window_later_than_noon_is_refused() {
    let raw = alone(2, ("20:00", "37:00"), (8, 12), 11, vec![]);
    let reason = Instance::parse(&raw).err().expect("37:00 has to be refused");
    assert!(reason.contains("36:00"), "{reason}");
}

#[test]
fn the_length_of_a_wish_row_says_what_its_cells_mean() {
    let wish_at = |cells: usize, cell: usize| -> Vec<u32> { (0..cells).map(|c| if c == cell { 3 } else { 0 }).collect() };
    let hours = |row: Vec<u32>| -> Vec<usize> {
        let inst = Instance::parse(&alone(1, ("00:00", "36:00"), (3, 8), 0, row)).unwrap();
        let wishes = inst.persons[0].prefs.clone().expect("a wish");
        assert_eq!(wishes[0].len(), 36);
        (0..36).filter(|h| wishes[0][*h] > 0).collect()
    };
    // 60-minute rows: cell 20 is 20:00, whether the row was written for 28 or 36 hours.
    assert_eq!(hours(wish_at(28, 20)), [20]);
    assert_eq!(hours(wish_at(36, 20)), [20]);
    assert_eq!(hours(wish_at(36, 30)), [30]);
    // 30-minute rows, two cells an hour (one cell of 3 averages to 1.5, rounds to 2).
    assert_eq!(hours(wish_at(56, 41)), [20]);
    assert_eq!(hours(wish_at(72, 61)), [30]);
    let quarter = |cells: usize, from: usize| -> Vec<u32> { (0..cells).map(|c| if (from..from + 4).contains(&c) { 3 } else { 0 }).collect() };
    assert_eq!(hours(quarter(112, 80)), [20]);
    assert_eq!(hours(quarter(144, 120)), [30]);
    assert_eq!(hours(quarter(64, 0)), [6], "the oldest rows begin at 06:00");
}

#[test]
fn the_longest_period_fits() {
    let pb = {
        let mut raw = alone(62, ("00:00", "36:00"), (8, 8), 11, vec![]);
        raw["timeSlotMinutes"] = json!(15);
        problem(&raw)
    };
    let last = pb.patterns.iter().map(|q| q.ge).max().unwrap();
    assert_eq!(usize::from(last), 61 * 96 + 144, "the last night ends at 36:00 of day 62");
}
