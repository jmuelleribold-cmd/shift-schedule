//! How long a shift that follows the demand may be: the cases the SCIP model, the
//! pre-check and the browser's preview are held to as well.

mod common;

use common::problem;
use serde_json::{json, Value};

const CASES: &str = include_str!("fixtures/demand_block_length_cases.json");

fn rows(spans: &Value) -> Vec<Value> {
    spans.as_array().unwrap().iter().map(|s| json!({"from": s[0], "to": s[1], "minPersons": s[2]})).collect()
}

fn hour(time: &Value) -> u16 {
    time.as_str().unwrap()[..2].parse().unwrap()
}

/// The case for somebody available around the clock, today = day 1 of 2.
fn payload(case: &Value) -> Value {
    let mut today = rows(&case["today"]);
    today.push(json!({"from": "24:00", "to": "36:00", "minPersons": 0}));
    let free = |to: &str| json!({"status": "Arbeiten", "from": "00:00", "to": to, "vacationHours (day)": 0});
    json!({
        "month": 2, "year": 2027, "startDate": "2027-02-01", "numDays": 2, "timeSlotMinutes": 60,
        "specialFairnessDates": [], "solveMode": "one_shift_per_day",
        "RulesOverview": {"Bedarfsorientierte Schichtblöcke": "Aktiv"},
        "persons": [{
            "name": "P0", "hours": 200, "minShiftLength": 3, "maxShiftLength": case["longestShift"], "ruhzeit": 11,
            "skillLevel": "Neutral", "Freie Tage pro Woche": "Egal", "Aufeinanderfolgend": "Egal",
            "Max. Wochenend-Arbeitstage": "-", "Max. Sondertags-Arbeitstage": "-", "max arbeitstage in folge": "-",
            "Wochenend präferenz": "Neutral", "timePreferences": vec![Vec::<u32>::new(); 7],
            "monthAvailability": {"1": free("36:00"), "2": free("24:00")}, "preAssignedShifts": []
        }],
        "positions": [{"name": "Desk", "isUnpleasantJob": false, "auxiliaryTaskType": null, "durationMatters": true,
                       "allowedPersons": ["P0"], "monthDays": {"1": today, "2": rows(&case["tomorrow"])}}]
    })
}

#[test]
fn which_blocks_there_are() {
    let cases: Vec<Value> = serde_json::from_str(CASES).unwrap();
    for case in &cases {
        let pb = problem(&payload(case));
        let mut found: Vec<(u16, u16)> = pb.patterns.iter().filter(|q| q.gs < 24).map(|q| (q.gs, q.ge)).collect();
        found.sort_unstable();
        let blocks: Vec<(u16, u16)> = case["blocks"].as_array().unwrap().iter().map(|b| (hour(&b[0]), hour(&b[1]))).collect();
        assert_eq!(found, blocks, "{}", case["name"]);
    }
}
