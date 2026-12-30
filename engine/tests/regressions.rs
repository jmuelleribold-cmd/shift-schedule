//! Payloads the engine once answered worse than SCIP. Each fixture holds the
//! payload as the caller sends it, the task configs, and what SCIP makes of them.

mod common;

use common::{finished, problem, task};
use rapid::config::Task;
use rapid::driver::{self, Options};
use serde_json::{json, Map, Value};
use std::sync::Mutex;
use std::time::Instant;

fn fixture(name: &str) -> Value {
    let path = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn answers(payload: &Value, configs: &[(String, Value)], seed: u64, threads: usize) -> Vec<Value> {
    let pb = problem(payload);
    let tasks: Vec<Task> = configs.iter().map(|(name, config)| task(name, config, &pb)).collect();
    let lines = Mutex::new(Vec::new());
    let options = Options { time_limit: 4.0, threads, seed, patience: 1 };
    driver::solve(&pb, &tasks, &options, None, Instant::now(), &|line| lines.lock().unwrap().push(line));
    lines.into_inner().unwrap()
}

/// Every task as good as SCIP's answer, for some seeds; SCIP's optimum exactly.
fn as_good_as_scip(name: &str) {
    let case = fixture(name);
    let rows = case["tasks"].as_array().unwrap();
    let configs: Vec<(String, Value)> = rows.iter().map(|t| (t["name"].as_str().unwrap().into(), t["config"].clone())).collect();
    for seed in 1..=3 {
        let lines = answers(&case["payload"], &configs, seed, 2);
        for row in rows {
            let answer = finished(&lines, row["name"].as_str().unwrap());
            let (status, scip) = (&row["scip"][0], &row["scip"][1]);
            let Some(scip) = scip.as_f64() else {
                assert!(answer["objective"].is_null(), "{name}, seed {seed}: SCIP proved that nothing is possible: {answer}");
                continue;
            };
            let value = answer["objective"].as_f64().unwrap_or_else(|| panic!("{name}, seed {seed}: no schedule: {answer}"));
            assert!(value <= scip + 1e-3, "{name}, seed {seed}: SCIP has {scip}: {answer}");
            assert!(status != "optimal" || value >= scip - 1e-3, "{name}, seed {seed}: better than the optimum {scip}: {answer}");
        }
    }
}

/// One shift fills an open slot of its job and of every demand group: leaving a
/// beginner unsupervised must cost the search more than all of them.
#[test]
fn supervision_outweighs_the_slots_of_a_pooled_shift() {
    as_good_as_scip("pooled_supervision");
}

/// Split shifts, no rest: 09:00-19:00 with shifts of 2-3 hours needs four of them.
#[test]
fn four_shifts_on_one_day() {
    as_good_as_scip("four_shifts_a_day");
    as_good_as_scip("four_shifts_a_day_and_an_absence");
}

#[test]
fn four_pinned_shifts_on_one_day() {
    as_good_as_scip("four_pins_a_day");
}

/// Everybody has a job of their own and works 14:00-22:00 and 06:00-14:00 in
/// turn: every second night breaks the 11 hours of rest, at 100000 per start slot.
#[test]
fn a_very_expensive_schedule_is_still_one() {
    let (people, days) = (40, 34);
    let hours = |d: usize| if d % 2 == 1 { ("14:00", "22:00") } else { ("06:00", "14:00") };
    let per_day = |make: &dyn Fn(usize) -> Value| -> Map<String, Value> { (1..=days).map(|d| (d.to_string(), make(d))).collect() };
    let free = per_day(&|d| json!({"status": "Arbeiten", "from": hours(d).0, "to": hours(d).1, "vacationHours (day)": 0}));
    let open = per_day(&|d| json!([{"from": hours(d).0, "to": hours(d).1, "minPersons": 1}]));
    let persons: Vec<Value> = (0..people)
        .map(|p| {
            json!({"name": format!("P{p}"), "minShiftLength": 8, "maxShiftLength": 8, "hours": 400, "ruhzeit": 11,
                   "skillLevel": "Neutral", "monthAvailability": free})
        })
        .collect();
    let positions: Vec<Value> = (0..people)
        .map(|p| {
            json!({"name": format!("J{p}"), "allowedPersons": [format!("P{p}")], "isUnpleasantJob": false,
                   "durationMatters": true, "monthDays": open})
        })
        .collect();
    let payload = json!({
        "month": 3, "year": 2026, "startDate": "2026-03-02", "numDays": days, "timeSlotMinutes": 60,
        "persons": persons, "positions": positions, "specialFairnessDates": [], "RulesOverview": {}
    });
    let configs = fixture("worker_relaxations");
    let configs: Vec<(String, Value)> =
        configs.as_array().unwrap().iter().map(|t| (t["name"].as_str().unwrap().into(), t["config"].clone())).collect();
    let lines = answers(&payload, &configs, 1, 2);
    for (name, _) in &configs {
        // Forty people, seventeen late shifts each followed by an early one but the last.
        let value = finished(&lines, name)["objective"].as_f64().unwrap_or_else(|| panic!("{name}: no schedule"));
        assert!((value - 68e6).abs() < 1.0, "{name}: {value}");
    }
}
