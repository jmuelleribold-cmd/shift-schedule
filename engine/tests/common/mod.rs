//! Small random payloads and task configs, in the shape the API sends.
#![allow(dead_code)]

use rapid::config::Task;
use rapid::driver::{self, Options};
use rapid::payload::Instance;
use rapid::problem::Problem;
use rapid::rng::Rng;
use serde_json::{json, Map, Value};
use std::sync::Mutex;
use std::time::Instant;

pub fn one_of<T: Copy>(rng: &mut Rng, from: &[T]) -> T {
    from[rng.below(from.len())]
}

pub fn clock(hour: usize) -> String {
    format!("{hour:02}:00")
}

pub struct Shape {
    pub people: usize,
    pub days: usize,
    /// Windows may run past midnight.
    pub nights: bool,
    /// How often a piece of a day needs somebody.
    pub need: f64,
}

/// A payload on the 60-minute grid with few shifts per person and day, so all
/// schedules can be listed.
pub fn payload(rng: &mut Rng, shape: &Shape) -> Value {
    let names: Vec<String> = (0..shape.people).map(|p| format!("P{p}")).collect();
    let open = if shape.nights { 14 + rng.below(8) } else { 6 + rng.below(6) };
    let hours = 6 + rng.below(4);
    let shortest = 3 + rng.below(3);
    let two_jobs = rng.chance(0.3);
    let persons: Vec<Value> = names
        .iter()
        .map(|name| {
            let from = open + rng.below(2);
            let mut days = Map::new();
            for d in 1..=shape.days {
                let off = rng.chance(0.12);
                days.insert(
                    d.to_string(),
                    if off {
                        json!({"status": "Frei", "from": "frei", "to": "frei", "vacationHours (day)": 0})
                    } else {
                        json!({"status": "Arbeiten", "from": clock(from), "to": clock(open + hours), "vacationHours (day)": 0})
                    },
                );
            }
            let wish = rng.below(24);
            let row: Vec<usize> = (0..36).map(|h| if h % 24 == wish || rng.chance(0.1) { 1 + rng.below(3) } else { 0 }).collect();
            json!({
                "name": name, "hours": 6 + rng.below(20), "minShiftLength": shortest,
                "maxShiftLength": shortest + rng.below(3), "ruhzeit": one_of(rng, &[0, 11, 16, 24]),
                "skillLevel": one_of(rng, &["Neutral", "Experte", "Anfänger"]),
                "Freie Tage pro Woche": "Egal", "Aufeinanderfolgend": "Egal",
                "Max. Wochenend-Arbeitstage": "-", "Max. Sondertags-Arbeitstage": "-",
                "max arbeitstage in folge": 5, "Wochenend präferenz": "Neutral",
                "timePreferences": vec![row; 7], "monthAvailability": days, "preAssignedShifts": []
            })
        })
        .collect();
    let mut jobs = vec!["Bar"];
    if two_jobs {
        jobs.push("Kitchen");
    }
    let positions: Vec<Value> = jobs
        .iter()
        .map(|job| {
            let mut month = Map::new();
            for d in 1..=shape.days {
                let mid = open + 1 + rng.below(hours - 1);
                let need = if rng.chance(shape.need) { 1 + rng.below(2) } else { 0 };
                let early = usize::from(rng.chance(shape.need * 0.6));
                let low = json!({"from": clock(open), "to": clock(mid), "minPersons": early, "maxPersons": 1 + rng.below(2)});
                let high = json!({"from": clock(mid), "to": clock(open + hours), "minPersons": need, "maxPersons": need.max(1)});
                month.insert(d.to_string(), json!([low, high]));
            }
            json!({"name": job, "isUnpleasantJob": rng.chance(0.3), "auxiliaryTaskType": null,
                   "durationMatters": rng.chance(0.5), "allowedPersons": names, "monthDays": month})
        })
        .collect();
    let mut persons = persons;
    week_limits(rng, &mut persons, shape.days);
    json!({
        "month": 2, "year": 2027, "startDate": "2027-02-04", "numDays": shape.days, "timeSlotMinutes": 60,
        "specialFairnessDates": if rng.chance(0.5) { json!(["2027-02-05", "2027-02-06", "2027-02-08"]) } else { json!([]) }, "solveMode": "one_shift_per_day", "RulesOverview": {},
        "persons": persons, "positions": positions
    })
}

/// Some people get hours for each calendar week: the window starts on a Thursday, so
/// its fifth day begins the second one. Shorter windows are cut anywhere, the engine
/// takes the weeks as they come. From a stream of its own, which leaves the payloads
/// without them as they were.
fn week_limits(rng: &Rng, persons: &mut [Value], days: usize) {
    let mut rng = Rng::new(rng.clone().u64() ^ 0x5745_454b);
    if days < 2 || rng.chance(0.4) {
        return;
    }
    let cut = if days > 4 { 4 } else { 1 + rng.below(days - 1) };
    for person in persons.iter_mut() {
        if rng.chance(0.3) {
            continue;
        }
        let hours = person["hours"].as_u64().unwrap() as usize;
        let mut most = |low: usize| low + rng.below(hours.max(low + 1) - low + 1);
        let (first, second) = (most(3), most(3));
        person["weekHours"] = json!([{"from": 1, "to": cut, "hours": first}, {"from": cut + 1, "to": days, "hours": second}]);
    }
}

/// A config of the solver with random rules and weights.
pub fn config(rng: &mut Rng, people: usize, slack: &str) -> Value {
    let names: Vec<String> = (0..people).map(|p| format!("P{p}")).collect();
    let per_person = |rng: &mut Rng, low: usize, high: usize| -> Value {
        Value::Object(names.iter().map(|n| (n.clone(), json!(low + rng.below(high - low + 1)))).collect())
    };
    let mut weights = json!({
        "target_hours_undertime": one_of(rng, &[0.5, 1.0, 5.0]), "time_preference_weight": one_of(rng, &[0.0, 1.0, 3.0]),
        "weekend_preference_weight": 10.0, "fairness_violation": one_of(rng, &[0.0, 1.0, 20.0]),
        "unpopular_job_violation": one_of(rng, &[1.0, 30.0]), "coworker_preference_weight": 1.0,
        "job_preference_weight": 2.0
    });
    let weight = weights.as_object_mut().unwrap();
    match slack {
        "protect_workers" => {
            weight.insert("demand_under_coverage".into(), json!(1e6));
        }
        "cover_demand" => {
            for (key, value) in [
                ("rest_time_violation", 1e5),
                ("free_days_violation", 1000.0),
                ("consecutive_days_violation", 100.0),
                ("max_consecutive_work_violation", 100.0),
                ("max_weekend_days_violation", 100.0),
                ("target_hours_overtime", 10.0),
            ] {
                weight.insert(key.into(), json!(value));
            }
        }
        _ => {}
    }
    let mode = one_of(rng, &["minimize_undertime", "none", "minimize_total_hours"]);
    let fair = rng.chance(0.4);
    json!({
        "optimization_mode": mode, "slack_mode": slack, "solve_mode": "one_shift_per_day",
        "enforce_rest_time": rng.chance(0.8),
        "enforce_free_days": if rng.chance(0.4) { per_person(rng, 1, 3) } else { json!({}) },
        "enforce_consecutive_free": if rng.chance(0.4) { json!({"P0": true}) } else { json!({}) },
        "enforce_supervision": rng.chance(0.6), "unpopular_job": rng.chance(0.4),
        "fairness_groups": if fair { json!({"Group": names}) } else { json!({}) }, "fairness_active": fair,
        "enforce_max_weekend_days": if rng.chance(0.4) { per_person(rng, 0, 2) } else { json!({}) },
        "enforce_max_special_fairness_days": if rng.chance(0.4) { per_person(rng, 0, 2) } else { json!({}) },
        "enforce_max_consecutive_work": if rng.chance(0.5) { per_person(rng, 1, 3) } else { json!({}) },
        "weekend_preferences": if rng.chance(0.5) { json!({"P0": one_of(rng, &["Frei", "Arbeiten"])}) } else { json!({}) },
        "coworker_preferences": if people > 1 && rng.chance(0.3) { json!({"P0": {(one_of(rng, &["prefer", "avoid"])): ["P1"]}}) } else { json!({}) },
        "job_preferences": if rng.chance(0.4) { json!({"P0": {"prefer": ["Bar"]}}) } else { json!({}) },
        "supervision_overlap_threshold": one_of(rng, &[0.5, 1.0, 1.0]), "time_limit_seconds": 60, "optimality_gap": 0.05,
        "feasibility_mode": false, "objective": {"penalty_weights": weights}
    })
}

pub fn problem(payload: &Value) -> Problem {
    Problem::new(Instance::parse(payload).expect("a payload")).expect("a problem")
}

pub fn task(name: &str, config: &Value, pb: &Problem) -> Task {
    Task::parse(name, config, &pb.inst).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Every line the engine would print.
pub fn solve(pb: &Problem, tasks: &[Task], seed: u64, threads: usize) -> Vec<Value> {
    let lines = Mutex::new(Vec::new());
    let options = Options { time_limit: 60.0, threads, seed, patience: 1 };
    driver::solve(pb, tasks, &options, None, Instant::now(), &|line| lines.lock().unwrap().push(line));
    lines.into_inner().unwrap()
}

pub fn finished<'l>(lines: &'l [Value], name: &str) -> &'l Value {
    lines.iter().find(|l| l["event"] == "task_finished" && l["task"] == name).expect("an answer for every task")
}
