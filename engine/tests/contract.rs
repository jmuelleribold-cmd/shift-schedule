//! What the caller relies on: same input, same answer; refuse rather than
//! misread; nothing claimed twice or left out.

mod common;

use common::{config, payload, problem, solve, task, Shape};
use rapid::config::Task;
use rapid::rng::Rng;
use rapid::selfcheck;
use serde_json::{json, Value};

fn timeless(lines: &[Value]) -> Vec<Value> {
    // Lines of different tasks may arrive in any order; the clock differs.
    let mut lines: Vec<Value> = lines
        .iter()
        .map(|l| {
            let mut l = l.clone();
            l.as_object_mut().unwrap().remove("seconds");
            l
        })
        .collect();
    lines.sort_by_key(|l| l.to_string());
    lines
}

fn cases(count: usize, seed: u64) -> Vec<(Value, Vec<Value>)> {
    let mut rng = Rng::new(seed);
    (0..count)
        .map(|k| {
            let shape = Shape { people: 3 + k % 3, days: 7 + k % 5, nights: k % 2 == 1, need: 0.3 };
            let raw = payload(&mut rng, &shape);
            let configs = ["none", "protect_workers", "cover_demand"].iter().map(|s| config(&mut rng, shape.people, s)).collect();
            (raw, configs)
        })
        .collect()
}

#[test]
fn the_same_input_gives_the_same_answer() {
    for (raw, configs) in cases(6, 21) {
        let pb = problem(&raw);
        let tasks: Vec<Task> = configs.iter().enumerate().map(|(k, c)| task(&format!("t{k}"), c, &pb)).collect();
        let first = solve(&pb, &tasks, 7, 3);
        assert_eq!(timeless(&first), timeless(&solve(&pb, &tasks, 7, 3)));
        for t in &tasks {
            let answers = first.iter().filter(|l| l["event"] == "task_finished" && l["task"] == t.name.as_str()).count();
            assert_eq!(answers, 1, "one answer per task");
        }
    }
}

#[test]
fn running_totals_and_prices_match_the_evaluator() {
    for (raw, configs) in cases(8, 22) {
        let pb = problem(&raw);
        let tasks: Vec<Task> = configs.iter().enumerate().map(|(k, c)| task(&format!("t{k}"), c, &pb)).collect();
        assert!(selfcheck::run(&pb, &tasks).unwrap() > 0);
    }
}

#[test]
fn an_unknown_rule_is_refused() {
    let (raw, configs) = cases(1, 23).remove(0);
    let pb = problem(&raw);
    let mut unknown = configs[0].clone();
    unknown["enforce_lunch_break"] = json!(true);
    let reason = Task::parse("t", &unknown, &pb.inst).err().expect("an unknown rule has to be refused");
    assert!(reason.contains("enforce_lunch_break"), "{reason}");
}
