//! The program itself: files in, JSON lines out, exit codes. Everything the
//! caller (solver/core/engine.py) reads.

mod common;

use common::{config, payload, Shape};
use rapid::rng::Rng;
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn file(name: &str, value: &Value) -> PathBuf {
    let path = std::env::temp_dir().join(format!("rapid_test_{}_{name}.json", std::process::id()));
    std::fs::write(&path, value.to_string()).unwrap();
    path
}

fn run(name: &str, input: &Value, tasks: &Value, more: &[&str], stdin: Option<&str>) -> Output {
    let (input, tasks) = (file(&format!("{name}_payload"), input), file(&format!("{name}_tasks"), tasks));
    let mut child = Command::new(env!("CARGO_BIN_EXE_rapid"))
        .arg("--input")
        .arg(&input)
        .arg("--tasks")
        .arg(&tasks)
        .args(more)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    if let Some(text) = stdin {
        pipe.write_all(text.as_bytes()).unwrap();
        drop(pipe);
        let out = child.wait_with_output().unwrap();
        let _ = (std::fs::remove_file(input), std::fs::remove_file(tasks));
        return out;
    }
    // Stdin stays open while it runs: its end would be a request to stop.
    let out = child.wait_with_output().unwrap();
    drop(pipe);
    let _ = (std::fs::remove_file(input), std::fs::remove_file(tasks));
    out
}

fn case(people: usize, days: usize) -> (Value, Value) {
    let mut rng = Rng::new(5);
    let shape = Shape { people, days, nights: true, need: 0.4 };
    let raw = payload(&mut rng, &shape);
    let mut tasks = Vec::new();
    for slack in ["none", "protect_workers"] {
        for k in 0..3 {
            tasks.push(json!({"name": format!("{slack}_{k}"), "config": config(&mut rng, people, slack)}));
        }
    }
    (raw, Value::Array(tasks))
}

fn lines(out: &Output) -> Vec<Value> {
    String::from_utf8(out.stdout.clone()).unwrap().lines().map(|l| serde_json::from_str(l).expect("a JSON line")).collect()
}

#[test]
fn a_ready_line_and_one_answer_per_task() {
    let (raw, tasks) = case(4, 14);
    let out = run("answers", &raw, &tasks, &["--time-limit", "2.5", "--threads", "2", "--seed", "1", "--stop-on-stdin"], None);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let lines = lines(&out);
    assert_eq!(lines[0]["event"], "log");
    assert!(lines[0]["patterns"].as_u64().unwrap() > 0);
    for task in tasks.as_array().unwrap() {
        let answers: Vec<&Value> = lines.iter().filter(|l| l["event"] == "task_finished" && l["task"] == task["name"]).collect();
        assert_eq!(answers.len(), 1, "{}", task["name"]);
        let line = answers[0];
        let found = line["assigned"].is_array();
        assert_eq!(found, ["optimal", "feasible"].contains(&line["status"].as_str().unwrap()), "{line}");
        assert_eq!(found, line["objective"].is_number(), "{line}");
    }
}

#[test]
fn asked_to_stop_it_answers_at_once_with_what_it_has() {
    let (raw, tasks) = case(12, 28);
    let began = std::time::Instant::now();
    let out = run("stop", &raw, &tasks, &["--time-limit", "60", "--threads", "2", "--stop-on-stdin"], Some("stop\n"));
    assert!(out.status.success());
    assert!(began.elapsed().as_secs_f64() < 10.0, "it went on for {:?}", began.elapsed());
    assert_eq!(lines(&out).iter().filter(|l| l["event"] == "task_finished").count(), tasks.as_array().unwrap().len());
}

#[test]
fn what_it_does_not_know_it_refuses_in_a_line() {
    let (raw, mut tasks) = case(2, 7);
    tasks[0]["config"]["slack_mode"] = json!("something_new");
    let out = run("refused", &raw, &tasks, &[], None);
    assert!(!out.status.success());
    let lines = lines(&out);
    assert_eq!(lines.len(), 1, "nothing is reported before a refusal");
    assert_eq!(lines[0]["event"], "refused");
    assert!(!lines[0]["reason"].as_str().unwrap().is_empty());
}

/// Split shifts of two hours without rest between them, `hours` hours long.
fn short_shifts(hours: usize) -> (Value, Value) {
    let path = format!("{}/tests/fixtures/four_shifts_a_day.json", env!("CARGO_MANIFEST_DIR"));
    let case: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut raw = case["payload"].clone();
    let to = format!("{:02}:00", 7 + hours);
    raw["persons"][0]["monthAvailability"]["1"]["to"] = json!(to);
    raw["positions"][0]["monthDays"]["1"] = json!([{"from": "07:00", "to": to, "minPersons": 1}]);
    let tasks = case["tasks"].as_array().unwrap().iter().map(|t| json!({"name": t["name"], "config": t["config"]})).collect();
    (raw, Value::Array(tasks))
}

#[test]
fn more_shifts_a_day_than_it_keeps_are_refused() {
    // Six fit a cell, and they are found; a seventh would silently be left out.
    for (hours, refused) in [(12, false), (13, false), (14, true)] {
        let (raw, tasks) = short_shifts(hours);
        let out = run(&format!("short_{hours}"), &raw, &tasks, &["--time-limit", "2", "--threads", "2"], None);
        let lines = lines(&out);
        assert_eq!(!out.status.success(), refused, "{hours} hours: {}", lines[0]);
        if refused {
            assert_eq!(lines[0]["event"], "refused");
            assert!(lines[0]["reason"].as_str().unwrap().contains("7 shifts"), "{}", lines[0]);
        } else {
            for line in lines.iter().filter(|l| l["event"] == "task_finished") {
                assert!(line["objective"].as_f64().unwrap() < 1e6, "nothing has to stay open: {line}");
            }
        }
    }
}
