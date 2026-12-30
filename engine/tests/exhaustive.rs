//! Tiny random instances whose schedules can all be listed: no bound, no
//! "infeasible", no "optimal" and no objective may contradict the list.

mod common;

use common::{config, finished, payload, problem, solve, task, Shape};
use rapid::config::Task;
use rapid::eval;
use rapid::out;
use rapid::problem::Problem;
use rapid::rng::Rng;

const MOST: usize = 60_000;

/// The best objective over all schedules, None when none is allowed.
fn best_of_all(pb: &Problem, task: &Task) -> Option<f64> {
    let cells: Vec<&Vec<u32>> = pb.by_day.iter().filter(|c| !c.is_empty()).collect();
    let mut pick = vec![0usize; cells.len()];
    let mut best: Option<f64> = None;
    loop {
        let shifts: Vec<u32> = pick.iter().zip(&cells).filter(|(k, _)| **k > 0).map(|(k, c)| c[*k - 1]).collect();
        let report = eval::evaluate(pb, task, &shifts);
        if report.valid() && best.is_none_or(|b| report.objective < b) {
            best = Some(report.objective);
        }
        let Some(at) = (0..pick.len()).find(|i| pick[*i] < cells[*i].len()) else { return best };
        pick[at] += 1;
        pick[..at].fill(0);
    }
}

fn check(shapes: &[Shape], slack: &str, wanted: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let (mut done, mut possible, mut proven_best, mut proven_none, mut missed) = (0, 0, 0, 0, 0);
    let mut tries = 0;
    while done < wanted {
        tries += 1;
        assert!(tries < 400 * wanted, "the generator makes no small instances");
        let shape = &shapes[rng.below(shapes.len())];
        let raw = payload(&mut rng, shape);
        let pb = problem(&raw);
        let size = pb.by_day.iter().fold(1usize, |n, c| n.saturating_mul(c.len() + 1));
        if !(50..=MOST).contains(&size) {
            continue;
        }
        done += 1;
        let raw_task = config(&mut rng, shape.people, slack);
        let task = task("t", &raw_task, &pb);
        let truth = best_of_all(&pb, &task);
        let lines = solve(&pb, std::slice::from_ref(&task), 1, 2);
        let line = finished(&lines, "t");
        let case = || format!("case {done}: truth {truth:?}, engine {line}\n{raw}\n{raw_task}");
        let status = line["status"].as_str().unwrap();
        let bound = line["bound"].as_f64().unwrap_or(f64::NEG_INFINITY);
        match truth {
            None => {
                assert!(["infeasible", "not_found"].contains(&status), "a schedule where none is allowed, {}", case());
                proven_none += usize::from(status == "infeasible");
            }
            Some(best) => {
                possible += 1;
                let slip = 1e-6 * best.abs().max(1.0);
                assert_ne!(status, "infeasible", "{}", case());
                assert!(bound <= best + slip, "the bound is above the best schedule, {}", case());
                if status == "not_found" {
                    missed += 1;
                    continue;
                }
                let value = line["objective"].as_f64().unwrap();
                assert!(value >= best - slip, "better than the best, {}", case());
                let ids = out::read_assigned(&pb, &line["assigned"]).unwrap();
                let report = eval::evaluate(&pb, &task, &ids);
                assert!(report.valid() && (report.objective - value).abs() <= slip, "{}", case());
                if status == "optimal" {
                    proven_best += 1;
                    assert!(value - best <= 0.0501 * value.abs().min(best.abs()) + slip, "not optimal, {}", case());
                }
                if value > best + 0.01 * best.abs().max(1.0) {
                    missed += 1;
                }
            }
        }
    }
    println!("{slack}: {done} instances, {possible} solvable; proven best {proven_best}, proven impossible {proven_none}, missed {missed}");
    assert!(possible * 4 >= done, "too few solvable instances to say much");
    // Every schedule could be listed, so the search has to find the best one, too.
    assert_eq!(missed, 0, "the search missed the best schedule of tiny instances");
}

fn shapes(need: f64) -> Vec<Shape> {
    vec![
        Shape { people: 1, days: 7, nights: false, need },
        Shape { people: 1, days: 5, nights: true, need },
        Shape { people: 2, days: 3, nights: false, need },
        Shape { people: 2, days: 3, nights: true, need },
        Shape { people: 3, days: 2, nights: true, need },
    ]
}

#[test]
fn strict() {
    check(&shapes(0.3), "none", 500, 11);
}

#[test]
fn open_demand_allowed() {
    check(&shapes(0.6), "protect_workers", 200, 12);
}

#[test]
fn worker_rules_for_sale() {
    check(&shapes(0.3), "cover_demand", 150, 13);
}
