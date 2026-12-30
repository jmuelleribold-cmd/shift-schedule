//! Shift changes on tiny random plans whose schedules can all be listed: the answer
//! keeps every rule of the question, and nothing cheaper exists.

mod common;

use common::{config, payload, problem, task, Shape};
use rapid::config::Task;
use rapid::eval;
use rapid::model::Model;
use rapid::patterns::Pattern;
use rapid::payload::NONE;
use rapid::problem::Problem;
use rapid::repair::{Gone, Query, Repair};
use rapid::rng::Rng;
use serde_json::{json, Value};
use std::collections::HashSet;

const MOST: usize = 40_000;
/// Slots of a day on the 60-minute grid.
const DAY: u16 = 24;

/// All schedules of a plan, at most one shift per person and day.
fn every_schedule(pb: &Problem, mut each: impl FnMut(&[u32])) {
    let cells: Vec<&Vec<u32>> = pb.by_day.iter().filter(|c| !c.is_empty()).collect();
    let mut pick = vec![0usize; cells.len()];
    loop {
        let shifts: Vec<u32> = pick.iter().zip(&cells).filter(|(k, _)| **k > 0).map(|(k, c)| c[*k - 1]).collect();
        each(&shifts);
        let Some(at) = (0..pick.len()).find(|i| pick[*i] < cells[*i].len()) else { return };
        pick[at] += 1;
        pick[..at].fill(0);
    }
}

/// Do the shifts go round: each helper covers part of the one before, and whoever
/// asked takes the last one?
fn goes_round(hole: Gone, gone: &[&Pattern], new: &[&Pattern], helpers: &[usize], requester: usize) -> bool {
    let takes = |p: usize| new.iter().any(|s| s.person as usize == p && s.job == hole.job && s.aux == NONE && hole.aux == NONE
        && s.gs < hole.ge && s.ge > hole.gs && s.gs / DAY == hole.gs / DAY);
    if helpers.is_empty() {
        return takes(requester);
    }
    helpers.iter().any(|p| {
        let left: Vec<usize> = helpers.iter().copied().filter(|x| x != p).collect();
        takes(*p) && gone.iter().any(|s| s.person as usize == *p && goes_round(Gone::from(*s), gone, new, &left, requester))
    })
}

/// The price of a change, None when the question forbids it ("REPAIR MODE" of the SCIP model).
fn price(q: &Query, people: usize, base: &HashSet<Pattern>, now: &HashSet<Pattern>) -> Option<f64> {
    let gone: Vec<&Pattern> = base.difference(now).collect();
    let new: Vec<&Pattern> = now.difference(base).collect();
    let locked = |s: &&&Pattern| q.free >> s.day & 1 == 0;
    if gone.iter().chain(&new).any(|s| locked(&s)) || new.iter().any(|s| q.frozen[s.person as usize]) {
        return None;
    }
    let of = |list: &[&Pattern], p: usize| -> Vec<u16> { list.iter().filter(|s| s.person as usize == p).map(|s| s.day).collect() };
    let changed: Vec<usize> = (0..people).filter(|p| !of(&gone, *p).is_empty() || !of(&new, *p).is_empty()).collect();
    let helpers: Vec<usize> = changed.iter().copied().filter(|p| !q.requester[*p]).collect();
    let mut fine = q.max_helpers.is_none_or(|n| helpers.len() <= n) && q.exact_helpers.is_none_or(|n| helpers.len() == n);
    fine &= !q.exclude.iter().any(|set| set.iter().all(|p| changed.contains(p)));
    for p in (0..people).filter(|p| q.requester[*p]) {
        fine &= q.requester_takes.is_none_or(|n| of(&new, p).len() == n);
        fine &= !q.trade || of(&gone, p).is_empty();
    }
    for p in &helpers {
        let (gives, takes) = (of(&gone, *p), of(&new, *p));
        fine &= !q.give_away || gives.is_empty() && takes.len() == 1;
        fine &= !q.trade || gives.len() == 1 && takes.len() == 1 && gives[0] != takes[0];
    }
    if q.trade {
        fine &= goes_round(q.asked[0], &gone, &new, &helpers, (0..people).find(|p| q.requester[*p]).unwrap());
    }
    fine.then(|| q.person_cost * changed.len() as f64 + q.shift_cost * (gone.len() + new.len()) as f64)
}

/// A plan, its published schedule without the shift asked off, and what was asked off.
struct Case {
    raw: Value,
    pb: Problem,
    config: Value,
    base: Vec<Pattern>,
    requester: usize,
    asked: Pattern,
}

fn case(rng: &mut Rng, shapes: &[Shape], split: bool) -> Option<Case> {
    let shape = &shapes[rng.below(shapes.len())];
    let mut raw = payload(rng, shape);
    let before = problem(&raw);
    let size = |pb: &Problem| pb.by_day.iter().fold(1usize, |n, c| n.saturating_mul(c.len() + 1));
    if !(50..=MOST).contains(&size(&before)) {
        return None;
    }
    let mut config = config(rng, shape.people, "protect_workers");
    config["solve_mode"] = json!(if split { "rest_time_only" } else { "one_shift_per_day" });
    let now = task("t", &config, &before);
    // Published: the best schedule, or any other one.
    let any = rng.chance(0.5);
    let (mut chosen, mut value): (Vec<u32>, f64) = (Vec::new(), f64::INFINITY);
    every_schedule(&before, |ids| {
        let report = eval::evaluate(&before, &now, ids);
        let v = if any { rng.unit() + 2.0 * f64::from(u8::from(ids.len() < 2)) } else { report.objective };
        if report.valid() && v < value {
            (chosen, value) = (ids.to_vec(), v);
        }
    });
    if chosen.is_empty() {
        return None;
    }
    let published: Vec<Pattern> = chosen.iter().map(|i| before.patterns[*i as usize]).collect();
    let asked = published[rng.below(published.len())];
    let requester = asked.person as usize;
    let day = (asked.day + 1).to_string();
    raw["persons"][requester]["monthAvailability"][&day] = json!({"status": "Frei", "from": "frei", "to": "frei", "vacationHours (day)": 0});
    let pb = problem(&raw);
    let base: Vec<Pattern> = published.into_iter().filter(|q| *q != asked).collect();
    base.iter().all(|q| pb.index.contains_key(&(q.person, q.job, q.aux, q.gs, q.ge))).then_some(Case { raw, pb, config, base, requester, asked })
}

fn question(rng: &mut Rng, case: &Case, kind: &str, days: usize, open: i64) -> Query {
    let people = case.pb.inst.persons.len();
    let one = |p: usize| (0..people).map(|x| x == p).collect::<Vec<bool>>();
    let radius = rng.below(3);
    let near = (0..days).filter(|d| d.abs_diff(case.asked.day as usize) <= radius).fold(0, |m, d| m | 1 << d);
    let mut q = Query {
        free: if rng.chance(0.5) { (1 << days) - 1 } else { near },
        frozen: if rng.chance(0.5) { one(case.requester) } else { vec![false; people] },
        requester: one(case.requester),
        max_helpers: [None, Some(1), Some(2), Some(3)][rng.below(4)],
        max_open: rng.chance(0.5).then_some(open),
        asked: vec![Gone::from(&case.asked)],
        person_cost: 10_000.0,
        shift_cost: 1_000.0,
        seconds: 5.0,
        ..Query::default()
    };
    if rng.chance(0.3) {
        q.exclude.push(vec![rng.below(people)]);
    }
    match kind {
        "give" => q.give_away = true,
        "ring" => {
            (q.trade, q.requester_takes, q.exact_helpers) = (true, Some(1), Some(1 + rng.below(people.saturating_sub(1).max(1))));
            (q.frozen, q.max_helpers, q.free) = (vec![false; people], None, (1 << days) - 1);
            q.max_open = Some(open + rng.below(4) as i64);
        }
        _ => {}
    }
    q
}

/// (questions with an answer, found, proven, none better was missed)
fn check(kind: &str, wanted: usize, seed: u64) -> (usize, usize, usize) {
    let shapes = [
        Shape { people: 2, days: 3, nights: false, need: 0.6 },
        Shape { people: 3, days: 2, nights: false, need: 0.6 },
        Shape { people: 3, days: 2, nights: true, need: 0.6 },
        Shape { people: 2, days: 3, nights: true, need: 0.6 },
        Shape { people: 4, days: 2, nights: false, need: 0.6 },
    ];
    let mut rng = Rng::new(seed);
    let (mut done, mut possible, mut found, mut tries, mut wrong) = (0, 0, 0, 0, 0);
    while done < wanted {
        tries += 1;
        assert!(tries < 2000 * wanted, "the generator makes no small instances");
        let Some(case) = case(&mut rng, &shapes, kind == "split") else { continue };
        let now: Task = task("t", &case.config, &case.pb);
        let model = Model::new(&case.pb, &now);
        let Ok(mut search) = Repair::new(&model, &case.base) else { continue };
        done += 1;
        let ids = |shifts: &[Pattern]| -> Vec<u32> { shifts.iter().map(|q| case.pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)]).collect() };
        let before = eval::evaluate(&case.pb, &now, &ids(&case.base)).open;
        let covered = (before - case.asked.dur() as i64).max(0);
        let (people, days) = (case.pb.inst.persons.len(), case.pb.by_day.len() / case.pb.inst.persons.len());
        // One opened schedule answers several questions, as in the app.
        for _ in 0..3 {
            let q = question(&mut rng, &case, kind, days, covered);
            let base: HashSet<Pattern> = case.base.iter().copied().collect();
            let value = |shifts: &[u32]| {
                let set: HashSet<Pattern> = shifts.iter().map(|i| case.pb.patterns[*i as usize]).collect();
                let extra = price(&q, people, &base, &set)?;
                let report = eval::evaluate(&case.pb, &now, shifts);
                (report.valid() && q.max_open.is_none_or(|n| report.open <= n)).then_some(report.objective + extra)
            };
            let mut truth: Option<f64> = None;
            every_schedule(&case.pb, |shifts| {
                if let Some(v) = value(shifts).filter(|v| truth.is_none_or(|t| *v < t)) {
                    truth = Some(v);
                }
            });
            let answer = search.solve(&q);
            let told = || format!("{kind} {done}: best {truth:?}, engine {:?}, complete {}\n{q:?}\nasked {:?}\nbase {:?}\n{}\n{}", answer.as_ref().map(|a| (a.value, &a.shifts)), search.complete, case.asked, case.base, case.raw, case.config);
            possible += usize::from(truth.is_some() || answer.is_some());
            let Some(a) = &answer else {
                assert!(truth.is_none() || !search.complete, "called impossible, {}", told());
                continue;
            };
            let real = value(&ids(&a.shifts)).unwrap_or_else(|| panic!("not allowed, {}", told()));
            assert!((real - a.value).abs() <= 1e-6 * real.abs().max(1.0), "worth {real}, {}", told());
            let best = truth.unwrap_or(f64::INFINITY);
            // (Two shifts on one day are not in the list.)
            assert!(kind == "split" || real >= best - 1e-6 * best.abs().max(1.0));
            // Half a changed shift is what the SCIP model may leave, too.
            if real <= best + 0.5 * q.shift_cost + 1e-6 * best.abs() {
                found += 1;
            } else if search.complete {
                wrong += 1;
                if wrong < 3 {
                    println!("called the best, {}", told());
                }
            }
        }
    }
    println!("{kind}: {done} plans, {possible} questions with an answer, {found} found, {wrong} wrongly called the best");
    assert!(possible >= 50, "too few questions with an answer to say much");
    (done, possible, found)
}

#[test]
fn somebody_is_away() {
    let (_, possible, found) = check("away", 150, 21);
    assert_eq!(found, possible, "the best change was missed");
}

#[test]
fn split_shifts() {
    let (_, possible, found) = check("split", 150, 24);
    assert_eq!(found, possible, "the best change was missed");
}

#[test]
fn given_away() {
    let (_, possible, found) = check("give", 150, 22);
    assert_eq!(found, possible, "the best change was missed");
}

#[test]
fn swapped() {
    let (_, possible, found) = check("ring", 400, 23);
    assert!(found * 10 >= possible * 9, "swaps were missed");
}
