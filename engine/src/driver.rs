//! Runs a whole batch: all strategies together, sharing every schedule found.
//!
//! Work is cut into rounds of independent items (a search or some bound steps
//! for one task) with fixed budgets. Threads only decide who computes an item,
//! never what it computes, and results are merged in item order: the same
//! input, seed and thread count give the same schedules. The clock is a safety
//! net that ends the batch early on a slow machine.

use crate::bounds::{Dual, Kind, Prices};
use crate::config::{Rule, Slack, Task};
use crate::eval::{self, Report};
use crate::model::Model;
use crate::out;
use crate::patterns::Pattern;
use crate::problem::Problem;
use crate::search::{Found, Mix, Params, Search};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct Options {
    pub time_limit: f64,
    pub threads: usize,
    pub seed: u64,
    /// How much longer than usual to go on without progress: 1 = the usual patience.
    /// More time alone changes little, because tasks stop when they no longer improve.
    pub patience: u32,
}

/// Set from outside: end the batch now, with the best schedules so far.
pub static STOP: AtomicBool = AtomicBool::new(false);

type Emit<'e> = &'e (dyn Fn(Value) + Sync);

struct Track<'p> {
    task: &'p Task,
    model: Model<'p>,
    best: Option<Found>,
    report: Option<Report>,
    /// Bound on the objective without demand slack, and on open slots.
    rest: f64,
    open: f64,
    infeasible: bool,
    finished: bool,
    /// Search rounds since the last improvement, and in total.
    stale: u32,
    rounds: u32,
    /// Attempts at a first schedule. Counted for all tasks with the same rules
    /// together (`class`): what is valid for one of them is valid for all.
    tries: u32,
    class: usize,
    bound_steps: u32,
    /// Searches of the class since its fewest open slots went down (see `scarce`).
    open_stale: u32,
    /// Saved prices of the two bounds (objective, open).
    prices: [Option<Prices>; 2],
}

impl Track<'_> {
    /// Proven lower bound of the objective (negative infinity = none).
    fn bound(&self) -> f64 {
        match self.task.demand {
            Rule::Hard => self.rest,
            Rule::Soft(w) => self.rest + w * (self.open - 1e-4).ceil().max(0.0),
        }
    }
    fn value(&self) -> Option<f64> {
        self.best.as_ref().map(|b| b.value)
    }
    /// What open demand costs in a schedule with this many open slots.
    fn soft(&self, open: i64) -> f64 {
        match self.task.demand {
            Rule::Soft(w) => w * open as f64,
            Rule::Hard => 0.0,
        }
    }
    /// The size of the best value without the price of open demand, which is so
    /// high that nothing else would show beside it.
    fn scale(&self) -> f64 {
        self.value().map_or(1.0, |v| (v - self.soft(self.open_slots())).abs().max(1.0))
    }
    /// The best schedule reached the bound (to 0.02%).
    fn proven(&self) -> bool {
        self.value().is_some_and(|v| v <= self.bound() + 2e-4 * self.scale())
    }
    fn open_slots(&self) -> i64 {
        self.report.as_ref().map_or(0, |r| r.open)
    }
    /// Demand is open that is not known to be unavoidable.
    fn avoidable(&self) -> bool {
        let open = self.open_slots();
        open > 0 && (self.open - 1e-4).ceil() < open as f64
    }
    /// Search rounds without an improvement until the task is left as it is:
    /// a value known to lie near the best possible is given up on sooner.
    fn patience(&self, times: u32) -> u32 {
        let near = self.value().is_some_and(|v| v <= self.bound() + self.task.gap * self.scale());
        match (near, self.task.raise_caps) {
            (true, _) => times * NEAR_PATIENCE,
            (false, false) => times * PATIENCE,
            (false, true) => times.max(5) * PATIENCE,
        }
    }
    /// SCIP's relative gap.
    fn gap(&self) -> f64 {
        let Some(v) = self.value() else { return f64::INFINITY };
        let b = self.bound();
        if (v - b).abs() <= 1e-6 * v.abs().max(1.0) {
            0.0
        } else if v * b <= 0.0 || !b.is_finite() {
            f64::INFINITY
        } else {
            (v - b).abs() / v.abs().min(b.abs())
        }
    }
}

enum Item {
    Search { track: usize, start: Option<Arc<Vec<Pattern>>>, par: Params, penalty: f64, seed: u64 },
    Bound { track: usize, kind: Kind, steps: u32, upper: f64 },
}

enum Done {
    Search { track: usize, best: Option<Found> },
    Bound { track: usize, kind: Kind, prices: Prices },
}

struct Batch<'p, 'e> {
    pb: &'p Problem,
    opt: &'p Options,
    tracks: Vec<Track<'p>>,
    emit: Emit<'e>,
    began: Instant,
    seeds: u64,
    /// Work spent on open demand together, by all classes.
    open_work: u64,
}

/// `start`: pattern ids of a schedule somebody else found.
pub fn solve(pb: &Problem, tasks: &[Task], opt: &Options, start: Option<&[u32]>, began: Instant, emit: Emit) {
    let mut keys: Vec<String> = Vec::new();
    let mut class_of = |task: &Task| {
        let key = task.rules_key();
        keys.iter().position(|k| *k == key).unwrap_or_else(|| {
            keys.push(key);
            keys.len() - 1
        })
    };
    let tracks = tasks
        .iter()
        .map(|task| Track {
            class: class_of(task),
            task,
            model: Model::new(pb, task),
            best: None,
            report: None,
            rest: f64::NEG_INFINITY,
            open: 0.0,
            infeasible: false,
            finished: false,
            stale: 0,
            rounds: 0,
            tries: 0,
            bound_steps: 0,
            open_stale: 0,
            prices: [None, None],
        })
        .collect();
    let mut batch = Batch { pb, opt, tracks, emit, began, seeds: opt.seed.wrapping_mul(0x1_0000), open_work: 0 };
    if let Some(ids) = start {
        batch.share(&Found { value: 0.0, missing: 0.0, shifts: ids.iter().map(|i| pb.patterns[*i as usize]).collect() });
    }
    batch.run();
}

/// Candidate prices one feasibility attempt may spend in its first round.
const FIND_WORK: u64 = 1_000_000;
/// The same for one improvement search, per person and day of the plan, and its
/// limits: a small plan is better served by several short searches.
const CELL_WORK: u64 = 8_000;
const ROUND_WORK: (u64, u64) = (600_000, 2_500_000);
/// Searches without an improvement before a task is left as it is.
const PATIENCE: u32 = 12;
const NEAR_PATIENCE: u32 = 4;
/// While demand stays open nothing else counts, and it is the same question for
/// every task with the same rules: they search for it together, this much longer
/// per search, until so many searches did not close another slot or this much
/// work went into it. The rest of the time belongs to the tasks' own goals.
const OPEN_WORK: u64 = 4;
const OPEN_PATIENCE: u32 = 16;
const OPEN_BUDGET: u64 = 40_000_000;
/// Searches for a task that does not ask for hours, even when its value is proven.
const HOURS_ROUNDS: u32 = 6;
const BOUND_STEPS: u32 = 1500;
/// A bound that a block of steps moved by less than this share of what is
/// missing is left as it is.
const BOUND_PROGRESS: f64 = 0.03;
/// Attempts at a class of rules that no schedule was found for.
const FIND_TRIES: u32 = 24;

impl<'p> Batch<'p, '_> {
    fn elapsed(&self) -> f64 {
        self.began.elapsed().as_secs_f64()
    }

    fn late(&self) -> bool {
        self.elapsed() >= self.opt.time_limit || STOP.load(Ordering::Relaxed)
    }

    fn next_seed(&mut self) -> u64 {
        self.seeds += 1;
        self.seeds
    }

    fn run(&mut self) {
        // Round 0: bounds, which also find contradictions.
        let first: Vec<Item> = (0..self.tracks.len())
            .flat_map(|t| {
                [Item::Bound { track: t, kind: Kind::Open, steps: 60, upper: 1.0 }, Item::Bound { track: t, kind: Kind::Objective, steps: 0, upper: 0.0 }]
            })
            .collect();
        self.work_off(first);
        while !self.late() && self.round() {}
        for t in 0..self.tracks.len() {
            self.finish(t);
        }
    }

    // ------------------------------------------------------------ rounds

    /// One round: look for a first schedule where there is none, improve the
    /// others, tighten bounds that are not met yet. False = nothing left to do.
    fn round(&mut self) -> bool {
        let mut items = Vec::new();
        let open: Vec<usize> = (0..self.tracks.len()).filter(|t| !self.tracks[*t].finished).collect();
        let (mut missing, mut improve) = (Vec::new(), Vec::new());
        for t in open {
            let track = &self.tracks[t];
            let done = match track.best {
                None => track.infeasible || track.tries >= FIND_TRIES,
                Some(_) => track.task.feasibility || track.proven() && !(track.model.hours_unasked() && track.rounds < HOURS_ROUNDS) || track.stale >= track.patience(self.opt.patience) || self.no_raise_pays(track),
            };
            if done {
                self.finish(t);
            } else if track.best.is_none() {
                missing.push(t);
            } else {
                improve.push(t);
            }
        }
        let mut scarce: Vec<Vec<usize>> = Vec::new();
        improve.retain(|t| {
            let track = &self.tracks[*t];
            let together = track.avoidable() && track.open_stale < self.opt.patience * OPEN_PATIENCE && self.open_work < u64::from(self.opt.patience) * OPEN_BUDGET;
            if together {
                match scarce.iter_mut().find(|s| self.tracks[s[0]].class == track.class) {
                    Some(s) => s.push(*t),
                    None => scarce.push(vec![*t]),
                }
            }
            !together
        });
        if !scarce.is_empty() {
            for k in 0..scarce.len().max(self.opt.threads) {
                let tasks = &scarce[k % scarce.len()];
                let n = self.tracks[tasks[0]].open_stale as usize + k / scarce.len();
                let t = tasks[self.tracks[tasks[0]].rounds as usize % tasks.len()];
                self.improve_item(t, n, OPEN_WORK, &mut items);
                if let Some(Item::Search { par, .. }) = items.last() {
                    self.open_work += par.work;
                }
            }
            for tasks in &scarce {
                items.push(Item::Bound { track: tasks[0], kind: Kind::Open, steps: 250, upper: self.tracks[tasks[0]].open_slots() as f64 });
            }
        }
        // Threads the open tasks leave idle search again, from other schedules.
        for k in 0..improve.len().max(if improve.is_empty() { 0 } else { self.opt.threads }) {
            self.improve_item(improve[k % improve.len()], k / improve.len(), 1, &mut items);
        }
        for &t in &improve {
            self.bound_items(t, &mut items);
        }
        if !missing.is_empty() {
            // The threads go around the rule classes that have no schedule yet,
            // and inside a class around its tasks.
            let mut classes: Vec<usize> = Vec::new();
            for &t in &missing {
                if !classes.contains(&self.tracks[t].class) {
                    classes.push(self.tracks[t].class);
                }
            }
            for k in 0..classes.len().max(self.opt.threads) {
                let class = classes[k % classes.len()];
                let mine: Vec<usize> = missing.iter().copied().filter(|t| self.tracks[*t].class == class).collect();
                let tries = self.tracks[mine[0]].tries;
                let t = mine[tries as usize % mine.len()];
                items.push(self.find_item(t, tries as usize));
                if tries > 0 && k < classes.len() {
                    items.push(Item::Bound { track: mine[0], kind: Kind::Open, steps: 300, upper: 1.0 });
                }
                for t in mine {
                    self.tracks[t].tries += 1;
                }
            }
        }
        if items.is_empty() {
            return false;
        }
        self.work_off(items);
        true
    }

    /// The raised-caps alternative is only offered where going over a cap gives
    /// somebody missing hours. When a schedule within the caps already gives
    /// everybody their target, nothing it could find would be shown. The same
    /// conditions as meta_algorithm.raised_caps_decision.
    fn no_raise_pays(&self, track: &Track) -> bool {
        let task = track.task;
        let other_reasons = task.demand != Rule::Hard
            || !task.fairness.is_empty()
            || task.unpleasant
            || (task.w_relation_preferred > 0.0 && self.pb.inst.relations.iter().any(|r| r.preferred))
            || task.coworkers.iter().any(|c| c.2 < 0.0);
        task.raise_caps
            && !other_reasons
            && self.tracks.iter().any(|t| {
                t.task.slack == Slack::None
                    && !t.task.raise_caps
                    && !t.task.relax_relations
                    && !t.task.feasibility
                    && t.report.as_ref().is_some_and(|r| r.undertime <= 1e-9)
            })
    }

    fn any_schedule(&self) -> Option<Arc<Vec<Pattern>>> {
        // The one with the fewest open slots is the best place to start from.
        self.tracks
            .iter()
            .filter_map(|t| Some((t.report.as_ref()?.open, t.best.as_ref()?)))
            .min_by_key(|x| x.0)
            .map(|(_, b)| Arc::new(b.shifts.clone()))
    }

    fn find_item(&mut self, t: usize, k: usize) -> Item {
        let seed = self.next_seed();
        let track = &self.tracks[t];
        let model = &track.model;
        let tries = track.tries;
        let start = if k % 2 == 0 { self.any_schedule() } else { None };
        let scale = model.slot_scale.max(0.25);
        // Rules for sale make open demand look cheap: raise its price each time.
        let push = [1.0, 4.0, 1.0, 16.0, 4.0, 64.0][tries as usize / 2 % 6];
        Item::Search {
            track: t,
            start,
            par: Params {
                work: FIND_WORK << (tries / 4).min(4),
                hot: 2.0 * scale,
                cold: 0.1 * scale,
                skip: 0.03,
                mix: Mix { wild: if k % 2 == 0 { 0.2 } else { 0.4 }, ration: [0.01, 0.05, 0.02, 0.01][k % 4], ..Mix::default() },
                goal: f64::INFINITY,
            },
            penalty: 4.0 * model.cover_scale.max(0.25).max(model.rule_scale) * push,
            seed,
        }
    }

    /// The `copy`-th search for task t in this round, `longer` times the usual work.
    fn improve_item(&mut self, t: usize, copy: usize, longer: u64, items: &mut Vec<Item>) {
        let seed = self.next_seed();
        let track = &self.tracks[t];
        let own = track.best.as_ref().map(|b| Arc::new(b.shifts.clone()));
        let start = match copy % 4 {
            1 => self.other_schedule(t, seed).or(own),
            2 => None,
            _ => own,
        };
        let model = &track.model;
        let scale = model.slot_scale.max(0.25);
        let round = track.rounds as usize + copy;
        // Hot rounds look elsewhere, cool ones polish.
        let hot = [2.0, 1.0, 4.0, 0.5, 2.0, 1.0][round % 6];
        let wild = [0.3, 0.6][round % 2];
        // No mix of moves is best for every plan: they take turns.
        // Above the caps nothing but people's hours says how many work: there the
        // moves for hours do more.
        let mixes = if track.task.raise_caps {
            [(0.3, 0.2, 0.15, 0.15), (0.3, 0.2, 0.0, 0.0), (0.3, 0.2, 0.1, 0.3), (0.4, 0.1, 0.1, 0.02)]
        } else {
            [(0.3, 0.2, 0.0, 0.0), (0.3, 0.2, 0.15, 0.15), (0.0, 0.0, 0.0, 0.0), (0.4, 0.1, 0.1, 0.02)]
        };
        let (stretch, swap, share_out, refit) = mixes[round % 4];
        // Some searches pass gaps on from person to person. Not all of them: that
        // costs time, and on most plans the other moves close as many.
        let chain = if track.avoidable() && round % 4 == 1 { 0.3 } else { 0.0 };
        let ration = if chain > 0.0 { 0.005 } else { [0.01, 0.02, 0.005, 0.0][(round / 2) % 4] };
        let goal = track.bound();
        // Rules for sale make open demand look cheap beside its real price: where
        // it is not known to be unavoidable, some rounds raise it.
        let push = if track.avoidable() { [1.0, 8.0, 64.0, 1.0][round % 4] } else { 1.0 };
        items.push(Item::Search {
            track: t,
            start,
            par: Params {
                work: (CELL_WORK * (model.np * model.nd) as u64).clamp(ROUND_WORK.0, ROUND_WORK.1) * longer,
                hot: hot * scale,
                cold: 0.05 * scale,
                skip: 0.03,
                mix: Mix { wild, ration, stretch, swap, share_out, refit, chain, ..Mix::default() },
                goal: if model.hours_unasked() { f64::NEG_INFINITY } else { goal + 1e-4 * track.scale() },
            },
            penalty: 4.0 * model.cover_scale.max(0.25).max(model.rule_scale) * push,
            seed,
        });
    }

    /// The best schedule of another task with the same rules.
    fn other_schedule(&self, t: usize, pick: u64) -> Option<Arc<Vec<Pattern>>> {
        let mine = &self.tracks[t];
        let own = mine.value()?;
        let others: Vec<&Found> = self
            .tracks
            .iter()
            .filter(|o| o.class == mine.class && !std::ptr::eq(*o, mine))
            .filter_map(|o| o.best.as_ref())
            .filter(|b| b.value != own)
            .collect();
        Some(Arc::new(others.get(pick as usize % others.len().max(1))?.shifts.clone()))
    }

    fn bound_items(&self, t: usize, items: &mut Vec<Item>) {
        let track = &self.tracks[t];
        if track.bound_steps < BOUND_STEPS {
            let open = track.open_slots();
            let soft = track.soft(open);
            let upper = track.value().unwrap_or(0.0) - soft;
            items.push(Item::Bound { track: t, kind: Kind::Objective, steps: 250, upper });
            if soft > 0.0 && track.avoidable() {
                items.push(Item::Bound { track: t, kind: Kind::Open, steps: 250, upper: open as f64 });
            }
        }
    }

    // ------------------------------------------------------------ items

    fn work_off(&mut self, items: Vec<Item>) {
        let next = AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Done>>> = items.iter().map(|_| Mutex::new(None)).collect();
        let deadline = self.opt.time_limit;
        let (tracks, began) = (&self.tracks, self.began);
        let worker = || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(k) else { break };
            let done = compute(tracks, item, &|| began.elapsed().as_secs_f64() >= deadline || STOP.load(Ordering::Relaxed));
            *results[k].lock().expect("a worker panicked") = Some(done);
        };
        let threads = self.opt.threads.clamp(1, items.len().max(1));
        if threads == 1 {
            worker();
        } else {
            std::thread::scope(|scope| {
                for _ in 1..threads {
                    scope.spawn(worker);
                }
                worker();
            });
        }
        let mut fresh = Vec::new();
        for done in results.into_iter().filter_map(|r| r.into_inner().expect("a worker panicked")) {
            match done {
                Done::Bound { track, kind, prices } => {
                    let best = prices.best;
                    let t = &mut self.tracks[track];
                    t.prices[kind as usize] = Some(prices);
                    if kind == Kind::Objective {
                        let missing = t.value().map_or(f64::INFINITY, |v| v - t.soft(t.open_slots()) - t.rest);
                        t.bound_steps += 250;
                        if t.bound_steps > 500 && best - t.rest < BOUND_PROGRESS * missing {
                            t.bound_steps = BOUND_STEPS;
                        }
                        t.rest = t.rest.max(best);
                    }
                    let staffed_only = matches!(t.task.demand, Rule::Hard);
                    let class = t.class;
                    if kind == Kind::Open {
                        // Open slots are counted under the hard rules alone.
                        for t in self.tracks.iter_mut().filter(|t| t.class == class) {
                            t.open = t.open.max(best);
                        }
                    }
                    if best == f64::INFINITY || kind == Kind::Open && staffed_only && best > 1e-4 {
                        // The same rules, the same answer.
                        for t in self.tracks.iter_mut().filter(|t| t.class == class) {
                            t.infeasible = true;
                        }
                    }
                }
                Done::Search { track, best } => {
                    self.tracks[track].rounds += 1;
                    self.tracks[track].stale += 1;
                    let class = self.tracks[track].class;
                    for t in self.tracks.iter_mut().filter(|t| t.class == class) {
                        t.open_stale += 1;
                    }
                    if let Some(found) = best {
                        fresh.push((track, found));
                    }
                }
            }
        }
        for (_, found) in fresh {
            self.share(&found);
        }
    }

    /// Offer a schedule to every task: it counts wherever it is valid and better.
    fn share(&mut self, found: &Found) {
        let ids: Vec<u32> =
            found.shifts.iter().map(|q| self.pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)]).collect();
        for t in 0..self.tracks.len() {
            let track = &mut self.tracks[t];
            if track.finished {
                continue;
            }
            let report = eval::evaluate(self.pb, track.task, &ids);
            if !report.valid() {
                continue;
            }
            let value = report.objective;
            // An empty plan is a valid answer while demand may stay open, but nothing
            // to look at: the first one with shifts is announced, too.
            let first = track.best.as_ref().is_none_or(|b| b.shifts.is_empty()) && !(track.best.is_some() && ids.is_empty());
            let old = track.value().unwrap_or(f64::INFINITY);
            // The second term: rounding in sums of very large prices.
            let slip = 1e-7 * track.scale() + 1e-12 * old.abs().min(1e15);
            let missing = if track.model.hours_unasked() { report.undertime } else { 0.0 };
            let fuller = track.best.as_ref().is_some_and(|b| value <= old + slip && missing < b.missing - 1e-6);
            if value < old - slip || fuller {
                if value < old - 1e-4 * track.scale() {
                    track.stale = 0;
                }
                if track.report.as_ref().is_none_or(|r| report.open < r.open) {
                    track.open_stale = 0;
                }
                track.best = Some(Found { value, missing, shifts: found.shifts.clone() });
                track.report = Some(report);
                if first && !track.task.feasibility {
                    self.announce(t, &ids);
                }
            }
        }
    }

    // ------------------------------------------------------------ output

    fn announce(&self, t: usize, ids: &[u32]) {
        let track = &self.tracks[t];
        let report = track.report.as_ref().expect("a schedule has a report");
        (self.emit)(json!({
            "event": "incumbent",
            "task": track.task.name,
            "status": "feasible",
            "objective": report.objective,
            "bound": number(track.bound()),
            "seconds": self.elapsed(),
            "assigned": out::assigned(self.pb, ids),
            "slacks": out::slacks(report),
        }));
    }

    fn finish(&mut self, t: usize) {
        if self.tracks[t].finished {
            return;
        }
        self.tracks[t].finished = true;
        let track = &self.tracks[t];
        let mut line = json!({
            "event": "task_finished",
            "task": track.task.name,
            "status": if track.infeasible { "infeasible" } else { "not_found" },
            "objective": null,
            "bound": number(track.bound()),
            "seconds": self.elapsed(),
        });
        if let (Some(best), Some(report)) = (&track.best, &track.report) {
            let ids: Vec<u32> =
                best.shifts.iter().map(|q| self.pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)]).collect();
            let gap = if track.task.feasibility { 0.0 } else { track.gap() };
            line["status"] = json!(if gap <= track.task.gap.max(1e-9) { "optimal" } else { "feasible" });
            line["objective"] = json!(report.objective);
            line["gap"] = number(gap);
            line["open"] = json!(report.open);
            line["undertime"] = json!(report.undertime);
            line["rounds"] = json!(track.rounds);
            line["assigned"] = out::assigned(self.pb, &ids);
            line["slacks"] = out::slacks(report);
            line["cap_raise_rows"] = out::raises(report);
            line["relation_breach_rows"] = out::breaches(report);
        }
        (self.emit)(line);
    }
}

fn number(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

fn compute(tracks: &[Track], item: &Item, late: &dyn Fn() -> bool) -> Done {
    match item {
        Item::Search { track, start, par, penalty, seed } => {
            let mut search = Search::new(&tracks[*track].model, *penalty, *seed);
            search.load(start.as_ref().map_or(&[], |s| s.as_slice()));
            search.construct(par.skip);
            search.run(par, late);
            Done::Search { track: *track, best: search.best }
        }
        Item::Bound { track, kind, steps, upper } => {
            let track_ref = &tracks[*track];
            let mut dual = match &track_ref.prices[*kind as usize] {
                Some(prices) => Dual::resume(&track_ref.model, *kind, prices.clone()),
                None => Dual::new(&track_ref.model, *kind),
            };
            dual.improve(*steps, *upper, late);
            Done::Bound { track: *track, kind: *kind, prices: dual.save() }
        }
    }
}
