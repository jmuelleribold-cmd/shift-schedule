//! The smallest change to a published schedule that covers what somebody cannot
//! work (solver/core/repair.py, "REPAIR MODE" of the SCIP model).
//!
//! Every rule about hours, rest and days concerns one person alone; people meet
//! only in the head counts. So the search asks one question at a time: who covers
//! this open slot, or does it stay open? Whoever covers it may have to give up a
//! shift of their own, which opens the next slot; where a job has no room for one
//! more, somebody else may have to leave first. That way each change is met once,
//! and with every answer tried the best one is proven. Where that takes too long,
//! `walk` goes on with a random search from the best change found so far.
//!
//! A swap round several people (A's shift to B, B's to C, C's back to A) has more
//! structure than that: what somebody can take in exchange for what does not depend
//! on the others. `ring` lists these exchanges once and looks for the cheapest closed
//! way through them.

use crate::eval;
use crate::model::{Model, BIG};
use crate::patterns::Pattern;
use crate::payload::NONE;
use crate::rng::Rng;
use crate::state::{Penalty, State};
use std::collections::HashSet;
use std::time::Instant;

/// Changes that differ by less than this in the preferences alone count as equal
/// (half a changed shift, the absolute gap of the SCIP model).
const SAME: f64 = 0.5;
/// Answers tried per open slot, in rounds: the promising ones first, then all.
const WIDTHS: [usize; 3] = [3, 12, usize::MAX];
/// Seconds the slot by slot search may take before the walk takes over.
const EXACT_SECONDS: f64 = 0.3;
/// The walk (`Repair::walk`): threads, steps of one round, rounds without anything
/// better before a thread stops, and its temperature on the scale of the task's
/// price of an open slot.
const WALKERS: u64 = 4;
const ROUND: u32 = 6_000;
const PATIENCE: u32 = 4;
const HOT: f64 = 0.3;
const COLD: f64 = 1e-4;
/// Closed rings looked at beyond the first good one, for the preferences.
const RINGS: usize = 400;

/// What may change, and how (the keys of config["repair"]).
#[derive(Clone, Debug, Default)]
pub struct Query {
    /// Bit d: the shifts of day d may change.
    pub free: u64,
    pub frozen: Vec<bool>,
    pub requester: Vec<bool>,
    /// Of each set at least one person stays untouched.
    pub exclude: Vec<Vec<usize>>,
    pub max_helpers: Option<usize>,
    pub give_away: bool,
    pub trade: bool,
    pub requester_takes: Option<usize>,
    pub exact_helpers: Option<usize>,
    /// Only schedules with at most this many open slots are wanted.
    pub max_open: Option<i64>,
    /// What the requesters asked off, although no pattern stands for it any more.
    pub asked: Vec<Gone>,
    pub person_cost: f64,
    pub shift_cost: f64,
    pub seconds: f64,
}

/// A shift that left the schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gone {
    pub job: u16,
    pub aux: u16,
    pub gs: u16,
    pub ge: u16,
}

impl From<&Pattern> for Gone {
    fn from(q: &Pattern) -> Gone {
        Gone { job: q.job, aux: q.aux, gs: q.gs, ge: q.ge }
    }
}

#[derive(Clone, Debug)]
pub struct Answer {
    pub shifts: Vec<Pattern>,
    pub changed: Vec<usize>,
    /// The objective with the price of the changes.
    pub value: f64,
}

/// What still has to be answered.
#[derive(Clone, Copy, Debug)]
enum Target {
    /// Pool (a job, or nj + a demand group) and slot.
    Slot(usize, usize),
    /// A beginner's shift without supervision, on this day.
    Beginner(usize),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    key: f64,
    gives: [Option<Pattern>; 2],
    takes: Option<Pattern>,
}

pub struct Repair<'m, 'a> {
    m: &'m Model<'a>,
    st: State<'m, 'a>,
    base: Vec<Pattern>,
    q: Query,
    deadline: Instant,
    /// Everything was tried that could be better.
    pub complete: bool,
    pub nodes: u64,
    width: usize,
    added: Vec<Pattern>,
    removed: Vec<Pattern>,
    /// Changes per person.
    touched: Vec<u32>,
    left_open: HashSet<(usize, usize)>,
    /// Who could cover a slot of a pool at all, whatever they give up (bit = person).
    able: Vec<u128>,
    /// The most slots each person can work beyond what they work now.
    spare: Vec<i64>,
    /// Open slots of the schedule minus the ones that are staffed twice: every one
    /// closed below that takes somebody's spare time.
    needed: i64,
    /// Pools one worked slot can count in.
    pools_a_slot: i64,
    /// This pass: at most so many helpers and open slots.
    most: usize,
    limit: i64,
    best: Option<Answer>,
}

impl<'m, 'a> Repair<'m, 'a> {
    /// Err: the schedule breaks a rule already, which only a full model can mend.
    pub fn new(m: &'m Model<'a>, base: &[Pattern]) -> Result<Repair<'m, 'a>, String> {
        let ids: Vec<u32> = base.iter().map(|q| m.pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)]).collect();
        let report = eval::evaluate(m.pb, m.task, &ids);
        // Somebody's absence may have left a beginner alone: that can be repaired.
        if let Some((rule, _)) = report.hard.iter().find(|(rule, _)| *rule != "supervision") {
            return Err(format!("the schedule breaks a rule already: {rule}"));
        }
        let crate::config::Rule::Soft(open) = m.task.demand else { return Err("demand is not relaxed".into()) };
        let mut st = State::new(m, Penalty::new(m, open));
        for q in base {
            st.insert(q);
        }
        Ok(Repair {
            m,
            st,
            base: base.to_vec(),
            q: Query::default(),
            deadline: Instant::now(),
            complete: true,
            nodes: 0,
            width: 1,
            added: Vec::new(),
            removed: Vec::new(),
            touched: vec![0; m.np],
            left_open: HashSet::new(),
            able: Vec::new(),
            spare: Vec::new(),
            needed: 0,
            pools_a_slot: 1 + m.groups_of.iter().map(Vec::len).max().unwrap_or(0) as i64,
            most: usize::MAX,
            limit: i64::MAX,
            best: None,
        })
    }

    pub fn open(&self) -> i64 {
        self.st.units.open
    }

    /// (pinned shifts, patterns that may change) of a query.
    pub fn size(&self, q: &Query) -> (usize, usize) {
        let base: HashSet<&Pattern> = self.base.iter().filter(|s| q.free >> s.day & 1 == 1).collect();
        let new = self.m.pb.patterns.iter().filter(|s| q.free >> s.day & 1 == 1 && !q.frozen[s.person as usize] && !base.contains(s));
        (self.base.len() - base.len(), base.len() + new.count())
    }

    pub fn solve(&mut self, q: &Query) -> Option<Answer> {
        self.q = q.clone();
        self.deadline = Instant::now() + std::time::Duration::from_secs_f64(q.seconds);
        self.best = None;
        self.complete = true;
        self.nodes = 0;
        self.most = usize::MAX;
        self.limit = q.max_open.unwrap_or(i64::MAX);
        let fits = q.max_open.is_some() && q.trade && q.requester_takes == Some(1);
        if let (true, Some(n), 1) = (fits, q.exact_helpers, q.requester.iter().filter(|r| **r).count()) {
            self.ring(n);
        } else {
            self.look_ahead();
            self.search();
        }
        self.best.take()
    }

    /// First whether everything can be covered, with one helper, with two, and so on;
    /// only then what is best with something left open.
    fn search(&mut self) {
        let wanted = self.limit;
        let helpers = self.q.max_helpers.unwrap_or(usize::MAX).min(self.q.exact_helpers.unwrap_or(usize::MAX)).min(self.m.np);
        self.most = helpers;
        self.limit = i64::MAX;
        self.width = usize::MAX;
        let least = self.least_open(&self.view()).0;
        if least > wanted {
            return;
        }
        let end = self.deadline;
        // Shapes are small enough to try everything.
        let free = !self.q.trade && !self.q.give_away && self.q.requester_takes.is_none() && self.q.exact_helpers.is_none();
        let slice = |s: &mut Self| {
            if free {
                s.deadline = end.min(Instant::now() + std::time::Duration::from_secs_f64(EXACT_SECONDS));
            }
        };
        slice(self);
        self.limit = least.max(0);
        for most in self.q.exact_helpers.unwrap_or(0).min(helpers)..=helpers {
            self.most = most;
            self.node();
            if self.best.is_some() || !self.complete {
                break;
            }
        }
        // Several shifts a day give one person ways to change that are not tried one
        // slot at a time: only a cover for a single shift is sure to be the least.
        let simple = |a: &Answer| a.changed.len() == 1 && a.shifts.iter().filter(|q| !self.base.contains(q)).count() + self.base.iter().filter(|q| !a.shifts.contains(q)).count() == 1;
        if free && self.m.task.accurate && !self.best.as_ref().is_some_and(simple) {
            self.complete = false;
        }
        if self.complete && (self.best.is_some() || self.limit >= wanted) {
            self.deadline = end;
            return;
        }
        self.most = helpers;
        self.limit = wanted;
        for width in WIDTHS {
            slice(self);
            self.width = width;
            self.complete = true;
            self.node();
            if self.complete || self.late() {
                break;
            }
        }
        self.deadline = end;
        // Two people who each have to leave before the other's shift fits are not
        // found one slot at a time.
        self.complete &= !(free && self.crowded());
        if free && !self.complete {
            self.walk_together();
        }
    }

    /// Does a limit on the head count stand in the way of anything that may change?
    fn crowded(&self) -> bool {
        self.st.all().iter().any(|q| self.q.free >> q.day & 1 == 1 && (q.rs..q.re).any(|g| self.st.is_full(q.job as usize, g as usize)))
    }

    fn late(&mut self) -> bool {
        let late = Instant::now() >= self.deadline;
        if late {
            self.complete = false;
        }
        late
    }

    // ------------------------------------------------------------ changes

    fn give(&mut self, q: Pattern) {
        self.st.remove(&q);
        self.removed.push(q);
        self.touched[q.person as usize] += 1;
    }

    fn take(&mut self, q: Pattern) {
        self.st.insert(&q);
        self.added.push(q);
        self.touched[q.person as usize] += 1;
    }

    fn apply(&mut self, step: &Step) {
        for q in step.gives.into_iter().flatten() {
            self.give(q);
        }
        if let Some(q) = step.takes {
            self.take(q);
        }
    }

    fn revert(&mut self, step: &Step) {
        if let Some(q) = step.takes {
            self.st.remove(&q);
            self.added.pop();
            self.touched[q.person as usize] -= 1;
        }
        for q in step.gives.into_iter().flatten().collect::<Vec<_>>().into_iter().rev() {
            self.st.insert(&q);
            self.removed.pop();
            self.touched[q.person as usize] -= 1;
        }
    }

    fn change_cost(&self) -> f64 {
        let people = self.touched.iter().filter(|n| **n > 0).count();
        self.q.person_cost * people as f64 + self.q.shift_cost * (self.added.len() + self.removed.len()) as f64
    }

    fn helpers(&self) -> usize {
        self.touched.iter().zip(&self.q.requester).filter(|(n, r)| **n > 0 && !**r).count()
    }

    /// May p change (more)?
    fn may_change(&self, p: usize) -> bool {
        if self.touched[p] > 0 {
            return self.q.requester[p] || !(self.q.trade || self.q.give_away);
        }
        if !self.q.requester[p] && self.helpers() >= self.most {
            return false;
        }
        !self.q.exclude.iter().any(|set| set.iter().all(|x| *x == p || self.touched[*x] > 0) && set.contains(&p))
    }

    fn may_take(&self, p: usize) -> bool {
        if self.q.frozen[p] || !self.may_change(p) {
            return false;
        }
        match self.q.requester_takes.filter(|_| self.q.requester[p]) {
            Some(n) => self.added.iter().filter(|q| q.person as usize == p).count() < n,
            None => true,
        }
    }

    /// The shifts of the published schedule p could still give up.
    fn own(&self, p: usize) -> Vec<Pattern> {
        let m = self.m;
        let mut out = Vec::new();
        for d in (0..m.nd).filter(|d| self.q.free >> d & 1 == 1) {
            for q in self.st.cells[p * m.nd + d].shifts() {
                if !self.added.contains(q) && m.pin_of(q).is_none() {
                    out.push(*q);
                }
            }
        }
        out
    }

    // ------------------------------------------------------------ one slot at a time

    /// Keep the schedule as it stands now, if it is one and better.
    fn note(&mut self) {
        let u = &self.st.units;
        if u.supervision > 0 || u.relation > 0 || u.count > 0 || u.open > self.limit {
            return;
        }
        if self.helpers() > self.most || self.q.exact_helpers.is_some_and(|n| self.helpers() != n) {
            return;
        }
        if self.q.exclude.iter().any(|set| set.iter().all(|p| self.touched[*p] > 0)) {
            return;
        }
        if let Some(n) = self.q.requester_takes {
            let takes = |p: usize| self.added.iter().filter(|q| q.person as usize == p).count();
            let short = (0..self.m.np).find(|p| self.q.requester[*p] && takes(*p) != n);
            if let Some(p) = short {
                if takes(p) < n {
                    self.take_anything(p);
                }
                return;
            }
        }
        let value = self.st.total() + self.change_cost();
        if self.best.as_ref().is_none_or(|b| value < b.value - 1e-9) {
            let changed = (0..self.m.np).filter(|p| self.touched[*p] > 0).collect();
            self.best = Some(Answer { shifts: self.st.all(), changed, value });
        }
    }

    /// A requester who still has to take a shift although nothing is open.
    fn take_anything(&mut self, p: usize) {
        if !self.may_take(p) {
            return;
        }
        let mut best: Option<(f64, Pattern)> = None;
        for d in (0..self.m.nd).filter(|d| self.q.free >> d & 1 == 1) {
            for id in &self.m.pb.by_day[p * self.m.nd + d] {
                let q = self.m.pb.patterns[*id as usize];
                let cost = self.st.price(&q);
                if cost < BIG * 0.5 && !self.removed.contains(&q) && best.is_none_or(|b| cost < b.0) {
                    best = Some((cost, q));
                }
            }
        }
        if let Some((_, q)) = best {
            let step = Step { key: 0.0, gives: [None; 2], takes: Some(q) };
            self.apply(&step);
            self.note();
            self.revert(&step);
        }
    }

    fn pools(&self, j: usize) -> impl Iterator<Item = usize> + 'm {
        let m = self.m;
        std::iter::once(j).chain(m.groups_of[j].iter().map(move |k| m.nj + k))
    }

    fn reachable(&self, g: usize) -> bool {
        let d = g / self.m.spd as usize;
        (d < self.m.nd && self.q.free >> d & 1 == 1) || (d > 0 && self.q.free >> (d - 1) & 1 == 1)
    }

    /// Fixed for one question: who could cover what, and who has time to spare.
    fn look_ahead(&mut self) {
        let m = self.m;
        let pools = m.nj + m.pb.inst.groups.len();
        self.left_open.clear();
        self.able = vec![0; pools * m.pb.slots];
        self.spare = vec![0; m.np];
        let days: Vec<usize> = (0..m.nd).filter(|d| self.q.free >> d & 1 == 1).collect();
        for p in 0..m.np {
            if self.q.frozen[p] {
                continue;
            }
            let helper = !self.q.requester[p];
            let may_give = !(self.q.give_away && helper) && !(self.q.trade && !helper);
            let own = if may_give { self.own(p) } else { Vec::new() };
            let mut ways: Vec<[Option<Pattern>; 2]> = vec![[None; 2]];
            ways.extend(own.iter().map(|q| [Some(*q), None]));
            if !self.q.trade {
                ways.extend(own.iter().enumerate().flat_map(|(i, a)| own[i + 1..].iter().map(|b| [Some(*a), Some(*b)])));
            }
            let mut open: Vec<u32> = days.iter().flat_map(|d| m.pb.by_day[p * m.nd + d].iter().copied()).collect();
            for gives in ways {
                for q in gives.iter().flatten() {
                    self.st.remove(q);
                }
                open.retain(|id| {
                    let q = &m.pb.patterns[*id as usize];
                    let fits = self.st.fits(q);
                    if fits {
                        let (xs, xe) = q.aux_span();
                        for (job, s, e) in [(q.job, q.rs, q.re), (q.aux, xs, xe)] {
                            if job == NONE {
                                continue;
                            }
                            for pool in std::iter::once(job as usize).chain(m.groups_of[job as usize].iter().map(|k| m.nj + k)) {
                                for at in &mut self.able[pool * m.pb.slots + s as usize..pool * m.pb.slots + e as usize] {
                                    *at |= 1u128.checked_shl(p as u32).unwrap_or(0);
                                }
                            }
                        }
                    }
                    !fits
                });
                for q in gives.iter().flatten().rev() {
                    self.st.insert(q);
                }
            }
            let worked: i64 = self.st.all().iter().filter(|q| q.person as usize == p && days.contains(&(q.day as usize))).map(|q| q.dur() as i64).sum();
            let longest = |d: &usize| m.pb.by_day[p * m.nd + d].iter().map(|id| m.pb.patterns[*id as usize].dur() as i64).max().unwrap_or(0);
            let day = if m.task.accurate { crate::state::PER_DAY as i64 } else { 1 };
            self.spare[p] = (days.iter().map(longest).sum::<i64>() * day - worked).max(0);
            let room = m.target[p] - f64::from(self.st.hours[p]);
            if m.hard_hours && room.is_finite() {
                self.spare[p] = self.spare[p].min((room + 1e-5).floor().max(0.0) as i64);
            }
        }
        // Every slot that stays covered takes somebody's time on the days that may
        // change, or a shift of the other days.
        let mut fixed = vec![0i32; m.nj * m.pb.slots];
        self.needed = 0;
        for q in self.st.all() {
            if days.contains(&(q.day as usize)) {
                self.needed -= self.pools_a_slot * q.dur() as i64;
                continue;
            }
            let (xs, xe) = q.aux_span();
            (q.rs..q.re).for_each(|g| fixed[q.job as usize * m.pb.slots + g as usize] += 1);
            (xs..xe).for_each(|g| fixed[q.aux as usize * m.pb.slots + g as usize] += 1);
        }
        for (at, need) in m.pb.need.iter().enumerate() {
            self.needed += i64::from((need.min - fixed[at]).max(0));
        }
        for (at, need) in m.pb.group_need.iter().enumerate() {
            let (k, g) = (at / m.pb.slots, at % m.pb.slots);
            let staffed: i32 = m.pb.inst.groups[k].jobs.iter().map(|j| fixed[j * m.pb.slots + g]).sum();
            self.needed += i64::from((need.min - staffed).max(0));
        }
    }

    /// Who may still take a shift, as bits; the open slots nobody of them can cover
    /// count as left open.
    fn view(&self) -> View {
        let m = self.m;
        let mut who = 0u128;
        for p in 0..m.np {
            if self.may_take(p) {
                who |= 1u128.checked_shl(p as u32).unwrap_or(0);
            }
        }
        let everybody = m.np > 128;
        let mut view = View { left: 0, hardest: None };
        let mut fewest = u32::MAX;
        if self.st.units.open == 0 {
            return view;
        }
        for pool in 0..m.nj + m.pb.inst.groups.len() {
            for g in 0..m.pb.slots {
                let lacks = self.st.lacks(pool, g);
                if lacks == 0 {
                    continue;
                }
                let n = if everybody { 129 } else { (self.able[pool * m.pb.slots + g] & who).count_ones() };
                if n == 0 || !self.reachable(g) || (!self.left_open.is_empty() && self.left_open.contains(&(pool, g))) {
                    view.left += i64::from(lacks);
                } else if n < fewest {
                    (fewest, view.hardest) = (n, Some((pool, g)));
                }
            }
        }
        view
    }

    /// The fewest open slots any schedule from here on has, and what it costs in
    /// people to get there at least.
    fn least_open(&self, view: &View) -> (i64, f64) {
        let mut time: i64 = (0..self.m.np).filter(|p| self.touched[*p] > 0 || self.q.requester[*p]).map(|p| self.spare[p]).sum();
        let mut others: Vec<i64> = (0..self.m.np).filter(|p| self.touched[*p] == 0 && !self.q.requester[*p] && self.may_change(*p)).map(|p| self.spare[p]).collect();
        others.sort_unstable_by(|a, b| b.cmp(a));
        others.truncate(self.most.saturating_sub(self.helpers()));
        let open = |time: i64| view.left.max(self.needed - self.pools_a_slot * time);
        let (mut least, mut value) = (open(time), self.st.pen.open * open(time) as f64);
        for (k, more) in others.iter().enumerate() {
            time += more;
            least = least.min(open(time));
            value = value.min(self.st.pen.open * open(time) as f64 + self.q.person_cost * (k + 1) as f64);
        }
        (least, value)
    }

    /// Can anything from here on be good enough, and better than the best so far?
    fn hopeful(&self, view: &View) -> bool {
        let (least, value) = self.least_open(view);
        if least > self.limit {
            return false;
        }
        let Some(best) = &self.best else { return true };
        let u = &self.st.units;
        let more = u.open > view.left || u.supervision > 0;
        let rules = self.st.penalties() - self.st.pen.open * u.open as f64;
        let rest = self.st.total() - self.st.penalties() + if self.most == 0 { rules } else { 0.0 };
        rest + value + self.change_cost() + if more { self.q.shift_cost } else { 0.0 } < best.value - SAME * self.q.shift_cost
    }

    fn node(&mut self) {
        self.nodes += 1;
        if self.nodes & 15 == 0 && self.late() {
            return;
        }
        self.note();
        let view = self.view();
        if !self.hopeful(&view) {
            return;
        }
        let target = match (self.st.first_missed(), view.hardest) {
            (Some(day), _) => Target::Beginner(day),
            (None, Some((pool, g))) => Target::Slot(pool, g),
            (None, None) => return,
        };
        let mut steps = self.steps(target);
        if steps.len() > self.width {
            steps.truncate(self.width);
            self.complete = false;
        }
        for step in &steps {
            self.apply(step);
            self.node();
            self.revert(step);
            if Instant::now() >= self.deadline {
                self.complete = false;
                return;
            }
        }
        if let Target::Slot(pool, g) = target {
            self.left_open.insert((pool, g));
            self.node();
            self.left_open.remove(&(pool, g));
        }
    }

    /// Everybody's ways to answer the question, the most promising first.
    fn steps(&mut self, target: Target) -> Vec<Step> {
        let m = self.m;
        let mut out: Vec<Step> = Vec::new();
        let days: Vec<usize> = match target {
            Target::Slot(_, g) => {
                let d = g / m.spd as usize;
                [Some(d), d.checked_sub(1)].into_iter().flatten().collect()
            }
            Target::Beginner(d) => vec![d, d + 1, d.wrapping_sub(1)],
        };
        let days: Vec<usize> = days.into_iter().filter(|d| *d < m.nd && self.q.free >> d & 1 == 1).collect();
        let mut possible: Vec<HashSet<u32>> = vec![HashSet::new(); m.np];
        for p in 0..m.np {
            if let Target::Beginner(d) = target {
                // The beginner may also stay at home.
                if m.is_beginner[p] && self.may_change(p) && !self.q.give_away && !self.q.trade {
                    for q in self.own(p).into_iter().filter(|q| q.day as usize == d) {
                        self.offer(p, [Some(q), None], None, 0.0, &mut out);
                    }
                }
                if !m.is_expert[p] {
                    continue;
                }
            }
            if !self.may_take(p) {
                continue;
            }
            let helper = !self.q.requester[p];
            let (must_give, may_give) = (self.q.trade && helper, !(self.q.give_away && helper) && !(self.q.trade && !helper));
            let mut fits: HashSet<u32> = HashSet::new();
            if !must_give {
                self.takes(p, &days, target, [None; 2], &mut fits, &mut out);
            }
            if !may_give {
                possible[p] = fits;
                continue;
            }
            let own = self.own(p);
            let alone = fits.clone();
            for q in &own {
                let mut now = alone.clone();
                self.takes(p, &days, target, [Some(*q), None], &mut now, &mut out);
                fits.extend(now);
            }
            possible[p] = fits.clone();
            if must_give || (self.width < usize::MAX) {
                continue;
            }
            for (i, a) in own.iter().enumerate() {
                for b in &own[i + 1..] {
                    let mut now = fits.clone();
                    self.takes(p, &days, target, [Some(*a), Some(*b)], &mut now, &mut out);
                }
            }
        }
        if let (Target::Slot(..), false) = (target, self.q.trade) {
            self.make_room(&days, target, &possible, &mut out);
        }
        out.sort_by(|a, b| a.key.total_cmp(&b.key));
        out
    }

    /// Where no more people are allowed, somebody else has to leave before a better
    /// shift fits. `possible` = what everybody could take without that.
    fn make_room(&mut self, days: &[usize], target: Target, possible: &[HashSet<u32>], out: &mut Vec<Step>) {
        let m = self.m;
        for x in 0..m.np {
            if !self.may_change(x) || self.q.give_away && !self.q.requester[x] {
                continue;
            }
            for r in self.own(x) {
                let near = days.iter().any(|d| d.abs_diff(r.day as usize) <= 1);
                if !near || !(r.rs..r.re).any(|g| self.st.is_full(r.job as usize, g as usize)) {
                    continue;
                }
                self.touched[x] += 1;
                for p in (0..m.np).filter(|p| *p != x) {
                    if !self.may_take(p) {
                        continue;
                    }
                    let mut fits = possible[p].clone();
                    self.takes(p, days, target, [Some(r), None], &mut fits, out);
                    if !(self.q.give_away && !self.q.requester[p]) {
                        for own in self.own(p) {
                            let mut now = fits.clone();
                            self.takes(p, days, target, [Some(own), Some(r)], &mut now, out);
                        }
                    }
                }
                self.touched[x] -= 1;
            }
        }
    }

    fn offer(&mut self, p: usize, gives: [Option<Pattern>; 2], takes: Option<Pattern>, cost: f64, out: &mut Vec<Step>) {
        let mut people = if self.touched[p] == 0 { self.q.person_cost } else { 0.0 };
        // (`make_room` has counted the one who leaves already.)
        if gives.iter().flatten().any(|q| q.person as usize != p && self.touched[q.person as usize] == 1) {
            people += self.q.person_cost;
        }
        let shifts = gives.iter().flatten().count() + usize::from(takes.is_some());
        out.push(Step { key: cost + people + self.q.shift_cost * shifts as f64, gives, takes });
    }

    /// p's shifts that answer the question once `gives` are given up. Of those that
    /// close the same slots only the cheapest; none of `fits` (possible with less).
    fn takes(&mut self, p: usize, days: &[usize], target: Target, gives: [Option<Pattern>; 2], fits: &mut HashSet<u32>, out: &mut Vec<Step>) {
        let m = self.m;
        let (before, open) = (self.st.total(), self.st.units.open);
        let alone = self.st.units.supervision;
        for q in gives.iter().flatten() {
            self.st.remove(q);
        }
        // What is given up is judged as if somebody took it: the next question asks who.
        let hole = (self.st.units.open - open) as f64 * self.st.pen.open;
        let rest = if gives[0].is_some() { self.st.total() - before - hole } else { 0.0 };
        let mut kept: Vec<((u16, u16, usize, usize), f64, u32)> = Vec::new();
        for &d in days {
            if self.q.trade && !self.q.requester[p] && gives.iter().flatten().any(|q| q.day as usize == d) {
                continue;
            }
            for &id in &m.pb.by_day[p * m.nd + d] {
                let q = &m.pb.patterns[id as usize];
                let (xs, xe) = q.aux_span();
                if let Target::Slot(pool, g) = target {
                    let on = |job: u16, s: u16, e: u16| {
                        (s as usize..e as usize).contains(&g)
                            && if pool < m.nj { job as usize == pool } else { m.groups_of[job as usize].contains(&(pool - m.nj)) }
                    };
                    if !on(q.job, q.rs, q.re) && !(q.aux != NONE && on(q.aux, xs, xe)) {
                        continue;
                    }
                }
                if fits.contains(&id) || gives.contains(&Some(*q)) || self.removed.contains(q) {
                    continue;
                }
                let cost = self.st.price(q);
                if cost >= BIG * 0.5 {
                    continue;
                }
                fits.insert(id);
                if let Target::Beginner(_) = target {
                    self.st.insert(q);
                    let helps = self.st.units.supervision < alone;
                    self.st.remove(q);
                    if !helps {
                        continue;
                    }
                }
                let wanted = |g: &usize| self.st.gains(q.job as usize, *g);
                let range = q.rs as usize..q.re as usize;
                let first = range.clone().find(wanted).unwrap_or(0);
                let last = range.rev().find(wanted).unwrap_or(0);
                // A slot already left open is not covered after all: that way was tried before.
                if !self.left_open.is_empty()
                    && (first..=last).any(|g| self.st.gains(q.job as usize, g) && self.pools(q.job as usize).any(|x| self.left_open.contains(&(x, g))))
                {
                    continue;
                }
                let print = (q.job, q.aux, first, last);
                match kept.iter_mut().find(|k| k.0 == print) {
                    Some(k) if k.1 <= cost => {}
                    Some(k) => (k.1, k.2) = (cost, id),
                    None => kept.push((print, cost, id)),
                }
            }
        }
        for q in gives.iter().flatten().rev() {
            self.st.insert(q);
        }
        for (_, cost, id) in kept {
            self.offer(p, gives, Some(m.pb.patterns[id as usize]), cost + rest, out);
        }
    }

    // ------------------------------------------------------------ the walk

    fn walk_together(&mut self) {
        let (m, base, q, able, spare) = (self.m, &self.base, &self.q, &self.able, &self.spare);
        let (needed, most, limit, deadline, best) = (self.needed, self.most, self.limit, self.deadline, &self.best);
        let found: Vec<Option<Answer>> = std::thread::scope(|scope| {
            let walkers: Vec<_> = (0..WALKERS)
                .map(|seed| {
                    scope.spawn(move || {
                        let mut other = Repair::new(m, base).ok()?;
                        (other.q, other.able, other.spare, other.best) = (q.clone(), able.clone(), spare.clone(), best.clone());
                        (other.needed, other.most, other.limit, other.deadline) = (needed, most, limit, deadline);
                        other.walk(seed + 1);
                        other.best
                    })
                })
                .collect();
            walkers.into_iter().map(|w| w.join().ok().flatten()).collect()
        });
        for a in found.into_iter().flatten() {
            if self.best.as_ref().is_none_or(|b| a.value < b.value - 1e-9) {
                self.best = Some(a);
            }
        }
    }

    /// Simulated annealing over changes: somebody covers something open and gives up
    /// what is in the way, the next one covers that; or somebody's changes are undone.
    fn walk(&mut self, seed: u64) {
        let mut rng = Rng::new(seed);
        let (mut idle, mut steps) = (0, 0u32);
        while idle < PATIENCE && Instant::now() < self.deadline {
            let known = self.best.as_ref().map_or(f64::INFINITY, |b| b.value);
            let mut now = self.st.total() + self.change_cost();
            for i in 0..ROUND {
                let temp = self.st.pen.open * HOT * libm::pow(COLD / HOT, f64::from(i) / f64::from(ROUND));
                steps += 1;
                if steps & 255 == 0 && Instant::now() >= self.deadline {
                    break;
                }
                let mut log = Vec::new();
                if !self.wander(&mut rng, &mut log) {
                    self.back(log);
                    continue;
                }
                let value = self.st.total() + self.change_cost();
                if value <= now || rng.unit() < libm::exp((now - value) / temp) {
                    now = value;
                    self.note();
                } else {
                    self.back(log);
                }
            }
            idle = if self.best.as_ref().is_some_and(|b| b.value < known - 1e-9) { 0 } else { idle + 1 };
            // The next round starts from the best schedule or from the published one.
            let mut log = Vec::new();
            self.back_to_start(&mut log);
            if idle % 2 == 0 {
                if let Some(best) = self.best.clone() {
                    let now: HashSet<Pattern> = self.st.all().into_iter().collect();
                    let then: HashSet<Pattern> = best.shifts.iter().copied().collect();
                    for q in now.iter().filter(|q| !then.contains(q)) {
                        self.turn(*q, false, &mut log);
                    }
                    for q in best.shifts.iter().filter(|q| !now.contains(q)) {
                        self.turn(*q, true, &mut log);
                    }
                }
            }
        }
    }

    /// Put a shift in or take it out, whether it was published or not.
    fn turn(&mut self, q: Pattern, on: bool, log: &mut Vec<(Pattern, bool)>) {
        if on {
            self.st.insert(&q);
        } else {
            self.st.remove(&q);
        }
        let undone = if on { &mut self.removed } else { &mut self.added };
        let p = q.person as usize;
        if let Some(k) = undone.iter().position(|x| *x == q) {
            undone.swap_remove(k);
            self.touched[p] -= 1;
        } else {
            if on { &mut self.added } else { &mut self.removed }.push(q);
            self.touched[p] += 1;
        }
        log.push((q, on));
    }

    fn back(&mut self, log: Vec<(Pattern, bool)>) {
        for (q, on) in log.into_iter().rev() {
            self.turn(q, !on, &mut Vec::new());
        }
    }

    fn back_to_start(&mut self, log: &mut Vec<(Pattern, bool)>) {
        while let Some(q) = self.added.last().copied() {
            self.turn(q, false, log);
        }
        while let Some(q) = self.removed.last().copied() {
            self.turn(q, true, log);
        }
    }

    /// p works as published again; false = somebody else has taken the place.
    fn undo_person(&mut self, p: usize, log: &mut Vec<(Pattern, bool)>) -> bool {
        for q in self.added.iter().copied().filter(|q| q.person as usize == p).collect::<Vec<_>>() {
            self.turn(q, false, log);
        }
        for q in self.removed.iter().copied().filter(|q| q.person as usize == p).collect::<Vec<_>>() {
            if self.st.price(&q) >= BIG * 0.5 {
                return false;
            }
            self.turn(q, true, log);
        }
        true
    }

    /// A good shift for p on day d. Now and then their time has a price, so that a
    /// long shift with idle hours does not use up what another day needs.
    fn thrifty(&mut self, p: usize, d: usize, skip: f64, rng: &mut Rng) -> Option<(f64, Pattern)> {
        if rng.chance(0.5) {
            self.st.guide[p] = self.st.pen.open * rng.unit();
        }
        let found = self.st.best_shift(p, d, BIG * 0.5, skip, rng);
        self.st.guide[p] = 0.0;
        found
    }

    /// Somebody's days that may change, planned anew in any order.
    fn replan(&mut self, rng: &mut Rng, log: &mut Vec<(Pattern, bool)>) -> bool {
        let m = self.m;
        let who: Vec<usize> = (0..m.np).filter(|p| self.may_take(*p)).collect();
        if who.is_empty() {
            return !log.is_empty();
        }
        let p = who[rng.below(who.len())];
        let mut days: Vec<usize> = (0..m.nd).filter(|d| self.q.free >> d & 1 == 1).collect();
        rng.shuffle(&mut days);
        days.truncate(2 + rng.below(3));
        let mut had = Vec::new();
        for d in &days {
            for q in self.st.cells[p * m.nd + d].shifts().to_vec() {
                if m.pin_of(&q).is_none() {
                    self.turn(q, false, log);
                    had.push(q);
                }
            }
        }
        for d in days {
            let Some((_, q)) = self.thrifty(p, d, 0.2, rng) else { continue };
            let cost = self.st.price(&q);
            if cost >= 0.0 {
                continue;
            }
            // The shift from before saves two changes.
            let old = had.iter().find(|x| x.day as usize == d).copied();
            let q = match old {
                Some(old) if self.st.price(&old) <= cost + 2.0 * self.q.shift_cost => old,
                _ => q,
            };
            self.turn(q, true, log);
        }
        !log.is_empty()
    }

    /// Somebody but p gives up a shift near slot g where the job has no room left.
    fn leave(&mut self, j: usize, g: usize, p: usize, rng: &mut Rng, log: &mut Vec<(Pattern, bool)>) {
        let m = self.m;
        let mut there: Vec<Pattern> = Vec::new();
        for q in self.st.all() {
            let near = (q.day as usize).abs_diff(g / m.spd as usize) <= 1 && self.q.free >> q.day & 1 == 1;
            let x = q.person as usize;
            if near && x != p && self.may_change(x) && m.pin_of(&q).is_none() && (q.job as usize == j || rng.chance(0.3))
                && (q.rs..q.re).any(|g| self.st.is_full(q.job as usize, g as usize))
            {
                there.push(q);
            }
        }
        if !there.is_empty() {
            self.turn(there[rng.below(there.len())], false, log);
        }
    }

    fn wander(&mut self, rng: &mut Rng, log: &mut Vec<(Pattern, bool)>) -> bool {
        let m = self.m;
        let changed: Vec<usize> = (0..m.np).filter(|p| self.touched[*p] > 0).collect();
        let full = self.helpers() >= self.most;
        if !changed.is_empty() && rng.chance(if full { 0.5 } else { 0.15 }) {
            let p = changed[rng.below(changed.len())];
            if !self.undo_person(p, log) {
                return false;
            }
            if rng.chance(0.3) {
                return true;
            }
        } else if !self.added.is_empty() && rng.chance(0.1) {
            let q = self.added[rng.below(self.added.len())];
            self.turn(q, false, log);
        }
        if rng.chance(0.15) {
            return self.replan(rng, log);
        }
        let mut hole: Option<Pattern> = None;
        for _ in 0..1 + rng.below(4) {
            // What was just given up comes first, else anything open.
            let mut at = None;
            if let Some(h) = hole.filter(|_| rng.chance(0.8)) {
                let g = h.rs as usize + rng.below((h.re - h.rs) as usize);
                at = Some((h.job as usize, g)).filter(|_| self.st.gains(h.job as usize, g));
            }
            let Some((j, g)) = at.or_else(|| (0..8).find_map(|_| self.st.open_slot(rng).filter(|(_, g)| self.reachable(*g)))) else { break };
            let mask = self.able[j * m.pb.slots + g];
            let who: Vec<usize> = (0..m.np).filter(|p| (*p > 127 || mask >> *p & 1 == 1) && self.may_take(*p)).collect();
            if who.is_empty() {
                break;
            }
            let p = who[rng.below(who.len())];
            if rng.chance(0.15) {
                self.leave(j, g, p, rng, log);
                if !self.may_take(p) {
                    break;
                }
            }
            let mut d = (g / m.spd as usize).min(m.nd - 1);
            if d > 0 && self.q.free >> (d - 1) & 1 == 1 && (self.q.free >> d & 1 == 0 || (m.reach[j * m.nd + d - 1].1 > m.spd + (g - d * m.spd as usize) as i32 && rng.chance(0.4))) {
                d -= 1;
            }
            if self.q.free >> d & 1 == 0 {
                break;
            }
            // Give up the shift of that day, or one that takes hours or rest.
            let mine: Vec<Pattern> = (0..m.nd)
                .filter(|x| self.q.free >> x & 1 == 1)
                .flat_map(|x| self.st.cells[p * m.nd + x].shifts().iter().copied())
                .filter(|q| m.pin_of(q).is_none())
                .collect();
            let same = mine.iter().find(|q| q.day as usize == d).copied().filter(|_| !m.task.accurate || rng.chance(0.5));
            let mut gives = same;
            if gives.is_none() && !mine.is_empty() && rng.chance(0.5) {
                gives = Some(mine[rng.below(mine.len())]);
            }
            if let Some(q) = gives {
                self.turn(q, false, log);
                if rng.chance(0.15) {
                    let left: Vec<Pattern> = mine.iter().copied().filter(|x| *x != q).collect();
                    if !left.is_empty() {
                        self.turn(left[rng.below(left.len())], false, log);
                    }
                }
            }
            hole = gives;
            let Some((_, q)) = self.thrifty(p, d, 0.1, rng) else { break };
            self.turn(q, true, log);
        }
        !log.is_empty()
    }

    // ------------------------------------------------------------ rings

    /// One shift asked off, `n` helpers who each take the shift before theirs and
    /// give up one of their own, and the requester takes the last one.
    fn ring(&mut self, n: usize) {
        let m = self.m;
        let (Some(requester), [asked]) = (self.q.requester.iter().position(|r| *r), self.q.asked.as_slice()) else { return };
        if n == 0 || asked.aux != NONE || self.q.frozen[requester] || self.helpers_allowed() < n {
            return;
        }
        let limit = self.q.max_open.unwrap_or(i64::MAX);
        let asked = *asked;
        // Whose shifts can go round, and what they are.
        let mut shifts: Vec<Pattern> = Vec::new();
        for p in 0..m.np {
            if p != requester && !self.q.frozen[p] && !self.q.exclude.iter().any(|s| s == &[p]) {
                shifts.extend(self.own(p).into_iter().filter(|q| q.aux == NONE));
            }
        }
        // links[x]: (y, the shift taken, its cost): y's owner takes x and gives up y.
        // x = shifts.len() is what was asked off. Costs count open slots relative to x covered as before.
        let asked_at = shifts.len();
        let mut links: Vec<Vec<(usize, Pattern, f64)>> = vec![Vec::new(); shifts.len() + 1];
        let mut closing: Vec<Option<(Pattern, f64)>> = vec![None; shifts.len()];
        let clock = |g: u16| i32::from(g) / m.spd;
        for x in 0..=asked_at {
            if self.late() {
                return;
            }
            let hole = if x == asked_at { asked } else { Gone::from(&shifts[x]) };
            let owner = shifts.get(x).map_or(requester, |q| q.person as usize);
            let before = self.st.total();
            if x < asked_at {
                self.st.remove(&shifts[x]);
            }
            let whole = self.st.total();
            // The demand of the shift itself, so that a ring's costs add up.
            let gone = if x < asked_at { whole - before } else { 0.0 };
            if x < asked_at {
                closing[x] = self.best_overlap(requester, &hole, clock(hole.gs)).map(|(c, q)| (q, c + gone));
            }
            for (y, own) in shifts.iter().enumerate() {
                let p = own.person as usize;
                if p == owner || (own.day as usize) == hole.gs as usize / m.spd as usize {
                    continue;
                }
                // Without room for a shift of this length nothing below can fit.
                self.st.remove(own);
                if let Some((cost, q)) = self.best_overlap(p, &hole, clock(hole.gs)) {
                    if q.day != own.day {
                        links[x].push((y, q, cost + gone));
                    }
                }
                self.st.insert(own);
            }
            if x < asked_at {
                self.st.insert(&shifts[x]);
            }
        }
        // togo[k][x]: the least it costs to close the ring from x with k more helpers.
        let mut togo = vec![vec![f64::INFINITY; shifts.len() + 1]; n + 1];
        for x in 0..asked_at {
            togo[0][x] = closing[x].map_or(f64::INFINITY, |c| c.1);
        }
        for k in 1..=n {
            for x in 0..=asked_at {
                togo[k][x] = links[x].iter().map(|(y, _, c)| c + togo[k - 1][*y]).fold(f64::INFINITY, f64::min);
            }
        }
        for from in &mut links {
            from.sort_by(|a, b| a.2.total_cmp(&b.2));
        }
        let mut way = Way { requester, shifts: &shifts, links: &links, closing: &closing, togo: &togo, seen: 0, limit };
        self.close(&mut way, asked_at, n, 0.0, &mut Vec::new());
    }

    fn helpers_allowed(&self) -> usize {
        self.q.max_helpers.unwrap_or(usize::MAX)
    }

    /// p's cheapest shift on the job of `hole` that starts on the same clock day and
    /// overlaps it.
    fn best_overlap(&mut self, p: usize, hole: &Gone, clock_day: i32) -> Option<(f64, Pattern)> {
        let m = self.m;
        let mut best: Option<(f64, Pattern)> = None;
        let d = hole.gs as usize / m.spd as usize;
        for d in [Some(d), d.checked_sub(1)].into_iter().flatten().filter(|d| *d < m.nd && self.q.free >> d & 1 == 1) {
            for &id in &m.pb.by_day[p * m.nd + d] {
                let q = &m.pb.patterns[id as usize];
                if q.job != hole.job || q.aux != NONE || q.gs >= hole.ge || q.ge <= hole.gs || i32::from(q.gs) / m.spd != clock_day {
                    continue;
                }
                let cost = self.st.price(q);
                if cost < BIG * 0.5 && best.is_none_or(|b| cost < b.0) {
                    best = Some((cost, *q));
                }
            }
        }
        best
    }

    fn close(&mut self, way: &mut Way, x: usize, k: usize, cost: f64, path: &mut Vec<(usize, Pattern)>) {
        self.nodes += 1;
        if way.seen > RINGS || (self.nodes & 63 == 0 && self.late()) {
            return;
        }
        if k == 0 {
            let Some((last, _)) = way.closing[x] else { return };
            let helpers: Vec<usize> = path.iter().map(|(y, _)| way.shifts[*y].person as usize).collect();
            if self.q.exclude.iter().any(|set| set.iter().all(|p| helpers.contains(p) || *p == way.requester)) {
                return;
            }
            way.seen += 1;
            self.try_ring(way, path, last);
            return;
        }
        for (y, q, c) in &way.links[x] {
            let p = way.shifts[*y].person;
            if path.iter().any(|(o, _)| way.shifts[*o].person == p) {
                continue;
            }
            let least = cost + c + way.togo[k - 1][*y];
            // Costs relative to the schedule before; open slots weigh most in them.
            let open = (way.limit.saturating_sub(self.st.units.open)) as f64 + 0.5;
            if !least.is_finite() || least > open * self.st.pen.open || self.best.is_some() && least >= self.ring_value() - 1e-9 {
                continue;
            }
            path.push((*y, *q));
            self.close(way, *y, k - 1, cost + c, path);
            path.pop();
        }
    }

    /// The best ring's value on the scale of `close`: against the schedule without a change.
    fn ring_value(&self) -> f64 {
        let people = (self.best.as_ref().map_or(0, |b| b.changed.len())) as f64;
        let price = people * self.q.person_cost + (2.0 * people - 1.0) * self.q.shift_cost;
        self.best.as_ref().map_or(f64::INFINITY, |b| b.value - price - self.st.total())
    }

    fn try_ring(&mut self, way: &Way, path: &[(usize, Pattern)], last: Pattern) {
        for (y, _) in path {
            self.give(way.shifts[*y]);
        }
        let mut fine = true;
        for q in path.iter().map(|(_, q)| *q).chain([last]) {
            if self.st.price(&q) >= BIG * 0.5 {
                fine = false;
                break;
            }
            self.take(q);
        }
        if fine && self.st.units.open <= way.limit {
            self.note();
        }
        while let Some(q) = self.added.pop() {
            self.st.remove(&q);
            self.touched[q.person as usize] -= 1;
        }
        while let Some(q) = self.removed.pop() {
            self.st.insert(&q);
            self.touched[q.person as usize] -= 1;
        }
    }
}

struct View {
    /// Open slots that stay open.
    left: i64,
    /// The open slot the fewest people could cover.
    hardest: Option<(usize, usize)>,
}

struct Way<'w> {
    requester: usize,
    shifts: &'w [Pattern],
    links: &'w [Vec<(usize, Pattern, f64)>],
    closing: &'w [Option<(Pattern, f64)>],
    togo: &'w [Vec<f64>],
    seen: usize,
    limit: i64,
}
