//! A schedule with running totals: what one more shift anywhere would cost is
//! read off prefix sums, so the search can price thousands of shifts a
//! millisecond. eval.rs is the independent check of these numbers.

use crate::config::Rule;
use crate::model::{Model, BIG};
use crate::patterns::Pattern;
use crate::payload::NONE;
use crate::problem::shortfall;
use crate::rng::Rng;

/// A shift of which only the hours matter.
const NOBODY: Pattern = Pattern { person: 0, day: 0, job: 0, aux: NONE, gs: 0, ge: 0, rs: 0, re: 0 };

/// Shifts one person can work on one day (split shifts). A payload that allows
/// more is refused, see Problem::most_a_day.
pub const PER_DAY: usize = 6;

/// Room for a person's shifts around one day. Those a shift of the day could
/// touch lie within 36 hours plus the rest on both sides, with the rest between
/// them: at most five days of PER_DAY shifts.
const NEAR: usize = 8 * PER_DAY;

/// Free stretches of one day: its own shifts, those of the night before and
/// those of the next day split its 36 hours.
const GAPS: usize = 3 * PER_DAY + 1;

const EMPTY: Pattern = Pattern { person: 0, day: 0, job: 0, aux: NONE, gs: 0, ge: 0, rs: 0, re: 0 };

#[derive(Clone, Copy, Debug)]
pub struct Cell {
    pub n: u8,
    pub s: [Pattern; PER_DAY],
}

impl Cell {
    #[inline]
    pub fn shifts(&self) -> &[Pattern] {
        &self.s[..self.n as usize]
    }
}

/// Search price of one unit of a broken rule that must not stay broken.
#[derive(Clone, Copy, Debug)]
pub struct Penalty {
    pub open: f64,
    pub relation: f64,
    pub count: f64,
    pub supervision: f64,
}

impl Penalty {
    /// `w` is the price of an open slot. While every rule here must hold, their
    /// relation only steers the search. Where demand may stay open and the others
    /// may not, breaking one of them must cost more than a whole shift can fill:
    /// otherwise the cheapest schedule is an invalid one.
    pub fn new(m: &Model, w: f64) -> Penalty {
        match m.task.demand {
            Rule::Hard => Penalty { open: w, relation: w, count: 4.0 * w, supervision: 6.0 * w },
            Rule::Soft(_) => {
                // One more person fills a slot of the job and of every group it is in.
                let pools = 1.0 + m.groups_of.iter().map(Vec::len).max().unwrap_or(0) as f64;
                let shift = 1.0 + pools * f64::from(m.longest);
                Penalty { open: w, relation: (1.0 + pools).max(3.0) * w, count: shift * w, supervision: shift * w }
            }
        }
    }
}

/// Units of broken non-monotone rules. A strict schedule has none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Units {
    pub open: i64,
    pub relation: i64,
    pub count: i64,
    pub supervision: i64,
}

pub struct State<'m, 'a> {
    pub m: &'m Model<'a>,
    pub cells: Vec<Cell>,
    pub pen: Penalty,
    pub units: Units,
    slots: usize,
    count: Vec<i32>,
    add: Vec<f64>,
    row: Vec<f64>,
    steps: Vec<Vec<i32>>,
    gain: Vec<f64>,
    dirty: Vec<bool>,
    pub hours: Vec<i32>,
    /// Search price of one slot of a person's time (see Search::ration). Part of
    /// every price and of `total`, never of the objective.
    pub guide: Vec<f64>,
    /// Slots worked in each calendar week that has a limit of its own, and the
    /// search price of a slot of it (see Model::week_at).
    pub week_hours: Vec<i32>,
    pub week_guide: Vec<f64>,
    pub shifts: Vec<i64>,
    pub days: Vec<u64>,
    linear: Vec<f64>,
    resting: Vec<f64>,
    day_cost: Vec<f64>,
    person_cost: Vec<f64>,
    fair_load: Vec<i32>,
    exposure: Vec<i32>,
    slot_cost: f64,
    coworker_cost: f64,
    missed: Vec<Vec<(i32, i32, i32)>>,
    /// Open units per demand pool (jobs, then groups) and clock day.
    open_on: Vec<i32>,
    clock_days: usize,
    points: Vec<i32>,
    /// Candidate shifts priced so far (the search's deterministic clock).
    pub work: u64,
}

struct Scan {
    fixed: f64,
    lo: i32,
    hi: i32,
    dmin: i32,
    dmax: i32,
    room: f64,
    /// Room in the calendar week and its index, where it has a limit of its own.
    week_room: f64,
    week: Option<usize>,
    share_others: f64,
    share_now: f64,
    fair: [(f64, i32, i32); 4],
    nfair: usize,
    load: i32,
}

impl<'m, 'a> State<'m, 'a> {
    pub fn new(m: &'m Model<'a>, pen: Penalty) -> State<'m, 'a> {
        let slots = m.pb.slots;
        let clock_days = slots / m.spd as usize + 1;
        let mut st = State {
            m,
            cells: vec![Cell { n: 0, s: [EMPTY; PER_DAY] }; m.np * m.nd],
            pen,
            units: Units::default(),
            slots,
            count: vec![0; m.nj * slots],
            add: vec![0.0; m.nj * slots],
            row: vec![0.0; m.nj * m.nd * (m.len + 1)],
            steps: vec![Vec::new(); m.nj * m.nd],
            gain: vec![0.0; m.nj * m.nd],
            dirty: vec![true; m.nj * m.nd],
            hours: vec![0; m.np],
            guide: vec![0.0; m.np],
            week_hours: vec![0; m.week_cap.len()],
            week_guide: vec![0.0; m.week_cap.len()],
            shifts: vec![0; m.np],
            days: vec![0; m.np],
            linear: vec![0.0; m.np],
            resting: vec![0.0; m.np],
            day_cost: (0..m.np).map(|p| m.days_cost(p, 0)).collect(),
            person_cost: vec![0.0; m.np],
            fair_load: vec![0; m.np],
            exposure: vec![0; m.np * m.unpleasant.len()],
            slot_cost: 0.0,
            coworker_cost: 0.0,
            missed: vec![Vec::new(); m.nd],
            open_on: vec![0; (m.nj + m.pb.inst.groups.len()) * clock_days],
            clock_days,
            points: Vec::with_capacity(64),
            work: 0,
        };
        for (at, need) in m.pb.need.iter().chain(&m.pb.group_need).enumerate() {
            let (pool, g) = (at / slots, at % slots);
            st.units.open += i64::from(need.min.max(0));
            st.open_on[pool * clock_days + g / m.spd as usize] += need.min.max(0);
        }
        for (k, rel) in m.pb.inst.relations.iter().enumerate() {
            for &g in &rel.slots {
                let (units, _) = st.relation_units(k, g, usize::MAX);
                st.book_relation(k, units);
            }
        }
        for p in 0..m.np {
            st.units.count += m.count_cost(p, 0).1;
            st.refresh_person(p);
        }
        for j in 0..m.nj {
            for g in 0..slots {
                st.add[j * slots + g] = st.marginal(j, g);
            }
        }
        st
    }

    pub fn set_penalty(&mut self, pen: Penalty) {
        self.pen = pen;
        for j in 0..self.m.nj {
            for g in 0..self.slots {
                self.add[j * self.slots + g] = self.marginal(j, g);
            }
        }
        self.dirty.fill(true);
    }

    // ------------------------------------------------------------ totals

    /// Does some beginner work without the supervision asked for?
    pub fn unsupervised(&self) -> bool {
        self.missed.iter().any(|day| !day.is_empty())
    }

    /// People missing in a pool (a job, or nj + a demand group) at slot g.
    pub fn lacks(&self, pool: usize, g: usize) -> i32 {
        let m = self.m;
        let (n, need) = if pool < m.nj {
            (self.count[pool * self.slots + g], &m.pb.need[pool * self.slots + g])
        } else {
            (self.group_count(pool - m.nj, g), &m.pb.group_need[(pool - m.nj) * self.slots + g])
        };
        (need.min - n).max(0)
    }

    /// Does one more person on job j close something open at slot g?
    pub fn gains(&self, j: usize, g: usize) -> bool {
        self.lacks(j, g) > 0 || self.m.groups_of[j].iter().any(|k| self.lacks(self.m.nj + k, g) > 0)
    }

    /// Is there no room for one more person on job j at slot g?
    pub fn is_full(&self, j: usize, g: usize) -> bool {
        self.marginal(j, g) >= BIG * 0.5
    }

    /// The first day with a beginner's shift without supervision.
    pub fn first_missed(&self) -> Option<usize> {
        self.missed.iter().position(|day| !day.is_empty())
    }

    /// (day, start, end) of a random beginner's shift without supervision.
    pub fn missed_shift(&self, rng: &mut Rng) -> Option<(usize, i32, i32)> {
        let n: usize = self.missed.iter().map(Vec::len).sum();
        let mut k = if n > 0 { rng.below(n) } else { return None };
        for (d, day) in self.missed.iter().enumerate() {
            if k < day.len() {
                return Some((d, day[k].0, day[k].1));
            }
            k -= day.len();
        }
        None
    }

    /// The task's objective without its demand slack.
    pub fn objective(&self) -> f64 {
        self.slot_cost + self.coworker_cost + self.person_cost.iter().sum::<f64>() + self.shared_cost()
    }

    pub fn penalties(&self) -> f64 {
        let u = &self.units;
        u.open as f64 * self.pen.open
            + u.relation as f64 * self.pen.relation
            + u.count as f64 * self.pen.count
            + u.supervision as f64 * self.pen.supervision
    }

    pub fn total(&self) -> f64 {
        let guide: f64 = self.guide.iter().zip(&self.hours).map(|(g, h)| g * f64::from(*h)).sum();
        let weeks: f64 = self.week_guide.iter().zip(&self.week_hours).map(|(g, h)| g * f64::from(*h)).sum();
        self.objective() + self.penalties() + guide + weeks
    }

    /// The objective as the task defines it, or None while a hard rule is broken.
    pub fn true_value(&self) -> Option<f64> {
        let u = &self.units;
        if u.relation > 0 || u.count > 0 || u.supervision > 0 {
            return None;
        }
        let open = match self.m.task.demand {
            Rule::Hard if u.open > 0 => return None,
            Rule::Hard => 0.0,
            Rule::Soft(w) => w * u.open as f64,
        };
        // Only pins can force one. The sum says nothing: many soft breaches of a
        // large roster may well cost more than BIG.
        if (0..self.m.np).any(|p| self.breaks_a_hard_rule(p)) {
            return None;
        }
        Some(self.objective() + open)
    }

    /// Hard rules on somebody's hours, days or shift count are booked at BIG each.
    fn breaks_a_hard_rule(&self, p: usize) -> bool {
        self.hours_cost(p, self.hours[p]) >= BIG
            || self.m.hard_hours && self.m.weeks_of[p].clone().any(|w| self.week_cost(w, self.week_hours[w]) >= BIG)
            || self.day_cost[p] >= BIG || self.m.count_cost(p, self.shifts[p]).0 >= BIG
    }

    fn share(&self, p: usize) -> f64 {
        let t = self.m.target[p];
        if t.is_finite() {
            (t - f64::from(self.hours[p])).max(0.0) / t
        } else {
            0.0
        }
    }

    /// Objective terms that take a maximum over people.
    fn shared_cost(&self) -> f64 {
        let (m, t) = (self.m, self.m.task);
        let mut cost = 0.0;
        if t.w_undertime_share > 0.0 {
            cost += t.w_undertime_share * (0..m.np).map(|p| self.share(p)).fold(0.0, f64::max);
        }
        for u in 0..m.unpleasant.len() {
            cost += t.w_unpleasant * (0..m.np).map(|p| self.exposure_share(u, p, 0)).fold(0.0, f64::max);
        }
        for (_, members) in &t.fairness {
            let top = members.iter().map(|p| self.fair_load[*p]).max().unwrap_or(0);
            let low = members.iter().map(|p| self.fair_load[*p]).min().unwrap_or(0);
            cost += t.w_fairness * f64::from(top - low) * m.hps;
        }
        cost
    }

    /// Exposure of p to unpleasant job u over p's target, with `extra` more units.
    fn exposure_share(&self, u: usize, p: usize, extra: i32) -> f64 {
        let m = self.m;
        let person = &m.pb.inst.persons[p];
        let target = if person.target > 0.0 { person.target } else { 1.0 };
        let unit = if m.pb.inst.jobs[m.unpleasant[u]].by_duration { m.hps } else { 1.0 };
        f64::from(self.exposure[u * m.np + p] + extra) * unit / target
    }

    fn hours_cost(&self, p: usize, slots: i32) -> f64 {
        let (m, t) = (self.m, self.m.task);
        if !m.target[p].is_finite() {
            return 0.0;
        }
        let left = m.target[p] - f64::from(slots);
        if left >= 0.0 {
            t.w_undertime * left * m.hps
        } else {
            match t.overtime {
                Rule::Hard if left < -1e-5 => BIG,
                Rule::Hard => 0.0,
                Rule::Soft(w) => -left * m.hps * w,
            }
        }
    }

    /// What so many slots in calendar week w cost.
    fn week_cost(&self, w: usize, slots: i32) -> f64 {
        let over = f64::from(slots) - self.m.week_cap[w];
        match self.m.task.overtime {
            _ if over <= 1e-5 => 0.0,
            Rule::Hard => BIG,
            Rule::Soft(price) => over * self.m.hps * price,
        }
    }

    /// The same for p's week that holds day d, with the search price of its time.
    pub fn week_of(&self, p: usize, d: usize, slots: i32) -> f64 {
        match self.m.week_at[p * self.m.nd + d] {
            NONE => 0.0,
            w => self.week_cost(w as usize, slots) + self.week_guide[w as usize] * f64::from(slots),
        }
    }

    /// Slots p works in the limited week that holds day d, and how many are left in it.
    pub fn week_room(&self, p: usize, d: usize) -> Option<(usize, i32, f64)> {
        let w = self.m.week_at[p * self.m.nd + d];
        (w != NONE).then(|| {
            let w = w as usize;
            (w, self.week_hours[w], self.m.week_cap[w] - f64::from(self.week_hours[w]))
        })
    }

    /// Slots missing to everybody's target.
    pub fn missing(&self) -> f64 {
        (0..self.m.np).filter(|p| self.m.target[*p].is_finite()).map(|p| (self.m.target[p] - f64::from(self.hours[p])).max(0.0)).sum()
    }

    /// What the hours of these people cost if they had so many slots: missing and
    /// extra hours, the largest share, the search price of their time.
    pub fn hours_of(&self, who: &[(usize, i32)]) -> f64 {
        let (m, t) = (self.m, self.m.task);
        let mut cost: f64 = who.iter().map(|(p, h)| self.hours_cost(*p, *h) + self.guide[*p] * f64::from(*h)).sum();
        if t.w_undertime_share > 0.0 {
            let share = |p: usize, h: i32| if m.target[p].is_finite() { (m.target[p] - f64::from(h)).max(0.0) / m.target[p] } else { 0.0 };
            let others = (0..m.np).filter(|p| who.iter().all(|w| w.0 != *p)).map(|p| self.share(p)).fold(0.0, f64::max);
            cost += t.w_undertime_share * who.iter().map(|(p, h)| share(*p, *h)).fold(others, f64::max);
        }
        cost
    }

    /// The cheapest shift of every length p could work on day d between the slots
    /// `lo` and `hi`, without what p's hours and days cost: (cost, shift) by length.
    pub fn by_length(&mut self, p: usize, d: usize, (lo, hi): (i32, i32), rng: &mut Rng, out: &mut Vec<Option<(f64, Pattern)>>) {
        let m = self.m;
        let pid = p * m.nd + d;
        let info = &m.cells[pid];
        let person = &m.pb.inst.persons[p];
        let base = d as i32 * m.spd;
        out.clear();
        out.resize(m.longest as usize + 1, None);
        let watched = m.supervised && (m.is_beginner[p] || m.is_expert[p]);
        let soft_rest = !m.task.accurate && matches!(m.task.rest, Rule::Soft(_));
        let other_terms = |st: &Self, q: &Pattern, s: i32, e: i32| {
            let mut cost = 0.0;
            if !m.unpleasant.is_empty() {
                cost += st.exposure_cost(p, q);
            }
            if !m.partners[p].is_empty() {
                cost += st.shared_hours(q);
            }
            if watched {
                cost += st.supervision_cost(p, d, s, e);
            }
            if soft_rest {
                cost += st.rest_price(p, d, s, e);
            }
            cost
        };
        for cj in &info.jobs {
            let j = cj.job as usize;
            self.refresh_row(j, d);
            let row_at = (j * m.nd + d) * (m.len + 1);
            let rate = self.slot_rate(p, d, cj.job);
            let (lo, hi) = (cj.lo.max(lo), cj.hi.min(hi));
            if hi - lo < person.min_slots {
                continue;
            }
            let mut points = std::mem::take(&mut self.points);
            points.clear();
            points.extend([lo, hi, lo + rng.below((hi - lo) as usize) as i32]);
            points.extend(self.steps[j * m.nd + d].iter().filter(|t| **t > lo && **t < hi));
            if !m.pref.is_empty() {
                points.extend(m.pref_steps[pid].iter().filter(|t| **t > lo && **t < hi));
            }
            for &(x, _) in &m.partners[p] {
                for q in self.cells[x as usize * m.nd + d].shifts() {
                    points.extend([i32::from(q.gs) - base, i32::from(q.ge) - base].iter().filter(|t| **t > lo && **t < hi));
                }
            }
            points.sort_unstable();
            points.dedup();
            for &t in &points {
                for n in person.min_slots..=person.max_slots.min(hi - lo) {
                    for (s, e) in [(t, t + n), (t - n, t)] {
                        if s < lo || e > hi {
                            continue;
                        }
                        self.work += 1;
                        let slot = self.row[row_at + e as usize] - self.row[row_at + s as usize];
                        if slot >= BIG * 0.5 {
                            continue;
                        }
                        let (gs, ge) = ((base + s) as u16, (base + e) as u16);
                        let q = Pattern { person: p as u16, day: d as u16, job: cj.job, aux: NONE, gs, ge, rs: gs, re: ge };
                        let mut cost = slot + rate * f64::from(n);
                        if !m.pref.is_empty() {
                            let at = pid * (m.len + 1);
                            cost += m.pref[at + e as usize] - m.pref[at + s as usize];
                        }
                        cost += other_terms(self, &q, s, e);
                        if out[n as usize].is_none_or(|b| cost < b.0) && (!info.aliased || self.belongs(&q)) {
                            out[n as usize] = Some((cost, q));
                        }
                    }
                }
            }
            self.points = points;
        }
        for q in &info.extras {
            let (s, e) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
            if s < lo || e > hi {
                continue;
            }
            self.work += 1;
            let mut cost = self.row_cost(q.job as usize, d, i32::from(q.rs) - base, i32::from(q.re) - base);
            if q.aux != NONE {
                let (s, e) = q.aux_span();
                cost += self.row_cost(q.aux as usize, d, i32::from(s) - base, i32::from(e) - base);
            }
            if cost >= BIG * 0.5 {
                continue;
            }
            cost += self.linear_cost(q) + other_terms(self, q, s, e);
            if out[q.dur()].is_none_or(|b| cost < b.0) {
                out[q.dur()] = Some((cost, *q));
            }
        }
    }

    /// Between which slots of day d p could work, given the days around it, and
    /// what starting to work that day costs (0 when p does already).
    pub fn day_room(&self, p: usize, d: usize) -> (i32, i32, f64) {
        let mut gaps = [(0, 0); GAPS];
        self.stretches(p, d, &mut gaps);
        let more = if self.days[p] >> d & 1 == 1 { 0.0 } else { self.m.days_cost(p, self.days[p] | 1 << d) - self.day_cost[p] };
        (gaps[0].0, gaps[0].1, more)
    }

    fn refresh_person(&mut self, p: usize) {
        self.person_cost[p] = self.linear[p]
            + self.resting[p]
            + self.day_cost[p]
            + self.m.count_cost(p, self.shifts[p]).0
            + self.hours_cost(p, self.hours[p])
            + self.m.weeks_of[p].clone().map(|w| self.week_cost(w, self.week_hours[w])).sum::<f64>();
    }

    // ------------------------------------------------------------ slots

    /// (broken units, change with one more person on `extra`) of relation k at slot g.
    fn relation_units(&self, k: usize, g: usize, extra: usize) -> (i32, i32) {
        let rel = &self.m.pb.inst.relations[k];
        let (mut lhs, mut staffed, mut coef) = (0, 0, 0);
        for (j, c) in &rel.terms {
            let n = self.count[j * self.slots + g];
            lhs += c * n;
            staffed += n;
            if *j == extra {
                coef = *c;
            }
        }
        let units = |lhs: i32, staffed: i32| {
            if rel.staffed_only && staffed == 0 {
                0
            } else {
                shortfall(rel.op, rel.rhs, lhs)
            }
        };
        let now = units(lhs, staffed);
        (now, units(lhs + coef, staffed + 1) - now)
    }

    fn relation_price(&self, k: usize) -> f64 {
        let t = self.m.task;
        if self.m.pb.inst.relations[k].preferred {
            t.w_relation_preferred
        } else {
            match t.relation_hard {
                Rule::Hard => self.pen.relation,
                Rule::Soft(w) => w,
            }
        }
    }

    fn book_relation(&mut self, k: usize, units: i32) {
        let t = self.m.task;
        if self.m.pb.inst.relations[k].preferred {
            self.slot_cost += t.w_relation_preferred * f64::from(units);
        } else {
            match t.relation_hard {
                Rule::Hard => self.units.relation += i64::from(units),
                Rule::Soft(w) => self.slot_cost += w * f64::from(units),
            }
        }
    }

    #[inline]
    fn pool_marginal(&self, n: i32, need: &crate::problem::Need) -> f64 {
        let mut cost = 0.0;
        if n < need.min {
            cost -= self.pen.open;
        }
        if n >= need.max {
            cost += if self.m.task.raise_caps && n < need.raised_max { self.m.task.w_over_cap } else { BIG };
        }
        cost
    }

    fn group_count(&self, k: usize, g: usize) -> i32 {
        self.m.pb.inst.groups[k].jobs.iter().map(|j| self.count[j * self.slots + g]).sum()
    }

    /// Search cost of one more person on job j at slot g.
    fn marginal(&self, j: usize, g: usize) -> f64 {
        let m = self.m;
        let mut cost = self.pool_marginal(self.count[j * self.slots + g], &m.pb.need[j * self.slots + g]);
        for &k in &m.groups_of[j] {
            cost += self.pool_marginal(self.group_count(k, g), &m.pb.group_need[k * self.slots + g]);
        }
        for &(k, _) in &m.relations_of[j] {
            if m.pb.relation_on[k * self.slots + g] {
                cost += self.relation_price(k) * f64::from(self.relation_units(k, g, j).1);
            }
        }
        cost
    }

    fn book_pool(&mut self, n: i32, need: &crate::problem::Need, sign: i32, pool: usize, g: usize) {
        // n = the head count without the person who comes (+1) or goes (-1).
        if n < need.min {
            self.units.open -= i64::from(sign);
            self.open_on[pool * self.clock_days + g / self.m.spd as usize] -= sign;
        }
        if n >= need.max && self.m.task.raise_caps && n < need.raised_max {
            self.slot_cost += self.m.task.w_over_cap * f64::from(sign);
        }
    }

    fn bump(&mut self, j: usize, lo: usize, hi: usize, sign: i32) {
        let m = self.m;
        if m.coupled[j].len() == 1 && m.groups_of[j].is_empty() && m.relations_of[j].is_empty() {
            let need = &m.pb.need[j * self.slots..(j + 1) * self.slots];
            for g in lo..hi {
                let at = j * self.slots + g;
                let n = self.count[at];
                self.book_pool(n.min(n + sign), &need[g], sign, j, g);
                self.count[at] = n + sign;
                self.add[at] = self.pool_marginal(n + sign, &need[g]);
            }
        } else {
            for g in lo..hi {
                let at = j * self.slots + g;
                for &(k, _) in &m.relations_of[j] {
                    if m.pb.relation_on[k * self.slots + g] {
                        let units = self.relation_units(k, g, usize::MAX).0;
                        self.book_relation(k, -units);
                    }
                }
                for &k in &m.groups_of[j] {
                    let n = self.group_count(k, g);
                    self.book_pool(n.min(n + sign), &m.pb.group_need[k * self.slots + g], sign, m.nj + k, g);
                }
                let n = self.count[at];
                self.book_pool(n.min(n + sign), &m.pb.need[at], sign, j, g);
                self.count[at] = n + sign;
                for &(k, _) in &m.relations_of[j] {
                    if m.pb.relation_on[k * self.slots + g] {
                        let units = self.relation_units(k, g, usize::MAX).0;
                        self.book_relation(k, units);
                    }
                }
                for &x in &m.coupled[j] {
                    self.add[x * self.slots + g] = self.marginal(x, g);
                }
            }
        }
        let first = (lo / m.spd as usize).saturating_sub(1);
        let last = ((hi - 1) / m.spd as usize).min(m.nd - 1);
        for &x in &m.coupled[j] {
            for d in first..=last {
                self.dirty[x * m.nd + d] = true;
            }
        }
    }

    /// Prefix sums, step points and best possible gain of job j on day d.
    #[inline]
    fn refresh_row(&mut self, j: usize, d: usize) {
        let m = self.m;
        let jd = j * m.nd + d;
        if !self.dirty[jd] {
            return;
        }
        self.dirty[jd] = false;
        let (lo, hi) = m.reach[jd];
        let steps = &mut self.steps[jd];
        steps.clear();
        if lo >= hi {
            return;
        }
        let from = j * self.slots + d * m.spd as usize;
        let add = &self.add[from + lo as usize..from + hi as usize];
        let at = jd * (m.len + 1) + lo as usize;
        let row = &mut self.row[at..at + add.len() + 1];
        let (mut sum, mut gain, mut last) = (0.0, 0.0, add[0]);
        row[0] = 0.0;
        for (i, a) in add.iter().enumerate() {
            if *a != last {
                steps.push(lo + i as i32);
                last = *a;
            }
            sum += a;
            gain += a.min(0.0);
            row[i + 1] = sum;
        }
        self.gain[jd] = gain;
    }

    // ------------------------------------------------------------ people

    /// Rest-time rows between p's shift on day d and the days around it (soft rest only).
    fn rest_rows(&self, p: usize, d: usize) -> f64 {
        let m = self.m;
        let cell = &self.cells[p * m.nd + d];
        if cell.n == 0 {
            return 0.0;
        }
        let base = d as i32 * m.spd;
        self.rest_price(p, d, i32::from(cell.s[0].gs) - base, i32::from(cell.s[0].ge) - base)
    }

    /// Start slots of p's patterns of day d inside lo..=hi.
    #[inline]
    fn starts_between(&self, p: usize, d: usize, lo: i32, hi: i32) -> i32 {
        if hi < lo {
            return 0;
        }
        let v = &self.m.pb.starts[p * self.m.nd + d];
        (v.partition_point(|s| *s <= hi) - v.partition_point(|s| *s < lo)) as i32
    }

    pub fn linear_cost(&self, q: &Pattern) -> f64 {
        let m = self.m;
        let (p, d) = (q.person as usize, q.day as usize);
        let dur = q.dur() as f64;
        let mut cost = dur * self.slot_rate(p, d, if q.aux == NONE { q.job } else { NONE });
        if !m.pref.is_empty() {
            let at = (p * m.nd + d) * (m.len + 1);
            let base = d * m.spd as usize;
            cost += m.pref[at + q.ge as usize - base] - m.pref[at + q.gs as usize - base];
        }
        cost
    }

    /// Cost per slot p works on day d: total hours, weekend wish, job wish.
    #[inline]
    fn slot_rate(&self, p: usize, d: usize, job: u16) -> f64 {
        let (m, t) = (self.m, self.m.task);
        let mut rate = m.per_slot;
        if m.weekend_mask >> d & 1 == 1 {
            rate += t.weekend_pref[p] * m.hps;
        }
        if job != NONE {
            rate += t.job_pref[p * m.nj + job as usize] * m.hps;
        }
        rate
    }

    fn shared_hours(&self, q: &Pattern) -> f64 {
        let m = self.m;
        let mut cost = 0.0;
        for &(x, w) in &m.partners[q.person as usize] {
            for o in self.cells[x as usize * m.nd + q.day as usize].shifts() {
                cost += w * f64::from((i32::from(q.ge.min(o.ge)) - i32::from(q.gs.max(o.gs))).max(0));
            }
        }
        cost
    }

    /// Recount the supervision rows of day d.
    fn supervise(&mut self, d: usize) {
        let m = self.m;
        let before: i32 = self.missed[d].iter().map(|r| r.2).sum();
        let mut missed = std::mem::take(&mut self.missed[d]);
        missed.clear();
        let base = d as i32 * m.spd;
        let local = |q: &Pattern| (i32::from(q.gs) - base, i32::from(q.ge) - base);
        for &b in &m.pb.beginners {
            let cell = &self.cells[b * m.nd + d];
            for (k, q) in cell.shifts().iter().enumerate() {
                let (s, e) = local(q);
                let same = |o: &Pattern| m.pb.same_supervision(d, local(o), (s, e), m.threshold);
                if cell.shifts()[..k].iter().any(same) {
                    continue;
                }
                let chosen = 1 + cell.shifts()[k + 1..].iter().filter(|o| same(o)).count() as i32;
                let miss = chosen - self.covering(d, s, e);
                if miss > 0 {
                    missed.push((s, e, miss));
                }
            }
        }
        let after: i32 = missed.iter().map(|r| r.2).sum();
        self.missed[d] = missed;
        match m.task.supervision_rule {
            Rule::Hard => self.units.supervision += i64::from(after - before),
            Rule::Soft(w) => self.slot_cost += w * f64::from(after - before),
        }
    }

    /// The days whose supervision an expert's shift of day d can change.
    fn supervision_days(&self, d: usize) -> std::ops::RangeInclusive<usize> {
        if self.m.nights_supervised {
            d.saturating_sub(1)..=(d + 1).min(self.m.nd - 1)
        } else {
            d..=d
        }
    }

    /// Expert shifts that supervise a beginner shift s..e of day d.
    fn covering(&self, d: usize, s: i32, e: i32) -> i32 {
        let m = self.m;
        let mut n = 0;
        for &x in &m.pb.experts {
            for day in self.supervision_days(d) {
                for q in self.cells[x * m.nd + day].shifts() {
                    n += i32::from(m.pb.supervises(q, d, s, e, m.threshold));
                }
            }
        }
        n
    }

    // ------------------------------------------------------------ moves

    pub fn insert(&mut self, q: &Pattern) {
        self.change(q, 1);
    }

    pub fn remove(&mut self, q: &Pattern) {
        self.change(q, -1);
    }

    fn change(&mut self, q: &Pattern, sign: i32) {
        let m = self.m;
        let (p, d) = (q.person as usize, q.day as usize);
        let pid = p * m.nd + d;
        let f = f64::from(sign);
        self.bump(q.job as usize, q.rs as usize, q.re as usize, sign);
        if q.aux != NONE {
            let (s, e) = q.aux_span();
            self.bump(q.aux as usize, s as usize, e as usize, sign);
        }
        let soft_rest = !m.task.accurate && matches!(m.task.rest, Rule::Soft(_));
        if soft_rest {
            self.resting[p] -= self.rest_rows(p, d);
        }
        let cell = &mut self.cells[pid];
        if sign > 0 {
            cell.s[cell.n as usize] = *q;
            cell.n += 1;
        } else {
            let k = cell.shifts().iter().position(|o| o == q).expect("the shift to remove");
            cell.n -= 1;
            cell.s[k] = cell.s[cell.n as usize];
        }
        let worked = cell.n > 0;
        if soft_rest {
            self.resting[p] += self.rest_rows(p, d);
        }
        let dur = q.dur() as i32 * sign;
        self.hours[p] += dur;
        if m.week_at[pid] != NONE {
            self.week_hours[m.week_at[pid] as usize] += dur;
        }
        self.units.count -= m.count_cost(p, self.shifts[p]).1;
        self.shifts[p] += i64::from(sign);
        self.units.count += m.count_cost(p, self.shifts[p]).1;
        let days = if worked { self.days[p] | 1 << d } else { self.days[p] & !(1 << d) };
        if days != self.days[p] {
            self.days[p] = days;
            self.day_cost[p] = m.days_cost(p, days);
        }
        self.linear[p] += f * self.linear_cost(q);
        if self.shifts[p] == 0 {
            self.linear[p] = 0.0;
            self.resting[p] = 0.0;
        }
        if m.pb.fairness_day[d] {
            self.fair_load[p] += dur;
        }
        for (u, j) in m.unpleasant.iter().enumerate() {
            let slots = exposure_units(m, *j, q);
            self.exposure[u * m.np + p] += slots * sign;
        }
        if !m.partners[p].is_empty() {
            self.coworker_cost += f * self.shared_hours(q);
        }
        if m.supervised && m.is_expert[p] {
            for day in self.supervision_days(d) {
                self.supervise(day);
            }
        } else if m.supervised && m.is_beginner[p] {
            self.supervise(d);
        }
        self.refresh_person(p);
    }

    // ------------------------------------------------------------ pricing

    fn scan_setup(&self, p: usize, d: usize) -> Option<Scan> {
        let m = self.m;
        let person = &m.pb.inst.persons[p];
        let mut fixed = 0.0;
        if self.days[p] >> d & 1 == 0 {
            let after = m.days_cost(p, self.days[p] | 1 << d);
            if after >= BIG && after > self.day_cost[p] {
                return None;
            }
            fixed += after - self.day_cost[p];
        }
        let (now, next) = (m.count_cost(p, self.shifts[p]), m.count_cost(p, self.shifts[p] + 1));
        if next.0 >= BIG {
            return None;
        }
        fixed += next.0 - now.0 + self.pen.count * (next.1 - now.1) as f64;
        let room = m.target[p] - f64::from(self.hours[p]);
        let (week, week_room) = self.week_room(p, d).map_or((None, f64::INFINITY), |(w, _, room)| (Some(w), room));
        let mut dmax = person.max_slots;
        for room in [room, week_room] {
            if m.hard_hours && room.is_finite() {
                dmax = dmax.min((room + 1e-5).floor() as i32);
            }
        }
        let t = m.task;
        let mut scan = Scan {
            fixed,
            lo: 0,
            hi: 0,
            dmin: person.min_slots,
            dmax,
            room,
            week_room,
            week,
            share_others: 0.0,
            share_now: 0.0,
            fair: [(0.0, 0, 0); 4],
            nfair: 0,
            load: self.fair_load[p],
        };
        if t.w_undertime_share > 0.0 {
            scan.share_others = (0..m.np).filter(|x| *x != p).map(|x| self.share(x)).fold(0.0, f64::max);
            scan.share_now = scan.share_others.max(self.share(p));
        }
        if m.pb.fairness_day[d] {
            for &k in m.fair_of[p].iter().take(4) {
                let others = t.fairness[k].1.iter().filter(|x| **x != p).map(|x| self.fair_load[*x]);
                let (lo, hi) = others.fold((i32::MAX, 0), |(a, b), v| (a.min(v), b.max(v)));
                scan.fair[scan.nfair] = (t.w_fairness * m.hps, lo, hi);
                scan.nfair += 1;
            }
        }
        Some(scan)
    }

    /// Cost of `dur` more slots for the person (hours, shares, fairness).
    #[inline]
    fn length_cost(&self, scan: &Scan, p: usize, dur: i32) -> f64 {
        let (m, t) = (self.m, self.m.task);
        let mut cost = self.guide[p] * f64::from(dur);
        if scan.room.is_finite() {
            let left = scan.room - f64::from(dur);
            cost += t.w_undertime * m.hps * (left.max(0.0) - scan.room.max(0.0));
            if left < 0.0 {
                if let Rule::Soft(w) = t.overtime {
                    cost += w * m.hps * (-left - (-scan.room).max(0.0));
                }
            }
            if t.w_undertime_share > 0.0 {
                let after = scan.share_others.max(left.max(0.0) / m.target[p]);
                cost += t.w_undertime_share * (after - scan.share_now);
            }
        }
        if let Some(week) = scan.week {
            cost += self.week_guide[week] * f64::from(dur);
            if let Rule::Soft(w) = t.overtime {
                let over = |room: f64| if room < -1e-5 { -room } else { 0.0 };
                cost += w * m.hps * (over(scan.week_room - f64::from(dur)) - over(scan.week_room));
            }
        }
        for (w, lo, hi) in &scan.fair[..scan.nfair] {
            let (a, b) = (scan.load, scan.load + dur);
            cost += w * f64::from((*hi.max(&b) - *lo.min(&b)) - (*hi.max(&a) - *lo.min(&a)));
        }
        cost
    }

    /// Exposure cost of the shift (unpleasant jobs).
    fn exposure_cost(&self, p: usize, q: &Pattern) -> f64 {
        let m = self.m;
        let mut cost = 0.0;
        for (u, j) in m.unpleasant.iter().enumerate() {
            let extra = exposure_units(m, *j, q);
            if extra > 0 {
                let others = (0..m.np).filter(|x| *x != p).map(|x| self.exposure_share(u, x, 0)).fold(0.0, f64::max);
                let now = others.max(self.exposure_share(u, p, 0));
                cost += m.task.w_unpleasant * (others.max(self.exposure_share(u, p, extra)) - now);
            }
        }
        cost
    }

    /// Supervision change if p worked s..e (local) on day d.
    fn supervision_cost(&self, p: usize, d: usize, s: i32, e: i32) -> f64 {
        let m = self.m;
        let w = match m.task.supervision_rule {
            Rule::Hard => self.pen.supervision,
            Rule::Soft(w) => w,
        };
        if m.is_beginner[p] {
            let covering = self.covering(d, s, e);
            let others = self.cells[p * m.nd + d].shifts();
            if covering == 0 || covering > others.len() as i32 {
                return if covering == 0 { w } else { 0.0 };
            }
            let base = d as i32 * m.spd;
            let local = |q: &Pattern| (i32::from(q.gs) - base, i32::from(q.ge) - base);
            let chosen = others.iter().filter(|q| m.pb.same_supervision(d, local(q), (s, e), m.threshold)).count() as i32;
            return if chosen + 1 > covering { w } else { 0.0 };
        }
        let base = d as i32 * m.spd;
        let q = Pattern { day: d as u16, gs: (base + s) as u16, ge: (base + e) as u16, ..NOBODY };
        let mut cost = 0.0;
        for day in self.supervision_days(d) {
            for (bs, be, _) in &self.missed[day] {
                if m.pb.supervises(&q, day, *bs, *be, m.threshold) {
                    cost -= w;
                }
            }
        }
        cost
    }

    /// Free stretches of p around day d (local slots) and the soft rest prices.
    fn stretches(&self, p: usize, d: usize, out: &mut [(i32, i32); GAPS]) -> usize {
        let m = self.m;
        let base = d as i32 * m.spd;
        let hard = if m.task.accurate || m.task.rest == Rule::Hard { m.rest[p] } else { 0 };
        if !m.task.accurate {
            let mut lo = i32::MIN / 2;
            let mut hi = i32::MAX / 2;
            for x in d.saturating_sub(m.rest_days[p])..d {
                if let Some(q) = self.cells[p * m.nd + x].shifts().first() {
                    lo = lo.max(i32::from(q.ge) - base + hard);
                }
            }
            for x in d + 1..=(d + m.rest_days[p]).min(m.nd - 1) {
                if let Some(q) = self.cells[p * m.nd + x].shifts().first() {
                    hi = hi.min(i32::from(q.gs) - base - hard);
                }
            }
            out[0] = (lo, hi);
            return 1;
        }
        let reach = m.rest_days[p] + 1;
        let mut busy = [(0i32, 0i32); NEAR];
        let mut n = 0;
        for x in d.saturating_sub(reach)..=(d + reach).min(m.nd - 1) {
            for q in self.cells[p * m.nd + x].shifts() {
                let (s, e) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
                // Only what leaves less than the whole day free.
                if e + hard > 0 && s - hard < m.len as i32 {
                    busy[n] = (s, e);
                    n += 1;
                }
            }
        }
        busy[..n].sort_unstable();
        let (mut lo, mut k) = (i32::MIN / 2, 0);
        for (s, e) in &busy[..n] {
            if *s - hard > lo {
                out[k] = (lo, *s - hard);
                k += 1;
            }
            lo = lo.max(*e + hard);
        }
        out[k] = (lo, i32::MAX / 2);
        k + 1
    }

    /// Soft rest price of working s..e on day d next to the neighbours' shifts.
    fn rest_price(&self, p: usize, d: usize, s: i32, e: i32) -> f64 {
        let m = self.m;
        let Rule::Soft(w) = m.task.rest else { return 0.0 };
        let mut rows = 0;
        for x in d.saturating_sub(m.rest_days[p])..d {
            if let Some(q) = self.cells[p * m.nd + x].shifts().first() {
                let last = i32::from(q.ge) - d as i32 * m.spd + m.rest[p] - 1;
                rows += self.starts_between(p, d, s, last);
            }
        }
        for x in d + 1..=(d + m.rest_days[p]).min(m.nd - 1) {
            if let Some(q) = self.cells[p * m.nd + x].shifts().first() {
                let first = i32::from(q.gs) - x as i32 * m.spd;
                rows += self.starts_between(p, x, first, e - (x - d) as i32 * m.spd + m.rest[p] - 1);
            }
        }
        w * f64::from(rows)
    }

    /// Exact search cost of adding one pattern; BIG or more = not allowed.
    pub fn price(&mut self, q: &Pattern) -> f64 {
        match self.room_for(q) {
            Some(scan) => self.price_pattern(&scan, q),
            None => BIG,
        }
    }

    /// Do the person's own rules allow this shift, whatever the others work?
    pub fn fits(&self, q: &Pattern) -> bool {
        self.room_for(q).is_some()
    }

    fn room_for(&self, q: &Pattern) -> Option<Scan> {
        let m = self.m;
        let (p, d) = (q.person as usize, q.day as usize);
        let base = d as i32 * m.spd;
        let scan = self.scan_setup(p, d)?;
        let (s, e) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
        let mut gaps = [(0, 0); GAPS];
        let n = self.stretches(p, d, &mut gaps);
        let cell = &self.cells[p * m.nd + d];
        let full = if m.task.accurate { PER_DAY } else { 1 };
        if cell.n as usize >= full || !gaps[..n].iter().any(|g| g.0 <= s && e <= g.1) {
            return None;
        }
        if m.hard_hours && f64::from(e - s) > scan.room.min(scan.week_room) + 1e-5 {
            return None;
        }
        Some(scan)
    }

    fn price_pattern(&mut self, scan: &Scan, q: &Pattern) -> f64 {
        let m = self.m;
        let (p, d) = (q.person as usize, q.day as usize);
        let base = d as i32 * m.spd;
        let mut cost = scan.fixed + self.row_cost(q.job as usize, d, i32::from(q.rs) - base, i32::from(q.re) - base);
        if q.aux != NONE {
            let (s, e) = q.aux_span();
            cost += self.row_cost(q.aux as usize, d, i32::from(s) - base, i32::from(e) - base);
        }
        if cost >= BIG * 0.5 {
            return BIG;
        }
        let (s, e) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
        cost += self.linear_cost(q) + self.length_cost(scan, p, e - s);
        if !m.unpleasant.is_empty() {
            cost += self.exposure_cost(p, q);
        }
        if !m.partners[p].is_empty() {
            cost += self.shared_hours(q);
        }
        if m.supervised && (m.is_beginner[p] || m.is_expert[p]) {
            cost += self.supervision_cost(p, d, s, e);
        }
        if !m.task.accurate && matches!(m.task.rest, Rule::Soft(_)) {
            cost += self.rest_price(p, d, s, e);
        }
        cost
    }

    fn row_cost(&mut self, j: usize, d: usize, s: i32, e: i32) -> f64 {
        self.refresh_row(j, d);
        let at = (j * self.m.nd + d) * (self.m.len + 1);
        self.row[at + e as usize] - self.row[at + s as usize]
    }

    /// The cheapest shift p can add on day d, if it costs less than `bar`.
    /// `skip` = chance to overlook a candidate, which keeps the greedy
    /// rebuilding from always making the same choice.
    pub fn best_shift(&mut self, p: usize, d: usize, bar: f64, skip: f64, rng: &mut Rng) -> Option<(f64, Pattern)> {
        let m = self.m;
        let pid = p * m.nd + d;
        let info = &m.cells[pid];
        if info.is_empty() || self.cells[pid].n as usize >= if m.task.accurate { PER_DAY } else { 1 } {
            return None;
        }
        let mut scan = self.scan_setup(p, d)?;
        let mut gaps = [(0, 0); GAPS];
        let ngaps = self.stretches(p, d, &mut gaps);
        let mut best = bar;
        let mut found: Option<Pattern> = None;
        let base = d as i32 * m.spd;
        let simple = m.unpleasant.is_empty()
            && m.partners[p].is_empty()
            && !(m.supervised && (m.is_beginner[p] || m.is_expert[p]))
            && (m.task.accurate || !matches!(m.task.rest, Rule::Soft(_)));
        let blink = (skip * 256.0) as u64;
        let pref_at = pid * (m.len + 1);
        let has_pref = !m.pref.is_empty() && m.pb.inst.persons[p].prefs.is_some();

        for cj in &info.jobs {
            let j = cj.job as usize;
            self.refresh_row(j, d);
            let jd = j * m.nd + d;
            let rate = self.slot_rate(p, d, cj.job);
            for gap in &gaps[..ngaps] {
                scan.lo = cj.lo.max(gap.0);
                scan.hi = cj.hi.min(gap.1);
                if scan.hi - scan.lo < scan.dmin || scan.dmax < scan.dmin {
                    continue;
                }
                let longest = scan.dmax.min(scan.hi - scan.lo);
                if simple && !has_pref {
                    // Nothing on this job can beat what is already found.
                    let floor = scan.fixed
                        + self.gain[jd]
                        + (rate * f64::from(longest)).min(rate * f64::from(scan.dmin))
                        + self.length_cost(&scan, p, longest).min(self.length_cost(&scan, p, scan.dmin));
                    if floor >= best && scan.nfair == 0 {
                        continue;
                    }
                }
                let mut points = std::mem::take(&mut self.points);
                points.clear();
                points.push(scan.lo);
                points.push(scan.hi);
                points.extend(self.steps[jd].iter().filter(|t| **t > scan.lo && **t < scan.hi));
                if has_pref {
                    points.extend(m.pref_steps[pid].iter().filter(|t| **t > scan.lo && **t < scan.hi));
                }
                for &(x, _) in &m.partners[p] {
                    for q in self.cells[x as usize * m.nd + d].shifts() {
                        for t in [i32::from(q.gs) - base, i32::from(q.ge) - base] {
                            if t > scan.lo && t < scan.hi {
                                points.push(t);
                            }
                        }
                    }
                }
                if m.supervised && m.is_beginner[p] {
                    // Where an expert's shift starts and ends decides whether it counts.
                    for &x in &m.pb.experts {
                        for day in self.supervision_days(d) {
                            for q in self.cells[x * m.nd + day].shifts() {
                                for t in [i32::from(q.gs) - base, i32::from(q.ge) - base] {
                                    if t > scan.lo && t < scan.hi {
                                        points.push(t);
                                    }
                                }
                            }
                        }
                    }
                } else if m.supervised && m.is_expert[p] {
                    for day in self.supervision_days(d) {
                        let shift = (day as i32 - d as i32) * m.spd;
                        for (bs, be, _) in &self.missed[day] {
                            for t in [bs + shift, be + shift] {
                                if t > scan.lo && t < scan.hi {
                                    points.push(t);
                                }
                            }
                        }
                    }
                }
                points.push(scan.lo + rng.below((scan.hi - scan.lo) as usize) as i32);
                points.sort_unstable();
                points.dedup();
                let room = scan.room.min(scan.week_room);
                let target = if room.is_finite() { (room.floor() as i32).clamp(scan.dmin, longest) } else { longest };
                let random = scan.dmin + rng.below((longest - scan.dmin + 1) as usize) as i32;
                let lengths = [longest, scan.dmin, target, random];
                let nlen = if longest == scan.dmin { 1 } else { 4 };
                let row_at = jd * (m.len + 1);

                let mut consider = |st: &mut Self, s: i32, e: i32| {
                    st.work += 1;
                    if blink > 0 && rng.u64() & 255 < blink {
                        return;
                    }
                    let slot = st.row[row_at + e as usize] - st.row[row_at + s as usize];
                    if slot >= BIG * 0.5 {
                        return;
                    }
                    let mut cost = scan.fixed + slot + rate * f64::from(e - s);
                    if has_pref {
                        cost += m.pref[pref_at + e as usize] - m.pref[pref_at + s as usize];
                    }
                    cost += st.length_cost(&scan, p, e - s);
                    if simple && cost >= best {
                        return;
                    }
                    let q = Pattern {
                        person: p as u16,
                        day: d as u16,
                        job: cj.job,
                        aux: NONE,
                        gs: (base + s) as u16,
                        ge: (base + e) as u16,
                        rs: (base + s) as u16,
                        re: (base + e) as u16,
                    };
                    if !simple {
                        if !m.unpleasant.is_empty() {
                            cost += st.exposure_cost(p, &q);
                        }
                        cost += st.shared_hours(&q);
                        if m.supervised && (m.is_beginner[p] || m.is_expert[p]) {
                            cost += st.supervision_cost(p, d, s, e);
                        }
                        if !m.task.accurate {
                            cost += st.rest_price(p, d, s, e);
                        }
                        if cost >= best {
                            return;
                        }
                    }
                    if info.aliased && !st.belongs(&q) {
                        return;
                    }
                    best = cost;
                    found = Some(q);
                };
                for (a, &s) in points.iter().enumerate() {
                    for &e in &points[a + 1..] {
                        if e - s > longest {
                            break;
                        }
                        if e - s >= scan.dmin {
                            consider(self, s, e);
                        }
                    }
                    for n in &lengths[..nlen] {
                        if s + n <= scan.hi {
                            consider(self, s, s + n);
                        }
                        if s - n >= scan.lo {
                            consider(self, s - n, s);
                        }
                    }
                }
                self.points = points;
            }
        }
        for q in &info.extras {
            self.work += 1;
            if blink > 0 && rng.u64() & 255 < blink {
                continue;
            }
            let (s, e) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
            if !gaps[..ngaps].iter().any(|g| g.0 <= s && e <= g.1) {
                continue;
            }
            if m.hard_hours && f64::from(e - s) > scan.room.min(scan.week_room) + 1e-5 {
                continue;
            }
            let cost = self.price_pattern(&scan, q);
            if cost < best {
                best = cost;
                found = Some(*q);
            }
        }
        found.map(|q| (best, q))
    }

    /// Any shift p may add on day d, whatever it costs: starts and ends lean on
    /// the steps of the demand, lengths on the shortest shift. None = no luck.
    pub fn random_shift(&mut self, p: usize, d: usize, rng: &mut Rng) -> Option<(f64, Pattern)> {
        let m = self.m;
        let info = &m.cells[p * m.nd + d];
        let person = &m.pb.inst.persons[p];
        let choices = info.jobs.len() * 4 + info.extras.len().min(8);
        if choices == 0 {
            return None;
        }
        let base = d as i32 * m.spd;
        for _ in 0..4 {
            self.work += 2;
            let k = rng.below(choices);
            let q = if k < info.jobs.len() * 4 {
                let cj = info.jobs[k / 4];
                self.refresh_row(cj.job as usize, d);
                let steps = &self.steps[cj.job as usize * m.nd + d];
                let edge = |rng: &mut Rng| match rng.below(steps.len() + 3) {
                    0 => cj.lo,
                    1 => cj.hi,
                    2 => cj.lo + rng.below((cj.hi - cj.lo + 1) as usize) as i32,
                    n => steps[n - 3],
                };
                let len = match rng.below(3) {
                    0 => person.min_slots,
                    1 => person.max_slots,
                    _ => person.min_slots + rng.below((person.max_slots - person.min_slots + 1).max(1) as usize) as i32,
                };
                let at = edge(rng);
                let (s, e) = if rng.u64() & 1 == 0 { (at, at + len) } else { (at - len, at) };
                if s < cj.lo || e > cj.hi {
                    continue;
                }
                let (gs, ge) = ((base + s) as u16, (base + e) as u16);
                let q = Pattern { person: p as u16, day: d as u16, job: cj.job, aux: NONE, gs, ge, rs: gs, re: ge };
                if info.aliased && !self.belongs(&q) {
                    continue;
                }
                q
            } else {
                info.extras[rng.below(info.extras.len())]
            };
            let cost = self.price(&q);
            if cost < BIG * 0.5 {
                return Some((cost, q));
            }
        }
        None
    }

    /// Is this shift attributed to its day (and not to the neighbour that reaches it too)?
    fn belongs(&self, q: &Pattern) -> bool {
        let pb = self.m.pb;
        pb.index.get(&(q.person, q.job, q.aux, q.gs, q.ge)).is_some_and(|i| pb.patterns[*i as usize].day == q.day)
    }

    // ------------------------------------------------------------ reading

    pub fn all(&self) -> Vec<Pattern> {
        self.cells.iter().flat_map(|c| c.shifts().iter().copied()).collect()
    }

    pub fn ids(&self) -> Vec<u32> {
        self.cells
            .iter()
            .flat_map(|c| c.shifts())
            .map(|q| self.m.pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)])
            .collect()
    }

    /// A slot with open demand: a random unit on a random short day. (job, slot)
    pub fn open_slot(&self, rng: &mut Rng) -> Option<(usize, usize)> {
        let m = self.m;
        if self.units.open <= 0 {
            return None;
        }
        let mut k = rng.below(self.units.open as usize) as i32;
        let at = self.open_on.iter().position(|n| {
            k -= n;
            k < 0
        })?;
        let (pool, day) = (at / self.clock_days, at % self.clock_days);
        k += self.open_on[at];
        let from = day * m.spd as usize;
        for g in from..(from + m.spd as usize).min(self.slots) {
            let missing = if pool < m.nj {
                m.pb.need[pool * self.slots + g].min - self.count[pool * self.slots + g]
            } else {
                let group = pool - m.nj;
                m.pb.group_need[group * self.slots + g].min - self.group_count(group, g)
            };
            if missing > 0 {
                k -= missing;
                if k < 0 {
                    if pool < m.nj {
                        return Some((pool, g));
                    }
                    let jobs = &m.pb.inst.groups[pool - m.nj].jobs;
                    return (!jobs.is_empty()).then(|| (jobs[rng.below(jobs.len())], g));
                }
            }
        }
        None
    }
}

fn exposure_units(m: &Model, j: usize, q: &Pattern) -> i32 {
    let mut slots = 0;
    if q.job as usize == j {
        slots += i32::from(q.re - q.rs);
    }
    if q.aux as usize == j {
        let (s, e) = q.aux_span();
        slots += i32::from(e - s);
    }
    if m.pb.inst.jobs[j].by_duration {
        slots
    } else {
        i32::from(slots > 0)
    }
}
