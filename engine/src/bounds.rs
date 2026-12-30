//! Lower bounds, so that "optimal" and "infeasible" are proven statements.
//!
//! Lagrangian relaxation: demand and caps of a slot get a price, a person's
//! hours get a price, and what is left falls apart into independent choices of
//! the best shift per person and day. EVERY price vector gives a valid lower
//! bound; the subgradient steps only look for a good one. The hours of a calendar
//! week with a limit of its own get a price in the same way. Rules this file does
//! not know (rest between days, ratios) are left out, which can only make the
//! bound smaller, never wrong.
//!
//! Supervision enters by what follows from it when an expert has to be there for
//! the whole shift of a beginner: whoever covers a demanded slot, somebody who is
//! not a beginner works then, an expert in any job or another one in that job.

use crate::config::Rule;
use crate::model::{Model, BIG};
use crate::patterns::Pattern;
use crate::payload::{Skill, NONE, NO_MAX};

/// Which objective is bounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The task's objective without its demand slack (demand still binds when hard).
    Objective,
    /// Open demand slots alone. Above zero, no fully staffed schedule exists.
    Open,
}

#[derive(Clone, Copy)]
struct Active {
    pool: u32,
    g: u32,
    min: i32,
    max: i32,
    raised: i32,
}

#[derive(Clone, Copy, Default)]
struct Pick {
    cost: f64,
    job: u16,
    s: i32,
    e: i32,
    extra: u32,
}

const GRID: u32 = u32::MAX;

/// The hard limits on which days a person works.
struct DayLimits {
    run: usize,
    most: usize,
    least: usize,
    /// (days, how many of them at most): weekends, special days.
    capped: [(u64, usize); 2],
}

impl DayLimits {
    fn fits(&self, days: u64) -> bool {
        let n = days.count_ones() as usize;
        let (mut longest, mut x) = (0, days);
        while x != 0 {
            x &= x >> 1;
            longest += 1;
        }
        longest <= self.run && n <= self.most && n >= self.least && self.capped.iter().all(|(mask, cap)| (days & mask).count_ones() as usize <= *cap)
    }
}

/// Everything a bound needs to go on later where it stopped.
#[derive(Clone, Debug)]
pub struct Prices {
    lam: Vec<f64>,
    guard: Vec<f64>,
    hour: Vec<f64>,
    week: Vec<f64>,
    share_log: Vec<f64>,
    fair_log: Vec<Vec<(f64, f64)>>,
    exposure_log: Vec<Vec<f64>>,
    pub best: f64,
    theta: f64,
    steps: u64,
}

/// The rules contradict each other whatever the prices: a proof, as opposed to
/// a merely large number.
pub const IMPOSSIBLE: f64 = f64::INFINITY;

/// Prices stay below this, so sums keep their precision.
const TOP_PRICE: f64 = 1e6;

pub struct Dual<'m, 'a> {
    m: &'m Model<'a>,
    kind: Kind,
    active: Vec<Active>,
    /// Price of one more person in the pool at the slot (> 0: scarce demand, < 0: scarce people).
    lam: Vec<f64>,
    /// Price (<= 0) of having someone other than a beginner there, per entry of
    /// `active`. Empty when supervision does not count.
    guard: Vec<f64>,
    /// Price of a missing target slot per person.
    hour: Vec<f64>,
    /// Price (>= 0) of a slot worked in a calendar week with a limit (Model::week_at).
    week: Vec<f64>,
    share_log: Vec<f64>,
    fair_log: Vec<Vec<(f64, f64)>>,
    exposure_log: Vec<Vec<f64>>,
    /// Lowest price a slot may have: what an open slot costs.
    floor: f64,
    pub best: f64,
    /// `lam`, `hour`, `guard` and `week` there.
    best_point: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>),
    theta: f64,
    stale: u32,
    direction: Vec<f64>,
    // scratch: running sums of the prices, and head counts, per table (see
    // `table_of`), job and slot
    price: Vec<f64>,
    cover: Vec<i32>,
    pub steps: u64,
}

impl<'m, 'a> Dual<'m, 'a> {
    fn bare(m: &'m Model<'a>, kind: Kind) -> Dual<'m, 'a> {
        let slots = m.pb.slots;
        let mut active = Vec::new();
        for (at, need) in m.pb.need.iter().chain(&m.pb.group_need).enumerate() {
            if need.min > 0 || need.max < NO_MAX {
                active.push(Active {
                    pool: (at / slots) as u32,
                    g: (at % slots) as u32,
                    min: need.min,
                    max: need.max,
                    raised: if m.task.raise_caps { need.raised_max } else { need.max },
                });
            }
        }
        let floor = match (kind, m.task.demand) {
            (Kind::Open, _) => -1.0,
            (Kind::Objective, Rule::Hard) => -TOP_PRICE,
            // Open demand is counted by the other kind of bound.
            (Kind::Objective, Rule::Soft(_)) => 0.0,
        };
        let start = match kind {
            Kind::Open => -1.0,
            Kind::Objective => 0.0,
        };
        let lam: Vec<f64> = active.iter().map(|a| if a.min > 0 { start } else { 0.0 }).collect();
        let guarded = m.supervised && m.task.supervision_rule == Rule::Hard && m.threshold >= 1.0 && floor < 0.0;
        let tables = if guarded { 3 } else { 1 };
        Dual {
            m,
            kind,
            direction: vec![0.0; lam.len() * 2 + m.np + m.week_cap.len()],
            guard: if guarded { vec![0.0; lam.len()] } else { Vec::new() },
            lam,
            hour: vec![0.0; m.np],
            week: vec![0.0; m.week_cap.len()],
            share_log: vec![0.0; m.np],
            fair_log: m.task.fairness.iter().map(|f| vec![(0.0, 0.0); f.1.len()]).collect(),
            exposure_log: vec![vec![0.0; m.np]; m.unpleasant.len()],
            floor,
            best: f64::NEG_INFINITY,
            best_point: (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
            theta: 1.0,
            stale: 0,
            price: vec![0.0; tables * m.nj * (slots + 1)],
            cover: vec![0; tables * m.nj * slots],
            steps: 0,
            active,
        }
    }

    pub fn new(m: &'m Model<'a>, kind: Kind) -> Dual<'m, 'a> {
        let mut dual = Dual::bare(m, kind);
        let floor = dual.floor;
        let wanted = m.task.w_undertime * m.hps;
        if kind == Kind::Objective {
            for p in 0..m.np {
                dual.hour[p] = dual.hour_cap(p, &dual.share_weights());
            }
            // Starting prices: nobody competes / demand is the bottleneck /
            // people are. The best of the three is where the steps begin.
            dual.probe();
            let caps = dual.hour.clone();
            let mean = caps.iter().sum::<f64>() / caps.len().max(1) as f64;
            for level in [mean.max(wanted), -m.per_slot] {
                if level != 0.0 {
                    let lam: Vec<f64> = dual
                        .active
                        .iter()
                        .map(|a| if level > 0.0 && a.max < NO_MAX || level < 0.0 && a.min > 0 { level.max(floor) } else { 0.0 })
                        .collect();
                    let old = std::mem::replace(&mut dual.lam, lam);
                    let before = dual.best;
                    dual.probe();
                    if dual.best <= before {
                        dual.lam = old;
                    }
                }
            }
        } else {
            dual.probe();
        }
        dual
    }

    /// Continue from saved prices.
    pub fn resume(m: &'m Model<'a>, kind: Kind, from: Prices) -> Dual<'m, 'a> {
        let mut dual = Dual::bare(m, kind);
        dual.best_point = (from.lam.clone(), from.hour.clone(), from.guard.clone(), from.week.clone());
        dual.lam = from.lam;
        dual.guard = from.guard;
        dual.hour = from.hour;
        dual.week = from.week;
        dual.share_log = from.share_log;
        dual.fair_log = from.fair_log;
        dual.exposure_log = from.exposure_log;
        dual.best = from.best;
        dual.theta = from.theta;
        dual.steps = from.steps;
        dual
    }

    pub fn save(self) -> Prices {
        let (lam, hour, guard, week) =
            if self.best_point.0.is_empty() { (self.lam, self.hour, self.guard, self.week) } else { self.best_point };
        Prices {
            lam,
            guard,
            hour,
            week,
            share_log: self.share_log,
            fair_log: self.fair_log,
            exposure_log: self.exposure_log,
            best: self.best,
            theta: self.theta,
            steps: self.steps,
        }
    }

    fn softmax(logs: impl Iterator<Item = f64> + Clone, total: f64) -> Vec<f64> {
        let top = logs.clone().fold(f64::NEG_INFINITY, f64::max);
        let v: Vec<f64> = logs.map(|x| libm::exp(x - top)).collect();
        let sum: f64 = v.iter().sum();
        v.into_iter().map(|x| x / sum * total).collect()
    }

    fn share_weights(&self) -> Vec<f64> {
        let m = self.m;
        if self.kind == Kind::Open || m.task.w_undertime_share <= 0.0 {
            return vec![0.0; m.np];
        }
        let logs = (0..m.np).map(|p| if m.target[p].is_finite() { self.share_log[p] } else { f64::NEG_INFINITY });
        if !logs.clone().any(f64::is_finite) {
            return vec![0.0; m.np];
        }
        Self::softmax(logs, m.task.w_undertime_share)
    }

    /// Highest price of one missing target slot of p.
    fn hour_cap(&self, p: usize, shares: &[f64]) -> f64 {
        let m = self.m;
        if self.kind == Kind::Open || !m.target[p].is_finite() {
            return 0.0;
        }
        m.task.w_undertime * m.hps + shares[p] / m.target[p]
    }

    fn hour_floor(&self, p: usize) -> f64 {
        let m = self.m;
        match m.task.overtime {
            _ if !m.target[p].is_finite() => 0.0,
            Rule::Hard => f64::NEG_INFINITY,
            Rule::Soft(w) if self.kind == Kind::Objective => -w * m.hps,
            Rule::Soft(_) => 0.0,
        }
    }

    /// Highest price of a slot in a full week: what working beyond its limit costs.
    fn week_top(&self) -> f64 {
        match self.m.task.overtime {
            Rule::Hard => TOP_PRICE,
            Rule::Soft(w) if self.kind == Kind::Objective => w * self.m.hps,
            Rule::Soft(_) => 0.0,
        }
    }

    /// The most slots of week w that cost nothing.
    fn week_most(&self, w: usize) -> f64 {
        if self.m.hard_hours { self.m.week_low[w] } else { self.m.week_cap[w] }
    }

    /// Which running sums a person's shifts are priced with: 0 for a beginner (and
    /// for everybody when supervision does not count), 1 for an expert, 2 else.
    fn table_of(&self, p: usize) -> usize {
        match self.m.pb.inst.persons[p].skill {
            _ if self.guard.is_empty() => 0,
            Skill::Beginner => 0,
            Skill::Expert => 1,
            Skill::Other => 2,
        }
    }

    fn keep_best(&mut self, value: f64) {
        self.best = value;
        self.best_point = (self.lam.clone(), self.hour.clone(), self.guard.clone(), self.week.clone());
    }

    fn probe(&mut self) -> f64 {
        let (value, _, _) = self.evaluate();
        if value > self.best {
            self.keep_best(value);
        }
        value
    }

    /// Bound at the current prices, plus the subgradient in `lam` (then `guard`)
    /// and `hour` (then `week`).
    fn evaluate(&mut self) -> (f64, Vec<f64>, Vec<f64>) {
        let m = self.m;
        let slots = m.pb.slots;
        let objective = self.kind == Kind::Objective;
        let shares = self.share_weights();
        self.steps += 1;

        // ---- slots: the head count each pool would like at these prices
        let mut value = 0.0;
        let mut wish = vec![0i32; self.active.len()];
        self.price.fill(0.0);
        for (k, a) in self.active.iter().enumerate() {
            let lam = self.lam[k];
            let mut best = (f64::INFINITY, 0);
            for n in [0, a.min, a.max, a.raised] {
                if n > a.raised || n >= NO_MAX {
                    continue;
                }
                let mut cost = -lam * f64::from(n);
                if n < a.min {
                    if self.floor <= -TOP_PRICE {
                        continue;
                    }
                    cost += -self.floor * f64::from(a.min - n);
                }
                if n > a.max && objective {
                    cost += m.task.w_over_cap * f64::from(n - a.max);
                }
                if cost < best.0 {
                    best = (cost, n);
                }
            }
            if best.0.is_infinite() {
                // min above max: no head count fits.
                return (IMPOSSIBLE, Vec::new(), Vec::new());
            }
            value += best.0;
            wish[k] = best.1;
            if lam != 0.0 {
                let (pool, g) = (a.pool as usize, a.g as usize);
                if pool < m.nj {
                    self.price[pool * (slots + 1) + g + 1] += lam;
                } else {
                    for j in &m.pb.inst.groups[pool - m.nj].jobs {
                        self.price[j * (slots + 1) + g + 1] += lam;
                    }
                }
            }
        }
        let table = m.nj * (slots + 1);
        if !self.guard.is_empty() {
            // One slot left open releases the demand and the guard together, so
            // their prices share its cost.
            self.price.copy_within(0..table, table);
            self.price.copy_within(0..table, 2 * table);
            for (k, a) in self.active.iter().enumerate() {
                if a.min == 0 {
                    continue;
                }
                let mu = self.guard[k].max(self.floor - self.lam[k].min(0.0)).min(0.0);
                self.guard[k] = mu;
                if mu == 0.0 {
                    continue;
                }
                value -= mu;
                let at = a.g as usize + 1;
                for j in 0..m.nj {
                    self.price[table + j * (slots + 1) + at] += mu;
                }
                let pool = a.pool as usize;
                if pool < m.nj {
                    self.price[2 * table + pool * (slots + 1) + at] += mu;
                } else {
                    for j in &m.pb.inst.groups[pool - m.nj].jobs {
                        self.price[2 * table + j * (slots + 1) + at] += mu;
                    }
                }
            }
        }
        for row in self.price.chunks_exact_mut(slots + 1) {
            let mut sum = 0.0;
            for x in row.iter_mut() {
                sum += *x;
                *x = sum;
            }
        }

        // ---- people
        let mut fair_rate = vec![0.0; m.np];
        let mut unpleasant_rate = vec![0.0; m.unpleasant.len() * m.np];
        if objective {
            for (k, (_, members)) in m.task.fairness.iter().enumerate() {
                let w = m.task.w_fairness * m.hps;
                let up = Self::softmax(self.fair_log[k].iter().map(|x| x.0), w);
                let down = Self::softmax(self.fair_log[k].iter().map(|x| x.1), w);
                for (i, p) in members.iter().enumerate() {
                    fair_rate[*p] += up[i] - down[i];
                }
            }
            for (u, j) in m.unpleasant.iter().enumerate() {
                let w = Self::softmax(self.exposure_log[u].iter().copied(), m.task.w_unpleasant);
                let unit = if m.pb.inst.jobs[*j].by_duration { m.hps } else { 1.0 };
                for p in 0..m.np {
                    let t = m.pb.inst.persons[p].target;
                    unpleasant_rate[u * m.np + p] = w[p] * unit / if t > 0.0 { t } else { 1.0 };
                }
            }
        }
        self.cover.fill(0);
        let mut hours = vec![0i32; m.np];
        let mut week_hours = vec![0i32; m.week_cap.len()];
        let week_top = self.week_top();
        for w in 0..self.week.len() {
            self.week[w] = self.week[w].clamp(0.0, week_top);
            value -= self.week[w] * self.week_most(w);
        }
        let mut wanted = vec![0.0; m.np];
        let mut fair_load = vec![0i32; m.np];
        let mut exposure = vec![0.0; unpleasant_rate.len()];
        let mut picks: Vec<Vec<Pick>> = vec![Vec::new(); m.nd];
        let mut costs = vec![0.0; m.nd];
        for p in 0..m.np {
            self.hour[p] = self.hour[p].min(self.hour_cap(p, &shares)).max(self.hour_floor(p));
            if m.target[p].is_finite() {
                // What missing or extra hours cost, plus the hours bought at this
                // price: cheapest at one of the totals p can reach next to the target.
                let (low, high) = m.near_target[p];
                let under = self.hour_cap(p, &shares) * (m.target[p] - low) + self.hour[p] * low;
                let over = -self.hour_floor(p) * (high - m.target[p]) + self.hour[p] * high;
                (value, wanted[p]) = if high.is_finite() && over < under { (value + over, high) } else { (value + under, low) };
            }
            let mut forced = 0u64;
            for d in 0..m.nd {
                picks[d].clear();
                let info = &m.cells[p * m.nd + d];
                if info.is_empty() {
                    costs[d] = 0.0;
                    continue;
                }
                let fair = if m.pb.fairness_day[d] { fair_rate[p] } else { 0.0 };
                costs[d] = self.best_day(p, d, fair, &unpleasant_rate, &mut picks[d]);
                if info.pins_on(d).next().is_some() {
                    forced |= 1 << d;
                }
                if costs[d] == IMPOSSIBLE {
                    return (IMPOSSIBLE, Vec::new(), Vec::new());
                }
            }
            let (cost, chosen) = self.choose_days(p, &costs, forced);
            if cost == IMPOSSIBLE {
                return (IMPOSSIBLE, Vec::new(), Vec::new());
            }
            value += cost;
            let of = self.table_of(p);
            for d in 0..m.nd {
                if chosen >> d & 1 == 0 {
                    continue;
                }
                let base = d * m.spd as usize;
                for pick in &picks[d] {
                    let mut book = |j: usize, s: i32, e: i32| {
                        for g in base + s as usize..base + e as usize {
                            self.cover[(of * m.nj + j) * slots + g] += 1;
                        }
                        let u = m.unpleasant_ix[j];
                        if u != NONE && e > s {
                            let by_duration = m.pb.inst.jobs[j].by_duration;
                            exposure[u as usize * m.np + p] += if by_duration { f64::from(e - s) } else { 1.0 };
                        }
                    };
                    let length;
                    if pick.extra == GRID {
                        book(pick.job as usize, pick.s, pick.e);
                        length = pick.e - pick.s;
                    } else {
                        let q = &m.cells[p * m.nd + d].extras[pick.extra as usize];
                        let local = |g: u16| i32::from(g) - base as i32;
                        book(q.job as usize, local(q.rs), local(q.re));
                        if q.aux != NONE {
                            let (s, e) = q.aux_span();
                            book(q.aux as usize, local(s), local(e));
                        }
                        length = q.dur() as i32;
                    }
                    hours[p] += length;
                    if m.week_at[p * m.nd + d] != NONE {
                        week_hours[m.week_at[p * m.nd + d] as usize] += length;
                    }
                    if m.pb.fairness_day[d] {
                        fair_load[p] += length;
                    }
                }
            }
        }

        // ---- how far people and slots disagree
        let mut slope = Vec::with_capacity(self.active.len() + self.guard.len());
        let in_pool = |of: usize, a: &Active| -> i32 {
            let (pool, g) = (a.pool as usize, a.g as usize);
            if pool < m.nj {
                self.cover[(of * m.nj + pool) * slots + g]
            } else {
                m.pb.inst.groups[pool - m.nj].jobs.iter().map(|j| self.cover[(of * m.nj + j) * slots + g]).sum()
            }
        };
        for (k, a) in self.active.iter().enumerate() {
            let got: i32 = (0..if self.guard.is_empty() { 1 } else { 3 }).map(|of| in_pool(of, a)).sum();
            let lam = self.lam[k];
            // At price 0 (or the floor) every head count in a range is a best answer.
            let want = if lam == 0.0 {
                got.clamp(a.min.min(a.max), a.max.max(a.min))
            } else if lam <= self.floor {
                got.min(a.min)
            } else {
                wish[k]
            };
            let mut s = f64::from(got - want);
            if lam == 0.0 && a.max >= NO_MAX {
                s = s.min(0.0);
            }
            slope.push(s);
        }
        for (a, mu) in self.active.iter().zip(&self.guard) {
            let experts: i32 = (0..m.nj).map(|j| self.cover[(m.nj + j) * slots + a.g as usize]).sum();
            let s = f64::from(experts + in_pool(2, a) - 1);
            slope.push(if a.min == 0 || *mu == 0.0 && s > 0.0 { 0.0 } else { s });
        }
        let missing: Vec<f64> =
            (0..m.np).map(|p| if m.target[p].is_finite() { m.target[p] - f64::from(hours[p]) } else { 0.0 }).collect();
        let mut hour_slope: Vec<f64> =
            (0..m.np).map(|p| if m.target[p].is_finite() { wanted[p] - f64::from(hours[p]) } else { 0.0 }).collect();
        for (w, worked) in week_hours.iter().enumerate() {
            let over = f64::from(*worked) - self.week_most(w);
            // A price at its end cannot go further.
            let stuck = self.week[w] <= 0.0 && over < 0.0 || self.week[w] >= week_top && over > 0.0;
            hour_slope.push(if stuck { 0.0 } else { over });
        }
        if objective {
            // Shared terms: weight moves to whoever is worst off.
            let pace = 0.5 / (1.0 + self.steps as f64 / 40.0);
            if m.task.w_undertime_share > 0.0 {
                for p in 0..m.np {
                    if m.target[p].is_finite() {
                        self.share_log[p] += pace * 4.0 * (missing[p] / m.target[p]).clamp(-1.0, 1.0);
                    }
                }
            }
            for (k, (_, members)) in m.task.fairness.iter().enumerate() {
                let top = members.iter().map(|p| fair_load[*p]).max().unwrap_or(0).max(1);
                for (i, p) in members.iter().enumerate() {
                    let x = f64::from(fair_load[*p]) / f64::from(top);
                    self.fair_log[k][i].0 += pace * 2.0 * x;
                    self.fair_log[k][i].1 -= pace * 2.0 * x;
                }
            }
            for u in 0..m.unpleasant.len() {
                let row = &exposure[u * m.np..(u + 1) * m.np];
                let top = row.iter().copied().fold(1e-9, f64::max);
                for p in 0..m.np {
                    self.exposure_log[u][p] += pace * 2.0 * row[p] / top;
                }
            }
        }
        (value, slope, hour_slope)
    }

    /// Cheapest shift (or none) for p on day d at the current prices. With split
    /// shifts allowed: the cheapest set of shifts a rest time apart.
    fn best_day(&self, p: usize, d: usize, fair: f64, unpleasant: &[f64], picks: &mut Vec<Pick>) -> f64 {
        let m = self.m;
        let slots = m.pb.slots;
        let objective = self.kind == Kind::Objective;
        let info = &m.cells[p * m.nd + d];
        let person = &m.pb.inst.persons[p];
        let base = d * m.spd as usize;
        let weekend = if objective && m.weekend_mask >> d & 1 == 1 { m.task.weekend_pref[p] * m.hps } else { 0.0 };
        // Working next to a wished-for colleague pays at most half to each of them.
        let company = if objective {
            m.partners[p].iter().filter(|x| x.1 < 0.0 && !m.cells[x.0 as usize * m.nd + d].is_empty()).map(|x| x.1).sum::<f64>() * 0.5
        } else {
            0.0
        };
        let week = m.week_at[p * m.nd + d];
        let full = if week == NONE { 0.0 } else { self.week[week as usize] };
        let common = if objective { m.per_slot + weekend + company + fair } else { 0.0 } - self.hour[p] + full;
        let pref: &[f64] = if objective && !m.pref.is_empty() {
            &m.pref[(p * m.nd + d) * (m.len + 1)..(p * m.nd + d + 1) * (m.len + 1)]
        } else {
            &[]
        };
        let split = m.task.accurate;
        let table = &self.price[self.table_of(p) * m.nj * (slots + 1)..];
        // best_at[t]: cheapest shift ending at t, for the split-shift chain.
        let mut ends: Vec<Pick> = Vec::new();
        if split {
            ends = vec![Pick { cost: f64::INFINITY, ..Pick::default() }; m.len + 1];
        }
        let mut best = Pick { cost: f64::INFINITY, ..Pick::default() };
        let pinned = info.pins_on(d).next().is_some();
        if !pinned || split {
            let mut queue = vec![0i32; m.len + 1];
            for cj in &info.jobs {
                let j = cj.job as usize;
                let row = &table[j * (slots + 1)..(j + 1) * (slots + 1)];
                let mut rate = common;
                let mut fixed = 0.0;
                if objective {
                    rate += m.task.job_pref[p * m.nj + j] * m.hps;
                    let u = m.unpleasant_ix[j];
                    if u != NONE {
                        let w = unpleasant[u as usize * m.np + p];
                        if m.pb.inst.jobs[j].by_duration {
                            rate += w;
                        } else {
                            fixed = w;
                        }
                    }
                }
                let at = |t: i32| {
                    let mut v = row[base + t as usize] + rate * f64::from(t);
                    if !pref.is_empty() {
                        v += pref[t as usize];
                    }
                    v
                };
                // min over s in [e - max, e - min] of at(e) - at(s): keep the
                // starts in a queue with falling at(s).
                let (mut head, mut tail) = (0usize, 0usize);
                for e in cj.lo + person.min_slots..=cj.hi {
                    let s = e - person.min_slots;
                    let v = at(s);
                    while tail > head && at(queue[tail - 1]) <= v {
                        tail -= 1;
                    }
                    queue[tail] = s;
                    tail += 1;
                    while queue[head] < e - person.max_slots {
                        head += 1;
                    }
                    let cost = fixed + at(e) - at(queue[head]);
                    let pick = Pick { cost, job: cj.job, s: queue[head], e, extra: GRID };
                    if cost < best.cost {
                        best = pick;
                    }
                    if split && cost < ends[e as usize].cost {
                        ends[e as usize] = pick;
                    }
                }
            }
        }
        let price_of = |q: &Pattern| {
            let mut cost = table[q.job as usize * (slots + 1) + q.re as usize] - table[q.job as usize * (slots + 1) + q.rs as usize];
            let mut rate = common;
            if q.aux != NONE {
                let (s, e) = q.aux_span();
                cost += table[q.aux as usize * (slots + 1) + e as usize] - table[q.aux as usize * (slots + 1) + s as usize];
            } else if objective {
                rate += m.task.job_pref[p * m.nj + q.job as usize] * m.hps;
            }
            cost += rate * q.dur() as f64;
            if !pref.is_empty() {
                cost += pref[q.ge as usize - base] - pref[q.gs as usize - base];
            }
            if objective {
                for (u, j) in m.unpleasant.iter().enumerate() {
                    let mut n = 0;
                    if q.job as usize == *j {
                        n += i32::from(q.re - q.rs);
                    }
                    if q.aux as usize == *j {
                        let (s, e) = q.aux_span();
                        n += i32::from(e - s);
                    }
                    if n > 0 {
                        let w = unpleasant[u * m.np + p];
                        cost += if m.pb.inst.jobs[*j].by_duration { w * f64::from(n) } else { w };
                    }
                }
            }
            cost
        };
        for (k, q) in info.extras.iter().enumerate() {
            let (s, e) = (i32::from(q.gs) - base as i32, i32::from(q.ge) - base as i32);
            let pick = Pick { cost: price_of(q), job: q.job, s, e, extra: k as u32 };
            if pick.cost < best.cost {
                best = pick;
            }
            if split && pick.cost < ends[e as usize].cost {
                ends[e as usize] = pick;
            }
        }
        if pinned && !split {
            // Exactly one of the pinned realisations, whatever it costs.
            let mut cost = 0.0;
            for group in info.pins_on(d) {
                let mut least = f64::INFINITY;
                for q in group {
                    let (s, e) = (i32::from(q.gs) - base as i32, i32::from(q.ge) - base as i32);
                    let c = price_of(q);
                    if c < least {
                        least = c;
                        let extra = info.extras.iter().position(|x| x == q).map_or(GRID, |k| k as u32);
                        picks.clear();
                        picks.push(Pick { cost: c, job: q.job, s, e, extra });
                    }
                }
                if least.is_infinite() {
                    return IMPOSSIBLE;
                }
                cost += least;
            }
            return cost;
        }
        if !split {
            if best.cost.is_infinite() {
                return 0.0;
            }
            picks.push(best);
            return best.cost;
        }
        // Chain of shifts at least the rest time apart. (A pinned shift is not
        // forced here: leaving a rule out keeps the bound valid.)
        let gap = m.rest[p];
        let mut shortest = if info.jobs.is_empty() { i32::MAX / 4 } else { person.min_slots };
        for q in &info.extras {
            shortest = shortest.min(q.dur() as i32);
        }
        let mut upto = vec![0.0f64; m.len + 1];
        let mut from = vec![-1i32; m.len + 1];
        for t in 1..=m.len {
            upto[t] = upto[t - 1];
            let pick = &ends[t];
            if pick.cost.is_finite() {
                let before = (pick.s - gap).max(0) as usize;
                // Only the cheapest shift ending at t is kept, but a dearer one
                // that starts later would leave more room before it: allow the
                // room of the shortest shift.
                let earlier = upto[before.max((t as i32 - shortest - gap).max(0) as usize)];
                if pick.cost + earlier < upto[t] {
                    upto[t] = pick.cost + earlier;
                    from[t] = pick.s;
                }
            }
        }
        let mut t = m.len as i32;
        while t > 0 {
            if from[t as usize] >= 0 {
                picks.push(ends[t as usize]);
                t = (from[t as usize] - gap).max(0);
            } else {
                t -= 1;
            }
        }
        upto[m.len]
    }

    /// Which days the person works: the cheapest choice under the rules about
    /// days off, days in a row, weekend and special days and the number of shifts.
    /// (cost, days)
    fn choose_days(&self, p: usize, costs: &[f64], forced: u64) -> (f64, u64) {
        let m = self.m;
        let wanted = |d: usize| costs[d] < 0.0 || forced >> d & 1 == 1;
        let free = (0..m.nd).filter(|d| wanted(*d)).fold(forced, |a, d| a | 1 << d);
        let all = if m.nd >= 64 { u64::MAX } else { (1 << m.nd) - 1 };
        let sum = |days: u64| (0..m.nd).filter(|d| days >> d & 1 == 1).map(|d| costs[d]).sum::<f64>();
        let limits = self.day_limits(p);
        let best_within = |allowed: u64| {
            let days = free & allowed;
            if limits.fits(days) { (sum(days), days) } else { self.plan_days(p, costs, forced, free, allowed, &limits) }
        };
        if !m.weekday_rule[p] {
            return best_within(all);
        }
        // Fixed weekdays off: every set of working weekdays, the most promising
        // first, until none left can beat the best.
        let first = m.pb.inst.weekday[0];
        let mut sums = [0.0f64; 7];
        let mut must = 0usize;
        for d in 0..m.nd {
            let w = (first + d) % 7;
            if wanted(d) {
                sums[w] += costs[d];
            }
            if forced >> d & 1 == 1 {
                must |= 1 << w;
            }
        }
        let rule = |mask: usize| {
            let cost = m.weekday_cost[p * 128 + mask];
            if cost < BIG && self.kind == Kind::Open { 0.0 } else { cost }
        };
        let mut open: Vec<(f64, usize)> = (0..128usize)
            .filter(|mask| mask & must == must && rule(*mask) < BIG)
            .map(|mask| (rule(mask) + (0..7).filter(|w| mask >> w & 1 == 1).map(|w| sums[w]).sum::<f64>(), mask))
            .collect();
        let mut best = (IMPOSSIBLE, 0);
        while !open.is_empty() {
            let k = (0..open.len()).min_by(|a, b| open[*a].0.total_cmp(&open[*b].0)).expect("not empty");
            let (least, mask) = open.swap_remove(k);
            if least >= best.0 {
                break;
            }
            let allowed = (0..m.nd).filter(|d| mask >> ((first + d) % 7) & 1 == 1).fold(0u64, |a, d| a | 1 << d);
            let (cost, days) = best_within(allowed);
            if cost + rule(mask) < best.0 {
                best = (cost + rule(mask), days);
            }
        }
        best
    }

    fn day_limits(&self, p: usize) -> DayLimits {
        let m = self.m;
        let cap = |cap: Option<i64>, rule: Rule| match (cap, rule) {
            (Some(n), Rule::Hard) => n.max(0) as usize,
            _ => usize::MAX,
        };
        let run = match (m.task.max_run_rule, m.task.max_run[p]) {
            (Rule::Hard, Some(l)) if l > 0 && l < m.nd as i64 => l as usize,
            _ => m.nd,
        };
        let count = m.pb.inst.persons[p].shift_count.filter(|_| m.pb.has_pattern[p] && !m.task.accurate);
        DayLimits {
            run,
            most: cap(m.max_days[p].map(|x| x.0), m.task.free_rule).min(cap(count.map(|c| c.1), m.task.count_over)).min(m.nd),
            least: match (count, m.task.count_under) {
                (Some((low, _)), Rule::Hard) => low.max(0) as usize,
                _ => 0,
            },
            capped: [
                (m.weekend_mask, cap(m.task.weekend_cap[p], m.task.weekend_cap_rule)),
                (m.special_mask, cap(m.task.special_cap[p], m.task.special_cap_rule)),
            ],
        }
    }

    /// The same by dynamic programming over the days, for when the days worth
    /// working break a limit. State: days in a row, days worked, weekend days,
    /// special days; what no limit can bind on is not counted (size 1).
    fn plan_days(&self, p: usize, costs: &[f64], forced: u64, free: u64, allowed: u64, limits: &DayLimits) -> (f64, u64) {
        let m = self.m;
        let counted = limits.least > 0 || (free & allowed).count_ones() as usize > limits.most;
        // With a least number even a day that costs something can be worked.
        let days = if limits.least > 0 { allowed } else { free & allowed };
        let limited = limits.capped.map(|(mask, cap)| cap < (mask & days).count_ones() as usize);
        let size = |k: usize| if limited[k] { limits.capped[k].1 + 1 } else { 1 };
        let width = if counted { limits.most + 1 } else { 1 };
        let runs = limits.run.min(m.nd) + 1;
        let special = size(1);
        let below_count = size(0) * special;
        let below_run = width * below_count;
        let states = runs * below_run;
        let mut table = vec![f64::INFINITY; states];
        let mut next = table.clone();
        table[0] = 0.0;
        // back[d * states + s]: the state before day d on the cheapest way to s,
        // and whether p works that day (lowest bit).
        let mut back = vec![0u32; m.nd * states];
        for d in 0..m.nd {
            next.fill(f64::INFINITY);
            let origin = &mut back[d * states..(d + 1) * states];
            let can = days >> d & 1 == 1 && !m.cells[p * m.nd + d].is_empty();
            let more = |k: usize| usize::from(limited[k] && limits.capped[k].0 >> d & 1 == 1);
            let (dw, ds) = (more(0), more(1));
            let step = below_run + usize::from(counted) * below_count + dw * special + ds;
            for (at, v) in table.iter().enumerate() {
                if v.is_infinite() {
                    continue;
                }
                let r = at / below_run;
                if forced >> d & 1 == 0 {
                    let to = at - r * below_run;
                    if *v < next[to] {
                        next[to] = *v;
                        origin[to] = (at as u32) << 1;
                    }
                }
                if can
                    && r + 1 < runs
                    && (!counted || at / below_count % width + 1 < width)
                    && (dw == 0 || at / special % size(0) + 1 < size(0))
                    && (ds == 0 || at % special + 1 < special)
                {
                    let to = at + step;
                    if v + costs[d] < next[to] {
                        next[to] = v + costs[d];
                        origin[to] = (at as u32) << 1 | 1;
                    }
                }
            }
            std::mem::swap(&mut table, &mut next);
        }
        let enough = |at: &usize| !counted || at / below_count % width >= limits.least;
        let best = (0..states).filter(enough).min_by(|a, b| table[*a].total_cmp(&table[*b]));
        let Some(mut at) = best.filter(|at| table[*at].is_finite()) else { return (IMPOSSIBLE, 0) };
        let (cost, mut chosen) = (table[at], 0u64);
        for d in (0..m.nd).rev() {
            let from = back[d * states + at];
            chosen |= u64::from(from & 1) << d;
            at = (from >> 1) as usize;
        }
        (cost, chosen)
    }

    /// `n` subgradient steps towards `upper`, a value the bound cannot exceed
    /// (the best schedule known). Returns true once it is reached.
    pub fn improve(&mut self, n: u32, upper: f64, late: &dyn Fn() -> bool) -> bool {
        const HOUR_SCALE: f64 = 0.05;
        for _ in 0..n {
            if late() {
                return false;
            }
            if self.best >= upper - 1e-7 * (1.0 + upper.abs()) || self.best == IMPOSSIBLE {
                return true;
            }
            let (value, slope, hour_slope) = self.evaluate();
            if value > self.best + 1e-9 * (1.0 + value.abs()) {
                self.keep_best(value);
                self.stale = 0;
            } else {
                self.stale += 1;
                if self.stale >= 12 {
                    self.stale = 0;
                    self.theta *= 0.7;
                    if self.theta < 1e-3 {
                        self.theta = 0.5;
                    }
                    self.lam.clone_from(&self.best_point.0);
                    self.hour.clone_from(&self.best_point.1);
                    self.guard.clone_from(&self.best_point.2);
                    self.week.clone_from(&self.best_point.3);
                    self.direction.fill(0.0);
                    continue;
                }
            }
            if value == IMPOSSIBLE {
                return true;
            }
            let k = slope.len();
            let mut norm = 0.0;
            for (i, s) in slope.iter().enumerate() {
                self.direction[i] = s + 0.6 * self.direction[i];
                norm += self.direction[i] * self.direction[i];
            }
            for (p, s) in hour_slope.iter().enumerate() {
                self.direction[k + p] = s + 0.6 * self.direction[k + p];
                norm += HOUR_SCALE * self.direction[k + p] * self.direction[k + p];
            }
            if norm < 1e-12 {
                return true;
            }
            let step = self.theta * (upper - value).max(1e-6) / norm;
            for i in 0..self.lam.len() {
                let a = &self.active[i];
                let top = if a.max >= NO_MAX { 0.0 } else { TOP_PRICE };
                let low = if a.min > 0 { self.floor } else { 0.0 };
                self.lam[i] = (self.lam[i] + step * self.direction[i]).clamp(low, top);
            }
            for (mu, x) in self.guard.iter_mut().zip(&self.direction[self.lam.len()..]) {
                *mu = (*mu + step * x).clamp(self.floor, 0.0);
            }
            for p in 0..self.m.np {
                self.hour[p] = (self.hour[p] + step * HOUR_SCALE * self.direction[k + p]).max(-TOP_PRICE);
            }
            let (from, top) = (k + self.m.np, self.week_top());
            for (w, mu) in self.week.iter_mut().enumerate() {
                *mu = (*mu + step * HOUR_SCALE * self.direction[from + w]).clamp(0.0, top);
            }
        }
        false
    }
}
