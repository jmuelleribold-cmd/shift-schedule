//! One task's rules resolved into tables the search reads: what a person can
//! work on a day, what a set of worked days costs, which jobs share a pool.
//! Nothing here changes while searching.

use crate::config::{FreeDays, Mode, Rule, Task};
use crate::eval::{allowed_work_days, weekday_off};
use crate::patterns::Pattern;
use crate::payload::{Skill, LOGICAL_DAY_HOURS, NONE, OLD_DAY_HOURS};
use crate::problem::Problem;

/// "Never": any move whose cost reaches it is forbidden.
pub const BIG: f64 = 1e8;

/// A job a person can take on a day, any start and length on the grid inside
/// lo..hi (slots relative to the day's midnight).
#[derive(Clone, Copy, Debug)]
pub struct CellJob {
    pub job: u16,
    pub lo: i32,
    pub hi: i32,
}

#[derive(Clone, Debug, Default)]
pub struct CellInfo {
    pub jobs: Vec<CellJob>,
    /// Patterns outside the free grid: combined, pinned-only or block shifts.
    pub extras: Vec<Pattern>,
    /// Some grid shifts of this day belong to a neighbouring day.
    pub aliased: bool,
    /// Owner-pinned: one entry per pinned shift, each a list of realisations. It
    /// stands on the first day of those; some may belong to the next day.
    pub pins: Vec<Vec<Pattern>>,
}

impl CellInfo {
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty() && self.extras.is_empty()
    }
    /// The pinned shifts that are certainly worked on day d. One that may also be
    /// booked on the next day is left out, so the bounds stay below the truth.
    pub fn pins_on(&self, d: usize) -> impl Iterator<Item = &Vec<Pattern>> {
        self.pins.iter().filter(move |g| g.iter().all(|q| q.day as usize == d))
    }
}

/// The sums of `lengths` (any number of each) next to `target`: the largest one
/// up to it, the smallest one from it on.
fn near(target: f64, lengths: &[i32], hard: bool) -> (f64, f64) {
    let Some(longest) = lengths.last().filter(|_| target.is_finite()) else { return (target, target) };
    let end = target.ceil() as usize + *longest as usize;
    let mut sums = vec![false; end + 1];
    sums[0] = true;
    for t in 1..=end {
        sums[t] = lengths.iter().any(|x| *x as usize <= t && sums[t - *x as usize]);
    }
    let at = |t: &usize| sums[*t];
    // The solver's own tolerance on a hard limit.
    let low = (0..=(target + 1e-5).floor() as usize).rev().find(at).unwrap_or(0) as f64;
    let high = ((target - 1e-5).ceil() as usize..=end).find(at).map_or(f64::INFINITY, |t| t as f64);
    (low.min(target), if hard { f64::INFINITY } else { high.max(target) })
}

pub struct Model<'a> {
    pub pb: &'a Problem,
    pub task: &'a Task,
    pub np: usize,
    pub nd: usize,
    pub nj: usize,
    pub spd: i32,
    /// Slots of one day row (a day's shifts may run past midnight).
    pub len: usize,
    pub hps: f64,
    pub cells: Vec<CellInfo>,
    /// Persons with patterns, per day.
    pub people: Vec<Vec<u16>>,
    /// Slots where anybody can work job j on day d: [j * nd + d] -> (lo, hi).
    pub reach: Vec<(i32, i32)>,
    /// Target hours in slots; infinite = no target.
    pub target: Vec<f64>,
    /// The totals next to the target that p's shift lengths can add up to: the
    /// largest not above it and the smallest not below (infinite = none allowed).
    pub near_target: Vec<(f64, f64)>,
    /// The longest shift of anybody.
    pub longest: i32,
    pub rest: Vec<i32>,
    /// Days before and after a day whose shifts can be too close, per person.
    pub rest_days: Vec<usize>,
    /// Longest shift that still respects a hard hours cap = target - worked.
    pub hard_hours: bool,
    /// The calendar week a person's day belongs to, where weeks have an hours limit
    /// of their own: [pid] -> index into the `week_` lists, or NONE.
    pub week_at: Vec<u16>,
    /// That week's limit in slots, broken at the price of the target hours.
    pub week_cap: Vec<f64>,
    /// The most slots up to it that the person's shift lengths can add up to.
    pub week_low: Vec<f64>,
    pub week_days: Vec<u64>,
    /// The weeks of each person.
    pub weeks_of: Vec<std::ops::Range<usize>>,
    /// Cost of the worked weekdays (bit 0 = Monday), 128 per person; BIG = not allowed.
    pub weekday_cost: Vec<f64>,
    pub weekday_rule: Vec<bool>,
    /// Flexible free days: most days allowed and week's worth of slack (or None).
    pub max_days: Vec<Option<(i64, i64)>>,
    pub weekend_mask: u64,
    pub special_mask: u64,
    pub groups_of: Vec<Vec<usize>>,
    pub relations_of: Vec<Vec<(usize, i32)>>,
    /// Jobs whose marginal cost changes when job j's head count changes (j first).
    pub coupled: Vec<Vec<usize>>,
    /// Time preference cost prefix per person-day, [pid * (len + 1) + t]; empty = none.
    pub pref: Vec<f64>,
    pub pref_steps: Vec<Vec<i32>>,
    pub partners: Vec<Vec<(u16, f64)>>,
    pub supervised: bool,
    /// A pinned shift has realisations on two days.
    pub pins_over_midnight: bool,
    /// Supervision reaches over midnight: an expert's shift counts for beginners
    /// booked on the neighbouring days (Problem::supervises).
    pub nights_supervised: bool,
    pub threshold: f64,
    pub is_beginner: Vec<bool>,
    pub is_expert: Vec<bool>,
    /// Fairness groups a person belongs to.
    pub fair_of: Vec<Vec<usize>>,
    /// Unpleasant jobs: index into `unpleasant`, or NONE.
    pub unpleasant_ix: Vec<u16>,
    pub unpleasant: Vec<usize>,
    /// Cost per slot worked, from the total-hours mode.
    pub per_slot: f64,
    /// Largest objective value one slot of work can carry (scales the penalties).
    pub slot_scale: f64,
    /// The same with the terms that take a maximum over people (fairness,
    /// largest undertime share, unpleasant jobs): what a slot must cost to be
    /// worth covering.
    pub cover_scale: f64,
    /// Price of buying off people's rules, per slot of a short shift.
    pub rule_scale: f64,
}

pub fn rule_cost(rule: Rule, units: f64) -> f64 {
    match rule {
        _ if units <= 0.0 => 0.0,
        Rule::Hard => BIG,
        Rule::Soft(w) => w * units,
    }
}

impl<'a> Model<'a> {
    pub fn new(pb: &'a Problem, task: &'a Task) -> Model<'a> {
        let inst = &pb.inst;
        let (np, nd, nj, spd) = (inst.persons.len(), inst.num_days, pb.njobs, inst.spd);
        let base = |d: usize| d as i32 * spd;

        // ---- what each person can work on each day
        let mut cells = vec![CellInfo::default(); np * nd];
        // One day row holds the whole logical day (windows never end later).
        let len = (LOGICAL_DAY_HOURS * 60 / inst.minutes) as usize;
        for (pid, cell) in cells.iter_mut().enumerate() {
            let (p, d) = (pid / nd, pid % nd);
            let person = &inst.persons[p];
            let mut grid: Vec<CellJob> = Vec::new();
            if !inst.block_mode {
                for i in &pb.by_day[pid] {
                    let q = &pb.patterns[*i as usize];
                    if q.aux != NONE {
                        continue;
                    }
                    if grid.iter().any(|c| c.job == q.job) {
                        continue;
                    }
                    let Some((js, je)) = crate::patterns::span(&inst.jobs[q.job as usize].days[d]) else { continue };
                    for a in person.avail.iter().filter(|a| a.day == d) {
                        let (lo, hi) = (a.start.max(js), a.end.min(je));
                        if hi - lo >= person.min_slots {
                            grid.push(CellJob { job: q.job, lo, hi });
                        }
                    }
                }
            }
            let mut listed = 0usize;
            for i in &pb.by_day[pid] {
                let q = pb.patterns[*i as usize];
                let (s, e) = pb.local(*i);
                debug_assert!(e as usize <= len);
                let on_grid = q.aux == NONE
                    && (person.min_slots..=person.max_slots).contains(&(e - s))
                    && grid.iter().any(|c| c.job == q.job && c.lo <= s && e <= c.hi);
                if on_grid {
                    listed += 1;
                } else {
                    cell.extras.push(q);
                }
            }
            let full: usize = grid
                .iter()
                .map(|c| (person.min_slots..=person.max_slots.min(c.hi - c.lo)).map(|n| (c.hi - c.lo - n + 1) as usize).sum::<usize>())
                .sum();
            cell.aliased = full != listed;
            cell.jobs = grid;
        }
        let mut pins: Vec<(usize, Vec<Pattern>)> = Vec::new();
        for pin in &pb.pins {
            let mut patterns: Vec<Pattern> = pin.patterns.iter().map(|i| pb.patterns[*i as usize]).collect();
            // Two pins one pattern can satisfy together are one pin: exactly one
            // pattern of each group, and shapes of the same time always collide.
            if let Some(k) = pins.iter().position(|(p, g)| *p == pin.person && g.iter().any(|q| patterns.contains(q))) {
                let other = pins.remove(k).1;
                patterns.retain(|q| other.contains(q));
            }
            pins.push((pin.person, patterns));
        }
        let mut pins_over_midnight = false;
        for (p, group) in pins {
            let Some(day) = group.iter().map(|q| q.day).min() else { continue };
            pins_over_midnight |= group.iter().any(|q| q.day != day);
            cells[pb.pid(p, day as usize)].pins.push(group);
        }
        let people = (0..nd)
            .map(|d| (0..np).filter(|p| !cells[p * nd + d].is_empty()).map(|p| p as u16).collect())
            .collect();
        let mut reach = vec![(i32::MAX, 0); nj * nd];
        for (pid, cell) in cells.iter().enumerate() {
            let d = pid % nd;
            let mut widen = |j: u16, lo: i32, hi: i32| {
                let r = &mut reach[j as usize * nd + d];
                *r = (r.0.min(lo), r.1.max(hi));
            };
            for c in &cell.jobs {
                widen(c.job, c.lo, c.hi);
            }
            for q in &cell.extras {
                widen(q.job, i32::from(q.rs) - base(d), i32::from(q.re) - base(d));
                if q.aux != NONE {
                    let (s, e) = q.aux_span();
                    widen(q.aux, i32::from(s) - base(d), i32::from(e) - base(d));
                }
            }
        }

        // ---- worked days
        let mut weekday_cost = vec![0.0; np * 128];
        let mut weekday_rule = vec![false; np];
        let mut max_days = vec![None; np];
        for p in 0..np {
            let Some(need) = task.free[p].filter(|n| *n > 0) else { continue };
            match task.free_kind {
                FreeDays::Weekdays => {
                    weekday_rule[p] = true;
                    let banned = inst.persons[p].vacation.iter().fold(0u8, |m, d| m | 1 << inst.weekday[*d]);
                    for mask in 0..128u8 {
                        let block = task.consecutive_free[p];
                        weekday_cost[p * 128 + mask as usize] =
                            match weekday_off(mask, banned, need, block, task.free_rule, task.consecutive_rule) {
                                None => BIG,
                                Some((missing, unblocked)) => {
                                    rule_cost(task.free_rule, missing as f64)
                                        + rule_cost(task.consecutive_rule, f64::from(u8::from(unblocked)))
                                }
                            };
                    }
                }
                FreeDays::Flexible => {
                    max_days[p] = Some((allowed_work_days(nd, need, inst.persons[p].vacation.len()), need));
                }
            }
        }
        let day_mask = |sel: &[bool]| sel.iter().enumerate().fold(0u64, |m, (d, on)| m | u64::from(*on) << d);

        // ---- shared pools
        let mut groups_of = vec![Vec::new(); nj];
        let mut relations_of = vec![Vec::new(); nj];
        for (k, g) in inst.groups.iter().enumerate() {
            for j in &g.jobs {
                groups_of[*j].push(k);
            }
        }
        for (k, r) in inst.relations.iter().enumerate() {
            for (j, c) in &r.terms {
                relations_of[*j].push((k, *c));
            }
        }
        let coupled = (0..nj)
            .map(|j| {
                let mut out = vec![j];
                for k in &groups_of[j] {
                    out.extend(inst.groups[*k].jobs.iter().copied());
                }
                for (k, _) in &relations_of[j] {
                    out.extend(inst.relations[*k].terms.iter().map(|t| t.0));
                }
                let mut seen = vec![false; nj];
                out.retain(|x| !std::mem::replace(&mut seen[*x], true));
                out
            })
            .collect();

        // ---- wishes
        let mut pref = Vec::new();
        let mut pref_steps = vec![Vec::new(); np * nd];
        let mut top_pref = 0i32;
        if task.w_time_pref != 0.0 && inst.persons.iter().any(|p| p.prefs.is_some()) {
            pref = vec![0.0; np * nd * (len + 1)];
            for p in 0..np {
                let Some(rows) = &inst.persons[p].prefs else { continue };
                for d in 0..nd {
                    let row = if rows.len() > 7 { d } else { inst.weekday[d] };
                    let Some(row) = rows.get(row) else { continue };
                    let pid = p * nd + d;
                    let mut last = 0;
                    for t in 0..len {
                        let v = row.get(t).copied().unwrap_or(0);
                        top_pref = top_pref.max(v);
                        if v != last {
                            pref_steps[pid].push(t as i32);
                            last = v;
                        }
                        let at = pid * (len + 1) + t;
                        pref[at + 1] = pref[at] - task.w_time_pref * f64::from(v) * inst.hps;
                    }
                }
            }
        }
        let mut partners: Vec<Vec<(u16, f64)>> = vec![Vec::new(); np];
        for &(a, b, w) in &task.coworkers {
            for (x, y) in [(a, b), (b, a)] {
                match partners[x].iter_mut().find(|e| e.0 as usize == y) {
                    Some(e) => e.1 += w * inst.hps,
                    None => partners[x].push((y as u16, w * inst.hps)),
                }
            }
        }

        // ---- supervision
        let supervised = task.supervision.is_some() && !pb.beginners.is_empty() && !pb.experts.is_empty();
        let threshold = task.supervision.unwrap_or(0.0);
        let skill = |s: Skill| inst.persons.iter().map(|p| p.skill == s).collect::<Vec<bool>>();

        let mut fair_of = vec![Vec::new(); np];
        for (k, (_, members)) in task.fairness.iter().enumerate() {
            for m in members {
                fair_of[*m].push(k);
            }
        }
        let mut unpleasant_ix = vec![NONE; nj];
        let mut unpleasant = Vec::new();
        if task.unpleasant {
            for (j, job) in inst.jobs.iter().enumerate() {
                if job.unpleasant {
                    unpleasant_ix[j] = unpleasant.len() as u16;
                    unpleasant.push(j);
                }
            }
        }
        let per_slot = if task.mode == Mode::TotalHours { inst.hps } else { 0.0 };
        let top = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let partner_top = partners.iter().map(|l| l.iter().map(|e| e.1.abs()).sum::<f64>()).fold(0.0, f64::max);
        let slot_scale = per_slot
            + task.w_undertime * inst.hps
            + top(&task.weekend_pref) * inst.hps
            + top(&task.job_pref) * inst.hps
            + task.w_time_pref * f64::from(top_pref) * inst.hps
            + partner_top;

        // The smallest target decides how much one slot can move a share.
        let smallest = inst.persons.iter().map(|p| p.target).filter(|t| *t > 0.0).fold(f64::INFINITY, f64::min).max(1.0);
        let has_target = inst.persons.iter().any(|p| p.target <= 0.0);
        let fair = if task.fairness.is_empty() { 0.0 } else { task.w_fairness * inst.hps };
        let share = task.w_undertime_share / smallest * inst.hps;
        let heavy = if unpleasant.is_empty() { 0.0 } else { task.w_unpleasant / if has_target { 1.0 } else { smallest } * inst.hps };
        let relation = if inst.relations.is_empty() { 0.0 } else { task.w_relation_preferred };
        // Where rules for people are for sale, covering a slot may cost one of them.
        let soft = |r: Rule| if let Rule::Soft(w) = r { w } else { 0.0 };
        let overtime = soft(task.overtime) * inst.hps;
        let cover_scale = slot_scale + fair + share + heavy + relation + overtime;
        let shift = f64::from(inst.persons.iter().map(|p| p.min_slots).min().unwrap_or(1).max(1));
        let sold = soft(task.free_rule)
            + soft(task.consecutive_rule)
            + soft(task.max_run_rule)
            + soft(task.weekend_cap_rule)
            + soft(task.special_cap_rule)
            + soft(task.count_over)
            + if task.rest_on { soft(task.rest) } else { 0.0 }
            + if supervised { soft(task.supervision_rule) } else { 0.0 };

        let target: Vec<f64> = (0..np)
            .map(|p| {
                let t = inst.persons[p].target;
                if t > 0.0 && pb.has_pattern[p] {
                    t / inst.hps
                } else {
                    f64::INFINITY
                }
            })
            .collect();
        let hard_hours = task.overtime == Rule::Hard;
        let mut near_target: Vec<(f64, f64)> = (0..np).map(|p| near(target[p], &pb.lengths[p], hard_hours)).collect();

        // ---- hours of single calendar weeks
        let mut week_at = vec![NONE; np * nd];
        let (mut week_cap, mut week_low, mut week_days, mut weeks_of) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (p, person) in inst.persons.iter().enumerate() {
            let first = week_cap.len();
            for &(from, to, hours) in person.week_hours.iter().filter(|_| pb.has_pattern[p]) {
                week_at[p * nd + from..=p * nd + to].fill(week_cap.len() as u16);
                week_cap.push(hours / inst.hps);
                week_low.push(near(hours / inst.hps, &pb.lengths[p], hard_hours).0);
                week_days.push((from..=to).fold(0u64, |m, d| m | 1 << d));
            }
            weeks_of.push(first..week_cap.len());
            // Weeks that hold every day somebody can work limit their total too.
            let all = (0..nd).all(|d| week_at[p * nd + d] != NONE || cells[p * nd + d].is_empty());
            if hard_hours && all && first < week_cap.len() {
                near_target[p].0 = near_target[p].0.min(week_low[first..].iter().sum());
            }
        }

        Model {
            pb,
            task,
            near_target,
            longest: pb.lengths.iter().filter_map(|l| l.last()).copied().max().unwrap_or(0),
            target,
            np,
            nd,
            nj,
            spd,
            len,
            hps: inst.hps,
            people,
            reach,
            rest: inst.persons.iter().map(|p| if task.rest_on { p.rest_slots } else { 0 }).collect(),
            rest_days: (0..np).map(|p| pb.rest_reach(p, if task.rest_on { inst.persons[p].rest_slots } else { 0 })).collect(),
            hard_hours,
            week_at,
            week_cap,
            week_low,
            week_days,
            weeks_of,
            weekday_cost,
            weekday_rule,
            max_days,
            weekend_mask: day_mask(&inst.weekend),
            special_mask: day_mask(&inst.special),
            groups_of,
            relations_of,
            coupled,
            pref,
            pref_steps,
            partners,
            supervised,
            pins_over_midnight,
            nights_supervised: supervised
                && pb.beginners.iter().chain(&pb.experts).any(|p| pb.latest_end[*p] > OLD_DAY_HOURS * pb.inst.sph),
            threshold,
            is_beginner: skill(Skill::Beginner),
            is_expert: skill(Skill::Expert),
            fair_of,
            unpleasant_ix,
            unpleasant,
            per_slot,
            slot_scale: slot_scale + overtime,
            cover_scale,
            rule_scale: sold / shift + if task.raise_caps { task.w_over_cap } else { 0.0 },
            cells,
        }
    }

    /// Cost of working exactly these days: free days, longest run, weekend and
    /// special-day caps. BIG or more = not allowed.
    pub fn days_cost(&self, p: usize, days: u64) -> f64 {
        let mut cost = 0.0;
        if self.weekday_rule[p] {
            cost += self.weekday_cost[p * 128 + self.weekdays(days) as usize];
        }
        if let Some((most, week)) = self.max_days[p] {
            let over = i64::from(days.count_ones()) - most;
            if over > week {
                cost += BIG;
            }
            cost += rule_cost(self.task.free_rule, over as f64);
        }
        if let Some(limit) = self.task.max_run[p] {
            if limit > 0 && limit < self.nd as i64 {
                let mut runs = days;
                for _ in 0..limit {
                    runs &= runs >> 1;
                }
                cost += rule_cost(self.task.max_run_rule, f64::from(runs.count_ones()));
            }
        }
        if let Some(limit) = self.task.weekend_cap[p] {
            let n = i64::from((days & self.weekend_mask).count_ones());
            cost += rule_cost(self.task.weekend_cap_rule, (n - limit) as f64);
        }
        if let Some(limit) = self.task.special_cap[p] {
            let n = i64::from((days & self.special_mask).count_ones());
            cost += rule_cost(self.task.special_cap_rule, (n - limit) as f64);
        }
        cost
    }

    /// Weekdays (bit 0 = Monday) hit by a set of days.
    /// The pinned shift q realises: (index into cells, index into its pins).
    pub fn pin_of(&self, q: &Pattern) -> Option<(usize, usize)> {
        let pid = q.person as usize * self.nd + q.day as usize;
        let eve = if self.pins_over_midnight && q.day > 0 { pid - 1 } else { pid };
        (eve..=pid).find_map(|at| self.cells[at].pins.iter().position(|g| g.contains(q)).map(|k| (at, k)))
    }

    /// The task does not ask for anybody's hours, although people have targets.
    /// Between equal schedules the one with fewer missing hours is better then.
    pub fn hours_unasked(&self) -> bool {
        let t = self.task;
        !t.feasibility
            && t.w_undertime <= 0.0
            && t.w_undertime_share <= 0.0
            && t.mode != Mode::TotalHours
            && self.target.iter().any(|x| x.is_finite())
    }

    pub fn weekdays(&self, days: u64) -> u8 {
        let mut folded = 0u64;
        let mut rest = days;
        while rest != 0 {
            folded |= rest & 127;
            rest >>= 7;
        }
        // Bit k = the weekday of day k; day 0 is inst.weekday[0].
        let shift = self.pb.inst.weekday[0] as u32;
        (((folded << shift) | (folded << shift >> 7)) & 127) as u8
    }

    pub fn count_cost(&self, p: usize, shifts: i64) -> (f64, i64) {
        let Some((low, high)) = self.pb.inst.persons[p].shift_count.filter(|_| self.pb.has_pattern[p]) else {
            return (0.0, 0);
        };
        let over = rule_cost(self.task.count_over, (shifts - high) as f64);
        let missing = (low - shifts).max(0);
        match self.task.count_under {
            Rule::Hard => (over, missing),
            Rule::Soft(w) => (over + w * missing as f64, 0),
        }
    }
}
