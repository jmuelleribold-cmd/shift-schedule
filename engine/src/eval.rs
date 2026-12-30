//! The rules and the objective of `build_and_solve_model`, evaluated from
//! scratch for one schedule and one task. The search keeps its own running
//! totals; this is the plain second reading every reported schedule goes
//! through, and the only source of the numbers in the output.

use crate::config::{FreeDays, Mode, Rule, Task};
use crate::payload::{Op, NO_MAX};
use crate::problem::{shortfall, Problem};
use std::collections::BTreeMap;

/// One non-zero slack value, keyed as `solution_values` keys it.
#[derive(Clone, Debug, PartialEq)]
pub enum Key {
    Name(String),
    Slot(String, usize, usize),
    SlotDir(String, usize, usize, &'static str),
    Day(String, usize),
    Rest(String, usize, usize, i32),
    Group(String, usize, usize),
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Broken hard rules: (rule, units). Empty = a valid schedule for the task.
    pub hard: Vec<(&'static str, f64)>,
    pub objective: f64,
    /// Open demand in head-count slots (jobs and pools together).
    pub open: i64,
    /// Total target hours nobody works, whatever the task weighs them at.
    pub undertime: f64,
    pub slacks: BTreeMap<&'static str, Vec<(Key, f64)>>,
    /// (is group, name, day, slot, cap, staffed) where the raised-caps task goes over a cap.
    pub raises: Vec<(bool, String, usize, usize, i32, i32)>,
    /// (relation, day, slot, shortfall) of broken HARD relations.
    pub breaches: Vec<(String, usize, usize, i32)>,
}

impl Report {
    pub fn valid(&self) -> bool {
        self.hard.is_empty()
    }
    fn charge(&mut self, rule: Rule, what: &'static str, units: f64) {
        match rule {
            Rule::Hard => self.hard.push((what, units)),
            Rule::Soft(w) => self.objective += w * units,
        }
    }
    fn note(&mut self, category: &'static str, key: Key, value: f64) {
        self.slacks.entry(category).or_default().push((key, value));
    }
    fn hard_if(&mut self, broken: bool, what: &'static str) {
        if broken {
            self.hard.push((what, 1.0));
        }
    }
}

/// Weekday-off formulation: the cheapest choice of off weekdays for a person
/// who works the weekdays in `worked` (bit 0 = Monday). `need` = days off a
/// week, `banned` = weekdays that may not be the free one, `consecutive` =
/// they must be a block. Returns (off days missing, block missing), or None
/// when no choice satisfies the hard form.
pub fn weekday_off(
    worked: u8,
    banned: u8,
    need: i64,
    consecutive: bool,
    free: Rule,
    block: Rule,
) -> Option<(i64, bool)> {
    let price = |r: Rule, units: f64| match r {
        Rule::Hard if units > 0.0 => f64::INFINITY,
        Rule::Hard => 0.0,
        Rule::Soft(w) => w * units,
    };
    let mut best: Option<(f64, i64, bool)> = None;
    for off in 0u8..128 {
        let n = i64::from(off.count_ones());
        if off & (worked | banned) != 0 || n > need {
            continue;
        }
        let missing = need - n;
        let blocked = !consecutive || need <= 1 || (0..7).any(|s| (0..need).all(|k| off >> ((s + k) % 7) & 1 == 1));
        let cost = price(free, missing as f64) + price(block, f64::from(u8::from(!blocked)));
        if cost.is_finite() && best.is_none_or(|b| cost < b.0) {
            best = Some((cost, missing, !blocked));
        }
    }
    best.map(|(_, m, b)| (m, b))
}

/// add_flexible_free_days_constraints: most days a person may work.
pub fn allowed_work_days(num_days: usize, per_week: i64, vacation: usize) -> i64 {
    let free = (num_days as f64 / 7.0 * per_week as f64).ceil() as i64;
    (num_days as i64 - free - vacation as i64).max(0)
}

pub fn evaluate(pb: &Problem, task: &Task, shifts: &[u32]) -> Report {
    let inst = &pb.inst;
    let (np, nd, nj, spd) = (inst.persons.len(), inst.num_days, pb.njobs, inst.spd as usize);
    let hps = inst.hps;
    let mut r = Report::default();
    let pat = |i: u32| &pb.patterns[i as usize];
    let at = |g: usize| (g / spd + 1, g % spd);

    // ---- who works when
    let mut mine: Vec<Vec<u32>> = vec![Vec::new(); np];
    let mut count = vec![0i32; nj * pb.slots];
    for &i in shifts {
        let q = pat(i);
        mine[q.person as usize].push(i);
        for g in q.rs..q.re {
            count[q.job as usize * pb.slots + g as usize] += 1;
        }
        let (xs, xe) = q.aux_span();
        for g in xs..xe {
            count[q.aux as usize * pb.slots + g as usize] += 1;
        }
    }
    for m in &mut mine {
        m.sort_by_key(|i| (pat(*i).day, pat(*i).gs, pat(*i).ge));
    }

    // ---- 3b pins
    for pin in &pb.pins {
        let n = pin.patterns.iter().filter(|i| shifts.contains(i)).count();
        r.hard_if(n != 1, "pre-assignment");
    }

    // ---- 5, 9 separation and rest: every pair the end plus the rest can touch
    for p in 0..np {
        let rest = if task.rest_on { inst.persons[p].rest_slots } else { 0 };
        let reach = pb.rest_reach(p, rest);
        for (k, &first) in mine[p].iter().enumerate() {
            for &second in &mine[p][k + 1..] {
                let (a, b) = (pat(first), pat(second));
                if task.accurate {
                    // On the clock, whatever day the shifts belong to.
                    let (x, y) = if (a.gs, a.ge) <= (b.gs, b.ge) { (a, b) } else { (b, a) };
                    r.hard_if(y.gs < x.ge, "overlap");
                    r.hard_if(y.gs >= x.ge && i32::from(y.gs) < i32::from(x.ge) + rest, "rest");
                    continue;
                }
                r.hard_if(a.day == b.day, "one shift per day");
                let days = (b.day - a.day) as i32;
                if days == 0 || days as usize > reach {
                    continue;
                }
                // The later day's shift starts after the earlier day's has ended.
                r.hard_if(b.gs < a.ge, "overlap");
                // One row per start slot of the later day inside the conflict zone.
                let (_, end) = pb.local(first);
                let (start, _) = pb.local(second);
                let last = end - days * inst.spd + rest - 1;
                let rows: Vec<i32> =
                    pb.starts[pb.pid(p, b.day as usize)].iter().copied().filter(|s| *s >= start && *s <= last).collect();
                if !rows.is_empty() {
                    r.charge(task.rest, "rest", rows.len() as f64);
                    if task.rest != Rule::Hard {
                        for s in rows {
                            let name = inst.persons[p].name.clone();
                            r.note("rest_time", Key::Rest(name, a.day as usize + 1, b.day as usize + 1, s), 1.0);
                        }
                    }
                }
            }
        }
    }

    // ---- 6 demand, pools, caps
    let demand_soft = task.demand != Rule::Hard;
    let pool = |r: &mut Report, n: i32, need: &crate::problem::Need, group: bool, name: &str, g: usize| {
        let (day, slot) = at(g);
        if n < need.min {
            let units = f64::from(need.min - n);
            r.open += i64::from(need.min - n);
            r.charge(task.demand, "demand", units);
            if demand_soft {
                r.note(if group { "demand_group" } else { "demand" }, Key::Slot(name.into(), day, slot), units);
            }
        }
        if n > need.max {
            if task.raise_caps && n <= need.raised_max {
                r.objective += task.w_over_cap * f64::from(n - need.max);
                r.raises.push((group, name.into(), day, slot, need.max, n));
            } else {
                r.hard.push(("maximum", f64::from(n - need.max)));
            }
        }
    };
    for g in 0..pb.slots {
        for j in 0..nj {
            pool(&mut r, count[j * pb.slots + g], &pb.need[j * pb.slots + g], false, &inst.jobs[j].name, g);
        }
        for (k, group) in inst.groups.iter().enumerate() {
            let need = &pb.group_need[k * pb.slots + g];
            if need.min > 0 || need.max < NO_MAX {
                let n = group.jobs.iter().map(|j| count[j * pb.slots + g]).sum();
                pool(&mut r, n, need, true, &group.name, g);
            }
        }
    }

    // ---- 6 staffing relations
    for rel in &inst.relations {
        for &g in &rel.slots {
            let staffed: i32 = rel.terms.iter().map(|(j, _)| count[j * pb.slots + g]).sum();
            if rel.staffed_only && staffed == 0 {
                continue;
            }
            let lhs: i32 = rel.terms.iter().map(|(j, c)| c * count[j * pb.slots + g]).sum();
            let miss = shortfall(rel.op, rel.rhs, lhs);
            if miss == 0 {
                continue;
            }
            let (day, slot) = at(g);
            let dir = match rel.op {
                Op::Ge => "under",
                Op::Le => "over",
                Op::Eq if lhs < rel.rhs => "under",
                Op::Eq => "over",
            };
            let rule = if rel.preferred { Rule::Soft(task.w_relation_preferred) } else { task.relation_hard };
            r.charge(rule, "staffing relation", f64::from(miss));
            if rule != Rule::Hard {
                let category = if rel.preferred { "staffing_relation_preferred" } else { "staffing_relation" };
                r.note(category, Key::SlotDir(rel.name.clone(), day, slot, dir), f64::from(miss));
            }
            if task.relax_relations && !rel.preferred {
                r.breaches.push((rel.name.clone(), day, slot, miss));
            }
        }
    }

    // ---- per person: hours, shift counts, days
    let mut hours = vec![0.0; np];
    let mut share = 0.0f64;
    let weekend_or = |sel: &dyn Fn(usize) -> bool, days: &[usize]| days.iter().filter(|d| sel(**d)).count() as i64;
    for p in 0..np {
        let person = &inst.persons[p];
        let name = || Key::Name(person.name.clone());
        let slots: i32 = mine[p].iter().map(|i| pat(*i).dur() as i32).sum();
        hours[p] = f64::from(slots) * hps;
        let mut days: Vec<usize> = mine[p].iter().map(|i| pat(*i).day as usize).collect();
        days.dedup();
        let works = |d: usize| days.contains(&d);

        if person.target > 0.0 && pb.has_pattern[p] {
            let over = hours[p] - person.target;
            let under = (person.target - hours[p]).max(0.0);
            if over > 1e-6 {
                r.charge(task.overtime, "target hours", over);
                if task.overtime != Rule::Hard {
                    r.note("target_hours", name(), over);
                }
            }
            r.undertime += under;
            r.objective += task.w_undertime * under;
            share = share.max(under / person.target);
        }
        for &(first, last, most) in &person.week_hours {
            let week = mine[p].iter().map(|i| pat(*i)).filter(|q| (first..=last).contains(&(q.day as usize)));
            let over = week.map(|q| q.dur() as f64).sum::<f64>() * hps - most;
            if over > 1e-6 {
                r.charge(task.overtime, "week hours", over);
                if task.overtime != Rule::Hard {
                    r.note("week_hours", Key::Day(person.name.clone(), first + 1), over);
                }
            }
        }
        if let (Some((low, high)), true) = (person.shift_count, pb.has_pattern[p]) {
            let n = mine[p].len() as i64;
            if n > high {
                r.charge(task.count_over, "shift count", (n - high) as f64);
                if task.count_over != Rule::Hard {
                    r.note("shift_count_over", name(), (n - high) as f64);
                }
            }
            if n < low {
                r.charge(task.count_under, "shift count", (low - n) as f64);
                if task.count_under != Rule::Hard {
                    r.note("shift_count_under", name(), (low - n) as f64);
                }
            }
        }
        if let Some(need) = task.free[p] {
            match task.free_kind {
                FreeDays::Weekdays if need > 0 => {
                    let mask = |it: &[usize]| it.iter().fold(0u8, |m, d| m | 1 << inst.weekday[*d]);
                    let block = task.consecutive_free[p];
                    match weekday_off(mask(&days), mask(&person.vacation), need, block, task.free_rule, task.consecutive_rule) {
                        None => r.hard.push(("free days", 1.0)),
                        Some((missing, unblocked)) => {
                            if missing > 0 {
                                r.charge(task.free_rule, "free days", missing as f64);
                                r.note("free_days", name(), missing as f64);
                            }
                            if unblocked {
                                r.charge(task.consecutive_rule, "consecutive free days", 1.0);
                                r.note("consecutive", name(), 1.0);
                            }
                        }
                    }
                }
                FreeDays::Flexible if need > 0 && pb.has_pattern[p] => {
                    let over = days.len() as i64 - allowed_work_days(nd, need, person.vacation.len());
                    if over > 0 {
                        // The slack variable's upper bound is one week's free days.
                        r.hard_if(task.free_rule != Rule::Hard && over > need, "free days");
                        r.charge(task.free_rule, "free days", over as f64);
                        if task.free_rule != Rule::Hard {
                            r.note("free_days", name(), over as f64);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(limit) = task.max_run[p].filter(|l| *l > 0) {
            for start in 0..(nd as i64 - limit).max(0) as usize {
                if (start..=start + limit as usize).all(works) {
                    r.charge(task.max_run_rule, "max consecutive days", 1.0);
                    if task.max_run_rule != Rule::Hard {
                        r.note("max_consecutive_work", Key::Day(person.name.clone(), start + 1), 1.0);
                    }
                }
            }
        }
        if let Some(limit) = task.weekend_cap[p] {
            let over = weekend_or(&|d| inst.weekend[d], &days) - limit;
            if over > 0 {
                r.charge(task.weekend_cap_rule, "max weekend days", over as f64);
                if task.weekend_cap_rule != Rule::Hard {
                    r.note("max_weekend_days", name(), over as f64);
                }
            }
        }
        if let Some(limit) = task.special_cap[p] {
            let over = weekend_or(&|d| inst.special[d], &days) - limit;
            if over > 0 {
                r.charge(task.special_cap_rule, "max special days", over as f64);
                if task.special_cap_rule != Rule::Hard {
                    r.note("max_special_fairness_days", name(), over as f64);
                }
            }
        }
        // ---- 4, 11.6, 15, 15.1: a price per shift
        for &i in &mine[p] {
            let q = pat(i);
            let h = q.dur() as f64 * hps;
            if task.mode == Mode::TotalHours {
                r.objective += h;
            }
            if q.aux == crate::payload::NONE {
                // A combined pattern's key is the combined name: no job credit there.
                r.objective += task.job_pref[p * nj + q.job as usize] * h;
            }
            if inst.weekend[q.day as usize] {
                r.objective += task.weekend_pref[p] * h;
            }
            if task.w_time_pref != 0.0 {
                r.objective -= task.w_time_pref * pb.preference(i);
            }
        }
    }
    r.objective += task.w_undertime_share * share;

    // ---- 11 supervision
    if let (Some(threshold), false, false) = (task.supervision, pb.beginners.is_empty(), pb.experts.is_empty()) {
        for &b in &pb.beginners {
            for d in 0..nd {
                let shapes: Vec<u32> = mine[b].iter().copied().filter(|i| pat(*i).day as usize == d).collect();
                if shapes.is_empty() {
                    continue;
                }
                for (group, chosen, covers) in supervision_groups(pb, threshold, d, &shapes, &mine) {
                    let miss = chosen - covers;
                    if miss > 0 {
                        r.charge(task.supervision_rule, "supervision", f64::from(miss));
                        if task.supervision_rule != Rule::Hard {
                            r.note("supervision", Key::Group(inst.persons[b].name.clone(), d + 1, group), f64::from(miss));
                        }
                    }
                }
            }
        }
    }

    // ---- 11.5 coworkers: hours two people spend together on the same (shift) day
    for &(a, b, w) in &task.coworkers {
        for &i in &mine[a] {
            for &k in &mine[b] {
                let (x, y) = (pat(i), pat(k));
                if x.day == y.day {
                    let shared = i32::from(x.ge.min(y.ge)) - i32::from(x.gs.max(y.gs));
                    r.objective += w * hps * f64::from(shared.max(0));
                }
            }
        }
    }

    // ---- 12 unpleasant jobs
    if task.unpleasant {
        for (j, job) in inst.jobs.iter().enumerate().filter(|(_, j)| j.unpleasant) {
            let mut worst = 0.0f64;
            for (p, shifts) in mine.iter().enumerate() {
                let target = if inst.persons[p].target > 0.0 { inst.persons[p].target } else { 1.0 };
                let on: Vec<i32> = shifts.iter().map(|i| pb.slots_on(*i, j)).filter(|n| *n > 0).collect();
                let exposure = if job.by_duration { f64::from(on.iter().sum::<i32>()) * hps } else { on.len() as f64 };
                worst = worst.max(exposure / target);
            }
            r.objective += task.w_unpleasant * worst;
        }
    }

    // ---- 14 fairness groups
    for (id, members) in &task.fairness {
        let load = |p: &usize| -> f64 {
            mine[*p].iter().map(|i| pat(*i)).filter(|q| pb.fairness_day[q.day as usize]).map(|q| q.dur() as f64 * hps).sum()
        };
        let loads: Vec<f64> = members.iter().map(load).collect();
        let range = loads.iter().copied().fold(0.0, f64::max) - loads.iter().copied().fold(f64::INFINITY, f64::min);
        r.objective += task.w_fairness * range;
        if range > 1e-9 {
            r.note("fairness", Key::Name(id.clone()), range);
        }
    }
    r
}

/// (row, chosen, covering expert shifts chosen) of a beginner's shifts on one
/// day: `chosen <= covering` for every row. Rows are numbered in the order of the
/// shifts; the number only tells the rows of one day apart.
pub fn supervision_groups(
    pb: &Problem,
    threshold: f64,
    day: usize,
    chosen: &[u32],
    mine: &[Vec<u32>],
) -> Vec<(usize, i32, i32)> {
    let mut rows: Vec<((i32, i32), i32, i32)> = Vec::new();
    for i in chosen {
        let shape = pb.local(*i);
        if let Some(row) = rows.iter_mut().find(|r| pb.same_supervision(day, r.0, shape, threshold)) {
            row.1 += 1;
            continue;
        }
        let covering = pb.experts.iter().flat_map(|x| mine[*x].iter());
        let covering = covering.filter(|k| pb.supervises(&pb.patterns[**k as usize], day, shape.0, shape.1, threshold)).count();
        rows.push((shape, 1, covering as i32));
    }
    rows.into_iter().enumerate().map(|(k, (_, n, covering))| (k, n, covering)).collect()
}
