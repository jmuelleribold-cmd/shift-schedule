//! What every task of a batch shares: the patterns, how they are grouped, and
//! the demand / pool / ratio rules resolved per global slot.

use crate::patterns::{self, Pattern};
use crate::payload::{Instance, Op, Req, Skill, NONE, NO_MAX, OLD_DAY_HOURS};
use std::collections::HashMap;

/// Demand on one pool (a job, or a demand group) at one slot.
#[derive(Clone, Copy, Debug)]
pub struct Need {
    /// Largest declared minimum (0 = none).
    pub min: i32,
    /// Smallest declared maximum (`NO_MAX` = none).
    pub max: i32,
    /// Highest head count the raised-caps task allows here.
    pub raised_max: i32,
}

impl Need {
    const FREE: Need = Need { min: 0, max: NO_MAX, raised_max: NO_MAX };
}

/// demand_caps.raise_allowance
pub fn raise_allowance(cap: i32) -> i32 {
    if cap <= 0 {
        0
    } else {
        ((0.25 * f64::from(cap) - 1e-9).ceil() as i32).max(1)
    }
}

pub struct Problem {
    pub inst: Instance,
    pub patterns: Vec<Pattern>,
    pub index: HashMap<(u16, u16, u16, u16, u16), u32>,
    /// [person * days + day] -> pattern ids.
    pub by_day: Vec<Vec<u32>>,
    /// Number of global slots.
    pub slots: usize,
    pub njobs: usize,
    /// [job * slots + g] / [group * slots + g].
    pub need: Vec<Need>,
    pub group_need: Vec<Need>,
    /// [relation * slots + g]: is the slot in the relation's scope?
    pub relation_on: Vec<bool>,
    /// Persons who can work at all.
    pub has_pattern: Vec<bool>,
    /// Day d ("d" = the pattern's day) is a weekend or a selected special day.
    pub fairness_day: Vec<bool>,
    /// Distinct local start slots per (person, day), sorted (the rest-time rows).
    pub starts: Vec<Vec<i32>>,
    /// Distinct shift lengths of a person, sorted.
    pub lengths: Vec<Vec<i32>>,
    /// Latest local end of any shift of a person.
    pub latest_end: Vec<i32>,
    pub beginners: Vec<usize>,
    pub experts: Vec<usize>,
    pub pins: Vec<PinGroup>,
    /// Per day, see same_supervision.
    expert_shapes: Vec<Vec<Pattern>>,
}

/// One owner-pinned shift: exactly one of these patterns is worked. All have the
/// same hours, but a pin without a job may be booked on two days: 25:00-31:00 on
/// day 1 for one job, 01:00-07:00 on day 2 for another.
#[derive(Clone, Debug)]
pub struct PinGroup {
    pub person: usize,
    pub patterns: Vec<u32>,
}

fn needs(days: &[Vec<Req>], spd: i32, slots: usize, out: &mut [Need]) {
    // Aliased windows (a tail past 24:00 and the next day's early window) share
    // the slot: every window keeps its own cap, all share the smallest
    // allowance, and a cap of 0 is never raised.
    let mut allowance = vec![i32::MAX; slots];
    let mut unraisable = vec![false; slots];
    for (day, reqs) in days.iter().enumerate() {
        for r in reqs {
            for s in r.start..r.end {
                let g = day * spd as usize + s as usize;
                let n = &mut out[g];
                n.min = n.min.max(r.min);
                if r.max < NO_MAX {
                    n.max = n.max.min(r.max);
                    match raise_allowance(r.max) {
                        0 => unraisable[g] = true,
                        extra => allowance[g] = allowance[g].min(extra),
                    }
                }
            }
        }
    }
    for g in 0..slots {
        if out[g].max < NO_MAX {
            out[g].raised_max = if unraisable[g] { out[g].max } else { out[g].max + allowance[g] };
        }
    }
}

impl Problem {
    pub fn new(inst: Instance) -> Result<Problem, String> {
        let patterns = patterns::generate(&inst);
        let spd = inst.spd as usize;
        let mut slots = inst.num_days * spd + spd;
        for p in &patterns {
            slots = slots.max(p.ge as usize);
        }
        for days in inst.jobs.iter().map(|j| &j.days).chain(inst.groups.iter().map(|g| &g.days)) {
            for (d, reqs) in days.iter().enumerate() {
                for r in reqs {
                    slots = slots.max(d * spd + r.end.max(0) as usize);
                }
            }
        }
        for r in &inst.relations {
            slots = slots.max(r.slots.last().map_or(0, |s| s + 1));
        }
        if slots >= NONE as usize {
            return Err("the period has too many slots".into());
        }
        let njobs = inst.jobs.len();
        let mut need = vec![Need::FREE; njobs * slots];
        for (j, job) in inst.jobs.iter().enumerate() {
            needs(&job.days, inst.spd, slots, &mut need[j * slots..(j + 1) * slots]);
        }
        let mut group_need = vec![Need::FREE; inst.groups.len() * slots];
        for (k, group) in inst.groups.iter().enumerate() {
            needs(&group.days, inst.spd, slots, &mut group_need[k * slots..(k + 1) * slots]);
        }
        let mut relation_on = vec![false; inst.relations.len() * slots];
        for (r, rel) in inst.relations.iter().enumerate() {
            for g in &rel.slots {
                relation_on[r * slots + g] = true;
            }
        }
        let by_day = patterns::by_person_day(&inst, &patterns);
        let has_pattern: Vec<bool> =
            (0..inst.persons.len()).map(|p| (0..inst.num_days).any(|d| !by_day[p * inst.num_days + d].is_empty())).collect();
        let starts = by_day
            .iter()
            .enumerate()
            .map(|(ix, ids)| {
                let base = ((ix % inst.num_days) * spd) as i32;
                let mut v: Vec<i32> = ids.iter().map(|i| i32::from(patterns[*i as usize].gs) - base).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let mut latest_end = vec![0; inst.persons.len()];
        let mut lengths = vec![Vec::new(); inst.persons.len()];
        for q in &patterns {
            let mine: &mut Vec<i32> = &mut lengths[q.person as usize];
            if let Err(at) = mine.binary_search(&(q.dur() as i32)) {
                mine.insert(at, q.dur() as i32);
            }
            let end = i32::from(q.ge) - i32::from(q.day) * inst.spd;
            latest_end[q.person as usize] = end.max(latest_end[q.person as usize]);
        }
        let of_skill = |s: Skill| (0..inst.persons.len()).filter(|p| inst.persons[*p].skill == s).collect::<Vec<_>>();
        let mut problem = Problem {
            fairness_day: (0..inst.num_days).map(|d| inst.weekend[d] || inst.special[d]).collect(),
            beginners: of_skill(Skill::Beginner),
            experts: of_skill(Skill::Expert),
            index: patterns::lookup(&patterns),
            by_day,
            slots,
            njobs,
            need,
            group_need,
            relation_on,
            has_pattern,
            starts,
            lengths,
            latest_end,
            pins: Vec::new(),
            expert_shapes: Vec::new(),
            patterns,
            inst,
        };
        problem.pins = problem.pin_groups();
        if !problem.beginners.is_empty() && !problem.experts.is_empty() {
            problem.expert_shapes = (0..problem.inst.num_days).map(|d| problem.expert_shapes(d)).collect();
        }
        Ok(problem)
    }

    /// build_and_solve_model section 3b: a pin is realised by the plain pattern
    /// of its shape or by a combined pattern whose regular piece is that shape.
    /// A pin nothing can realise is skipped there (with a warning), so here too.
    fn pin_groups(&self) -> Vec<PinGroup> {
        let inst = &self.inst;
        let mut out = Vec::new();
        for (p, person) in inst.persons.iter().enumerate() {
            for pin in &person.pins {
                let job = match &pin.job {
                    None => None,
                    Some(name) => match inst.job_ix.get(name) {
                        Some(j) => Some(*j as u16),
                        None => continue,
                    },
                };
                let rs = pin.day as i32 * inst.spd + pin.start;
                let matching: Vec<u32> = (0..inst.num_days)
                    .flat_map(|d| self.by_day[p * inst.num_days + d].iter().copied())
                    .filter(|i| {
                        let q = &self.patterns[*i as usize];
                        i32::from(q.rs) == rs && i32::from(q.re - q.rs) == pin.dur && job.is_none_or(|j| j == q.job)
                    })
                    .collect();
                if !matching.is_empty() {
                    out.push(PinGroup { person: p, patterns: matching });
                }
            }
        }
        out
    }

    pub fn pid(&self, p: usize, d: usize) -> usize {
        p * self.inst.num_days + d
    }

    /// Local start / end of a pattern relative to its own day.
    pub fn local(&self, i: u32) -> (i32, i32) {
        let q = &self.patterns[i as usize];
        let base = i32::from(q.day) * self.inst.spd;
        (i32::from(q.gs) - base, i32::from(q.ge) - base)
    }

    /// How many days ahead a shift of p can still reach with its end plus `rest`
    /// slots (at least the next day). A night until 31:00 with 24 hours of rest
    /// touches the day after next.
    pub fn rest_reach(&self, p: usize, rest: i32) -> usize {
        ((self.latest_end[p] + rest - 1).max(0) / self.inst.spd).max(1) as usize
    }

    /// The most shifts anybody can work on one day in split-shift mode, with the
    /// rest between them or without: always take the one that ends first.
    pub fn most_a_day(&self, with_rest: bool) -> usize {
        let count = |(ix, ids): (usize, &Vec<u32>)| {
            let rest = if with_rest { self.inst.persons[ix / self.inst.num_days].rest_slots } else { 0 };
            let mut spans: Vec<(i32, i32)> =
                ids.iter().map(|i| &self.patterns[*i as usize]).map(|q| (i32::from(q.ge), i32::from(q.gs))).collect();
            spans.sort_unstable();
            let (mut n, mut free) = (0, i32::MIN);
            for (end, start) in spans {
                if start >= free {
                    n += 1;
                    free = end + rest;
                }
            }
            n
        };
        self.by_day.iter().enumerate().map(count).max().unwrap_or(0)
    }

    /// Time preference score of a pattern (value x hours, no weight).
    pub fn preference(&self, i: u32) -> f64 {
        let q = &self.patterns[i as usize];
        let Some(rows) = &self.inst.persons[q.person as usize].prefs else { return 0.0 };
        let day = q.day as usize;
        let row = if rows.len() > 7 { day } else { self.inst.weekday[day] };
        let Some(row) = rows.get(row) else { return 0.0 };
        let (s, e) = self.local(i);
        (s..e).map(|t| f64::from(row.get(t as usize).copied().unwrap_or(0)) * self.inst.hps).sum()
    }

    /// Slots a pattern spends on job `j` (its regular and / or auxiliary piece).
    pub fn slots_on(&self, i: u32, j: usize) -> i32 {
        let q = &self.patterns[i as usize];
        let mut n = 0;
        if q.job as usize == j {
            n += i32::from(q.re - q.rs);
        }
        if q.aux as usize == j {
            let (s, e) = q.aux_span();
            n += i32::from(e - s);
        }
        n
    }

    /// Does the expert's shift q supervise a beginner's shift s..e (local slots) of
    /// day d? One night may be booked on two days (an expert's 23:00-31:00 and a
    /// beginner's 01:00-07:00 of the next day), so the neighbouring days count,
    /// too, but only where a shift runs past 28:00: other payloads keep the rule
    /// they always had (_supervision_day_index).
    pub fn supervises(&self, q: &Pattern, d: usize, s: i32, e: i32, threshold: f64) -> bool {
        let spd = self.inst.spd;
        let old_end = OLD_DAY_HOURS * self.inst.sph;
        let base = d as i32 * spd;
        let (xs, xe) = (i32::from(q.gs) - base, i32::from(q.ge) - base);
        let day = q.day as usize;
        let seen = day == d || (day + 1 == d && xe + spd > old_end) || (day == d + 1 && e > old_end);
        seen && Problem::covers(xs, xe, s, e, threshold)
    }

    /// Do two beginner shapes of day d belong to one supervision row? They do when
    /// the same expert shifts cover them; such a row asks for an expert shift per
    /// beginner shift. (Only a day with two beginner shifts has to ask.)
    pub fn same_supervision(&self, d: usize, a: (i32, i32), b: (i32, i32), threshold: f64) -> bool {
        a == b
            || self.expert_shapes[d]
                .iter()
                .all(|q| self.supervises(q, d, a.0, a.1, threshold) == self.supervises(q, d, b.0, b.1, threshold))
    }

    /// Every different expert shift that can count for a beginner of day d, short
    /// ones first: those tell two shapes apart soonest.
    fn expert_shapes(&self, d: usize) -> Vec<Pattern> {
        let mut all: Vec<(u16, u16, u16)> = Vec::new();
        for x in d.saturating_sub(1)..=(d + 1).min(self.inst.num_days - 1) {
            for p in &self.experts {
                for i in &self.by_day[self.pid(*p, x)] {
                    let q = &self.patterns[*i as usize];
                    all.push((q.ge - q.gs, q.gs, q.day));
                }
            }
        }
        all.sort_unstable();
        all.dedup();
        all.iter().map(|(dur, gs, day)| Pattern { gs: *gs, ge: gs + dur, day: *day, ..self.patterns[0] }).collect()
    }

    /// Does an expert shift [xs, xe) supervise a beginner shift [bs, be)?
    pub fn covers(xs: i32, xe: i32, bs: i32, be: i32, threshold: f64) -> bool {
        let overlap = (xe.min(be) - xs.max(bs)).max(0);
        be > bs && f64::from(overlap) / f64::from(be - bs) >= threshold
    }
}

/// How far `lhs op rhs` is missed.
pub fn shortfall(op: Op, rhs: i32, lhs: i32) -> i32 {
    match op {
        Op::Ge => (rhs - lhs).max(0),
        Op::Le => (lhs - rhs).max(0),
        Op::Eq => (lhs - rhs).abs(),
    }
}
