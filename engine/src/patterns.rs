//! `generate_patterns` in Rust: every shift a person could work, on one global
//! slot timeline. Same set, same day attribution. The same hours can lie inside
//! the windows of two days (25:00-28:00 of day 1 is 01:00-04:00 of day 2); each
//! such shift exists once:
//! - the person's window on the earlier day ends by 28:00: the earlier day;
//! - it ends later: the calendar day the shift starts on.

use crate::payload::{Avail, AuxKind, Instance, Person, Req, LOGICAL_DAY_HOURS, LONGEST_DEMAND_BLOCK_HOURS, NONE, OLD_DAY_HOURS};
use std::collections::{HashMap, HashSet};

/// One possible shift. Global slots; `rs..re` is worked on `job`, `xs..xe` on
/// the auxiliary job `aux` (directly before or after it), `gs..ge` is both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pattern {
    pub person: u16,
    pub day: u16,
    pub job: u16,
    pub aux: u16,
    pub gs: u16,
    pub ge: u16,
    pub rs: u16,
    pub re: u16,
}

impl Pattern {
    pub fn dur(&self) -> usize {
        (self.ge - self.gs) as usize
    }
    /// The auxiliary piece (empty for a plain shift).
    pub fn aux_span(&self) -> (u16, u16) {
        if self.aux == NONE {
            (self.gs, self.gs)
        } else if self.rs > self.gs {
            (self.gs, self.rs)
        } else {
            (self.re, self.ge)
        }
    }
    /// The key's job part: the job's name, or the combined "__AUX__" name.
    pub fn key_name(&self, inst: &Instance) -> String {
        let job = &inst.jobs[self.job as usize].name;
        if self.aux == NONE {
            job.clone()
        } else {
            format!("__AUX__{}||{}", inst.jobs[self.aux as usize].name, job)
        }
    }
}

/// flexible_pattern_formulation_solver._demand_levels: the required staffing.
struct Levels(Vec<(i32, i32, i32)>);

impl Levels {
    fn new(reqs: &[Req]) -> Levels {
        Levels(reqs.iter().filter(|r| r.end > r.start).map(|r| (r.start, r.end, r.level.max(0))).collect())
    }
    fn at(&self, slot: i32) -> i32 {
        self.0.iter().filter(|r| r.0 <= slot && slot < r.1).map(|r| r.2).max().unwrap_or(0)
    }
    /// The slots where it may change.
    fn points(&self) -> Vec<i32> {
        let mut points: Vec<i32> = self.0.iter().flat_map(|r| [r.0, r.1]).collect();
        points.sort_unstable();
        points.dedup();
        points
    }
    /// _demand_boundaries: where it rises, where it falls.
    fn steps(&self) -> (Vec<i32>, Vec<i32>) {
        let (mut starts, mut ends, mut prev) = (Vec::new(), Vec::new(), 0);
        for t in self.points() {
            let level = self.at(t);
            if level > prev {
                starts.push(t);
            } else if level < prev {
                ends.push(t);
            }
            prev = level;
        }
        (starts, ends)
    }
}

/// _night_block_candidates: blocks over midnight whose demand is stated on two
/// calendar days (23:00-24:00 and 00:00-07:00 are one stretch on the wall clock).
/// `following`: the next day's demand; None after the period's last day, where
/// only the hours joined on (minPersons 0) say how long the job goes on.
fn night_blocks(reqs: &[Req], following: Option<&[Req]>, ws: i32, we: i32, spd: i32, day_end: i32) -> Vec<(i32, i32)> {
    if we <= spd {
        return Vec::new();
    }
    let tomorrow = match following {
        Some(reqs) => Levels::new(reqs),
        None => {
            let last = reqs.iter().map(|r| r.end).max().unwrap_or(0);
            if last >= day_end || last <= spd {
                return Vec::new(); // cut at the end of the day: the demand does not fall there
            }
            Levels(vec![(0, last - spd, 1)])
        }
    };
    let tonight = Levels::new(reqs);
    if tonight.at(spd) != 0 || tonight.at(spd - 1) == 0 || tomorrow.at(0) == 0 {
        return Vec::new(); // its own demand goes on after midnight, or it stops there
    }
    // The one stretch over midnight, up to the first pause on either side.
    let begin = tonight.points().into_iter().filter(|t| *t < spd && tonight.at(t - 1) == 0 && tonight.at(*t) != 0).max().unwrap_or(0);
    let end = tomorrow.points().into_iter().find(|t| *t > 0 && tomorrow.at(*t) == 0).unwrap_or(0);
    let ends = tomorrow.steps().1;
    let mut out = Vec::new();
    for s in tonight.steps().0.into_iter().filter(|s| begin.max(ws) <= *s && *s < spd) {
        for e in ends.iter().filter(|e| **e <= end && spd + **e <= we) {
            out.push((s, spd + e - s));
        }
    }
    out
}

/// _demand_block_candidates: (start, duration) blocks inside the window.
fn block_candidates(own: &[Req], groups: &[&[Req]], ws: i32, we: i32) -> Vec<(i32, i32)> {
    let (mut starts, mut ends) = Levels::new(own).steps();
    for g in groups {
        let (s, e) = Levels::new(g).steps();
        starts.extend(s);
        ends.extend(e);
    }
    for v in [&mut starts, &mut ends] {
        v.sort_unstable();
        v.dedup();
    }
    let mut out = Vec::new();
    for s in starts.iter().filter(|s| **s >= ws && **s < we) {
        for e in ends.iter().filter(|e| **e > *s && **e <= we) {
            out.push((*s, *e - *s));
        }
    }
    out
}

/// min start .. max end of a day's declared windows (the job's opening hours).
pub fn span(reqs: &[Req]) -> Option<(i32, i32)> {
    let start = reqs.iter().map(|r| r.start).min()?;
    Some((start, reqs.iter().map(|r| r.end).max()?))
}

/// DayShapes.shapes: the (start, duration) shapes the windows of one day allow a
/// person on a job, in that day's slots; None when the job is not staffed.
fn shapes(inst: &Instance, person: &Person, j: usize, a: &Avail) -> Option<Vec<(i32, i32)>> {
    let job = &inst.jobs[j];
    let mut pins: Vec<(i32, i32)> = person
        .pins
        .iter()
        .filter(|q| q.day == a.day && q.job.as_ref().is_none_or(|n| *n == job.name))
        .map(|q| (q.start, q.dur))
        .collect();
    pins.sort_unstable();
    pins.dedup();
    let reqs = &job.days[a.day];
    let mut out: Vec<(i32, i32)> = Vec::new();
    if let Some((js, je)) = span(reqs) {
        let (ws, we) = (a.start.max(js), a.end.min(je));
        if inst.block_mode {
            let groups: Vec<&Vec<Vec<Req>>> = inst.groups.iter().filter(|g| g.jobs.contains(&j)).map(|g| &g.days).collect();
            let today: Vec<&[Req]> = groups.iter().map(|days| days[a.day].as_slice()).collect();
            out = block_candidates(reqs, &today, ws, we);
            let day_end = LOGICAL_DAY_HOURS * inst.sph;
            let mut nights = night_blocks(reqs, job.days.get(a.day + 1).map(Vec::as_slice), ws, we, inst.spd, day_end);
            // A group's days are never joined over midnight: nothing after the last one.
            for days in groups.iter().filter(|days| a.day + 1 < days.len()) {
                nights.extend(night_blocks(&days[a.day], Some(&days[a.day + 1]), ws, we, inst.spd, day_end));
            }
            for shape in nights {
                if !out.contains(&shape) {
                    out.push(shape);
                }
            }
            let longest = person.max_slots.max(LONGEST_DEMAND_BLOCK_HOURS * inst.sph);
            out.retain(|shape| shape.1 <= longest);
        } else {
            for dur in person.min_slots..=person.max_slots {
                for s in ws..=(we - dur) {
                    out.push((s, dur));
                }
            }
        }
    } else if pins.is_empty() {
        return None;
    }
    for (s, dur) in pins {
        if a.start <= s && s + dur <= a.end && !out.contains(&(s, dur)) {
            out.push((s, dur));
        }
    }
    Some(out)
}

pub fn generate(inst: &Instance) -> Vec<Pattern> {
    let openings: Vec<usize> = (0..inst.jobs.len()).filter(|j| inst.jobs[*j].aux == AuxKind::Opening).collect();
    let closings: Vec<usize> = (0..inst.jobs.len()).filter(|j| inst.jobs[*j].aux == AuxKind::Closing).collect();
    let spd = inst.spd;
    let mut out: Vec<Pattern> = Vec::new();
    for (p, person) in inst.persons.iter().enumerate() {
        // Two generation days can only reach the same clock interval through a
        // window past midnight; without one no key can repeat.
        let aliasing = person.avail.iter().any(|a| a.end > spd);
        let mut seen: HashSet<(u16, u16, u16, u16)> = HashSet::new();
        let mine: Vec<usize> =
            (0..inst.jobs.len()).filter(|j| inst.jobs[*j].aux == AuxKind::None && inst.jobs[*j].allowed.contains(&person.name)).collect();
        // Worked out for the day before already (`next`), one entry per job.
        let mut ahead: Vec<Option<Option<Vec<(i32, i32)>>>> = vec![None; mine.len()];
        for (k, a) in person.avail.iter().enumerate() {
            let next = person.avail.get(k + 1).filter(|n| n.day == a.day + 1);
            let base = a.day as i32 * spd;
            // The auxiliary windows of a day this person may extend a shift into.
            let aux_window = |x: usize, day: usize| span(&inst.jobs[x].days[day]);
            let windows = |list: &[usize]| -> Vec<(usize, i32, i32)> {
                list.iter()
                    .filter(|x| inst.jobs[**x].allowed.contains(&person.name))
                    .filter_map(|x| aux_window(*x, a.day).map(|(s, e)| (*x, s, e)))
                    .collect()
            };
            let (open, close) = (windows(&openings), windows(&closings));
            for (jx, &j) in mine.iter().enumerate() {
                let cands = match ahead[jx].take() {
                    Some(known) => known,
                    None => shapes(inst, person, j, a),
                };
                let Some(cands) = cands else { continue };
                // left_to_next_day: the shapes after midnight that the next day has, too.
                let mut left: HashSet<(i32, i32)> = HashSet::new();
                if let Some(n) = next.filter(|_| a.end > OLD_DAY_HOURS * inst.sph && cands.iter().any(|c| c.0 >= spd)) {
                    let there = shapes(inst, person, j, n);
                    if let Some(list) = &there {
                        let list: HashSet<(i32, i32)> = list.iter().copied().collect();
                        left = cands.iter().copied().filter(|c| c.0 >= spd && list.contains(&(c.0 - spd, c.1))).collect();
                    }
                    ahead[jx] = Some(there);
                }
                // A combined pattern goes to the next day only if its auxiliary piece fits there as well.
                let combined_left = |shape: (i32, i32), start: i32, x: usize, xs: i32, xe: i32| {
                    left.contains(&shape)
                        && start >= spd
                        && next.is_some_and(|n| aux_window(x, n.day) == Some((xs - spd, xe - spd)) && n.start <= xs - spd && xe - spd <= n.end)
                };
                let mut push = |aux: u16, gs: i32, ge: i32, rs: i32, re: i32| {
                    let g = |s: i32| (base + s) as u16;
                    // First attribution wins: the earlier day.
                    if aliasing && !seen.insert((j as u16, aux, g(gs), g(ge))) {
                        return;
                    }
                    out.push(Pattern {
                        person: p as u16,
                        day: a.day as u16,
                        job: j as u16,
                        aux,
                        gs: g(gs),
                        ge: g(ge),
                        rs: g(rs),
                        re: g(re),
                    });
                };
                for (s, dur) in cands {
                    let e = s + dur;
                    if !left.contains(&(s, dur)) {
                        push(NONE, s, e, s, e);
                    }
                    for &(x, xs, xe) in &open {
                        if xe == s && xs >= a.start && dur + xe - xs <= person.max_slots && !combined_left((s, dur), xs, x, xs, xe) {
                            push(x as u16, xs, e, s, e);
                        }
                    }
                    for &(x, xs, xe) in &close {
                        if xs == e && xe <= a.end && dur + xe - xs <= person.max_slots && !combined_left((s, dur), s, x, xs, xe) {
                            push(x as u16, s, xe, s, e);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Patterns grouped by (person, day): `index[person * days + day]` = pattern ids.
pub fn by_person_day(inst: &Instance, patterns: &[Pattern]) -> Vec<Vec<u32>> {
    let mut index = vec![Vec::new(); inst.persons.len() * inst.num_days];
    for (i, p) in patterns.iter().enumerate() {
        index[p.person as usize * inst.num_days + p.day as usize].push(i as u32);
    }
    index
}

/// Pattern lookup by (person, job, aux, start, end).
pub fn lookup(patterns: &[Pattern]) -> HashMap<(u16, u16, u16, u16, u16), u32> {
    patterns.iter().enumerate().map(|(i, p)| ((p.person, p.job, p.aux, p.gs, p.ge), i as u32)).collect()
}
