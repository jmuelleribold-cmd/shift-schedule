//! Improvement search for one task: take a few related shifts out, put the
//! cheapest ones back in, keep the result with simulated-annealing acceptance.
//!
//! Between steps the schedule obeys every rule that adding shifts can only make
//! worse (caps, rest, days off, hour limits). What may be open for a while
//! (demand, ratios, minimum shift counts, supervision) carries a price.

use crate::model::{Model, BIG};
use crate::patterns::Pattern;
use crate::payload::NONE;
use crate::rng::Rng;
use crate::state::{Penalty, State};

/// Best schedule found for a task.
#[derive(Clone, Debug)]
pub struct Found {
    pub value: f64,
    /// Missing slots, where the task itself does not ask for them (else 0).
    pub missing: f64,
    pub shifts: Vec<Pattern>,
}

/// Shares of the ruin kinds. `blockers` and `trade` are tried first (when
/// something is open or unsupervised / weekdays off are fixed), the others share
/// the rest.
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    pub blockers: f64,
    pub trade: f64,
    pub day: f64,
    pub pair: f64,
    pub two_days: f64,
    pub weekday: f64,
    pub person: f64,
    /// Chance that a rebuild starts with a random shift instead of the cheapest.
    pub wild: f64,
    /// Chance to shorten shifts of somebody whose hour limit is hard.
    pub squeeze: f64,
    /// Step of the price on scarce working time, as a share of an open slot's
    /// price (see `ration`). 0 = off.
    pub ration: f64,
    /// Chance to move time between two days of one person (see `stretch`).
    pub stretch: f64,
    /// Chance that two people swap their shifts over a few days (see `swap`).
    pub swap: f64,
    /// Chance that two people share out all their days anew (see `share_out`).
    pub share_out: f64,
    /// Chance to choose all shifts of one person anew (see `refit`).
    pub refit: f64,
    /// Chance to pass an open slot on from person to person (see `chain`).
    pub chain: f64,
    /// Chance to plan one or two people's whole period anew (see `replan`).
    pub replan: f64,
}

impl Default for Mix {
    fn default() -> Mix {
        Mix { blockers: 0.35, trade: 0.15, day: 0.45, pair: 0.2, two_days: 0.2, weekday: 0.1, person: 0.05, wild: 0.3, squeeze: 0.08, ration: 0.0, stretch: 0.0, swap: 0.0, share_out: 0.0, refit: 0.0, chain: 0.0, replan: 0.0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Candidate prices to spend (the deterministic budget).
    pub work: u64,
    /// Start and end temperature, in objective units.
    pub hot: f64,
    pub cold: f64,
    /// Chance to overlook a candidate while rebuilding.
    pub skip: f64,
    /// How often each kind of ruin is used (see `ruin`).
    pub mix: Mix,
    /// Stop as soon as the task's value reaches this.
    pub goal: f64,
}

pub struct Search<'m, 'a> {
    pub st: State<'m, 'a>,
    pub rng: Rng,
    pub best: Option<Found>,
    pub iterations: u64,
    /// Fewest open demand slots seen.
    pub fewest: i64,
    journal: Vec<(bool, Pattern)>,
    /// Pinned shifts taken out and not yet put back.
    owed: Vec<(usize, usize)>,
    touched: u64,
    days: Vec<usize>,
    offers: Vec<(f64, Pattern)>,
    any_weekday_rule: bool,
    /// The last ruin already is a whole step: nothing to rebuild.
    complete: bool,
    /// Lowest price of a person's time: below 0 where the task does not ask for
    /// hours, so that people get theirs where it costs nothing else.
    idle: f64,
    temp: f64,
}

/// One way for two people to split what both of them work on a day.
#[derive(Clone, Copy)]
struct Split {
    /// Slots the first of them works more than now (the other one less).
    more: i32,
    cost: f64,
    of: [Option<Pattern>; 2],
}

/// The last step of `Mix::ration` as a share of the first.
const RATION_END: f64 = 0.05;
/// See `Search::idle`, as a share of the slot scale.
const IDLE: f64 = -0.05;
/// See `Search::chain`: people one gap is passed on to, and the shifts each of them
/// is asked about.
const CHAIN_LINKS: usize = 6;
const CHAIN_GIVES: usize = 3;

/// How often a step that plans several days of a person anew stays inside one
/// calendar week, where weeks have an hours limit: only there it knows the hours.
const ONE_WEEK: f64 = 0.7;

/// The k-th set bit of a mask.
fn nth_bit(mut mask: u64, k: usize) -> usize {
    for _ in 0..k {
        mask &= mask - 1;
    }
    mask.trailing_zeros() as usize
}

impl<'m, 'a> Search<'m, 'a> {
    pub fn new(m: &'m Model<'a>, penalty: f64, seed: u64) -> Search<'m, 'a> {
        let idle = if m.hours_unasked() { IDLE * m.slot_scale.max(0.25) } else { 0.0 };
        let mut st = State::new(m, Penalty::new(m, penalty));
        st.guide.fill(idle);
        Search {
            st,
            idle,
            rng: Rng::new(seed),
            best: None,
            iterations: 0,
            fewest: i64::MAX,
            journal: Vec::new(),
            owed: Vec::new(),
            touched: 0,
            days: Vec::new(),
            offers: Vec::new(),
            any_weekday_rule: m.weekday_rule.iter().any(|r| *r),
            complete: false,
            temp: 0.0,
        }
    }

    fn model(&self) -> &'m Model<'a> {
        self.st.m
    }

    // ------------------------------------------------------------ moves

    fn put(&mut self, q: Pattern) {
        self.st.insert(&q);
        self.journal.push((true, q));
        self.touched |= 1 << q.day;
    }

    fn take(&mut self, q: Pattern) {
        let m = self.model();
        if let Some((at, k)) = m.pin_of(&q) {
            if m.cells[at].pins[k].len() < 2 {
                return;
            }
            self.owed.push((at, k));
        }
        self.st.remove(&q);
        self.journal.push((false, q));
        self.touched |= 1 << q.day;
    }

    fn undo(&mut self) {
        while let Some((added, q)) = self.journal.pop() {
            if added {
                self.st.remove(&q);
            } else {
                self.st.insert(&q);
            }
        }
        self.owed.clear();
    }

    /// Put every owed pinned shift back in its cheapest allowed form.
    fn settle_pins(&mut self) -> bool {
        while let Some((at, k)) = self.owed.pop() {
            let m = self.model();
            let mut best: Option<(f64, Pattern)> = None;
            for q in &m.cells[at].pins[k] {
                let cost = self.st.price(q) + self.rng.unit() * 1e-3;
                if cost < BIG * 0.5 && best.is_none_or(|b| cost < b.0) {
                    best = Some((cost, *q));
                }
            }
            match best {
                Some((_, q)) => self.put(q),
                None => return false,
            }
        }
        true
    }

    /// All pinned shifts in, whatever they cost; true when nothing they break is final.
    fn place_pins(&mut self) -> bool {
        let m = self.model();
        let mut fine = true;
        for pid in 0..m.cells.len() {
            for group in &m.cells[pid].pins {
                if group.is_empty() {
                    fine = false;
                    continue;
                }
                let mut best = (f64::INFINITY, group[0]);
                for q in group {
                    let cost = self.st.price(q);
                    if cost < best.0 {
                        best = (cost, *q);
                    }
                }
                if best.0 >= BIG * 0.5 {
                    fine = false;
                } else {
                    self.st.insert(&best.1);
                }
            }
        }
        fine
    }

    /// Replace the whole schedule. Shifts that no longer fit are left out.
    pub fn load(&mut self, shifts: &[Pattern]) -> bool {
        for q in self.st.all() {
            self.st.remove(&q);
        }
        self.journal.clear();
        self.owed.clear();
        let fine = self.place_pins();
        let m = self.model();
        for q in shifts {
            if let Some((at, k)) = m.pin_of(q) {
                // Take over the realisation this schedule chose.
                let group = &m.cells[at].pins[k];
                let last = if m.pins_over_midnight && at % m.nd + 1 < m.nd { at + 1 } else { at };
                let old = (at..=last).find_map(|c| self.st.cells[c].shifts().iter().copied().find(|o| group.contains(o)));
                if let Some(old) = old {
                    self.st.remove(&old);
                    if self.st.price(q) < BIG * 0.5 {
                        self.st.insert(q);
                    } else {
                        self.st.insert(&old);
                    }
                }
            } else if self.st.price(q) < BIG * 0.5 {
                self.st.insert(q);
            }
        }
        fine
    }

    /// One random shift on a touched day. The greedy filling after it completes
    /// combinations no single cheapest shift leads to (two short shifts where
    /// one long one fits, a helper a ratio asks for).
    fn leap(&mut self) {
        let m = self.model();
        let d = nth_bit(self.touched, self.rng.below(self.touched.count_ones() as usize));
        if m.people[d].is_empty() {
            return;
        }
        for _ in 0..1 + self.rng.below(2) {
            let p = m.people[d][self.rng.below(m.people[d].len())] as usize;
            if let Some((_, q)) = self.st.random_shift(p, d, &mut self.rng) {
                self.put(q);
            }
        }
    }

    /// Fill the touched days: always the cheapest shift anyone could add there,
    /// as long as it pays off.
    fn rebuild(&mut self, skip: f64) {
        let m = self.model();
        let mut days = std::mem::take(&mut self.days);
        days.clear();
        let mut mask = self.touched;
        while mask != 0 {
            days.push(mask.trailing_zeros() as usize);
            mask &= mask - 1;
        }
        self.rng.shuffle(&mut days);
        for &d in &days {
            self.fill(m, d, skip);
        }
        self.days = days;
    }

    fn fill(&mut self, m: &'m Model<'a>, d: usize, skip: f64) {
        let mut offers = std::mem::take(&mut self.offers);
        offers.clear();
        for &p in &m.people[d] {
            if let Some(o) = self.st.best_shift(p as usize, d, -1e-7, skip, &mut self.rng) {
                offers.push(o);
            }
        }
        while !offers.is_empty() {
            let mut k = 0;
            for i in 1..offers.len() {
                if offers[i].0 < offers[k].0 - 1e-9 || (offers[i].0 < offers[k].0 + 1e-9 && self.rng.u64() & 1 == 0) {
                    k = i;
                }
            }
            let (_, q) = offers[k];
            self.put(q);
            // Everybody is priced again: ratios, supervision and wishes can make
            // a shift cheaper once another one is there.
            let people: Vec<usize> = offers.iter().map(|o| o.1.person as usize).collect();
            offers.clear();
            for p in people {
                if let Some(o) = self.st.best_shift(p, d, -1e-7, skip, &mut self.rng) {
                    offers.push(o);
                }
            }
        }
        self.offers = offers;
    }

    // ------------------------------------------------------------ what to take out

    fn shifts_on(&self, d: usize) -> Vec<Pattern> {
        let m = self.model();
        m.people[d].iter().flat_map(|p| self.st.cells[*p as usize * m.nd + d].shifts().iter().copied()).collect()
    }

    /// Neighbouring shifts of one day: same job and touching times first.
    fn take_cluster(&mut self, d: usize, n: usize) {
        let mut on = self.shifts_on(d);
        self.touched |= 1 << d;
        if on.is_empty() {
            return;
        }
        let seed = on[self.rng.below(on.len())];
        let gap = |q: &Pattern| {
            let apart = (i32::from(q.gs.max(seed.gs)) - i32::from(q.ge.min(seed.ge))).max(0);
            f64::from(apart) + if q.job == seed.job { 0.0 } else { 12.0 }
        };
        let mut order: Vec<(f64, Pattern)> = on.drain(..).map(|q| (gap(&q) + self.rng.unit() * 24.0, q)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.take(seed);
        for (_, q) in order.into_iter().filter(|o| o.1 != seed).take(n.saturating_sub(1)) {
            self.take(q);
        }
    }

    /// Everything one person works between two days.
    fn take_person(&mut self, p: usize, from: usize, to: usize) {
        let m = self.model();
        for d in from..=to.min(m.nd - 1) {
            for q in self.st.cells[p * m.nd + d].shifts().to_vec() {
                self.take(q);
            }
        }
    }

    /// Free somebody for a slot nobody covers: whatever keeps a qualified
    /// person off that day (own shift, rest, hours, days in a row).
    fn take_blockers(&mut self) {
        let m = self.model();
        let Some((j, g)) = self.st.open_slot(&mut self.rng) else {
            let d = self.rng.below(m.nd);
            return self.take_cluster(d, 3);
        };
        let mut d = (g / m.spd as usize).min(m.nd - 1);
        let early = (g - d * m.spd as usize) as i32;
        // The hours after midnight can also be the end of a night begun the day before.
        if d > 0 && m.reach[j * m.nd + d - 1].1 > m.spd + early && self.rng.chance(0.5) {
            d -= 1;
        }
        self.touched |= 1 << d;
        let able: Vec<usize> = m.people[d]
            .iter()
            .map(|p| *p as usize)
            .filter(|p| {
                let c = &m.cells[p * m.nd + d];
                c.jobs.iter().any(|x| x.job as usize == j) || c.extras.iter().any(|x| x.job as usize == j || x.aux as usize == j)
            })
            .collect();
        if able.is_empty() {
            return;
        }
        for _ in 0..1 + self.rng.below(2) {
            let p = able[self.rng.below(able.len())];
            self.make_room(p, d);
        }
        // Shifts next to the hole: a gap shorter than the shortest shift only
        // closes when a neighbour moves.
        let mut near: Vec<(i32, Pattern)> = self
            .shifts_on(d)
            .into_iter()
            .filter(|q| q.job as usize == j)
            .map(|q| ((g as i32 - i32::from(q.ge) + 1).max(i32::from(q.gs) - g as i32).max(0), q))
            .collect();
        near.sort_by_key(|x| (x.0, x.1.person));
        let n = self.rng.below(3);
        for (_, q) in near.into_iter().take(n) {
            self.take(q);
        }
    }

    /// A gap is passed on: somebody takes it and gives up a shift of their own, the
    /// next one takes that shift, until somebody has room for the last one. Each
    /// link is judged as if the shift given up were covered again, because the next
    /// link is there to do that.
    fn chain(&mut self) {
        let m = self.model();
        let Some((j, g)) = self.st.open_slot(&mut self.rng) else { return };
        let mut d = (g / m.spd as usize).min(m.nd - 1);
        let early = (g - d * m.spd as usize) as i32;
        if d > 0 && m.reach[j * m.nd + d - 1].1 > m.spd + early && self.rng.chance(0.5) {
            d -= 1;
        }
        let mut moved: u64 = 0;
        for _ in 0..CHAIN_LINKS {
            let open = self.st.units.open;
            let mut best: Option<(f64, Option<Pattern>, Pattern)> = None;
            for &p in &m.people[d] {
                let p = p as usize;
                if p < 64 && moved >> p & 1 == 1 {
                    continue;
                }
                let mut offer = |cost: f64, gives: Option<Pattern>, q: Pattern, rng: &mut Rng| {
                    let cost = cost - self.temp * libm::log(rng.unit().max(1e-300));
                    if best.as_ref().is_none_or(|b| cost < b.0) {
                        best = Some((cost, gives, q));
                    }
                };
                if let Some((cost, q)) = self.st.best_shift(p, d, 0.0, 0.0, &mut self.rng) {
                    offer(cost, None, q, &mut self.rng);
                }
                // What p could give up: the shift of that day, else one of those whose
                // rest, hours or days are in the way.
                let own = self.st.cells[p * m.nd + d].shifts();
                let mut gives = [None; CHAIN_GIVES];
                if let Some(q) = own.first() {
                    gives[0] = Some(*q);
                } else {
                    let mut days = self.st.days[p];
                    for give in &mut gives {
                        if days == 0 {
                            break;
                        }
                        let x = nth_bit(days, self.rng.below(days.count_ones() as usize));
                        days &= !(1 << x);
                        let on = self.st.cells[p * m.nd + x].shifts();
                        *give = Some(on[self.rng.below(on.len())]);
                    }
                }
                for q in gives.into_iter().flatten() {
                    if m.pin_of(&q).is_some() {
                        continue;
                    }
                    let before = self.st.total();
                    self.st.remove(&q);
                    let hole = (self.st.units.open - open).max(0) as f64 * self.st.pen.open;
                    let rest = self.st.total() - before - hole;
                    if let Some((cost, new)) = self.st.best_shift(p, d, 0.0, 0.0, &mut self.rng) {
                        if (new.gs, new.ge, new.job) != (q.gs, q.ge, q.job) {
                            offer(cost + rest, Some(q), new, &mut self.rng);
                        }
                    }
                    self.st.insert(&q);
                }
            }
            let Some((_, gives, q)) = best else { break };
            moved |= 1u64.checked_shl(u32::from(q.person)).unwrap_or(0);
            if let Some(old) = gives {
                self.take(old);
            }
            self.put(q);
            match gives {
                Some(old) if self.st.units.open >= open => d = old.day as usize,
                _ => break,
            }
        }
    }

    /// Take out one of the things that may keep p from working on day d.
    fn make_room(&mut self, p: usize, d: usize) {
        let m = self.model();
        if self.st.cells[p * m.nd + d].n > 0 {
            self.take_person(p, d, d);
        } else if self.weekday_blocked(p, d) {
            // Trade one of p's working weekdays for this one, all weeks.
            let worked = m.weekdays(self.st.days[p]);
            let w = nth_bit(u64::from(worked), self.rng.below(worked.count_ones() as usize));
            self.take_weekday(p, w);
            let to = m.pb.inst.weekday[d];
            self.touch_weekday(to);
        } else if let Some(among) = self.rivals(p, d).filter(|_| self.rng.chance(0.4)) {
            let n = 1 + self.rng.below(4);
            self.squeeze(p, n, among);
        } else {
            let far = m.rest_days[p];
            let away = if far > 1 { 1 + self.rng.below(far) } else { 1 };
            match self.rng.below(4) {
                0 => self.take_person(p, d.saturating_sub(away), d.saturating_sub(away)),
                1 => self.take_person(p, d + away, d + away),
                _ => {
                    let days = self.st.days[p] & self.rivals(p, d).unwrap_or(u64::MAX);
                    if days != 0 {
                        let x = nth_bit(days, self.rng.below(days.count_ones() as usize));
                        self.take_person(p, x, x);
                    }
                }
            }
        }
    }

    /// The days whose shifts leave p too few hours for a long one on day d: those of
    /// its calendar week, or all of them. None = no hour limit is in the way.
    fn rivals(&self, p: usize, d: usize) -> Option<u64> {
        let m = self.model();
        let long = f64::from(m.pb.inst.persons[p].max_slots);
        if !m.hard_hours {
            return None;
        }
        match self.st.week_room(p, d) {
            Some((w, _, room)) if room < long => Some(m.week_days[w]),
            _ => (m.target[p] - f64::from(self.st.hours[p]) < long).then_some(u64::MAX),
        }
    }

    /// The days to plan anew for p: mostly one calendar week, where weeks have an
    /// hours limit of their own, else the whole period (None).
    fn scope(&mut self, p: usize) -> Option<u64> {
        let weeks = self.model().weeks_of[p].clone();
        (!weeks.is_empty() && self.rng.chance(ONE_WEEK)).then(|| self.model().week_days[weeks.start + self.rng.below(weeks.len())])
    }

    /// Bring an expert to a beginner who works alone: free one that day, and the
    /// places others take beside the beginner.
    fn take_beside_beginner(&mut self) {
        let m = self.model();
        let Some((d, s, e)) = self.st.missed_shift(&mut self.rng) else { return };
        self.touched |= 1 << d;
        let experts: Vec<usize> = m.pb.experts.iter().copied().filter(|x| !m.cells[x * m.nd + d].is_empty()).collect();
        if experts.is_empty() {
            return;
        }
        let x = experts[self.rng.below(experts.len())];
        self.make_room(x, d);
        if self.st.cells[x * m.nd + d].n > 0 {
            self.take_person(x, d, d);
        }
        let base = d as i32 * m.spd;
        let mut beside = self.shifts_on(d);
        beside.retain(|q| i32::from(q.gs) < base + e && i32::from(q.ge) > base + s);
        self.rng.shuffle(&mut beside);
        let n = self.rng.below(3);
        for q in beside.into_iter().take(n) {
            self.take(q);
        }
    }

    /// Make room under p's hour limit without giving up a working day: a few of
    /// p's shifts on the days `among` get shorter. The open ends are filled again by
    /// whoever fits.
    fn squeeze(&mut self, p: usize, shifts: usize, among: u64) {
        let m = self.model();
        let shortest = m.pb.inst.persons[p].min_slots;
        for _ in 0..shifts {
            let days = self.st.days[p] & among;
            if days == 0 {
                return;
            }
            let d = nth_bit(days, self.rng.below(days.count_ones() as usize));
            let on = self.st.cells[p * m.nd + d].shifts();
            let q = on[self.rng.below(on.len())];
            let spare = q.dur() as i32 - shortest;
            if q.aux != NONE || spare <= 0 {
                continue;
            }
            let cut = if self.rng.chance(0.4) { spare } else { 1 + self.rng.below(spare as usize) as i32 } as u16;
            let (gs, ge) = if self.rng.chance(0.5) { (q.gs + cut, q.ge) } else { (q.gs, q.ge - cut) };
            let Some(i) = m.pb.index.get(&(q.person, q.job, NONE, gs, ge)) else { continue };
            let new = m.pb.patterns[*i as usize];
            let owed = self.owed.len();
            let before = self.st.cells[p * m.nd + d].n;
            if new.day != q.day {
                continue;
            }
            self.take(q);
            // A pinned shift stays, or settle_pins puts it back.
            if self.st.cells[p * m.nd + d].n < before && self.owed.len() == owed && self.st.price(&new) < BIG * 0.5 {
                self.put(new);
            }
        }
    }

    /// The same shift with other times, if it is one of the person's patterns of
    /// that day and allowed.
    fn resize(&mut self, q: &Pattern, gs: u16, ge: u16) -> bool {
        let m = self.model();
        let Some(i) = m.pb.index.get(&(q.person, q.job, NONE, gs, ge)) else { return false };
        let new = m.pb.patterns[*i as usize];
        if q.aux != NONE || new.day != q.day || m.pin_of(q).is_some() {
            return false;
        }
        self.take(*q);
        let fits = self.st.price(&new) < BIG * 0.5;
        self.put(if fits { new } else { *q });
        fits
    }

    /// Move one end of p's shift on day d by k slots (k > 0: longer). Whoever
    /// works next to that end in the same job may give or take the same time, so
    /// the handover moves and the head count stays.
    fn move_border(&mut self, p: usize, d: usize, k: i32) {
        let m = self.model();
        let on = self.st.cells[p * m.nd + d].shifts();
        if on.is_empty() {
            return;
        }
        let q = on[self.rng.below(on.len())];
        let end = self.rng.chance(0.5);
        let (gs, ge) = (i32::from(q.gs), i32::from(q.ge));
        // The time won or lost: from the old end of the shift to the new one.
        let (from, to, new) = if end { (ge, ge + k, (gs, ge + k)) } else { (gs, gs - k, (gs - k, ge)) };
        if new.0 < 0 || new.1 <= new.0 {
            return;
        }
        let partner = if self.rng.chance(0.7) {
            let near: Vec<Pattern> = self
                .shifts_on(d)
                .into_iter()
                .filter(|r| {
                    let edge = i32::from(if end { r.gs } else { r.ge });
                    r.job == q.job && r.person != q.person && (edge - from).abs() <= 1
                })
                .collect();
            if near.is_empty() { None } else { Some(near[self.rng.below(near.len())]) }
        } else {
            None
        };
        let give = partner.map(|r| if end { (r, (to.max(0) as u16, r.ge)) } else { (r, (r.gs, to.max(0) as u16)) });
        // Shorten first: the caps count both.
        if k > 0 {
            if let Some((r, t)) = give {
                self.resize(&r, t.0, t.1);
            }
        }
        self.resize(&q, new.0 as u16, new.1 as u16);
        if k < 0 {
            if let Some((r, t)) = give {
                self.resize(&r, t.0, t.1);
            }
        }
        self.touched |= 1 << d;
    }

    /// Time moves between two people at a handover, or from one day of a person to
    /// another, which leaves their hours as they are. No rebuild of whole shifts
    /// finds these small steps.
    fn stretch(&mut self) {
        let m = self.model();
        let p = self.rng.below(m.np);
        let days = self.st.days[p];
        if days == 0 {
            return;
        }
        let k = 1 + self.rng.below((m.spd as usize / 12).max(1)) as i32;
        let n = days.count_ones() as usize;
        let d = nth_bit(days, self.rng.below(n));
        let k = if self.rng.chance(0.5) { k } else { -k };
        self.move_border(p, d, k);
        if self.rng.chance(0.5) {
            let e = nth_bit(days, self.rng.below(n));
            if e != d {
                self.move_border(p, e, -k);
            }
        }
    }

    /// Two people swap what they work over one to three days; sometimes they swap
    /// back on other days, which keeps their hours close.
    fn swap(&mut self) {
        let m = self.model();
        let a = self.rng.below(m.np);
        let b = self.rng.below(m.np);
        if a == b {
            return;
        }
        for _ in 0..1 + self.rng.below(2) {
            let from = self.rng.below(m.nd);
            let to = (from + self.rng.below(3)).min(m.nd - 1);
            let before = self.journal.len();
            self.take_person(a, from, to);
            self.take_person(b, from, to);
            let taken: Vec<Pattern> = self.journal[before..].iter().filter(|j| !j.0).map(|j| j.1).collect();
            for q in taken {
                let to = if q.person as usize == a { b } else { a };
                self.hand_over(&q, to);
            }
        }
    }

    /// p's pattern for these times on day d, if there is one.
    fn pattern(&self, p: usize, d: usize, like: &Pattern, s: i32, e: i32) -> Option<Pattern> {
        let m = self.model();
        let info = &m.cells[p * m.nd + d];
        let base = d as i32 * m.spd;
        let person = &m.pb.inst.persons[p];
        let new = Pattern { person: p as u16, day: d as u16, gs: (base + s) as u16, ge: (base + e) as u16, rs: (base + s) as u16, re: (base + e) as u16, ..*like };
        if like.aux == NONE
            && (person.min_slots..=person.max_slots).contains(&(e - s))
            && info.jobs.iter().any(|c| c.job == like.job && c.lo <= s && e <= c.hi)
        {
            // Beside the days a night shift may be booked on the other day.
            let there = || m.pb.index.get(&(new.person, new.job, NONE, new.gs, new.ge)).is_some_and(|i| m.pb.patterns[*i as usize].day == new.day);
            return (!info.aliased || there()).then_some(new);
        }
        if info.extras.is_empty() {
            return None;
        }
        info.extras.iter().find(|q| (q.job, q.aux, q.gs, q.ge) == (new.job, new.aux, new.gs, new.ge)).copied()
    }

    /// The ways a and b can split what they work on day d, all with the same head
    /// count at every slot: as now, swapped, and with the handover elsewhere where
    /// their shifts touch or only one of them works.
    fn splits(&mut self, a: usize, b: usize, d: usize, out: &mut Vec<Split>) {
        let m = self.model();
        let first = |st: &State, p: usize| st.cells[p * m.nd + d].shifts().first().copied();
        let (qa, qb) = (first(&self.st, a), first(&self.st, b));
        if [qa, qb].iter().flatten().any(|q| m.pin_of(q).is_some()) {
            return;
        }
        let base = d as i32 * m.spd;
        let local = |q: &Pattern| (i32::from(q.gs) - base, i32::from(q.ge) - base);
        let rooms = [self.st.day_room(a, d), self.st.day_room(b, d)];
        let worth = |st: &State, q: &Option<Pattern>| q.map_or(0.0, |q| st.linear_cost(&q));
        let now = worth(&self.st, &qa) + worth(&self.st, &qb);
        let before = qa.map_or(0, |q| q.dur() as i32);
        out.push(Split { more: 0, cost: 0.0, of: [qa, qb] });
        // like, start, end for a and for b
        let mut offer = |me: &mut Self, x: Option<(Pattern, i32, i32)>, y: Option<(Pattern, i32, i32)>| {
            let mut of = [None, None];
            let mut cost = -now;
            for (k, (p, want)) in [(a, x), (b, y)].into_iter().enumerate() {
                let Some((like, s, e)) = want else { continue };
                let (lo, hi, start) = rooms[k];
                if s < lo || e > hi || start >= BIG * 0.5 {
                    return;
                }
                let Some(q) = me.pattern(p, d, &like, s, e) else { return };
                cost += me.st.linear_cost(&q) + start;
                of[k] = Some(q);
            }
            let dur = of[0].map_or(0, |q| q.dur() as i32);
            out.push(Split { more: dur - before, cost, of });
        };
        let whole = |q: &Option<Pattern>| q.map(|q| (q, local(&q).0, local(&q).1));
        offer(self, whole(&qb), whole(&qa));
        // One stretch in one job, with `both` slots worked by the two of them.
        let (like, lo, hi, both) = match (qa, qb) {
            (Some(x), Some(y)) if x.job == y.job && x.aux == NONE && y.aux == NONE => {
                let (x, y) = if x.gs <= y.gs { (x, y) } else { (y, x) };
                if y.gs > x.ge || y.ge < x.ge {
                    return;
                }
                (x, local(&x).0, local(&y).1, i32::from(x.ge - y.gs))
            }
            (Some(x), None) | (None, Some(x)) if x.aux == NONE => (x, local(&x).0, local(&x).1, 0),
            _ => return,
        };
        // Handovers: every one on a coarse grid, a few at random on a fine one.
        let span = hi - lo - both;
        if span < 2 {
            return;
        }
        let tries = (span - 1).min(8);
        for k in 0..tries {
            let t = lo + if tries == span - 1 { 1 + k } else { 1 + self.rng.below(span as usize - 1) as i32 };
            offer(self, Some((like, lo, t + both)), Some((like, t, hi)));
            offer(self, Some((like, t, hi)), Some((like, lo, t + both)));
        }
    }

    /// Two people share out their days anew: of all combinations of the ways to
    /// split each day, the best one for their wishes and their hours together.
    /// Coverage stays as it is, so it is exact up to rules that look at several
    /// days or people; those decide when the days are put in.
    fn share_out(&mut self) {
        let m = self.model();
        let a = self.rng.below(m.np);
        let b = self.rng.below(m.np);
        if a == b || m.task.accurate {
            return;
        }
        let scope = self.scope(a);
        let mut days: Vec<(usize, Vec<Split>)> = Vec::new();
        for d in (0..m.nd).filter(|d| scope.is_none_or(|s| s >> d & 1 == 1)) {
            let cells = [a * m.nd + d, b * m.nd + d];
            if (self.st.days[a] | self.st.days[b]) >> d & 1 == 0 || cells.iter().any(|c| !m.cells[*c].pins.is_empty()) {
                continue;
            }
            let mut ways = Vec::new();
            self.splits(a, b, d, &mut ways);
            self.st.work += ways.len() as u64;
            if ways.len() > 1 {
                for w in ways.iter_mut().skip(1) {
                    w.cost += self.temp * self.rng.unit();
                }
                days.push((d, ways));
            }
        }
        // best[x + swing]: cheapest way for a to work x slots more than now.
        let widest = days.iter().map(|(_, w)| w.iter().map(|s| s.more.abs()).max().unwrap_or(0)).sum::<i32>();
        let swing = widest.min(4 * m.longest);
        let size = 2 * swing as usize + 1;
        let mut best = vec![f64::INFINITY; size];
        let mut next = best.clone();
        best[swing as usize] = 0.0;
        let mut back = vec![0u8; days.len() * size];
        for (k, (_, ways)) in days.iter().enumerate() {
            next.fill(f64::INFINITY);
            let from = &mut back[k * size..(k + 1) * size];
            for (i, w) in ways.iter().enumerate() {
                let (lo, hi) = (w.more.max(0), size as i32 + w.more.min(0));
                for x in lo..hi {
                    let v = best[(x - w.more) as usize] + w.cost;
                    if v < next[x as usize] {
                        next[x as usize] = v;
                        from[x as usize] = i as u8;
                    }
                }
            }
            std::mem::swap(&mut best, &mut next);
        }
        self.st.work += (days.len() * size / 16) as u64;
        let (x, y) = (self.st.hours[a], self.st.hours[b]);
        // Inside one week the hours of that week are known as well.
        let week = scope.map(|s| s.trailing_zeros() as usize);
        let worked = |st: &State, p: usize| week.and_then(|d| st.week_room(p, d)).map_or(0, |w| w.1);
        let (wx, wy) = (worked(&self.st, a), worked(&self.st, b));
        let mut top = (f64::INFINITY, 0);
        for (i, v) in best.iter().enumerate() {
            if v.is_finite() {
                let more = i as i32 - swing;
                let mut v = v + self.st.hours_of(&[(a, x + more), (b, y - more)]);
                if let Some(d) = week {
                    v += self.st.week_of(a, d, wx + more) + self.st.week_of(b, d, wy - more);
                }
                if v < top.0 {
                    top = (v, i);
                }
            }
        }
        if top.0.is_infinite() {
            return;
        }
        let mut at = top.1 as i32;
        self.complete = true;
        for (k, (d, ways)) in days.iter().enumerate().rev() {
            let i = back[k * size + at as usize] as usize;
            let way = ways[i];
            at -= way.more;
            if i == 0 {
                continue;
            }
            let old: Vec<Pattern> = ways[0].of.iter().flatten().copied().collect();
            old.iter().for_each(|q| self.take(*q));
            let mut fits = true;
            for q in way.of.iter().flatten() {
                fits = fits && self.st.price(q) < BIG * 0.5;
                if fits {
                    self.put(*q);
                }
            }
            if !fits {
                for p in [a, b] {
                    self.take_person(p, *d, *d);
                }
                old.iter().for_each(|q| self.put(*q));
            }
        }
    }

    /// All shifts of one person anew while everybody else stays: the best shift of
    /// every length on each day, and of all combinations the one that also suits
    /// their hours best. They keep their working days, except that one may go and
    /// one may come.
    fn refit(&mut self) {
        let m = self.model();
        let p = self.rng.below(m.np);
        let scope = if m.task.accurate { None } else { self.scope(p) };
        let mut mask = self.st.days[p] & scope.unwrap_or(u64::MAX);
        if m.task.accurate || mask == 0 {
            return;
        }
        let any = match scope {
            Some(s) => nth_bit(s, self.rng.below(s.count_ones() as usize)),
            None => self.rng.below(m.nd),
        };
        let maybe = [any, nth_bit(mask, self.rng.below(mask.count_ones() as usize))];
        mask |= 1 << maybe[0];
        let mut plan: Vec<(usize, (i32, i32), f64)> = Vec::new();
        for d in (0..m.nd).filter(|d| mask >> d & 1 == 1) {
            let (lo, hi, more) = self.st.day_room(p, d);
            let on = self.st.cells[p * m.nd + d].shifts();
            if !m.cells[p * m.nd + d].is_empty() && more < BIG * 0.5 && !on.iter().any(|q| m.pin_of(q).is_some()) {
                plan.push((d, (lo, hi), more));
            }
        }
        let old: i32 = self.st.hours[p];
        for (d, ..) in &plan {
            self.take_person(p, *d, *d);
        }
        let kept = self.st.hours[p];
        // Inside one week the hours of that week are known as well.
        let week = scope.map(|s| s.trailing_zeros() as usize).and_then(|d| self.st.week_room(p, d).map(|w| (d, w.1, w.2)));
        // Every day's ways: (slots, cost, shift).
        let mut ways: Vec<Vec<(i32, f64, Option<Pattern>)>> = Vec::with_capacity(plan.len());
        let mut lengths = Vec::new();
        for (d, room, more) in &plan {
            self.st.by_length(p, *d, *room, &mut self.rng, &mut lengths);
            let mut list: Vec<(i32, f64, Option<Pattern>)> = Vec::new();
            if maybe.contains(d) {
                list.push((0, 0.0, None));
            }
            for (n, way) in lengths.iter().enumerate() {
                if let Some((cost, q)) = way {
                    list.push((n as i32, cost + more + self.temp * self.rng.unit(), Some(*q)));
                }
            }
            if list.is_empty() {
                list.push((0, 0.0, None));
            }
            ways.push(list);
        }
        // best[x]: cheapest way to `x` slots, counted from `low` on.
        let most: i32 = ways.iter().map(|w| w.iter().map(|x| x.0).max().unwrap_or(0)).sum();
        let least: i32 = ways.iter().map(|w| w.iter().map(|x| x.0).min().unwrap_or(0)).sum();
        // The final sum lies near the hours p had or near the target.
        let aim = if m.target[p].is_finite() { (m.target[p] - f64::from(kept)).max(0.0) as i32 } else { old - kept };
        let aim = week.map_or(aim, |w| aim.min(w.2.max(0.0) as i32));
        let top = most.min(aim.max(old - kept) + 2 * m.longest);
        if top < least {
            return;
        }
        let size = (top - least) as usize + 1;
        let mut best = vec![f64::INFINITY; size];
        let mut next = best.clone();
        best[0] = 0.0;
        let mut back = vec![0u8; ways.len() * size];
        let shortest: Vec<i32> = ways.iter().map(|w| w.iter().map(|x| x.0).min().unwrap_or(0)).collect();
        for (k, list) in ways.iter().enumerate() {
            next.fill(f64::INFINITY);
            let from = &mut back[k * size..(k + 1) * size];
            for (i, (n, cost, _)) in list.iter().enumerate() {
                let more = (n - shortest[k]) as usize;
                for x in more..size {
                    let v = best[x - more] + cost;
                    if v < next[x] {
                        next[x] = v;
                        from[x] = i as u8;
                    }
                }
            }
            std::mem::swap(&mut best, &mut next);
        }
        self.st.work += (ways.iter().map(Vec::len).sum::<usize>() * size / 16) as u64;
        let mut end = (f64::INFINITY, 0);
        for (x, v) in best.iter().enumerate() {
            if v.is_finite() {
                let more = least + x as i32;
                let v = v + self.st.hours_of(&[(p, kept + more)]) + week.map_or(0.0, |(d, worked, _)| self.st.week_of(p, d, worked + more));
                if v < end.0 {
                    end = (v, x);
                }
            }
        }
        if end.0.is_infinite() {
            return;
        }
        let mut at = end.1;
        self.complete = true;
        for (k, list) in ways.iter().enumerate().rev() {
            let (n, _, q) = list[back[k * size + at] as usize];
            at -= (n - shortest[k]) as usize;
            let Some(q) = q else { continue };
            if self.st.price(&q) < BIG * 0.5 {
                self.put(q);
            } else if let Some((_, q)) = self.st.best_shift(p, plan[k].0, -1e-7, 0.0, &mut self.rng) {
                self.put(q);
            }
        }
    }

    /// Would working day d break p's fixed weekdays off?
    fn weekday_blocked(&self, p: usize, d: usize) -> bool {
        let m = self.model();
        let days = self.st.days[p];
        m.weekday_rule[p] && days != 0 && {
            let mask = m.weekdays(days);
            let next = mask | 1 << m.pb.inst.weekday[d];
            next != mask && m.weekday_cost[p * 128 + next as usize] >= BIG
        }
    }

    fn weekday_days(&self, w: usize) -> impl Iterator<Item = usize> {
        let m = self.model();
        let first = (w + 7 - m.pb.inst.weekday[0]) % 7;
        (first..m.nd).step_by(7)
    }

    fn take_weekday(&mut self, p: usize, w: usize) {
        for d in self.weekday_days(w) {
            self.take_person(p, d, d);
        }
    }

    fn touch_weekday(&mut self, w: usize) {
        for d in self.weekday_days(w) {
            self.touched |= 1 << d;
        }
    }

    /// Two people trade a weekday over the whole period: a's shifts on one
    /// weekday go to b, b's on another go to a, where they fit.
    fn trade_weekdays(&mut self) {
        let m = self.model();
        let a = self.rng.below(m.np);
        let b = self.rng.below(m.np);
        let (wa, wb) = (m.weekdays(self.st.days[a]), m.weekdays(self.st.days[b]));
        let (only_a, only_b) = (wa & !wb, wb & !wa);
        if a == b || only_a == 0 || only_b == 0 {
            return;
        }
        let x = nth_bit(u64::from(only_a), self.rng.below(only_a.count_ones() as usize));
        let y = nth_bit(u64::from(only_b), self.rng.below(only_b.count_ones() as usize));
        let before = self.journal.len();
        self.take_weekday(a, x);
        self.take_weekday(b, y);
        let taken: Vec<Pattern> = self.journal[before..].iter().map(|j| j.1).collect();
        for q in taken {
            let to = if q.person as usize == a { b } else { a };
            self.hand_over(&q, to);
        }
    }

    /// Give the same shift to somebody else, if it is one of their patterns and allowed.
    fn hand_over(&mut self, q: &Pattern, to: usize) {
        let pb = self.model().pb;
        if let Some(i) = pb.index.get(&(to as u16, q.job, q.aux, q.gs, q.ge)) {
            let new = pb.patterns[*i as usize];
            if new.day == q.day && self.st.price(&new) < BIG * 0.5 {
                self.put(new);
            }
        }
    }

    /// Plan p's whole period at once: price the best shift of every day while
    /// p works nowhere, choose the working weekdays by those prices where days off
    /// are fixed weekdays, then add the shifts, the most useful first.
    fn replan(&mut self, p: usize, skip: f64) {
        let m = self.model();
        let mut worth: Vec<(f64, usize)> = Vec::with_capacity(m.nd);
        for d in 0..m.nd {
            if let Some((cost, _)) = self.st.best_shift(p, d, -1e-7, skip, &mut self.rng) {
                worth.push((cost * (0.8 + 0.4 * self.rng.unit()), d));
            }
        }
        if m.weekday_rule[p] {
            let mut sums = [0.0; 7];
            for (cost, d) in &worth {
                sums[m.pb.inst.weekday[*d]] += cost;
            }
            let value = |mask: usize| {
                m.weekday_cost[p * 128 + mask] + (0..7).filter(|w| mask >> w & 1 == 1).map(|w| sums[w]).sum::<f64>()
            };
            let best = (0..128).map(|mask| (value(mask), mask)).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(127, |x| x.1);
            worth.retain(|(_, d)| best >> m.pb.inst.weekday[*d] & 1 == 1);
        }
        worth.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, d) in worth {
            if let Some((_, q)) = self.st.best_shift(p, d, -1e-7, skip, &mut self.rng) {
                self.put(q);
            }
        }
    }

    fn ruin(&mut self, mix: &Mix, skip: f64) {
        let m = self.model();
        if self.rng.chance(mix.replan) {
            let a = self.rng.below(m.np);
            let b = self.rng.below(m.np);
            self.take_person(a, 0, m.nd - 1);
            if a != b && self.rng.chance(0.6) {
                self.take_person(b, 0, m.nd - 1);
                self.replan(b, skip);
            }
            return self.replan(a, skip);
        }
        if self.st.units.open == 0 && self.rng.chance(mix.stretch) {
            return self.stretch();
        }
        if self.rng.chance(mix.swap) {
            return self.swap();
        }
        if self.rng.chance(mix.share_out) {
            return self.share_out();
        }
        if self.rng.chance(mix.refit) {
            return self.refit();
        }
        if self.any_weekday_rule && self.rng.chance(mix.trade) {
            return self.trade_weekdays();
        }
        if m.supervised && self.st.unsupervised() && self.rng.chance(mix.blockers) {
            return self.take_beside_beginner();
        }
        if mix.chain > 0.0 && self.st.units.open > 0 && self.rng.chance(mix.chain) {
            return self.chain();
        }
        if self.st.units.open > 0 && self.rng.chance(mix.blockers) {
            return self.take_blockers();
        }
        if m.hard_hours && self.rng.chance(mix.squeeze) {
            let p = self.rng.below(m.np);
            let n = 1 + self.rng.below(3);
            self.squeeze(p, n, u64::MAX);
            let d = self.rng.below(m.nd);
            self.touched |= 1 << d;
            return;
        }
        let mut r = self.rng.unit() * (mix.day + mix.pair + mix.two_days + mix.weekday + mix.person);
        let mut pick = |share: f64| {
            r -= share;
            r < 0.0
        };
        if pick(mix.day) {
            let d = self.rng.below(m.nd);
            let n = 1 + self.rng.below(4);
            self.take_cluster(d, n);
        } else if pick(mix.pair) {
            // Two people over the same few days.
            let a = self.rng.below(m.np);
            let b = self.rng.below(m.np);
            let from = self.rng.below(m.nd);
            let to = from + self.rng.below(4);
            self.take_person(a, from, to);
            self.take_person(b, from, to);
        } else if pick(mix.two_days) {
            let d = self.rng.below(m.nd);
            let e = self.rng.below(m.nd);
            let n = 1 + self.rng.below(2);
            self.take_cluster(d, n);
            self.take_cluster(e, n);
        } else if pick(mix.weekday) {
            // One weekday of two people, all weeks.
            let a = self.rng.below(m.np);
            let b = self.rng.below(m.np);
            let w = self.rng.below(7);
            self.take_weekday(a, w);
            self.take_weekday(b, w);
        } else {
            let p = self.rng.below(m.np);
            let from = self.rng.below(m.nd);
            let to = from + 3 + self.rng.below(5);
            self.take_person(p, from, to);
        }
    }

    /// While demand is open or a beginner works alone, the time of people whose hour limit is used up gets
    /// dearer step by step, everybody else's cheaper again. A plan that covers the
    /// same slots with fewer of those hours then counts as better, which leads to
    /// the ones where the hours saved add up to another shift.
    fn ration(&mut self, step: f64) {
        let m = self.model();
        let open = self.st.units.open > 0 || self.st.unsupervised();
        let (step, top) = (step * self.st.pen.open, 0.9 * self.st.pen.open);
        for p in 0..m.np {
            let short = m.target[p] - f64::from(self.st.hours[p]) < f64::from(m.pb.inst.persons[p].min_slots);
            let now = self.st.guide[p];
            self.st.guide[p] = if open && short { (now + step).min(top) } else { (now - step).max(self.idle) };
            // A week that is full while the others are not. Both prices together stay
            // below what an open slot costs.
            for w in m.weeks_of[p].clone() {
                let short = m.week_cap[w] - f64::from(self.st.week_hours[w]) < f64::from(m.pb.inst.persons[p].min_slots);
                let now = self.st.week_guide[w];
                let next = if open && short { now + step } else { now - step };
                self.st.week_guide[w] = next.min(top - self.st.guide[p]).max(0.0);
            }
        }
    }

    // ------------------------------------------------------------ the loop

    fn note_best(&mut self) -> bool {
        let Some(value) = self.st.true_value() else { return false };
        let missing = if self.idle < 0.0 { self.st.missing() } else { 0.0 };
        if self.best.as_ref().is_some_and(|b| value >= b.value - 1e-7 && (value > b.value + 1e-7 || missing >= b.missing)) {
            return false;
        }
        self.best = Some(Found { value, missing, shifts: self.st.all() });
        true
    }

    /// Build from the current schedule: every day filled once.
    pub fn construct(&mut self, skip: f64) {
        let m = self.model();
        self.touched = if m.nd >= 64 { u64::MAX } else { (1 << m.nd) - 1 };
        self.rebuild(skip);
        self.journal.clear();
        self.note_best();
    }

    pub fn run(&mut self, par: &Params, late: &dyn Fn() -> bool) {
        let m = self.model();
        let start = self.st.work;
        let mut now = self.st.total();
        self.note_best();
        let mut temp = par.hot;
        // libm, not the platform's: the same numbers on every system and thread.
        let cool = libm::log(par.cold / par.hot);
        loop {
            let spent = self.st.work - start;
            if spent >= par.work || self.best.as_ref().is_some_and(|b| b.value <= par.goal) {
                break;
            }
            if self.iterations % 64 == 0 {
                if self.iterations % 1024 == 0 && late() {
                    break;
                }
                temp = par.hot * libm::exp(cool * spent as f64 / par.work as f64);
                if m.hard_hours && par.mix.ration > 0.0 && self.iterations % 256 == 0 {
                    // Smaller steps towards the end, like the temperature.
                    self.ration(par.mix.ration * libm::pow(RATION_END, spent as f64 / par.work as f64));
                    now = self.st.total();
                }
            }
            self.iterations += 1;
            self.st.work += 8;
            self.touched = 0;
            self.temp = temp;
            self.complete = false;
            self.journal.clear();
            self.ruin(&par.mix, par.skip);
            if self.touched == 0 {
                continue;
            }
            let ok = self.settle_pins();
            if ok && !self.complete {
                if self.rng.chance(par.mix.wild) {
                    self.leap();
                }
                self.rebuild(par.skip);
            }
            self.fewest = self.fewest.min(self.st.units.open);
            let next = if ok { self.st.total() } else { f64::INFINITY };
            if next <= now - temp * libm::log(self.rng.unit().max(1e-300)) {
                if next < now - 1e-9 || next > now + 1e-9 {
                    self.note_best();
                }
                now = next;
            } else {
                self.undo();
            }
        }
    }
}
