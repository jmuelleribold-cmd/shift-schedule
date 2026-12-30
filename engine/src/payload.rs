//! The payload (what `meta_algorithm.normalize_input_payload` returns) read
//! into an `Instance`: persons, jobs and rules on one global slot timeline.
//!
//! Parsing follows the Python readers literally (solver_utils.py,
//! preprocess_data, generate_patterns). Anything the Python code would crash
//! on, or a shape this engine does not model, is an `Err`: the caller then
//! uses SCIP. Nothing is guessed.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

pub type Res<T> = Result<T, String>;

pub const NONE: u16 = u16::MAX;

/// How long the logical day is: a shift belongs to the day it starts on and
/// may end this many hours after that day's midnight (36:00 = noon the next
/// day). The one place this number stands (Python: LOGICAL_DAY_END_MINUTES).
pub const LOGICAL_DAY_HOURS: i32 = 36;
/// A shift that follows the demand is at most this long, or as long as the person's
/// longest shift if that is more (LONGEST_DEMAND_BLOCK_HOURS of the SCIP model).
pub const LONGEST_DEMAND_BLOCK_HOURS: i32 = 16;

/// What the logical day was before night shifts existed. It still decides two
/// things: how old preference rows are read, and which day a shift belongs to
/// that two days allow (patterns.rs).
pub const OLD_DAY_HOURS: i32 = 28;
/// "No maximum": the payload carries no maxPersons for the slot.
pub const NO_MAX: i32 = i32::MAX / 4;

/// One declared window of demand: [start, end) in within-day slots.
#[derive(Clone, Debug)]
pub struct Req {
    pub start: i32,
    pub end: i32,
    pub min: i32,
    pub max: i32,
    /// minPersons as the block-boundary reader sees it (a missing value is 1 there, 0 elsewhere).
    pub level: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxKind {
    None,
    Opening,
    Closing,
}

#[derive(Clone, Debug)]
pub struct Job {
    pub name: String,
    pub aux: AuxKind,
    pub unpleasant: bool,
    pub by_duration: bool,
    pub allowed: HashSet<String>,
    /// day (0-based) -> declared windows, zero-length ones included (they
    /// still stretch the job's operating window).
    pub days: Vec<Vec<Req>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skill {
    Beginner,
    Expert,
    Other,
}

#[derive(Clone, Debug)]
pub struct Avail {
    pub day: usize,
    pub start: i32,
    pub end: i32,
}

/// An owner-pinned shift: `job` None = any job.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pin {
    pub day: usize,
    pub job: Option<String>,
    pub start: i32,
    pub dur: i32,
}

#[derive(Clone, Debug)]
pub struct Person {
    pub name: String,
    pub target: f64,
    pub min_slots: i32,
    pub max_slots: i32,
    pub rest_slots: i32,
    /// int(person['Freie Tage pro Woche']) or None when it is not a number.
    pub free_days: Option<i64>,
    pub consecutive: bool,
    pub skill: Skill,
    pub shift_count: Option<(i64, i64)>,
    /// The most hours of single calendar weeks: (first day, last day, hours), days
    /// 0-based and never shared by two weeks. A shift counts for the day it is booked on.
    pub week_hours: Vec<(usize, usize, f64)>,
    /// Days (0-based) with vacationHours > 0.
    pub vacation: Vec<usize>,
    pub avail: Vec<Avail>,
    pub pins: Vec<Pin>,
    /// Normalised time preferences: rows (7 weekdays, or one per day), one logical day of slots.
    pub prefs: Option<Vec<Vec<i32>>>,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub name: String,
    pub jobs: Vec<usize>,
    pub days: Vec<Vec<Req>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Ge,
    Le,
    Eq,
}

#[derive(Clone, Debug)]
pub struct Relation {
    pub name: String,
    pub op: Op,
    pub rhs: i32,
    /// (job, coefficient); jobs the payload does not know always count 0 and are left out.
    pub terms: Vec<(usize, i32)>,
    pub staffed_only: bool,
    pub preferred: bool,
    /// Global slots in scope, sorted.
    pub slots: Vec<usize>,
}

pub struct Instance {
    pub minutes: i32,
    /// Slots per hour, slots per 24 h.
    pub sph: i32,
    pub spd: i32,
    pub hps: f64,
    pub num_days: usize,
    /// 0 = Monday .. 6 = Sunday, per day.
    pub weekday: Vec<usize>,
    pub weekend: Vec<bool>,
    pub special: Vec<bool>,
    pub persons: Vec<Person>,
    pub jobs: Vec<Job>,
    pub groups: Vec<Group>,
    pub relations: Vec<Relation>,
    pub block_mode: bool,
    pub person_ix: HashMap<String, usize>,
    pub job_ix: HashMap<String, usize>,
}

// ---------------------------------------------------------------- dates

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn parse_iso(value: &Value) -> Option<i64> {
    let text = value.as_str()?;
    let parts: Vec<&str> = text.split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let y: i64 = parts[0].trim().parse().ok()?;
    let m: i64 = parts[1].trim().parse().ok()?;
    let d: i64 = parts[2].trim().parse().ok()?;
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || d < 1 {
        return None;
    }
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let len = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][(m - 1) as usize];
    if d > len {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// 0 = Monday (1970-01-01 was a Thursday).
fn weekday_of(day_number: i64) -> usize {
    (day_number + 3).rem_euclid(7) as usize
}

// ---------------------------------------------------------------- numbers and times

/// solver_utils.parse_hours_value
pub fn hours_value(v: Option<&Value>, default: f64) -> f64 {
    match v {
        None => default,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(Value::String(s)) => {
            let cleaned = s.trim().replace(',', ".");
            if cleaned.is_empty() {
                0.0
            } else {
                cleaned.parse::<f64>().unwrap_or(0.0)
            }
        }
        _ => 0.0,
    }
}

/// `weekHours: [{"from", "to", "hours"}]`, read as the solver's `week_hours` does: an
/// entry without numbers does not count. What this engine does not model is refused.
fn week_hours(raw: Option<&Value>, num_days: usize) -> Result<Vec<(usize, usize, f64)>, String> {
    let mut out: Vec<(usize, usize, f64)> = Vec::new();
    for week in raw.and_then(Value::as_array).into_iter().flatten() {
        let (Some(from), Some(to)) = (week.get("from").and_then(py_int), week.get("to").and_then(py_int)) else { continue };
        let hours = match week.get("hours") {
            Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
            None | Some(Value::Null | Value::Array(_) | Value::Object(_)) => continue,
            Some(other) => return Err(format!("weekly hours {other}")),
        };
        if from > to || from > num_days as i64 {
            continue;
        }
        let days = (from - 1, to.min(num_days as i64) - 1);
        if from < 1 || hours.is_nan() || hours < 0.0 || out.iter().any(|w| w.0 as i64 <= days.1 && days.0 <= w.1 as i64) {
            return Err(format!("weekly hours {week}"));
        }
        out.push((days.0 as usize, days.1 as usize, hours));
    }
    Ok(out)
}

/// Python's int(value) for the values payloads carry; None = it would raise.
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.is_finite()).map(|f| f.trunc() as i64)),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// A head count: whole numbers only (the model is written for whole people).
fn count_value(v: &Value, what: &str) -> Res<i32> {
    match v {
        Value::Number(n) => {
            let f = n.as_f64().ok_or_else(|| format!("{what}: not a number"))?;
            if f.fract() != 0.0 || !(0.0..=10_000.0).contains(&f) {
                return Err(format!("{what}: {f} is not a whole head count"));
            }
            Ok(f as i32)
        }
        _ => Err(format!("{what}: {v} is not a number")),
    }
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// solver_utils.parse_time_string_to_slot: Ok(None) for "frei".
fn time_slot(v: Option<&Value>, minutes: i32) -> Res<Option<i32>> {
    let text = v.and_then(Value::as_str).ok_or_else(|| format!("time {v:?} is not a string"))?;
    if text == "frei" {
        return Ok(None);
    }
    let Some((h, m)) = text.split_once(':') else {
        return Ok(Some(0));
    };
    let h: i32 = h.trim().parse().map_err(|_| format!("bad time {text:?}"))?;
    let m: i32 = m.trim().parse().map_err(|_| format!("bad time {text:?}"))?;
    if !(0..=72).contains(&h) || !(0..60).contains(&m) {
        return Err(format!("time {text:?} out of range"));
    }
    if m % minutes != 0 {
        return Err(format!("time {text:?} is not on the {minutes}-minute grid"));
    }
    Ok(Some(h * (60 / minutes) + m / minutes))
}

/// solver_utils.normalize_end_slot
fn normal_end(start: i32, end: i32, spd: i32) -> i32 {
    if end == 0 && start > 0 {
        spd
    } else if end < start {
        end + spd
    } else {
        end
    }
}

/// (start, end) of one window, None when either side is "frei".
fn window(from: Option<&Value>, to: Option<&Value>, minutes: i32) -> Res<Option<(i32, i32)>> {
    let (Some(s), Some(e)) = (time_slot(from, minutes)?, time_slot(to, minutes)?) else {
        return Ok(None);
    };
    let end = normal_end(s, e, 24 * 60 / minutes);
    if end > LOGICAL_DAY_HOURS * 60 / minutes {
        return Err(format!("a window ends later than {LOGICAL_DAY_HOURS}:00 ({from:?} to {to:?})"));
    }
    Ok(Some((s, end)))
}

fn day_index(key: &str, num_days: usize) -> Res<usize> {
    let day: usize = key.parse().map_err(|_| format!("unknown day key {key:?}"))?;
    if day < 1 || day > num_days || day.to_string() != key {
        return Err(format!("unknown day key {key:?}"));
    }
    Ok(day - 1)
}

fn requirements(month_days: Option<&Value>, num_days: usize, minutes: i32, what: &str) -> Res<Vec<Vec<Req>>> {
    let mut days = vec![Vec::new(); num_days];
    let Some(map) = month_days else { return Ok(days) };
    let map = match map {
        Value::Null => return Ok(days),
        Value::Object(o) => o,
        _ => return Err(format!("{what}: monthDays is not an object")),
    };
    for (key, list) in map {
        let day = day_index(key, num_days)?;
        let list = match list {
            Value::Null => continue,
            Value::Array(a) => a,
            _ => return Err(format!("{what} day {key}: not a list")),
        };
        for req in list {
            let req = req.as_object().ok_or_else(|| format!("{what} day {key}: window is not an object"))?;
            let Some((start, end)) = window(req.get("from"), req.get("to"), minutes)? else { continue };
            let min = match req.get("minPersons") {
                None => 0,
                Some(v) => count_value(v, what)?,
            };
            let max = match req.get("maxPersons") {
                None => NO_MAX,
                Some(v) => count_value(v, what)?,
            };
            let level = if req.contains_key("minPersons") { min } else { 1 };
            days[day].push(Req { start, end, min, max, level });
        }
    }
    Ok(days)
}

// ---------------------------------------------------------------- time preferences

/// Python's round(): half to even.
fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

/// (Start, width) in minutes of the cells of a preference row. Rows of 112 / 56 /
/// 28 cells are the first 28 hours (written before night shifts existed; the rest
/// is 0), rows of 144 / 72 / 36 cells the whole 36, and 64 is older still: 06:00 to
/// 22:00. The length says which: dividing the day by it would shift every wish of
/// an old row. (Python: solver_utils.DAY_ROW_LAYOUTS)
fn row_layout(cells: usize) -> Option<(i32, i32)> {
    match cells {
        112 | 144 => Some((0, 15)),
        56 | 72 => Some((0, 30)),
        28 | 36 => Some((0, 60)),
        64 => Some((6 * 60, 15)),
        _ => None,
    }
}

/// normalize_time_preference_matrix; Ok(None) when every value is 0.
fn time_preferences(raw: Option<&Value>, minutes: i32) -> Res<Option<Vec<Vec<i32>>>> {
    let empty = Vec::new();
    let matrix = raw.and_then(Value::as_array).unwrap_or(&empty);
    let rows = if matrix.len() > 7 { matrix.len() } else { 7 };
    let slots = (LOGICAL_DAY_HOURS * 60 / minutes) as usize;
    let mut out = Vec::with_capacity(rows);
    let mut any = false;
    for row in 0..rows {
        let source = matrix.get(row).and_then(Value::as_array).unwrap_or(&empty);
        let mut line = vec![0i32; slots];
        if !source.is_empty() {
            let (first, interval) = row_layout(source.len())
                .map(|(first, width)| (f64::from(first), f64::from(width)))
                .ok_or_else(|| format!("a time preference row of {} cells", source.len()))?;
            let values: Vec<f64> = source
                .iter()
                .map(|v| match v {
                    Value::Number(n) => n.as_f64().filter(|f| f.is_finite()).unwrap_or(0.0).clamp(0.0, 3.0),
                    Value::Bool(b) => f64::from(u8::from(*b)),
                    _ => 0.0,
                })
                .collect();
            for (slot, cell) in line.iter_mut().enumerate() {
                let start = (slot as i32 * minutes) as f64;
                let end = start + minutes as f64;
                let (mut sum, mut n) = (0.0, 0usize);
                for (i, v) in values.iter().enumerate() {
                    let a = first + i as f64 * interval;
                    if a < end && a + interval > start {
                        sum += v;
                        n += 1;
                    }
                }
                if n > 0 {
                    *cell = round_half_even(sum / n as f64).clamp(0.0, 3.0) as i32;
                    any |= *cell != 0;
                }
            }
        }
        out.push(line);
    }
    Ok(any.then_some(out))
}

// ---------------------------------------------------------------- the instance

fn names(v: Option<&Value>, what: &str) -> Res<Vec<String>> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or_else(|| format!("{what}: a name is not a string")))
            .collect(),
        _ => Err(format!("{what} is not a list")),
    }
}

fn list<'a>(root: &'a Map<String, Value>, key: &str) -> Res<&'a [Value]> {
    match root.get(key) {
        None | Some(Value::Null) => Ok(&[]),
        Some(Value::Array(a)) => Ok(a),
        _ => Err(format!("{key} is not a list")),
    }
}

impl Instance {
    pub fn parse(root: &Value) -> Res<Instance> {
        let root = root.as_object().ok_or("the payload is not an object")?;
        let minutes = match root.get("timeSlotMinutes") {
            None | Some(Value::Null) => 15,
            Some(Value::String(s)) if s.is_empty() => 15,
            Some(v) => py_int(v).ok_or("timeSlotMinutes is not a number")? as i32,
        };
        if ![15, 30, 60].contains(&minutes) {
            return Err(format!("unsupported timeSlotMinutes {minutes}"));
        }
        let sph = 60 / minutes;
        let spd = 24 * sph;
        let hps = f64::from(minutes) / 60.0;

        let start = root.get("startDate").and_then(parse_iso).ok_or("no valid startDate")?;
        let num_days = root.get("numDays").and_then(Value::as_i64).ok_or("no valid numDays")?;
        if !(1..=62).contains(&num_days) {
            return Err(format!("numDays {num_days} is outside 1..62"));
        }
        let num_days = num_days as usize;
        let weekday: Vec<usize> = (0..num_days).map(|d| weekday_of(start + d as i64)).collect();
        let weekend: Vec<bool> = weekday.iter().map(|w| *w >= 5).collect();
        let mut special = vec![false; num_days];
        for raw in list(root, "specialFairnessDates")? {
            if let Some(date) = parse_iso(raw) {
                let offset = date - start;
                if (0..num_days as i64).contains(&offset) {
                    special[offset as usize] = true;
                }
            }
        }

        let rules = root.get("RulesOverview").and_then(Value::as_object);
        let block_mode = rules.and_then(|r| r.get("Bedarfsorientierte Schichtblöcke")).and_then(Value::as_str) == Some("Aktiv");

        // ---- jobs
        let mut jobs = Vec::new();
        let mut job_ix = HashMap::new();
        for raw in list(root, "positions")? {
            let raw = raw.as_object().ok_or("a position is not an object")?;
            let name = raw.get("name").and_then(Value::as_str).ok_or("a position has no name")?.to_string();
            if name.starts_with("__AUX__") {
                return Err(format!("position name {name:?} clashes with the combined-pattern prefix"));
            }
            if job_ix.insert(name.clone(), jobs.len()).is_some() {
                return Err(format!("two positions are called {name:?}"));
            }
            let aux = match raw.get("auxiliaryTaskType").and_then(Value::as_str) {
                Some("opening") => AuxKind::Opening,
                Some("closing") => AuxKind::Closing,
                _ => AuxKind::None,
            };
            jobs.push(Job {
                aux,
                unpleasant: truthy(raw.get("isUnpleasantJob")),
                by_duration: truthy(raw.get("durationMatters")),
                allowed: names(raw.get("allowedPersons"), "allowedPersons")?.into_iter().collect(),
                days: requirements(raw.get("monthDays"), num_days, minutes, &name)?,
                name,
            });
        }

        // ---- persons
        let mut persons = Vec::new();
        let mut person_ix = HashMap::new();
        for raw in list(root, "persons")? {
            let raw = raw.as_object().ok_or("a person is not an object")?;
            let name = raw.get("name").and_then(Value::as_str).ok_or("a person has no name")?.to_string();
            if person_ix.insert(name.clone(), persons.len()).is_some() {
                return Err(format!("two persons are called {name:?}"));
            }
            let max_hours = hours_value(Some(raw.get("maxShiftLength").ok_or("a person has no maxShiftLength")?), 0.0);
            let min_hours = hours_value(Some(raw.get("minShiftLength").ok_or("a person has no minShiftLength")?), 0.0);
            let max_slots = (max_hours * f64::from(sph)) as i32;
            let min_slots = (min_hours * f64::from(sph)) as i32;
            if min_slots < 1 {
                return Err(format!("{name}: minShiftLength {min_hours} allows empty shifts"));
            }
            let rest_slots = (hours_value(raw.get("ruhzeit"), 11.0) * f64::from(sph)) as i32;
            if rest_slots < 0 {
                return Err(format!("{name}: negative rest time"));
            }
            let mut avail = Vec::new();
            let mut vacation = Vec::new();
            if let Some(map) = raw.get("monthAvailability") {
                let map = map.as_object().ok_or("monthAvailability is not an object")?;
                for (key, info) in map {
                    let info = info.as_object().ok_or("an availability day is not an object")?;
                    let day = day_index(key, num_days)?;
                    match info.get("vacationHours (day)") {
                        None => {}
                        Some(Value::Number(n)) => {
                            if n.as_f64().unwrap_or(0.0) > 0.0 {
                                vacation.push(day);
                            }
                        }
                        Some(other) => return Err(format!("{name} day {key}: vacation hours {other}")),
                    }
                    if matches!(info.get("status").and_then(Value::as_str), Some("Frei" | "Urlaub")) {
                        continue;
                    }
                    let Some((start, end)) = window(info.get("from"), info.get("to"), minutes)? else { continue };
                    if end > start {
                        avail.push(Avail { day, start, end });
                    }
                }
                // Of two days that allow a shift the earlier one is asked first.
                avail.sort_by_key(|a| a.day);
            }
            let mut pins = Vec::new();
            for shift in list(raw, "preAssignedShifts")? {
                let shift = shift.as_object().ok_or("a pre-assignment is not an object")?;
                let Some(day) = shift.get("day").and_then(Value::as_i64) else { continue };
                if !truthy(shift.get("from")) || !truthy(shift.get("to")) {
                    continue;
                }
                let Ok(Some((start, end))) = window(shift.get("from"), shift.get("to"), minutes) else {
                    // preprocess_data skips an unreadable time; "frei" would crash it.
                    if shift.get("from").and_then(Value::as_str) == Some("frei") {
                        return Err(format!("{name}: a pre-assignment from \"frei\""));
                    }
                    continue;
                };
                if end <= start || day < 1 || day > num_days as i64 {
                    continue;
                }
                let job = match shift.get("job") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) if s.is_empty() => None,
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(other) => return Err(format!("{name}: pre-assigned job {other}")),
                };
                pins.push(Pin { day: day as usize - 1, job, start, dur: end - start });
            }
            pins.sort();
            pins.dedup();
            let shift_count = raw.get("shiftCount").and_then(Value::as_object).and_then(|c| {
                let low = c.get("min").and_then(py_int)?;
                let high = c.get("max").and_then(py_int)?;
                (low >= 0 && high >= 0).then(|| (low, high.max(low)))
            });
            let week_hours = week_hours(raw.get("weekHours"), num_days).map_err(|e| format!("{name}: {e}"))?;
            let skill = match raw.get("skillLevel") {
                None => Skill::Other,
                Some(Value::String(s)) => match s.to_lowercase().as_str() {
                    "anfänger" => Skill::Beginner,
                    "experte" => Skill::Expert,
                    _ => Skill::Other,
                },
                Some(other) => return Err(format!("{name}: skillLevel {other}")),
            };
            persons.push(Person {
                target: hours_value(raw.get("hours"), 0.0),
                min_slots,
                max_slots,
                rest_slots,
                free_days: raw.get("Freie Tage pro Woche").map_or(Some(0), py_int),
                consecutive: raw.get("Aufeinanderfolgend").and_then(Value::as_str) == Some("Ja"),
                skill,
                shift_count,
                week_hours,
                vacation,
                avail,
                pins,
                prefs: time_preferences(raw.get("timePreferences"), minutes)?,
                name,
            });
        }

        // ---- pooled demand
        let mut groups: Vec<Group> = Vec::new();
        for raw in list(root, "demandGroups")? {
            let Some(raw) = raw.as_object() else { continue };
            let name = match raw.get("name") {
                None | Some(Value::Null) => "group".to_string(),
                Some(Value::String(s)) if s.is_empty() => "group".to_string(),
                Some(Value::String(s)) => s.clone(),
                Some(other) => return Err(format!("demand group name {other}")),
            };
            if groups.iter().any(|g| g.name == name) {
                return Err(format!("two demand groups are called {name:?}"));
            }
            let empty = Vec::new();
            let members: Vec<&str> =
                raw.get("positions").and_then(Value::as_array).unwrap_or(&empty).iter().filter_map(Value::as_str).collect();
            let mut member_ix: Vec<usize> = Vec::new();
            for m in &members {
                match job_ix.get(*m) {
                    Some(ix) if !member_ix.contains(ix) => member_ix.push(*ix),
                    _ => {}
                }
            }
            if members.is_empty() {
                // The builder skips a group without members; its slack variables
                // (the relaxed modes) are then free and stay 0.
                continue;
            }
            groups.push(Group {
                days: requirements(raw.get("monthDays"), num_days, minutes, &name)?,
                jobs: member_ix,
                name,
            });
        }

        // ---- staffing relations
        let mut relations: Vec<Relation> = Vec::new();
        for raw in list(root, "staffingRelations")? {
            let Some(raw) = raw.as_object() else { continue };
            let name = match raw.get("name") {
                None | Some(Value::Null) => "relation".to_string(),
                Some(Value::String(s)) if s.is_empty() => "relation".to_string(),
                Some(Value::String(s)) => s.clone(),
                Some(other) => return Err(format!("staffing relation name {other}")),
            };
            let op = match raw.get("op").and_then(Value::as_str) {
                Some(">=") => Op::Ge,
                Some("<=") => Op::Le,
                Some("=") => Op::Eq,
                _ => continue,
            };
            let rhs = match raw.get("rhs") {
                None | Some(Value::Null) => 0,
                Some(Value::String(s)) if s.is_empty() => 0,
                Some(v) => match py_int(v) {
                    Some(n) => n as i32,
                    None => continue,
                },
            };
            let mut terms: Vec<(usize, i32)> = Vec::new();
            let mut named = 0;
            for term in list(raw, "terms")? {
                let Some(term) = term.as_object() else { continue };
                let Some(position) = term.get("position").and_then(Value::as_str) else { continue };
                let coef = match term.get("coef") {
                    None => 0,
                    Some(v) => match py_int(v) {
                        Some(n) => n as i32,
                        None => continue,
                    },
                };
                if coef == 0 {
                    continue;
                }
                named += 1;
                if let Some(ix) = job_ix.get(position) {
                    match terms.iter_mut().find(|t| t.0 == *ix) {
                        Some(t) => t.1 += coef,
                        None => terms.push((*ix, coef)),
                    }
                }
            }
            if named == 0 {
                continue;
            }
            let mut scope: Vec<usize> = Vec::new();
            if let Some(days) = raw.get("monthDays").and_then(Value::as_object) {
                for (key, windows) in days {
                    let day = day_index(key, num_days)?;
                    let windows = windows.as_array().map(Vec::as_slice).unwrap_or(&[]);
                    for w in windows {
                        let Some(w) = w.as_object() else { continue };
                        let Some((s, e)) = window(w.get("from"), w.get("to"), minutes)? else { continue };
                        scope.extend((s..e).map(|slot| day * spd as usize + slot as usize));
                    }
                }
            }
            scope.sort_unstable();
            scope.dedup();
            if relations.iter().any(|r| r.name == name) {
                return Err(format!("two staffing relations are called {name:?}"));
            }
            relations.push(Relation {
                name,
                op,
                rhs,
                terms,
                staffed_only: raw.get("appliesWhen").and_then(Value::as_str) == Some("staffed"),
                preferred: raw.get("strength").and_then(Value::as_str) == Some("preferred"),
                slots: scope,
            });
        }

        Ok(Instance {
            minutes,
            sph,
            spd,
            hps,
            num_days,
            weekday,
            weekend,
            special,
            persons,
            jobs,
            groups,
            relations,
            block_mode,
            person_ix,
            job_ix,
        })
    }
}
