//! JSON lines: the schedules in the shape of the solver's `assigned_vars` and
//! the slack values keyed like `solution_values`.

use crate::eval::{Key, Report};
use crate::payload::NONE;
use crate::problem::Problem;
use serde_json::{json, Map, Value};

/// [[person, day (1-based), job key, duration, local start], ...]
pub fn assigned(pb: &Problem, shifts: &[u32]) -> Value {
    let mut ids: Vec<u32> = shifts.to_vec();
    ids.sort_unstable();
    Value::Array(
        ids.iter()
            .map(|i| {
                let q = &pb.patterns[*i as usize];
                let (start, _) = pb.local(*i);
                json!([pb.inst.persons[q.person as usize].name, q.day + 1, q.key_name(&pb.inst), q.dur(), start])
            })
            .collect(),
    )
}

/// Pattern ids of an `assigned` list; an entry that is no pattern is an error.
pub fn read_assigned(pb: &Problem, list: &Value) -> Result<Vec<u32>, String> {
    let list = list.as_array().ok_or("assigned is not a list")?;
    let mut out = Vec::with_capacity(list.len());
    for row in list {
        let bad = || format!("not a pattern: {row}");
        let person = *pb.inst.person_ix.get(row[0].as_str().ok_or_else(bad)?).ok_or_else(bad)?;
        let day = row[1].as_i64().ok_or_else(bad)?;
        let key = row[2].as_str().ok_or_else(bad)?;
        let (aux, job) = match key.strip_prefix("__AUX__").and_then(|k| k.split_once("||")) {
            Some((a, j)) => (*pb.inst.job_ix.get(a).ok_or_else(bad)? as u16, j),
            None => (NONE, key),
        };
        let job = *pb.inst.job_ix.get(job).ok_or_else(bad)? as u16;
        let gs = (day - 1) * i64::from(pb.inst.spd) + row[4].as_i64().ok_or_else(bad)?;
        let ge = gs + row[3].as_i64().ok_or_else(bad)?;
        out.push(*pb.index.get(&(person as u16, job, aux, gs as u16, ge as u16)).ok_or_else(bad)?);
    }
    Ok(out)
}

/// {category: [[key parts..., value], ...]}
pub fn slacks(report: &Report) -> Value {
    let mut out = Map::new();
    for (category, rows) in &report.slacks {
        let rows = rows
            .iter()
            .map(|(key, value)| match key {
                Key::Name(n) => json!([n, value]),
                Key::Slot(n, d, s) => json!([n, d, s, value]),
                Key::SlotDir(n, d, s, dir) => json!([n, d, s, dir, value]),
                Key::Day(n, d) => json!([n, d, value]),
                Key::Rest(n, a, b, s) => json!([n, a, b, s, value]),
                Key::Group(n, d, g) => json!([n, d, g, value]),
            })
            .collect();
        out.insert((*category).to_string(), Value::Array(rows));
    }
    Value::Object(out)
}

pub fn raises(report: &Report) -> Value {
    report
        .raises
        .iter()
        .map(|(group, name, day, slot, cap, staffed)| json!([if *group { "group" } else { "job" }, name, day, slot, cap, staffed]))
        .collect()
}

pub fn breaches(report: &Report) -> Value {
    report.breaches.iter().map(|(name, day, slot, miss)| json!([name, day, slot, miss])).collect()
}
