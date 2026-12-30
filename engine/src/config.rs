//! One task of the batch: the config `get_optimization_batch` /
//! `get_relaxation_batch` / the strict check hand to `build_and_solve_model`,
//! read key by key. A key this file does not know is an error, never ignored.

use crate::payload::{Instance, Res};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// How a rule may be broken in a task: never, or at a price per unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    Hard,
    Soft(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    None,
    TotalHours,
    Undertime,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slack {
    None,
    CoverDemand,
    ProtectWorkers,
    Balanced,
    Supervision,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeDays {
    /// The same weekdays off every week, exactly N of them.
    Weekdays,
    /// A total number of free days over the period.
    Flexible,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub name: String,
    pub mode: Mode,
    pub slack: Slack,
    /// Split shifts allowed, only overlap and rest separate shifts.
    pub accurate: bool,
    pub feasibility: bool,
    pub gap: f64,

    pub demand: Rule,
    pub raise_caps: bool,
    pub w_over_cap: f64,
    pub relation_hard: Rule,
    pub w_relation_preferred: f64,
    pub relax_relations: bool,

    pub overtime: Rule,
    pub count_over: Rule,
    pub count_under: Rule,
    pub w_undertime: f64,
    pub w_undertime_share: f64,

    pub rest_on: bool,
    pub rest: Rule,

    pub free_kind: FreeDays,
    /// Per person: free days a week (absent = no rule).
    pub free: Vec<Option<i64>>,
    pub free_rule: Rule,
    pub consecutive_free: Vec<bool>,
    pub consecutive_rule: Rule,
    pub max_run: Vec<Option<i64>>,
    pub max_run_rule: Rule,
    pub weekend_cap: Vec<Option<i64>>,
    pub weekend_cap_rule: Rule,
    pub special_cap: Vec<Option<i64>>,
    pub special_cap_rule: Rule,

    pub supervision: Option<f64>,
    pub supervision_rule: Rule,

    /// (person, other, weight per shared hour; > 0 = avoid).
    pub coworkers: Vec<(usize, usize, f64)>,
    /// Weight per hour on a job, per person x job (<= 0).
    pub job_pref: Vec<f64>,
    pub weekend_pref: Vec<f64>,
    pub w_time_pref: f64,
    pub w_unpleasant: f64,
    pub unpleasant: bool,
    pub fairness: Vec<(String, Vec<usize>)>,
    pub w_fairness: f64,
}

impl Task {
    /// Equal for two tasks = the same schedules are valid for both.
    pub fn rules_key(&self) -> String {
        let hard = |r: Rule| r == Rule::Hard;
        format!(
            "{:?}",
            (
                (self.accurate, hard(self.demand), self.raise_caps, hard(self.relation_hard), self.relax_relations),
                (hard(self.overtime), hard(self.count_over), hard(self.count_under), self.rest_on, hard(self.rest)),
                (&self.free_kind, &self.free, hard(self.free_rule), &self.consecutive_free, hard(self.consecutive_rule)),
                (&self.max_run, hard(self.max_run_rule), &self.weekend_cap, hard(self.weekend_cap_rule)),
                (&self.special_cap, hard(self.special_cap_rule), self.supervision, hard(self.supervision_rule)),
            )
        )
    }
}

const IGNORED: &[&str] = &[
    // Metadata, runtime hooks and SCIP-only settings: none of them changes the problem.
    "strategy",
    "time_limit_seconds",
    "warm_start",
    "zero_bound_optimal",
    "scip_params",
    "scip_params_min_patterns",
    "scip_verbose",
    "trace_incumbents",
    "draft_only",
];

const WEIGHTS: &[&str] = &[
    "demand_under_coverage",
    "demand_over_cap",
    "staffing_relation_violation",
    "staffing_relation_preferred",
    "target_hours_overtime",
    "shift_count_violation",
    "target_hours_undertime",
    "target_hours_undertime_max",
    "rest_time_violation",
    "free_days_violation",
    "consecutive_days_violation",
    "max_consecutive_work_violation",
    "supervision_violation",
    "coworker_preference_weight",
    "job_preference_weight",
    "unpopular_job_violation",
    "max_weekend_days_violation",
    "max_special_fairness_days_violation",
    "fairness_violation",
    "weekend_preference_weight",
    "time_preference_weight",
];

struct Keys<'a> {
    map: &'a Map<String, Value>,
    name: &'a str,
}

impl<'a> Keys<'a> {
    fn bool(&self, key: &str) -> Res<bool> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            Some(other) => Err(format!("{}: {key} = {other}", self.name)),
        }
    }
    fn object(&self, key: &str) -> Res<Option<&'a Map<String, Value>>> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(o)) => Ok(Some(o)),
            Some(other) => Err(format!("{}: {key} = {other}", self.name)),
        }
    }
    /// {person name: whole number} as a per-person vector; unknown names have
    /// no patterns, so the builder's constraints for them are empty.
    fn per_person(&self, key: &str, inst: &Instance) -> Res<Vec<Option<i64>>> {
        let mut out = vec![None; inst.persons.len()];
        if let Some(map) = self.object(key)? {
            for (name, v) in map {
                let v = v.as_i64().ok_or_else(|| format!("{}: {key}[{name}] = {v}", self.name))?;
                if let Some(ix) = inst.person_ix.get(name) {
                    out[*ix] = Some(v);
                }
            }
        }
        Ok(out)
    }
}

impl Task {
    pub fn parse(name: &str, raw: &Value, inst: &Instance) -> Res<Task> {
        let map = raw.as_object().ok_or_else(|| format!("{name}: config is not an object"))?;
        let keys = Keys { map, name };
        let text = |key: &str| map.get(key).and_then(Value::as_str);

        const KNOWN: &[&str] = &[
            "optimization_mode",
            "slack_mode",
            "solve_mode",
            "objective",
            "optimality_gap",
            "feasibility_mode",
            "enforce_rest_time",
            "enforce_free_days",
            "enforce_consecutive_free",
            "enforce_supervision",
            "supervision_overlap_threshold",
            "unpopular_job",
            "fairness_groups",
            "fairness_active",
            "enforce_max_weekend_days",
            "enforce_max_special_fairness_days",
            "enforce_max_consecutive_work",
            "weekend_preferences",
            "coworker_preferences",
            "job_preferences",
            "raise_demand_caps",
            "relax_staffing_relations",
        ];
        for (key, value) in map {
            if key.starts_with('_') || IGNORED.contains(&key.as_str()) || KNOWN.contains(&key.as_str()) {
                continue;
            }
            if value.is_null() {
                continue;
            }
            return Err(format!("{name}: config key {key:?} is not implemented"));
        }

        let mode = match text("optimization_mode") {
            Some("none") => Mode::None,
            Some("minimize_total_hours") => Mode::TotalHours,
            Some("minimize_undertime") => Mode::Undertime,
            other => return Err(format!("{name}: optimization_mode {other:?}")),
        };
        let slack = match text("slack_mode") {
            Some("none") => Slack::None,
            Some("cover_demand") => Slack::CoverDemand,
            Some("protect_workers") => Slack::ProtectWorkers,
            Some("balanced") => Slack::Balanced,
            Some("relax_supervision") => Slack::Supervision,
            other => return Err(format!("{name}: slack_mode {other:?}")),
        };
        let accurate = match text("solve_mode") {
            None | Some("one_shift_per_day") => false,
            Some("rest_time_only") => true,
            other => return Err(format!("{name}: solve_mode {other:?}")),
        };

        let empty = Map::new();
        let objective = keys.object("objective")?.unwrap_or(&empty);
        if let Some(key) = objective.keys().find(|k| *k != "penalty_weights") {
            return Err(format!("{name}: objective key {key:?} is not implemented"));
        }
        let mut weights: HashMap<&str, f64> = HashMap::new();
        if let Some(raw) = objective.get("penalty_weights").and_then(Value::as_object) {
            for (key, v) in raw {
                if !WEIGHTS.contains(&key.as_str()) {
                    return Err(format!("{name}: objective weight {key:?} is not implemented"));
                }
                match v {
                    Value::Null => {}
                    Value::Number(n) => {
                        let w = n.as_f64().unwrap_or(f64::NAN);
                        if !(w.is_finite() && w >= 0.0) {
                            return Err(format!("{name}: weight {key} = {v}"));
                        }
                        weights.insert(key.as_str(), w);
                    }
                    _ => return Err(format!("{name}: weight {key} = {v}")),
                }
            }
        }
        let weight = |key: &str, default: f64| weights.get(key).copied().unwrap_or(default);

        let worker_slack = matches!(slack, Slack::CoverDemand | Slack::Balanced);
        let demand_slack = matches!(slack, Slack::ProtectWorkers | Slack::Balanced);
        let soft_if = |on: bool, w: f64| if on { Rule::Soft(w) } else { Rule::Hard };
        let optimizing = mode != Mode::None;
        let relax_relations = keys.bool("relax_staffing_relations")?;
        let n = inst.persons.len();

        let person = |name: &str| inst.person_ix.get(name).copied();
        let mut coworkers = Vec::new();
        let mut job_pref = vec![0.0; n * inst.jobs.len()];
        let mut weekend_pref = vec![0.0; n];
        let mut fairness = Vec::new();
        let list = |v: Option<&Value>| -> Vec<String> {
            v.and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        if optimizing {
            let w = weight("coworker_preference_weight", 1.0);
            if let Some(map) = keys.object("coworker_preferences")? {
                for (a, entry) in map {
                    let entry = entry.as_object().ok_or_else(|| format!("{name}: coworker_preferences[{a}]"))?;
                    let Some(a) = person(a) else { continue };
                    let prefer = list(entry.get("prefer"));
                    let mut others: Vec<(String, f64)> = prefer.iter().map(|o| (o.clone(), -w)).collect();
                    others.extend(list(entry.get("avoid")).into_iter().filter(|o| !prefer.contains(o)).map(|o| (o, w)));
                    others.sort_by(|x, y| x.0.cmp(&y.0));
                    others.dedup_by(|x, y| x.0 == y.0);
                    for (other, w) in others {
                        if let Some(b) = person(&other) {
                            if a != b && w != 0.0 {
                                coworkers.push((a, b, w));
                            }
                        }
                    }
                }
            }
            let w = weight("job_preference_weight", 1.0);
            if let Some(map) = keys.object("job_preferences")? {
                for (p, entry) in map {
                    let Some(p) = person(p) else { continue };
                    for job in list(entry.get("prefer")) {
                        if let Some(j) = inst.job_ix.get(&job) {
                            job_pref[p * inst.jobs.len() + j] = -w;
                        }
                    }
                }
            }
            let w = weight("weekend_preference_weight", 10.0);
            if let Some(map) = keys.object("weekend_preferences")? {
                for (p, pref) in map {
                    let Some(p) = person(p) else { continue };
                    weekend_pref[p] = match pref.as_str() {
                        Some("Arbeiten") => -w,
                        Some("Frei") => w,
                        _ => 0.0,
                    };
                }
            }
            if let Some(map) = keys.object("fairness_groups")? {
                for (id, members) in map {
                    let members: Vec<usize> = list(Some(members)).iter().filter_map(|m| person(m)).collect();
                    if members.len() >= 2 {
                        fairness.push((id.clone(), members));
                    }
                }
            }
            if !fairness.is_empty() && !weights.contains_key("fairness_violation") {
                return Err(format!("{name}: fairness groups without a fairness_violation weight"));
            }
        }

        let supervision = if keys.bool("enforce_supervision")? {
            let t = map.get("supervision_overlap_threshold").and_then(Value::as_f64);
            Some(t.ok_or_else(|| format!("{name}: supervision without a threshold"))?)
        } else {
            None
        };
        let consecutive_free = {
            let mut out = vec![false; n];
            if let Some(map) = keys.object("enforce_consecutive_free")? {
                for (p, v) in map {
                    if let (Some(p), Value::Bool(true)) = (person(p), v) {
                        out[p] = true;
                    }
                }
            }
            out
        };
        let w_weekend_cap = weight("max_weekend_days_violation", 1000.0);

        Ok(Task {
            name: name.to_string(),
            mode,
            slack,
            accurate,
            feasibility: keys.bool("feasibility_mode")?,
            gap: map.get("optimality_gap").and_then(Value::as_f64).unwrap_or(0.0),
            demand: soft_if(demand_slack, weight("demand_under_coverage", 0.0)),
            raise_caps: keys.bool("raise_demand_caps")?,
            w_over_cap: weight("demand_over_cap", 1.0) * inst.hps,
            relation_hard: soft_if(demand_slack || relax_relations, weight("staffing_relation_violation", 1000.0) * inst.hps),
            w_relation_preferred: weight("staffing_relation_preferred", 10.0) * inst.hps,
            relax_relations,
            overtime: soft_if(worker_slack, weight("target_hours_overtime", 0.0)),
            count_over: soft_if(worker_slack, weight("shift_count_violation", 10.0)),
            count_under: soft_if(demand_slack, weight("shift_count_violation", 10.0)),
            w_undertime: if mode == Mode::Undertime { weight("target_hours_undertime", 1.0) } else { 0.0 },
            w_undertime_share: if mode == Mode::Undertime { weight("target_hours_undertime_max", 0.0) } else { 0.0 },
            rest_on: keys.bool("enforce_rest_time")?,
            rest: if accurate { Rule::Hard } else { soft_if(worker_slack, weight("rest_time_violation", 0.0)) },
            free_kind: if keys.bool("fairness_active")? { FreeDays::Flexible } else { FreeDays::Weekdays },
            free: keys.per_person("enforce_free_days", inst)?,
            free_rule: soft_if(worker_slack, weight("free_days_violation", 0.0)),
            consecutive_free,
            consecutive_rule: soft_if(worker_slack, weight("consecutive_days_violation", 0.0)),
            max_run: keys.per_person("enforce_max_consecutive_work", inst)?,
            max_run_rule: soft_if(worker_slack, weight("max_consecutive_work_violation", 100.0)),
            weekend_cap: keys.per_person("enforce_max_weekend_days", inst)?,
            weekend_cap_rule: soft_if(worker_slack, w_weekend_cap),
            special_cap: keys.per_person("enforce_max_special_fairness_days", inst)?,
            special_cap_rule: soft_if(worker_slack, weight("max_special_fairness_days_violation", w_weekend_cap)),
            supervision,
            supervision_rule: soft_if(
                worker_slack || slack == Slack::Supervision,
                weight("supervision_violation", 0.0),
            ),
            coworkers,
            job_pref,
            weekend_pref,
            w_time_pref: if optimizing { weight("time_preference_weight", 0.0) } else { 0.0 },
            w_unpleasant: match weight("unpopular_job_violation", 0.0) {
                w if w != 0.0 => w,
                _ => 1.0,
            },
            unpleasant: optimizing && keys.bool("unpopular_job")?,
            w_fairness: weight("fairness_violation", 0.0),
            fairness,
        })
    }
}
