use rapid::bounds::{Dual, Kind};
use rapid::model::Model;
use rapid::search::{Mix, Params, Search};
use rapid::state::PER_DAY;
use rapid::{config::Task, driver, eval, out, patterns, payload::Instance, problem::Problem, repair, selfcheck};
use serde_json::{json, Value};
use std::io::Write;

fn read_json(path: &str) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

fn run() -> Result<(), String> {
    let began = std::time::Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let input = value("--input").ok_or("--input payload.json is required")?;
    let inst = Instance::parse(&read_json(&input)?)?;
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    if flag("--dump-patterns") {
        for p in patterns::generate(&inst) {
            writeln!(stdout, "{}\t{}\t{}\t{}\t{}", inst.persons[p.person as usize].name, p.key_name(&inst), p.gs, p.dur(), p.day + 1)
                .map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    let pb = Problem::new(inst)?;
    let tasks = read_json(&value("--tasks").ok_or("--tasks tasks.json is required")?)?;
    let tasks: Vec<Task> = tasks
        .as_array()
        .ok_or("tasks is not a list")?
        .iter()
        .map(|t| Task::parse(t["name"].as_str().ok_or("a task has no name")?, &t["config"], &pb.inst))
        .collect::<Result<_, String>>()?;
    for with_rest in [true, false] {
        if tasks.iter().any(|t| t.accurate && t.rest_on == with_rest) {
            let most = pb.most_a_day(with_rest);
            if most > PER_DAY {
                return Err(format!("somebody could work {most} shifts on one day; the engine keeps {PER_DAY}"));
            }
        }
    }
    if let Some(path) = value("--score") {
        for row in read_json(&path)?.as_array().ok_or("--score: not a list")? {
            let name = row["task"].as_str().ok_or("--score: a row has no task")?;
            let task = tasks.iter().find(|t| t.name == name).ok_or_else(|| format!("unknown task {name}"))?;
            let line = match out::read_assigned(&pb, &row["assigned"]) {
                Err(e) => json!({"task": name, "error": e}),
                Ok(shifts) => {
                    let r = eval::evaluate(&pb, task, &shifts);
                    json!({"task": name, "objective": r.objective, "open": r.open, "undertime": r.undertime,
                           "hard": r.hard.iter().map(|(n, u)| json!([n, u])).collect::<Vec<_>>(),
                           "slacks": out::slacks(&r), "cap_raise_rows": out::raises(&r), "relation_breach_rows": out::breaches(&r)})
                }
            };
            writeln!(stdout, "{line}").map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    if flag("--selftest") {
        let checks = selfcheck::run(&pb, &tasks)?;
        writeln!(stdout, "{}", json!({"event": "selftest", "tasks": tasks.len(), "checks": checks})).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if let Some(path) = value("--bounds") {
        // {task: a value the bound cannot exceed}: how close do the bounds get?
        let uppers = read_json(&path)?;
        let steps = value("--steps").and_then(|v| v.parse().ok()).unwrap_or(300);
        for task in &tasks {
            let Some(upper) = uppers[&task.name].as_f64() else { continue };
            let model = Model::new(&pb, task);
            let began = std::time::Instant::now();
            let mut open = Dual::new(&model, Kind::Open);
            open.improve(steps, uppers["open"].as_f64().unwrap_or(1.0), &|| false);
            let open_time = began.elapsed().as_secs_f64();
            let mut rest = Dual::new(&model, Kind::Objective);
            let first = rest.best;
            rest.improve(steps, upper, &|| false);
            let line = json!({"task": task.name, "upper": upper, "open": open.best, "first": first, "bound": rest.best,
                              "steps": rest.steps, "open_seconds": open_time, "seconds": began.elapsed().as_secs_f64()});
            writeln!(stdout, "{line}").map_err(|e| e.to_string())?;
        }
        return Ok(());
    }
    if let Some(path) = value("--repair") {
        drop(stdout);
        return repairs(&pb, tasks.first().ok_or("--repair needs a task")?, &read_json(&path)?);
    }
    if let Some(name) = value("--solo") {
        return solo(&pb, &tasks, &name, &|n: &str, d: f64| value(n).and_then(|v| v.parse().ok()).unwrap_or(d));
    }
    drop(stdout);
    let number = |name: &str, default: f64| value(name).map_or(Ok(default), |v| v.parse::<f64>().map_err(|_| format!("{name} {v}")));
    let options = driver::Options {
        time_limit: number("--time-limit", 2.5)?,
        threads: number("--threads", 4.0)? as usize,
        seed: number("--seed", 1.0)? as u64,
        patience: (number("--patience", 1.0)? as u32).max(1),
    };
    let emit = |line: Value| {
        let mut out = std::io::stdout().lock();
        // A reader that went away (cancel) ends the run.
        if writeln!(out, "{line}").and_then(|()| out.flush()).is_err() {
            std::process::exit(4);
        }
    };
    if flag("--stop-on-stdin") {
        // A line on stdin, or its end (the caller died): finish with what there is.
        std::thread::spawn(|| {
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            driver::STOP.store(true, std::sync::atomic::Ordering::Relaxed);
        });
    }
    let start = match value("--start") {
        Some(path) => Some(out::read_assigned(&pb, &read_json(&path)?)?),
        None => None,
    };
    // From here on nothing is refused any more.
    emit(json!({"event": "log", "message": "ready", "patterns": pb.patterns.len(), "seconds": began.elapsed().as_secs_f64()}));
    driver::solve(&pb, &tasks, &options, start.as_deref(), began, &emit);
    Ok(())
}

/// Shift changes: the published schedule comes from `--repair`, then one question per
/// line on stdin (repair::Query), one answer per line, until stdin ends.
fn repairs(pb: &Problem, task: &Task, baseline: &Value) -> Result<(), String> {
    let inst = &pb.inst;
    let say = |line: Value| {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}").and_then(|()| out.flush()).map_err(|e| e.to_string())
    };
    let (mut base, mut lost) = (Vec::new(), Vec::new());
    for (i, row) in baseline.as_array().ok_or("--repair: not a list")?.iter().enumerate() {
        match out::read_assigned(pb, &json!([row])) {
            Ok(id) => base.push(id[0]),
            Err(_) => lost.push(i),
        }
    }
    let patterns: Vec<patterns::Pattern> = base.iter().map(|i| pb.patterns[*i as usize]).collect();
    let report = eval::evaluate(pb, task, &base);
    let mut answer = json!({"event": "ready", "lost": lost, "patterns": pb.patterns.len(), "open": report.open,
                            "hard": report.hard.iter().map(|(n, u)| json!([n, u])).collect::<Vec<_>>(), "slacks": out::slacks(&report)});
    let model = Model::new(pb, task);
    let mut search = match repair::Repair::new(&model, &patterns) {
        Ok(search) => search,
        Err(why) => {
            answer["undecided"] = json!(why);
            return say(answer);
        }
    };
    say(answer)?;
    for line in std::io::stdin().lines() {
        let q: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?).map_err(|e| format!("a question: {e}"))?;
        let began = std::time::Instant::now();
        let people = |v: &Value| -> Result<Vec<usize>, String> {
            v.as_array().into_iter().flatten().map(|n| n.as_str().and_then(|n| inst.person_ix.get(n)).copied().ok_or_else(|| format!("nobody is called {n}"))).collect()
        };
        let marked = |v: &Value| people(v).map(|who| (0..inst.persons.len()).map(|p| who.contains(&p)).collect::<Vec<bool>>());
        let count = |key: &str| q[key].as_u64().map(|n| n as usize);
        let mut asked = Vec::new();
        for row in q["asked"].as_array().into_iter().flatten() {
            let key = row[0].as_str().unwrap_or("");
            let (aux, job) = key.strip_prefix("__AUX__").and_then(|k| k.split_once("||")).map_or((None, key), |(a, j)| (Some(a), j));
            let (Some(j), Some(s), Some(n)) = (inst.job_ix.get(job), row[1].as_u64(), row[2].as_u64()) else { continue };
            let aux = aux.and_then(|a| inst.job_ix.get(a)).map_or(rapid::payload::NONE, |a| *a as u16);
            if s + n <= pb.slots as u64 {
                asked.push(repair::Gone { job: *j as u16, aux, gs: s as u16, ge: (s + n) as u16 });
            }
        }
        let query = repair::Query {
            free: q["free_days"].as_array().into_iter().flatten().filter_map(Value::as_u64).filter(|d| (1..=64).contains(d)).fold(0, |m, d| m | 1 << (d - 1)),
            frozen: marked(&q["frozen"])?,
            requester: marked(&q["requesters"])?,
            exclude: q["exclude"].as_array().into_iter().flatten().map(&people).collect::<Result<_, _>>()?,
            max_helpers: count("max_helpers"),
            give_away: q["give_away"].as_bool().unwrap_or(false),
            trade: q["trade"].as_bool().unwrap_or(false),
            requester_takes: count("requester_takes"),
            exact_helpers: count("exact_helpers"),
            max_open: q["max_open"].as_i64(),
            asked,
            person_cost: q["person_cost"].as_f64().unwrap_or(10_000.0),
            shift_cost: q["shift_cost"].as_f64().unwrap_or(1_000.0),
            seconds: q["seconds"].as_f64().unwrap_or(5.0),
        };
        let found = search.solve(&query);
        let (pinned, free) = search.size(&query);
        let mut line = json!({"event": "answer", "complete": search.complete, "pinned": pinned, "free_vars": free, "nodes": search.nodes});
        if let Some(a) = found {
            let ids: Vec<u32> = a.shifts.iter().map(|q| pb.index[&(q.person, q.job, q.aux, q.gs, q.ge)]).collect();
            // The independent check has the last word, as everywhere.
            let r = eval::evaluate(pb, task, &ids);
            line["assigned"] = out::assigned(pb, &ids);
            line["changed"] = a.changed.iter().map(|p| inst.persons[*p].name.clone()).collect();
            line["objective"] = json!(a.value);
            line["open"] = json!(r.open);
            line["hard"] = json!(r.hard.iter().map(|(n, u)| json!([n, u])).collect::<Vec<_>>());
            line["slacks"] = out::slacks(&r);
        }
        line["seconds"] = json!(began.elapsed().as_secs_f64());
        say(line)?;
    }
    Ok(())
}

/// One task, one thread, `--runs` seeds: for measuring the search.
/// `--reach X` stops a run at the value X and counts how many got there.
fn solo(pb: &Problem, tasks: &[Task], name: &str, num: &dyn Fn(&str, f64) -> f64) -> Result<(), String> {
    for task in tasks.iter().filter(|t| name == "all" || t.name == name) {
        let model = Model::new(pb, task);
        let scale = if num("--tscale", 0.0) > 0.0 { model.cover_scale } else { model.slot_scale }.max(0.25);
        let runs = num("--runs", 1.0) as u64;
        let mix = Mix::default();
        let mut rows = Vec::new();
        for seed in num("--seed", 1.0) as u64..num("--seed", 1.0) as u64 + runs {
            let began = std::time::Instant::now();
            let mut search = Search::new(&model, num("--pen", 4.0) * model.cover_scale.max(0.25).max(model.rule_scale), seed);
            search.load(&[]);
            search.construct(0.0);
            let par = Params {
                work: num("--work", 2e7) as u64,
                hot: num("--hot", 2.0) * scale,
                cold: num("--cold", 0.05) * scale,
                skip: num("--skip", 0.03),
                mix: Mix {
                    blockers: num("--blockers", mix.blockers),
                    trade: num("--trade", mix.trade),
                    day: num("--day", mix.day),
                    pair: num("--pair", mix.pair),
                    two_days: num("--two-days", mix.two_days),
                    weekday: num("--weekday", mix.weekday),
                    person: num("--person", mix.person),
                    wild: num("--wild", mix.wild),
                    squeeze: num("--squeeze", mix.squeeze),
                    ration: num("--ration", mix.ration),
                    stretch: num("--stretch", mix.stretch),
                    swap: num("--swap", mix.swap),
                    share_out: num("--share-out", mix.share_out),
                    refit: num("--refit", mix.refit),
                    chain: num("--chain", mix.chain),
                    replan: num("--replan", mix.replan),
                },
                goal: num("--reach", f64::NEG_INFINITY),
            };
            search.run(&par, &|| false);
            rows.push((search.best.as_ref().map(|b| b.value), search.fewest, search.st.work, search.iterations, began.elapsed().as_secs_f64()));
        }
        let mut values: Vec<f64> = rows.iter().filter_map(|r| r.0).collect();
        values.sort_by(f64::total_cmp);
        let mean = |f: &dyn Fn(&(Option<f64>, i64, u64, u64, f64)) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64;
        println!(
            "{:28} full {}/{} best {:.3} median {:.3} worst {:.3} | fewest open {:.1} work {:.1}M its {:.0}k {:.3}s",
            task.name,
            values.len(),
            rows.len(),
            values.first().copied().unwrap_or(f64::NAN),
            values.get(values.len() / 2).copied().unwrap_or(f64::NAN),
            values.last().copied().unwrap_or(f64::NAN),
            mean(&|r| r.1 as f64),
            mean(&|r| r.2 as f64) / 1e6,
            mean(&|r| r.3 as f64) / 1e3,
            mean(&|r| r.4),
        );
        if num("--list", 0.0) > 0.0 {
            println!("values {}", rows.iter().map(|r| r.0.unwrap_or(f64::NAN).to_string()).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        println!("{}", json!({"event": "refused", "reason": message}));
        std::process::exit(3);
    }
}
