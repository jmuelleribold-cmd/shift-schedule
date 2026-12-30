//! The search keeps running totals and prices a shift without evaluating the
//! whole schedule. This runs it for a while and compares both with the
//! from-scratch evaluator (used by the tests and by `rapid --selftest`).

use crate::config::{Rule, Task};
use crate::eval;
use crate::model::Model;
use crate::problem::Problem;
use crate::search::{Mix, Params, Search};

/// Compare the search's running totals and prices with the evaluator.
pub fn run(pb: &Problem, tasks: &[Task]) -> Result<u64, String> {
    let mut checks = 0;
    for task in tasks {
        let model = Model::new(pb, task);
        let mut search = Search::new(&model, 7.0, 1);
        search.load(&[]);
        search.construct(0.1);
        for round in 0..60u64 {
            let par = Params { work: 3000, hot: 5.0 + (round % 3) as f64, cold: 1.0, skip: 0.03, mix: Mix::default(), goal: f64::NEG_INFINITY };
            search.run(&par, &|| false);
            let report = eval::evaluate(pb, task, &search.st.ids());
            let hard: Vec<_> = report
                .hard
                .iter()
                .filter(|h| !["demand", "staffing relation", "supervision", "shift count", "pre-assignment"].contains(&h.0))
                .collect();
            let base = search.st.objective();
            let open = match task.demand {
                Rule::Soft(w) => w * search.st.units.open as f64,
                _ => 0.0,
            };
            let clean = report.hard.iter().all(|h| h.0 == "demand");
            let units_clean = search.st.units.relation + search.st.units.count + search.st.units.supervision == 0;
            if !hard.is_empty()
                || (base + open - report.objective).abs() > 1e-6 * (1.0 + report.objective.abs())
                || report.open != search.st.units.open
                || clean != units_clean
            {
                return Err(format!(
                    "{}: search {} open {} / evaluator {} open {} hard {:?} units {:?}",
                    task.name, base + open, search.st.units.open, report.objective, report.open, report.hard, search.st.units
                ));
            }
            // A price must equal the change it causes.
            for q in search.st.all().into_iter().take(12) {
                let with = search.st.total();
                search.st.remove(&q);
                let price = search.st.price(&q);
                let without = search.st.total();
                search.st.insert(&q);
                let pinned = model.pin_of(&q).is_some();
                if !pinned && (with - without - price).abs() > 1e-6 * (1.0 + with.abs()) {
                    return Err(format!("{}: price {price} but the change is {} for {q:?}", task.name, with - without));
                }
                checks += 1;
            }
        }
    }
    Ok(checks)
}
