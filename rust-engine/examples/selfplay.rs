#![recursion_limit = "256"]
// Rust self-play benchmark / data generation (local only).
//
// Usage: cargo run --release --example selfplay -- \
//   [--games 16] [--parallel 16] [--workers 1] [--mode batched|serial] \
//   [--seed 1] [--model model-012300.onnx] [--out games.npz] [--sims 128] \
//   [--evaluator tract|ort] [--c-puct 0.8] [--fpu-reduction 0.2] \
//   [--dirichlet-alpha 0.3] [--dirichlet-fraction 0.1] \
//   [--temperature 1.0] [--temperature-plies 20] \
//   [--forced-playouts|--no-forced-playouts] \
//   [--forced-budget 12] [--forced-uniform-floor 4] \
//   [--resign-value -0.95] [--resign-plies 8] [--resign-min-ply 40] \
//   [--max-plies 256] [--plane19-semantics claimable_draw_indicator] \
//   [--no-resign-fraction 0.1] [--pool-model pool.onnx] \
//   [--pool-fraction 0.15] [--model-planes 20] [--pool-model-planes 18|20]
//   [--no-progress] [--dynamic-queue]
//
// Defaults are the fixed-v5 recipe (SelfPlayConfig::default):
// 128 sims, c_puct 0.8, FPU reduction 0.2, Dirichlet 0.3/0.1,
// temperature 1.0 for 20 plies, forced playouts ON with budget 12
// / uniform floor 4, resignation -0.95 sustained 8 own moves from
// ply 40 with 10% no-resign calibration games, max 256 plies,
// plane 19 = claimable-draw indicator.  The training loop sends
// every one of these flags explicitly (forced-playouts on AND
// off) and cross-checks them in SUMMARY_JSON; values given here
// are applied to SelfPlayConfig, never just echoed.
// Opponent pool is off unless --pool-model is given (then 15% of
// games by default). Every flag is recorded in the SUMMARY_JSON
// stdout line; invalid configs exit nonzero with a message instead
// of silently running a degenerate recipe. ort needs
// --features ort at build time.
use rust_engine::evaluator::{BatchEvaluator, EvalMode, TractEvaluator};
use rust_engine::history::RepetitionState;
use rust_engine::progress::ProgressBar;
use rust_engine::replay::write_replay_npz;
use rust_engine::selfplay::{ParallelSelfPlay, SelfPlayConfig, SelfPlayGame, SelfPlayStats};
use shakmaty::Color;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const VALUE_FLAGS: &[&str] = &[
    "--games",
    "--parallel",
    "--workers",
    "--seed",
    "--sims",
    "--model",
    "--out",
    "--mode",
    "--evaluator",
    "--c-puct",
    "--fpu-reduction",
    "--dirichlet-alpha",
    "--dirichlet-fraction",
    "--temperature",
    "--temperature-plies",
    "--resign-value",
    "--resign-plies",
    "--resign-min-ply",
    "--max-plies",
    "--plane19-semantics",
    "--forced-budget",
    "--forced-uniform-floor",
    "--no-resign-fraction",
    "--pool-model",
    "--pool-fraction",
    "--model-planes",
    "--pool-model-planes",
];
const BOOL_FLAGS: &[&str] = &[
    "--forced-playouts",
    "--no-forced-playouts",
    "--no-progress",
    // v6 opt-in worker-tail refill (shared game queue instead of
    // static per-worker shares).  Default off: scheduling is
    // recipe-guarded, enable only for bench / after Omar's call.
    "--dynamic-queue",
];

fn fail(message: String) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2);
}

struct Args {
    values: HashMap<String, String>,
    bools: Vec<String>,
}

impl Args {
    fn parse() -> Args {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let mut values = HashMap::new();
        let mut bools = Vec::new();
        let mut i = 0;
        while i < raw.len() {
            let arg = &raw[i];
            if BOOL_FLAGS.contains(&arg.as_str()) {
                bools.push(arg.clone());
                i += 1;
            } else if VALUE_FLAGS.contains(&arg.as_str()) {
                match raw.get(i + 1) {
                    Some(v) if !v.starts_with("--") => {
                        values.insert(arg.clone(), v.clone());
                        i += 2;
                    }
                    _ => fail(format!("flag {arg} needs a value")),
                }
            } else {
                fail(format!("unknown argument {arg}"));
            }
        }
        Args { values, bools }
    }
    fn get(&self, name: &str, default: &str) -> String {
        self.values
            .get(name)
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }
    fn value<T: std::str::FromStr>(&self, name: &str, default: &str) -> T {
        let text = self.get(name, default);
        text.parse::<T>()
            .unwrap_or_else(|_| fail(format!("invalid value for {name}: {text}")))
    }
    fn has(&self, name: &str) -> bool {
        self.bools.iter().any(|b| b == name)
    }
}

/// Counting wrapper shared via Arc so pool-evaluator counts (inside
/// the boxed pool evaluator) are still visible after the run.
#[derive(Clone)]
struct Counting {
    inner: Arc<Mutex<Box<dyn BatchEvaluator + Send>>>,
    counts: Arc<Mutex<(u64, u64)>>, // positions, runs
}

impl Counting {
    fn new(inner: Box<dyn BatchEvaluator + Send>) -> Counting {
        Counting {
            inner: Arc::new(Mutex::new(inner)),
            counts: Arc::new(Mutex::new((0, 0))),
        }
    }
    fn totals(&self) -> (u64, u64) {
        *self.counts.lock().unwrap()
    }
}

impl Counting {
    fn count(&self, positions: usize) {
        let mut counts = self.counts.lock().unwrap();
        counts.0 += positions as u64;
        counts.1 += 1;
    }
}

impl BatchEvaluator for Counting {
    fn evaluate_batch(&mut self, positions: &[shakmaty::Chess]) -> Vec<(Vec<f32>, f32)> {
        self.count(positions.len());
        self.inner.lock().unwrap().evaluate_batch(positions)
    }

    fn evaluate_batch_with_repetition(
        &mut self,
        positions: &[(shakmaty::Chess, usize)],
    ) -> Vec<(Vec<f32>, f32)> {
        self.count(positions.len());
        // Forward repetition counts: dropping them here would
        // silently blind the net to plane 18 in training.
        self.inner
            .lock()
            .unwrap()
            .evaluate_batch_with_repetition(positions)
    }

    fn evaluate_batch_with_state(
        &mut self,
        positions: &[(shakmaty::Chess, RepetitionState)],
    ) -> Vec<(Vec<f32>, f32)> {
        self.count(positions.len());
        // Forward the FULL repetition/claim state (fixed-v5):
        // self-play calls this entry point, and the trait default
        // would drop claimable_draw, silently blinding the net to
        // plane 19 (claimable-draw indicator) in training.
        self.inner
            .lock()
            .unwrap()
            .evaluate_batch_with_state(positions)
    }

    fn evaluate_batch_with_state_with_moves(
        &mut self,
        positions: &[(shakmaty::Chess, RepetitionState)],
    ) -> Vec<rust_engine::evaluator::Evaluation> {
        self.count(positions.len());
        // Forward the with-moves entry point (v6): the trait
        // default would regenerate legal moves and lose the
        // evaluator pass-through saving.
        self.inner
            .lock()
            .unwrap()
            .evaluate_batch_with_state_with_moves(positions)
    }
}

fn make_evaluator(
    name: &str,
    model: &str,
    mode: EvalMode,
    input_planes: usize,
) -> Box<dyn BatchEvaluator + Send> {
    match name {
        "tract" => Box::new(TractEvaluator::new_with_planes(model, mode, input_planes)),
        #[cfg(feature = "ort")]
        "ort" => Box::new(rust_engine::evaluator::OrtEvaluator::new_with_planes(
            model,
            mode,
            input_planes,
        )),
        #[cfg(not(feature = "ort"))]
        "ort" => fail("ort evaluator needs cargo build --features ort".to_string()),
        other => fail(format!("unknown --evaluator {other}")),
    }
}

fn main() {
    let args = Args::parse();
    let games: usize = args.value("--games", "16");
    let parallel: usize = args.value("--parallel", "16");
    let workers: usize = args.value("--workers", "1");
    let seed: u64 = args.value("--seed", "1");
    let model = args.get("--model", "model-012300.onnx");
    let out = args.get("--out", "");
    let pool_model = args.values.get("--pool-model").cloned();
    let model_planes: usize = args.value("--model-planes", "20");
    let pool_model_planes: usize = args.value("--pool-model-planes", "20");
    for (flag, planes) in [
        ("--model-planes", model_planes),
        ("--pool-model-planes", pool_model_planes),
    ] {
        if planes != 18 && planes != 20 {
            fail(format!("{flag} must be 18 or 20, got {planes}"));
        }
    }
    let mode = match args.get("--mode", "serial").as_str() {
        "batched" => EvalMode::Batched,
        "serial" => EvalMode::Serial,
        other => fail(format!("unknown --mode {other}")),
    };
    let evaluator_name = args.get("--evaluator", "tract");

    let mut config = SelfPlayConfig {
        simulations: args.value("--sims", "128"),
        c_puct: args.value("--c-puct", "0.8"),
        fpu_reduction: args.value("--fpu-reduction", "0.2"),
        dirichlet_alpha: args.value("--dirichlet-alpha", "0.3"),
        dirichlet_fraction: args.value("--dirichlet-fraction", "0.1"),
        temperature: args.value("--temperature", "1.0"),
        temperature_plies: args.value("--temperature-plies", "20"),
        resign_value: args.value("--resign-value", "-0.95"),
        resign_plies: args.value("--resign-plies", "8"),
        resign_min_ply: args.value("--resign-min-ply", "40"),
        max_plies: args.value("--max-plies", "256"),
        plane19_semantics: args.get(
            "--plane19-semantics",
            rust_engine::selfplay::PLANE19_SEMANTICS,
        ),
        forced_budget: args.value("--forced-budget", "12"),
        forced_uniform_floor: args.value("--forced-uniform-floor", "4"),
        no_resign_fraction: args.value("--no-resign-fraction", "0.1"),
        pool_fraction: args.value("--pool-fraction", "0.15"),
        ..SelfPlayConfig::default()
    };
    if args.has("--forced-playouts") && args.has("--no-forced-playouts") {
        fail("--forced-playouts and --no-forced-playouts are mutually exclusive".to_string());
    }
    if args.has("--no-forced-playouts") {
        config.forced_playouts = false;
    }
    if args.has("--forced-playouts") {
        config.forced_playouts = true;
    }
    if games < 1 {
        fail(format!("--games must be >= 1, got {games}"));
    }
    if parallel < 1 {
        fail(format!("--parallel must be >= 1, got {parallel}"));
    }
    if workers < 1 {
        fail(format!("--workers must be >= 1, got {workers}"));
    }
    if let Err(e) = config.validate() {
        fail(format!("invalid config: {e}"));
    }
    if !std::path::Path::new(&model).exists() {
        fail(format!("model file not found: {model}"));
    }
    if let Some(pool) = &pool_model {
        if !std::path::Path::new(pool).exists() {
            fail(format!("pool model file not found: {pool}"));
        }
    }
    println!(
        "games={games} parallel/worker={parallel} workers={workers} mode={mode:?} sims={} seed={seed} model={model} evaluator={evaluator_name} c_puct={} fpu_reduction={} dirichlet_fraction={} temperature={} temperature_plies={} forced_playouts={} forced_budget={} forced_uniform_floor={} resign_value={} resign_plies={} resign_min_ply={} max_plies={} plane19_semantics={} no_resign_fraction={} pool_model={} pool_fraction={}",
        config.simulations,
        config.c_puct,
        config.fpu_reduction,
        config.dirichlet_fraction,
        config.temperature,
        config.temperature_plies,
        config.forced_playouts,
        config.forced_budget,
        config.forced_uniform_floor,
        config.resign_value,
        config.resign_plies,
        config.resign_min_ply,
        config.max_plies,
        config.plane19_semantics,
        config.no_resign_fraction,
        pool_model.as_deref().unwrap_or("none"),
        config.pool_fraction,
    );

    // Split games across workers like Python split_games.
    // --dynamic-queue (v6, opt-in): workers claim game indices
    // from a shared counter as slots free instead of owning the
    // static share (worker-tail refill; only refills when
    // workers*parallel < games, e.g. parallel 8-12 -- bench
    // before any recipe change).
    let dynamic_queue = args.has("--dynamic-queue");
    let queue = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let shares: Vec<usize> = (0..workers)
        .map(|i| games / workers + usize::from(i < games % workers))
        .filter(|&n| n > 0)
        .collect();

    let bar = Arc::new(ProgressBar::new(if args.has("--no-progress") {
        0
    } else {
        games
    }));
    let t0 = Instant::now();
    let results: Vec<(Vec<SelfPlayGame>, SelfPlayStats, u64, u64)> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = shares
                .iter()
                .enumerate()
                .map(|(w, &share)| {
                    let config = config.clone();
                    let model = model.clone();
                    let pool_model = pool_model.clone();
                    let model_planes = model_planes;
                    let pool_model_planes = pool_model_planes;
                    let bar = bar.clone();
                    let evaluator_name = evaluator_name.clone();
                    let queue = queue.clone();
                    let total_games = games;
                    scope.spawn(move || {
                        let current = Counting::new(make_evaluator(
                            &evaluator_name,
                            &model,
                            mode,
                            model_planes,
                        ));
                        let current_counts = current.clone();
                        let mut sp = ParallelSelfPlay::new(
                            current,
                            config,
                            seed + w as u64 * 1_000_003,
                        );
                        let pool_counts = pool_model.as_ref().map(|pool| {
                            let counting = Counting::new(make_evaluator(
                                &evaluator_name,
                                pool,
                                mode,
                                pool_model_planes,
                            ));
                            let handle = counting.clone();
                            sp.set_pool_evaluator(Box::new(counting));
                            handle
                        });
                        let games = if dynamic_queue {
                            sp.play_games_queued(
                                total_games,
                                parallel,
                                &queue,
                                Some(&|| bar.inc()),
                            )
                        } else {
                            sp.play_games_progress(share, parallel, Some(&|| bar.inc()))
                        };
                        let (mut evals, mut runs) = current_counts.totals();
                        if let Some(handle) = pool_counts {
                            let (pool_evals, pool_runs) = handle.totals();
                            evals += pool_evals;
                            runs += pool_runs;
                        }
                        (games, sp.stats, evals, runs)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
    bar.finish();
    let elapsed = t0.elapsed().as_secs_f64();

    let mut all_games: Vec<SelfPlayGame> = Vec::new();
    let mut stats = SelfPlayStats::default();
    let mut evals = 0u64;
    let mut runs = 0u64;
    for (games, worker_stats, e, r) in results {
        all_games.extend(games);
        stats.merge(&worker_stats);
        evals += e;
        runs += r;
    }
    let examples: usize = all_games.iter().map(|g| g.examples.len()).sum();
    let plies: u32 = all_games.iter().map(|g| g.plies).sum();
    let mut terminations: HashMap<&str, usize> = HashMap::new();
    for g in &all_games {
        *terminations.entry(g.termination.as_str()).or_default() += 1;
    }
    let decisive = all_games.iter().filter(|g| g.result != 0.0).count();

    // No-resign calibration: would_resign_* counts are from the
    // would-be resigner's perspective (won = resigner eventually won
    // anyway, so resigning would have thrown away a win, etc.).
    let no_resign_games = all_games.iter().filter(|g| g.no_resign).count();
    let would_resign: Vec<&SelfPlayGame> = all_games
        .iter()
        .filter(|g| g.no_resign && g.would_have_resigned)
        .collect();
    let (mut would_won, mut would_drawn, mut would_lost) = (0usize, 0usize, 0usize);
    for g in &would_resign {
        let resigner_result = match g.would_resigner {
            Some(Color::White) => g.result,
            Some(Color::Black) => -g.result,
            None => 0.0,
        };
        if resigner_result > 0.0 {
            would_won += 1;
        } else if resigner_result < 0.0 {
            would_lost += 1;
        } else {
            would_drawn += 1;
        }
    }

    // Pool stats from the current net's perspective.
    let pool_games: Vec<&SelfPlayGame> = all_games.iter().filter(|g| g.pool_game).collect();
    let (mut pool_wins, mut pool_draws, mut pool_losses) = (0usize, 0usize, 0usize);
    for g in &pool_games {
        let current_result = match g.pool_color {
            Some(Color::White) => -g.result, // current played Black
            Some(Color::Black) => g.result,  // current played White
            None => 0.0,
        };
        if current_result > 0.0 {
            pool_wins += 1;
        } else if current_result < 0.0 {
            pool_losses += 1;
        } else {
            pool_draws += 1;
        }
    }
    let winning_threefolds = all_games.iter().filter(|g| g.winning_threefold).count();
    let pool_value_only_examples: usize = all_games
        .iter()
        .flat_map(|g| g.examples.iter())
        .filter(|e| e.policy_weight == 0.0)
        .count();
    let pool_would_resign_games = all_games.iter().filter(|g| g.pool_would_resign).count();
    let resignations_current = all_games
        .iter()
        .filter(|g| {
            g.resigned_by.is_some()
                && !(g.pool_game && g.resigned_by == g.pool_color)
        })
        .count();
    let resignations_pool = all_games
        .iter()
        .filter(|g| g.pool_game && g.resigned_by.is_some() && g.resigned_by == g.pool_color)
        .count();

    println!(
        "elapsed {:.2}s  {:.3} games/s  {:.1} examples/s  {:.0} evals/s ({} evals, {} runs, avg batch {:.1})",
        elapsed,
        all_games.len() as f64 / elapsed,
        examples as f64 / elapsed,
        evals as f64 / elapsed,
        evals,
        runs,
        evals as f64 / runs.max(1) as f64,
    );
    println!(
        "avg plies {:.1}  avg examples/game {:.1}  decisive {}/{}  terminations {:?}",
        plies as f64 / all_games.len() as f64,
        examples as f64 / all_games.len() as f64,
        decisive,
        all_games.len(),
        terminations,
    );

    let summary = serde_json::json!({
        "games": all_games.len(),
        "examples": examples,
        "decisive": decisive,
        "avg_plies": plies as f64 / all_games.len() as f64,
        "terminations": terminations,
        "seed": seed,
        "workers": workers,
        "parallel_per_worker": parallel,
        "model": model,
        "evaluator": evaluator_name,
        "sims": config.simulations,
        "c_puct": config.c_puct,
        "fpu_reduction": config.fpu_reduction,
        "dirichlet_alpha": config.dirichlet_alpha,
        "dirichlet_fraction": config.dirichlet_fraction,
        "temperature": config.temperature,
        "temperature_plies": config.temperature_plies,
        "forced_playouts": config.forced_playouts,
        "forced_budget": config.forced_budget,
        "forced_uniform_floor": config.forced_uniform_floor,
        "resign_value": config.resign_value,
        "resign_plies": config.resign_plies,
        "resign_min_ply": config.resign_min_ply,
        "max_plies": config.max_plies,
        "plane19_semantics": config.plane19_semantics,
        "no_resign_fraction": config.no_resign_fraction,
        "no_resign_games": no_resign_games,
        "would_resign_games": would_resign.len(),
        "would_resign_won": would_won,
        "would_resign_drawn": would_drawn,
        "would_resign_lost": would_lost,
        "pool_model": pool_model,
        "pool_fraction": config.pool_fraction,
        "pool_games": pool_games.len(),
        "pool_current_wins": pool_wins,
        "pool_current_draws": pool_draws,
        "pool_current_losses": pool_losses,
        "model_planes": model_planes,
        "pool_model_planes": pool_model_planes,
        "pool_value_only_examples": pool_value_only_examples,
        "pool_would_resign_games": pool_would_resign_games,
        "resignations_current": resignations_current,
        "resignations_pool": resignations_pool,
        "winning_threefolds": winning_threefolds,
        "carried_visit_fraction_mean": stats.carried_visit_fraction_mean(),
        "prior_visit_kl_mean": stats.prior_visit_kl_mean(),
        "recorded_searches": stats.recorded_searches,
        // v6 instrumentation (review v4 findings 4/8/10).
        "delta_instrumented_searches": stats.delta_instrumented_searches,
        "searches_with_carried": stats.searches_with_carried,
        "delta_total_disagreements": stats.delta_total_disagreements,
        "delta_total_disagreement_rate": stats.delta_total_disagreement_rate(),
        "delta_q_disagreements": stats.delta_q_disagreements,
        "delta_q_disagreement_rate": stats.delta_q_disagreement_rate(),
        "forced_moves": stats.forced_moves,
        "forced_revisited_moves": stats.forced_revisited_moves,
        "forced_revisit_rate": stats.forced_revisit_rate(),
        "forced_revisit_extra_visits": stats.forced_revisit_extra_visits,
        "dynamic_queue": dynamic_queue,
        "evals": evals,
        "elapsed_s": elapsed,
    });
    println!("SUMMARY_JSON {summary}");

    if !out.is_empty() {
        let flat: Vec<_> = all_games
            .iter()
            .flat_map(|g| g.examples.iter().cloned())
            .collect();
        write_replay_npz(&out, &flat, 500_000).unwrap();
        println!("wrote {} examples to {out}", flat.len());
    }
}
