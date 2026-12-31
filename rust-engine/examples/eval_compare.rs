// ort vs tract equivalence + timing on seeded random-playout positions.
// Usage: cargo run --release --features ort --example eval_compare -- --model model.onnx
// Without --features ort, prints tract-only timing.
use rust_engine::evaluator::{BatchEvaluator, EvalMode, TractEvaluator};
use shakmaty::{Chess, Position};
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn positions(n: usize) -> Vec<Chess> {
    let mut out = Vec::new();
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    while out.len() < n {
        let mut pos = Chess::default();
        for _ in 0..(rnd() % 80) {
            let moves: Vec<_> = pos.legal_moves().into_iter().collect();
            if moves.is_empty() {
                break;
            }
            pos = pos.play(moves[(rnd() as usize) % moves.len()]).unwrap();
        }
        if !pos.legal_moves().is_empty() {
            out.push(pos);
        }
    }
    out
}

fn time_eval<E: BatchEvaluator>(name: &str, eval: &mut E, positions: &[Chess], batch: usize) {
    // Warmup.
    let _ = BatchEvaluator::evaluate_batch(eval, &positions[..batch]);
    let reps = (4096 / batch).max(32);
    let mut best = f64::INFINITY;
    for round in 0..3 {
        let t = Instant::now();
        for r in 0..reps {
            let start = (round * reps + r) * batch % (positions.len() - batch);
            let _ = BatchEvaluator::evaluate_batch(eval, &positions[start..start + batch]);
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "{name} batch {batch:2}: {:.3} ms/pos ({:.0} pos/s)",
        best / reps as f64 * 1e3 / batch as f64,
        batch as f64 / (best / reps as f64)
    );
}

fn main() {
    let model = arg("--model", "model-013000.onnx");
    let positions = positions(256);
    println!("model={model} positions={}", positions.len());

    let mut tract = TractEvaluator::new(&model, EvalMode::Batched);
    let tract_out = BatchEvaluator::evaluate_batch(&mut tract, &positions);
    time_eval("tract", &mut tract, &positions, 1);
    time_eval("tract", &mut tract, &positions, 17);

    #[cfg(feature = "ort")]
    {
        let mut ort = rust_engine::evaluator::OrtEvaluator::new(&model, EvalMode::Batched);
        let ort_out = BatchEvaluator::evaluate_batch(&mut ort, &positions);
        let mut max_prior_diff = 0f32;
        let mut sum_prior_diff = 0f64;
        let mut prior_count = 0usize;
        let mut max_value_diff = 0f32;
        let mut argmax_agree = 0usize;
        for ((tp, tv), (op, ov)) in tract_out.iter().zip(&ort_out) {
            assert_eq!(tp.len(), op.len());
            for (a, b) in tp.iter().zip(op) {
                let d = (a - b).abs();
                max_prior_diff = max_prior_diff.max(d);
                sum_prior_diff += d as f64;
                prior_count += 1;
            }
            max_value_diff = max_value_diff.max((tv - ov).abs());
            let argmax = |p: &[f32]| {
                p.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
            };
            if argmax(tp) == argmax(op) {
                argmax_agree += 1;
            }
        }
        println!(
            "ort vs tract: positions={} priors={} max_prior_diff={:.3e} mean_prior_diff={:.3e} max_value_diff={:.3e} argmax_agreement={}/{}",
            positions.len(),
            prior_count,
            max_prior_diff,
            sum_prior_diff / prior_count as f64,
            max_value_diff,
            argmax_agree,
            positions.len()
        );
        time_eval("ort", &mut ort, &positions, 1);
        time_eval("ort", &mut ort, &positions, 17);
        let mut ort_serial = rust_engine::evaluator::OrtEvaluator::new(&model, EvalMode::Serial);
        time_eval("ort-serial(batch1 calls)", &mut ort_serial, &positions, 17);
    }
    #[cfg(not(feature = "ort"))]
    println!("ort NOT compiled in (build with --features ort)");
}
