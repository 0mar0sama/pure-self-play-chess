// Batched tract timing: fixed-shape runnable per batch size, state reused.
// Inputs: 64 distinct encoded positions from seeded random playouts, cycled.
use rust_engine::{encode_board, parse_fen, INPUT_PLANES};
use shakmaty::{Chess, Position};
use std::time::Instant;
use tract_onnx::prelude::*;

fn positions() -> Vec<[f32; INPUT_PLANES * 64]> {
    let mut out = Vec::new();
    let mut seed = 0x12345678u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    while out.len() < 128 {
        let mut pos = Chess::default();
        for _ in 0..(rnd() % 60) {
            let moves: Vec<_> = pos.legal_moves().into_iter().collect();
            if moves.is_empty() {
                break;
            }
            pos = pos.play(moves[(rnd() as usize) % moves.len()]).unwrap();
        }
        out.push(encode_board(&pos));
    }
    let _ = parse_fen;
    out
}

fn main() -> TractResult<()> {
    if let Ok(n) = std::env::var("TRACT_THREADS") {
        let n: usize = n.parse().unwrap();
        if n > 1 {
            tract_linalg::multithread::set_default_executor(
                tract_linalg::multithread::Executor::multithread(n),
            );
            println!("tract executor threads={n}");
        }
    }
    let planes = positions();
    for batch in [1usize, 8, 17, 64, 102] {
        let t0 = Instant::now();
        let model = tract_onnx::onnx()
            .model_for_path(std::env::var("MODEL").unwrap_or_else(|_| "model-013000.onnx".into()))?
            .with_input_fact(0, f32::fact([batch, INPUT_PLANES, 8, 8]).into())?
            .into_optimized()?
            .into_runnable()?;
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut state = model.spawn()?;
        let make_input = |offset: usize| -> Tensor {
            let mut data = Vec::with_capacity(batch * INPUT_PLANES * 64);
            for i in 0..batch {
                data.extend_from_slice(&planes[(offset + i) % 128]);
            }
            tract_ndarray::Array4::from_shape_vec((batch, INPUT_PLANES, 8, 8), data)
                .unwrap()
                .into()
        };
        // Warmup + correctness peek.
        let out = state.run(tvec!(make_input(0).into()))?;
        let v = out[1].to_plain_array_view::<f32>()?;
        let reps = (2048 / batch).max(16);
        let mut best = f64::INFINITY;
        let mut total = 0.0;
        for round in 0..3 {
            let t = Instant::now();
            for r in 0..reps {
                let _ = state.run(tvec!(make_input(round * reps + r).into()))?;
            }
            let dt = t.elapsed().as_secs_f64();
            total += dt;
            best = best.min(dt);
        }
        let per_batch_ms = best / reps as f64 * 1e3;
        println!(
            "batch {batch:2} compile {compile_ms:7.1} ms  best {per_batch_ms:8.3} ms/batch  {:7.3} ms/pos  {:8.0} pos/s  (mean {:.3} ms/pos) value0={:.4}",
            per_batch_ms / batch as f64,
            batch as f64 / (per_batch_ms / 1e3),
            total / 3.0 / reps as f64 * 1e3 / batch as f64,
            v[[0]]
        );
    }
    Ok(())
}
