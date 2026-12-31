// Rust ONNX inference via tract (pure Rust): start priors, checkpoint-012300.
use rust_engine::{
    encode_board, legal_move_indices, move_uci, parse_fen, INPUT_PLANES,
};
use tract_onnx::prelude::*;
fn main() -> TractResult<()> {
    let pos = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let planes = encode_board(&pos);
    let model = tract_onnx::onnx()
        .model_for_path("model-012300.onnx")?
        .with_input_fact(0, f32::fact([1, INPUT_PLANES, 8, 8]).into())?
        .into_optimized()?
        .into_runnable()?;
    let input: Tensor = tract_ndarray::Array4::from_shape_vec((1, INPUT_PLANES, 8, 8), planes.to_vec())
        .unwrap().into();
    let outputs = model.run(tvec!(input.clone().into()))?;
    let logits = outputs[0].to_plain_array_view::<f32>()?;
    let value = outputs[1].to_plain_array_view::<f32>()?;
    let mut scored: Vec<(String, f32)> = legal_move_indices(&pos)
        .into_iter().map(|(m, i)| (move_uci(m), logits[[0, i]])).collect();
    let max = scored.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = scored.iter().map(|s| (s.1 - max).exp()).sum();
    for s in &mut scored { s.1 = (s.1 - max).exp() / sum; }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("value {:.4}", value[[0]]);
    for (uci, p) in scored.iter().take(6) { println!("{uci} {:.1}%", p * 100.0); }
    let t = std::time::Instant::now();
    for _ in 0..200 { let _ = model.run(tvec!(input.clone().into()))?; }
    println!("tract single eval: {:.3} ms/eval", t.elapsed().as_secs_f64() * 5.0);
    Ok(())
}
