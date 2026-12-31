//! Equivalence vs Python: move order, outcomes with history,
//! priors/value vs PyTorch checkpoint-013000, batched vs serial tract.
use rust_engine::evaluator::{EvalMode, TractEvaluator};
use rust_engine::history::{entry_after, game_outcome, search_terminal_value, HistEntry};
use rust_engine::{legal_moves_python_order, move_uci, parse_fen};
use shakmaty::{Chess, Position};

fn model_path() -> String {
    format!("{}/model-013000.onnx", env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn move_order_and_outcome_match_python() {
    let raw = include_str!("fixtures/order_vectors.json");
    let data: serde_json::Value = serde_json::from_str(raw).unwrap();
    let positions = data["positions"].as_array().unwrap();
    assert!(positions.len() >= 130);
    for entry in positions {
        let fen = entry["fen"].as_str().unwrap();
        let pos = parse_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
        let got: Vec<String> = legal_moves_python_order(&pos)
            .iter()
            .map(|m| move_uci(*m))
            .collect();
        let want: Vec<String> = entry["ordered_moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(got, want, "move order {fen}");
        let hist = vec![HistEntry::new(&pos, false)];
        let got_outcome = game_outcome(&pos, &hist);
        match entry["outcome"].as_object() {
            None => assert_eq!(got_outcome, None, "outcome {fen}"),
            Some(want) => {
                let (term, result) = got_outcome.unwrap_or_else(|| panic!("outcome {fen}"));
                assert_eq!(term, want["termination"].as_str().unwrap(), "{fen}");
                assert_eq!(result as f64, want["result"].as_f64().unwrap(), "{fen}");
            }
        }
    }
}

#[test]
fn game_history_outcomes_match_python() {
    let raw = include_str!("fixtures/order_vectors.json");
    let data: serde_json::Value = serde_json::from_str(raw).unwrap();
    for seq in data["sequences"].as_array().unwrap() {
        let moves: Vec<&str> = seq["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let mut pos = Chess::default();
        let mut hist = vec![HistEntry::new(&pos, false)];
        for uci in &moves {
            let m = legal_moves_python_order(&pos)
                .into_iter()
                .find(|m| move_uci(*m) == *uci)
                .unwrap_or_else(|| panic!("illegal {uci} in {moves:?}"));
            let mut next = pos.clone();
            next.play_unchecked(m);
            hist.push(entry_after(&pos, m, &next));
            pos = next;
        }
        let got = game_outcome(&pos, &hist);
        match seq["outcome"].as_object() {
            None => assert_eq!(got, None, "{moves:?}"),
            Some(want) => {
                let (term, result) = got.unwrap_or_else(|| panic!("{moves:?}"));
                assert_eq!(term, want["termination"].as_str().unwrap(), "{moves:?}");
                assert_eq!(result as f64, want["result"].as_f64().unwrap(), "{moves:?}");
            }
        }
        // is_repetition(3) <-> search terminal by repetition (these
        // sequences have no mate/stalemate except fool's mate, where
        // search terminal is -1 and repetition is false).
        let rep3 = seq["is_repetition_3"].as_bool().unwrap();
        let search_term = search_terminal_value(&pos, &hist);
        if rep3 {
            assert_eq!(search_term, Some(0.0), "{moves:?}");
        }
    }
}

#[test]
fn priors_and_value_match_pytorch_checkpoint_013000() {
    let raw = include_str!("fixtures/eval_vectors.json");
    let data: serde_json::Value = serde_json::from_str(raw).unwrap();
    let entries = data["positions"].as_array().unwrap();
    let positions: Vec<Chess> = entries
        .iter()
        .map(|e| parse_fen(e["fen"].as_str().unwrap()).unwrap())
        .collect();

    let mut batched = TractEvaluator::new_with_planes(model_path(), EvalMode::Batched, 18); // legacy ckpt-013000
    let batched_results = batched.evaluate_batch(&positions).unwrap();
    let mut serial = TractEvaluator::new_with_planes(model_path(), EvalMode::Serial, 18);
    let serial_results = serial.evaluate_batch(&positions).unwrap();

    let mut max_prior_diff = 0.0f64;
    let mut sum_prior_diff = 0.0f64;
    let mut prior_count = 0usize;
    let mut max_value_diff = 0.0f64;
    let mut max_batch_serial_diff = 0.0f64;
    for (i, entry) in entries.iter().enumerate() {
        let (priors, value) = &batched_results[i];
        let (serial_priors, serial_value) = &serial_results[i];
        let want_value = entry["value"].as_f64().unwrap();
        max_value_diff = max_value_diff.max((*value as f64 - want_value).abs());
        max_batch_serial_diff =
            max_batch_serial_diff.max((*value - *serial_value).abs() as f64);
        let moves = legal_moves_python_order(&positions[i]);
        assert_eq!(priors.len(), moves.len());
        for (j, m) in moves.iter().enumerate() {
            let want = entry["priors"][move_uci(*m)].as_f64().unwrap();
            let diff = (priors[j] as f64 - want).abs();
            max_prior_diff = max_prior_diff.max(diff);
            sum_prior_diff += diff;
            prior_count += 1;
            max_batch_serial_diff =
                max_batch_serial_diff.max((priors[j] - serial_priors[j]).abs() as f64);
        }
        let sum: f32 = priors.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "priors sum {sum}");
    }
    println!(
        "positions {} priors {} max_prior_diff {:.3e} mean_prior_diff {:.3e} \
         max_value_diff {:.3e} max_batched_vs_serial {:.3e}",
        entries.len(),
        prior_count,
        max_prior_diff,
        sum_prior_diff / prior_count as f64,
        max_value_diff,
        max_batch_serial_diff,
    );
    assert!(max_prior_diff < 1e-4, "max prior diff {max_prior_diff}");
    assert!(max_value_diff < 1e-4, "max value diff {max_value_diff}");
    assert!(
        max_batch_serial_diff < 1e-5,
        "batched vs serial diff {max_batch_serial_diff}"
    );
}
