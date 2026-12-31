use rust_engine::history::HistEntry;
use rust_engine::mcts::{search, Node, UniformEvaluator};
use rust_engine::{
    encode_board, legal_move_indices, move_uci, parse_fen, INPUT_PLANES,
};

#[test]
fn python_equivalence_vectors() {
    let raw = include_str!("fixtures/vectors.json");
    let data: serde_json::Value = serde_json::from_str(raw).unwrap();
    let positions = data.as_array().unwrap();
    assert!(positions.len() >= 70);
    for entry in positions {
        let fen = entry["fen"].as_str().unwrap();
        let pos = parse_fen(fen).unwrap_or_else(|e| panic!("{fen}: {e}"));
        let planes = encode_board(&pos);
        let expected: Vec<f64> = entry["planes"]
            .as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        assert_eq!(expected.len(), INPUT_PLANES * 64, "{fen}");
        for (i, (got, want)) in planes.iter().zip(&expected).enumerate() {
            assert!((*got as f64 - want).abs() < 1e-6, "{fen} plane idx {i}: {got} vs {want}");
        }
        let mut got: Vec<(String, usize)> = legal_move_indices(&pos)
            .into_iter().map(|(m, i)| (move_uci(m), i)).collect();
        got.sort();
        let want: Vec<(String, usize)> = entry["moves"].as_array().unwrap().iter()
            .map(|pair| (pair[0].as_str().unwrap().to_string(), pair[1].as_u64().unwrap() as usize))
            .collect();
        assert_eq!(got, want, "{fen}");
    }
}

#[test]
fn uniform_search_finds_mate_in_1() {
    // Ra8# position; uniform priors must find mate (terminal backup works).
    let pos = parse_fen("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1").unwrap();
    let mut root = Node::default();
    search(&mut root, &pos, &[HistEntry::new(&pos, false)], 400, &UniformEvaluator);
    let visits = root.child_visits();
    let moves = root.moves.as_ref().unwrap();
    let best = visits.iter().enumerate().max_by_key(|(_, v)| *v).unwrap().0;
    assert_eq!(move_uci(moves[best]), "a1a8");
    assert!(visits[best] as f32 / 400.0 > 0.5, "visits {:?}", visits[best]);
}
