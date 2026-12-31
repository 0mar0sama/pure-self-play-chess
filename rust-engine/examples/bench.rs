use rust_engine::{encode_board, legal_move_indices, parse_fen};
use shakmaty::Position;
use std::hint::black_box;
use std::time::Instant;
fn main() {
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r3k2r/pp1bpp1p/2n2np1/2p5/3PP3/2N2N2/PP3PPP/R1BQ1RK1 b kq - 0 8",
    ];
    let positions: Vec<_> = fens.iter().map(|f| parse_fen(f).unwrap()).collect();
    let n = 200_000;
    let t = Instant::now();
    for i in 0..n { black_box(encode_board(&positions[i % 3])); }
    println!("encode_board: {:.3} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    let t = Instant::now();
    for i in 0..n { black_box(legal_move_indices(&positions[i % 3])); }
    println!("legal_move_indices: {:.3} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
    let t = Instant::now();
    for i in 0..n { black_box(positions[i % 3].legal_moves().len()); }
    println!("legal_moves only: {:.3} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
}
