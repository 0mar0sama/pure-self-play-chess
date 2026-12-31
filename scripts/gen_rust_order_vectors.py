"""Generate move-order / outcome equivalence vectors for the Rust engine.

Positions: seeded random playouts + hand FENs (in-check evasions,
castling, promotions, en passant, fifty-move claim). For each: FEN,
legal moves in python-chess generate_legal_moves order (UCI), and
outcome(claim_draw=True) with single-position history.

Game sequences: UCI move lists replayed from the start position with
full history; expected outcome(claim_draw=True) and is_repetition(3)
at the end. Covers threefold claim-next-move quirk and castling-rights
repetition keys.

Usage: .venv/bin/python scripts/gen_rust_order_vectors.py
Writes rust-engine/tests/fixtures/order_vectors.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
import chess

HAND_FENS = [
    chess.STARTING_FEN,
    # In check, evasions order (king first, then blocks/captures).
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "r3k2r/pp1bpp1p/2n2np1/2p5/3PP3/2N2N2/PP3PPP/R1BQ1RK1 b kq - 0 8",
    # Castling both sides available.
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
    # Promotions incl. captures, both colors.
    "1r2k3/P1P5/8/8/8/8/1p5p/4K2R w K - 0 1",
    "1r2k3/P1P5/8/8/8/8/1p5p/4K2R b - - 0 1",
    # En passant legal / not legal.
    "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
    "8/8/8/8/k1pP3R/8/8/4K3 b - d3 0 1",  # ep capture would expose king
    # Fifty-move claim at 99 / terminal at 100.
    "7k/8/6K1/8/8/8/8/R7 w - - 99 80",
    "7k/8/6K1/8/8/8/8/R7 w - - 100 80",
    # Mate / stalemate / insufficient.
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "8/8/4k3/8/8/3NK3/8/8 w - - 0 1",
    "8/8/4k3/8/8/3BK3/8/4b3 w - - 0 1",  # KB vs KB opposite-color bishops
    "8/2b5/4k3/8/8/3BK3/8/8 w - - 0 1",  # KB vs KB same-color bishops
    "8/8/4k3/8/8/3NK3/8/3n4 w - - 0 1",  # KN vs KN
    # Double check: king moves only.
    "4k3/8/8/8/8/8/3q4/4K2R w K - 0 1",
    # Pinned pieces / discovered check evasions.
    "4k3/8/8/8/1b6/8/3P4/4K3 w - - 0 1",
]

SEQUENCES = [
    # Threefold claim fires one ply before third occurrence (ply 7).
    ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"],
    # Actual third occurrence (ply 8).
    ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"],
    # Two occurrences only, no claim yet (ply 4: next move Nf3 reaches
    # position seen once... check via Python).
    ["g1f3", "g8f6", "f3g1", "f6g8"],
    # Irreversible pawn move resets segment.
    ["e2e4", "g8f6", "g1f3", "f6g8", "f3g1", "g8f6", "g1f3", "f6g8", "f3g1"],
    # Castling rights lost by king move: positions with rights differ.
    ["e2e4", "e7e5", "e1e2", "e8e7", "e2e1", "e7e8", "e1e2", "e8e7", "e2e1", "e7e8"],
    # Rook shuffle repetition with castling rights intact.
    ["h2h4", "h7h5", "h1h3", "h8h6", "h3h1", "h6h8", "h1h3", "h8h6", "h3h1"],
    # Fool's mate.
    ["f2f3", "e7e5", "g2g4", "d8h4"],
    # En passant in history.
    ["e2e4", "a7a6", "e4e5", "d7d5", "e5d6", "c7d6"],
]


def outcome_json(board):
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    result = 0.0 if outcome.winner is None else (1.0 if outcome.winner == chess.WHITE else -1.0)
    return {"termination": str(outcome.termination), "result": result}


def main():
    rng = random.Random(20261221)
    fens = list(HAND_FENS)
    while len(fens) < len(HAND_FENS) + 120:
        board = chess.Board()
        for _ in range(rng.randrange(0, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        fens.append(board.fen(en_passant="fen"))

    positions = []
    for fen in fens:
        board = chess.Board(fen)
        positions.append({
            "fen": fen,
            "ordered_moves": [m.uci() for m in board.legal_moves],
            "outcome": outcome_json(board),
            "halfmove": board.halfmove_clock,
        })

    sequences = []
    for seq in SEQUENCES:
        board = chess.Board()
        for uci in seq:
            board.push_uci(uci)
        sequences.append({
            "moves": seq,
            "fen": board.fen(en_passant="fen"),
            "outcome": outcome_json(board),
            "is_repetition_3": board.is_repetition(3),
        })

    out = Path("rust-engine/tests/fixtures/order_vectors.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"positions": positions, "sequences": sequences}))
    print(f"wrote {out}: {len(positions)} positions, {len(sequences)} sequences")
    for s in sequences:
        print(s["moves"][-1], len(s["moves"]), s["outcome"], "rep3", s["is_repetition_3"])


if __name__ == "__main__":
    main()
