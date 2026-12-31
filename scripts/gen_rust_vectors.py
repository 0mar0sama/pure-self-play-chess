"""Generate Rust equivalence vectors from Python encoding (source of truth)."""
import json, random, sys
sys.path.insert(0, "src")
import chess
from azchess.encoding import encode_board, legal_move_indices

FENS = [
 chess.STARTING_FEN,
 "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 5 10",
 "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 5 10",
 "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
 "rnbqkbnr/pppp1ppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
 "8/P7/8/8/8/8/k6K/8 w - - 0 1",
 "1r6/P7/8/8/8/8/k6K/8 w - - 0 1",
 "8/8/8/8/8/8/Kp5k/8 b - - 99 1",
 "8/8/8/8/8/8/K1p4k/8 b - - 100 1",
 "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1",
 "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
 "8/2P5/8/8/8/8/k6K/8 b - - 0 1",
]
rng = random.Random(20261221)
boards = [chess.Board(f) for f in FENS]
for _ in range(60):
    b = chess.Board()
    for _ in range(rng.randrange(0, 80)):
        moves = list(b.legal_moves)
        if not moves: break
        b.push(rng.choice(moves))
    boards.append(b)
out=[]
for b in boards:
    # Encode the FEN round-trip board: Rust receives only the FEN,
    # so repetition planes must reflect no-history (count 1), not
    # the random playout history that produced the position.
    planes = encode_board(chess.Board(b.fen(en_passant="fen")))
    idx = legal_move_indices(b)
    out.append({
      "fen": b.fen(en_passant="fen"),
      "planes": [round(float(x),6) for x in planes.flatten()],
      "moves": sorted([m.uci(), int(i)] for m,i in idx.items()),
    })
path="rust-engine/tests/fixtures/vectors.json"
json.dump(out, open(path,"w"))
print(len(out), "positions ->", path)
