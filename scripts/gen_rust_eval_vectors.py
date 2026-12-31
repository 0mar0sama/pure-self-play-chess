"""Generate priors/value equivalence vectors: PyTorch checkpoint-013000
on random positions, for comparison against Rust tract ONNX inference.

Usage: .venv/bin/python scripts/gen_rust_eval_vectors.py
Writes rust-engine/tests/fixtures/eval_vectors.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, "src")
import chess

from azchess.mcts import NeuralEvaluator
from azchess.train import load_checkpoint

CKPT = "checkpoints/grown4x64-pilot/checkpoint-013000.pt"


def main():
    model, meta = load_checkpoint(CKPT)
    model.eval()
    evaluator = NeuralEvaluator(model, device="cpu")
    rng = random.Random(4242)
    boards = [chess.Board()]
    while len(boards) < 65:
        board = chess.Board()
        for _ in range(rng.randrange(0, 80)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if list(board.legal_moves):
            boards.append(board)

    results = evaluator.evaluate_batch(boards)
    positions = []
    for board, (priors, value) in zip(boards, results):
        positions.append({
            "fen": board.fen(en_passant="fen"),  # raw ep square: encode_board uses it
            "value": value,
            "priors": {move.uci(): p for move, p in priors.items()},
        })
    out = Path("rust-engine/tests/fixtures/eval_vectors.json")
    out.write_text(json.dumps({"checkpoint": CKPT, "positions": positions}))
    print(f"wrote {out}: {len(positions)} positions, games_played={meta.get('games_played')}")
    print("start value", positions[0]["value"],
          "top", max(positions[0]["priors"].items(), key=lambda kv: kv[1]))


if __name__ == "__main__":
    main()
