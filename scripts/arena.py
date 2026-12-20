"""Arena: play two checkpoints against each other.

Alternating colors, a few random opening plies for diversity, greedy move
selection after MCTS. This is the protocol used for the results in
docs/RESULTS.md (20 games, 24 simulations/move, 8 random opening plies).

Example:
    python scripts/arena.py --challenger checkpoints/checkpoint-002400.pt \
        --champion checkpoints/generation-0001.pt --games 20 --sims 24
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess

from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", required=True, help="challenger checkpoint .pt")
    parser.add_argument("--champion", required=True, help="champion checkpoint .pt")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--sims", type=int, default=24, help="MCTS simulations per move")
    parser.add_argument("--opening-plies", type=int, default=8,
                        help="random opening plies before engine play")
    parser.add_argument("--max-plies", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    challenger_model, challenger_ckpt = load_checkpoint(args.challenger, device=args.device)
    champion_model, champion_ckpt = load_checkpoint(args.champion, device=args.device)
    print(
        f"challenger games_played={challenger_ckpt.get('games_played')} "
        f"champion games_played={champion_ckpt.get('games_played')}",
        flush=True,
    )

    config = Config(**challenger_ckpt["config"])
    config.evaluation_simulations = args.sims
    config.max_plies = args.max_plies
    evaluators = {
        "challenger": NeuralEvaluator(challenger_model, device=args.device),
        "champion": NeuralEvaluator(champion_model, device=args.device),
    }

    rng = random.Random(args.seed)
    wins = draws = losses = 0
    start = time.time()
    for game in range(args.games):
        challenger_white = game % 2 == 0
        board = chess.Board()
        for _ in range(args.opening_plies):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))

        players = {
            chess.WHITE: MCTS(
                evaluators["challenger" if challenger_white else "champion"],
                config, rng=rng,
            ),
            chess.BLACK: MCTS(
                evaluators["champion" if challenger_white else "challenger"],
                config, rng=rng,
            ),
        }
        while not board.is_game_over(claim_draw=False) and board.ply() < args.max_plies:
            probabilities = players[board.turn].search(
                board, simulations=args.sims, add_root_noise=False
            )
            if not probabilities:
                break
            board.push(max(probabilities, key=probabilities.get))

        outcome = board.outcome(claim_draw=False)
        if outcome is None or outcome.winner is None:
            draws += 1
            result = "draw"
        elif (outcome.winner == chess.WHITE) == challenger_white:
            wins += 1
            result = "challenger win"
        else:
            losses += 1
            result = "champion win"
        print(
            f"game {game + 1}/{args.games}: {result} "
            f"plies={board.ply()} W{wins} D{draws} L{losses}",
            flush=True,
        )

    score = (wins + 0.5 * draws) / args.games
    print(
        f"FINAL challenger W{wins} D{draws} L{losses} "
        f"score={score:.1%} elapsed={time.time() - start:.0f}s"
    )


if __name__ == "__main__":
    main()
