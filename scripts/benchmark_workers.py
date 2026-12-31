"""Benchmark self-play speed: single process vs multiprocessing workers.

Loads a checkpoint, plays the same-size chunk of self-play games with each
worker count (v4 settings by default), and reports wall time. Benchmark
games are discarded - no checkpoint or replay is touched.

Example:
    python scripts/benchmark_workers.py \
        --checkpoint checkpoints/checkpoint-004000.pt --workers 1 4
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.mcts import NeuralEvaluator
from azchess.multiprocess import play_games_multiprocess
from azchess.parallel import ParallelSelfPlay
from azchess.train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=25)
    parser.add_argument("--parallel-games", type=int, default=25)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    model, checkpoint = load_checkpoint(args.checkpoint, device="cpu")
    config = model.config
    config.simulations = args.simulations
    config.max_plies = 256
    config.temperature = 1.0
    config.temperature_plies = 30
    config.dirichlet_alpha = 0.3
    config.dirichlet_fraction = 0.25
    config.random_opening_plies = 0
    config.draw_contempt = 0.0
    print(
        f"BENCH checkpoint games_played={checkpoint.get('games_played')} "
        f"games={args.games} parallel={args.parallel_games} sims={args.simulations}",
        flush=True,
    )

    baseline = None
    for workers in args.workers:
        started = time.time()
        if workers > 1:
            played = play_games_multiprocess(
                model,
                config,
                games=args.games,
                parallel_games=args.parallel_games,
                workers=workers,
                rng=random.Random(args.seed),
                show_progress=True,
            )
        else:
            evaluator = NeuralEvaluator(model, device="cpu")
            played = ParallelSelfPlay(
                evaluator, config, rng=random.Random(args.seed), show_progress=True
            ).play_games(args.games, args.parallel_games)
        elapsed = time.time() - started
        decisive = sum(1 for game in played if game.result != 0.0)
        positions = sum(len(game.examples) for game in played)
        if baseline is None:
            baseline = elapsed
        print(
            f"BENCH-RESULT workers={workers} seconds={elapsed:.1f} "
            f"games={len(played)} decisive={decisive} positions={positions} "
            f"speedup_vs_first={baseline / elapsed:.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
