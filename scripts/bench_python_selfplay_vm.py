"""Python self-play benchmark on this VM for Rust comparison.

Same checkpoint (012300), same recipe as train_loop_mp.py (64 sims,
temp 1.0/30, Dirichlet .3/.25, resignation -0.9/5/40, max 256 plies),
single worker, torch 1 thread (like each laptop worker process).

Usage: .venv/bin/python scripts/bench_python_selfplay_vm.py [games] [parallel]
"""
import random
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
import torch

from azchess.config import Config
from azchess.mcts import NeuralEvaluator
from azchess.parallel import ParallelSelfPlay
from azchess.train import load_checkpoint

games = int(sys.argv[1]) if len(sys.argv) > 1 else 8
parallel = int(sys.argv[2]) if len(sys.argv) > 2 else 17

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

model, meta = load_checkpoint("checkpoints/grown4x64-pilot/checkpoint-013000.pt")
model.eval()
config = Config()
config.simulations = 64
config.max_plies = 256
config.temperature = 1.0
config.temperature_plies = 30
config.random_opening_plies = 0
config.draw_contempt = 0.0
config.resign_value = -0.9
config.resign_plies = 5
config.resign_min_ply = 40
config.filters = 64
config.residual_blocks = 4

evaluator = NeuralEvaluator(model, device="cpu")
sp = ParallelSelfPlay(evaluator, config, rng=random.Random(1), show_progress=False)
t0 = time.perf_counter()
results = sp.play_games(games, parallel)
elapsed = time.perf_counter() - t0
examples = sum(len(g.examples) for g in results)
plies = sum(g.plies for g in results)
print(f"python games={games} parallel={parallel} elapsed={elapsed:.2f}s "
      f"{games/elapsed:.3f} games/s {examples/elapsed:.1f} examples/s "
      f"avg_plies={plies/games:.1f} avg_examples={examples/games:.1f}")
print("terminations", Counter(g.termination for g in results))
print("decisive", sum(1 for g in results if g.result != 0.0), "/", games)
