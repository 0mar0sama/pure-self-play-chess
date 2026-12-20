"""Run tiny parallel pure self-play games and one training step."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from azchess.config import Config
from azchess.mcts import NeuralEvaluator
from azchess.model import PolicyValueNetwork
from azchess.parallel import ParallelSelfPlay
from azchess.replay import ReplayBuffer
from azchess.train import train_step


def main() -> None:
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    config = Config(
        residual_blocks=1,
        filters=16,
        simulations=2,
        max_plies=20,
        batch_size=8,
        temperature_plies=10,
    )
    model = PolicyValueNetwork(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    evaluator = NeuralEvaluator(model)
    games = ParallelSelfPlay(evaluator, config, rng=rng).play_games(
        games=4, parallel_games=2
    )
    replay = ReplayBuffer(capacity=1_000)
    for game in games:
        replay.extend(game.examples)
    metrics = train_step(model, optimizer, replay, config, rng=rng)

    print(f"games={len(games)}")
    print(f"plies={[game.plies for game in games]}")
    print(f"results={[game.result for game in games]}")
    print(f"examples={len(replay)}")
    print(f"parameters={model.parameter_count()}")
    print(f"loss={metrics['loss']:.4f}")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
