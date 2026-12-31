from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from .config import Config
from .mcts import NeuralEvaluator
from .model import PolicyValueNetwork
from .multiprocess import play_games_multiprocess
from .parallel import ParallelSelfPlay
from .progress import progress_bar
from .replay import ReplayBuffer
from .train import save_checkpoint, train_step


def train_generation(
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer,
    replay: ReplayBuffer,
    config: Config,
    *,
    games: int,
    parallel_games: int,
    train_steps: int,
    generation: int,
    games_played_before: int,
    checkpoint_path: str | Path,
    metrics_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    rng: random.Random | None = None,
    show_progress: bool = True,
    workers: int = 1,
    worker_pool=None,
) -> dict:
    rng = rng or random.Random()
    started = time.time()
    if worker_pool is not None:
        played_games = worker_pool.play_games(
            model, games=games, parallel_games=parallel_games, rng=rng
        )
    elif workers > 1:
        played_games = play_games_multiprocess(
            model,
            config,
            games=games,
            parallel_games=parallel_games,
            workers=workers,
            rng=rng,
            show_progress=show_progress,
        )
    else:
        evaluator = NeuralEvaluator(model, device=device)
        self_play = ParallelSelfPlay(
            evaluator, config, rng=rng, show_progress=show_progress
        )
        played_games = self_play.play_games(games, parallel_games)

    positions = 0
    decisive = 0
    total_plies = 0
    terminations: dict[str, int] = {}
    for game in played_games:
        replay.extend(game.examples)
        positions += len(game.examples)
        total_plies += game.plies
        if game.result != 0.0:
            decisive += 1
        terminations[game.termination] = terminations.get(game.termination, 0) + 1

    last_metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
    bar = progress_bar(train_steps, desc="Training", unit="step", enabled=show_progress)
    try:
        for _ in range(train_steps):
            last_metrics = train_step(
                model, optimizer, replay, config, device=device, rng=rng
            )
            bar.update(1)
            bar.set_postfix(loss=f"{last_metrics['loss']:.3f}")
    finally:
        bar.close()

    games_played = games_played_before + len(played_games)
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer=optimizer,
        generation=generation,
        games_played=games_played,
    )
    metrics = {
        "generation": generation,
        "games": len(played_games),
        "games_played": games_played,
        "parallel_games": parallel_games,
        "workers": workers,
        "positions": positions,
        "replay_size": len(replay),
        "average_plies": total_plies / len(played_games) if played_games else 0.0,
        "decisive_rate": decisive / len(played_games) if played_games else 0.0,
        "terminations": terminations,
        "train_steps": train_steps,
        "loss": last_metrics["loss"],
        "policy_loss": last_metrics["policy_loss"],
        "value_loss": last_metrics["value_loss"],
        "elapsed_seconds": time.time() - started,
        "checkpoint": str(checkpoint_path),
    }
    if metrics_path is not None:
        metrics_path = Path(metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
