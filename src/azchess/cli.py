from __future__ import annotations

import argparse
import json
import random

import torch

from .config import Config
from .generation import train_generation
from .model import PolicyValueNetwork
from .replay import ReplayBuffer
from .train import load_checkpoint, refuse_if_recipe_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="azchess")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run one pure self-play generation")
    train.add_argument("--games", type=int, default=8)
    train.add_argument("--parallel-games", type=int, default=8)
    train.add_argument("--simulations", type=int, default=4)
    train.add_argument("--train-steps", type=int, default=2)
    train.add_argument("--max-plies", type=int, default=80)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--temperature", type=float, default=1.0)
    train.add_argument("--temperature-plies", type=int, default=30)
    train.add_argument("--dirichlet-alpha", type=float, default=0.3)
    train.add_argument("--dirichlet-fraction", type=float, default=0.25)
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--random-opening-plies", type=int, default=0)
    train.add_argument("--draw-contempt", type=float, default=0.0)
    train.add_argument("--blocks", type=int, default=2)
    train.add_argument("--filters", type=int, default=32)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train.add_argument("--resume", default=None, help="Checkpoint to resume from")
    train.add_argument("--checkpoint", default="checkpoints/generation-0001.pt")
    train.add_argument("--workers", type=int, default=1, help="Self-play worker processes")
    train.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    train.add_argument("--metrics", default="checkpoints/generation-0001.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command != "train":
        raise ValueError(f"Unknown command {args.command}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    generation = 1
    games_played_before = 0
    if args.resume:
        model, checkpoint = load_checkpoint(args.resume, device=args.device)
        refuse_if_recipe_checkpoint(checkpoint, "azchess.cli train")
        config = model.config
        config.simulations = args.simulations
        config.max_plies = args.max_plies
        config.batch_size = args.batch_size
        config.temperature = args.temperature
        config.temperature_plies = args.temperature_plies
        config.dirichlet_alpha = args.dirichlet_alpha
        config.dirichlet_fraction = args.dirichlet_fraction
        config.learning_rate = args.learning_rate
        config.random_opening_plies = args.random_opening_plies
        config.draw_contempt = args.draw_contempt
        generation = int(checkpoint.get("generation", 0)) + 1
        games_played_before = int(checkpoint.get("games_played", 0))
    else:
        config = Config(
            residual_blocks=args.blocks,
            filters=args.filters,
            simulations=args.simulations,
            max_plies=args.max_plies,
            batch_size=args.batch_size,
            temperature=args.temperature,
            temperature_plies=args.temperature_plies,
            dirichlet_alpha=args.dirichlet_alpha,
            dirichlet_fraction=args.dirichlet_fraction,
            learning_rate=args.learning_rate,
            random_opening_plies=args.random_opening_plies,
            draw_contempt=args.draw_contempt,
        )
        model = PolicyValueNetwork(config)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    if args.resume and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate

    replay = ReplayBuffer(config.replay_capacity)
    metrics = train_generation(
        model,
        optimizer,
        replay,
        config,
        games=args.games,
        parallel_games=args.parallel_games,
        train_steps=args.train_steps,
        generation=generation,
        games_played_before=games_played_before,
        checkpoint_path=args.checkpoint,
        metrics_path=args.metrics,
        device=args.device,
        rng=rng,
        show_progress=not args.no_progress,
        workers=args.workers,
    )
    print(json.dumps(metrics, indent=2))
    print(f"parameters={model.parameter_count()}")


if __name__ == "__main__":
    main()
