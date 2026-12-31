"""Long training loop: multiprocessing self-play + persistent replay.

Resumes from a checkpoint, then repeats chunks of self-play -> train ->
checkpoint until a target game count. Replay buffer is saved to disk with
every checkpoint and reloaded on restart, so no data is lost between
sessions. Workers stay alive across chunks; fresh weights are broadcast
each chunk. Learning rate decays at fixed game-count milestones.

Example (4000 -> 10000, 100-game chunks, 6 workers):
    python scripts/train_loop_mp.py \
        --resume checkpoints/checkpoint-004000.pt --target-games 10000
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from azchess.generation import train_generation
from azchess.multiprocess import SelfPlayWorkerPool
from azchess.replay import ReplayBuffer
from azchess.train import load_checkpoint, refuse_if_recipe_checkpoint

LR_SCHEDULE = [(9000, 0.0002), (7000, 0.0005), (0, 0.001)]


def learning_rate_for(games_played: int) -> float:
    for threshold, lr in LR_SCHEDULE:
        if games_played >= threshold:
            return lr
    return 0.001


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--target-games", type=int, default=10000)
    parser.add_argument("--chunk-games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--train-steps-per-game", type=int, default=2)
    parser.add_argument("--replay-capacity", type=int, default=200000)
    parser.add_argument("--replay-path", default="checkpoints/replay-buffer.npz")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--random-opening-plies", type=int, default=0)
    parser.add_argument("--draw-contempt", type=float, default=0.0)
    parser.add_argument("--resign-value", type=float, default=0.0,
                        help="negative enables AlphaZero-style resignation")
    parser.add_argument("--lr", type=float, default=None,
                        help="fixed LR override (skips milestone schedule)")
    parser.add_argument("--lr-decay-at", type=int, default=None,
                        help="games count where LR halves from --lr")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model, checkpoint = load_checkpoint(args.resume, device="cpu")
    refuse_if_recipe_checkpoint(checkpoint, "scripts/train_loop_mp.py")
    config = model.config
    config.simulations = args.simulations
    config.max_plies = 256
    config.batch_size = 512
    config.temperature = 1.0
    config.temperature_plies = 30
    config.dirichlet_alpha = 0.3
    config.dirichlet_fraction = 0.25
    config.random_opening_plies = args.random_opening_plies
    config.draw_contempt = args.draw_contempt
    config.resign_value = args.resign_value
    config.replay_capacity = args.replay_capacity

    games_played = int(checkpoint.get("games_played", 0))
    rng = random.Random(args.seed + games_played)  # seed varies per restart point
    print(f"CONFIG c_puct={config.c_puct} weight_decay={config.weight_decay} "
          f"resign_plies={config.resign_plies} resign_min_ply={config.resign_min_ply} "
          f"eval_sims={config.evaluation_simulations} seed={args.seed + games_played}",
          flush=True)
    if args.lr is None:
        print(f"WARNING no --lr given: milestone schedule LR={learning_rate_for(games_played)} "
              f"at {games_played} games (pass --lr to override)", flush=True)
    generation = int(checkpoint.get("generation", 0))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate_for(games_played),
        weight_decay=config.weight_decay,
    )
    if checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    replay_path = Path(args.replay_path)
    if replay_path.exists():
        replay = ReplayBuffer.load(replay_path, capacity=args.replay_capacity)
        print(f"REPLAY-LOADED positions={len(replay)} from {replay_path}", flush=True)
    else:
        replay = ReplayBuffer(capacity=args.replay_capacity)
        print("REPLAY-FRESH positions=0 (no saved buffer found)", flush=True)

    print(
        f"LOOP-START resume_games={games_played} target={args.target_games} "
        f"chunk={args.chunk_games} workers={args.workers} sims={args.simulations} "
        f"opening_plies={config.random_opening_plies} contempt={config.draw_contempt} "
        f"resign={config.resign_value} blocks={config.residual_blocks} filters={config.filters}",
        flush=True,
    )
    checkpoint_dir = Path(args.checkpoint_dir)
    with SelfPlayWorkerPool(config, args.workers, show_progress=True) as pool:
        while games_played < args.target_games:
            chunk = min(args.chunk_games, args.target_games - games_played)
            if args.lr is not None:
                lr = args.lr
                if args.lr_decay_at is not None and games_played >= args.lr_decay_at:
                    lr = args.lr / 2
            else:
                lr = learning_rate_for(games_played)
            config.learning_rate = lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            generation += 1
            started = time.time()
            next_games = games_played + chunk
            metrics = train_generation(
                model,
                optimizer,
                replay,
                config,
                games=chunk,
                parallel_games=chunk,
                train_steps=chunk * args.train_steps_per_game,
                generation=generation,
                games_played_before=games_played,
                checkpoint_path=checkpoint_dir / f"checkpoint-{next_games:06d}.pt",
                metrics_path=checkpoint_dir / f"checkpoint-{next_games:06d}.json",
                device="cpu",
                rng=rng,
                show_progress=True,
                workers=args.workers,
                worker_pool=pool,
            )
            games_played = next_games
            replay.save(replay_path)
            print(
                f"CHUNK-DONE {games_played} decisive={metrics['decisive_rate']:.0%} "
                f"loss={metrics['loss']:.3f} value={metrics['value_loss']:.3f} "
                f"positions={metrics['positions']} replay={len(replay)} "
                f"lr={lr} terminations={metrics.get('terminations', {})} "
                f"seconds={time.time() - started:.0f}",
                flush=True,
            )
    print(f"ALL-DONE {games_played}", flush=True)


if __name__ == "__main__":
    main()
