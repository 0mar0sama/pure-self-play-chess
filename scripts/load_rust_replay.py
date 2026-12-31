"""Load Rust self-play examples into the Python replay buffer.

Rust writes the exact ReplayBuffer.save .npz format, so loading is just
ReplayBuffer.load. This script proves the round-trip: load a Rust .npz,
merge into an existing replay buffer (optional), and run one real
train_step on checkpoint-013000.

Usage:
  .venv/bin/python scripts/load_rust_replay.py rust_games.npz \
      [--into checkpoints/grown4x64-pilot/replay-buffer.npz] \
      [--checkpoint checkpoints/grown4x64-pilot/checkpoint-013000.pt] \
      [--capacity 200000] [--save-merged merged.npz]

Without --save-merged nothing on disk is modified.
"""
import argparse
import random
import sys

sys.path.insert(0, "src")
import torch

from azchess.replay import ReplayBuffer
from azchess.train import load_checkpoint, train_step


def load_rust_examples(path: str, capacity: int = 200_000) -> ReplayBuffer:
    """Rust .npz -> ReplayBuffer, with sanity checks on every example."""
    buffer = ReplayBuffer.load(path, capacity=capacity)
    for ex in buffer.examples:
        assert ex.planes.shape in ((18, 8, 8), (20, 8, 8)), ex.planes.shape
        assert len(ex.policy_indices) == len(ex.policy_probabilities) > 0
        assert ex.policy_indices.min() >= 0 and ex.policy_indices.max() < 4672
        total = float(ex.policy_probabilities.sum())
        assert abs(total - 1.0) < 1e-4, total
        assert ex.result in (-1.0, 0.0, 1.0), ex.result
    return buffer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rust_npz")
    ap.add_argument("--into", default=None, help="existing replay .npz to merge into")
    ap.add_argument("--checkpoint", default="checkpoints/grown4x64-pilot/checkpoint-013000.pt")
    ap.add_argument("--capacity", type=int, default=200_000)
    ap.add_argument("--save-merged", default=None)
    args = ap.parse_args()

    rust = load_rust_examples(args.rust_npz, capacity=args.capacity)
    print(f"rust examples loaded: {len(rust)}")

    if args.into:
        buffer = ReplayBuffer.load(args.into, capacity=args.capacity)
        before = len(buffer)
        buffer.extend(rust.examples)
        print(f"merged into {args.into}: {before} -> {len(buffer)} (capacity {args.capacity})")
    else:
        buffer = rust

    if args.save_merged:
        buffer.save(args.save_merged)
        print(f"saved merged buffer -> {args.save_merged}")

    model, meta = load_checkpoint(args.checkpoint)
    config = model.config
    config.batch_size = 512
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=1e-4)
    metrics = train_step(model, optimizer, buffer, config, rng=random.Random(0))
    print(f"train_step OK on {args.checkpoint} (games_played={meta.get('games_played')}): {metrics}")


if __name__ == "__main__":
    main()
