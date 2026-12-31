"""Average weights of several checkpoints into one.

Measurement experiment only.  Raw parameters and buffers are
averaged; the EMA is averaged too when EVERY input carries
``ema_state_dict``.  The old script copied the last checkpoint's
EMA unchanged, so an "averaged" checkpoint silently measured the
unaveraged EMA (measurement defaults to EMA) -- review v3
finding 8.  If any input lacks an EMA, the output carries no EMA
at all (loudly), so measurement falls back to the averaged raw
weights instead of a stale EMA.  Optimizer state is dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from azchess.train import load_checkpoint


def _average_state_dicts(states: list[dict]) -> dict:
    """Elementwise mean; non-float tensors take the rounded mean."""
    keys = set(states[0])
    for state in states[1:]:
        if set(state) != keys:
            raise ValueError(
                "checkpoint state dicts have different keys; "
                "refusing to average different architectures")
    averaged = {}
    for key in states[0]:
        tensors = [state[key] for state in states]
        shape = tensors[0].shape
        if any(t.shape != shape for t in tensors):
            raise ValueError(
                f"tensor {key} shapes differ across checkpoints; "
                "refusing to average different architectures")
        mean = torch.stack([t.float() for t in tensors]).mean(dim=0)
        averaged[key] = mean.to(tensors[0].dtype)
    return averaged


def average_checkpoints(inputs: list[str], out: str) -> dict:
    if len(inputs) < 2:
        raise ValueError("averaging needs at least 2 checkpoints")
    models, checkpoints = [], []
    for path in inputs:
        model, ckpt = load_checkpoint(path, device="cpu")
        models.append(model)
        checkpoints.append(ckpt)

    raw_average = _average_state_dicts(
        [m.state_dict() for m in models])

    emas = [ck.get("ema_state_dict") for ck in checkpoints]
    if all(emas):
        ema_average = _average_state_dicts(emas)
        ema_note = "ema averaged across all inputs"
    else:
        ema_average = None
        ema_note = (
            "EMA dropped: not every input has ema_state_dict, so the "
            "output has no EMA and measurement uses averaged raw "
            "weights (never a stale copied EMA)")
        print(f"WARNING {ema_note}", flush=True)

    payload = dict(checkpoints[-1])
    payload["model_state_dict"] = raw_average
    if ema_average is not None:
        payload["ema_state_dict"] = ema_average
    else:
        payload.pop("ema_state_dict", None)
    payload["optimizer_state_dict"] = None  # stale Adam moments must not resume
    payload["averaged_from"] = list(inputs)
    payload["averaged_games_played"] = [
        ck.get("games_played") for ck in checkpoints]
    payload["ema_averaging"] = ema_note
    torch.save(payload, out)
    print(f"averaged {len(inputs)} checkpoints -> {out} ({ema_note})",
          flush=True)
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    average_checkpoints(args.inputs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
