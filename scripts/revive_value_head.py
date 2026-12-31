"""Revive the inert value-head channels 1..C-1 of a fixed-v2 checkpoint.

OFFLINE PREPARATION ONLY as shipped: this script transforms one
checkpoint file into another.  It does not stop, start, or talk to any
training loop.  Applying it to the live run is a separate, deliberate
step at a chunk boundary (see README.md in this directory).

Background (deep-review-2026-12-23-v2.md, finding F1): the fixed-v2
surgery widened the value head 1 -> 8 channels but zeroed the new
channels at every point of the chain -- ``value_conv`` rows 1-7,
``value_bn`` gamma/beta 1-7, AND the ``value_fc1`` columns reading
them.  That is a double-zero saddle: every gradient into channels
1-7 is exactly 0 forever, so ~26% of the parameters can never learn
and the value function is still the old 1-channel bottleneck.

This transform breaks the saddle while preserving the value (and
policy) function EXACTLY, in both eval and train mode:

- ``value_fc1`` columns for channels 1-7 stay 0.  Whatever the new
  channels compute, it is multiplied by 0, so the value output is
  bit-identical before/after (verified in test_revive_value_head.py).
- ``value_conv`` rows 1-7 are initialised small-random, N(0, 0.05),
  from a deterministic seed.
- ``value_bn`` gamma[1:]=1, beta[1:]=0, running_mean[1:]=0,
  running_var[1:]=1.  The running_var reset is NOT optional: while
  the channels were inert their batch variance was 0, so BN's running
  variance has been decaying toward 0 (x0.9 per training step).  If
  it were left near 0, the first eval-mode forward (ONNX export for
  self-play uses EMA weights in eval mode) would divide the new
  channels' activations by ~sqrt(0+eps) and explode them the moment
  fc1 columns become nonzero.
- The SAME conv init (identical tensor) and BN reset are applied to
  ``ema_state_dict`` when present.  Identical, not independent: EMA
  is an average of the raw trajectory, and its fc1 columns will
  become nonzero by averaging raw fc1 columns that were trained
  against the raw conv channels.  An independently-random EMA conv
  would pair those averaged fc1 columns with channels they were
  never trained with.  Starting both at the same point keeps the
  average meaningful.  (If the checkpoint has no EMA, the training
  loop initialises EMA = raw on resume, which is also consistent.)

Gradient flow after revival (measured in the test script):
step 1, ``value_fc1`` columns 1-7 get nonzero gradient (their inputs,
ReLU(BN(conv(trunk))), are now nonzero), while conv/BN gradients are
still exactly 0 (upstream delta passes through the still-zero fc1
columns).  After one optimizer step the fc1 columns are nonzero, so
from step 2 conv and BN gradients flow too.  The saddle is broken
with a one-step delay, by construction.

Optimizer state -- DECISION: keep by default (``--optimizer keep``).
Shapes are unchanged, and the revived slices have provably-zero Adam
moments (gradient was exactly 0 at every step; this script verifies
the stored moments for those slices are 0 and refuses otherwise), so
keeping the optimizer preserves continuity for the ~74% of parameters
that are trained, at one known cost: Adam's bias correction uses the
per-tensor step count, which is large, while the revived slices'
moments start from 0.  Their first nonzero-gradient update is
therefore ~3.2x lr*sign(g) instead of 1x, peaking around ~6.5x near
step 10 if the gradient sign is consistent, decaying to ~1.3x by
step ~1000 (standard Adam arithmetic: (1-0.9^k)/sqrt(1-0.999^k)).
That is a faster-than-nominal wake-up for the new capacity only.
The alternative, ``--optimizer drop`` (fresh optimizer on resume),
gives the revived slices a nominal 1x wake-up but discards every
moment in the network: the whole trained net takes sign-like
lr-sized steps until moments rebuild, a second discontinuity on top
of the restart itself.  Keep is the smaller, better-understood
perturbation; drop remains available if Omar prefers it.  Note the
per-tensor step count cannot be reset for the revived slices alone:
``value_fc1``/``value_conv``/``value_bn`` tensors also contain the
trained channel 0, whose moments must not be touched.

Safety:
- Refuses to run unless channels 1..C-1 are exactly inert (conv,
  BN gamma, BN beta, fc1 columns all exactly 0) in BOTH the raw and
  EMA state dicts -- i.e. it refuses an already-revived or otherwise
  unexpected checkpoint.  running_mean/running_var are exempt from
  the inert check (they decay while inert; that decay is the thing
  being reset) but their before-values are printed.
- Refuses if stored Adam moments for the revived slices are nonzero,
  or if the optimizer param mapping cannot be verified against
  ``make_optimizer``'s grouping (decay group, then no-decay group).
- ``config``, ``games_played``, ``generation``, ``recipe`` and every
  other payload field are preserved exactly; a
  ``value_head_revival`` metadata dict is added.  The recipe is
  deliberately NOT changed: the recipe is the same, only the dead
  init is repaired, and the loop's recipe guard must pass unchanged.
- Atomic write (unique tmp in the output directory, fsync,
  os.replace).  Refuses to overwrite the input, and refuses to
  overwrite an existing output unless ``--force``.
- Deterministic: same input + same seed/std => identical tensors.

Standalone: depends only on torch, not on the azchess package, so it
can be copied to the laptop and run with the training venv.

Example:
    python revive_value_head.py \
        --in  checkpoints/grown4x64-fixed-v2/checkpoint-060400.pt \
        --out checkpoints/grown4x64-fixed-v2/checkpoint-060400-revived.pt
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import uuid
from pathlib import Path

import torch

DEFAULT_SEED = 20261223
DEFAULT_STD = 0.05

VALUE_KEYS = (
    "value_conv.weight",
    "value_bn.weight",
    "value_bn.bias",
    "value_bn.running_mean",
    "value_bn.running_var",
    "value_fc1.weight",
)


class Refusal(SystemExit):
    """Checkpoint is not in the expected inert state; do not transform."""


def _max_abs(tensor: torch.Tensor) -> float:
    return float(tensor.detach().abs().max()) if tensor.numel() else 0.0


def check_inert(state: dict, label: str) -> dict:
    """Verify channels 1..C-1 are exactly inert; return shape info.

    Raises Refusal with the offending slice named if anything is
    nonzero -- an already-revived checkpoint, a partially trained
    head, or a different architecture than expected.
    """
    missing = [k for k in VALUE_KEYS if k not in state]
    if missing:
        raise Refusal(f"{label}: missing value-head keys {missing}; refusing")
    conv = state["value_conv.weight"]
    if conv.ndim != 4 or conv.shape[2:] != (1, 1):
        raise Refusal(f"{label}: value_conv.weight shape {tuple(conv.shape)} "
                      "is not (C, filters, 1, 1); refusing")
    channels, filters = int(conv.shape[0]), int(conv.shape[1])
    if channels < 2:
        raise Refusal(f"{label}: value_channels={channels}, nothing to "
                      "revive (pre-surgery checkpoint?); refusing")
    fc1 = state["value_fc1.weight"]
    if fc1.ndim != 2 or fc1.shape[1] != channels * 64:
        raise Refusal(f"{label}: value_fc1.weight shape {tuple(fc1.shape)} "
                      f"!= (hidden, {channels}*64); refusing")
    for key in ("value_bn.weight", "value_bn.bias",
                "value_bn.running_mean", "value_bn.running_var"):
        if state[key].shape != (channels,):
            raise Refusal(f"{label}: {key} shape {tuple(state[key].shape)} "
                          f"!= ({channels},); refusing")
    if _max_abs(conv[0]) == 0.0:
        raise Refusal(f"{label}: value_conv channel 0 is all zero; this is "
                      "not the trained fixed-v2 head expected; refusing")

    offenders = []
    if _max_abs(conv[1:]) != 0.0:
        offenders.append(f"value_conv.weight[1:] max|.|={_max_abs(conv[1:]):.3g}")
    for key in ("value_bn.weight", "value_bn.bias"):
        if _max_abs(state[key][1:]) != 0.0:
            offenders.append(f"{key}[1:] max|.|={_max_abs(state[key][1:]):.3g}")
    fc1_dead = fc1[:, 64:]
    if _max_abs(fc1_dead) != 0.0:
        offenders.append(f"value_fc1.weight[:,64:] max|.|={_max_abs(fc1_dead):.3g}")
    if offenders:
        raise Refusal(
            f"{label}: channels 1-{channels - 1} are NOT inert "
            f"({'; '.join(offenders)}). Already revived, or unexpected "
            "checkpoint; refusing to transform.")
    return {
        "channels": channels,
        "filters": filters,
        "running_mean_dead": state["value_bn.running_mean"][1:].tolist(),
        "running_var_dead": state["value_bn.running_var"][1:].tolist(),
    }


def revive_state_dict(state: dict, conv_init: torch.Tensor) -> None:
    """Apply the revival in place to one state dict (raw or EMA).

    ``conv_init`` is the (C-1, filters, 1, 1) small-random tensor;
    the caller passes the identical tensor for raw and EMA.
    value_fc1 is deliberately untouched: its dead columns stay 0,
    which is what makes the value function exactly preserved.
    """
    with torch.no_grad():
        conv = state["value_conv.weight"]
        conv[1:] = conv_init.to(dtype=conv.dtype)
        state["value_bn.weight"][1:] = 1.0    # gamma
        state["value_bn.bias"][1:] = 0.0      # beta
        state["value_bn.running_mean"][1:] = 0.0
        # Reset, do not keep: decayed toward 0 while inert (see docstring).
        state["value_bn.running_var"][1:] = 1.0


def _optimizer_param_order(state: dict) -> list[str]:
    """Parameter names in optimizer order, replicating make_optimizer.

    make_optimizer (azchess/train.py) iterates named_parameters(),
    splits into [decay: ndim>1 and not *.bias, no_decay: the rest],
    and AdamW assigns state indices in group order.  named_parameters
    order matches state_dict order for parameters (buffers --
    running_mean/var, num_batches_tracked -- are the only non-param
    entries and never end in .weight/.bias).  The caller verifies
    group sizes and moment shapes against the stored optimizer, so a
    mismatch refuses instead of guessing.
    """
    params = [k for k in state if k.endswith((".weight", ".bias"))]
    decay = [k for k in params
             if state[k].ndim > 1 and not k.endswith(".bias")]
    no_decay = [k for k in params if k not in set(decay)]
    return decay + no_decay, len(decay)


def check_optimizer_moments(payload: dict, state: dict, channels: int) -> dict:
    """Verify stored Adam moments for revived slices are exactly 0.

    Returns a small report.  Raises Refusal if the mapping cannot be
    verified or any revived-slice moment is nonzero (which would mean
    the channels were not inert during training, contradicting the
    weights).  An absent/empty optimizer state is fine.
    """
    opt = payload.get("optimizer_state_dict")
    if not opt:
        return {"present": False}
    opt_state = opt.get("state") or {}
    if not opt_state:
        return {"present": True, "steps": 0, "note": "no moments stored yet"}
    order, n_decay = _optimizer_param_order(state)
    groups = opt.get("param_groups") or []
    group_sizes = [len(g.get("params", [])) for g in groups]
    if group_sizes != [n_decay, len(order) - n_decay]:
        raise Refusal(
            f"optimizer param_groups sizes {group_sizes} do not match "
            f"make_optimizer grouping [{n_decay}, {len(order) - n_decay}]; "
            "cannot verify moment mapping. Refusing -- rerun with "
            "--optimizer drop if dropping is intended.")
    index = {name: i for i, name in enumerate(order)}
    slices = {
        "value_conv.weight": lambda t: t[1:],
        "value_bn.weight": lambda t: t[1:],
        "value_bn.bias": lambda t: t[1:],
        "value_fc1.weight": lambda t: t[:, 64:],
    }
    steps = []
    for name, take in slices.items():
        entry = opt_state.get(index[name])
        if entry is None:
            continue
        if "step" in entry:
            step = entry["step"]
            steps.append(float(step) if not torch.is_tensor(step)
                         else float(step.item()))
        for moment in ("exp_avg", "exp_avg_sq"):
            tensor = entry.get(moment)
            if tensor is None:
                continue
            if tensor.shape != state[name].shape:
                raise Refusal(
                    f"optimizer {moment} for {name} has shape "
                    f"{tuple(tensor.shape)} != {tuple(state[name].shape)}; "
                    "refusing")
            worst = _max_abs(take(tensor))
            if worst != 0.0:
                raise Refusal(
                    f"optimizer {moment} for revived slice of {name} is "
                    f"nonzero (max|.|={worst:.3g}); channels were not "
                    "inert during training. Refusing -- investigate, or "
                    "rerun with --optimizer drop if dropping is intended.")
    return {"present": True, "steps": max(steps) if steps else None,
            "revived_moments": "exactly 0 (verified)"}


def revive_checkpoint(payload: dict, seed: int = DEFAULT_SEED,
                      std: float = DEFAULT_STD,
                      optimizer: str = "keep") -> tuple[dict, dict]:
    """Return (revived payload copy, report).  Input is not mutated."""
    if optimizer not in ("keep", "drop"):
        raise ValueError(f"optimizer must be keep|drop, got {optimizer!r}")
    if "value_head_revival" in payload:
        raise Refusal("checkpoint already carries value_head_revival "
                      "metadata; refusing to revive twice")
    if "model_state_dict" not in payload:
        raise Refusal("checkpoint has no model_state_dict; refusing")

    raw_info = check_inert(payload["model_state_dict"], "model_state_dict")
    channels, filters = raw_info["channels"], raw_info["filters"]
    ema = payload.get("ema_state_dict")
    ema_info = check_inert(ema, "ema_state_dict") if ema else None
    if ema_info and (ema_info["channels"], ema_info["filters"]) != (channels, filters):
        raise Refusal("EMA value-head shape differs from raw; refusing")

    opt_report = (check_optimizer_moments(payload, payload["model_state_dict"],
                                          channels)
                  if optimizer == "keep" else {"present": bool(
                      payload.get("optimizer_state_dict")), "dropped": True})

    generator = torch.Generator().manual_seed(seed)
    conv_init = torch.randn(channels - 1, filters, 1, 1,
                            generator=generator) * std

    out = copy.deepcopy(payload)
    revive_state_dict(out["model_state_dict"], conv_init)
    if out.get("ema_state_dict"):
        # Identical init tensor as raw -- see module docstring.
        revive_state_dict(out["ema_state_dict"], conv_init)
    if optimizer == "drop":
        out["optimizer_state_dict"] = None
    out["value_head_revival"] = {
        "finding": "deep-review-2026-12-23-v2 F1 (double-zero saddle)",
        "channels_revived": list(range(1, channels)),
        "conv_init": f"N(0,{std}) seed={seed}, identical in raw and EMA",
        "bn": "gamma=1 beta=0 running_mean=0 running_var=1 (reset)",
        "fc1_columns": "left at 0; value function exactly preserved",
        "optimizer": optimizer,
        "games_played_at_revival": payload.get("games_played"),
    }
    report = {
        "channels": channels,
        "filters": filters,
        "games_played": payload.get("games_played"),
        "ema_present": bool(ema),
        "raw_running_var_dead_before": raw_info["running_var_dead"],
        "ema_running_var_dead_before": (ema_info["running_var_dead"]
                                        if ema_info else None),
        "conv_init_norms": [float(conv_init[i].norm())
                            for i in range(channels - 1)],
        "optimizer": opt_report,
    }
    return out, report


def atomic_save(payload: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(
        f"{out_path.stem}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        f"{out_path.suffix}")
    try:
        with open(tmp, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--std", type=float, default=DEFAULT_STD)
    parser.add_argument("--optimizer", choices=("keep", "drop"),
                        default="keep",
                        help="keep (default): preserve Adam moments; "
                             "revived slices verified zero-moment. "
                             "drop: fresh optimizer on resume.")
    parser.add_argument("--force", action="store_true",
                        help="overwrite --out if it exists (never the input)")
    args = parser.parse_args(argv)

    in_path, out_path = Path(args.input), Path(args.out)
    if in_path.resolve() == out_path.resolve():
        raise Refusal("--out must differ from --in; the original "
                      "checkpoint is never overwritten")
    if out_path.exists() and not args.force:
        raise Refusal(f"--out {out_path} already exists; pass --force "
                      "to overwrite it")
    if args.std <= 0:
        raise Refusal(f"--std must be > 0, got {args.std}")

    payload = torch.load(in_path, map_location="cpu", weights_only=False)
    revived, report = revive_checkpoint(payload, seed=args.seed,
                                        std=args.std,
                                        optimizer=args.optimizer)
    atomic_save(revived, out_path)

    print(f"REVIVED {in_path} -> {out_path}")
    print(f"  games_played={report['games_played']} "
          f"value_channels={report['channels']} filters={report['filters']} "
          f"ema={'present, revived identically' if report['ema_present'] else 'absent (loop inits EMA=raw)'}")
    print(f"  conv rows 1-{report['channels'] - 1} ~ N(0,{args.std}) "
          f"seed={args.seed}, norms="
          f"{[round(n, 4) for n in report['conv_init_norms']]}")
    print(f"  BN gamma=1 beta=0 running_mean=0 running_var reset to 1 "
          f"(raw before: {[round(v, 6) for v in report['raw_running_var_dead_before']]}"
          + (f"; EMA before: {[round(v, 6) for v in report['ema_running_var_dead_before']]}"
             if report["ema_running_var_dead_before"] is not None else "")
          + ")")
    print("  value_fc1 untouched (dead columns stay 0): value and policy "
          "functions exactly preserved")
    print(f"  optimizer: {args.optimizer} {report['optimizer']}")
    print("  config/games_played/generation/recipe preserved exactly; "
          "value_head_revival metadata added")
    return 0


if __name__ == "__main__":
    sys.exit(main())
