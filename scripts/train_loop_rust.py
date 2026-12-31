"""Rust self-play + Python training loop (fixed-v6 recipe, hardened).

Fixed-v6 (2026-12-24 review v4, Omar: "ok fix perfectly"; slices
A+B integrated, this loop is the integration seam): recipe
version emitted is "fixed-v6", defaults point at
checkpoints/grown4x64-fixed-v6.  Cohort-age recency (was
per-example rank), EMA BatchNorm buffers copied from raw (was
averaged), mirror augmentation covers castling positions
(own castling target mass dropped + renormalized), every
terminal + the resign root recorded value-only, pool-side
root_q invalid (and masked in replay sampling), fresh-root FPU
anchored at the expansion value, forced-playout quota ranked
by clean base priors (was Dirichlet-noised).  Each is a guarded
recipe key (RECIPE_V6_KEYS).  Resuming the fixed-v5 78,200
checkpoint is the one deliberate seam: a stored fixed-v5 recipe
that differs ONLY by version + the new v6 keys (plus allowlisted
pool identity / schedule lr) is accepted with a loud
RECIPE-SEAM log; any other mismatch still refuses unless
--allow-recipe-change.  Replay save is stored (uncompressed)
npz; delta/forced SUMMARY instrumentation lands top-level in
chunk metrics.

Fixed-v5 (2026-12-23 review v3; integrated -- value-head revival,
claim-semantics repetition handling with plane 19 repurposed as
the claimable-draw indicator, and the matching Rust
CLI/SUMMARY_JSON fields): recipe version emitted is
"fixed-v5" (superseded by fixed-v6 above; v5 defaults pointed
at checkpoints/grown4x64-fixed-v5),
value_loss_weight 1.0 (was 2.0; WDL weight 2 amplified outcome
label noise, finding 3), resignation -0.95 sustained 8 own moves
(was -0.9 x 5; 16% false-positive resigns in calibration games).
ALL of temperature / resign / max_plies / forced-playouts (on AND
off) / plane19 semantics are sent to the Rust binary explicitly
and cross-checked in SUMMARY_JSON; a binary without SUMMARY_JSON
(or without the v5 fields) is refused, never legacy-accepted.
Resuming a fixed-v4 checkpoint under v6 defaults refuses on
recipe mismatch unless --allow-recipe-change is passed
deliberately (only the fixed-v5 -> fixed-v6 seam is allowlisted,
see above).

Fixed-v4 surgery bundle (2026-12-23, Omar approved; deep review
F4/F5/F9/F10/F11): 20 input planes, WDL value head, pool-side
positions recorded value-only (policy_weight 0), pool fraction
0.15 with lag-3000 opponent tracking across branch dirs, pool side
exempt from resigning, root Q stored per example, flock lockfile,
SIGTERM kills the Rust child.


Per chunk: export EMA weights to ONNX -> Rust binary plays chunk games
(128 sims default, batched ort, forced playouts budget 12 / uniform
floor 4, c_puct 0.8, FPU reduction 0.2, Dirichlet fraction 0.1,
temperature 20 plies, 10% no-resign calibration games, optional
opponent-pool model for 15% of games) -> validate + merge examples
into persistent replay -> train raw weights (EMA updated after every
training step, decay 0.999/step) -> atomic checkpoint-XXXXXX.pt/.json
+ replay save + replay meta sidecar. CHUNK-DONE log format matches
train_loop_mp.py; the Rust one-line \\r bar is passed through raw.

Hardening (2026-12-23 review, Omar approved "fix all"):
- Full recipe persisted in every checkpoint .pt ("recipe" key) and
  .json ("recipe" key). On resume, if the stored recipe differs from
  the CLI recipe in ANY recipe key except the explicit allowlist
  (pool_checkpoint/pool_games lag switches, and lr ONLY when both
  sides are schedule-sourced and the value matches the schedule),
  the run REFUSES with a diff unless --allow-recipe-change.
  Workers/parallel/evaluator/mode are guarded too (review v3
  finding 5: the old allowlist permitted any --lr, pool swap, or
  throughput change silently).  A stored recipe with missing keys
  (partial surgery recipe) or no recipe at all also refuses unless
  --allow-recipe-change: unguarded keys are a recipe lie waiting to
  happen.  Defaults ARE the fixed-v6 recipe.
- --resume and --target-games are required. Target <= resume
  checkpoint games is an error, not a silent ALL-DONE. (Re-running a
  finished command still works: the resume arg is the branch start,
  the latest checkpoint in --checkpoint-dir is picked up, and
  target == that checkpoint is a legitimate ALL-DONE.)
- Lockfile in the checkpoint dir (O_EXCL, pid+token inside, stale
  dead-pid locks reclaimed loudly), unique tmp names (pid+uuid) for
  ONNX/checkpoint/JSON/replay, fsync before rename, chunk npz deleted
  before the Rust run and verified after (mtime + decisive
  denominator == chunk games + positions match), replay arrays
  validated (finite, policy sums ~0/1, indices in range), Rust child
  in its own process group and killed on exception/KeyboardInterrupt/
  timeout (default 1800s/chunk). A Rust binary rejecting an unknown
  flag fails the run loudly with its output tail -- never silent.
- Opponent pool: --pool-checkpoint exported to ONNX once at start
  (its EMA weights if it has them, else raw), passed as
  --pool-model/--pool-fraction. --pool-lag-games N: at chunk
  boundaries only, if a branch checkpoint at games <= current-N newer
  than the current pool exists, the pool is re-exported from it and
  the switch is logged (POOL-SWITCH).
- EMA: ema = decay*ema + (1-decay)*raw after EVERY training step
  (decay=--ema-decay, default 0.999). Data generation (ONNX export)
  and probes use EMA weights; training updates raw weights. EMA state
  is saved as "ema_state_dict" in every checkpoint and resumed; a
  checkpoint without EMA (old or surgery) initialises EMA = raw,
  logged as EMA-INIT.
- LR schedule (unless --lr explicitly given, recorded as
  lr_source="cli"): 5e-4 while chunk-start games < 70k, 2.5e-4
  < 90k, 1.25e-4 to 100k, then cosine decay to 6e-5 at 200k with
  a 6e-5 floor (fixed-v5 extension, azchess.train.lr_for_games).
- Replay identity: sidecar <replay>.meta.json {games_covered,
  branch, positions}. If it exists and games_covered != resume games,
  refuse unless --allow-replay-mismatch (the crash-between-checkpoint-
  and-replay case). A replay with no meta (pre-hardening) is adopted
  with a loud warning; a fresh replay is a loud warning too.
- Per-chunk instrumentation in the metrics JSON: grad norm, weight
  norm, mate-in-1 (Ra8#) prior + value, start-position value +
  opening top-10 priors, dead-unit fraction of value_fc1 (EMA
  weights, replay-sampled probe batch), the Rust SUMMARY_JSON line
  parsed with json.loads and cross-checked (seed/sims/model/games/
  search constants) into "rust_summary" -- pool W/D/L, no-resign,
  carried-visit fraction, prior-visit KL, winning threefolds --
  sha256 of the Rust binary, and the full recipe. A malformed or
  mismatched SUMMARY_JSON aborts the chunk loudly; the old regex
  parser silently dropped all of it.
- NaN guard: a non-finite loss/gradient aborts the chunk before
  the optimizer step, EMA adoption, and checkpoint save
  (azchess.train.NonFiniteLossError + finite checks here, including
  a raw+EMA tensor scan before saving).

Example (laptop, from repo root; Odoo stop / AC check are the
launcher's job, not this script's). The resume checkpoint is the
fixed-v5 78,200 checkpoint (deliberate RECIPE-SEAM, logged loud);
--checkpoint-dir defaults to the fixed-v6 branch, while
--replay-path must name the v5 replay explicitly or the v6
default starts fresh (loud REPLAY-FRESH warning):
    .venv/bin/python scripts/train_loop_rust.py \
        --resume checkpoints/grown4x64-fixed-v5/checkpoint-078200.pt \
        --target-games 100000 \
        --replay-path checkpoints/grown4x64-fixed-v5/replay-buffer.npz \
        --pool-checkpoint <lag-3000 pool checkpoint .pt> \
        2>&1 | tee -a train-fixed-v6.log
"""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import inspect
import json
import math
import os
import random
import re
import select
import signal
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from azchess.progress import progress_bar
from azchess.replay import ReplayBuffer
from azchess.train import (
    NonFiniteLossError,
    load_checkpoint,
    save_checkpoint,
    train_step,
)

try:  # parallel train.py work may provide the canonical schedule
    from azchess.train import lr_for_games as _train_lr_for_games
except ImportError:  # pragma: no cover - depends on integration state
    _train_lr_for_games = None

ROOT = Path(__file__).resolve().parents[1]
POLICY_SIZE = 4672
MATE_FEN = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"  # Ra8#
# Recipe guard (2026-12-23 deep review F6): EVERY recipe key is
# guarded on resume except this explicit allowlist.  The old guard
# covered only 10 keys, so mirror/EMA/value-weight/no-resign/
# recency/grad-clip/batch/steps changes resumed silently -- the
# exact silent-downgrade class the hardening was meant to kill.
# Allowlisted keys are only the pool-lag switch identity; lr is
# special-cased (schedule-to-schedule).  Everything else -- including
# workers/parallel/evaluator/mode -- is guarded (finding 5).
# Allowlisted differences are still printed loudly on resume.
# --------------------------------------------------------------------------
# FIXED-V6/V5 CONSTANTS (integrated; one contract, several mirrors)
# --------------------------------------------------------------------------
# - RECIPE_VERSION / branch dir: fixed-v6.  surgery_fixed_v5.py
#   pins its historical recipe to fixed-v5 (build_recipe output
#   minus RECIPE_V6_KEYS, version forced back), which the guard
#   accepts only via the deliberate v5 -> v6 seam below.
# - RECIPE_V6_KEYS: the v6 behavior switches, guarded like every
#   other recipe key; a stored fixed-v5 recipe missing exactly
#   these (and differing in nothing else) is the seam.
# - VALUE_LOSS_WEIGHT_DEFAULT 1.0 / ROOT_Q_LAMBDA_DEFAULT 0.25:
#   mirror Config.value_loss_weight / Config.root_q_lambda and
#   azchess.train.VALUE_LOSS_WEIGHT / ROOT_Q_LAMBDA.
# - RESIGN_*: Rust CLI flags --resign-value/--resign-plies/
#   --resign-min-ply and SUMMARY_JSON keys of the same names;
#   SelfPlayConfig::default carries the same values.
# - TEMPERATURE / MAX_PLIES: Rust flags --temperature/--max-plies,
#   SUMMARY_JSON keys temperature/max_plies.
# - PLANE19_SEMANTICS: sent as --plane19-semantics and cross-checked
#   as SUMMARY_JSON plane19_semantics; Rust validate() rejects any
#   other value (plane 19 IS the claimable-draw indicator in both
#   encoders, was repetition count >=3, review v3 finding 2).
RECIPE_VERSION = "fixed-v6"
DEFAULT_CHECKPOINT_DIR = "checkpoints/grown4x64-fixed-v6"
DEFAULT_REPLAY_PATH = DEFAULT_CHECKPOINT_DIR + "/replay-buffer.npz"
VALUE_LOSS_WEIGHT_DEFAULT = 1.0
ROOT_Q_LAMBDA_DEFAULT = 0.25
TEMPERATURE = 1.0
RESIGN_VALUE = -0.95
RESIGN_PLIES = 8
RESIGN_MIN_PLY = 40
MAX_PLIES = 256
PLANE19_SEMANTICS = "claimable_draw_indicator"

#: Fixed-v6 guarded recipe keys (review v4 findings 1/2/3/5/6/7/8).
#: Values are the semantics strings build_recipe emits; changing a
#: value here without changing the behavior (or vice versa) is a
#: recipe lie, so keep them next to the constants they describe.
RECIPE_V6_KEYS = {
    # Finding 1: recency weight by cohort age, not example rank.
    "recency_sampling": "cohort_age",
    # Finding 3: castling positions mirror too; own castling
    # target indices dropped, remaining mass renormalized.
    "mirror_castling": "drop_own_castling_renormalize",
    # Finding 6: every terminal + resign root value-only.
    "terminal_recording": "value_only_terminal_and_resign_root",
    # Finding 7: pool-side root_q invalid at source + masked.
    "pool_root_q_valid": False,
    # Finding 5: fresh-root FPU parent Q = expansion value.
    "fresh_root_fpu_anchor": "expansion_value",
    # Finding 8: forced quota ranked by clean base priors.
    "forced_ranking_priors": "clean_base_priors",
    # Finding 2: EMA BN buffers copied from raw, never averaged.
    "ema_bn_buffers": "copy_raw",
}

#: The one allowlisted version transition (deliberate seam).
RECIPE_SEAM_FROM = "fixed-v5"

# Allowlist (tightened, review v3 finding 5): only the pool-lag
# switch identity may differ on resume.  lr is handled specially in
# check_recipe_compatibility (schedule-to-schedule only); workers /
# parallel / evaluator / mode are guarded recipe keys now.
RECIPE_ALLOWLIST = frozenset({
    "pool_checkpoint", "pool_games",
})


class RecipeMismatch(RuntimeError):
    pass


class ReplayMismatch(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Pure helpers (unit-tested in tests/test_fixed_v2_loop.py)
# --------------------------------------------------------------------------

def lr_for_games_local(games: int) -> float:
    """Fixed-v2 LR schedule by chunk-start games played."""
    if games < 70_000:
        return 5e-4
    if games < 90_000:
        return 2.5e-4
    return 1.25e-4


def effective_lr(games: int, explicit_lr: float | None) -> tuple[float, str]:
    if explicit_lr is not None:
        return explicit_lr, "cli"
    if _train_lr_for_games is not None:
        return float(_train_lr_for_games(games)), "schedule(train.lr_for_games)"
    return lr_for_games_local(games), "schedule(local)"


def validate_args(args) -> list[str]:
    """Range-check the CLI recipe; returns a list of error strings."""
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    check(args.simulations >= 1, f"--simulations must be >= 1, got {args.simulations}")
    check(args.chunk_games >= 1, f"--chunk-games must be >= 1, got {args.chunk_games}")
    check(args.target_games >= 1, f"--target-games must be >= 1, got {args.target_games}")
    check(args.workers >= 1, f"--workers must be >= 1, got {args.workers}")
    check(args.parallel >= 1, f"--parallel must be >= 1, got {args.parallel}")
    check(args.train_steps >= 1, f"--train-steps must be >= 1, got {args.train_steps}")
    check(args.batch_size >= 1, f"--batch-size must be >= 1, got {args.batch_size}")
    check(0 <= args.forced_budget <= args.simulations,
          f"--forced-budget must be in [0, simulations={args.simulations}], "
          f"got {args.forced_budget}")
    check(0 <= args.forced_uniform_floor <= args.forced_budget,
          f"--forced-uniform-floor must be in [0, forced-budget="
          f"{args.forced_budget}], got {args.forced_uniform_floor}")
    check(args.c_puct > 0, f"--c-puct must be > 0, got {args.c_puct}")
    check(0.0 <= args.fpu_reduction <= 2.0,
          f"--fpu-reduction must be in [0, 2], got {args.fpu_reduction}")
    check(args.dirichlet_alpha > 0,
          f"--dirichlet-alpha must be > 0, got {args.dirichlet_alpha}")
    for name in ("dirichlet_fraction", "pool_fraction", "no_resign_fraction"):
        value = getattr(args, name)
        check(0.0 <= value <= 1.0, f"--{name.replace('_', '-')} must be in "
                                   f"[0, 1], got {value}")
    check(args.temperature_plies >= 0,
          f"--temperature-plies must be >= 0, got {args.temperature_plies}")
    temperature = getattr(args, "temperature", TEMPERATURE)
    check(math.isfinite(temperature) and temperature >= 0,
          f"--temperature must be finite and >= 0, got {temperature}")
    resign_value = getattr(args, "resign_value", RESIGN_VALUE)
    check(-1.0 <= resign_value <= 1.0,
          f"--resign-value must be in [-1, 1], got {resign_value}")
    check(getattr(args, "resign_plies", RESIGN_PLIES) >= 1,
          f"--resign-plies must be >= 1, got {getattr(args, 'resign_plies', None)}")
    check(getattr(args, "resign_min_ply", RESIGN_MIN_PLY) >= 0,
          f"--resign-min-ply must be >= 0, got {getattr(args, 'resign_min_ply', None)}")
    check(getattr(args, "max_plies", MAX_PLIES) >= 1,
          f"--max-plies must be >= 1, got {getattr(args, 'max_plies', None)}")
    check(bool(getattr(args, "plane19_semantics", PLANE19_SEMANTICS)),
          "--plane19-semantics must be a non-empty string")
    check(args.lr is None or args.lr > 0, f"--lr must be > 0, got {args.lr}")
    check(0.0 <= args.ema_decay < 1.0,
          f"--ema-decay must be in [0, 1), got {args.ema_decay}")
    check(args.value_loss_weight >= 0,
          f"--value-loss-weight must be >= 0, got {args.value_loss_weight}")
    root_q_lambda = getattr(args, "root_q_lambda", ROOT_Q_LAMBDA_DEFAULT)
    check(math.isfinite(root_q_lambda) and 0.0 <= root_q_lambda <= 1.0,
          f"--root-q-lambda must be in [0, 1], got {root_q_lambda}")
    check(args.grad_clip is None or args.grad_clip > 0,
          f"--grad-clip must be > 0, got {args.grad_clip}")
    check(args.recency_alpha is None or args.recency_alpha >= 0,
          f"--recency-alpha must be >= 0, got {args.recency_alpha}")
    check(args.replay_capacity >= 1,
          f"--replay-capacity must be >= 1, got {args.replay_capacity}")
    check(args.rust_timeout_seconds > 0,
          f"--rust-timeout-seconds must be > 0, got {args.rust_timeout_seconds}")
    check(args.pool_lag_games is None or args.pool_lag_games >= 0,
          f"--pool-lag-games must be >= 0, got {args.pool_lag_games}")
    # --pool-lag-games defaults to the fixed-v4 3000; without a
    # --pool-checkpoint it is simply inert (warned in _run), so
    # omitting the pool cannot be blocked by a defaulted flag.
    if args.value_channels is not None:
        check(args.value_channels >= 1,
              f"--value-channels must be >= 1, got {args.value_channels}")
    return errors


def build_recipe(args, config, pool_checkpoint, pool_games,
                 lr: float, lr_source: str) -> dict:
    """Full recipe dict persisted in checkpoint .pt + .json + metrics."""
    return {
        "recipe_version": RECIPE_VERSION,
        "simulations": args.simulations,
        "forced_playouts": bool(args.forced_playouts),
        "forced_budget": args.forced_budget,
        "forced_uniform_floor": args.forced_uniform_floor,
        "c_puct": args.c_puct,
        "fpu_reduction": args.fpu_reduction,
        "dirichlet_alpha": args.dirichlet_alpha,
        "dirichlet_fraction": args.dirichlet_fraction,
        "temperature": float(getattr(args, "temperature", TEMPERATURE)),
        "temperature_plies": args.temperature_plies,
        "no_resign_fraction": args.no_resign_fraction,
        "resign_value": float(getattr(args, "resign_value", RESIGN_VALUE)),
        "resign_plies": int(getattr(args, "resign_plies", RESIGN_PLIES)),
        "resign_min_ply": int(getattr(args, "resign_min_ply", RESIGN_MIN_PLY)),
        "plane19_semantics": str(
            getattr(args, "plane19_semantics", PLANE19_SEMANTICS)),
        "pool_fraction": args.pool_fraction if pool_checkpoint else 0.0,
        "pool_checkpoint": str(pool_checkpoint) if pool_checkpoint else None,
        "pool_games": pool_games,
        "pool_lag_games": args.pool_lag_games,
        "value_channels": int(getattr(config, "value_channels", 1)),
        "input_planes": int(getattr(config, "input_planes", 20)),
        "wdl_head": bool(getattr(config, "wdl_head", True)),
        "repetition_planes": True,
        "pool_record_value_only": True,
        "pool_resign_exempt": True,
        "root_q_storage": True,
        "value_loss_weight": args.value_loss_weight,
        "root_q_lambda": float(
            getattr(args, "root_q_lambda", ROOT_Q_LAMBDA_DEFAULT)),
        "mirror_augment": bool(args.mirror_augment),
        "recency_alpha": (args.recency_alpha if args.recency_alpha is not None
                          else getattr(config, "recency_alpha", None)),
        "grad_clip": (args.grad_clip if args.grad_clip is not None
                      else getattr(config, "grad_clip", None)),
        "ema_decay": args.ema_decay,
        "lr": lr,
        "lr_source": lr_source,
        "evaluator": args.evaluator,
        "mode": args.mode,
        "workers": args.workers,
        "parallel": args.parallel,
        "chunk_games": args.chunk_games,
        "train_steps": args.train_steps,
        "batch_size": args.batch_size,
        "replay_capacity": args.replay_capacity,
        "max_plies": int(getattr(args, "max_plies", MAX_PLIES)),
        "random_opening_plies": 0,
        "draw_contempt": 0.0,
        **RECIPE_V6_KEYS,
    }


def _values_match(got, want) -> bool:
    """Exact for int/bool/str; tolerant for floats.

    Rust serializes search constants from f32, so 0.8 arrives as
    0.800000011920929 (error ~1.2e-8). Exact/1e-12 comparison
    crashed chunk 60,600 on 2026-12-23. Tolerance 1e-6 still
    refuses any real recipe change (smallest step >> 1e-6).
    Bools are exact and never match ints (bool subclasses int).
    """
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if isinstance(want, float) and isinstance(got, (int, float)):
        return math.isclose(float(got), want, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(got, float) and isinstance(want, (int, float)):
        return math.isclose(got, float(want), rel_tol=1e-6, abs_tol=1e-6)
    return got == want


def recipe_diff(stored: dict, current: dict) -> dict:
    """Guarded differences {key: (stored, current)}.

    Every stored key outside RECIPE_ALLOWLIST is guarded, including
    keys the current code no longer emits (unknown stored keys are
    drift, not decoration).  Keys present in ``current`` but missing
    from ``stored`` (partial surgery recipe) cannot be compared;
    check_recipe_compatibility names them loudly.
    """
    diff = {}
    for key, value in stored.items():
        if key in RECIPE_ALLOWLIST:
            continue
        if not _values_match(value, current.get(key)):
            diff[key] = (value, current.get(key))
    return diff


def recipe_allowlist_diff(stored: dict, current: dict) -> dict:
    """Allowlisted differences {key: (stored, current)} (loud, allowed)."""
    return {
        key: (stored[key], current.get(key))
        for key in sorted(RECIPE_ALLOWLIST)
        if key in stored and not _values_match(stored[key], current.get(key))
    }


def check_recipe_compatibility(stored, current, allow_change: bool,
                               games_played: int | None = None) -> dict:
    """Refuse a silent recipe change on resume. Returns guarded diff.

    Tightened (review v3 finding 5):
    - No stored recipe, or a stored recipe missing current keys,
      refuses unless ``allow_change`` -- unguarded keys must not
      adopt CLI values silently (surgery checkpoints must carry a
      full recipe).
    - lr/lr_source may differ ONLY schedule-to-schedule, and when
      ``games_played`` is known the current lr must equal the
      schedule value for it.  Any explicit --lr change is guarded.
    - workers/parallel/evaluator/mode/pool_fraction are guarded;
      only pool_checkpoint/pool_games (lag switch identity) are
      allowlisted, still printed loudly.
    - Fixed-v6 seam: a stored fixed-v5 recipe whose ONLY guarded
      differences are recipe_version and missing RECIPE_V6_KEYS
      (the 78,200 resume) is accepted with a loud RECIPE-SEAM
      log.  A v5 recipe missing any other key, carrying a wrong
      v6-key value, or differing in any other guarded key still
      refuses; so does every other version transition.
    """
    if not stored:
        message = (
            "no recipe in resume checkpoint (pre-hardening or surgery "
            "without recipe); refusing to adopt the CLI recipe "
            "unguarded -- pass --allow-recipe-change only if this "
            "checkpoint is a deliberate new-branch start")
        if not allow_change:
            raise RecipeMismatch(message)
        print(f"WARNING --allow-recipe-change: {message}", flush=True)
        return {}
    missing = sorted(set(current) - set(stored))
    seam_candidate = (
        stored.get("recipe_version") == RECIPE_SEAM_FROM
        and current.get("recipe_version") == RECIPE_VERSION
        and set(missing) <= set(RECIPE_V6_KEYS))
    if missing and not allow_change and not seam_candidate:
        raise RecipeMismatch(
            f"stored recipe is missing keys {missing} (partial "
            "surgery recipe); those keys would be UNGUARDED and "
            "adopt CLI values silently -- refusing.  Write a full "
            "recipe into the surgery checkpoint or pass "
            "--allow-recipe-change deliberately.")
    if missing and not seam_candidate:
        print(f"WARNING --allow-recipe-change: stored recipe missing "
              f"keys {missing}; adopting CLI values for them",
              flush=True)
    allow_diff = recipe_allowlist_diff(stored, current)
    if allow_diff:
        lines = "\n".join(f"  {k}: checkpoint={v[0]!r} cli={v[1]!r}"
                          for k, v in sorted(allow_diff.items()))
        print("WARNING allowlisted recipe differences on resume "
              f"(allowed, not silent):\n{lines}", flush=True)
    diff = recipe_diff(stored, current)
    # Schedule-to-schedule lr movement is the milestone schedule
    # working as designed, not a recipe change -- but only that.
    lr_keys = {"lr", "lr_source"} & set(diff)
    if lr_keys:
        stored_source = str(stored.get("lr_source", ""))
        current_source = str(current.get("lr_source", ""))
        schedule_ok = (
            stored_source.startswith("schedule")
            and current_source.startswith("schedule"))
        if schedule_ok and games_played is not None:
            schedule_lr, _ = effective_lr(games_played, None)
            schedule_ok = _values_match(current.get("lr"), schedule_lr)
        if schedule_ok:
            for key in lr_keys:
                print(f"WARNING schedule lr change on resume "
                      f"({key}: checkpoint={diff[key][0]!r} "
                      f"cli={diff[key][1]!r}); allowed, not silent",
                      flush=True)
                del diff[key]
    if seam_candidate and set(diff) <= {"recipe_version"}:
        # Deliberate fixed-v5 -> fixed-v6 seam (78,200 resume):
        # version + new v6 keys only.  Loud, never silent; the
        # first v6 checkpoint written carries the full v6 recipe,
        # so this fires once per branch, not per chunk.
        print(f"WARNING RECIPE-SEAM {RECIPE_SEAM_FROM} -> "
              f"{RECIPE_VERSION} at games={games_played}: stored "
              f"recipe differs only by version and new v6 keys "
              f"{sorted(set(RECIPE_V6_KEYS) & set(missing)) or '[]'} "
              f"adopting {RECIPE_V6_KEYS}; cohort recency, EMA BN "
              "copy, mirror-castling, terminal recording, pool "
              "root_q invalid, fresh-root FPU anchor and clean-"
              "prior forced ranking all switch on at this seam",
              flush=True)
        diff = {}
    if diff and not allow_change:
        lines = "\n".join(f"  {k}: checkpoint={v[0]!r} cli={v[1]!r}"
                          for k, v in sorted(diff.items()))
        raise RecipeMismatch(
            "recipe mismatch on resume -- refusing to silently change "
            f"the training recipe:\n{lines}\n"
            "Pass the matching flags, start a new branch, or pass "
            "--allow-recipe-change if this change is deliberate.")
    if diff:
        print(f"WARNING --allow-recipe-change: recipe changing {diff}",
              flush=True)
    return diff


def ensure_finite_metrics(metrics: dict, step: int) -> None:
    """Abort the chunk on a non-finite training metric.

    Called after every train_step and BEFORE the EMA update, so a
    NaN step is never adopted into the EMA or a checkpoint.
    """
    for key in ("loss", "policy_loss", "value_loss", "wdl_loss",
                "grad_norm", "weight_norm"):
        value = metrics.get(key)
        if value is not None and not math.isfinite(float(value)):
            raise NonFiniteLossError(
                f"non-finite {key}={value} at training step {step}; "
                "aborting chunk before EMA adoption / checkpoint "
                "save (resume from the last good checkpoint)")


def assert_finite_state_dicts(raw_state: dict,
                              ema_state: dict | None) -> None:
    """Last line of defence before checkpoint save: no NaN/Inf tensor
    in raw or EMA weights is ever written to disk."""
    for label, state in (("raw", raw_state), ("ema", ema_state)):
        if not state:
            continue
        for key, tensor in state.items():
            if tensor.is_floating_point() and not bool(
                    torch.isfinite(tensor).all()):
                raise NonFiniteLossError(
                    f"non-finite values in {label} weights tensor "
                    f"{key}; refusing to save a poisoned checkpoint")


def unique_tmp_path(path: Path) -> Path:
    """Sibling tmp name unique to this process/invocation."""
    return path.with_name(
        f"{path.stem}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}{path.suffix}")


def fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_replace(tmp: Path, dest: Path) -> None:
    fsync_file(tmp)
    os.replace(tmp, dest)
    fsync_dir(dest.parent)


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    atomic_replace(tmp, path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_binary_sha(path: Path, expected_sha: str | None) -> str | None:
    """Re-verify the Rust binary before every chunk (finding 5).

    The sha was computed once at loop start; a binary rebuilt or
    swapped mid-run would silently change the recipe.  Hashing a
    few tens of MB is <0.1s against a ~250s chunk.  Returns the
    current sha; raises on change/disappearance.
    """
    current = sha256_file(path)
    if expected_sha is not None and current != expected_sha:
        raise RuntimeError(
            f"Rust binary {path} changed during the run "
            f"(sha256 {expected_sha} -> {current}); refusing to "
            "train a chunk with a different binary than the recipe "
            "was recorded under -- restart the loop deliberately")
    return current


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class LoopLock:
    """Atomic flock lockfile in the checkpoint dir (fixed-v4, F9).

    The old O_EXCL + dead-pid stale-reclaim had a race: two loops
    could both judge a lock stale, both unlink, both create, and
    run in one dir.  flock has no stale state: the kernel holds
    the lock for exactly the lifetime of the open fd, a crashed
    holder releases it automatically, and contenders fail
    immediately.  The file is never unlinked on release (unlinking
    while another process has it open would let a third process
    create a fresh inode and lock that instead).  Pid/token/host
    are written after acquiring, purely for diagnostics.
    """

    def __init__(self, checkpoint_dir: Path):
        self.path = checkpoint_dir / ".train-loop.lock"
        self.token = uuid.uuid4().hex
        self._fd: int | None = None

    def acquire(self) -> "LoopLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = ""
            try:
                holder = os.pread(fd, 4096, 0).decode(errors="replace").strip()
            except OSError:
                pass
            os.close(fd)
            raise RuntimeError(
                f"another training loop holds the flock on {self.path} "
                f"(holder info: {holder or 'unreadable'}); refusing to "
                "run two loops in one checkpoint dir")
        self._fd = fd
        info = json.dumps({"pid": os.getpid(), "token": self.token,
                           "host": socket.gethostname(),
                           "started": time.time()}).encode()
        os.ftruncate(fd, 0)
        os.pwrite(fd, info, 0)
        os.fsync(fd)
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(self._fd)
        self._fd = None


# --------------------------------------------------------------------------
# EMA
# --------------------------------------------------------------------------

def init_ema(model) -> dict:
    """EMA state initialised to the raw weights (deep copy)."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


#: BatchNorm buffer suffixes: copied, never EMA-averaged.
_BN_BUFFER_SUFFIXES = (".running_mean", ".running_var",
                       ".num_batches_tracked")


def ema_update(ema: dict, raw_state: dict, decay: float) -> dict:
    """One EMA step: ema = decay*ema + (1-decay)*raw for parameters.

    Fixed-v6 (review v4 finding 2): BatchNorm running_mean/var are
    COPIED from raw, not averaged.  Pre-v6 every float tensor was
    averaged, so the EMA net used for data generation / gauntlet
    paired EMA weights with ~1,000-step-lagged BN statistics
    (measured at 78,200: logit RMS diff 0.122, value RMS 0.144 vs
    raw buffers -- comparable to the whole raw-vs-EMA gap).  This
    matches azchess.train.ExponentialMovingAverage, which always
    copied buffers.  Seam: a resumed pre-v6 EMA state self-heals on
    the first update after resume (buffers overwritten by raw).
    Non-float buffers are copied as before.  (Resume also copies
    BN buffers via copy_bn_buffers, so the first exported chunk
    after a pre-v6 resume is not generated by averaged buffers.)
    """
    for key, raw in raw_state.items():
        target = ema[key]
        if target.is_floating_point() and not key.endswith(
                _BN_BUFFER_SUFFIXES):
            target.mul_(decay).add_(raw.detach().to(target.dtype),
                                     alpha=1.0 - decay)
        else:
            target.copy_(raw)
    return ema


def copy_bn_buffers(ema: dict, raw_state: dict) -> dict:
    """Overwrite EMA BN buffers with raw (fixed-v6 finding 2).

    Used at resume: a pre-v6 checkpoint's EMA buffers are averaged
    statistics; without this the first chunk after resume would
    still be generated/exported with them, since ema_update only
    runs after the first training step.
    """
    for key, raw in raw_state.items():
        if key.endswith(_BN_BUFFER_SUFFIXES) and key in ema:
            ema[key].copy_(raw)
    return ema


@contextmanager
def using_weights(model, state: dict):
    """Temporarily load `state` into model, restore raw after."""
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    try:
        yield model
    finally:
        model.load_state_dict(raw)


# --------------------------------------------------------------------------
# Replay validation / identity
# --------------------------------------------------------------------------

def validate_examples(examples, policy_size: int = POLICY_SIZE,
                      max_check: int | None = None) -> int:
    """Cheap array validation; returns number of examples checked.

    Policy probabilities must be finite, non-negative and sum to ~1
    (or exactly 0 for a no-target example); indices in range; results
    finite in [-1, 1]; float planes finite.
    """
    import numpy as np

    n = len(examples)
    if max_check is not None and n > max_check:
        stride = max(1, n // max_check)
        indices_to_check = range(0, n, stride)
    else:
        indices_to_check = range(n)
    checked = 0
    for i in indices_to_check:
        ex = examples[i]
        probs = np.asarray(ex.policy_probabilities, dtype=np.float64)
        idx = np.asarray(ex.policy_indices)
        if not np.all(np.isfinite(probs)):
            raise ValueError(f"example {i}: non-finite policy probabilities")
        if probs.size and float(probs.min()) < -1e-6:
            raise ValueError(f"example {i}: negative policy probability")
        total = float(probs.sum())
        if not (abs(total - 1.0) <= 0.01 or total == 0.0):
            raise ValueError(
                f"example {i}: policy probabilities sum to {total}, "
                "expected ~1 (or 0)")
        if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= policy_size):
            raise ValueError(
                f"example {i}: policy index out of range "
                f"[{int(idx.min())}, {int(idx.max())}] vs size {policy_size}")
        if len(idx) != len(probs):
            raise ValueError(f"example {i}: indices/probs length mismatch")
        result = float(ex.result)
        if not (-1.0001 <= result <= 1.0001):
            raise ValueError(f"example {i}: result {result} outside [-1, 1]")
        planes = np.asarray(ex.planes)
        if planes.dtype.kind == "f" and not np.all(np.isfinite(planes)):
            raise ValueError(f"example {i}: non-finite planes")
        if planes.shape not in ((18, 8, 8), (20, 8, 8)):
            raise ValueError(f"example {i}: planes shape {planes.shape}")
        for name in ("policy_weight", "value_weight"):
            weight = float(getattr(ex, name, 1.0))
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"example {i}: {name}={weight}")
        if getattr(ex, "root_q_valid", False):
            root_q = float(getattr(ex, "root_q", 0.0))
            if not math.isfinite(root_q) or not (-1.0001 <= root_q <= 1.0001):
                raise ValueError(f"example {i}: root_q={root_q} outside [-1, 1]")
        checked += 1
    return checked


def replay_meta_path(replay_path: Path) -> Path:
    return replay_path.with_name(replay_path.name + ".meta.json")


def check_replay_meta(meta, resume_games: int, checkpoint_dir: Path,
                      allow_mismatch: bool,
                      actual_positions: int | None = None,
                      chunk_games: int | None = None) -> list[str]:
    """Validate replay sidecar identity; returns warnings.

    Crash-recovery disambiguation (review v3 finding 5): checkpoint
    is saved before replay, replay before meta, so a crash leaves
    meta behind the checkpoint in two different states that used to
    present identically.  The meta positions count separates them:

    - meta games = resume - chunk, actual positions > meta
      positions: crash AFTER replay save, before meta write.  The
      replay already includes the chunk; safe to continue, meta is
      rewritten next chunk.  Auto-accepted with a loud warning.
    - meta games < resume, actual positions == meta positions:
      crash AFTER checkpoint, before replay save.  The replay truly
      lacks the last chunk(s).  Refused unless
      --allow-replay-mismatch (continue from the checkpoint on a
      stale replay) -- or delete the ahead checkpoint and redo the
      chunk from the previous one.
    - meta games > resume: replay ahead of checkpoint (wrong
      pairing or manual surgery).  Refused unless allowed.
    """
    warnings: list[str] = []
    if meta is None:
        warnings.append(
            "replay has no meta sidecar (pre-hardening replay); "
            "adopting it and writing meta from the next chunk")
        return warnings
    branch = meta.get("branch")
    branch_matches = branch is None or str(branch) == str(checkpoint_dir)
    if not branch_matches:
        warnings.append(
            f"replay meta branch {branch!r} != checkpoint dir "
            f"{str(checkpoint_dir)!r} (path spelling may differ "
            "across machines; games check below is the hard one)")
    covered = meta.get("games_covered")
    if covered is None or int(covered) == resume_games:
        return warnings
    covered = int(covered)
    meta_positions = meta.get("positions")
    if (covered < resume_games and chunk_games
            and covered == resume_games - chunk_games
            and actual_positions is not None
            and meta_positions is not None
            and int(actual_positions) > int(meta_positions)
            and branch_matches):
        warnings.append(
            f"replay meta covers {covered} games / {meta_positions} "
            f"positions but resume checkpoint is at {resume_games} "
            f"games and the replay holds {actual_positions} "
            "positions: crash after replay save, before meta write. "
            "Replay already includes the chunk; continuing and "
            "rewriting meta next chunk (diagnosed, not guessed).")
        return warnings
    if covered < resume_games:
        if (actual_positions is not None and meta_positions is not None
                and int(actual_positions) == int(meta_positions)):
            diagnosis = (
                "actual positions equal meta positions, so the crash "
                "was after the checkpoint save but before the replay "
                "save: the replay truly lacks the last chunk(s). "
                "Either pass --allow-replay-mismatch to continue from "
                "this checkpoint on the stale replay, or remove the "
                "ahead checkpoint/metrics and resume the previous "
                "checkpoint to redo the chunk.")
        else:
            diagnosis = (
                "cannot tell from positions whether the replay "
                "includes the last chunk (positions missing or "
                "inconsistent); inspect before allowing.")
    else:
        diagnosis = (
            "replay is ahead of the checkpoint, which the save order "
            "cannot produce: wrong replay/branch pairing or manual "
            "file surgery.")
    message = (
        f"replay identity mismatch: replay covers {covered} games "
        f"but resume checkpoint is at {resume_games} games; "
        f"{diagnosis} Refusing; pass --allow-replay-mismatch only "
        "if you know which is right.")
    if not allow_mismatch:
        raise ReplayMismatch(message)
    warnings.append(message + " (allowed by --allow-replay-mismatch)")
    return warnings


def check_chunk_npz(path: Path, chunk_games: int, stats: dict,
                    started_at: float) -> None:
    """Stale-npz guard: fresh file + decisive denominator == chunk."""
    if not path.exists():
        raise RuntimeError(f"Rust selfplay did not write {path}")
    if path.stat().st_mtime < started_at - 1.0:
        raise RuntimeError(
            f"chunk npz {path} is stale (mtime before this chunk "
            "started); refusing to double-count old games")
    denominator = stats.get("decisive_games")
    if denominator is None:
        raise RuntimeError(
            "Rust summary has no 'decisive W/G' line; cannot verify "
            "the chunk size -- failing loud instead of trusting the npz")
    if int(denominator) != chunk_games:
        raise RuntimeError(
            f"Rust decisive denominator {denominator} != chunk games "
            f"{chunk_games}; stale or partial chunk, refusing")


# --------------------------------------------------------------------------
# Rust subprocess
# --------------------------------------------------------------------------

def _extract_summary_json(text: str) -> dict | None:
    """Parse the binary's ``SUMMARY_JSON {...}`` line with json.loads.

    The old regex parser broke on the JSON quotes / nested
    terminations dict, so pool/KL/carried/no-resign/winning-
    threefold stats silently never reached the metrics JSON
    (2026-12-23 deep review F3).  A present-but-malformed line is a
    loud error, never a silent drop.  Returns None only when the
    binary printed no SUMMARY_JSON line at all (old binary / mock).
    """
    summaries = []
    for line in text.splitlines():
        marker = line.find("SUMMARY_JSON ")
        if marker < 0:
            continue
        payload = line[marker + len("SUMMARY_JSON "):].strip()
        try:
            parsed = json.loads(payload)
        except ValueError as exc:
            raise RuntimeError(
                f"malformed SUMMARY_JSON line from Rust binary "
                f"({exc}): {line[:200]!r}; refusing to silently drop "
                "chunk instrumentation") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError(
                f"SUMMARY_JSON is not a JSON object: {line[:200]!r}")
        summaries.append(parsed)
    if len(summaries) > 1:
        raise RuntimeError(
            f"Rust binary printed {len(summaries)} SUMMARY_JSON lines "
            "for one chunk; refusing to guess which is real")
    return summaries[0] if summaries else None


def _cross_check_summary(summary: dict, expected: dict) -> None:
    """Verify the binary ran what Python asked for (seed/sims/model...)."""
    for key, want in expected.items():
        got = summary.get(key)
        match = _values_match(got, want)
        if not match:
            raise RuntimeError(
                f"Rust SUMMARY_JSON cross-check failed: {key}="
                f"{got!r} but Python requested {want!r}; the binary "
                "did not run the requested chunk -- refusing its data")


#: Fixed-v6 SUMMARY_JSON instrumentation (review v4 findings
#: 4/8/10): delta-vs-total/Q disagreement and forced-revisit
#: counters/rates, lifted top-level into stats + chunk metrics
#: (they also stay inside rust_summary).  dynamic_queue records
#: the opt-in worker-tail refill (default off; not a recipe key
#: until/unless it becomes the default).
SUMMARY_INSTRUMENTATION_KEYS = (
    "delta_instrumented_searches",
    "searches_with_carried",
    "delta_total_disagreements",
    "delta_total_disagreement_rate",
    "delta_q_disagreements",
    "delta_q_disagreement_rate",
    "forced_moves",
    "forced_revisited_moves",
    "forced_revisit_rate",
    "forced_revisit_extra_visits",
    "dynamic_queue",
)


def _lift_summary_instrumentation(stats: dict, summary: dict) -> None:
    """Validate + copy v6 instrumentation keys into ``stats``.

    Absent keys (pre-v6 binary / bench stats) lift as None so the
    metrics JSON shows the gap instead of hiding it; present keys
    must be sane (counts >= 0, rates finite in [0, 1]) or the
    chunk is refused -- instrumentation that cannot be trusted
    must not silently feed the delta/forced gate decisions.
    """
    for key in SUMMARY_INSTRUMENTATION_KEYS:
        value = summary.get(key)
        if value is not None:
            if key == "dynamic_queue":
                if not isinstance(value, bool):
                    raise RuntimeError(
                        f"SUMMARY_JSON dynamic_queue={value!r} is not "
                        "a bool; refusing chunk instrumentation")
            elif key.endswith("_rate"):
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                        or not 0.0 <= float(value) <= 1.0):
                    raise RuntimeError(
                        f"SUMMARY_JSON {key}={value!r} is not a rate "
                        "in [0, 1]; refusing chunk instrumentation")
                value = float(value)
            else:
                if (isinstance(value, bool)
                        or not isinstance(value, int) or value < 0):
                    raise RuntimeError(
                        f"SUMMARY_JSON {key}={value!r} is not a "
                        "non-negative count; refusing chunk "
                        "instrumentation")
        stats[key] = value


def summary_metric(stats: dict, key: str):
    """Instrumentation value from stats, else nested rust_summary
    (bench-stats path carries only the summary dict)."""
    if stats.get(key) is not None:
        return stats[key]
    return (stats.get("rust_summary") or {}).get(key)


def parse_rust_output(text: str, expected: dict | None = None) -> dict:
    """decisive/terminations/positions + full Rust summary stats.

    Primary source is the SUMMARY_JSON line (json.loads); the whole
    summary dict lands in ``stats["rust_summary"]`` so pool W/D/L,
    no-resign, carried-visit fraction, prior-visit KL and winning
    threefolds reach the metrics JSON; the fixed-v6 delta/forced
    instrumentation keys are additionally lifted top-level.  ``expected`` (seed, sims,
    model, games, search constants) is cross-checked against the
    summary.  The human-readable decisive/terminations/wrote lines
    are cross-checked against the summary when both are present.
    A binary without SUMMARY_JSON is REFUSED (review v3 finding 5):
    the legacy fallback accepted an unverified binary with the
    cross-check skipped, which is exactly how a recipe lie ships.
    """
    stats: dict = {"decisive_rate": 0.0, "terminations": {}, "positions": 0}
    legacy_decisive = None
    m = re.search(r"decisive (\d+)/(\d+)", text)
    if m and int(m.group(2)):
        legacy_decisive = (int(m.group(1)), int(m.group(2)))
    legacy_terminations = None
    m = re.search(r"terminations (\{.*?\})", text)
    if m:
        try:
            legacy_terminations = {
                str(k): int(v) for k, v in ast.literal_eval(m.group(1)).items()
            }
        except (ValueError, SyntaxError):
            legacy_terminations = None
    legacy_positions = None
    m = re.search(r"wrote (\d+) examples", text)
    if m:
        legacy_positions = int(m.group(1))

    summary = _extract_summary_json(text)
    if summary is not None:
        if expected:
            _cross_check_summary(summary, expected)
        games = int(summary["games"])
        decisive = int(summary["decisive"])
        examples = int(summary["examples"])
        if legacy_decisive is not None and legacy_decisive != (decisive, games):
            raise RuntimeError(
                f"Rust decisive line {legacy_decisive} disagrees with "
                f"SUMMARY_JSON decisive/games=({decisive}, {games}); "
                "refusing inconsistent chunk stats")
        if (legacy_terminations is not None
                and legacy_terminations != {
                    str(k): int(v) for k, v in
                    (summary.get("terminations") or {}).items()}):
            raise RuntimeError(
                f"Rust terminations line {legacy_terminations} "
                "disagrees with SUMMARY_JSON terminations; refusing "
                "inconsistent chunk stats")
        if legacy_positions is not None and legacy_positions != examples:
            raise RuntimeError(
                f"Rust 'wrote {legacy_positions} examples' disagrees "
                f"with SUMMARY_JSON examples={examples}; refusing "
                "inconsistent chunk stats")
        stats["decisive_wins"] = decisive
        stats["decisive_games"] = games
        stats["decisive_rate"] = decisive / games if games else 0.0
        stats["positions"] = examples
        terminations = summary.get("terminations") or {}
        stats["terminations"] = {str(k): int(v)
                                 for k, v in terminations.items()}
        stats["rust_summary"] = summary
        _lift_summary_instrumentation(stats, summary)
        return stats

    raise RuntimeError(
        "Rust binary printed no SUMMARY_JSON line; refusing its "
        "chunk data (legacy fallback removed, review v3 finding 5: "
        "an unverified binary must not feed training).  Rebuild the "
        "binary from the current rust-engine sources.")


def build_rust_command(args, model_path: Path, out_npz: Path, games: int,
                       seed: int, pool_model_path: Path | None) -> list[str]:
    cmd = [
        str(args.rust_binary), "--games", str(games),
        "--parallel", str(args.parallel), "--workers", str(args.workers),
        "--mode", args.mode, "--sims", str(args.simulations),
        "--seed", str(seed), "--model", str(model_path),
        "--out", str(out_npz), "--evaluator", args.evaluator,
        "--c-puct", str(args.c_puct),
        "--fpu-reduction", str(args.fpu_reduction),
        # Alpha was recorded/guarded but never sent before
        # 2026-12-23; the Rust CLI accepts --dirichlet-alpha
        # (rust-engine/examples/selfplay.rs) and echoes it in
        # SUMMARY_JSON, where parse_rust_output cross-checks it.
        "--dirichlet-alpha", str(args.dirichlet_alpha),
        "--dirichlet-fraction", str(args.dirichlet_fraction),
        # Temperature/resign/max-plies were hardcoded assertions in
        # the recipe but never sent to Rust nor cross-checked
        # (finding 5): a binary-default drift would have made the
        # recorded recipe lie.  Sent explicitly now; an old binary
        # rejecting the flags fails loudly, which is the point.
        "--temperature", str(getattr(args, "temperature", TEMPERATURE)),
        "--temperature-plies", str(args.temperature_plies),
        "--resign-value", str(getattr(args, "resign_value", RESIGN_VALUE)),
        "--resign-plies", str(getattr(args, "resign_plies", RESIGN_PLIES)),
        "--resign-min-ply",
        str(getattr(args, "resign_min_ply", RESIGN_MIN_PLY)),
        "--max-plies", str(getattr(args, "max_plies", MAX_PLIES)),
        "--plane19-semantics",
        str(getattr(args, "plane19_semantics", PLANE19_SEMANTICS)),
        "--no-resign-fraction", str(args.no_resign_fraction),
        # Fixed-v4: current net is 20-plane, pool opponent may still
        # be a legacy 18-plane checkpoint until the lag window
        # crosses the surgery boundary; the binary must encode each
        # side for its own model and echoes both in SUMMARY_JSON.
        "--model-planes", str(getattr(args, "model_planes", 20)),
    ]
    # Always send the forced-playouts switch explicitly: omitting
    # it used to leave the Rust default ON, so --no-forced-playouts
    # silently did nothing (finding 5).  Budget/floor are sent and
    # cross-checked either way.
    cmd += ["--forced-playouts" if args.forced_playouts
            else "--no-forced-playouts",
            "--forced-budget", str(args.forced_budget),
            "--forced-uniform-floor", str(args.forced_uniform_floor)]
    if pool_model_path is not None:
        cmd += ["--pool-model", str(pool_model_path),
                "--pool-fraction", str(args.pool_fraction),
                "--pool-model-planes",
                str(getattr(args, "pool_model_planes", 20))]
    return cmd


def _kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        proc.wait()


def run_rust_chunk(args, model_path: Path, out_npz: Path, games: int,
                   seed: int, pool_model_path: Path | None = None) -> dict:
    if out_npz.exists():
        print(f"WARNING removing stale chunk npz {out_npz} before Rust "
              "run (never double-count a previous chunk)", flush=True)
        out_npz.unlink()
    cmd = build_rust_command(args, model_path, out_npz, games, seed,
                             pool_model_path)
    print(f"RUST-CHUNK games={games} seed={seed} model={model_path} "
          f"pool={pool_model_path}", flush=True)
    started_at = time.time()
    deadline = time.monotonic() + args.rust_timeout_seconds
    # Binary pipe: text mode universal-newlines would turn the bar's
    # \r redraws into \n, spamming the log with repeating lines.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            start_new_session=True)
    captured: list[bytes] = []
    try:
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_group(proc)
                raise RuntimeError(
                    f"Rust selfplay timed out after "
                    f"{args.rust_timeout_seconds}s for a {games}-game "
                    "chunk; killed its process group. Raise "
                    "--rust-timeout-seconds if the chunk is legitimately "
                    "slower.")
            ready, _, _ = select.select([fd], [], [], min(remaining, 5.0))
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            captured.append(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except BaseException:
        if proc.poll() is None:
            _kill_process_group(proc)
        raise
    output = b"".join(captured).decode(errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(output.strip().splitlines()[-10:])
        raise RuntimeError(
            f"Rust selfplay failed exit={proc.returncode} "
            f"cmd={' '.join(cmd)}\n--- output tail ---\n{tail}\n"
            "(an unknown-flag error here means the binary predates the "
            "current CLI contract; rebuild it, do not drop flags)")
    stats = parse_rust_output(output, expected={
        "seed": seed,
        "sims": args.simulations,
        "model": str(model_path),
        "games": games,
        "c_puct": float(args.c_puct),
        "fpu_reduction": float(args.fpu_reduction),
        "dirichlet_alpha": float(args.dirichlet_alpha),
        "dirichlet_fraction": float(args.dirichlet_fraction),
        "workers": args.workers,
        "parallel_per_worker": args.parallel,
        "evaluator": args.evaluator,
        "temperature": float(getattr(args, "temperature", TEMPERATURE)),
        "temperature_plies": args.temperature_plies,
        "forced_playouts": bool(args.forced_playouts),
        "forced_budget": args.forced_budget,
        "forced_uniform_floor": args.forced_uniform_floor,
        "resign_value": float(getattr(args, "resign_value", RESIGN_VALUE)),
        "resign_plies": int(getattr(args, "resign_plies", RESIGN_PLIES)),
        "resign_min_ply": int(
            getattr(args, "resign_min_ply", RESIGN_MIN_PLY)),
        "max_plies": int(getattr(args, "max_plies", MAX_PLIES)),
        "plane19_semantics": str(
            getattr(args, "plane19_semantics", PLANE19_SEMANTICS)),
        "no_resign_fraction": float(args.no_resign_fraction),
        "model_planes": int(getattr(args, "model_planes", 20)),
    })
    if pool_model_path is not None:
        # Re-parse is wasteful; pool keys are cross-checked by
        # re-reading the summary parse_rust_output already returned.
        summary = stats.get("rust_summary") or {}
        _cross_check_summary(summary, {
            "pool_fraction": float(args.pool_fraction),
            "pool_model_planes": int(getattr(args, "pool_model_planes", 20)),
            "pool_model": str(pool_model_path),
        })
    check_chunk_npz(out_npz, games, stats, started_at)
    return stats


# --------------------------------------------------------------------------
# ONNX export / checkpoint save / probes
# --------------------------------------------------------------------------

def export_onnx(model, out: Path) -> None:
    """Export current weights for Rust. Atomic via unique tmp + replace."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(out)
    model.eval()
    dummy = torch.zeros(1, int(model.config.input_planes), 8, 8)
    try:
        torch.onnx.export(
            model, dummy, str(tmp),
            input_names=["planes"], output_names=["policy_logits", "value"],
            dynamic_axes={"planes": {0: "batch"},
                          "policy_logits": {0: "batch"},
                          "value": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        atomic_replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def export_weights_onnx(model, state: dict | None, out: Path) -> None:
    """Export `state` (EMA) weights, restoring raw weights after."""
    if state is None:
        export_onnx(model, out)
    else:
        with using_weights(model, state):
            export_onnx(model, out)


def atomic_save_checkpoint(path: Path, model, optimizer, generation,
                           games, recipe: dict, ema_state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        params = inspect.signature(save_checkpoint).parameters
        if "extra" in params:
            save_checkpoint(tmp, model, optimizer=optimizer,
                            generation=generation, games_played=games,
                            extra={"recipe": recipe,
                                   "ema_state_dict": ema_state})
        else:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "ema_state_dict": ema_state,
                    "optimizer_state_dict": (optimizer.state_dict()
                                             if optimizer else None),
                    "config": model.config.to_dict(),
                    "generation": generation,
                    "games_played": games,
                    "recipe": recipe,
                },
                tmp,
            )
        atomic_replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def find_latest_checkpoint(checkpoint_dir: Path, min_games: int,
                           target: int) -> tuple[int, Path] | None:
    best = None
    if checkpoint_dir.exists():
        for path in checkpoint_dir.glob("checkpoint-*.pt"):
            m = re.fullmatch(r"checkpoint-(\d+)", path.stem)
            if m and min_games < int(m.group(1)) <= target:
                if best is None or int(m.group(1)) > best[0]:
                    best = (int(m.group(1)), path)
    return best


def find_checkpoint_at_or_below(checkpoint_dir: Path,
                                max_games: int) -> tuple[int, Path] | None:
    best = None
    if checkpoint_dir.exists():
        for path in checkpoint_dir.glob("checkpoint-*.pt"):
            m = re.fullmatch(r"checkpoint-(\d+)", path.stem)
            if m and int(m.group(1)) <= max_games:
                if best is None or int(m.group(1)) > best[0]:
                    best = (int(m.group(1)), path)
    return best


def stored_recipe(checkpoint: dict, checkpoint_path: Path):
    """Recipe from the .pt payload, else the sibling metrics JSON."""
    if isinstance(checkpoint.get("recipe"), dict):
        return checkpoint["recipe"]
    sibling = checkpoint_path.with_suffix(".json")
    if sibling.exists():
        try:
            data = json.loads(sibling.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if isinstance(data.get("recipe"), dict):
            return data["recipe"]
    return None


def probe_model(model) -> dict:
    """Mate-in-1 prior/value + opening top-10 priors (current weights)."""
    import chess

    from azchess.encoding import encode_board, legal_move_indices

    model.eval()
    result: dict = {}
    with torch.no_grad():
        for name, fen in (("mate", MATE_FEN), ("start", chess.STARTING_FEN)):
            board = chess.Board(fen)
            planes = torch.from_numpy(
                encode_board(board, input_planes=int(model.config.input_planes))
            ).unsqueeze(0)
            logits, value = model(planes)
            legal = legal_move_indices(board)
            moves = list(legal.keys())
            legal_logits = logits[0, [legal[m] for m in moves]]
            priors = torch.softmax(legal_logits, dim=0)
            if name == "mate":
                mate_move = board.parse_san("Ra8#")
                result["mate_prior"] = float(priors[moves.index(mate_move)])
                result["mate_value"] = float(value[0])
            else:
                result["start_value"] = float(value[0])
                order = torch.argsort(priors, descending=True)[:10]
                result["opening_top10"] = [
                    {"move": board.san(moves[int(i)]),
                     "prior": float(priors[int(i)])}
                    for i in order
                ]
    return result


def dead_unit_fraction(model, replay, rng: random.Random,
                       probe_positions: int = 256) -> dict:
    """Fraction of value_fc1 units never active on a probe batch."""
    import chess
    import numpy as np

    from azchess.encoding import encode_board

    fc1 = getattr(model, "value_fc1", None)
    if fc1 is None:
        return {"dead_unit_fraction_value_fc1": None}
    if replay is not None and len(replay):
        examples = [replay.examples[rng.randrange(len(replay))]
                    for _ in range(min(probe_positions, len(replay)))]
        stacked = np.stack([e.planes for e in examples])
        if stacked.dtype == np.uint8:
            stacked = stacked.astype(np.float32) / 100.0
        planes = torch.from_numpy(np.asarray(stacked, dtype=np.float32))
    else:
        boards = [chess.Board(), chess.Board(MATE_FEN)]
        planes = torch.from_numpy(
            np.stack([encode_board(b, input_planes=int(model.config.input_planes))
                      for b in boards]).astype(np.float32))
    activations: list[torch.Tensor] = []

    def hook(_module, _inputs, output):
        activations.append(output.detach())

    handle = fc1.register_forward_hook(hook)
    model.eval()
    try:
        with torch.no_grad():
            model(planes)
    finally:
        handle.remove()
    if not activations:
        return {"dead_unit_fraction_value_fc1": None}
    acts = activations[0]
    dead = (acts.max(dim=0).values <= 0).float().mean()
    return {"dead_unit_fraction_value_fc1": float(dead),
            "dead_unit_probe_positions": int(planes.shape[0])}


def weight_norm(model) -> float:
    return float(torch.sqrt(sum(
        (p.detach() ** 2).sum() for p in model.parameters())))


def grad_norm(model) -> float | None:
    total = None
    for p in model.parameters():
        if p.grad is not None:
            term = float((p.grad.detach() ** 2).sum())
            total = term if total is None else total + term
    return None if total is None else total ** 0.5


def assert_checkpoint_games(path: Path, checkpoint: dict) -> int:
    """Internal games_played must equal the filename count (F9).

    Accepts checkpoint-NNNNNN.pt and suffixed surgery names like
    checkpoint-064400-v4.pt / checkpoint-060500-revived.pt.  A
    mismatch means a renamed/copied checkpoint; trusting either
    number would corrupt game counting, LR schedule and pool lag.
    """
    internal = checkpoint.get("games_played")
    if internal is None:
        raise SystemExit(
            f"checkpoint {path} has no internal games_played; refusing "
            "to trust the filename alone")
    internal = int(internal)
    match = re.fullmatch(r"checkpoint-(\d+)(?:-.*)?", path.stem)
    if match and int(match.group(1)) != internal:
        raise SystemExit(
            f"checkpoint filename games {match.group(1)} != internal "
            f"games_played {internal} for {path}; refusing a renamed "
            "or corrupted checkpoint")
    return internal


def find_pool_candidate(checkpoint_dir: Path, pool_checkpoint: Path | None,
                        max_games: int) -> tuple[int, Path] | None:
    """Newest checkpoint at games <= max_games for the pool opponent.

    Searches the current branch dir AND the current pool
    checkpoint's dir: after the fixed-v4 branch switch the lag
    window still points into the fixed-v2 dir for the first 3,000
    games, and the pool must keep tracking -3,000 through the
    seam instead of freezing on the initial opponent.
    """
    best = find_checkpoint_at_or_below(checkpoint_dir, max_games)
    if pool_checkpoint is not None:
        other = find_checkpoint_at_or_below(pool_checkpoint.parent, max_games)
        if other and (best is None or other[0] > best[0]):
            best = other
    return best


class TerminatedBySignal(RuntimeError):
    """SIGTERM/SIGINT received; abort chunk, kill Rust child."""


def install_signal_handlers() -> None:
    """SIGTERM/SIGINT raise instead of orphaning the Rust child (F9).

    The Rust child runs in its own session/process group, so the
    default SIGTERM disposition (instant Python death) would leave
    it playing a chunk nobody records.  Raising here routes through
    run_rust_chunk's BaseException handler, which kills the child
    process group, and the flock releases on process exit.
    """
    def handler(signum, _frame):
        raise TerminatedBySignal(
            f"received signal {signum}; aborting chunk and killing "
            "the Rust self-play child (resume from last checkpoint)")
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGINT, handler)


def load_pool_onnx(pool_checkpoint: Path, pool_onnx: Path) -> tuple[int, int]:
    """Export pool opponent (EMA if present, else raw).

    Returns (games_played, input_planes).  Asserts the filename game
    count matches the checkpoint's internal games_played (F9: a
    renamed checkpoint must not corrupt the pool lag arithmetic).

    Fixed-v6 export cache (review v4 finding 12): if pool_onnx
    already holds the export of THIS checkpoint -- identified by
    sha256 in a sidecar next to the ONNX file -- skip the load +
    torch.onnx.export entirely.  The pool only re-exports when the
    pool checkpoint actually changes (resume restarts and chunks
    where the lag candidate does not advance were paying a full
    export for identical weights).  The sidecar also records
    ema_bn_buffers=copy_raw: a pre-v6 cached export (averaged BN
    buffers) never satisfies the cache.  Note the lag-3000 window
    normally advances the pool checkpoint every chunk, so most
    chunks still export; freezing the pool longer to save the
    export would be a recipe change.  A missing/corrupt sidecar
    or ONNX file falls through to a full export (fail-safe, and
    the filename/games assert below still runs on every export).
    """
    sidecar = pool_onnx.with_name(pool_onnx.name + ".json")
    checkpoint_sha = sha256_file(pool_checkpoint)
    if checkpoint_sha is not None and pool_onnx.exists() \
            and pool_onnx.stat().st_size > 0 and sidecar.exists():
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = None
        if cached is not None \
                and cached.get("checkpoint_sha256") == checkpoint_sha \
                and cached.get("checkpoint") == str(pool_checkpoint) \
                and cached.get("ema_bn_buffers") == "copy_raw":
            games = int(cached["games"])
            planes = int(cached["planes"])
            print(f"POOL-EXPORT-CACHED checkpoint={pool_checkpoint} "
                  f"games={games} planes={planes} onnx={pool_onnx}",
                  flush=True)
            return games, planes
    pool_model, pool_meta = load_checkpoint(pool_checkpoint, device="cpu")
    assert_checkpoint_games(pool_checkpoint, pool_meta)
    ema = pool_meta.get("ema_state_dict")
    if ema and hasattr(pool_model, "state_dict"):
        # Fixed-v6 finding 2, pool side: a pre-v6 pool checkpoint's
        # EMA BN buffers are averaged statistics.  Copy raw BN
        # buffers into the exported EMA (cloned, so the loaded
        # checkpoint dict is not mutated), exactly as resume does
        # for the current net -- otherwise pool games are played
        # by the lagged-BN net the fix exists to remove.
        ema = {
            k: (v.clone() if k.endswith(_BN_BUFFER_SUFFIXES)
                and hasattr(v, "clone") else v)
            for k, v in ema.items()}
        copy_bn_buffers(ema, pool_model.state_dict())
    export_weights_onnx(pool_model, ema, pool_onnx)
    games = pool_meta.get("games_played")
    if games is None:
        m = re.fullmatch(r"checkpoint-(\d+)", pool_checkpoint.stem)
        games = int(m.group(1)) if m else -1
    planes = int(pool_model.config.input_planes)
    if checkpoint_sha is not None:
        atomic_write_json(sidecar, {
            "checkpoint": str(pool_checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "games": int(games),
            "planes": planes,
            "weights": "ema" if ema else "raw",
            "ema_bn_buffers": "copy_raw",
        })
    print(f"POOL-EXPORT checkpoint={pool_checkpoint} games={games} "
          f"weights={'ema' if ema else 'raw'} planes={planes} "
          f"onnx={pool_onnx}", flush=True)
    return int(games), planes


# --------------------------------------------------------------------------
# CLI + main loop
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", required=True,
                    help="branch-start (surgery) checkpoint .pt")
    ap.add_argument("--target-games", type=int, required=True)
    ap.add_argument("--chunk-games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--parallel", type=int, default=17)
    ap.add_argument("--simulations", type=int, default=128)
    ap.add_argument("--train-steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None,
                    help="explicit LR override; default is the schedule "
                         "5e-4 <70k, 2.5e-4 <90k, 1.25e-4 after")
    ap.add_argument("--replay-capacity", type=int, default=200000)
    ap.add_argument("--checkpoint-dir",
                    default=DEFAULT_CHECKPOINT_DIR,
                    help="fixed-v6 branch dir (default)")
    ap.add_argument("--replay-path",
                    default=DEFAULT_REPLAY_PATH)
    ap.add_argument("--rust-binary",
                    default="rust-engine/target/release/examples/selfplay")
    ap.add_argument("--onnx-path", default=None,
                    help="default: <checkpoint-dir>/model-current.onnx")
    ap.add_argument("--use-bench-npz", default=None,
                    help="pre-played first chunk npz (see docstring)")
    ap.add_argument("--bench-stats-json", default=None)
    ap.add_argument("--seed", type=int, default=20261221,
                    help="training RNG seed; Rust seed = games_played")
    ap.add_argument("--forced-playouts", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="KataGo-style forced root playouts (default on; "
                         "--no-forced-playouts to disable)")
    ap.add_argument("--forced-budget", type=int, default=12,
                    help="max forced simulations per search")
    ap.add_argument("--forced-uniform-floor", type=int, default=4,
                    help="forced sims guaranteed uniform over legal moves")
    ap.add_argument("--c-puct", type=float, default=0.8)
    ap.add_argument("--fpu-reduction", type=float, default=0.2)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-fraction", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=TEMPERATURE,
                    help="move-sampling temperature (sent to Rust, cross-checked)")
    ap.add_argument("--temperature-plies", type=int, default=20)
    ap.add_argument("--resign-value", type=float, default=RESIGN_VALUE,
                    help="fixed-v5/v6 -0.95 (sent to Rust, cross-checked)")
    ap.add_argument("--resign-plies", type=int, default=RESIGN_PLIES,
                    help="fixed-v5/v6 streak 8 (sent to Rust, cross-checked)")
    ap.add_argument("--resign-min-ply", type=int, default=RESIGN_MIN_PLY)
    ap.add_argument("--max-plies", type=int, default=MAX_PLIES,
                    help="sent to Rust, cross-checked in SUMMARY_JSON")
    ap.add_argument("--plane19-semantics", default=PLANE19_SEMANTICS,
                    help="fixed-v5/v6 plane-19 meaning (sent to Rust, cross-checked)")
    ap.add_argument("--no-resign-fraction", type=float, default=0.1,
                    help="fraction of calibration games played without "
                         "resignation")
    ap.add_argument("--pool-checkpoint", default=None,
                    help="opponent-pool checkpoint .pt (exported once)")
    ap.add_argument("--pool-fraction", type=float, default=0.15,
                    help="fraction of games vs the pool opponent "
                         "(fixed-v4 default 0.15; applies when "
                         "--pool-checkpoint is given)")
    ap.add_argument("--pool-lag-games", type=int, default=3000,
                    help="at chunk boundaries, switch the pool to the "
                         "newest branch checkpoint at games <= current "
                         "minus this lag")
    ap.add_argument("--value-channels", type=int, default=None,
                    help="must match the checkpoint architecture if given")
    ap.add_argument("--value-loss-weight", type=float,
                    default=VALUE_LOSS_WEIGHT_DEFAULT,
                    help="fixed-v5/v6 default 1.0 (was 2.0)")
    ap.add_argument("--root-q-lambda", type=float,
                    default=ROOT_Q_LAMBDA_DEFAULT,
                    help="fixed-v5/v6 root-Q value-target blend lambda "
                         "(pre-registered 0.25; recorded in recipe)")
    ap.add_argument("--mirror-augment", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--recency-alpha", type=float, default=None,
                    help="default: config value")
    ap.add_argument("--grad-clip", type=float, default=None,
                    help="default: config value")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA decay per training step")
    ap.add_argument("--evaluator", default="ort", choices=["tract", "ort"],
                    help="Rust inference runner; ort is same-math speed")
    ap.add_argument("--mode", default="batched",
                    choices=["serial", "batched"],
                    help="evaluator batching mode")
    ap.add_argument("--rust-timeout-seconds", type=int, default=1800)
    ap.add_argument("--allow-recipe-change", action="store_true",
                    help="deliberately change guarded recipe keys on resume")
    ap.add_argument("--allow-replay-mismatch", action="store_true",
                    help="deliberately accept a replay whose meta games "
                         "differ from the resume checkpoint")
    return ap


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def apply_config(args, config, lr: float) -> None:
    """Push the CLI recipe into the Python config (fields that exist)."""
    values = {
        "simulations": args.simulations,
        "max_plies": int(getattr(args, "max_plies", MAX_PLIES)),
        "batch_size": args.batch_size,
        "temperature": float(getattr(args, "temperature", TEMPERATURE)),
        "temperature_plies": args.temperature_plies,
        "dirichlet_alpha": args.dirichlet_alpha,
        "dirichlet_fraction": args.dirichlet_fraction,
        "random_opening_plies": 0,
        "draw_contempt": 0.0,
        "resign_value": float(getattr(args, "resign_value", RESIGN_VALUE)),
        "resign_plies": int(getattr(args, "resign_plies", RESIGN_PLIES)),
        "resign_min_ply": int(getattr(args, "resign_min_ply", RESIGN_MIN_PLY)),
        "replay_capacity": args.replay_capacity,
        "learning_rate": lr,
        "c_puct": args.c_puct,
        "fpu_reduction": args.fpu_reduction,
        "value_loss_weight": args.value_loss_weight,
        "root_q_lambda": float(
            getattr(args, "root_q_lambda", ROOT_Q_LAMBDA_DEFAULT)),
        "mirror_augment": bool(args.mirror_augment),
        "ema_decay": args.ema_decay,
        "no_resign_fraction": args.no_resign_fraction,
        "pool_fraction": args.pool_fraction if args.pool_checkpoint else 0.0,
        "forced_budget": args.forced_budget,
        "forced_uniform_floor": args.forced_uniform_floor,
    }
    if args.recency_alpha is not None:
        values["recency_alpha"] = args.recency_alpha
    if args.grad_clip is not None:
        values["grad_clip"] = args.grad_clip
    for key, value in values.items():
        if hasattr(config, key):
            setattr(config, key, value)


def main(argv=None) -> None:
    args = parse_args(argv)
    errors = validate_args(args)
    if errors:
        raise SystemExit("invalid arguments:\n  " + "\n  ".join(errors))
    checkpoint_dir = Path(args.checkpoint_dir)
    install_signal_handlers()
    lock = LoopLock(checkpoint_dir).acquire()
    try:
        _run(args, checkpoint_dir)
    finally:
        lock.release()


def _run(args, checkpoint_dir: Path) -> None:
    resume_path = Path(args.resume)
    if not resume_path.exists():
        raise SystemExit(f"--resume checkpoint not found: {resume_path}")
    model, checkpoint = load_checkpoint(resume_path, device="cpu")
    resume_games = assert_checkpoint_games(resume_path, checkpoint)
    args.model_planes = int(model.config.input_planes)
    if args.target_games <= resume_games:
        raise SystemExit(
            f"--target-games {args.target_games} <= resume checkpoint "
            f"games {resume_games}; nothing to train -- refusing a "
            "silent ALL-DONE (check for a typo)")
    beyond = find_checkpoint_at_or_below(checkpoint_dir, 10 ** 12)
    if beyond and beyond[0] > args.target_games and beyond[0] > resume_games:
        raise SystemExit(
            f"checkpoint dir already contains {beyond[1]} "
            f"({beyond[0]} games) beyond --target-games "
            f"{args.target_games}; refusing to train backwards over it")
    games_played = resume_games
    latest = find_latest_checkpoint(checkpoint_dir, games_played,
                                    args.target_games)
    if latest and latest[0] > games_played:
        print(f"RESUME-SKIP found {latest[1]} games={latest[0]} "
              f"(resume arg was {games_played})", flush=True)
        model, checkpoint = load_checkpoint(latest[1], device="cpu")
        resume_path = latest[1]
        games_played = assert_checkpoint_games(latest[1], checkpoint)
        if games_played != latest[0]:
            raise SystemExit(
                f"latest checkpoint filename games {latest[0]} != "
                f"internal {games_played} for {latest[1]}")
        args.model_planes = int(model.config.input_planes)

    config = model.config
    arch_value_channels = int(getattr(config, "value_channels", 1))
    if (args.value_channels is not None
            and args.value_channels != arch_value_channels):
        raise SystemExit(
            f"--value-channels {args.value_channels} != checkpoint "
            f"architecture value_channels={arch_value_channels}; the "
            "architecture comes from the checkpoint, not a flag")

    lr, lr_source = effective_lr(games_played, args.lr)
    apply_config(args, config, lr)

    pool_checkpoint = Path(args.pool_checkpoint) if args.pool_checkpoint else None
    pool_games = None
    pool_onnx = checkpoint_dir / "pool-model.onnx"
    if pool_checkpoint is not None:
        if not pool_checkpoint.exists():
            raise SystemExit(f"--pool-checkpoint not found: {pool_checkpoint}")
        pool_games, args.pool_model_planes = load_pool_onnx(
            pool_checkpoint, pool_onnx)
        if pool_games is not None and pool_games > games_played:
            raise SystemExit(
                f"pool checkpoint {pool_checkpoint} is at {pool_games} "
                f"games, ahead of the resume checkpoint at "
                f"{games_played}; a future pool opponent is a recipe "
                "lie, refusing")
    elif args.pool_fraction:
        print("WARNING --pool-fraction set but no --pool-checkpoint; "
              "pool opponent disabled for this run", flush=True)

    recipe = build_recipe(args, config, pool_checkpoint, pool_games,
                          lr, lr_source)
    check_recipe_compatibility(stored_recipe(checkpoint, resume_path),
                               recipe, args.allow_recipe_change,
                               games_played=games_played)

    # EMA: resume if present (shape-checked), else init = raw.
    ema_state = checkpoint.get("ema_state_dict")
    if ema_state:
        raw_state = model.state_dict()
        if set(ema_state) != set(raw_state) or any(
                ema_state[k].shape != raw_state[k].shape for k in raw_state):
            raise SystemExit(
                "checkpoint ema_state_dict does not match the model "
                "architecture; refusing to guess (surgery checkpoint "
                "should carry a matching EMA or none)")
        ema_state = {k: v.detach().clone() for k, v in ema_state.items()}
        # Fixed-v6: pre-v6 EMA BN buffers were averaged; replace
        # with raw before the first export (finding 2).
        copy_bn_buffers(ema_state, raw_state)
        print("EMA-RESUMED from checkpoint (BN buffers = raw)",
              flush=True)
    else:
        ema_state = init_ema(model)
        print("EMA-INIT no EMA in checkpoint; EMA = raw weights",
              flush=True)

    generation = int(checkpoint.get("generation", 0))
    try:
        from azchess.train import make_optimizer
        optimizer = make_optimizer(model, config, lr=lr)
    except ImportError:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                      weight_decay=config.weight_decay)
    if checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = lr

    replay_path = Path(args.replay_path)
    if replay_path.exists():
        meta_file = replay_meta_path(replay_path)
        meta = None
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SystemExit(f"unreadable replay meta {meta_file}: {exc}")
        replay = ReplayBuffer.load(
            replay_path, capacity=args.replay_capacity,
            input_planes=int(model.config.input_planes))
        for warning in check_replay_meta(
                meta, games_played, checkpoint_dir,
                args.allow_replay_mismatch,
                actual_positions=len(replay),
                chunk_games=args.chunk_games):
            print(f"WARNING {warning}", flush=True)
        validate_examples(replay.examples, max_check=2000)
        print(f"REPLAY-LOADED positions={len(replay)} from {replay_path}",
              flush=True)
    else:
        replay = ReplayBuffer(
            capacity=args.replay_capacity,
            input_planes=int(model.config.input_planes))
        print("WARNING REPLAY-FRESH positions=0 -- starting with an "
              f"empty replay at {games_played} games; early chunks "
              "train only on new games. If this is not a deliberate "
              "new branch, stop and fix --replay-path.", flush=True)

    rust_binary = Path(args.rust_binary)
    binary_sha = sha256_file(rust_binary)
    if binary_sha is None and not args.use_bench_npz:
        raise SystemExit(f"Rust binary not found: {rust_binary}")
    onnx_path = Path(args.onnx_path) if args.onnx_path else (
        checkpoint_dir / "model-current.onnx")

    rng = random.Random(args.seed + games_played)
    torch.manual_seed(args.seed + games_played)
    print(f"LOOP-START engine=rust resume_games={games_played} "
          f"target={args.target_games} chunk={args.chunk_games} "
          f"workers={args.workers} parallel={args.parallel} "
          f"sims={args.simulations} train_steps={args.train_steps} "
          f"lr={lr} lr_source={lr_source} evaluator={args.evaluator} "
          f"mode={args.mode} forced_playouts={args.forced_playouts} "
          f"forced_budget={args.forced_budget} "
          f"forced_uniform_floor={args.forced_uniform_floor} "
          f"c_puct={args.c_puct} fpu_reduction={args.fpu_reduction} "
          f"dirichlet={args.dirichlet_alpha}/{args.dirichlet_fraction} "
          f"temperature_plies={args.temperature_plies} "
          f"no_resign_fraction={args.no_resign_fraction} "
          f"pool={pool_checkpoint} pool_fraction={recipe['pool_fraction']} "
          f"ema_decay={args.ema_decay} opening_plies=0 contempt=0 "
          f"resign={args.resign_value}x{args.resign_plies} "
          f"temperature={args.temperature} max_plies={args.max_plies} "
          f"plane19={args.plane19_semantics} "
          f"value_loss_weight={args.value_loss_weight} "
          f"recipe={RECIPE_VERSION} blocks={config.residual_blocks} "
          f"filters={config.filters} value_channels={arch_value_channels} "
          f"input_planes={config.input_planes} "
          f"wdl_head={getattr(config, 'wdl_head', None)} "
          f"pool_lag_games={args.pool_lag_games} "
          f"rust_binary_sha256={binary_sha}",
          flush=True)

    bench_npz = Path(args.use_bench_npz) if args.use_bench_npz else None
    while games_played < args.target_games:
        chunk = min(args.chunk_games, args.target_games - games_played)
        next_games = games_played + chunk
        started = time.time()
        # Fixed-v6 per-phase timers (review v4 findings 12/14:
        # no per-phase timers existed, every speed claim was
        # unverifiable, and elapsed_seconds excluded the 8-15s
        # replay save).  phase_seconds lands in the chunk metrics;
        # metrics are rewritten after the replay save so
        # elapsed_seconds is the true chunk wall time.
        phase_seconds: dict[str, float] = {}
        _phase_mark = time.perf_counter()

        def _mark_phase(name: str) -> None:
            nonlocal _phase_mark
            now = time.perf_counter()
            phase_seconds[name] = now - _phase_mark
            _phase_mark = now

        generation += 1
        lr, lr_source = effective_lr(games_played, args.lr)
        apply_config(args, config, lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Pool lag switch: chunk boundaries only.
        if args.pool_lag_games is not None and pool_checkpoint is not None:
            candidate = find_pool_candidate(
                checkpoint_dir, pool_checkpoint,
                games_played - args.pool_lag_games)
            if candidate and (pool_games is None
                              or candidate[0] > pool_games):
                print(f"POOL-SWITCH {pool_checkpoint} ({pool_games}g) -> "
                      f"{candidate[1]} ({candidate[0]}g) "
                      f"lag={args.pool_lag_games}", flush=True)
                pool_checkpoint = candidate[1]
                pool_games, args.pool_model_planes = load_pool_onnx(
                    pool_checkpoint, pool_onnx)

        recipe = build_recipe(args, config, pool_checkpoint, pool_games,
                              lr, lr_source)
        _mark_phase("setup")

        if bench_npz is not None:
            if not args.bench_stats_json:
                raise SystemExit("--use-bench-npz needs --bench-stats-json "
                                 "(decisive/terminations not in npz)")
            stats = json.loads(args.bench_stats_json)
            # Identity binding (finding 5): the stats must name this
            # exact npz by sha256 and this chunk size, or a stale
            # bench file trains silently as fresh games.
            bench_sha = sha256_file(bench_npz)
            if stats.get("npz_sha256") != bench_sha:
                raise SystemExit(
                    "--use-bench-npz identity check failed: "
                    f"bench-stats npz_sha256={stats.get('npz_sha256')!r} "
                    f"!= sha256({bench_npz})={bench_sha!r}; refusing "
                    "an unbound bench chunk")
            if int(stats.get("decisive_games") or 0) != chunk:
                raise SystemExit(
                    "--use-bench-npz decisive_games="
                    f"{stats.get('decisive_games')!r} != chunk games "
                    f"{chunk}; refusing")
            rust_npz = bench_npz
            bench_npz = None  # first chunk only, never double-counted
            print(f"BENCH-CHUNK reusing {rust_npz} sha256={bench_sha} "
                  f"as games {games_played}->{next_games}", flush=True)
            _mark_phase("bench_reuse")
        else:
            # Re-verify per chunk: a rebuilt/swapped binary mid-run
            # must not silently change the recipe (finding 5).
            binary_sha = verify_binary_sha(rust_binary, binary_sha)
            export_weights_onnx(model, ema_state, onnx_path)
            _mark_phase("export_onnx")
            rust_npz = checkpoint_dir / f"rust-chunk-{next_games:06d}.npz"
            stats = run_rust_chunk(
                args, onnx_path, rust_npz, chunk, seed=games_played,
                pool_model_path=pool_onnx if pool_checkpoint else None)
            _mark_phase("rust_selfplay")

        rust_examples = ReplayBuffer.load(
            rust_npz, capacity=args.replay_capacity,
            input_planes=int(model.config.input_planes))
        validate_examples(rust_examples.examples)
        positions = len(rust_examples)
        if positions == 0:
            raise RuntimeError(
                "chunk npz contains 0 examples; refusing to train on "
                "an empty chunk (positions=0 used to bypass the "
                "count check)")
        if stats.get("positions") != positions:
            raise RuntimeError(
                f"npz positions={positions} != Rust reported "
                f"{stats['positions']}; stale or corrupt chunk, refusing")
        replay.extend(rust_examples.examples)
        _mark_phase("replay_ingest")

        last = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}
        grad_norms: list[float] = []
        # Per-head grad norms (finding 14), chunk means in metrics.
        head_grad_norms: dict[str, list[float]] = {
            key: [] for key in (
                "grad_norm_trunk", "grad_norm_policy", "grad_norm_value",
                "grad_norm_value_fc1", "grad_norm_value_fc2")}
        bar = progress_bar(args.train_steps, desc="Training",
                           unit="step", enabled=True)
        try:
            for step in range(args.train_steps):
                last = train_step(model, optimizer, replay, config,
                                  device="cpu", rng=rng)
                # NaN guard before EMA adoption: a non-finite step
                # aborts the chunk; no checkpoint is saved.
                ensure_finite_metrics(last, step)
                ema_update(ema_state, model.state_dict(), args.ema_decay)
                if isinstance(last, dict) and last.get("grad_norm") is not None:
                    grad_norms.append(float(last["grad_norm"]))
                    for _key, _values in head_grad_norms.items():
                        if last.get(_key) is not None:
                            _values.append(float(last[_key]))
                bar.update(1)
                bar.set_postfix(loss=f"{last['loss']:.3f}")
        finally:
            bar.close()
        _mark_phase("training")

        chunk_grad_norm = (grad_norms[-1] if grad_norms
                           else grad_norm(model))
        with using_weights(model, ema_state):
            probes = probe_model(model)
            probes.update(dead_unit_fraction(model, replay, rng))
        _mark_phase("probes")

        # Final NaN guard: never write a poisoned checkpoint.
        assert_finite_state_dicts(model.state_dict(), ema_state)
        games_played = next_games
        ckpt_path = checkpoint_dir / f"checkpoint-{games_played:06d}.pt"
        # Checkpoint before replay: a crash between them leaves replay
        # meta behind the checkpoint, which the identity check then
        # refuses loudly (never duplicates examples).
        atomic_save_checkpoint(ckpt_path, model, optimizer, generation,
                               games_played, recipe, ema_state)
        _mark_phase("checkpoint_save")
        metrics = {
            "generation": generation, "games": chunk,
            "games_played": games_played, "parallel_games": args.parallel,
            "workers": args.workers, "positions": positions,
            "replay_size": len(replay),
            # average_plies was examples/game mislabeled (finding 8);
            # real avg plies comes from the Rust summary.
            "examples_per_game": positions / chunk if chunk else 0.0,
            "average_plies": (stats.get("rust_summary") or {}).get(
                "avg_plies"),
            "decisive_rate": stats.get("decisive_rate", 0.0),
            "decisive_wins": stats.get("decisive_wins"),
            "decisive_games": stats.get("decisive_games"),
            "terminations": stats.get("terminations", {}),
            "rust_summary": stats.get("rust_summary", {}),
            # Fixed-v6 delta/forced instrumentation top-level
            # (findings 4/8/10; None when the binary predates it).
            **{key: summary_metric(stats, key)
               for key in SUMMARY_INSTRUMENTATION_KEYS},
            "train_steps": args.train_steps, "loss": last["loss"],
            "policy_loss": last["policy_loss"],
            "value_loss": last["value_loss"],
            "wdl_loss": last.get("wdl_loss"),
            "pool_value_only_examples": sum(
                1 for e in rust_examples.examples
                if float(getattr(e, "policy_weight", 1.0)) == 0.0),
            "grad_norm": chunk_grad_norm,
            "grad_norm_mean": (sum(grad_norms) / len(grad_norms)
                               if grad_norms else None),
            **{f"{key}_mean": (sum(values) / len(values)
                               if values else None)
               for key, values in head_grad_norms.items()},
            # Recency ESS instrumentation (finding 1).
            "replay_sampling_ess": (
                replay.sampling_ess()
                if hasattr(replay, "sampling_ess") else None),
            "phase_seconds": dict(phase_seconds),
            "weight_norm": (float(last["weight_norm"])
                            if isinstance(last, dict)
                            and last.get("weight_norm") is not None
                            else weight_norm(model)),
            "mate_prior": probes.get("mate_prior"),
            "mate_value": probes.get("mate_value"),
            "start_value": probes.get("start_value"),
            "opening_top10": probes.get("opening_top10"),
            "dead_unit_fraction_value_fc1":
                probes.get("dead_unit_fraction_value_fc1"),
            "dead_unit_probe_positions":
                probes.get("dead_unit_probe_positions"),
            "elapsed_seconds": time.time() - started,
            "checkpoint": str(ckpt_path), "engine": "rust",
            "forced_playouts": args.forced_playouts,
            "forced_budget": args.forced_budget,
            "forced_uniform_floor": args.forced_uniform_floor,
            "evaluator": args.evaluator, "mode": args.mode,
            "lr": lr, "lr_source": lr_source,
            "simulations": args.simulations,
            "pool_checkpoint": (str(pool_checkpoint)
                                if pool_checkpoint else None),
            "pool_games": pool_games,
            "rust_binary": str(rust_binary),
            "rust_binary_sha256": binary_sha,
            "recipe": recipe,
        }
        metrics_path = checkpoint_dir / f"checkpoint-{games_played:06d}.json"
        atomic_write_json(metrics_path, metrics)
        replay_tmp = unique_tmp_path(replay_path)
        try:
            replay.save(replay_tmp)
            atomic_replace(replay_tmp, replay_path)
        finally:
            replay_tmp.unlink(missing_ok=True)
        atomic_write_json(replay_meta_path(replay_path), {
            "games_covered": games_played,
            "branch": str(checkpoint_dir),
            "positions": len(replay),
            "checkpoint": str(ckpt_path),
            "recipe_version": recipe["recipe_version"],
        })
        _mark_phase("replay_save")
        # Rewrite metrics with the replay-save phase included so
        # elapsed_seconds / phase_seconds cover the whole chunk
        # (pre-v6 elapsed stopped before the replay save).  A crash
        # before this rewrite leaves the earlier metrics, whose
        # phase_seconds simply lacks replay_save.
        metrics["phase_seconds"] = dict(phase_seconds)
        metrics["elapsed_seconds"] = time.time() - started
        atomic_write_json(metrics_path, metrics)
        if rust_npz.name.startswith("rust-chunk-"):
            rust_npz.unlink(missing_ok=True)
        print(f"CHUNK-DONE {games_played} "
              f"decisive={metrics['decisive_rate']:.0%} "
              f"loss={last['loss']:.3f} value={last['value_loss']:.3f} "
              f"positions={positions} replay={len(replay)} lr={lr} "
              f"mate_prior={probes.get('mate_prior')} "
              f"delta_q_disagree={metrics.get('delta_q_disagreement_rate')} "
              f"forced_revisit={metrics.get('forced_revisit_rate')} "
              f"terminations={metrics['terminations']} "
              f"seconds={time.time() - started:.0f} "
              f"phases=" + ",".join(
                  f"{name}:{seconds:.1f}"
                  for name, seconds in phase_seconds.items()),
              flush=True)

    print(f"ALL-DONE {games_played}", flush=True)


if __name__ == "__main__":
    main()
