"""Fixed-v2 training-loop hardening: recipe guard, validation, lockfile,
stale-npz guard, EMA math, LR schedule, replay identity, Rust command."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_loop_rust import (
    LoopLock,
    RecipeMismatch,
    ReplayMismatch,
    build_recipe,
    build_rust_command,
    check_chunk_npz,
    check_recipe_compatibility,
    check_replay_meta,
    effective_lr,
    ema_update,
    init_ema,
    lr_for_games_local,
    parse_args,
    parse_rust_output,
    recipe_diff,
    unique_tmp_path,
    validate_args,
    validate_examples,
)


def make_args(**overrides):
    args = parse_args(["--resume", "ckpt.pt", "--target-games", "64400"])
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def fake_config(**overrides):
    config = SimpleNamespace(value_channels=8, recency_alpha=0.5,
                             grad_clip=1.0)
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def make_recipe(**overrides):
    args = make_args()
    for key, value in overrides.items():
        setattr(args, key, value)
    return build_recipe(args, fake_config(), "pool.pt", 54000, 5e-4,
                        "schedule(local)")


# --- defaults are the fixed-v2 recipe ------------------------------------

def test_defaults_are_fixed_v2():
    args = make_args()
    assert args.simulations == 128
    assert args.forced_playouts is True
    assert args.forced_budget == 12
    assert args.forced_uniform_floor == 4
    assert args.c_puct == 0.8
    assert args.fpu_reduction == 0.2
    assert args.dirichlet_fraction == 0.1
    assert args.temperature_plies == 20
    assert args.no_resign_fraction == 0.1
    assert args.pool_fraction == 0.15
    assert args.pool_lag_games == 3000
    assert args.value_loss_weight == 1.0  # fixed-v5 (was 2.0)
    assert args.root_q_lambda == 0.25  # fixed-v5 pre-registered
    assert args.resign_value == -0.95 and args.resign_plies == 8
    assert args.temperature == 1.0 and args.max_plies == 256
    assert args.plane19_semantics == "claimable_draw_indicator"
    assert args.checkpoint_dir == "checkpoints/grown4x64-fixed-v6"
    assert args.replay_path == (
        "checkpoints/grown4x64-fixed-v6/replay-buffer.npz")
    assert args.mirror_augment is True
    assert args.ema_decay == 0.999
    assert args.evaluator == "ort" and args.mode == "batched"
    assert args.lr is None  # schedule, not a stale constant
    assert validate_args(args) == []


def test_no_forced_playouts_flag():
    args = parse_args(["--resume", "c.pt", "--target-games", "10",
                       "--no-forced-playouts"])
    assert args.forced_playouts is False


def test_recipe_contents():
    recipe = make_recipe()
    for key in ("simulations", "forced_playouts", "forced_budget",
                "forced_uniform_floor", "c_puct", "fpu_reduction",
                "dirichlet_alpha", "dirichlet_fraction",
                "temperature_plies", "lr", "value_loss_weight",
                "pool_fraction", "pool_checkpoint", "pool_games",
                "no_resign_fraction", "evaluator", "mode", "workers",
                "train_steps", "batch_size", "value_channels",
                "mirror_augment", "recency_alpha", "grad_clip",
                "ema_decay"):
        assert key in recipe, key
    assert recipe["recipe_version"] == "fixed-v6"
    assert recipe["resign_value"] == -0.95
    assert recipe["resign_plies"] == 8
    assert recipe["plane19_semantics"] == "claimable_draw_indicator"
    assert recipe["value_loss_weight"] == 1.0
    assert recipe["root_q_lambda"] == 0.25
    assert recipe["pool_fraction"] == 0.15
    assert recipe["value_channels"] == 8
    # No pool checkpoint -> effective pool fraction is honestly 0.
    no_pool = build_recipe(make_args(), fake_config(), None, None,
                           5e-4, "schedule(local)")
    assert no_pool["pool_fraction"] == 0.0
    assert no_pool["pool_checkpoint"] is None


# --- recipe refuse / allow ------------------------------------------------

def test_recipe_mismatch_refused_with_diff():
    stored = make_recipe()
    current = make_recipe(simulations=64, c_puct=1.5)
    diff = recipe_diff(stored, current)
    assert set(diff) == {"simulations", "c_puct"}
    assert diff["simulations"] == (128, 64)
    with pytest.raises(RecipeMismatch, match="simulations"):
        check_recipe_compatibility(stored, current, allow_change=False)


def test_recipe_mismatch_allowed_with_flag():
    stored = make_recipe()
    current = make_recipe(forced_playouts=False)
    diff = check_recipe_compatibility(stored, current, allow_change=True)
    assert "forced_playouts" in diff


def test_recipe_match_and_missing_recipe_pass():
    recipe = make_recipe()
    assert check_recipe_compatibility(recipe, dict(recipe), False) == {}
    # No recipe / partial recipe refuse (finding 5 tightening);
    # explicit allow still works.
    with pytest.raises(RecipeMismatch, match="no recipe"):
        check_recipe_compatibility(None, recipe, False)
    assert check_recipe_compatibility(None, recipe, True) == {}
    partial = {k: v for k, v in recipe.items() if k != "simulations"}
    with pytest.raises(RecipeMismatch, match="missing keys"):
        check_recipe_compatibility(partial, recipe, False)
    # Pool-lag switch + schedule-to-schedule LR never refuse.
    changed = dict(recipe, pool_checkpoint="other.pt", pool_games=59400,
                   lr=2.5e-4)
    assert check_recipe_compatibility(recipe, changed, False) == {}
    # But explicit --lr / workers / parallel / evaluator / mode /
    # pool_fraction changes are guarded now (the old allowlist
    # permitted them silently).
    for override in ({"lr": 9e-4, "lr_source": "cli"},
                     {"workers": 1}, {"parallel": 1},
                     {"evaluator": "tract"}, {"mode": "serial"},
                     {"pool_fraction": 0.5}):
        with pytest.raises(RecipeMismatch):
            check_recipe_compatibility(
                recipe, dict(recipe, **override), False)


def test_recipe_value_channels_guard():
    stored = make_recipe()
    current = build_recipe(make_args(), fake_config(value_channels=1),
                           "pool.pt", 54000, 5e-4, "schedule(local)")
    with pytest.raises(RecipeMismatch, match="value_channels"):
        check_recipe_compatibility(stored, current, allow_change=False)


# --- validation -----------------------------------------------------------

@pytest.mark.parametrize("overrides", [
    {"simulations": 0},
    {"forced_budget": 129},               # budget > sims
    {"forced_uniform_floor": 13},         # floor > budget
    {"dirichlet_fraction": 1.5},
    {"pool_fraction": -0.1},
    {"no_resign_fraction": 2.0},
    {"lr": 0.0},
    {"lr": -1e-4},
    {"c_puct": 0.0},
    {"ema_decay": 1.0},
    {"chunk_games": 0},
    {"pool_lag_games": -1, "pool_checkpoint": "pool.pt"},
])
def test_validate_args_rejects(overrides):
    assert validate_args(make_args(**overrides))


def test_validate_args_accepts_explicit_lr_and_pool_lag():
    args = make_args(lr=1e-4, pool_lag_games=5000,
                     pool_checkpoint="pool.pt")
    assert validate_args(args) == []
    for overrides in ({"temperature": -1.0}, {"resign_value": -2.0},
                      {"resign_plies": 0}, {"max_plies": 0},
                      {"plane19_semantics": ""}):
        assert validate_args(make_args(**overrides))


# --- lockfile -------------------------------------------------------------

def test_lockfile_exclusive_and_release(tmp_path):
    lock = LoopLock(tmp_path).acquire()
    assert (tmp_path / ".train-loop.lock").exists()
    info = json.loads((tmp_path / ".train-loop.lock").read_text())
    assert info["pid"] == os.getpid()
    with pytest.raises(RuntimeError, match="another training loop"):
        LoopLock(tmp_path).acquire()
    lock.release()
    # flock lockfile is never unlinked (unlink race); it stays but
    # is unlocked, so re-acquire works immediately.
    assert (tmp_path / ".train-loop.lock").exists()
    # Re-acquire after release works.
    LoopLock(tmp_path).acquire().release()


def test_lockfile_stale_dead_pid_reclaimed(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    import socket
    (tmp_path / ".train-loop.lock").write_text(json.dumps(
        {"pid": proc.pid, "token": "old", "host": socket.gethostname(),
         "started": time.time() - 3600}))
    lock = LoopLock(tmp_path).acquire()  # must not raise
    lock.release()


def test_lockfile_corrupt_content_does_not_block_flock(tmp_path):
    # flock state lives in the kernel, not the file content: a
    # corrupt/stale holder record cannot block or falsely admit.
    (tmp_path / ".train-loop.lock").write_text("not json")
    lock = LoopLock(tmp_path).acquire()
    with pytest.raises(RuntimeError, match="another training loop"):
        LoopLock(tmp_path).acquire()
    lock.release()


def test_unique_tmp_names():
    path = Path("/tmp/model-current.onnx")
    a, b = unique_tmp_path(path), unique_tmp_path(path)
    assert a != b and a.suffix == ".onnx" and str(os.getpid()) in a.name


# --- stale npz guard ------------------------------------------------------

def test_check_chunk_npz_ok(tmp_path):
    npz = tmp_path / "rust-chunk-000100.npz"
    npz.write_bytes(b"x")
    check_chunk_npz(npz, 100, {"decisive_games": 100}, time.time() - 10)


def test_check_chunk_npz_denominator_mismatch(tmp_path):
    npz = tmp_path / "rust-chunk-000100.npz"
    npz.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="denominator"):
        check_chunk_npz(npz, 100, {"decisive_games": 50}, time.time() - 10)


def test_check_chunk_npz_missing_decisive_line(tmp_path):
    npz = tmp_path / "rust-chunk-000100.npz"
    npz.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="decisive"):
        check_chunk_npz(npz, 100, {}, time.time() - 10)


def test_check_chunk_npz_stale_mtime_and_missing(tmp_path):
    npz = tmp_path / "rust-chunk-000100.npz"
    npz.write_bytes(b"x")
    old = time.time() - 3600
    os.utime(npz, (old, old))
    with pytest.raises(RuntimeError, match="stale"):
        check_chunk_npz(npz, 100, {"decisive_games": 100}, time.time())
    with pytest.raises(RuntimeError, match="did not write"):
        check_chunk_npz(tmp_path / "nope.npz", 100,
                        {"decisive_games": 100}, time.time())


# --- EMA math -------------------------------------------------------------

def test_ema_update_math():
    ema = {"w": torch.zeros(2), "n": torch.tensor(3)}
    raw = {"w": torch.ones(2), "n": torch.tensor(7)}
    ema_update(ema, raw, decay=0.999)
    assert torch.allclose(ema["w"], torch.full((2,), 0.001), atol=1e-9)
    assert int(ema["n"]) == 7  # non-float buffers copied
    # Repeated steps converge geometrically: after k steps toward a
    # constant raw, ema = (1 - decay^k) * raw.
    ema = {"w": torch.zeros(1)}
    for _ in range(200):
        ema_update(ema, {"w": torch.ones(1)}, decay=0.999)
    assert float(ema["w"][0]) == pytest.approx(1 - 0.999 ** 200, rel=1e-5)


def test_init_ema_is_independent_copy():
    model = torch.nn.Linear(3, 2)
    ema = init_ema(model)
    with torch.no_grad():
        model.weight.add_(1.0)
    assert not torch.allclose(ema["weight"], model.weight)


# --- LR schedule ----------------------------------------------------------

def test_lr_schedule_boundaries():
    assert lr_for_games_local(0) == 5e-4
    assert lr_for_games_local(69_999) == 5e-4
    assert lr_for_games_local(70_000) == 2.5e-4
    assert lr_for_games_local(89_999) == 2.5e-4
    assert lr_for_games_local(90_000) == 1.25e-4
    assert lr_for_games_local(200_000) == 1.25e-4


def test_effective_lr_explicit_override():
    lr, source = effective_lr(59_400, 1e-4)
    assert lr == 1e-4 and source == "cli"
    lr, source = effective_lr(59_400, None)
    assert lr == 5e-4 and "schedule" in source


# --- replay identity + array validation -----------------------------------

def test_replay_meta_match_mismatch_and_legacy(tmp_path):
    meta = {"games_covered": 59400, "branch": str(tmp_path)}
    assert check_replay_meta(meta, 59400, tmp_path, False) == []
    with pytest.raises(ReplayMismatch, match="identity mismatch"):
        check_replay_meta(meta, 59500, tmp_path, False)
    warnings = check_replay_meta(meta, 59500, tmp_path, True)
    assert warnings and "allowed" in warnings[0]
    # Legacy replay without meta: warn + adopt, never refuse.
    assert check_replay_meta(None, 59400, tmp_path, False)


def _example(probs, indices, result=1.0):
    return SimpleNamespace(
        planes=np.zeros((18, 8, 8), dtype=np.uint8),
        policy_indices=np.array(indices, dtype=np.int64),
        policy_probabilities=np.array(probs, dtype=np.float32),
        result=result)


def test_validate_examples_ok_and_bad():
    assert validate_examples([_example([0.5, 0.5], [0, 4671]),
                              _example([], [])]) == 2
    with pytest.raises(ValueError, match="sum"):
        validate_examples([_example([0.5, 0.2], [0, 1])])
    with pytest.raises(ValueError, match="out of range"):
        validate_examples([_example([1.0], [4672])])
    with pytest.raises(ValueError, match="non-finite"):
        validate_examples([_example([np.nan], [0])])
    with pytest.raises(ValueError, match="result"):
        validate_examples([_example([1.0], [0], result=2.0)])


# --- Rust command + summary passthrough -----------------------------------

def test_build_rust_command_fixed_v2_flags():
    args = make_args(pool_checkpoint="pool.pt")
    cmd = build_rust_command(args, Path("model.onnx"), Path("chunk.npz"),
                             100, 59400, Path("pool.onnx"))
    joined = " ".join(cmd)
    for flag in ("--c-puct 0.8", "--fpu-reduction 0.2",
                 "--dirichlet-alpha 0.3",
                 "--dirichlet-fraction 0.1", "--temperature 1.0",
                 "--temperature-plies 20", "--resign-value -0.95",
                 "--resign-plies 8", "--resign-min-ply 40",
                 "--max-plies 256",
                 "--plane19-semantics claimable_draw_indicator",
                 "--forced-playouts", "--forced-budget 12",
                 "--forced-uniform-floor 4", "--no-resign-fraction 0.1",
                 "--pool-model pool.onnx", "--pool-fraction 0.15",
                 "--model-planes 20", "--pool-model-planes 20",
                 "--sims 128", "--evaluator ort", "--mode batched"):
        assert flag in joined, flag
    # No pool -> no pool flags.  Forced off is sent EXPLICITLY as
    # --no-forced-playouts (omission left the Rust default on).
    args2 = make_args(forced_playouts=False)
    cmd2 = " ".join(build_rust_command(args2, Path("m.onnx"),
                                       Path("c.npz"), 100, 0, None))
    assert "--pool-model" not in cmd2
    assert "--no-forced-playouts" in cmd2
    assert " --forced-playouts" not in cmd2


def test_parse_rust_output_passthrough_stats():
    summary = {
        "games": 100, "examples": 10463, "decisive": 65,
        "terminations": {"Termination.CHECKMATE": 65},
        "pool_games": 25, "no_resign_games": 10,
        "carried_visit_fraction_mean": 0.12,
        "prior_visit_kl_mean": 0.345,
    }
    text = (
        "elapsed 100s decisive 65/100 terminations "
        "{'Termination.CHECKMATE': 65}\n"
        f"SUMMARY_JSON {json.dumps(summary)}\n"
        "wrote 10463 examples to chunk.npz\n")
    stats = parse_rust_output(text)
    assert stats["decisive_games"] == 100
    assert stats["decisive_wins"] == 65
    assert stats["positions"] == 10463
    assert stats["rust_summary"]["pool_games"] == 25
    assert stats["rust_summary"]["prior_visit_kl_mean"] == pytest.approx(0.345)
    # Legacy output without SUMMARY_JSON is refused, not accepted
    # with the cross-check skipped (finding 5).
    legacy = (
        "elapsed 100s decisive 65/100 terminations "
        "{'Termination.CHECKMATE': 65}\n"
        "wrote 10463 examples to chunk.npz\n")
    with pytest.raises(RuntimeError, match="no SUMMARY_JSON"):
        parse_rust_output(legacy)


def test_loop_end_to_end_recipe_ema_and_refusals(tmp_path):
    """Mock Rust binary: checkpoint carries recipe+EMA, metrics carry
    instrumentation, recipe change and target<=resume refuse loudly."""
    import chess

    from azchess.config import Config
    from azchess.encoding import encode_board, legal_move_indices
    from azchess.model import PolicyValueNetwork
    from azchess.replay import ReplayBuffer
    from azchess.self_play import TrainingExample
    from azchess.train import save_checkpoint

    ckpt_dir = tmp_path / "branch"
    ckpt_dir.mkdir()
    config = Config(residual_blocks=1, filters=8)
    # Surgery-style checkpoint carrying a FULL fixed-v6 recipe
    # matching the CLI below (partial/no recipe now refuses).
    resume = ckpt_dir / "checkpoint-000100.pt"
    recipe = build_recipe(
        make_args(chunk_games=1, train_steps=2), fake_config(),
        None, None, 5e-4, "schedule(local)")
    save_checkpoint(resume, PolicyValueNetwork(config),
                    generation=1, games_played=100,
                    extra={"recipe": recipe})
    board = chess.Board()
    idx = np.array(list(legal_move_indices(board).values()), dtype=np.int64)
    probs = np.full(len(idx), 1.0 / len(idx), dtype=np.float32)
    replay = ReplayBuffer(capacity=200000)
    replay.extend([TrainingExample(encode_board(board), idx, probs,
                                   chess.WHITE, 0.0)] * 10)
    replay_path = ckpt_dir / "replay-buffer.npz"
    replay.save(replay_path)

    mock = tmp_path / "mock_selfplay.py"
    mock.write_text(f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import chess, numpy as np
from azchess.encoding import encode_board, legal_move_indices
from azchess.replay import ReplayBuffer
from azchess.self_play import TrainingExample
args = sys.argv[1:]
for flag in ('--c-puct', '--fpu-reduction', '--dirichlet-alpha',
             '--dirichlet-fraction', '--temperature',
             '--temperature-plies', '--resign-value', '--resign-plies',
             '--resign-min-ply', '--max-plies', '--plane19-semantics',
             '--forced-playouts', '--forced-budget',
             '--forced-uniform-floor',
             '--no-resign-fraction'):
    assert flag in args, (flag, args)
out = args[args.index('--out') + 1]
b = chess.Board(); idx = np.array(list(legal_move_indices(b).values()), dtype=np.int64)
probs = np.full(len(idx), 1.0/len(idx), dtype=np.float32)
buf = ReplayBuffer(capacity=500000)
buf.extend([TrainingExample(encode_board(b), idx, probs, chess.WHITE, 1.0)] * 10)
buf.save(out)
# Verbatim SUMMARY_JSON shape of the real Rust binary.
import json as _json
def _arg(flag): return args[args.index(flag) + 1]
summary = {{
    "games": int(_arg('--games')), "examples": 10, "decisive": 1,
    "terminations": {{"Termination.CHECKMATE": 1}},
    "seed": int(_arg('--seed')), "sims": int(_arg('--sims')),
    "model": _arg('--model'),
    "c_puct": float(_arg('--c-puct')),
    "fpu_reduction": float(_arg('--fpu-reduction')),
    "dirichlet_alpha": float(_arg('--dirichlet-alpha')),
    "dirichlet_fraction": float(_arg('--dirichlet-fraction')),
    "temperature": float(_arg('--temperature')),
    "temperature_plies": int(_arg('--temperature-plies')),
    "workers": int(_arg('--workers')),
    "parallel_per_worker": int(_arg('--parallel')),
    "evaluator": _arg('--evaluator'),
    "forced_playouts": '--forced-playouts' in args,
    "forced_budget": int(_arg('--forced-budget')),
    "forced_uniform_floor": int(_arg('--forced-uniform-floor')),
    "resign_value": float(_arg('--resign-value')),
    "resign_plies": int(_arg('--resign-plies')),
    "resign_min_ply": int(_arg('--resign-min-ply')),
    "max_plies": int(_arg('--max-plies')),
    "plane19_semantics": _arg('--plane19-semantics'),
    "avg_plies": 42.0,
    "no_resign_fraction": float(_arg('--no-resign-fraction')),
    "model_planes": int(_arg('--model-planes')),
    "pool_fraction": 0.15, "pool_model_planes": 20,
    "pool_model": None,
    "pool_games": 0, "pool_current_wins": 0, "pool_current_draws": 0,
    "pool_current_losses": 0, "no_resign_games": 0,
    "would_resign_games": 0, "winning_threefolds": 0,
    "carried_visit_fraction_mean": 0.37,
    "prior_visit_kl_mean": 1.7, "recorded_searches": 10,
}}
print('elapsed 1s decisive 1/1 terminations {{"Termination.CHECKMATE": 1}}')
print('SUMMARY_JSON ' + _json.dumps(summary))
print(f'wrote 10 examples to {{out}}')
""")
    wrapper = tmp_path / "mock_selfplay"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {mock} \"$@\"\n")
    wrapper.chmod(0o755)

    base = [sys.executable, str(ROOT / "scripts" / "train_loop_rust.py"),
            "--resume", str(resume), "--chunk-games", "1",
            "--train-steps", "2", "--checkpoint-dir", str(ckpt_dir),
            "--replay-path", str(replay_path),
            "--rust-binary", str(wrapper)]
    run = subprocess.run(base + ["--target-games", "101"],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "EMA-INIT" in run.stdout and "CHUNK-DONE 101" in run.stdout

    payload = torch.load(ckpt_dir / "checkpoint-000101.pt",
                         map_location="cpu", weights_only=False)
    assert payload["recipe"]["simulations"] == 128
    assert payload["recipe"]["c_puct"] == 0.8
    assert "ema_state_dict" in payload
    assert set(payload["ema_state_dict"]) == set(payload["model_state_dict"])
    metrics = json.loads((ckpt_dir / "checkpoint-000101.json").read_text())
    assert metrics["recipe"]["forced_budget"] == 12
    assert metrics["mate_prior"] is not None
    assert len(metrics["opening_top10"]) == 10
    assert metrics["rust_binary_sha256"]
    assert metrics["weight_norm"] > 0
    # SUMMARY_JSON instrumentation reaches the metrics JSON.
    assert metrics["rust_summary"]["prior_visit_kl_mean"] == pytest.approx(1.7)
    assert metrics["rust_summary"]["carried_visit_fraction_mean"] == pytest.approx(0.37)
    assert metrics["rust_summary"]["winning_threefolds"] == 0
    assert metrics["rust_summary"]["seed"] == 100
    assert metrics["rust_summary"]["dirichlet_alpha"] == pytest.approx(0.3)
    assert metrics["recipe"]["recipe_version"] == "fixed-v6"
    assert metrics["examples_per_game"] == 10.0
    assert metrics["average_plies"] == 42.0  # real avg plies, not examples
    meta = json.loads((ckpt_dir / "replay-buffer.npz.meta.json").read_text())
    assert meta["games_covered"] == 101
    assert (ckpt_dir / ".train-loop.lock").exists()  # flock file stays, unlocked

    # Recipe change on resume refuses (stored sims=128, CLI 64).
    bad = subprocess.run(base + ["--target-games", "102",
                                 "--simulations", "64"],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0
    assert "recipe mismatch" in bad.stdout + bad.stderr
    # ...unless explicitly allowed.
    ok = subprocess.run(base + ["--target-games", "102",
                                "--simulations", "64",
                                "--allow-recipe-change"],
                        capture_output=True, text=True, cwd=ROOT)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "allow-recipe-change" in ok.stdout
    # Target <= resume-arg games is an error, not silent ALL-DONE.
    done = subprocess.run(base + ["--target-games", "100"],
                          capture_output=True, text=True, cwd=ROOT)
    assert done.returncode != 0
    assert "silent ALL-DONE" in done.stdout + done.stderr
