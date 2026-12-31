"""Rust loop: parse, resume-skip, mock-binary roundtrip, bar shape."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_loop_rust import (
    build_recipe,
    effective_lr,
    find_latest_checkpoint,
    parse_args,
    parse_rust_output,
)


def test_parse_rust_output():
    # Fixed-v5: SUMMARY_JSON is required and cross-checked; the
    # human-readable lines alone (legacy fallback) are refused.
    summary = {
        "games": 100, "examples": 11991, "decisive": 39,
        "terminations": {"Termination.THREEFOLD_REPETITION": 55,
                         "Termination.CHECKMATE": 39},
        "seed": 13000, "sims": 64, "temperature": 1.0,
        "resign_value": -0.95, "resign_plies": 8,
        "resign_min_ply": 40, "max_plies": 256,
        "plane19_semantics": "claimable_draw_indicator",
        "forced_playouts": True,
    }
    text = (
        "games=100 parallel/worker=17 workers=6 mode=Serial sims=64\n"
        "Self-play: 100%|bar| 100/100 [02:16<00:00]\n"
        "elapsed 135.94s decisive 39/100 terminations "
        '{"Termination.THREEFOLD_REPETITION": 55, '
        '"Termination.CHECKMATE": 39}\n'
        f"SUMMARY_JSON {json.dumps(summary)}\n"
        "wrote 11991 examples to rust-bench-013000.npz\n"
    )
    stats = parse_rust_output(text, expected={
        "temperature": 1.0, "resign_value": -0.95, "resign_plies": 8,
        "max_plies": 256,
        "plane19_semantics": "claimable_draw_indicator"})
    assert stats["decisive_rate"] == 0.39
    assert stats["positions"] == 11991
    assert stats["terminations"]["Termination.CHECKMATE"] == 39
    assert stats["rust_summary"]["plane19_semantics"] == (
        "claimable_draw_indicator")
    # Legacy output without SUMMARY_JSON refuses (no silent fallback).
    legacy = "\n".join(
        line for line in text.splitlines()
        if not line.startswith("SUMMARY_JSON")) + "\n"
    with pytest.raises(RuntimeError, match="no SUMMARY_JSON"):
        parse_rust_output(legacy)
    # A summary disagreeing with the requested recipe refuses.
    with pytest.raises(RuntimeError, match="cross-check failed"):
        parse_rust_output(text, expected={"resign_value": -0.9})


def test_find_latest_checkpoint_skips_done(tmp_path):
    for games in (13100, 13200, 99999):
        (tmp_path / f"checkpoint-{games:06d}.pt").write_bytes(b"x")
    (tmp_path / "checkpoint-013000-grown4x64.pt").write_bytes(b"x")
    found = find_latest_checkpoint(tmp_path, 13000, 22300)
    assert found[0] == 13200
    assert find_latest_checkpoint(tmp_path, 13200, 13200) is None


def test_mock_rust_loop_roundtrip(tmp_path):
    """Fake Rust binary -> merge -> train -> checkpoint, resume-safe."""
    import chess
    import numpy as np

    from azchess.config import Config
    from azchess.encoding import encode_board, legal_move_indices
    from azchess.model import PolicyValueNetwork
    from azchess.replay import ReplayBuffer
    from azchess.self_play import TrainingExample
    from azchess.train import load_checkpoint, save_checkpoint

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    config = Config(residual_blocks=1, filters=8)
    model = PolicyValueNetwork(config)
    resume = ckpt_dir / "checkpoint-013000.pt"
    # Fixed-v5 guard: resume checkpoint must carry the FULL recipe
    # matching the CLI below (no/partial recipe now refuses).
    recipe_args = parse_args([
        "--resume", str(resume), "--target-games", "13002",
        "--chunk-games", "2", "--train-steps", "3",
        "--forced-playouts", "--forced-budget", "24",
        "--evaluator", "ort", "--mode", "batched"])
    lr, lr_source = effective_lr(13000, None)
    recipe = build_recipe(recipe_args, config, None, None, lr, lr_source)
    assert recipe["recipe_version"] == "fixed-v6"
    assert recipe["root_q_lambda"] == 0.25
    save_checkpoint(resume, model, generation=214, games_played=13000,
                    extra={"recipe": recipe})

    # Seed replay with a few examples so training can sample.
    board = chess.Board()
    idx = np.array(list(legal_move_indices(board).values()), dtype=np.int64)
    probs = np.full(len(idx), 1.0 / len(idx), dtype=np.float32)
    replay = ReplayBuffer(capacity=200000)
    replay.extend([TrainingExample(encode_board(board), idx, probs,
                                   chess.WHITE, 0.0)] * 10)
    replay_path = ckpt_dir / "replay-buffer.npz"
    replay.save(replay_path)

    # Mock Rust binary: writes npz + summary lines + one-line bar.
    mock = tmp_path / "mock_selfplay.py"
    mock.write_text(f"""
import sys
sys.path.insert(0, {str(ROOT / 'src')!r})
import chess, numpy as np
from azchess.encoding import encode_board, legal_move_indices
from azchess.replay import ReplayBuffer
from azchess.self_play import TrainingExample
args = sys.argv[1:]
out = args[args.index('--out') + 1]
games = int(args[args.index('--games') + 1])
seed = args[args.index('--seed') + 1]
assert seed == '13000', seed
assert '--forced-playouts' in args, args
assert args[args.index('--forced-budget') + 1] == '24', args
assert args[args.index('--evaluator') + 1] == 'ort', args
assert args[args.index('--mode') + 1] == 'batched', args
b = chess.Board(); idx = np.array(list(legal_move_indices(b).values()), dtype=np.int64)
probs = np.full(len(idx), 1.0/len(idx), dtype=np.float32)
buf = ReplayBuffer(capacity=500000)
buf.extend([TrainingExample(encode_board(b), idx, probs, chess.WHITE, 1.0)] * (games * 10))
buf.save(out)
sys.stdout.write('\\rSelf-play:  50%|bar| 1/2 [00:01<00:01]    ')
sys.stdout.write('\\rSelf-play: 100%|bar| 2/2 [00:02<00:00]    \\n')
print('elapsed 2.00s decisive 1/2 terminations '
      '{{"Termination.CHECKMATE": 1, "Termination.THREEFOLD_REPETITION": 1}}')
# Echo the requested fixed-v5 flags in SUMMARY_JSON, like the
# real binary; the loop cross-checks every one of them.
import json as _json
def _arg(flag): return args[args.index(flag) + 1]
summary = {{
    "games": games, "examples": games * 10, "decisive": 1,
    "terminations": {{"Termination.CHECKMATE": 1,
                      "Termination.THREEFOLD_REPETITION": 1}},
    "seed": int(seed), "sims": int(_arg('--sims')),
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
    "no_resign_fraction": float(_arg('--no-resign-fraction')),
    "model_planes": int(_arg('--model-planes')),
}}
print('SUMMARY_JSON ' + _json.dumps(summary))
print(f'wrote {{games * 10}} examples to {{out}}')
""")
    wrapper = tmp_path / "mock_selfplay"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} {mock} \"$@\"\n")
    wrapper.chmod(0o755)

    cmd = [sys.executable, str(ROOT / "scripts" / "train_loop_rust.py"),
           "--resume", str(resume), "--target-games", "13002",
           "--chunk-games", "2", "--train-steps", "3",
           "--checkpoint-dir", str(ckpt_dir),
           "--replay-path", str(replay_path),
           "--rust-binary", str(wrapper),
           "--forced-playouts", "--forced-budget", "24",
           "--evaluator", "ort", "--mode", "batched",
           "--onnx-path", str(tmp_path / "model.onnx")]
    raw = subprocess.run(cmd, capture_output=True, cwd=ROOT)
    out_stdout = raw.stdout.decode()
    assert raw.returncode == 0, out_stdout + raw.stderr.decode()
    assert "CHUNK-DONE 13002 decisive=50%" in out_stdout
    assert "ALL-DONE 13002" in out_stdout
    # Bar stayed one logical line: \r redraws, single \n at end.
    bar_segment = out_stdout.split("RUST-CHUNK")[1].split("elapsed")[0]
    assert bar_segment.count("\r") == 2
    assert bar_segment.count("\n") == 2  # RUST-CHUNK line + bar end

    new_model, meta = load_checkpoint(ckpt_dir / "checkpoint-013002.pt")
    assert meta["games_played"] == 13002
    metrics = json.loads((ckpt_dir / "checkpoint-013002.json").read_text())
    assert metrics["positions"] == 20 and metrics["engine"] == "rust"
    assert metrics["forced_playouts"] is True
    assert metrics["evaluator"] == "ort" and metrics["lr"] == 0.0005
    # Fixed-v6 instrumentation: per-phase timers cover the whole
    # chunk incl. replay save; per-head grad means + replay ESS.
    phases = metrics["phase_seconds"]
    for phase in ("setup", "export_onnx", "rust_selfplay",
                  "replay_ingest", "training", "probes",
                  "checkpoint_save", "replay_save"):
        assert phases[phase] >= 0, phase
    assert sum(phases.values()) <= metrics["elapsed_seconds"] + 1.0
    assert "phases=" in out_stdout and "replay_save:" in out_stdout
    for key in ("grad_norm_trunk_mean", "grad_norm_policy_mean",
                "grad_norm_value_mean", "grad_norm_value_fc1_mean",
                "grad_norm_value_fc2_mean"):
        assert metrics[key] is not None and metrics[key] > 0, key
    assert metrics["replay_sampling_ess"] > 0
    merged = ReplayBuffer.load(replay_path, capacity=200000)
    assert len(merged) == 30  # 10 seed + 20 rust

    # Resume-safe: same command again = already at target, no re-train.
    out2 = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert out2.returncode == 0, out2.stdout + out2.stderr
    assert "RESUME-SKIP" in out2.stdout and "ALL-DONE 13002" in out2.stdout
    assert "CHUNK-DONE" not in out2.stdout
