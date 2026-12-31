"""Fixed-v6 integration (review v4; slices A+B already landed).

Recipe bump + guarded v6 keys + the one deliberate fixed-v5 ->
fixed-v6 resume seam (78,200), stored-npz replay save with
load-compat both ways, parallel fresh-root FPU anchor,
delta/forced SUMMARY instrumentation lifted into stats, and
pool EMA BN-buffer copy on export.
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_loop_rust as loop
from azchess.config import Config
from azchess.encoding import encode_board, legal_move_indices
from azchess.model import PolicyValueNetwork
from azchess.parallel import ParallelSelfPlay
from azchess.replay import ReplayBuffer
from azchess.self_play import TrainingExample


def make_recipe(**overrides):
    args = loop.parse_args(["--resume", "c.pt", "--target-games", "100000",
                            "--pool-checkpoint", "pool.pt"])
    for key, value in overrides.items():
        setattr(args, key, value)
    config = SimpleNamespace(value_channels=8, input_planes=20,
                             wdl_head=True, recency_alpha=0.5,
                             grad_clip=1.0)
    return loop.build_recipe(args, config, Path("pool.pt"), 75200,
                             2.5e-4, "schedule(train.lr_for_games)")


def v5_recipe(**overrides):
    """Stored fixed-v5 recipe as the 78,200 checkpoint carries it:
    current recipe minus v6 keys, version forced back."""
    recipe = make_recipe(**overrides)
    for key in loop.RECIPE_V6_KEYS:
        recipe.pop(key)
    recipe["recipe_version"] = "fixed-v5"
    return recipe


# -- 1. recipe bump + guard keys + seam --------------------------------------

def test_defaults_and_recipe_are_fixed_v6():
    args = loop.parse_args(["--resume", "c.pt", "--target-games", "100000"])
    assert loop.RECIPE_VERSION == "fixed-v6"
    assert args.checkpoint_dir == "checkpoints/grown4x64-fixed-v6"
    assert args.replay_path == (
        "checkpoints/grown4x64-fixed-v6/replay-buffer.npz")
    recipe = make_recipe()
    assert recipe["recipe_version"] == "fixed-v6"
    for key, value in loop.RECIPE_V6_KEYS.items():
        assert recipe[key] == value, key
    # The six switches the integration was asked to guard.
    assert recipe["recency_sampling"] == "cohort_age"
    assert recipe["mirror_castling"] == "drop_own_castling_renormalize"
    assert recipe["terminal_recording"] == (
        "value_only_terminal_and_resign_root")
    assert recipe["pool_root_q_valid"] is False
    assert recipe["fresh_root_fpu_anchor"] == "expansion_value"
    assert recipe["forced_ranking_priors"] == "clean_base_priors"
    assert recipe["ema_bn_buffers"] == "copy_raw"


@pytest.mark.parametrize("key", sorted(loop.RECIPE_V6_KEYS))
def test_v6_keys_are_guarded(key):
    stored = make_recipe()
    current = dict(stored)
    current[key] = "something-else" if isinstance(
        stored[key], str) else True
    with pytest.raises(loop.RecipeMismatch, match=key):
        loop.check_recipe_compatibility(stored, current, False)


def test_v5_to_v6_seam_accepted_loudly(capsys):
    # The 78,200 resume: stored v5, current v6, nothing else moved
    # (pool identity + schedule lr may also move, allowlisted).
    current = make_recipe()
    current["pool_checkpoint"] = "newer-pool.pt"
    current["pool_games"] = 75200
    assert loop.check_recipe_compatibility(
        v5_recipe(), current, False, games_played=78200) == {}
    out = capsys.readouterr().out
    assert "RECIPE-SEAM" in out and "fixed-v5 -> fixed-v6" in out
    assert "78200" in out


def test_seam_refuses_any_other_mismatch():
    current = make_recipe()
    # v5 + a real recipe change: not the seam.
    with pytest.raises(loop.RecipeMismatch, match="simulations"):
        loop.check_recipe_compatibility(
            v5_recipe(simulations=64), current, False,
            games_played=78200)
    # v5 missing a non-v6 key: partial recipe, not the seam.
    partial = v5_recipe()
    partial.pop("mirror_augment")
    with pytest.raises(loop.RecipeMismatch, match="missing keys"):
        loop.check_recipe_compatibility(
            partial, current, False, games_played=78200)
    # v5 carrying a WRONG v6-key value: guarded diff, not the seam.
    wrong = v5_recipe()
    wrong["recency_sampling"] = "example_rank"
    with pytest.raises(loop.RecipeMismatch, match="recency_sampling"):
        loop.check_recipe_compatibility(
            wrong, current, False, games_played=78200)
    # Other version transitions never seam.
    for version in ("fixed-v4", "fixed-v2", "fixed-v7"):
        stored = v5_recipe()
        stored["recipe_version"] = version
        with pytest.raises(loop.RecipeMismatch):
            loop.check_recipe_compatibility(
                stored, current, False, games_played=78200)
    # Stored v6 missing a v6 key: partial, refuses.
    stored_v6 = make_recipe()
    stored_v6.pop("mirror_castling")
    with pytest.raises(loop.RecipeMismatch, match="missing keys"):
        loop.check_recipe_compatibility(stored_v6, current, False)
    # Explicit --allow-recipe-change still overrides, loudly.
    assert loop.check_recipe_compatibility(
        v5_recipe(simulations=64), current, True,
        games_played=78200)


# -- 2. replay save: stored npz, load compat both ways ------------------------

def _buffer(n=20):
    board = chess.Board()
    idx = np.array(sorted(legal_move_indices(board).values()),
                   dtype=np.int64)
    probs = np.full(len(idx), 1.0 / len(idx), dtype=np.float32)
    replay = ReplayBuffer(capacity=1000, mirror_augment=False)
    replay.extend([TrainingExample(
        encode_board(board), idx, probs, chess.WHITE, 1.0)] * n)
    return replay


def test_replay_save_is_stored_and_roundtrips(tmp_path):
    path = tmp_path / "replay-buffer.npz"
    _buffer().save(path)
    with zipfile.ZipFile(path) as archive:
        methods = {info.compress_type for info in archive.infolist()}
    assert methods == {zipfile.ZIP_STORED}  # no deflate pass
    loaded = ReplayBuffer.load(path)
    assert len(loaded) == 20
    assert all(e.result == 1.0 for e in loaded.examples)
    # No tmp litter left behind.
    assert [p.name for p in tmp_path.iterdir()] == ["replay-buffer.npz"]
    # Overwrite in place (the per-chunk path) works.
    _buffer(5).save(path)
    assert len(ReplayBuffer.load(path)) == 5


def test_replay_loads_legacy_compressed_npz(tmp_path):
    path = tmp_path / "legacy.npz"
    _buffer().save(path)
    data = dict(np.load(path))
    legacy = tmp_path / "legacy-compressed.npz"
    np.savez_compressed(legacy, **data)  # pre-v6 on-disk format
    with zipfile.ZipFile(legacy) as archive:
        assert {i.compress_type for i in archive.infolist()} == {
            zipfile.ZIP_DEFLATED}
    assert len(ReplayBuffer.load(legacy)) == 20


# -- 3. parallel fresh-root anchor --------------------------------------------

class _ConstantEvaluator:
    def __init__(self, value):
        self.value = value

    def evaluate_batch(self, boards):
        out = []
        for board in boards:
            moves = list(board.legal_moves)
            out.append(({m: 1.0 / len(moves) for m in moves},
                        self.value))
        return out


def test_parallel_fresh_root_and_leaf_anchors():
    config = Config(simulations=4)
    player = ParallelSelfPlay(_ConstantEvaluator(0.75), config,
                              show_progress=False)
    state = player._new_state()
    player._initialize_roots([state])
    assert state.root is not None
    assert state.root.fpu_anchor == pytest.approx(0.75)
    assert state.root.fpu_parent_q == pytest.approx(0.75)
    assert state.root.visit_count == 0  # anchor is not a seeded visit
    # Interior leaf expansion anchors too.
    player._simulate_once([state])
    anchored = [c for c in state.root.children.values()
                if c.is_expanded]
    assert anchored
    assert all(c.fpu_anchor == pytest.approx(0.75) for c in anchored)


# -- 4. SUMMARY instrumentation into stats/metrics ----------------------------

def _summary_text(**extra):
    summary = {
        "games": 100, "examples": 10000, "decisive": 40,
        "terminations": {"Termination.CHECKMATE": 40},
        "seed": 78200, "sims": 128,
        "delta_instrumented_searches": 9000,
        "searches_with_carried": 8000,
        "delta_total_disagreements": 800,
        "delta_total_disagreement_rate": 0.1,
        "delta_q_disagreements": 1800,
        "delta_q_disagreement_rate": 0.2,
        "forced_moves": 5000,
        "forced_revisited_moves": 1000,
        "forced_revisit_rate": 0.2,
        "forced_revisit_extra_visits": 3000,
        "dynamic_queue": False,
    }
    summary.update(extra)
    return (f"decisive 40/100\nSUMMARY_JSON {json.dumps(summary)}\n"
            "wrote 10000 examples to chunk.npz\n")


def test_summary_instrumentation_lifted_top_level():
    stats = loop.parse_rust_output(_summary_text())
    for key in loop.SUMMARY_INSTRUMENTATION_KEYS:
        assert stats[key] == stats["rust_summary"][key], key
        assert loop.summary_metric(stats, key) == stats[key]
    assert stats["delta_q_disagreement_rate"] == pytest.approx(0.2)
    assert stats["forced_revisit_rate"] == pytest.approx(0.2)
    assert stats["dynamic_queue"] is False


def test_summary_instrumentation_absent_is_none_not_silent():
    summary = {"games": 1, "examples": 10, "decisive": 1,
               "terminations": {}, "seed": 1, "sims": 128}
    text = f"SUMMARY_JSON {json.dumps(summary)}\nwrote 10 examples\n"
    stats = loop.parse_rust_output(text)
    assert all(stats[key] is None
               for key in loop.SUMMARY_INSTRUMENTATION_KEYS)


@pytest.mark.parametrize("extra", [
    {"delta_q_disagreement_rate": 1.5},
    {"forced_revisit_rate": float("nan")},
    {"forced_moves": -1},
    {"delta_total_disagreements": 1.5},
    {"dynamic_queue": "yes"},
])
def test_summary_instrumentation_garbage_refused(extra):
    with pytest.raises(RuntimeError, match="SUMMARY_JSON"):
        loop.parse_rust_output(_summary_text(**extra))


# -- 5. pool EMA BN copy on load_pool_onnx ------------------------------------

def test_pool_export_copies_raw_bn_buffers(tmp_path, monkeypatch):
    config = Config(residual_blocks=1, filters=8)
    model = PolicyValueNetwork(config)
    raw = model.state_dict()
    bn_keys = [k for k in raw if k.endswith(
        (".running_mean", ".running_var"))]
    assert bn_keys
    # Pre-v6 EMA: averaged (here: shifted) BN buffers.
    ema = {k: v.clone() for k, v in raw.items()}
    for key in bn_keys:
        ema[key] = ema[key] + 5.0
    checkpoint = tmp_path / "checkpoint-075200.pt"
    checkpoint.write_bytes(b"pool")
    pool_onnx = tmp_path / "pool-model.onnx"
    exported = {}

    monkeypatch.setattr(
        loop, "load_checkpoint",
        lambda path, device="cpu": (
            model, {"games_played": 75200, "ema_state_dict": ema}))

    def fake_export(model_, state, out):
        exported["state"] = state
        Path(out).write_bytes(b"onnx")

    monkeypatch.setattr(loop, "export_weights_onnx", fake_export)
    assert loop.load_pool_onnx(checkpoint, pool_onnx) == (75200, 20)
    for key in bn_keys:
        assert torch.equal(exported["state"][key], raw[key]), key
    # Loaded checkpoint dict not mutated by the copy.
    for key in bn_keys:
        assert torch.equal(ema[key], raw[key] + 5.0), key
    # Sidecar records the BN semantics; a pre-v6 sidecar (no key)
    # must not satisfy the export cache.
    sidecar = tmp_path / "pool-model.onnx.json"
    cached = json.loads(sidecar.read_text())
    assert cached["ema_bn_buffers"] == "copy_raw"
    assert loop.load_pool_onnx(checkpoint, pool_onnx) == (75200, 20)
    cached.pop("ema_bn_buffers")
    sidecar.write_text(json.dumps(cached))
    exported.clear()
    assert loop.load_pool_onnx(checkpoint, pool_onnx) == (75200, 20)
    assert "state" in exported  # re-exported, cache refused
