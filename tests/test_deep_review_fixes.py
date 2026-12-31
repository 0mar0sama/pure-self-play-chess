"""Deep-review fixes (2026-12-23 F1/F2/F3/F5/F6/F7/F8):
value-head revival (scripts/revive_value_head.py) + gradient flow,
SUMMARY_JSON parser,
full recipe guard + dirichlet-alpha passthrough, NaN guard,
Stockfish fake-Elo suppression, EMA/raw/both measurement weights."""
import copy
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from azchess.config import Config
from azchess.encoding import encode_board, legal_move_indices
from azchess.model import PolicyValueNetwork
from azchess.replay import ReplayBuffer
from azchess.self_play import TrainingExample
from azchess.train import (
    NonFiniteLossError,
    load_checkpoint,
    make_optimizer,
    save_checkpoint,
    select_weights,
    train_step,
    weights_variants,
)

import arena_generic
import stockfish_elo_arena
import tactical_suite
import train_loop_rust
import revive_value_head
from train_loop_rust import (
    RecipeMismatch,
    build_recipe,
    build_rust_command,
    check_recipe_compatibility,
    ensure_finite_metrics,
    parse_args,
    parse_rust_output,
    recipe_allowlist_diff,
    recipe_diff,
)


# ----------------------------------------------------------------------
# 1. Value-head revival (prepared script, copied verbatim into
#    scripts/revive_value_head.py; full proof in
#    scripts/test_revive_value_head.py, run against checkpoint-059400)
# ----------------------------------------------------------------------

def dead_value_checkpoint(with_ema=True, with_optimizer=True):
    """A fixed-v2-shaped checkpoint: channels 1-7 exactly dead."""
    torch.manual_seed(7)
    config = Config(residual_blocks=2, filters=16, value_channels=8,
                    input_planes=18, wdl_head=False)  # legacy fixed-v2 shape
    model = PolicyValueNetwork(config)
    with torch.no_grad():
        model.value_conv.weight[1:] = 0.0
        model.value_bn.weight[1:] = 0.0
        model.value_bn.bias[1:] = 0.0
        model.value_bn.running_mean[1:] = 0.0
        model.value_bn.running_var[1:] = 1e-9  # decayed while inert
        model.value_fc1.weight[:, 64:] = 0.0
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    payload = {
        "model_state_dict": raw,
        "optimizer_state_dict": None,
        "config": config.to_dict(),
        "generation": 42,
        "games_played": 60500,
        "recipe": {"recipe_version": "fixed-v2", "simulations": 128},
        "custom_field": {"keep": "me"},
    }
    if with_ema:
        ema = {k: v.clone() for k, v in raw.items()}
        with torch.no_grad():
            ema["value_conv.weight"][0] *= 0.9
        payload["ema_state_dict"] = ema
    if with_optimizer:
        optimizer = make_optimizer(model, config, lr=5e-4)
        # One step so moments exist; revived slices stay exactly 0.
        loss = model(torch.zeros(4, 18, 8, 8))[1].sum()
        loss.backward()
        optimizer.step()
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return payload


def test_revive_preserves_recipe_and_value_exactly():
    payload = dead_value_checkpoint()
    snapshot = copy.deepcopy(payload)
    new, report = revive_value_head.revive_checkpoint(payload, seed=123)
    # Recipe/config/games preserved EXACTLY (guard passes unchanged);
    # only value_head_revival metadata is added.
    for key in ("config", "games_played", "generation", "recipe",
                "custom_field"):
        assert new[key] == snapshot[key], key
    assert new["recipe"]["recipe_version"] == "fixed-v2"
    assert "value_head_revival" in new
    assert new["optimizer_state_dict"] is not None  # keep default
    for label in ("model_state_dict", "ema_state_dict"):
        state = new[label]
        assert bool((state["value_conv.weight"][1:] != 0).all())
        assert torch.equal(state["value_bn.weight"][1:], torch.ones(7))
        assert torch.equal(state["value_bn.running_var"][1:],
                           torch.ones(7))
        assert torch.equal(state["value_fc1.weight"],
                           snapshot[label]["value_fc1.weight"])
    # Identical conv init in raw and EMA.
    assert torch.equal(new["model_state_dict"]["value_conv.weight"][1:],
                       new["ema_state_dict"]["value_conv.weight"][1:])
    # Bit-identical outputs raw + EMA.
    config = Config.from_dict(payload["config"])
    batch = torch.rand(16, 18, 8, 8)
    for label in ("model_state_dict", "ema_state_dict"):
        before = PolicyValueNetwork(config).eval()
        before.load_state_dict(snapshot[label])
        after = PolicyValueNetwork(config).eval()
        after.load_state_dict(new[label])
        with torch.no_grad():
            logits_b, values_b = before(batch)
            logits_a, values_a = after(batch)
        assert float((values_b - values_a).abs().max()) == 0.0
        assert float((logits_b - logits_a).abs().max()) == 0.0


def test_revive_gradient_flow_not_zeroing():
    """Step 1 fc1 cols nonzero, conv/BN exactly 0 by construction;
    step 2 conv/BN nonzero in every revived channel."""
    payload = dead_value_checkpoint(with_ema=False,
                                    with_optimizer=False)
    new, _ = revive_value_head.revive_checkpoint(payload, seed=123)
    config = Config.from_dict(payload["config"])
    model = PolicyValueNetwork(config)
    model.load_state_dict(new["model_state_dict"])
    optimizer = make_optimizer(model, config, lr=5e-4)
    batch = torch.rand(32, 18, 8, 8)
    targets = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0)
    for step in (1, 2):
        model.train()
        _, values = model(batch)
        loss = 2.0 * torch.nn.functional.mse_loss(values, targets)
        model.zero_grad(set_to_none=True)
        loss.backward()
        fc1 = [float(model.value_fc1.weight.grad[:, c * 64:(c + 1) * 64].norm())
               for c in range(8)]
        conv = [float(model.value_conv.weight.grad[c].norm())
                for c in range(8)]
        gamma = [abs(float(model.value_bn.weight.grad[c]))
                 for c in range(8)]
        if step == 1:
            assert all(g > 0 for g in fc1[1:])
            assert conv[1:] == [0.0] * 7
            assert gamma[1:] == [0.0] * 7
        else:
            assert all(g > 0 for g in fc1[1:])
            assert all(g > 0 for g in conv[1:])
            assert all(g > 0 for g in gamma[1:])
        optimizer.step()


def test_revive_refusals():
    payload = dead_value_checkpoint()
    new, _ = revive_value_head.revive_checkpoint(payload, seed=1)
    with pytest.raises(revive_value_head.Refusal):
        revive_value_head.revive_checkpoint(new, seed=2)
    trained = dead_value_checkpoint()
    trained["model_state_dict"]["value_fc1.weight"][0, 64] = 0.01
    with pytest.raises(revive_value_head.Refusal, match="NOT inert"):
        revive_value_head.revive_checkpoint(trained, seed=1)


# ----------------------------------------------------------------------
# 2. Rust SUMMARY_JSON parser (verbatim binary output format)
# ----------------------------------------------------------------------

# Verbatim shape of rust-engine/examples/selfplay.rs output: header
# line, elapsed line, avg-plies/decisive/terminations line (Rust
# HashMap debug), SUMMARY_JSON (serde_json, compact), wrote line.
VERBATIM_RUST_OUTPUT = (
    "games=100 parallel/worker=17 workers=6 mode=Batched sims=128 "
    "seed=60100 model=checkpoints/grown4x64-fixed-v2/model-current.onnx "
    "evaluator=ort c_puct=0.8 fpu_reduction=0.2 dirichlet_fraction=0.1 "
    "temperature_plies=20 forced_playouts=true forced_budget=12 "
    "forced_uniform_floor=4 no_resign_fraction=0.1 "
    "pool_model=checkpoints/grown4x64-fixed-v2/pool-model.onnx "
    "pool_fraction=0.25\n"
    "elapsed 281.44s  0.355 games/s  37.2 examples/s  7500 evals/s "
    "(1050000 evals, 175000 runs, avg batch 6.0)\n"
    'avg plies 104.6  avg examples/game 104.6  decisive 72/100  '
    'terminations {"Termination.CHECKMATE": 31, '
    '"Termination.THREEFOLD_REPETITION": 28, "resignation": 41}\n'
    'SUMMARY_JSON {"avg_plies":104.6,"carried_visit_fraction_mean":0.37,'
    '"c_puct":0.8,"decisive":72,"dirichlet_alpha":0.3,'
    '"dirichlet_fraction":0.1,"elapsed_s":281.44,"evaluator":"ort",'
    '"examples":10463,"forced_budget":12,"forced_playouts":true,'
    '"forced_uniform_floor":4,"fpu_reduction":0.2,"games":100,'
    '"model":"checkpoints/grown4x64-fixed-v2/model-current.onnx",'
    '"no_resign_fraction":0.1,"no_resign_games":11,'
    '"parallel_per_worker":17,"pool_current_draws":8,'
    '"pool_current_losses":3,"pool_current_wins":14,"pool_fraction":0.25,'
    '"pool_games":25,'
    '"pool_model":"checkpoints/grown4x64-fixed-v2/pool-model.onnx",'
    '"prior_visit_kl_mean":1.7,"recorded_searches":10463,'
    '"resign_min_ply":40,"resign_plies":5,"resign_value":-0.9,"seed":60100,'
    '"sims":128,"temperature":1.0,"temperature_plies":20,'
    '"terminations":{"Termination.CHECKMATE":31,'
    '"Termination.THREEFOLD_REPETITION":28,"resignation":41},'
    '"winning_threefolds":6,"workers":6,"would_resign_drawn":2,'
    '"would_resign_games":5,"would_resign_lost":3,"would_resign_won":0}\n'
    "wrote 10463 examples to "
    "checkpoints/grown4x64-fixed-v2/rust-chunk-060200.npz\n"
)

EXPECTED = {
    "seed": 60100, "sims": 128, "games": 100,
    "model": "checkpoints/grown4x64-fixed-v2/model-current.onnx",
    "dirichlet_alpha": 0.3,
}


def test_parse_summary_json_verbatim():
    stats = parse_rust_output(VERBATIM_RUST_OUTPUT, expected=EXPECTED)
    assert stats["decisive_wins"] == 72
    assert stats["decisive_games"] == 100
    assert stats["decisive_rate"] == pytest.approx(0.72)
    assert stats["positions"] == 10463
    assert stats["terminations"]["Termination.CHECKMATE"] == 31
    summary = stats["rust_summary"]
    # The instrumentation that used to be silently dropped:
    assert summary["pool_games"] == 25
    assert summary["pool_current_wins"] == 14
    assert summary["pool_current_draws"] == 8
    assert summary["pool_current_losses"] == 3
    assert summary["prior_visit_kl_mean"] == pytest.approx(1.7)
    assert summary["carried_visit_fraction_mean"] == pytest.approx(0.37)
    assert summary["no_resign_games"] == 11
    assert summary["would_resign_games"] == 5
    assert summary["winning_threefolds"] == 6
    assert summary["seed"] == 60100 and summary["sims"] == 128


def test_parse_summary_json_cross_check_mismatch_refuses():
    for bad in ({"seed": 1}, {"sims": 64}, {"games": 50},
                {"model": "other.onnx"}, {"dirichlet_alpha": 0.15}):
        expected = {**EXPECTED, **bad}
        with pytest.raises(RuntimeError, match="cross-check"):
            parse_rust_output(VERBATIM_RUST_OUTPUT, expected=expected)


def test_parse_summary_json_malformed_refuses_loudly():
    text = VERBATIM_RUST_OUTPUT.replace(
        '"winning_threefolds":6', '"winning_threefolds":')
    with pytest.raises(RuntimeError, match="SUMMARY_JSON"):
        parse_rust_output(text, expected=EXPECTED)


def test_parse_summary_json_inconsistent_legacy_lines_refuse():
    text = VERBATIM_RUST_OUTPUT.replace("decisive 72/100",
                                        "decisive 71/100")
    with pytest.raises(RuntimeError, match="disagrees"):
        parse_rust_output(text, expected=EXPECTED)
    text = VERBATIM_RUST_OUTPUT.replace("wrote 10463 examples",
                                        "wrote 9999 examples")
    with pytest.raises(RuntimeError, match="disagrees"):
        parse_rust_output(text, expected=EXPECTED)


def test_parse_legacy_output_without_summary_refused():
    # Old binary / mock without SUMMARY_JSON: refused (review v3
    # finding 5 removed the legacy fallback that accepted an
    # unverified binary with the cross-check skipped).
    text = ("elapsed 1s decisive 1/2 terminations "
            '{"Termination.CHECKMATE": 1}\n'
            "pool_games=0 prior_visit_kl=0.1\n"
            "wrote 10 examples to chunk.npz\n")
    with pytest.raises(RuntimeError, match="no SUMMARY_JSON"):
        parse_rust_output(text)


# ----------------------------------------------------------------------
# 3. Full recipe guard + dirichlet-alpha passthrough
# ----------------------------------------------------------------------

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
    return build_recipe(make_args(**overrides), fake_config(),
                        "pool.pt", 54000, 5e-4, "schedule(local)")


def test_recipe_version_is_fixed_v5():
    # Fixed-v6: loop emits fixed-v6; a stored v4 recipe diffs
    # loudly instead of silently continuing.
    assert make_recipe()["recipe_version"] == "fixed-v6"


@pytest.mark.parametrize("overrides", [
    {"simulations": 64},
    {"mirror_augment": False},
    {"ema_decay": 0.998},
    {"value_loss_weight": 2.0},
    {"no_resign_fraction": 0.0},
    {"recency_alpha": 1.0},
    {"grad_clip": 0.5},
    {"batch_size": 256},
    {"train_steps": 120},
    {"chunk_games": 200},
    {"pool_fraction": 0.25},
    {"pool_lag_games": 5000},
    {"replay_capacity": 100000},
    {"dirichlet_alpha": 0.15},
    {"temperature_plies": 16},
])
def test_recipe_guard_covers_all_learning_keys(overrides):
    stored = make_recipe()
    current = make_recipe(**overrides)
    diff = recipe_diff(stored, current)
    assert set(diff) == set(overrides), diff
    with pytest.raises(RecipeMismatch):
        check_recipe_compatibility(stored, current, allow_change=False)
    # Deliberate change still possible with the flag.
    assert check_recipe_compatibility(stored, current, True) == diff


def test_recipe_guard_unknown_stored_key_refuses():
    stored = dict(make_recipe(), mystery_knob=3)
    with pytest.raises(RecipeMismatch, match="mystery_knob"):
        check_recipe_compatibility(stored, make_recipe(), False)


def test_recipe_allowlist_changes_are_loud_but_allowed(capsys):
    # Tightened allowlist (review v3 finding 5): only pool-lag
    # identity + schedule-to-schedule lr may differ; workers /
    # parallel / evaluator / mode are guarded recipe keys now.
    stored = make_recipe()
    current = build_recipe(make_args(), fake_config(),
                           "other-pool.pt", 59400,
                           2.5e-4, "schedule(local)")
    assert set(recipe_diff(stored, current)) == {"lr"}
    allow = recipe_allowlist_diff(stored, current)
    assert {"pool_checkpoint", "pool_games"} <= set(allow)
    assert check_recipe_compatibility(stored, current, False) == {}
    out = capsys.readouterr().out
    assert "WARNING" in out and "allowlisted" in out
    assert "pool_checkpoint" in out and "lr" in out
    # Throughput/evaluator changes refuse without the flag.
    changed = build_recipe(
        make_args(workers=4, parallel=9, evaluator="tract",
                  mode="serial"),
        fake_config(), "pool.pt", 54000, 5e-4, "schedule(local)")
    with pytest.raises(RecipeMismatch):
        check_recipe_compatibility(stored, changed, False)


def test_recipe_partial_stored_refuses_unguarded_keys(capsys):
    # Partial surgery recipe: missing keys refuse (finding 5);
    # surgery must write a full recipe or the change is explicit.
    stored = {"recipe_version": "fixed-v6", "simulations": 128,
              "forced_playouts": True, "forced_budget": 12,
              "forced_uniform_floor": 4, "c_puct": 0.8,
              "fpu_reduction": 0.2, "dirichlet_alpha": 0.3,
              "dirichlet_fraction": 0.1, "temperature_plies": 20,
              "value_channels": 8}
    with pytest.raises(RecipeMismatch, match="missing keys"):
        check_recipe_compatibility(stored, make_recipe(), False)
    assert check_recipe_compatibility(stored, make_recipe(), True) == {}
    out = capsys.readouterr().out
    assert "WARNING" in out and "missing" in out
    assert "mirror_augment" in out  # named, not silently unguarded


def test_rust_command_passes_dirichlet_alpha():
    args = make_args(dirichlet_alpha=0.15)
    cmd = build_rust_command(args, Path("model.onnx"), Path("c.npz"),
                             100, 60100, None)
    joined = " ".join(cmd)
    assert "--dirichlet-alpha 0.15" in joined
    assert "--dirichlet-fraction 0.1" in joined


# ----------------------------------------------------------------------
# 4. NaN guard
# ----------------------------------------------------------------------

def tiny_replay(result=0.0, planes=None):
    import chess
    board = chess.Board()
    idx = np.array(list(legal_move_indices(board).values()),
                   dtype=np.int64)
    probs = np.full(len(idx), 1.0 / len(idx), dtype=np.float32)
    replay = ReplayBuffer(capacity=1000)
    replay.extend([TrainingExample(
        encode_board(board) if planes is None else planes,
        idx, probs, chess.WHITE, result)] * 8)
    return replay


def test_train_step_nan_target_aborts_before_step():
    torch.manual_seed(0)
    config = Config(residual_blocks=1, filters=8, batch_size=8)
    model = PolicyValueNetwork(config)
    before = {k: v.clone() for k, v in model.state_dict().items()
              if v.is_floating_point()}
    optimizer = make_optimizer(model, config)
    with pytest.raises(NonFiniteLossError):
        train_step(model, optimizer, tiny_replay(result=float("nan")),
                   config, rng=random.Random(0))
    for key, value in before.items():
        if "running_" in key:
            continue  # BN buffers update in forward; weights must not
        assert torch.equal(model.state_dict()[key], value), key


def test_train_step_nan_weight_aborts():
    torch.manual_seed(0)
    config = Config(residual_blocks=1, filters=8, batch_size=8)
    model = PolicyValueNetwork(config)
    with torch.no_grad():
        model.value_fc2.weight[0, 0] = float("nan")
    optimizer = make_optimizer(model, config)
    with pytest.raises(NonFiniteLossError):
        train_step(model, optimizer, tiny_replay(),
                   config, rng=random.Random(0))


def test_ensure_finite_metrics():
    ensure_finite_metrics({"loss": 1.0, "policy_loss": 0.5,
                           "value_loss": 0.25, "grad_norm": 0.3}, step=1)
    for bad in ({"loss": float("nan")}, {"value_loss": float("inf")},
                {"grad_norm": float("nan")}):
        metrics = {"loss": 1.0, "policy_loss": 0.5, "value_loss": 0.25,
                   **bad}
        with pytest.raises(NonFiniteLossError):
            ensure_finite_metrics(metrics, step=3)


def test_assert_finite_state_dicts():
    train_loop_rust.assert_finite_state_dicts(
        {"w": torch.ones(2)}, {"w": torch.zeros(2)})
    with pytest.raises(NonFiniteLossError, match="ema"):
        train_loop_rust.assert_finite_state_dicts(
            {"w": torch.ones(2)}, {"w": torch.tensor([float("nan"), 0.0])})
    with pytest.raises(NonFiniteLossError, match="raw"):
        train_loop_rust.assert_finite_state_dicts(
            {"w": torch.tensor([float("inf")])}, None)


# ----------------------------------------------------------------------
# 5. Stockfish fake-Elo suppression
# ----------------------------------------------------------------------

def test_stockfish_floor_score_no_point_elo():
    # The retracted-800 failure mode: 0.5/20 must not print ~684.
    text = stockfish_elo_arena.elo_estimate(1320, 0.025, 20, 0, 1, 19)
    assert "684" not in text
    assert "upper bound" in text
    assert "~" not in text.split("upper bound")[0]
    detail = stockfish_elo_arena.elo_estimate_detail(
        1320, 0.025, 20, 0, 1, 19)
    assert detail["point_elo"] is None
    assert detail["upper_bound_elo"] is not None
    assert detail["upper_bound_elo"] < 1320
    # 0/20 likewise.
    detail = stockfish_elo_arena.elo_estimate_detail(1320, 0.0, 20, 0, 0, 20)
    assert detail["point_elo"] is None
    assert detail["upper_bound_elo"] is not None


def test_stockfish_small_n_no_point_elo():
    detail = stockfish_elo_arena.elo_estimate_detail(
        1320, 0.5, 20, 5, 10, 5)
    assert detail["point_elo"] is None
    assert "suppressed" in detail["text"]


def test_stockfish_point_elo_only_in_range_with_enough_games():
    detail = stockfish_elo_arena.elo_estimate_detail(
        1320, 0.5, 40, 10, 20, 10)
    assert detail["point_elo"] == pytest.approx(1320.0)
    # Boundaries 0.15 / 0.85 at n=40 are allowed.
    low = stockfish_elo_arena.elo_estimate_detail(1320, 0.15, 40, 2, 8, 30)
    assert low["point_elo"] is not None
    high = stockfish_elo_arena.elo_estimate_detail(
        1320, 0.85, 40, 30, 8, 2)
    assert high["point_elo"] is not None
    # Above range: lower bound only, no point.
    detail = stockfish_elo_arena.elo_estimate_detail(
        1320, 0.9, 40, 34, 4, 2)
    assert detail["point_elo"] is None
    assert detail["lower_bound_elo"] is not None
    assert "lower bound" in detail["text"]


# ----------------------------------------------------------------------
# 6. EMA / raw / both measurement weights
# ----------------------------------------------------------------------

def ema_checkpoint(tmp_path, name="ckpt.pt", with_ema=True):
    torch.manual_seed(11)
    config = Config(residual_blocks=1, filters=8, value_channels=8)
    model = PolicyValueNetwork(config)
    extra = {}
    if with_ema:
        ema = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            ema["value_fc2.bias"][0] += 0.5  # EMA measurably different (win row; constant shift is softmax-invariant)
        extra["ema_state_dict"] = ema
    path = tmp_path / name
    save_checkpoint(path, model, generation=1, games_played=60100,
                    extra=extra)
    return path


def test_select_weights_default_ema_else_raw(tmp_path):
    path = ema_checkpoint(tmp_path)
    model, ckpt = load_checkpoint(path)
    raw_bias = float(model.value_fc2.bias.detach()[0])
    assert select_weights(model, ckpt, None) == "ema"
    assert float(model.value_fc2.bias.detach()[0]) == pytest.approx(raw_bias + 0.5)
    model, ckpt = load_checkpoint(path)
    assert select_weights(model, ckpt, "raw") == "raw"
    assert float(model.value_fc2.bias.detach()[0]) == pytest.approx(raw_bias)
    # No EMA: default falls back to raw; explicit ema refuses loudly.
    path = ema_checkpoint(tmp_path, "noema.pt", with_ema=False)
    model, ckpt = load_checkpoint(path)
    assert select_weights(model, ckpt, None) == "raw"
    with pytest.raises(ValueError, match="ema_state_dict"):
        select_weights(model, ckpt, "ema")
    assert weights_variants("both") == ["ema", "raw"]
    assert weights_variants(None) == [None]
    assert weights_variants("raw") == ["raw"]


def test_measurement_weights_cli_defaults():
    args = arena_generic.parse_args(["--a", "a.pt", "--b", "b.pt"])
    assert args.weights is None  # auto: EMA if present else raw
    assert args.weights_a is None and args.weights_b is None
    args = arena_generic.parse_args(
        ["--a", "a.pt", "--b", "b.pt", "--weights", "both"])
    assert args.weights == "both"
    args = tactical_suite.parse_args(["c.pt", "--weights", "both"])
    assert args.weights == "both"
    args = stockfish_elo_arena.parse_args(
        ["--checkpoint", "c.pt", "--engine", "sf", "--weights", "ema"])
    assert args.weights == "ema"
    with pytest.raises(SystemExit):
        arena_generic.parse_args(
            ["--a", "a.pt", "--b", "b.pt", "--weights", "both",
             "--weights-a", "ema"])


def test_tactical_both_reports_ema_and_raw(tmp_path):
    path = ema_checkpoint(tmp_path)
    results = tactical_suite.run_checkpoint_both(
        str(path), [1], weights="both")
    assert [r["weights_actual"] for r in results] == ["ema", "raw"]
    assert all(r["weights_requested"] == "both" for r in results)
    assert all(r["has_ema"] for r in results)
    # EMA value differs (bias shifted), proving different nets measured.
    assert results[0]["start_value"] != results[1]["start_value"]
    # Default (auto) on EMA checkpoint measures EMA; on no-EMA, raw.
    auto = tactical_suite.run_checkpoint_both(str(path), [1], weights=None)
    assert [r["weights_actual"] for r in auto] == ["ema"]
    noema = ema_checkpoint(tmp_path, "noema2.pt", with_ema=False)
    both = tactical_suite.run_checkpoint_both(
        str(noema), [1], weights="both")
    assert len(both) == 1 and both[0]["weights_actual"] == "raw"


def test_arena_both_and_raw_vs_ema(tmp_path, capsys):
    a = ema_checkpoint(tmp_path, "a.pt")
    b = ema_checkpoint(tmp_path, "b.pt")
    out = tmp_path / "arena.jsonl"
    rc = arena_generic.main([
        "--a", str(a), "--b", str(b), "--games", "2", "--sims", "1",
        "--temperature-plies", "2", "--weights", "both",
        "--out", str(out)])
    assert rc == 0
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    headers = [l for l in lines if l["type"] == "header"]
    assert len(headers) == 2
    assert [(h["weights_a_actual"], h["weights_b_actual"])
            for h in headers] == [("ema", "ema"), ("raw", "raw")]
    assert all(h["weights_requested"] == "both" for h in headers)
    summaries = [l for l in capsys.readouterr().out.splitlines()
                 if l.startswith("ARENA-RESULT ")]
    assert len(summaries) == 2

    # Raw-vs-EMA of the same checkpoint (the review's sizing match).
    rc = arena_generic.main([
        "--a", str(a), "--b", str(a), "--games", "2", "--sims", "1",
        "--temperature-plies", "2",
        "--weights-a", "ema", "--weights-b", "raw"])
    assert rc == 0
    summary = json.loads([l for l in capsys.readouterr().out.splitlines()
                          if l.startswith("ARENA-RESULT ")][0]
                         .removeprefix("ARENA-RESULT "))
    assert summary["weights_a_actual"] == "ema"
    assert summary["weights_b_actual"] == "raw"


def test_parse_summary_json_real_f32_serialization_regression():
    # Regression 2026-12-23: chunk 60,600 crashed because Rust
    # serializes f32 constants (0.8 -> 0.800000011920929) and the
    # cross-check demanded abs_tol=1e-12. Real values from Omar's
    # pasted logs must pass; real changes must still refuse.
    text = VERBATIM_RUST_OUTPUT
    for clean, f32 in [
        ('"c_puct":0.8', '"c_puct":0.800000011920929'),
        ('"dirichlet_alpha":0.3', '"dirichlet_alpha":0.30000001192092896'),
        ('"dirichlet_fraction":0.1',
         '"dirichlet_fraction":0.10000000149011612'),
        ('"fpu_reduction":0.2', '"fpu_reduction":0.20000000298023224'),
        ('"no_resign_fraction":0.1',
         '"no_resign_fraction":0.10000000149011612'),
        ('"pool_fraction":0.25', '"pool_fraction":0.25'),
        ('"resign_value":-0.9', '"resign_value":-0.8999999761581421'),
    ]:
        assert clean in text, clean
        text = text.replace(clean, f32)
    expected = {**EXPECTED, "c_puct": 0.8, "dirichlet_fraction": 0.1,
                "fpu_reduction": 0.2, "no_resign_fraction": 0.1,
                "pool_fraction": 0.25, "resign_value": -0.9,
                "forced_playouts": True}
    stats = parse_rust_output(text, expected=expected)
    assert stats["rust_summary"]["c_puct"] == 0.800000011920929
    # Real recipe changes still refuse, incl. bool/int confusion:
    for bad in ({"c_puct": 1.5}, {"fpu_reduction": 0.0},
                {"resign_value": -0.8}, {"forced_playouts": 1},
                {"sims": 64}):
        with pytest.raises(RuntimeError, match="cross-check"):
            parse_rust_output(text, expected={**expected, **bad})
