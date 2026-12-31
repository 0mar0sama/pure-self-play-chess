"""Prove the value-head revival on the local 59,400 fixture.

Throwaway verification only: nothing here is trained into any
lineage, no checkpoint in the repo is modified (revived copies go to
a temp dir), and the synthetic targets below exist only to make
gradients nonzero so their flow can be measured.

Checks:
  (a) value output identical before/after, raw and EMA, on real
      positions (start, mate-in-1, random-playout positions) and
      random binary planes; also in train mode (BN batch stats).
  (b) policy logits identical before/after.
  (c) gradient flow after revival: step 1 fc1 columns 1-7 nonzero,
      conv/BN exactly 0 (by construction); step 2 conv/BN nonzero.
      Per-channel grad norms printed.
  (d) before revival, all channel 1-7 grads exactly 0 (finding F1
      reproduced).
  Plus: refusal on an already-revived checkpoint, determinism,
  config/games/recipe preservation, optimizer keep/drop handling
  (including refusal when a revived-slice Adam moment is nonzero).

Run with the repo venv, e.g.:
    ~/workspace/pure-self-play-chess/.venv/bin/python \
        test_revive_value_head.py
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = Path.home() / "workspace" / "pure-self-play-chess"
MATE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"


def load_revive_module():
    spec = importlib.util.spec_from_file_location(
        "revive_value_head", HERE / "revive_value_head.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def real_positions(count: int = 126, seed: int = 20261223) -> torch.Tensor:
    """Start + mate-in-1 + random-playout positions (test fixture only)."""
    from azchess.encoding import encode_board

    rng = random.Random(seed)
    boards = [chess.Board(), chess.Board(MATE_FEN)]
    while len(boards) < count + 2:
        board = chess.Board()
        for _ in range(rng.randrange(0, 80)):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(rng.choice(moves))
        if not board.is_game_over():
            boards.append(board)
    return torch.stack([torch.from_numpy(encode_board(b, input_planes=18)) for b in boards])  # legacy fixture


def channel_grad_norms(model) -> dict[str, list[float]]:
    """Per-value-channel grad norms (0.0 where grad is None)."""
    def norm(t):
        return float(t.norm()) if t is not None else 0.0

    fc1 = model.value_fc1.weight.grad
    conv = model.value_conv.weight.grad
    gamma = model.value_bn.weight.grad
    beta = model.value_bn.bias.grad
    channels = model.value_conv.weight.shape[0]
    return {
        "fc1_cols": [norm(fc1[:, c * 64:(c + 1) * 64]) if fc1 is not None
                     else 0.0 for c in range(channels)],
        "conv": [norm(conv[c]) if conv is not None else 0.0
                 for c in range(channels)],
        "bn_gamma": [abs(float(gamma[c])) if gamma is not None else 0.0
                     for c in range(channels)],
        "bn_beta": [abs(float(beta[c])) if beta is not None else 0.0
                    for c in range(channels)],
    }


def print_grad_table(title: str, norms: dict[str, list[float]]) -> None:
    print(f"  {title}")
    print("    channel: " + " ".join(f"{c:>10d}" for c in range(8)))
    for name, values in norms.items():
        print(f"    {name:>8}: " + " ".join(f"{v:10.3e}" for v in values))


def value_loss_backward(model, batch, targets):
    """One backward of the recipe's value term: 2.0 * MSE."""
    model.train()
    _, values = model(batch)
    loss = 2.0 * F.mse_loss(values, targets)
    model.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss.item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(DEFAULT_REPO))
    parser.add_argument("--fixture", default=None,
                        help="default: <repo>/checkpoints/"
                             "grown4x64-fixed-v2/checkpoint-059400.pt")
    args = parser.parse_args()
    repo = Path(args.repo)
    fixture = Path(args.fixture) if args.fixture else (
        repo / "checkpoints" / "grown4x64-fixed-v2" / "checkpoint-059400.pt")
    sys.path.insert(0, str(repo / "src"))
    from azchess.train import load_checkpoint, make_optimizer

    revive = load_revive_module()
    torch.manual_seed(0)
    print(f"fixture: {fixture}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out1, out2 = tmp / "revived1.pt", tmp / "revived2.pt"
        for out in (out1, out2):
            result = subprocess.run(
                [sys.executable, str(HERE / "revive_value_head.py"),
                 "--in", str(fixture), "--out", str(out)],
                capture_output=True, text=True)
            print(result.stdout, end="")
            assert result.returncode == 0, result.stderr

        # Determinism + refusal on already-revived.
        p1 = torch.load(out1, map_location="cpu", weights_only=False)
        p2 = torch.load(out2, map_location="cpu", weights_only=False)
        assert all(torch.equal(p1["model_state_dict"][k],
                               p2["model_state_dict"][k])
                   for k in p1["model_state_dict"])
        print("PASS determinism: two runs, identical tensors")
        result = subprocess.run(
            [sys.executable, str(HERE / "revive_value_head.py"),
             "--in", str(out1), "--out", str(tmp / "again.pt")],
            capture_output=True, text=True)
        assert result.returncode != 0 and "refusing" in (
            result.stdout + result.stderr), result.stdout + result.stderr
        print("PASS refusal: already-revived checkpoint rejected "
              "(metadata guard)")
        stripped = copy.deepcopy(p1)
        del stripped["value_head_revival"]
        try:
            revive.revive_checkpoint(stripped)
        except revive.Refusal as exc:
            assert "NOT inert" in str(exc), exc
            print(f"PASS refusal without metadata (inert check): {exc}")
        else:
            raise AssertionError("revived weights passed the inert check")

        # Preservation of payload + untouched tensors.
        orig = torch.load(fixture, map_location="cpu", weights_only=False)
        for key in ("config", "games_played", "generation", "recipe"):
            assert p1[key] == orig[key], f"{key} changed"
        changed = {k for k in orig["model_state_dict"]
                   if not torch.equal(orig["model_state_dict"][k],
                                      p1["model_state_dict"][k])}
        # Only the revived value-head slices may change.  In the
        # 59,400 surgery fixture BN bias/running stats already hold
        # 0/0/1, so only conv + gamma differ; in a real trained
        # checkpoint (e.g. 060500) running_var[1:] has decayed to ~0
        # and its reset to 1 also shows up here -- that reset is the
        # point, not a preservation failure.  value_fc1 must never
        # change (asserted below).
        allowed_changed = {"value_conv.weight", "value_bn.weight",
                           "value_bn.bias", "value_bn.running_mean",
                           "value_bn.running_var"}
        assert changed <= allowed_changed, changed
        assert {"value_conv.weight", "value_bn.weight"} <= changed, changed
        assert torch.equal(orig["model_state_dict"]["value_fc1.weight"],
                           p1["model_state_dict"]["value_fc1.weight"])
        assert torch.equal(orig["model_state_dict"]["value_conv.weight"][0],
                           p1["model_state_dict"]["value_conv.weight"][0])
        print(f"PASS preservation: config/games/generation/recipe exact; "
              f"only {sorted(changed)} changed (revived slices only; "
              "running_var reset included on trained checkpoints)")

        # (a)+(b) eval-mode identity, raw.
        before, _ = load_checkpoint(fixture)
        after, _ = load_checkpoint(out1)
        before.eval(); after.eval()
        real = real_positions()
        gen = torch.Generator().manual_seed(1)
        random_planes = (torch.rand(128, 18, 8, 8, generator=gen) > 0.5).float()
        with torch.no_grad():
            for label, batch in (("real", real), ("random", random_planes)):
                logits_b, values_b = before(batch)
                logits_a, values_a = after(batch)
                dv = float((values_b - values_a).abs().max())
                dp = float((logits_b - logits_a).abs().max())
                print(f"  eval {label} n={len(batch)}: "
                      f"max|dvalue|={dv:.3e} max|dpolicy_logits|={dp:.3e}")
                assert dv == 0.0 and dp == 0.0
        print("PASS (a)+(b) raw eval: value and policy bit-identical")

        # (a)+(b) EMA: fixture has no EMA (surgery checkpoint), so
        # synthesise EMA=raw exactly as the loop's init_ema does,
        # then revive both and compare EMA before/after.
        payload = copy.deepcopy(orig)
        payload["ema_state_dict"] = copy.deepcopy(orig["model_state_dict"])
        # Simulate decayed running_var in both, as after training chunks.
        for state in (payload["model_state_dict"], payload["ema_state_dict"]):
            state["value_bn.running_var"][1:] = 1e-9
        revived_payload, report = revive.revive_checkpoint(payload)
        for state in (revived_payload["model_state_dict"],
                      revived_payload["ema_state_dict"]):
            assert torch.equal(state["value_bn.running_var"][1:],
                               torch.ones(7))
            assert torch.equal(state["value_bn.weight"][1:], torch.ones(7))
        assert torch.equal(
            revived_payload["model_state_dict"]["value_conv.weight"][1:],
            revived_payload["ema_state_dict"]["value_conv.weight"][1:])
        print(f"PASS EMA: running_var 1e-9 -> 1 reset in raw and EMA; "
              f"identical conv init in both (norms "
              f"{[round(n, 3) for n in report['conv_init_norms']]})")
        ema_before = copy.deepcopy(before)
        ema_before.load_state_dict(payload["ema_state_dict"]); ema_before.eval()
        ema_after = copy.deepcopy(before)
        ema_after.load_state_dict(revived_payload["ema_state_dict"])
        ema_after.eval()
        with torch.no_grad():
            for label, batch in (("real", real), ("random", random_planes)):
                logits_b, values_b = ema_before(batch)
                logits_a, values_a = ema_after(batch)
                dv = float((values_b - values_a).abs().max())
                dp = float((logits_b - logits_a).abs().max())
                print(f"  EMA eval {label} n={len(batch)}: "
                      f"max|dvalue|={dv:.3e} max|dpolicy_logits|={dp:.3e}")
                assert dv == 0.0 and dp == 0.0
        print("PASS (a)+(b) EMA eval: value and policy bit-identical")

        # Train-mode identity (BN batch stats; copies, stats mutate).
        train_before, train_after = copy.deepcopy(before), copy.deepcopy(after)
        train_before.train(); train_after.train()
        with torch.no_grad():
            logits_b, values_b = train_before(real)
            logits_a, values_a = train_after(real)
        dv = float((values_b - values_a).abs().max())
        dp = float((logits_b - logits_a).abs().max())
        print(f"  train-mode real n={len(real)}: max|dvalue|={dv:.3e} "
              f"max|dpolicy_logits|={dp:.3e}")
        assert dv == 0.0 and dp == 0.0
        print("PASS train mode: value and policy bit-identical")

        # (d) F1 reproduced, then (c) gradient flow after revival.
        batch = real
        gen = torch.Generator().manual_seed(2)
        targets = torch.rand(len(batch), generator=gen) * 2 - 1

        inert_model, _ = load_checkpoint(fixture)
        loss = value_loss_backward(inert_model, batch, targets)
        norms = channel_grad_norms(inert_model)
        print(f"  before revival: value loss={loss:.4f}")
        print_grad_table("grad norms BEFORE revival (F1)", norms)
        for name, values in norms.items():
            assert values[0] > 0, f"{name} channel 0 grad should be nonzero"
            assert all(v == 0.0 for v in values[1:]), (name, values)
        print("PASS (d) F1 reproduced: channels 1-7 grads exactly 0, "
              "channel 0 alive")

        model, _ = load_checkpoint(out1)
        optimizer = make_optimizer(model, model.config, lr=5e-4)
        for step in (1, 2):
            loss = value_loss_backward(model, batch, targets)
            norms = channel_grad_norms(model)
            total = float(torch.sqrt(sum(
                p.grad.norm() ** 2 for p in model.parameters()
                if p.grad is not None)))
            print(f"  after revival step {step}: value loss={loss:.4f} "
                  f"total grad norm (pre-clip)={total:.4f}")
            print_grad_table(f"grad norms step {step}", norms)
            if step == 1:
                assert all(v > 0 for v in norms["fc1_cols"][1:])
                for name in ("conv", "bn_gamma", "bn_beta"):
                    assert all(v == 0.0 for v in norms[name][1:]), name
                print("PASS (c) step 1: fc1 cols 1-7 nonzero; conv/BN "
                      "exactly 0 by construction (upstream delta still "
                      "passes through zero fc1 columns)")
            else:
                for name in ("fc1_cols", "conv", "bn_gamma", "bn_beta"):
                    assert all(v > 0 for v in norms[name][1:]), (name, norms)
                print("PASS (c) step 2: fc1, conv, BN gamma and beta all "
                      "nonzero in every revived channel")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1:
                cols = model.value_fc1.weight.detach()[:, 64:]
                print(f"  after optimizer step 1: fc1 cols 1-7 norm="
                      f"{float(cols.norm()):.4f} max|.|="
                      f"{float(cols.abs().max()):.3e} (fresh Adam: "
                      "lr*sign, 5e-4)")

        # Optimizer keep/drop on a synthetic trained optimizer state.
        opt_model, _ = load_checkpoint(fixture)
        opt = make_optimizer(opt_model, opt_model.config, lr=5e-4)
        value_loss_backward(opt_model, batch, targets)
        torch.nn.utils.clip_grad_norm_(opt_model.parameters(), 1.0)
        opt.step()  # revived slices: grad 0, moments stay 0
        payload = copy.deepcopy(orig)
        payload["optimizer_state_dict"] = opt.state_dict()
        kept, report = revive.revive_checkpoint(payload, optimizer="keep")
        assert kept["optimizer_state_dict"] is not None
        print(f"PASS optimizer keep: moments verified, report={report['optimizer']}")
        dropped, _ = revive.revive_checkpoint(payload, optimizer="drop")
        assert dropped["optimizer_state_dict"] is None
        print("PASS optimizer drop: state set to None (fresh on resume)")
        tampered = copy.deepcopy(payload)
        # value_fc1 is in the decay group; find its state entry via the
        # same reconstruction the script uses, then poison a dead column.
        order, _ = revive._optimizer_param_order(orig["model_state_dict"])
        entry = tampered["optimizer_state_dict"]["state"][
            order.index("value_fc1.weight")]
        entry["exp_avg"][0, 100] = 1e-3
        try:
            revive.revive_checkpoint(tampered, optimizer="keep")
        except revive.Refusal as exc:
            print(f"PASS optimizer refusal: {exc}")
        else:
            raise AssertionError("tampered moment was not refused")

    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
