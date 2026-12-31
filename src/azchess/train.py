from __future__ import annotations

import copy
import inspect
import math
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .model import PolicyValueNetwork
from .replay import ReplayBuffer


class NonFiniteLossError(RuntimeError):
    """Training produced a non-finite loss/gradient.

    Raised BEFORE the optimizer step (and, in the training loop,
    before EMA adoption / checkpoint save) so a NaN can never be
    baked into a checkpoint and adopted by every later restart
    (2026-12-23 deep review F7).  Model weights are unstepped;
    BatchNorm running buffers may already have updated in the
    forward pass, which is another reason to abort the run rather
    than skip the batch.
    """


# Fixed-v5 value-loss constants (2026-12-23 review v3 #3).
#
# VALUE_LOSS_WEIGHT: 2.0 -> 1.0.  With WDL cross-entropy the
# gradient wrt the scalar value direction, relative to the old
# MSE gradient 2*(v-z), is weight / (2*(1-v^2)) in the surgery
# parametrization (see wdl_loss): weight 2.0 gives 1.0x at v=0 but
# 2.8x at |v|=0.8 and 5.3x at |v|=0.9 -- exactly where the
# single-game outcome label z is least trustworthy (a won position
# later blundered into a threefold draw teaches "winning =
# drawish" with the largest gradient).  Weight 1.0 halves that
# amplification (0.5x at v=0, 1.4x at |v|=0.8, 2.6x at |v|=0.9)
# and puts the value term at ~20% of the optimized loss (policy
# CE ~2.50 vs 1.0 * WDL CE ~0.62 at 72,800) instead of ~33%.
# train_step reads config.value_loss_weight when present
# (config.py default is 1.0 as of fixed-v5, and the loop recipe
# records/guards 1.0 -- integrated, no seam).  The fallback below
# only applies to config objects without the field.
VALUE_LOSS_WEIGHT = 1.0

# Root-Q lambda blend (pre-registered, review v3 #3): value target
# z' = (1-lambda)*z + lambda*root_q where root_q was stored
# (root_q_valid), z unchanged otherwise.  root_q is the net's own
# search value at the root (fresh, forced-excluded visit-weighted
# mean, side-to-move perspective -- same sign convention as z), so
# this is purity-safe (no external teacher): it shrinks the noisy
# single-game outcome toward what search believed at the position,
# which is exactly the correction needed for winning-threefold
# draws (z=0, root_q ~ +0.7 -> z' ~ +0.18 at lambda=0.25).
# Known bias, accepted pre-registration: root_q is a
# visit-weighted mean over exploratory visits, so it is shrunk
# toward 0 relative to the best move's Q; lambda=0.25 keeps the
# outcome dominant.  Override via config.root_q_lambda (0 disables).
ROOT_Q_LAMBDA = 0.25

# LR floor for the post-100k extension (review v3 #6).
LR_FLOOR = 6e-5


def lr_for_games(games_played: int) -> float:
    """Milestone LR schedule (pure function of games played).

    5e-4 until 70k games, 2.5e-4 until 90k, 1.25e-4 until 100k --
    unchanged through the current horizon, so syncing this file
    mid-block cannot alter the running recipe.  Fixed LR 5e-4
    forever (the old recipe) let weight norms grow ~7x, silently
    decaying the effective LR; halving at milestones is the
    standard AlphaZero-style decay, scaled to this run's horizon
    instead of AlphaZero's 44M.

    Fixed-v5 extension past 100k (review v3 #6: the schedule was
    hard-coded to the 100k horizon with no path beyond): cosine
    decay from 1.25e-4 at 100k to LR_FLOOR=6e-5 at 200k, then
    constant 6e-5 forever -- never below the floor, so the net
    keeps adapting (e.g. revived value-head units, plane-19
    channel) instead of freezing, without a re-warm spike that
    would need its own arena gate.  A deliberate re-warm at a
    surgery seam remains Omar's call, not this schedule's.
    """
    if games_played < 0:
        raise ValueError(f"games_played must be >= 0, got {games_played}")
    if games_played < 70_000:
        return 5e-4
    if games_played < 90_000:
        return 2.5e-4
    if games_played <= 100_000:
        return 1.25e-4
    if games_played >= 200_000:
        return LR_FLOOR
    progress = (games_played - 100_000) / 100_000
    return LR_FLOOR + 0.5 * (1.25e-4 - LR_FLOOR) * (
        1.0 + math.cos(math.pi * progress))


def make_optimizer(
    model: PolicyValueNetwork,
    config: Config,
    lr: float | None = None,
) -> torch.optim.AdamW:
    """AdamW with weight decay only on conv/linear weight matrices.

    BatchNorm gains/biases and all biases (every 1-D parameter) get
    zero weight decay: decaying BN gamma toward 0 fights the
    normalization and was part of the old recipe's weight-norm drift.
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate if lr is None else lr,
    )


def masked_policy_loss(
    policy_logits: torch.Tensor,
    indices: torch.Tensor,
    probs: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy over LEGAL moves only.

    ``indices`` (batch, max_moves) carries every legal move index of
    each position (padding = -1); ``probs`` is the visit distribution
    over them.  Illegal logits never enter the softmax, so the net no
    longer wastes capacity inflating legal logits to ~9-12 just to
    suppress 4,637 illegal moves (old unmasked CE), and changing an
    illegal logit cannot change the loss.  Gradient wrt an illegal
    logit is exactly 0; gradient wrt a legal logit is
    ``softmax_legal - target``.
    """
    if indices.shape[1] == 0:
        # Every example in the batch is an empty-index value-only
        # terminal (checkmate/stalemate, fixed-v6): no policy term.
        # Exact 0 that still carries the graph.
        return policy_logits.sum() * 0.0
    mask = indices >= 0
    safe_indices = indices.clamp(min=0)
    legal_logits = policy_logits.gather(1, safe_indices)
    legal_logits = legal_logits.masked_fill(~mask, float("-inf"))
    log_probs = F.log_softmax(legal_logits, dim=1)
    # where(): padded log_probs are -inf and 0 * -inf would be NaN.
    terms = torch.where(mask, probs * log_probs, torch.zeros_like(log_probs))
    per_example = -terms.sum(dim=1)
    if weights is None:
        return per_example.mean()
    # Fixed-v4: pool-side examples carry policy_weight 0 (value-only
    # recording, deep review F4).  Weighted mean over the remaining
    # examples keeps the policy loss scale unchanged.  All-zero
    # weights return an exact 0 that still carries the graph.
    total = weights.sum()
    if float(total.detach()) == 0.0:
        return per_example.sum() * 0.0
    return (weights * per_example).sum() / total


def wdl_target_distribution(results: torch.Tensor) -> torch.Tensor:
    """Result in [-1, 1] -> [P(win), P(draw), P(loss)] target.

    Exact one-hot for +-1/0; fractional results (draw contempt)
    split linearly so the target expectation equals the result.
    """
    win = results.clamp(min=0.0)
    loss = (-results).clamp(min=0.0)
    draw = 1.0 - win - loss
    return torch.stack([win, draw, loss], dim=-1)


def blended_value_targets(
    results: torch.Tensor,
    root_qs: torch.Tensor | None,
    root_q_valid: torch.Tensor | None,
    lam: float = ROOT_Q_LAMBDA,
) -> torch.Tensor:
    """z' = (1-lambda)*z + lambda*root_q where root_q is stored.

    Examples without a stored root_q (root_q_valid False: legacy
    replay, terminal claimable-draw examples, no fresh search
    value) keep z exactly.  root_q is clamped to [-1, 1] (stored
    values are validated to that range at ingest; clamping here
    keeps a corrupt batch from producing an out-of-range target
    whose WDL distribution would be invalid).  lambda=0 returns z
    unchanged.  See ROOT_Q_LAMBDA for the pre-registration note.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"root_q lambda must be in [0, 1], got {lam}")
    if lam == 0.0 or root_qs is None or root_q_valid is None:
        return results
    blended = (1.0 - lam) * results + lam * root_qs.clamp(-1.0, 1.0)
    return torch.where(root_q_valid, blended, results)


def wdl_loss(
    wdl_logits: torch.Tensor,
    results: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy of the 3-way WDL head vs the game outcome.

    Scale note (fixed-v4): with surgery init logits=[2a, ln2, -2a],
    d(CE)/da = 2*(value - result), so multiplying by the old
    value_loss_weight=2 matched the old 2*MSE gradient wrt `a` at
    value=0 exactly, without the (1-value^2) saturation vanishing.
    Fixed-v5 lowers the weight to 1.0 (see VALUE_LOSS_WEIGHT):
    the (1-value^2) denominator means weight 2 amplifies outcome
    label noise 2.8-5.3x at |value| 0.8-0.9.
    """
    log_probs = F.log_softmax(wdl_logits, dim=-1)
    targets = wdl_target_distribution(results)
    per_example = -(targets * log_probs).sum(dim=-1)
    if weights is None:
        return per_example.mean()
    total = weights.sum()
    if float(total.detach()) == 0.0:
        return per_example.sum() * 0.0
    return (weights * per_example).sum() / total


class ExponentialMovingAverage:
    """EMA of model weights (decay=config.ema_decay, default 0.999).

    Keep a shadow copy updated after each optimizer step; use
    ``shadow`` for evaluation/export so single-batch noise and BN
    jitter don't define the measured strength.  Buffers (BN running
    stats) are copied, not averaged.
    """

    def __init__(self, model: PolicyValueNetwork, decay: float = 0.999):
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"ema decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: PolicyValueNetwork) -> None:
        for shadow_param, param in zip(
            self.shadow.parameters(), model.parameters()
        ):
            shadow_param.mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)
        for shadow_buffer, buffer in zip(self.shadow.buffers(), model.buffers()):
            shadow_buffer.copy_(buffer)


# Per-head gradient-norm groups (fixed-v6 instrumentation, review
# v4 finding 14: per-head grad norms were recommended in v2/v3 and
# never landed -- the blind spot that hid the dead value head for
# 59k games).  Prefixes match PolicyValueNetwork module names;
# unknown/duck-typed parameters fall in no group (norm 0.0).
_GRAD_NORM_GROUPS = {
    "grad_norm_trunk": ("input_conv.", "input_bn.", "blocks."),
    "grad_norm_policy": ("policy_conv.", "policy_bn."),
    "grad_norm_value": (
        "value_conv.", "value_bn.", "value_fc1.", "value_fc2."),
    "grad_norm_value_fc1": ("value_fc1.",),
    "grad_norm_value_fc2": ("value_fc2.",),
}


def per_head_grad_norms(model: torch.nn.Module) -> dict[str, float]:
    """Pre-clip grad norm per head/trunk group (0.0 if absent).

    Call after backward(), before clipping/step.  value_fc1/fc2 are
    broken out separately because finding 14 is specifically fc2
    collapse / fc1 re-death pressure: a healthy value head shows
    both norms nonzero and comparable across chunks.
    """
    sums = {key: 0.0 for key in _GRAD_NORM_GROUPS}
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        sq = float(param.grad.detach().norm() ** 2)
        for key, prefixes in _GRAD_NORM_GROUPS.items():
            if name.startswith(prefixes):
                sums[key] += sq
    return {key: math.sqrt(value) for key, value in sums.items()}


def train_step(
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer,
    replay: ReplayBuffer,
    config: Config,
    device: str | torch.device = "cpu",
    rng: random.Random | None = None,
) -> dict[str, float]:
    """One training step.  Returns loss breakdown plus grad/weight norms.

    ``value_loss`` in the metrics is the RAW value MSE vs the game
    outcome z (trend comparability); the optimized loss is
    ``policy_loss + config.value_loss_weight * value_term`` where
    value_term is WDL cross-entropy (or MSE for the legacy head)
    against the root-Q lambda-blended target z' (fixed-v5, see
    ROOT_Q_LAMBDA / VALUE_LOSS_WEIGHT).  ``grad_norm`` is the
    pre-clip total norm; ``grad_norm_trunk/policy/value`` and
    ``grad_norm_value_fc1/fc2`` are the pre-clip per-head norms
    (fixed-v6, finding 14).
    """
    device = torch.device(device)
    model.to(device, memory_format=torch.channels_last)
    model.train()
    # Thread the run config (recency_alpha / mirror_augment) into the
    # sampler when it supports it; tolerate older replay-like objects.
    policy_weights = value_weights = None
    root_qs = root_q_valid = None
    if hasattr(replay, "sample_batch"):
        batch = replay.sample_batch(config.batch_size, rng=rng, config=config)
        planes, indices, probs = batch["planes"], batch["indices"], batch["probs"]
        value_targets = batch["values"]
        policy_weights = batch["policy_weights"].to(device)
        value_weights = batch["value_weights"].to(device)
        if "root_qs" in batch and "root_q_valid" in batch:
            root_qs = batch["root_qs"].to(device)
            root_q_valid = batch["root_q_valid"].to(device)
    elif "config" in inspect.signature(replay.sample_sparse).parameters:
        planes, indices, probs, value_targets = replay.sample_sparse(
            config.batch_size, rng=rng, config=config
        )
    else:
        planes, indices, probs, value_targets = replay.sample_sparse(
            config.batch_size, rng=rng
        )
    # Normalize plane count to the model architecture: legacy
    # 18-plane examples zero-pad to 20 (repetition unknown = first
    # occurrence); 20-plane examples slice to 18 for a legacy model
    # (exact legacy encoding).  Anything else is a hard error.
    model_planes = int(getattr(model.config, "input_planes", planes.shape[1]))
    if planes.shape[1] < model_planes:
        planes = F.pad(planes, (0, 0, 0, 0, 0, model_planes - planes.shape[1]))
    elif planes.shape[1] > model_planes:
        planes = planes[:, :model_planes]
    planes = planes.to(device, memory_format=torch.channels_last)
    indices = indices.to(device)
    probs = probs.to(device)
    value_targets = value_targets.to(device)

    if hasattr(model, "forward_wdl"):
        policy_logits, values, wdl_logits = model.forward_wdl(planes)
    else:  # pragma: no cover - duck-typed test doubles
        policy_logits, values = model(planes)
        wdl_logits = None
    policy_loss = masked_policy_loss(
        policy_logits, indices, probs, weights=policy_weights)
    # value_loss metric stays scalar MSE vs raw z for trend
    # comparability; the optimized value term is WDL cross-entropy
    # when the head exists (fixed-v4), else weighted MSE (legacy),
    # against the root-Q lambda-blended target (fixed-v5).  The
    # blend applies to both heads so legacy checkpoints get the
    # same label correction.
    value_loss = F.mse_loss(values, value_targets)
    root_q_lambda = float(getattr(config, "root_q_lambda", ROOT_Q_LAMBDA))
    blended_targets = blended_value_targets(
        value_targets, root_qs, root_q_valid, root_q_lambda)
    value_weight = float(
        getattr(config, "value_loss_weight", VALUE_LOSS_WEIGHT))
    if wdl_logits is not None:
        value_term = wdl_loss(wdl_logits, blended_targets, weights=value_weights)
        wdl_loss_value = float(value_term.detach().item())
    elif value_weights is not None and float(value_weights.sum().detach()) > 0:
        value_term = (
            value_weights * (values - blended_targets) ** 2
        ).sum() / value_weights.sum()
        wdl_loss_value = None
    else:
        value_term = F.mse_loss(values, blended_targets)
        wdl_loss_value = None
    loss = policy_loss + value_weight * value_term

    # NaN guard: abort before backward/step.  A non-finite loss
    # stepped into the weights (and then the EMA and the checkpoint)
    # poisons every later restart; there is no safe "skip" because
    # BN running buffers already moved in the forward pass.
    for name, term in (("loss", loss), ("policy_loss", policy_loss),
                       ("value_loss", value_loss),
                       ("value_term", value_term)):
        if not math.isfinite(float(term.item())):
            raise NonFiniteLossError(
                f"non-finite {name}={float(term.item())} in train_step; "
                "aborting before optimizer step / EMA / checkpoint save")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # Per-head norms BEFORE clipping, so they are comparable to the
    # pre-clip total grad_norm and across chunks (finding 14).
    head_grad_norms = per_head_grad_norms(model)
    grad_clip = float(getattr(config, "grad_clip", 1.0))
    if grad_clip > 0:
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        )
    else:
        grad_norm = float(
            torch.sqrt(
                sum(
                    p.grad.norm() ** 2
                    for p in model.parameters()
                    if p.grad is not None
                )
            )
        )
    if not math.isfinite(grad_norm):
        raise NonFiniteLossError(
            f"non-finite grad_norm={grad_norm} in train_step (loss was "
            "finite); aborting before optimizer step / EMA / "
            "checkpoint save")
    with torch.no_grad():
        weight_norm = float(
            torch.sqrt(sum(p.detach().norm() ** 2 for p in model.parameters()))
        )
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "policy_loss": float(policy_loss.item()),
        "value_loss": float(value_loss.item()),
        "wdl_loss": wdl_loss_value,
        "grad_norm": grad_norm,
        **head_grad_norms,
        "weight_norm": weight_norm,
        # Fixed-v5 instrumentation: how much of the batch actually
        # got the lambda blend (legacy/terminal examples do not).
        "root_q_lambda": root_q_lambda,
        "root_q_valid_frac": (
            float(root_q_valid.float().mean().item())
            if root_q_valid is not None else 0.0),
    }


def save_checkpoint(
    path: str | Path,
    model: PolicyValueNetwork,
    optimizer: torch.optim.Optimizer | None = None,
    generation: int = 0,
    games_played: int = 0,
    extra: dict | None = None,
) -> None:
    """Save atomically: write tmp in the same directory, fsync, replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "config": model.config.to_dict(),
        "generation": generation,
        "games_played": games_played,
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[PolicyValueNetwork, dict]:
    """Load a checkpoint, inferring architecture from the state dict.

    Unknown config keys are ignored (Config.from_dict), and the
    architecture fields are taken from the actual tensors --
    ``value_channels`` from ``value_conv.weight.shape[0]`` (old
    checkpoints have 1, fixed-v2 has 8), ``filters``/``input_planes``
    from ``input_conv.weight``, ``residual_blocks`` from the
    ``blocks.N.`` keys -- BEFORE constructing the model, so a stale
    or missing config value can never cause a shape mismatch.
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = Config.from_dict(checkpoint.get("config") or {})
    state = checkpoint["model_state_dict"]
    if "value_conv.weight" in state:
        config.value_channels = int(state["value_conv.weight"].shape[0])
    if "input_conv.weight" in state:
        config.filters = int(state["input_conv.weight"].shape[0])
        config.input_planes = int(state["input_conv.weight"].shape[1])
    if "value_fc2.weight" in state:
        # [3, 256] = fixed-v4 WDL head; [1, 256] = legacy scalar.
        config.wdl_head = int(state["value_fc2.weight"].shape[0]) == 3
    block_ids = {
        int(key.split(".")[1])
        for key in state
        if key.startswith("blocks.") and key.split(".")[1].isdigit()
    }
    if block_ids:
        config.residual_blocks = max(block_ids) + 1
    config.validate()
    model = PolicyValueNetwork(config)
    model.load_state_dict(state)
    model.to(device)
    return model, checkpoint


def weights_variants(requested: str | None) -> list[str | None]:
    """Expand a --weights choice into measurement variants.

    ``both`` -> ["ema", "raw"] (report both); anything else is a
    single variant.  ``None`` means auto (see ``select_weights``).
    """
    if requested == "both":
        return ["ema", "raw"]
    if requested in (None, "ema", "raw"):
        return [requested]
    raise ValueError(
        f"weights must be ema|raw|both, got {requested!r}")


def select_weights(model: PolicyValueNetwork, checkpoint: dict,
                   requested: str | None = None) -> str:
    """Load the requested weights into ``model``; return what was used.

    Data generation trains/exports the EMA weights, so measurement
    must default to EMA or it grades a different net than the one
    training (2026-12-23 deep review F2):

    - ``requested=None`` (auto, the CLI default): EMA if the
      checkpoint carries ``ema_state_dict``, else raw.
    - ``requested="ema"``: EMA, refusing loudly if absent -- an
      explicit request must never silently measure raw.
    - ``requested="raw"``: raw ``model_state_dict`` (already loaded
      by ``load_checkpoint``; reloaded here so the function is safe
      on a model whose weights were previously swapped).
    - ``requested="both"`` is handled by callers via
      ``weights_variants`` (one measurement run per variant).
    """
    has_ema = bool(checkpoint.get("ema_state_dict"))
    if requested is None:
        actual = "ema" if has_ema else "raw"
    elif requested == "ema":
        if not has_ema:
            raise ValueError(
                "--weights ema requested but the checkpoint has no "
                "ema_state_dict; refusing to silently measure raw "
                "weights (use --weights raw or the auto default)")
        actual = "ema"
    elif requested == "raw":
        actual = "raw"
    else:
        raise ValueError(
            f"weights must be ema|raw (both is expanded by the "
            f"caller), got {requested!r}")
    state = (checkpoint["ema_state_dict"] if actual == "ema"
             else checkpoint["model_state_dict"])
    model.load_state_dict(state)
    model.eval()
    return actual


def refuse_if_recipe_checkpoint(checkpoint: dict, entry_point: str) -> None:
    """Banner-refuse a recipe checkpoint in a legacy entry point.

    Legacy loops (azchess.cli train, scripts/train_loop_mp.py) run
    the pre-review recipe; resuming a fixed-v2/v4 recipe checkpoint
    there would silently contaminate the branch (deep review F9).
    A checkpoint counts as a recipe checkpoint if it carries a
    recipe dict, a 20-plane input, or a WDL head.  Raises SystemExit
    with a banner; returns None otherwise.
    """
    recipe = checkpoint.get("recipe") if isinstance(checkpoint, dict) else None
    state = checkpoint.get("model_state_dict") or {}
    config = checkpoint.get("config") or {}
    reasons = []
    if isinstance(recipe, dict) and recipe.get("recipe_version"):
        reasons.append(f"recipe_version={recipe['recipe_version']!r}")
    input_conv = state.get("input_conv.weight")
    if input_conv is not None and int(input_conv.shape[1]) == 20:
        reasons.append("20-plane (fixed-v4) input")
    fc2 = state.get("value_fc2.weight")
    if fc2 is not None and int(fc2.shape[0]) == 3:
        reasons.append("WDL value head (fixed-v4)")
    if config.get("input_planes") == 20 or config.get("wdl_head"):
        reasons.append("fixed-v4 config")
    if reasons:
        raise SystemExit(
            "\n" + "=" * 72 + "\n"
            f"REFUSING: {entry_point} is a LEGACY entry point (pre-review "
            "recipe) and this is a recipe checkpoint ("
            + ", ".join(reasons) + ").\n"
            "Running it here would silently train the branch with the "
            "wrong recipe.\n"
            "Use scripts/train_loop_rust.py (the recipe-guarded loop) "
            "instead.\n" + "=" * 72)
