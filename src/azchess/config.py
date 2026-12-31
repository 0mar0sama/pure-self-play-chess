from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    """Training / search configuration.

    Fixed-v2 defaults (2026-12-23 review, Omar approved "fix all"):
    AlphaZero constants were copied without AlphaZero scale, so at
    64-128 sims with a ~328k-param net the search was prior-dominated
    and exploration was stacked three deep.  The defaults below
    de-stack exploration and re-balance search for low sims:

    - ``c_puct`` 1.5 -> 0.8 and ``fpu_reduction`` 0.2: the PUCT bonus
      no longer dwarfs the whole Q range, and unvisited children get
      ``parent_Q - fpu_reduction`` instead of Q=0 (which was asymmetric
      in won/lost positions and never selected a ~1e-6-prior mate).
    - ``dirichlet_fraction`` 0.25 -> 0.1, ``temperature_plies``
      30 -> 20: less stacked exploration on top of forced playouts.
    - ``forced_budget`` 12 / ``forced_uniform_floor`` 4: forced
      playouts are budgeted and quota-shaped (KataGo-style) instead of
      up to 24 uniform-random root sims; the small uniform floor keeps
      a chance of forcing a near-zero-prior move (e.g. a mate).
    - ``value_channels`` 8: the old 1-channel value bottleneck left
      94% of value_fc1 units dead.
    - ``value_loss_weight`` 1.0 (fixed-v5; was 2.0): with the WDL
      head, weight 2 amplified single-game outcome-label noise
      exactly where labels are least trustworthy (gradient ratio vs
      the old MSE is 1/(1-value^2), review v3 finding 3).  Weight 1
      is the fixed-v5 default; train_loop_rust.py carries the same
      constant (VALUE_LOSS_WEIGHT_DEFAULT) -- keep them in sync.
    - ``root_q_lambda`` 0.25 (fixed-v5): value target blend
      z' = 0.75*z + 0.25*root_q where root_q was stored
      (pre-registered; azchess.train.ROOT_Q_LAMBDA is the same
      constant -- keep them in sync).  Recorded in the loop
      recipe so the guard covers it.
    - ``no_resign_fraction`` 0.1: ~10% of games play out with
      resignation disabled so resign thresholds stay calibrated
      (AlphaZero did the same).
    - ``pool_fraction`` 0.15 (fixed-v4; was 0.25): fraction of
      games against a lagged pool opponent (anchor against
      latest-vs-latest cycling; pool-side examples value-only).
    - ``recency_alpha`` 0.5: fixed-v6 cohort recency -- every
      example in a cohort (one chunk extend) shares weight
      ``(cohort_age + 1) ** -recency_alpha``, newest cohort
      weight 1 (pre-v6 per-example rank weights hammered the
      newest chunk).  ``recency_alpha=0`` is uniform.
    - ``mirror_augment``: file-flip augmentation; fixed-v6 also
      mirrors castling positions (own castling target mass
      dropped, remainder renormalized -- see azchess.replay).
    - ``grad_clip`` 1.0, ``ema_decay`` 0.999: gradient clipping and
      an EMA of weights for evaluation/export.
    """

    input_planes: int = 20
    # Architecture defaults describe a fresh net, not the grown4x64
    # run (checkpoints carry their own architecture); the search /
    # training defaults below DO describe the fixed-v6 recipe.
    residual_blocks: int = 6
    filters: int = 128
    simulations: int = 128
    evaluation_simulations: int = 64
    c_puct: float = 0.8
    fpu_reduction: float = 0.2
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.1
    temperature: float = 1.0
    temperature_plies: int = 20
    random_opening_plies: int = 0
    max_plies: int = 256
    replay_capacity: int = 200_000
    batch_size: int = 512
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    draw_contempt: float = 0.0
    # AlphaZero-style resignation: resign when the root value for the side
    # to move stays below resign_value for resign_plies of its own moves.
    # resign_value >= 0 disables resignation.
    # Fixed-v5 (review v3 finding 3): -0.9 x 5 resigned falsely 16%
    # of the time in no-resign calibration games (target <5%), so
    # the threshold is -0.95 sustained for 8 own moves.  Negative
    # enables resignation; >= 0 disables (see validate range).
    resign_value: float = -0.95
    resign_plies: int = 8
    resign_min_ply: int = 40
    # Fixed-v2 additions (see class docstring).
    value_channels: int = 8
    value_loss_weight: float = 1.0
    root_q_lambda: float = 0.25
    forced_budget: int = 12
    forced_uniform_floor: int = 4
    no_resign_fraction: float = 0.1
    pool_fraction: float = 0.15
    recency_alpha: float = 0.5
    mirror_augment: bool = True
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    # Fixed-v4 surgery bundle (2026-12-23, Omar approved): 20 input
    # planes (18 = repetition count >=2; 19 was count >=3, fixed-v5
    # repurposed it as the claimable-draw indicator; zero-init first
    # conv channels = exactly function-preserving) and a 3-way WDL
    # value head (value = P(win)-P(loss); surgery init
    # logits=[2a, ln2, -2a] preserves tanh(a) EXACTLY).  Old
    # checkpoints load with wdl_head inferred False from the
    # value_fc2 shape in load_checkpoint.
    wdl_head: bool = True

    def validate(self) -> "Config":
        """Raise ValueError on any out-of-range field; return self.

        Deliberately NOT called from __post_init__: callers that build
        a Config field-by-field (CLI overrides, checkpoint surgery)
        validate once the final values are set.  ``from_dict`` /
        ``from_json`` do validate.
        """
        def fail(name: str, value, rule: str) -> None:
            raise ValueError(f"Config.{name}={value!r} invalid: {rule}")

        for name in (
            "c_puct", "fpu_reduction", "dirichlet_alpha",
            "dirichlet_fraction", "temperature", "learning_rate",
            "weight_decay", "draw_contempt", "resign_value",
            "value_loss_weight", "root_q_lambda",
            "no_resign_fraction", "pool_fraction",
            "recency_alpha", "grad_clip", "ema_decay",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value):
                fail(name, value, "must be a finite number")

        int_minimums = {
            "input_planes": 1,
            "residual_blocks": 0,
            "filters": 1,
            "simulations": 1,
            "evaluation_simulations": 1,
            "temperature_plies": 0,
            "random_opening_plies": 0,
            "max_plies": 1,
            "replay_capacity": 1,
            "batch_size": 1,
            "resign_plies": 1,
            "resign_min_ply": 0,
            "value_channels": 1,
            "forced_budget": 0,
            "forced_uniform_floor": 0,
        }
        for name, minimum in int_minimums.items():
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) \
                    or value < minimum:
                fail(name, value, f"must be an int >= {minimum}")

        if self.c_puct <= 0:
            fail("c_puct", self.c_puct, "must be > 0")
        if not 0.0 <= self.fpu_reduction <= 2.0:
            fail("fpu_reduction", self.fpu_reduction, "must be in [0, 2]")
        if self.dirichlet_alpha <= 0:
            fail("dirichlet_alpha", self.dirichlet_alpha, "must be > 0")
        if not 0.0 <= self.dirichlet_fraction < 1.0:
            fail("dirichlet_fraction", self.dirichlet_fraction,
                 "must be in [0, 1)")
        if self.temperature < 0:
            fail("temperature", self.temperature, "must be >= 0")
        if self.learning_rate <= 0:
            fail("learning_rate", self.learning_rate, "must be > 0")
        if self.weight_decay < 0:
            fail("weight_decay", self.weight_decay, "must be >= 0")
        if not -1.0 <= self.draw_contempt <= 1.0:
            fail("draw_contempt", self.draw_contempt, "must be in [-1, 1]")
        if not -1.0 <= self.resign_value <= 1.0:
            fail("resign_value", self.resign_value, "must be in [-1, 1]")
        if self.value_loss_weight < 0:
            fail("value_loss_weight", self.value_loss_weight, "must be >= 0")
        if not 0.0 <= self.root_q_lambda <= 1.0:
            fail("root_q_lambda", self.root_q_lambda, "must be in [0, 1]")
        for name in ("no_resign_fraction", "pool_fraction"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                fail(name, getattr(self, name), "must be in [0, 1]")
        if self.recency_alpha < 0:
            fail("recency_alpha", self.recency_alpha, "must be >= 0")
        if self.grad_clip < 0:
            fail("grad_clip", self.grad_clip,
                 "must be >= 0 (0 disables clipping)")
        if not 0.0 <= self.ema_decay < 1.0:
            fail("ema_decay", self.ema_decay, "must be in [0, 1)")
        if not isinstance(self.mirror_augment, bool):
            fail("mirror_augment", self.mirror_augment, "must be a bool")
        if not isinstance(getattr(self, "wdl_head", True), bool):
            fail("wdl_head", self.wdl_head, "must be a bool")
        if self.input_planes not in (18, 20):
            fail("input_planes", self.input_planes, "must be 18 (legacy) or 20 (fixed-v4)")
        return self

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        """Build from a dict, ignoring unknown keys (old/new checkpoints
        must load across config versions without crashing)."""
        known = {field.name for field in fields(cls)}
        filtered = {k: v for k, v in (data or {}).items() if k in known}
        return cls(**filtered).validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        """Load a user config file.  Unknown keys are named loudly
        (review v3 finding 8: configs/default.json carried a stale
        pre-review recipe and unknown keys vanished silently);
        checkpoint dicts via ``from_dict`` stay lenient because old
        checkpoints must keep loading."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            print(f"WARNING Config.from_json({path}): ignoring unknown "
                  f"keys {unknown} -- fix the config file, these "
                  "settings are NOT applied", file=sys.stderr)
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        return asdict(self)
