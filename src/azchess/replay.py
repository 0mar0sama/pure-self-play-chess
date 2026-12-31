from __future__ import annotations

import random

import chess
import numpy as np
import torch

from .config import Config
from .encoding import INPUT_PLANES, POLICY_SIZE, encode_board
from .self_play import TrainingExample

# ---------------------------------------------------------------------------
# File-flip (mirror) augmentation.
#
# Chess is exactly symmetric under flipping files a<->h, b<->g, ... while
# keeping ranks, side to move, and piece colours.  Planes are encoded from
# the side-to-move perspective (encoding.py):
#   0-5 own pieces, 6-11 opponent pieces (spatial: flip last axis),
#   12 own kingside castling, 13 own queenside, 14 opp kingside,
#   15 opp queenside (constant planes: swap 12<->13 and 14<->15),
#   16 en-passant square (spatial flip), 17 halfmove clock (unchanged).
#
# Policy index = from_square * 73 + plane, squares in oriented
# (side-to-move) coordinates, square = rank * 8 + file.  Mirroring maps
# file f -> 7 - f (rank unchanged) and mirrors the move plane:
#   queen planes 0-55: plane = direction * 7 + (distance - 1) with
#     directions (dx, dy) = (0,1) (1,1) (1,0) (1,-1) (0,-1) (-1,-1)
#     (-1,0) (-1,1).  Mirroring sends dx -> -dx, so direction d maps to
#     _QUEEN_DIR_MIRROR[d] and distance is unchanged.
#   knight planes 56-63: offsets (1,2) (2,1) (2,-1) (1,-2) (-1,-2)
#     (-2,-1) (-2,1) (-1,2); dx -> -dx maps offset i to 7 - i.
#   underpromotion planes 64-72: plane = 64 + promo * 3 + (dx + 1),
#     promo in {N, B, R}, dx in {-1, 0, 1} (dy = +1 always, oriented).
#     Mirroring sends dx -> -dx, i.e. sub-index (dx + 1) -> (2 - (dx + 1)),
#     promotion piece unchanged.  (Queen promotions use queen planes.)
# The mapping is an involution; tests prove the mirrored legal-move set
# equals the legal-move set of the mirrored board (python-chess).
#
# Castling seam (fixed-v6, review v4 finding 3).  File-flip is not
# an exact symmetry of castling geometry -- the king starts on the
# e-file, so e1g1 mirrors to d1b1 from a king on d1, which is not a
# castling move in standard chess.  Pre-v6, examples with any
# castling right were never mirrored; since rights persist through
# the opening, the mirror never fired there and the opening prior
# collapsed asymmetrically (78,200: c3 41.3% vs f3 0.42%).
#
# Fixed-v6 mirrors castling examples too, exact as possible:
#   * Planes flip and rights planes swap K<->Q for both sides
#     (mirror_planes, unchanged).
#   * The side-to-move's own castling moves are DROPPED from the
#     mirrored policy indices and the remaining probabilities are
#     renormalized.  Castling indices are identified exactly: in
#     oriented coordinates castling is king e1->g1 (index 307,
#     present only if plane 12 own-kingside is set) or e1->c1
#     (index 335, only if plane 13 own-queenside is set); a
#     two-square move from oriented e1 with the matching right set
#     can only be castling (the king is on e1), and without the
#     right the same index is an ordinary queen/rook move that
#     mirrors exactly and is kept.  If ALL target mass was castling
#     the example is not mirrored at all (nothing exact remains).
#   * Every non-castling legal move mirrors to a move that is legal
#     in the mirrored piece placement (movement, check/pin and
#     en-passant geometry are file-flip symmetric), so when castling
#     mass is zero -- most of the opening, where castling is still
#     blocked -- the mirrored target is the exact mirror of the
#     original distribution.  When castling mass is nonzero the
#     mirrored target is the exact conditional distribution over
#     non-castling moves.
# Remaining inexactness, accepted and documented: the mirrored input
# is off-manifold -- king on the d-file carrying swapped castling
# rights planes, a combination inference never sees -- and the value
# label is the original position's (rights value retained, consistent
# with the swapped planes).  The alternative (zeroing rights planes)
# puts the input on-manifold but mislabels it with the with-rights
# value/policy.  Opponent rights are swapped the same way; opponent
# castling never appears in the side-to-move target.
# ---------------------------------------------------------------------------

_QUEEN_DIR_MIRROR = (0, 7, 6, 5, 4, 3, 2, 1)


def _build_mirror_policy_index() -> np.ndarray:
    table = np.empty(POLICY_SIZE, dtype=np.int64)
    for index in range(POLICY_SIZE):
        from_square, plane = divmod(index, 73)
        rank, file = divmod(from_square, 8)
        mirrored_from = rank * 8 + (7 - file)
        if plane < 56:
            direction, distance_minus_1 = divmod(plane, 7)
            mirrored_plane = _QUEEN_DIR_MIRROR[direction] * 7 + distance_minus_1
        elif plane < 64:
            mirrored_plane = 56 + (7 - (plane - 56))
        else:
            promo, dx_plus_1 = divmod(plane - 64, 3)
            mirrored_plane = 64 + promo * 3 + (2 - dx_plus_1)
        table[index] = mirrored_from * 73 + mirrored_plane
    return table


MIRROR_POLICY_INDEX = _build_mirror_policy_index()

#: Oriented policy indices of castling: king e1->g1 (kingside) and
#: e1->c1 (queenside); identical for both colours because encoding is
#: side-to-move oriented.  Dropped from mirrored targets when the
#: matching own-rights plane (12 kingside / 13 queenside) is set --
#: see the castling-seam note above.
CASTLING_POLICY_INDICES = (307, 335)

#: Cohort size synthesized for legacy replay files that carry no
#: cohort ids (pre-v6 npz, Rust chunk npz): position blocks of this
#: many examples, oldest first.  ~2/3 of a current 100-game chunk
#: (~12.6k examples), so a 200k legacy buffer gets ~25 cohorts and
#: the recency gradient across the v6 seam stays smooth.  New
#: extends always form one exact cohort regardless of size.
LEGACY_COHORT_EXAMPLES = 8192


def mirror_planes(planes: np.ndarray) -> np.ndarray:
    """File-flip encoded planes (..., P, 8, 8), P=18 or 20; copy.

    Planes 18 (2nd occurrence) and 19 (claimable draw, fixed-v5)
    are constant, so the flip leaves them unchanged (exact
    symmetry preserved: mirroring preserves repetition counts and
    claimability)."""
    mirrored = np.flip(planes, axis=-1).copy()
    # Castling planes are constant; kingside <-> queenside for both sides.
    mirrored[..., 12, :, :] = planes[..., 13, :, :]
    mirrored[..., 13, :, :] = planes[..., 12, :, :]
    mirrored[..., 14, :, :] = planes[..., 15, :, :]
    mirrored[..., 15, :, :] = planes[..., 14, :, :]
    return mirrored


def mirror_policy_indices(indices: np.ndarray) -> np.ndarray:
    """Map policy indices through the file-flip mirror (copy)."""
    return MIRROR_POLICY_INDEX[np.asarray(indices, dtype=np.int64)]


# Exact start-position planes (quantized uint8 x100, as stored), used to
# downweight the ~1 copy of the start position per game in the buffer.
_STARTPOS_U8_BYTES = {
    planes: np.rint(
        encode_board(chess.Board(), input_planes=planes) * 100
    ).astype(np.uint8).tobytes()
    for planes in (18, 20)
}


def _is_startpos_u8(planes: np.ndarray) -> bool:
    return (
        planes.dtype == np.uint8
        and planes.shape in ((18, 8, 8), (20, 8, 8))
        and planes.tobytes() == _STARTPOS_U8_BYTES[planes.shape[0]]
    )


def pad_planes(planes: np.ndarray, input_planes: int) -> np.ndarray:
    """Zero-pad legacy 18-plane examples to 20 (repetition/claim
    state unknown, treated as first occurrence / not claimable --
    exact for recorded roots, which are never claimable; pre-v4
    replay decays out).  Wider than target is an error, never a
    silent truncation."""
    if planes.shape[0] == input_planes:
        return planes
    if planes.shape[0] > input_planes:
        raise ValueError(
            f"example has {planes.shape[0]} planes, target is {input_planes}")
    padded = np.zeros((input_planes, 8, 8), dtype=planes.dtype)
    padded[: planes.shape[0]] = planes
    return padded

#: Sampling-weight multiplier for exact start-position examples.  Every
#: game contributes one identical startpos example (~1,900 copies in a
#: 200k buffer), so uniform sampling spends ~1% of every batch relearning
#: the same position.  0.1 cuts that to ~0.1% while keeping it present.
STARTPOS_WEIGHT = 0.1


class ReplayBuffer:
    """Replay with cohort-recency sampling and mirror augmentation.

    Fixed-v6 recency (review v4 finding 1): sampling weight depends
    on COHORT age, not example rank.  One ``extend()`` call is one
    cohort (the training loop extends once per 100-game chunk;
    legacy per-game extends get game-age cohorts).  Every example in
    a cohort shares weight ``(cohort_age + 1) ** -recency_alpha``
    where ``cohort_age`` counts cohorts newer than it (newest cohort
    weight 1).  Pre-v6 per-example rank weights gave the newest
    example ~115 expected draws in its first chunk vs ~6 lifetime
    for a chunk-start example (~19x, ordered by worker/ply append
    order) and an effective sample size of ~62k in a 200k buffer;
    cohort weights give every newest-chunk example the same weight
    (newest chunk ~15% of draws at alpha=0.5 over 16 cohorts vs 25%
    before, ESS ~164k).  ``extend`` also shuffles the incoming
    cohort (deterministic per cohort id) so capacity eviction of a
    partially-trimmed oldest cohort is not worker/ply-biased.
    Cohort ids persist in save/load; legacy files without them get
    synthesized position-block cohorts (LEGACY_COHORT_EXAMPLES).

    ``recency_alpha=0`` recovers uniform sampling.  Exact
    start-position examples get an extra ``startpos_weight`` (0.1)
    multiplier (mirrored copies included).  With probability 0.5
    each sampled example is file-flip mirrored (planes + policy/legal
    indices; result unchanged) when ``mirror_augment`` is on --
    exact except for the documented castling seam (own castling
    indices dropped + renormalized; see header note).

    Defaults come from ``Config`` (recency_alpha=0.5, mirror on); pass
    ``config=`` or explicit overrides to change them.  Per-call
    ``config=`` on sample/sample_sparse overrides for that call (this is
    how train_step threads the run config through).
    """

    def __init__(
        self,
        capacity: int = 500_000,
        config: Config | None = None,
        recency_alpha: float | None = None,
        mirror_augment: bool | None = None,
        startpos_weight: float = STARTPOS_WEIGHT,
        input_planes: int | None = None,
    ):
        # When set, every stored example is normalized to this many
        # planes (legacy 18 -> 20 zero-pad).  None preserves shapes
        # (unit tests / legacy buffers); the fixed-v4 training loop
        # always passes 20 so replay save never stacks mixed shapes.
        self.input_planes = input_planes
        # Plain list: random access is O(1). (deque indexing is O(n) and
        # sampling 512/step through it wasted real training time.)
        self.capacity = capacity
        self.examples: list[TrainingExample] = []
        defaults = config or Config()
        self.recency_alpha = (
            defaults.recency_alpha if recency_alpha is None else recency_alpha
        )
        self.mirror_augment = (
            defaults.mirror_augment if mirror_augment is None else mirror_augment
        )
        self.startpos_weight = startpos_weight
        self._is_startpos: list[bool] = []
        # Cohort id per example (parallel to examples) and the id
        # the next extend() will assign.  Ids only ever increase, so
        # they survive save/load and capacity trims unambiguously.
        self._cohorts: list[int] = []
        self._next_cohort = 0
        self._weights_cache: tuple | None = None  # (n, alpha, sw, version, cdf)
        self._version = 0

    def __len__(self) -> int:
        return len(self.examples)

    def extend(
        self,
        examples: list[TrainingExample],
        *,
        _cohorts: list[int] | None = None,
    ) -> None:
        """Append one cohort of examples (shuffled within cohort).

        ``_cohorts`` is the load() restore path: per-example cohort
        ids from disk, order preserved exactly (no shuffle), so a
        saved buffer round-trips byte-for-byte in example order.
        The caller's list is never mutated.
        """
        examples = list(examples)
        if not examples:
            return
        if _cohorts is not None and len(_cohorts) != len(examples):
            raise ValueError(
                f"cohort ids ({len(_cohorts)}) != examples "
                f"({len(examples)})")
        # Store planes quantized to uint8 (x100): values are 0/1 plus
        # halfmove/100, so this is exact and 4x smaller in RAM.
        is_startpos = []
        for example in examples:
            if self.input_planes is not None:
                example.planes = pad_planes(example.planes, self.input_planes)
            if example.planes.dtype != np.uint8:
                example.planes = np.rint(example.planes * 100).astype(np.uint8)
            is_startpos.append(_is_startpos_u8(example.planes))
        if _cohorts is not None:
            cohorts = [int(c) for c in _cohorts]
            self._next_cohort = max(
                self._next_cohort, max(cohorts) + 1)
        else:
            cohort = self._next_cohort
            self._next_cohort += 1
            cohorts = [cohort] * len(examples)
            # Shuffle within the cohort: cohort weights are already
            # equal, this only de-biases capacity eviction (a
            # partially trimmed oldest cohort would otherwise keep
            # exactly the last-appended worker/ply tail).
            # Deterministic in the cohort id, which persists across
            # save/load, so the permutation is reproducible.
            order = list(range(len(examples)))
            random.Random(20261224 + cohort).shuffle(order)
            examples = [examples[i] for i in order]
            is_startpos = [is_startpos[i] for i in order]
        self.examples.extend(examples)
        self._is_startpos.extend(is_startpos)
        self._cohorts.extend(cohorts)
        overflow = len(self.examples) - self.capacity
        if overflow > 0:
            del self.examples[:overflow]
            del self._is_startpos[:overflow]
            del self._cohorts[:overflow]
        self._version += 1

    # -- sampling internals -------------------------------------------------

    def _resolve(self, config: Config | None) -> tuple[float, bool]:
        if config is not None:
            return (
                float(getattr(config, "recency_alpha", self.recency_alpha)),
                bool(getattr(config, "mirror_augment", self.mirror_augment)),
            )
        return self.recency_alpha, self.mirror_augment

    def _ensure_parallel(self) -> None:
        """Rebuild parallel arrays if examples bypassed extend()."""
        n = len(self.examples)
        if len(self._is_startpos) != n:
            self._is_startpos = [_is_startpos_u8(e.planes) for e in self.examples]
        if len(self._cohorts) != n:
            # Position-block cohorts, as for a legacy file.
            self._cohorts = [
                i // LEGACY_COHORT_EXAMPLES for i in range(n)]
            self._next_cohort = max(
                self._next_cohort,
                (self._cohorts[-1] + 1) if n else 0)

    def sampling_weights(self, recency_alpha: float | None = None) -> np.ndarray:
        """Per-example sampling weights, oldest first (see class doc).

        Weight is a function of cohort age only: all examples from
        one extend() share a weight, so append order within a chunk
        (worker, game, ply) cannot bias training.
        """
        n = len(self.examples)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        alpha = self.recency_alpha if recency_alpha is None else recency_alpha
        self._ensure_parallel()
        # Rank cohorts present, newest distinct cohort = age 0.
        # (A partially evicted oldest cohort keeps its age rank;
        # gaps from fully evicted cohorts do not inflate ages.)
        _unique, inverse = np.unique(
            np.asarray(self._cohorts), return_inverse=True)
        cohort_age = (_unique.size - 1 - inverse).astype(np.float64)
        weights = (cohort_age + 1.0) ** (-alpha)
        if self.startpos_weight != 1.0:
            weights = weights * np.where(
                np.asarray(self._is_startpos), self.startpos_weight, 1.0
            )
        return weights

    def sampling_ess(self, recency_alpha: float | None = None) -> float:
        """Effective sample size 1/sum(p^2) of the sampling law.

        Instrumentation for the recency fix (finding 1): ~62k of
        200k under pre-v6 rank weights, ~164k under cohort weights
        at alpha=0.5.  0.0 for an empty buffer.
        """
        weights = self.sampling_weights(recency_alpha)
        if weights.size == 0:
            return 0.0
        probs = weights / weights.sum()
        return float(1.0 / np.sum(probs * probs))

    def _draw_indices(
        self, batch_size: int, rng: random.Random, alpha: float
    ) -> list[int]:
        n = len(self.examples)
        if alpha == 0 and self.startpos_weight == 1.0:
            return [rng.randrange(n) for _ in range(batch_size)]
        cache_key = (n, alpha, self.startpos_weight, self._version)
        if self._weights_cache is None or self._weights_cache[:4] != cache_key:
            cdf = np.cumsum(self.sampling_weights(alpha))
            self._weights_cache = (*cache_key, cdf)
        cdf = self._weights_cache[4]
        total = cdf[-1]
        draws = np.array([rng.random() * total for _ in range(batch_size)])
        return np.searchsorted(cdf, draws, side="left").tolist()

    @staticmethod
    def _policy(
        example: TrainingExample, mirror: bool
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """(indices, probs) for one example, mirrored if asked.

        Returns None only when mirroring was asked but every target
        probability sat on own castling moves (dropped at the seam),
        leaving nothing exact to train -- caller keeps the original.
        Empty-index value-only examples (checkmate/stalemate
        terminals, fixed-v6) mirror planes only and return empties.
        """
        indices = np.asarray(example.policy_indices, dtype=np.int64)
        probs = np.asarray(example.policy_probabilities, dtype=np.float32)
        if not mirror:
            return indices, probs
        planes = example.planes
        if planes.shape[0] >= 14 and indices.size:
            drop = np.zeros(indices.shape, dtype=bool)
            # Own kingside right (plane 12) => index 307 is castling;
            # own queenside (plane 13) => index 335.  Without the
            # matching right the same index is a queen/rook move and
            # mirrors exactly, so it is kept.
            if np.any(planes[12]):
                drop |= indices == CASTLING_POLICY_INDICES[0]
            if np.any(planes[13]):
                drop |= indices == CASTLING_POLICY_INDICES[1]
            if drop.any():
                indices, probs = indices[~drop], probs[~drop]
                total = float(probs.sum())
                if total <= 0.0:
                    return None
                probs = (probs / total).astype(np.float32)
        return mirror_policy_indices(indices), probs

    def _draw_batch(
        self, batch_size: int, rng: random.Random, config: Config | None
    ) -> list[tuple[TrainingExample, bool, np.ndarray, np.ndarray]]:
        """(example, mirrored?, indices, probs) rows.

        Mirror coin is only flipped when augmentation is on, so
        disabling it keeps the rng stream equal to the
        pre-augmentation sampler.  Castling examples mirror too
        (fixed-v6 seam: own castling indices dropped, probs
        renormalized); an all-castling target falls back to the
        unmirrored example.
        """
        if not self.examples:
            raise ValueError("Cannot sample from an empty replay buffer")
        alpha, mirror = self._resolve(config)
        positions = self._draw_indices(batch_size, rng, alpha)
        batch = []
        for i in positions:
            example = self.examples[i]
            mirrored = bool(mirror and rng.random() < 0.5)
            policy = self._policy(example, mirrored)
            if policy is None:
                mirrored = False
                policy = self._policy(example, False)
            batch.append((example, mirrored, policy[0], policy[1]))
        return batch

    @staticmethod
    def _planes_float(batch) -> np.ndarray:
        stacked = np.stack(
            [
                mirror_planes(e.planes) if mirror else e.planes
                for e, mirror, _indices, _probs in batch
            ]
        )
        if stacked.dtype == np.uint8:
            stacked = stacked.astype(np.float32) / 100.0
        return stacked

    # -- public sampling ----------------------------------------------------

    def sample(
        self,
        batch_size: int,
        rng: random.Random | None = None,
        config: Config | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = rng or random.Random()
        batch = self._draw_batch(batch_size, rng, config)
        planes = torch.from_numpy(self._planes_float(batch))
        policy_targets = torch.zeros((batch_size, POLICY_SIZE), dtype=torch.float32)
        for row, (_example, _mirror, indices, probs) in enumerate(batch):
            if indices.size:
                policy_targets[row, indices] = torch.from_numpy(probs)
        values = torch.tensor(
            [example.result for example, *_ in batch], dtype=torch.float32
        )
        return planes, policy_targets, values

    def sample_sparse(
        self,
        batch_size: int,
        rng: random.Random | None = None,
        config: Config | None = None,
    ):
        """Sample with sparse policy targets (indices+probs, padded).

        ``policy_indices`` carries ALL legal moves of the position
        (visit probabilities are zero for unvisited legal moves), so
        the training loss can mask to exactly the legal set.  Padding
        entries have index -1 and prob 0 (changed from index 0 so
        padding is distinguishable from a real legal move 0).

        Avoids building a dense (batch, 4672) target tensor every step.
        Returns planes, indices (batch, max_moves) int64, probs float32
        (zero-padded), values float32.
        """
        rng = rng or random.Random()
        batch = self._draw_batch(batch_size, rng, config)
        planes = torch.from_numpy(self._planes_float(batch))
        # max_moves can be 0 only if every draw was an empty-index
        # terminal example; masked_policy_loss handles width 0.
        max_moves = max(len(row_indices) for _e, _m, row_indices, _p in batch)
        indices = np.full((batch_size, max_moves), -1, dtype=np.int64)
        probs = np.zeros((batch_size, max_moves), dtype=np.float32)
        for row, (_example, _mirror, row_indices, row_probs) in enumerate(batch):
            k = len(row_indices)
            indices[row, :k] = row_indices
            probs[row, :k] = row_probs
        values = torch.tensor(
            [example.result for example, *_ in batch], dtype=torch.float32
        )
        return planes, torch.from_numpy(indices), torch.from_numpy(probs), values

    def sample_batch(
        self,
        batch_size: int,
        rng: random.Random | None = None,
        config: Config | None = None,
    ) -> dict:
        """Sparse batch + per-example loss weights and root Q.

        Same draw as sample_sparse (identical rng consumption), plus
        policy_weights/value_weights (pool-side, terminal and
        resign-root examples: policy 0, value 1), root_qs and
        root_q_valid.  Fixed-v5: train_step blends the value target
        toward root_q where root_q_valid (lambda=0.25
        pre-registered, azchess.train.ROOT_Q_LAMBDA); examples
        without a stored root_q keep the raw outcome.  Fixed-v6
        (finding 7): root_q_valid is masked off wherever
        policy_weight == 0 -- pool-side root_q came from the lagged
        pool net and must not blend into the current net's target.
        Rust now records it invalid at the source; masking here also
        fixes pre-v6 replay already on disk (pool-side examples are
        exactly the policy_weight=0 + root_q_valid ones; terminal /
        resign-root examples are recorded invalid).  Invariant: the
        lambda blend applies only to policy-trained current-net
        examples.
        """
        rng = rng or random.Random()
        batch = self._draw_batch(batch_size, rng, config)
        planes = torch.from_numpy(self._planes_float(batch))
        max_moves = max(len(row_indices) for _e, _m, row_indices, _p in batch)
        indices = np.full((batch_size, max_moves), -1, dtype=np.int64)
        probs = np.zeros((batch_size, max_moves), dtype=np.float32)
        for row, (_example, _mirror, row_indices, row_probs) in enumerate(batch):
            k = len(row_indices)
            indices[row, :k] = row_indices
            probs[row, :k] = row_probs
        return {
            "planes": planes,
            "indices": torch.from_numpy(indices),
            "probs": torch.from_numpy(probs),
            "values": torch.tensor(
                [e.result for e, *_ in batch], dtype=torch.float32),
            "policy_weights": torch.tensor(
                [float(getattr(e, "policy_weight", 1.0)) for e, *_ in batch],
                dtype=torch.float32),
            "value_weights": torch.tensor(
                [float(getattr(e, "value_weight", 1.0)) for e, *_ in batch],
                dtype=torch.float32),
            "root_qs": torch.tensor(
                [float(getattr(e, "root_q", 0.0)) for e, *_ in batch],
                dtype=torch.float32),
            "root_q_valid": torch.tensor(
                [bool(getattr(e, "root_q_valid", False))
                 and float(getattr(e, "policy_weight", 1.0)) > 0.0
                 for e, *_ in batch],
                dtype=torch.bool),
        }

    def save(self, path) -> None:
        """Save buffer to a stored (uncompressed) .npz.

        Planes quantized to uint8 x100.  Fixed-v6 (review v4
        finding 12): savez_compressed spent 8-15s of every chunk
        deflating ~256MB of mostly-binary planes; stored entries
        write at disk speed.  Tradeoff is disk: the replay file
        grows to roughly capacity x 20 x 64 bytes of planes plus
        policy arrays (~270MB at 200k) instead of the compressed
        size -- accepted, the file is rewritten in place each
        chunk, never archived per chunk.  np.load reads stored
        and compressed npz identically, so pre-v6 replay files
        and Rust chunk npz (already stored) load unchanged, and
        older loaders read the new file.  Atomicity unchanged:
        unique sibling tmp, fsync, os.replace over the target
        (the training loop additionally wraps this in its own
        unique-tmp + atomic_replace + meta-sidecar ordering:
        checkpoint, then replay, then meta)."""
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        examples = list(self.examples)
        if examples:
            planes = np.stack([e.planes for e in examples])
            planes_u8 = (
                planes if planes.dtype == np.uint8
                else np.rint(planes * 100).astype(np.uint8)
            )
            offsets = np.zeros(len(examples) + 1, dtype=np.int64)
            for i, e in enumerate(examples):
                offsets[i + 1] = offsets[i] + len(e.policy_indices)
            indices = np.concatenate([e.policy_indices for e in examples]).astype(np.int64)
            probs = np.concatenate([e.policy_probabilities for e in examples]).astype(np.float32)
            players = np.array([bool(e.player) for e in examples])
            results = np.array([e.result for e in examples], dtype=np.float32)
            policy_weights = np.array(
                [float(getattr(e, "policy_weight", 1.0)) for e in examples],
                dtype=np.float32)
            value_weights = np.array(
                [float(getattr(e, "value_weight", 1.0)) for e in examples],
                dtype=np.float32)
            root_qs = np.array(
                [float(getattr(e, "root_q", 0.0)) for e in examples],
                dtype=np.float32)
            root_q_valid = np.array(
                [bool(getattr(e, "root_q_valid", False)) for e in examples])
            self._ensure_parallel()
            cohorts = np.asarray(self._cohorts, dtype=np.int64)
        else:
            planes_u8 = np.zeros(
                (0, self.input_planes or INPUT_PLANES, 8, 8), dtype=np.uint8)
            offsets = np.zeros(1, dtype=np.int64)
            indices = np.zeros(0, dtype=np.int64)
            probs = np.zeros(0, dtype=np.float32)
            players = np.zeros(0, dtype=bool)
            results = np.zeros(0, dtype=np.float32)
            policy_weights = np.zeros(0, dtype=np.float32)
            value_weights = np.zeros(0, dtype=np.float32)
            root_qs = np.zeros(0, dtype=np.float32)
            root_q_valid = np.zeros(0, dtype=bool)
            cohorts = np.zeros(0, dtype=np.int64)
        import os
        import uuid

        tmp = path.with_name(
            f"{path.stem}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            f"{path.suffix or '.npz'}")
        try:
            with open(tmp, "wb") as handle:
                np.savez(
                    handle,
                    planes_u8=planes_u8,
                    offsets=offsets,
                    policy_indices=indices,
                    policy_probabilities=probs,
                    players=players,
                    results=results,
                    policy_weights=policy_weights,
                    value_weights=value_weights,
                    root_qs=root_qs,
                    root_q_valid=root_q_valid,
                    # Fixed-v6 cohort ids (older loaders ignore).
                    cohorts=cohorts,
                    capacity=np.array([self.capacity or 0]),
                )
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, capacity: int | None = None,
             input_planes: int | None = None) -> "ReplayBuffer":
        data = np.load(path)
        saved_capacity = int(data["capacity"][0]) or None
        buffer = cls(capacity=capacity or saved_capacity or 500_000,
                     input_planes=input_planes)
        planes = data["planes_u8"]  # keep uint8 in RAM
        offsets = data["offsets"]
        indices = data["policy_indices"]
        probs = data["policy_probabilities"]
        players = data["players"]
        results = data["results"]
        # Fixed-v4 arrays; absent in pre-v4 npz (defaults 1/1/0/False).
        n = len(results)
        policy_weights = (data["policy_weights"] if "policy_weights" in data
                          else np.ones(n, dtype=np.float32))
        value_weights = (data["value_weights"] if "value_weights" in data
                         else np.ones(n, dtype=np.float32))
        root_qs = (data["root_qs"] if "root_qs" in data
                   else np.zeros(n, dtype=np.float32))
        root_q_valid = (data["root_q_valid"] if "root_q_valid" in data
                        else np.zeros(n, dtype=bool))
        # Fixed-v6 cohort ids; absent in pre-v6 / Rust chunk npz.
        # Synthesize position-block cohorts (oldest first) so the
        # recency gradient survives the seam instead of collapsing
        # the whole legacy buffer to one uniform cohort.  A Rust
        # chunk loaded only to be re-extended into the main buffer
        # gets a single exact cohort there regardless.
        if "cohorts" in data:
            cohorts = [int(c) for c in data["cohorts"]]
            if len(cohorts) != n:
                raise ValueError(
                    f"cohorts length {len(cohorts)} != examples {n} "
                    f"in {path}; corrupt replay file")
        else:
            cohorts = [i // LEGACY_COHORT_EXAMPLES for i in range(n)]
        examples = []
        for i in range(len(results)):
            start, end = int(offsets[i]), int(offsets[i + 1])
            examples.append(
                TrainingExample(
                    planes=planes[i],
                    policy_indices=indices[start:end],
                    policy_probabilities=probs[start:end],
                    player=chess.WHITE if players[i] else chess.BLACK,
                    result=float(results[i]),
                    policy_weight=float(policy_weights[i]),
                    value_weight=float(value_weights[i]),
                    root_q=float(root_qs[i]),
                    root_q_valid=bool(root_q_valid[i]),
                )
            )
        buffer.extend(examples, _cohorts=cohorts)
        return buffer
