from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from typing import Protocol

import chess
import numpy as np
import torch

from .config import Config
from .encoding import encode_board, legal_move_indices
from .model import PolicyValueNetwork


def _threefold_claim_possible(board: chess.Board) -> bool:
    """Exact precheck for a threefold claim (mirrors Rust
    history::segment_has_duplicate): a claim needs some position
    counted twice in the repetition segment (current 3rd
    occurrence, or a legal move reaching a twice-counted
    position), and a duplicated position has the same occupied
    bitboard at the same ply parity.  No duplicate occupancy =>
    no claim, so the ~300us can_claim_threefold_repetition scan
    only runs when a claim is actually possible.  False positives
    (same occupancy, different pieces/segment) just run the exact
    check.  board._stack[i].occupied is the occupancy before
    move i (python-chess internal, same field is_repetition's
    fast check uses); if it is unavailable, assume possible.
    """
    stack = getattr(board, "_stack", None)
    if stack is None:
        return True
    seen = {(len(board.move_stack) & 1, board.occupied)}
    for i, state in enumerate(stack):
        key = (i & 1, state.occupied)
        if key in seen:
            return True
        seen.add(key)
    return False


def is_terminal(board: chess.Board) -> bool:
    """Claim-aligned terminal test (fixed-v5, mirrors Rust
    history::search_terminal_value): mate/stalemate/automatic
    draws, plus claimable draws as exact-draw terminals -- the
    game ends on the claimable position (outcome(claim_draw=
    True)), so search must not evaluate past it.  The old test
    (halfmove>=100 or is_repetition(3)) missed claims one ply
    early: threefold claimable via a move reaching a twice-
    counted position, and fifty-move claimable at halfmove 99
    with a non-zeroing move.  can_claim_draw() costs ~300us at
    every node, so it is gated: fifty only at halfmove>=99,
    threefold only when _threefold_claim_possible.  Mate keeps
    precedence in _terminal_value (outcome claim_draw=False).
    """
    if board.is_game_over(claim_draw=False):
        return True
    if board.halfmove_clock >= 99 and board.can_claim_fifty_moves():
        return True
    return (_threefold_claim_possible(board)
            and board.can_claim_threefold_repetition())


class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        """Return legal-move priors and value for the side to move."""
        ...


class NeuralEvaluator:
    def __init__(self, model: PolicyValueNetwork, device: str | torch.device = "cpu"):
        self.model = model
        self.device = torch.device(device)
        # channels_last measured 1.29x train / 1.07x inference on Omar's
        # i7-1165G7 (2026-12-21 benchmark); bf16 was 0.49x, do not use.
        self.model.to(self.device, memory_format=torch.channels_last)

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        return self.evaluate_batch([board])[0]

    @torch.no_grad()
    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> list[tuple[dict[chess.Move, float], float]]:
        if not boards:
            return []
        self.model.eval()
        input_planes = int(getattr(self.model.config, "input_planes", 20))
        planes = torch.from_numpy(
            np.stack(
                [encode_board(board, input_planes=input_planes) for board in boards]
            )
        ).to(self.device, memory_format=torch.channels_last)
        logits_batch, values = self.model(planes)
        logits_batch = logits_batch.detach().cpu().numpy()
        values = values.detach().cpu().numpy()

        results: list[tuple[dict[chess.Move, float], float]] = []
        for board, logits, value in zip(boards, logits_batch, values):
            move_indices = legal_move_indices(board)
            if not move_indices:
                results.append(({}, float(value)))
                continue
            # Vectorized legal-logit gather/softmax (v6 sampling
            # glue): fancy-index instead of a Python list comp.
            indices = np.fromiter(
                move_indices.values(), dtype=np.intp, count=len(move_indices)
            )
            legal_logits = logits[indices]
            legal_logits = legal_logits - legal_logits.max()
            probabilities = np.exp(legal_logits)
            probabilities = probabilities / probabilities.sum()
            priors = dict(
                zip(move_indices.keys(), probabilities.tolist())
            )
            results.append((priors, float(value)))
        return results


@dataclass(slots=True)
class Node:
    """Search node with lazy children.

    Expansion stores only the legal moves and their priors (two lists);
    a child Node object is created the first time selection actually
    visits that move. Previously every expansion allocated a Node for
    every legal move (~35), most never visited. Selection scores,
    tie-breaking order, visit counts and Dirichlet handling are
    identical: unmaterialized moves score with visit_count=0 and
    FPU Q = parent_Q - fpu_reduction (see select_child).
    """

    prior: float
    # Prior before Dirichlet noise; tree reuse resets root priors to the
    # stored base priors before adding fresh root noise.
    base_prior: float = -1.0
    visit_count: int = 0
    value_sum: float = 0.0
    # Net value at expansion (side-to-move perspective), the FPU
    # anchor while visit_count == 0 (v6, review v4 finding 5;
    # mirrors Rust Node::fpu_anchor).  A freshly expanded root has
    # no backups, so without this unvisited children got
    # Q = -fpu_reduction regardless of the position; interior /
    # reused nodes were anchored by their mean.  Not a seeded
    # visit: counts and sqrt(N) terms keep existing semantics.
    fpu_anchor: float | None = None
    # Materialized (visited at least once by selection) children only.
    children: dict[chess.Move, "Node"] = field(default_factory=dict)
    # Expansion data: legal moves in evaluator order, current priors
    # (Dirichlet-noised at the root), and priors before noise.
    moves: list[chess.Move] | None = None
    priors: list[float] | None = None
    base_priors: list[float] | None = None

    def __post_init__(self):
        if self.base_prior < 0:
            self.base_prior = self.prior

    @property
    def mean_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    @property
    def fpu_parent_q(self) -> float:
        """Parent Q for FPU: backup mean once any exist, else the
        expansion-value anchor, else 0 (never evaluated)."""
        if self.visit_count:
            return self.value_sum / self.visit_count
        return self.fpu_anchor if self.fpu_anchor is not None else 0.0

    @property
    def is_expanded(self) -> bool:
        return self.moves is not None

    def expand(
        self, priors: dict[chess.Move, float], value: float | None = None
    ) -> None:
        self.moves = list(priors)
        self.base_priors = list(priors.values())
        self.priors = list(self.base_priors)
        if value is not None:
            self.fpu_anchor = float(value)

    def reset_priors_to_base(self) -> None:
        """Undo root Dirichlet noise before re-applying fresh noise."""
        if self.base_priors is not None:
            self.priors = list(self.base_priors)

    def materialize(self, index: int) -> "Node":
        """Return the child for moves[index], creating it on first visit."""
        assert self.moves is not None and self.base_priors is not None
        move = self.moves[index]
        child = self.children.get(move)
        if child is None:
            child = Node(prior=self.base_priors[index])
            self.children[move] = child
        return child

    def child_visits(self) -> list[int]:
        """Visit count per legal move (0 for never-selected moves)."""
        assert self.moves is not None
        children = self.children
        return [
            children[move].visit_count if move in children else 0
            for move in self.moves
        ]


def config_value(config, name: str, default):
    """Config field with contract default (works before/after fields land)."""
    return getattr(config, name, default)


def prior_visit_kl(priors, visit_probs) -> float:
    """KL(visit || prior) in nats; 0 when search just echoes the prior."""
    prior_arr = np.maximum(np.asarray(priors, dtype=np.float64), 1e-12)
    visit_arr = np.asarray(visit_probs, dtype=np.float64)
    positive = visit_arr > 0.0
    if not positive.any():
        return 0.0
    visit_pos = visit_arr[positive]
    return float(np.sum(visit_pos * np.log(visit_pos / prior_arr[positive])))


def select_child(
    node: Node, c_puct: float = 0.8, fpu_reduction: float = 0.2
) -> tuple[chess.Move, Node]:
    """PUCT selection over all legal moves, materializing only the winner.

    Shared by MCTS and parallel self-play so both search identically.

    Sign convention (matches the Rust contract): a node's ``value_sum``
    is from the perspective of the side to move *at that node*, so a
    visited child's Q from the parent's perspective is
    ``-child.mean_value``. An unvisited child gets first-play urgency
    ``Q = parent_Q - fpu_reduction`` where ``parent_Q`` is the parent
    node's own mean backup value (side-to-move-at-parent perspective),
    or -- before any backup, i.e. a freshly expanded root -- the net
    value recorded at expansion (``fpu_anchor``, v6; previously
    discarded, so every arena/UCI root searched with unvisited
    Q = -fpu_reduction). The old Q=0 FPU was asymmetric: in a won
    position every unvisited move looked worse than it is, in a lost
    position every unvisited move looked like a draw, and at 64 sims a
    near-zero-prior mate could never outbid the prior bonus of a
    popular move.
    """
    assert node.moves is not None and node.priors is not None
    parent_visits = max(1, node.visit_count)
    sqrt_parent = math.sqrt(parent_visits)
    unvisited_q = node.fpu_parent_q - fpu_reduction
    children = node.children
    best_index = -1
    best_score = -math.inf
    for index, move in enumerate(node.moves):
        child = children.get(move)
        if child is not None and child.visit_count:
            q_value = -(child.value_sum / child.visit_count)
            visits = child.visit_count
        else:
            q_value = unvisited_q
            visits = 0
        score = q_value + c_puct * node.priors[index] * sqrt_parent / (1 + visits)
        if score > best_score:
            best_score = score
            best_index = index
    assert best_index >= 0
    return node.moves[best_index], node.materialize(best_index)


def add_dirichlet_noise(node: Node, alpha: float, fraction: float, rng) -> None:
    """Apply root Dirichlet noise to the stored priors list."""
    if not node.moves:
        return
    assert node.priors is not None
    noise = np.random.default_rng(rng.randrange(2**32)).dirichlet(
        [alpha] * len(node.moves)
    )
    priors = np.asarray(node.priors, dtype=np.float64)
    node.priors = ((1.0 - fraction) * priors + fraction * noise).tolist()


class MCTS:
    def __init__(
        self,
        evaluator: Evaluator,
        config: Config | None = None,
        rng: random.Random | None = None,
    ):
        self.evaluator = evaluator
        self.config = config or Config()
        self.rng = rng or random.Random()
        # Instrumentation from the most recent search (see search()).
        self.last_stats: dict = {}

    def search(
        self,
        board: chess.Board,
        simulations: int,
        add_root_noise: bool = False,
        time_limit: float | None = None,
        allowed_moves=None,
        stop_event=None,
        ignore_root_claimable_draw: bool = False,
    ) -> dict[chess.Move, float]:
        """Visit distribution over root moves.

        ``allowed_moves`` restricts the root to a subset of legal moves
        (UCI ``searchmoves``). ``stop_event`` (threading.Event-like) is
        polled between simulations. ``ignore_root_claimable_draw`` still
        searches a root where a draw is claimable (threefold/fifty-move)
        but legal moves exist, so a GUI engine returns a legal move
        instead of 0000; interior claimable positions still score as
        draws. Sets ``self.last_stats`` with simulations actually run,
        root value, prior-vs-visit KL and carried-visit fraction (0 for
        this fresh-root search; tree-reuse self-play reports its own).
        """
        self.last_stats = {
            "simulations_requested": simulations,
            "simulations_run": 0,
            "root_value": 0.0,
            "prior_visit_kl": 0.0,
            "carried_visit_fraction": 0.0,
            "c_puct": config_value(self.config, "c_puct", 0.8),
            "fpu_reduction": config_value(self.config, "fpu_reduction", 0.2),
        }
        if not any(board.legal_moves):
            return {}
        if is_terminal(board) and not ignore_root_claimable_draw:
            return {}
        if board.is_game_over(claim_draw=False):
            return {}

        root = Node(prior=1.0)
        self._expand(root, board)
        if allowed_moves is not None:
            allowed = set(allowed_moves)
            assert root.moves is not None and root.base_priors is not None
            keep = [i for i, m in enumerate(root.moves) if m in allowed]
            if not keep:
                return {}
            root.moves = [root.moves[i] for i in keep]
            root.base_priors = [root.base_priors[i] for i in keep]
            total = sum(root.base_priors) or 1.0
            root.base_priors = [p / total for p in root.base_priors]
            root.priors = list(root.base_priors)
        if add_root_noise:
            self._add_dirichlet_noise(root)

        deadline = time.monotonic() + time_limit if time_limit else None
        run = 0
        for i in range(max(0, simulations)):
            if stop_event is not None and stop_event.is_set():
                break
            if deadline is not None and i % 8 == 0 and time.monotonic() >= deadline:
                break
            self._simulate(root, board.copy(), ignore_root_claimable_draw)
            run += 1

        assert root.moves is not None and root.priors is not None
        assert root.base_priors is not None
        visits = root.child_visits()
        total_visits = sum(visits)
        if total_visits == 0:
            # With zero simulations, fall back to normalized priors.
            total_prior = sum(root.priors) or 1.0
            distribution = {
                move: prior / total_prior
                for move, prior in zip(root.moves, root.priors)
            }
        else:
            distribution = {
                move: visit_count / total_visits
                for move, visit_count in zip(root.moves, visits)
            }
        base_total = sum(root.base_priors) or 1.0
        self.last_stats.update(
            simulations_run=run,
            root_value=root.mean_value,
            root_fpu_anchor=root.fpu_anchor,
            prior_visit_kl=prior_visit_kl(
                [p / base_total for p in root.base_priors],
                [distribution[m] for m in root.moves],
            ),
        )
        return distribution

    def _expand(self, node: Node, board: chess.Board) -> float:
        priors, value = self.evaluator.evaluate(board)
        # Record the net value as the FPU anchor (v6): at a fresh
        # root this is the only parent-Q evidence before backups.
        node.expand(priors, value)
        return value

    def _add_dirichlet_noise(self, root: Node) -> None:
        add_dirichlet_noise(
            root,
            config_value(self.config, "dirichlet_alpha", 0.3),
            config_value(self.config, "dirichlet_fraction", 0.1),
            self.rng,
        )

    def _simulate(
        self, root: Node, board: chess.Board, ignore_root_claimable_draw: bool = False
    ) -> None:
        path: list[Node] = [root]
        node = root

        while node.is_expanded and (
            not is_terminal(board)
            or (ignore_root_claimable_draw and len(path) == 1)
        ):
            move, node = self._select_child(node)
            board.push(move)
            path.append(node)

        if is_terminal(board) and len(path) > 1:
            value = self._terminal_value(board)
        elif node.is_expanded:
            # Claimable-draw root forced through selection above lands
            # here only if it had no legal move, handled in search().
            value = self._terminal_value(board)
        else:
            value = self._expand(node, board)

        # Value is from the leaf side-to-move perspective. Flip it as it
        # propagates to each parent.
        for path_node in reversed(path):
            path_node.visit_count += 1
            path_node.value_sum += value
            value = -value

    def _select_child(self, node: Node) -> tuple[chess.Move, Node]:
        return select_child(
            node,
            config_value(self.config, "c_puct", 0.8),
            config_value(self.config, "fpu_reduction", 0.2),
        )

    @staticmethod
    def _terminal_value(board: chess.Board) -> float:
        outcome = board.outcome(claim_draw=False)
        if outcome is None or outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0
