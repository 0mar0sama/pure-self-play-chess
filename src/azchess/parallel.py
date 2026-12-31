"""Batched parallel self-play.

Many games advance together. During MCTS, one leaf is selected from each
active game, all leaf positions are evaluated by the neural network in one
batch, and the results are backed up into each game's own tree.

Tree reuse with delta targets: the played move's subtree is carried into
the next ply so search keeps its work, but the policy target, the played
move and the resign value are computed from the *fresh* visits/value
added at this root only (snapshot at root init, subtract at advance).
Carried visits came from the opponent's search with the opponent's
Dirichlet noise; counting them made ~43% of some targets stale.
Python self-play has no forced playouts (Rust-only), so there are no
forced visits to exclude from the resign value here.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import chess
import numpy as np

from .config import Config
from .encoding import _encode_move_unchecked, encode_board
from .mcts import (
    NeuralEvaluator,
    Node,
    add_dirichlet_noise,
    config_value,
    is_terminal,
    prior_visit_kl,
    select_child,
)
from .progress import progress_bar
from .self_play import SelfPlayGame, TrainingExample, no_resign_game


def delta_probabilities(root: Node, snapshot_visits: dict) -> tuple[dict, float, float]:
    """Fresh-visit policy target for a (possibly reused) root.

    Returns (probabilities, carried_visit_fraction, prior_visit_kl).
    ``snapshot_visits`` maps move -> child visits when this root's
    search started; only visits added since count toward the target.
    KL is KL(delta visit distribution || base prior), i.e. how far
    search moved from the net's raw opinion. Falls back to priors when
    no fresh visits exist (0 simulations).
    """
    assert root.moves is not None and root.priors is not None
    assert root.base_priors is not None
    visits = root.child_visits()
    carried = [snapshot_visits.get(move, 0) for move in root.moves]
    delta = [max(0, v - c) for v, c in zip(visits, carried)]
    total_delta = sum(delta)
    total_visits = sum(visits)
    carried_fraction = sum(carried) / total_visits if total_visits else 0.0
    if total_delta == 0:
        total_prior = sum(root.priors) or 1.0
        probabilities = {
            move: prior / total_prior
            for move, prior in zip(root.moves, root.priors)
        }
    else:
        probabilities = {
            move: d / total_delta for move, d in zip(root.moves, delta)
        }
    base_total = sum(root.base_priors) or 1.0
    kl = prior_visit_kl(
        [p / base_total for p in root.base_priors],
        [probabilities[m] for m in root.moves],
    )
    return probabilities, carried_fraction, kl


def fresh_root_value(root: Node, snapshot_visits: int, snapshot_value_sum: float):
    """Mean root value from fresh backups only, or None if none yet.

    Root value_sum is from the side-to-move-at-root perspective, so the
    delta mean is directly the resign signal for that side.
    """
    fresh = root.visit_count - snapshot_visits
    if fresh <= 0:
        return None
    return (root.value_sum - snapshot_value_sum) / fresh


@dataclass
class _GameState:
    board: chess.Board = field(default_factory=chess.Board)
    examples: list[TrainingExample] = field(default_factory=list)
    root: Node | None = None
    finished: bool = False
    result: float = 0.0
    termination: str = ""
    resign_streak: dict = field(
        default_factory=lambda: {chess.WHITE: 0, chess.BLACK: 0}
    )
    # Delta-target snapshot taken at root init, before simulations.
    snapshot_child_visits: dict = field(default_factory=dict)
    snapshot_root_visits: int = 0
    snapshot_root_value_sum: float = 0.0
    no_resign: bool = False
    would_have_resigned: bool = False
    carried_fraction_sum: float = 0.0
    kl_sum: float = 0.0
    measured_plies: int = 0


class ParallelSelfPlay:
    def __init__(
        self,
        evaluator: NeuralEvaluator,
        config: Config | None = None,
        rng: random.Random | None = None,
        show_progress: bool = True,
        progress_callback=None,
    ):
        self.evaluator = evaluator
        self.config = config or Config()
        self.rng = rng or random.Random()
        self.show_progress = show_progress
        # Called after every ply with (finished_games, batch_size).
        # Used by multiprocessing workers to report live progress.
        self.progress_callback = progress_callback
        # Aggregate instrumentation over the last play_games call.
        self.last_stats: dict = {}

    def play_games(self, games: int, parallel_games: int) -> list[SelfPlayGame]:
        """Play `games` games keeping `parallel_games` active at all times.

        Continuous refill: the moment a game finishes, a fresh game takes
        its slot, so the inference batch stays full instead of shrinking
        to 1-4 games during the tail of a fixed batch (the old behavior
        wasted the last part of every worker's share). Same recipe and
        distributions; only scheduling/interleaving changes.
        """
        if games <= 0:
            return []
        parallel_games = max(1, min(parallel_games, games))
        completed: list[SelfPlayGame] = []
        active: list[_GameState] = []
        started = 0
        shown = 0
        bar = progress_bar(
            games,
            desc=f"Self-play {games} games x {self.config.simulations} sims",
            unit="game",
            enabled=self.show_progress,
        )
        try:
            while len(completed) < games:
                while len(active) < parallel_games and started < games:
                    active.append(self._new_state())
                    started += 1
                self._initialize_roots(active)
                for _ in range(self.config.simulations):
                    self._simulate_once(active)
                still_active: list[_GameState] = []
                for state in active:
                    self._advance(state)
                    if state.finished:
                        completed.append(self._finish(state))
                    else:
                        still_active.append(state)
                active = still_active
                if len(completed) > shown:
                    bar.update(len(completed) - shown)
                    shown = len(completed)
                bar.set_postfix(finished=f"{len(completed)}/{games}")
                if self.progress_callback is not None:
                    self.progress_callback(len(completed), parallel_games)
        finally:
            bar.close()
        if completed:
            n = len(completed)
            self.last_stats = {
                "games": n,
                "carried_visit_fraction": sum(
                    g.stats.get("carried_visit_fraction", 0.0) for g in completed
                ) / n,
                "prior_visit_kl": sum(
                    g.stats.get("prior_visit_kl", 0.0) for g in completed
                ) / n,
                "no_resign_games": sum(
                    1 for g in completed if g.stats.get("no_resign")
                ),
                "would_have_resigned_games": sum(
                    1 for g in completed if g.stats.get("would_have_resigned")
                ),
            }
        return completed

    def _new_state(self) -> _GameState:
        state = _GameState(no_resign=no_resign_game(self.config, self.rng))
        for _ in range(config_value(self.config, "random_opening_plies", 0)):
            if state.board.is_game_over(claim_draw=True):
                break
            state.board.push(self.rng.choice(list(state.board.legal_moves)))
        return state

    def _initialize_roots(self, states: list[_GameState]) -> None:
        # Tree reuse (AlphaZero-style): states whose root was carried over
        # from the played move keep their subtree and visit counts; only
        # fresh states need a network evaluation. Root Dirichlet noise is
        # re-applied from base priors either way.
        fresh = [state for state in states if state.root is None]
        if fresh:
            evaluations = self.evaluator.evaluate_batch(
                [state.board for state in fresh]
            )
            for state, (priors, value) in zip(fresh, evaluations):
                state.root = Node(prior=1.0)
                # Fresh-root FPU anchor (fixed-v6 finding 5): the
                # expansion value is the parent Q for unvisited
                # children until backups exist; discarding it made
                # every fresh root search with unvisited
                # Q = -fpu_reduction (mirrors mcts.MCTS._expand).
                state.root.expand(priors, value)
        for state in states:
            assert state.root is not None
            state.root.reset_priors_to_base()
            self._add_dirichlet_noise(state.root)
            # Snapshot carried visits/value before this ply's search so
            # target/move/resign can use fresh deltas only.
            assert state.root.moves is not None
            state.snapshot_child_visits = dict(
                zip(state.root.moves, state.root.child_visits())
            )
            state.snapshot_root_visits = state.root.visit_count
            state.snapshot_root_value_sum = state.root.value_sum

    def _simulate_once(self, states: list[_GameState]) -> None:
        pending: list[tuple[_GameState, list[Node], chess.Board]] = []
        for state in states:
            assert state.root is not None
            board = state.board.copy()
            path = [state.root]
            node = state.root
            while node.is_expanded and not is_terminal(board):
                move, node = self._select_child(node)
                board.push(move)
                path.append(node)
            if is_terminal(board):
                self._backup(path, self._terminal_value(board))
            else:
                pending.append((state, path, board))

        if not pending:
            return
        evaluations = self.evaluator.evaluate_batch([board for _, _, board in pending])
        for (_state, path, _board), (priors, value) in zip(pending, evaluations):
            leaf = path[-1]
            if not leaf.is_expanded:
                # Same anchor for interior leaves (fixed-v6): if
                # this node later becomes a reused root before any
                # backup lands in it, FPU still sees its value.
                leaf.expand(priors, value)
            self._backup(path, value)

    def _advance(self, state: _GameState) -> None:
        assert state.root is not None
        # AlphaZero-style resignation from the fresh-delta root value
        # only (carried opponent-search value excluded; no forced
        # playouts exist in Python self-play). No-resign calibration
        # games record would_have_resigned and play on.
        resign_value = config_value(self.config, "resign_value", 0.0)
        if resign_value < 0 and state.board.ply() >= config_value(
            self.config, "resign_min_ply", 40
        ):
            root_value = fresh_root_value(
                state.root, state.snapshot_root_visits, state.snapshot_root_value_sum
            )
            if root_value is not None:
                side = state.board.turn
                if root_value < resign_value:
                    state.resign_streak[side] += 1
                else:
                    state.resign_streak[side] = 0
                if state.resign_streak[side] >= config_value(
                    self.config, "resign_plies", 8
                ):
                    state.would_have_resigned = True
                    if not state.no_resign:
                        state.finished = True
                        state.termination = "resignation"
                        state.result = -1.0 if side == chess.WHITE else 1.0
                        return
        probabilities, carried_fraction, kl = delta_probabilities(
            state.root, state.snapshot_child_visits
        )
        state.carried_fraction_sum += carried_fraction
        state.kl_sum += kl
        state.measured_plies += 1
        if not probabilities:
            state.finished = True
            state.result = 0.0
            state.termination = "no_legal_moves"
            return

        moves = list(probabilities)
        probs = np.array([probabilities[move] for move in moves], dtype=np.float64)
        probs = probs / probs.sum()
        state.examples.append(
            TrainingExample(
                planes=encode_board(
                    state.board,
                    input_planes=int(config_value(self.config, "input_planes", 20)),
                ),
                policy_indices=np.array(
                    [_encode_move_unchecked(state.board, move) for move in moves], dtype=np.int64
                ),
                policy_probabilities=probs.astype(np.float32),
                player=state.board.turn,
                root_q=float(
                    fresh_root_value(
                        state.root,
                        state.snapshot_root_visits,
                        state.snapshot_root_value_sum,
                    )
                    or 0.0
                ),
                root_q_valid=fresh_root_value(
                    state.root,
                    state.snapshot_root_visits,
                    state.snapshot_root_value_sum,
                )
                is not None,
            )
        )

        temperature = config_value(self.config, "temperature", 1.0)
        if (
            state.board.ply() < config_value(self.config, "temperature_plies", 20)
            and temperature > 0
        ):
            adjusted = probs ** (1.0 / temperature)
            adjusted = adjusted / adjusted.sum()
            move = self.rng.choices(moves, weights=adjusted, k=1)[0]
        else:
            move = moves[int(np.argmax(probs))]
        state.board.push(move)
        # Carry the played move's subtree into the next ply (tree reuse).
        # If that child was never expanded, next root starts fresh.
        child = state.root.children.get(move)
        state.root = child if (child is not None and child.is_expanded) else None

        outcome = state.board.outcome(claim_draw=True)
        if outcome is not None:
            state.finished = True
            state.termination = str(outcome.termination)
            state.result = (
                0.0
                if outcome.winner is None
                else (1.0 if outcome.winner == chess.WHITE else -1.0)
            )
        elif state.board.ply() >= self.config.max_plies:
            state.finished = True
            state.termination = "max_plies"
            state.result = 0.0

    def _finish(self, state: _GameState) -> SelfPlayGame:
        for example in state.examples:
            if state.result == 0.0:
                example.result = -self.config.draw_contempt
            else:
                example.result = state.result if example.player == chess.WHITE else -state.result
        measured = state.measured_plies
        return SelfPlayGame(
            examples=state.examples,
            result=state.result,
            plies=state.board.ply(),
            termination=state.termination,
            stats={
                "carried_visit_fraction": (
                    state.carried_fraction_sum / measured if measured else 0.0
                ),
                "prior_visit_kl": state.kl_sum / measured if measured else 0.0,
                "measured_plies": measured,
                "no_resign": state.no_resign,
                "would_have_resigned": state.would_have_resigned,
            },
        )

    def _select_child(self, node: Node) -> tuple[chess.Move, Node]:
        return select_child(
            node,
            config_value(self.config, "c_puct", 0.8),
            config_value(self.config, "fpu_reduction", 0.2),
        )

    def _add_dirichlet_noise(self, root: Node) -> None:
        add_dirichlet_noise(
            root,
            config_value(self.config, "dirichlet_alpha", 0.3),
            config_value(self.config, "dirichlet_fraction", 0.1),
            self.rng,
        )

    @staticmethod
    def _backup(path: list[Node], value: float) -> None:
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    @staticmethod
    def _terminal_value(board: chess.Board) -> float:
        outcome = board.outcome(claim_draw=False)
        if outcome is None or outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0
