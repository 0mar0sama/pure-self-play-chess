"""Batched parallel self-play.

Many games advance together. During MCTS, one leaf is selected from each
active game, all leaf positions are evaluated by the neural network in one
batch, and the results are backed up into each game's own tree.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import chess
import numpy as np

from .config import Config
from .encoding import encode_board, encode_move
from .mcts import NeuralEvaluator, Node
from .progress import progress_bar
from .self_play import SelfPlayGame, TrainingExample


@dataclass
class _GameState:
    board: chess.Board = field(default_factory=chess.Board)
    examples: list[TrainingExample] = field(default_factory=list)
    root: Node | None = None
    finished: bool = False
    result: float = 0.0
    termination: str = ""


class ParallelSelfPlay:
    def __init__(
        self,
        evaluator: NeuralEvaluator,
        config: Config | None = None,
        rng: random.Random | None = None,
        show_progress: bool = True,
    ):
        self.evaluator = evaluator
        self.config = config or Config()
        self.rng = rng or random.Random()
        self.show_progress = show_progress

    def play_games(self, games: int, parallel_games: int) -> list[SelfPlayGame]:
        if games <= 0:
            return []
        parallel_games = max(1, min(parallel_games, games))
        completed: list[SelfPlayGame] = []
        remaining = games
        while remaining > 0:
            batch_size = min(parallel_games, remaining)
            completed.extend(self._play_batch(batch_size))
            remaining -= batch_size
        return completed

    def _play_batch(self, batch_size: int) -> list[SelfPlayGame]:
        states = [_GameState() for _ in range(batch_size)]
        for state in states:
            for _ in range(self.config.random_opening_plies):
                if state.board.is_game_over(claim_draw=False):
                    break
                state.board.push(self.rng.choice(list(state.board.legal_moves)))
        bar = progress_bar(
            self.config.max_plies,
            desc=f"Self-play {batch_size} games x {self.config.simulations} sims",
            unit="ply",
            enabled=self.show_progress,
        )
        try:
            while not all(state.finished for state in states):
                active = [state for state in states if not state.finished]
                self._initialize_roots(active)
                for _ in range(self.config.simulations):
                    self._simulate_once(active)
                for state in active:
                    self._advance(state)
                finished = sum(1 for state in states if state.finished)
                bar.update(1)
                bar.set_postfix(finished=f"{finished}/{batch_size}")
        finally:
            bar.close()
        return [self._finish(state) for state in states]

    def _initialize_roots(self, states: list[_GameState]) -> None:
        evaluations = self.evaluator.evaluate_batch([state.board for state in states])
        for state, (priors, _value) in zip(states, evaluations):
            state.root = Node(prior=1.0)
            state.root.children = {
                move: Node(prior=prior) for move, prior in priors.items()
            }
            self._add_dirichlet_noise(state.root)

    def _simulate_once(self, states: list[_GameState]) -> None:
        pending: list[tuple[_GameState, list[Node], chess.Board]] = []
        for state in states:
            assert state.root is not None
            board = state.board.copy()
            path = [state.root]
            node = state.root
            while node.children and not board.is_game_over(claim_draw=False):
                move, node = self._select_child(node)
                board.push(move)
                path.append(node)
            if board.is_game_over(claim_draw=False):
                self._backup(path, self._terminal_value(board))
            else:
                pending.append((state, path, board))

        if not pending:
            return
        evaluations = self.evaluator.evaluate_batch([board for _, _, board in pending])
        for (_state, path, _board), (priors, value) in zip(pending, evaluations):
            leaf = path[-1]
            if not leaf.children:
                leaf.children = {
                    move: Node(prior=prior) for move, prior in priors.items()
                }
            self._backup(path, value)

    def _advance(self, state: _GameState) -> None:
        assert state.root is not None
        total_visits = sum(child.visit_count for child in state.root.children.values())
        if total_visits == 0:
            total_prior = sum(child.prior for child in state.root.children.values()) or 1.0
            probabilities = {
                move: child.prior / total_prior
                for move, child in state.root.children.items()
            }
        else:
            probabilities = {
                move: child.visit_count / total_visits
                for move, child in state.root.children.items()
            }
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
                planes=encode_board(state.board),
                policy_indices=np.array(
                    [encode_move(state.board, move) for move in moves], dtype=np.int64
                ),
                policy_probabilities=probs.astype(np.float32),
                player=state.board.turn,
            )
        )

        if state.board.ply() < self.config.temperature_plies and self.config.temperature > 0:
            adjusted = probs ** (1.0 / self.config.temperature)
            adjusted = adjusted / adjusted.sum()
            move = self.rng.choices(moves, weights=adjusted, k=1)[0]
        else:
            move = moves[int(np.argmax(probs))]
        state.board.push(move)

        outcome = state.board.outcome(claim_draw=False)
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
        return SelfPlayGame(
            examples=state.examples,
            result=state.result,
            plies=state.board.ply(),
            termination=state.termination,
        )

    def _select_child(self, node: Node) -> tuple[chess.Move, Node]:
        parent_visits = max(1, node.visit_count)
        best_move: chess.Move | None = None
        best_child: Node | None = None
        best_score = -math.inf
        for move, child in node.children.items():
            q_value = -child.mean_value
            u_value = (
                self.config.c_puct
                * child.prior
                * math.sqrt(parent_visits)
                / (1 + child.visit_count)
            )
            score = q_value + u_value
            if score > best_score:
                best_score = score
                best_move = move
                best_child = child
        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _add_dirichlet_noise(self, root: Node) -> None:
        if not root.children:
            return
        moves = list(root.children)
        noise = np.random.default_rng(self.rng.randrange(2**32)).dirichlet(
            [self.config.dirichlet_alpha] * len(moves)
        )
        fraction = self.config.dirichlet_fraction
        for move, noise_value in zip(moves, noise):
            child = root.children[move]
            child.prior = (1.0 - fraction) * child.prior + fraction * float(noise_value)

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
