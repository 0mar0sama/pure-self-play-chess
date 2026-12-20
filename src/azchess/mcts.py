from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Protocol

import chess
import numpy as np
import torch

from .config import Config
from .encoding import encode_board, legal_move_indices
from .model import PolicyValueNetwork


class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        """Return legal-move priors and value for the side to move."""
        ...


class NeuralEvaluator:
    def __init__(self, model: PolicyValueNetwork, device: str | torch.device = "cpu"):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        return self.evaluate_batch([board])[0]

    @torch.no_grad()
    def evaluate_batch(
        self, boards: list[chess.Board]
    ) -> list[tuple[dict[chess.Move, float], float]]:
        if not boards:
            return []
        self.model.eval()
        planes = torch.from_numpy(np.stack([encode_board(board) for board in boards])).to(
            self.device
        )
        logits_batch, values = self.model(planes)
        logits_batch = logits_batch.detach().cpu().numpy()
        values = values.detach().cpu().numpy()

        results: list[tuple[dict[chess.Move, float], float]] = []
        for board, logits, value in zip(boards, logits_batch, values):
            move_indices = legal_move_indices(board)
            if not move_indices:
                results.append(({}, float(value)))
                continue
            legal_logits = np.array([logits[index] for index in move_indices.values()])
            legal_logits = legal_logits - legal_logits.max()
            probabilities = np.exp(legal_logits)
            probabilities = probabilities / probabilities.sum()
            priors = {
                move: float(probability)
                for move, probability in zip(move_indices.keys(), probabilities)
            }
            results.append((priors, float(value)))
        return results


@dataclass
class Node:
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict[chess.Move, "Node"] = field(default_factory=dict)

    @property
    def mean_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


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

    def search(
        self,
        board: chess.Board,
        simulations: int,
        add_root_noise: bool = False,
    ) -> dict[chess.Move, float]:
        if board.is_game_over(claim_draw=False):
            return {}

        root = Node(prior=1.0)
        self._expand(root, board)
        if add_root_noise:
            self._add_dirichlet_noise(root)

        for _ in range(simulations):
            self._simulate(root, board.copy())

        total_visits = sum(child.visit_count for child in root.children.values())
        if total_visits == 0:
            # With zero simulations, fall back to normalized priors.
            total_prior = sum(child.prior for child in root.children.values()) or 1.0
            return {
                move: child.prior / total_prior for move, child in root.children.items()
            }
        return {
            move: child.visit_count / total_visits
            for move, child in root.children.items()
        }

    def _expand(self, node: Node, board: chess.Board) -> float:
        priors, value = self.evaluator.evaluate(board)
        node.children = {move: Node(prior=prior) for move, prior in priors.items()}
        return value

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

    def _simulate(self, root: Node, board: chess.Board) -> None:
        path: list[Node] = [root]
        node = root

        while node.children and not board.is_game_over(claim_draw=False):
            move, node = self._select_child(node)
            board.push(move)
            path.append(node)

        if board.is_game_over(claim_draw=False):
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
        parent_visits = max(1, node.visit_count)
        best_move: chess.Move | None = None
        best_child: Node | None = None
        best_score = -math.inf

        for move, child in node.children.items():
            # Child mean value is from the opponent's perspective after the
            # move, so negate it for the current player.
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

    @staticmethod
    def _terminal_value(board: chess.Board) -> float:
        outcome = board.outcome(claim_draw=False)
        if outcome is None or outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0
