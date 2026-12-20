from __future__ import annotations

import random
from dataclasses import dataclass

import chess

from .config import Config
from .mcts import Evaluator, MCTS


@dataclass
class ArenaResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def score(self) -> float:
        games = self.wins + self.draws + self.losses
        if games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / games


def play_arena_game(
    white: Evaluator,
    black: Evaluator,
    config: Config,
    rng: random.Random | None = None,
) -> float:
    """Return result from White's perspective."""
    rng = rng or random.Random()
    board = chess.Board()
    players = {
        chess.WHITE: MCTS(white, config, rng=rng),
        chess.BLACK: MCTS(black, config, rng=rng),
    }

    while not board.is_game_over(claim_draw=False) and board.ply() < config.max_plies:
        probabilities = players[board.turn].search(
            board,
            simulations=config.evaluation_simulations,
            add_root_noise=False,
        )
        if not probabilities:
            break
        move = max(probabilities, key=probabilities.get)
        board.push(move)

    outcome = board.outcome(claim_draw=False)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def play_arena_match(
    challenger: Evaluator,
    champion: Evaluator,
    games: int,
    config: Config,
    rng: random.Random | None = None,
) -> ArenaResult:
    rng = rng or random.Random()
    result = ArenaResult()
    for game_index in range(games):
        challenger_is_white = game_index % 2 == 0
        white = challenger if challenger_is_white else champion
        black = champion if challenger_is_white else challenger
        white_result = play_arena_game(white, black, config, rng=rng)
        challenger_result = white_result if challenger_is_white else -white_result
        if challenger_result > 0:
            result.wins += 1
        elif challenger_result < 0:
            result.losses += 1
        else:
            result.draws += 1
    return result
