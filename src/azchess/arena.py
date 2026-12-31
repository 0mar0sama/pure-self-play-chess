"""Arena measurement: paired openings + honest score intervals.

Pure measurement, never training data. A pair samples one opening
(temperature plies from the real start position, seeded) and plays it
with both colors, so opening luck cancels instead of inflating the
score variance.

Intervals (2026-12-23 review v3 finding 4): the old trinomial Wald
interval collapsed to zero width at the boundaries (0/20, 20/20, and
all-draws all printed fake precision).  It is replaced by:

- ``bayesian_score_ci`` (unpaired games): exact quantiles of the
  score ``p_win + 0.5 * p_draw`` under a Jeffreys Dirichlet(0.5, 0.5,
  0.5) prior on (win, draw, loss) probabilities.  The prior keeps the
  interval honestly wide at 0/20 and 20/20 and narrow-but-nonzero
  for all draws.  ``trinomial_score_ci`` is kept as a compatibility
  alias with these semantics.
- ``paired_score_ci`` (paired openings): the pair, not the game, is
  the sampling unit.  Pair scores live in {0, .25, .5, .75, 1}
  (pentanomial); a Jeffreys Dirichlet(0.5 per category) posterior
  over pair-score categories gives a mean/variance, reported as a
  logit-normal credible interval.  Within-pair correlation (either
  sign) is therefore inside the interval instead of assumed away.
  ``pair_level_se`` is the plain cluster-robust standard error of
  the pair means, reported alongside.
- ``wilson_score_ci``: Wilson interval for a plain binomial rate
  (e.g. tactical-suite hits), which also never collapses at 0/n
  or n/n.

Opening generation is label-symmetric: at each temperature ply BOTH
evaluators search the position and the move is sampled from the
average of their visit distributions, so swapping the two players
cannot change the opening distribution (score(A, B) and
1 - score(B, A) measure the same thing).  The old method sampled
with A as White / B as Black, matching the pair's first game.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import chess

from .config import Config
from .mcts import Evaluator, MCTS, config_value

# Jeffreys prior pseudo-count per outcome category.  Disclosed in
# every protocol header that reports these intervals; it shrinks
# small samples toward 0.5 instead of printing boundary certainty.
JEFFREYS_ALPHA = 0.5

CI_METHOD_UNPAIRED = (
    "bayesian Dirichlet(0.5,0.5,0.5) trinomial score credible interval"
)
CI_METHOD_PAIRED = (
    "pentanomial pair-level Dirichlet(0.5/category) logit-normal "
    "credible interval (pair = sampling unit)"
)

# Measurement search is NOT training search; every measurement
# protocol header records this delta so a verdict is never read as
# training-search strength (review v3 finding 4).
SEARCH_DELTA_NOTE = {
    "measurement_search": (
        "Python MCTS, fresh root every move (carried visits 0), "
        "no forced playouts, no Dirichlet noise, deterministic "
        "argmax-visit move choice after the sampled opening"
    ),
    "training_search": (
        "Rust MCTS with forced playouts (budget 12, uniform floor 4), "
        "tree reuse (carried-visit fraction ~0.36-0.42), Dirichlet "
        "noise and temperature move choice in self-play"
    ),
    "implication": (
        "arena/tactical/Stockfish numbers measure the net under "
        "measurement search at the stated sims, not under the "
        "training search that generated the data"
    ),
}


def file_sha256(path: str | Path) -> str | None:
    """sha256 of a checkpoint/engine file for protocol headers."""
    path = Path(path)
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ----------------------------------------------------------------------
# Intervals
# ----------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function."""
    max_iter, eps, fpmin = 200, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b): CDF of Beta(a, b) at x."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _score_cdf(x: float, a_win: float, a_draw: float, a_loss: float) -> float:
    """P(p_win + 0.5 p_draw <= x) under Dirichlet(a_win, a_draw, a_loss).

    Condition on t = p_draw ~ Beta(a_draw, a_win + a_loss); given t,
    p_win = (1 - t) * Q with Q ~ Beta(a_win, a_loss) independent of
    t, so the score is 0.5 t + (1 - t) Q.  Integrate over t with the
    substitution t = sin^2(theta), which keeps the integrand finite
    at the endpoints even when a_draw < 1 (Jeffreys 0.5).
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    a, b = a_draw, a_win + a_loss
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    steps = 360  # Simpson intervals over theta in [0, pi/2]
    total = 0.0
    norm_total = 0.0
    for i in range(steps + 1):
        theta = (math.pi / 2.0) * i / steps
        sin_t, cos_t = math.sin(theta), math.cos(theta)
        t = sin_t * sin_t
        # Beta(a, b) density in theta: f(t) * dt/dtheta, dt = 2 sin cos.
        if sin_t == 0.0 or cos_t == 0.0:
            # Endpoint limits: density factor sin^(2a-1) cos^(2b-1);
            # a = 0.5 gives a finite limit, b >= 1 gives 0 at pi/2.
            weight = 2.0 * math.exp(log_norm) if sin_t == 0.0 and a == 0.5 else 0.0
        else:
            weight = 2.0 * math.exp(
                log_norm
                + (2.0 * a - 1.0) * math.log(sin_t)
                + (2.0 * b - 1.0) * math.log(cos_t)
            )
        if t >= 1.0:
            cond = 1.0 if x >= 0.5 else 0.0
        else:
            q_threshold = (x - 0.5 * t) / (1.0 - t)
            cond = regularized_incomplete_beta(q_threshold, a_win, a_loss)
        coef = 1.0 if i in (0, steps) else (4.0 if i % 2 else 2.0)
        total += coef * weight * cond
        norm_total += coef * weight
    # Normalize by the numerically integrated density (should be 1)
    # so quadrature error cancels instead of biasing the CDF.
    return min(1.0, max(0.0, total / norm_total)) if norm_total else 0.0


def _score_quantile(prob: float, a_win: float, a_draw: float,
                    a_loss: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if _score_cdf(mid, a_win, a_draw, a_loss) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bayesian_score_ci(
    wins: int, draws: int, losses: int, z: float = 1.96
) -> tuple[float, float, float]:
    """(score, ci_low, ci_high): Bayesian trinomial credible interval.

    ``z`` is accepted for API compatibility; the interval is the
    central credible interval at the normal-equivalent level
    (z = 1.96 -> 95%).  Never collapses: 0/20, 20/20 and all-draws
    all return a nonzero-width interval strictly inside (0, 1)
    bounds on the open side.
    """
    games = wins + draws + losses
    if games == 0:
        return 0.0, 0.0, 1.0
    score = (wins + 0.5 * draws) / games
    # Central level matching z (two-sided normal tail).
    tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    a_win = wins + JEFFREYS_ALPHA
    a_draw = draws + JEFFREYS_ALPHA
    a_loss = losses + JEFFREYS_ALPHA
    lo = _score_quantile(tail, a_win, a_draw, a_loss)
    hi = _score_quantile(1.0 - tail, a_win, a_draw, a_loss)
    return score, lo, hi


def trinomial_score_ci(
    wins: int, draws: int, losses: int, z: float = 1.96
) -> tuple[float, float, float]:
    """Compatibility alias for :func:`bayesian_score_ci`.

    The old trinomial Wald interval collapsed to zero width at the
    boundaries (review v3 finding 4); callers keep the name, the
    semantics are now the Bayesian credible interval.
    """
    return bayesian_score_ci(wins, draws, losses, z)


def wilson_score_ci(
    successes: float, total: int, z: float = 1.96
) -> tuple[float, float, float]:
    """(rate, ci_low, ci_high): Wilson interval for a binomial rate.

    ``successes`` may be fractional (score points).  0/n and n/n
    return honest one-sided width instead of collapsing.
    """
    if total <= 0:
        return 0.0, 0.0, 1.0
    rate = successes / total
    denom = 1.0 + z * z / total
    centre = (rate + z * z / (2.0 * total)) / denom
    half = (
        z * math.sqrt(rate * (1.0 - rate) / total
                      + z * z / (4.0 * total * total)) / denom
    )
    return rate, max(0.0, centre - half), min(1.0, centre + half)


PAIR_SCORE_CATEGORIES = (0.0, 0.25, 0.5, 0.75, 1.0)


def pentanomial_counts(pair_scores: list[float]) -> dict[str, int]:
    """Counts per pair-score category (keys are the category str)."""
    counts = {f"{c:g}": 0 for c in PAIR_SCORE_CATEGORIES}
    for score in pair_scores:
        category = min(PAIR_SCORE_CATEGORIES, key=lambda c: abs(c - score))
        if abs(category - score) > 1e-9:
            raise ValueError(
                f"pair score {score} is not in {PAIR_SCORE_CATEGORIES}")
        counts[f"{category:g}"] += 1
    return counts


def pair_level_se(pair_scores: list[float]) -> float:
    """Cluster-robust SE of the mean score with the pair as unit.

    sd(pair means, ddof=1) / sqrt(n_pairs).  Zero only when every
    pair scored identically; the credible interval below does not
    rely on this alone, so it never collapses the reported CI.
    """
    n = len(pair_scores)
    if n < 2:
        return 0.0
    mean = sum(pair_scores) / n
    var = sum((s - mean) ** 2 for s in pair_scores) / (n - 1)
    return math.sqrt(var / n)


def paired_score_ci(
    pair_scores: list[float], z: float = 1.96
) -> tuple[float, float, float]:
    """(score, ci_low, ci_high) with the pair as the sampling unit.

    Pentanomial Dirichlet(0.5/category) posterior over pair-score
    categories; mean/variance are exact for the linear score, the
    interval is logit-normal so boundaries stay inside (0, 1) with
    nonzero width even when every pair scored the same.
    """
    if not pair_scores:
        return 0.0, 0.0, 1.0
    counts = pentanomial_counts(pair_scores)
    alphas = [counts[f"{c:g}"] + JEFFREYS_ALPHA for c in PAIR_SCORE_CATEGORIES]
    total_alpha = sum(alphas)
    mean = sum(a * c for a, c in zip(alphas, PAIR_SCORE_CATEGORIES)) / total_alpha
    second = sum(a * c * c for a, c in zip(alphas, PAIR_SCORE_CATEGORIES)) / total_alpha
    var = max(second - mean * mean, 0.0) / (total_alpha + 1.0)
    score = sum(pair_scores) / len(pair_scores)
    if var <= 0.0 or mean <= 0.0 or mean >= 1.0:  # unreachable with prior
        return score, 0.0, 1.0
    sd_logit = math.sqrt(var) / (mean * (1.0 - mean))
    centre = math.log(mean / (1.0 - mean))
    lo = 1.0 / (1.0 + math.exp(-(centre - z * sd_logit)))
    hi = 1.0 / (1.0 + math.exp(-(centre + z * sd_logit)))
    return score, lo, hi


def elo_diff_from_score(score: float) -> float | None:
    """Elo difference for a score; None at 0/1 (unbounded, not a number)."""
    if score <= 0.0 or score >= 1.0:
        return None
    return 400.0 * math.log10(score / (1.0 - score))


def elo_diff_ci(
    wins: int, draws: int, losses: int, z: float = 1.96,
    pair_scores: list[float] | None = None,
) -> tuple[float | None, float | None, float | None]:
    """(elo_diff, ci_low, ci_high); unbounded sides are None.

    With ``pair_scores`` the interval is the pair-level pentanomial
    interval; otherwise the Bayesian trinomial interval.  Both keep
    finite bounds at 0/n and n/n (the point estimate stays None).
    """
    if pair_scores:
        score, lo, hi = paired_score_ci(pair_scores, z)
    else:
        score, lo, hi = bayesian_score_ci(wins, draws, losses, z)
    return elo_diff_from_score(score), elo_diff_from_score(lo), elo_diff_from_score(hi)


@dataclass
class ArenaResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    # Opening FEN per pair (paired matches) and per-game results from
    # the challenger's perspective (+1/0/-1), in play order.
    openings: list[str] = field(default_factory=list)
    game_results: list[float] = field(default_factory=list)
    # Mean challenger score per pair, in {0, .25, .5, .75, 1}; the
    # pair is the sampling unit for the headline interval.
    pair_scores: list[float] = field(default_factory=list)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        if self.games == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games

    @property
    def ci_method(self) -> str:
        return CI_METHOD_PAIRED if self.pair_scores else CI_METHOD_UNPAIRED

    @property
    def score_ci95(self) -> tuple[float, float]:
        if self.pair_scores:
            _, lo, hi = paired_score_ci(self.pair_scores)
        else:
            _, lo, hi = bayesian_score_ci(self.wins, self.draws, self.losses)
        return lo, hi

    @property
    def elo_diff(self) -> float | None:
        return elo_diff_from_score(self.score)

    @property
    def elo_diff_ci95(self) -> tuple[float | None, float | None]:
        _, lo, hi = elo_diff_ci(
            self.wins, self.draws, self.losses,
            pair_scores=self.pair_scores or None)
        return lo, hi

    def summary(self) -> dict:
        lo, hi = self.score_ci95
        elo_lo, elo_hi = self.elo_diff_ci95
        return {
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "games": self.games,
            "score": self.score,
            "score_ci95": [lo, hi],
            "ci_method": self.ci_method,
            "pair_scores": list(self.pair_scores),
            "pentanomial_counts": (
                pentanomial_counts(self.pair_scores) if self.pair_scores else None
            ),
            "pair_level_se": (
                pair_level_se(self.pair_scores) if self.pair_scores else None
            ),
            "elo_diff": self.elo_diff,
            "elo_diff_ci95": [elo_lo, elo_hi],
            "openings": list(self.openings),
            "search_delta": SEARCH_DELTA_NOTE,
        }


def _players(white, black, config, rng):
    return {
        chess.WHITE: MCTS(white, config, rng=rng),
        chess.BLACK: MCTS(black, config, rng=rng),
    }


def sample_opening(
    white: Evaluator,
    black: Evaluator,
    config: Config,
    rng: random.Random,
    temperature_plies: int = 10,
    simulations: int | None = None,
    random_plies: int = 0,
    config_black: Config | None = None,
) -> chess.Board:
    """Sample one opening position from the real start position.

    Label-symmetric (review v3 finding 4): ``white``/``black`` are
    just the two evaluators (parameter names kept for compatibility);
    at each temperature ply BOTH search the position and the move is
    sampled from the average of their visit distributions.  Swapping
    the evaluators yields the identical opening for the same seed:
    each search starts from the same RNG state, so search order
    cannot leak into the sample.  ``config`` applies to ``white``,
    ``config_black`` (default: same) to ``black``; search constants
    are expected to match, architecture fields may differ.

    ``random_plies`` uniform-random moves first (old method,
    comparison only).  Raises if every attempt ends the game during
    the opening: a terminal "opening" scored as a pair would be a
    fake game, so the measurement refuses instead.
    """
    sims = simulations or config_value(config, "evaluation_simulations", 200)
    players = [
        MCTS(white, config, rng=rng),
        MCTS(black, config_black or config, rng=rng),
    ]
    for _attempt in range(10):
        board = chess.Board()
        for _ in range(random_plies):
            if board.is_game_over(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))
        for _ in range(temperature_plies):
            if board.is_game_over(claim_draw=True):
                break
            state = rng.getstate()
            distributions = []
            for player in players:
                rng.setstate(state)
                distributions.append(player.search(
                    board, simulations=sims, add_root_noise=False))
            rng.setstate(state)
            averaged: dict[chess.Move, float] = {}
            for dist in distributions:
                for move, prob in dist.items():
                    averaged[move] = averaged.get(move, 0.0) + prob / len(distributions)
            if not averaged:
                break
            moves = list(averaged)
            board.push(rng.choices(
                moves, weights=[averaged[m] for m in moves], k=1)[0])
        if not board.is_game_over(claim_draw=True):
            return board
    raise RuntimeError(
        "opening sampling ended the game on all 10 attempts "
        f"(temperature_plies={temperature_plies}, "
        f"random_plies={random_plies}); refusing to score a terminal "
        "opening as an arena pair")


def play_arena_game(
    white: Evaluator,
    black: Evaluator,
    config: Config,
    rng: random.Random | None = None,
    board: chess.Board | None = None,
    simulations: int | None = None,
) -> float:
    """Deterministic (argmax-visit) game; result from White's perspective.

    ``board`` starts from a sampled opening position instead of the
    start position. Opening diversity belongs in the paired opening,
    not in per-game temperature noise after colors are assigned.
    """
    rng = rng or random.Random()
    board = board.copy() if board is not None else chess.Board()
    players = _players(white, black, config, rng)
    sims = simulations or config_value(config, "evaluation_simulations", 200)

    while not board.is_game_over(claim_draw=True) and board.ply() < config.max_plies:
        probabilities = players[board.turn].search(
            board, simulations=sims, add_root_noise=False
        )
        if not probabilities:
            break
        board.push(max(probabilities, key=probabilities.get))

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def play_arena_match(
    challenger: Evaluator,
    champion: Evaluator,
    games: int,
    config: Config,
    rng: random.Random | None = None,
    temperature_plies: int = 10,
    simulations: int | None = None,
    paired: bool = True,
) -> ArenaResult:
    """Paired match: each sampled opening is played with both colors.

    The opening is sampled label-symmetrically (both evaluators
    search, averaged visit distribution; see ``sample_opening``),
    then replayed with colors swapped.  Games after the opening are
    deterministic.  ``games`` must be even and >= 2 when paired.
    """
    if simulations is not None and simulations < 1:
        raise ValueError("simulations must be >= 1")
    if paired and (games < 2 or games % 2):
        raise ValueError("paired arena requires an even number of games >= 2")
    rng = rng or random.Random()
    result = ArenaResult()

    def record(challenger_result: float) -> float:
        result.game_results.append(challenger_result)
        if challenger_result > 0:
            result.wins += 1
        elif challenger_result < 0:
            result.losses += 1
        else:
            result.draws += 1
        return 0.5 + 0.5 * challenger_result  # score points 1 / 0.5 / 0

    if not paired:
        for game_index in range(games):
            challenger_is_white = game_index % 2 == 0
            white = challenger if challenger_is_white else champion
            black = champion if challenger_is_white else challenger
            white_result = play_arena_game(
                white, black, config, rng=rng, simulations=simulations
            )
            record(white_result if challenger_is_white else -white_result)
        return result

    for _pair in range(games // 2):
        opening = sample_opening(
            challenger,
            champion,
            config,
            rng,
            temperature_plies=temperature_plies,
            simulations=simulations,
        )
        result.openings.append(opening.fen())
        first = record(
            play_arena_game(
                challenger, champion, config, rng=rng,
                board=opening, simulations=simulations,
            )
        )
        second = record(
            -play_arena_game(
                champion, challenger, config, rng=rng,
                board=opening, simulations=simulations,
            )
        )
        result.pair_scores.append(0.5 * (first + second))
    return result
