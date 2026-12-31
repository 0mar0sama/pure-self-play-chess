"""Measure a checkpoint's Elo against Stockfish (measuring only, never teaching).

Usage:
    .venv/bin/python scripts/stockfish_elo_arena.py \
        --checkpoint checkpoints/laptop-v4/checkpoint-002400.pt \
        --engine /path/to/stockfish --games 20 --sims 24 --uci-elo 1320

Protocol (recorded in a JSONL header and every game record, tagged
with a run_id so appended runs never mix silently):
- Our moves are sampled from visit probabilities for the first
  --temperature-plies plies (default 10). With temperature 0 and a
  deterministic Stockfish, every game was the same game twice.
- ``ucinewgame`` + hash clear before every game, so Stockfish's hash
  from the previous game cannot contaminate the next.
- Engine failure (no move, crash, illegal move) aborts the run; it is
  never scored as a draw.
- Score CI is the Bayesian Dirichlet(0.5,0.5,0.5) trinomial
  credible interval (review v3 finding 4): the old Wald interval
  collapsed at 0/20 and 20/20 and printed fake Elo bounds
  (<~120 / >~2520).  Defaults are 80 games at 64 sims.
- Protocol header records checkpoint/engine sha256 and the
  measurement-vs-training search delta.  Games are unpaired
  (temperature-sampled openings, colors alternate), so no
  pair-level interval is claimed here.

Notes:
- Stockfish UCI_Elo cannot go below 1320 (Skill Level 0 is the same floor).
  If our score is 0, the result only proves "below ~1320", not a number.
  Use --skill 0 --random-move-prob 0.3 for weaker, uncalibrated rungs.
- Fake-precision Elo suppression (2026-12-23 deep review): a point
  Elo is printed ONLY when the score is in [0.15, 0.85] and at
  least 40 games were played.  Below that range only an upper
  bound is reported (0.5/20 used to print "~684 Elo" -- the
  retracted-800 failure mode), above it only a lower bound, and
  with <40 games the point estimate is suppressed entirely.  Bounds
  come from the Bayesian credible interval, so 0/20 reports an
  honest upper bound (~990 Elo vs 1320), not the collapsed <~120.
- Weights: --weights ema|raw|both (default auto = EMA if the
  checkpoint has ema_state_dict, else raw), because data generation
  uses EMA and measurement must grade the same net.  The requested
  and actual weights are recorded in the protocol header and every
  game record.  "both" plays the full match twice (EMA, then raw).
- Results are appended game-by-game to a JSONL file so a crash loses
  nothing; use --overwrite to start the file fresh.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import random
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess
import chess.engine

from azchess.arena import (
    CI_METHOD_UNPAIRED,
    SEARCH_DELTA_NOTE,
    bayesian_score_ci,
    file_sha256,
    wilson_score_ci,
)
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint, select_weights, weights_variants

# Point Elo is only honest inside this score band with enough games.
ELO_POINT_MIN_SCORE = 0.15
ELO_POINT_MAX_SCORE = 0.85
ELO_POINT_MIN_GAMES = 40


def _elo_from_score(opponent_elo: float, score: float) -> float:
    # No clamping: a clamped 0.001 used to fabricate a "~120 Elo"
    # bound from a collapsed interval.  Callers pass credible-interval
    # bounds (strictly inside (0, 1)) or an in-band point score.
    if not 0.0 < score < 1.0:
        raise ValueError(f"score {score} has no finite Elo")
    return opponent_elo + 400 * math.log10(score / (1 - score))


def elo_estimate_detail(opponent_elo: float, score: float, games: int,
                        wins: int | None = None, draws: int | None = None,
                        losses: int | None = None) -> dict:
    """Elo report with fake-precision suppression.

    Returns {point_elo, lower_bound_elo, upper_bound_elo,
    elo_range_95, text}.  ``point_elo`` is None unless the score is
    in [0.15, 0.85] and games >= 40; at the floor only an upper
    bound (from the Bayesian 95% credible-interval top) is
    reported, at the ceiling only a lower bound.  Bounds never
    collapse at 0/n or n/n.
    """
    if wins is not None and draws is not None and losses is not None:
        _, lo_s, hi_s = bayesian_score_ci(wins, draws, losses)
    else:
        # No W/D/L split: Wilson interval on score points (still
        # nonzero width at 0/n and n/n, unlike the old Wald SE).
        _, lo_s, hi_s = wilson_score_ci(score * games, games)
    lo = _elo_from_score(opponent_elo, lo_s)
    hi = _elo_from_score(opponent_elo, hi_s)
    detail = {"point_elo": None, "lower_bound_elo": None,
              "upper_bound_elo": None, "elo_range_95": [lo, hi]}
    points = score * games
    if score < ELO_POINT_MIN_SCORE:
        detail["upper_bound_elo"] = hi
        detail["text"] = (
            f"below measurable range vs {opponent_elo:.0f} "
            f"(score {points:.1f}/{games}); upper bound only: "
            f"<~{hi:.0f} Elo (Bayesian 95% credible upper bound, "
            f"{games} games) -- no point Elo")
    elif score > ELO_POINT_MAX_SCORE:
        detail["lower_bound_elo"] = lo
        detail["text"] = (
            f"above measurable range vs {opponent_elo:.0f} "
            f"(score {points:.1f}/{games}); lower bound only: "
            f">~{lo:.0f} Elo (Bayesian 95% credible lower bound, "
            f"{games} games) -- no point Elo")
    elif games < ELO_POINT_MIN_GAMES:
        detail["text"] = (
            f"point Elo suppressed ({games} games < "
            f"{ELO_POINT_MIN_GAMES} minimum); score {points:.1f}/"
            f"{games} vs {opponent_elo:.0f}, Bayesian 95% credible Elo "
            f"range {lo:.0f}-{hi:.0f}")
    else:
        est = _elo_from_score(opponent_elo, score)
        detail["point_elo"] = est
        detail["text"] = (
            f"~{est:.0f} Elo (Bayesian 95% credible range {lo:.0f}-{hi:.0f}, "
            f"{games} games)")
    return detail


def elo_estimate(opponent_elo: float, score: float, games: int,
                 wins: int | None = None, draws: int | None = None,
                 losses: int | None = None) -> str:
    return elo_estimate_detail(opponent_elo, score, games,
                               wins, draws, losses)["text"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--engine", required=True, help="path to Stockfish binary")
    ap.add_argument("--games", type=int, default=80, help="default 80")
    ap.add_argument("--sims", type=int, default=64, help="default 64")
    ap.add_argument("--uci-elo", type=int, default=1320, help="clamped to 1320-3190")
    ap.add_argument("--skill", type=int, default=None,
                    help="use Skill Level 0-20 instead of UCI_Elo")
    ap.add_argument("--random-move-prob", type=float, default=0.0,
                    help="weaken Stockfish further: play a random legal move with this probability (uncalibrated rung)")
    ap.add_argument("--movetime", type=float, default=0.1, help="Stockfish seconds per move")
    ap.add_argument("--opening-plies", type=int, default=0)
    ap.add_argument("--temperature-plies", type=int, default=10,
                    help="sample our moves from visit probs for first N plies")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--c-puct", type=float, default=0.8)
    ap.add_argument("--fpu-reduction", type=float, default=0.2)
    ap.add_argument("--weights", choices=["ema", "raw", "both"],
                    default=None,
                    help="weights to measure (default auto: EMA if "
                         "the checkpoint has ema_state_dict, else "
                         "raw; both = play the match twice)")
    ap.add_argument("--out", default="stockfish-elo-results.jsonl")
    ap.add_argument("--overwrite", action="store_true",
                    help="truncate --out instead of appending (records carry run_id either way)")
    ap.add_argument("--run-id", default=None, help="override generated run id")
    args = ap.parse_args(argv)
    if args.games < 1:
        ap.error("--games must be >= 1")
    if args.sims < 1:
        ap.error("--sims must be >= 1")
    if args.movetime <= 0:
        ap.error("--movetime must be > 0")
    if not 0.0 <= args.random_move_prob <= 1.0:
        ap.error("--random-move-prob must be in [0, 1]")
    if args.opening_plies < 0 or args.temperature_plies < 0:
        ap.error("--opening-plies/--temperature-plies must be >= 0")
    return args


def new_game(engine) -> None:
    """ucinewgame + hash clear, synchronized with isready (ping)."""
    engine.protocol.send_line("ucinewgame")
    if "Clear Hash" in engine.options:
        engine.configure({"Clear Hash": None})
    engine.ping()


def _run_once(args, weights_variant, run_id: str) -> int:
    model, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    # EMA by default: data generation uses EMA, so that is the net
    # being graded unless raw/both was explicitly requested.
    weights_actual = select_weights(model, ckpt, weights_variant)
    has_ema = bool(ckpt.get("ema_state_dict"))
    config = dataclasses.replace(model.config)
    config.evaluation_simulations = args.sims
    config.max_plies = 256
    config.c_puct = args.c_puct
    config.fpu_reduction = args.fpu_reduction
    config.dirichlet_fraction = 0.0
    evaluator = NeuralEvaluator(model, device="cpu")
    rng = random.Random(args.seed)

    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    wins = draws = losses = 0
    start = time.time()
    try:
        options = {"Threads": 1, "Hash": 16}
        if args.skill is not None:
            options["Skill Level"] = max(0, min(20, args.skill))
            opponent_label = f"Stockfish Skill {options['Skill Level']}"
            opponent_elo = 1320.0  # floor anchor only
            uci_elo = None
        else:
            uci_elo = max(1320, min(3190, args.uci_elo))
            if uci_elo != args.uci_elo:
                print(f"warning: UCI_Elo {args.uci_elo} clamped to {uci_elo} (Stockfish floor is 1320)", flush=True)
            options.update({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
            opponent_label = f"Stockfish UCI_Elo {uci_elo}"
            opponent_elo = float(uci_elo)
        engine.configure(options)
        engine_id = dict(getattr(engine, "id", {}) or {})
        protocol = {
            "type": "header", "run_id": run_id,
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "checkpoint": args.checkpoint,
            "weights_requested": args.weights,
            "weights_variant": weights_variant,
            "weights_actual": weights_actual,
            "has_ema": has_ema,
            "games_played": ckpt.get("games_played"),
            "engine": args.engine, "engine_id": engine_id,
            "stockfish_version": engine_id.get("name"),
            "opponent": opponent_label, "uci_elo": uci_elo,
            "skill": args.skill, "movetime": args.movetime,
            "sims": args.sims, "c_puct": args.c_puct,
            "fpu_reduction": args.fpu_reduction, "seed": args.seed,
            "temperature_plies": args.temperature_plies,
            "opening_plies": args.opening_plies,
            "random_move_prob": args.random_move_prob,
            "games": args.games,
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "engine_sha256": file_sha256(args.engine),
            "ci_method": CI_METHOD_UNPAIRED,
            "paired_openings": False,
            "search_delta": SEARCH_DELTA_NOTE,
            "max_plies": config.max_plies,
            "max_plies_scoring": "draw",
        }
        print(f"run {run_id}: loaded checkpoint games={ckpt.get('games_played')} "
              f"weights={weights_actual} (requested={args.weights}) "
              f"vs {opponent_label} "
              f"sims={args.sims} games={args.games} temperature_plies={args.temperature_plies} "
              f"random_move_prob={args.random_move_prob}", flush=True)

        mode = "w" if args.overwrite else "a"
        with open(args.out, mode, encoding="utf-8") as out:
            out.write(json.dumps(protocol) + "\n")
            out.flush()
            for game in range(args.games):
                new_game(engine)
                ours_white = game % 2 == 0
                board = chess.Board()
                for _ in range(args.opening_plies):
                    if board.is_game_over(claim_draw=True):
                        break
                    board.push(rng.choice(list(board.legal_moves)))
                mcts = MCTS(evaluator, config, rng=rng)
                while not board.is_game_over(claim_draw=True) and board.ply() < config.max_plies:
                    if (board.turn == chess.WHITE) == ours_white:
                        probs = mcts.search(board, simulations=args.sims, add_root_noise=False)
                        if not probs:
                            raise RuntimeError(
                                f"our engine returned no move at {board.fen()}; aborting, not scoring a draw"
                            )
                        if board.ply() < args.temperature_plies:
                            moves = list(probs)
                            board.push(rng.choices(moves, weights=[probs[m] for m in moves], k=1)[0])
                        else:
                            board.push(max(probs, key=probs.get))
                    elif args.random_move_prob and rng.random() < args.random_move_prob:
                        board.push(rng.choice(list(board.legal_moves)))
                    else:
                        try:
                            result = engine.play(board, chess.engine.Limit(time=args.movetime))
                        except Exception as exc:
                            raise RuntimeError(
                                f"Stockfish failed at {board.fen()}: {exc}; aborting, not scoring a draw"
                            ) from exc
                        if result.move is None or result.move not in board.legal_moves:
                            raise RuntimeError(
                                f"Stockfish returned no/illegal move {result.move} at {board.fen()}; aborting, not scoring a draw"
                            )
                        board.push(result.move)
                outcome = board.outcome(claim_draw=True)
                if outcome is None:
                    label, draws, termination = "draw", draws + 1, "max_plies"
                elif outcome.winner is None:
                    label, draws = "draw", draws + 1
                    termination = str(outcome.termination)
                elif (outcome.winner == chess.WHITE) == ours_white:
                    label, wins = "win", wins + 1
                    termination = str(outcome.termination)
                else:
                    label, losses = "loss", losses + 1
                    termination = str(outcome.termination)
                record = {"type": "game", "run_id": run_id, "game": game + 1,
                          "ours": "white" if ours_white else "black",
                          "result": label, "plies": board.ply(),
                          "termination": termination,
                          "checkpoint": args.checkpoint,
                          "weights_actual": weights_actual,
                          "opponent": opponent_label,
                          "uci_elo": uci_elo, "movetime": args.movetime,
                          "seed": args.seed,
                          "temperature_plies": args.temperature_plies,
                          "sims": args.sims, "c_puct": args.c_puct,
                          "fpu_reduction": args.fpu_reduction,
                          "random_move_prob": args.random_move_prob,
                          "stockfish_version": engine_id.get("name"),
                          "fen": board.fen()}
                out.write(json.dumps(record) + "\n")
                out.flush()
                print(f"game {game + 1}/{args.games}: ours as {'white' if ours_white else 'black'} "
                      f"-> {label} plies={board.ply()} running W{wins} D{draws} L{losses} "
                      f"elapsed={time.time() - start:.0f}s", flush=True)
    finally:
        try:
            engine.quit()
        except Exception:
            pass

    score, ci_lo, ci_hi = bayesian_score_ci(wins, draws, losses)
    print(f"FINAL run {run_id} weights={weights_actual} vs {opponent_label}: W{wins} D{draws} L{losses} score={score:.3f} "
          f"bayesian95CI=[{ci_lo:.3f},{ci_hi:.3f}] "
          f"sims={args.sims} games={args.games} seconds={time.time() - start:.1f}", flush=True)
    if args.random_move_prob or args.skill is not None:
        print("Elo: uncalibrated rung (skill/random weakening) - relative strength only, no Elo number", flush=True)
    else:
        print(f"Elo estimate: {elo_estimate(opponent_elo, score, args.games, wins, draws, losses)}", flush=True)
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    base_run_id = args.run_id or uuid.uuid4().hex[:12]
    variants = weights_variants(args.weights)
    if len(variants) > 1:
        # "both" on a checkpoint without EMA would play the identical
        # raw match twice; say so and play it once.
        _, ckpt = load_checkpoint(args.checkpoint, device="cpu")
        if not ckpt.get("ema_state_dict"):
            print("WARNING --weights both but checkpoint has no "
                  "ema_state_dict; measuring raw once", flush=True)
            variants = ["raw"]
    for variant in variants:
        run_id = (base_run_id if len(variants) == 1
                  else f"{base_run_id}-{variant}")
        rc = _run_once(args, variant, run_id)
        if rc != 0:
            return rc
        # Second variant appends; never truncate the first's records.
        args.overwrite = False
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
