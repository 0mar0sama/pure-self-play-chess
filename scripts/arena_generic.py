"""Generic checkpoint-vs-checkpoint arena. Pure measurement, no teaching.

Paired openings: for each pair, one opening is sampled from the real
start position (temperature plies, seeded; BOTH evaluators search
each ply and the move comes from their averaged visit distribution,
so opening generation is label-symmetric), then both colors are
played from that identical position with deterministic argmax-visit
moves. Opening luck cancels within the pair instead of inflating
variance.

Defaults are 80 games at 64 sims (review v3 finding 4: the old
20g@24 default was underpowered and its interval collapsed at the
boundaries). The headline interval is pair-level pentanomial
(pair = sampling unit); the unpaired Bayesian trinomial interval is
reported alongside. Read the CI, not the point estimate. The
protocol header records checkpoint sha256 hashes and the
measurement-vs-training search delta (Python MCTS: fresh root, no
forced playouts; training: Rust, forced playouts + tree reuse).
Search constants default to the fixed recipe (c_puct 0.8, FPU
reduction 0.2) regardless of stale values inside old checkpoints, and
are recorded in the summary.

Weights (2026-12-23 deep review F2): data generation uses EMA
weights, so measurement defaults to EMA (auto: EMA if the checkpoint
has ema_state_dict, else raw) or it grades a different net than the
one training. ``--weights ema|raw|both`` applies to both sides
(both = EMA-vs-EMA then raw-vs-raw, same seed/openings);
``--weights-a/--weights-b ema|raw`` override per side (e.g.
EMA-vs-raw of the same checkpoint). Requested and actual weights
per side are recorded in the protocol header and summary.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess

from azchess.arena import (
    CI_METHOD_PAIRED,
    CI_METHOD_UNPAIRED,
    SEARCH_DELTA_NOTE,
    bayesian_score_ci,
    elo_diff_ci,
    file_sha256,
    pair_level_se,
    paired_score_ci,
    pentanomial_counts,
    sample_opening,
)
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint, select_weights, weights_variants


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="checkpoint A (the one being measured)")
    ap.add_argument("--b", required=True, help="checkpoint B (opponent)")
    ap.add_argument("--games", type=int, default=80, help="even, >= 2 (paired); default 80")
    ap.add_argument("--sims", type=int, default=64,
                    help="simulations per move (default 64; 128 = training-like sim count, still measurement search)")
    ap.add_argument("--opening-plies", type=int, default=0,
                    help="uniform-random opening plies before temperature plies (old method, comparison only)")
    ap.add_argument("--temperature-plies", type=int, default=10,
                    help="opening plies sampled from visit probs, once per pair")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--label", default="")
    ap.add_argument("--c-puct", type=float, default=0.8)
    ap.add_argument("--fpu-reduction", type=float, default=0.2)
    ap.add_argument("--weights", choices=["ema", "raw", "both"],
                    default=None,
                    help="weights for both sides (default auto: EMA "
                         "if present else raw; both = EMA-vs-EMA "
                         "then raw-vs-raw)")
    ap.add_argument("--weights-a", choices=["ema", "raw"], default=None,
                    help="override weights for checkpoint A")
    ap.add_argument("--weights-b", choices=["ema", "raw"], default=None,
                    help="override weights for checkpoint B")
    ap.add_argument("--out", default=None,
                    help="optional per-game JSONL path (truncated, header + game records)")
    args = ap.parse_args(argv)
    if args.games < 2 or args.games % 2:
        ap.error("--games must be even and >= 2 (paired openings)")
    if args.sims < 1:
        ap.error("--sims must be >= 1")
    if args.opening_plies < 0 or args.temperature_plies < 0:
        ap.error("--opening-plies/--temperature-plies must be >= 0")
    if args.weights == "both" and (args.weights_a or args.weights_b):
        ap.error("--weights both cannot combine with "
                 "--weights-a/--weights-b")
    return args


def _search_config(model, args):
    config = dataclasses.replace(model.config)
    config.evaluation_simulations = args.sims
    config.max_plies = 256
    config.c_puct = args.c_puct
    config.fpu_reduction = args.fpu_reduction  # setattr: works pre/post Config field
    config.dirichlet_fraction = 0.0
    return config


def _config_dict(config):
    try:
        data = config.to_dict()
    except Exception:
        data = {}
    data = dict(data)
    data["c_puct"] = config.c_puct
    data["fpu_reduction"] = config.fpu_reduction
    return data


def play_game(white_ev, black_ev, white_config, black_config, opening: chess.Board, sims: int, rng):
    """Deterministic game from opening; returns (winner 'white'/'black'/None, board, termination)."""
    board = opening.copy()
    players = {
        chess.WHITE: MCTS(white_ev, white_config, rng=rng),
        chess.BLACK: MCTS(black_ev, black_config, rng=rng),
    }
    while not board.is_game_over(claim_draw=True) and board.ply() < white_config.max_plies:
        probs = players[board.turn].search(board, simulations=sims, add_root_noise=False)
        if not probs:
            break
        board.push(max(probs, key=probs.get))
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None, board, "max_plies"
    winner = None
    if outcome.winner is not None:
        winner = "white" if outcome.winner == chess.WHITE else "black"
    return winner, board, str(outcome.termination)


def _run_arena(args, variant_a, variant_b, out) -> dict:
    """One arena match with explicit per-side weight variants."""
    model_a, ck_a = load_checkpoint(args.a, device="cpu")
    model_b, ck_b = load_checkpoint(args.b, device="cpu")
    weights_a_actual = select_weights(model_a, ck_a, variant_a)
    weights_b_actual = select_weights(model_b, ck_b, variant_b)
    config_a = _search_config(model_a, args)
    config_b = _search_config(model_b, args)
    # Both sides search with identical constants; config objects differ
    # only in architecture fields from their checkpoints.
    ev = {"a": NeuralEvaluator(model_a, device="cpu"),
          "b": NeuralEvaluator(model_b, device="cpu")}
    cfg = {"a": config_a, "b": config_b}
    rng = random.Random(args.seed)
    wins = draws = losses = 0
    pair_scores = []
    termination_counts = {}
    results = []
    start = time.time()
    protocol = {
        "label": args.label, "a": args.a, "b": args.b,
        "games": args.games, "pairs": args.games // 2, "sims": args.sims,
        "seed": args.seed, "c_puct": args.c_puct,
        "fpu_reduction": args.fpu_reduction,
        "opening_plies": args.opening_plies,
        "temperature_plies": args.temperature_plies,
        "paired_openings": True,
        "weights_requested": args.weights,
        "weights_a_requested": variant_a,
        "weights_b_requested": variant_b,
        "weights_a_actual": weights_a_actual,
        "weights_b_actual": weights_b_actual,
        "has_ema_a": bool(ck_a.get("ema_state_dict")),
        "has_ema_b": bool(ck_b.get("ema_state_dict")),
        "config_a": _config_dict(config_a), "config_b": _config_dict(config_b),
        "checkpoint_a_sha256": file_sha256(args.a),
        "checkpoint_b_sha256": file_sha256(args.b),
        "opening_generation": (
            "label-symmetric: both evaluators search each temperature "
            "ply, move sampled from averaged visit distributions"),
        "ci_method": CI_METHOD_PAIRED,
        "ci_method_unpaired": CI_METHOD_UNPAIRED,
        "search_delta": SEARCH_DELTA_NOTE,
        "max_plies": config_a.max_plies,
        "max_plies_scoring": "draw (counted in termination_counts)",
        "games_played_a": ck_a.get("games_played"),
        "games_played_b": ck_b.get("games_played"),
    }
    print(f"ARENA weights A={weights_a_actual} B={weights_b_actual} "
          f"(requested={args.weights}) games={args.games} "
          f"sims={args.sims} seed={args.seed}", flush=True)
    if out:
        out.write(json.dumps({"type": "header", **protocol}) + "\n")
        out.flush()
    game = 0
    for pair in range(args.games // 2):
        opening = sample_opening(
            ev["a"], ev["b"], config_a, rng,
            temperature_plies=args.temperature_plies,
            simulations=args.sims, random_plies=args.opening_plies,
            config_black=config_b,
        )
        pair_points = 0.0
        opening_fen = opening.fen()
        opening_moves = [m.uci() for m in opening.move_stack]
        for a_white in (True, False):
            game += 1
            white, black = ("a", "b") if a_white else ("b", "a")
            winner, board, termination = play_game(
                ev[white], ev[black], cfg[white], cfg[black], opening, args.sims, rng
            )
            termination_counts[termination] = (
                termination_counts.get(termination, 0) + 1)
            if winner is None:
                result = "draw"; draws += 1; pair_points += 0.5
            elif (winner == "white") == a_white:
                result = "A win"; wins += 1; pair_points += 1.0
            else:
                result = "B win"; losses += 1
            record = {
                "type": "game", "game": game, "pair": pair + 1,
                "a_color": "white" if a_white else "black",
                "result": result, "plies": board.ply(),
                "termination": termination,
                "opening_fen": opening_fen, "opening_moves": opening_moves,
                "final_fen": board.fen(),
            }
            results.append(record)
            if out:
                out.write(json.dumps(record) + "\n")
                out.flush()
            print(f"game {game}/{args.games} pair {pair + 1}: A as "
                  f"{'white' if a_white else 'black'} -> {result} "
                  f"plies={board.ply()} running W{wins} D{draws} L{losses} "
                  f"elapsed={time.time() - start:.0f}s", flush=True)
        pair_scores.append(pair_points / 2.0)
    score, ci_lo, ci_hi = paired_score_ci(pair_scores)
    _, unpaired_lo, unpaired_hi = bayesian_score_ci(wins, draws, losses)
    elo, elo_lo, elo_hi = elo_diff_ci(
        wins, draws, losses, pair_scores=pair_scores)
    summary = {
        **protocol,
        "wins": wins, "draws": draws, "losses": losses,
        "score": score, "score_pct": round(100 * score, 1),
        "score_ci95": [ci_lo, ci_hi],
        "score_ci95_pct": [round(100 * ci_lo, 1), round(100 * ci_hi, 1)],
        "score_ci95_unpaired_bayesian": [unpaired_lo, unpaired_hi],
        "pair_scores": pair_scores,
        "pentanomial_counts": pentanomial_counts(pair_scores),
        "pair_level_se": pair_level_se(pair_scores),
        "termination_counts": termination_counts,
        "elo_diff": elo, "elo_diff_ci95": [elo_lo, elo_hi],
        "seconds": round(time.time() - start, 1), "results": results,
    }
    print("ARENA-RESULT " + json.dumps(summary), flush=True)
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.weights == "both":
        variants = [("ema", "ema"), ("raw", "raw")]
        # Neither checkpoint has EMA: both matches would be the
        # identical raw-vs-raw; say so and play it once.
        _, ck_a = load_checkpoint(args.a, device="cpu")
        _, ck_b = load_checkpoint(args.b, device="cpu")
        if not ck_a.get("ema_state_dict") and not ck_b.get("ema_state_dict"):
            print("WARNING --weights both but neither checkpoint has "
                  "ema_state_dict; measuring raw-vs-raw once",
                  flush=True)
            variants = [("raw", "raw")]
    else:
        variant = weights_variants(args.weights)[0]
        variants = [(args.weights_a or variant,
                     args.weights_b or variant)]
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    try:
        for variant_a, variant_b in variants:
            _run_arena(args, variant_a, variant_b, out)
    finally:
        if out:
            out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
