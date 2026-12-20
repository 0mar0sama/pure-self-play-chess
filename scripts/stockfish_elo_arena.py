"""Measure a checkpoint's Elo against Stockfish (measuring only, never teaching).

Usage:
    .venv/bin/python scripts/stockfish_elo_arena.py \
        --checkpoint checkpoints/laptop-v4/checkpoint-002400.pt \
        --engine /path/to/stockfish --games 20 --sims 24 --uci-elo 1320

Notes:
- Stockfish UCI_Elo cannot go below 1320 (Skill Level 0 is the same floor).
  If our score is 0, the result only proves "below ~1320", not a number.
  Use --skill 0 --random-move-prob 0.3 for weaker, uncalibrated rungs.
- Results are appended game-by-game to a JSONL file so a crash loses nothing.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import chess
import chess.engine

from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint


def elo_estimate(opponent_elo: float, score: float, games: int) -> str:
    if score <= 0:
        return f"below measurable range vs {opponent_elo:.0f} (score 0/{games}); only an upper bound"
    if score >= 1:
        return f"above measurable range vs {opponent_elo:.0f} (score {games}/{games}); only a lower bound"
    est = opponent_elo + 400 * math.log10(score / (1 - score))
    # Rough 95% interval from binomial score variance.
    se = math.sqrt(score * (1 - score) / games)
    lo_s, hi_s = max(0.01, score - 1.96 * se), min(0.99, score + 1.96 * se)
    lo = opponent_elo + 400 * math.log10(lo_s / (1 - lo_s))
    hi = opponent_elo + 400 * math.log10(hi_s / (1 - hi_s))
    return f"~{est:.0f} Elo (rough 95% range {lo:.0f}-{hi:.0f}, {games} games)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--engine", required=True, help="path to Stockfish binary")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--sims", type=int, default=24)
    ap.add_argument("--uci-elo", type=int, default=1320, help="clamped to 1320-3190")
    ap.add_argument("--skill", type=int, default=None,
                    help="use Skill Level 0-20 instead of UCI_Elo")
    ap.add_argument("--random-move-prob", type=float, default=0.0,
                    help="weaken Stockfish further: play a random legal move with this probability (uncalibrated rung)")
    ap.add_argument("--movetime", type=float, default=0.1, help="Stockfish seconds per move")
    ap.add_argument("--opening-plies", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--out", default="stockfish-elo-results.jsonl")
    args = ap.parse_args()

    model, ckpt = load_checkpoint(args.checkpoint, device="cpu")
    config = Config(**ckpt["config"])
    config.evaluation_simulations = args.sims
    config.max_plies = 256
    evaluator = NeuralEvaluator(model, device="cpu")
    rng = random.Random(args.seed)

    engine = chess.engine.SimpleEngine.popen_uci(args.engine)
    try:
        options = {"Threads": 1, "Hash": 16}
        if args.skill is not None:
            options["Skill Level"] = max(0, min(20, args.skill))
            opponent_label = f"Stockfish Skill {options['Skill Level']}"
            opponent_elo = 1320.0  # floor anchor only
        else:
            elo = max(1320, min(3190, args.uci_elo))
            if elo != args.uci_elo:
                print(f"warning: UCI_Elo {args.uci_elo} clamped to {elo} (Stockfish floor is 1320)", flush=True)
            options.update({"UCI_LimitStrength": True, "UCI_Elo": elo})
            opponent_label = f"Stockfish UCI_Elo {elo}"
            opponent_elo = float(elo)
        engine.configure(options)
        print(f"loaded checkpoint games={ckpt.get('games_played')} vs {opponent_label} "
              f"sims={args.sims} games={args.games} random_move_prob={args.random_move_prob}", flush=True)

        wins = draws = losses = 0
        start = time.time()
        with open(args.out, "a", encoding="utf-8") as out:
            for game in range(args.games):
                ours_white = game % 2 == 0
                board = chess.Board()
                for _ in range(args.opening_plies):
                    if board.is_game_over(claim_draw=False):
                        break
                    board.push(rng.choice(list(board.legal_moves)))
                mcts = MCTS(evaluator, config, rng=rng)
                while not board.is_game_over(claim_draw=False) and board.ply() < config.max_plies:
                    if (board.turn == chess.WHITE) == ours_white:
                        probs = mcts.search(board, simulations=args.sims, add_root_noise=False)
                        if not probs:
                            break
                        board.push(max(probs, key=probs.get))
                    elif args.random_move_prob and rng.random() < args.random_move_prob:
                        board.push(rng.choice(list(board.legal_moves)))
                    else:
                        result = engine.play(board, chess.engine.Limit(time=args.movetime))
                        if result.move is None:
                            break
                        board.push(result.move)
                outcome = board.outcome(claim_draw=False)
                if outcome is None or outcome.winner is None:
                    label, draws = "draw", draws + 1
                elif (outcome.winner == chess.WHITE) == ours_white:
                    label, wins = "win", wins + 1
                else:
                    label, losses = "loss", losses + 1
                record = {"game": game + 1, "ours": "white" if ours_white else "black",
                          "result": label, "plies": board.ply(),
                          "checkpoint": args.checkpoint, "opponent": opponent_label,
                          "sims": args.sims, "random_move_prob": args.random_move_prob,
                          "fen": board.fen()}
                out.write(json.dumps(record) + "\n")
                out.flush()
                print(f"game {game + 1}/{args.games}: ours as {'white' if ours_white else 'black'} "
                      f"-> {label} plies={board.ply()} running W{wins} D{draws} L{losses} "
                      f"elapsed={time.time() - start:.0f}s", flush=True)
    finally:
        engine.quit()

    score = (wins + 0.5 * draws) / args.games if args.games else 0.0
    print(f"FINAL vs {opponent_label}: W{wins} D{draws} L{losses} score={score:.3f} "
          f"sims={args.sims} games={args.games} seconds={time.time() - start:.1f}", flush=True)
    if args.random_move_prob:
        print("Elo: uncalibrated rung (random-move weakening) - relative strength only", flush=True)
    else:
        print(f"Elo estimate: {elo_estimate(opponent_elo, score, args.games)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
