"""Tactical diagnostic suite: measurement only, never training data.

Hand-built positions with solutions verified by python-chess rules in
tests/test_tactical_suite.py, including uniqueness: no unlisted move
achieves the same mate/capture (see ``verify_case_uniqueness``). For
each position and simulation budget we report whether MCTS (no root
noise, best-visit move) finds an accepted solution, the solution's
visit share, its rank by visits, and its raw policy prior. A mate the
prior rates near zero and search still misses at high sims is a
prior/exploration problem; a mate search finds is proof terminal
handling and value backup work.

Also reports start-position opening priors per checkpoint, so opening
learning (b4 vs e4/d4/c4/c3) is a tracked number, not an impression.
Hit counts carry a Wilson 95% interval; the 12 cases are correlated
(hand-built, frozen as suite v1), so the interval is a nominal
binomial width, not independent evidence -- 11/12 is not "92% +- 2%".
Output records the checkpoint sha256, a hash of the frozen case set,
and the measurement-vs-training search delta.
Search constants default to the fixed recipe (c_puct 0.8, FPU
reduction 0.2) regardless of stale checkpoint values, and are printed
and recorded in JSON output.

Weights (2026-12-23 deep review F2): data generation uses EMA
weights, so measurement defaults to EMA (auto: EMA if the checkpoint
has ema_state_dict, else raw). ``--weights ema|raw|both``; both
reports EMA and raw per checkpoint. Requested/actual weights are
printed and recorded in JSON output.

Example:
    python scripts/tactical_suite.py \
        checkpoints/laptop-v4/checkpoint-010000.pt \
        checkpoints/grown4x64-pilot/checkpoint-010700.pt \
        --sims 24 64 400 --json tactical.json
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.arena import SEARCH_DELTA_NOTE, file_sha256, wilson_score_ci
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint, select_weights, weights_variants


@dataclass(frozen=True)
class Case:
    name: str
    fen: str
    solutions: tuple[str, ...]  # SAN, any one counts
    kind: str  # mate1 | mate2 | capture


CASES: tuple[Case, ...] = (
    Case("back-rank rook", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", ("Ra8#",), "mate1"),
    Case("back-rank rook (black)", "r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", ("Ra1#",), "mate1"),
    Case("queen corner", "7k/6pp/8/8/8/8/8/Q5K1 w - - 0 1", ("Qa8#",), "mate1"),
    Case("queen back rank", "6k1/5ppp/8/8/8/8/8/3Q2K1 w - - 0 1", ("Qd8#",), "mate1"),
    Case("rook back rank", "6k1/5ppp/8/8/8/8/6P1/4R1K1 w - - 0 1", ("Re8#",), "mate1"),
    Case(
        "scholar's mate",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
        ("Qxf7#",),
        "mate1",
    ),
    Case(
        "fool's mate",
        "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 1",
        ("Qh4#",),
        "mate1",
    ),
    Case("knight mate", "6rk/6pp/8/6N1/8/8/8/6K1 w - - 0 1", ("Nf7#",), "mate1"),
    Case(
        "ladder mate in 2",
        "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1",
        ("Ra7", "Rb7"),
        "mate2",
    ),
    Case("free queen (pawn)", "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", ("exd5",), "capture"),
    Case("free rook (bishop)", "4k3/8/8/8/3r4/8/5B2/4K3 w - - 0 1", ("Bxd4",), "capture"),
    Case("free queen (knight)", "4k3/8/8/8/8/5q2/8/4NK2 w - - 0 1", ("Nxf3",), "capture"),
)

OPENING_MOVES = ("b4", "e4", "d4", "c4", "c3", "Nf3", "Nc3")

# Frozen original 12 (review v3 finding 4): any expansion must be a
# new suite version reported alongside v1, never a silent edit that
# breaks comparability with recorded 11/12-style results.
CASES_V1 = CASES
SUITE_VERSION = "tactical-v1-12cases"
SUITE_HASH = hashlib.sha256(
    json.dumps(
        [{"name": c.name, "fen": c.fen, "solutions": list(c.solutions),
          "kind": c.kind} for c in CASES_V1],
        sort_keys=True).encode()).hexdigest()
_PIECE_VALUES = {
    chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
    chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0,
}


def solution_moves(board: chess.Board, case: Case) -> set[chess.Move]:
    return {board.parse_san(san) for san in case.solutions}


def _is_mate_after(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def _forces_mate_in_2(board: chess.Board, move: chess.Move) -> bool:
    """Move mates in 1, or every legal reply allows mate next move."""
    if _is_mate_after(board, move):
        return True
    board.push(move)
    try:
        replies = list(board.legal_moves)
        if not replies:
            return False  # stalemate is not mate
        for reply in replies:
            board.push(reply)
            ok = any(_is_mate_after(board, m) for m in board.legal_moves)
            board.pop()
            if not ok:
                return False
        return True
    finally:
        board.pop()


def _free_capture_value(board: chess.Board, move: chess.Move) -> int:
    """Victim value if move captures a piece that cannot be recaptured
    on its square, else 0. (Suite definition of 'wins it for free'.)"""
    victim = board.piece_at(move.to_square)
    if victim is None:
        return 0
    board.push(move)
    recaptures = [m for m in board.legal_moves if m.to_square == move.to_square]
    board.pop()
    return 0 if recaptures else _PIECE_VALUES[victim.piece_type]


def equally_good_moves(board: chess.Board, case: Case) -> set[chess.Move]:
    """All legal moves achieving the case criterion at least as well as
    the accepted solutions: mate1 = checkmates; mate2 = forces mate
    within 2; capture = free capture of value >= the cheapest accepted
    solution's victim."""
    if case.kind == "mate1":
        return {m for m in board.legal_moves if _is_mate_after(board, m)}
    if case.kind == "mate2":
        return {m for m in board.legal_moves if _forces_mate_in_2(board, m)}
    if case.kind == "capture":
        sols = solution_moves(board, case)
        threshold = min(_free_capture_value(board, m) for m in sols)
        return {
            m for m in board.legal_moves
            if _free_capture_value(board, m) >= threshold > 0
        }
    raise ValueError(f"unknown case kind {case.kind!r}")


def verify_case_uniqueness(case: Case) -> dict:
    """Accepted solutions must be exactly the equally-good move set.

    Otherwise a 'MISS' could be an unlisted equally good move and the
    suite would under-report the engine.
    """
    board = chess.Board(case.fen)
    accepted = solution_moves(board, case)
    equally_good = equally_good_moves(board, case)
    return {
        "case": case.name,
        "unique": accepted == equally_good,
        "accepted": sorted(board.san(m) for m in accepted),
        "equally_good": sorted(board.san(m) for m in equally_good),
        "unlisted": sorted(board.san(m) for m in equally_good - accepted),
        "not_equally_good": sorted(board.san(m) for m in accepted - equally_good),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--sims", type=int, nargs="+", default=[24, 64, 400])
    parser.add_argument("--c-puct", type=float, default=0.8)
    parser.add_argument("--fpu-reduction", type=float, default=0.2)
    parser.add_argument("--weights", choices=["ema", "raw", "both"],
                        default=None,
                        help="weights to measure (default auto: EMA "
                             "if present else raw; both = report "
                             "EMA and raw)")
    parser.add_argument("--json", default=None, help="write structured results to this path")
    args = parser.parse_args(argv)
    if any(s < 1 for s in args.sims):
        parser.error("--sims values must be >= 1")
    return args


def run_checkpoint(path: str, sims_list: list[int], c_puct: float = 0.8,
                   fpu_reduction: float = 0.2, weights=None,
                   weights_requested=None) -> dict:
    model, meta = load_checkpoint(path, device="cpu")
    weights_actual = select_weights(model, meta, weights)
    model.eval()
    evaluator = NeuralEvaluator(model, device="cpu")
    config = dataclasses.replace(model.config)
    config.dirichlet_fraction = 0.0
    config.c_puct = c_puct
    config.fpu_reduction = fpu_reduction
    mcts = MCTS(evaluator, config)

    print(f"\n## {Path(path).name} (games_played={meta.get('games_played', '?')}) "
          f"weights={weights_actual} c_puct={c_puct} "
          f"fpu_reduction={fpu_reduction} sims={sims_list}")

    start = chess.Board()
    priors, value = evaluator.evaluate(start)
    ranked = sorted(priors.items(), key=lambda kv: -kv[1])
    rank_of = {start.san(m): i + 1 for i, (m, _) in enumerate(ranked)}
    prior_of = {start.san(m): p for m, p in priors.items()}
    opening = ", ".join(
        f"{san} {prior_of[san]:.1%} (#{rank_of[san]})" for san in OPENING_MOVES
    )
    print(f"Opening priors: top={start.san(ranked[0][0])} {ranked[0][1]:.1%} | {opening} | value {value:+.3f}")

    result = {
        "checkpoint": path,
        "checkpoint_sha256": file_sha256(path),
        "suite_version": SUITE_VERSION,
        "suite_hash": SUITE_HASH,
        "search_delta": SEARCH_DELTA_NOTE,
        "weights_requested": (weights if weights_requested is None
                              else weights_requested),
        "weights_variant": weights,
        "weights_actual": weights_actual,
        "has_ema": bool(meta.get("ema_state_dict")),
        "games_played": meta.get("games_played"),
        "c_puct": c_puct,
        "fpu_reduction": fpu_reduction,
        "opening_priors": {san: prior_of[san] for san in OPENING_MOVES},
        "opening_top": start.san(ranked[0][0]),
        "start_value": value,
        "uniqueness": [verify_case_uniqueness(case) for case in CASES],
        "by_sims": {},
    }
    bad = [u for u in result["uniqueness"] if not u["unique"]]
    if bad:
        print(f"WARNING: non-unique cases: {[u['case'] for u in bad]}")

    for sims in sims_list:
        hits = 0
        lines = []
        case_rows = []
        for case in CASES:
            board = chess.Board(case.fen)
            sols = solution_moves(board, case)
            case_priors, _ = evaluator.evaluate(board)
            sol_prior = max(case_priors.get(m, 0.0) for m in sols)
            sol_prior_sum = sum(case_priors.get(m, 0.0) for m in sols)
            dist = mcts.search(board, simulations=sims)
            best = max(dist, key=dist.get)
            ok = best in sols
            hits += ok
            visit_share = sum(dist.get(m, 0.0) for m in sols)
            ranked_visits = sorted(dist.items(), key=lambda kv: -kv[1])
            rank = min(
                i + 1 for i, (m, _) in enumerate(ranked_visits) if m in sols
            )
            case_rows.append({
                "case": case.name, "kind": case.kind, "fen": case.fen,
                "solutions": list(case.solutions), "played": board.san(best),
                "pass": ok, "solution_visit_share": visit_share,
                "solution_rank": rank, "solution_prior": sol_prior,
                "solution_prior_sum": sol_prior_sum,
            })
            lines.append(
                f"  {'PASS' if ok else 'MISS'} {case.name:<24} "
                f"played {board.san(best):<7} want {'/'.join(case.solutions):<10} "
                f"visit-share {visit_share:.1%} rank #{rank} "
                f"solution prior {sol_prior:.2e}"
            )
        _, ci_lo, ci_hi = wilson_score_ci(hits, len(CASES))
        print(f"\n{sims} sims (c_puct={c_puct} fpu_reduction={fpu_reduction}): "
              f"{hits}/{len(CASES)} Wilson95CI=[{ci_lo:.1%},{ci_hi:.1%}] "
              "(nominal; cases correlated)")
        print("\n".join(lines))
        result["by_sims"][str(sims)] = {
            "hits": hits, "total": len(CASES), "cases": case_rows,
            "hit_rate": hits / len(CASES),
            "hit_rate_wilson_ci95": [ci_lo, ci_hi],
            "ci_note": ("Wilson binomial interval; the 12 frozen cases "
                        "are correlated, so this is a nominal width, "
                        "not independent-sample evidence"),
        }
    return result


def run_checkpoint_both(path: str, sims_list: list[int],
                        c_puct: float = 0.8, fpu_reduction: float = 0.2,
                        weights=None) -> list[dict]:
    """Run one checkpoint for each requested weight variant.

    ``both`` reports EMA then raw; on a checkpoint without EMA the
    identical raw run is reported once, loudly.
    """
    variants = weights_variants(weights)
    if len(variants) > 1:
        _, meta = load_checkpoint(path, device="cpu")
        if not meta.get("ema_state_dict"):
            print(f"WARNING --weights both but {path} has no "
                  "ema_state_dict; measuring raw once")
            variants = ["raw"]
    return [
        run_checkpoint(path, sims_list, c_puct, fpu_reduction,
                       weights=variant, weights_requested=weights)
        for variant in variants
    ]


def main(argv=None) -> int:
    args = parse_args(argv)
    results = [
        result
        for path in args.checkpoints
        for result in run_checkpoint_both(
            path, args.sims, args.c_puct, args.fpu_reduction,
            weights=args.weights)
    ]
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
