"""Fixed-v2 measurement: tactical uniqueness, UCI robustness, protocols."""
import subprocess
import sys
import time
from pathlib import Path

import chess
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from azchess.config import Config
from azchess.model import PolicyValueNetwork
from azchess.train import save_checkpoint

import arena_generic
import stockfish_elo_arena
import tactical_suite
from tactical_suite import CASES, Case, verify_case_uniqueness


def test_tactical_cases_are_unique():
    for case in CASES:
        report = verify_case_uniqueness(case)
        assert report["unique"], report


def test_uniqueness_checker_catches_unlisted_solution():
    # Ra7 does not mate; Ra8# is the unlisted equally-good move.
    bogus = Case("bogus", "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", ("Ra7",), "mate1")
    report = verify_case_uniqueness(bogus)
    assert not report["unique"]
    assert report["unlisted"] == ["Ra8#"]
    assert report["not_equally_good"] == ["Ra7"]
    # Capture: a free queen capture listed as rook case still counts
    # equally-good moves at/above the accepted victim value.
    capture = Case("cap", "4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", ("exd5",), "capture")
    assert verify_case_uniqueness(capture)["unique"]


def test_arena_generic_protocol_defaults_and_validation():
    args = arena_generic.parse_args(["--a", "a.pt", "--b", "b.pt"])
    assert args.temperature_plies == 10  # paired opening sampling
    assert args.c_puct == 0.8 and args.fpu_reduction == 0.2
    assert args.games == 80 and args.sims == 64  # v3 finding 4 defaults
    with pytest.raises(SystemExit):
        arena_generic.parse_args(["--a", "a.pt", "--b", "b.pt", "--games", "3"])
    with pytest.raises(SystemExit):
        arena_generic.parse_args(["--a", "a.pt", "--b", "b.pt", "--games", "0"])
    with pytest.raises(SystemExit):
        arena_generic.parse_args(["--a", "a.pt", "--b", "b.pt", "--sims", "0"])


def test_stockfish_protocol_defaults_and_validation():
    args = stockfish_elo_arena.parse_args(
        ["--checkpoint", "c.pt", "--engine", "stockfish"]
    )
    assert args.temperature_plies == 10  # was 0: same deterministic game
    assert args.c_puct == 0.8 and args.fpu_reduction == 0.2
    assert args.uci_elo == 1320 and args.movetime == 0.1
    assert args.games == 80 and args.sims == 64
    with pytest.raises(SystemExit):
        stockfish_elo_arena.parse_args(
            ["--checkpoint", "c.pt", "--engine", "sf", "--sims", "0"]
        )
    with pytest.raises(SystemExit):
        stockfish_elo_arena.parse_args(
            ["--checkpoint", "c.pt", "--engine", "sf", "--games", "0"]
        )


def test_tactical_protocol_defaults_and_validation():
    args = tactical_suite.parse_args(["c.pt"])
    assert args.c_puct == 0.8 and args.fpu_reduction == 0.2
    assert args.json is None
    with pytest.raises(SystemExit):
        tactical_suite.parse_args(["c.pt", "--sims", "0"])


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    ckpt = tmp_path_factory.mktemp("uci") / "tiny.pt"
    save_checkpoint(
        ckpt,
        PolicyValueNetwork(Config(residual_blocks=2, filters=32)),
        generation=1,
        games_played=59000,
    )
    return ckpt


def run_uci(ckpt, commands, sims=8, timeout=60):
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "uci_engine.py"),
         "--checkpoint", str(ckpt), "--sims", str(sims)],
        input=commands, capture_output=True, text=True, timeout=timeout,
    )
    return proc, time.monotonic() - started


def bestmoves(out):
    return [l.split()[1] for l in out.splitlines() if l.startswith("bestmove ")]


def test_uci_invalid_fen_and_illegal_moves_do_not_crash(tiny_checkpoint):
    proc, _ = run_uci(tiny_checkpoint, (
        "uci\nisready\n"
        "position fen not-a-fen\n"
        "position startpos moves e2e5\n"
        "position fen 8/8/8/8/8/8/8/8 w - - 0 1\n"
        "position startpos\n"
        "go searchmoves e2e4\n"
        "quit\n"
    ))
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("info string error") >= 3
    # Previous (start) position kept; searchmoves respected.
    assert bestmoves(proc.stdout) == ["e2e4"]
    assert "depth" not in proc.stdout  # no fake depth
    assert "info nodes" in proc.stdout


def test_uci_claimable_draw_returns_legal_move(tiny_checkpoint):
    # Fifty-move claimable (halfmove 100) and threefold claimable:
    # legal moves exist, so bestmove must be legal, never 0000.
    fifty = "7k/5Q2/6K1/8/8/8/8/8 w - - 100 60"
    proc, _ = run_uci(tiny_checkpoint, (
        f"position fen {fifty}\ngo\n"
        "position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8\n"
        "go\nquit\n"
    ))
    assert proc.returncode == 0, proc.stderr
    moves = bestmoves(proc.stdout)
    assert len(moves) == 2 and "0000" not in moves
    assert chess.Move.from_uci(moves[0]) in chess.Board(fifty).legal_moves
    board = chess.Board()
    for uci in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split():
        board.push_uci(uci)
    assert board.is_repetition(3)
    assert chess.Move.from_uci(moves[1]) in board.legal_moves


def test_uci_stop_interrupts_infinite_search(tiny_checkpoint):
    proc, elapsed = run_uci(tiny_checkpoint, (
        "position startpos\ngo infinite\nstop\nquit\n"
    ), timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert len(bestmoves(proc.stdout)) == 1
    assert elapsed < 20, f"stop took {elapsed:.1f}s"
