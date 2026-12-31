"""Verify every tactical-suite solution with chess rules alone.

No network involved: mate1 solutions must checkmate, the mate2 first move
must force mate against every reply, capture solutions must win the named
piece for free (no recapture exists).
"""

import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from tactical_suite import CASES


def test_positions_valid():
    for case in CASES:
        board = chess.Board(case.fen)
        assert board.is_valid(), (case.name, board.status())


def test_mate1_solutions_checkmate():
    for case in CASES:
        if case.kind != "mate1":
            continue
        board = chess.Board(case.fen)
        for san in case.solutions:
            board.push_san(san)
            assert board.is_checkmate(), case.name
            board.pop()


def test_mate2_solutions_force_mate():
    for case in CASES:
        if case.kind != "mate2":
            continue
        board = chess.Board(case.fen)
        assert not any(
            _is_mate_after(board, m) for m in board.legal_moves
        ), f"{case.name} is actually mate in 1"
        for san in case.solutions:
            board.push_san(san)
            for reply in board.legal_moves:
                board.push(reply)
                assert any(
                    _is_mate_after(board, m) for m in board.legal_moves
                ), (case.name, san, reply.uci())
                board.pop()
            board.pop()


def test_capture_solutions_win_piece_free():
    for case in CASES:
        if case.kind != "capture":
            continue
        board = chess.Board(case.fen)
        for san in case.solutions:
            move = board.parse_san(san)
            victim = board.piece_at(move.to_square)
            assert victim is not None and victim.piece_type in (
                chess.QUEEN,
                chess.ROOK,
            ), case.name
            board.push(move)
            recaptures = [
                m for m in board.legal_moves if m.to_square == move.to_square
            ]
            assert not recaptures, (case.name, recaptures)
            board.pop()


def _is_mate_after(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate
