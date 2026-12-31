"""Board and move encoding.

The board is always encoded from the side-to-move perspective. Move indices
use the AlphaZero-style 8 x 8 x 73 policy representation.
"""

from __future__ import annotations

import chess
import numpy as np

INPUT_PLANES = 20
LEGACY_INPUT_PLANES = 18
POLICY_SIZE = 8 * 8 * 73

_QUEEN_DIRECTIONS = (
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
)
_KNIGHT_OFFSETS = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
_UNDER_PROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def _build_move_table() -> list:
    """Precomputed policy index for every oriented (from_square, dx, dy,
    promotion). Promotion key is the chess piece type (0 = none, queen
    promotion uses the queen-move planes exactly like a normal move).
    -1 marks geometrically impossible combinations. Built once at import
    from the same rules _encode_move_unchecked used to recompute per call.
    """
    table = []
    for from_square in range(64):
        from_file, from_rank = from_square & 7, from_square >> 3
        by_dx = []
        for dx in range(-7, 8):
            by_dy = []
            for dy in range(-7, 8):
                by_promotion = [-1] * 7
                if 0 <= from_file + dx < 8 and 0 <= from_rank + dy < 8:
                    for promotion in (0, chess.QUEEN, *_UNDER_PROMOTIONS):
                        if promotion in _UNDER_PROMOTIONS:
                            if dy != 1 or dx not in (-1, 0, 1):
                                continue
                            plane = (
                                64
                                + _UNDER_PROMOTIONS.index(promotion) * 3
                                + (dx + 1)
                            )
                        elif (dx, dy) in _KNIGHT_OFFSETS:
                            plane = 56 + _KNIGHT_OFFSETS.index((dx, dy))
                        else:
                            distance = max(abs(dx), abs(dy))
                            if distance == 0 or (
                                dx != 0 and dy != 0 and abs(dx) != abs(dy)
                            ):
                                continue
                            direction = (
                                0 if dx == 0 else dx // abs(dx),
                                0 if dy == 0 else dy // abs(dy),
                            )
                            plane = (
                                _QUEEN_DIRECTIONS.index(direction) * 7
                                + (distance - 1)
                            )
                        by_promotion[promotion] = from_square * 73 + plane
                by_dy.append(by_promotion)
            by_dx.append(by_dy)
        table.append(by_dx)
    return table


_MOVE_TABLE = _build_move_table()
_PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)


def _orient_square(square: chess.Square, turn: chess.Color) -> chess.Square:
    """Return a square in side-to-move coordinates."""
    if turn == chess.WHITE:
        return square
    return chess.square_mirror(square)


def _oriented_file_rank(square: chess.Square, turn: chess.Color) -> tuple[int, int]:
    oriented = _orient_square(square, turn)
    return chess.square_file(oriented), chess.square_rank(oriented)


def repetition_count(board: chess.Board) -> int:
    """Occurrences of the current position in the game history.

    1 = first occurrence, 2 = second, >=3 = threefold (search
    terminal).  Uses python-chess repetition semantics (counting
    stops at the last irreversible move), matching the Rust
    history::repetition_count used in self-play.  A board built
    from FEN has no history, so the count is 1.
    """
    if board.is_repetition(3):
        return 3
    if board.is_repetition(2):
        return 2
    return 1


def claimable_draw(board: chess.Board) -> bool:
    """True iff the side to move can claim a draw right now.

    Fixed-v5 (2026-12-23 review v3 #2): plane 19 used to be
    ``repetition_count >= 3``, which is dead by construction -- the
    game ends on the claimable position one ply BEFORE the third
    occurrence is played (``outcome(claim_draw=True)``), so no
    recorded root or evaluated leaf ever had plane 19 = 1 and the
    input channel norm stayed exactly 0.0 through 72,800 games.

    Plane 19 is now this predicate: python-chess
    ``can_claim_draw()`` = threefold claimable (current position
    occurred 3 times, or a legal move reaches a position that
    already occurred twice) or fifty-move claimable (halfmove
    clock >= 100 with a legal move, or 99 with a non-zeroing legal
    move reaching 100).  Claimable positions ARE reached in real
    games (they are the final position of every threefold/fifty
    game); Rust self-play records that final position value-only
    so the channel trains, and Rust search treats claimable nodes
    as exact-draw terminals aligned with the game claim rule.
    Mirrors Rust ``history::can_claim_draw``.
    """
    return board.can_claim_draw()


def encode_board(board: chess.Board, input_planes: int = INPUT_PLANES) -> np.ndarray:
    """Encode a board as float32 planes, shape (input_planes, 8, 8).

    Planes:
      0-5: side-to-move pieces P, N, B, R, Q, K
      6-11: opponent pieces P, N, B, R, Q, K
      12: side-to-move kingside castling right
      13: side-to-move queenside castling right
      14: opponent kingside castling right
      15: opponent queenside castling right
      16: en-passant target square
      17: halfmove clock scaled by 100
      18: current position is at least its 2nd occurrence (fixed-v4)
      19: side to move can claim a draw now (fixed-v5; was
          occurrence count >= 3 in fixed-v4, dead by construction
          -- see claimable_draw)

    ``input_planes=18`` reproduces the legacy encoding exactly for
    pre-v4 checkpoints; anything else raises.  Planes 18/19 are
    constant 1.0/0.0 (KataGo-style), so the file-flip mirror
    leaves them unchanged and uint8 replay quantization is exact.

    Note: old replay examples stored under fixed-v4 semantics have
    plane 19 = 0 everywhere (count>=3 never occurred), which is
    also the correct fixed-v5 value for every recorded root (roots
    are never claimable -- the game would already have ended), so
    pre-v5 replay stays exactly valid under the new semantics.
    """
    if input_planes not in (LEGACY_INPUT_PLANES, INPUT_PLANES):
        raise ValueError(f"input_planes must be 18 or 20, got {input_planes}")
    planes = np.zeros((input_planes, 8, 8), dtype=np.float32)
    turn = board.turn
    # Square mirror (rank flip) for black-to-move is square ^ 56.
    flip = 0 if turn == chess.WHITE else 56

    # Bitboard LSB walk: same planes as iterating board.pieces(), without
    # generator + per-square orientation overhead (~1.75x measured).
    for color_offset, color in ((0, turn), (6, not turn)):
        for piece_index, piece_type in enumerate(_PIECE_TYPES):
            bitboard = board.pieces_mask(piece_type, color)
            plane = planes[color_offset + piece_index]
            while bitboard:
                lowest = bitboard & -bitboard
                square = (lowest.bit_length() - 1) ^ flip
                plane[square >> 3, square & 7] = 1.0
                bitboard ^= lowest

    # Castling rights are stored as rook squares; this is exactly what
    # has_kingside/queenside_castling_rights test, without the call layers.
    rights = board.castling_rights
    if turn == chess.WHITE:
        own_kingside, own_queenside = chess.BB_H1, chess.BB_A1
        opp_kingside, opp_queenside = chess.BB_H8, chess.BB_A8
    else:
        own_kingside, own_queenside = chess.BB_H8, chess.BB_A8
        opp_kingside, opp_queenside = chess.BB_H1, chess.BB_A1
    if rights & own_kingside:
        planes[12, :, :] = 1.0
    if rights & own_queenside:
        planes[13, :, :] = 1.0
    if rights & opp_kingside:
        planes[14, :, :] = 1.0
    if rights & opp_queenside:
        planes[15, :, :] = 1.0
    if board.ep_square is not None:
        square = board.ep_square ^ flip
        planes[16, square >> 3, square & 7] = 1.0
    planes[17, :, :] = min(board.halfmove_clock, 100) / 100.0
    if input_planes == INPUT_PLANES:
        if repetition_count(board) >= 2:
            planes[18, :, :] = 1.0
        if claimable_draw(board):
            planes[19, :, :] = 1.0
    return planes


def encode_move(board: chess.Board, move: chess.Move) -> int:
    """Encode a legal move as an integer in [0, 4672)."""
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move {move.uci()} for position {board.fen()}")
    return _encode_move_unchecked(board, move)


def _encode_move_unchecked(board: chess.Board, move: chess.Move) -> int:
    """Encode a move already known legal (hot path, table lookup).

    The checked version regenerates all legal moves per call; calling it
    for every legal move was O(n^2). The precomputed table returns the
    identical index (proven by equivalence tests on random positions).
    """
    flip = 0 if board.turn == chess.WHITE else 56
    from_square = move.from_square ^ flip
    to_square = move.to_square ^ flip
    index = _MOVE_TABLE[from_square][(to_square & 7) - (from_square & 7) + 7][
        (to_square >> 3) - (from_square >> 3) + 7
    ][move.promotion or 0]
    if index < 0:
        raise ValueError(f"Cannot encode move {move.uci()}")
    return index


def legal_move_indices(board: chess.Board) -> dict[chess.Move, int]:
    """Return a mapping from every legal move to its policy index."""
    flip = 0 if board.turn == chess.WHITE else 56
    table = _MOVE_TABLE
    indices: dict[chess.Move, int] = {}
    for move in board.legal_moves:
        from_square = move.from_square ^ flip
        to_square = move.to_square ^ flip
        indices[move] = table[from_square][
            (to_square & 7) - (from_square & 7) + 7
        ][(to_square >> 3) - (from_square >> 3) + 7][move.promotion or 0]
    return indices


def decode_move(board: chess.Board, index: int) -> chess.Move:
    """Decode a policy index by matching it against legal moves."""
    for move, move_index in legal_move_indices(board).items():
        if move_index == index:
            return move
    raise ValueError(f"Policy index {index} is not legal in position {board.fen()}")
