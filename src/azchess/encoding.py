"""Board and move encoding.

The board is always encoded from the side-to-move perspective. Move indices
use the AlphaZero-style 8 x 8 x 73 policy representation.
"""

from __future__ import annotations

import chess
import numpy as np

INPUT_PLANES = 18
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


def _orient_square(square: chess.Square, turn: chess.Color) -> chess.Square:
    """Return a square in side-to-move coordinates."""
    if turn == chess.WHITE:
        return square
    return chess.square_mirror(square)


def _oriented_file_rank(square: chess.Square, turn: chess.Color) -> tuple[int, int]:
    oriented = _orient_square(square, turn)
    return chess.square_file(oriented), chess.square_rank(oriented)


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode a board as float32 planes with shape (18, 8, 8).

    Planes:
      0-5: side-to-move pieces P, N, B, R, Q, K
      6-11: opponent pieces P, N, B, R, Q, K
      12: side-to-move kingside castling right
      13: side-to-move queenside castling right
      14: opponent kingside castling right
      15: opponent queenside castling right
      16: en-passant target square
      17: halfmove clock scaled by 100
    """
    planes = np.zeros((INPUT_PLANES, 8, 8), dtype=np.float32)
    turn = board.turn
    opponent = not turn

    for color_offset, color in ((0, turn), (6, opponent)):
        for piece_index, piece_type in enumerate(
            (
                chess.PAWN,
                chess.KNIGHT,
                chess.BISHOP,
                chess.ROOK,
                chess.QUEEN,
                chess.KING,
            )
        ):
            for square in board.pieces(piece_type, color):
                file, rank = _oriented_file_rank(square, turn)
                planes[color_offset + piece_index, rank, file] = 1.0

    if board.has_kingside_castling_rights(turn):
        planes[12, :, :] = 1.0
    if board.has_queenside_castling_rights(turn):
        planes[13, :, :] = 1.0
    if board.has_kingside_castling_rights(opponent):
        planes[14, :, :] = 1.0
    if board.has_queenside_castling_rights(opponent):
        planes[15, :, :] = 1.0
    if board.ep_square is not None:
        file, rank = _oriented_file_rank(board.ep_square, turn)
        planes[16, rank, file] = 1.0
    planes[17, :, :] = min(board.halfmove_clock, 100) / 100.0
    return planes


def encode_move(board: chess.Board, move: chess.Move) -> int:
    """Encode a legal move as an integer in [0, 4672)."""
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move {move.uci()} for position {board.fen()}")

    from_file, from_rank = _oriented_file_rank(move.from_square, board.turn)
    to_file, to_rank = _oriented_file_rank(move.to_square, board.turn)
    dx = to_file - from_file
    dy = to_rank - from_rank

    plane: int | None = None

    if move.promotion in _UNDER_PROMOTIONS:
        # Pawn moves one rank forward in oriented coordinates. The file delta
        # is -1, 0, or +1 for capture-left, forward, capture-right.
        if dy != 1 or dx not in (-1, 0, 1):
            raise ValueError(f"Cannot encode underpromotion {move.uci()}")
        promotion_index = _UNDER_PROMOTIONS.index(move.promotion)
        plane = 64 + promotion_index * 3 + (dx + 1)
    elif (dx, dy) in _KNIGHT_OFFSETS:
        plane = 56 + _KNIGHT_OFFSETS.index((dx, dy))
    else:
        distance = max(abs(dx), abs(dy))
        if distance == 0 or distance > 7:
            raise ValueError(f"Cannot encode move {move.uci()}")
        if dx != 0 and dy != 0 and abs(dx) != abs(dy):
            raise ValueError(f"Cannot encode non-queen move {move.uci()}")
        direction = (
            0 if dx == 0 else dx // abs(dx),
            0 if dy == 0 else dy // abs(dy),
        )
        direction_index = _QUEEN_DIRECTIONS.index(direction)
        plane = direction_index * 7 + (distance - 1)

    return (from_rank * 8 + from_file) * 73 + plane


def legal_move_indices(board: chess.Board) -> dict[chess.Move, int]:
    """Return a mapping from every legal move to its policy index."""
    return {move: encode_move(board, move) for move in board.legal_moves}


def decode_move(board: chess.Board, index: int) -> chess.Move:
    """Decode a policy index by matching it against legal moves."""
    for move, move_index in legal_move_indices(board).items():
        if move_index == index:
            return move
    raise ValueError(f"Policy index {index} is not legal in position {board.fen()}")
