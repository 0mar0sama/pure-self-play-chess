import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess

from azchess.encoding import POLICY_SIZE, decode_move, encode_board, legal_move_indices


class EncodingTests(unittest.TestCase):
    def test_board_shape(self):
        planes = encode_board(chess.Board())
        self.assertEqual(planes.shape, (18, 8, 8))
        self.assertEqual(float(planes[0].sum()), 8.0)  # Own pawns.
        self.assertEqual(float(planes[6].sum()), 8.0)  # Opponent pawns.

    def test_all_initial_moves_round_trip(self):
        board = chess.Board()
        indices = legal_move_indices(board)
        self.assertEqual(len(indices), 20)
        self.assertEqual(len(set(indices.values())), 20)
        for move, index in indices.items():
            self.assertGreaterEqual(index, 0)
            self.assertLess(index, POLICY_SIZE)
            self.assertEqual(decode_move(board, index), move)

    def test_promotions_round_trip(self):
        board = chess.Board("1r6/P7/8/8/8/8/k6K/8 w - - 0 1")
        indices = legal_move_indices(board)
        promotions = [move for move in indices if move.promotion]
        self.assertEqual(len(promotions), 8)  # Push and capture, four pieces each.
        for move in promotions:
            self.assertEqual(decode_move(board, indices[move]), move)

    def test_black_to_move_round_trip(self):
        board = chess.Board()
        board.push_san("e4")
        indices = legal_move_indices(board)
        self.assertEqual(len(indices), 20)
        for move, index in indices.items():
            self.assertEqual(decode_move(board, index), move)


if __name__ == "__main__":
    unittest.main()
