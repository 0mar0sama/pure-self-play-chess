import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import torch

from azchess.config import Config
from azchess.encoding import encode_board
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.model import PolicyValueNetwork
from azchess.replay import ReplayBuffer
from azchess.self_play import play_self_play_game
from azchess.train import load_checkpoint, save_checkpoint, train_step


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(
            residual_blocks=1,
            filters=16,
            simulations=2,
            evaluation_simulations=2,
            max_plies=12,
            batch_size=4,
            temperature_plies=6,
        )
        self.model = PolicyValueNetwork(self.config)

    def test_model_shapes(self):
        planes = torch.from_numpy(encode_board(chess.Board())).unsqueeze(0)
        logits, value = self.model(planes)
        self.assertEqual(tuple(logits.shape), (1, 4672))
        self.assertEqual(tuple(value.shape), (1,))
        self.assertGreaterEqual(float(value.item()), -1.0)
        self.assertLessEqual(float(value.item()), 1.0)

    def test_mcts_returns_only_legal_moves(self):
        board = chess.Board()
        evaluator = NeuralEvaluator(self.model)
        probabilities = MCTS(evaluator, self.config, rng=random.Random(1)).search(
            board, simulations=3, add_root_noise=True
        )
        self.assertTrue(set(probabilities).issubset(set(board.legal_moves)))
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)

    def test_self_play_and_training_step(self):
        rng = random.Random(2)
        evaluator = NeuralEvaluator(self.model)
        game = play_self_play_game(
            MCTS(evaluator, self.config, rng=rng), self.config, rng=rng
        )
        self.assertGreater(len(game.examples), 0)
        replay = ReplayBuffer(capacity=100)
        replay.extend(game.examples)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        metrics = train_step(self.model, optimizer, replay, self.config, rng=rng)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, self.model, generation=3, games_played=123)
            loaded, checkpoint = load_checkpoint(path)
            self.assertEqual(checkpoint["generation"], 3)
            self.assertEqual(checkpoint["games_played"], 123)
            self.assertEqual(loaded.parameter_count(), self.model.parameter_count())


if __name__ == "__main__":
    unittest.main()
