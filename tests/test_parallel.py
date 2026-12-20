import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess
import torch

from azchess.config import Config
from azchess.generation import train_generation
from azchess.mcts import NeuralEvaluator
from azchess.model import PolicyValueNetwork
from azchess.parallel import ParallelSelfPlay
from azchess.replay import ReplayBuffer
from azchess.train import load_checkpoint


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(
            residual_blocks=1,
            filters=16,
            simulations=2,
            evaluation_simulations=2,
            max_plies=10,
            batch_size=4,
            temperature_plies=5,
        )
        self.model = PolicyValueNetwork(self.config)
        self.evaluator = NeuralEvaluator(self.model)

    def test_batched_evaluation(self):
        boards = [chess.Board(), chess.Board()]
        boards[1].push_san("e4")
        results = self.evaluator.evaluate_batch(boards)
        self.assertEqual(len(results), 2)
        for board, (priors, value) in zip(boards, results):
            self.assertTrue(set(priors).issubset(set(board.legal_moves)))
            self.assertAlmostEqual(sum(priors.values()), 1.0, places=6)
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)

    def test_parallel_self_play_games(self):
        games = ParallelSelfPlay(
            self.evaluator, self.config, rng=random.Random(3)
        ).play_games(games=4, parallel_games=2)
        self.assertEqual(len(games), 4)
        for game in games:
            self.assertGreater(len(game.examples), 0)
            self.assertLessEqual(game.plies, self.config.max_plies)
            for example in game.examples:
                self.assertAlmostEqual(
                    float(example.policy_probabilities.sum()), 1.0, places=5
                )
                expected = game.result if example.player == chess.WHITE else -game.result
                self.assertEqual(example.result, expected)

    def test_generation_training_and_resume_counters(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001)
        replay = ReplayBuffer(capacity=1_000)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "generation.pt"
            metrics_path = Path(directory) / "generation.json"
            metrics = train_generation(
                self.model,
                optimizer,
                replay,
                self.config,
                games=2,
                parallel_games=2,
                train_steps=1,
                generation=7,
                games_played_before=100,
                checkpoint_path=checkpoint_path,
                metrics_path=metrics_path,
                rng=random.Random(4),
            )
            self.assertEqual(metrics["generation"], 7)
            self.assertEqual(metrics["games_played"], 102)
            self.assertTrue(checkpoint_path.exists())
            saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_metrics["games_played"], 102)
            _loaded, checkpoint = load_checkpoint(checkpoint_path)
            self.assertEqual(checkpoint["generation"], 7)
            self.assertEqual(checkpoint["games_played"], 102)


if __name__ == "__main__":
    unittest.main()
