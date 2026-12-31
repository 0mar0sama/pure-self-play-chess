import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chess

from azchess.config import Config
from azchess.model import PolicyValueNetwork
from azchess.multiprocess import play_games_multiprocess, split_games


class MultiprocessTests(unittest.TestCase):
    def test_split_games(self):
        self.assertEqual(split_games(25, 4), [7, 6, 6, 6])
        self.assertEqual(split_games(4, 2), [2, 2])
        self.assertEqual(split_games(3, 8), [1, 1, 1])

    def test_multiprocess_self_play_games(self):
        config = Config(
            residual_blocks=1,
            filters=16,
            simulations=2,
            evaluation_simulations=2,
            max_plies=10,
            batch_size=4,
            temperature_plies=5,
        )
        model = PolicyValueNetwork(config)
        games = play_games_multiprocess(
            model,
            config,
            games=4,
            parallel_games=4,
            workers=2,
            rng=random.Random(7),
            show_progress=False,
        )
        self.assertEqual(len(games), 4)
        for game in games:
            self.assertGreater(len(game.examples), 0)
            self.assertLessEqual(game.plies, config.max_plies)
            for example in game.examples:
                self.assertAlmostEqual(
                    float(example.policy_probabilities.sum()), 1.0, places=5
                )
                expected = game.result if example.player == chess.WHITE else -game.result
                self.assertEqual(example.result, expected)


if __name__ == "__main__":
    unittest.main()


class ReplayPersistenceTests(unittest.TestCase):
    def test_replay_save_load_roundtrip(self):
        import tempfile
        from pathlib import Path as _Path

        import numpy as np

        from azchess.replay import ReplayBuffer
        from azchess.self_play import TrainingExample

        buffer = ReplayBuffer(capacity=10)
        for i in range(3):
            planes = np.zeros((18, 8, 8), dtype=np.float32)
            planes[0, 1, 2] = 1.0
            planes[17] = 0.37
            buffer.extend([
                TrainingExample(
                    planes=planes,
                    policy_indices=np.array([1, 5], dtype=np.int64),
                    policy_probabilities=np.array([0.25, 0.75], dtype=np.float32),
                    player=chess.WHITE if i % 2 else chess.BLACK,
                    result=-0.1,
                )
            ])
        with tempfile.TemporaryDirectory() as directory:
            path = _Path(directory) / "replay.npz"
            buffer.save(path)
            loaded = ReplayBuffer.load(path)
        self.assertEqual(len(loaded), 3)
        self.assertEqual(int(loaded.examples[0].planes[17, 0, 0]), 37)  # uint8 x100
        self.assertEqual(list(loaded.examples[0].policy_indices), [1, 5])
        self.assertEqual(loaded.examples[1].player, chess.WHITE)
