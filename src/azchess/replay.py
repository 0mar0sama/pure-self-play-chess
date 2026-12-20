from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch

from .encoding import POLICY_SIZE
from .self_play import TrainingExample


class ReplayBuffer:
    def __init__(self, capacity: int = 500_000):
        self.examples: deque[TrainingExample] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.examples)

    def extend(self, examples: list[TrainingExample]) -> None:
        self.examples.extend(examples)

    def sample(
        self, batch_size: int, rng: random.Random | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.examples:
            raise ValueError("Cannot sample from an empty replay buffer")
        rng = rng or random.Random()
        batch = [rng.choice(self.examples) for _ in range(batch_size)]

        planes = torch.from_numpy(np.stack([example.planes for example in batch]))
        policy_targets = torch.zeros((batch_size, POLICY_SIZE), dtype=torch.float32)
        for row, example in enumerate(batch):
            policy_targets[row, example.policy_indices] = torch.from_numpy(
                example.policy_probabilities
            )
        values = torch.tensor([example.result for example in batch], dtype=torch.float32)
        return planes, policy_targets, values
