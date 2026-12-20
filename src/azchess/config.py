from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    input_planes: int = 18
    residual_blocks: int = 6
    filters: int = 128
    simulations: int = 50
    evaluation_simulations: int = 200
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25
    temperature: float = 1.0
    temperature_plies: int = 30
    random_opening_plies: int = 0
    max_plies: int = 512
    replay_capacity: int = 500_000
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    draw_contempt: float = 0.0

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)
