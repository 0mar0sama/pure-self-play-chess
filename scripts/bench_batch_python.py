"""Batch inference timing: PyTorch vs ONNX Runtime (measurement only).

Same checkpoint-013000, 1 thread (like each laptop worker), batches
1/8/17/64/102. Compare with Rust tract: rust-engine/examples/batch_bench.rs
(update its model path / batch list to match).
"""
import random
import sys
import time

sys.path.insert(0, "src")
import chess
import numpy as np
import torch

from azchess.encoding import encode_board
from azchess.train import load_checkpoint

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

rng = random.Random(3)
boards = []
while len(boards) < 102:
    b = chess.Board()
    for _ in range(rng.randrange(0, 60)):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(rng.choice(moves))
    boards.append(b)
planes_all = np.stack([encode_board(b) for b in boards]).astype(np.float32)

model, _ = load_checkpoint("checkpoints/grown4x64-pilot/checkpoint-013000.pt")
model.eval()
model.to(memory_format=torch.channels_last)

import onnxruntime as ort

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
session = ort.InferenceSession(
    "rust-engine/model-013000.onnx", sess_options=opts, providers=["CPUExecutionProvider"]
)

for batch in (1, 8, 17, 64, 102):
    planes = planes_all[:batch]
    tensor = torch.from_numpy(planes).to(memory_format=torch.channels_last)
    reps = max(16, 2048 // batch)
    for name, fn in (
        ("pytorch", lambda: model(tensor)),
        ("onnxruntime", lambda: session.run(None, {"planes": planes})),
    ):
        with torch.no_grad():
            fn()  # warmup
            best = float("inf")
            for _ in range(3):
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                best = min(best, time.perf_counter() - t0)
        per_batch_ms = best / reps * 1e3
        print(f"{name:12s} batch {batch:3d}  {per_batch_ms:8.3f} ms/batch  "
              f"{per_batch_ms / batch:7.3f} ms/pos  {batch / (per_batch_ms / 1e3):8.0f} pos/s")
