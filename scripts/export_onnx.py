"""Export a checkpoint to ONNX for the Rust engine, verify vs PyTorch.

Usage: .venv/bin/python scripts/export_onnx.py [checkpoint.pt] [out.onnx]
Defaults: checkpoint-012300 -> rust-engine/model-012300.onnx
Input: planes (batch,P,8,8) f32, P = checkpoint input_planes (18 legacy / 20 fixed-v4). Outputs: policy_logits (batch,4672), value (batch,).

If the checkpoint carries an EMA state (fixed-v2 training loop), the
EMA weights are exported -- those are the data-generation weights --
and verification runs against the same EMA weights. The write is
atomic via a unique tmp name (pid+uuid) + fsync + replace.
"""
import os
import random
import sys
import uuid
from pathlib import Path

sys.path.insert(0, "src")
import chess
import numpy as np
import torch

from azchess.encoding import encode_board
from azchess.train import load_checkpoint

ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/grown4x64-pilot/checkpoint-012300.pt"
out = sys.argv[2] if len(sys.argv) > 2 else "rust-engine/model-012300.onnx"

model, meta = load_checkpoint(ckpt)
ema = meta.get("ema_state_dict")
if ema:
    model.load_state_dict(ema)
    print("exporting EMA weights (ema_state_dict present)")
model.eval()
dummy = torch.zeros(1, int(model.config.input_planes), 8, 8)
out_path = Path(out)
out_path.parent.mkdir(parents=True, exist_ok=True)
tmp = out_path.with_name(
    f"{out_path.stem}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}{out_path.suffix}")
try:
    torch.onnx.export(
        model, dummy, str(tmp),
        input_names=["planes"], output_names=["policy_logits", "value"],
        dynamic_axes={"planes": {0: "batch"}, "policy_logits": {0: "batch"},
                      "value": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, out_path)
finally:
    tmp.unlink(missing_ok=True)
print(f"exported {ckpt} (games_played={meta.get('games_played')}) -> {out}")

# Verify ONNX vs PyTorch on random positions.
import onnxruntime as ort

rng = random.Random(7)
boards = []
for _ in range(32):
    b = chess.Board()
    for _ in range(rng.randrange(0, 60)):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(rng.choice(moves))
    boards.append(b)
planes = np.stack([encode_board(b, input_planes=int(model.config.input_planes)) for b in boards]).astype(np.float32)
with torch.no_grad():
    logits, values = model(torch.from_numpy(planes))
session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
o_logits, o_values = session.run(None, {"planes": planes})
print("policy max abs diff:", float(np.abs(logits.numpy() - o_logits).max()))
print("value max abs diff:", float(np.abs(values.numpy() - o_values).max()))
print("policy argmax agree:", float((logits.numpy().argmax(1) == o_logits.argmax(1)).mean()))
assert np.abs(logits.numpy() - o_logits).max() < 1e-4
assert np.abs(values.numpy() - o_values).max() < 1e-5
print("ONNX verification OK")
