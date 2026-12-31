"""Benchmark fp32 vs bf16 autocast (and channels_last) for this network.

Prepared 2026-12-21 after checking Omar's i7-1165G7 (Tiger Lake): its
instruction-set lists show AVX-512 + VNNI but no AVX512_BF16, so PyTorch CPU
bf16 may be emulated/upconverted and could be SLOWER, not faster. This script
settles it on the actual laptop instead of guessing.

Run AFTER the grown 4x64 pilot finishes (never during training - it would
steal CPU from the run and skew both timings):

    ~/venv/bin/python scripts/benchmark_bf16.py \
        --checkpoint checkpoints/checkpoint-010000-grown4x64.pt

It touches no checkpoint or replay: random input planes, throwaway optimizer.
Reports, per variant: train-step time (batch 512, fwd+bwd+step, like the real
loop), inference time (batch 16, like a self-play worker), and output drift
vs plain fp32 (policy argmax agreement, max logit/value difference).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn.functional as F

from azchess.encoding import POLICY_SIZE
from azchess.train import load_checkpoint

VARIANTS = [
    ("fp32", False, False),
    ("fp32+channels_last", False, True),
    ("bf16-autocast", True, False),
    ("bf16+channels_last", True, True),
]


def cpu_flags() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return line.split(":", 1)[1]
    except OSError:
        pass
    return ""


def prepare(model, channels_last: bool):
    model = copy.deepcopy(model)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def maybe_channels_last(x: torch.Tensor, channels_last: bool) -> torch.Tensor:
    if channels_last:
        return x.to(memory_format=torch.channels_last)
    return x


def output_drift(base_model, planes: torch.Tensor) -> dict:
    """Compare each variant's outputs against plain fp32 on the same planes."""
    base_model.eval()
    with torch.no_grad():
        base_logits, base_values = base_model(planes)
    results = {}
    for name, bf16, channels_last in VARIANTS:
        model = prepare(base_model, channels_last)
        model.eval()
        x = maybe_channels_last(planes, channels_last)
        with torch.no_grad():
            if bf16:
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    logits, values = model(x)
            else:
                logits, values = model(x)
        logits = logits.float()
        values = values.float()
        results[name] = {
            "argmax_agree": float(
                (logits.argmax(1) == base_logits.argmax(1)).float().mean()
            ),
            "logit_max_diff": float((logits - base_logits).abs().max()),
            "value_max_diff": float((values - base_values).abs().max()),
        }
    return results


def time_train(base_model, bf16: bool, channels_last: bool, steps: int) -> float:
    model = prepare(base_model, channels_last)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(7)
    planes = maybe_channels_last(
        torch.rand(512, int(base_model.config.input_planes), 8, 8, generator=generator), channels_last
    )
    policy_targets = F.one_hot(
        torch.randint(0, POLICY_SIZE, (512,), generator=generator), POLICY_SIZE
    ).float()
    value_targets = torch.rand(512, generator=generator) * 2 - 1

    def step() -> None:
        if bf16:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                logits, values = model(planes)
                loss = (
                    -(policy_targets * F.log_softmax(logits.float(), dim=1))
                    .sum(dim=1)
                    .mean()
                    + F.mse_loss(values.float(), value_targets)
                )
        else:
            logits, values = model(planes)
            loss = (
                -(policy_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                + F.mse_loss(values, value_targets)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for _ in range(2):  # warmup
        step()
    started = time.time()
    for _ in range(steps):
        step()
    return (time.time() - started) / steps


def time_inference(base_model, bf16: bool, channels_last: bool, steps: int) -> float:
    model = prepare(base_model, channels_last)
    model.eval()
    generator = torch.Generator().manual_seed(11)
    planes = maybe_channels_last(
        torch.rand(16, int(base_model.config.input_planes), 8, 8, generator=generator), channels_last
    )

    def run() -> None:
        with torch.no_grad():
            if bf16:
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    model(planes)
            else:
                model(planes)

    for _ in range(3):  # warmup
        run()
    started = time.time()
    for _ in range(steps):
        run()
    return (time.time() - started) / steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--infer-steps", type=int, default=50)
    args = parser.parse_args()

    flags = cpu_flags()
    print(f"CPU avx512_bf16 flag present: {'avx512_bf16' in flags}", flush=True)
    print(f"CPU amx_bf16 flag present: {'amx_bf16' in flags}", flush=True)
    print(f"torch {torch.__version__} threads={torch.get_num_threads()}", flush=True)

    model, checkpoint = load_checkpoint(args.checkpoint, device="cpu")
    print(
        f"BENCH-BF16 blocks={model.config.residual_blocks} "
        f"filters={model.config.filters} params={model.parameter_count()} "
        f"games_played={checkpoint.get('games_played')}",
        flush=True,
    )

    generator = torch.Generator().manual_seed(3)
    planes = torch.rand(64, int(model.config.input_planes), 8, 8, generator=generator)
    drift = output_drift(model, planes)

    baseline_train = None
    baseline_infer = None
    for name, bf16, channels_last in VARIANTS:
        train_s = time_train(model, bf16, channels_last, args.train_steps)
        infer_s = time_inference(model, bf16, channels_last, args.infer_steps)
        if baseline_train is None:
            baseline_train, baseline_infer = train_s, infer_s
        d = drift[name]
        print(
            f"BENCH-BF16-RESULT variant={name} "
            f"train_step_s={train_s:.3f} train_speedup={baseline_train / train_s:.2f}x "
            f"infer_batch16_s={infer_s:.3f} infer_speedup={baseline_infer / infer_s:.2f}x "
            f"argmax_agree={d['argmax_agree']:.3f} "
            f"logit_max_diff={d['logit_max_diff']:.4f} "
            f"value_max_diff={d['value_max_diff']:.4f}",
            flush=True,
        )
    print("BENCH-BF16-DONE", flush=True)


if __name__ == "__main__":
    main()
