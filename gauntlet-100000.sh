#!/bin/bash
cd ~/pure-self-play-chess-run/pure-self-play-chess || exit 1
PY=~/venv/bin/python
A=checkpoints/grown4x64-fixed-v6/checkpoint-100000.pt
echo "GAUNTLET100K-START $(date) latest=$A"
run_arena () {
  label=$1; b=$2; wb=$3; wa=${4:-ema}
  echo "=== ARENA $label 80g/64 wa=$wa wb=$wb $(date) ==="
  $PY scripts/arena_generic.py --a "$A" --b "$b" --games 80 --sims 64 --temperature-plies 10 --seed 20261221 --label "$label" --weights-a "$wa" --weights-b "$wb" --out "arena-$label.jsonl"
  echo "=== DONE $label rc=$? $(date) ==="
}
run_arena 100000ema-vs-78200 checkpoints/grown4x64-fixed-v5/checkpoint-078200.pt ema
run_arena 100000ema-vs-72800 checkpoints/grown4x64-fixed-v4/checkpoint-072800.pt ema
run_arena 100000ema-vs-64400 checkpoints/grown4x64-fixed-v2/checkpoint-064400.pt ema
run_arena 100000ema-vs-59400raw checkpoints/grown4x64-fixed-v2/checkpoint-059400.pt raw
run_arena 100000ema-vs-52900raw checkpoints/grown4x64-pilot/checkpoint-052900.pt raw
run_arena 100000raw-vs-78200 checkpoints/grown4x64-fixed-v5/checkpoint-078200.pt ema raw
echo "=== TACTICAL EMA+RAW 100000 $(date) ==="
$PY scripts/tactical_suite.py "$A" --sims 24 64 400 --weights both --json tactical-100000.json
echo "=== TOPMOVES BOTH COLORS $(date) ==="
$PY - <<'PYEOF'
import sys, chess
sys.path.insert(0, "src")
from azchess.mcts import NeuralEvaluator
from azchess.train import load_checkpoint, select_weights
for w in ("ema","raw"):
    model, meta = load_checkpoint("checkpoints/grown4x64-fixed-v6/checkpoint-100000.pt", device="cpu")
    actual = select_weights(model, meta, w); model.eval()
    ev = NeuralEvaluator(model, device="cpu")
    for name, moves in [("start (White)",[]),("after 1.e4 (Black)",["e4"]),("after 1.d4 (Black)",["d4"]),("after 1.h4 (Black)",["h4"]),("after 1.c3 (Black)",["c3"])]:
        b = chess.Board()
        for m in moves: b.push_san(m)
        priors, value = ev.evaluate(b)
        ranked = sorted(priors.items(), key=lambda kv:-kv[1])[:10]
        print(f"TOPMOVES weights={actual} {name} value={value:+.3f} " + ", ".join(f"{b.san(m)} {p:.1%}" for m,p in ranked), flush=True)
PYEOF
echo "=== STOCKFISH 1320 20g/400 $(date) ==="
$PY scripts/stockfish_elo_arena.py --checkpoint "$A" --engine ~/stockfish19/stockfish/stockfish-linux-x86-64-universal --games 20 --sims 400 --uci-elo 1320 --temperature-plies 10 --seed 20261221 --weights ema --out arena-100000-stockfish.jsonl --overwrite
echo "GAUNTLET100K-DONE $(date)"
