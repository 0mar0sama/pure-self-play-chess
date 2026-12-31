#!/bin/bash
cd ~/pure-self-play-chess-run/pure-self-play-chess
export PYTHONPATH=src
PY=~/venv/bin/python
A=checkpoints/grown4x64-fixed-v2/checkpoint-064400.pt
# opponents 59400/052900 predate EMA (no ema_state_dict): A=ema B=raw is the only honest reading
echo "=== ARENA vs59400 A-EMA B-raw 80g64 $(date)"
$PY scripts/arena_generic.py --a $A --b checkpoints/grown4x64-fixed-v2/checkpoint-059400.pt --games 80 --sims 64 --temperature-plies 10 --weights-a ema --weights-b raw --label arena64400-vs59400-ema
echo "=== ARENA vs052900 A-EMA B-raw 80g64 $(date)"
$PY scripts/arena_generic.py --a $A --b checkpoints/grown4x64-pilot/checkpoint-052900.pt --games 80 --sims 64 --temperature-plies 10 --weights-a ema --weights-b raw --label arena64400-vs052900-ema
echo "=== ARENA vs59400 RAW 40g64 $(date)"
$PY scripts/arena_generic.py --a $A --b checkpoints/grown4x64-fixed-v2/checkpoint-059400.pt --games 40 --sims 64 --temperature-plies 10 --weights raw --label arena64400-vs59400-raw
echo "=== TACTICAL 64400 both $(date)"
$PY scripts/tactical_suite.py $A --sims 24 64 400 --weights both --json arena-64400-tactical-64400.json
echo "=== TACTICAL 59400 raw $(date)"
$PY scripts/tactical_suite.py checkpoints/grown4x64-fixed-v2/checkpoint-059400.pt --sims 24 64 400 --weights raw --json arena-64400-tactical-59400.json
echo "=== STOCKFISH 1320 20g400 EMA $(date)"
$PY scripts/stockfish_elo_arena.py --checkpoint $A --engine ~/stockfish19/stockfish/stockfish-linux-x86-64-universal --games 20 --sims 400 --uci-elo 1320 --temperature-plies 10 --weights ema --out arena-64400-stockfish.jsonl --overwrite
echo "ARENA-64400-ALL-DONE $(date)"
