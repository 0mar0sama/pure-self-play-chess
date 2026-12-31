#!/bin/bash
cd ~/pure-self-play-chess-run/pure-self-play-chess
PY=~/venv/bin/python
echo "GAUNTLET-START $(date -Is)"
echo "=== 1 TEMPERATURE ARENA 11000 vs 10000, 40 games, 24 sims, temp 10 plies ==="
$PY scripts/arena_generic.py --a checkpoints/grown4x64-pilot/checkpoint-011000.pt --b checkpoints/checkpoint-010000.pt --games 40 --sims 24 --opening-plies 0 --temperature-plies 10 --label temp-11000-vs-10000
echo "=== 2 RANDOM-OPENING ARENA 11000 vs 10000, 40 games, 24 sims, 8 random plies ==="
$PY scripts/arena_generic.py --a checkpoints/grown4x64-pilot/checkpoint-011000.pt --b checkpoints/checkpoint-010000.pt --games 40 --sims 24 --opening-plies 8 --temperature-plies 0 --label random-11000-vs-10000
echo "=== 3 TACTICAL SUITE 10000 vs 11000 ==="
$PY scripts/tactical_suite.py checkpoints/checkpoint-010000.pt checkpoints/grown4x64-pilot/checkpoint-011000.pt --sims 24 64 400
echo "=== 4 STOCKFISH 1320, 20 games, 400 sims, temp 10 plies ==="
$PY scripts/stockfish_elo_arena.py --checkpoint checkpoints/grown4x64-pilot/checkpoint-011000.pt --engine ~/stockfish19/stockfish/stockfish-linux-x86-64-universal --games 20 --sims 400 --uci-elo 1320 --opening-plies 0 --temperature-plies 10 --out arena-11000-stockfish.jsonl
echo "GAUNTLET-ALL-DONE $(date -Is)"
