#!/bin/bash
cd ~/pure-self-play-chess-run/pure-self-play-chess || exit 1
PY=~/venv/bin/python
SF=~/stockfish19/stockfish/stockfish-linux-x86-64-universal
echo "GAUNTLET-START $(date) ckpt4000 protocol: 20 games, alternating colors, 24 sims/move, 8 random opening plies"
echo "=== MATCH 1/7 ckpt4000 vs gen1 ==="
$PY -u arena4000_vs.py checkpoints/generation-0001.pt gen1
echo "=== MATCH 2/7 ckpt4000 vs ckpt1400 ==="
$PY -u arena4000_vs.py checkpoints/checkpoint-001400.pt ckpt1400
echo "=== MATCH 3/7 ckpt4000 vs ckpt1600 ==="
$PY -u arena4000_vs.py checkpoints/checkpoint-001600.pt ckpt1600
echo "=== MATCH 4/7 ckpt4000 vs ckpt2400 ==="
$PY -u arena4000_vs.py checkpoints/checkpoint-002400.pt ckpt2400
echo "=== MATCH 5/7 ckpt4000 vs Stockfish UCI_Elo 1320 ==="
$PY -u scripts/stockfish_elo_arena.py --checkpoint checkpoints/checkpoint-004000.pt --engine $SF --games 20 --sims 24 --uci-elo 1320 --opening-plies 8 --out stockfish-elo-results-4000.jsonl
echo "=== MATCH 6/7 ckpt4000 vs Stockfish Skill 0 + 30% random ==="
$PY -u scripts/stockfish_elo_arena.py --checkpoint checkpoints/checkpoint-004000.pt --engine $SF --games 20 --sims 24 --skill 0 --random-move-prob 0.3 --opening-plies 8 --out stockfish-elo-results-4000.jsonl
echo "=== MATCH 7/7 ckpt4000 vs Stockfish Skill 0 + 50% random ==="
$PY -u scripts/stockfish_elo_arena.py --checkpoint checkpoints/checkpoint-004000.pt --engine $SF --games 20 --sims 24 --skill 0 --random-move-prob 0.5 --opening-plies 8 --out stockfish-elo-results-4000.jsonl
echo "GAUNTLET-DONE $(date)"
