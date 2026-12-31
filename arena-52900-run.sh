#!/bin/bash
cd ~/pure-self-play-chess-run/pure-self-play-chess
export PYTHONPATH=src
echo "ARENA-52900-START $(date)"
~/venv/bin/python scripts/arena_generic.py --a checkpoints/grown4x64-pilot/checkpoint-052900.pt --b checkpoints/grown4x64-pilot/checkpoint-022300.pt --games 40 --sims 24 --opening-plies 0 --temperature-plies 10 --label temp-52900-vs-22300 && \
~/venv/bin/python scripts/tactical_suite.py checkpoints/grown4x64-pilot/checkpoint-052900.pt checkpoints/grown4x64-pilot/checkpoint-022300.pt --sims 24 64 400 && \
~/venv/bin/python scripts/stockfish_elo_arena.py --checkpoint checkpoints/grown4x64-pilot/checkpoint-052900.pt --engine ~/stockfish19/stockfish/stockfish-linux-x86-64-universal --games 20 --sims 400 --uci-elo 1320 --opening-plies 0 --temperature-plies 10 --out arena-52900-stockfish.jsonl && \
echo "ARENA-52900-ALL-DONE $(date)"
