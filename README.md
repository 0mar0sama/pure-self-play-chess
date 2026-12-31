# Pure Self-Play Chess

An AlphaZero-style chess project that learns from pure self-play from random initialization.

## Project rules

- No human games.
- No opening book.
- No Stockfish evaluations or labels.
- No supervised pretraining.
- No hand-written piece values or positional evaluation.
- Chess rules and legal-move generation are allowed.
- External engines or baselines may be used only to measure strength after training, never to teach the network.

## Current state

This is a tested skeleton, not a trained engine. It contains:

- Board encoding from the side-to-move perspective.
- AlphaZero-style 4,672-move policy encoding.
- A residual policy/value neural network.
- PUCT Monte Carlo tree search.
- Batched neural-network evaluation.
- Parallel self-play game generation.
- Replay buffer, generation training loop, metrics, and resume counters.
- Checkpoint save/load.
- Arena matches between evaluators.
- Smoke tests and a Kaggle thin-launcher notebook.

Parallel self-play advances many games together and evaluates one MCTS leaf from each active game in a single neural-network batch. Serious training still belongs on Kaggle; local runs are for correctness and small generations.

## Setup

Use Python 3.11 or 3.12 and a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Smoke test

```bash
python scripts/smoke.py
python -m unittest discover -s tests -v
```

The smoke script uses a tiny network and very few MCTS simulations. It proves the loop works; it does not produce a strong player.

## Tiny training run

```bash
python -m azchess.cli train \
  --games 8 \
  --parallel-games 8 \
  --simulations 4 \
  --train-steps 2 \
  --max-plies 40 \
  --checkpoint checkpoints/generation-0001.pt \
  --metrics checkpoints/generation-0001.json
```

## Kaggle

Use `notebooks/kaggle-thin-launcher.ipynb`. It clones a specific Git commit, installs the project, runs smoke tests, then starts training. Do not develop inside Kaggle; develop in WSL and push code to GitHub.

## Milestones

1. Correctness: legal moves, encoding, MCTS, self-play, training, checkpoint resume.
2. 1,000 self-play games and generation 1 versus generation 0.
3. 10,000 cumulative games and visible improvement.
4. 100,000 cumulative games with batched self-play.
5. 500,000 to 2,000,000 games only if generations keep earning their compute.

## Default network

- 6 residual blocks.
- 128 filters.
- 18 input planes.
- 4,672 policy outputs.
- One value output in `[-1, 1]`.

Scale to 10 blocks and 192 filters only after throughput and Elo measurements justify it.

## Results at 100,000 self-play games

Trained on a laptop CPU (i7-1165G7, WSL) with a 4x64 residual network,
Rust MCTS/self-play hybrid (shakmaty) + PyTorch training.

Gauntlet vs earlier checkpoints of itself:
- vs 78,200: 85.0% (W59 D18 L3)
- vs 72,800: 78.1%
- vs 64,400: 82.5% (undefeated)
- vs 59,400: 71.9% (undefeated)
- vs 52,900: 72.5% (undefeated)

External measurement (never used for training):
- Tactical test: 10/12 at 400 simulations
- vs Stockfish 1320: 4.0/20
- Estimated strength roughly 950-1100 Elo (estimate, not a rating)

Known flaw: as White it plays h4 in ~85% of games. Pure self-play
never punished it enough to unlearn it. Training continued past
100,000 (103,000+ games).

Checkpoints are not stored in git. Milestone weights are published
separately (Hugging Face / releases).
