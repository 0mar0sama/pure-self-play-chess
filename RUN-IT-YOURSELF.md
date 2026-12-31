# Run it yourself — pure self-play chess, checkpoint 1400

Latest checkpoint: `checkpoints/checkpoint-001400.pt` (1400 games, metrics in the .json beside it).
Network: 2 residual blocks, 32 filters. Do not change --blocks/--filters or the checkpoint won't load.

## Needed
- Python 3.11+ (your WSL 3.12.3 is perfect)
- Packages: chess, numpy, torch (see requirements.txt)
- GPU optional. Your laptop Iris Xe = CPU training (slow). Colab/Kaggle T4 = fast.
- Venv only (your rule): pip refuses outside a venv on your machine, by design.

## Setup (WSL)
```bash
cd pure-self-play-chess
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m pytest tests -q   # expect 11 passed (needs: pip install pytest)
```

## Continue training — fixed v4 settings, one 25-game chunk (1400 -> 1425)
```bash
PYTHONPATH=src python -m azchess.cli train \
  --games 25 --parallel-games 25 --simulations 64 \
  --train-steps 200 --batch-size 512 --max-plies 256 \
  --temperature 1.0 --temperature-plies 30 \
  --dirichlet-alpha 0.3 --dirichlet-fraction 0.25 \
  --learning-rate 0.001 --random-opening-plies 8 \
  --draw-contempt 0.1 --blocks 2 --filters 32 \
  --resume checkpoints/checkpoint-001400.pt \
  --checkpoint checkpoints/checkpoint-001425.pt \
  --metrics checkpoints/checkpoint-001425.json
```
Repeat per chunk: resume 1425 -> save 1450, etc. Each chunk on Colab T4 took ~5-7 min at old settings; v4 (200 train steps) is heavier. On laptop CPU expect much slower — try --simulations 16 for a smoke run first.

IMPORTANT LIMIT: the CLI starts a fresh replay buffer every run. The 200k persistent replay only exists inside the Colab v4 notebook (pure-self-play-chess-colab-v4.ipynb, included), which loops chunks in one process. For real v4 training, upload that notebook + checkpoint-001400.pt to Colab (second account) / Kaggle. CLI chunks still train, just without cross-chunk replay.

## Colab second account
1. Upload pure-self-play-chess-colab-v4.ipynb to Colab, Runtime -> T4 GPU.
2. Notebook expects checkpoint-001400.pt in Google Drive (path inside notebook) — upload it to that account's Drive first, or edit the path cell.
3. Run all. It saves a checkpoint every 25 games to Drive. Download each one immediately.
