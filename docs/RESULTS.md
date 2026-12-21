# Results

Measured results for the pure self-play chess engine. Everything here was
actually run and recorded; estimates are labelled as estimates. Last updated
2026-12-21, after the 4,000-game checkpoint completed its arena/Stockfish
gauntlet.

## Arena protocol

- 20 games per match, alternating colors
- 24 MCTS simulations per move for both sides
- 8 random opening plies for diversity, then greedy move selection
- Baseline "generation 1" = the network after its first 100 self-play games

20 games is a small sample (±~11% at 95% confidence near 50%), so single
results are indicative, not definitive. The trend across checkpoints and the
head-to-head matches are the real signal.

## Arena vs. generation 1

| Checkpoint (self-play games) | W | D | L | Score |
|---|---|---|---|---|
| 1,200 | 0 | 19 | 1 | 47.5% |
| 1,400 | 0 | 20 | 0 | 50.0% |
| 1,600 | 1 | 19 | 0 | 52.5% |
| 2,400 | 4 | 15 | 1 | 57.5% |
| 4,000 | 10 | 10 | 0 | 75.0% |

Notes:

- The 1,600-game checkpoint scored the engine's **first arena win** — a
  12-ply checkmate as Black in game 4 of that match.
- The 2,400-game checkpoint's wins came at 227, 135, 232, and 58 plies; its
  single loss was a 34-ply game. Long wins + short losses is the classic
  signature of a still-weak engine that is learning to convert advantages
  but still blunders.
- The 4,000-game checkpoint went **undefeated with 10 wins** against
  generation 1, winning as both White and Black with mates in 46-105 plies.
  The 2,400 to 4,000 jump (+17.5 points) is larger than all previous jumps
  combined - consistent with the persistent 200k-position replay buffer
  maturing during that segment.

## Head-to-head arenas

| Match | W | D | L | Score |
|---|---|---|---|---|
| 1,600 vs. 1,400 | 0 | 20 | 0 | 50.0% |
| 2,400 vs. 1,600 | 3 | 16 | 1 | 55.0% |
| 4,000 vs. 1,400 | 8 | 11 | 1 | 67.5% |
| 4,000 vs. 1,600 | 6 | 14 | 0 | 65.0% |
| 4,000 vs. 2,400 | 5 | 14 | 1 | 60.0% |

The 1,400 → 1,600 step showed no measurable separation; the 1,600 → 2,400
step (trained with the current v4 recipe throughout) shows clear separation,
with wins at 80, 137, and 199 plies. The 4,000-game checkpoint separates
clearly from every ancestor: across the four self-play arena matches it
scored 29 wins, 49 draws, and only 2 losses in 80 games. Its single loss
to the 1,400 checkpoint was a 16-ply game (random opening into a trap);
its wins against 2,400 included mates in 39, 45, and 56 plies.

## Stockfish measurement

Stockfish 19, 20 games per rung, alternating colors, 8 random opening plies,
engine at 24 MCTS simulations/move. Stockfish is used only as a measuring
instrument - it never teaches the network.

| Opponent configuration | 2,400 games (W-D-L, score) | 4,000 games (W-D-L, score) |
|---|---|---|
| UCI_LimitStrength, UCI_Elo 1320 (Stockfish's floor) | 0-0-20, 0% | 0-0-20, 0% |
| Skill Level 0 + 30% random moves | 0-0-20, 0% | 0-3-17, 7.5% |
| Skill Level 0 + 50% random moves | 1-6-13, 20% | 3-9-8, 37.5% |

At 2,400 games the single win against the 50%-random rung took 21 plies.
At 4,000 games the engine took its **first-ever points at the 30%-random
rung** (three draws) and nearly doubled its score at the 50%-random rung
(20% to 37.5%, three wins). Based on these rungs, strength is **estimated
at roughly 400-600 Elo at 2,400 games and 650-800 Elo at 4,000 games**
(estimates only - there is no direct calibration below Stockfish's 1320
floor, and the random-move rungs are uncalibrated).

## Training metrics (laptop v4 run)

Current recipe ("v4"): 25 self-play games per chunk (25 parallel), 64 MCTS
simulations/move, 200 training steps per chunk, batch 512, temperature 1.0
for 30 plies, Dirichlet α = 0.3 / fraction 0.25, learning rate 0.001,
8 random opening plies, draw contempt 0.1, persistent replay buffer within
each run, network 2 residual blocks × 32 filters (61,854 parameters).

Chunk metrics averaged over each training segment (from the per-checkpoint
metrics JSON files; one checkpoint every 25 games):

| Segment (games) | Chunks | Avg loss | Avg value loss | Avg decisive games | Avg chunk time |
|---|---|---|---|---|---|
| 1,425–1,600 | 8 | 2.928 | 0.013 | 26.5% | 267 s |
| 1,625–2,400 | 32 | 2.881 | 0.042 | 34.8% | 270 s |
| 2,425–3,275 | 35 | 2.843 | 0.066 | 44.1% | 272 s |
| 2,425–4,000 | 64 | 2.906 | 0.093 | 41.5% | 272 s |

Reading the trend:

- **Loss is falling slowly** (2.93 → 2.84) — the policy head is getting
  better at predicting MCTS-improved move distributions.
- **Decisive rate is climbing** (26.5% → 44.1%) — self-play games increasingly
  end with a winner instead of a draw. This is the healthy opposite of the
  draw collapse that killed the first training branch (decisive rate fell
  from 23% to 0% there).
- **Value loss rising alongside decisive rate is expected**: predicting
  +1/−1 outcomes is harder than predicting draws, so the value head's job
  gets harder exactly when the chess gets more meaningful.
- A single chunk's decisive rate is noisy (25 games); individual chunks in
  the current segment ranged from 20% to 68%.

## What is not claimed

- No Elo rating beyond the labelled estimates (400-600 at 2,400 games,
  650-800 at 4,000 games).
- No comparison to AlphaZero/Leela strength — this is a small-network,
  laptop-scale reproduction of the *method*, at roughly 1/300,000 of
  AlphaZero's self-play volume so far.
- Arena scores are 20-game samples; treat them as trend indicators.
