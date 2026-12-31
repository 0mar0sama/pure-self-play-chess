# Rust engine prototype

Parallel branch, built 2026-12-21 while Python training runs overnight.
Laptop untouched, nothing synced. Pure AlphaZero recipe unchanged:
Stockfish never teaches, no prior floor, no opening book/random plies,
no draw contempt.

## What works

- Board/movegen: **shakmaty 0.30.3**. `encode_board` 18 planes and
  4672 move indices byte/exact-match Python (72 vectors).
- **Move order matches python-chess** `generate_legal_moves`
  (`legal_moves_python_order`), including in-check evasions order.
  Matters for PUCT/argmax tie-breaking and Dirichlet index assignment.
  Proven on 139 positions (random + castling/promotion/ep/check FENs).
- **MCTS** (`src/lib.rs` mcts module): PUCT c=1.5, lazy children,
  Dirichlet alpha 0.3 fraction 0.25 at root (reset to base priors +
  fresh noise on tree reuse), tree reuse of the played child's subtree.
- **History/terminals** (`src/history.rs`): threefold/fivefold with
  python-chess transposition keys (ep square only if a legal ep capture
  exists) and irreversible-move segment truncation; fifty/seventyfive;
  mate/stalemate/insufficient material. Game outcome replicates
  `board.outcome(claim_draw=True)` order and claim semantics exactly
  (see Flags). Proven vs Python on 139 positions + 8 game sequences.
- **Self-play** (`src/selfplay.rs`): mirrors
  `azchess.parallel.ParallelSelfPlay` — continuous refill, one leaf per
  active game per simulation round, pending leaves evaluated together,
  64 sims/move, temperature 1.0 sampling for ply < 30 then argmax,
  resignation root value < -0.9 for 5 own moves at ply >= 40 (checked
  before recording that ply's example), max 256 plies, opening_plies=0,
  contempt=0. Examples carry all legal moves with visit probabilities.
- **Replay output** (`src/replay.rs`): writes the exact Python replay
  `.npz` fields (`planes_u8`, `offsets`, `policy_indices`,
  `policy_probabilities`, `players`, `results`, `capacity`);
  verified `ReplayBuffer.load` + `sample_sparse` read it unchanged.
- **Evaluator** (`src/evaluator.rs`): tract-onnx 0.23, one fixed-shape
  runnable+state cached per batch size (~15 ms compile per size).
  `EvalMode::Batched` = one tract batch for pending leaves;
  `EvalMode::Serial` = batch-1 runs for the same pending leaves.
  Same math/recipe either way; pick per machine by measurement.

## Equivalence (checkpoint-012300, this VM)

- Priors/value, Rust tract vs PyTorch, 65 random positions, 1998 legal
  priors: **max prior diff 1.2e-6, mean 6.1e-8, max value diff
  3.1e-6**. Batched vs serial tract: max diff 6.3e-7.
- Same-seed self-play, batched vs serial mode: identical games
  (54,268 evals, same plies/terminations over 8 games).
- Encoding/move indices/move order/outcomes: exact (see above).
- Distribution sanity (8 games each, small sample): Rust avg 107
  plies, 5/8 decisive; Python avg 105 plies, 3/8 decisive.

    cargo test --release   # 22 passed (17 unit + 5 integration)

Tests cover: encoding/move-index vectors, move order + outcomes vs
Python fixtures, game-history repetition/claim rules, threefold,
fifty-move claim, resignation streak, temperature vs argmax,
Dirichlet/gamma statistics, batched-vs-serial and Rust-vs-PyTorch
priors/value, replay npz structure, mate-in-1 search.

Fixture generators: `scripts/gen_rust_vectors.py`,
`scripts/gen_rust_order_vectors.py`, `scripts/gen_rust_eval_vectors.py`
(note: FENs must use `en_passant="fen"` or the raw ep plane differs).

## Benchmarks (Muse VM only — NOT laptop numbers)

VM: AMD EPYC, 4 vCPU visible but ~1.5 CPU quota, shared/noisy.
Model: checkpoint-012300 (4 blocks x 64 filters), model-012300.onnx.
Best of 3 rounds, 6144 positions per batch size, input copy included.

### tract inference, single-thread executor

| batch | ms/batch | ms/pos | pos/s |
|---:|---:|---:|---:|
| 1 | 0.62 | 0.62 | 1602 |
| 8 | 13.2 | 1.65 | 608 |
| 16 | 21.7 | 1.36 | 736 |
| 32 | 46.3 | 1.45 | 691 |
| 64 | 88.2 | 1.38 | 725 |

First run of the same bench gave batch 16/32/64 at 1.23/1.19/1.27
ms/pos (VM noise); batch 1 was 0.63 both runs. Either way **tract
batching is ~2x slower per position than batch 1 on this VM** — a
dead end here. tract `multithread-mm` executor (2 or 4 threads,
`TRACT_THREADS` in examples/batch_bench.rs) gave no meaningful gain
(batch 32: 1.33-1.37 ms/pos; batch 1 unchanged), but the VM CPU quota
may hide scaling that a real 4-core laptop would show.

PyTorch same VM, 1 thread, channels_last: batch 1 = 1.30 ms/pos,
batch 17 = 0.40 ms/pos, batch 32 = 0.43 ms/pos. So torch batched
inference beats tract per position; Rust wins on MCTS overhead
(encode 0.32 us vs 19.8 us, legal move indices 0.52 us vs 64.6 us).

### Self-play, 8 games, 17 slots, 64 sims, seed 1, 1 worker

| engine | elapsed | games/s | examples/s | evals/s |
|---|---:|---:|---:|---:|
| Rust serial (batch-1 evals) | 37.2 s | 0.215 | 23.1 | 1458 |
| Rust batched (avg batch 4.9) | 60.3 s | 0.133 | 14.2 | 900 |
| Python ParallelSelfPlay, torch 1 thread | 60.6 s | 0.132 | 13.8 | — |

Rust serial ≈ **1.6x Python** per worker on this VM despite slower
per-position inference, because Python MCTS/bookkeeping dominates.
2 Rust workers: 2070 evals/s (1.42x, capped by the ~1.5 CPU quota);
worker scaling on the laptop is unmeasured.

Run it: `cargo run --release --example selfplay -- --games 8
--parallel 17 --workers 1 --mode serial --out games.npz`
Python comparison: `scripts/bench_python_selfplay_vm.py 8 17`.

## Flags / deviations (none silent)

1. **RNG stream differs from Python** (xoshiro256** + Marsaglia-Tsang
   gamma vs `random.Random` + numpy Dirichlet). Distributions are
   identical; individual games will differ. Not a recipe change.
2. **Claim-draw quirks replicated, not "fixed"**: python-chess
   `outcome(claim_draw=True)` ends the game when threefold is
   *claimable* (a legal move would reach a twice-seen position — one
   ply before the third occurrence is played) and when fifty-move is
   claimable at halfmove 99. Rust matches Python exactly. If Omar
   wants standard "third occurrence played" semantics, that is a
   recipe change to decide explicitly, applied to both engines.
3. Serial eval mode evaluates pending leaves one by one instead of in
   one batch. Identical math (verified identical games); only the
   inference batching differs, because tract batching is slower here.
4. Float32 summation order in softmax/backup differs from numpy in
   last-bit rounding only (diffs ~1e-6, measured above).

## Blockers / next steps

- `ort` (ONNX Runtime) still blocked: prebuilt binary download from
  cdn.pyke.io returns HTTP 403 in this environment. On the laptop it
  may work and could beat tract; untested.
- tract compile is slow (~8-10 min for the dependency tree on this
  VM; adding the `tract-linalg` multithread-mm feature forced a full
  recompile). One-time cost per machine.
- **Next step (needs Omar's go-ahead, laptop currently training):**
  benchmark one 100-game chunk shape on the laptop — Rust serial,
  6 workers x 17 slots, vs Python's 297 s chunk — plus tract batched
  and multithread-executor variants, since laptop cores/AVX-512 may
  change the batching verdict. Switch only if clearly faster and
  equivalence holds. Also decide then: keep tract, try `ort` on the
  laptop, or hand-roll inference.
- Not yet built: UCI wrapper in Rust, arena mode, training-side
  integration (replay npz is ready), checkpoint ONNX export automation
  per chunk (`scripts/export_onnx.py` exists, manual).

## Checkpoint-013000 verification (2026-12-21 evening)

- `model-013000.onnx` exported from checkpoint-013000, ONNX vs PyTorch:
  policy max diff 9.5e-6, value 2.1e-6, argmax 100% (32 positions).
- Eval vectors regenerated for 013000 (65 positions); cargo test
  --release: 22 passed.
- tract batch (1 thread): batch1 0.640, batch8 1.065, batch17 1.320,
  batch64 1.238, batch102 1.258 ms/pos. Multithread executor: no gain
  on this VM. PyTorch 1 thread: batch17 0.409 ms/pos. ONNX Runtime
  (Python, measurement only): batch17 0.360 ms/pos.
- Self-play 8 games 1 worker: Rust serial 39.9 s, Rust batched 68.0 s,
  Python 66.6 s. Rust serial 1.67x Python per worker here.
- Self-play 100 games, 4 workers, serial: 360.5 s, 30.8 examples/s,
  1948 evals/s, avg 110.9 plies, decisive 43/100, threefold 51.
  VM CPU quota ~1.5 cores, so worker scaling is capped here; laptop
  6-worker chunk is the real test.
- Round-trip: 11,088 Rust examples -> scripts/load_rust_replay.py ->
  ReplayBuffer -> one train_step on checkpoint-013000 OK
  (loss 3.246).

## Training loop (2026-12-21, Omar approved train to 22,300)

`scripts/train_loop_rust.py`: per chunk export ONNX -> Rust selfplay
100 games/64 sims/serial/6 workers x 17 slots/seed=games_played ->
merge into replay cap 200k -> 200 train steps batch 512 LR 0.0005 ->
atomic checkpoint pt/json + replay. One-line `\r` Self-play bar
(games done/total, elapsed<ETA, throttled, final newline; `--no-progress`
disables) + tqdm Training bar. Resume-safe: highest checkpoint in dir
picked up, done chunks skipped. Bench npz reuse only via explicit
`--use-bench-npz` + `--bench-stats-json` (first chunk); default fresh.
Laptop launch (repo root, Odoo stopped + AC by launcher):
`setsid nohup .venv/bin/python scripts/train_loop_rust.py --resume checkpoints/grown4x64-pilot/checkpoint-013000.pt --target-games 22300 > train-rust-13000-22300.log 2>&1 < /dev/null &`
Watch: `tail -f ~/pure-self-play-chess-run/pure-self-play-chess/train-rust-13000-22300.log`
Requires `onnx` package in laptop venv for torch.onnx.export each chunk.

## Forced playouts + ort (2026-12-22, Omar approved test chunk)

**Forced playouts** (`src/selfplay.rs`, opt-in `--forced-playouts`,
default OFF; old recipe path unchanged): KataGo-style forced root
exploration adapted to 64 sims. Textbook KataGo quota
`sqrt(k*P*N)`, k=2, at the observed mate prior P=1e-6 and N=64 is
0.011 visits — it would never force the mate move. Even after
Dirichlet(0.3, fraction 0.25) noise, measured over 200k draws the
quota reaches 1 only ~41% (16 legal moves) / ~27% (35 moves) of the
time. Adaptation: up to `forced_budget=24` (37.5% of 64 sims) of the
first simulations are forced, one visit each, to root moves with zero
carried visits (tree reuse counts as explored), in uniformly random
order — ranking by prior would systematically exclude the low-prior
moves this exists to explore, and no chess knowledge is used.
Remaining sims are normal PUCT, which exploits discoveries (a forced
mate backs up Q=+1). **Policy-target pruning:** forced visits made
this search are subtracted from child visit counts (floor 0) before
forming the policy target and move choice; only PUCT visits beyond
the forced one earn target mass. Degenerate all-forced case falls
back to raw visits. Tests: mate-in-1 `6k1/5ppp/8/8/8/8/8/R6K w`
with Ra8# prior 1e-6 and no Dirichlet noise — plain 64-sim PUCT
visits it 0 times; forced search visits it, PUCT exploits it, and it
is argmax of the pruned target. Pruning and plan unit tests included.

**ort** (`src/evaluator.rs`, cargo feature `ort`, `--evaluator ort`):
ONNX Runtime via the `ort` crate (=2.0.0-rc.15), same ONNX model and
math as tract, one session per worker, intra-op threads=1.
`examples/eval_compare.rs` measures ort-vs-tract prior/value diffs,
argmax agreement, and batch-1/17 timing. Build:
`cargo build --release --features ort --example selfplay --example eval_compare`.
ort downloads prebuilt binaries from cdn.pyke.io — HTTP 403 on the
Muse VM (verified 2026-12-22), so equivalence/timing must be measured
on Omar's laptop; do not claim ort speed without that benchmark.
Tract remains the default/fallback evaluator.

Train loop flags: `scripts/train_loop_rust.py --forced-playouts
--forced-budget 24 --evaluator ort --mode batched|serial`
(defaults off/tract/serial = previous recipe exactly). Metrics JSON
records forced/evaluator/mode/lr/simulations per chunk.
