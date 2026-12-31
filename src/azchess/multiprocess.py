"""Multiprocessing self-play.

Splits a chunk of self-play games across worker processes. Each worker
holds its own copy of the network (weights are a snapshot taken at chunk
start, exactly like single-process self-play) and plays its share of games
with the existing batched ParallelSelfPlay. Training stays in the main
process; only finished games (training examples) come back.

SelfPlayWorkerPool keeps workers alive across chunks (avoiding repeated
process spawn + PyTorch import); fresh weights are broadcast each chunk
and workers reload only when the version changes.

This exists because single-process self-play is bound by Python/MCTS
bookkeeping under the GIL: one process leaves most CPU cores idle.
"""

from __future__ import annotations

import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor
from queue import Empty

import torch

from .config import Config
from .mcts import NeuralEvaluator
from .model import PolicyValueNetwork
from .parallel import ParallelSelfPlay
from .progress import progress_bar
from .self_play import SelfPlayGame

_WORKER_MODEL: PolicyValueNetwork | None = None
_WORKER_EVALUATOR: NeuralEvaluator | None = None
_WORKER_CONFIG: Config | None = None
_WORKER_QUEUE = None
_WORKER_VERSION: int | None = None


def _init_worker(config_dict: dict, progress_queue=None) -> None:
    global _WORKER_MODEL, _WORKER_EVALUATOR, _WORKER_CONFIG, _WORKER_QUEUE
    _WORKER_QUEUE = progress_queue
    # One thread per worker: parallelism comes from processes, and letting
    # every worker spawn its own thread pool would oversubscribe the CPU.
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    config = Config(**config_dict)
    model = PolicyValueNetwork(config)
    model.eval()
    _WORKER_CONFIG = config
    _WORKER_MODEL = model
    _WORKER_EVALUATOR = NeuralEvaluator(model, device="cpu")


def _play_chunk(task: tuple) -> list[SelfPlayGame]:
    global _WORKER_VERSION
    worker_index, games, parallel_games, seed, version, state_dict = task
    assert _WORKER_MODEL is not None and _WORKER_EVALUATOR is not None
    assert _WORKER_CONFIG is not None
    if version != _WORKER_VERSION:
        _WORKER_MODEL.load_state_dict(state_dict)
        _WORKER_MODEL.eval()
        _WORKER_VERSION = version

    def report(finished: int, _batch_size: int) -> None:
        if _WORKER_QUEUE is not None:
            try:
                _WORKER_QUEUE.put_nowait((worker_index, finished))
            except Exception:
                pass

    self_play = ParallelSelfPlay(
        _WORKER_EVALUATOR,
        _WORKER_CONFIG,
        rng=random.Random(seed),
        show_progress=False,
        progress_callback=report,
    )
    return self_play.play_games(games, parallel_games)


def split_games(games: int, workers: int) -> list[int]:
    """Split `games` into `workers` near-equal shares (no empty shares)."""
    workers = max(1, min(workers, games)) if games > 0 else 1
    base, extra = divmod(games, workers)
    return [base + 1 if i < extra else base for i in range(workers)]


def plan_tasks(
    games: int, workers: int, parallel_games: int
) -> list[tuple[int, int]]:
    """Dynamic task plan: (games_in_task, parallel_slots) per task.

    1.5x as many tasks as workers go into the pool queue, so a worker
    that drew short games picks up another task instead of idling while
    the slowest fixed share decides the chunk time (work-stealing).
    Task size stays large enough for a healthy inference batch
    (100 games / 6 workers -> 9 tasks of 11-12 games, 7-8 slots).
    Parallel slots are ~2/3 of the task size so continuous refill inside
    the task keeps the inference batch full; slots never exceed the
    per-worker share of `parallel_games`.
    """
    if games <= 0:
        return []
    workers = max(1, workers)
    # Laptop tuning 2026-12-21: 9 tasks x 7-8 slots gave no gain vs
    # 6 fixed shares (335s vs 317-338s); smaller inference batch ate
    # lazy-node/encoding gains. One task per worker, full-width slots,
    # continuous refill keeps batch full until task end.
    task_count = min(games, workers)
    per_worker_parallel = max(1, -(-parallel_games // workers))
    plan = []
    for task_games in split_games(games, task_count):
        slots = min(per_worker_parallel, task_games)
        plan.append((task_games, slots))
    return plan


class SelfPlayWorkerPool:
    """Persistent worker pool: spawn once, broadcast weights per chunk."""

    def __init__(self, config: Config, workers: int, show_progress: bool = True):
        self.config = config
        self.workers = max(1, workers)
        self.show_progress = show_progress
        self._version = 0
        context = mp.get_context("spawn")
        self._queue = context.Queue() if show_progress else None
        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(config.to_dict(), self._queue),
        )

    def __enter__(self) -> "SelfPlayWorkerPool":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)

    def play_games(
        self,
        model: PolicyValueNetwork,
        *,
        games: int,
        parallel_games: int,
        rng: random.Random | None = None,
    ) -> list[SelfPlayGame]:
        if games <= 0:
            return []
        rng = rng or random.Random()
        plan = plan_tasks(games, self.workers, parallel_games)
        self._version += 1
        state_dict = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        tasks = [
            (
                index,
                task_games,
                slots,
                rng.randrange(2**31),
                self._version,
                state_dict,
            )
            for index, (task_games, slots) in enumerate(plan)
        ]
        completed: list[SelfPlayGame] = []
        bar = progress_bar(
            games,
            desc=(
                f"Self-play {games} games x {self.config.simulations} sims "
                f"({self.workers} workers, {len(plan)} tasks)"
            ),
            unit="game",
            enabled=self.show_progress,
        )
        try:
            futures = [self._pool.submit(_play_chunk, task) for task in tasks]
            finished_by_task = [0] * len(tasks)
            shown_finished = 0
            pending = set(futures)
            while pending:
                if self._queue is not None:
                    try:
                        while True:
                            task_index, finished = self._queue.get(timeout=0.2)
                            finished_by_task[task_index] = max(
                                finished_by_task[task_index], finished
                            )
                            total_finished = sum(finished_by_task)
                            if total_finished > shown_finished:
                                bar.update(total_finished - shown_finished)
                                shown_finished = total_finished
                    except Empty:
                        pass
                done = {future for future in pending if future.done()}
                for future in done:
                    completed.extend(future.result())
                pending -= done
            if shown_finished < games:
                bar.update(games - shown_finished)
        finally:
            bar.close()
        return completed


def play_games_multiprocess(
    model: PolicyValueNetwork,
    config: Config,
    *,
    games: int,
    parallel_games: int,
    workers: int,
    rng: random.Random | None = None,
    show_progress: bool = True,
) -> list[SelfPlayGame]:
    """One-shot multiprocessing self-play (spawns and closes a pool)."""
    with SelfPlayWorkerPool(config, workers, show_progress=show_progress) as pool:
        return pool.play_games(
            model, games=games, parallel_games=parallel_games, rng=rng
        )
