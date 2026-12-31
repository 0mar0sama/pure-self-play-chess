"""UCI wrapper so a chess GUI (en Croissant, Lucas Chess, Arena...) can
play against a pure self-play checkpoint.

Protocol: uci / isready / ucinewgame / position / go / setoption / stop / quit.
Strength is controlled by MCTS simulations per move (default 400).
Weights: EMA when the checkpoint carries ``ema_state_dict`` (the net
that generates self-play data), else raw -- never a prior floor;
``--weights ema|raw`` overrides, and the weights actually used are
reported in an ``info string`` on ``uci`` and after every load.
Default checkpoint is the newest ``checkpoint-NNNNNN.pt`` in the
fixed-v6 branch dir, else fixed-v5, else fixed-v4, else fixed-v2
(the old default
path did not exist).  A search exception still emits a legal
``bestmove`` fallback instead of hanging the GUI.  ``go infinite``
/ ``go ponder`` search until ``stop`` / ``ponderhit`` / ``quit`` and
never emit an unprompted bestmove.
Simulations are always a cap: clock-based `go` limits can only make a
move faster than the simulation budget, never slower, so the
Simulations option keeps controlling speed and strength in timed games
too. Search runs in a worker thread so `stop`/`quit` are read and
honored during search. `go searchmoves ...` is respected. Invalid FEN
or illegal move lists are reported via `info string` and leave the
previous position intact instead of crashing. A claimable-draw
position (threefold/fifty-move) with legal moves returns a legal
bestmove, never 0000; 0000 is only for mate/stalemate/no legal move.
Info lines report actual nodes/time and a cp score derived from the
search root value -- no invented depth or mate claims.

Example:
    python scripts/uci_engine.py --checkpoint checkpoints/checkpoint-010000.pt --sims 200
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import threading
import time
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.arena import file_sha256
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint, select_weights

_SEND_LOCK = threading.Lock()


def send(line: str) -> None:
    with _SEND_LOCK:
        print(line, flush=True)


BRANCH_DIRS = (
    "checkpoints/grown4x64-fixed-v6",
    "checkpoints/grown4x64-fixed-v5",
    "checkpoints/grown4x64-fixed-v4",
    "checkpoints/grown4x64-fixed-v2",
)


def default_checkpoint(root: Path | None = None) -> str | None:
    """Newest checkpoint-NNNNNN.pt in the newest branch dir that has
    one; None if no branch checkpoint exists (caller errors loudly
    instead of pointing at a path that never existed)."""
    import re

    root = root or Path(__file__).resolve().parents[1]
    for branch in BRANCH_DIRS:
        directory = root / branch
        best: tuple[int, Path] | None = None
        if directory.is_dir():
            for path in directory.glob("checkpoint-*.pt"):
                match = re.fullmatch(r"checkpoint-(\d+)", path.stem)
                if match and (best is None or int(match.group(1)) > best[0]):
                    best = (int(match.group(1)), path)
        if best is not None:
            return str(best[1])
    return None


class UciEngine:
    def __init__(self, checkpoint: str, sims: int, c_puct: float = 0.8,
                 fpu_reduction: float = 0.2,
                 weights: str | None = None) -> None:
        self.sims = max(1, sims)
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.weights_requested = weights
        self.board = chess.Board()
        self._search_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self.load(checkpoint)

    def load(self, checkpoint: str) -> None:
        model, meta = load_checkpoint(checkpoint, device="cpu")
        # EMA is the playing/data-generation net; raw only for legacy
        # checkpoints without ema_state_dict (or explicit --weights).
        # Architecture (20 planes, WDL head) is inferred from tensors
        # in load_checkpoint.
        self.weights = select_weights(model, meta, self.weights_requested)
        self.checkpoint_sha256 = file_sha256(checkpoint)
        model.eval()
        self.checkpoint = checkpoint
        self.games_played = meta.get("games_played", "?")
        self.evaluator = NeuralEvaluator(model, device="cpu")
        config = dataclasses.replace(model.config)
        config.dirichlet_fraction = 0.0  # no exploration noise when playing
        config.c_puct = self.c_puct
        config.fpu_reduction = self.fpu_reduction
        self.mcts = MCTS(self.evaluator, config)

    # -- commands ---------------------------------------------------------
    def cmd_uci(self) -> None:
        send(f"id name PureSelfPlay-{self.games_played}")
        send("id author Omar Osama")
        send(
            f"option name Simulations type spin default {self.sims} min 1 max 10000"
        )
        send(f"option name Checkpoint type string default {self.checkpoint}")
        send("uciok")
        self._report_weights()

    def _report_weights(self) -> None:
        send(
            f"info string checkpoint={self.checkpoint} "
            f"weights={self.weights} "
            f"weights_requested={self.weights_requested} "
            f"games_played={self.games_played} "
            f"sha256={self.checkpoint_sha256}"
        )

    def cmd_position(self, tokens: list[str]) -> None:
        """Atomic: any error keeps the previous board and reports it."""
        if not tokens:
            send("info string error: empty position command")
            return
        try:
            if tokens[0] == "startpos":
                board = chess.Board()
                rest = tokens[1:]
            elif tokens[0] == "fen":
                if "moves" in tokens:
                    idx = tokens.index("moves")
                    fen, rest = " ".join(tokens[1:idx]), tokens[idx:]
                else:
                    fen, rest = " ".join(tokens[1:]), []
                board = chess.Board(fen)
                if not board.is_valid():
                    raise ValueError(f"invalid position (status {board.status()})")
            else:
                raise ValueError(f"unknown position type {tokens[0]!r}")
            if rest:
                if rest[0] != "moves":
                    raise ValueError(f"unexpected token {rest[0]!r}")
                for uci in rest[1:]:
                    move = chess.Move.from_uci(uci)
                    if move not in board.legal_moves:
                        raise ValueError(f"illegal move {uci} in position {board.fen()}")
                    board.push(move)
        except Exception as exc:
            send(f"info string error: position rejected, keeping previous board: {exc}")
            return
        self.board = board

    def cmd_setoption(self, tokens: list[str]) -> None:
        # setoption name <name...> value <value...>
        if "value" not in tokens:
            return
        idx = tokens.index("value")
        name = " ".join(tokens[1:idx]).lower()
        value = " ".join(tokens[idx + 1 :])
        if name == "simulations":
            try:
                self.sims = max(1, int(value))
            except ValueError:
                send(f"info string error: bad Simulations value {value!r}")
        elif name == "checkpoint" and value and value != self.checkpoint:
            try:
                self.load(value)
                self._report_weights()
            except Exception as exc:  # keep playing with the old net
                send(f"info string failed to load checkpoint: {exc}")

    def cmd_go(self, tokens: list[str], stop_event: threading.Event | None = None) -> None:
        board = self.board.copy()
        if not any(board.legal_moves):
            send("bestmove 0000")
            return
        searchmoves = None
        try:
            searchmoves = self._searchmoves(tokens, board)
            sims, time_limit = self._budget(tokens)
            started = time.monotonic()
            distribution = self.mcts.search(
                board,
                simulations=sims,
                time_limit=time_limit,
                allowed_moves=searchmoves,
                stop_event=stop_event,
                ignore_root_claimable_draw=True,
            )
        except Exception as exc:
            # A GUI hangs forever on a missing bestmove (review v3
            # finding 8): report and fall back to a legal move.
            send(f"info string error: search failed ({exc}); "
                 "playing fallback legal move")
            fallback = (searchmoves[0] if searchmoves
                        else next(iter(board.legal_moves)))
            send(f"bestmove {fallback.uci()}")
            return
        elapsed = time.monotonic() - started
        if not distribution:
            # Legal moves exist (checked above); never emit 0000 here.
            fallback = searchmoves[0] if searchmoves else next(iter(board.legal_moves))
            send(f"bestmove {fallback.uci()}")
            return
        best = max(distribution, key=distribution.get)
        stats = self.mcts.last_stats
        value = float(stats.get("root_value", 0.0))
        clamped = max(-0.99, min(0.99, value))
        cp = int(290 * math.atanh(clamped))
        nodes = int(stats.get("simulations_run", 0))
        send(
            f"info nodes {nodes} time {int(elapsed * 1000)} "
            f"score cp {cp} pv {best.uci()}"
        )
        send(f"bestmove {best.uci()}")

    @staticmethod
    def _searchmoves(tokens: list[str], board: chess.Board) -> list[chess.Move] | None:
        if "searchmoves" not in tokens:
            return None
        idx = tokens.index("searchmoves")
        moves = []
        for token in tokens[idx + 1 :]:
            try:
                move = chess.Move.from_uci(token)
            except ValueError:
                break  # next go keyword, e.g. movetime
            if move in board.legal_moves:
                moves.append(move)
            else:
                send(f"info string ignoring illegal searchmove {token}")
        if not moves:
            send("info string error: no legal searchmoves, searching all moves")
            return None
        return moves

    def _budget(self, tokens: list[str]) -> tuple[int, float | None]:
        params: dict[str, int] = {}
        flags = set()
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token == "searchmoves":
                # Skip move list until a known keyword or end.
                i += 1
                while i < len(tokens):
                    try:
                        chess.Move.from_uci(tokens[i])
                        i += 1
                    except ValueError:
                        break
            elif token in ("infinite", "ponder"):
                flags.add(token)
                i += 1
            elif i + 1 < len(tokens):
                try:
                    params[token] = int(tokens[i + 1])
                except ValueError:
                    pass
                i += 2
            else:
                i += 1
        if "nodes" in params:
            return max(1, params["nodes"]), None
        if "movetime" in params:
            return self.sims, max(0.05, params["movetime"] / 1000.0)
        clock = params.get("wtime" if self.board.turn == chess.WHITE else "btime")
        if clock is not None:
            inc = params.get("winc" if self.board.turn == chess.WHITE else "binc", 0)
            moves_to_go = params.get("movestogo", 30)
            budget_ms = clock / max(1, moves_to_go) + inc * 0.8
            budget_ms = min(budget_ms, clock * 0.5)
            return self.sims, max(0.05, budget_ms / 1000.0)
        if flags & {"infinite", "ponder"}:
            # UCI semantics: search until stop/ponderhit/quit, never
            # emit an unprompted bestmove.  The sim cap is effectively
            # unbounded; MCTS polls stop_event between simulations.
            return 10_000_000, None
        return self.sims, None

    # -- search thread management -----------------------------------------
    def _start_search(self, tokens: list[str]) -> None:
        self._stop_search()
        self._stop_event = threading.Event()
        event = self._stop_event
        self._search_thread = threading.Thread(
            target=self.cmd_go, args=(tokens, event), daemon=True
        )
        self._search_thread.start()

    def _stop_search(self) -> None:
        if self._search_thread is not None and self._search_thread.is_alive():
            self._stop_event.set()
            self._search_thread.join()
        self._search_thread = None

    def run(self, stream=None) -> None:
        for raw in (stream if stream is not None else sys.stdin):
            tokens = raw.strip().split()
            if not tokens:
                continue
            command, args = tokens[0], tokens[1:]
            if command == "quit":
                self._stop_search()
                break
            elif command in ("stop", "ponderhit"):
                self._stop_search()
            elif command == "isready":
                send("readyok")
            elif command == "uci":
                self.cmd_uci()
            elif command == "go":
                self._start_search(args)
            elif command in ("ucinewgame", "position", "setoption"):
                # State changes wait for any running search to emit its
                # bestmove first, so replies never interleave wrongly.
                self._stop_search()
                if command == "ucinewgame":
                    self.board = chess.Board()
                elif command == "position":
                    self.cmd_position(args)
                else:
                    self.cmd_setoption(args)
            # debug / register / unknown commands are ignored per UCI spec
        else:
            self._stop_search()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default=None,
        help="default: newest checkpoint in the fixed-v6 branch dir, "
             "else fixed-v5, else fixed-v4, else fixed-v2")
    parser.add_argument("--sims", type=int, default=400)
    parser.add_argument("--c-puct", type=float, default=0.8)
    parser.add_argument("--fpu-reduction", type=float, default=0.2)
    parser.add_argument("--weights", choices=["ema", "raw"], default=None,
                        help="default auto: EMA if present else raw")
    args = parser.parse_args()
    if args.sims < 1:
        parser.error("--sims must be >= 1")
    checkpoint = args.checkpoint or default_checkpoint()
    if checkpoint is None:
        parser.error(
            "no --checkpoint given and no checkpoint-NNNNNN.pt found "
            f"in any of {BRANCH_DIRS}; pass --checkpoint explicitly")
    UciEngine(checkpoint, args.sims, args.c_puct, args.fpu_reduction,
              weights=args.weights).run()


if __name__ == "__main__":
    main()
