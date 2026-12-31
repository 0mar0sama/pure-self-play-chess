import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from azchess.config import Config
from azchess.model import PolicyValueNetwork
from azchess.train import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def test_uci_protocol(tmp_path):
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(
        ckpt,
        PolicyValueNetwork(Config(residual_blocks=2, filters=32)),
        generation=1,
        games_played=10000,
    )
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "uci_engine.py"),
         "--checkpoint", str(ckpt), "--sims", "8"],
        input=(
            "uci\nisready\nposition startpos moves e2e4 e7e5\ngo\n"
            "position fen 7k/5Q2/6K1/8/8/8/8/8 w - - 0 1\ngo movetime 200\nquit\n"
        ),
        capture_output=True, text=True, timeout=120,
    )
    out = proc.stdout
    assert "id name PureSelfPlay-10000" in out
    assert "uciok" in out and "readyok" in out
    bestmoves = [l.split()[1] for l in out.splitlines() if l.startswith("bestmove ")]
    assert len(bestmoves) == 2
    assert all(len(m) in (4, 5) for m in bestmoves)


def test_uci_timed_game_respects_simulation_cap(tmp_path):
    """A 10-minute clock must not override the Simulations cap.

    Regression: clock `go` used to search until clock/30 (20s/move at
    10+0) regardless of Simulations, contradicting the GUI option.
    """
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(
        ckpt,
        PolicyValueNetwork(Config(residual_blocks=2, filters=32)),
        generation=1,
        games_played=10000,
    )
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "uci_engine.py"),
         "--checkpoint", str(ckpt), "--sims", "8"],
        input="position startpos\ngo wtime 600000 btime 600000 winc 0 binc 0\nquit\n",
        capture_output=True, text=True, timeout=60,
    )
    elapsed = time.monotonic() - started
    assert "bestmove " in proc.stdout
    assert elapsed < 10, f"timed move took {elapsed:.1f}s despite 8-sim cap"
