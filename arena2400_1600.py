import random, time, sys
sys.path.insert(0, "src")
import chess
from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint

SIMS = 24
GAMES = 20
OPENING_PLIES = 8

ckpt2400_model, ck12 = load_checkpoint("checkpoints/checkpoint-002400.pt", device="cpu")
ckpt1600_model, ck1 = load_checkpoint("checkpoints/checkpoint-001600.pt", device="cpu")
print(f"loaded ckpt2400 games={ck12.get('games_played')} ckpt1600 games={ck1.get('games_played')}", flush=True)
config = Config(**ck12["config"])
config.evaluation_simulations = SIMS
config.max_plies = 256
evaluators = {
    "ckpt2400": NeuralEvaluator(ckpt2400_model, device="cpu"),
    "ckpt1600": NeuralEvaluator(ckpt1600_model, device="cpu"),
}
rng = random.Random(20261220)
wins = draws = losses = 0
start = time.time()
for game in range(GAMES):
    ckpt2400_white = game % 2 == 0
    white_name = "ckpt2400" if ckpt2400_white else "ckpt1600"
    black_name = "ckpt1600" if ckpt2400_white else "ckpt2400"
    board = chess.Board()
    for _ in range(OPENING_PLIES):
        board.push(rng.choice(list(board.legal_moves)))
    players = {
        chess.WHITE: MCTS(evaluators[white_name], config, rng=rng),
        chess.BLACK: MCTS(evaluators[black_name], config, rng=rng),
    }
    while not board.is_game_over(claim_draw=False) and board.ply() < config.max_plies:
        probs = players[board.turn].search(board, simulations=SIMS, add_root_noise=False)
        if not probs:
            break
        board.push(max(probs, key=probs.get))
    outcome = board.outcome(claim_draw=False)
    if outcome is None or outcome.winner is None:
        result = "draw"; draws += 1
    else:
        winner_name = white_name if outcome.winner == chess.WHITE else black_name
        if winner_name == "ckpt2400":
            result = "ckpt2400 win"; wins += 1
        else:
            result = "ckpt1600 win"; losses += 1
    print(f"game {game+1}/{GAMES}: ckpt2400 as {'white' if ckpt2400_white else 'black'} -> {result} plies={board.ply()} running W{wins} D{draws} L{losses} elapsed={time.time()-start:.0f}s", flush=True)
score = (wins + 0.5 * draws) / GAMES
print(f"FINAL ckpt2400 vs ckpt1600: W{wins} D{draws} L{losses} score={score:.3f} sims={SIMS} games={GAMES} seconds={time.time()-start:.1f}", flush=True)
