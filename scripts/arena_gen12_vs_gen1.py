import random, time, sys
sys.path.insert(0, "src")
import chess
from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint

SIMS = 24
GAMES = 20
OPENING_PLIES = 8

gen12_model, ck12 = load_checkpoint("checkpoints/colab-v2/generation-0012.pt", device="cpu")
gen1_model, ck1 = load_checkpoint("checkpoints/cpu-run/generation-0001.pt", device="cpu")
print(f"loaded gen12 games={ck12.get('games_played')} gen1 games={ck1.get('games_played')}", flush=True)
config = Config(**ck12["config"])
config.evaluation_simulations = SIMS
config.max_plies = 256
evaluators = {
    "gen12": NeuralEvaluator(gen12_model, device="cpu"),
    "gen1": NeuralEvaluator(gen1_model, device="cpu"),
}
rng = random.Random(20261220)
wins = draws = losses = 0
start = time.time()
for game in range(GAMES):
    gen12_white = game % 2 == 0
    white_name = "gen12" if gen12_white else "gen1"
    black_name = "gen1" if gen12_white else "gen12"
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
        if winner_name == "gen12":
            result = "gen12 win"; wins += 1
        else:
            result = "gen1 win"; losses += 1
    print(f"game {game+1}/{GAMES}: gen12 as {'white' if gen12_white else 'black'} -> {result} plies={board.ply()} running W{wins} D{draws} L{losses} elapsed={time.time()-start:.0f}s", flush=True)
score = (wins + 0.5 * draws) / GAMES
print(f"FINAL gen12 vs gen1: W{wins} D{draws} L{losses} score={score:.3f} sims={SIMS} games={GAMES} seconds={time.time()-start:.1f}", flush=True)
