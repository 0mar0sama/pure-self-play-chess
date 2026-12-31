import random, time, sys
sys.path.insert(0, "src")
import chess
from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator
from azchess.train import load_checkpoint

SIMS = 24
GAMES = 20
OPENING_PLIES = 8
opp_path = sys.argv[1]
opp_name = sys.argv[2]

hero_model, ck_hero = load_checkpoint("checkpoints/checkpoint-004000.pt", device="cpu")
opp_model, ck_opp = load_checkpoint(opp_path, device="cpu")
print(f"loaded ckpt4000 games={ck_hero.get('games_played')} {opp_name} games={ck_opp.get('games_played')}", flush=True)
config = Config(**ck_hero["config"])
config.evaluation_simulations = SIMS
config.max_plies = 256
evaluators = {
    "ckpt4000": NeuralEvaluator(hero_model, device="cpu"),
    opp_name: NeuralEvaluator(opp_model, device="cpu"),
}
rng = random.Random(20261220)
wins = draws = losses = 0
start = time.time()
for game in range(GAMES):
    hero_white = game % 2 == 0
    white_name = "ckpt4000" if hero_white else opp_name
    black_name = opp_name if hero_white else "ckpt4000"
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
        if winner_name == "ckpt4000":
            result = "ckpt4000 win"; wins += 1
        else:
            result = f"{opp_name} win"; losses += 1
    print(f"game {game+1}/{GAMES}: ckpt4000 as {'white' if hero_white else 'black'} -> {result} plies={board.ply()} running W{wins} D{draws} L{losses} elapsed={time.time()-start:.0f}s", flush=True)
score = (wins + 0.5 * draws) / GAMES
print(f"FINAL ckpt4000 vs {opp_name}: W{wins} D{draws} L{losses} score={score:.3f} score_pct={score*100:.1f}% sims={SIMS} games={GAMES} seconds={time.time()-start:.1f}", flush=True)
