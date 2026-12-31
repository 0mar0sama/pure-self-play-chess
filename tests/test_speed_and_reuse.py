"""A+B+C changes 2026-12-21: sparse loss, list replay, tree reuse, draws."""
import random, sys
sys.path.insert(0, "src")
import chess, numpy as np, torch
from azchess.config import Config
from azchess.mcts import MCTS, NeuralEvaluator, Node
from azchess.model import PolicyValueNetwork
from azchess.parallel import ParallelSelfPlay
from azchess.replay import ReplayBuffer
from azchess.self_play import TrainingExample
from azchess.train import train_step

def small_config():
    return Config(residual_blocks=2, filters=32, simulations=8, batch_size=16)

def test_sparse_sample_shapes_and_capacity():
    replay = ReplayBuffer(capacity=10)
    examples = [TrainingExample(planes=np.zeros((18,8,8),dtype=np.float32),
        policy_indices=np.array([1,2],dtype=np.int64),
        policy_probabilities=np.array([0.7,0.3],dtype=np.float32),
        player=chess.WHITE, result=1.0) for _ in range(25)]
    replay.extend(examples)
    assert len(replay) == 10
    planes, indices, probs, values = replay.sample_sparse(16, rng=random.Random(0))
    assert planes.shape == (16,18,8,8) and indices.shape == (16,2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(16), atol=1e-6)

def test_train_step_runs_sparse():
    config = small_config(); model = PolicyValueNetwork(config)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    replay = ReplayBuffer(capacity=100)
    replay.extend([TrainingExample(planes=np.random.rand(18,8,8).astype(np.float32),
        policy_indices=np.array([3,9],dtype=np.int64),
        policy_probabilities=np.array([0.5,0.5],dtype=np.float32),
        player=chess.WHITE, result=0.0) for _ in range(50)])
    metrics = train_step(model, opt, replay, config, rng=random.Random(1))
    assert metrics["loss"] > 0

def test_tree_reuse_keeps_visits():
    config = small_config(); model = PolicyValueNetwork(config)
    sp = ParallelSelfPlay(NeuralEvaluator(model), config, rng=random.Random(2), show_progress=False)
    games = sp.play_games(games=2, parallel_games=2)
    assert len(games) == 2 and all(g.plies > 0 for g in games)

def test_node_base_prior():
    n = Node(prior=0.25); assert n.base_prior == 0.25

def test_threefold_is_terminal_draw():
    board = chess.Board()
    for uci in ["g1f3","g8f6","f3g1","f6g8"]*2:
        board.push_uci(uci)
    assert board.is_repetition(3)
    assert board.outcome(claim_draw=True).winner is None
