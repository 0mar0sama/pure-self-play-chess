import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from azchess.config import Config
from azchess.model import PolicyValueNetwork
from widen_checkpoint import grow_model


def test_grow_preserves_function_and_gets_gradient():
    torch.manual_seed(0)
    old = PolicyValueNetwork(Config(residual_blocks=2, filters=32))
    new = grow_model(old, blocks=4, filters=64)
    assert new.parameter_count() == 445102  # 4x64, 20 planes, WDL head (fixed-v4)

    x = (torch.rand(16, 20, 8, 8) > 0.7).float()
    old.eval()
    new.eval()
    with torch.no_grad():
        po, vo = old(x)
        pn, vn = new(x)
    assert (po - pn).abs().mean() < 0.01
    assert (vo - vn).abs().max() < 0.05

    new.train()
    pn, vn = new(x)
    loss = -pn.log_softmax(1).mean() + vn.pow(2).mean()
    loss.backward()
    # New channels and new blocks must receive gradient (not dead capacity).
    assert new.blocks[0].conv1.weight.grad[32:].norm() > 0
    assert new.blocks[2].conv2.weight.grad.norm() > 0
    assert new.blocks[3].conv2.weight.grad.norm() > 0
    assert new.policy_conv.weight.grad[:, 32:].norm() > 0
