"""Runs part2/train.py --loss l1 with a TEST stand-in for the student's l1_inverse_depth_loss (the TODO is NOT implemented here).

The stand-in only checks the contract (what part2/train.py hands to the student's function: shapes, devices, dtypes, the aligned
target from align_depth_to_sparse) and returns a small unrelated alpha regulariser, so the whole --loss l1 code path (depth maps,
float64 alignment, the callback, backward) runs on the selected backend.  Usage: same arguments as part2/train.py, e.g.

    python gsmini_mps/tests/part2_l1_contract.py --device mps --data work/syn/part2 --steps 300 --out runs/syn_p2_l1
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PART2 = os.path.join(HERE, "..", "..", "part2")
sys.path.insert(0, HERE); sys.path.insert(0, PART2)
import torch  # noqa: E402

from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps)
import depth_losses  # noqa: E402  (the student's module; only its l1 function is replaced, in memory)

calls = {"n": 0}


def contract_check(render_depth, alpha, target_inv_depth, mask=None):
    dev = torch.device(compat.device()).type
    H, W = render_depth.shape
    assert alpha.shape == (H, W) and target_inv_depth.shape == (H, W), (alpha.shape, target_inv_depth.shape)
    for t in (render_depth, alpha, target_inv_depth):
        assert t.device.type == dev and t.dtype == torch.float32, (t.device, t.dtype)
    assert render_depth.requires_grad and alpha.requires_grad and not target_inv_depth.requires_grad
    assert mask is None or (mask.dtype == torch.bool and mask.shape == (H, W))
    assert torch.isfinite(target_inv_depth).all()
    calls["n"] += 1
    return ((alpha - 1.0) ** 2).mean() * 1e-3


depth_losses.l1_inverse_depth_loss = contract_check
sys.argv = [os.path.join(PART2, "train.py"), "--loss", "l1"] + sys.argv[1:]
runpy.run_path(os.path.join(PART2, "train.py"), run_name="__main__")
print(f"CONTRACT OK: the depth-loss callback was called {calls['n']} times with the expected tensors")
