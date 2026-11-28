"""Rasterizer check on REAL course geometry: real cameras and SfM points (incl. Gaussians behind the camera), against the float64
gsplat-1.5.3 reference (reference.py).  Points are subsampled and images downscaled so the dense reference fits in memory.

    python gsmini_mps/tests/test_real_geometry.py --device mps  --data data/part1_garden --downscale 8
    python gsmini_mps/tests/test_real_geometry.py --device cuda --data data/part2_room   --downscale 4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _setup import compat  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from gsplat import rasterization  # noqa: E402

from gsmini import Scene  # noqa: E402
from reference import rasterization_ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--downscale", type=int, default=8)
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--views", type=int, default=3)
a = ap.parse_args()
DEV = compat.device()
sc = Scene(a.data, downscale=a.downscale)
pts = sc.points if sc.points is not None else None
assert pts is not None, "the scene needs points.npz"
rng = np.random.default_rng(0)
sel = rng.choice(len(pts["xyz"]), min(a.n, len(pts["xyz"])), replace=False)
xyz = torch.from_numpy(pts["xyz"][sel]).double()
gen = torch.Generator().manual_seed(1)
nn_d = torch.cdist(xyz, xyz).topk(4, largest=False).values[:, 1:].mean(1).clamp(min=1e-4)
leaves = dict(means=xyz,
              quats=torch.nn.functional.normalize(torch.randn(len(xyz), 4, generator=gen, dtype=torch.float64), dim=-1),
              scales=nn_d[:, None] * torch.exp(torch.randn(len(xyz), 3, generator=gen, dtype=torch.float64) * 0.5),
              opacities=0.05 + 0.9 * torch.rand(len(xyz), generator=gen, dtype=torch.float64),
              colors=torch.randn(len(xyz), 16, 3, generator=gen, dtype=torch.float64) * 0.3)
train = [s for s in sc.splits if s.startswith("train")][0]
ok = True
print("backend:", compat.describe())
for i in sc.indices(train)[:a.views]:
    f = sc.frames[i]
    w2c = torch.linalg.inv(torch.from_numpy(f.c2w).double()); K = torch.from_numpy(f.K).double()
    behind = int(((w2c[:3, :3] @ xyz.T).T[:, 2] + w2c[2, 3] < 0).sum())
    wc = torch.randn(f.h, f.w, 4, generator=torch.Generator().manual_seed(i), dtype=torch.float64)
    ref = {k: v.clone().requires_grad_() for k, v in leaves.items()}
    ro, ra, _, _ = rasterization_ref(ref["means"], ref["quats"], ref["scales"], ref["opacities"], ref["colors"], w2c, K, f.w, f.h, 3, "RGB+D")
    ((ro * wc).sum() + ra.sum()).backward()
    got = {k: v.float().to(DEV).requires_grad_() for k, v in leaves.items()}
    o, al, _ = rasterization(got["means"], got["quats"], got["scales"], got["opacities"], got["colors"], w2c.float().to(DEV)[None],
                             K.float().to(DEV)[None], f.w, f.h, sh_degree=3, render_mode="RGB+D", packed=False)
    ((o[0] * wc.float().to(DEV)).sum() + al[0].sum()).backward()
    r = dict(rgb=(o[0, ..., :3].cpu().double() - ro[..., :3]).abs().max().item(),
             depth_rel=((o[0, ..., 3].cpu().double() - ro[..., 3]).abs().max() / ro[..., 3].abs().max()).item(),
             alpha=(al[0].cpu().double() - ra).abs().max().item(),
             nonfinite=int(sum((~torch.isfinite(got[k].grad)).sum() for k in got)))
    for k in leaves:
        r["g_" + k] = ((got[k].grad.cpu().double() - ref[k].grad).norm() / ref[k].grad.norm()).item()
    # images: max error <= 1e-2 allows one Gaussian whose alpha sits on the 1/255 cut to flip between float32 and float64 (that
    # happens with the original CUDA kernels too); gradients: relative L2 error <= 2e-3
    good = r["nonfinite"] == 0 and all(v <= (1e-2 if k in ("rgb", "depth_rel", "alpha") else 2e-3) for k, v in r.items() if k != "nonfinite")
    ok &= good
    print(f"[{'PASS' if good else 'FAIL'}] {os.path.basename(a.data)} view {i} {f.w}x{f.h}, {len(xyz)} Gaussians ({behind} behind the camera): "
          + "  ".join(f"{k}={v:.1e}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
print("ALL REAL-GEOMETRY CHECKS PASSED" if ok else "SOME REAL-GEOMETRY CHECKS FAILED")
sys.exit(0 if ok else 1)
