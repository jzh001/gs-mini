"""Evaluate a trained run's gaussians.pt on the selected backend with the unmodified gsmini evaluation (Trainer.evaluate):
used to check that a checkpoint trained on one backend (MPS / CUDA) loads and scores the same on the other.

    python gsmini_mps/tests/eval_checkpoint.py --device cuda --run runs/p1_mps --data work/syn/part1 --json out.json

Writes {split: {psnr, ssim, lpips, n_views}} and the rendered images of the first views (float, .npz next to --json).
Note: gaussians.pt holds only the Gaussians, so runs trained with --pose-opt / an appearance model are evaluated without them.
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps on MPS)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from gsmini import Config, Scene, Trainer  # noqa: E402
from gsmini.gs import render  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--splits", nargs="+", default=None, help="default: every val* split of the scene")
ap.add_argument("--sh-degree", type=int, default=3)
ap.add_argument("--json", required=True)
ap.add_argument("--n-images", type=int, default=3)
a = ap.parse_args()

scene = Scene(a.data)
splits = a.splits or [s for s in scene.splits if s.startswith("val")]
train = "train" if "train" in scene.splits else [s for s in scene.splits if s.startswith("train")][0]
ck = torch.load(os.path.join(a.run, "gaussians.pt"), map_location="cpu")
if scene.points is None:   # e.g. part4 (no points.npz): Trainer only needs some initial points; they are replaced below
    scene.init_points = {"xyz": ck["means"][:16].numpy(), "rgb": np.zeros((16, 3), np.uint8)}
with tempfile.TemporaryDirectory() as d:
    tr = Trainer(scene, Config(train_split=train, eval_splits=splits, sh_degree=a.sh_degree), d)
    for k in tr.g.params:
        tr.g.params[k] = torch.nn.Parameter(ck[k].to(tr.dev))
    m = tr.evaluate(save_images=False)
imgs = {}
with torch.no_grad():
    for i in scene.indices(splits[0])[:a.n_images]:
        b = scene.get(i, tr.dev)
        imgs[b["name"]] = render(tr.g, b["w2c"], b["K"], b["w"], b["h"], a.sh_degree)["rgb"].cpu().numpy()
m["backend"] = compat.describe()
m["num_gaussians"] = len(tr.g)
json.dump(m, open(a.json, "w"), indent=1)
np.savez_compressed(os.path.splitext(a.json)[0] + "_renders.npz", **imgs)
print("EVAL", json.dumps(m))
