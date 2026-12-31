"""Extra credit, step 2: train a 3DGS model of our own iPhone scan (data/ec_sidewalk, from stray_to_scene.py).

    python extra_credit/train_scan.py --out runs/ec_sidewalk

What carries over from Part 4: the LiDAR initialisation plus a sky dome for what the LiDAR does not reach, and an inverse-depth L1
loss against the LiDAR depth (here dense: every confident pixel of the 192x256 depth map of each frame). Colour is degree-0 SH
(view-independent), because the navigation simulator renders only the degree-0 coefficients.
Writes gaussians.pt, metrics.json and renders/val like the other parts, and splat.ply for the simulator.
"""
import argparse, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "part4"))
from gsmini import Config, Scene, Trainer, export_ply
import lidar as L

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "ec_sidewalk"))
ap.add_argument("--steps", type=int, default=7000)
ap.add_argument("--sky", type=int, default=30000, help="sky-dome points (0 = none)")
ap.add_argument("--sky-radius", type=float, default=50.0)
ap.add_argument("--depth-w", type=float, default=0.1, help="weight of the LiDAR inverse-depth L1 (0 = off)")
ap.add_argument("--depth-max", type=float, default=8.0, help="ignore LiDAR depth beyond this (m)")
ap.add_argument("--train-split", default="train")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

scene = Scene(a.data)
ids = scene.indices(a.train_split)
xyz, rgb = scene.points["xyz"], scene.points["rgb"]
if a.sky:
    Xs, cs = L.sky_dome(scene, ids, a.sky_radius, n=a.sky)
    xyz, rgb = np.concatenate([xyz, Xs]).astype(np.float32), np.concatenate([rgb, cs]).astype(np.uint8)
scene.init_points = {"xyz": xyz, "rgb": rgb}
print(f"init: {len(scene.points['xyz']):,} LiDAR points + {a.sky:,} sky-dome points")

extra_loss = None
if a.depth_w > 0:
    # per training view: the pixel coordinates (in the image) of the confident LiDAR depth pixels, and 1/depth there
    dense = {}
    for i in ids:
        f = scene.frames[i]
        d = np.load(scene.aux_path("depth", i)).astype(np.float32)
        s = f.w / d.shape[1]
        v, u = np.nonzero((d > 0) & (d < a.depth_max))
        vi = np.clip(((v + 0.5) * s).astype(np.int64), 0, f.h - 1)
        ui = np.clip(((u + 0.5) * s).astype(np.int64), 0, f.w - 1)
        dense[i] = (torch.from_numpy(vi), torch.from_numpy(ui), torch.from_numpy(1.0 / d[v, u]))
    print(f"LiDAR depth: {np.mean([len(t[2]) for t in dense.values()]):.0f} pixels per training view on average")

    def extra_loss(ctx):
        r = ctx["render"]
        v, u, inv_t = (t.to(r["depth"].device) for t in dense[ctx["batch"]["idx"]])
        surface = r["depth"][v, u] / r["alpha"][v, u].clamp(min=1e-6)
        l = (1.0 / surface.clamp(min=1e-2) - inv_t).abs().mean()
        return a.depth_w * l, {"d_l1": l.item()}

cfg = Config(steps=a.steps, sh_degree=0, train_split=a.train_split, eval_splits=["val"], seed=a.seed)
tr = Trainer(scene, cfg, a.out, extra_loss=extra_loss)
tr.train()
export_ply(tr.g.params, os.path.join(a.out, "splat.ply"))
