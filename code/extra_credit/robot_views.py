"""Extra credit, check: what the robot's camera sees along a route of our scene, rendered by the simulator's own splat renderer.

    python extra_credit/robot_views.py --nav <mini-project-nav> --root <sim root> --out views.jpg [--route 0] [--n 6]

Uses the camera settings of the benchmark (224x126, 90 degree field of view, 0.55 m above the ground, level) and the route's centre line.
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--nav", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--benchmark", default="ec")
ap.add_argument("--route", type=int, default=0)
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--height", type=float, default=None, help="camera height (default: the benchmark's)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.nav)
from sim.scene import load_benchmark
from sim.runner import Renderer

camera, scenes = load_benchmark(a.root, a.benchmark)
if a.height is not None:
    camera = dict(camera, height_m=a.height)
scene = next(iter(scenes.values()))
ep = scene.episodes[a.route]
line = np.array(ep["centerline"])
import torch
r = Renderer(camera, "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
tiles = []
for k in np.linspace(0, len(line) - 2, a.n).astype(int):
    d = line[k + 1] - line[k]
    tiles.append(r.image(scene, line[k][0], line[k][1], float(np.arctan2(d[1], d[0]))))
Image.fromarray(np.concatenate(tiles, 1)).resize((224 * a.n * 2, 126 * 2), Image.NEAREST).save(a.out)
print("wrote", a.out)
