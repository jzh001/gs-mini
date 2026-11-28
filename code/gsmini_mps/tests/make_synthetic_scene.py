"""Write a small synthetic scene in the course's on-disk format (Appendix 11.1), to smoke-test every script without the course data.

    python gsmini_mps/tests/make_synthetic_scene.py --kind part1 --out work/syn/part1     # splits train / val
    python gsmini_mps/tests/make_synthetic_scene.py --kind part2 --out work/syn/part2     # + SfM tracks and depth_da2_large/*.npy
    python gsmini_mps/tests/make_synthetic_scene.py --kind part3 --out work/syn/part3     # two cameras, masks, train / val_offtraj
    python gsmini_mps/tests/make_synthetic_scene.py --kind part4 --out work/syn/part4     # train_front / val_pass2, masks, metres

The "ground truth" is a fixed cloud of Gaussians (a checkered floor, three coloured balls and a box) rendered with gsmini's own
`render` on the selected device (--device), from cameras on a circle around it.  Deterministic for a given --seed and device.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps)
from gsmini.gs import Gaussians, render  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kind", default="part1", choices=["part1", "part2", "part3", "part4"])
ap.add_argument("--out", required=True)
ap.add_argument("--n-frames", type=int, default=48)
ap.add_argument("--w", type=int, default=240)
ap.add_argument("--h", type=int, default=160)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dev = compat.device()
rng = np.random.default_rng(a.seed)


def gt_cloud():
    pts, cols = [], []
    g = np.stack(np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120)), -1).reshape(-1, 2)   # floor z = 0
    pts.append(np.c_[g, np.zeros(len(g))]); chk = ((np.floor(g[:, 0] * 2) + np.floor(g[:, 1] * 2)) % 2)[:, None]
    cols.append(chk * [0.9, 0.85, 0.7] + (1 - chk) * [0.2, 0.3, 0.45])
    for c, r, col in [((0.6, 0.3, 0.45), 0.45, (0.9, 0.2, 0.15)), ((-0.7, 0.5, 0.35), 0.35, (0.15, 0.7, 0.25)),
                      ((0.0, -0.8, 0.3), 0.3, (0.2, 0.3, 0.9))]:
        v = rng.normal(size=(2500, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
        pts.append(np.asarray(c) + r * v); cols.append(np.clip(np.asarray(col) * (0.75 + 0.25 * v[:, 2:3]), 0, 1))
    lo, hi = np.array([-0.2, 0.9, 0.0]), np.array([0.3, 1.4, 0.6])                                     # a box (its 6 faces)
    b = lo + rng.random((3000, 3)) * (hi - lo)
    f = rng.integers(0, 3, len(b))
    b[np.arange(len(b)), f] = np.where(rng.random(len(b)) < .5, lo[f], hi[f])
    pts.append(b); cols.append(np.tile([0.8, 0.6, 0.1], (len(b), 1)) * (0.7 + 0.3 * rng.random((len(b), 1))))
    return np.concatenate(pts).astype(np.float32), np.concatenate(cols).astype(np.float32)


def look_at(eye, target=(0, 0, 0.3), up=(0, 0, 1)):
    eye, target, up = map(np.asarray, (eye, target, up))
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4, dtype=np.float32); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, eye
    return c2w


xyz, rgb = gt_cloud()
g = Gaussians(xyz, rgb, sh_degree=0, init_opacity=0.9, device=dev)
with torch.no_grad():
    g.params["scales"].copy_(torch.log(torch.full_like(g.params["scales"], 0.022)))
    g.params["quats"].copy_(torch.tensor([1.0, 0, 0, 0], device=dev).expand_as(g.params["quats"]))

W, H, F = a.w, a.h, a.n_frames
K = np.array([[0.8 * W, 0, W / 2], [0, 0.8 * W, H / 2], [0, 0, 1]], np.float32)
os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
frames, splits = [], {}
two_cams = a.kind == "part3"
for i in range(F):
    t = 2 * math.pi * i / F
    off = 0.0
    if a.kind in ("part3", "part4") and i % 6 == 5:
        off = 0.35                                                        # held-out views: off the training trajectory
    rad = 3.6 + off
    c2w = look_at((rad * math.cos(t), rad * math.sin(t), 1.4 + 0.25 * math.sin(3 * t) + off * 0.5))
    cam = "front"
    if two_cams:
        cam = "left" if i % 2 == 0 else "right"
        c2w[:3, 3] += c2w[:3, 0] * (0.06 if cam == "right" else -0.06)
    w2c = torch.linalg.inv(torch.from_numpy(c2w)).to(dev)
    with torch.no_grad():
        im = render(g, w2c, torch.from_numpy(K).to(dev), W, H, 0)["rgb"].cpu().numpy()
    name = f"{cam}_{i:04d}"
    Image.fromarray((im * 255).round().astype(np.uint8)).save(os.path.join(a.out, "images", name + ".jpg"), quality=95)
    frames.append(dict(file=f"images/{name}.jpg", w=W, h=H, K=K.tolist(), c2w=c2w.tolist(), camera=cam, time=0.1 * i))
    if a.kind in ("part3", "part4"):
        os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
        m = np.full((H, W), 255, np.uint8)
        if i % 3 == 0:                                                    # a "person" to ignore
            x0, y0 = rng.integers(0, W - 30), rng.integers(0, H - 40); m[y0:y0 + 40, x0:x0 + 30] = 0
        Image.fromarray(m).save(os.path.join(a.out, "masks", name + ".png"))

ids = list(range(F))
if a.kind == "part1":
    splits = {"train": [i for i in ids if i % 8], "val": ids[::8]}
elif a.kind == "part2":
    splits = {"train": ids[::4], "val": [i for i in ids if i % 4 == 2], "train_dense": [i for i in ids if i % 4 != 2]}
elif a.kind == "part3":
    splits = {"train": [i for i in ids if i % 6 != 5], "val_offtraj": [i for i in ids if i % 6 == 5]}
else:
    splits = {"train_front": [i for i in ids if i % 6 != 5], "val_pass2": [i for i in ids if i % 6 == 5]}
units = "metres" if a.kind in ("part3", "part4") else "colmap-arbitrary"
json.dump(dict(meta=dict(name=f"synthetic-{a.kind}", units=units, note="gsmini_mps/tests/make_synthetic_scene.py"), frames=frames,
               splits=splits), open(os.path.join(a.out, "cameras.json"), "w"))

# initialisation points: a noisy subset of the cloud with slightly wrong colours (like SfM)
sel = rng.choice(len(xyz), 4000 if a.kind != "part2" else 300, replace=False)
pxyz = (xyz[sel] + rng.normal(scale=0.02, size=(len(sel), 3))).astype(np.float32)
prgb = np.clip((rgb[sel] + rng.normal(scale=0.05, size=(len(sel), 3))) * 255, 0, 255).astype(np.uint8)
pts = dict(xyz=pxyz, rgb=prgb)
if a.kind == "part2":   # SfM tracks (which train view sees which point, where) and Depth-Anything-like disparity maps
    tf, tp, txy = [], [], []
    os.makedirs(os.path.join(a.out, "depth_da2_large"), exist_ok=True)
    for i in splits["train"]:
        f = frames[i]; c2w = np.array(f["c2w"], np.float32); w2c = np.linalg.inv(c2w)
        pc = (w2c[:3, :3] @ pxyz.T).T + w2c[:3, 3]
        uv = (K @ pc.T).T; uv = uv[:, :2] / uv[:, 2:3]
        vis = (pc[:, 2] > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        vis &= rng.random(len(vis)) < (0.6 if i % 8 else 0.02)          # some views see too few points (as in the real data)
        tf += [i] * int(vis.sum()); tp += list(np.where(vis)[0]); txy += list(uv[vis])
        with torch.no_grad():
            r = render(g, torch.from_numpy(w2c).to(dev), torch.from_numpy(K).to(dev), W, H, 0)
            z = (r["depth"] / r["alpha"].clamp(min=1e-6)).clamp(min=0.3).cpu().numpy()
        disp = 3.0 / z + 0.2 + rng.normal(scale=0.01, size=z.shape)     # relative inverse depth with an unknown scale / shift
        np.save(os.path.join(a.out, "depth_da2_large", f"front_{i:04d}.npy"), disp.astype(np.float16))
    pts.update(track_frames=np.array(tf, np.int32), track_points=np.array(tp, np.int32), track_xy=np.array(txy, np.float32),
               track_wh=np.array([W, H], np.int32))
np.savez(os.path.join(a.out, "points.npz"), **pts)
print(f"wrote {a.out}: {F} frames {W}x{H}, splits {{{', '.join(f'{k}: {len(v)}' for k, v in splits.items())}}}, "
      f"{len(pxyz)} init points, device {dev}")
