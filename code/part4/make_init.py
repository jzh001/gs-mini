"""Part 4: build an initial point cloud from the drive-1 LiDAR (+ optionally a sky dome) for `train.py --init file`.

    python part4/make_init.py --out part4/init_lidar.npz                       # LiDAR only
    python part4/make_init.py --sky 50000 --out part4/init_lidar_sky.npz        # + a coloured sky dome

Steps: all scans -> world frame (world_T_lidar) -> voxel downsample -> colour from the training images (occlusion-tested,
person masks respected) -> keep points seen by at least one training view.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gsmini import paths as _paths
from gsmini.data import Scene
import lidar as L

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=_paths.data_dir("part4_robot"))
ap.add_argument("--voxel", type=float, default=0.05, help="voxel size in metres")
ap.add_argument("--keep-unseen", action="store_true", help="also keep LiDAR points no training view sees (grey)")
ap.add_argument("--sky", type=int, default=0, help="number of sky-dome points (0 = none)")
ap.add_argument("--sky-radius", type=float, default=80.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

scene = Scene(a.data)
ids = scene.indices("train_front")
P, sid, T, _ = L.load_scans(a.data)
X, _ = L.scans_to_world(P, sid, T)
print(f"{len(X):,} LiDAR returns in the world frame")
X, _ = L.voxel_downsample(X, a.voxel)
print(f"{len(X):,} after a {a.voxel} m voxel grid")
rgb, seen = L.colour_points(X, scene, ids)
print(f"{seen.sum():,} seen by a training view")
if not a.keep_unseen:
    X, rgb = X[seen], rgb[seen]
parts = [(X, rgb)]
if a.sky:
    scale = scene.scene_scale("train_front")
    Xs, cs = L.sky_dome(scene, ids, a.sky_radius, n=a.sky)
    print(f"{len(Xs):,} sky-dome points at radius {a.sky_radius} m (scene scale {scale:.1f} m)")
    parts.append((Xs, cs))
xyz = np.concatenate([p[0] for p in parts]).astype(np.float32)
col = np.concatenate([p[1] for p in parts]).astype(np.uint8)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, xyz=xyz, rgb=col)
print(f"wrote {a.out}: {len(xyz):,} points")
