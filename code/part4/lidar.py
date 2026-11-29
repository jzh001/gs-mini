"""Part 4 helpers: turn the raw drive-1 LiDAR scans into (a) an initial point cloud and (b) per-view sparse depth.

Only drive-1 data is used here: the `train_front` frames and lidar/scans.npz.
"""
import os
import numpy as np


def load_scans(root):
    s = np.load(os.path.join(root, "lidar", "scans.npz"))
    return s["points"].astype(np.float64), s["scan_id"].astype(np.int64), s["world_T_lidar"], s["scan_time"]


def scans_to_world(P, sid, T, min_range=0.3, max_range=60.0):
    """Every LiDAR return in the world frame.  Drops returns closer than `min_range` (sensor housing) or beyond `max_range`."""
    r = np.linalg.norm(P, axis=1)
    keep = (r > min_range) & (r < max_range)
    P, sid = P[keep], sid[keep]
    R, t = T[sid, :3, :3], T[sid, :3, 3]
    X = np.einsum("nij,nj->ni", R, P) + t
    return X, sid


def voxel_downsample(X, voxel, extra=None):
    """One point per occupied voxel (the first one found); returns (X, extra) subsets."""
    key = np.floor(X / voxel).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first.sort()
    return X[first], (None if extra is None else extra[first])


def project(X, c2w, K, w, h):
    """World points -> (u, v, z, inside-image mask) for a camera with OpenCV convention."""
    w2c = np.linalg.inv(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    zs = np.where(z > 1e-6, z, 1.0)
    u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    ok = (z > 0.05) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    return u, v, z, ok


def zbuffer_visible(u, v, z, ok, w, h, cell=4, tol=0.05):
    """Crude occlusion test: a point is visible if its depth is within `tol` (relative) of the nearest point that falls in
    the same `cell` x `cell` pixel block.  Sparse LiDAR cannot fully occlude, so far points 'leak' through near
    surfaces; this removes most of that."""
    idx = np.flatnonzero(ok)
    cu, cv = (u[idx] // cell).astype(np.int64), (v[idx] // cell).astype(np.int64)
    cid = cv * (w // cell + 1) + cu
    zmin = np.full(cid.max() + 1 if len(cid) else 1, np.inf)
    np.minimum.at(zmin, cid, z[idx])
    vis = np.zeros_like(ok)
    vis[idx] = z[idx] <= zmin[cid] * (1 + tol) + 0.02
    return vis


def colour_points(X, scene, ids, max_dist=25.0, cell=4):
    """Colour each world point from the training views that see it (average over views, weighted towards close ones, occlusion-tested).
    Pixels of masked people are not used.  Returns rgb [N,3] uint8 and a bool 'seen' mask."""
    N = len(X)
    acc = np.zeros((N, 3)); cnt = np.zeros(N)
    for i in ids:
        f = scene.frames[i]
        u, v, z, ok = project(X, f.c2w.astype(np.float64), f.K.astype(np.float64), f.w, f.h)
        ok &= z < max_dist
        vis = zbuffer_visible(u, v, z, ok, f.w, f.h, cell=cell)
        j = np.flatnonzero(vis)
        ui, vi = np.round(u[j]).astype(int), np.round(v[j]).astype(int)
        img = scene.images[i].numpy()
        m = scene.masks[i]
        if m is not None:
            good = m.numpy()[vi, ui]
            j, ui, vi = j[good], ui[good], vi[good]
        wgt = 1.0 / (1.0 + z[j])                 # trust close views more (higher resolution)
        acc[j] += img[vi, ui] * wgt[:, None]; cnt[j] += wgt
    seen = cnt > 0
    rgb = np.full((N, 3), 128.0)
    rgb[seen] = acc[seen] / cnt[seen, None]
    return rgb.clip(0, 255).astype(np.uint8), seen


def sky_dome(scene, ids, radius, n=50000, min_elev_deg=-5.0, seed=0):
    """Points on an upper hemisphere of `radius` around the training cameras, coloured by the training pixels they project to
    (anything not seen stays sky-blue-grey).  Gives the optimiser a far-away layer for sky / distant background,
    which the LiDAR never returns."""
    rng = np.random.default_rng(seed)
    c = np.stack([scene.frames[i].c2w[:3, 3] for i in ids]).astype(np.float64)
    centre = c.mean(0)
    d = rng.normal(size=(n * 3, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d[d[:, 2] > np.sin(np.radians(min_elev_deg))][:n]
    X = centre + radius * d
    # colour: the raw pixel (no occlusion test: the dome is behind everything, we just want a sensible start colour)
    acc = np.zeros((len(X), 3)); cnt = np.zeros(len(X))
    for i in ids[::4]:
        f = scene.frames[i]
        u, v, z, ok = project(X, f.c2w.astype(np.float64), f.K.astype(np.float64), f.w, f.h)
        j = np.flatnonzero(ok)
        img = scene.images[i].numpy()
        acc[j] += img[np.round(v[j]).astype(int), np.round(u[j]).astype(int)]; cnt[j] += 1
    rgb = np.tile(np.array([[170.0, 190.0, 210.0]]), (len(X), 1))
    s = cnt > 0
    rgb[s] = acc[s] / cnt[s, None]
    return X, rgb.clip(0, 255).astype(np.uint8)


def sparse_depth_for_view(Xw, scan_of_pt, scan_time, f, frame_time, window=1.0, cell=2):
    """LiDAR depth for one training view: points from scans within `window` seconds of the frame (static scene assumed;
    moving vehicles are a source of error the robust loss must tolerate).  Occlusion-tested.  Returns (u, v, z)."""
    near = np.flatnonzero(np.abs(scan_time - frame_time) <= window)
    sel = np.isin(scan_of_pt, near)
    X = Xw[sel]
    u, v, z, ok = project(X, f.c2w.astype(np.float64), f.K.astype(np.float64), f.w, f.h)
    vis = zbuffer_visible(u, v, z, ok, f.w, f.h, cell=cell)
    return u[vis].astype(np.float32), v[vis].astype(np.float32), z[vis].astype(np.float32)
