"""Extra credit, step 3: turn the scan and the trained model into a scene of the navigation simulator (nav-project, SidewalkBench-GS).

    python extra_credit/build_sim_scene.py --data data/ec_sidewalk --run runs/ec_sidewalk \
        --nav <nav-project/mini-project-nav> --root <sim root>

Writes <root>/evaluation-scenes/ec_sidewalk/{splat.ply, mesh.ply, grid.npz} and <root>/evaluation-scenes/ec.json (camera settings of
the course benchmark and our routes), so that the unmodified simulator runs on it:
    python evaluate.py --root <sim root> --benchmark ec --policy code/policy.py --save_video <folder>

    splat.ply   the trained model (degree-0 colour, which is what the simulator renders)
    mesh.ply    collision mesh: the LiDAR depth of every frame fused with a TSDF (Open3D), in the same world frame (metres, z up)
    grid.npz    ground_z: per 10 cm cell, the median height of the upward-facing mesh vertices (gaps filled from the nearest cell);
                walkable: the concrete sidewalk - upward-facing cells whose colour is bright and unsaturated, kept to the connected
                region around the path we walked, with obstacles (anything 0.15-1.0 m above the ground) removed
    routes      along the sidewalk: at points every 0.5 m along the path we walked, the point of the sidewalk's cross-section farthest
                from its edges and from obstacles; smoothed, and checked with the simulator's own collision test for the robot's box
Needs open3d, trimesh, python-fcl (the nav project's requirements plus open3d).
"""
import argparse, json, os, shutil, sys
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import savgol_filter

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--nav", required=True, help="the nav project's mini-project-nav folder (for dev.json's camera and the collision test)")
ap.add_argument("--root", required=True, help="output: a folder that will contain evaluation-scenes/")
ap.add_argument("--scene", default="ec_sidewalk")
ap.add_argument("--res", type=float, default=0.1)
ap.add_argument("--voxel", type=float, default=0.03)
ap.add_argument("--depth-trunc", type=float, default=6.0)
ap.add_argument("--end-margin", type=float, default=4.0, help="routes end this far (m) before the end of the walked path")
a = ap.parse_args()

import open3d as o3d

out = os.path.join(a.root, "evaluation-scenes", a.scene)
os.makedirs(out, exist_ok=True)
meta = json.load(open(os.path.join(a.data, "cameras.json")))
frames = meta["frames"]

# ---------------------------------------------------------------- mesh: TSDF fusion of the LiDAR depth
# (the tensor VoxelBlockGrid: the legacy ScalableTSDFVolume of open3d 0.20 returns an empty volume on macOS arm64)
import open3d.core as o3c
vbg = o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
                                    attr_channels=((1), (1), (3)), voxel_size=a.voxel, block_resolution=16, block_count=100000)
for f in frames:
    name = os.path.splitext(os.path.basename(f["file"]))[0]
    depth = np.load(os.path.join(a.data, "depth", name + ".npy")).astype(np.float32)
    dh, dw = depth.shape
    K = np.array(f["K"]) * (dw / f["w"])
    color = np.asarray(Image.open(os.path.join(a.data, f["file"])).resize((dw, dh), Image.BILINEAR)).astype(np.float32) / 255
    intr = o3c.Tensor(K, o3c.float64)
    extr = o3c.Tensor(np.linalg.inv(np.array(f["c2w"])), o3c.float64)
    d_img, c_img = o3d.t.geometry.Image(o3c.Tensor(depth)), o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(color)))
    blocks = vbg.compute_unique_block_coordinates(d_img, intr, extr, 1.0, a.depth_trunc)
    vbg.integrate(blocks, d_img, c_img, intr, intr, extr, 1.0, a.depth_trunc)
mesh = vbg.extract_triangle_mesh().to_legacy()
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(os.path.join(out, "mesh.ply"), mesh)
V = np.asarray(mesh.vertices); N = np.asarray(mesh.vertex_normals); C = np.asarray(mesh.vertex_colors)
print(f"mesh: {len(V):,} vertices, {len(mesh.triangles):,} triangles")

# ---------------------------------------------------------------- grid
origin = V[:, :2].min(0) - 1.0
shape = tuple((np.ceil((V[:, :2].max(0) + 1.0 - origin) / a.res)).astype(int)[::-1])        # (rows = y, cols = x)
rc = np.floor((V[:, :2] - origin) / a.res).astype(int)[:, ::-1]
up = N[:, 2] > 0.85

def cell_stat(mask, values, fn, fill=np.nan):
    out_ = np.full(shape, fill)
    idx = np.ravel_multi_index(rc[mask].T, shape)
    order = np.argsort(idx)
    idx, vals = idx[order], values[mask][order]
    starts = np.r_[0, np.flatnonzero(np.diff(idx)) + 1]
    for st, en in zip(starts, np.r_[starts[1:], len(idx)]):
        out_.flat[idx[st]] = fn(vals[st:en])
    return out_

ground = cell_stat(up, V[:, 2], np.median)
observed = ~np.isnan(ground)
_, (ri, ci) = ndimage.distance_transform_edt(~observed, return_indices=True)
ground_z = ndimage.median_filter(ground[ri, ci], size=5)

# concrete, from the mean colour of each cell's upward-facing vertices: sunlit concrete is light beige, concrete in shade is grey; the
# dirt and grass beside the sidewalk are darker and more saturated (brown) or green
mean_c = np.stack([cell_stat(up, C[:, k], np.mean, fill=0.0) for k in range(3)], -1)
val = mean_c.max(-1)
sat = (val - mean_c.min(-1)) / np.maximum(val, 1e-6)
concrete = observed & (sat < 0.33) & (mean_c[..., 0] >= 0.97 * mean_c[..., 1]) & ((val > 0.55) | (sat < 0.2))

# obstacles: vertices 0.15 - 1.0 m above the ground of their cell
h = V[:, 2] - ground_z[rc[:, 0], rc[:, 1]]
obstacle = cell_stat((h > 0.15) & (h < 1.0), np.ones(len(V)), len, fill=0) > 2

# the path we walked, on the ground
cams = np.array([np.array(f["c2w"])[:3, 3] for f in frames])
path = savgol_filter(cams[:, :2], 51, 2, axis=0)
pr = np.floor((path - origin) / a.res).astype(int)[:, ::-1]

walk = ndimage.binary_fill_holes(ndimage.binary_closing(concrete, iterations=3))
walk = ndimage.binary_opening(walk & ~obstacle, iterations=1)
lab, _ = ndimage.label(walk)
keep = set(lab[pr[:, 0], pr[:, 1]].tolist()) - {0}
walkable = np.isin(lab, list(keep))
print(f"grid {shape[1]}x{shape[0]} at {a.res} m: {walkable.sum() * a.res ** 2:.1f} m^2 walkable "
      f"({observed.mean() * 100:.0f}% of cells observed)")
np.savez(os.path.join(out, "grid.npz"), ground_z=ground_z.astype(np.float32), walkable=walkable,
         origin_xy=origin.astype(np.float64), resolution_m=np.array([a.res]))

# ---------------------------------------------------------------- the sidewalk centre line along our path
arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
stations = np.arange(0.5, arc[-1] - 0.5, 0.5)
P = np.stack([np.interp(stations, arc, path[:, 0]), np.interp(stations, arc, path[:, 1])], 1)
T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
Nrm = np.stack([-T[:, 1], T[:, 0]], 1)
clearance = ndimage.distance_transform_edt(walkable & ~ndimage.binary_dilation(obstacle)) * a.res   # metres to the nearest edge/obstacle
centre = []
for p, n in zip(P, Nrm):
    offs = np.arange(-2.5, 2.5001, a.res / 2)
    q = p + offs[:, None] * n
    r_ = np.floor((q - origin) / a.res).astype(int)[:, ::-1]
    inside = (r_[:, 0] >= 0) & (r_[:, 0] < shape[0]) & (r_[:, 1] >= 0) & (r_[:, 1] < shape[1])
    ok = np.zeros(len(offs), bool)
    ok[inside] = walkable[r_[inside, 0], r_[inside, 1]]
    if not ok.any():
        centre.append(p); continue
    lab1, _ = ndimage.label(ok)
    seg = lab1 == (lab1[np.argmin(np.abs(offs))] or np.bincount(lab1[lab1 > 0]).argmax())
    # within the sidewalk's cross-section, the point farthest from its edges and from obstacles (ties: the middle)
    cl = np.where(seg, clearance[r_[:, 0].clip(0, shape[0] - 1), r_[:, 1].clip(0, shape[1] - 1)], -1.0)
    best = np.flatnonzero(cl >= cl.max() - 0.5 * a.res)
    centre.append(p + offs[best].mean() * n)
centre = savgol_filter(np.array(centre), 9, 2, axis=0)

sys.path.insert(0, a.nav)
from sim.scene import Scene as SimScene
shutil.copy(os.path.join(a.run, "splat.ply"), os.path.join(out, "splat.ply"))
sim = SimScene(a.root, a.scene, [])
heading = np.arctan2(*np.gradient(centre, axis=0)[:, ::-1].T)
hit = np.array([sim.in_collision(x, y, t) for (x, y), t in zip(centre, heading)])
off = np.array([not sim.on_walkable(x, y) for x, y in centre])
free = ~hit & ~off
print(f"centre line: {len(centre)} points every 0.5 m; in collision at {np.flatnonzero(hit).tolist()}, "
      f"off the sidewalk at {np.flatnonzero(off).tolist()}")

# a top-down picture of the grid, the path we walked and the centre line, for checking
img = np.zeros(shape + (3,), np.uint8)
img[observed] = (60, 60, 60); img[walkable] = (200, 200, 200); img[obstacle] = (220, 60, 60)
for q, col in ((path, (60, 120, 255)), (centre, (40, 200, 80))):
    r_ = np.floor((q - origin) / a.res).astype(int)
    img[r_[:, 1].clip(0, shape[0] - 1), r_[:, 0].clip(0, shape[1] - 1)] = col
for x, y in centre[hit]:
    r_ = np.floor((np.array([x, y]) - origin) / a.res).astype(int)
    img[r_[1], r_[0]] = (255, 0, 255)
Image.fromarray(img[::-1]).resize((shape[1] * 4, shape[0] * 4), Image.NEAREST).save(os.path.join(a.root, "grid_check.png"))


def route(rid, s0, s1):
    i0, i1 = int(np.searchsorted(stations, s0)), int(np.searchsorted(stations, s1))
    line = centre[i0:i1 + 1]
    seg = np.diff(line, axis=0)
    yaw = np.arctan2(seg[:, 1], seg[:, 0])
    turn = np.degrees(np.angle(np.exp(1j * (yaw[-1] - yaw[0]))))
    assert free[i0:i1 + 1].all(), f"route {rid} crosses an obstacle or leaves the sidewalk"
    return dict(route_id=rid, start=line[0].tolist(), yaw=float(yaw[0]), end=line[-1].tolist(),
                length=float(np.linalg.norm(seg, axis=1).sum()), turn_deg=float(turn), centerline=line.tolist())


L = stations[-1]
# the goal image is rendered at the end of a route looking ahead, so routes end a few metres before the end of the scan (what the phone
# saw beyond its last position is only a few metres deep). One route over the whole path, and its first and second ~60%.
# Routes start at least 1 m in, and after the last blocked point of the first few metres (the ground under where the phone
# started was never in view).
start = max(1.0, max([stations[i] + 0.5 for i in np.flatnonzero(~free) if stations[i] < 3.0], default=0.0))
end = L - a.end_margin
episodes = [route(f"{a.scene}_full", start, end), route(f"{a.scene}_0", start, start + 0.6 * (end - start)),
            route(f"{a.scene}_1", end - 0.6 * (end - start), end)]
camera = json.load(open(os.path.join(a.nav, "evaluation-scenes", "dev.json")))["camera"]
json.dump(dict(camera=camera, scenes={a.scene: dict(id=a.scene, episodes=episodes)}),
          open(os.path.join(a.root, "evaluation-scenes", "ec.json"), "w"), indent=1)
for e in episodes:
    print(f"route {e['route_id']}: {e['length']:.1f} m, turn {e['turn_deg']:.0f} deg")
