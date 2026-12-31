"""Extra credit, step 1: convert a Stray Scanner recording (iPhone LiDAR) into a gsmini scene.

    python extra_credit/stray_to_scene.py --raw <stray folder> --out data/ec_sidewalk

Stray Scanner writes rgb.mp4 (1920x1440, one frame per row of odometry.csv), odometry.csv (per-frame camera-to-world pose from ARKit,
already in the OpenCV camera convention, and per-frame intrinsics), depth/*.png (LiDAR depth, 256x192, uint16 mm) and
confidence/*.png (0/1/2). This script writes the gsmini layout of README Section 11:

    images/<i>.jpg      frames, rotated upright (the phone was held in portrait; the sensor records landscape)
    cameras.json        K, c2w (OpenCV), time; world frame in metres with z up (ARKit's is y up); splits train / val (every 8th)
    depth/<i>.npy       LiDAR depth in metres, rotated like the image, 0 where the confidence is below 2
    points.npz          initial points: high-confidence LiDAR depth of every 2nd frame, back-projected and coloured, on a 2 cm grid
"""
import argparse, json, os
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--downscale", type=int, default=2, help="image size = 1920x1440 / this")
ap.add_argument("--max-depth", type=float, default=8.0, help="LiDAR points farther than this are not used for the init cloud")
ap.add_argument("--voxel", type=float, default=0.02)
ap.add_argument("--every", type=int, default=1, help="keep every n-th video frame (3 for a 60 fps recording)")
a = ap.parse_args()

odo = np.genfromtxt(os.path.join(a.raw, "odometry.csv"), delimiter=",", skip_header=1)[:, :13]   # newer versions add distortion columns
n = len(odo)
W0, H0 = 1920, 1440

# --- frames from the video (one per odometry row) ---
import subprocess, imageio_ffmpeg
# the video has a variable frame rate: decode with timestamps passed through, so that no frame is duplicated or dropped.
# Frames are streamed (a 60 fps recording does not fit in memory) and only every `--every`-th is kept.
cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", os.path.join(a.raw, "rgb.mp4"),
       "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
probe = subprocess.run([cmd[0], "-v", "error", "-i", cmd[4], "-fps_mode", "passthrough", "-f", "framecrc", "-"],
                       capture_output=True, check=True, text=True).stdout
nframes = sum(1 for l in probe.splitlines() if l and not l.startswith("#"))
# Our recordings have one frame fewer than poses. Matching the edges of LiDAR depth row i against video frame i+s gave a clear peak at
# s = -1 over the whole recording (every 50-frame window), i.e. the video lacks the frame of the first pose: frame j <-> row j+1.
if nframes == n - 1:
    shift = 1
    print("video has one frame fewer than poses: pairing video frame j with pose/depth row j+1")
else:
    assert nframes == n, f"{nframes} video frames but {n} poses"
    shift = 0
keep = list(range(0, nframes, a.every))
rows = [j + shift for j in keep]


def iter_frames():
    """(row, frame) for the kept video frames, decoded one at a time."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = H0 * W0 * 3
    kept = set(keep)
    for j in range(nframes):
        buf = proc.stdout.read(size)
        assert len(buf) == size, f"short read at frame {j}"
        if j in kept:
            yield j + shift, np.frombuffer(buf, np.uint8).reshape(H0, W0, 3)
    proc.stdout.close(); proc.wait()


# --- which way is up in the image: gravity (ARKit world +y) seen from the camera ---
R_all = Rotation.from_quat(odo[:, 5:9]).as_matrix()               # camera-to-world rotations (OpenCV camera axes)
up_cam = np.median(np.einsum("nji,j->ni", R_all, [0.0, 1.0, 0.0]), axis=0)   # R^T @ up
# image "up" is -y_cam. Rotate the image so that the camera's up direction becomes -y.
if abs(up_cam[0]) > abs(up_cam[1]):
    k = -1 if up_cam[0] < 0 else 1                                 # up points to image left -> rotate clockwise (k=-1)
else:
    k = 0 if up_cam[1] < 0 else 2
print(f"gravity in camera frame {np.round(up_cam, 2)} -> np.rot90 k={k}")


def rot_image(img):
    return np.ascontiguousarray(np.rot90(img, k=k))


def rot_K_Q(fx, fy, cx, cy, w, h):
    """Intrinsics after rotating a w x h image by np.rot90(k), and Q with p_new = Q @ p_old (camera coordinates)."""
    if k == 0:
        return (fx, fy, cx, cy, w, h), np.eye(3)
    if k == -1:   # clockwise: u' = h - v, v' = u
        return (fy, fx, h - cy, cx, h, w), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    if k == 1:    # counter-clockwise: u' = v, v' = w - u
        return (fy, fx, cy, w - cx, h, w), np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    return (fx, fy, w - cx, h - cy, w, h), np.diag([-1.0, -1.0, 1.0])


M = np.eye(4)
M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]                    # ARKit world (y up) -> z up
start = (M @ np.r_[odo[rows[0], 2:5], 1])[:3]
M[:2, 3] = -start[:2]                                              # origin below the first camera (x, y); z keeps ARKit's

os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
os.makedirs(os.path.join(a.out, "depth"), exist_ok=True)
ds = a.downscale
out_frames, pts, cols = [], [], []
t0 = odo[rows[0], 0]
for fi, (i, frame) in enumerate(iter_frames()):
    fx, fy, cx, cy = odo[i, 9:13]
    (fx2, fy2, cx2, cy2, w2, h2), Q = rot_K_Q(fx, fy, cx, cy, W0, H0)
    c2w = np.eye(4)
    c2w[:3, :3] = R_all[i]
    c2w[:3, 3] = odo[i, 2:5]
    Qi = np.eye(4); Qi[:3, :3] = Q.T                                # p_old = Q^T p_new
    c2w_new = M @ c2w @ Qi
    img = rot_image(frame)
    name = f"{i:06d}"
    Image.fromarray(img).resize((w2 // ds, h2 // ds), Image.LANCZOS).save(os.path.join(a.out, "images", name + ".jpg"), quality=95)
    K = [[fx2 / ds, 0, cx2 / ds], [0, fy2 / ds, cy2 / ds], [0, 0, 1]]
    out_frames.append(dict(file=f"images/{name}.jpg", w=w2 // ds, h=h2 // ds, K=K, c2w=c2w_new.tolist(), camera="iphone",
                           time=float(odo[i, 0] - t0)))

    depth = np.asarray(Image.open(os.path.join(a.raw, "depth", name + ".png")), np.float32) / 1000.0
    conf = np.asarray(Image.open(os.path.join(a.raw, "confidence", name + ".png")))
    depth[conf < 2] = 0
    depth_r = rot_image(depth)
    np.save(os.path.join(a.out, "depth", name + ".npy"), depth_r.astype(np.float16))

    if fi % 2 == 0:                                                             # init cloud: back-project the rotated depth with the rotated K
        dh, dw = depth_r.shape
        s = dw / w2
        v, u = np.nonzero((depth_r > 0) & (depth_r < a.max_depth))
        z = depth_r[v, u]
        x = ((u + 0.5) - cx2 * s) / (fx2 * s) * z
        y = ((v + 0.5) - cy2 * s) / (fy2 * s) * z
        P = np.stack([x, y, z], 1) @ c2w_new[:3, :3].T + c2w_new[:3, 3]
        ui = np.clip(((u + 0.5) / s).astype(int), 0, w2 - 1)
        vi = np.clip(((v + 0.5) / s).astype(int), 0, h2 - 1)
        pts.append(P.astype(np.float32)); cols.append(img[vi, ui])

# --- init cloud on a voxel grid (mean colour per voxel) ---
P = np.concatenate(pts); C = np.concatenate(cols).astype(np.float64)
key = np.floor(P / a.voxel).astype(np.int64)
_, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
inv = inv.ravel()
xyz = np.zeros((cnt.size, 3)); rgb = np.zeros((cnt.size, 3))
np.add.at(xyz, inv, P); np.add.at(rgb, inv, C)
xyz /= cnt[:, None]; rgb /= cnt[:, None]
np.savez(os.path.join(a.out, "points.npz"), xyz=xyz.astype(np.float32), rgb=rgb.clip(0, 255).astype(np.uint8))

idx = list(range(len(rows)))
meta = dict(name="ec_sidewalk", units="metres",
            note="Stray Scanner (iPhone LiDAR) recording; ARKit poses; world z up, origin below the first camera")
json.dump(dict(meta=meta, frames=out_frames,
               splits=dict(train=[i for i in idx if i % 8], val=idx[::8], all=idx)),
          open(os.path.join(a.out, "cameras.json"), "w"))
print(f"wrote {len(rows)} frames ({out_frames[0]['w']}x{out_frames[0]['h']}) and {len(xyz):,} init points to {a.out}")
