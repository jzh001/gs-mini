"""Run every assignment script for real (short schedules) on synthetic scenes, on the selected backend.

    python gsmini_mps/tests/run_scripts.py --device mps      [--steps 600] [--out work/script_runs]
    python gsmini_mps/tests/run_scripts.py --device cuda

Creates the synthetic scenes if needed (make_synthetic_scene.py), then runs part1 train + render_video + export_ply, part2 train
(--loss none, and --loss l1 through part2_l1_contract.py: the TODO is not implemented), part2/check_losses.py (expected to report the
missing TODO), part2/gen_depth.py --size small, part3 train (default and --pose-opt) + check_goal, part4 train (random init and
--init file) + check_goal.  Prints PASS/FAIL per command, and the metrics, time and peak memory of every training run.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, CODE)
from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps)

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--out", default=os.path.join(CODE, "work", "script_runs"))
ap.add_argument("--syn", default=os.path.join(CODE, "work", "syn"))
ap.add_argument("--skip-gen-depth", action="store_true", help="skip part2/gen_depth.py (downloads Depth Anything V2 small)")
a = ap.parse_args()
DEV = compat.device()
PY = sys.executable
O, SY, N = a.out, a.syn, str(a.steps)
os.makedirs(O, exist_ok=True)
env = {**os.environ, "PYTHONWARNINGS": "ignore"}
results = []


def run(name, args, expect_rc=0, must_contain=None):
    t = time.time()
    if args[0].startswith("gsmini_mps/"):          # our own test scripts take --device
        cmd = [PY] + args + ["--device", DEV]
    elif DEV == "cuda":                            # course scripts on CUDA: exactly the course command
        cmd = [PY] + args
    else:                                          # course scripts on the Mac: unchanged, through the launcher
        cmd = [PY, "mps_run.py", "--device", DEV] + args
    p = subprocess.run(cmd, cwd=CODE, capture_output=True, text=True, env=env)
    out = p.stdout + p.stderr
    ok = (expect_rc is None or p.returncode == expect_rc) and (must_contain is None or must_contain in out)
    results.append((name, ok))
    tail = [l for l in out.strip().splitlines() if l.strip()][-1:] or [""]
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  [{time.time() - t:.0f}s]  rc={p.returncode}  {tail[0][:200]}", flush=True)
    if not ok:
        print("\n".join(out.strip().splitlines()[-25:]))
    return out


def metrics(run_dir):
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    return {k: ({a_: round(b, 4) for a_, b in v.items()} if isinstance(v, dict) else v) for k, v in m.items()}


print("backend:", compat.describe())
for k in ("part1", "part2", "part3", "part4"):
    if not os.path.exists(os.path.join(SY, k, "cameras.json")):
        run(f"make synthetic {k}", ["gsmini_mps/tests/make_synthetic_scene.py", "--kind", k, "--out", os.path.join(SY, k)])

run("part1/train.py", ["part1/train.py", "--data", f"{SY}/part1", "--steps", N, "--out", f"{O}/p1"])
run("part1/render_video.py", ["part1/render_video.py", "--run", f"{O}/p1", "--data", f"{SY}/part1", "--frames", "24"], must_contain="wrote")
run("export_ply.py", ["export_ply.py", "--run", f"{O}/p1", "--out", f"{O}/p1/export.ply"], must_contain="wrote")
run("part2/check_losses.py (TODO not done: must say so)", ["part2/check_losses.py"], expect_rc=1, must_contain="NOT IMPLEMENTED YET")
run("part2/train.py --loss none", ["part2/train.py", "--loss", "none", "--data", f"{SY}/part2", "--steps", N, "--out", f"{O}/p2_none",
                                   "--n-random", "2000"])
run("part2 --loss l1 path (contract stand-in)", ["gsmini_mps/tests/part2_l1_contract.py", "--data", f"{SY}/part2", "--steps", N,
                                                 "--out", f"{O}/p2_l1", "--n-random", "2000"], must_contain="CONTRACT OK")
if not a.skip_gen_depth:
    run("part2/gen_depth.py --size small", ["part2/gen_depth.py", "--data", f"{SY}/part2", "--size", "small"])
run("part3/train.py (baseline flags)", ["part3/train.py", "--data", f"{SY}/part3", "--steps", "7000" if a.steps >= 7000 else N,
                                        "--out", f"{O}/p3_base"])
run("part3/train.py --pose-opt --refine-every 200", ["part3/train.py", "--data", f"{SY}/part3", "--steps", N, "--pose-opt",
                                                     "--refine-every", "200", "--out", f"{O}/p3_try"])
if a.steps < 7000:   # a short baseline must be refused (the check insists on the default 7000 steps)
    run("part3/check_goal.py (refuses a non-7000-step baseline)", ["part3/check_goal.py", "--baseline", f"{O}/p3_base",
                                                                   "--mine", f"{O}/p3_try"], expect_rc=1, must_contain="7000")
else:
    run("part3/check_goal.py", ["part3/check_goal.py", "--baseline", f"{O}/p3_base", "--mine", f"{O}/p3_try"],
        expect_rc=None, must_contain="baseline")
run("part4/train.py (random init)", ["part4/train.py", "--data", f"{SY}/part4", "--steps", N, "--n-init", "20000", "--out", f"{O}/p4_base"])
import numpy as np  # noqa: E402
p = np.load(f"{SY}/part4/points.npz")
np.savez(f"{O}/my_init.npz", xyz=p["xyz"], rgb=p["rgb"])
run("part4/train.py --init file", ["part4/train.py", "--data", f"{SY}/part4", "--steps", N, "--init", "file", "--init-file",
                                   f"{O}/my_init.npz", "--out", f"{O}/p4_mine"])
run("part4/check_goal.py", ["part4/check_goal.py", "--mine", f"{O}/p4_mine", "--baseline", f"{O}/p4_base"],
    expect_rc=0, must_contain="GOAL")

print("\nmetrics of the training runs:")
for r in ("p1", "p2_none", "p2_l1", "p3_base", "p3_try", "p4_base", "p4_mine"):
    try:
        print(f"  {r:8s} {json.dumps(metrics(os.path.join(O, r)))}")
    except Exception as e:
        print(f"  {r:8s} (no metrics: {e})")
print(f"\n{sum(ok for _, ok in results)}/{len(results)} script runs passed")
sys.exit(0 if all(ok for _, ok in results) else 1)
