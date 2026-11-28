"""Real-data CUDA runs on Colab (T4), to compare with the same runs on the Mac.  Original code, plain `python <course script>`.

    # /content/bundle = gsplat wheel + code/ + data_archives/part{2,3,4}.tar.gz
    python /content/bundle/code/gsmini_mps/tests/colab_real.py /content/bundle [part3 part4 part2 ...]

Rebuilds the Colab-2026.07 Python stack if needed (as colab_validate.py), installs as gs.ipynb does, extracts the data, then runs:
test_real_geometry.py on the parts' cameras/points, and the parts' baselines with the course's default settings.  Writes logs and
metrics to <bundle>/real_out/.
"""
import os
import subprocess
import sys
import time

B = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/content/bundle")
PARTS = [a for a in sys.argv[2:] if a.startswith("part")] or ["part3", "part4", "part2"]
if "--in-venv" not in sys.argv:
    import torch as _t
    if sys.version_info[:2] != (3, 12) or not _t.__version__.startswith("2.11."):
        V = "/content/venv312"
        if not os.path.exists(f"{V}/bin/python"):
            r = subprocess.run(f"(command -v uv || {sys.executable} -m pip install -q uv) && uv venv -q --seed --python 3.12 {V} && "
                               f"uv pip install -q --python {V}/bin/python torch==2.11.0 torchvision==0.26.0 "
                               f"--index-url https://download.pytorch.org/whl/cu128 && "
                               f"uv pip install -q --python {V}/bin/python numpy scipy matplotlib pillow opencv-python-headless "
                               f"'transformers>=4.45' tqdm", shell=True)
            if r.returncode:
                sys.exit("could not build the runtime-2026.07 venv")
        os.execv(f"{V}/bin/python", [f"{V}/bin/python", os.path.abspath(__file__), B, *PARTS, "--in-venv"])

CODE = os.path.join(B, "code")
OUT = os.path.join(B, "real_out")
os.makedirs(OUT, exist_ok=True)
PY = sys.executable


def sh(name, cmd):
    t = time.time()
    log = os.path.join(OUT, name.replace(" ", "_").replace("/", "_") + ".log")
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=CODE, shell=isinstance(cmd, str), stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, "PYTHONWARNINGS": "ignore"})
    tail = open(log).read().strip().splitlines()[-3:]
    print(f"[{'PASS' if p.returncode == 0 else 'FAIL'}] {name} ({time.time() - t:.0f}s): {' | '.join(tail)[-400:]}", flush=True)


sh("install", f"{PY} -m pip install -q '{B}/gsplat-1.5.3-cp312-cp312-linux_x86_64.whl' && {PY} -m pip install -q -r requirements-colab.txt"
              f" && {PY} -c \"import torch, gsplat; print(torch.__version__, gsplat.__file__)\"")
sh("extract data", f"mkdir -p data && for p in {' '.join(p[-1] for p in PARTS)}; do tar xzf {B}/data_archives/part$p.tar.gz -C data; done && ls data")
SCENES = {"part1": "part1_garden", "part2": "part2_room", "part3": "part3_wanderland", "part4": "part4_robot"}
for p in PARTS:
    if p != "part4":   # part4 has no points.npz
        sh(f"real geometry {p}", [PY, "gsmini_mps/tests/test_real_geometry.py", "--device", "cuda", "--data", f"data/{SCENES[p]}",
                                  "--downscale", "4", "--views", "4"])
for p in PARTS:
    extra = ["--loss", "none"] if p == "part2" else []
    sh(f"{p} baseline", [PY, "gsmini_mps/tests/profile_run.py", "--device", "cuda", f"{p}/train.py", *extra, "--out", f"runs/{p}_base_cuda"])
    sh(f"copy {p}", f"mkdir -p {OUT}/{p}_base_cuda && cp runs/{p}_base_cuda/metrics.json {OUT}/{p}_base_cuda/ && "
                    f"cp runs/{p}_base_cuda/gaussians.pt {OUT}/{p}_base_cuda/ && cp -r runs/{p}_base_cuda/renders {OUT}/{p}_base_cuda/")
if "part3" in PARTS:
    sh("part3 pose-opt", [PY, "gsmini_mps/tests/profile_run.py", "--device", "cuda", "part3/train.py", "--pose-opt", "--out", "runs/part3_poseopt_cuda"])
    sh("copy part3 pose-opt", f"mkdir -p {OUT}/part3_poseopt_cuda && cp runs/part3_poseopt_cuda/metrics.json {OUT}/part3_poseopt_cuda/")
print("REAL DONE")
