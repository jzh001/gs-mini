"""CUDA validation on Google Colab (T4), run from the VM.  Uses the ORIGINAL code path: gsmini_mps.activate() is a no-op on CUDA.

    # bundle = the repository's code/ folder + gs.ipynb + the gsplat wheel + work/syn + work/xplat (MPS results), unzipped to /content/bundle
    python /content/bundle/code/gsmini_mps/tests/colab_validate.py /content/bundle

Steps (each logged as PASS/FAIL into <bundle>/colab_report.json):
  1. install exactly as gs.ipynb does (the course's precompiled gsplat wheel + requirements-colab.txt) and run the original check_setup.py
  2. test_rasterizer.py --device cuda   (gsplat 1.5.3 CUDA kernels vs the float64 reference) and a direct CUDA-vs-MPS comparison
  3. test_components.py --device cuda
  4. run_scripts.py --device cuda       (every course script, run with plain `python script`)
  5. cross-platform: evaluate the MPS-trained checkpoint on CUDA; train the same scene on CUDA (seed 0, 3000 steps)
"""
import json
import os
import subprocess
import sys
import time

B = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "/content/bundle")

# The course's precompiled gsplat wheel is for Colab runtime 2026.07 (Python 3.12, torch 2.11).  A VM from the `colab` CLI gets the
# latest runtime instead, so re-create that runtime's Python stack in a venv first (the course's own install step still follows).
if "--in-venv" not in sys.argv:
    import torch as _t
    if sys.version_info[:2] != (3, 12) or not _t.__version__.startswith("2.11."):
        V = "/content/venv312"
        print(f"runtime has Python {sys.version.split()[0]} / torch {_t.__version__}: building a Python 3.12 + torch 2.11 venv "
              f"(= Colab runtime 2026.07) in {V}", flush=True)
        r = subprocess.run(f"(command -v uv || {sys.executable} -m pip install -q uv) && uv venv -q --seed --python 3.12 {V} && "
                           f"uv pip install -q --python {V}/bin/python torch==2.11.0 torchvision==0.26.0 "
                           f"--index-url https://download.pytorch.org/whl/cu128 && "
                           f"uv pip install -q --python {V}/bin/python numpy scipy matplotlib pillow opencv-python-headless "
                           f"'transformers>=4.45' tqdm", shell=True)
        if r.returncode:
            sys.exit("could not build the runtime-2026.07 venv")
        os.execv(f"{V}/bin/python", [f"{V}/bin/python", os.path.abspath(__file__), B, "--in-venv"])
CODE = os.path.join(B, "code")
X = os.path.join(CODE, "work", "xplat")
REPORT = {"steps": []}
PY = sys.executable


def sh(name, cmd, cwd=CODE, ok_rc=(0,)):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True,
                       env={**os.environ, "PYTHONWARNINGS": "ignore"})
    out = (p.stdout + p.stderr).strip()
    ok = p.returncode in ok_rc
    REPORT["steps"].append(dict(name=name, ok=ok, rc=p.returncode, seconds=round(time.time() - t, 1), tail=out[-6000:]))
    print(f"\n===== [{'PASS' if ok else 'FAIL'}] {name}  ({time.time() - t:.0f}s, rc={p.returncode})\n{out[-3000:]}", flush=True)
    json.dump(REPORT, open(os.path.join(B, "colab_report.json"), "w"), indent=1)
    return out


sh("environment", "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; python -c \"import sys, torch; "
   "print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))\"")
# 1. as gs.ipynb: the precompiled wheel (runtime 2026.07: Python 3.12 + torch 2.11) + requirements-colab.txt, then check_setup.py
sh("install gsplat wheel + requirements-colab.txt (as gs.ipynb)",
   f"{PY} -m pip install -q '{B}/gsplat-1.5.3-cp312-cp312-linux_x86_64.whl' && {PY} -m pip install -q -r requirements-colab.txt "
   f"&& {PY} -c \"import importlib.metadata as m; print('gsplat', m.version('gsplat')); import gsplat, os; print(gsplat.__file__)\"")
sh("original check_setup.py", [PY, "check_setup.py"])
# 2. rasterizer
sh("test_rasterizer.py --device cuda", [PY, "gsmini_mps/tests/test_rasterizer.py", "--device", "cuda", "--save", f"{X}/raster_cuda.pt"])
sh("CUDA vs MPS rasterizer outputs (same inputs)", [PY, "-c", f"""
import torch
c = torch.load('{X}/raster_cuda.pt', weights_only=False); m = torch.load('{X}/raster_mps.pt', weights_only=False)
print('cuda:', c['backend']); print('mps :', m['backend'])
worst = 0.0
for a, b in zip(c['cases'], m['cases']):
    assert a['case'][:6] == b['case'][:6]
    ga, gb = a['got'], b['got']
    line = dict(out=(ga['out'] - gb['out']).abs().max().item(), alpha=(ga['alpha'] - gb['alpha']).abs().max().item(),
                radii=int((ga['radii'] != gb['radii']).any(-1).sum()))
    for k in ('means', 'quats', 'scales', 'opacities', 'colors', 'viewmat'):
        x, y = ga['g_' + k], gb['g_' + k]
        line['g_' + k] = 0.0 if y.norm() == 0 else ((x - y).norm() / y.norm()).item()
    worst = max(worst, line['out'], line['alpha'], *[v for k, v in line.items() if k.startswith('g_')])
    print('case', a['case'][0], a['case'][5], ' '.join(f'{{k}}={{v:.1e}}' if isinstance(v, float) else f'{{k}}={{v}}' for k, v in line.items()))
print('worst CUDA-vs-MPS difference:', worst)
assert worst < 1e-2
"""])
# 3. components
sh("test_components.py --device cuda", [PY, "gsmini_mps/tests/test_components.py", "--device", "cuda", "--data", "work/syn/part3"])
# 4. every course script with plain python
sh("run_scripts.py --device cuda", [PY, "gsmini_mps/tests/run_scripts.py", "--device", "cuda", "--steps", "600"])
# 5. cross-platform
sh("evaluate the MPS-trained checkpoint on CUDA", [PY, "gsmini_mps/tests/eval_checkpoint.py", "--device", "cuda", "--run",
                                                  f"{X}/p1_mps", "--data", "work/syn/part1", "--json", f"{X}/eval_mpsckpt_on_cuda.json"])
sh("train the same scene on CUDA (part1/train.py, 3000 steps)", [PY, "part1/train.py", "--data", "work/syn/part1", "--steps", "3000",
                                                                 "--out", f"{X}/p1_cuda"])
sh("summary", [PY, "-c", f"""
import json
m = json.load(open('{X}/p1_mps/metrics.json')); c = json.load(open('{X}/p1_cuda/metrics.json'))
e1 = json.load(open('{X}/eval_mpsckpt_on_mps.json')); e2 = json.load(open('{X}/eval_mpsckpt_on_cuda.json'))
print('train on MPS :', m['val'], m['num_gaussians'], m['train_time_s'])
print('train on CUDA:', c['val'], c['num_gaussians'], c['train_time_s'])
print('MPS checkpoint evaluated on MPS :', e1['val'])
print('MPS checkpoint evaluated on CUDA:', e2['val'])
import numpy as np
r1 = np.load('{X}/eval_mpsckpt_on_mps_renders.npz'); r2 = np.load('{X}/eval_mpsckpt_on_cuda_renders.npz')
print('max |render MPS - render CUDA| of the same checkpoint:', max(float(np.abs(r1[k] - r2[k]).max()) for k in r1.files))
"""])
print("\nRESULT:", sum(s["ok"] for s in REPORT["steps"]), "/", len(REPORT["steps"]), "steps passed")
