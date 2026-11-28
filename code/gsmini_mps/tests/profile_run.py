"""Run a course script like mps_run.py does, and report wall time and peak GPU memory (sampled every 0.5 s).

    python gsmini_mps/tests/profile_run.py [--device auto|mps|cuda] part1/train.py --out runs/p1_base

MPS: peak of torch.mps.driver_allocated_memory() (everything the Metal driver holds for this process) and of
current_allocated_memory() (live tensors).  CUDA: torch.cuda.max_memory_allocated / max_memory_reserved.
"""
import os
import runpy
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, CODE)
import torch  # noqa: E402

import gsmini_mps  # noqa: E402

args = sys.argv[1:]
dev = "auto"
if args and args[0] == "--device":
    dev, args = args[1], args[2:]
script = os.path.abspath(os.path.join(CODE, args[0]) if not os.path.isabs(args[0]) else args[0])
dev = gsmini_mps.activate(dev, script_dir=os.path.dirname(script))
peak = {"driver": 0.0, "tensors": 0.0}
stop = False


def sample():
    while not stop:
        if dev == "mps":
            peak["driver"] = max(peak["driver"], torch.mps.driver_allocated_memory() / 2**30)
            peak["tensors"] = max(peak["tensors"], torch.mps.current_allocated_memory() / 2**30)
        time.sleep(0.5)


threading.Thread(target=sample, daemon=True).start()
t0 = time.time()
sys.argv = [script] + args[1:]
sys.path[0] = os.path.dirname(script)
try:
    runpy.run_path(script, run_name="__main__")
finally:
    stop = True
    if dev == "cuda":
        peak = {"tensors": torch.cuda.max_memory_allocated() / 2**30, "driver": torch.cuda.max_memory_reserved() / 2**30}
    print(f"PROFILE device={dev} wall={time.time() - t0:.0f}s peak_gpu_mem_driver={peak['driver']:.2f}GB "
          f"peak_tensors={peak['tensors']:.2f}GB", flush=True)
