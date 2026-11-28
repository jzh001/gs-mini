"""Smoke / equivalence tests of everything around the rasterizer, on the selected backend.  No assignment TODO is used or solved.

    python gsmini_mps/tests/test_components.py --device mps        (needs: python gsmini_mps/tests/make_synthetic_scene.py --kind part3 ...)
    python gsmini_mps/tests/test_components.py --device cuda

Prints one PASS / FAIL line per check and exits non-zero if any check fails.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _setup import compat  # noqa: E402  (reads --device, activates gsmini_mps)
from gsmini import Config, Evaluator, Scene, Trainer, export_ply  # noqa: E402
from gsmini.camopt import CamOpt, so3_exp  # noqa: E402
from gsmini.gs import Gaussians, render  # noqa: E402
from gsmini.metrics import ssim_loss_fn  # noqa: E402

ap = argparse.ArgumentParser()
from _setup import CODE  # noqa: E402
ap.add_argument("--data", default=os.path.join(CODE, "work", "syn", "part3"), help="a synthetic (or real) scene with masks")
a = ap.parse_args()
DEV = compat.device()
RESULTS = []


def check(name, fn):
    t = time.time()
    try:
        info = fn()
        RESULTS.append(True)
        print(f"[PASS] {name}" + (f": {info}" if info else "") + f"  [{time.time() - t:.1f}s]", flush=True)
    except Exception as e:
        import traceback
        RESULTS.append(False)
        print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(limit=3)


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


print("backend:", compat.describe())
scene = Scene(a.data)
TRAIN = "train" if "train" in scene.splits else "train_front"
EVAL = [s for s in scene.splits if s.startswith("val")]


# ---------------------------------------------------------------- 1. device selection
def t_device():
    """mps_run.py: auto picks the GPU, passes the script its own arguments untouched, makes gsmini's defaults the device,
    and refuses an unavailable or unknown backend with a clear message."""
    py = sys.executable
    with tempfile.TemporaryDirectory() as d:
        probe = os.path.join(d, "probe.py")
        open(probe, "w").write("import sys, inspect; sys.path.insert(0, %r)\n"
                               "from gsmini import Trainer, Scene\n"
                               "print(inspect.signature(Trainer.__init__).parameters['device'].default,"
                               " inspect.signature(Scene.get).parameters['device'].default, sys.argv[1:])\n" % CODE)
        launch = lambda *x: subprocess.run([py, os.path.join(CODE, "mps_run.py"), *x], capture_output=True, text=True)
        want = DEV
        other = "cuda" if want == "mps" else "mps"
        out = launch(probe, "--out", "x", "--steps", "5")
        expect(out.stdout.strip().endswith(f"{want} {want} ['--out', 'x', '--steps', '5']"), f"auto: {out.stdout} {out.stderr[-400:]}")
        out = launch("--device", want, probe, "--device-like", "y")
        expect(out.stdout.strip().endswith(f"{want} {want} ['--device-like', 'y']"), f"--device {want}: {out.stdout}")
        out = launch("--device", other, probe)
        expect(out.returncode != 0 and "requested" in out.stderr, f"--device {other} must fail clearly: rc={out.returncode}")
        out = launch("--device", "cpu", probe)
        expect(out.returncode != 0 and "must be one of" in out.stderr, "--device cpu must be refused")
    return (f"auto -> {want}; gsmini device defaults -> {want}; script arguments untouched; --device {other} and cpu refused "
            f"with a clear error")


check("device selection", t_device)


# ---------------------------------------------------------------- 2. one training step: callbacks, gradients
def t_callbacks():
    seen = {}

    def extra_loss(ctx):        # a TEST callback (not an assignment solution): checks the contract and adds a tiny opacity term
        r, b = ctx["render"], ctx["batch"]
        h, w = b["h"], b["w"]
        expect(r["rgb"].shape == (h, w, 3) and r["depth"].shape == (h, w) and r["alpha"].shape == (h, w), "render shapes")
        expect(b["image"].shape == (h, w, 3) and b["K"].shape == (3, 3) and b["w2c"].shape == (4, 4), "batch shapes")
        for t in (r["rgb"], r["depth"], r["alpha"], b["image"], b["K"], b["w2c"], b["c2w"]):
            expect(t.device.type == torch.device(DEV).type and t.dtype == torch.float32, f"tensor on {t.device} {t.dtype}")
        expect(b["mask"] is None or (b["mask"].dtype == torch.bool and b["mask"].shape == (h, w)), "mask")
        expect(r["depth"].requires_grad and r["alpha"].requires_grad, "depth / alpha must be differentiable")
        expect(isinstance(ctx["gaussians"], Gaussians) and ctx["steps"] == 40 and ctx["scene"] is scene, "ctx fields")
        expect("means2d" in r["info"] and "radii" in r["info"], "info")
        seen["n"] = seen.get("n", 0) + 1
        term = 1e-3 * ((r["alpha"] - 1.0) ** 2).mean()
        return term, {"t_alpha": term.item()}

    with tempfile.TemporaryDirectory() as d:
        cfg = Config(steps=40, train_split=TRAIN, eval_splits=EVAL)
        tr = Trainer(scene, cfg, d, extra_loss=extra_loss)
        # capture the gradients of one step by running it by hand, the way Trainer.train does
        i = tr.train_ids[0]
        b = scene.get(i, tr.dev)
        r = render(tr.g, b["w2c"], b["K"], b["w"], b["h"], 3)
        tr.strategy.step_pre_backward(tr.g.params, tr.opts, tr.state, 0, r["info"])
        loss = (r["rgb"] - b["image"]).abs().mean() + 0.2 * ssim_loss_fn(r["rgb"], b["image"])
        loss.backward()
        g = {k: v.grad for k, v in tr.g.params.items()}
        for k, v in g.items():
            expect(v is not None and torch.isfinite(v).all(), f"grad of {k} is missing or not finite")
            expect(v.abs().sum() > 0, f"grad of {k} is all zero")
        m2 = r["info"]["means2d"].grad
        expect(m2 is not None and torch.isfinite(m2).all() and m2.abs().sum() > 0, "means2d.grad (used by densification)")
        for p in tr.g.params.values():
            p.grad = None
        m = tr.train()
    expect(seen.get("n") == 40, f"extra_loss called {seen.get('n')} times, expected 40")
    expect(all(np.isfinite(v) for s in EVAL for v in m[s].values()), "metrics not finite")
    return f"extra_loss called 40x with the expected tensors; all 6 parameter grads + means2d.grad finite and non-zero"


check("training step, gradients and extra_loss callback", t_callbacks)


# ---------------------------------------------------------------- 3. densification + gsplat-1.5.3 strategy semantics
def t_densify():
    events = []
    from gsplat.strategy.default import DefaultStrategy
    og, op = DefaultStrategy._grow_gs, DefaultStrategy._prune_gs
    import gsplat.strategy.default as dmod
    oreset = dmod.reset_opa

    def grow(self, params, optimizers, state, step):
        n0 = len(params["means"]); d, s = og(self, params, optimizers, state, step)
        events.append(("grow", step, n0, d, s, len(params["means"]))); return d, s

    def prune(self, params, optimizers, state, step):
        n = op(self, params, optimizers, state, step); events.append(("prune", step, n, len(params["means"]))); return n

    def reset(**kw):
        events.append(("reset",)); return oreset(**kw)

    DefaultStrategy._grow_gs, DefaultStrategy._prune_gs = grow, prune
    import gsplat.strategy.ops as ops_mod
    ops_mod_reset = ops_mod.reset_opa
    try:
        dmod.reset_opa = reset
        if compat.is_mps():
            import gsmini_mps.strategy153 as s153
            s153.reset_opa = reset
        with tempfile.TemporaryDirectory() as d:
            # reset_every=600 < refine_stop: gsplat 1.5.3 still never resets (see gsmini_mps/strategy153.py)
            cfg = Config(steps=2400, train_split=TRAIN, eval_splits=EVAL, reset_every=600, refine_every=100, grow_grad2d=1e-4)
            tr = Trainer(scene, cfg, d)
            n0 = len(tr.g)
            tr.train()
            # optimizer state must follow the parameters through split / duplicate / prune
            for k, p in tr.g.params.items():
                st = tr.opts[k].state[p]
                expect(st["exp_avg"].shape == p.shape and st["exp_avg_sq"].shape == p.shape, f"Adam state of {k} out of sync")
    finally:
        DefaultStrategy._grow_gs, DefaultStrategy._prune_gs = og, op
        dmod.reset_opa = oreset
        if compat.is_mps():
            s153.reset_opa = ops_mod_reset
    grows = [e for e in events if e[0] == "grow"]
    prunes = [e for e in events if e[0] == "prune"]
    resets = [e for e in events if e[0] == "reset"]
    expect([e[1] for e in grows] == list(range(600, 1200, 100)), f"refinements at {[e[1] for e in grows]}")
    expect(sum(e[3] for e in grows) > 0, "no Gaussian was duplicated")
    expect(sum(e[4] for e in grows) > 0, "no Gaussian was split")
    expect(len(resets) == 0, f"opacity reset ran {len(resets)}x; gsplat 1.5.3 never runs it")
    return (f"{n0} -> {len(tr.g)} Gaussians; refinements at steps {[e[1] for e in grows]}; duplicated {sum(e[3] for e in grows)}, "
            f"split {sum(e[4] for e in grows)}, pruned {sum(e[2] for e in prunes)}; opacity resets: 0 (as gsplat 1.5.3); "
            f"Adam state in sync")


check("densification: duplicate / split / prune, opacity reset as gsplat 1.5.3", t_densify)


def t_strategy_semantics():
    """The opacity-reset condition and the strategy code path, unit-level, against the literal gsplat 1.5.3 expression."""
    from gsplat.strategy import DefaultStrategy
    s = DefaultStrategy(reset_every=3000, refine_stop_iter=5000)
    fired = [step for step in range(0, 9001, 1500) if (step % s.reset_every == 0 & step > 0)]
    expect(fired == [], "the 1.5.3 expression never fires")
    src = __import__("inspect").getsource(DefaultStrategy.step_post_backward)
    expect("step % self.reset_every == 0 & step > 0" in src, "step_post_backward is not the gsplat 1.5.3 code")
    flav = compat.gsplat_flavour()
    return f"{flav}: DefaultStrategy.step_post_backward is gsplat 1.5.3's (opacity reset never fires)"


check("DefaultStrategy.step_post_backward is gsplat 1.5.3's", t_strategy_semantics)


# ---------------------------------------------------------------- 4. camera pose optimisation + test-time pose refinement
def t_camopt():
    w = torch.tensor([0.01, -0.02, 0.03], device=DEV, requires_grad=True)
    R = so3_exp(w)
    Rc = torch.linalg.matrix_exp(torch.tensor([[0, -0.03, -0.02], [0.03, 0, -0.01], [0.02, 0.01, 0]], dtype=torch.float64))
    expect((R.detach().cpu().double() - Rc).abs().max() < 1e-6, "so3_exp differs from the CPU matrix_exp")
    R.sum().backward()
    expect(w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0, "so3_exp gradient")
    with tempfile.TemporaryDirectory() as d:
        cfg = Config(steps=200, train_split=TRAIN, eval_splits=EVAL, pose_opt=True, pose_lr=1e-3, eval_pose_refine=3)
        tr = Trainer(scene, cfg, d)
        expect(tr.camopt.frame.device.type == torch.device(DEV).type, "CamOpt on the wrong device")
        m = tr.train()
        moved = tr.camopt.frame.detach().abs().sum().item() + tr.camopt.cam.detach().abs().sum().item()
    expect(moved > 0, "pose corrections did not change")
    keys = sorted(m)
    expect(any(k.endswith("+poseTTA") for k in keys), "no +poseTTA metrics")
    return f"so3_exp matches CPU matrix_exp; pose corrections learned (|d|={moved:.3g}); metrics keys {keys[:4]}"


check("camera pose optimisation (--pose-opt) and test-time pose refinement", t_camopt)


# ---------------------------------------------------------------- 5. appearance callback (app_factory) and checkpoints
class _App(torch.nn.Module):      # a TEST appearance model: per-frame and per-camera colour gain
    def __init__(self, n, cidx, ncam):
        super().__init__()
        self.f = torch.nn.Parameter(torch.zeros(n, 3)); self.c = torch.nn.Parameter(torch.zeros(ncam, 3))
        self.register_buffer("cidx", torch.as_tensor(cidx))

    def forward(self, k, rgb):
        return rgb * torch.exp(self.f[k] + self.c[self.cidx[k]])

    def forward_eval(self, cam, rgb):
        return rgb * torch.exp(self.c[cam])

    def reg(self):
        return (self.f ** 2).mean()


def t_checkpoints():
    with tempfile.TemporaryDirectory() as d:
        cfg = Config(steps=60, train_split=TRAIN, eval_splits=EVAL)
        tr = Trainer(scene, cfg, d, app_factory=_App)
        m = tr.train()
        gp = os.path.join(d, "gaussians.pt")
        ck = torch.load(gp)                                    # exactly how the original scripts load it
        expect(all(v.device.type == "cpu" for v in ck.values()), "gaussians.pt must hold CPU tensors (device-independent)")
        expect(set(ck) == {"means", "scales", "quats", "opacities", "sh0", "shN"}, f"keys {set(ck)}")
        app = compat.load(os.path.join(d, "appearance.pt"))   # saved from the device: needs map_location to cross backends
        expect(all(v.device.type == "cpu" for v in app.values()), "appearance.pt with map_location=cpu")
        # reload on the device and render: identical to the trained model
        g = Gaussians(np.random.rand(8, 3).astype(np.float32), np.zeros((8, 3), np.float32), 3)
        for k in g.params:
            g.params[k] = torch.nn.Parameter(ck[k].to(DEV))
        b = scene.get(scene.indices(EVAL[0])[0])
        with torch.no_grad():
            r1 = render(tr.g, b["w2c"], b["K"], b["w"], b["h"], 3)["rgb"]
            r2 = render(g, b["w2c"], b["K"], b["w"], b["h"], 3)["rgb"]
        expect((r1 - r2).abs().max().item() == 0.0, "reloaded checkpoint renders differently")
        export_ply(ck, os.path.join(d, "x.ply"))
        expect(os.path.getsize(os.path.join(d, "x.ply")) > 1000, "ply")
        js = json.load(open(os.path.join(d, "metrics.json")))
        expect(js["steps"] == 60 and "num_gaussians" in js, "metrics.json")
    return "gaussians.pt = CPU tensors, reloads bit-exactly; appearance.pt loads with map_location; export_ply; metrics.json"


check("appearance callback (app_factory), checkpoints, .ply export", t_checkpoints)


# ---------------------------------------------------------------- 6. metrics: device vs CPU
def t_metrics():
    torch.manual_seed(0)
    gt = torch.rand(120, 160, 3)
    pred = (gt + 0.08 * torch.randn_like(gt)).clamp(0, 1)
    mask = torch.ones(120, 160, dtype=torch.bool); mask[30:70, 40:90] = False
    e_dev, e_cpu = Evaluator(DEV), Evaluator("cpu")
    res = {}
    for name, m in [("mask", mask), ("nomask", None)]:
        pd = torch.where(mask[..., None], pred, gt) if m is not None else pred
        x = e_dev(pd.to(DEV), gt.to(DEV), None if m is None else m.to(DEV))
        y = e_cpu(pd, gt, m)
        for k in x:
            expect(abs(x[k] - y[k]) < 1e-4 * max(1.0, abs(y[k])), f"{name} {k}: {DEV} {x[k]} vs cpu {y[k]}")
        res[name] = {k: round(v, 5) for k, v in x.items()}
    p = pred.clone().requires_grad_(); ssim_loss_fn(p, gt).backward(); gc = p.grad.clone()
    p2 = pred.to(DEV).requires_grad_(); ssim_loss_fn(p2, gt.to(DEV)).backward()
    expect((p2.grad.cpu() - gc).abs().max() < 1e-6, "SSIM loss gradient differs from the CPU")
    return f"PSNR/SSIM/LPIPS equal to the CPU within 1e-4 (with and without mask), SSIM-loss gradient equal: {res['mask']}"


check("metrics (PSNR, SSIM, LPIPS) and SSIM loss vs CPU", t_metrics)


# ---------------------------------------------------------------- 7. memory: no growth at a fixed number of Gaussians
def t_memory():
    with tempfile.TemporaryDirectory() as d:
        cfg = Config(steps=10_000, train_split=TRAIN, eval_splits=EVAL, refine_stop=0.0)   # no densification: N is fixed
        tr = Trainer(scene, cfg, d)
        mem, drv = [], []
        order = list(tr.train_ids) * 20
        for step, i in enumerate(order[:400]):
            b = scene.get(i, tr.dev)
            r = render(tr.g, b["w2c"], b["K"], b["w"], b["h"], 3)
            tr.strategy.step_pre_backward(tr.g.params, tr.opts, tr.state, step, r["info"])
            loss = (r["rgb"] - b["image"]).abs().mean() + 0.2 * ssim_loss_fn(r["rgb"], b["image"])
            loss.backward()
            for o in tr.opts.values():
                o.step(); o.zero_grad(set_to_none=True)
            if step % 50 == 49:
                compat.synchronize()
                if compat.is_mps():           # also what the Metal driver holds (a leak outside the tensor allocator shows here)
                    torch.mps.empty_cache(); drv.append(torch.mps.driver_allocated_memory() / 2**20)
                mem.append(compat.memory_mb()["allocated"])
    growth = mem[-1] - mem[1]
    expect(growth < 2.0, f"allocated memory grew by {growth:.1f} MB over 300 steps: {mem}")
    if drv:
        expect(drv[-1] - drv[1] < 64.0, f"Metal driver memory grew by {drv[-1] - drv[1]:.0f} MB over 300 steps: {drv}")
    return (f"tensor memory over 400 steps (MB): {[round(x, 1) for x in mem]}"
            + (f"; driver memory after empty_cache (MB): {[round(x) for x in drv]}" if drv else ""))


check("no memory growth at a fixed number of Gaussians", t_memory)


def t_dynamic_shapes():
    """3DGS training changes tensor lengths at every step (number of tile intersections, visible Gaussians). torch < 2.15 on MPS
    keeps memory for every new length in these ops (unbounded): check the installed torch does not."""
    if not compat.is_mps():
        return "n/a on CUDA"
    x = torch.randint(0, 2**40, (1_200_000,), device="mps", dtype=torch.int64)
    f = torch.rand(1_200_000, device="mps")
    ops = {"sort(stable)": lambda n: torch.sort(x[:n], stable=True), "argsort(stable)": lambda n: torch.argsort(x[:n], stable=True),
           "unique_consecutive": lambda n: torch.unique_consecutive(x[:n] >> 20, return_counts=True),
           "nonzero": lambda n: torch.where(f[:n] > 0.5), "gather": lambda n: x[:n][torch.arange(n, device="mps").flip(0)]}
    res = {}
    for name, op in ops.items():
        torch.mps.synchronize(); torch.mps.empty_cache(); m0 = torch.mps.driver_allocated_memory()
        for k in range(20):
            op(1_000_000 + 997 * k)
        torch.mps.synchronize(); torch.mps.empty_cache(); res[name] = (torch.mps.driver_allocated_memory() - m0) / 2**20
    bad = {k: round(v) for k, v in res.items() if v > 16}
    expect(not bad, f"torch {torch.__version__} leaks on MPS (MB over 20 new lengths): {bad}; use torch >= 2.15")
    return f"torch {torch.__version__}: no growth over 20 new lengths in {', '.join(res)}"


check("no MPS memory leak on changing tensor lengths (torch >= 2.15)", t_dynamic_shapes)


# ---------------------------------------------------------------- 8. no silent CPU fallback
def t_fallback():
    if not compat.is_mps():
        return "n/a on CUDA"
    expect(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") in ("0", ""),
           "PYTORCH_ENABLE_MPS_FALLBACK is set: unsupported ops would silently run on the CPU")
    return "PYTORCH_ENABLE_MPS_FALLBACK is off: every op above ran on MPS (an unsupported op raises); explicit CPU use: matrix_exp (3x3), part2 float64 fit"


check("no silent CPU fallback", t_fallback)

print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
sys.exit(0 if all(RESULTS) else 1)
