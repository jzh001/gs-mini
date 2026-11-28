"""gsmini_mps: run the UNMODIFIED course code (gsmini/, part*/, export_ply.py) on an Apple Silicon Mac.

Nothing in the course code imports this package and no course file is edited.  It is used only through the launcher

    python mps_run.py part1/train.py --out runs/p1_base         (any course script, with its usual arguments)

which calls `activate()` and then runs the script.  `activate()` picks the backend:

    CUDA available  -> returns "cuda" and does NOTHING (the original gsmini + gsplat 1.5.3 path, exactly as on Colab);
    else MPS        -> needs mpsplat (Apple Silicon port of gsplat, installed as `gsplat`), and patches IN MEMORY:

  gsplat (mpsplat), so that it computes what gsplat 1.5.3 computes on CUDA (see MPS_COMPAT.md for the evidence):
    1. rasterize_to_pixels   -> rasterize.py + rasterize_3dgs.metal: gsplat-1.5.3 CUDA semantics (alpha >= 1/255 cut, alpha <= 0.999,
                                stop at T <= 1e-4), any channel count (RGB+D in one pass; stock mpsplat: 3 channels only, else a slow
                                and numerically different torch loop);
    2. fully_fused_projection -> projection.py: adds the camera-pose (viewmats) gradient that mpsplat does not compute (--pose-opt),
                                and zeroes the gradients of culled Gaussians like CUDA (mpsplat's Metal backward does not skip them
                                and returns NaN for Gaussians behind the camera, which poisons them through Adam);
    3. DefaultStrategy.step_post_backward / _update_state -> strategy153.py: verbatim gsplat 1.5.3 (mpsplat changed the opacity reset);
  gsmini (defaults only; no code is replaced):
    4. every `device="cuda"` default argument in gsmini (Trainer, Gaussians, Scene.get / load_aux, Evaluator, CamOpt, DepthModel)
       becomes "mps";
  torch, for code written for CUDA:
    5. Tensor.cuda() / Module.cuda() move to "mps" (used by part1/render_video.py);
    6. torch.linalg.matrix_exp of an MPS tensor is computed on the CPU and moved back (MPS does not implement it; used by camopt.so3_exp
       on 3x3 matrices; autograd flows through);
  the student's part2/depth_losses.py, if the script imports it:
    7. its PROVIDED fit_scale_shift works in float64, which MPS lacks: its inputs are moved to the CPU (the function itself is unchanged).

Unsupported cases raise; there is no silent fallback to the CPU (PYTORCH_ENABLE_MPS_FALLBACK is left off).
Needs torch >= 2.15 on MPS: earlier versions (2.8 - 2.12 tested) leak memory for every new tensor length in sort / argsort, nonzero,
unique_consecutive and indexing, which 3DGS training hits at every step (the number of tile intersections changes every step).
"""
from .backend import CHOICES, describe, device, gsplat_flavour, memory_mb, resolve, synchronize  # noqa: F401

MPSPLAT_COMMIT = "5a6bf1b05f67b055135734db10134ae1caabdab1"   # the mpsplat version these corrections were written and tested for
ORIGINAL = {}          # the replaced callables (kept so that the tests can compare with stock mpsplat)
_active = None


def activate(requested="auto", script_dir=None, verbose=True):
    """Select the backend ('auto' | 'mps' | 'cuda') and, for MPS, install the patches above. Returns 'cuda' or 'mps'."""
    global _active
    dev = resolve(requested)
    if dev == "cuda" or _active == "mps":
        _active = dev
        return dev
    import torch

    if tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 15):
        import warnings
        warnings.warn(f"torch {torch.__version__} on MPS leaks memory for every new tensor length in sort/argsort, nonzero, "
                      "unique_consecutive and indexing (fixed in torch 2.15): training runs out of memory after ~1400 Part 1 steps. "
                      "Install torch>=2.15 (requirements-mps.txt).")

    import gsplat.rendering
    import gsplat.strategy.default as _default

    from . import projection, rasterize, strategy153
    from .patch_gsmini import patch_depth_losses, retarget_gsmini_defaults

    # 1-3: mpsplat -> gsplat 1.5.3 semantics
    ORIGINAL.update(rasterize_to_pixels=gsplat.rendering.rasterize_to_pixels,
                    step_post_backward=_default.DefaultStrategy.step_post_backward,
                    _update_state=_default.DefaultStrategy._update_state)
    gsplat.rendering.rasterize_to_pixels = rasterize.rasterize_to_pixels
    ORIGINAL["fully_fused_projection"] = projection.install(gsplat.rendering)
    _default.DefaultStrategy.step_post_backward = strategy153.step_post_backward
    _default.DefaultStrategy._update_state = strategy153._update_state

    # 4: gsmini's device defaults
    n = retarget_gsmini_defaults("mps")

    # 5: .cuda() -> mps
    ORIGINAL["Tensor.cuda"], ORIGINAL["Module.cuda"] = torch.Tensor.cuda, torch.nn.Module.cuda
    torch.Tensor.cuda = lambda self, device=None, non_blocking=False, memory_format=torch.preserve_format: \
        self.to("mps", non_blocking=non_blocking, memory_format=memory_format)
    torch.nn.Module.cuda = lambda self, device=None: self.to("mps")

    # 6: matrix_exp on MPS tensors
    _mexp = torch.linalg.matrix_exp
    ORIGINAL["matrix_exp"] = _mexp
    torch.linalg.matrix_exp = lambda A, *a, **k: _mexp(A.cpu(), *a, **k).to(A.device) if A.device.type == "mps" else _mexp(A, *a, **k)

    # 7: float64 fit of part2/depth_losses.py
    patched_dl = patch_depth_losses(script_dir) if script_dir else False

    _active = "mps"
    if verbose:
        print(f"[gsmini_mps] {describe()}; patched mpsplat (rasterizer, pose gradient, strategy = gsplat 1.5.3), "
              f"{n} gsmini device defaults -> mps, .cuda() -> mps, matrix_exp on CPU"
              + (", depth_losses.fit_scale_shift in float64 on CPU" if patched_dl else ""), flush=True)
    return "mps"


def active():
    return _active
