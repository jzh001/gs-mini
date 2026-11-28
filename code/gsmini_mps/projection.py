"""`fully_fused_projection` for MPS that also gives the gradient w.r.t. the camera pose (viewmats), as gsplat 1.5.3 does on CUDA.

mpsplat's Metal projection returns no gradient for `viewmats` (its backward returns None), so on stock mpsplat the camera-pose
corrections of gsmini (camopt.py: --pose-opt, and the test-time pose refinement of Trainer._refine_pose) silently never move.

Here the forward values (radii, means2d, depths, conics) and the gradients w.r.t. the Gaussians stay exactly mpsplat's Metal ones.
Only when `viewmats` requires a gradient, a pure-PyTorch evaluation of the same EWA projection (gsplat's reference
`_fully_fused_projection`, identical to gsplat 1.5.3's for these outputs) with the Gaussians detached is added as
`x + (x_torch - x_torch.detach())`: zero in value, and autograd then gives d/d(viewmats) of the same formula the CUDA kernel
differentiates analytically.  Gaussians that are culled (radii == 0) contribute nothing, as in CUDA.
"""
import inspect

import torch

_ORIG = None
_SIG = None


def _bind(args, kwargs):
    b = _SIG.bind(*args, **kwargs)
    b.apply_defaults()
    return b.arguments


def fully_fused_projection(*args, **kwargs):
    out = _ORIG(*args, **kwargs)
    p = _bind(args, kwargs)
    vm = p["viewmats"]
    if not (torch.is_grad_enabled() and vm.requires_grad):
        return out
    if p["packed"] or p["covars"] is not None or p["camera_model"] != "pinhole" or p["calc_compensations"]:
        raise NotImplementedError("gsmini's MPS pose gradient supports only what gsmini uses: pinhole, quats/scales, packed=False, "
                                  "classic (no compensations)")
    if p["Ks"].requires_grad:
        raise NotImplementedError("gradients w.r.t. the intrinsics Ks are not computed (neither by gsplat 1.5.3)")
    from gsplat.cuda._math import _quat_scale_to_covar_preci
    from gsplat.cuda._torch_impl import _fully_fused_projection

    radii, means2d, depths, conics, comp = out
    covars, _ = _quat_scale_to_covar_preci(p["quats"].detach(), p["scales"].detach(), compute_covar=True,
                                           compute_preci=False, triu=False)
    _, m2_t, d_t, c_t, _ = _fully_fused_projection(p["means"].detach(), covars, vm, p["Ks"], p["width"], p["height"],
                                                   eps2d=p["eps2d"], near_plane=p["near_plane"], far_plane=p["far_plane"])
    valid = (radii > 0).all(dim=-1)
    zero = lambda t: torch.zeros((), device=t.device, dtype=t.dtype)
    means2d = means2d + torch.where(valid[..., None], m2_t - m2_t.detach(), zero(m2_t))
    depths = depths + torch.where(valid, d_t - d_t.detach(), zero(d_t))
    conics = conics + torch.where(valid[..., None], c_t - c_t.detach(), zero(c_t))
    return radii, means2d, depths, conics, comp


def install(rendering_module):
    global _ORIG, _SIG
    _ORIG = rendering_module.fully_fused_projection
    _SIG = inspect.signature(_ORIG)
    rendering_module.fully_fused_projection = fully_fused_projection
    return _ORIG
