# Running the Gaussian-splatting mini project on an Apple Silicon Mac (MPS)

Branch `mps-compat`. **Every course file is unchanged** (byte-identical to the original commit `1a3b601`). The Mac support is an
add-on that only runs when you launch a script through it; Colab and CUDA machines never see it.

| added file | what it is |
|---|---|
| `code/mps_run.py` | launcher: `python mps_run.py <course script> <its usual arguments>` |
| `code/gsmini_mps/` | the MPS layer (activated by the launcher only when CUDA is unavailable and MPS is available) |
| `code/gsmini_mps/tests/` | validation tests, the float64 gsplat-1.5.3 reference, the Colab validation driver |
| `code/check_setup_mps.py` | Mac counterpart of `check_setup.py` |
| `code/requirements-mps.txt` | pinned Mac environment (mpsplat instead of gsplat) |
| `gs_mps.ipynb` | `gs.ipynb` for the Mac (same cells; commands go through the launcher) |
| `make_colab_zip.py` | packages the project for Colab / submission **without** any of the above |
| `MPS_COMPAT.md` | this file |

## 1. Install (Mac)

```bash
cd code
uv venv --python 3.12 .venv && source .venv/bin/activate     # or: python3.12 -m venv .venv
pip install -r requirements-mps.txt                           # torch 2.11.0, mpsplat @ 5a6bf1b, ...
python check_setup_mps.py                                     # -> "Everything is set up!"
mkdir -p data && for p in 1 2 3 4; do tar xzf ../part$p.tar.gz -C data; done
```

Do not install the original `gsplat` in this environment (mpsplat installs itself as the `gsplat` package), and leave
`PYTORCH_ENABLE_MPS_FALLBACK` unset (otherwise unsupported ops would silently run on the CPU). If a Hugging Face download for
`gen_depth.py` fails with 401 although the model is public, an expired saved token is the cause: `hf auth logout`, or run with
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.

## 2. Commands (Mac)

Every course command, prefixed with `mps_run.py`:

```bash
python mps_run.py part1/train.py --out runs/p1_base
python mps_run.py part1/render_video.py --run runs/p1_base --frames 120
python export_ply.py --run runs/p1_base                       # pure CPU: no launcher needed (it works with it too)
python mps_run.py part2/check_losses.py
python mps_run.py part2/train.py --loss none --out runs/p2_base
python mps_run.py part2/train.py --loss l1 --out runs/p2_l1
python mps_run.py part3/train.py --pose-opt --out runs/p3_try1
python mps_run.py part3/check_goal.py --baseline runs/p3_base --mine runs/p3_best
python mps_run.py part4/train.py --out runs/p4_mine
python mps_run.py part4/check_goal.py --mine runs/p4_mine
```

`--device {auto,mps,cuda}` (before the script name) chooses the backend; the default `auto` uses CUDA if available, else MPS. A
requested backend that is unavailable is an error, never a silent switch. With CUDA the launcher runs the script unpatched.
Or open `gs_mps.ipynb` in Jupyter started from the `.venv` (put `part*.tar.gz` next to it).

## 3. Colab (CUDA): exactly as the course says

```bash
python make_colab_zip.py            # -> dist/gs-mini-project.zip  (gs.ipynb, the gsplat wheel, code/)
python make_colab_zip.py --data ~/Downloads    # also packs part1..4.tar.gz if they are there
```

Unzip to `MyDrive/gs-mini-project/`, open `gs.ipynb` in Colab (T4, runtime version 2026.07), run it top to bottom; the commands are
the course's (`python part1/train.py ...`, `python check_setup.py`). The zip is refused if a file you must not change differs from
the original, or if any shipped file mentions the MPS layer; it lists your own changes (e.g. `part2/depth_losses.py`, `part4/`).
`python make_colab_zip.py --submission` writes `dist/gs.zip` with just `code/` (add your renders and report for Bruin Learn).

**Writing portable solution code (`depth_losses.py`, `part4/`)**: take devices from tensors (`x.device`, `ctx["render"]["rgb"].device`),
not the string `"cuda"`; avoid float64 on GPU tensors (MPS has none). `gsmini` defaults and `.cuda()` are handled by the launcher.

## 4. What the MPS layer does, and why

mpsplat (github.com/zacsmms/mpsplat, the recommended MPS port, pinned at `5a6bf1b`) advertises the gsplat 1.5.3 API, but checking
it against gsplat 1.5.3 found four functional differences that matter for this project. `gsmini_mps.activate()` corrects them
in memory and changes nothing else:

| # | stock mpsplat | effect | correction |
|---|---|---|---|
| 1 | Metal rasterizer ignores the alpha ≥ 1/255 cut and the T ≤ 1e-4 early stop; clamps alpha at 0.99 (CUDA 1.5.3: 0.999) | images differ by up to ~2e-2, opacity gradients by 20–36 % (table in §6) | `gsmini_mps/rasterize_3dgs.metal`: forward + backward with the CUDA 1.5.3 rules |
| 2 | Metal rasterizer supports 3 channels only; RGB+D (every gsmini training step) falls back to a Python-loop torch rasterizer | ~40x slower (0.9 s vs 0.023 s per render), and numerically different; `RGB+ED` gradients wrong by >100 % | same kernel, any channel count |
| 3 | projection backward returns no gradient for the camera pose (`viewmats`) | `--pose-opt` and the test-time pose refinement silently do nothing | `gsmini_mps/projection.py` adds that gradient (forward values unchanged) |
| 4 | `DefaultStrategy` "fixes" gsplat 1.5.3's opacity-reset test | MPS would reset opacities, CUDA never does (see below) | `gsmini_mps/strategy153.py`: the 1.5.3 code, verbatim |

**Important, also for CUDA:** in gsplat 1.5.3 the test is `if step % self.reset_every == 0 & step > 0:`. Python reads it as
`(step % reset_every == 0) and (0 > 0)`, which is always False. **The periodic opacity reset described in the README never happens
with gsplat 1.5.3**, on Colab either (verified on the T4: 0 resets). `--reset-every` still has an effect: large Gaussians are only
pruned when `step > reset_every`. The MPS layer reproduces this exactly. You may want to mention it to the course staff.

Other MPS limits, handled explicitly:

| issue | handling | numerical effect |
|---|---|---|
| `torch.linalg.matrix_exp` not implemented on MPS (`camopt.so3_exp`, 3x3) | computed on the CPU and moved back; autograd flows through | same algorithm, float32; one small sync per step with `--pose-opt` |
| no float64 on MPS (provided `fit_scale_shift` in `part2/depth_losses.py`) | its inputs are moved to the CPU; the function itself is unchanged | none (it is float64, as on CUDA); once per view at start-up |
| `device="cuda"` defaults in gsmini; `.cuda()` in `render_video.py` | default values replaced by `"mps"` in memory; `.cuda()` → `.to("mps")` | none |

These are the only places the CPU is used. Unsupported options (packed mode, tile masks, absgrad, tile size ≠ 16, Ks gradients)
raise errors instead of falling back.

## 5. Checkpoints and portability

`gaussians.pt` holds CPU tensors, so it is device-independent: a checkpoint trained on the Mac evaluates on CUDA with the same
metrics, and vice versa (§6). `appearance.pt` (only with an appearance model) holds device tensors: load it with
`torch.load(..., map_location="cpu")`. The original framework has no resume: no optimizer state is saved and `Trainer` always starts
from the initial points, so "continue training on Colab" is not supported, and nothing was added for it. Data, initialisation files,
configs and metrics files are plain files, identical on both platforms.

## 6. Validation report

All tests below are in `code/gsmini_mps/tests/`. No assignment TODO was implemented: the Part 2 `--loss l1` path was exercised with a
contract-checking stand-in loss (`part2_l1_contract.py`). The course datasets were **not** available (the Drive folder needs a
UCLA login), so end-to-end runs used synthetic scenes in the course's exact on-disk format (`make_synthetic_scene.py`).

**Mac (M4 Pro, macOS 27.2, Python 3.12.13, torch 2.11.0, mpsplat 5a6bf1b), `PYTORCH_ENABLE_MPS_FALLBACK` unset**

| check | result |
|---|---|
| `check_setup_mps.py`, also from a fresh venv built from `requirements-mps.txt` | PASS |
| rasterizer vs a float64 reference of gsplat 1.5.3 (7 cases: RGB / D / RGB+D / RGB+ED / background, SH 0–3, edge tiles, early stop), forward + gradients for means, quats, scales, opacities, SH, camera pose (`test_rasterizer.py`) | PASS: max error ≤ 1.1e-5 (images), ≤ 3.5e-5 (grads), ≤ 3.7e-4 (pose grad). Stock mpsplat: 5e-3–2e-2 image error, 20–36 % opacity-grad error, pose grad missing |
| device selection, callbacks (`extra_loss`, `app_factory`) receive the expected tensors, all gradients finite; densification (duplicate / split / prune, Adam state in sync; 4000 → ~29k Gaussians); 0 opacity resets as in 1.5.3; pose optimisation + test-time pose refinement; checkpoints, `.ply`; PSNR / SSIM / LPIPS equal to CPU within 1e-4; no memory growth over 400 steps (`test_components.py`) | 9/9 PASS |
| every course script through `mps_run.py` (part 1 train / video / ply, part 2 check / train / l1 path / `gen_depth` with Depth Anything V2 on MPS, part 3 train / `--pose-opt` / `check_goal`, part 4 random + file init / `check_goal`) (`run_scripts.py`) | 13/13 PASS |

**Google Colab, Tesla T4.** The `colab` CLI only provides the latest runtime (Python 3.13, torch 2.14), so the driver rebuilt the
2026.07 runtime's stack in a venv (Python 3.12, torch 2.11.0+cu128) and then installed exactly as `gs.ipynb` does (the course's wheel +
`requirements-colab.txt`). Original code, unpatched (`colab_validate.py`):

| check | result |
|---|---|
| original `check_setup.py` | PASS: "Everything is set up!" |
| gsplat 1.5.3 CUDA vs the same float64 reference | PASS: same error levels as MPS (≤ 1.1e-5) |
| CUDA vs MPS on identical inputs | worst difference 3.7e-4 (pose gradient); images ≤ 5.5e-5; other grads ≤ 2e-5; radii identical |
| `test_components.py --device cuda` | 9/9 PASS (0 opacity resets confirmed on CUDA) |
| every course script with plain `python` | 13/13 PASS |
| MPS-trained checkpoint evaluated on CUDA | PSNR 38.61544 vs 38.61545 on MPS; max pixel diff 8.6e-4 |
| CUDA-trained checkpoint evaluated on MPS | PSNR 38.82879 vs 38.82878 on CUDA |
| same scene, seed 0, 3000 steps (part1/train.py) | MPS: 38.62 dB, 20 837 Gaussians; CUDA: 38.83 dB, 20 920 Gaussians |

The 0.2 dB / 0.4 % gap between the two training runs is the expected divergence of non-deterministic float32 training. The kernels
agree to ~1e-5 per step, but atomic-add order differs, and densification thresholds amplify tiny differences. Training twice on
CUDA also differs. It is not a systematic difference: evaluating the *same* checkpoint on both backends agrees to 1e-5 dB.

**Performance (Mac M4 Pro, 24 GB)**

| workload | MPS | T4 |
|---|---|---|
| synthetic 240x160, 3000 steps (~21k Gaussians) | 132 s (44 ms/step) | 24.5 s |
| one RGB+D render forward+backward, 1297x840 (Part 1 size), 500k Gaussians | 86 ms (stock mpsplat RGB-only: 315 ms) | not measured |
| same, 2M Gaussians | 533 ms, 3.7 GB (MPS driver allocation) | not measured |

At small sizes about 8 ms per step is fixed overhead in mpsplat's tile sort (`isect_tiles` / `isect_offset_encode`). A Part 1
baseline (7000 steps, up to ~2M Gaussians) should take very roughly 20–60 min on the Mac. **Not measured on the real data.**

**Untested / pending**
- Training on the real course datasets (Parts 1–4), and the real-data throughput and peak memory on both platforms. Put
  `part1..4.tar.gz` in the repo root and run, e.g., `python mps_run.py part1/train.py --out runs/p1_base` (expected PSNR ≈ 26.0).
- The actual Colab runtime 2026.07 image (the T4 test used an equivalent Python 3.12 + torch 2.11 venv on a newer image).
- Executing `gs.ipynb` itself on Colab, and `gs_mps.ipynb` beyond its set-up cells (both need the data).
- mpsplat's 2DGS / 3DGUT / MCMC / packed paths: gsmini does not use them.

## 7. Moving your solutions to the original repository

Your solutions live only in files the course lets you change (`code/part2/depth_losses.py`, `code/part4/*`, new files). They do not
depend on the MPS layer, because nothing imports it. Either run `python make_colab_zip.py` (it verifies everything and builds the
upload), or copy those files into a fresh copy of the course folder. Avoid `"cuda"` / `"mps"` strings and float64 GPU tensors in
your own code (§3).

To re-run the validation on Colab: zip `gs.ipynb`, the wheel and `code/` (with `code/work/syn` and `code/work/xplat` from the tests),
upload it to `/content/bundle`, and run `python code/gsmini_mps/tests/colab_validate.py /content/bundle`. It writes
`colab_report.json`.
