# Running the Gaussian-splatting mini project on an Apple Silicon Mac (MPS)

Branch `mps-compat`. **Every course file is unchanged** (byte-identical to the original commit `1a3b601`). The Mac support is an
add-on that only runs when you launch a script through it; Colab and CUDA machines never see it.

| added file | what it is |
|---|---|
| `code/mps_run.py` | launcher: `python mps_run.py <course script> <its usual arguments>` |
| `code/gsmini_mps/` | the MPS layer (activated by the launcher only when CUDA is unavailable and MPS is available) |
| `code/gsmini_mps/tests/` | validation tests, the float64 gsplat-1.5.3 reference, the Colab drivers |
| `code/check_setup_mps.py` | Mac counterpart of `check_setup.py` |
| `code/requirements-mps.txt` | pinned Mac environment (mpsplat instead of gsplat; torch 2.15) |
| `gs_mps.ipynb` | `gs.ipynb` for the Mac (same cells; commands go through the launcher) |
| `make_colab_zip.py` | packages the project for Colab / submission **without** any of the above |
| `data_archives/` | the course data `part1..4.tar.gz` (git-ignored; extracted to `code/data/`, also git-ignored) |

## 1. Install (Mac)

```bash
cd code
uv venv --python 3.12 .venv && source .venv/bin/activate     # or: python3.12 -m venv .venv
pip install -r requirements-mps.txt                           # torch 2.15.0, mpsplat @ 5a6bf1b, ...
mkdir -p data && for p in 1 2 3 4; do tar xzf ../data_archives/part$p.tar.gz -C data; done
python check_setup_mps.py                                     # -> "Everything is set up!"
```

- **Use torch ≥ 2.15 on the Mac** (pinned). torch 2.8–2.12 on MPS leak memory for every new tensor length in sort/argsort,
  `nonzero`, `unique_consecutive` and indexing. 3DGS hits that at every step, and Part 1 ran a 24 GB Mac out of memory after
  ~1400 steps. Colab keeps its own torch 2.11 + CUDA, which is not affected.
- Do not install the original `gsplat` in this environment (mpsplat installs itself as the `gsplat` package).
- Leave `PYTORCH_ENABLE_MPS_FALLBACK` unset (otherwise unsupported ops would silently run on the CPU).
- If `gen_depth.py` gets a 401 for the public Depth Anything model, a saved Hugging Face token has expired: `hf auth logout`, or
  set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.

## 2. Commands (Mac)

Every course command, prefixed with `mps_run.py`:

```bash
python mps_run.py part1/train.py --out runs/p1_base
python mps_run.py part1/render_video.py --run runs/p1_base --frames 120
python export_ply.py --run runs/p1_base                       # pure CPU: no launcher needed
python mps_run.py part2/check_losses.py
python mps_run.py part2/train.py --loss none --out runs/p2_base
python mps_run.py part2/train.py --loss l1 --out runs/p2_l1
python mps_run.py part3/train.py --pose-opt --out runs/p3_try1
python mps_run.py part3/check_goal.py --baseline runs/p3_base --mine runs/p3_best
python mps_run.py part4/train.py --out runs/p4_mine
python mps_run.py part4/check_goal.py --mine runs/p4_mine
```

`--device {auto,mps,cuda}` (before the script name) chooses the backend. The default `auto` uses CUDA if available, else MPS. A
requested backend that is unavailable is an error, never a silent switch. With CUDA the launcher runs the script unpatched.
Or open `gs_mps.ipynb` in Jupyter started from the `.venv`.

## 3. Colab (CUDA): exactly as the course says

```bash
python make_colab_zip.py                            # -> dist/gs-mini-project.zip  (gs.ipynb, the gsplat wheel, code/)
python make_colab_zip.py --data data_archives       # also packs part1..4.tar.gz (or upload them to Drive separately)
python make_colab_zip.py --submission               # -> dist/gs.zip: just code/ (with your changes), for Bruin Learn
```

Unzip to `MyDrive/gs-mini-project/`, open `gs.ipynb` in Colab (T4, runtime version 2026.07), and run it top to bottom with the
course's commands. The zip script refuses to build if:
- a file you must not change differs from the original, or
- any shipped file mentions the MPS layer.

It lists your own changes (e.g. `part2/depth_losses.py`, `part4/`).

**Writing portable solution code (`depth_losses.py`, `part4/`)**:
- take devices from tensors (`x.device`, `ctx["render"]["rgb"].device`), never the strings `"cuda"` or `"mps"`;
- avoid float64 on GPU tensors (MPS has none).

The launcher handles gsmini's defaults and `.cuda()`.

## 4. What the MPS layer does, and why

mpsplat (github.com/zacsmms/mpsplat, the recommended MPS port, pinned at `5a6bf1b`) advertises the gsplat 1.5.3 API. Checked
against gsplat 1.5.3 and the real course data, it turned out to differ in six ways that matter here. `gsmini_mps.activate()`
corrects them in memory and changes nothing else:

| # | stock mpsplat | effect | correction |
|---|---|---|---|
| 1 | Metal rasterizer ignores the α ≥ 1/255 cut and the T ≤ 1e-4 early stop; clamps α at 0.99 (CUDA 1.5.3: 0.999) | images differ by up to ~2e-2; opacity gradients off by 20–36 % | `rasterize_3dgs.metal`: forward + backward with the CUDA 1.5.3 rules |
| 2 | Metal rasterizer handles 3 channels only; RGB+D (every gsmini step) falls back to a Python-loop torch rasterizer | ~40× slower and numerically different; `RGB+ED` gradients wrong by > 100 % | same kernel, any channel count (also ~3.5× faster than stock RGB) |
| 3 | projection backward does not skip culled Gaussians (CUDA returns early when `radii <= 0`) | **NaN gradients for Gaussians behind the camera**, which poison them through Adam. On Part 1 this capped the run at PSNR ~18 at step 1750 (fixed: 23.8). | `projection.py`: culled Gaussians get zero gradient, as on CUDA |
| 4 | projection backward returns no camera-pose (`viewmats`) gradient | `--pose-opt` and test-time pose refinement silently do nothing | `projection.py` adds it (forward values unchanged; NaN-safe for Gaussians at camera depth ≈ 0) |
| 5 | `DefaultStrategy` "fixes" gsplat 1.5.3's opacity-reset test | MPS would reset opacities; CUDA never does (below) | `strategy153.py`: the 1.5.3 code, verbatim |
| 6 | (PyTorch < 2.15 on MPS) memory leak on changing tensor lengths | out of memory after ~1400 Part 1 steps | require torch ≥ 2.15 (`activate()` warns, `check_setup_mps.py` fails) |

**Important, also for CUDA:** gsplat 1.5.3's test reads `if step % self.reset_every == 0 & step > 0:`. Python evaluates that as
`(step % reset_every == 0) and (0 > 0)`, which is always False. **So the periodic opacity reset described in the README never
happens with gsplat 1.5.3**, on Colab either (verified on the T4: 0 resets). `--reset-every` still has an effect: large Gaussians
are only pruned when `step > reset_every`. The MPS layer reproduces this exactly. You may want to mention it to the course staff.

Other MPS limits, handled explicitly:

| issue | handling | numerical effect |
|---|---|---|
| `torch.linalg.matrix_exp` not implemented on MPS (`camopt.so3_exp`, 3x3) | computed on the CPU and moved back; autograd flows through | same algorithm, float32; one tiny sync per step with `--pose-opt` |
| no float64 on MPS (the provided `fit_scale_shift` in `part2/depth_losses.py`) | its inputs are moved to the CPU; the function is unchanged | none (float64, as on CUDA); once per view at start-up |
| `device="cuda"` defaults in gsmini; `.cuda()` in `render_video.py` | default values replaced by `"mps"` in memory; `.cuda()` → `.to("mps")` | none |

These are the only places the CPU is used. Unsupported options (packed mode, tile masks, absgrad, tile size ≠ 16, Ks gradients,
several cameras per call with `--pose-opt`) raise errors instead of falling back.

## 5. Checkpoints and portability

`gaussians.pt` holds CPU tensors, so it is device-independent. A checkpoint trained on one platform evaluates on the other with
the same metrics to ~1e-5 (§6). `appearance.pt` (only with an appearance model) holds device tensors: load it with
`torch.load(..., map_location="cpu")`.

The original framework has no resume: no optimizer state is saved, and `Trainer` always starts from the initial points. So
"continue training on Colab" is not supported, and nothing was added for it. Data, initialisation files, configs and metrics
files are plain files, identical on both platforms.

## 6. Validation report

No assignment TODO was implemented: the Part 2 `--loss l1` path was exercised with a contract-checking stand-in loss
(`part2_l1_contract.py`). The tests are in `code/gsmini_mps/tests/`.

### 6.1 Real course data: Mac (MPS) vs Colab T4 (CUDA), same commands and default settings

| run | MPS: metrics | CUDA T4: metrics | course reference |
|---|---|---|---|
| Part 1 baseline (`val`) | PSNR **25.99**, SSIM 0.804, LPIPS 0.164; 2,061,668 G | not run (T4 budget) | PSNR ≈ 26.0; 2.07 M Gaussians |
| Part 2 baseline `--loss none` (`val`) | PSNR **16.92**, SSIM 0.587, LPIPS 0.433; 354,147 G | PSNR **16.88**, SSIM 0.585, LPIPS 0.437; 351,089 G | – |
| Part 2 `--loss l1` set-up | "aligned depth for **8/12** views"; loss callback called for 8/12 of the steps with the expected tensors | – | "8/12 views" |
| Part 3 baseline (`val_offtraj`) | PSNR **17.12**, SSIM 0.439, LPIPS 0.836; 104,030 G | PSNR **17.37**, SSIM 0.440, LPIPS 0.837; 103,985 G | "renders other trajectories poorly" |
| Part 3 `--pose-opt` (`val_offtraj`) | PSNR **17.69**, SSIM 0.449, LPIPS 0.811; 108,861 G | PSNR **17.56**, SSIM 0.447, LPIPS 0.821; 111,391 G | – |
| Part 4 baseline (`val_pass2`) | LPIPS **0.622**, PSNR 15.85; 284,296 G | LPIPS **0.6215**, PSNR 15.87; 282,969 G | LPIPS ≈ 0.62 |
| CUDA-trained Part 3 checkpoint, evaluated on MPS | PSNR 17.37106, LPIPS 0.8370886 | 17.37107, 0.8370881 (on CUDA) | – |
| CUDA-trained Part 4 checkpoint, evaluated on MPS | LPIPS 0.6215253, PSNR 15.873368 | 0.6215254, 15.873368 (on CUDA) | – |

Training differs by 0.03–0.25 dB between platforms. That is the normal run-to-run divergence of non-deterministic float32 training:
atomic-add order differs, and densification amplifies tiny differences. It is not a systematic effect. The same checkpoint
evaluates identically (≤ 1e-5) on both.

**Real geometry vs the float64 gsplat-1.5.3 reference** (`test_real_geometry.py`): real cameras and SfM points of Parts 1–3,
including 25–459 Gaussians behind the camera, forward + all gradients.
- MPS: all views pass; image error ≤ 3e-5; gradients ≤ 5.5e-4; 0 non-finite values.
- CUDA (original gsplat), Part 2: same levels. One view had a 2.5e-3 image difference, which is a single Gaussian sitting on the
  1/255 cut (float32 vs float64). The Part 3 reference does not fit in Colab's RAM.

### 6.2 Synthetic scenes and unit tests (Mac M4 Pro, torch 2.15; and Colab T4, torch 2.11 + gsplat 1.5.3)

| check | MPS | CUDA T4 |
|---|---|---|
| `check_setup_mps.py` (also from a fresh venv) / original `check_setup.py` | PASS | PASS |
| rasterizer vs float64 reference: 8 cases (RGB / D / RGB+D / RGB+ED / background, SH 0–3, edge tiles, early stop, Gaussians behind and at the camera plane); forward + grads of means, quats, scales, opacities, SH, camera pose | PASS (≤ 1.1e-5 images, ≤ 8.5e-4 pose grad). Stock mpsplat: 1e-2 image errors, 20–36 % opacity-grad error, 1308 NaN grads, no pose grad | PASS (same levels; CUDA-vs-MPS ≤ 3.7e-4) |
| components: device selection; callbacks (`extra_loss`, `app_factory`) get the expected tensors; densification; 0 opacity resets; pose optimisation; checkpoints; metrics = CPU within 1e-4; no tensor- or driver-memory growth; no leak on changing lengths; no CPU fallback | 10/10 | 9/9 (earlier version of the test) |
| every course script (`run_scripts.py`) | 13/13 via `mps_run.py` | 13/13 with plain `python` |

### 6.3 Performance (Mac M4 Pro 24 GB, torch 2.15; T4 for comparison)

| run | MPS time | MPS peak GPU memory | T4 time |
|---|---|---|---|
| Part 1 baseline, 7000 steps, 1297×840, → 2.06 M Gaussians | 1018 s (17 min; 0.07 s/step early, 0.17 s/step at 2 M) | 8.1 GB | not run |
| Part 2 baseline, 7000 steps | 278 s | 2.2 GB | 190 s |
| Part 3 baseline, 7000 steps, 800×800 | 498 s | 1.1 GB | 213 s |
| Part 3 `--pose-opt` | 584 s | 1.1 GB | 239 s |
| Part 4 baseline, 3000 steps, 960×540 | 272 s | 2.1 GB | 111 s |

MPS peak = all memory the Metal driver holds for the process (including the cache). The T4 figures above count tensors only.

### 6.4 Untested / pending

- Part 1 on CUDA, and Part 2 `--loss l1` training (it needs your TODO). The `--loss l1` set-up and callback contract are tested.
- The actual Colab runtime 2026.07 image: the CLI only offers the latest image, so the T4 runs used an equivalent Python 3.12 +
  torch 2.11.0+cu128 venv with the course wheel installed exactly as `gs.ipynb` does.
- Executing `gs.ipynb` itself end-to-end on Colab, and `gs_mps.ipynb` beyond its set-up cells.
- mpsplat's 2DGS / 3DGUT / MCMC / packed paths (gsmini does not use them).

## 7. Moving your solutions to the original repository

Your solutions live only in files the course lets you change (`code/part2/depth_losses.py`, `code/part4/*`, new files). They do not
depend on the MPS layer, because nothing imports it. Either:
- run `python make_colab_zip.py` (it verifies everything and builds the upload), or
- copy those files into a fresh copy of the course folder.

To repeat the Colab validation:
1. Zip `gsplat-*.whl`, `code/` and `data_archives/`.
2. Upload it in chunks of ≤ 30 MB (larger `colab upload`s fail).
3. Run `python code/gsmini_mps/tests/colab_real.py /content/bundle`, plus `colab_validate.py` for the synthetic suite.
