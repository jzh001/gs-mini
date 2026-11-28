"""Package the project the way the course distributes it, WITHOUT anything MPS-specific, to upload to Google Drive / Colab.

    python make_colab_zip.py                          # -> dist/gs-mini-project.zip   (gs.ipynb, the gsplat wheel, code/)
    python make_colab_zip.py --data data_archives     #    also put part1.tar.gz ... part4.tar.gz (found there) into the zip
    python make_colab_zip.py --submission             # -> dist/gs.zip: just code/ (with your changes), for Bruin Learn

Then on Google Drive: unzip so that MyDrive/gs-mini-project/ holds gs.ipynb, code/, the wheel (and the data), open gs.ipynb in
Colab and follow the course instructions exactly as written: nothing in the zip knows that the Mac (MPS) layer exists.

Left out: code/gsmini_mps/, code/mps_run.py, code/check_setup_mps.py, code/requirements-mps.txt, gs_mps.ipynb, MPS_COMPAT.md,
virtual environments, data/, runs/, work/, checkpoints (*.pt), caches.  Before writing, the files the course says not to change
(gsmini/, the provided scripts, requirements, the notebook) are compared byte-for-byte with the original commit; the zip is
refused if one differs (override with --allow-modified).  Your own changes (part2/depth_losses.py, part4/, new files) are included.
"""
import argparse
import fnmatch
import os
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_REF = "1a3b601"   # the course's original commit ("Initial Commit") on branch main

# files the assignment says not to change (README Section 4: "Do not edit gsmini/"; the provided scripts and checks)
PROTECTED = ["gs.ipynb", "gsplat-1.5.3-cp312-cp312-linux_x86_64.whl", "code/check_setup.py", "code/export_ply.py",
             "code/requirements.txt", "code/requirements-colab.txt", "code/gsmini/*", "code/part1/*",
             "code/part2/train.py", "code/part2/check_losses.py", "code/part2/gen_depth.py",
             "code/part3/train.py", "code/part3/check_goal.py", "code/part4/check_goal.py"]
MPS_ONLY = ["code/gsmini_mps/*", "code/mps_run.py", "code/check_setup_mps.py", "code/requirements-mps.txt"]
JUNK = ["*/__pycache__/*", "*.pyc", "*/.DS_Store", ".DS_Store", "code/.venv/*", "code/data/*", "code/runs/*", "code/work/*",
        "*.pt", "*.ply", "*.mp4", "*/.ipynb_checkpoints/*"]


def match(path, pats):
    return any(fnmatch.fnmatch(path, p) for p in pats)


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, check=True).stdout


def original_bytes(path):
    try:
        return git("show", f"{ORIGINAL_REF}:{path}")
    except subprocess.CalledProcessError:
        return None


def collect(top_items):
    files = []
    for item in top_items:
        full = os.path.join(ROOT, item)
        if os.path.isfile(full):
            files.append(item)
        for dp, dn, fn in os.walk(full):
            dn[:] = [d for d in dn if not match(os.path.relpath(os.path.join(dp, d), ROOT) + "/x", JUNK + MPS_ONLY)]
            for f in fn:
                files.append(os.path.relpath(os.path.join(dp, f), ROOT))
    return sorted(f for f in files if not match(f, JUNK + MPS_ONLY))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default=None, help="folder with part1.tar.gz ... part4.tar.gz to include")
    ap.add_argument("--submission", action="store_true", help="only code/ (the course submission), into dist/gs.zip")
    ap.add_argument("--allow-modified", action="store_true", help="zip even if a protected file differs from the original")
    a = ap.parse_args()

    files = collect(["code"] if a.submission else ["gs.ipynb", "gsplat-1.5.3-cp312-cp312-linux_x86_64.whl", "code"])
    # 1. protected files must be the originals
    changed, missing = [], []
    for pat in PROTECTED:
        orig = [p.decode() for p in git("ls-tree", "-r", "--name-only", ORIGINAL_REF).split()
                if fnmatch.fnmatch(p.decode(), pat)]
        for p in orig:
            if a.submission and not p.startswith("code/"):
                continue
            full = os.path.join(ROOT, p)
            if not os.path.exists(full):
                missing.append(p)
            elif open(full, "rb").read() != original_bytes(p):
                changed.append(p)
    for p in missing:
        print(f"ERROR  missing original file: {p}")
    for p in changed:
        print(f"{'WARN ' if a.allow_modified else 'ERROR'}  differs from the original course version: {p}")
    if missing or (changed and not a.allow_modified):
        sys.exit("refusing to build the zip (see above). Restore with:  git checkout " + ORIGINAL_REF + " -- <file>")
    # 2. nothing in the zip may refer to the MPS layer
    refs = [f for f in files if f.endswith((".py", ".ipynb", ".txt"))
            and any(s in open(os.path.join(ROOT, f), errors="ignore").read() for s in ("gsmini_mps", "mps_run", "mpsplat"))]
    if refs:
        sys.exit(f"refusing: these files refer to the Mac-only layer and would break on Colab: {refs}")
    # 3. student changes, for information
    yours = [f for f in files if original_bytes(f) is None or open(os.path.join(ROOT, f), "rb").read() != original_bytes(f)]

    out = a.out or os.path.join(ROOT, "dist", "gs.zip" if a.submission else "gs-mini-project.zip")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    prefix = "" if a.submission else "gs-mini-project/"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(ROOT, f), prefix + f)
        if a.data:
            for k in range(1, 5):
                t = os.path.join(os.path.expanduser(a.data), f"part{k}.tar.gz")
                if os.path.exists(t):
                    z.write(t, prefix + f"part{k}.tar.gz", compress_type=zipfile.ZIP_STORED)
                else:
                    print(f"note: {t} not found (upload it to Drive separately)")
    # 4. re-check the written zip
    with tempfile.TemporaryDirectory() as d:
        zipfile.ZipFile(out).extractall(d)
        bad = [n for n in zipfile.ZipFile(out).namelist() if match(n[len(prefix):], MPS_ONLY)]
        assert not bad, bad
    print(f"wrote {out}  ({os.path.getsize(out) / 2**20:.1f} MB, {len(files)} files; protected files identical to the original "
          f"course version; no MPS files)")
    print("your changes / new files in it:" if yours else "no changes to the course files yet.")
    for f in yours:
        print("   ", f)


if __name__ == "__main__":
    main()
