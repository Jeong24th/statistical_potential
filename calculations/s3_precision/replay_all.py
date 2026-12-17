"""Recompute the Table S3 audit from raw coordinates in a new work directory.

Only the full replay needs the three short runs and PowerShell. To verify
the published results on any platform, use check_results.py instead.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def stage(out, short):
    expected = json.loads((HERE / "inputs_sha256.json").read_text(encoding="utf8"))
    sources = {}
    for name, digest in expected.items():
        path = short / Path(name).name if name.startswith("inputs/") else HERE.parent / name
        b = path.read_bytes()
        raw = hashlib.sha256(b).hexdigest()
        if raw != digest:
            # The original archive used CRLF in JSON files. Git may supply LF.
            if not name.endswith(".json"):
                raise ValueError(f"Input SHA-256 mismatch: {name}")
            b = b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError(f"Input SHA-256 mismatch: {name}")
        sources[name] = b
    out.mkdir(exist_ok=False, parents=True)
    for name, data in sources.items():
        target = out / "data" / "archive" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
    cold = HERE.parents[1] / "verification/revision_followup/shot_precision_check.json"
    if not cold.is_file():
        cold = short / "shot_precision_check.json"
    if cold.is_file():
        shutil.copyfile(cold, out / "data/archive/inputs/short" / cold.name)
    for src in (HERE / "replay").iterdir():
        if src.suffix in (".py", ".ps1", ".cs"):
            shutil.copyfile(src, out / src.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New directory outside the repository")
    parser.add_argument("--short", type=Path, default=HERE.parent / "inputs" / "short",
                        help="Folder with robust_A/B/C.npz and robustness.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers <= 0 or not __debug__:
        parser.error("Use positive workers and enable Python assertions.")
    pwsh = shutil.which("pwsh")
    if not pwsh:
        parser.error("The expansion arithmetic kernels require PowerShell 7 with .NET 10.")
    out = args.work.resolve()
    if out.is_relative_to(HERE.parent) or any((d / ".git").exists() for d in (out, *out.parents)):
        parser.error("Choose a private work directory outside the calculations tree and Git repositories.")
    stage(out, args.short.resolve())
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def run(*cmd):
        print("Running", *cmd, flush=True)
        subprocess.run(cmd, cwd=out, check=True, env=env)

    def py(*cmd):
        run(sys.executable, "-B", *cmd)

    def kernel(script, *options):
        run(pwsh, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(out / script),
            "-Workers", str(args.workers), *options)

    # Check the exact, realized input arrays before numerical evaluation.
    py("prepare.py", "--inputs-only")
    ref = json.loads((HERE / "reference.json").read_text(encoding="utf8"))
    for name, digest in ref["coordinates_sha256"].items():
        with (out / name).open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != digest:
                raise ValueError(f"Perturbation streams differ: {name}")
    py("coeffs.py")
    py("quadcoeffs.py")
    kernel("run_quad.ps1")
    kernel("run.ps1")
    kernel("run_cholesky.ps1")
    workers = str(min(2, args.workers))
    py("prepare.py", "--reference-only", "--workers", workers)
    py("select_deep.py")
    py("deep.py", "--workers", workers)
    py("deep.py", "--list", "suspects.csv", "--out", "deep_suspects.csv",
       "--bits", "210", "--workers", workers)
    py("deep.py", "--list", "very_close.csv", "--out", "deep_80.csv",
       "--bits", "256", "--mp-dps", "80", "--workers", workers)
    py("cases_80.py")
    py("probe.py")
    kernel("probe/run_quad.ps1", "-Count", "4", "-Stop", "3")
    py("probe.py", "--check")
    py("audit.py")
    with np.load(HERE / "high_precision.npz") as a, np.load(out / "high_precision.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    print("All high-precision decisions, including the runner-up pairs, agree.")
    print("Binary64 baseline differences can depend on the numerical libraries.")


if __name__ == "__main__":
    main()
