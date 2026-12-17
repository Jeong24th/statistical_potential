"""Rebuild the Fig. S21 long gas and control audit in a new directory.

With --coordinates, use the three hash-checked NPY reconstructions and recheck
all seven observables. Otherwise run the original sampler (potentially hours).
Both modes use the published S3 short-run decisions for the paired panels.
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
STEPS = HERE / "replay"
# Unmodified public mc_ensemble/mc_ensemble.py, with LF line endings.
# https://github.com/Jeong24th/statistical_potential/blob/f6b4e70e8b4da867e030ac163df6cb96bd9cc70c/mc_ensemble/mc_ensemble.py
SAMPLER_SHA256 = "6e97a5abff6260a2da2537ceb7b3553bc591450cb89e92a5011ca2ca269feb14"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stage(out, long, coordinates):
    hashes = read_json(HERE.parent / "comparison/long_run_inputs.json")
    gas = read_json(HERE / "gas_input.json")
    if hashes != gas["source"]:
        raise ValueError("Inconsistent long-run archive fingerprints.")
    src = STEPS / "long_replay/mc_ensemble.py"
    if hashlib.sha256(src.read_text(encoding="utf8").encode("utf8")).hexdigest() != SAMPLER_SHA256:
        raise ValueError("Bundled sampler differs from the public source (LF-normalized SHA-256).")

    def copy(source, dest, expected):
        shutil.copyfile(source, dest)
        with dest.open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {source.name}")

    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs").mkdir()
    (out / "long_replay").mkdir()
    for label in "ABC":
        name = f"N55_run{label}.npz"
        copy(long / name, out / "inputs" / name, hashes[name])
        if coordinates:
            name = f"N55_run{label}.npy"
            copy(coordinates / name, out / "long_replay" / name, gas["positions"][label])


def verify_arrays(out, name):
    with np.load(HERE / name) as expected, np.load(out / name) as actual:
        assert set(expected.files) == set(actual.files)
        for key in expected.files:
            np.testing.assert_array_equal(actual[key], expected[key], strict=True,
                                          err_msg=f"Mismatch in {name} [{key}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New directory outside the calculation tree and Git repositories")
    parser.add_argument("--long", type=Path, help="Directory containing N55_runA/B/C.npz")
    parser.add_argument("--coordinates", type=Path, help="Optional directory containing N55_runA/B/C.npy")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Enable assertions and specify a positive worker count.")
    if not shutil.which("pwsh"):
        parser.error("PowerShell 7.6 with .NET 10 is required for the expansion kernels.")
    long = args.long or next((folder for folder in
        (HERE.parent / "inputs/long", HERE.parents[1] / "mc_ensemble/out")
        if all((folder / f"N55_run{label}.npz").is_file() for label in "ABC")), None)
    if long is None:
        parser.error("Supply --long with the three N55_runA/B/C.npz archives.")
    out = args.work.resolve()
    if out.exists() or out.is_relative_to(HERE.parent) or any((p / ".git").exists() for p in out.parents):
        parser.error("--work must name a new directory outside the calculation tree and Git repositories.")
    stage(out, long, args.coordinates)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", BLIS_NUM_THREADS="1", S21_WORK=str(out),
               S21_WORKERS=str(args.workers), PYTHONOPTIMIZE="0")

    def run(step, *options):
        print("Running", step, *options, flush=True)
        subprocess.run([sys.executable, "-B", str(STEPS / step), *options],
                       check=True, env=env, cwd=out)

    if not args.coordinates:
        run("long_replay/reconstruct.py")
    run("controls_input.py")
    run("gas_input.py")
    verify_arrays(out, "gas_base.npz")
    run("baseline.py")
    verify_arrays(out, "baseline.npz")
    for group in ("controls", "gas"):
        run("kernels.py", group, "--workers", str(args.workers))
        run("fixed.py", group, "--workers", str(min(2, args.workers)))
        run("audit.py", group)
        verify_arrays(out, group + "_high.npz")
    run("bands.py")
    print("Verified all archived long-run observables, binary64 baselines, "
          "1,225,000 high-precision decisions and Fig. S21 bands.")


if __name__ == "__main__":
    main()
