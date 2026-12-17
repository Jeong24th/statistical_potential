"""Record thinned positions from the unmodified public parallel-tempering sampler.

The driver checks the sampler source and original archives before starting.
The trajectory loop follows PTSampler.run. Only the output differs. gas_input.py
separately remeasures every thinned position and checks all seven columns.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
from mc_ensemble import PTSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layout import WORK, REFERENCE, check_digest, read_json

CONFIG = {"A": ("mixed", 1001), "B": ("random", 2002), "C": ("crystal", 3003)}


def trajectory(sm, label, burn=5000, sweeps=30000, thin=10, swap_every=2):
    coords = np.empty((sm.M, sweeps // thin, sm.N, 2), dtype="<f8")
    for adapt, count in ((True, burn), (False, sweeps)):
        if not adapt:
            for counter in (sm.acc, sm.prop, sm.swap_acc, sm.swap_try):
                counter[:] = 0
        for s in range(count):
            sm.sweep(adapt=adapt)
            if s % swap_every == 0:
                sm.swap_round(s // swap_every % 2)
            if not adapt and s % thin == 0:
                coords[:, s // thin] = sm.pos
            if s % 1000 == 0:
                phase = "burn" if adapt else "sample"
                print(label, phase, s, "/", count, flush=True)
    return coords


def reconstruct(label):
    kind, seed = CONFIG[label]
    reference = read_json(REFERENCE / "gas_input.json")
    archive = WORK / "inputs" / f"N55_run{label}.npz"
    check_digest(archive, reference["source"][archive.name])
    with np.load(archive) as src:
        assert tuple(src[k].item() for k in ("burn", "sweeps", "thin", "N", "partial")) == (5000, 30000, 10, 55, False)
        sm = PTSampler(55, src["temps"], seed, kind)
        assert sm.rng.bit_generator.state["bit_generator"] == "PCG64"
        coords = trajectory(sm, label)
        np.testing.assert_array_equal(sm.sigma, src["sigma"])
        np.testing.assert_array_equal(sm.acc / sm.prop, src["acc_rate"])
        np.testing.assert_array_equal(sm.swap_acc / sm.swap_try, src["swap_rate"])
        np.testing.assert_equal(sm.badlogdet, src["badlogdet"].item())
    dest = WORK / "long_replay" / f"N55_run{label}.npy"
    np.save(dest, coords, allow_pickle=False)
    check_digest(dest, reference["positions"][label])
    print(label, "matched widths, rates and reconstructed coordinate hash", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(3, int(os.environ["S21_WORKERS"]))) as pool:
        list(pool.map(reconstruct, CONFIG))
