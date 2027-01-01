"""Accuracy of two versions of motion.py on the same data with known motion.

Usage: python tests/compare_motion.py OLD_MOTION_PY NEW_MOTION_PY

Not collected by pytest. The "FAIR" phantom is an analytic object, larger than the image,
evaluated on a finer grid and averaged into voxels: no slice is zeroed at an edge when it
moves, and the truth does not depend on our own interpolation. Data: 64x64x16x16 with random
rigid motion, one data set per seed (12 seeds, run in parallel processes). The error of one
parameter in one seed is the RMS over the volumes of the demeaned difference to the truth.
Exit code 1 when a limit is broken.
"""
import argparse
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

SEEDS = 12
NAMES = ("tx", "ty", "tz", "rx", "ry", "rz")
SHAPE, VOX, NT = (64, 64, 16), (0.4, 0.4, 1.0), 16
SUB = (2, 2, 4)                                   # fine grid points per voxel
NOISE = 10.0                                      # on an object of 1000
ABS = np.array([0.002] * 3 + [0.0002] * 3)        # mm, rad
REL = 0.05                                        # mean over the seeds: 5 percent or ABS
SINGLE = 1.5                                      # one seed: SINGLE * old + ABS


def _matrix(p):
    """The 4x4 matrix of the motion parameters, independent of the versions compared."""
    rx, ry, rz = p[3:]
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    R = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
         @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
         @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, p[:3]
    return M


def phantom(seed):
    """``(data, true params)``; ``params`` as realign returns them (``ref(x) = vol(T x)``)."""
    rng = np.random.default_rng(seed)
    true = np.cumsum(rng.normal(0, 1, (NT, 6)) * ([0.03] * 3 + [0.005] * 3), axis=0)
    true -= true.mean(axis=0)
    half = (np.asarray(SHAPE) - 1) / 2 * np.asarray(VOX)
    axes = [((np.arange(n * s) + 0.5) / s - 0.5 - (n - 1) / 2) * v for n, s, v in zip(SHAPE, SUB, VOX)]
    X = np.stack(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).astype(np.float32)
    spots = (rng.uniform(-0.6, 0.6, (12, 3)) * half).astype(np.float32)
    width = rng.uniform(0.8, 2.5, 12)
    height = rng.uniform(-300, 300, 12)
    data = np.empty(SHAPE + (NT,))
    for t, p in enumerate(true):
        M = np.linalg.inv(_matrix(p)).astype(np.float32)
        Y = np.einsum("ij,jn->in", M[:3, :3], X) + M[:3, 3:4]
        v = np.full(Y.shape[1], 1000.0, dtype=np.float32)
        for c, s, h in zip(spots, width, height):
            d = (Y[0] - c[0]) ** 2
            d += (Y[1] - c[1]) ** 2
            d += (Y[2] - c[2]) ** 2
            d *= np.float32(-0.5 / s ** 2)
            np.exp(d, out=d)
            d *= np.float32(h)
            v += d
        r = (Y[0] / np.float32(0.75 * half[0])) ** 2
        r += (Y[1] / np.float32(0.6 * half[1])) ** 2
        r += (Y[2] / np.float32(1.3 * half[2])) ** 2     # longer than the slice stack
        np.sqrt(r, out=r)
        r -= 1
        r *= 8
        np.tanh(r, out=r)
        v *= 0.5 - 0.5 * r
        fine = v.reshape(SHAPE[0], SUB[0], SHAPE[1], SUB[1], SHAPE[2], SUB[2])
        data[..., t] = fine.mean(axis=(1, 3, 5)) + rng.normal(0, NOISE, SHAPE)
    return data, true


def load(path, name):
    """A motion.py file as a submodule of the installed package (it imports from it)."""
    import brkraw_fmri  # noqa: F401  (the parent of the loaded module)

    spec = importlib.util.spec_from_file_location("brkraw_fmri." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def error(module, data, true):
    """Six RMS errors of one version on one data set."""
    d = module.realign(data, voxel_size=VOX)[1] - true
    d -= d.mean(axis=0)
    return np.sqrt((d ** 2).mean(axis=0))


def errors(job):
    """``(old, new)`` errors of one seed; ``job`` is ``(seed, old path, new path)``."""
    seed, old_path, new_path = job
    data, true = phantom(seed)
    return error(load(old_path, "_cmp_old"), data, true), error(load(new_path, "_cmp_new"), data, true)


def report(old, new):
    """Print the table for errors (seeds, 6); returns True when every limit holds."""
    mean_old, mean_new = old.mean(axis=0), new.mean(axis=0)
    limit = np.maximum(mean_old * (1 + REL), mean_old + ABS)
    ratio = (new / (SINGLE * old + ABS)).max(axis=0)
    good = True
    print("%-4s %10s %10s %10s %24s" % ("par", "old", "new", "limit", "worst seed / its limit"))
    for k, name in enumerate(NAMES):
        ok = mean_new[k] <= limit[k] and ratio[k] <= 1
        good &= bool(ok)
        print("%-4s %10.5f %10.5f %10.5f %24.2f %s"
              % (name, mean_old[k], mean_new[k], limit[k], ratio[k], "" if ok else "BROKEN"))
    print("units: tx ty tz mm, rx ry rz rad; mean error over %d seeds" % len(old))
    return good


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args(argv)
    paths = os.path.abspath(args.old), os.path.abspath(args.new)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(errors, [(seed,) + paths for seed in range(SEEDS)]))
    return 0 if report(np.array([r[0] for r in results]), np.array([r[1] for r in results])) else 1


if __name__ == "__main__":
    sys.exit(main())
