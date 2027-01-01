#!/usr/bin/env python3
"""Check an installed platform wheel: the Rust module loads, is used, and smooths as numpy does.

Run it with ``python -I`` in an environment that holds the wheel, so that the checkout is not on the path.
"""

import sys

import numpy as np

import brkraw_fmri
from brkraw_fmri import _accel, preprocess


def main() -> int:
    code = preprocess.smoothing_code()
    print(_accel.__file__, code)
    if code != "rust " + brkraw_fmri.__version__:
        print(f"error: smoothing runs with {code!r}, the package is {brkraw_fmri.__version__}", file=sys.stderr)
        return 1
    data = np.random.default_rng(0).normal(100.0, 20.0, (9, 8, 7, 20))
    decide = preprocess._accelerator
    for kind in (np.float32, np.float64):
        series = data.astype(kind)
        rust = preprocess.smooth(series, 0.7, (0.3, 0.3, 0.5))
        preprocess._accelerator = lambda: (None, "")
        plain = preprocess.smooth(series, 0.7, (0.3, 0.3, 0.5))
        preprocess._accelerator = decide
        if not np.array_equal(rust, plain):
            print(f"error: {kind.__name__}: Rust and numpy differ by up to {np.abs(rust - plain).max()}", file=sys.stderr)
            return 1
    print("Rust and numpy give the same values.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
