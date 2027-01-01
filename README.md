# brkraw-fmri

Functional MRI add-on for [brkraw](https://github.com/BrkRaw/brkraw): `brkraw fmri glm|average|rest|qc|distortion`,
an fMRI window in brkraw-viewer, and opt-in BIDS sidecar specs for functional scans.

    pip install brkraw brkraw-fmri            # add "[viewer]" for the fMRI window
    brkraw config set fmri.output_dir derivatives/fmri
    brkraw fmri glm /data/study -s 5 --events events.tsv -o out/

## Install, and which code runs

- **From the index** (the first way): `pip install brkraw-fmri`, nothing has to be compiled. On Windows
  (64-bit Intel/AMD), macOS and Linux (x86_64, aarch64) with CPython 3.9 or newer the Rust code is inside.
- **From the source**: an install never compiles by itself, also when Rust is on the computer. `pip install .`
  in a checkout, or a git URL, has no Rust code.
- **From the source, with Rust**: first `python scripts/build_accel.py` in the checkout, then `pip install -e .`.
  The script needs maturin and Rust.
- **EPI distortion correction needs the Rust code**: without it there is no numpy version and the step does not run.
- **The other Rust steps**: without the Rust code they run in numpy. Which steps, and how close the values are:
  [Rust or numpy](docs/index.md#rust-or-numpy).
- **Which one runs**: `python -c "from brkraw_fmri.preprocess import smoothing_code; print(smoothing_code())"`
  prints `numpy`, or `rust` and the version.

Documentation (docs/): [Home](docs/index.md), [CLI](docs/cli.md), [Viewer](docs/viewer.md),
[Methods](docs/methods.md), [Sidecar](docs/sidecar.md).

Notes: SliceTiming is on hold. With the compiled file, these run in Rust: smoothing, EPI distortion correction,
and, in the file-to-file preprocessing of the Python library and in steps 2 and 3 of the window, motion correction,
smoothing, cleaning, normalization, time statistics and region signals (numpy without it). `--motion-correct` on
the command line is numpy. Motion parameters can also be supplied with `--motion`.
