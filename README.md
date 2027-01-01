# brkraw-fmri

Functional MRI add-on for [brkraw](https://github.com/BrkRaw/brkraw): `brkraw fmri glm|average|rest|qc`,
an fMRI window in brkraw-viewer, and opt-in BIDS sidecar specs for functional scans.

    pip install brkraw brkraw-fmri            # add "[viewer]" for the fMRI window
    brkraw config set fmri.output_dir derivatives/fmri
    brkraw fmri glm /data/study -s 5 --events events.tsv -o out/

## Install, and which code runs

- **From the index**: `pip install brkraw-fmri`, nothing else to do. On Windows (64-bit Intel/AMD), macOS and
  Linux (x86_64, aarch64) with CPython 3.9 or newer the Rust code is inside; anywhere else the numpy version
  runs, with the same results.
- **From the source, without Rust**: `pip install .` in a checkout, or a git URL. It runs with numpy.
- **From the source, with Rust**: `python scripts/build_accel.py` in the checkout, then `pip install -e .`. It
  needs maturin and Rust.
- **Which one runs**: `python -c "from brkraw_fmri.preprocess import smoothing_code; print(smoothing_code())"`
  prints `numpy`, or `rust` and the version. Details: [Rust or numpy](docs/index.md#rust-or-numpy).

Documentation (docs/): [Home](docs/index.md), [CLI](docs/cli.md), [Viewer](docs/viewer.md),
[Methods](docs/methods.md), [Sidecar](docs/sidecar.md).

Notes: SliceTiming is on hold. The smoothing is in Rust; the built-in motion correction (`--motion-correct`) is not,
it is a numpy rigid-body implementation. Motion parameters can also be supplied with `--motion`.
