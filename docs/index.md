# brkraw-fmri

brkraw-fmri is a functional MRI add-on for [brkraw](https://github.com/BrkRaw/brkraw). It adds:

- the `brkraw fmri` command with the sub-commands `glm`, `average`, `rest`, `qc` and `distortion` ([CLI](cli.md));
- an fMRI window in brkraw-viewer ([Viewer](viewer.md));
- BIDS sidecar specs for functional scans, opt-in ([Sidecar](sidecar.md));
- a Python library (`brkraw_fmri`) behind both ([Methods](methods.md)).

Results are written with brkraw's own output rules (layout names, context maps, `-o`, `--prefix`), so
they sit next to what `brkraw convert` writes.

## Install

The package needs brkraw >= 0.6.1, numpy, nibabel and matplotlib; pip installs them.

    pip install brkraw brkraw-fmri
    # or
    uv pip install brkraw brkraw-fmri

For the fMRI window add the `viewer` extra (brkraw-viewer 0.6.1 or a later 0.6 version):

    pip install "brkraw-fmri[viewer]"

brkraw discovers the add-on through its entry points (`brkraw.cli`, `brkraw.viewer.hook`); no extra
setup is needed. Check with `brkraw fmri --help`.

## Rust or numpy

The Rust code is one compiled file inside the package (`brkraw_fmri._accel`), not a package of its own. When
it is there, the steps below use it. There is no option to set.

| Step in Rust | Where it is used | Without the compiled file |
| --- | --- | --- |
| Smoothing of a series in memory | the command line and the window | numpy |
| EPI distortion correction | `brkraw fmri distortion`, step 2 of the window, `steps.preprocess` and `steps.preprocess_files` with a reversed scan | nothing: the step does not run |
| Motion correction from file to file | `steps.preprocess_files`, `steps.realign_held_file`, steps 2 and 3 of the window | numpy |
| Smoothing from file to file | `steps.preprocess_files`, step 2 of the window | numpy |
| Cleaning (model) and normalization from file to file | `steps.preprocess_files`, step 2 of the window | numpy |
| Statistics over time and region signals of a file | `steps.preprocess_files`, step 2 of the window | numpy |

Without the compiled file, `brkraw fmri distortion` stops with exit status 2 and this message:

    distortion correction needs the compiled Rust module brkraw_fmri._accel, which this installation does not have; install a platform wheel of brkraw-fmri or build the module with python scripts/build_accel.py.

The window then has no **Distortion correction** row in step 2. In the library, the call raises `ImportError`
with the same message.

Steps 2 and 3 of the window correct motion from file to file, in Rust with the compiled file and in numpy
without it. Without the compiled file, the model and the normalization of step 2 still read the whole series.
`--motion-correct` on the command line works on arrays in memory and is numpy, also when the compiled file is
there.

How close Rust and numpy are, as the tests check it on synthetic data:

- Smoothing of a series in memory: equal values. The tests ask for equality, without a tolerance.
- Smoothing from file to file: compared with smoothing in memory, within 2e-4 of the mean signal inside the
  mask.
- Motion correction from file to file: compared with the numpy correction in memory. The two estimated
  motions differ by at most 0.002 voxel at any mask voxel. The series agree within 2e-4 of the mean signal inside
  the mask.
- Cleaning and normalization from file to file: within 2e-4 of the mean signal without normalization, 0.02 for
  grand-mean and percent, and 0.01 for z-score, in the unit of the result.
- Statistics over time and region signals: relative tolerance 1e-12 for means and 1e-10 for variances.
- EPI distortion correction: there is no numpy version to compare with.

| Install | Compiled file |
| --- | --- |
| `pip install brkraw-fmri` on Windows (64-bit Intel/AMD), macOS (Intel, Apple silicon) or Linux (x86_64, aarch64), CPython 3.9 or newer | there; nothing to compile |
| `pip install brkraw-fmri` anywhere else | not there |
| `pip install .` in a checkout, or a git URL | not there |
| `python scripts/build_accel.py` in a checkout, then `pip install -e .` | there |

Installing from the index is the first way. An install from the source never compiles by itself, also when Rust
is on the computer: run `python scripts/build_accel.py` first, then `pip install -e .`.

### Build the Rust code in a checkout

Install [Rust](https://rustup.rs) first and open a new terminal, so that `cargo` is found. Then, in the checkout and
with the Python that will run brkraw-fmri:

    python -m pip install maturin
    python scripts/build_accel.py
    python -m pip install -e .

The script builds `src/accel`. Its last line names the file it wrote, on Linux and macOS

    Wrote <checkout>/src/brkraw_fmri/_accel.abi3.so

and on Windows `_accel.pyd`. When maturin or Rust is missing, it builds nothing and names what to install.

Use the editable install (`-e`): a plain `pip install .` leaves the compiled file out. Run the
script again when the checkout has changed. Its options `--into`, `--from` and `--out` make the platform
wheels of a release; they are not needed here.

### See which one runs

    python -c "from brkraw_fmri.preprocess import smoothing_code; print(smoothing_code())"

tells which code smooths. It prints `numpy`, or `rust` with the version of the compiled file, for example
`rust 0.2.0rc1`. A compiled file that does not load counts as absent: the line then says `numpy`.

The fMRI window writes the same once into the Log of the viewer, for example `fMRI: smoothing: rust 0.2.0rc1`.

## Quick start

Task fMRI, scan 5 of a Bruker study, GLM with a stimulus-minus-rest contrast:

    brkraw config set fmri.output_dir derivatives/fmri
    brkraw fmri glm /data/study -s 5 --events events.tsv \
        --contrast "stim-rest=stim-rest" --ar1 -o out/

Resting state, scan 7, default metrics (ALFF, fALFF, ReHo, FC strength) plus QC:

    brkraw fmri rest /data/study -s 7 --detrend 1 --bandpass 0.01 0.1 -o out/
    brkraw fmri qc /data/study -s 7 -o out/

Results land in `out/derivatives/fmri/`. See [CLI](cli.md) for every option and the naming rule.

## Status

- `SliceTiming` is on hold (not written to sidecars until studied from raw data).
- In Rust, with the compiled file: smoothing, EPI distortion correction, and the file-to-file steps of the
  library, which steps 2 and 3 of the window use ([Rust or numpy](#rust-or-numpy)). `--motion-correct` on the
  command line is a numpy rigid-body implementation. Motion parameters can also be supplied (`--motion FILE`).
- BIDS derivative files (dataset_description.json and similar) are out of scope here; they come
  later with brkraw-bids.
