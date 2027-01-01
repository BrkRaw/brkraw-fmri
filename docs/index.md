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

The smoothing exists twice, in Rust and in numpy. The Rust code is one compiled file inside the package
(`brkraw_fmri._accel`), not a package of its own. When it is there it is used, else numpy; there is no option
to set. Both give the same values: the tests compare them and ask for equality, without a tolerance. The
motion correction is not in Rust.

| Install | What smooths |
| --- | --- |
| `pip install brkraw-fmri` on Windows (64-bit Intel/AMD), macOS (Intel, Apple silicon) or Linux (x86_64, aarch64) | Rust, with CPython 3.9 or newer |
| `pip install brkraw-fmri` anywhere else | numpy |
| `pip install .` in a checkout, or a git URL | numpy |
| `python scripts/build_accel.py` in a checkout, then `pip install -e .` | Rust |

### Build the Rust code in a checkout

Install [Rust](https://rustup.rs) first and open a new terminal, so that `cargo` is found. Then, in the checkout and
with the Python that will run brkraw-fmri:

    python -m pip install maturin
    python scripts/build_accel.py
    python -m pip install -e .

The script builds `src/accel`. Its last line names the file it wrote, on Linux and macOS

    Wrote <checkout>/src/brkraw_fmri/_accel.abi3.so

and on Windows `_accel.pyd`. When maturin or Rust is missing, it builds nothing and names what to install.

Use the editable install (`-e`): a plain `pip install .` leaves the compiled file out and runs with numpy. Run the
script again when the checkout has changed. Its options `--into`, `--from` and `--out` make the platform
wheels of a release; they are not needed here.

### See which one runs

    python -c "from brkraw_fmri.preprocess import smoothing_code; print(smoothing_code())"

prints `numpy`, or `rust` with the version of the compiled file, for example `rust 0.2.0rc1`. A compiled file that
does not load counts as absent: the line then says `numpy`.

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
- In Rust: the smoothing ([Rust or numpy](#rust-or-numpy)). Not in Rust: the motion correction; the built-in one
  (`--motion-correct`) is a numpy rigid-body implementation. Motion parameters can also be supplied
  (`--motion FILE`).
- BIDS derivative files (dataset_description.json and similar) are out of scope here; they come
  later with brkraw-bids.
