# brkraw-fmri

brkraw-fmri is a functional MRI add-on for [brkraw](https://github.com/BrkRaw/brkraw). It adds:

- the `brkraw fmri` command with four sub-commands: `glm`, `average`, `rest`, `qc` ([CLI](cli.md));
- an "fMRI" tab in brkraw-viewer ([Viewer](viewer.md));
- BIDS sidecar specs for functional scans, opt-in ([Sidecar](sidecar.md));
- a numpy-only Python library (`brkraw_fmri`) behind both ([Methods](methods.md)).

Results are written with brkraw's own output rules (layout names, context maps, `-o`, `--prefix`), so
they sit next to what `brkraw convert` writes.

## Install

The package needs brkraw >= 0.6.1rc2, numpy and nibabel.

    pip install brkraw brkraw-fmri
    # or
    uv pip install brkraw brkraw-fmri

For the viewer tab add the `viewer` extra (brkraw-viewer >= 0.5.0b3):

    pip install "brkraw-fmri[viewer]"

brkraw discovers the add-on through its entry points (`brkraw.cli`, `brkraw.viewer.hook`); no extra
setup is needed. Check with `brkraw fmri --help`.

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
- Motion correction: the Rust core is planned; a numpy implementation comes first. Until it is
  released in this package, motion parameters are an optional input (`--motion FILE`).
- BIDS derivative files (dataset_description.json and similar) are out of scope here; they come
  later with brkraw-bids.
