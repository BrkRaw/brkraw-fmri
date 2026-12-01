# brkraw-fmri

Functional MRI add-on for [brkraw](https://github.com/BrkRaw/brkraw): `brkraw fmri glm|average|rest|qc`,
an fMRI tab in brkraw-viewer, and opt-in BIDS sidecar specs for functional scans.

    pip install brkraw brkraw-fmri            # add "[viewer]" for the viewer tab
    brkraw config set fmri.output_dir derivatives/fmri
    brkraw fmri glm /data/study -s 5 --events events.tsv -o out/

Documentation (docs/): [Home](docs/index.md), [CLI](docs/cli.md), [Viewer](docs/viewer.md),
[Methods](docs/methods.md), [Sidecar](docs/sidecar.md).

Notes: SliceTiming is on hold; motion correction is not in this release (the Rust motion core is
planned, a numpy implementation comes first), so motion parameters are an optional input.
