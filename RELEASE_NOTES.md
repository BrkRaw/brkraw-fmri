# Release v0.1.0b2

Second beta of brkraw-fmri. Published to TestPyPI.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b4)

## Changes since 0.1.0b1

- The fMRI tab works on the raw scan shown in brkraw-viewer: it reads the whole 4D series (needs
  brkraw-viewer 0.5.0b4), not only NIfTI. Events outside the run are refused with a clear message.
- Clusters: connected clusters of a statistical map become a label layer, one label per cluster, with
  per-cluster time courses.
- Window average: mean (and SEM) from onset - x s to onset + duration + alpha, per cluster label,
  segmentation label, ROI or the crosshair, plotted in the viewer's label plot window.
- Volume TR is entered by the user (no auto-fill, because header TR values can be per excitation); a
  "Use" button copies the header value.
- Packaging: brkraw upper bound < 0.7.

# Release v0.1.0b1

First beta of brkraw-fmri, the functional MRI add-on for brkraw. Published to TestPyPI.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b3)

## Features

- BIDS sidecar add-on: opt-in sidecar specs for functional scans.
- Paradigm and events: events.tsv (`onset`, `duration`, `trial_type`) with block generation.
- GLM: contrasts, HRF derivatives, cosine drift, AR(1) whitening, motion confounds.
- Epoch and block averages: mean and SEM per condition.
- Resting-state preprocessing: discard, detrending, nuisance models, global signal, band-pass, smoothing.
- Metrics: ALFF, fALFF, ReHo, FC strength, seed FC, tSNR.
- QC: FD and DVARS traces, spikes, tSNR/mean/SD maps, summary, carpet plot.
- Motion correction: numpy rigid-body realignment (`--motion-correct`), or supply parameters with `--motion`.
- CLI `brkraw fmri glm|average|rest|qc`: output options follow `brkraw convert`
  (`-o`, `--prefix`, `--overwrite`, context maps, sidecars). The config key `fmri.output_dir`
  (for example `brkraw config set fmri.output_dir derivatives/fmri`) is joined to the output base folder.
- Viewer fMRI tab: Paradigm, GLM, Averages, Resting state and QC sub-tabs, with results as overlay layers.
  A temporary NIfTI mode opens a 4D NIfTI file in the viewer and needs brkraw-viewer >= 0.5.0b3.

## Known limits

- SliceTiming is on hold.
- A Rust motion-correction core is planned; the current implementation is numpy.
- Tested on synthetic data only; validate results on your own data before relying on them.
- Scans with several slice packs are not supported.
