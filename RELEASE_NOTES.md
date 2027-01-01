# Release v0.2.0

Release candidate for 0.2.0. Smoothing, EPI distortion correction and the file-to-file preprocessing of the
library, which steps 2 and 3 of the fMRI window use, run in Rust. The distortion correction needs the compiled
Rust code. `--motion-correct` on the command line is numpy. The averages of `brkraw fmri average` can differ from 0.1.0, see
Changed.

## Added

- Rust code inside the package: `pip install brkraw-fmri` brings it on Windows (64-bit Intel/AMD), macOS and
  Linux (x86_64, aarch64), and nothing has to be compiled. Smoothing, EPI distortion correction and, from file to
  file, motion correction, smoothing, cleaning, normalization, time statistics and region signals run in Rust.
  Without the compiled file numpy does the work, except the distortion correction, which does not run. An install
  from the source never compiles by itself: run `python scripts/build_accel.py` first, then `pip install -e .`.
  Smoothing in memory gives equal values in both; other steps are compared within tolerances, see
  `docs/index.md`, Rust or numpy.
- EPI distortion correction with a reversed blip pair: `brkraw fmri distortion` and step 2 of the fMRI window.
  It needs the compiled Rust code.
- Preprocessing from file to file with little memory: `steps.preprocess_files` in the Python library, used by
  step 2 of the fMRI window; step 3 estimates motion from file to file too. With the compiled file these run in
  Rust, without it in numpy. Without the compiled file, the model and the normalization still read the whole series.
- The fMRI window keeps its working files as float32 in the brkraw cache, under `<brkraw cache>/fmri/`: a copy
  of the shown scan and the motion correction of step 3 in the folder of the scan, and the series of step 2 in the
  run folder (preprocessed and cleaned, and where asked for unsmoothed and normalized). Each file takes
  voxels x volumes x 4 bytes per scan (the volumes left out are not in the motion correction or the series of
  step 2). The Log of the viewer says how much a run of step 2 keeps.
- The brain mask can be edited in the viewer: **Edit** in step 1 of the fMRI window, paint with the viewer's
  Segment tool, then **Use** or **Cancel**. Use makes the painted voxels the mask, and the later steps are open
  again; Cancel leaves mask, steps and results as they were.
- Responses for human (SPM), mouse and rat in step 4 of the fMRI window, each with its source. Own responses can
  be saved (**Save as...**), exported to a file and imported from one.
- Registration engines for motion correction: `--engine auto|numpy|sprep|ants` on `brkraw fmri glm`, `rest`
  and `qc` (used with `--motion-correct`). `numpy` is built in and stays the default; `sprep`
  (sordino-prep `sprep-allineate`) and `ants` (`antsRegistration`) are optional external programs found on
  `PATH` or through the config keys `fmri.registration.sprep` and `fmri.registration.ants`. The engine, its
  version and the command lines are recorded in the sidecar. No new required dependency.
- Atlas registration: `brkraw fmri atlas register|apply|qc`. Two stages (affine on masks, then SyN on images
  plus masks) bring a template and its labels onto the subject anatomical grid and, with `--func`, onto the
  functional grid. Outputs are ITK-compatible transforms, warped masks and labels, and `qc.json` (Dice of the
  warped mask, missed components, volume ratio, engine and command lines). Stage B needs ANTs; without it the
  run stops after the affine stage, is marked partial and exits with status 2.
- `brkraw fmri average --labels FILE`: one epoch average per label.

## Changed

- `brkraw fmri average` places events as the fMRI window does: a volume counts at its middle, and an event between
  two volumes is no longer rounded to one. Which events enter the average has changed too: see `docs/cli.md`,
  Which events count. By default the window now begins two TR, and at least 2 s, before the event.
- Malformed settings of a response, in a saved GLM or in a file of responses, are refused, and the message names
  the setting, for example `Parameters.peak: not a number: 'abc'`.
- matplotlib is installed with the package. The `viewer` extra needs brkraw-viewer 0.6.1 or a later 0.6 version.

## Notes

- SyN (stage B) is tested end to end with real ANTs 2.6.0 and for not lowering whole-mask Dice on synthetic
  data. Its gain over the affine stage is not yet validated on real data.
- Documentation: `docs/cli.md`, `docs/methods.md` (Atlas registration, Engines) and `docs/dev/registration.md`.

# Release v0.1.0

Date: 2026-12-08

First final release of brkraw-fmri and its first release on PyPI. It is the line for brkraw-viewer 0.5.x
(brkraw-viewer 0.5.0 is released together with it). It collects everything from the eight betas (0.1.0b1 to
0.1.0b8), plus one viewer fix made for brkraw-viewer 0.5.0 (see Fixed).

## Requirements

- brkraw >= 0.6.1, < 0.7
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs `brkraw-viewer>=0.5.0,<0.6`)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Fixed since 0.1.0b8

- Viewer GLM panel layout: the threshold Apply button and the time-plot Plot button moved to their own row, so the
  result columns line up on brkraw-viewer 0.5.0.

## What brkraw-fmri 0.1.0 provides

- CLI `brkraw fmri glm|average|rest|qc`; output options follow `brkraw convert`.
- Opt-in BIDS sidecar specs for functional scans.
- Paradigm and events (`events.tsv` with `onset`, `duration`, `trial_type`) with block generation.
- Preprocessing for task and rest data: discard volumes, motion correction (numpy rigid-body realignment, or
  supplied parameters), detrend, high-pass or band-pass, smoothing, normalise (grand-mean, % signal change, z-score).
- GLM with contrasts, HRF derivatives, cosine drift, AR(1) whitening and motion confounds; clusters with p (FWE).
- Epoch and block averages (mean and SEM per condition), including image-level averages.
- Resting state metrics: ALFF, fALFF, ReHo, FC strength, seed FC, tSNR.
- QC: FD and DVARS traces, spikes, tSNR/mean/SD maps, carpet plot, PDF or PNG report.
- Optional brain mask through the niseg Python API.
- fMRI tab in brkraw-viewer with Preprocess, Paradigm, Average, GLM model, GLM results, Resting state, QC and
  Brain mask sub-tabs; results appear as overlay layers; processed data is cached under `<brkraw cache>/fmri/`.

## Known limitations

- SliceTiming is on hold.
- A Rust motion-correction core is planned; the current implementation is numpy.
- Tested mainly on synthetic data; validate results on your own data before relying on them.
- Scans with several slice packs are not supported.
- brkraw-fmri 0.2.0 is for brkraw-viewer 0.6.

The beta sections below keep the detailed history.

---

# Release v0.1.0b8

Eighth beta of brkraw-fmri. Packaging and documentation only; no behaviour change.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b8, < 0.6, != 0.5.0rc1)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Changes since 0.1.0b7

- The `viewer` extra is `brkraw-viewer>=0.5.0b8,<0.6,!=0.5.0rc1`: 0.1.x is the line for brkraw-viewer 0.5.x
  (viewer 0.5.0 final is built from 0.5.0b9).
- brkraw-viewer 0.5.0rc1 previewed the 0.6 changes (NIfTI mode, data-gated Extensions) and is excluded.
- brkraw-fmri 0.2.0 is for brkraw-viewer 0.6 and uses the viewer's open data (the Bruker scan or NIfTI file that is
  open in the viewer).
- `docs/viewer.md` carries the same install note.

---

# Release v0.1.0b7

Seventh beta of brkraw-fmri.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b8, unchanged)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Changes since 0.1.0b6

fMRI tab:

- Clearer names and tooltips on the panel top bar: Save results is now **Save all results...** (writes every
  finished result), Mask / **Mask value** / **Atlas (ROIs)** (were Mask / label / Labels) and **Plot markers**;
  every control there has a tooltip (WI-0240).
- Scrolling a tab no longer leaves a gap above the content, also when the scroll bar is inactive; the
  Preprocess rows and the rows of every other tab sit on one aligned label/field grid (WI-0250).

---

# Release v0.1.0b6

Sixth beta of brkraw-fmri.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b8, for the shared Log window)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Changes since 0.1.0b5

fMRI tab:

- GLM maps are NaN outside the mask and below the threshold for every map kind (WI-0213).
- Fixed tab layout: pinned tab row, shared bottom progress bar and a Log button that opens the viewer's shared
  Log window (needs brkraw-viewer >= 0.5.0b8; hidden otherwise) (WI-0216).
- Weighted preprocessing progress bar (WI-0214).
- GLM results sub-tabs Display / Layers / Clusters, Apply with threshold, and a Maps table whose Show adds or
  removes layers (WI-0218).
- Resting state layout: whole-brain maps (ALFF, fALFF, ReHo, FC strength) first, Seed FC section, restrict to
  mask; results table Show | Map | Colour map | Min | Max | Auto | Sym; Show adds or removes "RS ..." layers,
  Calculate adds the first metric only (WI-0219).
- tSNR in the QC sub-tab: summary line, histogram, QC maps table and QC tSNR/mean/SD layers (WI-0220).
- Default condition name is "event" instead of "block" (WI-0221).

---

# Release v0.1.0b5

Fifth beta of brkraw-fmri.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b7, for underlay input and the jet colour map)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Changes since 0.1.0b4

fMRI tab:

- Brain mask: the input is "Mean of data" or "Underlay" (enabled when the viewer offers `viewer_api.get_underlay`
  and an underlay is chosen). niseg runs on the underlay at its native resolution; when its grid differs from the
  functional grid, the mask is down-sampled with nearest neighbour to the functional grid. A hint line shows both
  grids, and the QC line states resample=none|nearest-to-functional.
- GLM results: new Range row (Min, Max, Auto on by default, Symmetric = -max..max of |values|, From data = 1st..99th
  percentile of the shown maps). Colour map and range change the shown layers in place, without a refit. Colour
  maps come from the viewer (jet needs brkraw-viewer >= 0.5.0b7).

---

# Release v0.1.0b4

Fourth beta of brkraw-fmri. Published to TestPyPI.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b6, for plot markers)
- Optional QC report: `pip install "brkraw-fmri[report]"` (matplotlib)
- Optional brain mask: install niseg and its models in the same environment

## Changes since 0.1.0b3

fMRI tab:

- The GLM tab is split into **GLM model** (design, HRF, contrasts) and **GLM results** (maps, clusters).
  Default contrasts are filled in from the events.
- Clusters: one shared threshold and the GLM mask; a table with p (FWE); go to peak or centroid; readable
  names (R1 / C1 / label #n). The minimum cluster size is set automatically by a Monte Carlo cluster-extent
  FWE test (p < 0.05), or typed by hand.
- The input data is chosen per action (Average, GLM, Resting state, QC). The GLM on Averaged data is set up
  automatically. The top selector is now named "View".
- Preprocess has a Normalise step: none, grand-mean, % signal change or z-score.
- Motion corrected data is kept and cached. Motion parameter and FD plots are added.
- QC report as PDF or PNG (`brkraw-fmri[report]`).
- Plots show the SEM image of averages and the SEM across events, and event markers.
- New **Brain mask** sub-tab: uses the niseg Python API when niseg is installed in the same environment
  (model and device are chosen in the tab; the tab is disabled with an install hint otherwise), with mask QC
  (volume, components, largest component fraction).
- File cache is now `<brkraw cache>/fmri/<data>_<proc>.npy`.

Packaging: version 0.1.0b4; viewer extra requires brkraw-viewer >= 0.5.0b6; the report extra is unchanged.

# Release v0.1.0b3

Third beta of brkraw-fmri. Published to TestPyPI.

## Requirements

- brkraw >= 0.6.1rc2, < 0.7 (unchanged)
- Optional viewer tab: `pip install "brkraw-fmri[viewer]"` (needs brkraw-viewer >= 0.5.0b5, for `show_derived` and `scan_identity`)

## Changes since 0.1.0b2

fMRI tab v0.3:

- Sub-tabs: Preprocess | Paradigm | Average | GLM | Resting state | QC.
- One-row action bar with progress and a Cancel button.
- Data selector: Raw, Preprocessed or Averaged.
- Preprocess for task and rest data: discard volumes, motion correction, detrend, high-pass or band-pass
  (cutoffs shown in Hz, with a warning when a cutoff cycle clashes with the task cycle), nuisance
  regression and smoothing.
- Image-level epoch average (pre + onset + post) with % change, shown in the viewer; "GLM on averaged block".
- GLM shows its model and HRF: editable peak, undershoot and ratio, the SPM canonical label, and a block
  (boxcar) option. It computes and saves all maps, adds only the chosen maps as layers, and applies the
  threshold and mask as NaN (transparent). The time plot shows the fitted model.
- Resting state is calculation only; results are opened from a View list, like brkraw-dti.
- Mask, Labels and seed are taken from the viewer's label layers.
- Layers and results of the previous scan are removed when the scan changes.
- File cache in the brkraw cache folder (`<brkraw cache>/fmri/<data>_<proc>.npy` + `.json`, int16 with
  slope/intercept); inspect or clear it with `brkraw cache info` and `brkraw cache clear`.

Library:

- Progress and cancel support.
- `image_epoch_average`.
- `glm.hrf`, `glm.describe_hrf`, `glm.describe_model`, `glm.result_maps`, `glm.fitted`.
- `metrics.calculate`.

Packaging: version 0.1.0b3; viewer extra requires brkraw-viewer >= 0.5.0b5.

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
