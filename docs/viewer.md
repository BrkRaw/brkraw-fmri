# Viewer tab

With brkraw-viewer >= 0.5.0b3 installed (`pip install "brkraw-fmri[viewer]"`) the viewer shows an
**fMRI** tab for the loaded scan. The top row has the TR (s) field (default 1.0; set it to the scan's
TR), the **Save results** button and a status line. Errors appear in the status line; the viewer keeps running.

## Data source

The **Data source** selector chooses what the analyses run on: **Shown scan** (the scan loaded in the
viewer) or **NIfTI file**, with optional mask and labels files. The TR is read from the NIfTI header.
Results become overlay layers only when the NIfTI grid matches the shown scan; otherwise they are
saved only. With a NIfTI source, results are saved to
`<Convert output folder>/<fmri.output_dir>/<stem>_<result>`. When the grids differ, enter seed or
crosshair voxels as `i,j,k` indices.

Sub-tabs:

- **Paradigm**: the event table (`onset`, `duration`, `trial_type`). Add or remove rows, **Generate
  blocks** (first onset, on, off, repeats, condition), **Load events.tsv**, **Save events.tsv**.
- **GLM**: HRF derivatives (none, time, time+dispersion), drift cutoff (s, default 128), AR(1),
  display threshold |z| (default 3.1), colour map, and contrasts one per line as `name: v1 v2 ...`.
  **Run GLM** shows the resulting maps as overlay layers.
- **Averages**: source (crosshair, roi, label), mode (epoch or block), pre/post, block and recovery
  seconds. **Compute** plots mean and SEM per condition; the source can follow the crosshair.
- **Resting state**: discard, detrend order, nuisance model (0/6/12/24), global signal, band-pass,
  smoothing, mask, and the metrics ALFF, fALFF, ReHo (7/19/27 neighbours), FC strength and seed FC
  (seed from crosshair, roi or label). **Load motion** supplies motion parameters; the **Motion correction** checkbox realigns the series
  first (see [Methods](methods.md#motion)).
- **QC**: **Motion correction** checkbox, FD radius, **Run QC** (FD and DVARS traces, spikes, tSNR/mean/SD maps, summary), **Carpet**.

## Save

**Save results** writes everything shown, using the viewer's own output rules: the Convert tab's output
folder, the scan's rendered layout name, the viewer's sidecar switch and compression setting. The
config key `fmri.output_dir` is joined to the output folder exactly as in the [CLI](cli.md#output-folder-rule).
Files are `<layout name>[_desc-<label>]_<result>`: maps as NIfTI, plus `qc.json`, `motion.tsv` (when
motion parameters exist) and `average.tsv` (one per condition, labelled with the condition). When a file
exists the viewer asks before overwriting it.
