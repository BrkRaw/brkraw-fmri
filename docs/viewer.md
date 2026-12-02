# Viewer tab

With brkraw-viewer >= 0.5.0b4 installed (`pip install "brkraw-fmri[viewer]"`) the viewer shows an
**fMRI** tab for the loaded scan. The tab reads the whole 4D series of the raw scan shown in the viewer
(not only NIfTI); events outside the run are refused with a clear message. The top row has the TR (s)
field, a **Use** button, the **Save results** button and a status line. Errors appear in the status line;
the viewer keeps running.

## Volume TR

The volume TR is entered by the user and is not filled in automatically, because header TR values can be
per excitation. **Use** copies the header value into the field; check it before you run an analysis.

## Opening a NIfTI file

The fMRI tab's **NIfTI file...** button opens a 4D NIfTI in the Viewer tab through the viewer's external
image mode (needs brkraw-viewer 0.5.0b3 or later with `viewer_api.open_external`). The TR is read from the
NIfTI header. While the mode is active:

- the loaded dataset is unloaded; only the Viewer and Extensions tabs (and Config) stay usable, while
  Addons, Params and Convert are disabled;
- results always become layers on the shown image;
- saving (maps, tables, `motion.tsv`) is disabled for an external image; loading and saving `events.tsv`
  still works;
- ROI averages are computed by the tab from the ROI shape;
- opening a dataset through the viewer leaves the mode.

This is a temporary mode until the viewer opens NIfTI files natively (folder navigation in the sidebar is
planned).

Sub-tabs:

- **Paradigm**: the event table (`onset`, `duration`, `trial_type`). Add or remove rows, **Generate
  blocks** (first onset, on, off, repeats, condition), **Load events.tsv**, **Save events.tsv**.
- **GLM**: HRF derivatives (none, time, time+dispersion), drift cutoff (s, default 128), AR(1),
  display threshold |z| (default 3.1), colour map, and contrasts one per line as `name: v1 v2 ...`.
  **Run GLM** shows the resulting maps as overlay layers.
- **Averages**: source (crosshair, roi, label), mode (epoch or block), pre/post, block and recovery
  seconds. **Compute** plots mean and SEM per condition; the source can follow the crosshair.
- **Clusters**: connected clusters of a statistical map become a label layer, one label per cluster, with
  a time course per cluster.
- **Window average**: mean (and SEM) from onset - x s to onset + duration + alpha, for each cluster label,
  segmentation label, ROI or the crosshair. The result is plotted in the viewer's label plot window.
- **Resting state**: discard, detrend order, nuisance model (0/6/12/24), global signal, band-pass,
  smoothing, mask, and the metrics ALFF, fALFF, ReHo (7/19/27 neighbours), FC strength and seed FC
  (seed from crosshair, roi or label). **Load motion** supplies motion parameters; the **Motion correction** checkbox realigns the series
  first (see [Methods](methods.md#motion)).
- **QC**: **Motion correction** checkbox, FD radius, **Run QC** (FD and DVARS traces, spikes, tSNR/mean/SD maps, summary), **Carpet**.

## Save

**Save results** (disabled for an external NIfTI image) writes everything shown, using the viewer's own output rules: the Convert tab's output
folder, the scan's rendered layout name, the viewer's sidecar switch and compression setting. The
config key `fmri.output_dir` is joined to the output folder exactly as in the [CLI](cli.md#output-folder-rule).
Files are `<layout name>[_desc-<label>]_<result>`: maps as NIfTI, plus `qc.json`, `motion.tsv` (when
motion parameters exist) and `average.tsv` (one per condition, labelled with the condition). When a file
exists the viewer asks before overwriting it.
