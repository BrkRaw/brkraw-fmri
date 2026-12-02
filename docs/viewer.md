# Viewer tab

With brkraw-viewer >= 0.5.0b5 installed (`pip install "brkraw-fmri[viewer]"`) the viewer shows an
**fMRI** tab for the loaded scan. The tab reads the whole 4D series of the raw scan shown in the viewer
(not only NIfTI); events outside the run are refused with a clear message. Errors appear in the status
line; the viewer keeps running.

## Top bar

One row holds the TR (s) field with a **Use** button, the **Data** selector (Raw, Preprocessed, Averaged),
the action buttons, a progress indicator and **Cancel**, which stops the running job. The volume TR is
entered by the user and is not filled in automatically, because header TR values can be per excitation;
**Use** copies the header value, so check it before you run an analysis. **Save results** writes what is
shown (see [Save](#save)).

Sub-tabs, in order: **Preprocess**, **Paradigm**, **Average**, **GLM**, **Resting state**, **QC**.

When the scan changes, the layers and results of the previous scan are removed.

## Preprocess

Works for task and resting-state data. Steps: discard volumes, motion correction (see
[Methods](methods.md#motion)), detrend, high-pass or band-pass filtering, nuisance regression and
smoothing. Cutoffs are shown in Hz; a warning appears when a cutoff cycle clashes with the cycle of the
task events. The result is selectable as **Preprocessed** in the Data selector.

## Paradigm

The event table (`onset`, `duration`, `trial_type`). Add or remove rows, **Generate blocks** (first onset,
on, off, repeats, condition), **Load events.tsv**, **Save events.tsv**.

## Average

Image-level epoch average: pre + onset + post seconds around each event, shown in the viewer as % change.
The result is selectable as **Averaged** in the Data selector, and can be passed to the GLM
("GLM on averaged block").

## GLM

Shows its model and HRF. The HRF peak, undershoot and ratio are editable; the SPM canonical HRF has its
own label, and a block (boxcar) option is available. Other options: drift cutoff, AR(1), display
threshold and contrasts, one per line as `name: v1 v2 ...`. **Run** computes and saves all maps but adds
only the chosen maps as layers. The threshold and the mask are applied as NaN, so masked voxels are
transparent. The time plot shows the data with the fitted model.

## Resting state

Calculation only: results are opened from a **View** list, as in brkraw-dti. Metrics are ALFF, fALFF,
ReHo, FC strength and seed FC. **Mask**, **Labels** and the seed are taken from the viewer's label
layers.

## QC

FD radius, **Run QC** (FD and DVARS traces, spikes, tSNR/mean/SD maps, summary) and **Carpet**.
Motion parameters can be loaded from a file.

## Cache

Preprocessed and averaged data are cached in the brkraw cache folder as
`<brkraw cache>/fmri/<data>_<proc>.npy` plus a `.json`, stored as int16 with slope and intercept.
Inspect or clear it with `brkraw cache info` and `brkraw cache clear`.

## Opening a NIfTI file

The **NIfTI file...** button opens a 4D NIfTI in the Viewer tab through the viewer's external image mode.
The TR is read from the NIfTI header. While the mode is active the loaded dataset is unloaded, results
always become layers, saving maps and tables is disabled (loading and saving `events.tsv` still works),
and opening a dataset leaves the mode.

## Save

**Save results** (disabled for an external NIfTI image) writes everything shown, using the viewer's own
output rules: the Convert tab's output folder, the scan's rendered layout name, the viewer's sidecar
switch and compression setting. The config key `fmri.output_dir` is joined to the output folder exactly
as in the [CLI](cli.md#output-folder-rule). Files are `<layout name>[_desc-<label>]_<result>`: maps as
NIfTI, plus `qc.json`, `motion.tsv` (when motion parameters exist) and `average.tsv`. When a file exists
the viewer asks before overwriting it.
