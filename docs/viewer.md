# Viewer tab

!!! note "Viewer version"
    brkraw-fmri 0.1.x is the line for brkraw-viewer 0.5.x: the `viewer` extra is
    `brkraw-viewer>=0.5.0,<0.6`. brkraw-fmri 0.2.0 is for viewer 0.6 and
    uses the viewer's open data.

With brkraw-viewer >= 0.5.0 installed (`pip install "brkraw-fmri[viewer]"`) the viewer shows an
**fMRI** tab for the loaded scan. The tab reads the whole 4D series of the raw scan shown in the viewer
(not only NIfTI); events outside the run are refused with a clear message. Errors appear in the status
line; the viewer keeps running.

![fMRI tab in the viewer window](img/fmri-window.png)
*The fMRI tab in the viewer window.*

!!! note "Screenshots"
    The screenshots on this page come from synthetic data, not from a real subject.

## Top bar

The tab row is pinned at the top of the tab. One row holds the TR (s) field with a **Use** button, the **View** selector (Raw, Preprocessed, Averaged;
what is shown in the viewer) and the action buttons. The volume TR is
entered by the user and is not filled in automatically, because header TR values can be per excitation;
**Use** copies the header value, so check it before you run an analysis. **Save all results...** writes every
finished result (see [Save](#save)).

A second row holds the analysis controls. Every control on the top bar has a tooltip; hover a label to read it.

- **Mask**: the region GLM, Resting state and QC run in; saved maps are 0 outside it. `auto (intensity)` builds
  one from the signal; a file or a label layer can be chosen.
- **Mask value**: with a label layer as Mask, empty means every non-zero voxel and a number means only that
  label value.
- **Atlas (ROIs)**: a label volume for region-wise work (FC between regions, ROI time series and averages,
  label seeds). Unlike Mask it does not restrict the analysis.
- **Plot markers**: how paradigm events are drawn on time-series and motion plots: `bands` (event spans),
  `lines` (onset lines) or `off`.

Scrolling a tab no longer leaves a gap above the content, also when the content fits and the scroll bar is
inactive. The rows of every tab (Preprocess, Brain mask, Paradigm, Average, GLM model, Resting state, QC) sit
on one aligned label/field grid.

Sub-tabs, in order: **Preprocess**, **Brain mask**, **Paradigm**, **Average**, **GLM model**,
**GLM results**, **Resting state**, **QC**.

## Bottom bar

A bottom bar shared by all sub-tabs holds the progress bar, the status text, **Run**, **Cancel** (stops the
running job) and **Log**. **Log** opens the viewer's shared Log window; it needs brkraw-viewer >= 0.5.0 and
is hidden with older viewers. The preprocessing progress bar is weighted by the cost of each step, so it
advances evenly through the whole pipeline.

Each analysis action (Average, GLM, Resting state, QC) has its own **Input data** choice, so the data an
action reads does not depend on the View selector. The GLM on Averaged data is set up automatically.

When the scan changes, the layers and results of the previous scan are removed.

## Preprocess

![Preprocess sub-tab](img/fmri-preprocess.png)
*The Preprocess sub-tab with its step options.*

Works for task and resting-state data. Steps: discard volumes, motion correction (see
[Methods](methods.md#motion)), detrend, high-pass or band-pass filtering, nuisance regression and
smoothing, and a final **Normalise** step (none, grand-mean, % signal change or z-score). Cutoffs are shown in Hz; a warning appears when a cutoff cycle clashes with the cycle of the
task events. The result is selectable as **Preprocessed** in the View selector and as input data of the other actions.
Motion corrected data is kept and cached, and motion parameter and FD plots are shown.

## Brain mask

![Brain mask sub-tab](img/fmri-brain-mask.png)
*The Brain mask sub-tab with model, device and input choices.*

Computes a brain mask with the niseg Python API. The tab works only when niseg is installed in the same
environment as the viewer; install niseg and its models there (models are looked up in `NISEG_HOME`, or
`~/.niseg` when it is not set). Without niseg the tab is disabled and shows an install hint. Choose the
**model** and **device** (cpu or gpu) and the **input** in the tab, then **Run**.

The input is **Mean of data** or **Underlay**. Underlay is enabled when the viewer offers
`viewer_api.get_underlay` (brkraw-viewer >= 0.5.0) and an underlay is chosen. niseg always runs on the
underlay at its native (higher) resolution. When that grid differs from the functional grid, the resulting
mask is down-sampled with nearest neighbour to the functional grid. A hint line shows both grids, and the
record and QC line states `resample=none` or `resample=nearest-to-functional`.

The mask becomes a label layer, usable as **Mask** elsewhere, and a mask QC line reports the volume (mm3),
the number of connected components and the fraction of the largest component.

## Paradigm

![Paradigm sub-tab](img/fmri-paradigm.png)
*The Paradigm sub-tab with the event table.*

The event table (`onset`, `duration`, `trial_type`). Add or remove rows, **Generate blocks** (first onset,
on, off, repeats, condition; the default condition name is `event`), **Load events.tsv**, **Save events.tsv**.

## Average

![Average sub-tab](img/fmri-average.png)
*The Average sub-tab with epoch window settings.*

Image-level epoch average: pre + onset + post seconds around each event, shown in the viewer as % change.
The result is selectable as **Averaged** in the View selector, and can be used as input data of the GLM.
The average image also shows its SEM, and plots show the SEM across events and event markers.

## GLM model

![GLM model sub-tab](img/fmri-glm-model.png)
*The GLM model sub-tab with HRF and contrast options.*

Shows its model and HRF. The HRF peak, undershoot and ratio are editable; the SPM canonical HRF has its
own label, and a block (boxcar) option is available. Other options: drift cutoff, AR(1), display
threshold and contrasts, one per line as `name: v1 v2 ...`; default contrasts are filled in from the
events. **Run** computes and saves all maps but adds only the chosen maps as layers. The threshold and the
mask are applied as NaN, so masked voxels are transparent. The time plot shows the data with the fitted
model.

## GLM results

![GLM results sub-tab](img/fmri-glm-results.png)
*The GLM results sub-tab with maps and clusters.*

Maps and clusters of the last GLM run, in three sub-tabs: **Display**, **Layers** and **Clusters**.
**Apply** applies the display threshold. The **Maps** table lists the maps; **Show** adds or removes the
map's layer in the viewer. Every map kind is NaN outside the mask and below the threshold, so those voxels
are transparent. Clusters use one shared threshold and the GLM mask. The cluster
table lists size, peak and p (FWE), and **go to peak** or **go to centroid** moves the crosshair. Clusters
are named R1 / C1 (region and cluster), or by their label as `label #n`. The minimum cluster size is set
automatically by a Monte Carlo cluster-extent test (FWE p < 0.05), or you can type a size.

The **Range** row sets the display range of the shown maps: **Min** and **Max**, and **Auto** (on by
default). With Auto on, choose **Symmetric** (-max..max of the absolute values) or **From data** (1st to 99th
percentile of the shown maps). Changing the colour map or the range updates the shown layers in place,
without refitting. Colour maps come from the viewer; **jet** needs brkraw-viewer >= 0.5.0.

## Resting state

![Resting state sub-tab](img/fmri-resting-state.png)
*The Resting state sub-tab with whole-brain maps and seed FC.*

The whole-brain maps come first (ALFF, fALFF, ReHo, FC strength), then the **Seed FC** section. An option
restricts the calculation to the mask. **Mask**, **Atlas (ROIs)** and the seed are taken from the viewer's label
layers. **Calculate** computes the first metric only.

The results table has the columns **Show**, **Map**, **Colour map**, **Min**, **Max**, **Auto** and **Sym**.
As in GLM results, **Show** adds or removes an "RS ..." layer for the map.

## QC

![QC sub-tab](img/fmri-qc.png)
*The QC sub-tab with FD, DVARS and tSNR summaries.*

FD radius, **Run QC** (FD and DVARS traces, spikes, summary) and **Carpet**. The temporal SNR (tSNR) is
reported in a summary line and a histogram, and the QC maps table lists the tSNR, mean and SD maps; each
can be shown as a "QC tSNR", "QC mean" or "QC SD" layer.
Motion parameters can be loaded from a file.

**QC report** writes a PDF or PNG report of the QC results; it needs matplotlib
(`pip install "brkraw-fmri[report]"`).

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

**Save all results...** (disabled for an external NIfTI image) writes every finished result (all GLM maps,
not only the shown one; resting-state maps and FC tables `fc_matrix.csv`, `fc_timeseries.csv`,
`fc_matrix.json`; QC maps; averages), using the viewer's own
output rules: the Convert tab's output folder, the scan's rendered layout name, the viewer's sidecar
switch and compression setting. The config key `fmri.output_dir` is joined to the output folder exactly
as in the [CLI](cli.md#output-folder-rule). Files are `<layout name>[_desc-<label>]_<result>`: maps as
NIfTI, plus `qc.json`, `motion.tsv` (when motion parameters exist) and `average.tsv`. When a file exists
the viewer asks before overwriting it.
