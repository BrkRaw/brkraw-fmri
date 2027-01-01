# The fMRI window

brkraw-fmri adds an **fMRI** window to brkraw-viewer. It takes one scan from the raw data to saved
results, in numbered steps. It needs brkraw-viewer 0.6.1 or a later 0.6 version (`pip install "brkraw-fmri[viewer]"`).

Rat data: BrkRaw/brkraw-dataset, UNC_PV5.1_BOLD-EPI_TurboRARE, CC BY 4.0
(<https://github.com/BrkRaw/brkraw-dataset>). It is a resting-state scan, so the pictures show no
task analysis.

## Open the window

Load a study in brkraw-viewer. Then choose **fMRI** in **Extensions**. The window stays beside the
viewer. Images and maps are drawn in the viewer, on its own layers.

At the top, choose **Task** or **Resting state** and the **Scan**. **Scans (n)...** lists all series
of the study with their mode, their state per step and what comes next. **Run all** is off: it is not
built yet.

A click on the title of a part opens it. Its dot and word say how far it is: white is not done, blue
is running, green is done, and orange asks you to look or to run again. The **Results** button opens the panel
with curves, tables and pictures. Longer messages go to the Log of the viewer.

## Scan and position

![The viewer and the fMRI window with "Scan" open](img/window-scan.png)

Say what the scan is.

- **Volume TR**: seconds per volume. The text beside it says where the value is from. Check it.
- **Leave out**: the number of first volumes that are not used.
- **Events** (task only): **Edit...** opens a table. **Add**, **Change**, **Delete** and **Rename all**
  edit rows. **Blocks...** makes a block design. **Open...** and **Save...** read and write an
  `events.tsv`. Onsets are in seconds from the first stored volume.

Press **Continue**. The part then says `ready`. It cannot be taken without a volume TR, or, for a
task, without events.

The line **Position** names the position of the animal that all steps compute in, for example
`Position: Head Prone (header: Head Supine)`. Take a rodent as prone unless you know that it lay
otherwise, also when the header says Supine. The window does not decide this for you: it uses the
header, or what you choose in the **Orientation** panel of the viewer. Choose the position there
before step 1. If you change it later, the window asks you to reset the results made in the other
position.

## Locked steps and Reset

A step that has run locks itself: its fields are gray and show what was used. An alignment, and a
result that needs a look, wait for **Confirm**. **Reset...** on a part opens it again. It first lists
what goes away: all that was made after that step. Your choices stay.

While a step runs, a progress bar and **Cancel** are at the bottom. A button that is off has a line
or a tooltip that starts with `Requires:` and names what comes first.

## 1 Mask, atlas, align

![Step 1 with the brain mask and the atlas drawn on the scan](img/window-step1.png)

This step places a brain mask and an atlas on the scan. It is optional.

- **Anatomy**: the image the mask is made on: an anatomy scan or the mean of this scan.
- **Brain mask**: a niseg model, **File...**, a label layer of the viewer, or **No mask, no atlas**.
  The mask's volume is shown; check it. **Edit mask** lets you paint it in the viewer with the Segment
  tool; then press **Use** or **Cancel**. When a preferred niseg model is installed, the button reads
  **Make** until there is a mask.
- **Species** and **Atlas**: templates and atlases are registered in
  [brkraw-tmpl](https://github.com/BrkRaw/brkraw-tmpl) and chosen here by name. **File...**, a label
  layer and **No atlas** also work.
- **Scan to anatomy** and **Atlas to anatomy**: **Automatic** or **By hand (viewer)**.
  **Automatic** of the scan needs a mask made by a niseg model. Without it the scanner position is
  used.

Done: mask and atlas are drawn on the scan and the dots are green. Press **Confirm**.

When it cannot run: niseg masks need niseg and a model (**Install niseg...**, **Add model...**).
Templates need brkraw-tmpl with at least one template.

## 2 Preprocess

![Step 2 with the preview at the crosshair](img/window-preprocess.png)

This step makes the series that the analysis uses.

The row **Distortion correction** is there only when the open scan is an EPI series from a Bruker dataset, a
reversed blip scan of the study fits it and the compiled Rust part is installed. It is **Off** by default. To
correct, choose the reversed scan by its number. The correction is then the first step of **Run**, and the choice
is saved with the result. A mask and labels made on the mean of this scan move with the correction. Still, a mask
made on the uncorrected EPI can cut the corrected image at its edge: the anatomy is the better image for the mask.

- **Motion correction** and **Slice timing**.
- **Smooth**, in mm.
- **Filter**: **None**, **High-pass**, **Low-pass** or **Band-pass**, limits in Hz. **Notch** takes
  out one frequency; **Find peaks** proposes some.
- **Take out**: **Motion** parameters, **Global signal**, or **Label signal** of chosen labels.
- **More options**: censoring of spikes, **Motion reference**, **Motion file** and **Normalize**.

**Preview at the crosshair** shows the spectrum and the curve of one voxel, before and after. It
makes no result. Press **Run**. Done: the part says `done`, and **Show result** and **Show motion
corrected** open the series in the viewer.

For a task scan, motion, filter and signals are applied in the model of step 4.

Steps 2 and 3 correct motion from file to file, and step 2 runs its other steps from file to file too: in Rust
with the compiled Rust part, in numpy without it (then the model and the normalization read the whole series).
The window keeps its working files as float32 in `<brkraw cache>/fmri/`: a copy of the scan and the motion
correction of step 3 in the folder of the scan, and the series of step 2 in the run folder. Each takes
voxels x volumes x 4 bytes per scan. **Save** keeps results outside the cache.

When it cannot run: **Confirm** step 1 first if you began it. A step 1 that you did not touch is
passed over. **Global signal** needs a brain mask.

## 3 Data quality

![Step 3 with the report after preprocessing](img/window-quality.png)

This step shows whether the data can be used. Choose **original scan** or **preprocessed** and press
**Run**. The table shows motion, DVARS, tSNR, the volumes left and more. The panel shows the curves.
**Plot in viewer** plots the motion parameters. The **preprocessed** check needs step 2.

Done: the table and the curves are shown, and the part says `done` or `look at it`.

When it cannot run: a line that starts with `Requires:` names what comes first, for example
**Confirm** of a step 1 that you began.

## 4 Task analysis

This step fits a model of the response to your events (GLM).

Choose the **Response**, **Compare**, **Threshold p <**, **Correction**, **Smallest cluster**, **Map**
and how **Clusters** are made. Press **Run**. Done: the map is on the scan, the clusters are in a
table, and a click moves the crosshair. **Keep map** holds one map while you look at another.
**Make label layer** turns the clusters into a label layer. **More options** has two-sided tests, the
number of simulations and the event average as images.

It needs events, a confirmed step 2 and the filter **None** or **High-pass**.

## 4 Connectivity (resting state)

![Step 4 with a seed map and the matrix of the atlas regions](img/window-connectivity.png)

This step shows which parts of the brain rise and fall together at rest.

Choose the **Seed** (an atlas region or the crosshair), its **Radius**, whether the **Global signal**
is kept, and **ALFF**, **fALFF** and **ReHo**. Under **Specificity**, name a pair of regions that are
connected and one that is not. Press **Run**. Done: **Map** picks the map on the scan, and the panel
shows the matrix of the atlas regions.

It needs a confirmed step 2. Regions and the matrix need an atlas.

## Save picture

**Save picture...** under a picture in the results panel writes a PNG. Give **Width** and **Height**
in cm and **dpi** (300 unless you change it). A height that is too low for the names shown is refused,
and the message gives the height that it takes.

## 5 Output: save and open again

This step keeps the results of the scan on disk and brings them back later.

**Save** writes the locked results of the shown scan as BIDS derivatives, with their settings and
reports. **Folder...** chooses where; the folder proposed is `<study>_derivatives/brkraw-fmri` beside
the study. **Subject**, **Session**, **Task** and **Run** name the files. **More options** adds report
pages as PNG, the matrix as PNG, label time series as CSV and event averages as 4D images.

**Save** needs a result of a step. A scan that is saved already in a folder is not saved there again:
choose another folder.

Done: after **Save**, a line starts with `Saved in` and names the folder and what was written; the
part says `saved`.

**Open saved** reads the save of the shown scan from that folder and puts the results back, without
computing them again.
Done: a line starts with `Opened`, the steps show their results again and the part says `saved`.
**Open saved** needs a save of this scan in that folder; without one, a line starts with
`Not opened:`.

If you close the window with results that are not saved, it asks first.
