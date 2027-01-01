# Methods

The built-in code is numpy. Where the compiled file is there, smoothing, EPI distortion correction and the file-to-file preprocessing steps run in Rust; the distortion correction has no numpy version ([Rust or numpy](index.md#rust-or-numpy)). There is no scipy dependency. External registration engines (`sprep`, `ants`) are optional programs called as subprocesses, never linked or required.

## GLM

- **HRF**: the SPM canonical double-gamma, sampled at TR/16 and normalised to sum 1. Optional time
  and dispersion derivatives are added as extra regressors per condition (`<cond>_derivative`,
  `<cond>_dispersion`).
- **Design matrix**: per condition a boxcar (onset, duration) convolved with the HRF and interpolated
  to the frame times; then confounds (motion `tx ty tz rx ry rz`), cosine drift terms below the
  cutoff (default 1/128 Hz, columns `drift1...`) and a constant.
- **Fit**: ordinary least squares per voxel. With AR(1), the lag-1 autocorrelation of the OLS
  residuals is estimated per voxel (clipped to +-0.99, binned to 0.01); data and design are whitened per
  bin and refit. Degrees of freedom = volumes minus design rank.
- **Contrasts**: a vector gives beta (effect), se, t, one-sided upper-tail p, and z (the z with the
  same tail probability). A multi-row contrast gives F, p, z. Voxels outside the mask are 0 (p = 1).

## Epoch and block averaging

The mask-mean series is read around each onset from `-pre` to `+post` seconds. A volume counts at its middle, and
an onset between two volumes is not rounded: the values are interpolated linearly. Which events enter the
average is described in [Which events count](cli.md#which-events-count). The mean of the times before the onset
is subtracted per event.
Block averaging uses `pre = 0` and `post = block duration + recovery` and subtracts nothing. Output: time,
mean and SEM across events (SEM is NaN for one event).

## Preprocessing (rest)

Each step is optional, runs in the given order and is recorded in the sidecar:
discard the first N volumes; polynomial detrend (voxel mean kept); nuisance regression (motion 6, 12
= + first differences, 24 = + squares; mask-mean global signal; mean removed from the regressors);
FFT band-pass (DC kept); separable Gaussian smoothing (FWHM in mm using the voxel size, edges
replicated). The default mask is the temporal mean above 20 % of its 98th percentile.

## Motion

Parameters are six columns per volume: `tx ty tz rx ry rz`, translations in mm and rotations in
radians (FSL order). They come from a file (`--motion`) or from the built-in correction.

Steps 2 and 3 of the window correct motion from file to file (`steps.preprocess_files`,
`steps.realign_held_file`): in Rust with the compiled file, in numpy without it. The rest of this section is about
`--motion-correct` on the command line.

`--motion-correct` estimates rigid-body motion (6 parameters) per volume against the mean volume as
reference, coarse-to-fine, with a Gauss-Newton fit on the mean squared difference and trilinear
interpolation. The default `numpy` engine is the built-in code. The realigned series replaces
the input for later steps and the parameters are written to `<base>_motion.tsv`.

### Engines

`--engine` selects the code that estimates the rigid transforms; the parameter convention and the
`motion.tsv` format are the same for every engine.

- `numpy`: built in, always available, rigid only; the default.
- `sprep`: `sprep-allineate` of sordino-prep, rigid and affine (MIT license, external program).
- `ants`: `antsRegistration` of ANTs, rigid, affine and SyN (Apache-2.0, external program).
- `auto`: the first available for the transform class. Rigid: `sprep`, `ants`, `numpy`.
  Affine: `sprep`, `ants`. SyN: `ants`.

External engines are found on `PATH` or by the config keys `fmri.registration.sprep` and
`fmri.registration.ants`, and must report a version. They register each volume to a reference
volume: pass 1 to the temporal mean, pass 2 to the mean of the pass-1 realigned series; the
realigned series is then resampled by the same code for every engine. brkraw-fmri is under the
MIT license; the tools are run as separate programs and no code is copied from them.

The engine, its version, how it was selected and the exact command lines are recorded in the
sidecar (`Registration`). An engine that is requested but missing, or cannot do the transform class,
stops the run with a message; there is no silent downgrade. Transforms are exchanged as ITK
files (`.txt` or ANTs `.mat`), so the output of one engine can be applied by another.

## EPI distortion correction

`brkraw fmri distortion` and step 2 of the window use a pair of EPI scans with opposite phase blips.

- **Model**: one field `d`, in voxels of the normal scan along the phase axis, moves the signal by `+d` in the
  normal scan and by `-d` in the reversed scan. The intensity changes with the slope of the field, `1 + dd/dy`
  and `1 - dd/dy`.
- **Estimate**: from the mean images of the two scans. The field is the least squares fit of the difference of
  the two corrected images with a smoothness term, found by Gauss-Newton from coarse to fine (smoothing of the
  images 4, 2, 1 and 0 voxels). The difference of the field between neighbors on a phase line is at most 0.95.
- **Correction**: each volume of the normal scan is resampled along the phase axis with cubic convolution and
  multiplied by `1 + dd/dy`.
- **Not corrected**: motion between the two scans. Signal that is lost is not brought back.
- **Code**: it runs only with the compiled Rust part (`brkraw_fmri._accel`); there is no numpy version.
- **References**: Andersson, Skare and Ashburner 2003; Holland, Kuperman and Dale 2010; Ruthotto et al. 2012.

## QC

- **FD** (Power): sum of absolute translation differences plus `radius x` sum of absolute rotation
  differences, radius 5 mm by default; first volume 0.
- **DVARS**: root mean square over the mask of the volume-to-volume difference, standardised by its
  median (typical volume = 1).
- **Spikes**: FD > 0.5 or DVARS > 1.5 (strict).
- tSNR (mean / SD over time), temporal mean and SD maps, global correlation, carpet plot data.

## Atlas registration

`brkraw fmri atlas` brings a template (for example the Allen CCF) and its labels onto a subject.
The workflow follows a mouse workflow measured by the camri team with ANTs 2.6.0 (static
anatomical image to the Allen 100 um template).

**Transform direction.** The transforms map subject (fixed) world points to template (moving) world
points. Applying them with the subject grid as reference therefore resamples template-space
images (template mask, labels) onto the subject grid. Using a functional grid as reference reaches
the functional data when it shares the scanner world frame with the anatomical image.

**Stage A, mask to mask.** Fixed: subject brain mask. Moving: template brain mask. Rigid then
affine, MeanSquares on the binary masks, centre-of-mass initialisation. Because it uses masks only, it
does not depend on the image contrast. Schedule 500x250x100 iterations, shrink 4x2x1, smoothing 2x1x0 voxels.

**Stage B, images plus masks.** Fixed: subject image. Moving: template image. Started from the
stage A transform; rigid, affine, then SyN (gradient step 0.1, update field smoothing 3, total field
smoothing 0; 100x70x50x20 iterations, shrink 8x4x2x1, smoothing 3x2x1x0 voxels). The metric is
mutual information on the images plus MeanSquares on the two masks, and both masks restrict the
metric (`-x`). The mask term keeps the brain outline from drifting. camri reports that without it
the warped brain was 19 % too small. Coarse levels that would shrink an image below about 15
voxels along its smallest axis are dropped; the schedule actually used is in `qc.json`.

**Engines.** Stage A runs on `sprep` or `ants` (affine); stage B needs a nonlinear engine, which is
`ants`. If none is available the run stops after stage A, is marked `partial`, and prints a warning.
`--affine-only` asks for exactly that. SyN of the Rust sordino-prep tools is not used yet.

**State of validation.** The workflow runs end to end with real ANTs 2.6.0 in the tests, and SyN
does not lower the whole-mask Dice on synthetic data. Its gain over the affine result is not yet
validated on real data. camri measured a Dice of 0.936 and 0.934 on its own two scans (0.947
without the ventral tail) with its own scripts; brkraw-fmri has not reproduced these numbers.
Check the QC and the overlays of every registration.

**QC.** `qc.json` has the Dice of the warped template mask against the subject mask, the sizes of
subject-mask components the warped mask misses, and the volume ratio of the two masks. A high Dice
of masks does not prove that internal structures line up; mask-based QC cannot see an error inside
the brain.

**Pitfalls.**

- Labels must be in template space: `--labels` has to be on the template grid. A label file on any
  other grid is refused. Warping labels from another space with these transforms lands in the
  wrong place.
- Use the CCF brain mask (about 478 mm3 for the Allen 100 um template), not a larger mask. A
  template mask much larger than the brain (camri saw about 870 mm3) squeezes the template.
- Labels and masks are warped with nearest neighbour; images with linear interpolation.
- The template and the subject must start in the same orientation. camri applies a 90-degree
  pre-rotation chosen by mask Dice before ANTs; brkraw-fmri does not do this, so give images with
  consistent orientation.
- SORDINO contrast: SORDINO images (static or k-space average) look different from the
  template contrast, so the first stage uses masks only and stage B uses mutual information, not a
  difference metric on intensities. A poor subject mask directly harms both stages; check the mask first.
- When running ANTs by hand, quote arguments like `[a,b,1]` (or run `set -f`): bash globbing can
  turn them into a stray file name. brkraw-fmri builds the command without a shell.

## Resting-state metrics

- **ALFF**: mean FFT amplitude in the band (default 0.01 to 0.1 Hz, mean-removed series).
- **fALFF**: band amplitude sum divided by the sum over all non-zero frequencies.
- **ReHo**: Kendall's W over a voxel and its in-mask neighbours; 7 (faces), 19 (faces+edges) or 27
  (cube) members including the centre; voxels with fewer than two members get 0. The CLI uses 27.
- **FC strength**: mean correlation of each voxel to all other mask voxels (optional threshold: sum
  of correlations above it).
- **Seed FC**: Pearson correlation of the seed series with every voxel, Fisher z (`arctanh`).
- **ROI connectivity**: correlation matrix of label-mean series, Fisher z, diagonal 0.
