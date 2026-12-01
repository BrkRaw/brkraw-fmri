# Methods

Everything is numpy only; there is no scipy dependency.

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

The mask-mean series is cut into windows from `-pre` to `+post` seconds around each onset (frames
are rounded to the TR; epochs that do not fit in the series are skipped). Block averaging uses
`post = block duration + recovery`. The baseline window defaults to the frames before the onset
(start of window to 0, onset frame excluded); its mean is subtracted per epoch. Output: time,
mean and SEM across epochs (SEM is NaN for one epoch).

## Preprocessing (rest)

Each step is optional, runs in the given order and is recorded in the sidecar:
discard the first N volumes; polynomial detrend (voxel mean kept); nuisance regression (motion 6, 12
= + first differences, 24 = + squares; mask-mean global signal; mean removed from the regressors);
FFT band-pass (DC kept); separable Gaussian smoothing (FWHM in mm using the voxel size, edges
replicated). The default mask is the temporal mean above 20 % of its 98th percentile.

## Motion

Parameters are six columns per volume: `tx ty tz rx ry rz`, translations in mm and rotations in
radians (FSL order). They come from a file (`--motion`) or from the built-in correction.

`--motion-correct` estimates rigid-body motion (6 parameters) per volume against the mean volume as
reference, coarse-to-fine, with a Gauss-Newton fit on the mean squared difference and trilinear
interpolation. The implementation is numpy; a Rust core is planned. The realigned series replaces
the input for later steps and the parameters are written to `<base>_motion.tsv`.

## QC

- **FD** (Power): sum of absolute translation differences plus `radius x` sum of absolute rotation
  differences, radius 5 mm by default; first volume 0.
- **DVARS**: root mean square over the mask of the volume-to-volume difference, standardised by its
  median (typical volume = 1).
- **Spikes**: FD > 0.5 or DVARS > 1.5 (strict).
- tSNR (mean / SD over time), temporal mean and SD maps, global correlation, carpet plot data.

## Resting-state metrics

- **ALFF**: mean FFT amplitude in the band (default 0.01 to 0.1 Hz, mean-removed series).
- **fALFF**: band amplitude sum divided by the sum over all non-zero frequencies.
- **ReHo**: Kendall's W over a voxel and its in-mask neighbours; 7 (faces), 19 (faces+edges) or 27
  (cube) members including the centre; voxels with fewer than two members get 0. The CLI uses 27.
- **FC strength**: mean correlation of each voxel to all other mask voxels (optional threshold: sum
  of correlations above it).
- **Seed FC**: Pearson correlation of the seed series with every voxel, Fisher z (`arctanh`).
- **ROI connectivity**: correlation matrix of label-mean series, Fisher z, diagonal 0.
