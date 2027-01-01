# Command line

    brkraw fmri glm|average|rest|qc [input] [options]
    brkraw fmri atlas register|apply|qc [options]

`glm`, `average`, `rest` and `qc` share the input and output options below. Errors (bad option, missing file,
an existing result without `--overwrite`) print `error: ...` to stderr and exit with status 2.

## Input

| Option | Meaning |
| --- | --- |
| `path` | Bruker dataset. Omit it with `--nifti`. |
| `-s, --scan-id ID [ID ...]` | Scan id(s). Required with a dataset; several ids are processed one after another. |
| `-r, --reco-id N` | Reco id (default 1). |
| `--nifti FILE` | A 4D NIfTI file instead of a dataset (cannot be combined with a path or `-s`). |
| `--mask FILE` | 3D mask NIfTI (voxels > 0). Default: an intensity mask (temporal mean above 20 % of its 98th percentile). |
| `--tr SECONDS` | Repetition time. Default: the NIfTI header. Required when the header has none. |

The input must be a 4D series (x, y, z, t). A scan with several slice packs is not supported.

## Output options (same as `brkraw convert`)

| Option | Meaning |
| --- | --- |
| `-o, --output PATH` | Same rule as `brkraw convert`: a file only when the path ends with `.nii` or `.nii.gz` (its stem becomes the base name, one scan only); anything else is a folder. Default: the current folder. |
| `--prefix TEXT` | Base name instead of the layout name; `{Key}` layout tags work with a dataset. Not with a file `-o`. With several scans `_scan-<id>` is appended. |
| `-M, --context-map FILE` | Context map YAML. |
| `--no-context-map` | Ignore any context map. |
| `-c, --sidecar` | Write a JSON sidecar next to every NIfTI map. |
| `--no-compress` | Write `.nii` instead of `.nii.gz`. |
| `--overwrite` | Replace existing results. Without it an existing file stops the run. |
| `--label TEXT` | Adds `desc-<label>` before the result name, so several models can live side by side. |

### Output naming

    <layout name>[_desc-<label>]_<result>.nii.gz

The layout name is what brkraw would use for the scan: the context map `layout_template` when a map
applies, otherwise the brkraw config `layout_template` / `layout_entries`, including the slicepack
suffix. `--prefix` replaces it. For `--nifti` input the base name is the NIfTI file stem.

Results: `contrast-<name>_stat-<beta|se|t|z|p>` (GLM; F contrasts give `F`, `z`, `p`),
`desc-<metric>` (`alff`, `falff`, `reho`, `fcs`, `seedfc-<name>`, `tsnr`, `mean`, `std`), and tables
`average.tsv`, `connectivity.tsv`, `qc.json`, `motion.tsv`.

### Output folder rule

1. The base location is the `-o` folder (or the folder of a `-o` path ending in `.nii`/`.nii.gz`), or the current folder.
2. The brkraw config key `fmri.output_dir` is joined to it. Set it with

        brkraw config set fmri.output_dir derivatives/fmri

   A relative value is joined to the base (`/data/out` + `derivatives/fmri` gives
   `/data/out/derivatives/fmri/`). An absolute value is used as is. Unset: the base itself.
   A relative value is recommended.
3. Folders are created when writing. A layout that renders sub-folders (for example
   `sub-01/func/...`) keeps them under that folder.

### Sidecars

With `-c` every map gets `<name>.json` with `Sources`, `RepetitionTime` and, per command, the model
(HRF, drift cutoff, AR order, derivatives, regressors), contrast name and vector, degrees of freedom,
the preprocessing record, band, seed or neighbourhood. Tables (`.tsv`, `qc.json`) have no sidecar.

## brkraw fmri glm

General linear model with contrasts ([methods](methods.md#glm)).

| Option | Meaning |
| --- | --- |
| `--events TSV` | Required. events.tsv with `onset`, `duration`, `trial_type`. |
| `--contrast NAME=EXPR` | Repeatable. A vector `1,-1,0` (zero padded) or an expression over regressor names (`a-b`, `2*a-b`). Default: one contrast per condition. |
| `--drift-cutoff HZ` | Cosine drift cutoff (default 1/128 Hz). |
| `--derivative time\|dispersion` | Repeatable; adds an HRF derivative regressor. |
| `--ar1` | AR(1) whitening. |
| `--discard N` | Drop the first N volumes (event onsets are shifted accordingly). |
| `--motion FILE` | Motion parameters, 6 columns `tx ty tz rx ry rz` (mm, rad), used as confounds. |
| `--motion-correct` | Realign the series first (see [Motion correction](#motion-correction)) and use the estimated parameters as confounds. Cannot be combined with `--motion`. |
| `--engine auto\|numpy\|sprep\|ants` | Registration engine for `--motion-correct` (default `numpy`). |

    brkraw fmri glm /data/study -s 5 --events events.tsv \
        --contrast "stim=stim" --contrast "stim-rest=stim-rest" \
        --derivative time --ar1 --label ar1 -c -o out/

writes `out/<layout>_desc-ar1_contrast-stim_stat-t.nii.gz` and so on for beta, se, t, z, p.

## brkraw fmri average

Event-related or block averages of the mask-mean time series, written to `<base>_average.tsv`
(columns `condition`, `time`, `mean`, `sem`; with `--labels` also `label` and `n_events`). Events are placed by the
same rule as in the fMRI window, see [Which events count](#which-events-count).

| Option | Meaning |
| --- | --- |
| `--events TSV` | Required. |
| `--pre S`, `--post S` | Window before and after onset (defaults: two TR and at least 2 s before, 20 s after). |
| `--block-duration S` | Block average of this duration instead of an epoch average. |
| `--recovery S` | Recovery time after a block (default 0). |
| `--discard N` | Drop the first N volumes. |
| `--labels FILE` | Label-index NIfTI on the data grid (for example `labels_func.nii.gz` from `atlas register`): one epoch average per label instead of the mask mean. |

    brkraw fmri average --nifti func.nii.gz --tr 2 --events events.tsv --block-duration 20 --recovery 10

The values are in the unit of the signal, not in percent as in the window: the signal minus its mean before the
event. With `--labels`, `--block-duration` or `--pre 0` nothing is subtracted.

### Which events count

This section describes the default window with a TR of 2 s: 4 s before the event, 20 s after. A volume counts at its
middle: the first one is at 1 s, the next at 3 s. The times of the table are -3, -1, 1, ... 19 s from the event.

An event is left out for one of two reasons:

1. **Its window leaves the run.** The event is too close to the beginning or the end of the run.
2. **It has no value before it to subtract.** This happens only with a shorter time given by hand: with `--pre 2` the
   only time before the event is -1 s. When an event begins up to 1 s after the start of a volume, the value at that
   time would need a volume whose middle is not before the event.

Example with the default window: 160 volumes (a run of 320 s, middles from 1 to 319 s).

| Onset (s) | Result |
| --- | --- |
| 0, 1, 2, 3.5 | Left out, reason 1: the time -3 s lies before 1 s, the middle of the first volume. |
| 4 | Kept. |
| 30 | Kept. |
| 30.5, 31 | Kept; left out with `--pre 2`, reason 2. |
| 300 | Kept. |
| 300.5 | Left out, reason 1: the time 19 s lies after 319 s, the middle of the last volume. |

Other windows follow the same two reasons (the second only where a value is subtracted), and the command names every
event it leaves out as long as one is kept; the others are averaged. Here with `--pre 2`, for
events at 1, 31 and 60 s:

    warning: event 'a' at 1 s left out: its window leaves the run
    warning: event 'a' at 31 s left out: no time before it has a value to subtract

When no event is kept, there are no such warnings and no table. The command ends with exit status 2 and one error
that counts the events by reason, here with `--pre 2` for events at 1 and 31 s only
(`outside_run` is reason 1, `no_baseline` reason 2):

    error: no event left: 2 event(s), left out outside_run=1, too_censored=0, no_baseline=1

## brkraw fmri rest

Resting-state preprocessing (optional motion correction first) and metric maps. Steps run in this order:
discard, detrend, regression, band-pass, smoothing.

| Option | Meaning |
| --- | --- |
| `--discard N` | Drop the first N volumes. |
| `--detrend ORDER` | Polynomial detrend. |
| `--motion FILE` | Motion parameters (6 columns). |
| `--motion-correct` | Realign first and use the estimated parameters; writes `<base>_motion.tsv`. Cannot be combined with `--motion`. |
| `--engine auto\|numpy\|sprep\|ants` | Registration engine for `--motion-correct` (default `numpy`). |
| `--regress-motion 6\|12\|24` | Regress the motion model (needs `--motion` or `--motion-correct`). |
| `--regress-global` | Regress the mask-mean signal. |
| `--bandpass LOW HIGH` | Band-pass in Hz. |
| `--smooth FWHM_MM` | Gaussian smoothing. |
| `--metrics LIST` | Comma list of `alff,falff,reho,fcs` (default all). |
| `--band LOW HIGH` | ALFF/fALFF band in Hz (default 0.01 0.1). |
| `--seed NAME=I,J,K` | Repeatable. Seed voxel (indices) for seed FC (`desc-seedfc-NAME`, Fisher z). |
| `--labels FILE` | Label-index NIfTI; writes the ROI connectivity matrix `connectivity.tsv`. |

    brkraw fmri rest --nifti rest.nii.gz --detrend 1 --regress-motion 12 --motion rest.par \
        --bandpass 0.01 0.1 --seed pcc=20,31,8 -o out/

## brkraw fmri qc

Writes `desc-tsnr`, `desc-mean`, `desc-std` maps and `qc.json`; with `--motion` or `--motion-correct` also `motion.tsv`
(motion columns, `framewise_displacement`, `dvars`).

| Option | Meaning |
| --- | --- |
| `--motion FILE` | Motion parameters (6 columns). |
| `--motion-correct` | Realign first and use the estimated parameters. Cannot be combined with `--motion`. |
| `--engine auto\|numpy\|sprep\|ants` | Registration engine for `--motion-correct` (default `numpy`). |
| `--radius MM` | Rotation radius for FD (default 5). |
| `--fd-thr`, `--dvars-thr` | Spike thresholds (defaults 0.5 and 1.5). |

## brkraw fmri distortion

Corrects the geometric distortion of an EPI series along the phase axis ([methods](methods.md#epi-distortion-correction)).
It needs two scans of one object on the same grid: the series to correct (the normal scan) and a scan with the
opposite phase blips (the reversed scan). Each can be a 3D image or a 4D series.

    brkraw fmri distortion /data/study -s 7 --reversed 8 -o out/
    brkraw fmri distortion --nifti normal.nii.gz --reversed reversed.nii.gz --axis j -o out/

| Option | Meaning |
| --- | --- |
| `--reversed SCAN\|FILE` | Required. A scan id with a dataset, a NIfTI file with `--nifti`. |
| `--axis i\|j\|k` | The phase axis. Required with `--nifti`. With a dataset it replaces the axis of the headers and the check of the blips. |

The [input](#input) and [output](#output-options-same-as-brkraw-convert) options are those of the other commands,
with these differences: `-s` takes one scan id, both scans use the same `-r`, `--mask` is refused and `-c` writes
no sidecar.

| File | Content |
| --- | --- |
| `<base>_corrected.nii.gz` | The corrected normal scan. |
| `<base>_displacement.nii.gz` | The field, in voxels of the normal scan along the phase axis. The signal of the normal scan lies this far toward the higher index, that of the reversed scan toward the lower index. |
| `<base>_distortion.json` | `inputs`, `axis`, `axis_from`, `direction`, `version`, `settings`, `measures`, `field_range_voxels`, `threads`, `seconds`; where known also `blip_gradients`, `echo_spacing_ms`, `phase_lines` and `hz_per_voxel`. |

With `--label TEXT` the names have `_desc-TEXT` after the base name, and with `--no-compress` the images end in
`.nii`. The command also prints the correlation and the difference of the two mean images before and after; they
are in `measures`.

It refuses, with exit status 2:

- a SORDINO scan (dataset input);
- a dataset pair that differs in the echo spacing or the number of phase lines;
- without `--axis`: headers that do not name the phase axis or name different ones, and blips that are not opposite;
- two images that differ in shape or position (affine), or that share no signal;
- a value that is not finite, or a scan with several slice packs;
- `--nifti` without `--axis`, or together with a dataset path or `-s`;
- an existing result file without `--overwrite`;
- an installation without the compiled Rust part ([Rust or numpy](index.md#rust-or-numpy)).

## Motion correction

`--motion-correct` (on `glm`, `rest` and `qc`) realigns every volume to the mean volume with a
rigid-body model (6 parameters `tx ty tz rx ry rz`, mm and radians), then continues with the
realigned data. The parameters are written to `<base>_motion.tsv` and used as confounds. Giving
`--motion` together with `--motion-correct` is an error (exit status 2). See
[Methods](methods.md#motion).

`--engine` chooses who does the registration:

| Engine | What it is |
| --- | --- |
| `numpy` | Built in, always available, rigid only. The default, so results of 0.1.0 do not change. |
| `sprep` | The `sprep-allineate` tool of sordino-prep, run as an external program. |
| `ants` | `antsRegistration` from ANTs, run as an external program. |
| `auto` | The first available of `sprep`, `ants`, `numpy` for rigid registration. |

`sprep` and `ants` are found on `PATH`, or through the brkraw config keys `fmri.registration.sprep` and
`fmri.registration.ants` (a file or a folder; the key wins over `PATH`):

    brkraw config set fmri.registration.ants /opt/ants/bin

An explicit engine that is missing or does not run is an error that says why; it never falls back
to another engine. With `-c` the sidecar has a `Registration` block with the engine, its version, how it
was selected and the exact command lines (empty for `numpy`).

    brkraw fmri rest /data/study -s 7 --motion-correct --engine auto --regress-motion 12 -o out/

## brkraw fmri atlas

Registers a subject anatomical image and brain mask to an atlas template, then carries atlas
masks and labels to the subject. It does not read Bruker data: give NIfTI files. Three actions:

    brkraw fmri atlas register|apply|qc [options]

### atlas register

| Option | Meaning |
| --- | --- |
| `--anat FILE` | Required. Subject anatomical image. |
| `--mask FILE` | Required. Subject brain mask on the anatomical grid. |
| `--template FILE` | Required. Template image. |
| `--template-mask FILE` | Required. Template brain mask (on the template grid). |
| `--labels FILE` | Label-index NIfTI in template space (same grid as the template). |
| `--func FILE` | A functional image: the template mask and labels are also written on its grid. |
| `--engine auto\|sprep\|ants` | Default `auto`. |
| `--affine-only` | Stop after stage A. The result is marked partial. |
| `--out DIR` | Required. Output folder. |

    brkraw fmri atlas register --anat anat.nii.gz --mask anat_mask.nii.gz \
        --template allen_100um.nii.gz --template-mask allen_mask_trim.nii.gz \
        --labels allen_labels.nii.gz --func func.nii.gz --out reg/

Two stages run ([methods](methods.md#atlas-registration)): A, an affine registration of the two
masks; B, a nonlinear (SyN) registration of the images started from A. Stage B needs the `ants`
engine. With `auto`, or with `--engine sprep`, and no `ants`, the run stops after stage A, prints a
warning, writes `"partial": true` in `qc.json` and exits with status 2. The same happens with
`--affine-only`. Exit status: 0 complete, 2 partial, 1 error (bad input, no engine, a tool failed).

The output folder holds:

| File | Content |
| --- | --- |
| `A_*`, `B_*` | Transforms of each stage (ITK files: `*GenericAffine.mat` or `.txt`, and for stage B `B_1Warp.nii.gz`, `B_1InverseWarp.nii.gz`). |
| `warped_mask_anat.nii.gz` | Template mask on the subject anatomical grid. |
| `labels_anat.nii.gz` | Labels on the anatomical grid (with `--labels`). |
| `warped_mask_func.nii.gz`, `labels_func.nii.gz` | The same on the functional grid (with `--func`). |
| `qc.json` | The record: see below. |
| `*.json` | A small sidecar for each warped output. |

`qc.json` fields: `engine` (name, version, path), `engines`, `selection`, `commands` (every command
line run), `schedule` (iterations, shrink factors and smoothing used; coarse levels are dropped on
small images), `stages`, `transforms`, `inputs`, `outputs`, `partial`, `warnings` and `qc`:

| `qc` field | Meaning |
| --- | --- |
| `dice_mask` | Dice of the warped template mask against the subject mask. |
| `missed_components` | Sizes (voxels) of subject-mask components the warped mask does not touch; `null` when scipy is not installed. |
| `volume_ratio_warped_to_subject` | Warped mask volume over subject mask volume (a value far from 1 means the template was squeezed or stretched). |
| `subject_mask_volume_mm3` | Subject mask volume. |
| `dice_excl_ventral` | Reserved; always `null` for now. |

### atlas apply

Applies saved transforms to another image in template space.

| Option | Meaning |
| --- | --- |
| `--in FILE` | Required. Image in template space. |
| `--ref FILE` | Required. Reference grid (the subject or functional image). |
| `--transforms DIR` | Required. Folder written by `atlas register` (its `qc.json` lists the transforms). |
| `--labels` | Nearest neighbour interpolation and integer output. |
| `--engine auto\|sprep\|ants` | Default: the engine that registered. |
| `--out FILE` | Required. Output file. |

    brkraw fmri atlas apply --in allen_labels.nii.gz --ref func.nii.gz --transforms reg/ --labels --out labels_func.nii.gz

Any grid in the same scanner world frame as the anatomical image can be the reference, so no
functional-to-anatomical registration is needed for data from one session.

### atlas qc

Recomputes the QC numbers from the files in the folder (warped mask against the subject mask) and
updates `qc.json`. The subject mask file named in `qc.json` must still exist.

    brkraw fmri atlas qc --out reg/

### From labels to results

Use `labels_func.nii.gz` as the label file of the other commands: `brkraw fmri rest --labels`
(ROI connectivity matrix) and `brkraw fmri average --labels` (one epoch average per label).
