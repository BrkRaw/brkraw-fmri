# Command line

    brkraw fmri glm|average|rest|qc [input] [options]

All four sub-commands share the input and output options below. Errors (bad option, missing file,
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

    brkraw fmri glm /data/study -s 5 --events events.tsv \
        --contrast "stim=stim" --contrast "stim-rest=stim-rest" \
        --derivative time --ar1 --label ar1 -c -o out/

writes `out/<layout>_desc-ar1_contrast-stim_stat-t.nii.gz` and so on for beta, se, t, z, p.

## brkraw fmri average

Event-related or block averages of the mask-mean time series, written to `<base>_average.tsv`
(columns `condition`, `time`, `mean`, `sem`).

| Option | Meaning |
| --- | --- |
| `--events TSV` | Required. |
| `--pre S`, `--post S` | Window before and after onset (defaults 2 and 20 s). |
| `--block-duration S` | Block average of this duration instead of an epoch average. |
| `--recovery S` | Recovery time after a block (default 0). |
| `--discard N` | Drop the first N volumes. |

    brkraw fmri average --nifti func.nii.gz --tr 2 --events events.tsv --block-duration 20 --recovery 10

## brkraw fmri rest

Resting-state preprocessing (optional motion correction first) and metric maps. Steps run in this order:
discard, detrend, regression, band-pass, smoothing.

| Option | Meaning |
| --- | --- |
| `--discard N` | Drop the first N volumes. |
| `--detrend ORDER` | Polynomial detrend. |
| `--motion FILE` | Motion parameters (6 columns). |
| `--motion-correct` | Realign first and use the estimated parameters; writes `<base>_motion.tsv`. Cannot be combined with `--motion`. |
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
| `--radius MM` | Rotation radius for FD (default 5). |
| `--fd-thr`, `--dvars-thr` | Spike thresholds (defaults 0.5 and 1.5). |

## Motion correction

`--motion-correct` (on `glm`, `rest` and `qc`) realigns every volume to the mean volume with a
rigid-body model (6 parameters `tx ty tz rx ry rz`, mm and radians), then continues with the
realigned data. The parameters are written to `<base>_motion.tsv` and used as confounds. Giving
`--motion` together with `--motion-correct` is an error (exit status 2). The current implementation
is pure numpy; a Rust core is planned. See [Methods](methods.md#motion).

    brkraw fmri rest /data/study -s 7 --motion-correct --regress-motion 12 -o out/
