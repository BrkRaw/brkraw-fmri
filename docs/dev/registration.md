# Registration engine design

Status: implemented in 0.2.0rc1 (goal G-0012). Differences from the original design:
there is no `brkraw fmri engines` command, and `dice_excl_ventral` is reserved (not
computed yet). Names marked "planned" below may still change in review.

brkraw-fmri 0.1.0 has one registration routine: numpy rigid motion correction in
`src/brkraw_fmri/motion.py` (`realign`, `apply_rigid`, `rigid_matrix`, `.par`/`motion.tsv`
files, see `docs/methods.md` "Motion"). 0.2.0 adds atlas registration (subject to
template, with labels) and lets both tasks share one engine interface, so a faster or
more capable external tool can replace the built-in code without changing callers.

## Goals and non-goals

- One interface used by motion correction (many volumes, rigid) and atlas registration
  (one pair of images, rigid, affine, nonlinear).
- No new required dependency. External engines run as subprocesses.
- Transforms are stored in ITK/ANTs-compatible files, so the output of any engine can be
  applied by another.
- A wrong result is worse than none: missing capability stops with a message, never a
  silent downgrade.
- Non-goals: vendoring or porting code of external tools; functional-to-anatomical
  registration when the brkraw affines already share the scanner world frame.

## Engines

| Engine  | What it is | Capabilities | Found by |
|---------|------------|--------------|----------|
| `numpy` | built-in `motion.py` Gauss-Newton rigid | rigid only, always available | n/a |
| `sprep` | sordino-prep Rust CLI (`sprep-allineate`; a Rust SyN is planned upstream) | rigid, affine; SyN only once the Rust SyN exists | config key `fmri.registration.sprep`, else `PATH` |
| `ants`  | `antsRegistration` and `antsApplyTransforms` (ANTs 2.6 tested by camri) | rigid, affine, SyN | config key `fmri.registration.ants`, else `PATH` |
| `auto`  | selection rule, not an engine | best available for the requested transform class | n/a |

### Detection

Detection runs once per process and is cached. For `sprep` and `ants`, the config key
(a file or a directory) wins over `PATH`. A candidate is accepted only if it runs and
reports a version (`ants`: `antsRegistration --version`; `sprep`: `sprep-allineate --version`).
A found-but-broken tool is reported as unavailable with the reason. The result is a
list of `EngineInfo(name, path, version, capabilities)`.

### `auto` selection

By requested transform class, first available wins:

- rigid: `sprep`, `ants`, `numpy`. (Order is provisional and set by tests on synthetic
  shifts; `numpy` is the always-available fallback.)
- affine: `sprep`, `ants`; none available is an error.
- SyN: `ants`, then the Rust SyN when it exists; none available is a partial result, see
  "Missing engines".

The chosen engine is always printed and recorded; explicit `--engine NAME` disables `auto`
and fails if that engine cannot do the job.

## Python API (planned)

Module `brkraw_fmri.registration`:

```python
detect_engines(config=None) -> dict[str, EngineInfo]
select_engine(name="auto", need="rigid"|"affine"|"syn") -> Engine   # raises EngineUnavailable

class Engine:
    info: EngineInfo
    def register(self, fixed, moving, *, kind, fixed_mask=None, moving_mask=None,
                 init=None, params=None) -> RegistrationResult
    def apply(self, image, reference, transforms, *, interp="linear", invert=False) -> Image
    commands: list[list[str]]   # exact command lines run, [] for numpy

RegistrationResult: transforms (list of file paths, ITK order), engine info, commands,
                    metrics (cost, iterations), warnings
```

Higher-level functions, built on `Engine`:

- `motion.realign(...)` keeps its 0.1.0 signature and result; a new keyword
  `engine="numpy"` (default stays `numpy` in 0.2.0 so 0.1.0 results do not change).
- `atlas.register_to_atlas(subject_image, subject_mask, template, template_mask, *, engine="auto", stages=("A","B"), outdir)`
  runs the two-stage workflow below.
- `atlas.apply_to_atlas(moving_or_labels, reference, transforms, *, labels=False)`
  (labels use nearest neighbour).
- `atlas.qc(...)` returns the QC record.

## CLI (planned)

Names follow the existing `brkraw-fmri` subcommands (see `docs/cli.md`):

```
brkraw fmri engines                         # list detected engines, versions, capabilities
brkraw fmri motion  ... --engine auto|numpy|sprep|ants      # existing --motion-correct gains --engine
brkraw fmri atlas register --anat A.nii.gz --mask M.nii.gz --template T --template-mask TM \
                           [--engine auto] [--affine-only] --out DIR
brkraw fmri atlas apply --in X.nii.gz --ref G.nii.gz --transforms DIR [--labels] --out Y.nii.gz
brkraw fmri atlas qc --out DIR              # recompute QC json and figures
```

`--affine-only` is the explicit form of what happens automatically when no nonlinear
engine exists (below).

## Transform formats

- Linear transforms: ITK `.txt` (or `.mat`) affine files; a rigid/affine matrix maps
  fixed (base) world RAS mm points to moving (source) world points, the ITK/ANTs
  direction. Each stage writes one file named `<prefix><stage>_0GenericAffine.mat` or `.txt`.
- Nonlinear: ITK displacement field NIfTI `<prefix>1Warp.nii.gz` and inverse
  `<prefix>1InverseWarp.nii.gz`.
- Per-volume motion: one ITK file per volume is too many for long series, so motion keeps
  `motion.tsv` (`tx ty tz rx ry rz`, mm, rad, FSL order, rotations about the volume
  centre, unchanged from 0.1.0) and an optional `motion_itk/` directory with one ITK
  rigid file per volume, written on request (`--save-transforms`). The numpy engine
  converts via `rigid_matrix` plus the centre offset; the conversion has a round-trip
  test.
- `sprep` writes JSON plus an ITK `.txt`; brkraw uses the `.txt` and keeps the JSON next
  to it. `sprep --apply --invert` and `antsApplyTransforms` are interchangeable for the
  same ITK file (tested with a fake engine and, when present, the real tools).
- Applying order is the ITK order: transforms listed last-added first, as in
  `antsApplyTransforms -t warp -t affine`.

## Sidecar and QC record

Every output NIfTI gets the usual brkraw-fmri sidecar (see `docs/sidecar.md`) with a
`Registration` block; the atlas step also writes `qc.json` in the output directory:

```json
{
  "engine": {"name": "ants", "version": "2.6.0", "path": "/opt/ants/bin/antsRegistration"},
  "selection": {"requested": "auto", "reason": "syn needs ants"},
  "commands": [["antsRegistration", "-d", "3", "..."]],
  "stages": [{"name": "A", "kind": "affine", "transforms": ["A_0GenericAffine.mat"]},
             {"name": "B", "kind": "syn", "transforms": ["B_1Warp.nii.gz", "B_0GenericAffine.mat"]}],
  "inputs": {"fixed": "...", "moving": "...", "prerotation": "prerot.json"},
  "qc": {"dice_mask": 0.936, "dice_excl_ventral": null, "missed_components": []},
  "partial": false,
  "warnings": []
}
```

Rules: `commands` is the exact argv of every subprocess call (empty for numpy). `partial` is
true when the nonlinear stage was skipped. Dice is the warped template mask against the
subject mask; camri measured 0.936 and 0.934 (two scans) with the ANTs workflow, which is
the reference level for tests with real data, not a pass threshold for synthetic ones.
Paths in records are relative to the output directory where possible.

## Missing-engine behaviour

- `numpy` always exists; motion correction with `auto` never fails for lack of a tool.
- An explicit `--engine X` that is absent or lacks the capability: exit non-zero, message
  names the engine, the config key to set and the `PATH` that was searched.
- Atlas registration needs affine at least. With no affine-capable engine: error.
- Nonlinear needed (default `stages=("A","B")`) but no SyN engine: run stage A only, write
  the transforms and `qc.json` with `partial: true`, print a warning, and exit with a
  distinct status (2). The atlas result is never presented as complete.
- A subprocess that fails or returns no transform file raises with the tail of its output.

## Mapping camri's workflow

Source: `notes/fmri/atlas-registration-camri.md` (camri measurements, ANTs 2.6.0,
`--float 1`, under 1 h on a 122^3 0.2 mm fixed image, 8 cpus).

Inputs: fixed `FIX` (subject static anatomy), `FM` (subject brain mask, largest component),
moving `MOV` (template, 100 um), `MM` (CCF brain mask, about 478 mm3; not the much larger
`allenmask_s`). A deterministic 90-degree pre-rotation of the template about its centre of
mass is chosen by mask Dice and recorded in `prerot.json`; only the affine changes.

| Step | `ants` engine | `sprep` engine | `numpy` engine |
|------|---------------|----------------|----------------|
| Stage A: mask to mask, rigid then affine, centre-of-mass init | `antsRegistration -r [FM,MM,1] -t Rigid[0.1] -m MeanSquares[FM,MM,1,32] -c [500x250x100,1e-7,10] -f 4x2x1 -s 2x1x0vox -t Affine[0.1] ...` | `sprep-allineate --base FM --source MM --cost mask --dof 6` then `--dof 12`, `--levels 3`, centre-of-mass init on (default) | not supported (rigid only; stage A needs affine) |
| Stage B linear: image MI plus mask term, from A | `-r A_0GenericAffine.mat -x [FM,MM] -t Rigid[0.1] -m MI[FIX,MOV,1,32,Regular,0.25] -m MeanSquares[FM,MM,1,32] ...` then `Affine` | `sprep-allineate --base FIX --source MOV --cost mi --source-mask MM --weight FM --dof 12` (interface may change; the mask term is a gap, see below) | not supported |
| Stage B nonlinear | `-t SyN[0.1,3,0]` with the same two metrics, `-f 8x4x2x1 -s 3x2x1x0vox -c [100x70x50x20,1e-7,10]` | Rust SyN when it exists; until then unsupported | not supported |
| Apply | `antsApplyTransforms -d 3 -i X -r G -t B_1Warp.nii.gz -t B_0GenericAffine.mat -n NearestNeighbor` (labels, masks) or `Linear` | `sprep-allineate --apply --matrix M [--invert] --interp nearest\|linear\|cubic` for linear transforms; warps applied by `ants` | `apply_rigid` for rigid only |

Notes that become implementation requirements:

- Quote ANTs arguments (`[a,b,1]`); the wrapper builds argv lists and never uses a shell,
  so globbing cannot occur. A test asserts no shell is involved.
- Labels must already be in template space; the wrapper checks that label grid and
  template grid agree and refuses otherwise. It uses `NearestNeighbor` for labels and masks.
- The template mask must be the CCF brain mask; the wrapper warns when its volume is more
  than 1.5 times the expected size given by the user (`--template-mask-volume`, optional).
- Any grid in the same scanner world frame (FLASH, functional) is reached by changing the
  reference only; no functional-to-anatomical step.
- Stage A is not skippable by default: the mask-only start is what makes stage B robust to
  contrast (camri: without the mask term in B the first run reached Dice 0.857 and the brain
  was 19 percent too small).
- With `sprep` the pairing of image cost and mask term in stage B may not exist in
  `sprep-allineate` (`--cost` takes one cost). Until it does, `sprep` is used for stage A
  and for linear motion correction; stage B linear falls back to `ants` under `auto`. This
  is a documented gap, not a silent substitution.

### Motion correction on the interface

Per-volume rigid registration of every volume to the mean volume (as in 0.1.0), one
`Engine.register(kind="rigid")` call per volume.

| Engine | Command per volume |
|--------|--------------------|
| `numpy` | `realign(...)` (unchanged) |
| `sprep` | `sprep-allineate --base MEAN --source VOL --cost ls --dof 6 --levels 3 --matrix M.json` (then `.txt`) |
| `ants` | `antsRegistration -d 3 -r [MEAN,VOL,1] -t Rigid[0.1] -m MeanSquares[MEAN,VOL,1,32] -c [100x50x25,1e-6,10] -f 4x2x1 -s 2x1x0vox -o [mc_,mc_warped.nii.gz]` |

`sprep-allineate` accepts several `--source` arguments, so the `sprep` engine batches a
series in one call. Cost is `ls` by default (same criterion as the numpy engine). External
matrices are converted to `tx ty tz rx ry rz` for `motion.tsv` so downstream code
(confounds, framewise displacement) is unchanged. The numpy engine remains the default for
motion in 0.2.0.

## Planned modules and tests

Modules under `src/brkraw_fmri/`:

- `registration/__init__.py`: `Engine`, `EngineInfo`, `RegistrationResult`, errors.
- `registration/detect.py`: detection, config keys, caching.
- `registration/numpy_engine.py`: adapter around `motion.py`.
- `registration/sprep.py`, `registration/ants.py`: argv builders, subprocess runner, parsers.
- `registration/itk.py`: read and write ITK `.txt` affines, conversion to and from
  `tx ty tz rx ry rz`.
- `atlas.py`: pre-rotation, two-stage workflow, apply, QC.
- CLI additions in `cli.py`; docs update in `docs/cli.md`, `docs/methods.md`, `docs/sidecar.md`.

Tests under `tests/` (all run without external tools unless marked):

- `test_registration_detect.py`: config key beats PATH, broken tool reported, `auto` order.
- `test_registration_itk.py`: ITK round trip; `rigid_matrix` conversion round trip.
- `test_registration_numpy.py`: synthetic volume with known shifts and rotations is recovered
  within tolerance (a wrong result is worse than none); motion.tsv unchanged for 0.1.0 inputs.
- `test_registration_subprocess.py`: a fake engine script (shell or python, on a temp PATH)
  checks exact argv, exit-code handling, missing output, no shell.
- `test_registration_missing.py`: explicit missing engine fails; missing SyN gives
  `partial: true` and status 2 after stage A.
- `test_atlas_qc.py`: Dice and sidecar/qc.json fields on synthetic masks.
- `test_registration_ants.py`, `test_registration_sprep.py`: real tools, recover a known
  affine on a synthetic image; skipped with a clear reason when the tool is absent.

## Licenses

- The brkraw-fmri code is under the MIT license. It imports brkraw, which is under
  GPL-3.0-or-later. The MIT license is compatible with the GPL. If you distribute
  brkraw-fmri and brkraw as one program, the GPL applies to the whole program.
- `sordino-prep` is MIT; ANTs is Apache-2.0. Both are called only as separate programs
  through their command lines. They are not linked, imported, vendored or copied, and not
  a hard dependency; both licenses allow this use and neither adds terms to brkraw-fmri.
- No code, constants or tables are taken from either project. The command lines and
  parameters in this page are facts about how to call the tools and from camri's
  measurements; the numpy engine is brkraw-fmri's own code.
- Copying code from another project into brkraw-fmri is out of scope. It needs a new
  review because the other project's terms would apply to that code.
  Atlas templates and labels (for example Allen CCF) have their own terms, which the user
  must follow; brkraw-fmri ships none.
- Documentation names the tools and their licenses, and asks users of results to cite
  ANTs and sordino-prep as their own citation guidance says.
