# BIDS sidecar specs

brkraw-fmri ships metadata specs, rules and transforms that add functional fields to the JSON sidecar
brkraw writes. Target BIDSVersion: 1.11.2. Sidecars are opt-in: nothing is written unless asked
(`brkraw convert --sidecar`, the viewer checkbox, or the Python API). The add-on changes no core
behaviour.

Install with `brkraw hook install brkraw-fmri`, or file by file with `brkraw addon add <file>`.

## Specs

- `functional_common`: for any scan with more than one repetition. EchoTime (VisuAcqEchoTime, ms to s)
  and FlipAngle (VisuAcqFlipAngle, only when > 0).
- `functional_epi`: includes the common spec; adds RepetitionTime (VisuAcqRepetitionTime, ms to s)
  and NumberOfVolumesDiscardedByScanner (PVM_DummyScans, omitted when absent), only for single-shot
  scans (PVM_EpiNShots == 1). Used for EPI methods that are not diffusion.
- `functional_sordino`: includes the common spec and adds nothing yet. RepetitionTime is not written
  for SORDINO.

Rules are evaluated in order, the last match wins: common, EPI, SORDINO. Another add-on adds a
fragment the same way: a spec that includes `functional_common.yaml` plus a rule on the method name.

## Not in the spec

- `TaskName` (required by BIDS) has no ParaVision parameter. Give it through the context map:

        bids:
          task: {value: rest}
        sidecar:
          TaskName: {from: bids.task}

- Pending research: EffectiveEchoSpacing, TotalReadoutTime, PhaseEncodingDirection, and
  RepetitionTime for segmented EPI and SORDINO.
- `SliceTiming` is on hold until studied from raw data. `SliceEncodingDirection`, `VolumeTiming` and
  the deprecated `AcquisitionDuration` are not written.

Result sidecars written by `brkraw fmri -c` are separate: see [CLI](cli.md#sidecars).
