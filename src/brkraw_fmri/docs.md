# brkraw-fmri BIDS sidecar addon

Installed with `brkraw hook install brkraw-fmri` (needs the `brkraw.hook` entry point in the package metadata), or file by file with
`brkraw addon add <file>`. Sidecars stay opt-in: nothing is written
unless the caller asks for it (`brkraw convert --sidecar`, the viewer checkbox, or the Python API).
The addon only adds metadata specs, rules and transforms; it changes no core behaviour.

Target BIDSVersion: 1.11.2.

## Specs

- `functional_common`: sequence-independent fields written for any scan with more than one repetition:
  EchoTime (VisuAcqEchoTime, ms to s) and FlipAngle (VisuAcqFlipAngle, only when > 0).
- `functional_epi`: includes the common spec and adds RepetitionTime (VisuAcqRepetitionTime, ms to s)
  and NumberOfVolumesDiscardedByScanner (PVM_DummyScans only, TR periods; omitted when absent)
  only for single-shot scans (PVM_EpiNShots == 1). Segmented or unknown segmentation: not written.
  Selected for EPI methods that are not diffusion.
- `functional_sordino`: includes the common spec and adds nothing yet: SORDINO-specific fields
  wait for a study of the sequence. RepetitionTime is not written for SORDINO.

Rules are evaluated in order and the last match wins: common, then EPI, then SORDINO. Another add-on
adds a fragment the same way: a spec that includes `functional_common.yaml` plus a rule on the method name.

## Fields that are not in the spec

- `TaskName` (required by BIDS) has no ParaVision parameter. Give it through the context map:

      bids:
        task: {value: rest}
      sidecar:
        TaskName: {from: bids.task}

- Pending research WI-0048 (the brkraw 0.3.11 equations are not trusted yet): EffectiveEchoSpacing,
  TotalReadoutTime, PhaseEncodingDirection, and RepetitionTime for segmented EPI and SORDINO.
- `SliceTiming` is on hold until studied from raw data. `SliceEncodingDirection`, `VolumeTiming` and the
  deprecated `AcquisitionDuration` are not written.
