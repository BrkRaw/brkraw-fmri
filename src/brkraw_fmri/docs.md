# brkraw-fmri BIDS sidecar addon

Installed with `brkraw hook install brkraw-fmri`. Sidecars stay opt-in: nothing is written
unless the caller asks for it (`brkraw convert --sidecar`, the viewer checkbox, or the Python API).
The addon only adds metadata specs, rules and transforms; it changes no core behaviour.

Target BIDSVersion: 1.11.2.

## Specs

- `functional_common`: sequence-independent time-series fields (RepetitionTime in seconds, EchoTime in
  seconds, FlipAngle, SliceEncodingDirection, NumberOfVolumesDiscardedByScanner). Selected for any scan
  with more than one repetition.
- `functional_epi`: includes the common spec and adds EffectiveEchoSpacing, TotalReadoutTime and
  PhaseEncodingDirection. Selected for EPI methods that are not diffusion.
- `functional_sordino`: includes the common spec and adds SORDINO readout fields. These are
  placeholders until the sequence is studied.

Rules are evaluated in order and the last match wins: common, then EPI, then SORDINO. Another add-on
adds a fragment the same way: a spec that includes `functional_common.yaml` plus a rule on the method name.

## Fields that are not in the spec

- `TaskName` (required by BIDS) has no ParaVision parameter. Give it through the context map:

      bids:
        task: {value: rest}
      sidecar:
        TaskName: {from: bids.task}

- `SliceTiming` is not written (on hold until studied from raw data). `VolumeTiming` and the deprecated
  `AcquisitionDuration` are not written.
- `PhaseEncodingDirection` is written only when its sign can be derived (a monotone `PVM_EncSteps1`
  table); otherwise it is omitted.

## Equations

With `bw` = VisuAcqPixelBandwidth (Hz), `n_pe` = PVM_EncMatrix on the phase-encoding axis and `pf` =
ACQ_phase_factor (defaults to `n_pe`, single shot):

    EffectiveEchoSpacing = pf / (bw * n_pe)          [s]
    TotalReadoutTime     = EffectiveEchoSpacing * (n_pe - 1)   [s]
