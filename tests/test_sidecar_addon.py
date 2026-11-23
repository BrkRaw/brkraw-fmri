"""Tests of the BIDS sidecar addon (specs, rules, transforms) with synthetic PV parameter sets."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from brkraw.specs.context_map import apply_context_map
from brkraw.specs.remapper import load_spec, map_parameters
from brkraw.specs.rules import load_rules, select_rule_use
from brkraw.resolver.shape import resolve_cycle

import brkraw_fmri

PKG = Path(brkraw_fmri.__file__).parent
SPECS = PKG / "specs"
RULES_FILE = PKG / "rules" / "functional.yaml"


def make_scan(method="<Bruker:EPI>", reps=100, ph_factor=64, extra_method=None, extra_visu=None, extra_acqp=None):
    m = {
        "Method": method,
        "PVM_NRepetitions": reps,
        "PVM_DummyScans": 2,
        "PVM_EncMatrix": [64, 64],
        "PVM_EncSteps1": list(range(-32, 32)),
    }
    m.update(extra_method or {})
    v = {
        "VisuAcqRepetitionTime": 1500.0,
        "VisuAcqEchoTime": 15.0,
        "VisuAcqFlipAngle": 60.0,
        "VisuAcqPixelBandwidth": 250000.0,
        "VisuAcqGradEncoding": ["read_enc", "phase_enc"],
    }
    v.update(extra_visu or {})
    a = {"ACQ_phase_factor": ph_factor, "NR": reps}
    a.update(extra_acqp or {})
    return {"method": m, "acqp": a, "visu_pars": {1: v}}


def load_rules_list():
    data = yaml.safe_load(RULES_FILE.read_text())
    rules = data["metadata_spec"]
    for rule in rules:
        path = (PKG / rule["use"]).resolve()
        _, transforms = load_spec(path)
        rule["__spec_path__"] = path
        rule["__transforms__"] = transforms
    return rules


def metadata_for(scan):
    rules = load_rules_list()
    path = select_rule_use(scan, rules, base=PKG)
    if path is None:
        return None, None
    spec, transforms = load_spec(path, validate=True)
    return map_parameters(scan, spec, transforms, validate=False), Path(path).name


# ---- rule selection --------------------------------------------------------

@pytest.mark.parametrize(
    "scan, expected",
    [
        (make_scan("<Bruker:EPI>"), "functional_epi.yaml"),
        (make_scan("<Bruker:SORDINO>"), "functional_sordino.yaml"),
        (make_scan("<Bruker:FLASH>"), "functional_common.yaml"),
        (make_scan("<Bruker:EPI>", extra_method={"PVM_DwNDiffDir": 30}), "functional_common.yaml"),
        (make_scan("<Bruker:EPI>", reps=1), None),
        (make_scan("<Bruker:SORDINO>", reps=1), None),
        (make_scan("<Bruker:FLASH>", reps=1), None),
    ],
)
def test_rule_selection(scan, expected):
    _, name = metadata_for(scan)
    assert name == expected


def test_reps_fall_back_to_acqp():
    scan = make_scan("<Bruker:EPI>")
    del scan["method"]["PVM_NRepetitions"]
    assert metadata_for(scan)[1] == "functional_epi.yaml"


def test_zero_diffusion_directions_stay_epi():
    scan = make_scan("<Bruker:EPI>", extra_method={"PVM_DwNDiffDir": 0})
    assert metadata_for(scan)[1] == "functional_epi.yaml"


# ---- fields and units ------------------------------------------------------

def test_epi_fields():
    meta, _ = metadata_for(make_scan())
    assert meta["RepetitionTime"] == pytest.approx(1.5)
    assert meta["EchoTime"] == pytest.approx(0.015)
    assert meta["FlipAngle"] == 60.0
    assert meta["NumberOfVolumesDiscardedByScanner"] == 2
    assert meta["SliceEncodingDirection"] == "k"
    assert meta["EffectiveEchoSpacing"] == pytest.approx(1 / 250000.0)
    assert meta["TotalReadoutTime"] == pytest.approx(63 / 250000.0)
    assert meta["PhaseEncodingDirection"] == "j"
    assert "SliceTiming" not in meta
    assert "VolumeTiming" not in meta and "AcquisitionDuration" not in meta
    assert "TaskName" not in meta


def test_segmented_epi_echo_spacing():
    meta, _ = metadata_for(make_scan(ph_factor=16))  # 4 segments
    assert meta["EffectiveEchoSpacing"] == pytest.approx(16 / (250000.0 * 64))
    assert meta["TotalReadoutTime"] == pytest.approx(16 / (250000.0 * 64) * 63)


def test_phase_encoding_negative_and_unknown():
    neg = make_scan(extra_method={"PVM_EncSteps1": list(range(31, -33, -1))})
    assert metadata_for(neg)[0]["PhaseEncodingDirection"] == "j-"
    mixed = make_scan(extra_method={"PVM_EncSteps1": [0, 2, 1, 3]})
    assert metadata_for(mixed)[0]["PhaseEncodingDirection"] is None
    missing = make_scan()
    del missing["method"]["PVM_EncSteps1"]
    assert metadata_for(missing)[0]["PhaseEncodingDirection"] is None


def test_phase_axis_follows_grad_encoding():
    scan = make_scan(extra_visu={"VisuAcqGradEncoding": ["phase_enc", "read_enc"]})
    assert metadata_for(scan)[0]["PhaseEncodingDirection"] == "i"


def test_3d_slice_encoding_direction():
    scan = make_scan("<Bruker:FLASH>", extra_visu={"VisuAcqGradEncoding": ["read_enc", "phase_enc", "slice_enc"]})
    assert metadata_for(scan)[0]["SliceEncodingDirection"] == "k"
    scan = make_scan("<Bruker:FLASH>", extra_visu={"VisuAcqGradEncoding": ["read_enc", "slice_enc", "phase_enc"]})
    assert metadata_for(scan)[0]["SliceEncodingDirection"] == "j"


def test_common_has_no_epi_fields():
    meta, name = metadata_for(make_scan("<Bruker:FLASH>"))
    assert name == "functional_common.yaml"
    assert meta["RepetitionTime"] == pytest.approx(1.5)
    for key in ("EffectiveEchoSpacing", "TotalReadoutTime", "PhaseEncodingDirection"):
        assert key not in meta


def test_sordino_fragment_placeholders():
    scan = make_scan(
        "<Bruker:SORDINO>",
        extra_method={"NPoints": 64, "NPro": 1000, "OverSampling": 2.0, "PVM_EffSWh": 100000.0},
    )
    meta, name = metadata_for(scan)
    assert name == "functional_sordino.yaml"
    assert meta["RepetitionTime"] == pytest.approx(1.5)
    assert meta["ZTEReadoutPoints"] == 64 and meta["ZTEProjections"] == 1000
    assert meta["ZTEOverSampling"] == 2.0 and meta["ZTEEffectiveBandwidth"] == 100000.0
    assert "EffectiveEchoSpacing" not in meta and "TotalReadoutTime" not in meta


def test_missing_parameters_give_none_not_error():
    scan = make_scan()
    for key in ("VisuAcqPixelBandwidth", "VisuAcqEchoTime"):
        del scan["visu_pars"][1][key]
    del scan["method"]["PVM_DummyScans"]
    meta, _ = metadata_for(scan)
    assert meta["EffectiveEchoSpacing"] is None and meta["TotalReadoutTime"] is None
    assert meta["EchoTime"] is None and meta["NumberOfVolumesDiscardedByScanner"] is None


def test_repetition_time_matches_nifti_time_step():
    scan = make_scan(reps=100, extra_visu={"VisuAcqScanTime": 150000.0})
    cycle = resolve_cycle(scan["visu_pars"][1], {"shape": [64, 64, 100], "id": ["x", "y", "FG_CYCLE"]})
    meta, _ = metadata_for(scan)
    assert meta["RepetitionTime"] == pytest.approx(cycle["time_step"] / 1000.0)


# ---- opt-in, context map, install -------------------------------------------

def test_task_name_through_context_map():
    meta, _ = metadata_for(make_scan())
    cmap = {"bids": {"task": {"value": "rest"}}, "sidecar": {"TaskName": {"from": "bids.task"}}}
    out = apply_context_map({}, cmap, target="metadata_spec", metadata=meta)
    assert out["TaskName"] == "rest"
    assert out["RepetitionTime"] == meta["RepetitionTime"]


def test_manifest_lists_existing_files():
    manifest = yaml.safe_load((PKG / "brkraw_hook.yaml").read_text())
    for key in ("specs", "rules", "transforms"):
        for item in manifest[key]:
            assert (PKG / item).is_file(), item
    assert (PKG / manifest["docs"]).is_file()


def test_specs_validate():
    for name in ("functional_common", "functional_epi", "functional_sordino"):
        load_spec(SPECS / f"{name}.yaml", validate=True)


def test_install_and_select(tmp_path):
    from brkraw.apps.hook import core as hook_core

    root = tmp_path / "cfg"
    root.mkdir()
    manifest_path = PKG / "brkraw_hook.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    hook_core._install_manifest(manifest, manifest_path, root=root, namespace="brkraw-fmri")
    rules = load_rules(root=root, validate=True)["metadata_spec"]
    names = [r["name"] for r in rules]
    assert {"fmri-functional-common", "fmri-functional-epi", "fmri-functional-sordino"} <= set(names)
    path = select_rule_use(make_scan("<Bruker:EPI>"), rules, base=root)
    assert Path(path).name == "functional_epi.yaml"
    spec, transforms = load_spec(path, validate=True)
    meta = map_parameters(make_scan("<Bruker:EPI>"), spec, transforms)
    assert meta["RepetitionTime"] == pytest.approx(1.5) and meta["PhaseEncodingDirection"] == "j"


def test_sidecars_stay_opt_in():
    # The addon only registers metadata specs and rules; it has no converter hook, no CLI default,
    # and the manifest installs nothing that turns sidecar writing on.
    manifest = yaml.safe_load((PKG / "brkraw_hook.yaml").read_text())
    assert set(manifest) == {"docs", "specs", "rules", "transforms"}
    rules = yaml.safe_load(RULES_FILE.read_text())
    assert set(rules) == {"metadata_spec"}
