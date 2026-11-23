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
        "PVM_EpiNShots": 1,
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

PENDING = ("EffectiveEchoSpacing", "TotalReadoutTime", "PhaseEncodingDirection", "SliceEncodingDirection",
           "SliceTiming", "VolumeTiming", "AcquisitionDuration", "TaskName")


def test_epi_single_shot_fields():
    meta, _ = metadata_for(make_scan())
    assert meta["RepetitionTime"] == pytest.approx(1.5)
    assert meta["EchoTime"] == pytest.approx(0.015)
    assert meta["FlipAngle"] == 60.0
    assert meta["NumberOfVolumesDiscardedByScanner"] == 2
    for key in PENDING:
        assert key not in meta


@pytest.mark.parametrize("shots", [2, 4])
def test_segmented_epi_has_no_repetition_time(shots):
    meta, name = metadata_for(make_scan(extra_method={"PVM_EpiNShots": shots}))
    assert name == "functional_epi.yaml"
    assert meta["RepetitionTime"] is None
    assert meta["EchoTime"] == pytest.approx(0.015)


def test_unknown_segmentation_has_no_repetition_time():
    scan = make_scan()
    del scan["method"]["PVM_EpiNShots"]
    assert metadata_for(scan)[0]["RepetitionTime"] is None


def test_common_fragment_other_4d():
    meta, name = metadata_for(make_scan("<Bruker:FLASH>"))
    assert name == "functional_common.yaml"
    assert "RepetitionTime" not in meta
    assert meta["EchoTime"] == pytest.approx(0.015) and meta["FlipAngle"] == 60.0
    assert meta["NumberOfVolumesDiscardedByScanner"] == 2
    for key in PENDING:
        assert key not in meta


def test_sordino_fragment_placeholders():
    scan = make_scan(
        "<Bruker:SORDINO>",
        extra_method={"NPoints": 64, "NPro": 1000, "OverSampling": 2.0, "PVM_EffSWh": 100000.0},
    )
    meta, name = metadata_for(scan)
    assert name == "functional_sordino.yaml"
    assert "RepetitionTime" not in meta
    assert meta["EchoTime"] == pytest.approx(0.015)
    assert meta["ZTEReadoutPoints"] == 64 and meta["ZTEProjections"] == 1000
    assert meta["ZTEOverSampling"] == 2.0 and meta["ZTEEffectiveBandwidth"] == 100000.0
    for key in PENDING:
        assert key not in meta


def test_missing_parameters_give_none_not_error():
    scan = make_scan()
    del scan["visu_pars"][1]["VisuAcqEchoTime"]
    del scan["method"]["PVM_DummyScans"]
    meta, _ = metadata_for(scan)
    assert meta["EchoTime"] is None and meta["NumberOfVolumesDiscardedByScanner"] is None


def test_single_shot_repetition_time_matches_nifti_time_step():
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


def test_install_with_public_command_and_select(tmp_path):
    from brkraw.cli.main import main

    root = tmp_path / "cfg"
    root.mkdir()
    # Public command: `brkraw addon add <file>` (specs first, then the rule file that uses them).
    for rel in (
        "specs/functional_common.yaml",
        "specs/functional_epi.yaml",
        "specs/functional_sordino.yaml",
        "rules/functional.yaml",
    ):
        assert main(["addon", "--root", str(root), "add", str(PKG / rel)]) == 0
    rules = load_rules(root=root, validate=True)["metadata_spec"]
    names = [r["name"] for r in rules]
    assert {"fmri-functional-common", "fmri-functional-epi", "fmri-functional-sordino"} <= set(names)
    scan = make_scan("<Bruker:EPI>")
    path = select_rule_use(scan, rules, base=root)
    assert Path(path).name == "functional_epi.yaml"
    spec, transforms = load_spec(path, validate=True)
    meta = map_parameters(scan, spec, transforms)
    assert meta["RepetitionTime"] == pytest.approx(1.5) and meta["EchoTime"] == pytest.approx(0.015)
    assert "PhaseEncodingDirection" not in meta


def test_sidecars_stay_opt_in():
    # The addon only registers metadata specs and rules; it has no converter hook, no CLI default,
    # and the manifest installs nothing that turns sidecar writing on.
    manifest = yaml.safe_load((PKG / "brkraw_hook.yaml").read_text())
    assert set(manifest) == {"docs", "specs", "rules", "transforms"}
    rules = yaml.safe_load(RULES_FILE.read_text())
    assert set(rules) == {"metadata_spec"}
