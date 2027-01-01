import json

import numpy as np
import pytest

from brkraw_fmri.timing import (
    first_volume,
    scan_parameters,
    shift_events,
    slice_times,
    time_axis,
    volume_tr,
    volume_of,
    whole_steps,
)


def test_sordino_is_spokes_times_tr():
    params = {"Method": "<User:sordino>", "NPro": 2000, "RepetitionTime": 1.0, "PVM_RepetitionTime": 9.0}
    tr = volume_tr(**scan_parameters(params))
    assert tr.value == pytest.approx(18.0)  # PVM_RepetitionTime is looked for first
    assert tr.origin == "SORDINO: 2000 spokes x 9.0 ms"
    assert tr.warnings == []


def test_sordino_of_an_old_scan_falls_back_to_repetition_time():
    params = {"Method": "SORDINO", "NPro": np.array([1000]), "RepetitionTime": 0.75}
    assert volume_tr(**scan_parameters(params)).value == pytest.approx(0.75)


def test_sordino_without_spokes_never_uses_the_spoke_tr():
    tr = volume_tr(method="sordino", bruker_tr_ms=1.0)
    assert tr.value is None and tr.origin == "unknown" and tr.warnings
    tr = volume_tr(method="sordino", bruker_tr_ms=1.0, nifti_tr=2.0, nifti_unit="sec")
    assert tr.value == 2.0 and tr.origin == "NIfTI header"
    assert "NPro" in tr.warnings[0]


def test_epi_uses_the_scan_tr():
    params = {"Method": "Bruker:EPI", "NPro": 5, "VisuAcqRepetitionTime": np.array([1500.0])}
    tr = volume_tr(**scan_parameters(params))
    assert (tr.value, tr.origin, tr.warnings) == (1.5, "from the scan", [])
    params["PVM_RepetitionTime"] = 2000.0
    assert volume_tr(**scan_parameters(params)).value == 2.0


@pytest.mark.parametrize(
    "number, unit, expected",
    [(2.0, "sec", 2.0), (2.0, "s", 2.0), (1500.0, "msec", 1.5), (1500.0, "ms", 1.5),
     (1.5e6, "usec", 1.5), (1.5e6, "us", 1.5)],
)
def test_nifti_units(number, unit, expected):
    tr = volume_tr(nifti_tr=number, nifti_unit=unit)
    assert tr.value == pytest.approx(expected)
    assert tr.origin == "NIfTI header" and tr.warnings == []


@pytest.mark.parametrize("unit", ["sec", "unknown", None])
def test_nifti_zero_tr_gives_none(unit):
    tr = volume_tr(nifti_tr=0.0, nifti_unit=unit)
    assert tr.value is None and tr.warnings


@pytest.mark.parametrize("unit", ["unknown", None])
def test_nifti_without_unit_warns(unit):
    tr = volume_tr(nifti_tr=2.0, nifti_unit=unit)
    assert tr.value == 2.0 and "no time unit" in tr.warnings[0]


def test_nifti_unit_that_is_not_a_time():
    tr = volume_tr(nifti_tr=2.0, nifti_unit="hz")
    assert tr.value is None and tr.warnings


def test_cross_check_warns_with_both_numbers_and_keeps_the_value():
    params = {"Method": "Bruker:EPI", "PVM_RepetitionTime": 1000.0,
              "VisuAcqScanTime": 400000.0, "PVM_NRepetitions": 100}
    tr = volume_tr(**scan_parameters(params))
    assert tr.value == 1.0
    assert len(tr.warnings) == 1
    assert "1 s differs" in tr.warnings[0] and "= 4 s" in tr.warnings[0]


@pytest.mark.parametrize("scan_time, warns", [(100.9, False), (99.1, False), (101.2, True), (98.8, True)])
def test_cross_check_limit_is_one_percent(scan_time, warns):
    tr = volume_tr(bruker_tr_ms=1000.0, scan_time_s=scan_time, repetitions=100)
    assert bool(tr.warnings) is warns


def test_cross_check_needs_both_numbers():
    assert volume_tr(bruker_tr_ms=1000.0, scan_time_s=400.0).warnings == []
    assert volume_tr(bruker_tr_ms=1000.0, repetitions=100).warnings == []


def test_by_hand_is_marked_and_can_be_taken_back():
    auto = volume_tr(nifti_tr=2.0, scan_time_s=200.0, repetitions=100)
    hand = auto.set_by_hand(3)
    assert (hand.value, hand.origin, hand.by_hand) == (3.0, "changed by hand", True)
    assert len(hand.warnings) == 1 and "differs" in hand.warnings[0]
    assert hand.take_back() == auto
    assert volume_tr(bruker_tr_ms=1000.0, by_hand=2.5).value == 2.5


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "abc", True])
def test_bad_value_by_hand(bad):
    with pytest.raises(ValueError) as error:
        volume_tr(bruker_tr_ms=1000.0).set_by_hand(bad)
    assert "got %r" % (bad,) in str(error.value)


def test_time_axis():
    np.testing.assert_allclose(time_axis(4, 1.5), [0.0, 1.5, 3.0, 4.5])
    np.testing.assert_allclose(time_axis(4, 1.5, left_out=2), [0.0, 1.5])
    with pytest.raises(ValueError):
        time_axis(4, 1.5, left_out=5)
    with pytest.raises(ValueError):
        time_axis(4, 0.0)


def test_shift_events_cuts_and_drops():
    events = [
        {"onset": 0.0, "duration": 2.0, "trial_type": "gone"},
        {"onset": 1.0, "duration": 3.0, "trial_type": "ends at the start"},
        {"onset": 2.0, "duration": 5.0, "trial_type": "cut"},
        {"onset": 4.0, "duration": 1.0, "trial_type": "at the start"},
        {"onset": 10.0, "duration": 1.0, "trial_type": "moved"},
    ]
    out = shift_events(events, tr=2.0, left_out=2)
    assert (out["n_cut"], out["n_dropped"]) == (1, 2)
    assert [(e["onset"], e["duration"], e["trial_type"]) for e in out["events"]] == [
        (0.0, 3.0, "cut"), (0.0, 1.0, "at the start"), (6.0, 1.0, "moved")]
    assert events[2]["onset"] == 2.0


def test_first_volume():
    for tr in (0.1, 1.0 / 3.0, 0.5905, 0.5910009069463404, 1.5905, 2.0):
        frames = np.arange(200) * tr
        volumes = np.arange(1, 199)
        for beside in (-0.001, 0.0, 0.001):  # a sum of two times written to the millisecond
            assert np.array_equal(first_volume(frames[1:199] + beside, frames), volumes)
            assert np.array_equal(volume_of(frames[1:199] + beside, frames), volumes)
        assert np.array_equal(first_volume(frames[1:199] + 0.003, frames), volumes + 1)
        assert np.array_equal(volume_of(frames[1:199] + 0.003, frames), volumes)
        assert np.array_equal(first_volume(frames[1:199] - 0.003, frames), volumes)
        assert np.array_equal(volume_of(frames[1:199] - 0.003, frames), volumes - 1)
    assert first_volume(5.0, [0.0, 2.0]) == 2 and volume_of(-1.0, [0.0, 2.0]) == -1


@pytest.mark.parametrize("onset, duration, left", [
    (5.997, 0.0, None), (5.997, 0.003, None), (5.997, 0.004, None), (5.997, 0.006, (0.0, 0.003)),
    (2.0, 4.0, None), (2.0, 4.001, None), (2.0, 4.003, (0.0, 0.003)), (6.0, 0.0, (0.0, 0.0)),
    (6.003, 1.0, (0.003, 1.0)), (5.999, 0.0, (0.0, 0.0)), (5.9996, 1.0, (0.0, 0.9996)),
    (6.0004, 1.0, (0.0004, 1.0)),
])
def test_shift_events_beside_the_start(onset, duration, left):
    out = shift_events([{"onset": onset, "duration": duration}], tr=2.0, left_out=3)
    found = [(e["onset"], e["duration"]) for e in out["events"]]
    assert found == ([] if left is None else [pytest.approx(left, abs=1e-12)])
    assert out["n_dropped"] == (left is None)


def test_whole_steps():
    for tr in (0.1, 0.591, 0.5910009069463404, 1.0 / 3.0, 2.0):
        for m in range(1, 60):
            assert whole_steps(m * tr, tr) == whole_steps(m * tr, tr, up=True) == m
            assert whole_steps(m * tr + 3e-3, tr) == m == whole_steps(m * tr + 3e-3, tr, up=True) - 1
            assert whole_steps(m * tr - 3e-3, tr) == m - 1
    assert whole_steps(0.0, 2.0) == whole_steps(0.0, 2.0, up=True) == 0


@pytest.mark.parametrize(
    "order, expected",
    [("ascending", [0.0, 0.5, 1.0, 1.5]),
     ("descending", [1.5, 1.0, 0.5, 0.0]),
     ("interleaved", [0.0, 1.0, 0.5, 1.5])],
)
def test_slice_times(order, expected):
    np.testing.assert_allclose(slice_times(order, 2.0, 1, n_slices=4), expected)


def test_slice_times_from_a_list():
    np.testing.assert_allclose(slice_times([2, 0, 1], 3.0, 1), [1.0, 2.0, 0.0])
    with pytest.raises(ValueError):
        slice_times([0, 0, 1], 3.0, 1)


def test_slice_times_refuses_several_packs():
    with pytest.raises(ValueError, match="several slice packs"):
        slice_times("ascending", 2.0, 2, n_slices=4)


def test_record_is_plain_json():
    tr = volume_tr(method="sordino", bruker_tr_ms=np.float32(1.0), n_pro=np.int64(2000),
                   scan_time_s=np.float64(200.0), repetitions=np.int64(100))
    record = tr.record(left_out=3)
    assert json.loads(json.dumps(record)) == {
        "value_s": 2.0,
        "origin": "SORDINO: 2000 spokes x 1.0 ms",
        "cross_check": {"volume_tr_s": 2.0, "scan_time_per_repetition_s": 2.0},
        "left_out_volumes": 3,
    }


@pytest.mark.parametrize("method, family", [
    ("<Bruker:ZTE>", True), ("User:sordino_v1_2", True), ("Bruker:UTE", False),
    ("Bruker:EPI", False), (None, False),
])
def test_the_sordino_zte_family(method, family):
    params = {"Method": method, "NPro": 3200, "PVM_RepetitionTime": 0.625}
    tr = volume_tr(**scan_parameters(params))
    assert tr.value == pytest.approx(2.0 if family else 0.000625)
    if "ZTE" in str(method):
        assert tr.origin == "ZTE: 3200 spokes x 0.625 ms"
