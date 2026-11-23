import json

import pytest

from brkraw_fmri import paradigm as p


def test_roundtrip_tsv_extra_columns_and_na(tmp_path):
    rows = [
        {"onset": 0.0, "duration": 10.0, "trial_type": "a", "response_time": 0.5, "note": "x"},
        {"onset": 20.5, "duration": 10.0, "trial_type": "b", "response_time": "n/a", "note": "y"},
    ]
    f = tmp_path / "events.tsv"
    p.write_events(f, rows)
    lines = f.read_text().splitlines()
    assert lines[0] == "onset\tduration\ttrial_type\tresponse_time\tnote"
    assert lines[2].split("\t")[3] == "n/a"
    back = p.read_events(f)
    assert back == rows


def test_negative_onset_allowed(tmp_path):
    f = tmp_path / "e.tsv"
    p.write_events(f, [{"onset": -4.0, "duration": 2.0}])
    assert p.read_events(f)[0]["onset"] == -4.0


def test_read_rejects_bad_files(tmp_path):
    f = tmp_path / "e.tsv"
    f.write_text("trial_type\tonset\tduration\na\t1\t2\n")
    with pytest.raises(ValueError):
        p.read_events(f)
    f.write_text("onset\ttrial_type\na\t1\n")
    with pytest.raises(ValueError):
        p.read_events(f)
    f.write_text("onset\tduration\n1\n")
    with pytest.raises(ValueError):
        p.read_events(f)
    f.write_text("")
    with pytest.raises(ValueError):
        p.read_events(f)


def test_write_validates(tmp_path):
    f = tmp_path / "e.tsv"
    with pytest.raises(ValueError):
        p.write_events(f, [{"onset": 1.0}])
    with pytest.raises(ValueError):
        p.write_events(f, [{"onset": 1.0, "duration": -1.0}])
    with pytest.raises(ValueError):
        p.write_events(f, [{"onset": 1.0, "duration": 1.0}], columns=["duration", "onset"])


def test_events_json(tmp_path):
    f = tmp_path / "e.json"
    p.write_events_json(
        f,
        {"trial_type": {"Description": "condition", "Levels": {"a": "A"}}, "note": "free text"},
        stimulus_presentation={"ScreenDistance": 0.5},
    )
    d = p.read_events_json(f)
    assert d["onset"]["Units"] == "s"
    assert d["trial_type"]["Levels"] == {"a": "A"}
    assert d["note"] == {"Description": "free text"}
    assert d["StimulusPresentation"]["ScreenDistance"] == 0.5
    f.write_text(json.dumps([1]))
    with pytest.raises(ValueError):
        p.read_events_json(f)


def test_block_single_condition():
    rows = p.block_events(10.0, 20.0, 40.0, 3, "stim")
    assert [r["onset"] for r in rows] == [10.0, 70.0, 130.0]
    assert all(r["duration"] == 20.0 and r["trial_type"] == "stim" for r in rows)


def test_block_multiple_conditions():
    rows = p.block_design(["a", "b"], 0.0, 10.0, 5.0, 2)
    assert [(r["trial_type"], r["onset"]) for r in rows] == [
        ("a", 0.0), ("b", 15.0), ("a", 30.0), ("b", 45.0)]
    assert [r["onset"] for r in rows] == sorted(r["onset"] for r in rows)
    assert p.condition_onsets(rows) == {"a": [0.0, 30.0], "b": [15.0, 45.0]}


def test_block_validation():
    with pytest.raises(ValueError):
        p.block_design([], 0, 1, 1, 1)
    with pytest.raises(ValueError):
        p.block_design(["a"], 0, 0, 1, 1)
    with pytest.raises(ValueError):
        p.block_design(["a"], 0, 1, -1, 1)
    with pytest.raises(ValueError):
        p.block_design(["a"], 0, 1, 1, 0)


def test_shift_discarded():
    rows = p.block_events(6.0, 10.0, 10.0, 1)
    out = p.shift_onsets(rows, 2, 2.0)
    assert out[0]["onset"] == 2.0 and rows[0]["onset"] == 6.0
    assert p.shift_onsets(rows, 4, 2.0)[0]["onset"] == -2.0


def test_generated_roundtrip(tmp_path):
    rows = p.block_design(["a", "b"], -2.0, 10.0, 5.0, 2)
    f = tmp_path / "events.tsv"
    p.write_events(f, rows)
    assert p.read_events(f) == rows
