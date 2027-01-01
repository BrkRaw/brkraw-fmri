"""``brkraw fmri average`` places events as the window does: known answers, and the window's curves."""
import argparse
import inspect

import nibabel as nib
import numpy as np
import pytest
import scan_like

from brkraw_fmri import analysis, cli, epochs, outputs, steps

TR, N = 2.0, 160
MIDDLES = (np.arange(N) + 0.5) * TR
AFFINE = np.diag([0.3, 0.3, 0.3, 1.0])
MASK = np.ones((2, 2, 2), dtype=bool)
AMP = np.linspace(0.5, 1.5, 8).reshape(MASK.shape)  # of each voxel; their mean is 1
# an event on a volume start, between two volumes, in the middle of a volume, late in a volume
ONSETS = {"on": (20.0, 80.0), "11.5": (11.5, 71.5), "mixed": (12.0, 71.5, 131.7),
          "late": (13.3, 73.3)}


@pytest.fixture
def average(tmp_path, monkeypatch):
    """Runs the command on ``series`` (voxels, volumes) and returns the rows of its table."""
    monkeypatch.setattr(outputs.config_core, "resolve_config", lambda root=None: {"fmri": {}})

    def call(series, events, *options, labels=None, code=0):
        image = nib.Nifti1Image(np.asarray(series, dtype=np.float64), AFFINE)
        image.header.set_zooms((0.3, 0.3, 0.3, TR))
        nib.save(image, str(tmp_path / "bold.nii"))
        nib.save(nib.Nifti1Image(MASK.astype(np.uint8), AFFINE), str(tmp_path / "mask.nii"))
        rows = ["%r\t%r\t%s" % (float(t), float(d), name) for t, d, name in events]
        (tmp_path / "events.tsv").write_text("\n".join(["onset\tduration\ttrial_type"] + rows) + "\n")
        words = ["fmri", "average", "--nifti", str(tmp_path / "bold.nii"),
                 "--mask", str(tmp_path / "mask.nii"), "--events", str(tmp_path / "events.tsv"),
                 "-o", str(tmp_path / "out") + "/", "--overwrite"]
        if labels is not None:
            nib.save(nib.Nifti1Image(labels.astype(np.int32), AFFINE), str(tmp_path / "labels.nii"))
            words += ["--labels", str(tmp_path / "labels.nii")]
        parser = argparse.ArgumentParser()
        cli.register(parser.add_subparsers(dest="cmd"))
        args = parser.parse_args(words + [str(o) for o in options])
        assert args.func(args) == code
        if code:
            return None
        lines = (tmp_path / "out" / "bold_average.tsv").read_text().splitlines()
        columns = lines[0].split("\t")
        table = [dict(zip(columns, line.split("\t"))) for line in lines[1:]]
        return {c: np.array([row[c] if c == "condition" else float(row[c]) for row in table])
                for c in columns}

    return call


def events_at(onsets, duration=6.0, name="a"):
    return [(t, duration, name) for t in onsets]


# -- against the window ------------------------------------------------------------------

# The events used, by hand. The times run from -5 to 29 s, and with 3 volumes discarded the first kept
# volume counts at 7 s: the window of 11.5 s would start at 6.5 s, that of 12.0 s starts at 7 s.
USED = {("on", 0): (20.0, 80.0), ("on", 3): (20.0, 80.0),
        ("11.5", 0): (11.5, 71.5), ("11.5", 3): (71.5,),
        ("mixed", 0): (12.0, 71.5, 131.7), ("mixed", 3): (12.0, 71.5, 131.7),
        ("late", 0): (13.3, 73.3), ("late", 3): (13.3, 73.3)}


def window_average(events, discard, baseline):
    """A run with a planted response, and its curves in the window, in percent.

    The response is the model's own, so the window's fit takes no drift out, and the signal is
    ``baseline`` before every event."""
    rows = [{"onset": t, "duration": d, "trial_type": name} for t, d, name in events]
    chosen = steps.PreprocessSettings("task", TR, leave_out=discard, motion=False, smooth_mm=0.0,
                                      spikes=False)
    settings = analysis.TaskSettings(min_cluster=1, pre=6.0, post=30.0)
    noise = np.random.default_rng(0).normal(100.0, 1.0, MASK.shape + (N,))
    model = analysis.task_model(steps.preprocess(noise, AFFINE, chosen, mask=MASK), settings, rows,
                                AFFINE, MASK)
    planted = np.zeros(N)
    planted[discard:] = model.X[:, model.response_columns[0]]
    data = baseline * (1.0 + 0.03 * AMP[..., None] * planted / planted.max())
    task = analysis.run_task(steps.preprocess(data, AFFINE, chosen, mask=MASK), AFFINE, MASK,
                             settings, rows)
    return data, analysis.event_curves(task, MASK)


@pytest.mark.parametrize("discard", [0, 3])
@pytest.mark.parametrize("case", list(ONSETS))
def test_the_table_is_the_average_of_the_window(average, capsys, case, discard):
    """The signal is 100 before every event, so the window's percent are the units of the table."""
    events, used = events_at(ONSETS[case]), USED[case, discard]
    left_out = [t for t in ONSETS[case] if t not in used]
    data, window = window_average(events, discard, 100.0)
    entry = window.conditions["a"]
    assert entry["used"] == len(used) and np.nanmax(entry["mean"]) > 2.0
    assert [(e["onset"], e["reason"]) for e in entry["left_out"]] == [
        (pytest.approx(t), "outside_run") for t in left_out]

    capsys.readouterr()
    found = average(data, events, "--pre", 6, "--post", 30, "--discard", discard)
    assert capsys.readouterr().err.splitlines() == [
        "warning: event 'a' at %g s left out: its window leaves the run" % t for t in left_out]
    np.testing.assert_allclose(found["time"], window.time, rtol=0, atol=1e-9)
    np.testing.assert_allclose(found["mean"], entry["mean"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(found["sem"], entry["sem"], rtol=0, atol=1e-6)
    assert np.isnan(found["sem"]).all() == (len(used) == 1)  # one event has no SEM, in both


@pytest.mark.parametrize("case", ["11.5", "mixed"])
def test_the_table_over_its_baseline_is_the_percent_of_the_window(average, case):
    """The signal is 250 before every event: the table is in its unit, the window in percent."""
    events = events_at(ONSETS[case])
    data, window = window_average(events, 0, 250.0)
    entry = window.conditions["a"]
    assert entry["used"] == len(events) and np.nanmax(entry["mean"]) > 2.0
    found = average(data, events, "--pre", 6, "--post", 30)
    np.testing.assert_allclose(found["time"], window.time, rtol=0, atol=1e-9)
    np.testing.assert_allclose(100.0 * found["mean"] / 250.0, entry["mean"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(100.0 * found["sem"] / 250.0, entry["sem"], rtol=0, atol=1e-6)


# -- against the truth -------------------------------------------------------------------

@pytest.mark.parametrize("case", list(ONSETS))
def test_the_table_lies_on_the_planted_response(average, case):
    """The response of the scan at the middle of each volume, read at the times of the table."""
    boxes = [(t, 6.0) for t in ONSETS[case]]
    data = 100.0 + 20.0 * AMP[..., None] * scan_like.response(boxes, MIDDLES)
    found = average(data, events_at(ONSETS[case]), "--pre", 6, "--post", 30)
    fine = np.arange(-10.0, 40.0, 0.01)
    curve = 20.0 * scan_like.response([(0.0, 6.0)], fine)
    # linear interpolation between volumes is off by at most TR^2 / 8 times the largest bend
    bound = TR ** 2 / 8.0 * np.abs(np.diff(curve, 2)).max() / 0.01 ** 2
    truth = 20.0 * scan_like.response([(0.0, 6.0)], found["time"])
    after = found["time"] > 0
    error = np.abs(found["mean"] - truth)[after].max()
    assert error <= bound + 1e-3
    if case == "11.5":  # half a second off, as the rounded average was, is outside this bound
        moved = 20.0 * scan_like.response([(0.0, 6.0)], found["time"] + 0.5)
        assert np.abs(moved - truth)[after].max() > 1.5 * bound


@pytest.mark.parametrize("discard", [0, 4])
@pytest.mark.parametrize("onsets", [(20.0,), (31.5,), (40.7, 90.0, 131.5), (31.5, 91.5)])
def test_every_time_is_the_time_after_the_event(average, onsets, discard):
    """The signal is the time itself: each value is onset + time, less the mean before the event."""
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    found = average(data, events_at(onsets), "--pre", 6, "--post", 12, "--discard", discard)
    np.testing.assert_allclose(found["time"], np.arange(-5.0, 12.0, 2.0), atol=1e-9)
    ramps = []
    for onset in onsets:
        late = 0 < onset % TR <= TR / 2  # the volume after -1 s is not before the event
        time = np.where((found["time"] == -1.0) & late, np.nan, found["time"])
        ramps.append(time - np.nanmean(time[time < 0]))
    np.testing.assert_allclose(found["mean"], np.nanmean(ramps, axis=0), rtol=0, atol=1e-6)


def test_blocks_are_placed_by_the_same_rule(average):
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    onsets = (0.0, 31.5, 90.0)
    found = average(data, events_at(onsets), "--block-duration", 8, "--recovery", 4)
    assert list(found) == ["condition", "time", "mean", "sem"]
    np.testing.assert_allclose(found["time"], [1, 3, 5, 7, 9, 11], atol=1e-9)
    np.testing.assert_allclose(found["mean"], 100.0 + np.mean(onsets) + found["time"], atol=1e-6)
    spread = np.std(onsets, ddof=1) / np.sqrt(3)
    np.testing.assert_allclose(found["sem"], spread, atol=1e-6)


def test_labels_are_placed_by_the_same_rule(average):
    labels = np.zeros(MASK.shape, dtype=int)
    labels[0], labels[1, 0] = 2, 7
    data = 100.0 + labels[..., None] * MIDDLES
    found = average(data, events_at((31.5, 91.5)), "--pre", 4, "--post", 8, labels=labels)
    assert list(found) == ["condition", "label", "time", "mean", "sem", "n_events"]
    assert (found["n_events"] == 2).all() and set(found["label"]) == {2.0, 7.0}
    for label in (2, 7):
        at = found["label"] == label
        np.testing.assert_allclose(found["time"][at], [-3, -1, 1, 3, 5, 7], atol=1e-9)
        np.testing.assert_allclose(found["mean"][at], 100.0 + label * (61.5 + found["time"][at]),
                                   atol=1e-6)


# -- the ends of the run -----------------------------------------------------------------

@pytest.mark.parametrize("discard", [0, 3])
def test_events_at_the_ends_of_the_run_are_left_out_as_in_the_window(average, capsys, discard):
    """The times run from -3 to 7 s. The first kept volume is at 1 s and the last at 319 s."""
    start = discard * TR
    last = N * TR - 8.0  # its time of 7 s is the last volume
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    used = (start + 4.0, last)
    events = events_at((start, start + 2.0) + used + (last + 0.5, N * TR - 2.0))
    found = average(data, events, "--pre", 4, "--post", 8, "--discard", discard)
    np.testing.assert_allclose(found["time"], [-3, -1, 1, 3, 5, 7], atol=1e-9)
    np.testing.assert_allclose(found["mean"], found["time"] + 2.0, atol=1e-6)
    np.testing.assert_allclose(found["sem"], 0.0, atol=1e-6)  # two events: one has no SEM
    said = capsys.readouterr().err.splitlines()
    assert said == ["warning: event 'a' at %g s left out: its window leaves the run" % t
                    for t in (start, start + 2.0, last + 0.5, N * TR - 2.0)]


def test_an_event_without_a_value_before_it_is_left_out(average, capsys):
    """At -1 s, 31.0 needs the volume at 31 s, which is not before the event."""
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    found = average(data, events_at((31.0, 60.0)), "--pre", 2, "--post", 8)
    np.testing.assert_allclose(found["mean"], found["time"] + 1.0, atol=1e-6)
    assert "event 'a' at 31 s left out: no time before it" in capsys.readouterr().err
    average(data, events_at((0.0,)), "--pre", 2, "--post", 8, code=2)
    assert "no event left" in capsys.readouterr().err


@pytest.mark.parametrize("options", [("--block-duration", -4), ("--block-duration", 4, "--recovery", -1),
                                     ("--pre", -1)])
def test_wrong_lengths_are_refused(average, options):
    average(np.full(MASK.shape + (N,), 100.0), events_at((20.0,)), *options, code=2)


# -- the time before the event -----------------------------------------------------------

@pytest.fixture
def records(monkeypatch):
    """The record of every average the command makes."""
    made, real = [], epochs.peri_event

    def peri_event(*args, **options):
        result = real(*args, **options)
        made.append(result.record())
        return result

    monkeypatch.setattr(cli.epochs, "peri_event", peri_event)
    return made


@pytest.mark.parametrize("options, pre, first", [
    (("--tr", 2), 4.0, -3.0), (("--tr", 1), 2.0, -1.5), (("--tr", 0.5), 2.0, -1.75),
    (("--tr", 3), 6.0, -4.5), (("--pre", 2), 2.0, -1.0), (("--pre", 0), 0.0, 1.0),
    (("--block-duration", 8), 0.0, 1.0)])
def test_the_time_before_the_event_is_two_tr_or_as_given(average, records, options, pre, first):
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    found = average(data, events_at((40.0,)), *options)
    assert [r["settings"]["pre_s"] for r in records] == [pre]
    assert found["time"][0] == pytest.approx(first, abs=1e-9)
    if pre == 0:  # nothing is subtracted
        np.testing.assert_allclose(found["mean"], 140.0 + found["time"], rtol=0, atol=1e-6)


def test_by_default_an_event_between_two_volumes_is_kept(average, records, capsys):
    """30.5 and 31 have no value at -1 s, but one at -3 s; 60 has both."""
    data = np.broadcast_to(100.0 + MIDDLES, MASK.shape + (N,))
    onsets = (30.5, 31.0, 60.0)
    found = average(data, events_at(onsets))
    assert capsys.readouterr().err == ""
    assert records[0]["counts"]["a"]["used"] == 3
    np.testing.assert_allclose(found["time"], np.arange(-3.0, 20.0, 2.0), rtol=0, atol=1e-9)
    truth = np.where(found["time"] == -1.0, 1.0, found["time"] + (3.0 + 3.0 + 2.0) / 3.0)
    np.testing.assert_allclose(found["mean"], truth, rtol=0, atol=1e-6)

    average(data, events_at(onsets), "--pre", 2)
    assert capsys.readouterr().err.splitlines() == [
        "warning: event 'a' at %g s left out: no time before it has a value to subtract" % t
        for t in onsets[:2]]


# -- one function, and what the help says ------------------------------------------------

def test_the_command_has_no_average_of_its_own():
    source = inspect.getsource(cli)
    assert "epochs.peri_event(" in source
    for old in ("epoch_average", "block_average", "condition_averages", "condition_onsets"):
        assert old not in source


def test_the_help_says_how_an_event_between_two_volumes_is_treated(capsys):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="cmd"))
    with pytest.raises(SystemExit):
        parser.parse_args(["fmri", "average", "--help"])
    said = " ".join(capsys.readouterr().out.split())
    assert "An event between two volumes is not moved to a volume" in said
    assert "interpolated linearly" in said
    assert "Seconds before onset (default: two TR, at least 2 s)" in said
    assert ("in the unit of the signal, not percent as in the window: the signal minus its mean "
            "before the event") in said
    assert "With labels, blocks or a pre time of 0 they are the signal itself" in said
