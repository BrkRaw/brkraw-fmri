"""The rest step, the seed map and the quality check of the window clean from file to file.

Each is compared with the same through the window model with ``scratch`` not given, on small made
series; the folder of the run holds no cleaned file after a run, an error or a cancel.
"""
import gc
import os
import sys
import threading
import weakref
from pathlib import Path

import numpy as np
import pytest
from test_analysis_files import (AFFINE, NAMES, NOTE, SHAPE, _close, _kept, _labels, _left, _made,
                                 _mask, _pair)
from test_scan_like_rest_window import user  # noqa: F401
from test_window_quality import begin, judge, step_two
from test_window_rest import OTHER, SEED, data, point, ready, run, settle  # noqa: F401

from brkraw_fmri import Cancelled, analysis, clean, held, metrics, rest
from brkraw_fmri.quality import common as qcommon


def folder_of(model):
    """The folder of the run of step 2, where the window keeps its working files."""
    return Path(model.session.step("preprocess")["files"][0]).parent


def listed(folder):
    return _left(folder)


def cleaned_files(folder):
    kept = _kept()
    return [name for name in on_disk(folder) if name not in kept]


def on_disk(folder):
    """Every cleaned file of ``folder``, those that wait in ``analysis._LEFT`` too."""
    return [name for name in os.listdir(folder) if name.startswith(NOTE)]


@pytest.fixture
def written(monkeypatch):
    """The files that ``clean.clean_file`` is asked to write."""
    out = []
    real = clean.clean_file

    def noted(source, path, *args, **kwargs):
        out.append(Path(path))
        return real(source, path, *args, **kwargs)

    monkeypatch.setattr(clean, "clean_file", noted)
    return out


def without_scratch(monkeypatch):
    """From here on every cleaning gets no ``scratch``: the series is made in memory."""
    real = analysis._cleaning

    def in_memory(series, model, mask, normalize, _scratch, progress, cancel):
        return real(series, model, mask, normalize, None, progress, cancel)

    monkeypatch.setattr(analysis, "_cleaning", in_memory)


def in_folder(written, folder):
    assert written, "no series was cleaned into a file"
    assert all(path.parent == folder and path.name.startswith(NOTE) for path in written)


def named_by_a_step(model, *steps):
    return any(NOTE in str(model.session.step(step).get("files")) for step in steps)


def test_rest_and_seed_map(ready, monkeypatch, written):  # noqa: F811
    model, api = ready(mask=True, atlas=True, smooth_on=True, smooth_mm=0.6)
    # the other variant than that of step 2: the seed map cleans for itself
    assert model.set_rest_field("signal", "out") == ""
    folder = folder_of(model)
    before = listed(folder)
    del written[:]  # the files of step 2

    model.run_rest()
    model.wait(120)
    kept = model.rest_result()
    assert kept is not None, (model.message4, model.status)
    in_folder(written, folder)
    assert listed(folder) == before
    del written[:]
    settle(model)
    in_folder(written, folder)  # the seed map
    assert listed(folder) == before
    first, first_lines = kept.seed, model.rest_lines()

    del written[:]
    point(api, OTHER)
    settle(model)
    assert kept.seed is not first and not written  # the series of the first one serves
    assert listed(folder) == before and not named_by_a_step(model, "preprocess", "seed")
    second = kept.seed

    without_scratch(monkeypatch)
    assert model.reset("rest") == ""
    point(api, SEED)
    other = run(model)
    assert not written
    _close(kept.result, other.result)
    assert model.rest_lines() == first_lines
    _close(first.result, other.seed.result)
    _close(first.curve, other.seed.curve)
    point(api, OTHER)
    settle(model)
    _close(second.result, other.seed.result)


@pytest.mark.parametrize("mode", ["rest", "task"])
def test_quality(user, monkeypatch, written, mode):  # noqa: F811
    model, _viewer = begin(user, mode)
    step_two(model, mode)
    model.open_part = "qc"
    folder = folder_of(model)
    before = listed(folder)
    del written[:]  # the files of step 2

    report, rows = judge(model), model.qc_rows()
    in_folder(written, folder)
    assert listed(folder) == before and not named_by_a_step(model, "preprocess")

    del written[:]
    without_scratch(monkeypatch)
    other = judge(model)
    assert other is not report and not written
    _close(report.items, other.items)
    assert report.notes == other.notes and model.qc_rows() == rows


def halted(monkeypatch, module, name, folder, how):
    """``module.name`` fails, or waits for the cancel, once a cleaned file is there."""
    real = getattr(module, name)
    running, release = threading.Event(), threading.Event()

    def stop(*args, **kwargs):
        if not cleaned_files(folder):
            return real(*args, **kwargs)
        running.set()
        if how == "error":
            raise RuntimeError("made to fail")
        assert release.wait(30)
        raise Cancelled(name)

    monkeypatch.setattr(module, name, stop)
    return running, release


def end(model, how, running, release):
    assert running.wait(60), "no cleaned file was read"
    if how == "cancel":
        worker = model._threads[-1]
        model.cancel()
        release.set()
        worker.join(30)
        assert not worker.is_alive()
    model.wait(60)


@pytest.mark.parametrize("how", ["error", "cancel"])
@pytest.mark.parametrize("what", ["run", "seed"])
def test_no_file_stays_of_rest(ready, monkeypatch, what, how):  # noqa: F811
    model, _api = ready()
    assert model.set_rest_field("signal", "out") == ""
    folder = folder_of(model)
    before = listed(folder)
    if what == "seed":
        model.run_rest()
        model.wait(120)
        assert model.rest_result() is not None, (model.message4, model.status)
    # the first reader of a file: ALFF in the run, the seed map after it
    where = (metrics, "alff") if what == "run" else (rest, "seed_maps")
    running, release = halted(monkeypatch, *where, folder, how)
    if what == "run":
        model.run_rest()
    else:
        model._rest_time = 0.0
        model.rest_tick()
    end(model, how, running, release)
    assert listed(folder) == before
    assert (model.rest_result() is None) == (what == "run")


@pytest.mark.parametrize("how", ["error", "cancel"])
@pytest.mark.parametrize("mode", ["rest", "task"])
def test_no_file_stays_of_the_quality_check(user, monkeypatch, mode, how):  # noqa: F811
    model, _viewer = begin(user, mode)
    step_two(model, mode)
    model.open_part = "qc"
    folder = folder_of(model)
    before = listed(folder)
    running, release = halted(monkeypatch, qcommon, "global_signal", folder, how)
    model.run_qc()
    end(model, how, running, release)
    assert listed(folder) == before
    assert model.qc_report() is None


@pytest.fixture
def refused(monkeypatch):
    """While ``refused[0]``, ``Path.unlink`` refuses a cleaned file, as Windows does a mapped one."""
    on = [False]
    real = Path.unlink

    def unlink(path, *args, **kwargs):
        if on[0] and path.name.startswith(NOTE):
            raise PermissionError("made: %s is mapped" % path.name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(analysis, "_LEFT", [])
    return on


def test_a_mapped_file_of_the_window(ready, refused):  # noqa: F811
    model, api = ready(mask=True, atlas=True)
    assert model.set_rest_field("signal", "out") == ""  # the seed map cleans for itself
    folder = folder_of(model)
    first = run(model)

    assert model.reset("rest") == ""
    point(api, SEED)
    refused[0] = True
    other = run(model)  # the rest run and its seed map
    _close(first.result, other.result)
    _close(first.seed.result, other.seed.result)
    _close(first.seed.curve, other.seed.curve)
    assert on_disk(folder)
    assert sorted(path.name for path in analysis._LEFT) == sorted(on_disk(folder))

    refused[0] = False
    assert model.reset("rest") == ""
    point(api, SEED)
    run(model)
    del first, other
    gc.collect()
    analysis._remove_left()
    held_on_purpose = set()
    if sys.platform == "win32":  # the window holds the series of the last seed map on purpose
        held_on_purpose = {Path(model._rest_ready[1].cleaned.filename).name}
    assert set(on_disk(folder)) == held_on_purpose
    assert {path.name for path in analysis._LEFT} == held_on_purpose


def seeded(result, folder):
    return analysis.seed_map(result, AFFINE, _mask(SHAPE), 1, _labels(), NAMES,
                             global_signal=True, scratch=folder)


def test_the_error_of_the_block_arrives(tmp_path, monkeypatch, refused):
    mapped, _arrays = _pair(_made("rest"), tmp_path)
    expected = seeded(mapped, tmp_path)
    real = rest.seed_maps

    def fails(*args, **kwargs):
        raise RuntimeError("made to fail")

    monkeypatch.setattr(rest, "seed_maps", fails)
    refused[0] = True
    with pytest.raises(RuntimeError, match="made to fail"):
        seeded(mapped, tmp_path)
    assert len(on_disk(tmp_path)) == 1 == len(analysis._LEFT)
    monkeypatch.setattr(rest, "seed_maps", real)
    _close(expected, seeded(mapped, tmp_path))  # still refused: both files stay listed
    assert len(on_disk(tmp_path)) == 2 == len(analysis._LEFT)

    refused[0] = False
    gc.collect()  # Windows: the traceback of the error still maps its file
    _close(expected, seeded(mapped, tmp_path))
    assert not on_disk(tmp_path) and not analysis._LEFT


def test_no_mapping_of_a_seed_map_at_the_removal(tmp_path, monkeypatch):
    mapped, _arrays = _pair(_made("rest"), tmp_path)
    mappings, alive = [], []
    real_mapped, real_unlink = held.Held._mapped, Path.unlink

    def noted(image):
        out = real_mapped(image)
        if Path(image.path).name.startswith(NOTE):
            mappings.append(weakref.ref(out))
        return out

    def unlink(path, *args, **kwargs):
        if path.name.startswith(NOTE):
            alive.append(sum(ref() is not None for ref in mappings))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(held.Held, "_mapped", noted)
    monkeypatch.setattr(Path, "unlink", unlink)
    monkeypatch.setattr(analysis, "_LEFT", [])  # Windows: none that an earlier test left
    gc.collect()
    seeded(mapped, tmp_path)
    assert mappings and alive == [0]
