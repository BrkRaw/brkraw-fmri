"""The locked steps and the manifests (no Tk): random orders of all actions and failures."""
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from brkraw_fmri import session as session_module
from brkraw_fmri import window_lock
from brkraw_fmri.window_lock import CLOSED, LOCKED, OPEN, STEPS, Steps

SCANS = ("A", "B")
SHARED = ("mask", "atlas", "t2a")
OF_SCAN = ("scan", "align", "preprocess", "glm", "rest")
AFTER_ALIGN = ("preprocess", "glm", "rest")
CHOICE = {"atlas": "atlas", "scan": "mode"}  # the choices that the locks read


def source(name):
    return {"dataset_path": "/study", "scan_id": 1 + SCANS.index(name), "reco_id": 1,
            "visu_uid": "uid-" + name, "visu_hash": ""}


def opened(folder, fingerprint="data"):
    steps = Steps(folder, "s1")
    keys = [steps.add(source(n), label=n, fingerprint=fingerprint) for n in SCANS]
    return steps, keys


# -- what must be left ------------------------------------------------------------

class Expect:
    """Written apart from the code under test: what every action must leave.

    A holder is [locked, choice, result, start by hand]; "" is the study.
    """

    def __init__(self):
        places = [("", s) for s in SHARED]
        places += [(n, s) for n in SCANS for s in OF_SCAN]
        self.at = {place: [False, "unset", None, None] for place in places}
        self.run = None  # (scan, slot)
        self.passed = False

    def of(self, scan, slot):
        return self.at[("" if slot in SHARED else scan, slot)]

    def first_open(self, scan):
        # step 4 is the GLM of a task, the connectivity of a resting scan
        other = "rest" if self.at[(scan, "scan")][1] == "task" else "glm"
        return next((s for s in STEPS if not self.locked(scan, s) and s != other), None)

    def locked(self, scan, slot):
        return self.of(scan, slot)[0] or (self.passed and slot in ("align", "t2a"))

    def pass_over(self, scan):
        if not self.may_change(scan, "mask"):
            return False
        self.empty("", "mask")
        self.passed = self.at[("", "mask")][0] = self.at[("", "atlas")][0] = True
        return True

    def held(self, scan, slot):
        """Whether the running step is this slot or was made from it."""
        if self.run is None:
            return False
        running, what = self.run
        rank = {"scan": 0, "mask": 1, "atlas": 2, "align": 3, "t2a": 3, "preprocess": 4, "glm": 5,
                "rest": 5}
        if rank[slot] > rank[what]:
            return False
        if slot in ("scan",) + AFTER_ALIGN:
            return what in SHARED or scan == running
        return True

    def may_change(self, scan, slot):
        step = "align" if slot == "t2a" else slot
        if slot == "t2a" and self.of(scan, "atlas")[1] in ("unset", None):
            return False
        return (not self.held(scan, slot) and not self.locked(scan, slot)
                and self.first_open(scan) == step)

    def empty(self, scope, slot):
        holder = self.at[(scope, slot)]
        if holder[2] is not None and holder[2].get("how") == "by hand":
            holder[3] = holder[2]
        holder[0], holder[2] = False, None

    def choose(self, scan, slot, value):
        if not self.may_change(scan, slot):
            return False
        if self.of(scan, slot)[1] != value:
            self.empty("" if slot in SHARED else scan, slot)
            self.of(scan, slot)[1] = value
        return True

    def start(self, scan, slot):
        if self.run is not None or not self.may_change(scan, slot):
            return False
        self.run = (scan, slot)
        return True

    def finish(self, result, look):
        scan, slot = self.run
        self.run = None
        self.empty("" if slot in SHARED else scan, slot)
        holder = self.of(scan, slot)
        holder[2] = result
        holder[0] = not look and slot not in ("align", "t2a")

    def lock(self, scan, step):
        if not self.may_change(scan, step):
            return False
        if step in ("mask",) + AFTER_ALIGN and self.of(scan, step)[2] is None:
            return False
        if step == "atlas" and self.of(scan, step)[1] == "unset":
            return False
        if step == "align":
            aligned = self.at[("", "t2a")][2] is not None
            if self.of(scan, "atlas")[1] not in ("unset", None) and not aligned:
                return False
            self.at[("", "t2a")][0] = aligned
        self.of(scan, step)[0] = True
        return True

    def reset(self, scan, step, shared=False):
        if self.passed and step in ("atlas", "align"):
            step = "mask"
        t2a = self.at[("", "t2a")]
        others = [s for s in SCANS if s != scan and self.at[(s, "align")][0]]
        drop, unlock = [], []
        if step in ("mask", "atlas"):
            drop = [("", "t2a")] + [(s, k) for s in SCANS for k in ("align",) + AFTER_ALIGN]
            unlock = [("", "atlas")]
            if step == "mask":
                drop.append(("", "mask"))
        elif step == "align" and shared:
            drop = [("", "t2a")] + [(scan, k) for k in ("align",) + AFTER_ALIGN]
            if t2a[2] is not None:
                unlock = [(s, "align") for s in others]
                drop += [(s, k) for s in others for k in AFTER_ALIGN]
        elif step == "align":
            drop = [(scan, k) for k in ("align",) + AFTER_ALIGN]
            if t2a[2] is not None and t2a[2].get("from") == scan:
                drop += [("", "t2a")] + [(s, k) for s in others for k in AFTER_ALIGN]
                unlock += [(s, "align") for s in others]
        elif step == "preprocess":
            drop = [(scan, k) for k in AFTER_ALIGN]
        elif step in ("glm", "rest"):
            drop = [(scan, step)]
        else:
            unlock = [(scan, "scan")]
            drop = [(scan, k) for k in ("align",) + AFTER_ALIGN]
            if t2a[2] is not None and t2a[2].get("from") == scan:
                drop += [("", "t2a")] + [(s, k) for s in others for k in AFTER_ALIGN]
                unlock += [(s, "align") for s in others]
        if any(self.held(s or scan, slot) for s, slot in drop + unlock):
            return False
        if not (self.of(scan, step)[0] or (step == "align" and shared and t2a[0])):
            return False
        if step == "mask":
            self.passed = False
        for place in unlock:
            self.at[place][0] = False
        for place in drop:
            self.empty(*place)
        return True


def shown(steps, keys):
    """What the code keeps, in the shape of :class:`Expect`."""
    names = dict(zip(keys, SCANS))

    def named(value):
        if value is not None and value.get("from") in names:
            return dict(value, **{"from": names[value["from"]]})
        return value

    out = {}
    for name, key in zip(SCANS, keys):
        for slot in SHARED + OF_SCAN:
            holder = steps.get(key, slot)
            choice = holder["choices"].get(CHOICE.get(slot, "value"), "unset")
            out[("" if slot in SHARED else name, slot)] = [
                holder["locked"], choice, named(holder["result"]),
                named(holder["choices"].get("start"))]
            if holder["files"]:
                assert steps.arrays(key, slot)["n"] == holder["result"]["n"]
    return out


def actions(seed, count):
    rng = random.Random(seed)
    slots = ("scan", "mask", "atlas", "align", "t2a") + AFTER_ALIGN
    kinds = (["choose"] * 3 + ["start"] * 4 + ["finish"] * 4 + ["lock"] * 5 + ["reset", "cancel", "reopen", "pass"])
    for n in range(count):
        kind, scan = rng.choice(kinds), rng.choice(SCANS)
        step = rng.choice(STEPS if kind in ("lock", "reset") else slots)
        yield (kind, scan, step, n, rng.choice((0, 1, None)), rng.random() < 0.3,
               rng.choice(("automatic", "by hand")), rng.choice((None, "A", "B")),
               rng.random() < 0.5)


def play(order, folder, seen=None):
    """Apply the actions; AssertionError at the first difference from :class:`Expect`."""
    steps, keys = opened(folder)
    want, run = Expect(), None
    try:
        for kind, scan, step, n, value, look, how, origin, shared in order:
            key = keys[SCANS.index(scan)]
            # most actions take the open step, so that the later steps are reached
            if n % 4 and kind in ("choose", "start", "lock"):
                step = want.first_open(scan) or step
                if step == "align" and kind != "lock" and value != 0:
                    step = "t2a"
            if n % 2 and kind == "reset" and want.first_open(scan) is None:
                step = "rest" if want.locked(scan, "rest") else "glm"  # few orders reach step 4
            ok = True
            if kind == "choose":
                if step == "scan":
                    value = "task" if (n % 2 if value is None else value) else "rest"
                ok = want.choose(scan, step, value)
                why = steps.choose(key, step, CHOICE.get(step, "value"), value)
                assert (not why) == ok, "%s %s %s: %r" % (kind, scan, step, why)
            elif kind == "start":
                ok = want.start(scan, step)
                found, why = steps.start(key, step)
                assert (not why) == ok, "%s %s %s: %r" % (kind, scan, step, why)
                run = found or run
            elif kind == "finish" and want.run is not None:
                result = {"n": n, "how": how}
                if want.run[1] == "t2a" and origin is not None:
                    result["from"] = origin
                want.finish(result, look)
                if "from" in result:
                    result = dict(result, **{"from": keys[SCANS.index(result["from"])]})
                assert steps.finish(run, result, {"n": np.array(n)}, look=look) == ""
            elif kind == "cancel" and want.run is not None:
                want.run = None
                steps.cancel(run)
            elif kind == "lock":
                ok = want.lock(scan, step)
                why = steps.lock(key, step)
                assert (not why) == ok, "%s %s %s: %r" % (kind, scan, step, why)
            elif kind == "pass":
                ok = want.pass_over(scan)
                assert (not steps.pass_over(key)) == ok
            elif kind == "reset":
                ok = want.reset(scan, step, shared)
                why = steps.reset(key, step, shared)
                assert (not why) == ok, "%s %s %s: %r" % (kind, scan, step, why)
            elif kind == "reopen":
                before = shown(steps, keys)
                steps.close()
                steps, keys = opened(folder)
                want.run = None
                assert not steps.lines, steps.lines
                assert shown(steps, keys) == before
            if seen is not None and ok and kind == "reset":
                seen.add((kind, step))
                seen.add((kind, step, shared))
            assert shown(steps, keys) == want.at
            for name, k in zip(SCANS, keys):
                first = want.first_open(name)
                assert steps.open_step(k) == first
                for one in STEPS:
                    expected = LOCKED if want.locked(name, one) else OPEN if one == first else CLOSED
                    assert steps.status(k, one) == expected
                    if seen is not None and expected == LOCKED:
                        seen.add((LOCKED, one))
            results = list(Path(folder).rglob("*.npz"))
            assert len(results) == sum(1 for h in want.at.values() if h[2] is not None)
    finally:
        steps.close()


def fails(order):
    folder = tempfile.mkdtemp()
    try:
        play(order, folder)
    except AssertionError as exc:
        return str(exc) or "differs"
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return ""


def shortest(order):
    """Drop actions while the order still fails."""
    size = max(len(order) // 2, 1)
    while size:
        start = 0
        while start < len(order):
            trial = order[:start] + order[start + size:]
            if fails(trial):
                order = trial
            else:
                start += size
        size //= 2
    return order


def test_random_orders_of_all_actions(tmp_path):
    count = int(os.environ.get("BRKRAW_FMRI_ACTIONS", "300"))
    seed = int(os.environ.get("BRKRAW_FMRI_SEED", "2"))
    seen = set()
    reached = {(kind, step) for kind in (LOCKED, "reset") for step in STEPS} | {
        ("reset", "align", False), ("reset", "align", True)}
    for number in range(12):  # orders until every step was locked and reset
        order = list(actions(seed + number, count))
        try:
            play(order, tmp_path / str(number), seen)
        except AssertionError:
            small = shortest(order)
            pytest.fail("%s\n%s" % (fails(small), "\n".join(map(repr, small))))
        if reached <= seen:
            break
    assert reached <= seen, reached - seen


# -- failures -----------------------------------------------------------------------

def run(steps, key, slot, result=None, look=False):
    made, why = steps.start(key, slot)
    assert why == ""
    assert steps.finish(made, result or {"n": 1}, {"n": np.array(1)}, look=look) == ""


def done(folder, atlas=None):
    """Every step of scan A locked."""
    steps, (a, b) = opened(folder)
    assert steps.lock(a, "scan") == ""
    run(steps, a, "mask")
    assert steps.choose(a, "atlas", "atlas", atlas) == ""
    assert steps.lock(a, "atlas") == ""
    if atlas:
        run(steps, a, "t2a")
    assert steps.lock(a, "align") == ""
    run(steps, a, "preprocess")
    return steps, a, b


def manifests(folder):
    return {p.name: p.read_bytes() for p in Path(folder).glob("*.json")}


def test_a_kill_while_the_manifest_is_written_leaves_the_former_one(tmp_path, monkeypatch):
    steps, a, _ = done(tmp_path)
    before, files = manifests(tmp_path), sorted(tmp_path.rglob("*.npz"))

    def killed(fd):
        raise KeyboardInterrupt

    monkeypatch.setattr(session_module.os, "fsync", killed)
    with pytest.raises(KeyboardInterrupt):
        steps.reset(a, "mask")
    monkeypatch.undo()
    assert manifests(tmp_path) == before and sorted(tmp_path.rglob("*.npz")) == files
    window_lock._HELD.clear()  # the program is gone
    again, (a, _) = opened(tmp_path)
    assert again.open_step(a) == "rest" and not again.lines
    again.close()


def test_a_full_disk_keeps_the_former_manifest_and_its_files(tmp_path, monkeypatch):
    steps, a, _ = done(tmp_path)
    before, files = manifests(tmp_path), sorted(tmp_path.rglob("*.npz"))

    def full(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_module.os, "fsync", full)
    assert steps.reset(a, "preprocess") == ""
    assert "No space left" in steps.lines[-1]
    assert manifests(tmp_path) == before and sorted(tmp_path.rglob("*.npz")) == files
    monkeypatch.undo()
    steps.close()


@pytest.mark.parametrize("how", ["missing", "changed"])
def test_a_result_file_that_is_not_as_it_was_opens_its_step(tmp_path, how):
    steps, a, _ = done(tmp_path)
    path = tmp_path / steps.get(a, "mask")["files"][0]["path"]
    steps.close()
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(b"other")
    again, (a, _) = opened(tmp_path)
    assert again.open_step(a) == "mask" and str(path) in again.lines[0]
    assert again.get(a, "preprocess")["result"] is None
    again.close()


def test_a_changed_file_of_the_user_or_scan_opens_its_step(tmp_path):
    given = tmp_path / "mask.nii"
    given.write_bytes(b"one")
    folder = tmp_path / "cache"
    steps, (a, _) = opened(folder)
    steps.lock(a, "scan")
    assert steps.choose(a, "mask", "value", "file", given=given) == ""
    run(steps, a, "mask")
    steps.close()
    given.write_bytes(b"two")
    again, (a, _) = opened(folder)
    assert again.open_step(a) == "mask" and str(given) in again.lines[0]
    assert given.read_bytes() == b"two"
    again.close()
    other, (a, _) = opened(folder, fingerprint="other data")
    assert other.open_step(a) == "scan" and "the data of A" in " ".join(other.lines)
    other.close()


@pytest.mark.parametrize("text", ["{not json", json.dumps(
    {"kind": "brkraw-fmri-session", "version": 99})])
def test_a_damaged_or_newer_manifest_is_not_overwritten(tmp_path, text):
    steps, a, _ = done(tmp_path)
    steps.close()
    path = tmp_path / ("session-%s.json" % a)
    path.write_text(text)
    again, (a, _) = opened(tmp_path)
    assert again.open_step(a) == "scan" and "A starts empty" in again.lines[0]
    assert again.lock(a, "scan") == ""
    assert path.read_text() == text
    assert again.clear(a) == "" and json.loads(path.read_text())["version"] == 1
    again.close()


def test_a_second_window_only_looks_and_a_dead_lock_is_taken_over(tmp_path):
    steps, a, _ = done(tmp_path)
    second, (a2, _) = opened(tmp_path)
    assert second.read_only and "another window" in second.lines[0]
    before = manifests(tmp_path)
    assert second.reset(a2, "mask") and second.clear() and second.choose(a2, "scan", "value", 1)
    second.close()
    assert manifests(tmp_path) == before
    window_lock._HELD.clear()  # the first one died
    third, _ = opened(tmp_path)
    assert not third.read_only
    third.close()


def test_the_question_of_a_reset_names_the_other_scans(tmp_path):
    steps, a, b = done(tmp_path, atlas="x")
    assert steps.lock(b, "scan") == ""
    assert steps.lock(b, "align") == ""
    run(steps, b, "preprocess")
    assert not any(" of A" in line for line in steps.lost(b, "align"))  # "This scan"
    lost = "\n".join(steps.lost(b, "align", shared_too=True))
    assert "2  Preprocess of A: removed" in lost and "1c  Alignment of A: open again" in lost
    before = manifests(tmp_path)
    steps.lost(b, "mask")
    assert manifests(tmp_path) == before  # asking, and Cancel, change nothing
    steps.close()


def test_the_glm_is_a_step_of_a_task_only(tmp_path):
    steps, a, b = done(tmp_path)
    assert steps.status(a, "glm") == CLOSED
    assert "Task mode" in steps.start(a, "glm")[1]
    assert steps.reset(a, "scan") == "" and steps.choose(a, "scan", "mode", "task") == ""
    for step in ("scan", "align"):
        assert steps.lock(a, step) == ""
    assert steps.closed_line(a, "glm") == "First: 2  Preprocess."
    run(steps, a, "preprocess")
    assert steps.open_step(a) == "glm" and steps.lock(a, "glm") == "4  GLM has no result yet."
    run(steps, a, "glm")
    assert steps.status(a, "glm") == LOCKED and "is locked" in steps.choose(a, "glm", "p", 0.01)
    assert steps.lost(a, "glm") == ["4  GLM of A: removed"]
    for step in ("scan", "mask", "atlas", "align", "preprocess"):
        assert "4  GLM of A: removed" in steps.lost(a, step), step
        assert not any("GLM of B" in line for line in steps.lost(a, step))
    assert steps.reset(a, "glm") == "" and steps.holds(a, "preprocess")
    assert steps.open_step(a) == "glm" and not steps.holds(a, "glm")
    steps.close()


def test_the_connectivity_is_a_step_of_a_resting_scan_only(tmp_path):
    """K2: the same gate, record and reset as the GLM."""
    steps, a, b = done(tmp_path)
    assert steps.open_step(a) == "rest" and steps.lock(a, "rest") == "4  Connectivity has no result yet."
    assert steps.closed_line(b, "rest") == "First: Scan & events."
    assert steps.choose(a, "rest", "signal", "out") == ""
    run(steps, a, "rest")
    assert steps.open_step(a) is None and steps.status(a, "rest") == LOCKED
    assert "4  Connectivity is locked" in steps.choose(a, "rest", "signal", "keep")
    assert "is locked" in steps.start(a, "rest")[1]
    assert steps.lost(a, "rest") == ["4  Connectivity of A: removed"]
    for step in ("scan", "mask", "atlas", "align", "preprocess"):
        assert "4  Connectivity of A: removed" in steps.lost(a, step), step
        assert not any("of B" in line for line in steps.lost(a, step))
    assert steps.reset(a, "rest") == "" and steps.holds(a, "preprocess")
    assert steps.open_step(a) == "rest" and not steps.holds(a, "rest")
    assert steps.get(a, "rest")["choices"] == {"signal": "out"}  # what was chosen stays
    run(steps, a, "rest")
    assert steps.reset(a, "scan") == "" and not steps.holds(a, "rest")
    assert steps.choose(a, "scan", "mode", "task") == ""
    for step in ("scan", "align"):
        assert steps.lock(a, step) == ""
    run(steps, a, "preprocess")
    assert steps.open_step(a) == "glm" and "Resting state mode" in steps.start(a, "rest")[1]
    steps.close()


def test_clear_removes_only_listed_files_of_the_cache(tmp_path):
    steps, a, _ = done(tmp_path)
    mine = tmp_path / a / "mine.txt"
    mine.write_text("saved by hand")
    size = steps.cache_size(a)
    assert size > 0 and steps.cache_size() > size
    assert steps.clear(a) == ""
    assert steps.open_step(a) == "scan" and steps.get(a, "mask")["locked"] and mine.exists()
    assert steps.clear() == ""
    assert not steps.get(a, "mask")["locked"] and not list(tmp_path.rglob("*.npz"))
    assert mine.exists()
    steps.close()
