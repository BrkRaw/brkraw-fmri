"""The window without Tk on the made scans of scan_like: a mouse and a rat study in turn.

Both studies have the scans 5 (task) and 8 (rest). Their voxels are uneven, their grids oblique, the
first four volumes are startup volumes, and the data are integers with a slope that the viewer gives
in a lazy form. Here the files also hold the voxels in another order than the viewer shows them.
What reaches steps.preprocess is compared with a call made by hand from the known truth.
"""
import itertools
import os
from dataclasses import replace
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest
import scan_like
from scan_like import LEFT_OUT
from test_window_lock import LOCKED
from test_window_model import FakeApp, FakeLoader, visu
from test_window_steps import SPACES, StepsAPI, WorldLayers, flat, go, kept_of

from brkraw_fmri import niseg, paradigm, resample, steps, study_mask, templates, window_model
from brkraw_fmri.window_model import FmriModel

ANATOMY = 3  # the number of the anatomical scan that is added to both studies
FLIPS = {"mouse": (False, True, True), "rat": (True, False, False)}  # the voxel order in the file
#: the numbers of the regions in the atlas file: as large as those of the Allen atlas
NUMBERS = {11: 11, 12: 182305713, 37: 614454277}


def moved(x, y, z, about_z=0.0, about_x=0.0):
    return scan_like.rigid((x, y, z, about_x, 0.0, about_z))


#: scan world -> world of the anatomy, and world of the template -> world of the scan
TO_ANATOMY = {"mouse": moved(0.9, -0.6, 0.5, 0.05), "rat": moved(-1.4, 1.1, 0.8, -0.04, 0.05)}
FROM_TEMPLATE = {"mouse": moved(3.0, -2.0, 1.0, 0.06), "rat": moved(-4.0, 3.0, 2.0, 0.0, 0.08)}


def flipped(data, affine, flips):
    """The same image with its voxels in another order."""
    index = np.eye(4)
    for axis, flip in enumerate(flips):
        if flip:
            index[axis, axis], index[axis, 3] = -1.0, data.shape[axis] - 1
    return data[tuple(slice(None, None, -1 if f else 1) for f in flips)], affine @ index


def turned(data, affine, space):
    """An image as the viewer shows it: in RAS voxel order of its space; no value is changed."""
    affine = SPACES[space] @ affine
    way = nib.orientations.io_orientation(affine)
    return (nib.orientations.apply_orientation(data, way),
            affine @ nib.orientations.inv_ornt_aff(way, data.shape))


def dice(a, b):
    return 2.0 * np.logical_and(a, b).sum() / (np.sum(a > 0) + np.sum(b > 0))


class Scaled:
    """What the viewer gives after a full load: integers on disk that are scaled when they are read."""

    dtype, ndim = np.dtype(np.float32), 4

    def __init__(self, stored, slope, inter):
        self.stored, self.shape = stored, stored.shape
        self.slope, self.inter = np.float32(slope), np.float32(inter)

    def __getitem__(self, at):
        return self.stored[at].astype(np.float32) * self.slope + self.inter

    def __array__(self, dtype=None, copy=None):
        return self[...] if dtype is None else self[...].astype(dtype)


class World:
    """Both studies as brkraw, the viewer, niseg and the template library give them."""

    def __init__(self, folder, small):
        self.folder = folder
        self.written = scan_like.two_studies(folder, small=True) if small else {
            "mouse": scan_like.write_study(folder / "mouse", scans=((8, "rest"),))}
        self.images, self.brains, self.upright = {}, [], []
        for species, study in self.written.items():
            for number, one in study.items():
                self.images[species, number] = flipped(one.scan.stored, one.scan.affine,
                                                       FLIPS[species])
            made = study[8].scan
            self._add_anatomy(species, made)
            self.brains.append((made.mask, made.affine, made.truth.baseline))
            self._write_atlas(species, made)

    def _add_anatomy(self, species, made):
        """An image of the same head that lies elsewhere, on a finer grid of its own."""
        size = np.array(made.mask.shape) * made.voxel
        voxel = np.array(made.voxel) * (0.7, 0.8, 0.6)
        shape = tuple(int(n) for n in np.ceil(size / voxel * 1.1))
        affine = made.affine @ np.diag(list(voxel / made.voxel) + [1.0])
        # the same middle as the scan
        affine[:3, 3] = (made.affine[:3, 3] + made.affine[:3, :3] @ (size / made.voxel - 1) / 2.0
                         - affine[:3, :3] @ ((np.array(shape) - 1) / 2.0))
        there = TO_ANATOMY[species] @ affine
        image = resample.sample(made.truth.baseline, made.affine, shape, affine, fill=0.0).data
        mask = study_mask.scan_mask(made.mask, made.affine, shape, affine)[0]
        self.brains.append((mask > 0, there, image))
        self.images[species, ANATOMY] = flipped(image.astype(np.float32), there, FLIPS[species])

    def _write_atlas(self, species, made):
        place = np.linalg.inv(FROM_TEMPLATE[species]) @ made.affine
        nib.save(nib.Nifti1Image(made.labels, place), self.file(species, "template_labels.nii"))
        nib.save(nib.Nifti1Image(made.mask.astype(np.uint8), place),
                 self.file(species, "template_mask.nii"))
        large = np.zeros(made.labels.shape, np.int32)
        for number, name in NUMBERS.items():
            large[made.labels == number] = name
        nib.save(nib.Nifti1Image(large, made.affine), self.file(species, "atlas.nii"))
        with open(self.file(species, "atlas.tsv"), "w") as fh:
            fh.write("index\tname\n" + "".join(
                "%d\t%s\n" % (NUMBERS[n], made.names[n]) for n in NUMBERS))
        np.savetxt(self.file(species, "motion.txt"), self.written[species][8].scan.motion)

    def file(self, species, name):
        return os.path.join(str(self.folder), species, name)

    def study(self, species):
        return os.path.join(str(self.folder), species)

    # -- the four programs ----------------------------------------------------

    def load(self, path):
        species = os.path.basename(str(path))
        scans = {ANATOMY: visu(slices=9, protocol="RARE", uid="same")}
        for number, one in self.written[species].items():
            scans[number] = visu(slices=one.scan.stored.shape[2], cycles=one.scan.volumes,
                                 protocol="EPI %s" % one.scan.mode, uid="same%d" % number)
        loader = FakeLoader(scans)
        for number, scan in loader.avail.items():
            scan.avail[1].file_visu_pars["VisuSubjectType"] = "Quadruped"
            data, affine = self.images[species, number]
            if number != ANATOMY:
                made = self.written[species][number].scan
                order = [int(n) for n in made.slice_order]
                if FLIPS[species][2]:
                    order = [data.shape[2] - 1 - n for n in order]
                scan.file_acqp = {"ACQ_obj_order": order}
                data = Scaled(data, made.slope, made.inter)

            def read(reco_id, frames=None, data=data):
                if data.ndim == 3:
                    if frames is not None:
                        raise ValueError("no frame axis")
                    return data
                return data[...] if frames is None else data[..., 0:1]

            scan.get_dataobj = read
            scan.get_affine = (lambda reco_id, space=None, affine=affine:
                               SPACES[space or "subject_ras"] @ affine)
        return loader

    def predict(self, image, affine, *, model, **_more):
        """The brain where it is in the image; the image must be that of the head it lies in.

        niseg looks at the voxels alone, never at the affine: an image must come in RAS order.
        """
        upright, at = turned(image, affine, "subject_ras")
        for mask, place, look in self.brains:
            if mask.shape == upright.shape and np.allclose(place, at, atol=1e-6):
                r = float(np.corrcoef(np.ravel(look), np.ravel(upright))[0, 1])
                assert r > 0.95, "the image does not lie as its affine says: r %.2f" % r
                self.upright.append(np.allclose(affine, at, atol=1e-6))
                return turned(mask.astype(np.uint8), at, "subject_ras")[0][tuple(
                    slice(None, None, -1 if affine[a, a] < 0 else 1) for a in range(3))] > 0, {
                        "model": model}
        raise AssertionError("an image on an unknown grid: %s\n%s" % (image.shape, affine))

    def chosen(self, name, species=None, version=None, atlas=None, root=None):
        made = self.written[species][8].scan
        return SimpleNamespace(
            label_path=self.file(species, "template_labels.nii"),
            mask_path=self.file(species, "template_mask.nii"),
            labels=[templates.Region(n, text, None, None) for n, text in made.names.items()])


class MadeAPI(StepsAPI):
    """A viewer over the world, with NIfTI files too."""

    def __init__(self, world, species, scan):
        super().__init__(world.study(species), scan)
        self.world, self.kept, self.layers = world, {}, WorldLayers(self)

    def made(self):
        """The made scan that is shown, None for the anatomy."""
        if self.external is not None:
            return next(one.scan for study in self.world.written.values() for one in study.values()
                        if str(one.image) == self.external)
        study = self.world.written[os.path.basename(self.path)]
        return study[self.scan].scan if self.scan in study else None

    @property
    def repetition_time(self):
        if self.derived_name is not None:
            return self.derived_tr
        if self.external is not None:
            return float(nib.load(self.external).header.get_zooms()[3])
        made = self.made()
        return 2.5 if made is None else made.tr

    def raw(self):
        if self.external is not None:
            image = nib.load(self.external)
            return np.asarray(image.dataobj, dtype=np.float32), image.affine
        data, affine = self.world.images[os.path.basename(self.path), self.scan]
        made = self.made()
        return data if made is None else Scaled(data, made.slope, made.inter), affine

    def first(self):
        name = self.external, self.path, self.scan, self.view.space
        if name not in self.kept:
            data, affine = self.raw()
            first = data[..., 0] if data.ndim == 4 else data
            self.kept[name] = turned(np.asarray(first, np.float32), affine, self.view.space)
        return self.kept[name]

    def get_series(self):
        data, affine = self.raw()
        if not isinstance(data, Scaled):
            return turned(data, affine, self.view.space)
        shown, affine = turned(data.stored, affine, self.view.space)
        return Scaled(shown, data.slope, data.inter), affine


class Bench:
    """One model on the world, with all calls of steps.preprocess it makes."""

    def __init__(self, monkeypatch, folder, small):
        import brkraw

        self.world, self.calls = World(folder, small), []
        world, real = self.world, steps.preprocess
        real_files = steps.preprocess_files
        monkeypatch.setattr(brkraw, "load", world.load)
        monkeypatch.setattr(window_model, "_cache_root", lambda: str(folder / "cache"))
        monkeypatch.setattr(niseg, "available", lambda: (True, ""))
        monkeypatch.setattr(niseg, "models", lambda: [("unet/r1", "unet", "", "brains")])
        monkeypatch.setattr(niseg, "predict", world.predict)
        monkeypatch.setattr(templates, "available", lambda: True)
        monkeypatch.setattr(templates, "choices", lambda species=None, root=None: [
            templates.Entry(s, "made", "1", ("regions",), True, "%s  made  1" % s)
            for s in world.written])
        monkeypatch.setattr(templates, "chosen", world.chosen)

        def spy(source, affine, settings, folder, **more):
            out = real_files(source, affine, settings, folder, **more)
            self.calls.append((np.asarray(source), np.array(affine), settings, more, out))
            return out

        self.real = real
        monkeypatch.setattr(steps, "preprocess_files", spy)
        self.api = MadeAPI(world, "mouse", 5 if small else 8)
        self.model = FmriModel(FakeApp(self.api))
        self.model.attach()
        self.model.wait()
        self.model.load_sources()
        self.model.wait()

    def do(self, call, *args):
        """One action as a person does it, with its work."""
        model = self.model
        model.message1 = model.message2 = model.status = ""
        said = call(*args)
        model.wait()
        assert not said, (call.__name__, args, said)
        for line in (model.message1, model.message2, model.status):
            assert not any(t in line for t in ("not ", "No ", "cannot", "failed")), (
                call.__name__, args, line)

    # -- what is seen ---------------------------------------------------------

    def layer(self, name):
        """A layer on the shown scan, in the voxel order of the made scan."""
        (found,) = self.api.layers.named(name)
        made = self.api.made()
        affine = np.linalg.inv(SPACES[self.api.view.space]) @ self.api.layers.get_image()[1]
        data, affine = turned(found["data"], affine, "subject_ras")
        assert np.allclose(affine, made.affine, atol=1e-6)
        return data, found

    def look(self, atlas="", least=0.9):
        """Mask and atlas lie on the brain and the regions of the shown scan, left on the left."""
        made = self.api.made()
        mask = self.layer("Brain mask")[0]
        assert dice(mask, made.mask) >= least, dice(mask, made.mask)
        if not atlas:
            assert not self.api.layers.named("Atlas")
            return
        labels, layer = self.layer("Atlas")
        x = {}
        for number, name in made.names.items():
            here = NUMBERS[number] if atlas == "file" else number
            assert layer["names"].get(here) == name, layer["names"]
            found, truth = labels == here, made.labels == number
            assert dice(found, truth) >= least - 0.1, (name, dice(found, truth))
            x[name] = float((np.argwhere(found) @ made.affine[0, :3]).mean())
        assert x["cortex_left"] < x["thalamus"] < x["cortex_right"]
        if atlas == "file":
            assert set(np.unique(labels)) == {0} | set(NUMBERS.values())

    def by_hand(self, what, goal):
        """Move by hand until the whole way is ``goal`` (a matrix in subject_ras)."""
        model, key = self.model, self.model.key
        self.do(model.by_hand, what)
        assert model.hand is not None
        turn = SPACES[self.api.view.space]
        self.api.registration.finish(
            True, turn @ goal @ np.linalg.inv(model.hand["start"]) @ np.linalg.inv(turn))
        found = model._loaded.t2a if what == "atlas" else model._loaded.s2a[key]
        assert np.allclose(found["matrix"], goal) and found["how"] == "by hand"

    def ran(self, wanted, mask, params=None, cycle=None):
        """What the last run was called with is what a call by hand gets, and so is its result."""
        made = self.api.made()
        given, place, settings, more, result = self.calls[-1]
        data, affine = turned(given, place, "subject_ras")
        assert np.allclose(affine, made.affine, atol=1e-9)
        # the file of the scan has the number form of the cache (B8)
        limit = 2e-4 * float(np.mean(made.data()[made.mask]))
        assert np.allclose(data, made.data(), rtol=0, atol=limit)
        shown = settings.as_dict()
        if wanted.slice_times is not None:  # in the voxel order of the made scan
            axis = shown["slice_axis"]
            times = np.zeros(given.shape[:3])
            times += np.reshape(shown["slice_times"], [-1 if a == axis else 1 for a in range(3)])
            times = turned(times, place, "subject_ras")[0]
            assert np.allclose(times, wanted.slice_times, atol=1e-9)
            shown["slice_times"], shown["slice_axis"] = list(wanted.slice_times), 2
        assert shown == wanted.as_dict()
        assert more["cycle"] == cycle
        if mask is None:
            assert more["mask"] is None
        else:
            placed = turned(more["mask"], place, "subject_ras")[0]
            assert np.array_equal(placed > 0, mask), dice(placed, mask)
        if params is None:
            assert more["motion_params"] is None
        else:
            assert np.allclose(more["motion_params"], params, atol=1e-12)
        from brkraw_fmri.window_model_rest import kept_result

        files = self.model.session.step("preprocess")["files"]
        found = kept_result(files[0])
        kept, meta = found.shown(), found.meta
        kept, affine = turned(np.asarray(kept), np.array(meta["affine"]), "subject_ras")
        by_hand = self.real(made.data(), made.affine, wanted, mask=mask, motion_params=params,
                            cycle=cycle)
        by_hand = by_hand.series if made.mode == "task" else by_hand.cleaned
        assert np.allclose(affine, made.affine) and meta["tr"] == pytest.approx(made.tr, rel=1e-6)
        assert kept.shape[3] == made.volumes - LEFT_OUT
        assert np.nanmax(np.abs(kept - by_hand)) <= 2e-3 * np.nanmax(np.abs(by_hand))


    def glm(self):
        """Step 4 on the shown scan: the planted answers are at their place, with their size."""
        model, api, made = self.model, self.api, self.api.made()
        self.do(model.run_glm)
        kept = model.glm_result()
        assert kept is not None and not model.can_change("glm"), model.message4
        used = turned(kept.result.mask.astype(np.uint8), kept.affine, "subject_ras")[0] > 0
        assert np.array_equal(used, made.mask) if kept.masked else dice(used, made.mask) > 0.9
        for name, region, side in (("a", "cortex_left", -1), ("b", "cortex_right", 1)):
            truth = made.labels == next(n for n, text in made.names.items() if text == region)
            model.set_glm_view("compare", "%s > rest" % name)
            found = np.isfinite(self.layer("GLM z: %s > rest" % name)[0])
            assert dice(found, truth) > 0.8, (name, dice(found, truth))
            model.show_cluster(0)
            way = np.linalg.inv(made.affine) @ np.linalg.inv(SPACES[api.view.space])
            at = way @ api.layers.get_image()[1] @ np.append(api.view.crosshair, 1.0)
            at = tuple(int(n) for n in np.rint(at[:3]))
            assert truth[at], (name, at)
            x = (np.argwhere(found) @ made.affine[0, :3] + made.affine[0, 3]).mean()
            middle = (np.argwhere(made.mask) @ made.affine[0, :3] + made.affine[0, 3]).mean()
            assert np.sign(x - middle) == side, name
            model.set_glm_view("map", "percent")
            effect = self.layer("GLM %% change: %s > rest" % name)[0]
            assert np.nanmean(effect[truth]) == pytest.approx(2.0, abs=0.5), name
            model.set_glm_view("map", "z")


def cycle_of(made):
    onsets = {}
    for event in made.events:
        onsets.setdefault(event["trial_type"], []).append(event["onset"])
    return max(float(np.median(np.diff(v))) for v in onsets.values())


def settings_of(made, **fields):
    """The settings of a run, written by hand from the design: the defaults and what is chosen."""
    out = steps.PreprocessSettings(made.mode, made.tr, leave_out=LEFT_OUT, **(
        dict(filter_kind="high", low=1.0 / max(128.0, 2.0 * cycle_of(made)))
        if made.mode == "task" else dict(filter_kind="band", low=0.01, high=0.1)))
    return replace(out, **fields)


def placed(master, affine, made, way=None):
    return steps.place_mask(master, affine, made.mask.shape, made.affine, scan_to_anatomy=way).mask


@pytest.fixture
def bench(monkeypatch, tmp_path):
    made = Bench(monkeypatch, tmp_path, True)
    yield made
    made.model.close()


def walk(bench, species):
    """All steps of one study, twice; a stop after each, where the other study takes its turn."""
    world, api, model, do = bench.world, bench.api, bench.model, bench.do
    task, rest = (world.written[species][n].scan for n in (5, 8))
    spaces = itertools.cycle(("subject_ras", "scanner", "raw"))

    def turn_viewer():
        api.view.space = next(spaces)
        api.events.emit("viewer_ready")

    # the scan and its events
    assert model.session.value("tr") == task.tr and model.tr_field()[1] == "from the scan"
    do(model.set_mode, "task")
    do(model.set_left_out, "4", model.key)
    rows = paradigm.read_events(str(world.written[species][5].events))
    do(model.set_events, rows, model.key)
    assert [(e["onset"], e["duration"], e["trial_type"]) for e in model.events()] == [
        (e["onset"], e["duration"], e["trial_type"]) for e in task.events]
    yield
    do(model.continue_step, "scan")
    yield

    # 1a: the mask of the mean of this scan; the volume is judged by the species of the study
    do(model.set_species, species)
    yield
    do(model.make_mask, "niseg:unet/r1")
    master = model._loaded.master
    assert np.array_equal(master.mask, task.mask) and np.allclose(master.affine, task.affine)
    assert master.volume == pytest.approx(task.mask.sum() * np.prod(task.voxel))
    assert model._volume_doubt() == []
    bench.look()
    turn_viewer()
    bench.look()
    if model._loaded.steps.status(model.key, "mask") != LOCKED:
        do(model.continue_step, "mask")
    yield

    # 1b and 1c: an atlas from the library, laid on by the search
    do(model.choose_atlas, "tmpl:%s|made|1|regions" % species)
    yield
    do(model.auto_atlas)
    assert model.atlas_alignment()[0] == "green", model.step_one_text
    bench.look("template", 0.85)
    # ... and by hand exactly
    bench.by_hand("atlas", FROM_TEMPLATE[species])
    bench.look("template", 0.999)
    turn_viewer()
    yield
    bench.look("template", 0.999)
    do(model.continue_step, "align")
    yield

    # 2: the defaults of a task, with slice timing
    do(model.set_field, "slice_on", True)
    do(model.run_preprocess)
    bench.ran(settings_of(task, slice_times=tuple(task.slice_times)), task.mask,
              cycle=cycle_of(task))
    assert model.can_show()
    yield
    assert model.can_show()
    do(model.show_result)
    assert api.derived_tr == task.tr and api.shown[0].shape[3] == task.volumes - LEFT_OUT
    assert np.allclose(api.shown[1], api.first()[1], atol=1e-6)
    first, r = np.ravel(api.first()[0]), {}
    for flips in itertools.product((1, -1), repeat=3):
        image = api.shown[0][tuple(slice(None, None, f) for f in flips) + (0,)]
        r[flips] = np.corrcoef(np.ravel(image), first)[0, 1]
    assert max(r, key=r.get) == (1, 1, 1), "the shown result does not lie on its scan"
    do(model.close_result)
    bench.look("template", 0.999)
    if species == "mouse":
        if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
            do(model.continue_step, "preprocess")
        bench.glm()
        turn_viewer()
        assert len(api.layers.named("GLM z: b > rest")) == 1
        yield

    # the other scan of the study, at rest: the mask and the atlas are there
    api.look_at(8)
    assert model.session.value("tr") == rest.tr and model.left_out_text() == "0"
    do(model.set_mode, "rest")
    do(model.set_left_out, "4", model.key)
    do(model.continue_step, "scan")
    bench.look("template", 0.999)
    do(model.continue_step, "align")
    do(model.set_motion_file, world.file(species, "motion.txt"))
    do(model.set_field, "global_signal", True)
    do(model.set_field, "motion_on", True)
    do(model.set_field, "smooth_mm", "0.8")
    yield
    do(model.run_preprocess)
    bench.ran(settings_of(rest, smooth_mm=0.8, global_signal=True, regress_motion=6), rest.mask,
              params=rest.motion[LEFT_OUT:])
    yield

    # again from the mask, now on the anatomy, which lies elsewhere
    first = next(k for k, n in model._loaded.numbers.items() if n[0] == 5)
    do(model.reset, "mask")
    assert not api.layers.items and not model._loaded.results
    api.look_at(5)
    assert not model.can_show() and model.key == first
    do(model.set_anatomy, "scan:3:1")
    yield
    do(model.make_mask, "niseg:unet/r1")
    master = model._loaded.master
    way = TO_ANATOMY[species]
    assert dice(master.mask, placed_on(master, task, way)) > 0.9
    assert model._volume_doubt() == [], model.step_one_text
    if model._loaded.steps.status(model.key, "mask") != LOCKED:
        do(model.continue_step, "mask")
    do(model.choose_atlas, "file", world.file(species, "atlas.nii"),
       world.file(species, "atlas.tsv"))
    assert "fits scan 5" in model.message1
    yield
    turn_viewer()
    do(model.auto_scan)
    assert model.scan_alignment()[0] == "green", model.step_one_text
    found = model._s2a(model.key)["matrix"]
    apart = window_model.moved_mm(np.linalg.inv(way) @ found, task.mask.shape, task.affine)
    assert apart < 1.5 * max(task.voxel), apart
    bench.look("file", 0.85)
    yield
    bench.by_hand("scan", way)
    bench.look("file", 0.9)
    labels = bench.layer("Atlas")[0]  # it lies on its own scan: nothing is moved
    assert all(np.array_equal(labels == NUMBERS[n], task.labels == n) for n in NUMBERS)
    yield
    do(model.continue_step, "align")
    turn_viewer()
    do(model.run_preprocess)
    bench.ran(settings_of(task, slice_times=tuple(task.slice_times)),
              placed(master.mask, master.affine, task, way), cycle=cycle_of(task))
    yield
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        do(model.continue_step, "preprocess")
    do(model.reset, "preprocess")
    assert not model.can_show() and model.fields()["slice_on"]
    bench.look("file", 0.9)
    do(model.reset, "scan")
    assert model.left_out_text() == "4" and len(model.events()) == len(task.events)
    yield


def placed_on(master, made, way):
    """The true brain on the grid of the anatomy."""
    return steps.place_mask(made.mask, made.affine, master.mask.shape, master.affine,
                            scan_to_anatomy=np.linalg.inv(way)).mask


def test_two_studies_in_turn(bench):
    """Each study goes on where it was left, and nothing of the other one is in it."""
    api, model, order = bench.api, bench.model, ("mouse", "rat")
    walks, left = {s: walk(bench, s) for s in order}, {}
    for species in itertools.cycle(order):
        scan, before = left.get(species, (5, None))
        api.open_study(bench.world.study(species), scan)
        model.wait()
        if before is not None:
            assert kept_of(model) == before, species
        try:
            next(walks[species])
        except StopIteration:
            break
        left[species] = api.scan, kept_of(model)
    assert len(bench.calls) == 6
    assert all(bench.world.upright), "niseg got a brain that is upside down or mirrored"


def test_the_mouse_to_the_map_without_a_mask(bench):
    """From opening to the map with the defaults, passing over the mask and the atlas."""
    model, do = bench.model, bench.do
    do(model.set_mode, "task")
    do(model.set_left_out, "4", model.key)
    do(model.set_events, [dict(e) for e in bench.api.made().events], model.key)
    do(model.continue_step, "scan")
    do(model.pass_over)
    do(model.run_preprocess)
    if model._loaded.steps.status(model.key, "preprocess") != LOCKED:
        do(model.continue_step, "preprocess")
    bench.glm()


def test_a_brain_of_the_other_species_is_doubted(bench):
    """The mask of a mouse is none of a rat and the other way round, in the study it is in only."""
    api, model, world = bench.api, bench.model, bench.world
    for species, wrong in (("mouse", "rat"), ("rat", "mouse")):
        api.open_study(world.study(species), 5)
        model.wait()
        go(model, "mask")
        model.set_species(wrong)
        model.make_mask("file", str(world.written[species][5].mask))
        model.wait()
        assert model._loaded.master is not None, model.message1
        (text,) = model._volume_doubt()
        assert text.startswith("Mask: ") and "a %s brain has" % wrong in text.full
        assert model._loaded.steps.status(model.key, "mask") != LOCKED
    api.open_study(world.study("mouse"), 5)
    assert model.species == "rat"
    model.set_species("mouse")
    assert model._volume_doubt() == []
    api.open_study(world.study("rat"), 5)
    (text,) = model._volume_doubt()
    assert model.species == "mouse" and text.startswith("Mask: ")
    assert "a mouse brain has" in text.full and "The mask is probably wrong." in text.full


def test_the_files_of_two_studies_in_turn(bench):
    """The same scans as NIfTI files, each with its own mask file and events."""
    api, model, do = bench.api, bench.model, bench.do
    kept = {}
    for species in ("mouse", "rat"):
        one = bench.world.written[species][5]
        made = one.scan
        api.open_nifti(str(one.image))
        model.wait()
        assert model.tr_field()[1] == "from the scan"
        do(model.set_mode, "task")
        do(model.set_left_out, "4", model.key)
        do(model.set_events, paradigm.read_events(str(one.events)), model.key)
        do(model.continue_step, "scan")
        do(model.set_species, species)
        do(model.make_mask, "file", str(one.mask))
        do(model.choose_atlas, "file", str(one.labels))
        labels = bench.layer("Atlas")[0]
        assert np.array_equal(labels, made.labels)
        assert np.array_equal(bench.layer("Brain mask")[0] > 0, made.mask)
        do(model.continue_step, "align")
        do(model.set_order, "interleaved")
        do(model.run_preprocess)
        tr = float(np.float32(made.tr))
        times = tuple(np.asarray(made.slice_times) * (tr / made.tr))
        bench.ran(replace(settings_of(made, slice_times=times), tr=tr), made.mask,
                  cycle=cycle_of(made))
        kept[species] = kept_of(model)
    api.open_nifti(str(bench.world.written["mouse"][5].image))
    assert kept_of(model) == kept["mouse"]


def test_layers_and_a_mask_drawn_on_the_scan(bench):
    """A mask and an atlas painted in the viewer are taken as they lie there, in every space."""
    api, model, do = bench.api, bench.model, bench.do
    for species, space in (("mouse", "raw"), ("rat", "scanner"), ("mouse", "subject_ras")):
        made = bench.world.written[species][5].scan
        api.view.space = space
        api.open_study(bench.world.study(species), 5)
        model.wait()
        go(model, "mask")
        do(model.set_species, species)
        do(model.set_anatomy, "mean")
        shown = api.layers.get_image()[1]
        painted = {name: api.layers.add_overlay(
            turned(data, made.affine, space)[0], shown, name=name, kind="label")
            for name, data in (("a mask", made.mask.astype(np.uint8)), ("regions", made.labels))}
        do(model.make_mask, "layer:" + painted["a mask"])
        do(model.choose_atlas, "layer:" + painted["regions"])
        for name in painted.values():
            api.layers.remove_overlay(name)
        master = model._loaded.master
        assert np.array_equal(master.mask, made.mask) and np.allclose(master.affine, made.affine)
        assert np.array_equal(bench.layer("Atlas")[0], made.labels)
        assert np.array_equal(bench.layer("Brain mask")[0] > 0, made.mask)
        do(model.reset, "mask")
        # drawn on the scan and kept on the grid of the anatomy
        do(model.set_anatomy, "scan:3:1")
        do(model.make_mask, "file", str(bench.world.written[species][5].mask))
        master = model._loaded.master
        assert master.anat == "scan:3:1" and master.mask.shape != made.mask.shape
        assert np.array_equal(master.mask, steps.place_mask(
            made.mask, made.affine, master.mask.shape, master.affine).mask > 0)
        bench.look(least=0.85)


def test_preview_and_estimate_on_a_made_scan(bench):
    """The curve at the crosshair is that of the voxel, without the startup volumes."""
    api, model, do = bench.api, bench.model, bench.do
    for species, space in (("mouse", "scanner"), ("rat", "raw")):
        made = bench.world.written[species][8].scan
        api.view.space = space
        api.open_study(bench.world.study(species), 8)
        model.wait()
        do(model.set_left_out, "4", model.key)
        go(model, "preprocess")
        do(model.set_field, "smooth_mm", "0")
        model.results_open = True
        voxel = tuple(int(v) for v in np.argwhere(made.labels == 11)[0])
        index = np.linalg.inv(api.layers.get_image()[1]) @ SPACES[space] @ made.affine
        api.view.crosshair = tuple(int(round(v)) for v in (index @ (voxel + (1,)))[:3])
        do(model.preview)
        data = model.preview_data
        assert data is not None, model.preview_line
        assert np.allclose(data["before"], made.data()[voxel][LEFT_OUT:], atol=1e-3)
        at = made.tr / 2 if data["settings"]["mode"] == "task" else 0.0  # a volume at its middle
        assert np.allclose(data["time"], np.arange(made.volumes - LEFT_OUT) * made.tr + at)
        wanted = steps.preview(made.data(np.float64)[voxel][LEFT_OUT:], settings_of(
            made, leave_out=0, smooth_mm=0.0))
        assert np.allclose(data["after"], wanted.after, atol=1e-2)
        assert model.estimate()[0].endswith(" of %d" % (made.volumes - LEFT_OUT))


def test_the_large_form(monkeypatch, tmp_path):
    """One scan of the size and noise of a real one, with the search for the scan."""
    bench = Bench(monkeypatch, tmp_path, False)
    api, model, do = bench.api, bench.model, bench.do
    try:
        made = bench.world.written["mouse"][8].scan
        do(model.set_left_out, "4", model.key)
        do(model.continue_step, "scan")
        do(model.set_species, "mouse")
        do(model.set_anatomy, "scan:3:1")
        do(model.make_mask, "niseg:unet/r1")
        do(model.choose_atlas, "tmpl:mouse|made|1|regions")
        do(model.auto_scan)
        bench.by_hand("atlas", TO_ANATOMY["mouse"] @ FROM_TEMPLATE["mouse"])
        assert model.scan_alignment()[0] == model.atlas_alignment()[0] == "green"
        bench.look("template", 0.9)
        do(model.continue_step, "align")
        do(model.set_motion_file, bench.world.file("mouse", "motion.txt"))
        do(model.set_field, "slice_on", True)
        do(model.run_preprocess)
        master, way = model._loaded.master, model._s2a(model.key)["matrix"]
        bench.ran(settings_of(made, slice_times=tuple(made.slice_times)),
                  placed(master.mask, master.affine, made, way), params=made.motion[LEFT_OUT:])
        assert flat(way) != flat(np.eye(4))
    finally:
        model.close()
