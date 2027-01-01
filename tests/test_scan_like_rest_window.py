"""Step 4 (resting state) of the fMRI window on the made scans of scan_like, without Tk.

The user has the mouse and the rat study of :func:`scan_like.two_studies`. What the viewer shows is
compared with what was put into the scan and with :mod:`brkraw_fmri.rest` called by hand on the
scan as it is stored: uneven voxels, an oblique affine, startup volumes, a jump, and integers with a
slope. Voxels go between the scan and the viewer by their place in mm, by nibabel and numpy alone.
"""
import json
import threading

import nibabel as nib
import numpy as np
import pytest
import scan_like
from test_window_model import FakeAPI, FakeApp, FakeLoader, visu
from test_window_steps import Layers, go

from brkraw_fmri import analysis, rest, steps, window_model
from brkraw_fmri.window_model import FmriModel

LEFT, RIGHT, THIRD = "cortex_left", "cortex_right", "thalamus"
NUMBER = {name: number for number, name in scan_like.NAMES.items()}
EDGES = (1, 1, 2)  # of the voxels of every scan here, in units of the smallest
SPACES = {"subject_ras": np.eye(4), "scanner": np.diag([-1.0, 1.0, 1.0, 1.0]),
          "raw": np.diag([1.0, -1.0, -1.0, 1.0])}
KEPT, OUT = "keep", "out"


class ShownImage(Layers):
    def get_image(self, copy=True):
        return self.api.shown_image()


class Viewer(FakeAPI):
    """The viewer: a scan with its voxel axes turned to RAS in the chosen space."""

    def __init__(self, studies, path, scan_id):
        super().__init__(path, scan_id)
        self.studies, self.shown, self.underlay = studies, None, None
        self.images = {}
        self.layers = ShownImage(self)
        self.view.space, self.view.crosshair = "subject_ras", (0, 0, 0)

    @property
    def made(self):
        return self.studies[self.path][self.scan].scan

    @property
    def repetition_time(self):
        return self.made.tr

    def scan_identity(self):
        species = self.made.species
        return dict(super().scan_identity(), visu_uid="%s-%d" % (species, self.scan),
                    study_uid=species)

    def turned(self, data):
        world = SPACES[self.view.space] @ self.made.affine
        image = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(data), world))
        return np.asarray(image.dataobj), image.affine

    def shown_image(self):
        key = self.path, self.scan, self.view.space
        if key not in self.images:
            self.images[key] = self.turned(self.made.data()[..., 0])
        return self.images[key]

    def get_series(self):
        return self.turned(self.made.data())

    def shown_at(self, voxels):
        """Indices in the viewer of the ``voxels`` (3, k) of the scan as stored, by their place."""
        world = SPACES[self.view.space] @ self.made.affine
        at = np.linalg.inv(self.shown_image()[1]) @ world @ np.vstack(
            [voxels, np.ones(np.shape(voxels)[1])])
        return np.rint(at[:3]).astype(int)

    def point(self, voxel):
        """The user moves the crosshair to a voxel of the scan as stored."""
        self.view.crosshair = tuple(int(v) for v in self.shown_at(np.reshape(voxel, (3, 1)))[:, 0])
        self.events.emit("crosshair_changed")

    def turn(self, space):
        self.view.space = space
        self.events.emit("viewer_ready")

    def maps(self):
        return [v for v in self.layers.items.values()
                if v["name"].startswith(("Seed map", "ALFF", "fALFF", "ReHo"))]

    def map(self):
        """(name, values on the grid of the scan as stored) of the one map in the viewer."""
        (layer,) = self.maps()
        shape = self.made.mask.shape
        x, y, z = self.shown_at(np.indices(shape).reshape(3, -1))
        return layer["name"], layer["data"][x, y, z].reshape(shape)


@pytest.fixture
def user(monkeypatch, tmp_path):
    """``user(small, species, scan)`` -> (model, viewer, folder of each species)."""
    import brkraw

    models = []

    def begin(small=True, species="mouse", scan=8):
        written = (scan_like.two_studies(tmp_path, small=True) if small else {
            species: scan_like.write_study(tmp_path / species, species, scans=((scan, "rest"),))})
        folders = {name: str(tmp_path / name) for name in written}
        studies = {folders[name]: scans for name, scans in written.items()}

        def load(path):
            scans = studies[str(path)]
            loader = FakeLoader({n: visu(slices=w.scan.mask.shape[2], cycles=w.scan.volumes,
                                         protocol="EPI %s" % w.scan.mode,
                                         uid="%s-%d" % (w.scan.species, n))
                                 for n, w in scans.items()})
            for n, w in scans.items():
                loader.avail[n].get_dataobj = lambda reco_id, w=w: w.scan.data()
                loader.avail[n].get_affine = (
                    lambda reco_id, space="subject_ras", w=w: SPACES[space] @ w.scan.affine)
                loader.avail[n].file_acqp = {"ACQ_obj_order": list(w.scan.slice_order)}
            return loader

        monkeypatch.setattr(brkraw, "load", load)
        monkeypatch.setattr(window_model, "_cache_root", lambda: str(tmp_path / "cache"))
        viewer = Viewer(studies, folders[species], scan)
        model = FmriModel(FakeApp(viewer))
        models.append(model)
        model.attach()
        model.wait()
        return model, viewer, folders

    yield begin
    for model in models:
        model.close()


def prepare(model, viewer, mask=True, atlas=True, table=True, **fields):
    """Scan, step 1 and step 2, as the user does them; then step 4 is open."""
    go(model, "scan")
    model.set_mode("rest")
    assert model.set_left_out(str(viewer.made.left_out), model.key) == ""
    files = viewer.studies[viewer.path][viewer.scan]
    if mask:
        go(model, "mask")
        model.make_mask("file", str(files.mask))
        model.wait()
        assert model._loaded.master is not None, model.message1
    if atlas:
        names = files.labels.with_suffix(".json")
        go(model, "atlas")
        names.write_text(json.dumps({str(k): v for k, v in viewer.made.names.items()}))
        model.choose_atlas("file", str(files.labels), str(names) if table else None)
        model.wait()
        assert model.atlas() is not None, model.message1
    go(model, "preprocess")
    for name, value in fields.items():
        assert model.set_field(name, value) == "", name
    model.run_preprocess()
    model.wait(60)
    assert model.can_show(), model.message2
    go(model, "rest")
    assert model.rest_missing() == "" and model.can_change("rest")


def settle(model):
    """The poll of the window, without its pause."""
    for _ in range(50):
        if not model._rest_due and model._rest_job is None:
            return
        model._rest_time = 0.0
        model.rest_tick()
        model.wait(60)
    raise AssertionError("the seed map does not come: " + model.rest_lines())


def run(model):
    model.run_rest()
    model.wait(60)
    kept = model.rest_result()
    assert kept is not None, (model.message4, model.status)
    settle(model)
    assert "being computed" not in model.rest_lines()
    return kept


def choose(model, **fields):
    """"Reset..." of step 4, other fields, and Run."""
    assert "is locked" in model.set_rest_field(*next(iter(fields.items())))
    assert model.reset("rest") == ""
    for name, value in fields.items():
        assert model.set_rest_field(name, value) == "", name
    return run(model)


def look(model, chosen):
    model.set_rest_view(chosen)
    settle(model)


def core(scan, name):
    return scan.truth.core == NUMBER[name]


def middle(scan, name):
    """The voxel of a region nearest to its center of mass."""
    at = np.argwhere(core(scan, name))
    return tuple(int(v) for v in at[np.argmin(((at - at.mean(axis=0)) ** 2).sum(axis=1))])


def ball(mask, voxel, reach=1.5):
    """The voxels of ``mask`` within ``reach`` largest edges, counted in whole numbers."""
    away = (np.moveaxis(np.indices(mask.shape), 0, -1) - voxel) * np.array(EDGES)
    return mask & ((away ** 2).sum(axis=-1) <= (reach * max(EDGES)) ** 2)


class ByHand:
    """The scan as stored through steps.preprocess, then brkraw_fmri.rest; no window, no analysis."""

    def __init__(self, scan, mask, brain_mask=True, keep_unsmoothed=False, **fields):
        """``mask``: the voxels used; without a brain mask step 2 has none."""
        settings = steps.defaults("rest", scan.tr, scan.volumes - scan.left_out).as_dict()
        settings.update(leave_out=scan.left_out, **fields)
        self.scan, self.mask, self.settings, self.made = scan, mask, settings, {}
        self.given = {"mask": mask if brain_mask else None, "keep_unsmoothed": keep_unsmoothed}

    def cleaned(self, signal):
        """(result of step 2, degrees of freedom that are used up)"""
        if signal not in self.made:
            settings = dict(self.settings, global_signal=signal == OUT)
            done = steps.preprocess(self.scan.data(), self.scan.affine,
                                    steps.PreprocessSettings.from_mapping(settings), **self.given)
            self.made[signal] = done, int(done.censor.sum()) - done.model.dof - 1
        return self.made[signal]

    def seed(self, signal, voxels):
        done, dof = self.cleaned(signal)
        return rest.seed_maps(done.cleaned, {"seed": voxels}, self.mask, done.censor, dof).z[0]

    def matrix(self, signal):
        done, dof = self.cleaned(signal)
        regions = rest.region_series(done.cleaned, self.scan.labels, dict(self.scan.names),
                                     self.mask, done.censor)
        return rest.matrix(regions, dof_used=dof, tr=self.scan.tr).r


def same(shown, hand):
    """The same values in the same voxels. Above z 3 (r 0.995: the seed with itself) the last
    digits of r decide."""
    assert np.array_equal(np.isfinite(shown), np.isfinite(hand))
    near = np.isfinite(hand) & (np.abs(hand) < 3.0)
    assert near.sum() > 0.8 * np.isfinite(hand).sum()
    np.testing.assert_allclose(shown[near], hand[near], atol=5e-4)


def in_regions(scan, values):
    return {name: float(np.nanmedian(values[core(scan, name)])) for name in (LEFT, RIGHT, THIRD)}


# -- one large scan, as the first user of the step has it --------------------------------------

def test_a_mouse_scan_without_mask_or_atlas(user):
    """C1, C2, C6, C10: open, step 2, Run, move the crosshair to the other side.

    Motion correction and the other maps, which take long here, are made in the small scans below.
    """
    model, viewer, _ = user(small=False)
    scan = viewer.made
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, mask=False, atlas=False, motion=False)
    assert model.rest_missing() == ""
    for name in ("alff", "falff", "reho"):
        assert model.set_rest_field(name, False) == ""
    assert model.rest_fields()["radius"] == pytest.approx(0.703125, rel=1e-12)
    kept = run(model)
    fields = model._rest_ticked()
    assert not fields["region_matrix"] and not fields["specificity"]
    # subject_ras: the grid of the viewer is that of the scan as stored
    assert 2.0 * (kept.mask & scan.mask).sum() / (kept.mask.sum() + scan.mask.sum()) > 0.95
    hand = ByHand(scan, kept.mask, brain_mask=False, motion=False)
    for side in (LEFT, RIGHT):
        viewer.point(middle(scan, side))
        settle(model)
        name, values = viewer.map()
        voxels = ball(kept.mask, middle(scan, side))
        assert voxels.sum() == 71 == kept.seed.voxels
        assert name == "Seed map: voxel %d, %d, %d, radius 0.7031 mm, 71 voxels" % middle(scan, side)
        same(values, hand.seed(KEPT, voxels))
        found = in_regions(scan, values)
        assert min(found[LEFT], found[RIGHT]) > 0.7 > 0.3 > abs(found[THIRD]), found


# -- small scans, many choices ------------------------------------------------------------------

@pytest.mark.parametrize("species, motion", [("mouse", True), ("rat", False)])
def test_every_seed_and_signal_is_that_of_rest(user, species, motion):
    """C2, C4, C7, C10: seeds at the crosshair and by name, the global signal kept and taken out."""
    model, viewer, _ = user(species=species)
    scan = viewer.made
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, motion=motion)
    kept = run(model)
    assert np.array_equal(kept.mask, scan.mask)
    assert model.rest_fields()["radius"] == pytest.approx(1.5 * max(scan.voxel), rel=1e-12)
    assert [text for _v, text in model.rest_options()["seed"]] == ["at the crosshair", LEFT, RIGHT,
                                                                   THIRD]
    hand = ByHand(scan, scan.mask, motion=motion)
    for signal in (KEPT, OUT):
        for side in (LEFT, RIGHT, THIRD):
            viewer.point(middle(scan, side))
            for radius, reach in (("", 1.5), ("0", 0.0)):
                choose(model, signal=signal, seed="crosshair", radius=radius)
                same(viewer.map()[1], hand.seed(signal, ball(scan.mask, middle(scan, side), reach)))
            choose(model, seed="region:%d" % NUMBER[side])
            name, values = viewer.map()
            assert name == "Seed map: " + side
            same(values, hand.seed(signal, scan.mask & (scan.labels == NUMBER[side])))
            found = in_regions(scan, values)
            if side != THIRD and signal == KEPT:
                assert min(found[LEFT], found[RIGHT]) > 0.7 > 0.4 > abs(found[THIRD]), found
            assert "global signal %s" % ("kept" if signal == KEPT else "taken out") in (
                model.rest_lines())
    matrix = model.rest_matrix()
    assert matrix["names"] == [LEFT, RIGHT, THIRD]
    for signal in (KEPT, OUT):
        np.testing.assert_allclose(matrix[signal], hand.matrix(signal), atol=0.005)
    # what was put in, over the volumes that step 2 has kept: r is exact only over all of them
    put_in = np.stack([scan.truth.series[name] + scan.truth.global_signal
                       for name in (LEFT, RIGHT, THIRD)]).mean(axis=1)[:, scan.left_out:]
    truth = np.corrcoef(put_in[:, hand.cleaned(KEPT)[0].censor])
    np.testing.assert_allclose(matrix[KEPT], truth, atol=0.15)
    model.pick_pair(0, 1)
    assert model.matrix_line() == "%s, %s: r %.2f, without global signal %.2f" % (
        LEFT, RIGHT, matrix[KEPT][0, 1], matrix[OUT][0, 1])


@pytest.mark.parametrize("start", sorted(SPACES))
def test_scan_space_and_result_space(user, start):
    """C6: the seed is the voxel under the crosshair, whatever space the viewer had at step 2."""
    model, viewer, _ = user()
    scan = viewer.made
    viewer.turn(start)
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, motion=False)
    kept = run(model)
    hand = ByHand(scan, scan.mask, motion=False)
    center = scan.affine @ np.append((np.array(scan.mask.shape) - 1) / 2.0, 1.0)
    for space in [start] + sorted(set(SPACES) - {start}):
        viewer.turn(space)
        for side in (RIGHT, LEFT):
            voxel = middle(scan, side)
            viewer.point(voxel)
            settle(model)
            name, values = viewer.map()
            assert name.startswith("Seed map: voxel %d, %d, %d," % viewer.view.crosshair)
            same(values, hand.seed(KEPT, ball(scan.mask, voxel)))
            place = kept.affine @ np.append(kept.seed.place[2], 1.0)
            np.testing.assert_allclose(place, scan.affine @ np.append(voxel, 1.0), atol=1e-6)
            assert (place[0] < center[0]) == (side == LEFT)


def test_the_global_signal_of_step_two(user):
    """C2: it is the first choice of step 4; "keep" then puts it back."""
    model, viewer, _ = user()
    scan = viewer.made
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, motion=False, global_signal=True)
    run(model)
    hand = ByHand(scan, scan.mask, motion=False)
    voxels = ball(scan.mask, middle(scan, LEFT))
    assert model.rest_fields()["signal"] == OUT
    same(viewer.map()[1], hand.seed(OUT, voxels))
    choose(model, signal=KEPT)
    same(viewer.map()[1], hand.seed(KEPT, voxels))
    matrix = model.rest_matrix()
    for signal in (KEPT, OUT):
        np.testing.assert_allclose(matrix[signal], hand.matrix(signal), atol=0.005)


def test_the_other_maps(user):
    """C4, C10: ALFF, fALFF and ReHo, one layer, against analysis on the unrounded result."""
    model, viewer, _ = user()
    scan = viewer.made
    prepare(model, viewer, motion=False)
    run(model)
    result = ByHand(scan, scan.mask, motion=False, keep_unsmoothed=True).cleaned(KEPT)[0]
    hand = analysis.run_rest(result, scan.affine, scan.mask)
    for chosen in ("alff", "falff", "reho"):
        look(model, chosen)
        name, values = viewer.map()
        want = np.where(scan.mask, getattr(hand, chosen), np.nan)
        assert name.lower() == chosen and np.array_equal(np.isfinite(values), np.isfinite(want))
        some = np.isfinite(want)
        np.testing.assert_allclose(values[some], want[some], rtol=1e-3, atol=1e-6)


def test_a_voxel_without_signal(user):
    """A voxel of the mask that is 0 all the time has no value and is no seed; its neighbors are."""
    model, viewer, _ = user()
    scan = viewer.made
    empty = tuple(int(v) for v in np.argwhere(scan.truth.no_signal)[0])
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, motion=False, smooth_on=False)
    kept = run(model)
    values = viewer.map()[1]
    assert np.array_equal(np.isfinite(values), scan.mask & ~scan.truth.no_signal)
    assert kept.seed is not None
    kept = choose(model, radius="0")
    alone = kept.seed
    viewer.point(empty)
    settle(model)
    assert "The seed map was not made: " in model.rest_lines() and kept.seed is alone
    kept = choose(model, radius="")
    around = ball(scan.mask, empty) & ~scan.truth.no_signal
    assert kept.seed.voxels == around.sum() and "%d voxels" % around.sum() in viewer.map()[0]
    same(viewer.map()[1], ByHand(scan, scan.mask, motion=False, smooth_mm=0.0).seed(KEPT, around))


def test_an_atlas_without_names(user):
    """C2, C7: a label file with gaps in its numbers and no table."""
    model, viewer, _ = user(species="rat")
    scan = viewer.made
    viewer.point(middle(scan, LEFT))
    prepare(model, viewer, table=False, motion=False)
    run(model)
    texts = [text for _v, text in model.rest_options()["seed"]]
    assert texts == ["at the crosshair", "label 11", "label 12", "label 37"]
    choose(model, seed="region:37")
    hand = ByHand(scan, scan.mask, motion=False)
    same(viewer.map()[1], hand.seed(KEPT, scan.mask & (scan.labels == 37)))
    assert model.rest_matrix()["names"] == texts[1:]


# -- another scan, another study ------------------------------------------------------------------

def test_another_scan_and_another_study_and_back(user, monkeypatch):
    """C8, C9: both studies have a scan 8; nothing of one is ever shown on the other."""
    model, viewer, folders = user()
    hands, results = {}, {}
    for species in ("mouse", "rat"):
        if species == "rat":
            viewer.open_study(folders["rat"], 8)
            model.wait()
            assert not viewer.maps() and model.rest_result() is None and model.atlas() is None
            assert model.rest_fields()["seed"] == "crosshair"
        scan = viewer.made
        viewer.point(middle(scan, LEFT))
        prepare(model, viewer, motion=False)
        kept = run(model)
        assert np.array_equal(kept.mask, scan.mask)
        hands[species] = ByHand(scan, scan.mask, motion=False)
        same(viewer.map()[1], hands[species].seed(KEPT, ball(scan.mask, middle(scan, LEFT))))
        kept = choose(model, seed="region:%d" % NUMBER[RIGHT])
        name, shown = viewer.map()
        matrix = model.rest_matrix()[KEPT]
        # the task scan of the study and back: the same map, nothing is computed
        with monkeypatch.context() as patch:
            patch.setattr(analysis, "seed_map", None)
            patch.setattr(analysis, "run_rest", None)
            viewer.look_at(5)
            settle(model)
            assert not viewer.maps() and model.rest_result() is None
            viewer.look_at(8)
            viewer.point(middle(scan, THIRD))
            settle(model)
            assert model.rest_result() is kept and viewer.map()[0] == name
            np.testing.assert_array_equal(viewer.map()[1], shown)
            np.testing.assert_array_equal(model.rest_matrix()[KEPT], matrix)
        results[species] = kept, shown
    kept, shown = results["mouse"]
    with monkeypatch.context() as patch:
        patch.setattr(analysis, "seed_map", None)
        patch.setattr(analysis, "run_rest", None)
        viewer.open_study(folders["mouse"], 8)
        model.wait()
        settle(model)
        assert model.rest_result() is kept and viewer.map()[0] == "Seed map: " + RIGHT
        np.testing.assert_array_equal(viewer.map()[1], shown)
    scan = viewer.made
    choose(model, signal=OUT, seed="crosshair")
    viewer.point(middle(scan, RIGHT))
    settle(model)
    same(viewer.map()[1], hands["mouse"].seed(OUT, ball(scan.mask, middle(scan, RIGHT))))


def test_another_study_while_a_seed_map_is_made(user, monkeypatch):
    """C5, C8: the late map is dropped and the step works in the other study."""
    model, viewer, folders = user()
    viewer.point(middle(viewer.made, LEFT))
    prepare(model, viewer, atlas=False, motion=False)
    kept = run(model)
    seed, real = kept.seed, analysis.seed_map
    begun, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        begun.set()
        release.wait(20)
        return real(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(analysis, "seed_map", slow)
        viewer.point(middle(viewer.made, RIGHT))
        model._rest_time = 0.0
        model.rest_tick()
        assert begun.wait(20)
        viewer.open_study(folders["rat"], 8)
        release.set()
        model.wait()
        settle(model)
    assert kept.seed is seed and not viewer.maps() and not model.step_busy
    scan = viewer.made
    viewer.point(middle(scan, RIGHT))
    prepare(model, viewer, atlas=False, motion=False)
    run(model)
    hand = ByHand(scan, scan.mask, motion=False)
    same(viewer.map()[1], hand.seed(KEPT, ball(scan.mask, middle(scan, RIGHT))))
