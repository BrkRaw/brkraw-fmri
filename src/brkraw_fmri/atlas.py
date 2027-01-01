"""Anatomical-mask to atlas registration on the shared engine interface.

Two stages (see ``docs/dev/registration.md``):

* Stage A: subject brain mask (fixed) to template brain mask (moving), affine, centre-of-mass start.
* Stage B: subject image plus mask term to template image plus mask, from the stage A result;
  nonlinear (SyN) when an engine can do it.

Transforms map subject (fixed) world points to template (moving) world points, so applying them
with the subject grid as reference resamples template-space images (template mask, labels) onto the
subject grid. Any grid in the same scanner world frame (a functional volume) is reached by changing
the reference only. Nothing is presented as complete when a stage was skipped: ``partial`` is true
and a warning is recorded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from . import registration
from .registration import Engine, EngineUnavailable, RegistrationError

__all__ = ["register_to_atlas", "apply_to_atlas", "qc", "dice", "AtlasError"]

QC_NAME = "qc.json"

# Stage parameters (camri's measured ANTs workflow); engines read the keys they know.
_PARAMS_A = {"metric": "MeanSquares", "cost": "mask", "iterations": "500x250x100", "shrink": "4x2x1",
             "smoothing": "2x1x0vox"}
_PARAMS_B = {"metric": "MI", "mask_metric": True, "cost": "mi", "iterations": "100x70x50x20",
             "shrink": "8x4x2x1", "smoothing": "3x2x1x0vox", "linear_iterations": "500x250x100",
             "linear_shrink": "4x2x1", "linear_smoothing": "2x1x0vox"}
_MIN_COARSE_VOX = 15  # coarsest level keeps at least this many voxels along the smallest axis


def _fit_schedule(params: dict, shape) -> dict:
    """Drop coarse levels (same count from iterations, shrink, smoothing) that would shrink the image too far."""
    out = dict(params)
    small = min(int(n) for n in shape[:3])
    for pre in ("", "linear_"):
        it, sh, sm = pre + "iterations", pre + "shrink", pre + "smoothing"
        if sh not in out:
            continue
        its, shs = (str(out[k]).split("x") for k in (it, sh))
        unit = "vox" if str(out[sm]).endswith("vox") else ""
        sms = str(out[sm])[:len(str(out[sm])) - len(unit)].split("x")
        k = 0
        while len(shs) - k > 1 and small / float(shs[k]) < _MIN_COARSE_VOX:
            k += 1
        if k:
            kept = its[k:]
            out[it], out[sh], out[sm] = "x".join(kept), "x".join(shs[k:]), "x".join(sms[k:]) + unit
    return out


class AtlasError(ValueError):
    """Inputs of the atlas step are inconsistent."""


def _nib():
    import nibabel as nib
    return nib


def _load(img):
    return img if not isinstance(img, (str, os.PathLike)) else _nib().load(str(img))


def _same_grid(a, b) -> bool:
    return tuple(a.shape[:3]) == tuple(b.shape[:3]) and bool(np.allclose(a.affine, b.affine, atol=1e-4))


def _ref3d(img):
    """A 3D zero image on the (first volume) grid of ``img``; engines only read its geometry."""
    img = _load(img)
    return _nib().Nifti1Image(np.zeros(img.shape[:3], dtype=np.uint8), img.affine)


def _binary(img, name: str):
    img = _load(img)
    arr = np.asarray(img.dataobj)
    if arr.ndim == 4 and arr.shape[3] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise AtlasError("%s must be a 3D volume" % name)
    if not np.any(arr > 0):
        raise AtlasError("%s is empty" % name)
    return _nib().Nifti1Image((arr > 0).astype(np.uint8), img.affine)


def dice(a, b) -> float:
    """Dice overlap of two boolean arrays (1.0 identical, 0.0 disjoint, NaN when both are empty)."""
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    if a.shape != b.shape:
        raise AtlasError("dice needs equal shapes, got %s and %s" % (a.shape, b.shape))
    tot = int(a.sum()) + int(b.sum())
    return float("nan") if tot == 0 else float(2.0 * np.logical_and(a, b).sum() / tot)


def _missed_components(subject: np.ndarray, warped: np.ndarray) -> Optional[List[int]]:
    """Sizes (voxels) of subject-mask components the warped mask does not touch; None without scipy."""
    try:
        from scipy import ndimage
    except ImportError:
        return None
    lab, n = ndimage.label(subject > 0)
    out = []
    for i in range(1, n + 1):
        comp = lab == i
        if not np.any(comp & (warped > 0)):
            out.append(int(comp.sum()))
    return out


def _resolve(engine, need: str, config) -> Engine:
    if isinstance(engine, Engine):
        if need not in engine.info.capabilities:
            raise EngineUnavailable("engine %s cannot do %r registration (capabilities: %s)"
                                    % (engine.info.name, need, ", ".join(engine.info.capabilities)))
        return engine
    return registration.select_engine(engine, need, config)


def _rel(path, base: Path) -> str:
    try:
        return os.path.relpath(str(path), str(base))
    except ValueError:
        return str(path)


def _save(img, path: Path, dtype) -> None:
    arr = np.asarray(img.dataobj)
    if np.issubdtype(np.dtype(dtype), np.integer):
        arr = np.rint(arr)
    out = _nib().Nifti1Image(arr.astype(dtype), img.affine)
    out.set_data_dtype(dtype)
    _nib().save(out, str(path))


def apply_to_atlas(image, reference, transforms: Sequence, *, labels: bool = False, engine="auto",
                   config: Optional[Mapping] = None):
    """Resample ``image`` (template space) onto the ``reference`` grid through ``transforms``.

    ``labels=True`` uses nearest neighbour and returns an integer-valued image. ``transforms`` is
    the ITK order list written by :func:`register_to_atlas` (warp first, affine last).
    """
    transforms = [str(t) for t in transforms]
    if not transforms:
        raise AtlasError("no transforms given")
    need = "syn" if any(t.endswith((".nii", ".nii.gz")) for t in transforms) else "affine"
    eng = _resolve(engine, need, config)
    out = eng.apply(image, _ref3d(reference), transforms, interp="nearest" if labels else "linear")
    arr = np.asarray(out.dataobj)
    if labels:
        arr = np.rint(arr).astype(np.int32)
    return _nib().Nifti1Image(arr, out.affine)


def _stage_record(name: str, kind: str, res, outdir: Path) -> dict:
    return {"name": name, "kind": kind, "transforms": [_rel(t, outdir) for t in res.transforms]}


def register_to_atlas(subject_image, subject_mask, template, template_mask, *, labels=None, functional=None,
                      engine="auto", stages: Sequence[str] = ("A", "B"), outdir, config: Optional[Mapping] = None,
                      sources: Optional[Mapping[str, Any]] = None) -> dict:
    """Run the two-stage mask-to-atlas registration and write everything into ``outdir``.

    Writes ``A_*``/``B_*`` transforms, ``warped_mask_anat.nii.gz`` (template mask on the subject grid),
    ``labels_anat.nii.gz`` and, with ``functional``, ``labels_func.nii.gz`` and the warped mask on that
    grid, and ``qc.json`` (engine, command lines, Dice). Returns the QC record (also the content of
    ``qc.json``). ``partial`` is true when stage B was not run (no nonlinear engine, or ``stages=("A",)``).
    """
    stages = tuple(s.upper() for s in stages)
    if "A" not in stages or any(s not in ("A", "B") for s in stages):
        raise AtlasError("stages must be ('A',) or ('A', 'B')")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    anat = _load(subject_image)
    tmpl = _load(template)
    smask = _binary(subject_mask, "subject mask")
    tmask = _binary(template_mask, "template mask")
    if not _same_grid(anat, smask):
        raise AtlasError("subject mask and anatomical image are on different grids")
    if not _same_grid(tmpl, tmask):
        raise AtlasError("template mask and template image are on different grids")
    lab_img = None
    if labels is not None:
        lab_img = _load(labels)
        if not _same_grid(tmpl, lab_img):
            raise AtlasError("labels must be in template space: label grid differs from the template grid")
    func_ref = None if functional is None else _ref3d(functional)

    warnings: List[str] = []
    stage_records: List[dict] = []

    eng_a = _resolve(engine, "affine", config)
    params_a = _fit_schedule(_PARAMS_A, smask.shape)
    params_b = _fit_schedule(_PARAMS_B, anat.shape)
    res_a = eng_a.register(smask, tmask, kind="affine", params=params_a, outdir=outdir, prefix="A_")
    stage_records.append(_stage_record("A", "affine", res_a, outdir))
    transforms = list(res_a.transforms)
    engines_used = [eng_a]

    partial = False
    if "B" in stages:
        try:
            eng_b = _resolve(engine, "syn", config)
        except EngineUnavailable as exc:
            partial = True
            warnings.append("nonlinear stage B skipped, result is affine only: %s" % exc)
        else:
            res_b = eng_b.register(anat, tmpl, kind="syn", fixed_mask=smask, moving_mask=tmask,
                                   init=transforms[-1], params=params_b, outdir=outdir, prefix="B_")
            stage_records.append(_stage_record("B", "syn", res_b, outdir))
            transforms = list(res_b.transforms)
            if eng_b is not eng_a:
                engines_used.append(eng_b)
    else:
        partial = True
        warnings.append("stage B not requested (affine only): result is not a nonlinear registration")

    final = apply_eng = engines_used[-1]  # the engine that wrote the final transforms applies them

    outputs: Dict[str, str] = {}

    def warp(img, ref, name, dtype, is_labels):
        out = apply_eng.apply(img, ref, transforms, interp="nearest")
        path = outdir / name
        _save(out, path, dtype)
        outputs[name.split(".")[0]] = name
        return np.asarray(_nib().load(str(path)).dataobj)

    wmask = warp(tmask, anat, "warped_mask_anat.nii.gz", np.uint8, False)
    if lab_img is not None:
        warp(lab_img, anat, "labels_anat.nii.gz", np.int32, True)
    if func_ref is not None:
        warp(tmask, func_ref, "warped_mask_func.nii.gz", np.uint8, False)
        if lab_img is not None:
            warp(lab_img, func_ref, "labels_func.nii.gz", np.int32, True)

    sm = np.asarray(smask.dataobj)
    dsc = dice(wmask, sm)
    vox = float(np.prod(np.sqrt((anat.affine[:3, :3] ** 2).sum(axis=0))))
    qcd = {"dice_mask": dsc, "dice_excl_ventral": None,
           "missed_components": _missed_components(sm, wmask),
           "volume_ratio_warped_to_subject": float((wmask > 0).sum() / max((sm > 0).sum(), 1)),
           "subject_mask_volume_mm3": float((sm > 0).sum() * vox)}
    schedule = {"A": {k: params_a[k] for k in ("iterations", "shrink", "smoothing")},
                "B": {k: v for k, v in params_b.items() if "iterations" in k or "shrink" in k or "smoothing" in k}}
    commands = [list(c) for e in engines_used for c in e.commands]
    rec = {
        "engine": final.info.record(),
        "engines": [e.record()["engine"] for e in engines_used],
        "selection": final.selection,
        "commands": commands,
        "schedule": schedule,
        "stages": stage_records,
        "transforms": [_rel(t, outdir) for t in transforms],
        "inputs": dict({"fixed": str(subject_image) if isinstance(subject_image, (str, os.PathLike)) else None,
                        "mask": str(subject_mask) if isinstance(subject_mask, (str, os.PathLike)) else None,
                        "template": str(template) if isinstance(template, (str, os.PathLike)) else None,
                        "template_mask": str(template_mask) if isinstance(template_mask, (str, os.PathLike)) else None,
                        "labels": str(labels) if isinstance(labels, (str, os.PathLike)) else None,
                        "functional": str(functional) if isinstance(functional, (str, os.PathLike)) else None},
                       **dict(sources or {})),
        "outputs": outputs,
        "qc": qcd,
        "partial": partial,
        "warnings": warnings,
    }
    (outdir / QC_NAME).write_text(json.dumps(rec, indent=2, default=str) + "\n", encoding="utf-8")
    for name in outputs.values():
        side = {"Sources": [v for v in rec["inputs"].values() if v], "Registration": {
            "Engine": rec["engine"], "Selection": rec["selection"], "Partial": partial,
            "Transforms": rec["transforms"], "DiceMask": dsc}}
        (outdir / name.replace(".nii.gz", ".json")).write_text(json.dumps(side, indent=2, default=str) + "\n",
                                                               encoding="utf-8")
    return rec


def qc(outdir) -> dict:
    """Recompute the QC record from the files in ``outdir`` (warped mask against the subject mask)."""
    outdir = Path(outdir)
    path = outdir / QC_NAME
    if not path.exists():
        raise AtlasError("no %s in %s: run register first" % (QC_NAME, outdir))
    rec = json.loads(path.read_text(encoding="utf-8"))
    mask_path = (rec.get("inputs") or {}).get("mask")
    if not mask_path or not Path(mask_path).exists():
        raise AtlasError("subject mask %r recorded in %s is not readable" % (mask_path, QC_NAME))
    wfile = outdir / rec["outputs"]["warped_mask_anat"]
    sm = np.asarray(_nib().load(mask_path).dataobj) > 0
    wm = np.asarray(_nib().load(str(wfile)).dataobj) > 0
    rec["qc"]["dice_mask"] = dice(wm, sm)
    rec["qc"]["missed_components"] = _missed_components(sm, wm)
    rec["qc"]["volume_ratio_warped_to_subject"] = float(wm.sum() / max(sm.sum(), 1))
    path.write_text(json.dumps(rec, indent=2, default=str) + "\n", encoding="utf-8")
    return rec
