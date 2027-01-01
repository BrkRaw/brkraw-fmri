"""Output paths and writers for brkraw-fmri results.

Naming follows ``brkraw convert`` (brkraw.core.layout and brkraw.core.config are reused, the
layout rules are not re-implemented): the base name is the layout name (config ``layout_template`` /
``layout_entries`` or the context map ``layout_template``) or ``--prefix``; a result is written as
``<base>[_desc-<label>]_<result>.nii.gz``. Results go to the base output location joined with the
brkraw config key ``fmri.output_dir`` (relative: under the base location; absolute: as is; unset:
the base location itself).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import nibabel as nib
import numpy as np

from brkraw.core import config as config_core
from brkraw.core import layout as layout_core
from brkraw.specs import context_map as context_map_core
from brkraw.specs.context_map import output as cm_output

__all__ = [
    "output_folder", "planned_output", "planned_output_for_file", "result_path",
    "write_map", "write_table",
]

PathLike = Union[str, Path]
_INVALID_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize(name: str) -> str:
    parts = []
    for raw in re.split(r"[\\/]+", name.strip()):
        if not raw:
            continue
        cleaned = _INVALID_CHARS.sub("_", raw)
        cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
        if cleaned:
            parts.append(cleaned)
    return os.sep.join(parts) or "scan"


def _flatten(values: Mapping[str, Any], prefix: str = "") -> dict:
    flat: dict = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _is_nifti_name(path: Path) -> bool:
    return path.suffix in {".nii", ".gz"} or path.name.endswith(".nii.gz")


def _strip_ext(name: str) -> str:
    for ext in (".nii.gz", ".nii", ".gz"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _split_output(output: Optional[PathLike]) -> tuple:
    """Return (base folder, file stem or None) for ``-o``: a folder, or a file whose stem is the name."""
    if output is None:
        return Path.cwd(), None
    text = str(output)
    path = Path(text).expanduser()
    if text.endswith(os.sep) or (path.exists() and path.is_dir()):
        return path, None
    if _is_nifti_name(path):
        return path.parent, _strip_ext(path.name)
    # not a .nii/.nii.gz name: a folder (created when writing)
    return path, None


def output_folder(output: Optional[PathLike] = None, *, root: Optional[PathLike] = None) -> Path:
    """Folder results are written to: the base location joined with config ``fmri.output_dir``."""
    base, _ = _split_output(output)
    cfg = config_core.resolve_config(root=root) or {}
    fmri_cfg = cfg.get("fmri") or {}
    value = fmri_cfg.get("output_dir") if isinstance(fmri_cfg, Mapping) else None
    if isinstance(value, str) and value.strip():
        sub = Path(value.strip()).expanduser()
        return sub if sub.is_absolute() else base / sub
    return base


def _resolve_map(context_map: Any, use_context_map: bool, dataset: Optional[PathLike]) -> Optional[dict]:
    if not use_context_map:
        return None
    if isinstance(context_map, Mapping):
        return dict(context_map)
    if context_map:
        return context_map_core.load_context_map(context_map)
    if dataset is not None:
        return context_map_core.resolve_context_map(dataset)
    return None


def planned_output(loader: Any, scan_id: int, reco_id: Optional[int], *,
                   output: Optional[PathLike] = None, prefix: Optional[str] = None,
                   context_map: Any = None, use_context_map: bool = True,
                   dataset: Optional[PathLike] = None, several: bool = False,
                   root: Optional[PathLike] = None) -> Path:
    """Base path (no extension) brkraw would use for the results of one scan/reco.

    ``output`` is a folder, or a file whose stem becomes the base name; without it the current
    folder is used. ``prefix`` replaces the layout name (``{Key}`` layout tags allowed). The folder
    is the base location joined with config ``fmri.output_dir``. ``context_map`` is a loaded map
    or a path; ``use_context_map=False`` ignores any map; with neither, a same-name map next to
    ``dataset`` is used when ``dataset`` is given. ``several`` appends ``_scan-<id>`` to a prefix.
    """
    _, stem = _split_output(output)
    is_file = output is not None and _is_nifti_name(Path(str(output)))
    if is_file and prefix:
        raise ValueError("Cannot use a prefix when the output is a file path.")
    folder = output_folder(output, root=root)
    if stem is not None and (is_file or not prefix):
        return folder / _sanitize(stem)

    layout_entries = config_core.layout_entries(root=root)
    layout_tpl = config_core.layout_template(root=root)
    map_data = _resolve_map(context_map, use_context_map, dataset)
    extra = None
    map_template = None
    plan_info = None
    if map_data:
        plan_info, _ = layout_core.load_layout_info_parts(loader, scan_id, reco_id=reco_id)
        try:
            meta = dict(loader.get_metadata(scan_id, reco_id=reco_id) or {})
        except Exception:  # noqa: BLE001 - rules see no metadata, as in convert without -c
            meta = {}
        plan = context_map_core.plan_scan(plan_info, map_data, scan_id=scan_id, reco_id=reco_id,
                                          metadata=meta)
        extra = plan.namespaces
        map_template = (map_data.get("__meta__") or {}).get("layout_template")

    if prefix:
        name = layout_core.render_layout(loader, scan_id, layout_entries=None, layout_template=prefix,
                                         reco_id=reco_id)
        if several:
            name = f"{name}_scan-{scan_id}"
    elif map_template:
        values = _flatten(plan_info or {})
        values.setdefault("ScanID", scan_id)
        values.setdefault("RecoID", reco_id)
        values.update(_flatten(extra or {}))
        values.update(cm_output.utils_values())
        name, _notes = cm_output.render_template(map_template, values)
    else:
        kwargs: dict = {"extra": extra} if extra else {}
        name = layout_core.render_layout(loader, scan_id, layout_entries=layout_entries,
                                         layout_template=layout_tpl, reco_id=reco_id, **kwargs)
    return folder / _sanitize(name)


def planned_output_for_file(source: PathLike, *, output: Optional[PathLike] = None,
                            prefix: Optional[str] = None, root: Optional[PathLike] = None) -> Path:
    """Base path for a NIfTI input (no loader): prefix or the file's own stem as the name."""
    _, stem = _split_output(output)
    is_file = output is not None and _is_nifti_name(Path(str(output)))
    if is_file and prefix:
        raise ValueError("Cannot use a prefix when the output is a file path.")
    if is_file:
        name = stem
    elif prefix:
        name = prefix
    else:
        name = _strip_ext(Path(source).name)
    return output_folder(output, root=root) / _sanitize(str(name))


def result_path(base: PathLike, result: str, *, label: Optional[str] = None, ext: str = ".nii.gz") -> Path:
    """``<base>[_desc-<label>]_<result><ext>``."""
    base = Path(base)
    parts = [base.name]
    if label:
        parts.append("desc-" + _INVALID_CHARS.sub("", str(label)))
    parts.append(result)
    return base.with_name("_".join(parts) + ext)


def _check_free(paths: Sequence[Path], overwrite: bool) -> None:
    if overwrite:
        return
    for p in paths:
        if p.exists():
            raise FileExistsError(f"{p} exists; use overwrite (--overwrite) to replace it")


def write_map(data3d: np.ndarray, affine: np.ndarray, base: PathLike, result: str, *,
              sidecar: Optional[Mapping[str, Any]] = None, compress: bool = True,
              overwrite: bool = False, label: Optional[str] = None,
              header: Optional[Any] = None) -> Path:
    """Write ``<base>_<result>.nii[.gz]`` and, when ``sidecar`` is given, its JSON sidecar.

    ``header``: the NIfTI header of an input, whose units and TR the result keeps (data stay float32).
    """
    arr = np.asarray(data3d)
    if arr.ndim not in (3, 4):
        raise ValueError("data3d must be a 3D (or 4D) array")
    path = result_path(base, result, label=label, ext=".nii.gz" if compress else ".nii")
    side = path.with_name(_strip_ext(path.name) + ".json")
    _check_free([path] + ([side] if sidecar is not None else []), overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(arr.astype(np.float32, copy=False), np.asarray(affine, dtype=float),
                          header=header)
    if header is not None:  # the image holds a copy of it
        img.set_data_dtype(np.float32)
        img.header.set_slope_inter(None, None)
    nib.save(img, str(path))
    if sidecar is not None:
        side.write_text(json.dumps(sidecar, indent=2, sort_keys=True, default=_json_default) + "\n",
                        encoding="utf-8")
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def write_table(rows: Any, base: PathLike, name: str, *, overwrite: bool = False,
                label: Optional[str] = None) -> Path:
    """Write ``<base>_<name>``: ``name`` ending in ``.json`` writes JSON, otherwise TSV.

    For TSV ``rows`` is a list of dicts (columns from the first row) or a list of sequences.
    """
    ext = ".json" if name.endswith(".json") else ".tsv"
    stem = name[: -len(ext)] if name.endswith(ext) else name
    path = result_path(base, stem, label=label, ext=ext)
    _check_free([path], overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    if ext == ".json":
        path.write_text(json.dumps(rows, indent=2, sort_keys=True, default=_json_default) + "\n",
                        encoding="utf-8")
        return path
    rows = list(rows)
    lines = []
    if rows and isinstance(rows[0], Mapping):
        cols = list(rows[0].keys())
        lines.append("\t".join(cols))
        for r in rows:
            lines.append("\t".join(_cell(r.get(c)) for c in cols))
    else:
        for r in rows:
            lines.append("\t".join(_cell(v) for v in r))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def write_csv(rows: Any, base: PathLike, name: str, *, overwrite: bool = False) -> Path:
    """Write ``<base>_<name>.csv``; ``rows`` is a list of sequences (header row first, if any)."""
    import csv

    path = result_path(base, name, ext=".csv")
    _check_free([path], overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    return path


def _cell(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)
