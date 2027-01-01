"""Templates and atlases chosen by name from the library of brkraw-tmpl.

brkraw-fmri keeps no library of its own. ``brkraw_tmpl`` is optional and imported only inside
functions: :func:`available` says whether it is there, every other function raises
:class:`TemplatesUnavailable` without it. The files of the library are only read.

Typical use::

    choice = chosen("WHS", species="rat")
    atlas.register_to_atlas(anat, mask, choice.image_path, choice.mask_path,
                            labels=choice.label_path, outdir=out, sources=sources(choice))
    kept = record(choice)            # plain values for the session and the output
    again = from_record(kept)        # the same template, or the reason why not
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .atlas import _load, _same_grid

__all__ = ["available", "choices", "chosen", "record", "from_record", "sources", "Entry", "Region",
           "Choice", "Found", "TemplatesError", "TemplatesUnavailable"]


class TemplatesError(RuntimeError):
    """A template or atlas cannot be used; the message says why."""


class TemplatesUnavailable(TemplatesError):
    """brkraw-tmpl is not installed."""


@dataclass(frozen=True)
class Entry:
    """One line of the list; ``problem`` is empty when the entry can be read and chosen."""

    species: str
    name: str
    version: str
    atlases: Tuple[str, ...]
    has_mask: bool
    text: str
    problem: str = ""

    @property
    def choosable(self) -> bool:
        return not self.problem


@dataclass(frozen=True)
class Region:
    """One row of the label table."""

    number: int
    name: str
    color: Optional[str]
    hemisphere: Optional[str]


@dataclass(frozen=True)
class Choice:
    """A chosen template: what :func:`brkraw_fmri.atlas.register_to_atlas` needs, and its origin.

    ``atlas`` and ``label_path`` are None and ``labels`` is empty for a template without atlas.
    ``sha256`` holds the checksum of every file used, by file name.
    """

    species: str
    name: str
    version: str
    atlas: Optional[str]
    image_path: Path
    mask_path: Path
    label_path: Optional[Path]
    labels: Tuple[Region, ...]
    sha256: Dict[str, str]
    license: Optional[str]
    authors: Tuple[str, ...]
    references: Tuple[str, ...]


@dataclass(frozen=True)
class Found:
    """The result of :func:`from_record`: ``choice``, or None and the ``reason``."""

    choice: Optional[Choice]
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.choice is not None


def _tmpl():
    try:
        import brkraw_tmpl
    except ImportError as exc:
        raise TemplatesUnavailable("brkraw-tmpl has to be installed to use templates and atlases.") from exc
    return brkraw_tmpl


def available() -> bool:
    """Whether brkraw-tmpl can be imported."""
    try:
        _tmpl()
    except TemplatesUnavailable:
        return False
    return True


def _folders(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if not p.name.startswith(".") and p.is_dir())


def _unreadable(species: str, name: str, why: str) -> Entry:
    text = "  ".join(part for part in (species, name) if part) + "  (cannot be read)"
    return Entry(species, name, "", (), False, text, why)


def _entry(tmpl, species: str, name: str, root) -> Entry:
    template = tmpl.load(name, species=species, root=root)
    atlases = template.atlases
    version = template.path.name
    shown = "%s/%s version %s" % (species, name, version)
    try:
        _listable(template, shown)
        problem = ""
    except TemplatesError as exc:
        problem = str(exc)
    return Entry(species, name, version, tuple(sorted(atlases)), template.mask_path is not None,
                 "%s  %s  %s" % (species, name, version), problem)


def _listable(template, shown: str) -> None:
    """What :func:`choices` asks of an entry. Raises :class:`TemplatesError`."""
    atlases = [template.atlases[key] for key in sorted(template.atlases)]
    images = list(template.image_paths)
    if template.mask_path is not None:
        images.append(template.mask_path)
    images += [item.image_path for item in atlases]
    needed = {template.path / key for key in template.metadata.get("sha256") or {}}
    needed.update(images)
    needed.update(item.labels_path for item in atlases)
    missing = sorted(path.name for path in needed if not path.is_file())
    if missing or not template.image_paths:
        raise TemplatesError("%s cannot be used: files are missing: %s."
                             % (shown, ", ".join(missing) or "no template image"))
    _require_mask(template, shown)
    for path in images:
        _header(path, shown)
    for item in atlases:
        _table(item, shown)
    # The entry can be chosen when the grid rule holds for at least one of its atlases.
    reasons: List[str] = []
    for picked in atlases or [None]:
        try:
            _usable_image(template, picked, shown)
            return
        except TemplatesError as exc:
            if str(exc) not in reasons:
                reasons.append(str(exc))
    raise TemplatesError(" ".join(reasons))


def choices(species: Optional[str] = None, root=None) -> List[Entry]:
    """The newest version of every template in the library, sorted by species and name.

    An entry that cannot be used has its reason in ``problem``. It can be chosen only when every
    recorded file is there, every image header and label table can be read, there is a brain mask
    and the grids fit. No checksum is read, so that the list stays quick for a large library: a
    file changed since the registration is found by :func:`chosen`, which compares the checksums.
    """
    tmpl = _tmpl()
    base = tmpl.library_root(root)
    if not base.is_dir():
        return []
    only = None if species is None else str(species).lower()
    found: List[Entry] = []
    for folder in _folders(base):
        if only not in (None, folder.name):
            continue
        try:
            entries = _folders(folder)
        except OSError as exc:
            found.append(_unreadable(folder.name, "", str(exc)))
            continue
        for entry in entries:
            # Any error of one entry (damaged record, permissions, encoding) stays with that entry.
            try:
                if _folders(entry):
                    found.append(_entry(tmpl, folder.name, entry.name, root))
            except Exception as exc:
                found.append(_unreadable(folder.name, entry.name, str(exc) or type(exc).__name__))
    return sorted(found, key=lambda item: (item.species, item.name))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _pick_atlas(template, atlas: Optional[str], shown: str):
    names = sorted(template.atlases)
    listed = ", ".join(names)
    if atlas is None:
        if len(names) > 1:
            raise TemplatesError("%s has several atlases; name one of: %s." % (shown, listed))
        return template.atlases[names[0]] if names else None
    if atlas not in template.atlases:
        raise TemplatesError("%s has no atlas %r; %s." % (shown, atlas,
                                                          "atlases: " + listed if names else "it has none"))
    return template.atlases[atlas]


def _require_mask(template, shown: str) -> None:
    if template.mask_path is None:
        raise TemplatesError("%s has no brain mask, and the alignment starts from the masks." % shown)


def _header(path: Path, shown: str):
    """The image with its header read, so that shape and affine are known; no pixel data."""
    try:
        return _load(path)
    except Exception as exc:  # whatever nibabel raises for a damaged file
        raise TemplatesError("%s cannot be used: %s cannot be read as an image (%s)."
                             % (shown, path.name, str(exc) or type(exc).__name__)) from exc


def _table(picked, shown: str) -> None:
    try:
        picked.labels
    except Exception as exc:
        raise TemplatesError("%s cannot be used: %s cannot be read as a label table (%s)."
                             % (shown, picked.labels_path.name, str(exc) or type(exc).__name__)) from exc


def _usable_image(template, picked, shown: str) -> Path:
    """The template image for an alignment with atlas ``picked`` (or none).

    The grid rule of :func:`choices` and :func:`chosen`. Raises :class:`TemplatesError`.
    """
    _require_mask(template, shown)
    mask = _header(template.mask_path, shown)
    if picked is not None:
        if not _same_grid(mask, _header(picked.image_path, shown)):
            raise TemplatesError("%s cannot be used with atlas %s: the atlas and the brain mask are on "
                                 "different grids." % (shown, picked.name))
        _table(picked, shown)
    for path in template.image_paths:
        if _same_grid(_header(path, shown), mask):
            return path
    raise TemplatesError("%s cannot be used: none of its template images has the grid of the brain mask%s."
                         % (shown, "" if picked is None else " and the atlas"))


def _whole(tmpl, name: str, species: str, version: str, root) -> None:
    """Refuse a template that brkraw-tmpl does not find whole as registered; warnings pass."""
    findings = tmpl.verify(name, species=species, version=version, root=root)
    errors = [finding.message for finding in findings if finding.level.lower() == "error"]
    if errors:
        raise TemplatesError("%s/%s version %s cannot be used: %s. Register it again."
                             % (species, name, version, "; ".join(errors)))


def chosen(name: str, species: Optional[str] = None, version: Optional[str] = None,
           atlas: Optional[str] = None, root=None) -> Choice:
    """The files and label table of a template; the newest version unless one is named.

    One atlas is taken without being named; of several one has to be named. Every recorded file
    of the template is compared with its checksum, also those of atlases and resolutions that are
    not asked for. Raises :class:`TemplatesError` when the template cannot be used for an alignment.
    """
    tmpl = _tmpl()
    try:
        template = tmpl.load(name, species=species, version=version, root=root)
        folder = template.path
        shown = "%s/%s version %s" % (folder.parent.parent.name, folder.parent.name, folder.name)
        _whole(tmpl, folder.parent.name, folder.parent.parent.name, folder.name, root)
        _require_mask(template, shown)  # before the atlas: without a mask the atlas names do not matter
        picked = _pick_atlas(template, atlas, shown)
        image = _usable_image(template, picked, shown)
        used = [image, template.mask_path]
        labels: Tuple[Region, ...] = ()
        if picked is not None:
            used += [picked.image_path, picked.labels_path]
            labels = tuple(Region(int(row.number), row.name, row.color, row.hemisphere) for row in picked.labels)
        meta = template.metadata
        license_ = meta.get("license")
        return Choice(
            species=folder.parent.parent.name,
            name=folder.parent.name,
            version=folder.name,
            atlas=None if picked is None else picked.name,
            image_path=image,
            mask_path=template.mask_path,
            label_path=None if picked is None else picked.image_path,
            labels=labels,
            sha256={path.name: _sha256(path) for path in used},
            license=None if license_ is None else str(license_),
            authors=tuple(str(item) for item in meta.get("authors") or ()),
            references=tuple(str(item) for item in meta.get("references") or ()),
        )
    except TemplatesError:
        raise
    except Exception as exc:  # TemplateError of brkraw-tmpl, and whatever a damaged file raises
        raise TemplatesError(str(exc) or type(exc).__name__) from exc


def record(choice: Choice) -> Dict[str, Any]:
    """Plain values that name the choice; they can be written as JSON."""
    _tmpl()
    return {
        "species": choice.species,
        "name": choice.name,
        "version": choice.version,
        "atlas": choice.atlas,
        "sha256": dict(choice.sha256),
        "license": choice.license,
        "authors": list(choice.authors),
        "references": list(choice.references),
    }


def from_record(record: Mapping[str, Any], root=None) -> Found:
    """Find the template of :func:`record` again; never another one.

    When it is not in the library, or its files differ from the recorded checksums, ``choice``
    is None and ``reason`` says so.
    """
    _tmpl()
    keys = ("species", "name", "version", "sha256")
    if not isinstance(record, Mapping) or not all(record.get(key) for key in keys) \
            or not isinstance(record["sha256"], Mapping):
        return Found(None, "The record does not name a template: it needs species, name, version and sha256.")
    shown = "%s/%s version %s" % (record["species"], record["name"], record["version"])
    try:
        choice = chosen(record["name"], species=record["species"], version=record["version"],
                        atlas=record.get("atlas"), root=root)
    except TemplatesError as exc:
        return Found(None, "%s cannot be taken from the library: %s" % (shown, exc))
    then, now = dict(record["sha256"]), choice.sha256
    differing = sorted(name for name in set(then) | set(now) if then.get(name) != now.get(name))
    if differing:
        return Found(None, "The files of %s differ from the record: %s." % (shown, ", ".join(differing)))
    return Found(choice)


def sources(choice: Choice) -> Dict[str, str]:
    """The mapping for the ``sources=`` argument of ``register_to_atlas``.

    It names the template files used and, under ``template_library``, the library entry. The
    subject's own inputs are left as ``register_to_atlas`` records them.
    """
    _tmpl()
    entry = "brkraw-tmpl %s/%s version %s" % (choice.species, choice.name, choice.version)
    result = {"template": str(choice.image_path), "template_mask": str(choice.mask_path)}
    if choice.label_path is not None:
        result["labels"] = str(choice.label_path)
        entry += " atlas %s" % choice.atlas
    result["template_library"] = entry
    return result
