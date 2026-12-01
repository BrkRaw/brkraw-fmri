#!/usr/bin/env python3
"""Prepare a release locally: bump the version files and refresh contributors.

Changes (each only when the file exists; a missing optional file is skipped):

- ``src/brkraw_fmri/__init__.py``: ``__version__``
- ``pyproject.toml``: ``version`` of the [project] table
- ``CITATION.cff``: ``version:`` and ``date-released:``
- ``docs/index.md``: a "current pre-release / current release" line
- ``RELEASE_NOTES.md``: first heading, ``Date:`` line, ``## Unreleased`` heading

Runs no Git command and uses no network. All checks run before the first
write. ``--dry-run`` prints a diff and writes nothing. Afterwards
``scripts/update_contributors.py`` refreshes ``docs/dev/contributors.md``
(``--skip-contributors`` leaves it alone).
"""

from __future__ import annotations

import argparse
import datetime as dt
import difflib
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_REL = "src/brkraw_fmri/__init__.py"
PYPROJECT_REL = "pyproject.toml"
CITATION_REL = "CITATION.cff"
DOCS_INDEX_REL = "docs/index.md"
NOTES_REL = "RELEASE_NOTES.md"
CONTRIBUTORS_REL = "docs/dev/contributors.md"

VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")
INIT_RE = re.compile(r"^__version__(?:\s*:\s*[^=]+)?\s*=\s*['\"]([^'\"]+)['\"]\s*$", re.MULTILINE)
DOCS_LINE_RE = re.compile(
    r"This documentation describes brkraw-fmri \d+\.\d+ \(current (?:pre-release|release): [^)]+\)\."
)


class ReleasePrepError(Exception):
    pass


def parse_version(version: str) -> Tuple[str, Optional[str]]:
    match = VERSION_RE.match(version)
    if not match:
        raise ReleasePrepError(f"Version {version!r} is not X.Y.Z or X.Y.Z(a|b|rc)N (no leading 'v').")
    return f"{match.group(1)}.{match.group(2)}", match.group(4)


def _sub_once(pattern: str, repl: str, text: str, what: str, flags: int = 0) -> str:
    new_text, count = re.subn(pattern, lambda _m: repl, text, count=1, flags=flags)
    if count != 1:
        raise ReleasePrepError(f"Could not find {what}.")
    return new_text


def _project_table(text: str) -> Tuple[int, int]:
    start = re.search(r"^\[project\]\s*$", text, re.MULTILINE)
    if not start:
        raise ReleasePrepError(f"No [project] table in {PYPROJECT_REL}.")
    nxt = re.search(r"^\[", text[start.end():], re.MULTILINE)
    return start.end(), (start.end() + nxt.start() if nxt else len(text))


def read_pyproject_version(text: str) -> str:
    a, b = _project_table(text)
    m = re.search(r"^version\s*=\s*['\"]([^'\"]+)['\"]", text[a:b], re.MULTILINE)
    if not m:
        raise ReleasePrepError(f"No version in [project] of {PYPROJECT_REL}.")
    return m.group(1)


def update_pyproject(text: str, version: str) -> str:
    a, b = _project_table(text)
    body = _sub_once(r"^version\s*=\s*['\"][^'\"]+['\"]", f'version = "{version}"', text[a:b],
                     f"version in {PYPROJECT_REL}", flags=re.MULTILINE)
    return text[:a] + body + text[b:]


def update_init(text: str, version: str) -> str:
    return _sub_once(INIT_RE.pattern, f'__version__ = "{version}"', text,
                     f"__version__ in {INIT_REL}", flags=re.MULTILINE)


def update_citation(text: str, version: str, date: str) -> str:
    text = _sub_once(r"^version:\s*\"?[0-9A-Za-z.\-]+\"?\s*$", f'version: "{version}"', text,
                     f"version: in {CITATION_REL}", flags=re.MULTILINE)
    if re.search(r"^date-released:", text, re.MULTILINE):
        text = _sub_once(r"^date-released:.*$", f'date-released: "{date}"', text,
                         "date-released", flags=re.MULTILINE)
    return text


def update_docs_index(text: str, version: str) -> str:
    major_minor, pre = parse_version(version)
    kind = "pre-release" if pre else "release"
    return _sub_once(DOCS_LINE_RE.pattern,
                     f"This documentation describes brkraw-fmri {major_minor} (current {kind}: {version}).",
                     text, f"the version line in {DOCS_INDEX_REL}")


def update_release_notes(text: str, version: str, previous: str, date: str) -> str:
    lines = text.splitlines(keepends=True)
    if not lines or not re.match(r"^# Release v\S+\s*$", lines[0]):
        raise ReleasePrepError(f"{NOTES_REL} must start with a '# Release vX' heading.")
    lines[0] = f"# Release v{version}\n"
    first = next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))
    for i in range(1, first):
        if lines[i].startswith("Date:"):
            lines[i] = f"Date: {date}\n"
            break
    for i, l in enumerate(lines):
        if re.match(r"^## Unreleased\s*$", l, re.IGNORECASE):
            lines[i] = f"## Changes since {previous}\n"
    return "".join(lines)


def plan_release(root: Path, version: str, date: str) -> Tuple[str, Dict[str, Tuple[str, str]], List[str]]:
    parse_version(version)
    messages: List[str] = []

    def read(rel: str, required: bool) -> Optional[str]:
        path = root / rel
        if not path.is_file():
            if required:
                raise ReleasePrepError(f"Missing {rel}.")
            messages.append(f"Note: {rel} not present; skipped.")
            return None
        return path.read_text(encoding="utf-8")

    init = read(INIT_REL, True)
    pyproject = read(PYPROJECT_REL, True)
    assert init is not None and pyproject is not None
    previous = read_pyproject_version(pyproject)
    m = INIT_RE.search(init)
    if not m:
        raise ReleasePrepError(f"No __version__ in {INIT_REL}.")
    if m.group(1) != previous:
        raise ReleasePrepError(f"{INIT_REL} ({m.group(1)}) and {PYPROJECT_REL} ({previous}) differ.")
    if previous == version:
        raise ReleasePrepError(f"The version is already {version}.")
    old = {INIT_REL: init, PYPROJECT_REL: pyproject}
    new = {INIT_REL: update_init(init, version), PYPROJECT_REL: update_pyproject(pyproject, version)}
    text = read(CITATION_REL, False)
    if text is not None:
        old[CITATION_REL], new[CITATION_REL] = text, update_citation(text, version, date)
    text = read(NOTES_REL, False)
    if text is not None:
        old[NOTES_REL], new[NOTES_REL] = text, update_release_notes(text, version, previous, date)
    text = read(DOCS_INDEX_REL, False)
    if text is not None:
        old[DOCS_INDEX_REL] = text
        try:
            new[DOCS_INDEX_REL] = update_docs_index(text, version)
        except ReleasePrepError as exc:
            messages.append(f"Note: {exc} {DOCS_INDEX_REL} left unchanged.")
            new[DOCS_INDEX_REL] = text
    return previous, {r: (old[r], new[r]) for r in new if new[r] != old[r]}, messages


def main(argv: Optional[List[str]] = None, root: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="Release version, e.g. 0.1.0 or 0.1.0rc1 (no leading v)")
    parser.add_argument("--version", dest="version_opt", help="Same as the positional version")
    parser.add_argument("--date", default=None, help="Release date, YYYY-MM-DD (default: today)")
    parser.add_argument("--skip-contributors", action="store_true", help="Do not refresh the contributor page")
    parser.add_argument("--dry-run", action="store_true", help="Print the changes as a diff; write nothing")
    args = parser.parse_args(argv)
    version = args.version_opt or args.version
    if not version:
        parser.error("a version is required")
    root = root or REPO_ROOT
    date = args.date or dt.date.today().isoformat()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        print(f"error: --date must be YYYY-MM-DD, got {date!r}", file=sys.stderr)
        return 2
    try:
        previous, changes, messages = plan_release(root, version, date)
    except ReleasePrepError as exc:
        print(f"error: {exc} Nothing was written.", file=sys.stderr)
        return 1
    for message in messages:
        print(message)
    if args.dry_run:
        print(f"[dry-run] {previous} -> {version}; would update {len(changes)} file(s):")
        for rel, (o, n) in changes.items():
            sys.stdout.writelines(difflib.unified_diff(
                o.splitlines(keepends=True), n.splitlines(keepends=True),
                fromfile=f"a/{rel}", tofile=f"b/{rel}", n=0))
        if not args.skip_contributors:
            print(f"[dry-run] would refresh {CONTRIBUTORS_REL} with scripts/update_contributors.py")
        return 0
    for rel, (_o, n) in changes.items():
        (root / rel).write_text(n, encoding="utf-8")
        print(f"Updated {rel}")
    print(f"{previous} -> {version}")
    if not args.skip_contributors:
        out = root / CONTRIBUTORS_REL
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(root / "scripts" / "update_contributors.py"),
               "--source", "git", "--output", str(out)]
        if subprocess.run(cmd, cwd=str(root), check=False).returncode != 0:
            print("error: contributor refresh failed.", file=sys.stderr)
            return 1
        print(f"Updated {CONTRIBUTORS_REL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
