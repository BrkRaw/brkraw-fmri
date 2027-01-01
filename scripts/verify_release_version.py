#!/usr/bin/env python3
"""Check that a release tag is exactly the package version, Rust module included.

The tag must be X.Y.Z or X.Y.Z(a|b|rc)N, with no leading "v", and equal to the
version in ``pyproject.toml`` and ``__version__`` in ``src/brkraw_fmri/__init__.py``
of the checked-out commit. The Rust module is a file of the package, so
``src/accel/pyproject.toml``, ``src/accel/Cargo.toml`` and ``src/accel/Cargo.lock``
(Cargo form of the version) must carry the same version, and ``pyproject.toml``
must not depend on a package ``brkraw-fmri-accel``. Exit 0 when all of this holds,
1 otherwise. The tag comes from ``--tag`` or the ``TAG`` environment variable.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
INIT_REL = "src/brkraw_fmri/__init__.py"
PYPROJECT_REL = "pyproject.toml"
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")
INIT_RE = re.compile(r"^__version__(?:\s*:\s*[^=]+)?\s*=\s*['\"]([^'\"]+)['\"]", re.MULTILINE)
PYPROJECT_RE = re.compile(r"^version\s*=\s*['\"]([^'\"]+)['\"]", re.MULTILINE)

ACCEL_PYPROJECT_REL = "src/accel/pyproject.toml"
ACCEL_CARGO_REL = "src/accel/Cargo.toml"
ACCEL_LOCK_REL = "src/accel/Cargo.lock"
# A quoted requirement on a second package; the Rust module is a file of this one.
SECOND_NAME_RE = re.compile(r"""["']\s*brkraw[-_.]+fmri[-_.]+accel(?![\w.-])""", re.IGNORECASE)
# A comment or a string of a TOML file; a requirement in a comment does not count.
TOKEN_RE = re.compile(r"""#[^\n]*|"[^"\n]*"|'[^'\n]*'""")
# The ``version`` line of one table: [project], [package], and the module's own [[package]] in Cargo.lock.
_TABLE_VERSION = r"""[^\n]*\n(?:(?!\[)[^\n]*\n)*?version\s*=\s*["'](?P<version>[^"'\n]+)["']"""
ACCEL_PYPROJECT_RE = re.compile(r"^\[project\]" + _TABLE_VERSION, re.MULTILINE)
ACCEL_CARGO_RE = re.compile(r"^\[package\]" + _TABLE_VERSION, re.MULTILINE)
ACCEL_LOCK_RE = re.compile(
    r"""^\[\[package\]\]\nname = "brkraw-fmri-accel"\nversion = "(?P<version>[^"\n]+)\"""", re.MULTILINE
)


def cargo_version(version: str) -> str:
    """The release version in Cargo form: 0.2.0rc1 -> 0.2.0-rc.1, 0.2.0b1 -> 0.2.0-b.1.

    a, b and rc stay as they are: src/accel/src/lib.rs makes ``__version__`` from this form by
    leaving out the "-" and the ".".
    """
    match = re.match(r"^(\d+\.\d+\.\d+)(?:(a|b|rc)(\d+))?$", version)
    if not match:
        raise ValueError(f"{version!r} is not X.Y.Z or X.Y.Z(a|b|rc)N")
    base, pre, number = match.groups()
    return base if pre is None else f"{base}-{pre}.{number}"


# (file, pattern of its version line, form of the version in it)
ACCEL_FILES = (
    (ACCEL_PYPROJECT_REL, ACCEL_PYPROJECT_RE, str),
    (ACCEL_CARGO_REL, ACCEL_CARGO_RE, cargo_version),
    (ACCEL_LOCK_REL, ACCEL_LOCK_RE, cargo_version),
)


def find_second_name(text: str) -> Optional[str]:
    """The first requirement on ``brkraw-fmri-accel`` in the package's ``pyproject.toml``; None without one."""
    return next((token for token in TOKEN_RE.findall(text) if SECOND_NAME_RE.match(token)), None)


def check_accel(version: str, root: Path) -> Optional[str]:
    """Return None when every version of the Rust module is ``version`` and no second package is required."""
    wrong = []
    for rel, pattern, form in ACCEL_FILES:
        path = root / rel
        match = pattern.search(path.read_text(encoding="utf-8")) if path.is_file() else None
        got, want = match.group("version") if match else None, form(version)
        if got != want:
            wrong.append(f"the version in {rel} is {got!r}, expected {want!r}")
    second = find_second_name((root / PYPROJECT_REL).read_text(encoding="utf-8"))
    if second:
        wrong.append(f"{PYPROJECT_REL} depends on {second}, but the Rust module is part of this package")
    return "; ".join(wrong) or None


def _read(root: Path, rel: str, pattern: "re.Pattern[str]") -> Optional[str]:
    text = (root / rel).read_text(encoding="utf-8").lstrip("﻿")
    if rel == PYPROJECT_REL:
        # Only the [project] table counts.
        parts = re.split(r"^\[", text, flags=re.MULTILINE)
        text = "".join("[" + p for p in parts if p.startswith("project]"))
    match = pattern.search(text)
    return match.group(1) if match else None


def check(tag: str, root: Path) -> Optional[str]:
    """Return None when the tag matches, otherwise the reason."""
    if not VERSION_RE.match(tag):
        return f"tag {tag!r} is not X.Y.Z or X.Y.Z(a|b|rc)N without a leading 'v'"
    for rel, pattern in ((PYPROJECT_REL, PYPROJECT_RE), (INIT_REL, INIT_RE)):
        found = _read(root, rel, pattern)
        if found is None:
            return f"no version in {rel}"
        if found != tag:
            return f"tag {tag!r} does not match version {found!r} in {rel}"
    return check_accel(tag, root)


def main(argv: Optional[List[str]] = None, root: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=os.environ.get("TAG", ""), help="Tag to check (default: $TAG)")
    args = parser.parse_args(argv)
    reason = check(args.tag.strip(), root or REPO_ROOT)
    if reason:
        print(f"Release version check failed: {reason}.", file=sys.stderr)
        return 1
    print(f"Release version check passed: {args.tag.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
