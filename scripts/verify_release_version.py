#!/usr/bin/env python3
"""Check that a release tag is exactly the package version.

The tag must be X.Y.Z or X.Y.Z(a|b|rc)N, with no leading "v", and equal to the
version in ``pyproject.toml`` and ``__version__`` in ``src/brkraw_fmri/__init__.py``
of the checked-out commit. Exit 0 when they match, 1 otherwise. The tag comes
from ``--tag`` or the ``TAG`` environment variable.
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
    return None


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
