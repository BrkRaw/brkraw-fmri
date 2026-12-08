#!/usr/bin/env python3
"""Refuse a prerelease package version (main keeps only final releases).

Reads the version from pyproject.toml ([project] table) and exits 1 when it is not a final
X.Y.Z (a, b, rc, dev and post versions are not final). ``--version V`` overrides the read.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL_RE = re.compile(r"^v?\d+\.\d+\.\d+$")
PYPROJECT_RE = re.compile(r"^version\s*=\s*['\"]([^'\"]+)['\"]", re.MULTILINE)


def read_version(root: Path) -> Optional[str]:
    text = (root / "pyproject.toml").read_text(encoding="utf-8").lstrip("﻿")
    parts = re.split(r"^\[", text, flags=re.MULTILINE)
    text = "".join("[" + p for p in parts if p.startswith("project]"))
    m = PYPROJECT_RE.search(text)
    return m.group(1) if m else None


def is_final(version: str) -> bool:
    return bool(FINAL_RE.match(version.strip()))


def main(argv: Optional[List[str]] = None, root: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default=None, help="Version to check (default: read pyproject.toml)")
    args = parser.parse_args(argv)
    version = args.version if args.version is not None else read_version(root or REPO_ROOT)
    if not version:
        print("Main version check failed: no version found.", file=sys.stderr)
        return 1
    if not is_final(version):
        print(f"Main version check failed: {version!r} is not a final release; "
              "main keeps only final releases (prereleases live on release/X.Y.Z).", file=sys.stderr)
        return 1
    print(f"Main version check passed: {version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
