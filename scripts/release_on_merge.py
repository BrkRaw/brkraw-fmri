#!/usr/bin/env python3
"""Decide whether a push releases (stdlib only, Python 3.10).

A push releases only when all of these hold:
- a pull request of the pushed commit is merged, has the pushed branch as its
  base, has the pushed sha as its merge_commit_sha and carries the label release;
- the tag of the package version does not exist;
- on main the version is final (X.Y.Z); on release/X.Y.Z the base version of
  the version is X.Y.Z. No other branch releases.

Standard output is for $GITHUB_OUTPUT (release=true|false and tag=); the reason
goes to standard error. Exit 0 for either decision, 2 when an input cannot be
read: a failed API call is never read as "no label".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import verify_release_version as vrv

LABEL = "release"
VERSION_RE = re.compile(r"^(\d+\.\d+\.\d+)(?:(?:a|b|rc)\d+)?$")
RELEASE_BRANCH_RE = re.compile(r"^release/(\d+\.\d+\.\d+)$")


def find_pull(pulls: list, sha: str, branch: str) -> Tuple[Optional[dict], str]:
    """The labeled pull request whose merge into ``branch`` made ``sha``, or None and why not."""
    # The list also holds open pull requests that merely contain the commit, in any position.
    merged = [
        p for p in pulls
        if p["merged_at"] and p["base"]["ref"] == branch and p["merge_commit_sha"] == sha
    ]
    if not merged:
        return None, f"no merged pull request into {branch} made commit {sha}"
    for pull in merged:
        if any(label["name"] == LABEL for label in pull["labels"]):
            return pull, ""
    numbers = ", ".join(f"#{p['number']}" for p in merged)
    return None, f"pull request {numbers} does not carry the label {LABEL}"


def decide(pulls: list, sha: str, branch: str, version: str, tags: Iterable[str]) -> Tuple[bool, str]:
    """Return (release, reason). Raises ValueError when ``pulls`` is not the API's list."""
    if not isinstance(pulls, list):
        raise ValueError("the pull request input is not a list")
    try:
        pull, why = find_pull(pulls, sha, branch)
    except (KeyError, TypeError) as e:
        raise ValueError(f"a pull request entry lacks an expected field: {e!r}") from e
    if pull is None:
        return False, why
    match = VERSION_RE.match(version)
    if not match:
        return False, f"version {version} is not X.Y.Z or X.Y.Z(a|b|rc)N"
    if version in set(tags):
        return False, f"tag {version} already exists"
    if branch == "main":
        if version != match.group(1):
            return False, f"version {version} is a prerelease and main keeps only final releases"
    else:
        on = RELEASE_BRANCH_RE.match(branch)
        if not on:
            return False, f"branch {branch} is neither main nor release/X.Y.Z"
        if on.group(1) != match.group(1):
            return False, f"version {version} does not belong to branch {branch}"
    return True, f"pull request #{pull['number']} with the label {LABEL} was merged into {branch}: release {version}"


def package_version() -> str:
    version = vrv._read(vrv.REPO_ROOT, vrv.PYPROJECT_REL, vrv.PYPROJECT_RE)
    if version is None:
        raise ValueError(f"no version in {vrv.PYPROJECT_REL}")
    return version


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pulls", required=True, type=Path,
                        help="file with the JSON of repos/<repo>/commits/<sha>/pulls")
    parser.add_argument("--sha", required=True, help="the pushed commit")
    parser.add_argument("--branch", required=True, help="the pushed branch")
    parser.add_argument("--tags", required=True, type=Path, help="file with the existing tags, one per line")
    parser.add_argument("--version", help="package version (default: the one in pyproject.toml)")
    args = parser.parse_args(argv)
    try:
        pulls = json.loads(args.pulls.read_text(encoding="utf-8"))
        tags = args.tags.read_text(encoding="utf-8").split()
        version = args.version or package_version()
        release, reason = decide(pulls, args.sha, args.branch, version, tags)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(reason, file=sys.stderr)
    print(f"release={'true' if release else 'false'}")
    print(f"tag={version if release else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
