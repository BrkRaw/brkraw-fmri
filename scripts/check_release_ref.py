#!/usr/bin/env python3
"""Refuse a release that is not on main (stdlib only, Python 3.9+).

Rules: the tag's commit must be an ancestor of, or equal to, the main ref. A final
version X.Y.Z also needs a prerelease tag X.Y.ZaN/bN/rcN on main history before it,
listed on TestPyPI (unless --skip-testpypi). A prerelease tag only gets the main check.
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

PROJECT = "brkraw-fmri"
FINAL_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
PRE_RE = re.compile(r"^v?(\d+\.\d+\.\d+)(?:a|b|rc)\d+$")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def is_ancestor(commit_ref, main_ref):
    return git("merge-base", "--is-ancestor", commit_ref, main_ref)[0] == 0


def tag_exists(tag):
    return git("rev-parse", "-q", "--verify", f"{tag}^{{commit}}")[0] == 0


def prerelease_tags(base):
    _, out = git("tag", "--list")
    tags = []
    for t in out.splitlines():
        m = PRE_RE.match(t)
        if m and m.group(1) == base:
            tags.append(t)
    return tags


def testpypi_versions(project):
    url = f"https://test.pypi.org/pypi/{project}/json"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return set(json.load(resp).get("releases", {}))


def fail(msg):
    print(f"refused: {msg}")
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--main-ref", default="origin/main")
    p.add_argument("--skip-testpypi", action="store_true")
    p.add_argument("--project", default=PROJECT)
    a = p.parse_args(argv)

    if not tag_exists(a.tag):
        return fail(f"tag {a.tag} not found")
    if not is_ancestor(f"{a.tag}^{{commit}}", a.main_ref):
        return fail(f"tag {a.tag} is not on {a.main_ref}")
    m = FINAL_RE.match(a.tag)
    if not m:
        print(f"ok: prerelease {a.tag} is on {a.main_ref}")
        return 0
    base = ".".join(m.groups())
    cands = [t for t in prerelease_tags(base)
             if is_ancestor(f"{t}^{{commit}}", f"{a.tag}^{{commit}}")]
    if not cands:
        return fail(f"final {a.tag} has no earlier prerelease tag {base}(a|b|rc)N")
    if a.skip_testpypi:
        print(f"ok: {a.tag} on {a.main_ref}; prerelease {cands[0]} accepted (TestPyPI not checked)")
        return 0
    try:
        listed = testpypi_versions(a.project)
    except (urllib.error.URLError, OSError, ValueError) as e:
        return fail(f"cannot read TestPyPI for {a.project}: {e}")
    for t in cands:
        if t.lstrip("v") in listed:
            print(f"ok: {a.tag} on {a.main_ref}; prerelease {t} accepted (on TestPyPI)")
            return 0
    return fail(f"no prerelease of {base} ({', '.join(cands)}) is listed on TestPyPI")


if __name__ == "__main__":
    sys.exit(main())
