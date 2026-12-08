#!/usr/bin/env python3
"""Refuse a release that is not on main or on its release branch (stdlib only, Python 3.9+).

Rules: main keeps only final releases. A prerelease tag's commit must be an ancestor of, or
equal to, <release-ref-prefix>X.Y.Z (X.Y.Z = the tag's base version); on main it is refused.
A final tag is accepted on that release ref or on the main ref.
A final version X.Y.Z also needs a prerelease tag X.Y.ZaN/bN/rcN before it, listed on
TestPyPI (unless --skip-testpypi). A prerelease tag only gets the ref check.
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
BASE_RE = re.compile(r"^v?(\d+\.\d+\.\d+)(?:(?:a|b|rc)\d+)?$")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def is_ancestor(commit_ref, main_ref):
    return git("merge-base", "--is-ancestor", commit_ref, main_ref)[0] == 0


def ref_exists(ref):
    return git("rev-parse", "-q", "--verify", f"{ref}^{{commit}}")[0] == 0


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


def tag_base_ref(tag, main_ref="origin/main", prefix="origin/release/"):
    """Ref a new tag is created at: the release branch tip when it exists, else main."""
    bm = BASE_RE.match(tag)
    if bm:
        ref = f"{prefix}{bm.group(1)}"
        if ref_exists(ref):
            return ref
    return main_ref


def fail(msg):
    print(f"refused: {msg}")
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--main-ref", default="origin/main")
    p.add_argument("--release-ref-prefix", default="origin/release/")
    p.add_argument("--print-base-ref", action="store_true",
                   help="print the ref to create the tag at and exit")
    p.add_argument("--skip-testpypi", action="store_true")
    p.add_argument("--project", default=PROJECT)
    a = p.parse_args(argv)

    if a.print_base_ref:
        print(tag_base_ref(a.tag, a.main_ref, a.release_ref_prefix))
        return 0
    if not tag_exists(a.tag):
        return fail(f"tag {a.tag} not found")
    bm = BASE_RE.match(a.tag)
    is_final = bool(FINAL_RE.match(a.tag))
    tried = []
    if bm:
        tried.append(f"{a.release_ref_prefix}{bm.group(1)}")
    if is_final:
        tried.append(a.main_ref)
    where = None
    for ref in tried:
        if ref_exists(ref) and is_ancestor(f"{a.tag}^{{commit}}", ref):
            where = ref
            break
    if where is None:
        if not is_final and ref_exists(a.main_ref) and is_ancestor(f"{a.tag}^{{commit}}", a.main_ref):
            return fail(f"prerelease {a.tag} is on {a.main_ref}; main keeps only final releases, "
                        f"prereleases are tagged on {a.release_ref_prefix}X.Y.Z")
        return fail(f"tag {a.tag} is not on {' or '.join(tried)}")
    m = FINAL_RE.match(a.tag)
    if not m:
        print(f"ok: prerelease {a.tag} is on {where}")
        return 0
    base = ".".join(m.groups())
    cands = [t for t in prerelease_tags(base)
             if is_ancestor(f"{t}^{{commit}}", f"{a.tag}^{{commit}}")]
    if not cands:
        return fail(f"final {a.tag} has no earlier prerelease tag {base}(a|b|rc)N")
    if a.skip_testpypi:
        print(f"ok: {a.tag} on {where}; prerelease {cands[0]} accepted (TestPyPI not checked)")
        return 0
    try:
        listed = testpypi_versions(a.project)
    except (urllib.error.URLError, OSError, ValueError) as e:
        return fail(f"cannot read TestPyPI for {a.project}: {e}")
    for t in cands:
        if t.lstrip("v") in listed:
            print(f"ok: {a.tag} on {where}; prerelease {t} accepted (on TestPyPI)")
            return 0
    return fail(f"no prerelease of {base} ({', '.join(cands)}) is listed on TestPyPI")


if __name__ == "__main__":
    sys.exit(main())
