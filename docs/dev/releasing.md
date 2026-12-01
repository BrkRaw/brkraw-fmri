# Releasing

This page is the release standard for brkraw-fmri. It follows the unified BrkRaw
release process; brkraw is the reference implementation.

brkraw-fmri is a private repository. Publishing is therefore **dispatch-only**:
no workflow runs on a plain push or a tag push, and every publishing step is
started by hand with `workflow_dispatch` (or by the merge trigger once the
release workflows are added).

## Release flow

1. **Prepare.** Run `scripts/release_prep.py <version>` (a dry-run mode is
   supported). It bumps the version everywhere it lives (`pyproject.toml` and
   `__version__`, kept equal), updates `CITATION.cff` version and date, the
   README citation and BibTeX block, the Zenodo DOI badge, the docs index
   version and the `RELEASE_NOTES.md` section, and refreshes the contributor
   list through `scripts/update_contributors.py`.
2. **Release PR.** Open a pull request labelled `release` and merge it to
   `main`. `release_on_merge.yml` detects the version change and starts the
   release after `scripts/verify_release_version.py` confirms that the tag
   equals the package version.
3. **Tag and GitHub Release.** `release.yml` (dispatch and merge trigger only)
   creates the bare tag `X.Y.Z` or `X.Y.ZrcN` (no `v` prefix) and a GitHub
   Release, marked prerelease for `a`, `b` and `rc` versions.
4. **Publish.** `publish.yml` uses trusted publishing (no API tokens).
5. **Docs.** `docs.yml` deploys to gh-pages for a final release only, never for
   a prerelease. `docs-check.yml` builds the docs on pull requests.
6. **CI.** `ci.yml` runs tests on pull requests and `main`. Jobs that publish
   or deploy carry the guard `if: github.repository == 'BrkRaw/brkraw-fmri'`.

## TestPyPI and PyPI

| Release kind | Example tag | Target | GitHub environment |
| --- | --- | --- | --- |
| Prerelease (a/b/rc) | `0.1.0rc1` | TestPyPI | `testpypi` |
| Final | `0.1.0` | PyPI | `pypi` |

While the repository is private, run `publish.yml` manually from the Actions tab
and pick the matching environment.

## Contributor list

`scripts/update_contributors.py` regenerates the contributor list in
`docs/dev/contributors.md`. `release_prep.py` calls it, so every release PR
carries a current contributor list.

## One-time settings (repository owner)

- Register a trusted publisher on PyPI and TestPyPI for the package, pointing to
  the repository and the workflow file `publish.yml`.
- Create the GitHub environments `testpypi` and `pypi`.
- Never store secrets or tokens in files.

## Current status

Only `scripts/verify_release_version.py` exists in this repository today. The
other scripts and workflows named above are added by sibling work items of the
same goal; until then, follow the flow by hand and keep the versions equal.
