# Releasing

This page is the release standard for brkraw-fmri. It follows the unified BrkRaw
release process; brkraw is the reference implementation.

brkraw-fmri is a private repository. A release starts when a pull request with
the label `release` is merged and the conditions of step 3 below hold
(`release_on_merge.yml`), or by hand with `workflow_dispatch`. A push without
such a merge and a tag push release nothing.

## Release flow

1. **Prepare.** Run `scripts/release_prep.py <version>`. Use `--dry-run` to
   preview the changes. The script sets the version in `pyproject.toml`,
   `src/brkraw_fmri/__init__.py` and the Rust module's files under `src/accel/`
   (`pyproject.toml`, `Cargo.toml` and `Cargo.lock`). It updates the version and
   date in `CITATION.cff`, the release headings and date in `RELEASE_NOTES.md`
   and the version in `docs/index.md`. Unless you pass `--skip-contributors`,
   it runs `scripts/update_contributors.py` to refresh the contributor list.
2. **Release PR.** Open a pull request labeled `release` and merge it to
   `main` (or to `release/X.Y.Z`, see below).
3. **Tag and GitHub Release.** No further step is needed after the merge.
   `release_on_merge.yml` runs on every push to `main` and `release/**` and
   releases only when a merged pull request into that branch made the pushed
   commit and carries the label `release`, the tag of the package version does
   not exist, and the version fits the branch: final (`X.Y.Z`) on `main`, base
   version `X.Y.Z` on `release/X.Y.Z` (`scripts/release_on_merge.py`). When one
   of these does not hold, it ends without a tag and without a release, and its
   log says why. It checks the commit with `scripts/verify_release_version.py`
   and `scripts/check_release_ref.py`, pushes the tag on that commit and starts
   the Create Release workflow (`release.yml`) from the tag. That creates a
   GitHub Release, marked prerelease for `a`, `b` and `rc` versions, and starts
   `publish.yml`.

   The second way is the form: run `release.yml` from the Actions tab with the
   tag `X.Y.Z` or `X.Y.ZrcN` (no `v` prefix). For a candidate, run it from the
   release branch. When the tag does not exist yet, the workflow runs
   `scripts/verify_release_version.py` and creates it at the tip of
   `origin/release/X.Y.Z` if that branch exists, else at `origin/main`
   (`scripts/check_release_ref.py --print-base-ref` names the ref). The check
   of the branch runs only after the tag was pushed. So never use the form for
   a candidate whose branch `release/X.Y.Z` does not exist: when `main` has
   that version, the tag of the candidate is made on `main` and pushed, and
   then the run always stops, because `scripts/check_release_ref.py` accepts a
   prerelease tag only on its release branch. The tag stays and has to be
   deleted by the repository owner before a merge can release that version.
   Use the form also when the tag was pushed but `release.yml` did not start:
   running the merge workflow again does nothing once the tag exists.
4. **Publish.** `publish.yml` uses trusted publishing (no API tokens). It
   calls `accel-wheels.yml`, which builds the seven files of the release: the
   general wheel (`py3-none-any`, numpy only), the sdist, and five platform
   wheels with the Rust module (Linux x86_64 and aarch64, macOS Intel and Apple
   silicon, Windows 64-bit). `scripts/build_accel.py` makes each platform wheel
   from the general wheel and one compiled file.
   `scripts/check_release_files.py` checks the seven files, and one job uploads
   them as the one project `brkraw-fmri`.
5. **Docs.** `docs.yml` runs when a final release is published or when you
   start it by hand. It skips prereleases. After `release.yml` publishes a
   final release, start `docs.yml` by hand from the Actions tab. GitHub does
   not trigger another workflow for a release published with `GITHUB_TOKEN`.
   The workflow deploys the pages to the `brkraw-fmri` folder on the `main`
   branch of `BrkRaw/brkraw.github.io`. `docs-check.yml` builds the docs on
   pull requests that change the docs, `mkdocs.yml` or the check workflow.
6. **CI.** On pull requests and pushes to `main`, `ci.yml` runs tests on
   Python 3.9 with the Rust module and Python 3.12 with numpy only. The team
   runs the other combinations on its own computers before each push.
   Only the `tag_release` job in `release_on_merge.yml` and the `build` job in
   `docs.yml` check that `github.repository == 'BrkRaw/brkraw-fmri'`.
   You can start `release.yml` and `publish.yml` only by hand or from another
   workflow via `workflow_dispatch`.

## Release branches

A release can be cut from `main` or from a per-version branch `release/X.Y.Z`.
Both are accepted; the steps below describe the branch model.

1. **Create the branch.** Create `release/X.Y.Z` from `main`. For a patch line,
   create it from the `X.Y.(Z-1)` tag. The owner may name any earlier tag
   instead.
2. **Changes by pull request.** Changes for that version reach `release/X.Y.Z`
   only by pull request. Run `scripts/release_prep.py <version>` on the branch.
3. **Prereleases.** A prerelease `X.Y.ZaN`, `X.Y.ZbN` or `X.Y.ZrcN` is a tag on
   `release/X.Y.Z`. It is published as a GitHub pre-release and to TestPyPI
   (`release.yml`, then `publish.yml` with the `testpypi` environment).
4. **Final release.** The final `X.Y.Z` tag is made on `release/X.Y.Z` and
   published to PyPI (`publish.yml` with the `pypi` environment).
5. **Merge back.** Afterwards merge `release/X.Y.Z` to `main` by pull request
   and delete the branch.

`scripts/check_release_ref.py` accepts a tag whose commit is on
`origin/release/X.Y.Z` (X.Y.Z is the tag's base version, so `0.5.0b2` and
`0.5.0` both map to `release/0.5.0`); a final tag may be on the main ref
instead. Use `--release-ref-prefix` to change the default prefix
`origin/release/`. If the release branch no longer exists, a final tag is
checked against the main ref only, and a prerelease tag is refused.
`release.yml` and `publish.yml` fetch the release branches before this check
and run it against `origin/main`. A final version also needs an earlier
prerelease tag `X.Y.ZaN`, `bN` or `rcN` that is listed on TestPyPI (unless
`--skip-testpypi` is given); a prerelease tag only gets the ref check.

## Main keeps only final releases

`main` holds only the last final release. New work goes to `release/X.Y.Z`.
Prereleases (`aN`, `bN`, `rcN`) are tags on `release/X.Y.Z` and never reach
`main`. After the final `X.Y.Z` is tagged on `release/X.Y.Z`, the branch is
merged to `main` by pull request and deleted.

- `scripts/check_release_ref.py` accepts a prerelease tag only when its commit
  is on `origin/release/X.Y.Z`; on `main` it is refused. A final tag is accepted
  on the release branch or on the main ref.
- The CI job `main-final-only` runs on pull requests with base `main` and runs
  `python3 scripts/check_main_version.py`, which fails when the package version
  is a prerelease.
- Merge, squash and rebase merges are all recognized: `release_on_merge.yml`
  looks up the pull requests of the pushed commit through the API and compares
  their merge commit with it, so it does not depend on a "Merge pull request"
  message. On `main` it never tags a prerelease version.

## TestPyPI and PyPI

| Release kind | Example tag | Target | GitHub environment |
| --- | --- | --- | --- |
| Prerelease (a/b/rc) | `0.1.0rc1` | TestPyPI | `testpypi` |
| Final | `0.1.0` | PyPI | `pypi` |

`release.yml` starts `publish.yml` with the matching target. If it did not, or
the run failed before any file was uploaded, run `publish.yml` from the Actions
tab with the tag and the matching target. A new run stops when a file of the
version is already on the index; finish a partly done upload with "Re-run failed
jobs" on the same run.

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

This repository has these release files today:

- `scripts/check_release_ref.py`, with its tests in
  `scripts/test_check_release_ref.py`: refuses a tag that is on neither the main
  ref nor `release/X.Y.Z`.
- `scripts/verify_release_version.py`: checks that the tag equals the package
  version in `pyproject.toml` and `__version__`.
- `scripts/release_prep.py` and `scripts/update_contributors.py`.
- `.github/workflows/release.yml` (Create Release) and
  `.github/workflows/publish.yml` (Publish Package), both dispatch-only.
- `.github/workflows/release_on_merge.yml` (Release On Merge), with
  `scripts/release_on_merge.py` and its tests in
  `scripts/test_release_on_merge.py`.
- `.github/workflows/accel-wheels.yml` (Release files), with
  `scripts/build_accel.py`, `scripts/check_accel.py` and
  `scripts/check_release_files.py`.
- `.github/workflows/ci.yml`, `docs.yml` and `docs-check.yml`.

A merged pull request with the label `release` releases when the conditions of
step 3 hold. Merging the release branch back to `main` after the final tag
releases nothing, because the tag exists. The form of `release.yml` is the
second way.
