"""Unit tests for check_release_ref.py (temporary git repository, no network)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import check_release_ref as crr  # noqa: E402


def run(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"})


def commit(cwd, name):
    (Path(cwd) / name).write_text(name)
    run(cwd, "add", name)
    run(cwd, "commit", "-m", name)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    run(tmp_path, "init", "-b", "main")
    commit(tmp_path, "a")
    run(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def on_release(repo, ver, *tags):
    run(repo, "checkout", "-b", f"release/{ver}", "main")
    for i, t in enumerate(tags):
        commit(repo, f"{ver}-{i}")
        run(repo, "tag", t)
    run(repo, "update-ref", f"refs/remotes/origin/release/{ver}", "HEAD")
    run(repo, "checkout", "main")


def test_prerelease_on_release_branch(repo, capsys):
    on_release(repo, "0.5.0", "0.5.0b2")
    assert crr.main(["--tag", "0.5.0b2"]) == 0
    assert "origin/release/0.5.0" in capsys.readouterr().out


def test_final_on_release_branch_with_prerelease(repo):
    on_release(repo, "0.5.0", "0.5.0b1", "0.5.0")
    assert crr.main(["--tag", "0.5.0", "--skip-testpypi"]) == 0


def test_tag_on_neither_refused(repo, capsys):
    run(repo, "checkout", "-b", "other")
    commit(repo, "x")
    run(repo, "tag", "0.5.0b1")
    assert crr.main(["--tag", "0.5.0b1"]) == 1
    out = capsys.readouterr().out
    assert "origin/release/0.5.0" in out


def test_wrong_release_branch_refused(repo):
    on_release(repo, "0.6.0", "0.5.0b1")
    assert crr.main(["--tag", "0.5.0b1"]) == 1


def test_prerelease_on_main_refused(repo, capsys):
    run(repo, "tag", "0.5.0b1")
    assert crr.main(["--tag", "0.5.0b1"]) == 1
    assert "main keeps only final releases" in capsys.readouterr().out


def test_final_on_main(repo):
    run(repo, "tag", "0.5.0b1")
    run(repo, "tag", "0.5.0")
    assert crr.main(["--tag", "0.5.0", "--skip-testpypi"]) == 0


def test_tag_base_ref(repo, capsys):
    assert crr.tag_base_ref("0.5.0b1") == "origin/main"
    on_release(repo, "0.5.0", "0.5.0b1")
    assert crr.tag_base_ref("0.5.0b2") == "origin/release/0.5.0"
    assert crr.tag_base_ref("0.6.0") == "origin/main"
    assert crr.main(["--tag", "0.5.0", "--print-base-ref"]) == 0
    assert capsys.readouterr().out.strip() == "origin/release/0.5.0"
