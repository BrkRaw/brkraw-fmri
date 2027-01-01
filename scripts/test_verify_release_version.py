"""Tests of verify_release_version.py and of the versions release_prep.py sets (no network, no git)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import release_prep as rp  # noqa: E402
import verify_release_version as vrv  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FILES = ("pyproject.toml", "src/brkraw_fmri/__init__.py", "src/accel/pyproject.toml",
         "src/accel/Cargo.toml", "src/accel/Cargo.lock")


@pytest.fixture
def root(tmp_path):
    for rel in FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text((REPO / rel).read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


def prepare(root, version):
    assert rp.main([version, "--skip-contributors", "--date", "2000-01-01"], root=root) == 0


def replace(root, rel, old, new):
    text = (root / rel).read_text(encoding="utf-8")
    assert text.count(old) == 1, (rel, old)
    (root / rel).write_text(text.replace(old, new), encoding="utf-8")


def test_the_versions_of_this_checkout_agree():
    version = vrv._read(REPO, vrv.PYPROJECT_REL, vrv.PYPROJECT_RE)
    assert vrv.check(version, REPO) is None


@pytest.mark.parametrize("version, cargo", [
    ("9.8.7a1", "9.8.7-a.1"), ("9.8.7b4", "9.8.7-b.4"), ("9.8.7rc12", "9.8.7-rc.12"), ("9.8.7", "9.8.7")])
def test_one_command_changes_them_all(root, version, cargo):
    before = {rel: (root / rel).read_text(encoding="utf-8").splitlines() for rel in FILES}
    prepare(root, version)
    assert vrv.main(["--tag", version], root=root) == 0
    assert vrv.cargo_version(version) == cargo
    changed = {rel: [new for old, new in zip(before[rel], (root / rel).read_text(encoding="utf-8").splitlines())
                     if old != new] for rel in FILES}
    assert changed == {
        "pyproject.toml": [f'version = "{version}"'],
        "src/brkraw_fmri/__init__.py": [f'__version__ = "{version}"'],
        "src/accel/pyproject.toml": [f'version = "{version}"'],
        "src/accel/Cargo.toml": [f'version = "{cargo}"'],
        "src/accel/Cargo.lock": [f'version = "{cargo}"'],
    }
    # lib.rs makes __version__ from the Cargo form in this way
    assert cargo.replace("-", "").replace(".", "") == version.replace(".", "")


@pytest.mark.parametrize("rel, old, new", [
    ("pyproject.toml", 'version = "9.8.7b4"', 'version = "9.8.7b3"'),
    ("src/brkraw_fmri/__init__.py", "9.8.7b4", "9.8.7b3"),
    ("src/accel/pyproject.toml", "9.8.7b4", "9.8.7b3"),
    ("src/accel/Cargo.toml", "9.8.7-b.4", "9.8.7-beta.4"),
    ("src/accel/Cargo.lock", "9.8.7-b.4", "9.8.7-b.3"),
])
def test_a_tag_with_one_version_different_is_refused(root, capsys, rel, old, new):
    prepare(root, "9.8.7b4")
    replace(root, rel, old, new)
    assert vrv.main(["--tag", "9.8.7b4"], root=root) == 1
    assert rel in capsys.readouterr().err


@pytest.mark.parametrize("rel", FILES[2:])
def test_a_missing_file_of_the_module_is_refused(root, rel):
    (root / rel).unlink()
    assert rel in vrv.check(vrv._read(root, vrv.PYPROJECT_REL, vrv.PYPROJECT_RE), root)
    assert rp.main(["9.8.7", "--skip-contributors"], root=root) == 1


@pytest.mark.parametrize("line", [
    '"brkraw-fmri-accel==9.8.7b4", ', "'brkraw_fmri.Accel; sys_platform == \"linux\"', ", '"brkraw-fmri-accel", '])
@pytest.mark.parametrize("before", ['    "nibabel",\n', "report = ["])
def test_a_dependency_on_a_second_package_is_refused(root, capsys, before, line):
    prepare(root, "9.8.7b4")
    replace(root, "pyproject.toml", before, before + line)
    assert vrv.main(["--tag", "9.8.7b4"], root=root) == 1
    assert "depends on" in capsys.readouterr().err
    texts = {rel: (root / rel).read_text(encoding="utf-8") for rel in FILES}
    assert rp.main(["9.8.7", "--skip-contributors"], root=root) == 1
    assert texts == {rel: (root / rel).read_text(encoding="utf-8") for rel in FILES}


def test_a_comment_or_a_longer_name_is_no_dependency():
    text = 'a = 1  # "brkraw-fmri-accel"\nb = ["brkraw-fmri-accelerate", "brkraw"]\n'
    assert vrv.find_second_name(text) is None
