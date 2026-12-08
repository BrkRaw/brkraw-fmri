"""Unit tests for check_main_version.py."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import check_main_version as cmv  # noqa: E402


def test_final_passes():
    assert cmv.main(["--version", "0.5.0"]) == 0


@pytest.mark.parametrize("v", ["0.5.0a1", "0.5.0b2", "0.5.0rc1", "0.5.0.dev1", "0.5.0.post1"])
def test_not_final_fails(v, capsys):
    assert cmv.main(["--version", v]) == 1
    assert "final" in capsys.readouterr().err


def test_reads_pyproject(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\nversion = "0.5.0b1"\n')
    assert cmv.main([], root=tmp_path) == 1
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\nversion = "0.5.0"\n')
    assert cmv.main([], root=tmp_path) == 0
