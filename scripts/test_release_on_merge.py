"""Unit tests for release_on_merge.py (no network, no git)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import release_on_merge as rom  # noqa: E402

SHA = "a" * 40
OTHER_SHA = "b" * 40
BRANCH = "release/0.2.0"


def pull(number=1, base=BRANCH, sha=SHA, merged=True, labels=("release",)):
    return {
        "number": number,
        "base": {"ref": base},
        "merge_commit_sha": sha,
        "merged_at": "2027-01-01T00:00:00Z" if merged else None,
        "labels": [{"name": name} for name in labels],
    }


def released(pulls, branch=BRANCH, version="0.2.0rc1", tags=()):
    return rom.decide(pulls, SHA, branch, version, tags)[0]


class DecideTest(unittest.TestCase):
    def test_merged_and_labeled(self):
        self.assertTrue(released([pull()]))

    def test_no_label(self):
        release, reason = rom.decide([pull(labels=("bug",))], SHA, BRANCH, "0.2.0rc1", ())
        self.assertFalse(release)
        self.assertIn("label", reason)

    def test_not_merged(self):
        self.assertFalse(released([pull(merged=False)]))

    def test_another_commit(self):
        self.assertFalse(released([pull(sha=OTHER_SHA)]))

    def test_tag_exists(self):
        self.assertFalse(released([pull()], tags=("0.1.0", "0.2.0rc1")))

    def test_draft_pull_request_first(self):
        draft = pull(number=2, base="main", sha=OTHER_SHA, merged=False, labels=())
        self.assertTrue(released([draft, pull()]))

    def test_label_of_another_pull_request_does_not_count(self):
        draft = pull(number=2, base="main", sha=OTHER_SHA, merged=False)
        self.assertFalse(released([draft, pull(labels=())]))

    def test_another_base(self):
        self.assertFalse(released([pull(base="main")]))

    def test_prerelease_on_main(self):
        self.assertFalse(released([pull(base="main")], branch="main"))

    def test_final_on_main(self):
        self.assertTrue(released([pull(base="main")], branch="main", version="0.2.0"))

    def test_final_on_release_branch(self):
        self.assertTrue(released([pull()], version="0.2.0"))

    def test_version_and_branch_differ(self):
        self.assertFalse(released([pull()], version="0.3.0rc1"))

    def test_other_branch(self):
        self.assertFalse(released([pull(base="release/next")], branch="release/next"))

    def test_empty_list(self):
        self.assertFalse(released([]))

    def test_api_error_object_is_an_error(self):
        with self.assertRaises(ValueError):
            released({"message": "Not Found"})

    def test_missing_field_is_an_error(self):
        entry = pull()
        del entry["labels"]
        with self.assertRaises(ValueError):
            released([entry])


class MainTest(unittest.TestCase):
    def run_main(self, pulls_text):
        with tempfile.TemporaryDirectory() as tmp:
            pulls, tags = Path(tmp, "pulls.json"), Path(tmp, "tags.txt")
            pulls.write_text(pulls_text, encoding="utf-8")
            tags.write_text("0.1.0\n", encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = rom.main(["--pulls", str(pulls), "--tags", str(tags), "--sha", SHA,
                                 "--branch", BRANCH, "--version", "0.2.0rc1"])
        return code, out.getvalue(), err.getvalue()

    def test_output_lines_of_a_release(self):
        code, out, err = self.run_main(json.dumps([pull()]))
        self.assertEqual((code, out), (0, "release=true\ntag=0.2.0rc1\n"))
        self.assertIn("#1", err)

    def test_output_lines_without_release(self):
        code, out, _ = self.run_main("[]")
        self.assertEqual((code, out), (0, "release=false\ntag=\n"))

    def test_broken_json_is_an_error(self):
        code, out, err = self.run_main('[{"number": 1')
        self.assertEqual((code, out), (2, ""))
        self.assertIn("error:", err)

    def test_version_is_read_from_pyproject(self):
        self.assertRegex(rom.package_version(), rom.VERSION_RE)


if __name__ == "__main__":
    unittest.main()
