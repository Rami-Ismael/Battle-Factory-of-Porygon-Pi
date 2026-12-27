"""Unit tests for tools/check_ci_tests.py."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import check_ci_tests as mod


class CheckCiTestsUnitTests(unittest.TestCase):
    def _make_repo(self, root: Path, files: list[str], ci: list[str], local: list[str]) -> None:
        scripts = root / "code" / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        for name in files:
            (scripts / name).write_text("", encoding="utf-8")
        (scripts / "ci_tests.txt").write_text("\n".join(ci) + "\n", encoding="utf-8")
        (scripts / "local_only_tests.txt").write_text("\n".join(local) + "\n", encoding="utf-8")

    def test_clean_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root, ["test_a.py", "test_b.py"], ["test_a.py"], ["test_b.py"])
            self.assertEqual(mod.check_ci_tests(root), [])

    def test_unregistered_test_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root, ["test_a.py", "test_new.py"], ["test_a.py"], [])
            errors = mod.check_ci_tests(root)
            self.assertEqual(len(errors), 1)
            self.assertIn("test_new.py", errors[0])

    def test_overlap_duplicate_and_stale_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(
                root,
                ["test_a.py"],
                ["test_a.py", "test_a.py", "test_gone.py"],
                ["test_a.py"],
            )
            errors = mod.check_ci_tests(root)
            joined = "\n".join(errors)
            self.assertIn("Duplicate", joined)
            self.assertIn("both", joined)
            self.assertIn("test_gone.py", joined)

    def test_actual_repo_passes(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.assertEqual(mod.check_ci_tests(repo_root), [])


if __name__ == "__main__":
    unittest.main()
