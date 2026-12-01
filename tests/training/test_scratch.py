"""Scratch directory lifecycle (no model or GPU required)."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_target


class ScratchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.enterContext(patch.object(test_target, "ROOT", self.root))

    def test_success_removes_scratch_not_link_target(self):
        keep = self.root / "keep"
        keep.write_text("unchanged")
        with test_target.owned_scratch() as path:
            nested = path / "nested"
            nested.mkdir()
            (nested / "link").symlink_to(keep)
        self.assertFalse(path.exists())
        self.assertEqual(keep.read_text(), "unchanged")

    def test_failure_keeps_diagnostics(self):
        with self.assertRaises(RuntimeError):
            with test_target.owned_scratch() as path:
                (path / "diagnostic").touch()
                raise RuntimeError("validation failed")
        self.assertTrue((path / "diagnostic").is_file())

    def test_replaced_root_is_never_cleaned(self):
        for symlink in (True, False):
            with self.subTest(symlink=symlink), self.assertRaisesRegex(AssertionError, "replaced"):
                with test_target.owned_scratch() as path:
                    original = path.with_name(path.name + "-original")
                    path.rename(original)
                    other = self.runs / "d5-target-other" if symlink else path
                    other.mkdir()
                    if symlink:
                        path.symlink_to(other, target_is_directory=True)
                    (other / "keep").touch()
            self.assertTrue((other / "keep").is_file())


if __name__ == "__main__":
    unittest.main()
