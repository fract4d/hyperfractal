import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.export_compiler_corpus import check, encode


class CorpusDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "tests" / "compiler_corpus" / "manifest.json"
        cls.manifest = json.loads(path.read_text())

    def assert_drift(self, changed):
        with tempfile.TemporaryDirectory(prefix="hyperfractal-corpus-") as directory:
            output = Path(directory)
            original = {"manifest.json": encode(self.manifest)}
            (output / "manifest.json").write_bytes(original["manifest.json"])
            self.assertTrue(check(output, original))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertFalse(check(output, {"manifest.json": encode(changed)}))
            self.assertIn("Corpus mismatch: manifest.json", errors.getvalue())

    def test_missing_entry_is_detected(self):
        changed = copy.deepcopy(self.manifest)
        changed["files"][0]["entries"].pop()
        self.assert_drift(changed)

    def test_new_analysis_failure_is_detected(self):
        changed = copy.deepcopy(self.manifest)
        entry = next(entry for file in changed["files"] for entry in file["entries"]
                     if entry["analyze"]["status"] == "success")
        entry["analyze"]["status"] = "diagnostic"
        entry["analyze"]["diagnostics"] = ["Unexpected failure"]
        self.assert_drift(changed)

    def test_unexpectedly_passing_diagnostic_is_detected(self):
        changed = copy.deepcopy(self.manifest)
        entry = next(entry for file in changed["files"] for entry in file["entries"]
                     if entry["analyze"]["status"] == "diagnostic")
        entry["analyze"]["status"] = "success"
        entry["analyze"]["diagnostics"] = []
        self.assert_drift(changed)


if __name__ == "__main__":
    unittest.main()
