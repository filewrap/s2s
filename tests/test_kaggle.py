import json
import tempfile
import unittest
from pathlib import Path

from ops.kaggle import command, panel


class KaggleSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def prepared(self):
        for f in ("5-train.jsonl", "5-dev.jsonl", "pool.sqlite"):
            (self.work / f).touch()
        (self.work / "clips").mkdir()

    def test_cpu_prepares_first(self):
        self.assertIn("--prepare-only", command(self.work, False, 2, False, 5))
        with self.assertRaisesRegex(RuntimeError, "Data missing"):
            command(self.work, True, 2, False, 5)
        self.prepared()
        self.assertEqual(command(self.work, True, 2, False, 5)[-2:], ["--steps", "100"])

    def test_explicit_resume_never_restarts_from_zero(self):
        self.prepared()
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            command(self.work, True, 2, True, 5)
        (self.work / "status.json").write_text(json.dumps({"saved_step": 42}))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            command(self.work, True, 2, False, 5)
        (self.work / "weights").mkdir()
        (self.work / "weights/5-previous.pt").touch()
        resumed = command(self.work, True, 2, True, 5)
        self.assertNotIn("--steps", resumed)
        self.assertEqual(resumed[resumed.index("--budget-hours") + 1], "2")
        with self.assertRaisesRegex(RuntimeError, "GPU"):
            command(self.work, False, 2, True, 5)
        with self.assertRaisesRegex(RuntimeError, "Data missing"):
            command(self.work, True, 2, True, 25)

    def test_display(self):
        html = panel(dict(message="<b>test</b>", step=10, total=100, saved_step=8))
        self.assertIn("&lt;b&gt;", html)
        self.assertIn("width:10.0%", html)
        self.assertIn("Saved step", html)
