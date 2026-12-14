import json
import tempfile
import unittest
from pathlib import Path

from ops.kaggle import command, panel, worker_hint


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

    def test_private_worker_hint(self):
        (self.work / "worker.log").write_text("urllib.error.URLError: private-url")
        hint = worker_hint(self.work)
        self.assertIn("NETWORK", hint)
        self.assertNotIn("private-url", hint)

    def test_rescue_notebook(self):
        location = Path(__file__).resolve().parents[1] / "notebooks/kaggle_rescue.ipynb"
        cells = json.loads(location.read_text())["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        self.assertEqual(len(code), 10)
        self.assertTrue(code[1].endswith("--local"))
        self.assertTrue(code[-1].endswith("--repair"))
        self.assertNotIn("--drive", "".join(code[:7]))
        compile(code[6], "audio", "exec")

    def test_display(self):
        html = panel(dict(message="<b>test</b>", step=10, total=100, saved_step=8))
        self.assertIn("&lt;b&gt;", html)
        self.assertIn("width:10.0%", html)
        self.assertIn("Saved step", html)
