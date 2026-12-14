import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from ops.cloud import sha
from ops.review import files, inputs, summarize


class ReviewTests(unittest.TestCase):
    def test_summary_separates_empty_and_repeated_output(self):
        examples = [{"reference": "abc", "decoded": s} for s in ("", "ab", "ab")]
        result = summarize({"hi_in": {"examples": examples, "n": 3}})["hi_in"]
        self.assertEqual(result["empty"], 1)
        self.assertEqual(result["unique"], 2)
        self.assertEqual(result["symbols"], 2)
        self.assertAlmostEqual(result["length_ratio"], 4 / 9)
        self.assertNotIn("examples", result)

    def test_read_only_restore_does_not_overwrite_weights(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            work = Path(temp)
            (work / "weights").mkdir()
            scratch = work / "scratch"
            scratch.mkdir()
            paths = files(work)
            for p in paths.values():
                p.write_bytes(b"checkpoint")
            state = {
                "hours": 5,
                "packs": [{"sha": "a"}],
                "weights": {p.name: {"sha": sha(p)} for p in paths.values()},
            }
            paths["latest"].write_bytes(b"different local step")
            drive = Mock()
            drive.read.return_value = state
            drive.get.side_effect = lambda entry, p: p.write_bytes(b"checkpoint")
            with patch("ops.review.restore_data") as restore:
                root, found = inputs(work, scratch, drive)
                restore.assert_called_once_with(scratch, drive, state, renew_lease=False)
            self.assertEqual(root, scratch)
            self.assertEqual(found["latest"].read_bytes(), b"checkpoint")
            self.assertEqual(paths["latest"].read_bytes(), b"different local step")
            self.assertEqual(found["best"], paths["best"])
            drive.publish.assert_not_called()
            drive.acquire.assert_not_called()

    def test_matching_local_data_avoids_download(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "weights").mkdir()
            paths = files(work)
            for p in paths.values():
                p.write_bytes(b"ckpt")
            (work / "drive-data.json").write_text(json.dumps(["a"]))
            (work / "clips/ab").mkdir(parents=True)
            (work / "clips/ab/abcd.flac").touch()
            for part in ("train", "dev"):
                (work / f"5-{part}.jsonl").write_text(json.dumps(["hi_in", "abcd"]))
            drive = Mock()
            drive.read.return_value = {
                "hours": 5,
                "packs": [{"sha": "a"}],
                "weights": {p.name: {"sha": sha(p)} for p in paths.values()},
            }
            root, _ = inputs(work, work / "scratch", drive)
            self.assertEqual(root, work)
            drive.get.assert_not_called()
