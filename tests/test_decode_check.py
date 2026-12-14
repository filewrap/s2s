import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile
import torch

from ops import decode_check as d
from voice.models import ASR
from voice.text import IDS


class DecodeCheck(unittest.TestCase):
    def setUp(self):
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))

    def test_alignment(self):
        for r, h, expected in [
            ("हल", "", (2, 2, 0)),
            ("abc", "abdc", (1, 0, 1)),
            ("abc", "adc", (1, 0, 0)),
            ("a a", "aa", (1, 1, 0)),
        ]:
            self.assertEqual(d.edits(r, h), expected)

    def test_penalties_preserve_original_and_ctc_repeats(self):
        scores = torch.full((5, len(IDS)), -10.0)
        scores[range(5), [IDS["a"], IDS["a"], 0, IDS["a"], IDS[" "]]] = 0
        scores[-1, IDS["b"]] = -0.2
        original = scores.clone()
        self.assertEqual(d.decode(scores, d.BASE), "aa")
        self.assertEqual(d.decode(scores, (0, 0.5)), "aab")
        self.assertTrue(torch.equal(original, scores))

    def test_gain_regression_and_mismatch(self):
        scores = torch.full((1, len(IDS)), -10.0)
        scores[0, 0] = 0
        scores[0, IDS["a"]] = -0.2
        train = {g: [("a", scores)] for g in d.GROUPS}
        expected = {g: {"cer": 1} for g in d.GROUPS}
        self.assertEqual(d.compare(train, train, expected), "DECODE_GAIN")
        dev = dict(train, en_us=[("", scores), ("a", scores)] + [("", scores)])
        self.assertEqual(d.compare(train, dev, expected), "MIXED")
        expected["hi_in"]["cer"] = 0
        self.assertEqual(d.compare(train, train, expected), "BASELINE_MISMATCH")

    def test_reject_wrong_source_or_busy_before_download(self):
        for fails, problem in [
            ({"source": "wrong"}, "SOURCE_MISMATCH"),
            ({"expires": 1e12}, "BUSY"),
        ]:
            drive = Mock()
            drive.read.side_effect = [{}, fails]
            with self.assertRaisesRegex(d.SetupIssue, problem):
                d.snapshot(drive, None, "cpu")
            drive.get.assert_not_called()

    def test_read_only_full_run_with_synthetic_audio(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "data"
        for split, count in (("train", 24), ("dev", 32)):
            lines = []
            for g in d.GROUPS:
                for i in range(count):
                    key = f"{int(split == 'dev') * 1000 + d.GROUPS.index(g) * 100 + i:064x}"
                    clip = root / "clips" / key[:2] / (key + ".flac")
                    clip.parent.mkdir(parents=True, exist_ok=True)
                    soundfile.write(clip, np.zeros(1600), 16000)
                    lines.append(json.dumps([g, key, "private", 1600]))
            (root / f"5-{split}.jsonl").write_text("\n".join(lines))
        cfg = {
            "recipe": d.RECIPE,
            "source_sha": "seed",
            "task": "asr",
            "symbols": d.SYMBOLS,
            "version": 1,
            "width": 16,
            "depth": 1,
            "manifest": d.sha(root / "5-train.jsonl"),
            "validation": d.sha(root / "5-dev.jsonl"),
        }
        model = ASR(16, 1)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[0] = 20
        records = {g: {"cer": 1.0} for g in d.GROUPS}
        state = {
            "hours": 5,
            "epoch": 15,
            "step": 2175,
            "best_step": 2175,
            "validation": [[2175, 1.0, records]],
        }
        checkpoint = tmp / "remote.pt"
        torch.save({"config": cfg, "model": model.state_dict(), "state": state}, checkpoint)
        drive = Mock(root="original")
        parent = {
            "hours": 5,
            "packs": [{}],
            "weights": {"5-latest.pt": {"step": 725, "sha": "seed"}},
        }
        best = {"step": 2175, "sha": d.sha(checkpoint)}
        result = {"step": 2175, "best_step": 2175, "outcome": "REVIEW"}
        recovery = {
            "step": 2175,
            "source": "seed",
            "source_step": 725,
            "recipe": d.RECIPE,
            "result": result,
            "weights": {"5-best.pt": best},
        }
        drive.read.side_effect = [parent, recovery]
        drive.get.side_effect = lambda item, path: path.write_bytes(checkpoint.read_bytes())
        with (
            patch.object(d, "Cloud", return_value=drive),
            patch.object(d, "ROOT", tmp),
            patch.object(d, "WORK", tmp / "missing"),
            patch.object(d, "restore_data") as restore,
        ):
            restore.side_effect = lambda target, *args, **kwargs: shutil.copytree(
                root, target, dirs_exist_ok=True
            )
            d.main()
        drive.locate.assert_called_once_with(d.NAME, "original", d.FOLDER, False)
        self.assertEqual(drive.get.call_args.args[0], best)
        self.assertFalse(restore.call_args.kwargs["renew_lease"])
        for method in ["write", "publish", "report", "put", "acquire"]:
            getattr(drive, method).assert_not_called()
        self.assertIn("NO_CLEAR_GAIN", self.log.getvalue())
        self.assertNotIn("private", self.log.getvalue())
