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
        self.run_fixture(pilot25=False)

    def test_pilot25_reproduces_held_baseline_without_writes(self):
        self.run_fixture(pilot25=True)
        self.assertIn("Verified held pilot best · 10944", self.log.getvalue())
        self.assertIn("Dev greedy en_us · CER 100.00%", self.log.getvalue())
        self.assertIn("blank frames 100.00% · space frames 0.00%", self.log.getvalue())
        self.assertIn("Latin letters 0/26", self.log.getvalue())
        self.assertIn("QUALITY_HOLD unchanged", self.log.getvalue())

    def test_pilot_baseline_compares_coverage_as_well_as_cer(self):
        saved = dict(
            cer=0.75, length_ratio=0.41, spaces=0.15, blank_fraction=0.8,
            space_frames=0.15, empty=2, symbols=8,
        )
        got = {**saved, "length": saved["length_ratio"]}
        self.assertTrue(d.matches_baseline(dict.fromkeys(d.GROUPS, got),
                                           dict.fromkeys(d.GROUPS, saved), True))
        for change in [dict(symbols=9), dict(length=0.40), dict(space_frames=0.22)]:
            self.assertFalse(d.matches_baseline(dict.fromkeys(d.GROUPS, got | change),
                                                dict.fromkeys(d.GROUPS, saved), True))

    def run_fixture(self, pilot25):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "data"
        hours, step = (25, 10944) if pilot25 else (5, 2175)
        for split, count in (("train", 24), ("dev", 32)):
            lines = []
            for g in d.GROUPS:
                for i in range(count):
                    key = f"{int(split == 'dev') * 1000 + d.GROUPS.index(g) * 100 + i:064x}"
                    clip = root / "clips" / key[:2] / (key + ".flac")
                    clip.parent.mkdir(parents=True, exist_ok=True)
                    soundfile.write(clip, np.zeros(1600), 16000)
                    label = "private holdout" if pilot25 and split == "dev" else "private"
                    lines.append(json.dumps([g, key, label, 1600]))
            (root / f"{hours}-{split}.jsonl").write_text("\n".join(lines))
        cfg = {
            "recipe": d.PILOT25 if pilot25 else d.RECIPE,
            "source_sha": "seed",
            "task": "asr",
            "symbols": d.SYMBOLS,
            "version": 1,
            "width": 16,
            "depth": 1,
            "manifest": d.sha(root / f"{hours}-train.jsonl"),
            "validation": d.sha(root / f"{hours}-dev.jsonl"),
        }
        model = ASR(16, 1)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
            model.head.bias[0] = 20
        records = {
            g: dict(cer=1.0, n=32, length_ratio=0, spaces=0, blank_fraction=1,
                    space_frames=0, empty=32, symbols=0) for g in d.GROUPS
        }
        state = {
            "hours": hours,
            "epoch": 12 if pilot25 else 15,
            "step": step,
            "best_step": step,
            "validation": [[step, 1.0, records]] * (12 if pilot25 else 1),
            "done": True,
            "passed": False,
            "offset": 0,
        }
        checkpoint = tmp / "remote.pt"
        torch.save({"config": cfg, "model": model.state_dict(), "state": state}, checkpoint)
        drive = Mock(root="original")
        parent = {
            "hours": 5,
            "packs": [{}],
            "weights": {"5-latest.pt": {"step": 725, "sha": "seed"}},
        }
        best = {"step": step, "sha": d.sha(checkpoint)}
        result = {"step": 2175, "best_step": 2175, "outcome": "REVIEW"}
        recovery = {
            "step": 2175,
            "source": "seed",
            "source_step": 725,
            "recipe": d.RECIPE,
            "result": result,
            "weights": {"5-best.pt": best},
        }
        if pilot25:
            seed = {
                "recipe": d.V3, "hours": 5, "prepared": 5, "step": 1160,
                "results": {"5": dict(step=1160, best_step=1015, outcome="QUALITY_HOLD")},
                "weights": {"5-best.pt": dict(step=1015, sha="seed")},
            }
            pilot = {
                "recipe": d.PILOT25, "hours": 25, "prepared": 25, "step": step,
                "source": "seed", "packs": [{}],
                "results": {"25": dict(recipe=d.PILOT25, step=step, best_step=step,
                                       outcome="QUALITY_HOLD", cer=1.0, metrics=records)},
                "weights": {"25-best.pt": best, "25-latest.pt": best},
            }
            drive.read.side_effect = [seed, pilot]
        else:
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
            d.main(["--pilot25"] if pilot25 else [])
        self.assertEqual(
            [c.args for c in drive.locate.call_args_list],
            [(name, "original", d.FOLDER, False)
             for name in (["S3-Advance-v3", d.PILOT_FOLDER] if pilot25 else [d.NAME])],
        )
        self.assertEqual(drive.get.call_args.args[0], best)
        self.assertFalse(restore.call_args.kwargs["renew_lease"])
        for method in ["write", "publish", "report", "put", "acquire"]:
            getattr(drive, method).assert_not_called()
        self.assertIn("NO_CLEAR_GAIN", self.log.getvalue())
        self.assertNotIn("private", self.log.getvalue())
