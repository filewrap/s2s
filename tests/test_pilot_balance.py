import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from ops import cloud, decode_check
from ops import pilot_balance as t
from voice import pipeline as p


def row(lang, index, samples=16000):
    return [lang, f"{index:064x}", str(index), samples]


class PilotBalance(unittest.TestCase):
    def test_sampler_counts_equal_draws_and_exact_balanced_quotas(self):
        rows = [row(lang, i) for lang, n in t.DRAWS.items() for i in range(n)]
        u = list(t.uniform_batches(rows))
        b = list(t.balanced_batches(rows))
        self.assertEqual(u, list(t.uniform_batches(rows)))
        self.assertEqual(b, list(t.balanced_batches(rows)))
        for batches in (u, b):
            self.assertEqual(len(batches), 912)
            self.assertTrue(all(len(batch) == len(set(batch)) == p.BATCH for batch in batches))
        self.assertEqual(len({i for batch in u for i in batch}), len(rows))
        for batch in b:
            self.assertEqual(Counter(rows[i][0] for i in batch), t.QUOTA)
        self.assertEqual(sum(rows[i][0] == "en_us" for batch in b for i in batch), 3648)

    def test_bad_manifest_stops_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"fixture")
            train, dev = root / "25-train.jsonl", root / "25-dev.jsonl"
            train.write_text(json.dumps(row("hi_in", 0)) + "\n")
            dev.write_text(json.dumps(row("hi_in", 1)) + "\n")
            with patch.object(t, "EXPECTED", {
                "checkpoint": t.sha(checkpoint), "manifest": t.sha(train),
                "validation": t.sha(dev),
            }):
                with self.assertRaisesRegex(p.Hold, "unexpected corpus counts"):
                    t.input_data(checkpoint, root)
                dev.write_text("{}\n")
                with self.assertRaisesRegex(p.Hold, "validation must match"):
                    t.input_data(checkpoint, root)

    def test_local_audio_checksum_detects_wrong_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audio = np.arange(1600, dtype="<i2")
            digest = t.hashlib.sha256(audio.tobytes()).hexdigest()
            clip = root / "clips" / digest[:2] / f"{digest}.flac"
            clip.parent.mkdir(parents=True)
            sf.write(clip, audio, 16000)
            rows = [("en_us", digest, "words", 1600)]
            t.verify_audio(root, rows)
            sf.write(clip, audio + 1, 16000)
            with self.assertRaisesRegex(p.Hold, "audio no longer matches"):
                t.verify_audio(root, rows)

    def test_time_cap_returns_no_paired_result(self):
        args = ["--checkpoint", "dummy", "--data-root", "dummy", "--minutes", "1"]
        log = io.StringIO()
        with contextlib.redirect_stderr(log), patch.object(
            t.subprocess, "run", side_effect=subprocess.TimeoutExpired([], 60)
        ) as worker:
            with self.assertRaises(SystemExit) as exc:
                t.cli(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(worker.call_args.kwargs["timeout"], 60)
        self.assertIn("TIME_CAP", log.getvalue())
        self.assertIn("no paired result", log.getvalue())

    def test_drive_restore_only_calls_read_only_helper_after_gpu_check(self):
        args = SimpleNamespace(
            restore_drive=True, plan_only=False, stage_dir=Path("/fixture"),
            checkpoint=None, data_root=None,
        )
        with (
            patch.object(t.torch.cuda, "is_available", return_value=False) as gpu,
            patch.object(cloud, "Cloud") as authorize,
            patch.object(decode_check, "pilot_snapshot") as restore,
            patch.object(t, "input_data", side_effect=p.Hold("fixture stop")) as checked,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(p.Hold, "GPU_REQUIRED"):
                t.run(args)
            authorize.assert_not_called()
            restore.assert_not_called()
            gpu.return_value = True
            with self.assertRaisesRegex(p.Hold, "fixture stop"):
                t.run(args)
            authorize.assert_called_once_with(setup=False)
            restore.assert_called_once_with(authorize.return_value, args.stage_dir, "cpu")
            checked.assert_called_once_with(args.stage_dir / "25-best.pt", args.stage_dir)

    def test_parent_removes_restore_scratch_even_on_timeout(self):
        args = ["--restore-drive", "--minutes", "1"]
        paths = []

        def timeout(argv, seconds):
            paths.append(Path(argv[argv.index("--stage-dir") + 1]))
            self.assertTrue(paths[0].is_dir())
            self.assertEqual(seconds, 60)
            raise subprocess.TimeoutExpired(argv, seconds)

        with (
            patch.object(t, "worker_call", side_effect=timeout),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as exc,
        ):
            t.cli(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].exists())

    def test_both_arms_in_memory_match_for_identical_fixture(self):
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)
        held = p.ASR(width=8, depth=1).state_dict()
        expected = dict.fromkeys(p.GROUPS, dict(
            n=32, cer=1.0, length_ratio=0.0, blank_fraction=1.0,
            space_frames=0, spaces=0, symbols=0, empty=32, loss=1.0,
        ))

        def model(*_):
            out = p.ASR(width=8, depth=1)
            out.load_state_dict(held)
            return out, expected

        outcomes = []
        rows = [row("en_us", 0)]
        items = (torch.zeros(16, 80), torch.tensor([2]), 2)

        def measure(model, *_):
            outcomes.append(tuple(x.detach().clone() for x in model.parameters()))
            return expected

        with (
            patch.object(t, "held_model", side_effect=model),
            patch.object(t.r, "measure", side_effect=measure),
            patch.object(t.p, "feature", return_value=items),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for name in ("uniform", "balanced"):
                self.assertEqual(t.arm(None, None, rows, None, [[0]], name, "cpu"), expected)
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(outcomes[0], outcomes[1])))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(outcomes[1], outcomes[3])))
