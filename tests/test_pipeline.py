import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from voice import pipeline as p
from voice.corpus import DEV_SPEAKERS, SHARDS, sources, split
from voice.dashboard import handler
from voice.recover import recover


class Continuous(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ui = p.Status(self.root)
        self.ui.update(device="cpu")

    def test_splits(self):
        self.assertEqual(len(SHARDS), 23)
        self.assertEqual(len({s["sha256"] for s in SHARDS}), 23)
        self.assertEqual(split("hinglish", "नमस्ते friend", next(iter(DEV_SPEAKERS)), False), "dev")
        self.assertEqual(split("hinglish", "नमस्ते friend", "other", False), "train")
        self.assertEqual(
            split("hi_in", "नमस्ते", "", False), split("hi_in", "नमस्ते", "another", False)
        )
        self.assertEqual(len(list(sources("hi_in"))), 115)
        self.assertEqual(len(list(sources("hinglish"))), 23)

    def test_guards(self):
        self.ui.update(deadline=1)
        with self.assertRaisesRegex(p.Hold, "budget"):
            self.ui.guard()
        self.ui.update(deadline=None)
        (self.root / "PAUSE").touch()
        with self.assertRaisesRegex(p.Hold, "Stopped"):
            self.ui.guard()
        m = {k: dict(cer=0.3, blank_fraction=0.55) for k in p.GROUPS}
        self.assertTrue(p.allowed(m, 0.4))
        self.assertFalse(p.allowed(m, 0.25))
        m["hinglish"]["blank_fraction"] = 1.0
        self.assertFalse(p.allowed(m, 0.4))
        m.pop("hinglish")
        self.assertFalse(p.allowed(m, 0.4))

    def experiment(self):
        torch.set_num_threads(1)
        rows = []
        for i, lang in enumerate(p.GROUPS):
            sha = str(i) * 64
            clip = self.root / "clips" / sha[:2] / (sha + ".flac")
            clip.parent.mkdir(parents=True)
            sf.write(clip, 0.1 * np.sin(np.arange(6400) * (0.08 + i * 0.01)), 16000)
            rows.append([lang, sha, ["आज", "आज go", "go"][i], 6400, "test", ""])
        files = [self.root / f"5-{part}.jsonl" for part in ["train", "dev"]]
        for f, items in zip(files, [rows * 16, rows]):
            f.write_text("".join(json.dumps(r) + "\n" for r in items))
        mirror = self.root / "backup"
        mirror.mkdir()
        args = SimpleNamespace(
            work=self.root, width=16, depth=1, steps=1, save_seconds=300, micro=4, mirror=mirror
        )
        return args, files

    def test_recovery(self):
        args, files = self.experiment()
        steps = [torch.cuda.OutOfMemoryError(), p.step_once]

        def once(*a):
            step = steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step(*a)

        with (
            patch.object(p, "step_once", side_effect=once),
            self.assertRaisesRegex(p.Hold, "benchmark"),
        ):
            p.train_stage(args, self.ui, p.PLAN[0], files, None)
        self.assertEqual(self.ui.data["micro"], 2)
        with self.assertRaisesRegex(p.Hold, "benchmark"):
            p.train_stage(args, self.ui, p.PLAN[0], files, None)
        weights = self.root / "weights"
        last = weights / "5-latest.pt"
        self.assertEqual(p.digest(last), p.digest(args.mirror / last.name))
        self.assertEqual(p.restore(weights, 5)["step"], 2)
        with self.assertRaises(SystemExit):
            recover(self.root, args.mirror)
        target = self.root / "restored"
        target.mkdir()
        for src in files:
            (target / src.name).write_bytes(src.read_bytes())
        recover(target, args.mirror)
        self.assertEqual(p.restore(target / "weights", 5)["step"], 2)
        last.write_bytes(b"bad")
        self.assertEqual(p.restore(weights, 5)["step"], 1)
        files[0].write_text(files[0].read_text() * 2)
        with self.assertRaisesRegex(p.Hold, "Manifest"):
            p.train_stage(args, self.ui, p.PLAN[0], files, None)

    def test_review_keeps_hold_and_checkpoint(self):
        from ops.review import files as checkpoint_files
        from ops.review import review

        args, manifests = self.experiment()
        args.steps = 0
        metrics = {g: dict(cer=1.0, blank_fraction=1.0) for g in p.GROUPS}
        with (
            patch.object(p, "validate", return_value=metrics),
            self.assertRaisesRegex(p.Hold, "Validation gate"),
        ):
            p.train_stage(args, self.ui, (5, 1, 0.5), manifests, None)
        paths = checkpoint_files(self.root)
        initial = [p.digest(path) for path in paths.values()]
        report = review(self.root, paths, "cpu")
        self.assertFalse(report["latest"]["passed"])
        self.assertEqual(report["latest"]["dev"]["hi_in"]["n"], 1)
        self.assertEqual([p.digest(path) for path in paths.values()], initial)
        manifests[1].write_text(manifests[1].read_text() + manifests[1].read_text())
        with self.assertRaisesRegex(ValueError, "manifests differ"):
            review(self.root, paths, "cpu")

    def test_microfit_isolated(self):
        from ops.microfit import run as microfit
        from ops.review import files as checkpoints

        args, manifests = self.experiment()
        args.steps = 0
        metrics = {g: dict(cer=1.0, blank_fraction=1.0) for g in p.GROUPS}
        with patch.object(p, "validate", return_value=metrics), self.assertRaises(p.Hold):
            p.train_stage(args, self.ui, (5, 1, 0.5), manifests, None)
        paths = checkpoints(self.root)
        before = [p.digest(path) for path in paths.values()]
        with self.assertRaisesRegex(ValueError, "independent"):
            microfit(self.root, paths, "cpu", steps=1)
        groups = [[p.feature(self.root, r)] * 2 for r in p.groups_from(manifests[1])]
        with patch("ops.microfit.sample", return_value=groups):
            microfit(self.root, paths, "cpu", steps=2)
        self.assertEqual(before, [p.digest(path) for path in paths.values()])

    def test_advance(self):
        args, files = self.experiment()
        args.steps = 0
        metrics = {g: dict(cer=0.4, blank_fraction=0.5) for g in p.GROUPS}
        with patch.object(p, "validate", return_value=metrics):
            best = p.train_stage(args, self.ui, (5, 1, 0.5), files, None)
        self.assertTrue(best.is_file())
        self.assertEqual(p.train_stage(args, self.ui, (5, 1, 0.5), files, None), best)
        self.assertEqual(p.restore(best.parent, 5)["state"]["epoch"], 1)

    def test_http(self):
        http = ThreadingHTTPServer(("127.0.0.1", 0), handler(self.root))
        self.addCleanup(http.server_close)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        self.addCleanup(http.shutdown)
        url = f"http://127.0.0.1:{http.server_port}"
        with urllib.request.urlopen(url + "/status") as r:
            self.assertEqual(json.load(r)["device"], "cpu")
        for route in ["/worker.env", "/../status.json", "/weights/5-latest.pt"]:
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(url + route)
            self.assertEqual(err.exception.code, 404)

    def test_services(self):
        subprocess.run(
            ["bash", "ops/install.sh", "300"],
            check=True,
            env={
                **os.environ,
                "RENDER_DIR": str(self.root),
                "BUDGET_HOURS": "6",
                "MIRROR": "/mnt/backup",
            },
        )

        def unit(name):
            return (self.root / f"s2s-{name}.service").read_text()

        self.assertIn("--until 300 --mirror /mnt/backup", unit("train"))
        self.assertIn("Restart=on-failure", unit("train"))
        self.assertNotIn("--budget-hours", unit("train"))
        self.assertNotIn("worker.env", unit("dashboard"))
