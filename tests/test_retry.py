import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile
import torch

from ops import recovery as launcher
from ops.cloud import sha
from ops.connection import SetupIssue
from voice import pipeline as p
from voice import recovery as r


class Store:
    def __init__(self, parent):
        self.root = "original"
        self.parent = parent
        self.state = {"claim": "fresh"}
        self.events = []

    def command(self):
        return "RUN"

    def locate(self, name, parent, mime, create):
        assert parent == "original" and name == launcher.NAME
        return "recovery"

    def ensure_state(self):
        assert self.root == "recovery"

    def acquire(self):
        self.state["owner"] = "test"
        return self.read()

    def read(self):
        return json.loads(json.dumps(self.state))

    def publish(self, state, finish=False):
        assert self.root == "recovery"
        self.state = json.loads(json.dumps(state))
        self.events.append(("publish", finish))

    def put(self, path, existing=None):
        assert self.root == "recovery"
        key = sha(path)
        (self.parent / key).write_bytes(path.read_bytes())
        return {"id": key, "sha": key, "size": path.stat().st_size}

    def get(self, entry, path):
        path.write_bytes((self.parent / entry["id"]).read_bytes())

    def report(self, d, remote):
        self.events.append(("report", remote))


class Retry(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.runroot = self.data / "experiment"
        self.runroot.mkdir()
        self.seed = self.data / "5-latest.pt"
        rows = []
        for i, lang in enumerate(p.GROUPS):
            key = str(i) * 64
            path = self.data / "clips" / key[:2] / (key + ".flac")
            path.parent.mkdir(parents=True)
            soundfile.write(path, 0.05 * np.cos(np.arange(3200) * 0.1), 16000)
            rows.append([lang, key, ["एक", "go एक", "go"][i], 3200, "test", ""])
        for split in ("train", "dev"):
            (self.data / f"5-{split}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        cfg = dict(
            version=1,
            task="asr",
            symbols=p.SYMBOLS,
            batch=16,
            width=16,
            depth=1,
            manifest=sha(self.data / "5-train.jsonl"),
            validation=sha(self.data / "5-dev.jsonl"),
        )
        torch.save(
            dict(
                config=cfg,
                model=p.ASR(16, 1).state_dict(),
                state=dict(hours=5, epoch=5, offset=0, passed=False, stale=5, step=725),
            ),
            self.seed,
        )
        self.original = sha(self.seed)
        self.ui = p.Status(self.runroot)
        self.store = Store(self.data)

    def test_rank(self):
        def metrics(cer, **kw):
            row = dict(
                cer=cer,
                n=32,
                empty=0,
                length_ratio=1,
                spaces=0.12,
                symbols=26,
                loss=3,
                blank_fraction=0.55,
            )
            row.update(kw)
            return {lang: row for lang in p.GROUPS}

        self.assertEqual(r.rank(metrics(0.84))[0], 0)
        self.assertEqual(r.rank(metrics(0.90))[0], 1)
        for bad in [dict(symbols=4), dict(length_ratio=0.01), dict(empty=20), dict(spaces=0.75)]:
            self.assertEqual(r.rank(metrics(0.65, **bad))[0], 2)
        self.assertEqual(r.rank(metrics(0.65, blank_fraction=1))[0], 1)

    def test_pause_and_resume(self):
        count = 0

        def guard():
            nonlocal count
            count += 1
            if count == 3:
                raise p.Hold("Time budget reached.")

        with patch.object(self.ui, "guard", side_effect=guard), self.assertRaises(p.Hold):
            r.train(self.runroot, self.data, self.seed, self.ui, "cpu")
        saved = p.restore(self.runroot / "weights", 5)
        self.assertEqual(saved["state"]["step"], 2)
        self.assertEqual(saved["state"]["global_step"], 727)
        self.assertEqual(saved["optimizer"]["param_groups"][0]["lr"], 0.00015)
        r.train(self.runroot, self.data, self.seed, self.ui, "cpu")
        done = p.restore(self.runroot / "weights", 5)["state"]
        self.assertEqual(done["epoch"], 15)
        self.assertEqual(len(done["validation"]), 15)
        self.assertEqual(sha(self.seed), self.original)
        self.assertIn("RECOVERY REVIEW", self.ui.data["message"])

    def test_reject_wrong_source(self):
        (self.data / "5-train.jsonl").write_text("wrong")
        with self.assertRaisesRegex(p.Hold, "DATA_MISMATCH"):
            r.checked_seed(self.seed, self.data)
        with self.assertRaises(SetupIssue):
            launcher.preflight(self.runroot, "x", {"step": 55})

    def test_process_and_separate_backup(self):
        out = io.StringIO()
        with (
            patch.object(launcher, "inputs", return_value=(self.data, {"latest": self.seed})),
            patch.object(launcher, "audit"),
            redirect_stdout(out),
        ):
            launcher.experiment(self.runroot, self.data, self.store, 0.25)
            self.assertIn("S2S RECOVERY · REVIEW", out.getvalue())
            self.assertEqual(self.store.state["step"], 15)
            self.assertEqual(self.store.state["source_step"], 725)
            self.assertEqual(sha(self.seed), self.original)
            self.store.root = "original"
            with patch.object(launcher, "supervise") as worker:
                launcher.experiment(self.runroot, self.data, self.store, 0.25)
                worker.assert_not_called()
