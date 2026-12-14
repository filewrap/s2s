import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ops.cloud import Cloud, sha
from ops.kaggle import day_allowed, panel, supervise
from ops.snapshots import restore_data, restore_weights, upload_data, upload_weights
from voice.corpus import Hold, Pool


class Storage:
    def __init__(self, path):
        self.root = path
        self.root.mkdir()

    def publish(self, state):
        self.head = json.loads(json.dumps(state))

    def put(self, path, existing=None):
        dst = self.root / (existing or str(len(list(self.root.iterdir()))))
        shutil.copyfile(path, dst)
        return {"id": dst.name, "sha": sha(dst), "size": dst.stat().st_size}

    def get(self, entry, path):
        shutil.copyfile(self.root / entry["id"], path)
        if sha(path) != entry["sha"]:
            raise RuntimeError("Drive download checksum mismatch.")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.remote = Storage(self.root / "cloud")
        self.a = self.root / "source"
        self.b = self.root / "restored"
        for d in [self.a, self.b]:
            d.mkdir()
        self.state = {"hours": 5}

    def test_data_round_trip(self):
        self.state = {}
        p = Pool(self.a)
        key = "a" * 64
        p.db.execute("INSERT INTO clips(sha) VALUES(?)", (key,))
        p.db.commit()
        p.db.close()
        file = Path("clips/aa") / (key + ".flac")
        (self.a / file).parent.mkdir(parents=True)
        (self.a / file).write_bytes(b"test")
        for part in ["train", "dev"]:
            (self.a / f"5-{part}.jsonl").write_text("[]")
        upload_data(self.a, 5, self.remote, self.state, limit=32)
        self.assertGreater(len(self.state["packs"]), 1)
        restore_data(self.b, self.remote, self.state)
        self.assertEqual((self.b / file).read_bytes(), b"test")
        (self.b / file).unlink()
        (self.remote.root / self.state["packs"][0]["id"]).write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            restore_data(self.b, self.remote, self.state)

    def test_rotating_checkpoint(self):
        (self.a / "weights").mkdir()
        path = self.a / "weights/5-latest.pt"
        for i in [10, 11, 12]:
            torch.save({"state": {"step": i}}, path)
            upload_weights(self.a, self.remote, self.state)
        self.assertEqual(len(list(self.remote.root.iterdir())), 2)
        restore_weights(self.b, self.remote, self.state)
        self.assertEqual(sha(self.b / "weights/5-latest.pt"), sha(path))
        torch.save({"state": {"step": 1}}, path)
        with self.assertRaisesRegex(RuntimeError, "roll back"):
            upload_weights(self.a, self.remote, self.state)

    def test_window(self):
        s = {"first_day": "2026-12-14", "last_day": "2026-12-14"}
        self.assertFalse(day_allowed(s, "2026-12-14"))
        self.assertTrue(day_allowed(s, "2026-12-16"))
        self.assertFalse(day_allowed(s, "2026-12-17"))
        self.assertFalse(day_allowed(dict(s, hold=True), "2026-12-15"))

    def test_worker_retry_limit(self):
        with patch("ops.kaggle.subprocess.Popen") as popen, patch("ops.kaggle.time.sleep"):
            worker = popen.return_value
            worker.poll.return_value = 1
            worker.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                supervise(self.a, ["--budget-hours", "2"], 2, {}, None, {})
            self.assertEqual(popen.call_count, 3)

    def test_stale_display(self):
        self.assertIn(
            "No recent progress", panel(dict(updated=1, state="Preparing", pool={"en_us": 1}))
        )
        self.assertIn("Usable audio", panel(dict(state="Preparing")))
        cloud = Cloud.__new__(Cloud)
        cloud.sent = cloud.received = 0
        with patch.object(cloud, "cells") as report:
            cloud.report({"state": "Preparing", "message": "checking"})
            self.assertEqual(report.call_args.args[1][1][1], "Preparing")
            self.assertEqual(report.call_args.args[1][19][0], "Clock (internal)")

    def test_partial_ingestion(self):
        pool = Pool(self.a)
        self.addCleanup(pool.db.close)
        rows = [("a" + str(i), "", i) for i in range(151)]

        def interrupt(msg, totals):
            if "clip 101 " in msg:
                raise Hold("interrupt")

        def pcm(i, rate):
            return np.full(3200, i, dtype=np.int16)

        with (
            patch("voice.corpus.check_disk"),
            patch("voice.corpus.download", return_value=self.a / "input"),
            patch("voice.corpus.rows", return_value=rows),
            patch("voice.corpus.clean_audio", side_effect=pcm),
        ):
            with self.assertRaises(Hold):
                pool.ingest("hi_in", "hi_in", {}, interrupt)
            self.assertEqual(pool.db.execute("SELECT checked FROM cursor_state").fetchone(), (100,))
            pool.ingest("hi_in", "hi_in", {}, lambda *a: None)
            self.assertEqual(pool.db.execute("SELECT accepted FROM done").fetchone(), (151,))
            self.assertEqual(pool.db.execute("SELECT count(*) FROM clips").fetchone(), (151,))

            paths = list((self.a / "clips").glob("*/*.flac"))
            self.assertEqual(len(paths), 151)
            expected = sha(paths[0])
            paths[0].unlink()
            paths[1].write_bytes(b"")
            pool.recover_missing(lambda *a: None)
            self.assertEqual(sha(paths[0]), expected)
            self.assertGreater(paths[1].stat().st_size, 0)
            self.assertEqual(pool.db.execute("SELECT count(*) FROM clips").fetchone(), (151,))
