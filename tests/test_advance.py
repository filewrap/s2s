import io
import json
import shutil
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile
import torch

from ops import advance as ops
from ops.snapshots import restore_data, restore_weights, upload_data
from voice import advance as a
from voice import pipeline as p
from voice import recovery as r


class Drive:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir()
        self.head = {}
        self.reports = []

    def read(self):
        return json.loads(json.dumps(self.head))

    def publish(self, state, finish=False):
        self.head = json.loads(json.dumps(state))

    def command(self):
        return "RUN"

    def report(self, d, n):
        self.reports.append((d["state"], n))

    def put(self, path, existing=None):
        name = existing or str(len(list(self.folder.iterdir())))
        shutil.copyfile(path, self.folder / name)
        return {"id": name, "sha": ops.sha(path), "size": path.stat().st_size}

    def get(self, item, path):
        shutil.copyfile(self.folder / item["id"], path)
        assert ops.sha(path) == item["sha"]


def scores(cer=0.33):
    return {
        g: {
            "n": 32,
            "cer": cer,
            "loss": 2.0,
            "empty": 0,
            "symbols": 15,
            "spaces": 0.2,
            "length_ratio": 0.8,
            "blank_fraction": 0.6,
            "space_frames": 0.2,
        }
        for g in p.GROUPS
    }


class Advance(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        torch.set_num_threads(1)
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.drive = Drive(self.tmp / "remote")
        self.state = {"owner": "test", "results": {}, "step": 0, "prepared": 5}
        self.session = ops.Session(self.drive, self.state, time.time() + 3600)
        self.root = self.tmp / "work"
        self.root.mkdir()
        self.data = self.tmp / "data"
        self.data.mkdir()
        self.seed = self.tmp / "v1.pt"

    def prepare(self):
        pool = p.Pool(self.data)
        for i, part in enumerate(("train", "dev")):
            lines = []
            for j, g in enumerate(p.GROUPS):
                key = f"{10 * i + j:064x}"
                path = self.data / "clips" / key[:2] / (key + ".flac")
                path.parent.mkdir(parents=True, exist_ok=True)
                soundfile.write(path, 0.1 * np.cos(np.arange(3200) * 0.1), 16000)
                pool.db.execute(
                    "INSERT INTO clips(sha,lang,part,label,samples) VALUES(?,?,?,?,?)",
                    (key, g, part, "a", 3200),
                )
                lines.append(json.dumps([g, key, "a", 3200]))
            (self.data / f"5-{part}.jsonl").write_text("\n".join(lines))
        pool.db.commit()
        pool.db.close()
        cfg = {
            "task": "asr",
            "symbols": p.SYMBOLS,
            "batch": p.BATCH,
            "version": 1,
            "width": 16,
            "depth": 1,
            "recipe": r.RECIPE,
            "source_sha": "original",
            "manifest": ops.sha(self.data / "5-train.jsonl"),
            "validation": ops.sha(self.data / "5-dev.jsonl"),
        }
        model = p.ASR(16, 1)
        opt = torch.optim.AdamW(model.parameters(), lr=r.LR, weight_decay=0)
        torch.save(
            {
                "config": cfg,
                "state": {
                    "hours": 5,
                    "offset": 0,
                    "step": 2175,
                    "best_step": 2175,
                    "epoch": 15,
                    "global_step": 2900,
                },
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "gpu_rng": None,
            },
            self.seed,
        )
        upload_data(self.data, 5, self.drive, self.state)
        return self.drive.put(self.seed)

    def test_thresholds_and_streak(self):
        for h, (_, limit) in a.PLAN.items():
            self.assertTrue(a.eligible(scores(limit - 0.001), h))
            self.assertFalse(a.eligible(scores(limit + 0.001), h))
            for k, v in [
                ("empty", 4),
                ("symbols", 9),
                ("spaces", 0.5),
                ("length_ratio", 0.39),
                ("blank_fraction", 0.99),
                ("cer", limit + 0.11),
            ]:
                m = scores()
                m["en_us"][k] = v
                self.assertFalse(a.eligible(m, h))
        s = {"hours": 5, "epoch": 0, "step": 0, "streak": 0, "rank": None, "validation": []}
        for value in [0.68, 0.80, 0.69]:
            a.record(s, scores(value))
            self.assertFalse(s["done"])
        a.record(s, scores(0.7))
        self.assertTrue(s["done"] and s["passed"])

    def test_real_training_and_plateau_hold(self):
        seed = self.prepare()
        ops.run(self.root, self.session, 300, seed, "original")
        self.assertEqual(self.state["results"]["5"]["outcome"], "QUALITY_HOLD")
        self.assertEqual(self.state["hours"], 5)
        self.assertEqual(ops.sha(self.seed), seed["sha"])
        self.assertEqual(self.drive.reports[-1][0], "Paused")
        self.assertEqual(self.drive.head["results"], self.state["results"])

    def test_transition_and_resume(self):
        seed = self.prepare()

        def prepare(pool, h):
            if h > 5:
                names = []
                for part in ("train", "dev"):
                    name = f"{h}-{part}.jsonl"
                    shutil.copy(pool.root / f"5-{part}.jsonl", pool.root / name)
                    names.append(name)
                pool.save(names, final=True)

        def train(work, cmd, hours, env, drive, state):
            self.assertNotIn("HF_TOKEN", env)
            a.train(
                work,
                work / "data",
                Path(cmd[cmd.index("--seed") + 1]),
                state["hours"],
                p.Status(work),
                "cpu",
            )
            return ops.p.read(work / "status.json", {})

        with (
            patch.object(ops, "supervise", train),
            patch.object(r, "measure", return_value=scores()),
            patch.object(ops, "get_hf"),
            patch.object(ops.BackedPool, "prepare", prepare),
        ):
            ops.run(self.root, self.session, 25, seed, "original")
            self.assertEqual(list(self.state["results"]), ["5", "25"])
            new = self.tmp / "fresh"
            new.mkdir()
            ops.run(new, self.session, 300, seed, "original")
            self.assertEqual(list(self.drive.head["results"]), ["5", "25", "100", "300"])
            self.assertTrue(
                all(x["outcome"] == "PASS" for x in self.drive.head["results"].values())
            )
            final = self.tmp / "final"
            final.mkdir()
            restore_weights(final, self.drive, self.state)
            restore_data(final, self.drive, self.state)
            self.assertTrue((final / "300-dev.jsonl").exists())
            self.assertTrue((final / "weights/300-best.pt").exists())

    def test_delta_restore_and_pause(self):
        self.prepare()
        self.state["hours"] = 25
        pool = ops.BackedPool(self.data, self.session)
        new = "a" * 64
        name = f"clips/aa/{new}.flac"
        path = self.data / name
        path.parent.mkdir()
        path.write_bytes(b"delta")
        pool.db.execute("INSERT INTO clips(sha) VALUES(?)", (new,))
        pool.db.commit()
        pool.save([name, "pool.sqlite"])
        pool.db.close()
        restore_data(self.root, self.drive, self.state)
        copy = p.Pool(self.root)
        self.assertEqual(copy.db.execute("SELECT count(*) FROM clips").fetchone()[0], 7)
        copy.db.close()
        self.assertEqual((self.root / name).read_bytes(), b"delta")
        self.drive.command = lambda: "PAUSE"
        with self.assertRaisesRegex(p.Hold, "PAUSE"):
            self.session.guard("check", force=True)

    def test_invalid_seed_and_deadline(self):
        self.prepare()
        (self.data / "5-train.jsonl").write_text("[]")
        with self.assertRaisesRegex(p.Hold, "DATA_MISMATCH"):
            a.load_seed(self.seed, self.data, 5)
        self.session.deadline = time.time() + 90
        with self.assertRaisesRegex(p.Hold, "TIME"):
            self.session.guard("pause")

    def test_training_resume_in_fresh_directory(self):
        self.prepare()
        ui = p.Status(self.root)

        def stop_after_one():
            if ui.data.get("step") == 1:
                raise p.Hold("Time budget reached.")

        with (
            patch.object(r, "measure", return_value=scores()),
            patch.object(ui, "guard", stop_after_one),
            self.assertRaisesRegex(p.Hold, "Time budget"),
        ):
            a.train(self.root, self.data, self.seed, 5, ui, "cpu")
        self.assertIsNone(ops.verify(self.root, self.drive, self.state, self.seed))
        self.assertEqual(self.drive.head["step"], 1)
        fresh = self.tmp / "new"
        fresh.mkdir()
        restore_weights(fresh, self.drive, self.state)
        with patch.object(r, "measure", return_value=scores()):
            a.train(fresh, self.data, self.seed, 5, p.Status(fresh), "cpu")
        result = ops.verify(fresh, self.drive, self.state, self.seed)
        self.assertEqual(result["step"], 2)
        self.assertEqual(result["outcome"], "PASS")
        self.assertEqual(p.restore(fresh / "weights", 5)["state"]["global_step"], 2902)

    def test_terminal_hold_does_not_retrain(self):
        seed = self.prepare()
        self.drive.root = "original"
        self.drive.locate = lambda *args: "next"
        self.drive.ensure_state = lambda: None
        self.drive.acquire = self.drive.read
        self.drive.head = {
            "recipe": a.RECIPE,
            "source": seed["sha"],
            "hours": 5,
            "step": 4,
            "results": {"5": {"outcome": "QUALITY_HOLD", "step": 4, "best_step": 3, "cer": 0.86}},
        }
        with (
            patch.object(ops, "Cloud", return_value=self.drive),
            patch.object(ops, "origin", return_value=({}, seed, "original")),
            patch.object(ops, "run") as run,
            patch("sys.argv", ["advance"]),
        ):
            ops.main()
        run.assert_not_called()

    def held_v2(self, final=None):
        original = self.prepare()
        model = torch.load(self.seed, weights_only=True, map_location="cpu")
        model["config"].update(recipe=a.RECIPE, source_sha=original["sha"])
        history = [[145 * i, 0.80, scores(0.80)] for i in range(1, 14)]
        history.append([2030, 0.7472, scores(0.7472)])
        s = model["state"]
        s.update(
            epoch=14,
            step=2030,
            best_step=2030,
            global_step=4930,
            validation=history,
            done=False,
            passed=False,
            streak=1,
        )
        path = self.tmp / "held.pt"
        torch.save(model, path)
        best = dict(self.drive.put(path), step=2030)
        m = final or scores(0.76)
        history.append([2175, ops.mean(m), m])
        s.update(epoch=15, step=2175, global_step=5075, done=True, streak=0)
        torch.save(model, path)
        latest = dict(self.drive.put(path), step=2175)
        self.state.update(recipe=a.V3, source=best["sha"])
        return best, latest, original["sha"]

    def test_short_v3_from_best_not_latest(self):
        best, latest, source = self.held_v2()
        ops.run(self.root, self.session, 5, best, source, latest)
        self.assertIn("2030 CER 74.72% · eligible", self.state["v2_checks"][0])
        self.assertIn("mean CER", self.state["v2_checks"][1])
        self.assertEqual(self.state["results"]["5"]["outcome"], "QUALITY_HOLD")
        record = p.restore(self.root / "weights", 5)
        self.assertEqual(record["optimizer"]["param_groups"][0]["lr"], 0.000075)
        self.assertEqual(record["config"]["recipe"], a.V3)
        self.assertEqual(record["config"]["source_sha"], best["sha"])
        self.assertEqual(record["state"]["global_step"], 4930 + record["state"]["step"])
        self.assertLessEqual(record["state"]["epoch"], 8)
        for item in (best, latest):
            self.assertEqual(ops.sha(self.drive.folder / item["id"]), item["sha"])

    def test_v3_requires_fresh_passes_and_preserves_stage_gate(self):
        m = scores(0.747)
        m["en_us"]["symbols"] = 9
        best, latest, source = self.held_v2(m)

        def train(work, cmd, hours, env, drive, state):
            self.assertIn("--v3", cmd)
            a.train(
                work,
                work / "data",
                Path(cmd[cmd.index("--seed") + 1]),
                state["hours"],
                p.Status(work),
                "cpu",
                a.V3,
            )
            return p.read(work / "status.json", {})

        with (
            patch.object(ops, "supervise", train),
            patch.object(r, "measure", side_effect=[scores(0.74), scores(0.73)]),
        ):
            ops.run(self.root, self.session, 5, best, source, latest)
        self.assertIn("en_us chars 9", self.state["v2_checks"][1])
        self.assertEqual(self.state["results"]["5"]["outcome"], "PASS")
        self.assertEqual(self.state["results"]["5"]["step"], 2)
        seed = self.root / "weights" / "5-best.pt"
        data = self.root / "data"
        self.assertEqual(a.load_seed(seed, data, 25, a.V3)["config"]["recipe"], a.V3)
        with self.assertRaises(p.Hold):
            a.load_seed(seed, data, 25, a.RECIPE)

    def test_v3_reject_inconsistent_v2(self):
        best, latest, source = self.held_v2(scores(0.74))
        with self.assertRaisesRegex(p.Hold, "SYNC"):
            ops.run(self.root, self.session, 5, best, source, latest)
        self.assertFalse((self.root / "weights" / "5-latest.pt").exists())

    def test_v2_lease_and_isolation(self):
        best, latest, source = self.held_v2()
        self.drive.root = "parent"
        self.drive.locate = lambda name, parent, mime, create: "read-only-v2"
        self.drive.head = {
            "hours": 5,
            "prepared": 5,
            "step": 2175,
            "recipe": a.RECIPE,
            "source": source,
            "results": {"5": {"step": 2175, "best_step": 2030, "outcome": "QUALITY_HOLD"}},
            "weights": {"5-best.pt": best, "5-latest.pt": latest},
        }
        self.assertEqual(ops.v2_source(self.drive, {"sha": source}), (best, latest))
        self.assertEqual(self.drive.root, "parent")
        self.drive.head["expires"] = time.time() + 120
        with self.assertRaisesRegex(p.Hold, "BUSY"):
            ops.v2_source(self.drive, {"sha": source})

    def test_cuda_required_before_drive(self):
        with (
            patch("sys.argv", ["advance", "--v3", "--require-cuda"]),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(ops, "Cloud") as cloud,
            self.assertRaisesRegex(SystemExit, "CUDA_REQUIRED"),
        ):
            ops.main()
        cloud.assert_not_called()

    def test_25h_pilot_uses_held_v3_and_stops_before_100h(self):
        best, _, _ = self.held_v2()
        record = torch.load(self.drive.folder / best["id"], weights_only=True)
        record["config"].update(recipe=a.V3, source_sha=best["sha"])
        record["state"].update(epoch=7, step=1015, best_step=1015, passed=False)
        path = self.tmp / "v3-best.pt"
        torch.save(record, path)
        source = self.drive.put(path)
        self.state.update(hours=25, recipe=a.PILOT25, source=source["sha"])

        def prepare(pool, hours):
            self.assertEqual(hours, 25)
            names = ["25-train.jsonl", "25-dev.jsonl"]
            for name in names:
                shutil.copy(pool.root / name.replace("25-", "5-"), pool.root / name)
            pool.save(names, final=True)

        def supervise(work, cmd, budget, env, drive, state):
            self.assertIn("--pilot25", cmd)
            seed_path = Path(cmd[cmd.index("--seed") + 1])
            a.train(work, work / "data", seed_path, 25, p.Status(work), "cpu", a.PILOT25)
            return p.read(work / "status.json", {})

        with (
            patch.object(ops.BackedPool, "prepare", prepare),
            patch.object(ops, "get_hf"),
            patch.object(ops, "supervise", supervise),
            patch.object(r, "measure", return_value=scores(0.73)),
        ):
            ops.run(self.root, self.session, 25, source, best["sha"])
        self.assertEqual(list(self.state["results"]), ["25"])
        self.assertEqual(self.state["results"]["25"]["outcome"], "QUALITY_HOLD")
        self.assertEqual(p.restore(self.root / "weights", 25)["state"]["epoch"], 12)
        self.assertEqual(ops.sha(self.drive.folder / source["id"]), source["sha"])
