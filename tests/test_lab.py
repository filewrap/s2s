import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from voice import quality as q, benchmark, lab_train as t, pipeline as p
from voice.lab_model import ConformerCTC
from ops.lab_board import create_tabs, LABELS
from ops.lab import Lab
from ops.listen import page


def clip(i, group="hi_in", label="मुझे घर जाना है"):
    return [group, format(i, "064x"), label, 24000, "test", str(i)]


class FakeListener:
    def batch(self, items):
        return [q.compare(row, "hi", 0.95, row[2]) for row, _ in items]


class FakeLab:
    def __init__(self, data):
        self.device = "cpu"
        self.data = data
        self.files = {}
        self.limit = None
        self.calls = 0

    def begin(self, *args):
        pass

    def validation(self, *args):
        pass

    def progress(self, *args):
        pass

    def poll(self):
        self.calls += 1
        if self.calls == self.limit:
            raise p.Hold("PAUSE")

    def has(self, name):
        return name in self.files

    def write(self, name, blob, best):
        self.files[name] = copy.deepcopy(blob)
        if best:
            self.files[name + "-best"] = copy.deepcopy(blob)

    def read(self, name):
        return copy.deepcopy(self.files[name])


class LabTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def record(self, i):
        samples = np.random.default_rng(i).integers(-5000, 5000, 6400, dtype=np.int16)
        key = hashlib.sha256(samples.tobytes()).hexdigest()
        dest = self.root / "clips" / key[:2] / (key + ".flac")
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dest, samples, 16000)
        return [
            q.LANGS[i % 3],
            key,
            ["घर", "घर go", "home"][i % 3],
            len(samples),
            "source",
            str(i),
        ]

    def test_text(self):
        self.assertIn("placeholder", q.text_flags(clip(1, label="यह unintelligible है")))
        self.assertIn("script", q.text_flags(clip(1, label="unintelligible")))
        self.assertIn("dev_overlap", q.index_rows([clip(1)], [clip(2)])[clip(1)[1]])
        with self.assertRaises(p.Hold):
            q.index_rows([clip(1), clip(1)], [])
        with self.assertRaises(p.Hold):
            q.text_flags(["hi_in", "../x", "घर", 5000, "s", "a"])

    def test_speech(self):
        for code in ["ta", "gu", "mr"]:
            self.assertIn(
                "speech_language", q.compare(clip(1), code, 0.95, clip(1)[2])["flags"]
            )
        self.assertIn(
            "switch_uncertain",
            q.compare(clip(2, "hinglish", "घर go"), "hi", 0.92, "घर")["flags"],
        )
        self.assertIn("alignment_review", q.compare(clip(1), "hi", 0.99, "")["flags"])
        self.assertIn("silence", q.signal_flags(np.zeros(100)))

    def test_audio_integrity_and_cache(self):
        row = self.record(0)
        cache = {}
        for listener in (FakeListener(), None):
            self.assertEqual(
                q.screen(self.root, [row], [], listener, cache, lambda *_: None), [row]
            )
        self.assertIn("data:audio/flac", page(self.root, [], [row], cache))
        row[3] += 1
        with self.assertRaises(p.Hold):
            q.pcm(self.root, row)

    def test_conformer_padding(self):
        m = ConformerCTC(32, 2).eval()
        x = torch.randn(2, 65, 80)
        x2 = x.clone()
        x2[1, 37:] = 99
        a, l = m(x, torch.tensor([65, 37]))
        b, _ = m(x2, torch.tensor([65, 37]))
        self.assertEqual(l.tolist(), [33, 19])
        torch.testing.assert_close(a[1, :19], b[1, :19])
        self.assertTrue(torch.isfinite(a).all())

    def test_training_pause_resume(self):
        rows = [self.record(i) for i in range(32)]
        for arch in ("transformer", "conformer"):
            cfg = t.config(arch, rows, 3, None, arch, True)
            cfg.update(width=32, depth=1)
            full = FakeLab(self.root)
            t.fit(full, cfg, rows, rows[:3])
            lab = FakeLab(self.root)
            lab.limit = 2
            with self.assertRaises(p.Hold):
                t.fit(lab, cfg, rows, rows[:3])
            self.assertEqual(lab.read(arch)["state"]["step"], 1)
            with self.assertRaises(p.Hold):
                t.fit(lab, dict(cfg, steps=4), rows, rows[:3])
            lab.limit = None
            result = t.fit(lab, cfg, rows, rows[:3])
            self.assertTrue(result["done"])
            self.assertEqual(result["step"], 3)
            for k, v in full.files[arch]["model"].items():
                torch.testing.assert_close(
                    v, lab.files[arch]["model"][k], rtol=0, atol=0
                )
            self.assertEqual(t.fit(lab, cfg, rows, rows[:3])["step"], 3)

    def test_benchmark(self):
        with self.assertRaises(p.Hold):
            benchmark.load(self.root, [])
        r = self.record(0)
        doc = dict(
            category="standard",
            group=r[0],
            text=r[2],
            sha256=r[1],
            speaker="x",
            rights="ok",
            source="x",
            session="abc",
            samples=r[3],
            human_verified=True,
            language_verified=True,
            speaker_disjoint=True,
        )
        (self.root / "benchmark.jsonl").write_text(json.dumps(doc))
        with self.assertRaisesRegex(p.Hold, "LEAKAGE"):
            benchmark.load(self.root, [r])
        with self.assertRaisesRegex(p.Hold, "COVERAGE"):
            benchmark.load(self.root, [])
        m = {g: dict(cer=0.49) for g in q.LANGS}
        self.assertEqual(benchmark.result(m), "TARGET_MET")
        m["hinglish"]["cer"] = 0.50
        self.assertEqual(benchmark.result(m), "QUALITY_HOLD")

    def test_board_and_rotation(self):
        self.assertEqual(LABELS[26], "Clock · IST")
        tabs = json.dumps(create_tabs())
        self.assertIn('"stringValue": "PAUSE"', tabs)
        self.assertNotIn('"stringValue": "RUN"', tabs)

        class Drive:
            def __init__(self):
                self.n = 0

            def publish(self, state):
                pass

            def put(self, path, existing=None):
                self.n += 1
                return dict(id=existing or self.n, sha=str(self.n))

        lab = Lab(Drive(), {}, self.root, None, 0)
        for i in range(8):
            lab.write("trial", dict(state=dict(step=i)), i == 1)
        files = lab.state["files"]
        self.assertEqual(files["trial-best"]["sha"], "2")
        self.assertEqual(files["trial-previous"]["sha"], "7")
        self.assertEqual(len(set(f["id"] for f in files.values())), 3)
