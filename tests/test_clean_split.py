import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ops import clean_split as gate


def row(n):
    audio = bytes([n, 0]) * 4
    return [
        "hi_in",
        hashlib.sha256(audio).hexdigest(),
        f"test {n}",
        4,
        "sample",
        str(n),
    ]


def pcm(item):
    return bytes([int(item[5]), 0]) * 4


def pair(items, votes):
    panel = gate.make_panel(items)
    answers = {k: votes[items.index(r)] for k, (r, _) in panel.items()}
    return panel, {
        "reviewer": "tester",
        "panel": gate.digest(panel),
        "answers": answers,
    }


class ManualGate(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i) for i in range(4)]
        self.held = [row(10)]
        self.pair = pair(self.rows[:3], ["OK", "WRONG", "UNSURE"])

    def split(self, **kwargs):
        args = {
            "rows": self.rows,
            "dev": self.held,
            "panels": [self.pair],
            "verify_pcm": pcm,
        }
        return gate.reviewed_split(**{**args, **kwargs})

    def test_only_explicit_ok(self):
        accepted, excluded = self.split()
        self.assertEqual(accepted, [row(0)])
        self.assertEqual(list(excluded.values()), ["WRONG", "UNSURE", "UNREVIEWED"])
        self.assertFalse(self.split(panels=[])[0])
        self.assertFalse(self.split(blocked=[row(0)[1]])[0])

    def test_veto(self):
        for vote in ("WRONG", "UNSURE"):
            self.assertFalse(self.split(previous=[pair([row(0)], [vote])])[0])

    def test_dev(self):
        for index in (1, 2, 5):
            dev = row(10)
            dev[index] = row(0)[index]
            self.assertFalse(self.split(dev=[dev])[0])
        with self.assertRaises(ValueError):
            self.split(dev=[])

    def test_stale_or_missing(self):
        panel, form = self.pair
        for change in [{"answers": {}}, {"panel": "wrong"}, {"reviewer": ""}]:
            with self.assertRaises(ValueError):
                self.split(panels=[(panel, {**form, **change})])
        with self.assertRaises(ValueError):
            self.split(panels=[self.pair, self.pair])
        self.rows[0][2] = "edited transcript"
        with self.assertRaises(ValueError):
            self.split()

    def test_pcm_mismatch(self):
        for value in (b"", b"12345678"):
            with self.assertRaises(ValueError):
                self.split(verify_pcm=lambda _, result=value: result)

    def test_strata(self):
        status = {
            r[1]: s
            for r, s in zip(
                self.rows, ["PASS", "PASS", "REVIEW", "REJECT"], strict=True
            )
        }
        selected = gate.stratified(self.rows, status, 1)
        self.assertEqual(selected, gate.stratified(self.rows[::-1], status, 1))
        self.assertEqual(len(selected), 2)
        self.assertIn(row(2), selected)
        self.assertNotIn(row(3), selected)

    def test_export(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "comparison"
            args = (dest, self.rows, self.held, [self.pair])
            self.assertEqual(gate.export(*args, verify_pcm=pcm), (1, 3))
            self.assertEqual(json.loads((dest / "reviewed.jsonl").read_text()), row(0))
            with self.assertRaises(FileExistsError):
                gate.export(*args, verify_pcm=pcm)
            bad = Path(tmp) / "bad.json"
            bad.write_text('{"vote":"WRONG","vote":"OK"}')
            with self.assertRaises(ValueError):
                gate.read_json(bad)
