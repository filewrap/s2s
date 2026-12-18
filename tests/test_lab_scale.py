"""Regression checks for cumulative, gated Hindi-first expansion."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json

from ops import lab
from voice import quality as q
from voice.corpus import Hold, Pool


def metrics(rate):
    return {
        g: dict(cer=rate, n=32, blank_fraction=.6, empty=0, length_ratio=.9,
                spaces=.15, symbols=20, loss=1.0)
        for g in q.LANGS
    }


class Scale(TestCase):
    def test_nested_selection_with_one_english_shard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pool = Pool(root)
            pilot = []
            for g, hours in zip(q.LANGS, (14, 8, 3)):
                for i in range({"hi_in": 237, "hinglish": 60, "en_us": 4}[g]):
                    row = [g, f"{g}-{i}", "label", q.HOUR, "src", f"{i}"]
                    pool.db.execute(
                        "INSERT INTO clips(lang,sha,label,samples,source,speaker,part) "
                        "VALUES(?,?,?,?,?,?,'train')", row
                    )
                    if 0 < i <= hours:
                        pilot.insert(0, row)
            pool.db.commit()
            pool.db.close()
            (root / "25-train.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in pilot)
            )
            previous = pilot
            worker = SimpleNamespace(data=root, view={})
            for hours, goals in lab.TARGETS.items():
                rows = lab.expand(worker, hours)
                self.assertEqual(sum(goals), hours)
                self.assertEqual(goals[2], 3)
                self.assertEqual(len({r[1] for r in rows}), hours)
                for g, h in zip(q.LANGS, goals):
                    subset = [r for r in rows if r[0] == g]
                    old = [r for r in previous if r[0] == g]
                    self.assertEqual(subset[:len(old)], old)
                    self.assertEqual(len(subset), h)
                previous = rows

    def test_previous_audit_signature(self):
        worker = Mock(view={}, state={})
        worker.has.return_value = False
        worker.read.return_value = {"signature": "wrong"}
        with self.assertRaisesRegex(Hold, "AUDIT_MISMATCH"):
            lab.audit(worker, [], [], "100", ("50", []))
        worker.write.assert_not_called()

    def test_gate_needs_two_at_best(self):
        r = dict(best_step=2, history=[[1, metrics(.51)], [2, metrics(.49)]])
        self.assertTrue(lab.qualified(r, 100))
        self.assertFalse(lab.qualified(r, 300))
        r["best_step"] = 1
        self.assertFalse(lab.qualified(r, 100))
        r["history"].append([3, metrics(.39)])
        r["best_step"] = 3
        self.assertFalse(lab.qualified(r, 300))

    def test_locked_test_only_after_300(self):
        worker = Mock(state={}, device="cuda", data=Path("unused"))
        worker.read.return_value = {"config": {"architecture": "transformer"}}
        rows = [[g, format(i, "064x"), t, q.HOUR, "src", str(i)]
                for i, (g, t) in enumerate(zip(q.LANGS, ("घर", "घर go", "go")))]
        args = SimpleNamespace(labels=False, run=True, fork_best=None, audit=False,
                               until="300", benchmark=Path("unused"))
        rates = {"scale50": .55, "scale100": .49, "scale300": .39}

        def run(worker, name, items, dev, steps, *args):
            rate = rates.get(name, .62)
            if name == "scale300":
                self.assertEqual(steps, 5 * ((len(items) + 15) // 16))
            return dict(best=rate, best_metrics=metrics(rate), best_step=2,
                        history=[[1, metrics(rate + .005)], [2, metrics(rate)]])

        with (
            patch("ops.lab.restore_data"),
            patch("ops.lab.verified_source", return_value=(rows, [], metrics(.71), None)),
            patch("ops.lab.audit", side_effect=lambda w, r, *args: r),
            patch("ops.lab.expand", side_effect=lambda w, h: rows * h),
            patch("ops.lab.train", side_effect=run),
            patch("ops.lab.independent", return_value="LOCK_CHECK") as locked,
        ):
            self.assertEqual(lab.campaign(worker, args), "LOCK_CHECK")
            locked.assert_called_once()
            locked.reset_mock()
            rates["scale100"] = .54
            self.assertIn("QUALITY_HOLD", lab.campaign(worker, args))
            locked.assert_not_called()
            rates["scale100"] = .49
            args.until = "100"
            self.assertIn("S3.4_COMPLETE", lab.campaign(worker, args))
            locked.assert_not_called()
