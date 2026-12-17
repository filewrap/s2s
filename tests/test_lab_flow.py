"""Run control and research branches with a fake transport and no external account."""

import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch, Mock

from ops.lab import Lab, campaign
from voice import quality as q
from voice.corpus import Hold


class Flow(TestCase):
    def test_switch(self):
        self.assertTrue(
            q.switch_evidence("आज office जाना है", "आज ऑफिस जाना है", "office")
        )
        self.assertFalse(
            q.switch_evidence("आज office जाना है", "आज ऑफिस जाना है", "unrelated text")
        )

    def test_command_ack_and_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            drive = Mock()
            board = Mock()
            board.command.side_effect = ["SAVE", "SAVE", "RUN", "SAVE", "STOP"]
            lab = Lab(drive, {}, Path(tmp), board, float("inf"))
            lab.training = True
            lab.device = "cpu"
            self.assertEqual(lab.poll(True), "SAVE")
            lab.ack("SAVE")
            self.assertIsNone(lab.poll(True))
            self.assertIsNone(lab.poll(True))
            self.assertEqual(lab.poll(True), "SAVE")
            with self.assertRaisesRegex(Hold, "STOP"):
                lab.poll(True)

    def test_campaign(self):
        lab = Mock()
        lab.state = {}
        lab.device = "cuda"
        lab.data = Path("unused")
        rows = [
            [g, format(i, "064x"), s, q.HOUR, "source", str(i)]
            for i, (g, s) in enumerate(zip(q.LANGS, ("घर", "घर go", "go")))
        ]
        dev = []
        baseline = {g: dict(cer=0.7) for g in q.LANGS}
        args = SimpleNamespace(
            labels=False, fork_best=None, audit=False, until="25", run=True
        )

        def run(lab, name, rows, dev, steps, arch, *other):
            self.assertEqual(steps, 2736 if name in ("control", "filtered") else 12)
            return dict(
                best_metrics={
                    g: dict(cer=0.62 if name == "filtered" else 0.69) for g in q.LANGS
                },
                best=0.62,
            )

        with (
            patch("ops.lab.restore_data"),
            patch("ops.lab.verified_source", return_value=(rows, dev, baseline, None)),
            patch("ops.lab.audit", return_value=rows),
            patch("ops.lab.train", side_effect=run) as train,
        ):
            self.assertIn("RESEARCH_COMPLETE", campaign(lab, args))
            self.assertEqual(train.call_count, 4)
            self.assertTrue(lab.state["filter_gain"])
            args.audit = True
            self.assertIn("AUDIT_COMPLETE", campaign(lab, args))
            self.assertEqual(train.call_count, 4)
