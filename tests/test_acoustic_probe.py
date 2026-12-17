import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from ops import acoustic_probe as a
from voice import pipeline as p
from voice.text import encode


def row(lang, text, *extra):
    return [lang, "0" * 64, text, 1600, *extra]


class ToyCTC(torch.nn.Module):
    def forward(self, features, sizes):
        tokens = features[:, :, 0].long()
        logits = torch.full((*tokens.shape, len(p.SYMBOLS)), -8.0)
        logits.scatter_(2, tokens.unsqueeze(2), 0.0)
        return logits.log_softmax(-1), sizes


class AcousticProbe(unittest.TestCase):
    def test_ctc_repeats_need_extra_frames(self):
        self.assertEqual(a.required([2, 2, 4, 4, 4]), 8)
        self.assertEqual(a.required([2, 4]), 2)

    def test_wrong_target_never_crosses_language_or_reuses_prompt(self):
        rows = [
            row("hi_in", "namaste"), row("hi_in", "namaste"),
            row("en_us", "another"), row("hi_in", "private"),
            row("hi_in", "way way too many self similar letters"),
        ]
        ids = [encode(x[2]) for x in rows]
        self.assertEqual(a.choose_wrong(0, rows, ids, 16), 3)
        self.assertIsNone(a.choose_wrong(0, rows, ids, 3))
        rows[0].extend(["source-one", "speaker-a"])
        rows[3].extend(["source-two", "speaker-b"])
        rows.append(row("hi_in", "swiftly", "source-one", "speaker-c"))
        ids = [encode(x[2]) for x in rows]
        self.assertEqual(a.choose_wrong(0, rows, ids, 16), 5)

    def test_audio_provenance_and_aggregate_missing_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wave = np.arange(1600, dtype="<i2")
            digest = hashlib.sha256(wave.tobytes()).hexdigest()
            clip = root / "clips" / digest[:2] / f"{digest}.flac"
            rows = [["en_us", digest, "private", len(wave)]]
            with self.assertRaisesRegex(a.SetupIssue, "missing for 1/1"):
                a.verify_dev_audio(root, rows)
            clip.parent.mkdir(parents=True)
            sf.write(clip, wave, 16000)
            a.verify_dev_audio(root, rows)
            sf.write(clip, wave + 2, 16000)
            with self.assertRaisesRegex(a.SetupIssue, "audio does not match"):
                a.verify_dev_audio(root, rows)

    def test_bad_local_checkpoint_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bad = root / "not-checkpoint"
            bad.write_bytes(b"wrong file")
            with patch.object(a, "load_model") as load:
                with self.assertRaisesRegex(a.SetupIssue, "SOURCE_MISMATCH"):
                    a.offline_snapshot(bad, root)
            load.assert_not_called()

    def test_paired_probe_keeps_transcripts_private(self):
        torch.set_num_threads(2)
        rows = [
            row(g, txt)
            for g in p.GROUPS
            for txt in ("privately", "unstudied") * 16
        ]
        ids = [c for token in encode("privately") for c in (token, 0)]
        expected = dict.fromkeys(p.GROUPS, dict(
            cer=0, length_ratio=1, spaces=0, space_frames=0,
            blank_fraction=0.5, symbols=len(set("privately" + "unstudied")), empty=0,
        ))
        expected = {g: v.copy() for g, v in expected.items()}
        # A real toy forward pass, with exactly matched decoding and unequal clip lengths.
        long_clips = iter([False, True, True, False] * 24)
        clipped_baseline = (48 * len(ids) / 2 + 48 * (len(ids) / 2 + 2)) / (
            48 * len(ids) + 48 * (len(ids) + 2)
        )
        for e in expected.values():
            e["blank_fraction"] = clipped_baseline

        def feature(_, r):
            target = encode(r[2])
            seq = [c for i in target for c in (i, 0)]
            if next(long_clips):
                seq += [0, 0]
            out = torch.zeros((len(seq), 2))
            out[:, 0] = torch.tensor(seq)
            return out, torch.tensor(target), p.GROUPS.index(r[0])

        log = io.StringIO()
        with (
            patch.object(a, "verify_dev_audio"),
            patch.object(p, "feature", side_effect=feature),
            contextlib.redirect_stdout(log),
        ):
            result = a.analyze(ToyCTC(), Path("/fixture"), rows, expected)
        self.assertTrue(all(m["cer"] == 0 for m in result.values()))
        self.assertIn("hi_in · true target lower NLL 32/32", log.getvalue())
        self.assertIn("hinglish · padded eval differences 0/32", log.getvalue())
        self.assertIn("en_us · n=32 · raw CER 0.00%", log.getvalue())
        self.assertNotIn("privately", log.getvalue())
        self.assertNotIn("unstudied", log.getvalue())
