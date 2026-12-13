import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from voice.prepare import ASR, CAT, TTS, clean_audio, digest
from voice.run import run
from voice.text import NUM, encode, greedy, normalize
from voice.train import train


class TextTests(unittest.TestCase):
    def test_mixed(self):
        self.assertEqual(normalize("कल Meeting ७ बजे!"), "कल meeting 7 बजे")
        self.assertEqual(normalize("It's 7 PM."), "its 7 pm")
        self.assertEqual(normalize("फ़िल्म"), normalize("फ़िल्म"))
        self.assertEqual(normalize("कि\u200dताब"), "किताब")
        self.assertEqual(
            normalize("₹1,250 का UPI payment", True),
            normalize("एक हज़ार दो सौ पचास रुपये का यू पी आई पेमेंट"),
        )
        self.assertEqual(normalize("6:30 बजे", True), "छह बजकर तीस मिनट")
        self.assertEqual(normalize("OTP 0074", True), "ओ टी पी शून्य शून्य सात चार")
        self.assertEqual(normalize("12.5%", True), "बारह दशमलव पाँच प्रतिशत")
        self.assertEqual(len(NUM), 100)
        self.assertEqual(greedy([1, 2, 2, 0, 2, 3]), "aab")
        with self.assertRaises(ValueError):
            encode(normalize("..."))

    def test_catalog(self):
        for item in CAT.values():
            self.assertRegex(item["revision"], "^[a-f0-9]{40}$")
            self.assertRegex(item["sha256"], "^[a-f0-9]{64}$")
            self.assertNotIn("test", item["path"])

    def test_silence(self):
        import io

        f = io.BytesIO()
        sf.write(f, np.zeros(16000), 16000, format="WAV")
        self.assertIsNone(clean_audio(f.getvalue(), 16000))


class PilotTests(unittest.TestCase):
    def check_resume(self, task):
        # Generated tones are isolated unit fixtures, never part of the training corpus.
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            rate = 16000 if task == "asr" else 24000
            manifest = d / (task + ".jsonl")
            with manifest.open("w", encoding="utf8") as f:
                for i, group in enumerate(ASR if task == "asr" else TTS):
                    x = (12000 * np.sin(np.arange(rate + i * 1200) * (0.1 + i * 0.02))).astype(
                        "<i2"
                    )
                    name = f"{group}.flac"
                    sf.write(d / name, x, rate, subtype="PCM_16")
                    row = dict(
                        uid=str(i),
                        group=group,
                        audio=name,
                        rate=rate,
                        samples=len(x),
                        pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                        split="train",
                        text="कल आओ",
                    )
                    f.write(json.dumps(row) + "\n")
            a = SimpleNamespace(
                root=d,
                out=d / "run",
                steps=1,
                task=task,
                width=16,
                depth=1,
                cpu=True,
                resume=False,
                batch=3,
                threads=1,
                save_every=1,
            )
            train(a)
            with self.assertRaises(FileExistsError):
                train(a)
            a.steps, a.resume = 3, True
            train(a)
            a.out, a.resume = d / "control", False
            train(a)
            ck = d / "run" / (task + ".pt")
            control = a.out / (task + ".pt")
            x = torch.load(ck, weights_only=True)
            y = torch.load(control, weights_only=True)
            self.assertEqual(x["step"], 3)
            for key in x["model"]:
                self.assertTrue(torch.equal(x["model"][key], y["model"][key]), key)
            if task == "tts":
                for v in TTS:
                    run(ck, text="कल आओ", voice=v, wav=d / (v + ".wav"))
                self.assertNotEqual(digest(d / "hi_M.wav"), digest(d / "hi_F.wav"))
            else:
                self.assertIsInstance(run(ck, audio=d / "hi_in.flac"), str)
            a.resume = True
            manifest.write_bytes(manifest.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                train(a)

    def test_asr(self):
        self.check_resume("asr")

    def test_tts(self):
        self.check_resume("tts")
