import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ops.clean_split import digest, make_panel
from ops.listening_room import render


class ListeningRoom(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "listen.html"
        x = np.arange(8000, dtype="<i2")
        sha = hashlib.sha256(x.tobytes()).hexdigest()
        self.panel = make_panel(
            [["en_us", sha, "</script>hello", len(x), "sample", "a"]]
        )
        buf = io.BytesIO()
        sf.write(buf, x, 16000, format="FLAC", subtype="PCM_16")
        self.payload = buf.getvalue()

    def test_blind_and_escaped(self):
        render(self.panel, lambda _: self.payload, self.path)
        page = self.path.read_text(encoding="utf8")
        self.assertIn(digest(self.panel), page)
        self.assertNotIn("</script>hello", page)
        self.assertNotIn("__TRACKS__", page)
        self.assertIn('id="reveal" disabled', page)
        with self.assertRaises(FileExistsError):
            render(self.panel, lambda _: self.payload, self.path)

    def test_wrong_audio_rejected(self):
        row, _ = next(iter(self.panel.values()))
        row[1] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            render(self.panel, lambda _: self.payload, self.path)
        self.assertFalse(self.path.exists())
