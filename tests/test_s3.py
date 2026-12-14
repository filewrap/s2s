import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from voice.assess import TEST, add_unique
from voice.demo import compare
from voice.prepare import digest
from voice.s3 import distance
from voice.sync import git_sha, publish, start


class S3Tests(unittest.TestCase):
    def test_snapshot(self):
        torch.set_num_threads(1)
        folder = Path("checkpoints")
        for name, value in json.loads((folder / "SHA256.json").read_text()).items():
            self.assertEqual(digest(folder / name), value)
        self.assertEqual(compare(folder), [0, 6])

    def test_distance(self):
        self.assertEqual(distance("यह सही है".split(), "यह भी सही है".split()), 1)
        self.assertEqual(distance("दो", ""), 2)
        self.assertEqual(distance("hello", "hallo"), 1)

    def test_test_only(self):
        for f in TEST.values():
            self.assertIn("/test-", f["path"])
        s = {"text": set(), "pcm_sha256": set()}
        self.assertTrue(add_unique(s, dict(text="a", pcm_sha256="b")))
        self.assertFalse(add_unique(s, dict(text="a", pcm_sha256="c")))
        self.assertFalse(add_unique(s, dict(text="b", pcm_sha256="b")))

    def test_sync_lifecycle(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with patch("voice.sync._request") as remote:
                self.assertEqual(start("asr", folder), (1600, None))
                self.assertEqual(start("tts", folder), (40, None))
                remote.assert_not_called()
                with self.assertRaises(ValueError):
                    publish("asr", folder, None, None)
                blob = (folder / "asr.pt").read_bytes()
                sha = git_sha(blob)
                remote.side_effect = [{"sha": sha}, blob]
                self.assertEqual(start("asr", folder, "test"), (1600, sha))
                remote.reset_mock()
                self.assertEqual(publish("asr", folder, "test", sha), sha)
                remote.assert_not_called()
                remote.side_effect = [{"content": {"sha": sha}}]
                self.assertEqual(publish("asr", folder, "test", "old"), sha)
                payload = remote.call_args.kwargs["payload"]
                self.assertEqual(payload["branch"], "colab-checkpoints")
                self.assertEqual(payload["sha"], "old")
                self.assertEqual(base64.b64decode(payload["content"]), blob)
                remote.side_effect = [{"sha": sha}, b"invalid"]
                with self.assertRaises(ValueError):
                    start("asr", folder, "test")
                self.assertEqual((folder / "asr.pt").read_bytes(), blob)
