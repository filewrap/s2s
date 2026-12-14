"""Exercise the actual Google upload stack offline. Only the wire is simulated."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from ops.cloud import MIB, Cloud, sha
from ops.connection import describe


@unittest.skipUnless(find_spec("googleapiclient"), "optional Drive client not installed")
class DriveUpload(unittest.TestCase):
    def setUp(self):
        from google.auth.credentials import AnonymousCredentials

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "audio-5-000.zip"
        self.log = io.StringIO()
        self.enterContext(redirect_stdout(self.log))
        self.wire = self.enterContext(patch("httplib2.Http._conn_request", side_effect=self.reply))
        with (
            patch(
                "ops.cloud.credentials",
                return_value=dict.fromkeys(
                    ("S2S_REFRESH_TOKEN", "S2S_CLIENT_ID", "S2S_CLIENT_SECRET"), "unused"
                ),
            ),
            patch("ops.cloud.refresh_google"),
            patch("google.oauth2.credentials.Credentials", return_value=AnonymousCredentials()),
            patch.object(Cloud, "locate", return_value="test"),
        ):
            self.cloud = Cloud()
        self.ranges = []
        self.stuck = False
        self.bad_checksum = False

    def reply(self, conn, uri, method, body, headers):
        from httplib2 import Response

        if method in ("POST", "PATCH"):
            self.digest = hashlib.sha256()
            self.received = 0
            return Response(
                {"status": "200", "location": "https://www.googleapis.com/upload/test"}
            ), b""
        self.assertEqual(method, "PUT")
        if self.stuck:
            return Response({"status": "308"}), b""
        chunk = body.read()
        self.digest.update(chunk)
        total = int(headers["content-range"].split("/")[-1])
        start = self.received
        self.received += len(chunk)
        self.assertEqual(headers["content-range"], f"bytes {start}-{self.received - 1}/{total}")
        self.ranges.append((start, self.received))
        if self.received < total:
            # No Location header. A normal HTTP redirect handler fails here.
            return Response({"status": "308", "range": f"bytes=0-{self.received - 1}"}), b""
        result = dict(
            id="test",
            size=str(self.received),
            sha256Checksum="bad" if self.bad_checksum else self.digest.hexdigest(),
        )
        return Response({"status": "200"}), json.dumps(result).encode()

    def test_multichunk_create_and_update(self):
        self.path.write_bytes(b"a" * (8 * MIB) + b"b" * (8 * MIB) + b"tail")
        for existing in (None, "test"):
            self.ranges.clear()
            item = self.cloud.put(self.path, existing)
            self.assertEqual(item["sha"], sha(self.path))
            self.assertEqual(
                self.ranges, [(0, 8 * MIB), (8 * MIB, 16 * MIB), (16 * MIB, 16 * MIB + 4)]
            )
        self.assertEqual(self.cloud.sent, 2 * self.path.stat().st_size)
        self.assertIn("100% · SHA-256 OK", self.log.getvalue())

    def test_probe_exercises_intermediate_response(self):
        with (
            patch.object(self.cloud.drive, "about") as about,
            patch.object(self.cloud, "get") as get,
            patch.object(self.cloud.files, "delete"),
            patch.object(self.cloud.files, "list") as listing,
            patch.object(self.cloud, "read", return_value={}),
            patch.object(self.cloud, "command", return_value="RUN"),
            patch.object(self.cloud, "format_board"),
            patch.object(self.cloud, "report"),
        ):
            about.return_value.get.return_value.execute.return_value = {"storageQuota": {}}
            listing.return_value.execute.return_value = {"files": [{"name": "state.json"}]}
            self.cloud.probe()
            get.assert_called_once()
            self.assertEqual(self.ranges, [(0, 4 * MIB), (4 * MIB, 8 * MIB)])

    def test_no_progress_is_bounded(self):
        self.path.write_bytes(b"test")
        self.stuck = True
        with self.assertRaisesRegex(RuntimeError, "no progress") as caught:
            self.cloud.put(self.path)
        self.assertIn("UPLOAD_STALLED", describe(caught.exception, "KAGGLE_DRIVE"))
        self.assertEqual(self.wire.call_count, 4)

    def test_bad_checksum_is_not_success(self):
        self.path.write_bytes(b"test")
        self.bad_checksum = True
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            self.cloud.put(self.path)
        self.assertEqual(self.cloud.sent, 0)
        self.assertNotIn("100%", self.log.getvalue())
