import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ops import kaggle
from ops.connection import SetupIssue, credentials, describe, normalise


class ConnectTests(unittest.TestCase):
    def test_refresh_value_or_json(self):
        for v in (
            "fake-token",
            ' "fake-token" ',
            '{"access_token":"ignore","refresh_token":"fake-token"}',
        ):
            self.assertEqual(normalise("S2S_REFRESH_TOKEN", v), "fake-token")
        for bad in ('{"access_token":"redacted"}', "ya29.redacted", "{not-json", ""):
            with self.assertRaises(SetupIssue) as caught:
                normalise("S2S_REFRESH_TOKEN", bad)
            self.assertNotIn("redacted", str(caught.exception))

    def test_environment(self):
        with patch.dict(
            os.environ,
            {
                "S2S_CLIENT_ID": "test.apps.googleusercontent.com",
                "S2S_CLIENT_SECRET": "test-only",
                "S2S_REFRESH_TOKEN": '{"refresh_token":"sample"}',
            },
        ):
            self.assertEqual(credentials()["S2S_REFRESH_TOKEN"], "sample")

    def test_redacted(self):
        for error, expected in (
            ("invalid_grant", "OAUTH_GRANT"),
            ("invalid_client", "OAUTH_CLIENT"),
            ("invalid_scope", "OAUTH_SCOPE"),
            ("unexpected", "RuntimeError"),
        ):
            text = describe(RuntimeError(error + " token=do-not-echo"), "DRIVE")
            self.assertNotIn("do-not-echo", text)
            self.assertIn(expected, text)

    def test_connect(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(kaggle, "WORK", Path(temp)),
            patch.object(sys, "argv", ["kaggle.py", "--connect"]),
            patch("ops.cloud.Cloud") as cloud,
            patch("torch.cuda.is_available") as gpu,
            patch("ops.kaggle.run") as run,
            redirect_stdout(io.StringIO()) as out,
        ):
            store = cloud.return_value
            store.read.return_value = {"hours": 5, "packs": [{}], "step": 0}
            store.command.return_value = "RUN"
            gpu.return_value = False
            kaggle.entry()
            store.probe.assert_called_once()
            self.assertNotIn("GPU READY", out.getvalue())
            (Path(temp) / "status.json").write_text(json.dumps({"state": "Prepared"}))
            kaggle.entry()
            self.assertIn("GPU READY", out.getvalue())
            gpu.return_value = True
            run.reset_mock()
            store.read.return_value = {}
            kaggle.entry()
            run.assert_not_called()
            self.assertIn("NO_DRIVE_DATA", out.getvalue())
            store.read.return_value = {"hours": 5, "packs": [{}], "step": 0}
            store.acquire.return_value = store.read.return_value
            kaggle.entry()
            self.assertTrue(run.call_args.args[2])
            self.assertFalse(run.call_args.args[1].resume)

    def test_recover_empty_session_before_gpu_check(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(kaggle, "WORK", Path(temp)),
            patch.object(sys, "argv", ["kaggle.py", "--connect"]),
            patch("ops.cloud.Cloud") as cloud,
            patch("torch.cuda.is_available", return_value=True),
            patch("ops.snapshots.restore_data") as restore,
            patch("ops.snapshots.restore_weights"),
            patch("ops.snapshots.upload_weights"),
            patch(
                "ops.kaggle.supervise",
                return_value={"state": "Paused", "message": "Requested benchmark"},
            ) as train,
            redirect_stdout(io.StringIO()),
        ):
            store = cloud.return_value
            store.read.return_value = store.acquire.return_value = {
                "hours": 5,
                "packs": [{}],
                "step": 0,
            }
            store.command.return_value = "RUN"

            def restore_files(work, drive, state):
                (work / "clips").mkdir()
                for file in ["pool.sqlite", "5-train.jsonl", "5-dev.jsonl"]:
                    (work / file).touch()

            restore.side_effect = restore_files
            kaggle.entry()
            self.assertEqual(train.call_args.args[1][-2:], ["--steps", "100"])
            self.assertEqual(train.call_args.args[0], Path(temp))

    def test_repair_prepares_data_on_current_session(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(kaggle, "WORK", Path(temp)),
            patch.object(sys, "argv", ["kaggle.py", "--repair"]),
            patch("ops.cloud.Cloud") as cloud,
            patch("torch.cuda.is_available", return_value=True) as hardware,
            patch("ops.snapshots.restore_data"),
            patch("ops.snapshots.restore_weights"),
            patch("ops.snapshots.upload_weights"),
            patch("ops.kaggle.supervise", return_value={"state": "Prepared"}) as worker,
            redirect_stdout(io.StringIO()) as out,
        ):
            store = cloud.return_value
            store.command.return_value = "RUN"
            store.read.return_value = store.acquire.return_value = {
                "hours": 5,
                "packs": [{"sha": "test"}],
            }
            (Path(temp) / "status.json").write_text(json.dumps({"state": "Prepared"}))
            kaggle.entry()
            store.probe.assert_called_once()
            hardware.assert_not_called()
            self.assertIn("--prepare-only", worker.call_args.args[1])
            self.assertIn("S2S READY", out.getvalue())

    def test_refresh_redaction(self):
        from types import SimpleNamespace

        from ops.connection import refresh_google

        class RefreshError(Exception):
            pass

        module = SimpleNamespace(RefreshError=RefreshError)

        class Credentials:
            def refresh(self, request):
                request()
                raise RefreshError(self.message)

        creds = Credentials()
        with patch.dict(sys.modules, {"google.auth.exceptions": module}):
            for key, hint in [
                ("invalid_grant", "OAUTH_GRANT"),
                ("unauthorized_client", "OAUTH_CLIENT_TYPE"),
                ("invalid_client", "OAUTH_CLIENT"),
                ("unknown", "HTTP_400"),
            ]:
                creds.message = key + " private-do-not-print"
                with self.assertRaises(SetupIssue) as caught:
                    refresh_google(creds, lambda: SimpleNamespace(status=400))
                self.assertIn(hint, str(caught.exception))
                self.assertNotIn("private-do-not-print", str(caught.exception))
