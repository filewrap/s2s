"""Private Drive files and a Sheets control panel. OAuth material stays in memory."""

import hashlib
import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ops.connection import credentials, refresh_google

IST = timezone(timedelta(hours=5, minutes=30))
MIB = 1024**2
FOLDER = "application/vnd.google-apps.folder"
SHEET = "application/vnd.google-apps.spreadsheet"
SCOPE = "https://www.googleapis.com/auth/drive.file"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def clock():
    return datetime.now(IST).strftime("%d %b %H:%M:%S IST")


def execute(req):
    return req.execute(num_retries=3)


class Cloud:
    def __init__(self, setup=False):
        from google.oauth2.credentials import Credentials
        from google_auth_httplib2 import AuthorizedHttp, Request
        from googleapiclient.discovery import build
        from googleapiclient.http import build_http

        print("Checking Kaggle secrets…", flush=True)
        secret = credentials()
        creds = Credentials(
            None,
            refresh_token=secret["S2S_REFRESH_TOKEN"],
            client_id=secret["S2S_CLIENT_ID"],
            client_secret=secret["S2S_CLIENT_SECRET"],
            token_uri="https://oauth2.googleapis.com/token",
            scopes=[SCOPE],
        )
        print("Secrets read · checking Google OAuth…", flush=True)
        # Google's transport lets next_chunk read 308 Resume Incomplete + Range.
        # A plain httplib2.Http treats 308 as a redirect and expects Location.
        transport = build_http()
        transport.timeout = 90
        refresh_google(creds, Request(transport))
        print("OAuth OK · checking Drive…", flush=True)
        http = AuthorizedHttp(creds, http=transport)
        self.drive = build("drive", "v3", http=http, cache_discovery=False)
        self.files = self.drive.files()
        self.sheets = build("sheets", "v4", http=http, cache_discovery=False).spreadsheets()
        self.sheet = self.sheets.values()
        self.sent = self.received = 0
        self.root = self.locate("S2S-Kaggle-v1", "root", FOLDER, setup)
        print("Drive folder OK · checking dashboard…", flush=True)
        self.board = self.locate("S2S Live", self.root, SHEET, setup)
        print("Dashboard · https://docs.google.com/spreadsheets/d/" + self.board, flush=True)
        print("Backup · https://drive.google.com/drive/folders/" + self.root, flush=True)

    def locate(self, name, parent, mime, create):
        q = f"trashed=false and '{parent}' in parents and name='{name}' and mimeType='{mime}'"
        files = execute(self.files.list(q=q, fields="files(id,shared)"))["files"]
        if files:
            if len(files) != 1 or files[0].get("shared"):
                raise RuntimeError("Expected one unshared S2S folder and dashboard.")
            return files[0]["id"]
        if not create:
            raise RuntimeError("Run --drive-test first with the original Google account.")
        return execute(self.files.create(body=dict(name=name, parents=[parent], mimeType=mime)))[
            "id"
        ]

    def command(self):
        result = execute(self.sheet.get(spreadsheetId=self.board, range="B2"))
        return str(result.get("values", [[""]])[0][0]).strip().upper()

    def cells(self, area, values):
        execute(
            self.sheet.update(
                spreadsheetId=self.board,
                range=area,
                valueInputOption="RAW",
                body={"values": values},
            )
        )

    def format_board(self):
        tab = execute(
            self.sheets.get(spreadsheetId=self.board, fields="sheets(properties(sheetId))")
        )["sheets"][0]["properties"]["sheetId"]
        changes = [
            {
                "updateSpreadsheetProperties": {
                    "properties": {
                        "timeZone": "Asia/Kolkata",
                        "autoRecalc": "MINUTE",
                        "locale": "en_US",
                    },
                    "fields": "timeZone,autoRecalc,locale",
                }
            }
        ]
        for i, width in enumerate([170, 420]):
            changes.append(
                {
                    "updateDimensionProperties": {
                        "range": {
                            "sheetId": tab,
                            "dimension": "COLUMNS",
                            "startIndex": i,
                            "endIndex": i + 1,
                        },
                        "properties": {"pixelSize": width},
                        "fields": "pixelSize",
                    }
                }
            )
        for start, end in [(0, 1), (3, 4)]:
            changes.append(
                {
                    "repeatCell": {
                        "range": {
                            "sheetId": tab,
                            "startRowIndex": start,
                            "endRowIndex": end,
                            "startColumnIndex": 0,
                            "endColumnIndex": 2,
                        },
                        "cell": {
                            "userEnteredFormat": {
                                "backgroundColor": {"red": 0.08, "green": 0.08, "blue": 0.08},
                                "textFormat": {
                                    "foregroundColor": {"red": 1, "green": 1, "blue": 1},
                                    "bold": True,
                                },
                            }
                        },
                        "fields": "userEnteredFormat(backgroundColor,textFormat)",
                    }
                }
            )
        changes.append(
            {
                "updateSheetProperties": {
                    "properties": {"sheetId": tab, "gridProperties": {"frozenRowCount": 2}},
                    "fields": "gridProperties.frozenRowCount",
                }
            }
        )
        execute(self.sheets.batchUpdate(spreadsheetId=self.board, body={"requests": changes}))
        formula = '=IF(OR(B5="Complete",B5="Prepared",B5="Drive ready",B5="Stopped",B5="Paused"),B5,IF(OR((NOW()-B23)*1440>5,IFERROR(VALUE(B19),0)>180),"STALE · Check Kaggle logs","LIVE · See last update"))'
        execute(
            self.sheet.update(
                spreadsheetId=self.board,
                range="A1:B1",
                valueInputOption="USER_ENTERED",
                body={"values": [["S2S  /  Status", formula]]},
            )
        )

    def report(self, d, remote=0):
        metrics = (d.get("valid") or [None])[-1]
        last = (d.get("history") or [None])[-1]
        rows = [
            ["S2S • Last update", clock()],
            ["State", d.get("state")],
            ["Stage", d.get("stage")],
            ["Activity", d.get("message")],
            ["Hardware", d.get("hardware")],
            ["Stage step", d.get("step")],
            ["Maximum steps", d.get("total")],
            ["Saved locally", d.get("saved_step")],
            ["Drive step", remote],
            ["CTC loss", last[1] if last else None],
            ["Speed ×", round(d.get("speed") or 0, 2)],
            ["Free GB", d.get("free_gb")],
            ["Restarts", d.get("restarts", 0)],
            ["Uploaded MiB", round(self.sent / MIB, 2)],
            ["Downloaded MiB", round(self.received / MIB, 2)],
            ["Worker age (s)", round(time.time() - d["updated"]) if d.get("updated") else None],
        ]
        for k in ("hi_in", "hinglish", "en_us"):
            rows.append([k + " CER", f"{metrics[2][k]['cer']:.1%}" if metrics else None])
        rows.append(["Clock (internal)", 25569 + (time.time() + 19800) / 86400])
        self.cells("A4", [[k, "—" if v is None else v] for k, v in rows])

    def id(self):
        return execute(self.files.generateIds(count=1, space="drive"))["ids"][0]

    def put(self, path, existing=None, *, chunk_size=8 * MIB):
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(
            str(path), mimetype="application/octet-stream", chunksize=chunk_size, resumable=True
        )
        fields = "id,sha256Checksum,size"
        if existing:
            req = self.files.update(fileId=existing, media_body=media, fields=fields)
        else:
            req = self.files.create(
                body=dict(name=path.name, parents=[self.root]), media_body=media, fields=fields
            )
        size = path.stat().st_size
        result = None
        last = stalled = 0
        try:
            while result is None:
                progress, result = req.next_chunk(num_retries=3)
                if result is not None:
                    break
                sent = progress.resumable_progress
                stalled = stalled + 1 if sent <= last else 0
                if stalled >= 3:
                    raise RuntimeError("Drive upload made no progress.")
                print(
                    f"{path.name} · {sent / MIB:.1f} / {size / MIB:.1f} MiB · {min(sent / size, 0.999):.1%}",
                    flush=True,
                )
                last = sent
        finally:
            media.stream().close()
        if int(result["size"]) != size or result["sha256Checksum"] != sha(path):
            raise RuntimeError("Drive upload checksum mismatch.")
        self.sent += size
        print(f"{path.name} · 100% · SHA-256 OK", flush=True)
        return dict(id=result["id"], sha=result["sha256Checksum"], size=int(result["size"]))

    def get(self, entry, path):
        from googleapiclient.http import MediaIoBaseDownload

        with path.open("wb") as dst:
            req = MediaIoBaseDownload(
                dst, self.files.get_media(fileId=entry["id"]), chunksize=8 * MIB
            )
            done = False
            while not done:
                _, done = req.next_chunk(num_retries=3)
        self.received += path.stat().st_size
        if sha(path) != entry["sha"]:
            raise RuntimeError("Drive download checksum mismatch.")

    def read(self):
        q = f"trashed=false and '{self.root}' in parents and name='state.json'"
        items = execute(self.files.list(q=q, fields="files(id)"))["files"]
        if len(items) != 1:
            raise RuntimeError("Expected one Drive state.json. Run --drive-test for initial setup.")
        self.state_id = items[0]["id"]
        return json.loads(execute(self.files.get_media(fileId=self.state_id)))

    def write(self, state):
        from googleapiclient.http import MediaIoBaseUpload

        media = MediaIoBaseUpload(
            io.BytesIO(json.dumps(state).encode()), mimetype="application/json"
        )
        execute(self.files.update(fileId=self.state_id, media_body=media))

    def probe(self):
        info = execute(self.drive.about().get(fields="storageQuota"))["storageQuota"]
        print("Drive bytes ·", info, flush=True)
        with TemporaryDirectory() as tmp:
            test = Path(tmp) / "warmup.bin"
            test.write_bytes(os.urandom(8 * MIB))
            start = time.monotonic()
            # Exercise a real intermediate 308 even though the probe is just 8 MiB.
            item = self.put(test, chunk_size=4 * MIB)
            mid = time.monotonic()
            self.get(item, Path(tmp) / "readback.bin")
            end = time.monotonic()
            execute(self.files.delete(fileId=item["id"]))
            print(
                f"8 MiB SHA-256 OK · up {8 / (mid - start):.2f} MiB/s · down {8 / (end - mid):.2f} MiB/s"
            )
        self.ensure_state()
        state = self.read()
        print("Drive state OK · checking Google Sheets…", flush=True)
        if not self.command() and not state.get("hours"):
            self.cells("A2", [["Edit RUN / PAUSE", "RUN"]])
        self.format_board()
        if not state.get("expires", 0) > time.time():
            self.report({"state": "Drive ready", "message": "Warm-up passed"}, state.get("step", 0))
        print("Drive + Sheets OK", flush=True)
        return state

    def ensure_state(self):
        q = f"trashed=false and '{self.root}' in parents"
        listing = execute(self.files.list(q=q, fields="files(id,name)", pageSize=1000))["files"]
        if not any(x["name"] == "state.json" for x in listing):
            if any(x["id"] != self.board for x in listing):
                raise RuntimeError("Drive folder already contains data. Do not initialize over it.")
            from googleapiclient.http import MediaIoBaseUpload

            initial = MediaIoBaseUpload(
                io.BytesIO(json.dumps({"claim": self.id()}).encode()), mimetype="application/json"
            )
            execute(
                self.files.create(
                    body=dict(name="state.json", parents=[self.root]), media_body=initial
                )
            )

    def acquire(self):
        # Pre-generated IDs make concurrent creation fail with HTTP 409.
        state = self.read()
        if state.get("expires", 0) > time.time():
            raise RuntimeError("Another run holds the Drive lease. Check S2S Live.")
        from googleapiclient.errors import HttpError

        self.ticket = state["claim"]
        next_id = self.id()
        try:
            execute(
                self.files.create(
                    body=dict(
                        name="session.lock",
                        parents=[self.root],
                        id=self.ticket,
                        description=next_id,
                    )
                )
            )
        except HttpError as error:
            if error.resp.status != 409:
                raise
            # Crash between claiming the generated ID and recording the lease.
            old = execute(self.files.get(fileId=self.ticket, fields="createdTime,description"))
            stamp = datetime.fromisoformat(old["createdTime"].replace("Z", "+00:00"))
            if time.time() - stamp.timestamp() < 1800 or self.read()["claim"] != self.ticket:
                raise RuntimeError("Drive claim in progress. Check S2S Live.") from None
            self.ticket = old["description"]
            execute(
                self.files.create(
                    body=dict(
                        name="session.lock",
                        parents=[self.root],
                        id=self.ticket,
                        description=next_id,
                    )
                )
            )
        state["claim"] = next_id
        state["owner"] = self.ticket
        state["expires"] = time.time() + 1800
        self.write(state)
        return state

    def publish(self, state, finish=False):
        if self.read().get("owner") != self.ticket:
            raise RuntimeError("Drive writer changed. Stopping.")
        state["expires"] = 0 if finish else time.time() + 1800
        self.write(state)
        if finish:
            execute(self.files.delete(fileId=self.ticket))
