"""Sanitised diagnostics for a Kaggle notebook. Never interpolate OAuth responses."""

import json
import os

LABELS = ("S2S_CLIENT_ID", "S2S_CLIENT_SECRET", "S2S_REFRESH_TOKEN")


class SetupIssue(Exception):
    """Only pass messages constructed here, never the text of an upstream error."""


def normalise(label, raw):
    value = raw.strip() if isinstance(raw, str) else ""
    if value.startswith(("{", '"')):
        try:
            parsed = json.loads(value)
        except ValueError:
            raise SetupIssue(
                f"INVALID_JSON · {label} · paste just the value, without quotes."
            ) from None
        if isinstance(parsed, dict):
            field = label.removeprefix("S2S_").lower()
            parsed = parsed.get(field)
            if not parsed:
                raise SetupIssue(f"MISSING_FIELD · {label} · JSON has no {field}.")
        value = parsed.strip() if isinstance(parsed, str) else ""
    elif value.startswith("'") and value.endswith("'"):
        value = value[1:-1].strip()
    if not value:
        raise SetupIssue(f"SECRET_MISSING · Enable {label} in this notebook's Add-ons > Secrets.")
    if any(c.isspace() for c in value) or not value.isascii() or value.endswith(","):
        raise SetupIssue(f"SECRET_FORMAT · Check {label} for spaces, labels or punctuation.")
    if label == "S2S_REFRESH_TOKEN" and (value.startswith("ya29.") or value.startswith("Bearer")):
        raise SetupIssue("ACCESS_TOKEN · Use the refresh_token field in S2S_REFRESH_TOKEN.")
    if label == "S2S_CLIENT_ID" and not value.endswith(".apps.googleusercontent.com"):
        raise SetupIssue("CLIENT_ID · Copy the complete Web client ID from Google Auth Platform.")
    return value


def credentials():
    values = {}
    for label in LABELS:
        raw = os.environ.get(label)
        if not raw:
            try:
                from kaggle_secrets import UserSecretsClient

                raw = UserSecretsClient().get_secret(label)
            except Exception:
                raise SetupIssue(
                    f"SECRET_UNAVAILABLE · Enable {label} for THIS notebook and check Internet."
                ) from None
        values[label] = normalise(label, raw)
    return values


def refresh_google(creds, request):
    """Classify failures at the token endpoint without recording the response body."""
    from google.auth.exceptions import RefreshError

    status = None

    def exchange(*args, **kwargs):
        nonlocal status
        reply = request(*args, **kwargs)
        status = reply.status
        return reply

    try:
        creds.refresh(exchange)
    except RefreshError as exc:
        reason = str(exc).lower()
        known = {
            "invalid_rapt": "OAUTH_REAUTH · Google requires a fresh sign-in.",
            "invalid_grant": "OAUTH_GRANT · Re-authorize with the original Web client and replace only S2S_REFRESH_TOKEN.",
            "invalid_client": "OAUTH_CLIENT · Check the matching client ID and client secret.",
            "unauthorized_client": "OAUTH_CLIENT_TYPE · Google returned unauthorized_client. Test Refresh access token in Playground with the same Web client, then check the matching Kaggle secrets.",
            "invalid_scope": "OAUTH_SCOPE · Authorize only drive.file with the same client.",
            "invalid_request": "OAUTH_REQUEST · Check the OAuth client and refresh token format.",
            "access_denied": "OAUTH_DENIED · Check account consent and OAuth test users.",
            "admin_policy_enforced": "OAUTH_POLICY · This account has a Google admin restriction.",
            "temporarily_unavailable": "OAUTH_RETRY · Google temporarily unavailable. Retry later.",
            "server_error": "OAUTH_RETRY · Google token service returned an error.",
        }
        for key, tip in known.items():
            if key in reason:
                raise SetupIssue(tip) from None
        if getattr(exc, "retryable", False) or status in (429, 500, 502, 503, 504):
            raise SetupIssue("OAUTH_RETRY · Temporary refresh failure. Retry later.") from None
        http = f"HTTP_{status}" if type(status) is int else "NO_STATUS"
        raise SetupIssue(
            f"OAUTH_REPLY · {http} · Google did not return a usable access token."
        ) from None


def describe(exc, phase):
    if type(exc).__name__ == "RedirectMissingLocation":
        return "S2S ERROR · DRIVE_REDIRECT · Update s2s and rerun in a fresh Python process. Keep local data and secrets."
    if isinstance(exc, SetupIssue):
        return "S2S ERROR · " + str(exc)
    # Use fixed strings only. HTTP failures may contain file IDs, token data or URLs.
    reason = str(exc).lower()
    code = getattr(getattr(exc, "resp", None), "status", None)
    for key, tip in [
        (
            "run --drive-test first",
            "NO_DRIVE_DATA · Select Accelerator None and run --connect first with the original Google account.",
        ),
        ("worker stopped", "WORKER_STOPPED · Check worker.log privately."),
        ("existing worker", "BUSY · Wait for the running cell or check --status."),
        (
            "missing s3.2 checkpoint",
            "NO_CHECKPOINT · Start with --connect to prepare and run the first benchmark.",
        ),
        ("select a gpu", "GPU_REQUIRED · Select GPU for training after CPU preparation."),
        ("drive writer changed", "BUSY · Another session owns the backup."),
        (
            "local and drive manifests differ",
            "DATA_CONFLICT · Local data does not match the Drive snapshot.",
        ),
        ("prepare this stage", "PREPARE · Run --connect on CPU first."),
        ("data missing", "DATA_MISSING · Select None and run --connect."),
        ("drive folder already", "STATE · Check the original Drive folder before retrying."),
        ("complete s3.2", "STAGE · Finish S3.2 before requesting 25 hours."),
        (
            "invalid_grant",
            "OAUTH_GRANT · Re-authorize the SAME Web client, then replace S2S_REFRESH_TOKEN.",
        ),
        ("invalid_client", "OAUTH_CLIENT · Check the matching client ID and client secret."),
        (
            "invalid_scope",
            "OAUTH_SCOPE · Authorize https://www.googleapis.com/auth/drive.file with the same client.",
        ),
        ("insufficient authentication scopes", "OAUTH_SCOPE · Authorize drive.file again."),
        ("insufficientpermissions", "OAUTH_SCOPE · Check drive.file and file access."),
        ("storagequotaexceeded", "DRIVE_STORAGE · Check free Drive space."),
        ("ratelimitexceeded", "RATE_LIMIT · Retry later."),
        (
            "drive upload made no progress",
            "UPLOAD_STALLED · Check Internet and retry the upload. Keep local files.",
        ),
        ("checksum mismatch", "TRANSFER_HASH · Check connection and retry the transfer."),
        (
            "another run holds",
            "BUSY · Check S2S Live. A stopped session may retain its lease for 30 minutes.",
        ),
        ("expected one unshared", "FOLDER · Check for duplicate or shared S2S folders or sheets."),
        (
            "expected one drive state",
            "STATE · Check Drive for a single state.json in the original S2S folder.",
        ),
        ("read-only file system", "LOCAL_DISK · Select a writable Kaggle working directory."),
        ("no space left", "LOCAL_DISK · Free Kaggle working space."),
    ]:
        if key in reason:
            return "S2S ERROR · " + tip
    if isinstance(exc, ImportError):
        return "S2S ERROR · DEPENDENCY · Check google-api-python-client and google-auth-httplib2."
    if (
        isinstance(exc, (TimeoutError, ConnectionError, OSError))
        or "transporterror" in type(exc).__name__.lower()
    ):
        return f"S2S ERROR · {phase} · NETWORK_OR_IO · Check Internet and local storage."
    service = (
        "SHEETS"
        if "sheets.googleapis.com" in reason
        else "DRIVE"
        if "drive.googleapis.com" in reason
        else phase
    )
    if code == 403:
        return f"S2S ERROR · {service}_403 · Check API enabled in the OAuth project, drive.file and quota."
    if code == 401:
        return "S2S ERROR · AUTH_401 · Check OAuth client and refresh token."
    if code == 429 or isinstance(code, int) and code >= 500:
        return f"S2S ERROR · {service}_RETRY · Temporary Google API failure. Retry later."
    if type(exc).__name__ == "RefreshError":
        return "S2S ERROR · OAUTH_RECHECK · Run the isolated --repair command."
    status = f"HTTP_{code}" if isinstance(code, int) else type(exc).__name__
    return f"S2S ERROR · {phase} · {status}"
