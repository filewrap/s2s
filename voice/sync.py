"""Optional GitHub persistence for the public, fixed-data pilot only."""

import base64
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from .prepare import digest

BRANCH = "colab-checkpoints"
BASE = "https://api.github.com/repos/filewrap/s2s/contents/pilot/"
MANIFESTS = {
    "asr": "af9704cc214de35d54690102ab4ff1b1291c229666bb4b1f05f388fb610dbb27",
    "tts": "19151d556879989f2f1a2e14dcf5507a59b195e3c04ac12abc0f677fe5290669",
}


def checked_step(path, task):
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if (
        cfg["task"] != task
        or cfg.get("experiment")
        or cfg["manifest"] != MANIFESTS[task]
        or cfg["version"] != 1
        or (cfg["batch"], cfg["depth"], cfg["width"]) != (3, 2, 96)
        or "optimizer" not in state
    ):
        raise ValueError("Only the original public pilot configuration is eligible for sync.")
    return int(state["step"])


def _request(task, token, *, payload=None, raw=False):
    headers = {
        "Accept": "application/vnd.github.raw+json"
        if raw
        else (
            "application/vnd.github.object+json"
            if payload is None
            else "application/vnd.github+json"
        ),
        "Authorization": "Bearer " + token,
        "User-Agent": "filewrap-s2s",
    }
    url = BASE + task + ".pt"
    if payload is None:
        url += "?ref=" + BRANCH
    else:
        headers["Content-Type"] = "application/json"
    req = Request(
        url,
        headers=headers,
        data=None if payload is None else json.dumps(payload).encode(),
        method="GET" if payload is None else "PUT",
    )
    try:
        with urlopen(req, timeout=90) as r:
            blob = r.read(10_000_001)
    except HTTPError as err:
        if err.code == 404 and payload is None and not raw:
            return None
        raise RuntimeError(f"GitHub sync HTTP {err.code}. Local checkpoint retained.") from None
    if len(blob) > 10_000_000:
        raise ValueError("Unexpected GitHub response size")
    return blob if raw else json.loads(blob)


def git_sha(blob):
    return hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()


def start(task, folder, token=None, seeds=Path("checkpoints")):
    """Choose newest valid local, repository or opt-in remote state, never downgrade."""
    path = folder / (task + ".pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = seeds / ("s3/asr.pt" if task == "asr" else "pilot-40/tts.pt")
    index = json.loads((seeds / "SHA256.json").read_text())
    if digest(seed) != index[str(seed.relative_to(seeds))]:
        raise ValueError("Repository checkpoint failed integrity check")
    step = checked_step(path, task) if path.exists() else -1
    tmp = path.with_suffix(".incoming")
    if checked_step(seed, task) > step:
        tmp.write_bytes(seed.read_bytes())
        tmp.replace(path)
    remote = _request(task, token) if token else None
    sha = None
    if remote:
        sha = remote["sha"]
        blob = _request(task, token, raw=True)
        if git_sha(blob) != sha:
            raise ValueError("Remote changed during restore. Retry.")
        tmp.write_bytes(blob)
        if checked_step(tmp, task) > checked_step(path, task):
            tmp.replace(path)
        else:
            tmp.unlink()
    return checked_step(path, task), sha


def publish(task, folder, token, sha):
    """Compare-and-swap on the checkpoint branch. No uploads outside this allowlist."""
    if not token:
        raise ValueError("Missing GitHub authorization")
    path = folder / (task + ".pt")
    step = checked_step(path, task)
    data = path.read_bytes()
    if git_sha(data) == sha:
        return sha
    body = {
        "message": f"Save {task} public pilot at step {step}",
        "branch": BRANCH,
        "content": base64.b64encode(data).decode(),
    }
    if sha:
        body["sha"] = sha
    response = _request(task, token, payload=body)
    if response["content"]["sha"] != git_sha(data):
        raise ValueError("Unverified upload. Local checkpoint retained.")
    return response["content"]["sha"]
