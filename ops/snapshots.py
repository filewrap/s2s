"""Bounded archives, verified downloads and rotating checkpoint copies."""

import json
import os
import pickle
import re
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

from ops.cloud import MIB, sha

SAFE = re.compile(
    r"pool\.sqlite|(?:5|25|100|300)-(?:train|dev)\.jsonl|clips/[0-9a-f]{2}/[0-9a-f]{64}\.flac"
)
WEIGHT = re.compile(r"(?:5|25|100|300)-(?:latest|best)\.pt")


def dataset_paths(work, until):
    yield "pool.sqlite"
    for h in (5, 25, 100, 300):
        if h <= until:
            for part in ("train", "dev"):
                yield f"{h}-{part}.jsonl"
    with closing(sqlite3.connect(f"file:{work}/pool.sqlite?mode=ro", uri=True)) as db:
        for (key,) in db.execute("SELECT sha FROM clips ORDER BY id"):
            yield f"clips/{key[:2]}/{key}.flac"


def upload_data(work, until, drive, state, limit=384 * MIB):
    if state.get("hours", 0) >= until:
        return
    packs = []
    paths = iter(dataset_paths(work, until))
    with tempfile.TemporaryDirectory(dir=work) as temp:
        done = False
        while not done:
            path = Path(temp) / f"audio-{until}-{len(packs):03}.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name in paths:
                    if not SAFE.fullmatch(name):
                        raise ValueError("Invalid corpus path")
                    archive.write(work / name, name)
                    if archive.fp.tell() >= limit:
                        break
                else:
                    done = True
            if path.stat().st_size > 22:
                print("Uploading", path.name, flush=True)
                packs.append(drive.put(path))
                drive.publish(state)
            path.unlink()
    state.update(hours=until, packs=packs, step=0, hold=False)
    drive.publish(state)
    mark(work, state)


def mark(work, state):
    token = [p["sha"] for p in state["packs"]]
    (work / "drive-data.json").write_text(json.dumps(token))


def restore_data(work, drive, state, *, renew_lease=True, on_pack=None):
    if not state.get("packs"):
        return
    marker = work / "drive-data.json"
    token = [p["sha"] for p in state["packs"]]
    if (
        marker.is_file()
        and json.loads(marker.read_text()) == token
        and (work / "pool.sqlite").exists()
    ):
        if all((work / name).is_file() for name in dataset_paths(work, state["hours"])):
            return
    if (work / "pool.sqlite-journal").exists():
        with closing(sqlite3.connect(work / "pool.sqlite")) as db:
            db.execute("SELECT count(*) FROM sqlite_master").fetchone()
    with tempfile.TemporaryDirectory(dir=work) as temp:
        tmp = Path(temp)
        for i, entry in enumerate(state["packs"]):
            if on_pack:
                on_pack(i, entry)
            print(f"Restoring data {i + 1}/{len(token)}", flush=True)
            path = tmp / "data.zip"
            drive.get(entry, path)
            with zipfile.ZipFile(path) as archive:
                for f in archive.infolist():
                    name = f.filename
                    if not SAFE.fullmatch(name) or f.compress_type != zipfile.ZIP_STORED:
                        raise ValueError("Unexpected file in Drive archive")
                    dest = work / name if name.startswith("clips/") else tmp / name
                    if dest.exists() and name.endswith(".jsonl"):
                        raise ValueError("Duplicate manifest")
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    if not dest.resolve().is_relative_to(work.resolve()):
                        raise ValueError("Unsafe Drive destination")
                    part = tmp / "extract.part"
                    with archive.open(f) as src, part.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    if (
                        name.endswith(".jsonl")
                        and (work / name).exists()
                        and sha(work / name) != sha(part)
                    ):
                        raise RuntimeError(
                            "Local and Drive manifests differ. Use a fresh run folder."
                        )
                    part.replace(dest)
            path.unlink()
            if renew_lease:
                drive.publish(state)
        for f in tmp.glob("*.jsonl"):
            f.replace(work / f.name)
        (tmp / "pool.sqlite").replace(work / "pool.sqlite")
        mark(work, state)


def step(path):
    import torch

    return torch.load(path, weights_only=True, map_location="cpu")["state"]["step"]


def upload_weights(work, drive, state):
    folder = work / "weights"
    if not folder.is_dir():
        return
    # Pin a snapshot of the atomic files before any network operation.
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        for f in sorted(folder.glob("*.pt"), reverse=True):
            if WEIGHT.fullmatch(f.name):
                os.link(f, Path(tmp) / f.name)
        updates = {}
        for path in sorted(Path(tmp).iterdir()):
            old = state.get("weights", {}).get(path.name, {})
            if old.get("sha") == sha(path):
                continue
            n = step(path)
            if n < old.get("step", 0):
                raise RuntimeError("Refusing to roll back a Drive checkpoint.")
            item = drive.put(path, old.get("spare"))
            updates[path.name] = {**item, "step": n, "spare": old.get("id")}
        if updates:
            state.setdefault("weights", {}).update(updates)
            state["step"] = state["weights"].get(f"{state['hours']}-latest.pt", {}).get("step", 0)
            drive.publish(state)


def restore_weights(work, drive, state):
    folder = work / "weights"
    folder.mkdir(exist_ok=True)
    for name, item in state.get("weights", {}).items():
        if not WEIGHT.fullmatch(name):
            raise ValueError("Unexpected weight name")
        dst = folder / name
        if dst.exists():
            if sha(dst) == item["sha"]:
                continue
            try:
                if step(dst) > item["step"]:
                    continue
            except (
                RuntimeError,
                EOFError,
                ValueError,
                KeyError,
                IndexError,
                pickle.UnpicklingError,
            ):
                pass
        pending = dst.with_suffix(".incoming")
        drive.get(item, pending)
        if step(pending) != item["step"]:
            raise RuntimeError("Invalid checkpoint step")
        pending.replace(dst)
