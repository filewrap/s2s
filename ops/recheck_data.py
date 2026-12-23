"""Read immutable S3.5 artifacts. Never accept validation examples as training data."""

import hashlib
import json
import sqlite3
import time
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import torch

from ops.cloud import sha
from ops.lab import TARGETS, signature_for
from voice import quality as q
from voice.corpus import Hold


def require(ok, message):
    if not ok:
        raise Hold(message)


def verify(path, entry):
    require(
        path.stat().st_size == int(entry["size"]) and sha(path) == entry["sha"],
        "Archive checksum mismatch",
    )
    return path


def source_id(state):
    require(state.get("expires", 0) <= time.time(), "Source busy")
    result = state["results"]["scale300"]
    require(result["done"] and result["best_step"] > 0, "Incomplete source")
    keys = [state["files"][k]["sha"] for k in ("audit-300", "scale300-best")]
    return hashlib.sha256(
        json.dumps(keys + [e["sha"] for e in state["packs"]]).encode()
    ).hexdigest()


def expand(root):
    pilot, dev = [], []
    for split, dst, expected in [("train", pilot, q.TRAIN), ("dev", dev, q.DEV)]:
        path = root / f"25-{split}.jsonl"
        require(sha(path) == expected, "Pilot manifest changed")
        dst.extend(json.loads(line) for line in path.read_text().splitlines())
    rows = []
    with closing(
        sqlite3.connect(
            (root / "pool.sqlite").resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    ) as db:
        for group, hours in zip(q.LANGS, TARGETS[300], strict=True):
            prefix = [r for r in pilot if r[0] == group]
            rows.extend(prefix)
            seen = {r[1] for r in prefix}
            n = sum(r[3] for r in prefix)
            for row in db.execute(
                "SELECT lang,sha,label,samples,source,speaker FROM clips WHERE lang=? AND part='train' ORDER BY id",
                (group,),
            ):
                if n >= hours * q.HOUR:
                    break
                if row[1] not in seen:
                    rows.append(list(row))
                    n += row[3]
            require(n >= hours * q.HOUR, "Insufficient source data")
    return rows, dev


def inventory(state, root, get):
    source_id(state)
    for idx, names in [
        (7, ["25-train.jsonl", "25-dev.jsonl"]),
        (len(state["packs"]) - 1, ["pool.sqlite"]),
    ]:
        entry = state["packs"][idx]
        with zipfile.ZipFile(verify(get(str(idx), entry), entry)) as z:
            for name in names:
                require(z.namelist().count(name) == 1, "Missing or ambiguous manifest")
                (root / name).write_bytes(z.read(name))
    rows, dev = expand(root)
    entry = state["files"]["audit-300"]
    audit = torch.load(
        verify(get("audit-300", entry), entry), weights_only=True, map_location="cpu"
    )
    cache = audit["cache"]
    require(
        signature_for(rows, dev) == audit["signature"], "Audit order or labels changed"
    )
    keys = {r[1] for r in rows + dev}
    require(
        len(keys) == len(rows) + len(dev) and keys == cache.keys(),
        "Duplicate, missing or extra audio",
    )
    require(
        dict(Counter(v["status"] for v in cache.values()))
        == state["audit"]["300"]["counts"],
        "Audit counts changed",
    )
    require(
        all(
            cache[k]["status"] == "REJECT"
            for k, flags in q.index_rows(rows, dev).items()
            if flags
        ),
        "Unsafe row in review or pass",
    )
    base = [r for r in rows if cache[r[1]]["status"] == "PASS"]
    best = state["files"]["scale300-best"]
    blob = torch.load(
        verify(get("scale300-best", best), best), weights_only=True, map_location="cpu"
    )
    digest = hashlib.sha256(
        json.dumps(base, separators=(",", ":")).encode()
    ).hexdigest()
    require(
        blob["config"]["data"] == digest
        and blob["state"]["step"] == state["results"]["scale300"]["best_step"],
        "Training manifest or seed mismatch",
    )
    return rows, dev, cache


def report(rows, cache):
    for g in q.LANGS:
        for status in ("PASS", "REVIEW", "REJECT"):
            group = [r for r in rows if r[0] == g and cache[r[1]]["status"] == status]
            why = Counter("+".join(sorted(cache[r[1]]["flags"])) for r in group)
            print(
                g,
                status,
                len(group),
                round(sum(r[3] for r in group) / q.HOUR, 4),
                dict(why),
                flush=True,
            )


if __name__ == "__main__":
    import sys
    from tempfile import TemporaryDirectory

    base = Path(sys.argv[1])
    with TemporaryDirectory() as tmp:
        rows, dev, cache = inventory(
            json.loads((base / "origin.json").read_text()),
            Path(tmp),
            lambda k, e: base / k,
        )
        report(rows, cache)
