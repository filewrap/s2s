"""Incremental, train-only data intake for the unattended Hindi ASR curriculum."""

import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from .prepare import ASR, CAT, clean_audio, fetch
from .text import normalize

# Cumulative minimums in hours, in the order Hindi, mixed, English.
MIX = {5: (2.5, 1.5, 1), 25: (14, 8, 3), 100: (65, 32, 3), 300: (237, 60, 3), 500: (437, 60, 3)}
GATED = [
    ("IndicVoices", "c96f9088f138cf89d419da7e8e643e1f05c00a87", 82),
    ("Kathbath", "5b9e92849222026d9141acba4e8434fe816396bf", 32),
]
SHARDS = json.loads(Path(__file__).with_name("mucs_train.json").read_text())
# Two speakers of the pilot shard. Their recordings never enter the new training pool.
DEV_SPEAKERS = {"100051", "106718"}


class Hold(Exception):
    """Action required. Keep existing work and do not loop on a permanent failure."""


def sources(group):
    if group == "hinglish":
        for i, shard in enumerate(SHARDS):
            yield ("hinglish" if i == 0 else f"mix-{i:02}"), {**CAT[group], **shard}
        return
    yield group, CAT[group]
    if group == "hi_in":
        for repo, rev, n in GATED:
            for i in range(n):
                yield (
                    f"{repo}-{i:03}",
                    dict(
                        repo="ai4bharat/" + repo,
                        revision=rev,
                        path=f"hindi/train-{i:05}-of-{n:05}.parquet",
                        gated=True,
                        license="CC-BY-4.0",
                    ),
                )


def download(key, item, cache, progress):
    if not item.get("gated"):
        return fetch(key, cache, {key: item}, progress)
    token = os.getenv("HF_TOKEN")
    if not token:
        raise Hold(f"Need approved read access for {item['repo']}. Set HF_TOKEN and restart.")
    from huggingface_hub import hf_hub_download

    try:
        return Path(
            hf_hub_download(
                repo_id=item["repo"],
                filename=item["path"],
                repo_type="dataset",
                revision=item["revision"],
                token=token,
                cache_dir=str(cache / "hub"),
            )
        )
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", 0) in (401, 403):
            raise Hold(
                f"Read access required for {item['repo']}. Check approved account and token."
            ) from None
        raise


def rows(file, group, gated):
    if gated:
        cols = ["audio_filepath", "text", "speaker_id"]
    elif group == "hinglish":
        cols = ["audio", "transcript", "speaker_id"]
    else:
        cols = ["audio", "transcription"]
    for batch in pq.ParquetFile(file).iter_batches(batch_size=16, columns=cols, use_threads=False):
        for r in batch.to_pylist():
            audio = r[cols[0]]
            if not audio or not audio.get("bytes"):
                continue
            text = normalize(r[cols[1]] or "")
            if not text or len(text) > 340:
                continue
            if group == "hinglish" and not (re.search("[a-z]", text) and re.search("[अ-ह]", text)):
                continue
            yield (
                text,
                str(r["speaker_id"]) if r.get("speaker_id") is not None else "",
                audio["bytes"],
            )


def split(group, text, speaker, gated):
    if gated:
        return "train"
    if group == "hinglish":
        return "dev" if speaker in DEV_SPEAKERS else "train"
    return "dev" if int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 16 == 0 else "train"


def check_disk(path, gb):
    if shutil.disk_usage(path).free < gb * 1e9:
        raise Hold(f"Low disk space. Free at least {gb:g} GB before resuming.")


class Pool:
    def __init__(self, root):
        self.root = root
        self.cache = root / "cache" / "train"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "pool.sqlite")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS clips (
            id INTEGER PRIMARY KEY, lang TEXT, part TEXT, sha TEXT UNIQUE, label TEXT,
            samples INTEGER, speaker TEXT, source TEXT);
          CREATE INDEX IF NOT EXISTS prompts ON clips(label,part);
          CREATE INDEX IF NOT EXISTS groups_idx ON clips(lang,part,id);
          CREATE TABLE IF NOT EXISTS cursor_state(name TEXT PRIMARY KEY, checked INTEGER, accepted INTEGER);
          CREATE TABLE IF NOT EXISTS done (name TEXT PRIMARY KEY, source TEXT, accepted INTEGER);
        """)

    def totals(self):
        return dict(
            self.db.execute(
                "SELECT lang,sum(samples)/57600000. FROM clips WHERE part='train' GROUP BY lang"
            )
        )

    def obtain(self, key, item, notify):
        cached = self.cache / (key + ".parquet")
        present = (
            not item.get("gated")
            and cached.is_file()
            and cached.stat().st_size == item.get("bytes")
        )
        check_disk(self.root, 3 if present else 5)
        notify(f"Verifying cached {key}" if present else f"Downloading {key}", self.totals())
        totals = self.totals()

        def progress(size, total):
            notify(f"Downloading {key} · {size / 1e6:.0f} / {total / 1e6:.0f} MB", totals)

        return download(key, item, self.cache, progress)

    def recover_missing(self, notify):
        """Rehydrate public files from their original shard without changing the index."""
        missing = {}
        for key, sha in self.db.execute("SELECT source,sha FROM clips"):
            if not re.fullmatch("[a-f0-9]{64}", sha):
                raise Hold("Invalid clip ID in local index.")
            path = self.root / "clips" / sha[:2] / (sha + ".flac")
            if not path.is_file() or not path.stat().st_size:
                missing.setdefault(key, {})[sha] = path
        for key, wanted in missing.items():
            source = next(
                (
                    (group, item)
                    for group in ASR
                    for name, item in sources(group)
                    if name == key and not item.get("gated")
                ),
                None,
            )
            if source is None:
                raise Hold("Missing private audio. Restore the matching Drive snapshot.")
            group, item = source
            file = self.obtain(key, item, notify)
            totals = self.totals()
            for i, (_, _, payload) in enumerate(rows(file, group, False)):
                if i % 50 == 0:
                    notify(f"Recovering {key} · {len(wanted)} missing · clip {i + 1}", totals)
                pcm = clean_audio(payload, 16000)
                if pcm is None:
                    continue
                sha = hashlib.sha256(pcm.tobytes()).hexdigest()
                if sha in wanted:
                    self.write_audio(wanted.pop(sha), pcm)
                    if not wanted:
                        break
            if wanted:
                raise Hold(
                    f"Could not reproduce {len(wanted)} clips from {key}. Check the original environment."
                )
            if (
                file.parent == self.cache
                and not self.db.execute(
                    "SELECT 1 FROM cursor_state WHERE name=?", (key,)
                ).fetchone()
            ):
                file.unlink()

    @staticmethod
    def write_audio(path, pcm):
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        sf.write(tmp, pcm, 16000, subtype="PCM_16", format="FLAC")
        tmp.replace(path)

    def ingest(self, group, key, item, notify):
        if self.db.execute("SELECT 1 FROM done WHERE name=?", (key,)).fetchone():
            return
        file = self.obtain(key, item, notify)
        totals = self.totals()
        start, accepted = self.db.execute(
            "SELECT checked, accepted FROM cursor_state WHERE name=?", (key,)
        ).fetchone() or (0, 0)
        last = 0.0
        with self.db:
            for i, (text, speaker, payload) in enumerate(rows(file, group, item.get("gated"))):
                if i < start:
                    if time.monotonic() - last > 4:
                        notify(f"Resuming {key} · {i} / {start} clips", totals)
                        last = time.monotonic()
                    continue
                if i % 100 == 0:
                    # Commit labels, file identities and offset together. A crash replays at most
                    # the current group, with each FLAC written before SQLite commits its row.
                    self.db.execute(
                        "INSERT OR REPLACE INTO cursor_state VALUES(?,?,?)", (key, i, accepted)
                    )
                    self.db.commit()
                if i == start or i % 50 == 0 or time.monotonic() - last >= 4:
                    notify(f"Checking {key} · clip {i + 1} · {accepted} accepted", self.totals())
                    last = time.monotonic()
                    check_disk(self.root, 3)
                part = split(group, text, speaker, item.get("gated"))
                known = self.db.execute(
                    "SELECT part FROM clips WHERE label=? LIMIT 3", (text,)
                ).fetchall()
                if any(p != part for (p,) in known) or len(known) >= (1 if part == "dev" else 3):
                    continue
                pcm = clean_audio(payload, 16000)
                if pcm is None:
                    continue
                required = len(text) + sum(a == b for a, b in zip(text, text[1:]))
                if required > (len(pcm) // 160 + 2) // 2:
                    continue
                sha = hashlib.sha256(pcm.tobytes()).hexdigest()
                path = self.root / "clips" / sha[:2] / (sha + ".flac")
                if not self.db.execute(
                    "INSERT OR IGNORE INTO clips(lang,part,sha,label,samples,speaker,source) VALUES(?,?,?,?,?,?,?)",
                    (group, part, sha, text, len(pcm), speaker, key),
                ).rowcount:
                    continue
                self.write_audio(path, pcm)
                accepted += 1
            if not accepted:
                raise Hold(f"No usable clips from {key}. Check source schema and filters.")
            self.db.execute("DELETE FROM cursor_state WHERE name=?", (key,))
            self.db.execute(
                "INSERT INTO done VALUES(?,?,?)", (key, json.dumps(item, sort_keys=True), accepted)
            )
        # Keep private clips and a source ledger. The raw public shard can be downloaded again.
        if file.parent == self.cache and not item.get("gated"):
            file.unlink()

    def stage(self, hours, notify):
        files = []
        limits = list(MIX[hours])
        for j in [2, 1, 0]:
            group = ASR[j]
            for key, item in sources(group):
                pending = self.db.execute(
                    "SELECT 1 FROM cursor_state WHERE name=?", (key,)
                ).fetchone()
                if self.totals().get(group, 0) >= limits[j] and not pending:
                    break
                self.ingest(group, key, item, notify)
            have = self.totals().get(group, 0)
            if have < limits[j]:
                if j == 1 and hours >= 100 and have >= hours * 0.08:
                    limits[0] += limits[j] - have
                    limits[j] = have
                else:
                    raise Hold(
                        f"{group}: only {have:.2f} eligible hours for {limits[j]:.2f} requested."
                    )
        for part in ["train", "dev"]:
            target = self.root / f"{hours}-{part}.jsonl"
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                with tmp.open("w", encoding="utf8") as f:
                    for group, goal in zip(ASR, limits):
                        seconds = 0
                        count = 0
                        # Keep each existing stage prefix and shuffle speakers within each shard.
                        cursor = self.db.execute(
                            "SELECT sha,label,samples,source,speaker FROM clips WHERE lang=? AND part=? ORDER BY id",
                            (group, part),
                        )
                        pool = list(cursor)
                        if part == "dev":
                            # Keep the exact same validation set across curriculum stages.
                            pool = [r for r in pool if r[3] == group]
                            random.Random(2307).shuffle(pool)
                        if part == "train":
                            by_source = {}
                            for row in pool:
                                by_source.setdefault(row[3], []).append(row)
                            pool = []
                            for source, items in by_source.items():
                                random.Random(source).shuffle(items)
                                pool.extend(items)
                        for sha, text, n, source, speaker in pool:
                            f.write(
                                json.dumps(
                                    [group, sha, text, n, source, speaker], ensure_ascii=False
                                )
                                + "\n"
                            )
                            count += 1
                            seconds += n / 16000
                            if (part == "dev" and count == 32) or (
                                part == "train" and seconds >= goal * 3600
                            ):
                                break
                        if part == "dev" and count < 32:
                            raise Hold("Insufficient independent validation prompts for " + group)
                tmp.replace(target)
            files.append(target)
        return files
