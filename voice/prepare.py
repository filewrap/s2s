"""Build a reproducible local training subset. No Hub credentials or uploads."""

import argparse
import hashlib
import io
import json
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from .text import normalize

CAT = json.loads(Path(__file__).with_name("sources.json").read_text())
ASR = ["hi_in", "hinglish", "en_us"]
TTS = ["hi_F", "hi_M"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(key, cache, catalog=CAT, progress=None):
    item = catalog[key]
    dest = cache / (key + Path(item["path"]).suffix)
    if dest.is_file() and dest.stat().st_size == item["bytes"] and digest(dest) == item["sha256"]:
        return dest
    url = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}".format(**item)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        start = part.stat().st_size if part.exists() else 0
        if start >= item["bytes"]:
            part.unlink()
            start = 0
        try:
            print(f"{key}: {start / 1e6:.1f} / {item['bytes'] / 1e6:.1f} MB", flush=True)
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
            with urllib.request.urlopen(req, timeout=120) as response:
                append = response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Invalid range for " + key)
                with part.open("ab" if append else "wb") as out:
                    for block in iter(lambda: response.read(2**20), b""):
                        out.write(block)
                        if progress and out.tell() % (16 * 2**20) < len(block):
                            progress(out.tell(), item["bytes"])
            if part.stat().st_size != item["bytes"]:
                raise OSError("Incomplete download of " + key)
            if digest(part) != item["sha256"]:
                part.unlink()
                raise OSError("SHA256 mismatch for " + key)
            part.replace(dest)
            return dest
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def samples(key, files):
    if key in TTS:
        rows = pq.read_table(files[key + "_index"]).to_pylist()
        random.Random(42).shuffle(rows)
        with files[key].open("rb") as f:
            for row in rows:
                if (
                    row["shard"] != CAT[key]["path"]
                    or row["split"] != "train"
                    or row["source_split"] != "train"
                    or row["source_dataset"] != "ai4bharat/Rasa"
                    or row["speaker"] != key
                ):
                    continue
                f.seek(row["member_offset"])
                yield row["id"], row["text"], key, f.read(row["member_size"])
    else:
        mixed = key == "hinglish"
        cols = (
            ["segment_id", "transcript", "speaker_id"] if mixed else ["path", "transcription", "id"]
        )
        if mixed:
            # This particular shard is ordered by speaker. Round robin across
            # its speaker IDs instead of filling the pilot with one speaker.
            table = pq.read_table(files[key], columns=["audio", *cols], use_threads=False)
            by_speaker = {}
            for idx, row in enumerate(table.select(cols).to_pylist()):
                raw = row["transcript"] or ""
                if re.search("[a-zA-Z]", raw) and re.search("[अ-ह]", raw):
                    by_speaker.setdefault(row["speaker_id"], []).append(idx)
            rng = random.Random(42)
            for bucket in by_speaker.values():
                rng.shuffle(bucket)
            while any(by_speaker.values()):
                for speaker, bucket in by_speaker.items():
                    if bucket:
                        row = table.slice(bucket.pop(), 1).to_pylist()[0]
                        yield (
                            str(row["segment_id"]),
                            row["transcript"],
                            str(speaker),
                            row["audio"]["bytes"],
                        )
        else:
            for batch in pq.ParquetFile(files[key]).iter_batches(
                batch_size=16, columns=["audio", *cols]
            ):
                for row in batch.to_pylist():
                    if row["transcription"]:
                        yield str(row["path"]), row["transcription"], None, row["audio"]["bytes"]


def clean_audio(payload, target):
    x, sr = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    if not 1 <= len(x) / sr <= 12 or not np.isfinite(x).all():
        return
    x = x.mean(1)
    if np.mean(x**2) < 1e-7 or np.mean(abs(x) >= 0.999) > 0.01:
        return
    if sr != target:
        x = resample_poly(x, target, sr)
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")


def prepare(keys, count, cache, root):
    if count < 1:
        raise ValueError("count must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    clips = root / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    names = keys + [k + "_index" for k in keys if k in TTS]
    with ThreadPoolExecutor(max_workers=2) as pool:
        files = dict(zip(names, pool.map(lambda k: fetch(k, cache), names)))
    manifest, seen, prompts = [], set(), set()
    for key in keys:
        rate = 24000 if key in TTS else 16000
        taken = 0
        for uid, raw, speaker, payload in samples(key, files):
            text = normalize(raw, spoken=key in TTS)
            if not text or (key, text) in prompts:
                continue
            pcm = clean_audio(payload, rate)
            if pcm is None:
                continue
            sha = hashlib.sha256(pcm.tobytes()).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            prompts.add((key, text))
            file = clips / (sha + ".flac")
            sf.write(file, pcm, rate, subtype="PCM_16")
            manifest.append(
                dict(
                    group=key,
                    uid=uid,
                    speaker=speaker,
                    text=text,
                    raw=raw,
                    rate=rate,
                    samples=len(pcm),
                    pcm_sha256=sha,
                    split="train",
                    audio=file.relative_to(root).as_posix(),
                    revision=CAT[key]["revision"],
                    license=CAT[key]["license"],
                )
            )
            taken += 1
            if taken == count:
                break
        if taken < count:
            raise ValueError(f"{key}: only {taken} eligible clips in this shard. Lower --count.")
    for task, groups in [("asr", ASR), ("tts", TTS)]:
        records = [r for r in manifest if r["group"] in groups]
        if not records:
            continue
        tmp = root / (task + ".tmp")
        tmp.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
        )
        tmp.replace(root / (task + ".jsonl"))
        print(
            task,
            Counter(r["group"] for r in records),
            round(sum(r["samples"] / r["rate"] for r in records), 2),
            "seconds",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["asr", "tts", "both"], default="both")
    p.add_argument("--count", type=int, default=32, help="Clips per group")
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--root", type=Path, default=Path("data"))
    a = p.parse_args()
    prepare({"asr": ASR, "tts": TTS, "both": ASR + TTS}[a.task], a.count, a.cache, a.root)
