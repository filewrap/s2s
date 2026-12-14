"""Read-only S3.2 checks for the Kaggle rescue runner."""

import json
import re
import sqlite3
from contextlib import closing


def audit(work):
    import soundfile as sf

    from voice.corpus import ASR, MIX

    if not (work / "pool.sqlite").is_file():
        raise RuntimeError("No local index. Run --local first.")
    with closing(sqlite3.connect(f"file:{work}/pool.sqlite?mode=ro", uri=True)) as db:
        records = {
            row[0]: row[1:]
            for row in db.execute("SELECT sha,lang,label,samples,source,speaker,part FROM clips")
        }
    for key, row in records.items():
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise RuntimeError("Invalid clip ID in local index.")
        path = work / "clips" / key[:2] / (key + ".flac")
        if not path.is_file():
            raise RuntimeError("Missing indexed audio. Run --local to recover public clips.")
        info = sf.info(path)
        if (info.format, info.channels, info.samplerate, info.frames) != ("FLAC", 1, 16000, row[2]):
            raise RuntimeError("Unexpected audio format or length in " + path.name)
    counts = {}
    used = set()
    for part in ("train", "dev"):
        manifest = work / f"5-{part}.jsonl"
        if not manifest.is_file():
            raise RuntimeError("Missing " + manifest.name + ". Run --local.")
        samples = dict.fromkeys(ASR, 0)
        clips = dict.fromkeys(ASR, 0)
        for line in manifest.read_text(encoding="utf8").splitlines():
            lang, key, label, frames, source, speaker = json.loads(line)
            if (
                key in used
                or lang not in samples
                or records.get(key) != (lang, label, frames, source, speaker, part)
            ):
                raise RuntimeError("Duplicate or inconsistent audio in " + manifest.name)
            used.add(key)
            clips[lang] += 1
            samples[lang] += frames
        for lang, hours in zip(ASR, MIX[5]):
            if (part == "train" and samples[lang] < hours * 3600 * 16000) or (
                part == "dev" and clips[lang] < 32
            ):
                raise RuntimeError("Incomplete " + manifest.name + " for " + lang)
        counts[part] = sum(clips.values())
        print(part, clips, flush=True)
    print(
        f"LOCAL READY · {len(records)} indexed FLAC · {counts['train']} train · {counts['dev']} dev",
        flush=True,
    )
