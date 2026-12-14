"""Matched, transcript-disjoint ASR probes. No optimizer or training on test examples."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
import torch

from .prepare import ASR, clean_audio, fetch, samples
from .s3 import load_model, scores
from .text import normalize
from .train import dataset

TEST = json.loads(Path(__file__).with_name("eval_sources.json").read_text())


def add_unique(rows, item):
    for field in ("pcm_sha256", "text"):
        if item[field] in rows[field]:
            return False
    for field in rows:
        rows[field].add(item[field])
    return True


def make_probe(root, cache, count=12):
    cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = dict(zip(ASR, pool.map(lambda k: fetch(k, cache, TEST), ASR)))
    seen = {"pcm_sha256": set(), "text": set()}
    for line in (root / "asr.jsonl").read_text().splitlines():
        row = json.loads(line)
        for field in seen:
            seen[field].add(row[field])
    records = []
    (root / "probe").mkdir(exist_ok=True)
    for group in ASR:
        taken = 0
        for uid, raw, speaker, payload in samples(group, files):
            pcm = clean_audio(payload, 16000)
            text = normalize(raw)
            if pcm is None or not text:
                continue
            sha = hashlib.sha256(pcm.tobytes()).hexdigest()
            item = dict(
                uid=uid,
                group=group,
                speaker=speaker,
                split="test",
                rate=16000,
                samples=len(pcm),
                pcm_sha256=sha,
                text=text,
                raw=raw,
                audio=f"probe/{sha}.flac",
                license=TEST[group]["license"],
                revision=TEST[group]["revision"],
            )
            if not add_unique(seen, item):
                continue
            sf.write(root / item["audio"], pcm, 16000, subtype="PCM_16")
            records.append(item)
            taken += 1
            if taken == count:
                break
        if taken != count:
            raise ValueError("Insufficient test data for " + group)
    (root / "test.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )


def assess(root, checkpoints, output):
    groups = dataset(root / "test.jsonl", "asr", split="test")
    report = {}
    for path in checkpoints:
        model, state = load_model(path, "cpu")
        results = scores(model, groups, "cpu")
        summary = {
            name: {k: v for k, v in g.items() if k != "examples"} for name, g in results.items()
        }
        key = f"{path.stem}-{state['step']}"
        print(key, summary, flush=True)
        report[key] = summary
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/assessment.json"))
    p.add_argument("--cache", type=Path, default=Path("cache/eval"))
    a = p.parse_args()
    torch.set_num_threads(2)
    if not (a.root / "test.jsonl").exists():
        make_probe(a.root, a.cache)
    assess(a.root, a.checkpoints, a.out)
