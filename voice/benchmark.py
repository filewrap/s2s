"""A locked, independent speech benchmark. No creation of human labels from predictions."""

import json
from collections import Counter
from .quality import LANGS, pcm, text_flags, signal_flags
from .corpus import Hold
from .text import normalize

QUOTAS = {
    "standard": 200,
    "conversation": 150,
    "mixed": 200,
    "technical": 100,
    "accent": 100,
    "noise": 100,
    "english": 100,
    "other": 50,
}
EXPECTED = {
    "standard": "hi_in",
    "conversation": "hi_in",
    "mixed": "hinglish",
    "technical": "hinglish",
    "english": "en_us",
    "other": "other",
}


def load(root, excluded):
    path = root / "benchmark.jsonl"
    if not path.exists():
        raise Hold("BENCHMARK_PENDING · need private benchmark.jsonl and clips")
    keys = {r[1] for r in excluded}
    prompts = {normalize(r[2]) for r in excluded}
    banned = {str(r[5]) for r in excluded if r[5]}
    seen = {g: set() for g in LANGS}
    counts = Counter()
    samples = []
    negatives = []
    for line in path.read_text().splitlines():
        item = json.loads(line)
        kind, g = item["category"], item["group"]
        speaker = item["speaker"]
        if (
            kind not in QUOTAS
            or EXPECTED.get(kind, g) != g
            or (kind in ("accent", "noise") and g not in LANGS[:2])
            or not all(
                isinstance(item.get(k), str)
                and item[k].strip().lower() not in ("", "unknown", "n/a")
                for k in ("rights", "session", "source", "speaker", "text")
            )
            or any(
                item.get(f) is not True
                for f in ("human_verified", "speaker_disjoint", "language_verified")
            )
            or (g == "hinglish" and item.get("spoken_codeswitch_verified") is not True)
        ):
            raise Hold("BENCHMARK_METADATA · missing verification or wrong group")
        t = normalize(item["text"])
        row = [g, item["sha256"], t, item["samples"], item["source"], speaker]
        if row[1] in keys or (t and t in prompts) or speaker in banned:
            raise Hold("BENCHMARK_LEAKAGE · audio, prompt or speaker overlaps")
        keys.add(row[1])
        if t:
            prompts.add(t)
        if signal_flags(pcm(root, row)):
            raise Hold("BENCHMARK_AUDIO")
        counts[kind] += 1
        if g == "other":
            code = item["language"]
            if code in ("hi", "en") or len(code) != 2:
                raise Hold("BENCHMARK_LANGUAGE")
            negatives.append((row, code))
        else:
            if text_flags(row):
                raise Hold("BENCHMARK_TEXT")
            samples.append(row)
            seen[g].add(speaker)
    if counts != QUOTAS or min(map(len, seen.values())) < 10:
        raise Hold("BENCHMARK_COVERAGE · need quotas and >=10 speakers/group")
    return samples, negatives


def result(metrics):
    rates = [metrics[g]["cer"] for g in LANGS]
    return (
        "TARGET_MET"
        if all(0 <= v < 0.50 for v in rates[:2])
        and 0 <= sum(rates) / 3 < 0.50
        and all(0 <= v for v in rates)
        else "QUALITY_HOLD"
    )
