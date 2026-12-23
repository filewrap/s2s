"""The label is immutable. Only produce nominations for independent review."""

import hashlib
import json
import re
from collections import defaultdict

from voice.corpus import Hold
from voice.quality import HOUR, LANGS, switch_evidence
from voice.s3 import distance
from voice.text import WORDS, normalize

VERSION = "recheck-1"


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def alias(s):
    return normalize(" ".join(WORDS.get(w, w) for w in s.split()))


def cer(a, b):
    return distance(a, b) / max(1, len(a))


def decide(row, old, whisper, hi="", en=""):
    g, _key, ref, *_ = row
    if old["status"] != "REVIEW":
        return old["status"]
    allowed = {"hi_in": {"hi"}, "en_us": {"en"}, "hinglish": {"hi", "en"}}[g]
    if (
        whisper["language"] not in allowed
        or not 0.8 <= whisper["confidence"] <= 1
        or not 0 <= whisper["no_speech"] < 0.4
    ):
        return "HOLD_LANGUAGE"
    if (
        old.get("language") not in allowed and old.get("confidence", 0) >= 0.8
    ) or "text_language" in old["flags"]:
        return "HOLD_CONFLICT"
    hyp = normalize(whisper["text"])
    if not hyp or len(ref) < 5 or len(ref.split()) < 2:
        return "HOLD_SHORT"
    if re.findall(r"\d+", ref) != re.findall(r"\d+", hyp):
        return "HOLD_NUMBER"
    a, b = alias(ref), alias(hyp)
    if cer(ref, hyp) > 0.25 or cer(a, b) > 0.15:
        return "HOLD_TRANSCRIPT"
    if g == "hinglish":
        if re.search(r"\d", ref) or not (
            switch_evidence(ref, hyp, hyp) and switch_evidence(ref, hi, en)
        ):
            return "HOLD_SWITCH"
        for pattern, raw in [(r"[ऀ-ॿ]+", hi), (r"[a-z]+", en)]:
            words = re.findall(pattern, ref)
            tokens = normalize(raw).split()
            it = iter(tokens)
            if not words or not all(w in it for w in words):
                return "HOLD_ANCHORS"
    else:
        c = normalize(hi if g == "hi_in" else en)
        if not c or re.findall(r"\d+", ref) != re.findall(r"\d+", c):
            return "HOLD_CTC"
        if cer(ref, c) > 0.5 or cer(a, alias(c)) > 0.25 or cer(b, alias(c)) > 0.25:
            return "HOLD_CTC"
    return "CANDIDATE"


def sample(rows, decisions, source):
    groups = defaultdict(list)
    for r in rows:
        v = decisions[r[1]]
        if v == "REJECT":
            continue
        bucket = v if v in ("PASS", "CANDIDATE") else "HOLD"
        groups[r[0], bucket].append(r)
    result = {}
    for (g, bucket), pool in groups.items():
        # Separate controls, blind to status and model output. Check each language.
        if not groups.get((g, "CANDIDATE")):
            continue
        for row in sorted(pool, key=lambda r: digest([VERSION, source, r[1]]))[
            : 80 if bucket == "CANDIDATE" else 10
        ]:
            result[digest([source, VERSION, "blind", row[1]])] = (row, bucket)
    if not result:
        raise Hold("No nominations")
    return dict(sorted(result.items()))


def reviewed(rows, decisions, source, forms):
    panel = sample(rows, decisions, source)
    if len(forms) != 2:
        raise Hold("Two independent reviews required")
    names = set()
    blocked = set()
    for form in forms:
        name = form["reviewer"].strip().casefold()
        if (
            not name
            or name in names
            or form["panel"] != digest(panel)
            or set(form["answers"]) != set(panel)
        ):
            raise Hold("Missing, duplicate or stale review")
        names.add(name)
        for key, (row, bucket) in panel.items():
            value = form["answers"][key]
            if value not in ("OK", "WRONG", "UNSURE"):
                raise Hold("Incomplete votes")
            if bucket in ("PASS", "CANDIDATE") and value != "OK":
                blocked.add(row[0])
    base = [r for r in rows if decisions[r[1]] == "PASS"]
    extra = [r for r in rows if decisions[r[1]] == "CANDIDATE" and r[0] not in blocked]
    if not extra or sum(r[3] for r in base + extra) < 200 * HOUR:
        raise Hold(
            f"DATA_SHORT · {(sum(r[3] for r in base + extra) / HOUR):.3f} h after review"
        )
    return base, base + extra


def verdict(seed, control, trial):
    import math

    for metrics in (seed, control, trial):
        for g in LANGS:
            if not all(
                math.isfinite(metrics[g][m]) and metrics[g][m] >= 0
                for m in ("cer", "wer")
            ):
                raise Hold("Invalid evaluation")
    gain = all(
        trial[g][k] <= ref[g][k]
        for ref in (seed, control)
        for g in LANGS
        for k in ("cer", "wer")
    )
    gain = gain and all(trial[g]["cer"] < control[g]["cer"] for g in LANGS[:2])
    return {
        "use_for_locked_test": gain,
        "all_at_25": all(trial[g]["cer"] <= 0.25 for g in LANGS),
    }
