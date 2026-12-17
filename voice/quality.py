"""Read-only checks on decoded PCM and labels. Never use auditor output as a target."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from .text import normalize, encode
from .s3 import distance
from .corpus import Hold

LANGS = ("hi_in", "hinglish", "en_us")
TRAIN = "1161576d71f9dff8f7bccc4e711bcf5166b80633891e158bbccd67a6d54da134"
DEV = "e9707918d6ea262ae6d7bb78b6ed186b66e1e71966a05075377a8da5bc8cdba3"
HELD = "e40f6307d16b4d95d91d42c53880638570ed359ee3a73ef19cbbe2c90bd93f1d"
MARK = re.compile(
    r"\b(unintelligible|inaudible|uninteligible|unintelligable|crosstalk|background noise|non speech)\b",
    re.I,
)
HOUR = 57_600_000


def text_flags(row):
    g, key, t, n, source, speaker = row
    if (
        not re.fullmatch("[0-9a-f]{64}", key)
        or g not in LANGS
        or not source
        or type(n) != int
        or n < 512
    ):
        raise Hold("INVALID_ROW · unsafe identity, duration or group")
    flags = []
    if MARK.search(t):
        flags.append("placeholder")
    if not t or normalize(t) != t:
        flags.append("invalid_label")
    else:
        ids = encode(t)
        if len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > (n // 160 + 2) // 2:
            flags.append("ctc_alignment")
    deva = bool(re.search("[अ-ह]", t))
    latin = bool(re.search("[a-z]", t))
    if (
        (g != "en_us" and not deva)
        or (g != "hi_in" and not latin)
        or (g == "en_us" and deva)
    ):
        flags.append("script")
    return flags


def index_rows(rows, dev):
    keys = set()
    held = {r[1] for r in dev}
    prompts = {r[2] for r in dev}
    speakers = {(r[0], str(r[5])) for r in dev if r[5]}
    if len(held) != len(dev) or any(text_flags(r) for r in dev):
        raise Hold("DEV_INTEGRITY · review the original validation set")
    result = {}
    for r in rows:
        flags = text_flags(r)
        if r[1] in keys:
            raise Hold("DUPLICATE_PCM · duplicated training key")
        keys.add(r[1])
        if r[1] in held or r[2] in prompts or (r[0], str(r[5])) in speakers:
            flags.append("dev_overlap")
        result[r[1]] = flags
    return result


def pcm(root, row):
    _, key, _, n, *_ = row
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise Hold("INVALID_KEY")
    path = root / "clips" / key[:2] / (key + ".flac")
    x, rate = sf.read(path, dtype="int16")
    if (
        rate != 16000
        or x.shape != (n,)
        or hashlib.sha256(x.astype("<i2").tobytes()).hexdigest() != key
    ):
        raise Hold("PCM_MISMATCH · restore the private audio")
    return x.astype(np.float32) / 32768


def signal_flags(x):
    if not np.isfinite(x).all() or np.mean(x * x) < 1e-6:
        return ["silence"]
    flags = []
    if np.mean(np.abs(x) > 0.995) > 0.01:
        flags.append("clipping")
    if len(x) > 480000:
        flags.append("over_30s")
    if np.mean(np.abs(x) > 0.005) < 0.025:
        flags.append("low_activity")
    return flags


def compare(row, lang, prob, hyp, text_lang=None):
    g, _, ref, *_ = row
    findings = []
    allowed = {"hi_in": {"hi"}, "en_us": {"en"}, "hinglish": {"en", "hi"}}[g]
    if lang not in allowed or not 0.5 <= prob <= 1:
        findings.append("speech_language")
    if text_lang and text_lang not in allowed:
        findings.append("text_language")
    decoded = normalize(hyp)
    delta = distance(ref, decoded) / max(1, len(ref))
    if not decoded or delta > 0.65:
        findings.append("alignment_review")
    if g == "hinglish" and not (
        re.search("[a-z]", decoded) and re.search("[अ-ह]", decoded)
    ):
        findings.append("switch_uncertain")
    return dict(
        flags=findings,
        language=lang,
        confidence=round(prob, 4),
        text_language=text_lang,
        auditor_cer=round(delta, 4),
    )


def switch_evidence(label, hindi, english):
    # Two forced passes can recover switches transcribed in one script by language auto-detection.
    # Require the same nontrivial lexical items on both sides, not merely a Latin character.
    def words(text, pattern):
        return set(re.findall(pattern, normalize(text)))

    def matched(pattern, hyp):
        target = words(label, pattern)
        return bool(target) and len(target & words(hyp, pattern)) * 2 >= len(target)

    return matched(r"[a-z]{3,}", english) and matched(r"[ऀ-ॿ]{2,}", hindi)


class Listener:
    """Independent multilingual screening. No network requests with audio."""

    def __init__(self, device):
        import whisper
        from langid.langid import LanguageIdentifier, model

        self.detector = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self.device = device
        self.model = whisper.load_model("small", device=device).eval()
        self.options = whisper.DecodingOptions(
            fp16=str(device).startswith("cuda"), without_timestamps=True, temperature=0
        )

    def batch(self, items):
        import torch, whisper

        with torch.inference_mode():
            mel = torch.stack(
                [whisper.log_mel_spectrogram(whisper.pad_or_trim(x)) for _, x in items]
            ).to(self.device)
            features = self.model.encoder(mel.half() if self.options.fp16 else mel)
            _, probs = self.model.detect_language(features)
            decoded = whisper.decode(self.model, features, self.options)
            second = {}
            for code in ("hi", "en"):
                positions = [
                    i
                    for i, (row, _) in enumerate(items)
                    if row[0] == "hinglish"
                    and decoded[i].language in ("hi", "en")
                    and decoded[i].language != code
                ]
                if positions:
                    forced = whisper.decode(
                        self.model,
                        features[positions],
                        self.options,
                        language=code,
                        sample_len=128,
                    )
                    second.update(
                        {i: o.text for i, o in zip(positions, forced, strict=True)}
                    )
        out = []
        for (row, _), d, prob in zip(items, decoded, probs, strict=True):
            lang, confidence = self.detector.classify(row[2])
            out.append(
                compare(
                    row,
                    d.language,
                    prob[d.language],
                    d.text,
                    lang
                    if confidence >= 0.95 and len(row[2]) >= 30 and row[0] != "hinglish"
                    else None,
                )
            )
        for i, alt in second.items():
            original = decoded[i]
            hi, en = (
                (original.text, alt)
                if original.language == "hi"
                else (alt, original.text)
            )
            evidence = switch_evidence(items[i][0][2], hi, en) or switch_evidence(
                items[i][0][2], original.text, original.text
            )
            flags = out[i]["flags"]
            if evidence and "switch_uncertain" in flags:
                flags.remove("switch_uncertain")
            if not evidence and "switch_uncertain" not in flags:
                flags.append("switch_uncertain")
            out[i]["lexical_support"] = evidence
        return out


def summary(rows, findings):
    return {
        g: dict(
            clips=len(rs),
            hours=round(sum(r[3] for r in rs) / HOUR, 4),
            flagged=sum(bool(findings[r[1]]) for r in rs),
            reasons=dict(Counter(f for r in rs for f in findings[r[1]])),
        )
        for g in LANGS
        for rs in [[r for r in rows if r[0] == g]]
    }


def screen(root, train, dev, listener, cache, tick, batch=8):
    flags = index_rows(train, dev)
    rows = dev + train
    for i in range(0, len(rows), batch):
        todo = []
        for row in rows[i : i + batch]:
            key = row[1]
            if key in cache:
                continue
            audio = pcm(root, row)
            issues = flags.get(key, []) + signal_flags(audio)
            if issues:
                cache[key] = dict(status="REJECT", flags=issues)
            else:
                todo.append((row, audio))
        if todo:
            for (row, _), result in zip(todo, listener.batch(todo), strict=True):
                cache[row[1]] = dict(
                    status="REVIEW" if result["flags"] else "PASS", **result
                )
        tick(len(cache), len(rows))
    return [r for r in train if cache[r[1]]["status"] == "PASS"]


if __name__ == "__main__":
    import sys
    from .pipeline import groups_from

    root = Path(sys.argv[1])
    rows, dev = [groups_from(root / f"25-{name}.jsonl") for name in ("train", "dev")]
    print(json.dumps(summary(rows, index_rows(rows, dev)), indent=2))
