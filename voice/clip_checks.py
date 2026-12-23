"""Read-only 16 kHz speech diagnostics. Flags request inspection, never relabeling.

A loud boundary may be music or noise. Neighbor matches may be recognition
errors. Supply adjacent text only if order within the recording is known.
Silence and level thresholds refer to full scale, not perceived loudness.
"""

import math
import unicodedata

import numpy as np


def _words(text):
    if not isinstance(text, str):
        raise TypeError("Expected text")
    # Retain combining marks in Indic words. Do not drop other scripts.
    # Nasalization variants count for review hints only. Preserve source labels.
    text = unicodedata.normalize("NFC", text.casefold()).replace("ँ", "ं")
    return "".join(
        c if unicodedata.category(c)[0] in "LMN" else " "
        for c in text
        if c not in "\u200c\u200d"
    ).split()


def _overlap(left, right, ref):
    # Match at least two consecutive tokens across this boundary, excluding
    # phrases already covered by the reference. Cap work for long transcripts.
    for n in range(min(len(left), len(right), 16), 1, -1):
        if left[-n:] == right[:n] and not any(
            ref[i : i + n] == right[:n] for i in range(len(ref) - n + 1)
        ):
            return n
    return 0


def _dbfs(x):
    # AC RMS ignores constant microphone bias. Floor for strict JSON.
    return round(20 * math.log10(max(float(np.std(x)), 1e-6)), 2)


def inspect_clip(x, ref, hyp, prev_text="", next_text=""):
    """Measure one decoded, normalized mono float array. No mutations or I/O."""
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or x.dtype.kind != "f":
        raise ValueError("Expected nonempty mono float PCM at 16 kHz")
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError("Expected finite normalized PCM in [-1, 1]")
    x = x.astype(np.float64, copy=False)
    rms = _dbfs(x)
    start, end = _dbfs(x[:320]), _dbfs(x[-320:])
    fraction = float(np.mean(np.abs(x) >= 0.995))
    flags = []
    if rms <= -60:
        flags.append("silence")
    elif rms <= -40:
        flags.append("low_level")
    if fraction >= 0.001:
        flags.append("clipping")
    if x.size < 1600:
        flags.append("too_short")
    elif rms > -60:
        # An energetic first or last 20 ms window deserves a boundary check.
        threshold = max(-45, rms - 3)
        if start >= threshold:
            flags.append("start_truncation_risk")
        if end >= threshold:
            flags.append("end_truncation_risk")
    label, decoded = _words(ref), _words(hyp)
    if not label:
        flags.append("empty_reference")
    if not decoded:
        flags.append("empty_hypothesis")
    before = _overlap(_words(prev_text), decoded, label)
    after = _overlap(decoded, _words(next_text), label)
    if before:
        flags.append("previous_text_overlap")
    if after:
        flags.append("next_text_overlap")
    return {
        "flags": flags,
        "duration_s": len(x) / 16000,
        "rms_dbfs": rms,
        "clip_fraction": fraction,
        "start_dbfs": start,
        "end_dbfs": end,
        "previous_overlap_words": before,
        "next_overlap_words": after,
    }
