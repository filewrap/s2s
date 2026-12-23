"""Offline character CTC forced alignment for review, with blank at index zero.

Use only valid frames from one recording. Times are approximate emission spans,
not speech cuts. Confidence is the geometric mean of peak character posteriors
on the forced path. It is not a calibrated transcript correctness probability.
"""

import itertools
import math
import re

import numpy as np

from voice.text import SYMBOLS, encode


def _viterbi(scores, target):
    # Expanded sequence has a blank before, between and after characters.
    frames = scores.shape[0]
    repeats = sum(a == b for a, b in itertools.pairwise(target))
    if frames < len(target) + repeats:
        raise ValueError("Too few CTC frames for reference")
    labels = np.zeros(2 * len(target) + 1, dtype=np.int32)
    labels[1::2] = target
    # A jump of two skips a blank only between distinct nonblank labels.
    allowed = (labels[2:] != 0) & (labels[2:] != labels[:-2])
    back = np.zeros((frames, len(labels)), dtype=np.uint8)
    options = np.full((3, len(labels)), -np.inf)
    prev = np.full(len(labels), -np.inf)
    prev[0] = 0
    for t, frame in enumerate(scores):
        options[0] = prev
        options[1, 1:] = prev[:-1]
        options[2, 2:] = np.where(allowed, prev[:-2], -np.inf)
        back[t] = options.argmax(axis=0)
        prev = options.max(axis=0) + frame[labels]
    state = len(labels) - 2 + int(prev[-1] > prev[-2])
    if not math.isfinite(prev[state]):
        raise ValueError("No finite CTC path for reference")
    path = np.empty(frames, dtype=np.int32)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    return path


def align(log_probs, text, duration_s):
    """Align an unchanged transcript to a [frames, alphabet] log-softmax array."""
    scores = np.asarray(log_probs, dtype=np.float64)
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Expected positive finite clip duration")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty reference")
    try:
        target = encode(text)
    except KeyError as exc:
        raise ValueError("Reference is outside the ASR alphabet") from exc
    if (
        scores.ndim != 2
        or scores.shape[1] != len(SYMBOLS)
        or not scores.shape[0]
        or np.isnan(scores).any()
        or np.any(scores > 0)
        or not np.allclose(np.exp(scores).sum(axis=1), 1.0, atol=0.002)
    ):
        raise ValueError("Expected valid unpadded CTC log probabilities")
    path = _viterbi(scores, target)
    # Odd state 2*i+1 emits character i. Spaces constrain the path but are
    # excluded from the reported word scores.
    frames = np.flatnonzero(path % 2)
    chars = path[frames] // 2
    peaks = np.full(len(text), -np.inf)
    np.maximum.at(peaks, chars, scores[frames, np.asarray(target)[chars]])
    first = np.searchsorted(chars, np.arange(len(text)))
    last = np.searchsorted(chars, np.arange(len(text)), side="right") - 1
    words = []
    for match in re.finditer(r"\S+", text):
        lo, hi = match.span()
        evidence = peaks[lo:hi]
        confidence = math.exp(float(evidence.mean()))
        # Triage only. A single unsupported token can hide in a long word.
        weak = confidence < 0.25 or float(evidence.min()) < math.log(0.01)
        words.append(
            {
                "word": match.group(),
                "start_s": int(frames[first[lo]]) / len(path) * duration,
                "end_s": (int(frames[last[hi - 1]]) + 1) / len(path) * duration,
                "confidence": confidence,
                "weak": weak,
            }
        )
    count = sum(w["weak"] for w in words)
    letters = peaks[np.array(list(text)) != " "]
    return {
        "words": words,
        "weak_words": count,
        "flags": ["weak_word_support"] if count else [],
        "confidence": math.exp(float(letters.mean())),
    }
