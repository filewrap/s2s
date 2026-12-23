"""Render a small offline blind panel. Only explicit full-panel votes are exportable."""

import base64
import hashlib
import io
import json
from pathlib import Path

import soundfile as sf

from ops.clean_split import digest, require


def render(panel, audio, output):
    require(0 < len(panel) <= 60, "Expected 1 to 60 clips per review")
    tracks = []
    for key, (row, bucket) in panel.items():
        group, sha, text, count, *_ = row
        require(bucket == "BLIND", "Use a blind panel")
        payload = audio(row)
        info = sf.info(io.BytesIO(payload))
        require(
            info.format == "FLAC"
            and info.subtype == "PCM_16"
            and info.channels == 1
            and info.samplerate == 16000
            and info.frames == count,
            "Invalid review audio",
        )
        samples, _ = sf.read(io.BytesIO(payload), dtype="int16")
        require(
            hashlib.sha256(samples.astype("<i2").tobytes()).hexdigest() == sha,
            "Audio hash mismatch",
        )
        tracks.append(
            [
                key,
                {"hi_in": "हिंदी", "hinglish": "Hinglish", "en_us": "English"}[group],
                text,
                base64.b64encode(payload).decode("ascii"),
            ]
        )
    data = json.dumps(tracks, ensure_ascii=False).replace("<", r"\u003c")
    template = (
        Path(__file__).with_name("listening_room.html").read_text(encoding="utf8")
    )
    with Path(output).open("x", encoding="utf8") as out:
        out.write(
            template.replace("__HASH__", digest(panel)).replace("__TRACKS__", data)
        )
