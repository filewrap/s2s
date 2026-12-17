"""Small offline listening sheet, kept in the same private Drive as the recordings."""

import base64
import html
import io
from itertools import islice
import soundfile as sf
from voice.quality import pcm, LANGS


def page(data, rows, dev, cache):
    out = [
        """<!doctype html><html lang="hi"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'">
    <title>S2S · Audio review</title>
    <style>body{font:16px/1.5 system-ui;max-width:680px;margin:auto;padding:18px}article{border-top:1px solid #bbb;padding:18px 0}audio{width:100%}small{overflow-wrap:anywhere;color:#555}</style>
    <h1>S2S / Audio review</h1><p>Original dev + up to 10 flagged training clips per language. Detector predictions are unverified.</p>"""
    ]
    selected = list(dev)
    for g in LANGS:
        selected.extend(
            islice(
                (r for r in rows if r[0] == g and cache[r[1]]["status"] != "PASS"), 10
            )
        )
    for row in selected:
        g, key, label, *_ = row
        status = cache[key]
        audio = io.BytesIO()
        sf.write(audio, pcm(data, row), 16000, format="FLAC")
        url = base64.b64encode(audio.getvalue()).decode()
        note = " · ".join(
            [
                g,
                "dev" if row in dev else "train",
                status.get("language", "—"),
                *status["flags"],
            ]
        )
        out.append(
            f'<article><b>{html.escape(note)}</b><p>{html.escape(label)}</p><audio controls preload="none" src="data:audio/flac;base64,{url}"></audio><small>{key}</small></article>'
        )
    return "".join(out) + "</html>"


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import torch
    from voice.pipeline import groups_from

    parser = argparse.ArgumentParser(
        description="Build an offline listening sheet locally. Never share or commit the result."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train, dev = [
        groups_from(args.root / f"25-{part}.jsonl") for part in ("train", "dev")
    ]
    cache = torch.load(args.audit, weights_only=True, map_location="cpu")["cache"]
    with args.output.open("x") as out:
        out.write(page(args.root, train, dev, cache))
