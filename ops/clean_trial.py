"""Offline paired trial. Default is a read-only inspection.

Run python -m ops.clean_trial --spec private.json to inspect first.
Spec keys: data (clips root with 25-dev.jsonl), train (candidate JSONL),
seed (scale300-best file), seed_sha256, steps, blocked (all hard exclusions
as a list of audio hashes), previous and panels (lists of pairs of panel and
votes JSON paths). Paths are relative to the spec. Include every historical
veto and review the fingerprint and inventory before explicitly using
--run --sha256 TRUSTED_FINGERPRINT --out NEW_DIR. No production writes.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from ops.clean_split import digest, read_json, require, reviewed_split

GROUPS = ("hi_in", "hinglish", "en_us")
DEV_SHA = "e9707918d6ea262ae6d7bb78b6ed186b66e1e71966a05075377a8da5bc8cdba3"


def coverage(rows):
    counts = {g: {"clips": 0, "samples": 0} for g in GROUPS}
    for row in rows:
        counts[row[0]]["clips"] += 1
        counts[row[0]]["samples"] += row[3]
    # Minimum experiment guard only. These thresholds do not certify quality.
    ready = all(
        c["clips"] >= 128 and c["samples"] >= 28_800_000 for c in counts.values()
    )
    return {"groups": counts, "coverage_ok": ready}


def scores(metrics):
    raw = {g: {k: metrics[g][k] for k in ("cer", "wer")} for g in GROUPS}
    require(
        all(
            type(x) in (int, float) and math.isfinite(x) and x >= 0
            for m in raw.values()
            for x in m.values()
        ),
        "Invalid validation",
    )
    return raw


def comparison(start, end):
    start, end = scores(start), scores(end)
    delta = {g: {k: end[g][k] - start[g][k] for k in start[g]} for g in GROUPS}
    result = {"raw": end, "delta_from_source": delta}
    for pct in (25, 2):
        hits = {g: end[g]["cer"] <= pct / 100 for g in GROUPS}
        result[f"cer_at_{pct}"] = {"groups": hits, "all": all(hits.values())}
    return result


def inspect(path, expected=None):
    spec = read_json(path)
    root = path.parent
    data = root / spec["data"]
    dev_data = (data / "25-dev.jsonl").read_bytes()
    require(hashlib.sha256(dev_data).hexdigest() == DEV_SHA, "Dev changed")
    dev = [json.loads(x) for x in dev_data.splitlines()]
    train = [json.loads(x) for x in (root / spec["train"]).read_bytes().splitlines()]

    def forms(key):
        require(isinstance(spec[key], list), "Missing forms")
        return [
            (read_json(root / panel), read_json(root / form))
            for panel, form in spec[key]
        ]

    old, current = forms("previous"), forms("panels")
    blocked = spec["blocked"]
    require(isinstance(blocked, list) and (blocked or old), "Supply prior vetoes")
    require(
        current and type(spec["steps"]) is int and spec["steps"] > 0,
        "Missing votes or steps",
    )
    fingerprint = digest([spec, train, DEV_SHA, old, current])
    if expected is not None:
        require(expected == fingerprint, "Untrusted or changed inputs")
    seed = root / spec["seed"]
    with seed.open("rb") as src:
        require(
            hashlib.file_digest(src, "sha256").hexdigest() == spec["seed_sha256"],
            "Seed mismatch",
        )

    from voice import quality as q

    def verified(row):
        audio = q.pcm(data, row)
        require(not q.text_flags(row) and not q.signal_flags(audio), "Unsafe clip")
        return (audio * 32768).astype("<i2").tobytes()

    for row in dev:
        q.pcm(data, row)
    rows, excluded = reviewed_split(
        train, dev, current, verify_pcm=verified, previous=old, blocked=blocked
    )
    stats = dict(
        coverage(rows),
        fingerprint=fingerprint,
        excluded=len(excluded),
        train_sha256=digest(rows),
        dev_sha256=DEV_SHA,
        seed_sha256=spec["seed_sha256"],
        steps=spec["steps"],
    )
    return stats, data, rows, dev, seed


def run_pair(stats, data, rows, dev, seed, out):
    import torch

    from voice import pipeline, recovery
    from voice.lab_model import augment, build

    require(stats["coverage_ok"], "Need 128 clips and 30 minutes per language")
    with seed.open("rb") as src:
        require(
            hashlib.file_digest(src, "sha256").hexdigest() == stats["seed_sha256"],
            "Seed changed",
        )
        src.seek(0)
        source = torch.load(src, map_location="cpu", weights_only=True)
    cfg = source["config"]
    require(
        cfg["name"] == "scale300" and source["state"]["step"] > 0, "Unexpected source"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(mode=0o700, exist_ok=False)
    report = {
        "inputs": stats,
        "seed_step": source["state"]["step"],
        "device": device,
        "random_seed": 2307,
        "lr": 0.00005,
        "promotion": False,
    }
    for arm in ("warm", "scratch"):
        torch.manual_seed(2307)
        model = build(cfg).to(device)
        if arm == "warm":
            model.load_state_dict(source["model"])
            report["source"] = scores(recovery.measure(model, data, dev, device))
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=report["lr"])
        epoch = step = 0
        torch.manual_seed(2307)
        while step < stats["steps"]:
            for batch in pipeline.batches(rows, epoch):
                items = [
                    augment(
                        pipeline.feature(data, rows[i]),
                        40000 + step * pipeline.BATCH + j,
                    )
                    for j, i in enumerate(batch)
                ]
                pipeline.step_once(model, opt, items, 8, device)
                opt.step()
                step += 1
                if step % 100 == 0:
                    print(arm, step, flush=True)
                if step == stats["steps"]:
                    break
            epoch += 1
        end = recovery.measure(model, data, dev, device)
        report[arm] = comparison(report["source"], end)
        # Export endpoints as comparison-only weights with independent metadata.
        torch.save(
            {
                "architecture": {
                    k: cfg[k]
                    for k in ("task", "architecture", "symbols", "width", "depth")
                },
                "arm": arm,
                "step": step,
                "inputs": stats,
                "weights": model.state_dict(),
            },
            out / f"{arm}.pt",
        )
        del model, opt
    with (out / "comparison.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.run:
        require(args.out and args.sha256, "Inspect and pin inputs before training")
    inputs = inspect(args.spec, args.sha256)
    print(json.dumps(inputs[0]), flush=True)
    if args.run:
        require(inputs[0]["coverage_ok"], "Need 128 clips and 30 minutes per language")
        print(json.dumps(run_pair(*inputs, args.out)), flush=True)


if __name__ == "__main__":
    main()
