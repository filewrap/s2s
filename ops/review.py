"""Compare S3.2 checkpoints with no training, remote writes or checkpoint changes."""

import argparse
import io
import json
import random
import time
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ops.cloud import Cloud, sha
from ops.connection import SetupIssue, describe
from ops.kaggle import WORK
from ops.snapshots import restore_data
from voice.pipeline import GROUPS, PLAN, allowed, feature, groups_from
from voice.s3 import load_model, scores


def files(work):
    return {name: work / "weights" / f"5-{name}.pt" for name in ("latest", "best")}


def inputs(work, scratch, drive):
    paths = files(work)
    state = drive.read()
    if state.get("expires", 0) > time.time():
        raise RuntimeError("Another run holds the Drive lease.")
    if state.get("hours") != 5 or not state.get("packs"):
        raise SetupIssue("REVIEW · S3.2 data backup required.")
    for name, path in paths.items():
        entry = state.get("weights", {}).get(path.name)
        if not entry:
            raise SetupIssue(f"REVIEW · Missing {name} checkpoint in Drive.")
        if not path.is_file() or sha(path) != entry["sha"]:
            print("Reading verified copy ·", name, flush=True)
            paths[name] = scratch / path.name
            drive.get(entry, paths[name])
    marker = work / "drive-data.json"
    if marker.is_file() and json.loads(marker.read_text()) == [p["sha"] for p in state["packs"]]:
        if all((work / f"5-{split}.jsonl").is_file() for split in ("train", "dev")):
            rows = groups_from(work / "5-train.jsonl") + groups_from(work / "5-dev.jsonl")
            if all((work / "clips" / r[1][:2] / (r[1] + ".flac")).is_file() for r in rows):
                return work, paths
    restore_data(scratch, drive, state, renew_lease=False)
    return scratch, paths


def summarize(metrics):
    out = {}
    for lang, m in metrics.items():
        pairs = m["examples"]
        chars = sum(len(p["reference"]) for p in pairs)
        predictions = [p["decoded"] for p in pairs]
        out[lang] = {k: v for k, v in m.items() if k != "examples"}
        out[lang].update(
            empty=predictions.count(""),
            unique=len(set(predictions)),
            symbols=len(set("".join(predictions))),
            length_ratio=sum(map(len, predictions)) / chars,
        )
    return out


def show(name, split, metrics):
    print(
        f"{name} · {split} | CER | blank frames | empty | output/reference length | distinct texts | distinct characters"
    )
    for lang, m in metrics.items():
        print(
            f"{lang} | {m['cer']:.1%} | {m['blank_fraction']:.1%} | "
            f"{m['empty']}/{m['n']} | {m['length_ratio']:.1%} | {m['unique']} | {m['symbols']}"
        )


def review(root, paths, device, examples=False):
    train = root / "5-train.jsonl"
    dev = root / "5-dev.jsonl"
    manifest_hashes = (sha(train), sha(dev))
    data = {}
    for split, file in (("dev", dev), ("train sample", train)):
        rows = groups_from(file)
        groups = []
        for lang in GROUPS:
            part = [r for r in rows if r[0] == lang]
            if not part:
                raise ValueError("Missing language in manifest.")
            if file == train:
                part = random.Random(312).sample(part, min(12, len(part)))
            groups.append([feature(root, r) for r in part])
        data[split] = groups
    report = {}
    for name in ("latest", "best"):
        model, saved = load_model(paths[name], device)
        cfg, state = saved["config"], saved["state"]
        if state["hours"] != 5 or (cfg["manifest"], cfg["validation"]) != manifest_hashes:
            raise ValueError("Checkpoint and manifests differ. Review the matching run.")
        step = state["step"]
        print(
            f"{name} · step {step} · epochs {state['epoch']} · stale {state['stale']} · base lr {state['lr']:.3g}",
            flush=True,
        )
        if name == "latest":
            curve = [(n, round(v * 100, 2)) for n, v, _ in state["validation"]]
            print("Dev mean CER % by step", curve, flush=True)
        report[name] = {
            "step": step,
            "epoch": state["epoch"],
            "stale": state["stale"],
            "passed": state["passed"],
        }
        del saved
        for split, groups in data.items():
            metrics = scores(model, groups, device)
            summary = summarize(metrics)
            report[name][split] = summary
            show(name, split, summary)
            if examples and split == "dev":
                for lang, group in metrics.items():
                    pair = group["examples"][0]
                    print(
                        lang,
                        "reference",
                        repr(pair["reference"][:130]),
                        "decoded",
                        repr(pair["decoded"][:130]),
                    )
        del model
    best = report["best"]
    mean = sum(m["cer"] for m in best["dev"].values()) / len(GROUPS)
    passed = allowed(best["dev"], PLAN[0][2])
    print(f"Best dev mean CER {mean:.2%} · gate on reevaluation {passed}")
    print("S2S REVIEW · aggregate only")
    print(
        f"latest step {report['latest']['step']} · stale {report['latest']['stale']} · best step {best['step']}"
    )
    if best["step"] == 10 and report["latest"]["step"] > 10:
        print("Step 10 is still best by CER. Check whether early predictions are repetitive.")
    for name, r in report.items():
        for split in data:
            ms = list(r[split].values())
            print(
                f"{name}@{r['step']} {split} · CER {sum(x['cer'] for x in ms) / len(ms):.1%}"
                f" · empty {sum(x['empty'] for x in ms)}/{sum(x['n'] for x in ms)}"
                f" · length {sum(x['length_ratio'] for x in ms) / len(ms):.1%}"
                f" · max blank {max(x['blank_fraction'] for x in ms):.1%}"
                f" · chars {[x['symbols'] for x in ms]}"
            )
    print("No weights or Drive state changed. Review before scaling.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument(
        "--drive",
        action="store_true",
        help="Read verified Drive snapshot, reusing matching local files.",
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Also show private transcript pairs. Keep output private.",
    )
    parser.add_argument(
        "--microfit",
        action="store_true",
        help="Train an in-memory copy on six training clips for at most 200 updates.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix="s2s-check-") as tmp:
        if args.drive:
            print("Checking Drive snapshot · read only", flush=True)
            try:
                with redirect_stdout(io.StringIO()):
                    drive = Cloud(setup=False)
                root, paths = inputs(args.work, Path(tmp), drive)
            except Exception as exc:
                raise SystemExit(describe(exc, "REVIEW")) from None
        else:
            root, paths = args.work, files(args.work)
        if not all(p.is_file() for p in paths.values()):
            raise SystemExit("Missing local weights. Use --drive.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.microfit:
            from ops.microfit import run

            run(root, paths, device)
        else:
            review(root, paths, device, args.examples)


if __name__ == "__main__":
    main()
