"""Compare greedy CTC with a train-calibrated decoding adjustment, read-only."""

import argparse
import io
import math
import random
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ops.cloud import FOLDER, Cloud, sha
from ops.connection import SetupIssue, describe
from ops.kaggle import WORK
from ops.recovery import NAME, ROOT
from ops.snapshots import restore_data
from voice.advance import PILOT25, V3
from voice.pipeline import GROUPS, feature, groups_from
from voice.recovery import EPOCHS, RECIPE
from voice.s3 import distance, load_model
from voice.text import SYMBOLS, greedy

PILOT_FOLDER = "S3.3-Data-Pilot"
PILOT_STEP = 10944
BASE = (0.0, 0.0)
GRID = [(b, s) for b in (0.0, 0.5, 1.0) for s in (0.0, 0.5, 1.0, 1.5)]


def snapshot(drive, tmp, device):
    parent = drive.read()
    drive.root = drive.locate(NAME, drive.root, FOLDER, False)
    run = drive.read()
    if any(s.get("expires", 0) > time.time() for s in (parent, run)):
        raise SetupIssue("BUSY · wait for the active writer to finish.")
    source = parent.get("weights", {}).get("5-latest.pt", {})
    best = run.get("weights", {}).get("5-best.pt", {})
    result = run.get("result", {})
    if not (
        parent.get("hours") == 5
        and parent.get("packs")
        and source.get("sha")
        and source["sha"] == run.get("source")
        and source.get("step") == run.get("source_step") == 725
        and run.get("recipe") == RECIPE
        and result.get("outcome") == "REVIEW"
        and result.get("step") == run.get("step") == 2175
        and result.get("best_step") == best.get("step") == 2175
    ):
        raise SetupIssue("SOURCE_MISMATCH · expected 725 → completed recovery REVIEW at 2175.")
    path = ROOT / "weights" / "5-best.pt"
    if not path.is_file() or sha(path) != best["sha"]:
        print("Reading recovery best from Drive…", flush=True)
        path = tmp / "5-best.pt"
        drive.get(best, path)
    model, saved = load_model(path, device)
    cfg, state = saved["config"], saved["state"]
    if not (
        cfg.get("recipe") == RECIPE
        and cfg.get("source_sha") == source["sha"]
        and state["step"] == state["best_step"] == best["step"]
        and state["hours"] == 5
        and state["epoch"] == EPOCHS
        and state["validation"][-1][0] == best["step"]
    ):
        raise SetupIssue("SOURCE_MISMATCH · unexpected checkpoint. Keep both runs.")
    print(
        "Verified recovery best · 2175 · final epochs (step, mean CER %)",
        [(n, round(v * 100, 2)) for n, v, _ in state["validation"][-4:]],
        flush=True,
    )
    root, sample, valid = load_data(drive, parent, cfg, 5, (WORK, ROOT / "source", tmp), tmp)
    return model.eval(), root, sample, valid, state["validation"][-1][2]


def pilot_snapshot(drive, tmp, device, data_root=None):
    parent = drive.root
    drive.root = drive.locate("S3-Advance-v3", parent, FOLDER, False)
    seed = drive.read()
    drive.root = drive.locate(PILOT_FOLDER, parent, FOLDER, False)
    run = drive.read()
    if any(s.get("expires", 0) > time.time() for s in (seed, run)):
        raise SetupIssue("BUSY · wait for the active writer to finish.")
    source = seed.get("weights", {}).get("5-best.pt", {})
    origin = seed.get("results", {}).get("5", {})
    result = run.get("results", {}).get("25", {})
    best = run.get("weights", {}).get("25-best.pt", {})
    latest = run.get("weights", {}).get("25-latest.pt", {})
    if not (
        seed.get("recipe") == V3
        and seed.get("hours") == seed.get("prepared") == 5
        and origin.get("outcome") == "QUALITY_HOLD"
        and seed.get("step") == origin.get("step") == 1160
        and origin.get("best_step") == source.get("step") == 1015
        and source.get("sha")
        and source["sha"] == run.get("source")
        and run.get("recipe") == result.get("recipe") == PILOT25
        and run.get("hours") == run.get("prepared") == 25
        and run.get("packs")
        and result.get("outcome") == "QUALITY_HOLD"
        and run.get("step") == result.get("step") == result.get("best_step")
        == best.get("step") == latest.get("step") == PILOT_STEP
        and best.get("sha") and latest.get("sha")
    ):
        raise SetupIssue("SOURCE_MISMATCH · expected held S3.3 best/latest 10944 from V3 best 1015.")
    path = tmp / "25-best.pt"
    print("Reading verified S3.3 pilot best from Drive…", flush=True)
    drive.get(best, path)
    if sha(path) != best["sha"]:
        raise SetupIssue("SOURCE_MISMATCH · pilot best checksum differs.")
    model, saved = load_model(path, device)
    cfg, state = saved["config"], saved["state"]
    history = state.get("validation", [])
    if not (
        cfg.get("recipe") == PILOT25
        and cfg.get("source_sha") == source["sha"]
        and state.get("step") == state.get("best_step") == PILOT_STEP
        and state.get("hours") == 25
        and state.get("done") is True
        and state.get("passed") is False
        and state.get("epoch") == 12
        and state.get("offset") == 0
        and len(history) == 12 and history[-1][0] == PILOT_STEP
    ):
        raise SetupIssue("SOURCE_MISMATCH · unexpected pilot checkpoint. Keep existing runs.")
    _, cer, metrics = history[-1]
    if not (
        set(metrics) == set(GROUPS)
        and all(m.get("n") == 32 for m in metrics.values())
        and math.isclose(cer, mean(metrics))
        and cer == result.get("cer")
        and metrics == result.get("metrics")
    ):
        raise SetupIssue("DATA_MISMATCH · pilot validation record differs from the saved result.")
    print(f"Verified held pilot best · {PILOT_STEP} · raw CER {cer:.2%}", flush=True)
    candidates = (data_root, tmp) if data_root else (tmp,)
    root, sample, valid = load_data(drive, run, cfg, 25, candidates, tmp)
    return model.eval(), root, sample, valid, metrics


def load_data(drive, run, cfg, hours, candidates, tmp):
    for root in candidates:
        if root == tmp:
            restore_data(tmp, drive, run, renew_lease=False)
        train, dev = root / f"{hours}-train.jsonl", root / f"{hours}-dev.jsonl"
        if not (
            train.is_file()
            and dev.is_file()
            and sha(train) == cfg.get("manifest")
            and sha(dev) == cfg.get("validation")
        ):
            continue
        rows, valid = groups_from(train), groups_from(dev)
        sample = []
        for lang in GROUPS:
            pool = [r for r in rows if r[0] == lang]
            if len(pool) < 24 or sum(r[0] == lang for r in valid) != 32:
                raise SetupIssue("DATA_MISMATCH · expected 32 validation clips per group.")
            sample.extend(random.Random(312).sample(pool, 24))
        if len(valid) != 96 or {r[1] for r in rows}.intersection(r[1] for r in valid):
            raise SetupIssue("DATA_MISMATCH · invalid validation size or train/dev audio overlap.")
        if hours == 25 and {r[2] for r in rows}.intersection(r[2] for r in valid):
            raise SetupIssue("DATA_MISMATCH · pilot train/dev transcript overlap.")
        if all((root / "clips" / r[1][:2] / (r[1] + ".flac")).is_file() for r in sample + valid):
            return root, sample, valid
    raise SetupIssue("DATA_MISMATCH · missing matching manifests or clips.")


@torch.inference_mode()
def predict(model, root, rows, device):
    data = {lang: [] for lang in GROUPS}
    for i, row in enumerate(rows, 1):
        x, ids, group = feature(root, row)
        out, _ = model(x[None].to(device), torch.tensor([len(x)], device=device))
        ref = "".join(SYMBOLS[j] for j in ids.tolist())
        data[GROUPS[group]].append((ref, out[0].cpu()))
        if i % 24 == 0:
            print(f"Scored {i}/{len(rows)} clips", flush=True)
    return data


def decode_path(logp, penalties):
    blank, space = penalties
    adjusted = logp.clone()
    adjusted[:, 0] -= blank
    adjusted[:, SYMBOLS.index(" ")] -= space
    return adjusted.argmax(-1).tolist()


def decode(logp, penalties):
    return greedy(decode_path(logp, penalties))


def edits(ref, hyp):
    """One optimal alignment. On cost ties prefer fewer insertions and deletions."""
    # (total distance, deletions, insertions)
    row = [(j, 0, j) for j in range(len(hyp) + 1)]
    for i, x in enumerate(ref, 1):
        prev, row = row, [(i, i, 0)]
        for j, y in enumerate(hyp, 1):
            a, d, k = prev[j - 1]
            b, e, l = prev[j]
            c, f, m = row[-1]
            row.append(min((a + (x != y), d, k), (b + 1, e + 1, l), (c + 1, f, m + 1)))
    return row[-1]


def evaluate(data, penalties, detailed=False):
    report = {}
    for lang, items in data.items():
        paths = [decode_path(out, penalties) for _, out in items]
        pairs = [(ref, greedy(path)) for (ref, _), path in zip(items, paths, strict=True)]
        n = sum(len(ref) for ref, _ in pairs)
        text = "".join(h for _, h in pairs)
        stats = {
            "length": len(text) / n,
            "symbols": len(set(text) - {" "}),
            "spaces": text.count(" ") / max(1, len(text)),
            "empty": sum(not h for _, h in pairs),
        }
        if detailed:
            total, deleted, inserted = map(sum, zip(*(edits(r, h) for r, h in pairs)))
            frames = max(1, sum(map(len, paths)))
            space = SYMBOLS.index(" ")
            stats.update(
                blank_fraction=sum(p.count(0) for p in paths) / frames,
                space_frames=sum(p.count(space) for p in paths) / frames,
                latin=len({c for c in text if "a" <= c <= "z"}),
                deleted=deleted / n,
                inserted=inserted / n,
                replaced=(total - deleted - inserted) / n,
            )
        else:
            total = sum(distance(r, h) for r, h in pairs)
        stats["cer"] = total / n
        report[lang] = stats
    return report


def mean(report):
    return sum(m["cer"] for m in report.values()) / len(report)


def pilot_summary(split, report):
    for lang, m in report.items():
        print(
            f"{split} {lang} · CER {m['cer']:.2%} · length {m['length']:.2%}"
            f" · deletions {m['deleted']:.2%} · blank frames {m['blank_fraction']:.2%}"
            f" · space frames {m['space_frames']:.2%} · emitted spaces {m['spaces']:.2%}"
            f" · symbols {m['symbols']} · Latin letters {m['latin']}/26"
        )


def matches_baseline(old, expected, pilot25):
    for lang in GROUPS:
        got, saved = old[lang], expected[lang]
        if abs(got["cer"] - saved["cer"]) > 0.005:
            return False
        if pilot25 and (
            any(
                abs(got[k] - saved[s]) > 0.005
                for k, s in (("length", "length_ratio"), ("spaces", "spaces"),
                             ("blank_fraction", "blank_fraction"), ("space_frames", "space_frames"))
            )
            or got["symbols"] != saved["symbols"] or got["empty"] != saved["empty"]
        ):
            return False
    return True


def compare(train, dev, expected, *, pilot25=False):
    # Select a single nonzero challenger before inspecting any dev predictions.
    trials = {p: evaluate(train, p) for p in GRID}
    test = min((p for p in GRID if p != BASE), key=lambda p: (mean(trials[p]), sum(p)))
    print(
        f"Train sample CER {mean(trials[BASE]):.2%} → {mean(trials[test]):.2%}"
        f" · subtract blank {test[0]} / space {test[1]} from log scores"
    )
    old, new = (evaluate(dev, p, detailed=True) for p in (BASE, test))
    print(
        "Dev | CER | deleted / replaced / inserted (% of reference) | length | spaces | chars | empty"
    )
    for lang in GROUPS:
        for name, m in (("base", old[lang]), ("test", new[lang])):
            print(
                f"{lang} {name} | {m['cer']:.2%} | {m['deleted']:.1%} / {m['replaced']:.1%} / "
                f"{m['inserted']:.1%} | {m['length']:.1%} | {m['spaces']:.1%} | "
                f"{m['symbols']} | {m['empty']}"
            )
    if pilot25:
        pilot_summary("Train greedy", evaluate(train, BASE, detailed=True))
        pilot_summary("Dev greedy", old)
        pilot_summary("Dev adjusted", new)
    gain = mean(old) - mean(new)
    if not matches_baseline(old, expected, pilot25):
        label = "BASELINE_MISMATCH"
    elif gain < 0.02:
        label = "NO_CLEAR_GAIN"
    elif any(new[g]["cer"] - old[g]["cer"] > 0.01 for g in GROUPS):
        label = "MIXED"
    else:
        label = "DECODE_GAIN"
    print(
        f"S2S DECODE · {label} · dev CER {mean(old):.2%} → {mean(new):.2%} · gain {100 * gain:+.2f} pp"
    )
    for g in GROUPS:
        print(
            f"{g} · CER {old[g]['cer']:.1%} → {new[g]['cer']:.1%}"
            f" · deletions {old[g]['deleted']:.1%} → {new[g]['deleted']:.1%}"
            f" · chars {old[g]['symbols']} → {new[g]['symbols']}"
        )
    status = "QUALITY_HOLD" if pilot25 else "REVIEW"
    print(f"{status} unchanged. No training, promotion, Drive or dashboard writes.")
    return label


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot25", action="store_true", help="Audit held S3.3 best at 10944")
    parser.add_argument("--data-root", type=Path, help="Reuse a matching local 25-hour data folder")
    args = parser.parse_args(argv)
    if args.data_root and not args.pilot25:
        parser.error("--data-root requires --pilot25")
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix="s2s-decode-") as folder:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Checking Drive · read only", flush=True)
        with redirect_stdout(io.StringIO()):
            drive = Cloud(setup=False)
        if args.pilot25:
            model, root, sample, valid, expected = pilot_snapshot(
                drive, Path(folder), device, args.data_root
            )
        else:
            model, root, sample, valid, expected = snapshot(drive, Path(folder), device)
        print("Train sample · 72 clips", flush=True)
        train = predict(model, root, sample, device)
        print("Dev · 96 clips", flush=True)
        dev = predict(model, root, valid, device)
        compare(train, dev, expected, pilot25=args.pilot25)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as exc:  # noqa: BLE001 - redact credentials and Drive URLs
        raise SystemExit(describe(exc, "DECODE")) from None
