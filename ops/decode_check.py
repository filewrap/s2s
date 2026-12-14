"""Compare greedy CTC with a train-calibrated decoding adjustment, read-only."""

import io
import random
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
from voice.pipeline import GROUPS, feature, groups_from
from voice.recovery import EPOCHS, RECIPE
from voice.s3 import distance, load_model
from voice.text import SYMBOLS, greedy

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
    for root in (WORK, ROOT / "source", tmp):
        if root == tmp:
            restore_data(tmp, drive, parent, renew_lease=False)
        train, dev = root / "5-train.jsonl", root / "5-dev.jsonl"
        if not (
            train.is_file()
            and dev.is_file()
            and sha(train) == cfg["manifest"]
            and sha(dev) == cfg["validation"]
        ):
            continue
        rows, valid = groups_from(train), groups_from(dev)
        sample = []
        for lang in GROUPS:
            pool = [r for r in rows if r[0] == lang]
            if len(pool) < 24 or sum(r[0] == lang for r in valid) != 32:
                raise SetupIssue("DATA_MISMATCH · expected 32 validation clips per group.")
            sample.extend(random.Random(312).sample(pool, 24))
        if {r[1] for r in rows}.intersection(r[1] for r in valid):
            raise SetupIssue("DATA_MISMATCH · train and dev audio overlap.")
        if all((root / "clips" / r[1][:2] / (r[1] + ".flac")).is_file() for r in sample + valid):
            return model.eval(), root, sample, valid, state["validation"][-1][2]
    raise SetupIssue("DATA_MISMATCH · missing recovery manifests or clips.")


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


def decode(logp, penalties):
    blank, space = penalties
    adjusted = logp.clone()
    adjusted[:, 0] -= blank
    adjusted[:, SYMBOLS.index(" ")] -= space
    return greedy(adjusted.argmax(-1).tolist())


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
        pairs = [(ref, decode(out, penalties)) for ref, out in items]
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
            stats.update(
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


def compare(train, dev, expected):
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
    gain = mean(old) - mean(new)
    if any(abs(old[g]["cer"] - expected[g]["cer"]) > 0.005 for g in GROUPS):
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
    print("REVIEW unchanged. No training, promotion, Drive or dashboard writes.")
    return label


def main():
    torch.set_num_threads(2)
    with TemporaryDirectory(prefix="s2s-decode-") as folder:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Checking Drive · read only", flush=True)
        with redirect_stdout(io.StringIO()):
            drive = Cloud(setup=False)
        model, root, sample, valid, expected = snapshot(drive, Path(folder), device)
        print("Train sample · 72 clips", flush=True)
        train = predict(model, root, sample, device)
        print("Dev · 96 clips", flush=True)
        dev = predict(model, root, valid, device)
        compare(train, dev, expected)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - redact credentials and Drive URLs
        raise SystemExit(describe(exc, "DECODE")) from None
