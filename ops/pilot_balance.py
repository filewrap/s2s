"""Offline, disposable S3.3 sampler comparison. No checkpoint or service writes."""

import argparse
import hashlib
import io
import os
import random
import shutil
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch

from ops.cloud import sha
from ops.connection import describe
from voice import pipeline as p
from voice import recovery as r
from voice.advance import PILOT25, blockers
from voice.s3 import load_model

EXPECTED = {
    "checkpoint": "e40f6307d16b4d95d91d42c53880638570ed359ee3a73ef19cbbe2c90bd93f1d",
    "manifest": "1161576d71f9dff8f7bccc4e711bcf5166b80633891e158bbccd67a6d54da134",
    "validation": "e9707918d6ea262ae6d7bb78b6ed186b66e1e71966a05075377a8da5bc8cdba3",
    "source_sha": "3176e739e690f6099528d40456e618820c306b26e98399b06491675d7a8053f0",
}
STEPS = 912
EPOCH = 37  # Original S3.3 shuffle used 25 + completed epoch.
SEED = 312 + EPOCH
QUOTA = dict(zip(p.GROUPS, (8, 4, 4), strict=True))
DRAWS = dict(zip(p.GROUPS, (8811, 4523, 1246), strict=True))


def groups(rows):
    return Counter(row[0] for row in rows)


def input_data(checkpoint, data):
    train, dev = (data / f"25-{split}.jsonl" for split in ("train", "dev"))
    for key, path in zip(
        ("checkpoint", "manifest", "validation"), (checkpoint, train, dev), strict=True
    ):
        if not path.is_file() or sha(path) != EXPECTED[key]:
            raise p.Hold(f"SOURCE_MISMATCH · {key} must match the verified S3.3 pilot.")
    rows, valid = p.groups_from(train), p.groups_from(dev)
    if (
        groups(rows) != DRAWS
        or groups(valid) != dict.fromkeys(p.GROUPS, 32)
        or len({row[1] for row in chain(rows, valid)}) != len(rows) + len(valid)
        or {row[2] for row in rows}.intersection(row[2] for row in valid)
    ):
        raise p.Hold("DATA_MISMATCH · unexpected corpus counts or train/dev overlap.")
    return rows, valid


def verify_audio(data, rows):
    for i, row in enumerate(rows, 1):
        digest, samples = row[1], row[3]
        path = data / "clips" / digest[:2] / f"{digest}.flac"
        if not path.is_file():
            raise p.Hold("DATA_MISMATCH · required audio missing; restore the local pilot corpus.")
        signal, sample_rate = sf.read(path, dtype="int16")
        if (
            sample_rate != 16000 or signal.ndim != 1 or len(signal) != samples
            or hashlib.sha256(signal.astype("<i2", copy=False).tobytes()).hexdigest() != digest
        ):
            raise p.Hold("DATA_MISMATCH · pilot audio no longer matches its manifest.")
        if i % 4000 == 0:
            print(f"Verified {i} local clips.", flush=True)


def uniform_batches(rows):
    order = p.batches(rows, EPOCH)
    rng = random.Random(SEED + 1)
    for batch in order:
        if len(batch) < p.BATCH:
            remaining = [i for i in range(len(rows)) if i not in batch]
            batch = batch + rng.sample(remaining, p.BATCH - len(batch))
        yield batch


def language_stream(indices, seed):
    rng = random.Random(seed)
    deck = list(indices)
    while True:
        rng.shuffle(deck)
        yield from deck


def balanced_batches(rows, steps=STEPS):
    pools = {lang: [i for i, row in enumerate(rows) if row[0] == lang] for lang in QUOTA}
    if any(len(pools[lang]) < qty for lang, qty in QUOTA.items()):
        raise p.Hold("DATA_MISMATCH · not enough distinct clips to meet a batch quota.")
    streams = {
        lang: language_stream(pool, SEED + i + 2)
        for i, (lang, pool) in enumerate(pools.items())
    }
    rng = random.Random(SEED)
    for _ in range(steps):
        batch = []
        for lang, qty in QUOTA.items():
            selected = []
            while len(selected) < qty:
                index = next(streams[lang])
                if index not in selected:
                    selected.append(index)
            batch.extend(selected)
        rng.shuffle(batch)
        yield batch


def describe_plan(rows, arms):
    for name, order in arms.items():
        if len(order) != STEPS or any(len(batch) != p.BATCH for batch in order):
            raise p.Hold("DATA_MISMATCH · sampler did not produce exactly 912 batches of 16.")
        indices = list(chain.from_iterable(order))
        exposures = groups(rows[i] for i in indices)
        summary = ", ".join(f"{lang} {exposures[lang]}" for lang in p.GROUPS)
        seconds = sum(rows[i][3] for i in indices) / 16000
        print(
            f"{name} · {len(order)} updates · {len(indices)} draws ({len(set(indices))} unique)"
            f" · {seconds / 3600:.2f} h exposure · {summary}", flush=True,
        )


def held_model(checkpoint, device):
    if sha(checkpoint) != EXPECTED["checkpoint"]:
        raise p.Hold("SOURCE_MISMATCH · held checkpoint changed before this arm.")
    torch.manual_seed(SEED)
    model, saved = load_model(checkpoint, device)
    cfg, state = saved["config"], saved["state"]
    if not (
        cfg.get("recipe") == PILOT25
        and cfg.get("batch") == p.BATCH
        and all(cfg.get(k) == EXPECTED[k] for k in ("source_sha", "manifest", "validation"))
        and state.get("hours") == 25
        and state.get("epoch") == 12 and state.get("offset") == 0
        and state.get("step") == state.get("best_step") == 10944
        and state.get("done") is True and state.get("passed") is False
        and state.get("lr") == r.LR
        and state["validation"][-1][0] == 10944
    ):
        raise p.Hold("SOURCE_MISMATCH · expected completed held step 10944.")
    metrics = state["validation"][-1][2]
    # The saved moments are intentionally discarded in both arms, not repurposed.
    return model, metrics


def mean(metrics):
    return sum(m["cer"] for m in metrics.values()) / len(p.GROUPS)


def same_baseline(actual, saved):
    return all(
        all(abs(actual[g][k] - saved[g][k]) <= 0.005 for k in (
            "cer", "length_ratio", "blank_fraction", "space_frames", "spaces"
        ))
        and all(actual[g][k] == saved[g][k] for k in ("n", "symbols", "empty"))
        for g in p.GROUPS
    )


def arm(checkpoint, data, rows, valid, order, name, device, reproduce=True):
    model, expected = held_model(checkpoint, device)
    if reproduce:
        baseline = r.measure(model, data, valid, device)
        if not same_baseline(baseline, expected):
            raise p.Hold("BASELINE_MISMATCH · the held raw validation metrics did not reproduce.")
        print("Held greedy baseline · " + r.describe(baseline), flush=True)
    # Reset after baseline inference so both first updates start at the same RNG.
    torch.manual_seed(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=r.LR, weight_decay=0.0)
    model.train()
    for index, batch in enumerate(order, 1):
        items = [p.feature(data, rows[i]) for i in batch]
        loss = p.step_once(model, optimizer, items, 8, device)
        optimizer.step()
        if index in (1, len(order)) or index % 100 == 0:
            print(f"{name} · {index}/{STEPS} updates · train CTC loss {loss:.4f}", flush=True)
    return r.measure(model, data, valid, device)


def result(control, treatment):
    for name, metrics in (("Uniform", control), ("Balanced", treatment)):
        print(f"{name} · mean greedy CER {mean(metrics):.2%} · " + r.describe(metrics), flush=True)
        print(f"{name} existing gate (one validation) · " + (
            ", ".join(blockers(metrics, 25)) or "eligible; not promoted"
        ), flush=True)
    us, bs = control["en_us"], treatment["en_us"]
    gain = us["cer"] - bs["cer"]
    promising = (
        gain >= 0.02 and bs["length_ratio"] >= 0.4 and bs["symbols"] >= 10
        and mean(treatment) <= mean(control)
        and all(treatment[g]["cer"] - control[g]["cer"] <= 0.01 for g in p.GROUPS if g != "en_us")
    )
    print(
        f"S2S BALANCE · {'PROMISING' if promising else 'NO_CLEAR_GAIN'}"
        f" · English CER gain {100 * gain:+.2f} pp"
        " · same held dev, one seed; no training decision or promotion.",
        flush=True,
    )


def run(args):
    if not args.plan_only and not torch.cuda.is_available():
        raise p.Hold("GPU_REQUIRED · use Musie's approved GPU environment; no CPU fallback.")
    if args.restore_drive:
        from ops.cloud import Cloud
        from ops.decode_check import pilot_snapshot

        print("Restoring the held pilot in disposable local storage · Drive read only.", flush=True)
        with redirect_stdout(io.StringIO()):
            drive = Cloud(setup=False)
        # Existing snapshot verifies V3 lineage and matching manifests. It calls
        # restore_data with renew_lease=False, and does not acquire a lease.
        pilot_snapshot(drive, args.stage_dir, "cpu")
        args.checkpoint = args.stage_dir / "25-best.pt"
        args.data_root = args.stage_dir
    rows, valid = input_data(args.checkpoint, args.data_root)
    arms = {"uniform": list(uniform_batches(rows)), "balanced": list(balanced_batches(rows))}
    describe_plan(rows, arms)
    if args.plan_only:
        print("PLAN_ONLY · hashes and sampler checked; audio not checked, no training.", flush=True)
        return
    torch.set_num_threads(2)
    verify_audio(args.data_root, chain(rows, valid))
    control = arm(args.checkpoint, args.data_root, rows, valid, arms["uniform"], "uniform", "cuda")
    torch.cuda.empty_cache()
    treatment = arm(
        args.checkpoint, args.data_root, rows, valid, arms["balanced"], "balanced", "cuda",
        reproduce=False,
    )
    result(control, treatment)


def worker_call(argv, timeout):
    return subprocess.run(
        [sys.executable, "-u", "-m", "ops.pilot_balance", *argv, "--worker"],
        timeout=timeout, check=False,
    ).returncode


def cli(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Verified 25-best.pt at 10944")
    parser.add_argument("--data-root", type=Path, help="Local extracted pilot corpus")
    parser.add_argument("--minutes", type=int, default=45, help="Hard worker timeout, 1–60 minutes")
    parser.add_argument("--plan-only", action="store_true", help="Validate artifacts and print draw counts")
    parser.add_argument("--restore-drive", action="store_true", help="Restore exact pilot using existing credentials, read only")
    parser.add_argument("--stage-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 1 <= args.minutes <= 60:
        parser.error("--minutes must be 1–60")
    if args.restore_drive:
        if args.plan_only or args.checkpoint or args.data_root:
            parser.error("--restore-drive requires a GPU run and replaces both local inputs")
        if args.worker != bool(args.stage_dir):
            parser.error("invalid internal staging flags")
    elif not (args.checkpoint and args.data_root):
        parser.error("provide both --checkpoint and --data-root, or use --restore-drive")
    if args.worker:
        try:
            run(args)
        except torch.cuda.OutOfMemoryError:
            parser.exit(2, "S2S BALANCE · GPU_MEMORY · no paired result; keep both fixed arm settings.\n")
        except p.Hold as exc:
            parser.exit(2, f"S2S BALANCE · STOPPED · {exc} No paired result.\n")
        except Exception as exc:  # Keep credentialed Drive failures sanitized.
            parser.exit(2, describe(exc, "BALANCE") + " No paired result.\n")
        return
    try:
        if args.restore_drive:
            roots = [d for d in (Path("/tmp"), Path("/kaggle/temp"))
                     if d.is_dir() and os.access(d, os.W_OK)]
            scratch = max(roots, key=lambda d: shutil.disk_usage(d).free)
            # The parent owns the directory and removes it even if subprocess.run kills a worker.
            with TemporaryDirectory(prefix="s2s-balance-", dir=scratch) as folder:
                code = worker_call([*argv, "--stage-dir", folder], args.minutes * 60)
        else:
            code = worker_call(argv, args.minutes * 60)
    except subprocess.TimeoutExpired:
        parser.exit(2, "S2S BALANCE · TIME_CAP · worker stopped; no paired result.\n")
    raise SystemExit(code)


if __name__ == "__main__":
    cli()
