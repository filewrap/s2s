"""Frozen S3.3 alignment and audio/target probe. Prints aggregate metrics only."""

import argparse
import hashlib
import io
import math
import statistics
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch
from torch.nn import functional as F

from ops.cloud import Cloud, sha
from ops.connection import SetupIssue, describe
from ops.decode_check import BASE, PILOT_STEP, evaluate, matches_baseline, pilot_snapshot
from voice import pipeline as p
from voice.advance import PILOT25
from voice.s3 import load_model

PILOT_SHA = "e40f6307d16b4d95d91d42c53880638570ed359ee3a73ef19cbbe2c90bd93f1d"
ATOL = 1e-4
RTOL = 1e-4


def offline_snapshot(checkpoint, root):
    if not checkpoint.is_file() or sha(checkpoint) != PILOT_SHA:
        raise SetupIssue("SOURCE_MISMATCH · expected SHA-verified S3.3 best 10944.")
    model, saved = load_model(checkpoint, "cpu")
    cfg, state = saved["config"], saved["state"]
    if not (
        cfg.get("recipe") == PILOT25
        and state.get("hours") == 25
        and state.get("step") == state.get("best_step") == PILOT_STEP
        and state.get("done") is True and state.get("passed") is False
        and state["validation"][-1][0] == PILOT_STEP
    ):
        raise SetupIssue("SOURCE_MISMATCH · expected completed held S3.3 checkpoint.")
    train, dev = (root / f"25-{split}.jsonl" for split in ("train", "dev"))
    if not (
        train.is_file() and dev.is_file()
        and sha(train) == cfg.get("manifest") and sha(dev) == cfg.get("validation")
    ):
        raise SetupIssue("DATA_MISMATCH · both local pilot manifests must match.")
    return model.eval(), p.groups_from(dev), state["validation"][-1][2]


def required(ids):
    return len(ids) + sum(x == y for x, y in zip(ids, ids[1:]))


def script_mix(text):
    return sum("\u0900" <= c < "\u0980" for c in text) / len(text)


def choose_wrong(index, rows, ids, frames):
    """Different same-group target; approximate length and script mix, no audio change."""
    group, _, text, _, *_ = rows[index]
    source = rows[index][4] if len(rows[index]) >= 5 else None
    size = len(ids[index])
    eligible = [
        j for j, other in enumerate(rows)
        if other[0] == group and other[2] != text
        and abs(len(ids[j]) - size) <= max(2, math.ceil(0.10 * size))
        and required(ids[j]) <= frames
    ]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda j: (
            source is not None and (len(rows[j]) < 5 or rows[j][4] != source),
            abs(len(ids[j]) - size),
            abs(script_mix(rows[j][2]) - script_mix(text)),
            j,
        ),
    )


def target_nll(out, ids):
    return F.ctc_loss(
        out.unsqueeze(1), torch.tensor(ids, dtype=torch.long), [len(out)], [len(ids)],
        blank=0, reduction="sum", zero_infinity=False,
    ).item() / len(ids)


def verify_dev_audio(root, rows):
    files = [root / "clips" / row[1][:2] / f"{row[1]}.flac" for row in rows]
    missing = sum(not path.is_file() for path in files)
    if missing:
        raise SetupIssue(f"DATA_MISMATCH · held dev audio missing for {missing}/{len(rows)} clips.")
    for row, path in zip(rows, files, strict=True):
        pcm, rate = sf.read(path, dtype="int16")
        if (
            rate != 16000 or pcm.ndim != 1 or len(pcm) != row[3]
            or hashlib.sha256(pcm.astype("<i2", copy=False).tobytes()).hexdigest() != row[1]
        ):
            raise SetupIssue("DATA_MISMATCH · held dev audio does not match its manifest.")


@torch.inference_mode()
def analyze(model, root, rows, expected):
    if Counter(r[0] for r in rows) != dict.fromkeys(p.GROUPS, 32):
        raise SetupIssue("DATA_MISMATCH · expected the unchanged 32 dev clips per language.")
    verify_dev_audio(root, rows)
    model.eval()
    features = [p.feature(root, row) for row in rows]
    if any(x.ndim != 2 or not torch.isfinite(x).all() for x, _, _ in features):
        raise SetupIssue("DATA_MISMATCH · invalid feature shape or non-finite values.")
    lengths = [len(x) for x, _, _ in features]
    ids = [target.tolist() for _, target, _ in features]
    if any(
        not target or "".join(p.SYMBOLS[j] for j in target) != row[2]
        for target, row in zip(ids, rows, strict=True)
    ):
        raise SetupIssue("DATA_MISMATCH · encoded dev targets differ from the verified labels.")
    before = []
    for audio, _, _ in features:
        out, frames = model(audio[None], torch.tensor([len(audio)]))
        n = int(frames[0])
        if n <= 0 or n > out.size(1) or not torch.isfinite(out[0, :n]).all():
            raise SetupIssue("FEATURE_MISMATCH · invalid model output lengths or logits.")
        before.append(out[0, :n].cpu())

    # Deliberately pair shortest with longest so manual and batch paths differ in padding.
    order = sorted(range(len(rows)), key=lengths.__getitem__)
    half = len(order) // 2
    padded = {}
    for left, right in zip(order[:half], reversed(order[half:]), strict=True):
        audio, sizes, *_ = p.pack([features[left], features[right]], "cpu")
        out, frames = model(audio, sizes)
        for i, j in enumerate((left, right)):
            n = int(frames[i])
            got = out[i, :n].cpu()
            if got.shape != before[j].shape or not torch.isfinite(got).all():
                padded[j] = (False, None)
            else:
                padded[j] = (
                    torch.allclose(got, before[j], atol=ATOL, rtol=RTOL),
                    (got - before[j]).abs().max().item(),
                )

    scored = {g: [] for g in p.GROUPS}
    margins = {g: [] for g in p.GROUPS}
    pairs = {g: [] for g in p.GROUPS}
    pad = {g: [] for g in p.GROUPS}
    for i, row in enumerate(rows):
        lang, text = row[0], row[2]
        logits = before[i]
        scored[lang].append((text, logits))
        margin = len(logits) - required(ids[i])
        margins[lang].append(margin)
        pad[lang].append(padded[i])
        if margin < 0:
            continue
        wrong = choose_wrong(i, rows, ids, len(logits))
        if wrong is not None:
            pairs[lang].append((target_nll(logits, ids[i]), target_nll(logits, ids[wrong])))

    raw = evaluate(scored, BASE, detailed=True)
    if not matches_baseline(raw, expected, pilot25=True):
        raise SetupIssue("BASELINE_MISMATCH · the held greedy validation did not reproduce.")
    for lang in p.GROUPS:
        m, room, nll, p_eval = raw[lang], margins[lang], pairs[lang], pad[lang]
        deltas = [wrong - true for true, wrong in nll if math.isfinite(true) and math.isfinite(wrong)]
        diffs = [delta for _, delta in p_eval if delta is not None]
        print(
            f"{lang} · n={len(room)} · raw CER {m['cer']:.2%} · S/D/I "
            f"{m['replaced']:.2%}/{m['deleted']:.2%}/{m['inserted']:.2%} "
            f"· CTC margin min/median {min(room)}/{statistics.median(room):g} frames "
            f"· impossible/at-most-10 {sum(x < 0 for x in room)}/{sum(x <= 10 for x in room)}",
            flush=True,
        )
        if deltas:
            nll_summary = (
                f"{lang} · true target lower NLL {sum(x > 1e-6 for x in deltas)}/{len(deltas)} "
                f"· ties {sum(abs(x) <= 1e-6 for x in deltas)} "
                f"· median wrong−true NLL/token {statistics.median(deltas):+.4f}"
            )
        else:
            nll_summary = f"{lang} · no finite matched target NLL pairs"
        print(
            nll_summary + f" · no match {len(room) - len(nll)}"
            f" · non-finite pairs {len(nll) - len(deltas)}", flush=True,
        )
        max_diff = f"{max(diffs):.3g}" if diffs else "not comparable"
        print(
            f"{lang} · padded eval differences {sum(not ok for ok, _ in p_eval)}/{len(p_eval)} "
            f"· maximum comparable logit delta {max_diff}", flush=True,
        )
    print(
        "S2S ACOUSTIC PROBE · verified held dev · likelihood separation is not label verification."
        " No training, promotion, or remote writes.",
        flush=True,
    )
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="reuse exact local corpus")
    parser.add_argument("--checkpoint", type=Path, help="use verified local 25-best.pt, no Drive")
    args = parser.parse_args(argv)
    if args.checkpoint and not args.data_root:
        parser.error("--checkpoint requires --data-root")
    torch.set_num_threads(2)
    try:
        if args.checkpoint:
            model, valid, expected = offline_snapshot(args.checkpoint, args.data_root)
            analyze(model, args.data_root, valid, expected)
        else:
            with TemporaryDirectory(prefix="s2s-acoustic-") as folder:
                with redirect_stdout(io.StringIO()):
                    drive = Cloud(setup=False)
                model, root, _, valid, expected = pilot_snapshot(
                    drive, Path(folder), "cpu", args.data_root
                )
                analyze(model, root, valid, expected)
    except Exception as exc:  # Keep raw API errors and private local paths out of logs.
        raise SystemExit(describe(exc, "ACOUSTIC_PROBE")) from None


if __name__ == "__main__":
    main()
