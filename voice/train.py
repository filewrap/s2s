"""Train a balanced warm-up with atomic checkpoints and explicit continuation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .models import ASR, Acoustic, frontend, pad_mask
from .prepare import ASR as LANGS
from .prepare import TTS as VOICES
from .prepare import digest
from .text import SYMBOLS, encode


def dataset(path, task, *, split="train"):
    groups = LANGS if task == "asr" else VOICES
    rows = {g: [] for g in groups}
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        g = r["group"]
        if r["split"] != split or g not in rows:
            raise ValueError("Unexpected source or split")
        audio, rate = sf.read(path.parent / r["audio"], dtype="int16")
        if (
            rate != (16000 if task == "asr" else 24000)
            or audio.ndim != 1
            or len(audio) != r["samples"]
        ):
            raise ValueError("Unexpected audio format")
        if hashlib.sha256(audio.astype("<i2").tobytes()).hexdigest() != r["pcm_sha256"]:
            raise ValueError("Changed clip: " + r["uid"])
        x = frontend(torch.from_numpy(audio).float() / 32768, rate)
        ids = torch.tensor(encode(r["text"]))
        if task == "asr":
            x = (x - x.mean(0)) / x.std(0).clamp_min(0.01)
            if len(ids) + (ids[1:] == ids[:-1]).sum().item() > (len(x) + 1) // 2:
                raise ValueError("CTC alignment impossible for " + r["uid"])
        rows[g].append((x, ids, groups.index(g)))
    if any(not v for v in rows.values()):
        raise ValueError("Missing language or voice in manifest")
    return list(rows.values())


def batch(groups, n, step, device):
    # One deterministic random permutation per group per pass, independent of restarts.
    items = []
    for i in range(step * n, (step + 1) * n):
        j, k = divmod(i, len(groups))
        group = groups[k]
        epoch, pos = divmod(j, len(group))
        rng = torch.Generator().manual_seed(42 + epoch * len(groups) + k)
        items.append(group[torch.randperm(len(group), generator=rng)[pos].item()])
    xs, ys, voices = zip(*items)
    return [
        z.to(device)
        for z in (
            pad_sequence(xs, batch_first=True),
            torch.tensor(list(map(len, xs))),
            pad_sequence(ys, batch_first=True),
            torch.tensor(list(map(len, ys))),
            torch.tensor(voices),
        )
    ]


def objective(model, b, task):
    x, lengths, ids, sizes, voices = b
    if task == "asr":
        logits, steps = model(x, lengths)
        return F.ctc_loss(logits.transpose(0, 1), ids, steps, sizes, blank=0)
    mel, duration = model(ids, voices, lengths, x.size(1))
    valid = ~pad_mask(lengths, x.size(1))
    return (mel - x).abs().mean(2)[valid].mean() + 0.2 * F.mse_loss(
        duration.log(), lengths.float().log()
    )


def save(path, model, optimizer, step, config, device):
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            step=step,
            config=config,
            rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
        ),
        tmp,
    )
    tmp.replace(path)


def train(a):
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    torch.manual_seed(42)
    torch.set_num_threads(a.threads)
    path = a.root / (a.task + ".jsonl")
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / (a.task + ".pt")
    cfg = dict(
        task=a.task,
        width=a.width,
        depth=a.depth,
        batch=a.batch,
        manifest=digest(path),
        symbols=SYMBOLS,
        version=1,
    )
    if checkpoint.exists() and not a.resume:
        raise FileExistsError(f"Use --resume or another --out. Preserving {checkpoint}")
    model = (ASR if a.task == "asr" else Acoustic)(a.width, a.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
    start = 0
    if a.resume:
        prev = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if prev["config"] != cfg:
            raise ValueError("Checkpoint mismatch. Restore original data, batch and architecture.")
        model.load_state_dict(prev["model"])
        opt.load_state_dict(prev["optimizer"])
        torch.set_rng_state(prev["rng"])
        if device == "cuda" and prev["gpu_rng"] is not None:
            torch.cuda.set_rng_state(prev["gpu_rng"])
        start = prev["step"]
        del prev
    print(a.task, device, sum(p.numel() for p in model.parameters()), "parameters, start", start)
    if a.steps <= start:
        print("Target already reached.")
        return
    groups = dataset(path, a.task)
    begin = time.monotonic()
    frames = 0
    for step in range(start, a.steps):
        b = batch(groups, a.batch, step, device)
        opt.zero_grad(set_to_none=True)
        loss = objective(model, b, a.task)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss on step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        frames += int(b[1].sum())
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            save(checkpoint, model, opt, step + 1, cfg, device)
        if step == start or (step + 1) % 10 == 0 or step + 1 == a.steps:
            elapsed = time.monotonic() - begin
            log = dict(
                step=step + 1,
                device=device,
                loss=round(loss.item(), 5),
                seconds_per_step=round(elapsed / (step + 1 - start), 4),
                audio_seconds_per_second=round(frames / 100 / elapsed, 2),
            )
            if device == "cuda":
                log["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            print(json.dumps(log), flush=True)
            with (a.out / (a.task + ".log")).open("a") as f:
                f.write(json.dumps(log) + "\n")
    return loss.item()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["asr", "tts"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    for key, default in dict(
        width=96, depth=2, batch=3, steps=30, save_every=10, threads=2
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        min(args.width, args.depth, args.batch, args.steps, args.save_every, args.threads) <= 0
        or args.width % 4
    ):
        p.error("Use positive settings and a width divisible by 4.")
    train(args)
