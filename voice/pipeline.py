"""Single-machine, restartable CTC curriculum. No cloud account or public uploads."""

import argparse
import fcntl
import json
import math
import os
import pickle
import random
import shutil
import signal
import time
from pathlib import Path

import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence

from .corpus import ASR as GROUPS
from .corpus import MIX, Hold, Pool, check_disk
from .models import ASR, frontend
from .prepare import digest
from .s3 import scores
from .text import SYMBOLS, encode
from .train import objective

# (hours, maximum epochs, maximum macro character error to advance)
PLAN = [(5, 20, 0.85), (25, 12, 0.68), (100, 8, 0.52), (300, 5, 0.40), (500, 4, 0.35)]
NAMES = {5: "S3.2", 25: "S3.3", 100: "S3.4", 300: "S3.5", 500: "S3.5+"}
BATCH = 16


def atomic(path, value):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def read(path, fallback):
    return json.loads(path.read_text()) if path.is_file() else fallback


class Status:
    def __init__(self, root):
        self.root = root
        self.data = read(root / "status.json", {})
        self.stopping = False

    def update(self, **values):
        self.data.update(
            **values, updated=time.time(), free_gb=round(shutil.disk_usage(self.root).free / 1e9, 1)
        )
        atomic(self.root / "status.json", self.data)

    def event(self, message):
        events = self.data.get("events", [])
        events.append([time.time(), message])
        self.update(message=message, events=events[-12:])
        print(message, flush=True)

    def guard(self):
        if self.stopping or (self.root / "PAUSE").exists():
            raise Hold("Stopped safely. Remove PAUSE before restarting.")
        if self.data.get("deadline") and time.time() > self.data["deadline"] - 120:
            raise Hold("Time budget reached. Restart with a new time budget.")
        check_disk(self.root, 3)

    def intake(self, msg, totals):
        self.guard()
        self.update(state="Preparing", message=msg, pool=totals)


def groups_from(path):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    if not rows:
        raise Hold("Empty training manifest.")
    return rows


def feature(root, row):
    group, sha, text, n, *_ = row
    path = root / "clips" / sha[:2] / (sha + ".flac")
    if not path.is_file():
        raise Hold(f"Missing clip {sha[:12]}. Restore the corpus volume.")
    x, rate = sf.read(path, dtype="float32")
    if rate != 16000 or len(x) != n or x.ndim != 1:
        raise Hold(f"Bad clip {sha[:12]}. Restore the corpus volume.")
    x = frontend(torch.from_numpy(x), rate)
    x = (x - x.mean(0)) / x.std(0).clamp_min(0.01)
    return x, torch.tensor(encode(text)), GROUPS.index(group)


def pack(items, device):
    xs, ys, _ = zip(*items)
    return [
        a.to(device)
        for a in (
            pad_sequence(xs, batch_first=True),
            torch.tensor(list(map(len, xs))),
            pad_sequence(ys, batch_first=True),
            torch.tensor(list(map(len, ys))),
            torch.empty(0),
        )
    ]


def batches(rows, epoch):
    # Reconstruct order exactly from epoch. Sort within random windows to reduce padding.
    order = list(range(len(rows)))
    rng = random.Random(312 + epoch)
    rng.shuffle(order)
    chunks = []
    for start in range(0, len(order), BATCH * 32):
        window = sorted(order[start : start + BATCH * 32], key=lambda i: rows[i][3])
        chunks.extend(window[i : i + BATCH] for i in range(0, len(window), BATCH))
    rng.shuffle(chunks)
    return chunks


def step_once(model, opt, items, micro, device):
    opt.zero_grad(set_to_none=True)
    value = 0.0
    for start in range(0, len(items), micro):
        part = items[start : start + micro]
        loss = objective(model, pack(part, device), "asr") * len(part) / len(items)
        if not torch.isfinite(loss):
            raise Hold("Non-finite loss. Inspect audio and the last stable checkpoint.")
        loss.backward()
        value += loss.detach().item()
    if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)):
        raise Hold("Non-finite gradients. Inspect data before resuming.")
    return value


def validate(model, root, dev, device):
    groups = [[] for _ in GROUPS]
    for row in dev:
        f = feature(root, row)
        groups[f[2]].append(f)
    if any(not g for g in groups):
        raise Hold("Validation missing a language group.")
    results = scores(model, groups, device)
    model.train()
    return {g: {k: v for k, v in r.items() if k != "examples"} for g, r in results.items()}


def allowed(metrics, limit):
    return (
        set(metrics) == set(GROUPS)
        and sum(m["cer"] for m in metrics.values()) / 3 <= limit
        and max(m["cer"] for m in metrics.values()) < 0.98
        and max(m["blank_fraction"] for m in metrics.values()) < 0.99
    )


def checkpoint(root, model, opt, state, ui, mirror, best=False):
    folder = root / "weights"
    folder.mkdir(exist_ok=True)
    name = f"{state['hours']}-latest.pt"
    tmp = folder / (name + ".tmp")
    current = folder / name
    record = dict(
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        step=state["global_step"],
        config=state["config"],
        state=state,
        rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state() if state["cuda"] else None,
    )
    torch.save(record, tmp)
    if current.exists():
        # Preserve the previous generation even if interrupted before rename.
        alternate = current.with_suffix(".link")
        alternate.unlink(missing_ok=True)
        os.link(current, alternate)
        alternate.replace(folder / name.replace("latest", "previous"))
    tmp.replace(current)
    if best:
        shutil.copyfile(current, tmp)
        tmp.replace(folder / name.replace("latest", "best"))
    ui.update(
        checkpoint=time.time(),
        step=state["step"],
        saved_step=state["step"],
        saved_global=state["global_step"],
    )
    if mirror:
        if not mirror.is_dir() or mirror.resolve() in (folder.resolve(), root.resolve()):
            raise Hold("Backup destination not available. Check the mounted backup path.")
        for src in [
            current,
            root / f"{state['hours']}-train.jsonl",
            root / f"{state['hours']}-dev.jsonl",
        ] + ([folder / name.replace("latest", "best")] if best else []):
            dst = mirror / src.name
            if dst.exists() and src.suffix == ".jsonl" and digest(dst) == digest(src):
                continue
            pending = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(src, pending)
            if digest(src) != digest(pending):
                raise Hold("Backup integrity error. Local checkpoint kept.")
            pending.replace(dst)
        ui.update(backup=time.time())


def restore(folder, hours):
    prev = None
    for variant in ("latest", "previous"):
        path = folder / f"{hours}-{variant}.pt"
        if path.is_file():
            try:
                record = torch.load(path, map_location="cpu", weights_only=True)
                if (
                    not isinstance(record, dict)
                    or not {"model", "state", "config", "optimizer", "rng"} <= record.keys()
                ):
                    raise ValueError("Invalid checkpoint")
                if prev:
                    latest = folder / f"{hours}-latest.pt"
                    latest.replace(latest.with_suffix(".bad"))
                return record
            except (
                RuntimeError,
                EOFError,
                OSError,
                ValueError,
                IndexError,
                KeyError,
                pickle.UnpicklingError,
            ) as exc:
                prev = exc
    if prev:
        raise Hold("No readable checkpoint generation. Restore the backup.") from prev


def train_stage(a, ui, phase, files, prior):
    hours, epochs, limit = phase
    device = ui.data["device"]
    rows, dev = map(groups_from, files)
    durations = {g: sum(r[3] for r in rows if r[0] == g) / 57600000 for g in GROUPS}
    per_epoch = math.ceil(len(rows) / BATCH)
    cfg = dict(
        task="asr",
        width=a.width,
        depth=a.depth,
        version=1,
        manifest=digest(files[0]),
        validation=digest(files[1]),
        symbols=SYMBOLS,
        batch=BATCH,
    )
    folder = a.work / "weights"
    saved = restore(folder, hours)
    if saved and saved["config"] != cfg:
        raise Hold("Manifest or model changed. Use the matching work directory.")
    if saved and saved["state"].get("passed"):
        best_path = folder / f"{hours}-best.pt"
        if not best_path.exists():
            raise Hold("Restore the best checkpoint before starting the next stage.")
        prev_state = saved["state"]
        ui.update(
            audio=durations,
            clips=len(rows),
            total=epochs * per_epoch,
            epochs=epochs,
            epoch=prev_state["epoch"],
            step=prev_state["step"],
            saved_step=prev_state["step"],
            history=prev_state["history"],
            valid=prev_state["validation"],
            best=prev_state["best"],
        )
        return best_path
    torch.manual_seed(42)
    model = ASR(a.width, a.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    s = dict(
        hours=hours,
        config=cfg,
        step=0,
        global_step=0,
        epoch=0,
        offset=0,
        lr=0.0003,
        micro=a.micro or (8 if device == "cuda" else 2),
        best=None,
        stale=0,
        passed=False,
        history=[],
        validation=[],
        processed=0.0,
    )
    if saved:
        s = saved["state"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if device == "cuda" and saved["gpu_rng"] is not None:
            torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    elif prior:
        prev = torch.load(prior, map_location="cpu", weights_only=True)
        model.load_state_dict(prev["model"])
        s["global_step"] = prev["step"]
        del prev
    s["cuda"] = device == "cuda"
    if a.micro:
        s["micro"] = min(a.micro, s["micro"])
    total = per_epoch * epochs
    start = s["step"]
    ui.update(
        state="Training",
        params=sum(p.numel() for p in model.parameters()),
        audio=durations,
        clips=len(rows),
        total=total,
        epochs=epochs,
        step=start,
        history=s["history"],
        valid=s["validation"],
        micro=s["micro"],
        best=s["best"],
        eta=None,
        speed=None,
        saved_step=start if start else None,
    )
    ui.event(f"{NAMES[hours]} · {len(rows)} clips · starting at step {start}")
    since = time.monotonic()
    elapsed = audio = 0.0
    interval = max(10, min(500, per_epoch))
    pending = False
    try:
        if s["stale"] >= 5 or s["epoch"] >= epochs:
            raise Hold("Validation gate not met. Review the experiment before scaling.")
        while s["epoch"] < epochs:
            order = batches(rows, s["epoch"])
            for j in range(s["offset"], len(order)):
                ui.guard()
                tick = time.monotonic()
                items = [feature(a.work, rows[i]) for i in order[j]]
                for group in opt.param_groups:
                    group["lr"] = s["lr"] * min(1, (s["step"] + 1) / min(400, per_epoch))
                while True:
                    try:
                        loss = step_once(model, opt, items, s["micro"], device)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if s["micro"] == 1:
                            raise Hold(
                                "GPU cannot fit a single clip. Resume on a larger GPU."
                            ) from None
                        s["micro"] = max(1, s["micro"] // 2)
                        ui.event(f"GPU memory limit. Retrying with microbatch {s['micro']}.")
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                # Retry forward/backward only. An optimizer OOM must reload the saved state.
                opt.step()
                pending = True
                s["step"] += 1
                s["global_step"] += 1
                s["offset"] = j + 1
                seconds = sum(rows[i][3] for i in order[j]) / 16000
                elapsed += time.monotonic() - tick
                audio += seconds
                s["processed"] += seconds
                finished = s["offset"] == len(order)
                if (
                    (s["step"] - start) <= 20
                    or s["step"] % 10 == 0
                    or finished
                    or s["step"] - start == a.steps
                    or time.time() - ui.data["updated"] >= 30
                ):
                    s["history"] = (s["history"] + [[s["step"], round(loss, 4)]])[-180:]
                    ui.update(
                        message=f"Training on {len(rows):,} clips",
                        step=s["step"],
                        global_step=s["global_step"],
                        epoch=s["epoch"] + 1,
                        speed=audio / elapsed,
                        eta=(total - s["step"]) * elapsed / (s["step"] - start),
                        history=s["history"],
                        lr=opt.param_groups[0]["lr"],
                        micro=s["micro"],
                        vram_gb=torch.cuda.max_memory_allocated() / 1e9 if s["cuda"] else None,
                        seconds=elapsed,
                        processed=s["processed"],
                    )
                if finished or s["offset"] % interval == 0 or s["step"] == 10:
                    ui.update(state="Validating")
                    metrics = validate(model, a.work, dev, device)
                    cer = sum(x["cer"] for x in metrics.values()) / 3
                    better = s["best"] is None or cer < s["best"] - 0.001
                    if better:
                        s.update(best=cer, stale=0)
                    elif finished or s["epoch"] > 0:
                        s["stale"] += 1
                        if s["stale"] in (2, 4):
                            s["lr"] *= 0.5
                            ui.event("Validation plateau. Learning rate halved.")
                    s["validation"] = (s["validation"] + [[s["step"], cer, metrics]])[-80:]
                    if finished:
                        s["epoch"] += 1
                        s["offset"] = 0
                    if s["epoch"] >= epochs or s["stale"] >= 5:
                        if better:
                            best_metrics = metrics
                        else:
                            best_metrics = torch.load(
                                folder / f"{hours}-best.pt", map_location="cpu", weights_only=True
                            )["state"]["validation"][-1][2]
                        s["passed"] = allowed(best_metrics, limit)
                    ui.update(state="Training", valid=s["validation"], best=s["best"])
                    pending = False
                    checkpoint(a.work, model, opt, s, ui, a.mirror, better)
                    since = time.monotonic()
                    if s["passed"]:
                        ui.event(f"Validation passed for {hours} h. Best CER {s['best']:.1%}.")
                        if a.steps:
                            a.steps -= s["step"] - start
                            if a.steps <= 0:
                                raise Hold(
                                    "Requested benchmark steps completed. Remove --steps to continue."
                                )
                        return folder / f"{hours}-best.pt"
                    if s["stale"] >= 5 or s["epoch"] >= epochs:
                        raise Hold(
                            "Validation gate not met. Inspect transcript errors before scaling."
                        )
                if pending and (time.monotonic() - since >= a.save_seconds or s["step"] % 200 == 0):
                    pending = False
                    checkpoint(a.work, model, opt, s, ui, a.mirror)
                    since = time.monotonic()
                if a.steps and s["step"] - start >= a.steps:
                    raise Hold("Requested benchmark steps completed. Remove --steps to continue.")
    except Hold:
        if pending and shutil.disk_usage(a.work).free > 1e9:
            checkpoint(a.work, model, opt, s, ui, a.mirror)
        raise


def run(a, ui):
    torch.set_num_threads(a.threads)
    cuda = torch.cuda.is_available() and not a.cpu
    device = "cuda" if cuda else "cpu"
    if a.budget_hours is not None:
        deadline = time.time() + a.budget_hours * 3600 if a.budget_hours else None
        atomic(a.work / "deadline.json", deadline)
    ui.update(
        state="Starting",
        device=device,
        hardware=torch.cuda.get_device_name() if cuda else f"CPU · {a.threads} threads",
        deadline=read(a.work / "deadline.json", None),
        until=a.until,
    )
    ui.guard()
    if not cuda and not a.cpu and not a.prepare_only:
        raise Hold("No GPU detected. Use --cpu explicitly for CPU benchmarks.")
    if a.mirror and (
        not a.mirror.is_dir()
        or a.mirror.resolve() in (a.work.resolve(), (a.work / "weights").resolve())
    ):
        raise Hold("Backup directory not mounted.")
    if a.mirror and not a.prepare_only:
        for existing in a.mirror.glob("*-latest.pt"):
            local = a.work / "weights" / existing.name
            if (
                not local.exists()
                and not local.with_name(existing.name.replace("latest", "previous")).exists()
            ):
                raise Hold(
                    "Backup contains a run missing locally. Restore it with voice.recover before training."
                )
    prior = None
    pool = Pool(a.work)
    if a.prepare_only and a.until == 5:
        pool.recover_missing(ui.intake)
    for phase in PLAN:
        hours = phase[0]
        if hours > a.until:
            break
        if ui.data.get("hours") != hours:
            ui.update(
                history=[],
                valid=[],
                speed=None,
                best=None,
                step=0,
                eta=None,
                total=None,
                audio={},
                saved_step=None,
            )
        ui.update(stage=NAMES[hours], hours=hours, gate=phase[2], pool=pool.totals())
        ui.guard()
        files = pool.stage(hours, ui.intake)
        if a.prepare_only:
            ui.update(pool=pool.totals())
            ui.event(f"Prepared {hours} h manifests")
        else:
            prior = train_stage(a, ui, phase, files, prior)
    ui.update(state="Prepared" if a.prepare_only else "Complete")
    ui.event("Data ready." if a.prepare_only else "All requested stages passed validation.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("experiments/field"))
    p.add_argument("--until", type=int, choices=list(MIX), default=5)
    p.add_argument("--budget-hours", type=float)
    p.add_argument("--mirror", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--cpu", action="store_true")
    for flag, default in {
        "width": 256,
        "depth": 12,
        "micro": 0,
        "threads": 4,
        "steps": 0,
        "save-seconds": 300,
    }.items():
        p.add_argument("--" + flag, type=int, default=default)
    a = p.parse_args()
    if (
        min(a.threads, a.width, a.depth, a.save_seconds) < 1
        or a.width % 4
        or not 0 <= a.micro <= BATCH
        or a.steps < 0
        or not 0 <= (a.budget_hours or 0) < math.inf
    ):
        p.error("Check numeric settings. Width must be divisible by four.")
    a.work.mkdir(parents=True, exist_ok=True)
    with (a.work / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("There is already an active worker for this directory.")
        ui = Status(a.work)
        for sig in [signal.SIGINT, signal.SIGTERM]:
            signal.signal(sig, lambda *_: setattr(ui, "stopping", True))
        try:
            run(a, ui)
        except Hold as exc:
            ui.update(state="Paused")
            ui.event(str(exc))
            return
        except Exception as exc:
            ui.update(state="Error")
            ui.event(type(exc).__name__ + " · inspect private service logs")
            raise


if __name__ == "__main__":
    main()
