"""S3.2 only. A separate optimizer, step counter and set of checkpoint files."""

import argparse
import fcntl
import math
import signal
import time
from pathlib import Path

import torch

from . import pipeline as p

EPOCHS = 15
LR = 0.00015
RECIPE = "s32-recovery-v1"


def checked_seed(path, data):
    record = torch.load(path, map_location="cpu", weights_only=True)
    cfg, state = record["config"], record["state"]
    if (
        cfg["task"] != "asr"
        or cfg["version"] != 1
        or cfg["symbols"] != p.SYMBOLS
        or cfg["batch"] != p.BATCH
        or state["hours"] != 5
        or state["passed"]
        or state["stale"] < 5
        or state["offset"] != 0
        or "recipe" in cfg
    ):
        raise p.Hold("SOURCE_MISMATCH · expected the original held S3.2 checkpoint.")
    if any(
        cfg[k] != p.digest(data / f"5-{part}.jsonl")
        for k, part in (("manifest", "train"), ("validation", "dev"))
    ):
        raise p.Hold("DATA_MISMATCH · source manifests do not match.")
    return record


def measure(model, data, dev, device):
    groups = [[] for _ in p.GROUPS]
    for row in dev:
        item = p.feature(data, row)
        groups[item[2]].append(item)
    if any(not group for group in groups):
        raise p.Hold("DATA_MISMATCH · missing validation language.")
    metrics = p.scores(model, groups, device, diagnostics=True)
    model.train()
    for m in metrics.values():
        m.pop("examples")
        if not math.isfinite(m["loss"]):
            raise p.Hold("Non-finite validation loss.")
    return metrics


def rank(metrics):
    # Never allow a degenerate low-CER epoch to replace a useful checkpoint.
    cer = sum(m["cer"] for m in metrics.values()) / 3
    loss = sum(m["loss"] for m in metrics.values()) / 3
    usable = all(
        m["empty"] * 2 < m["n"]
        and 0.2 <= m["length_ratio"] <= 2.0
        and m["spaces"] < 0.5
        and m["symbols"] >= 10
        for m in metrics.values()
    )
    if usable:
        return (0 if p.allowed(metrics, p.PLAN[0][2]) else 1, cer, loss)
    return (2, loss, cer)


def describe(metrics):
    return " | ".join(
        f"{lang} CER {m['cer']:.1%} loss {m['loss']:.2f} empty {m['empty']}/{m['n']} "
        f"length {m['length_ratio']:.0%} blank {m['blank_fraction']:.0%} space-frames {m['space_frames']:.0%} spaces {m['spaces']:.0%} chars {m['symbols']}"
        for lang, m in metrics.items()
    )


def step(model, opt, items, s, device, ui):
    while True:
        try:
            value = p.step_once(model, opt, items, s["micro"], device)
            break
        except torch.cuda.OutOfMemoryError:
            if s["micro"] == 1:
                raise p.Hold("MEMORY · even a single clip did not fit.") from None
            s["micro"] = max(1, s["micro"] // 2)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            ui.event(f"Retrying with microbatch {s['micro']}.")
    opt.step()
    return value


def train(root, data, seed, ui, device):
    original = checked_seed(seed, data)
    cfg = dict(original["config"], recipe=RECIPE, source_sha=p.digest(seed))
    start = original["state"]["step"]
    first_epoch = original["state"]["epoch"]
    rows = p.groups_from(data / "5-train.jsonl")
    dev = p.groups_from(data / "5-dev.jsonl")
    per_epoch = math.ceil(len(rows) / p.BATCH)
    torch.manual_seed(312)
    model = p.ASR(cfg["width"], cfg["depth"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    saved = p.restore(root / "weights", 5)
    if saved:
        if saved["config"] != cfg:
            raise p.Hold("SOURCE_MISMATCH · recovery belongs to another source.")
        s = saved["state"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if device == "cuda" and saved["gpu_rng"] is not None:
            torch.cuda.set_rng_state(saved["gpu_rng"])
        del saved
    else:
        model.load_state_dict(original["model"])
        s = dict(
            hours=5,
            config=cfg,
            step=0,
            global_step=start,
            epoch=0,
            offset=0,
            lr=LR,
            micro=8 if device == "cuda" else 2,
            best=None,
            best_rank=None,
            best_step=0,
            stale=0,
            passed=False,
            history=[],
            validation=[],
            processed=0.0,
        )
    del original
    s["cuda"] = device == "cuda"
    if not s["cuda"]:
        s["micro"] = min(2, s["micro"])
    ui.update(
        state="Training",
        stage="S3.2 Recovery",
        hours=5,
        step=s["step"],
        saved_step=s["step"],
        total=per_epoch * EPOCHS,
        history=s["history"],
        valid=s["validation"],
        best=s["best"],
        speed=None,
        lr=LR,
        origin=start,
    )
    ui.event(f"Source {start} · recovery step {s['step']} · {EPOCHS} epochs · LR {LR}")
    elapsed = audio = 0.0
    pending = False
    since = time.monotonic()
    try:
        while s["epoch"] < EPOCHS:
            order = p.batches(rows, first_epoch + s["epoch"])
            for j in range(s["offset"], len(order)):
                ui.guard()
                tick = time.monotonic()
                items = [p.feature(data, rows[i]) for i in order[j]]
                loss = step(model, opt, items, s, device, ui)
                pending = True
                s["step"] += 1
                s["global_step"] += 1
                s["offset"] = j + 1
                seconds = sum(rows[i][3] for i in order[j]) / 16000
                s["processed"] += seconds
                audio += seconds
                elapsed += time.monotonic() - tick
                finished = j + 1 == len(order)
                if finished or s["step"] % 10 == 0 or time.time() - ui.data["updated"] >= 20:
                    s["history"] = (s["history"] + [[s["step"], round(loss, 4)]])[-180:]
                    ui.update(
                        state="Training",
                        epoch=s["epoch"] + 1,
                        step=s["step"],
                        history=s["history"],
                        speed=audio / elapsed,
                        message=f"Recovery epoch {s['epoch'] + 1}/{EPOCHS} · LR {LR}",
                    )
                if finished:
                    ui.update(state="Validating", message=f"Validating epoch {s['epoch'] + 1}")
                    metrics = measure(model, data, dev, device)
                    key = rank(metrics)
                    better = s["best_rank"] is None or key < s["best_rank"]
                    cer = sum(m["cer"] for m in metrics.values()) / 3
                    s["validation"].append([s["step"], cer, metrics])
                    s["epoch"] += 1
                    s["offset"] = 0
                    if better:
                        s.update(best_rank=key, best=cer, best_step=s["step"])
                    if s["epoch"] == EPOCHS:
                        s["passed"] = s["best_rank"][0] == 0
                    ui.update(valid=s["validation"], best=s["best"])
                    ui.event(
                        f"Epoch {s['epoch']}/{EPOCHS} · mean CER {cer:.1%} · best step {s['best_step']}"
                    )
                    print(describe(metrics), flush=True)
                    p.checkpoint(root, model, opt, s, ui, None, better)
                elif time.monotonic() - since >= 180 or s["step"] % 100 == 0:
                    p.checkpoint(root, model, opt, s, ui, None)
                else:
                    continue
                pending = False
                since = time.monotonic()
    except p.Hold as exc:
        if pending and str(exc).startswith(("Time budget", "Stopped safely")):
            p.checkpoint(root, model, opt, s, ui, None)
        raise
    ui.update(state="Complete" if s["passed"] else "Paused")
    label = "PASS" if s["passed"] else "REVIEW"
    ui.event(f"RECOVERY {label} · best step {s['best_step']} · mean CER {s['best']:.2%}")


def main():
    parser = argparse.ArgumentParser()
    for key in ("work", "data", "seed"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--budget-hours", type=float, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    with (a.work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ui = p.Status(a.work)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: setattr(ui, "stopping", True))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ui.update(
            state="Starting",
            stage="S3.2 Recovery",
            device=device,
            deadline=time.time() + 3600 * a.budget_hours,
        )
        try:
            ui.guard()
            train(a.work, a.data, a.seed, ui, device)
        except p.Hold as exc:
            ui.update(state="Paused")
            ui.event(str(exc))
        except Exception as exc:
            ui.update(state="Error")
            ui.event(type(exc).__name__ + " · check worker.log privately")
            raise


if __name__ == "__main__":
    main()
