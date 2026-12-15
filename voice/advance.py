"""Bounded continuation from S3.2 Recovery v1, with raw greedy validation."""

import argparse
import math
import signal
import time
from pathlib import Path

import torch

from . import pipeline as p
from . import recovery as r

RECIPE = "s32-advance-v2"
# Target hours -> maximum epochs, macro CER ceiling. Never relax the original gate.
PLAN = {5: (15, 0.75), **{h: (n, gate) for h, n, gate in p.PLAN if 5 < h <= 300}}
NAMES = {**p.NAMES, 5: "S3.2 Recovery V2"}


def eligible(metrics, hours):
    limit = PLAN[hours][1]
    return p.allowed(metrics, limit) and all(
        m["n"] == 32
        and m["cer"] <= limit + 0.10
        and m["empty"] <= 3
        and 0.4 <= m["length_ratio"] <= 1.6
        and m["spaces"] < 0.5
        and m["symbols"] >= 10
        and math.isfinite(m["loss"])
        for m in metrics.values()
    )


def record(s, metrics):
    hours = s["hours"]
    cer = sum(m["cer"] for m in metrics.values()) / len(p.GROUPS)
    passed = eligible(metrics, hours)
    s["streak"] = s["streak"] + 1 if passed else 0
    s["passed"] = s["streak"] >= 2
    key = (not passed, cer)
    better = s["rank"] is None or key < s["rank"]
    if better:
        s.update(rank=key, best=cer, best_step=s["step"], stale=0)
    else:
        s["stale"] += 1
    s["validation"].append([s["step"], cer, metrics])
    s["epoch"] += 1
    s["offset"] = 0
    s["done"] = s["passed"] or s["epoch"] >= PLAN[hours][0] or (s["stale"] >= 5 and not passed)
    return better


def load_seed(path, data, hours):
    seed = torch.load(path, map_location="cpu", weights_only=True)
    cfg, old = seed["config"], seed["state"]
    prev = 5 if hours == 5 else list(PLAN)[list(PLAN).index(hours) - 1]
    if (
        cfg["task"] != "asr"
        or cfg["symbols"] != p.SYMBOLS
        or cfg["version"] != 1
        or cfg["batch"] != p.BATCH
        or old["hours"] != prev
        or old["offset"]
        or cfg["manifest"] != p.digest(data / f"{prev}-train.jsonl")
        or cfg["validation"] != p.digest(data / f"{prev}-dev.jsonl")
    ):
        raise p.Hold("DATA_MISMATCH · seed and manifests differ.")
    if hours == 5:
        if (
            cfg.get("recipe") != r.RECIPE
            or old["epoch"] != r.EPOCHS
            or old["step"] != 2175
            or old["best_step"] != 2175
        ):
            raise p.Hold("SOURCE_MISMATCH · expected recovery best 2175.")
    elif cfg.get("recipe") != RECIPE or not eligible(old["validation"][-1][2], prev):
        raise p.Hold("SOURCE_MISMATCH · previous best did not qualify.")
    return seed


def train(work, data, path, hours, ui, device):
    seed = load_seed(path, data, hours)
    old = seed["state"]
    files = [data / f"{hours}-{part}.jsonl" for part in ("train", "dev")]
    cfg = dict(
        seed["config"],
        recipe=RECIPE,
        source_sha=p.digest(path),
        manifest=p.digest(files[0]),
        validation=p.digest(files[1]),
    )
    rows, dev = map(p.groups_from, files)
    if {r[1] for r in rows}.intersection(r[1] for r in dev):
        raise p.Hold("DATA_MISMATCH · train/dev overlap.")
    epochs, limit = PLAN[hours]
    torch.manual_seed(312)
    model = p.ASR(cfg["width"], cfg["depth"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=r.LR, weight_decay=0.0)
    saved = p.restore(work / "weights", hours)
    if saved:
        if saved["config"] != cfg:
            raise p.Hold("SOURCE_MISMATCH · resume checkpoint has another seed or manifest.")
        s = saved["state"]
    else:
        s = {
            "hours": hours,
            "config": cfg,
            "step": 0,
            "global_step": old["global_step"],
            "epoch": 0,
            "offset": 0,
            "lr": r.LR,
            "micro": 8 if device == "cuda" else 2,
            "rank": None,
            "best": None,
            "best_step": 0,
            "stale": 0,
            "streak": 0,
            "passed": False,
            "done": False,
            "history": [],
            "validation": [],
            "processed": 0.0,
        }
    start = saved or seed
    model.load_state_dict(start["model"])
    opt.load_state_dict(start["optimizer"])
    torch.set_rng_state(start["rng"])
    if device == "cuda" and start["gpu_rng"] is not None:
        torch.cuda.set_rng_state(start["gpu_rng"])
    del saved, start, old, seed
    s["cuda"] = device == "cuda"
    if not s["cuda"]:
        s["micro"] = min(2, s["micro"])
    cap = epochs * math.ceil(len(rows) / p.BATCH)
    ui.update(
        stage=NAMES[hours],
        hours=hours,
        step=s["step"],
        saved_step=s["step"],
        total=cap,
        valid=s["validation"],
        history=s["history"],
        state="Training",
        device=device,
        hardware=torch.cuda.get_device_name() if s["cuda"] else device,
        gate=limit,
        speed=None,
    )
    pending = False
    elapsed = audio = 0.0
    since = time.monotonic()
    try:
        while not s["done"]:
            order = p.batches(rows, (20 if hours == 5 else hours) + s["epoch"])
            for j in range(s["offset"], len(order)):
                ui.guard()
                tick = time.monotonic()
                items = [p.feature(data, rows[i]) for i in order[j]]
                loss = r.step(model, opt, items, s, device, ui)
                pending = True
                s["step"] += 1
                s["global_step"] += 1
                s["offset"] = j + 1
                sec = sum(rows[i][3] for i in order[j]) / 16000
                s["processed"] += sec
                audio += sec
                elapsed += time.monotonic() - tick
                finished = j + 1 == len(order)
                if finished or s["step"] % 10 == 1 or time.time() - ui.data["updated"] >= 20:
                    s["history"] = (s["history"] + [[s["step"], round(loss, 4)]])[-180:]
                    ui.update(
                        state="Training",
                        step=s["step"],
                        history=s["history"],
                        speed=audio / elapsed,
                        message=f"Epoch {s['epoch'] + 1}/{epochs} · raw CER target {limit:.0%} · streak {s['streak']}/2",
                    )
                better = False
                if finished:
                    ui.update(state="Validating", message="Checking 96 clips")
                    metrics = r.measure(model, data, dev, device)
                    better = record(s, metrics)
                    ui.update(valid=s["validation"], best=s["best"])
                    ui.event(
                        f"Epoch {s['epoch']} · CER {s['validation'][-1][1]:.2%} · streak {s['streak']}/2"
                    )
                if finished or time.monotonic() - since >= 180 or s["step"] % 200 == 0:
                    p.checkpoint(work, model, opt, s, ui, None, better)
                    pending = False
                    since = time.monotonic()
    except p.Hold as exc:
        if pending and str(exc).startswith(("Time budget", "Stopped safely")):
            p.checkpoint(work, model, opt, s, ui, None)
        raise
    ui.update(state="Complete" if s["passed"] else "Paused")
    ui.event(
        f"{'PASS' if s['passed'] else 'QUALITY_HOLD'} · best step {s['best_step']} · raw CER {s['best']:.2%}"
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ("work", "data", "seed"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--hours", type=int, choices=PLAN, required=True)
    parser.add_argument("--budget-hours", type=float, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    ui = p.Status(a.work)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(ui, "stopping", True))
    ui.update(state="Starting", deadline=time.time() + 3600 * a.budget_hours)
    try:
        train(a.work, a.data, a.seed, a.hours, ui, "cuda" if torch.cuda.is_available() else "cpu")
    except p.Hold as exc:
        ui.update(state="Paused")
        ui.event(str(exc))


if __name__ == "__main__":
    main()
