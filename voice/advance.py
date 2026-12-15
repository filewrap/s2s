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
V3 = "s32-advance-v3"
PILOT25 = "s33-data-pilot"
V3_LR = r.LR / 2
V3_EPOCHS = 8
# Target hours -> maximum epochs, macro CER ceiling. Never relax the original gate.
PLAN = {5: (15, 0.75), **{h: (n, gate) for h, n, gate in p.PLAN if 5 < h <= 300}}
NAMES = {**p.NAMES, 5: "S3.2 Recovery V2"}


def label(hours, recipe):
    return "S3.2 Recovery V3" if hours == 5 and recipe == V3 else NAMES[hours]


def blockers(metrics, hours):
    """Use the actual promotion checks for human-readable hold explanations."""
    if set(metrics) != set(p.GROUPS):
        return ["missing language"]
    limit = PLAN[hours][1]
    mean = sum(m["cer"] for m in metrics.values()) / len(p.GROUPS)
    issues = []
    if not mean <= limit:
        issues.append(f"mean CER {mean:.3%} > {limit:.0%}")
    for lang in p.GROUPS:
        m = metrics[lang]
        for ok, reason in (
            (m["n"] == 32, f"n {m['n']} != 32"),
            (m["cer"] <= limit + 0.10, f"CER {m['cer']:.2%} > {limit + 0.10:.0%}"),
            (m["blank_fraction"] < 0.99, f"blank {m['blank_fraction']:.2%} >= 99%"),
            (m["empty"] <= 3, f"empty {m['empty']}/32 > 3"),
            (0.4 <= m["length_ratio"] <= 1.6, f"length {m['length_ratio']:.2%} outside 40–160%"),
            (m["spaces"] < 0.5, f"spaces {m['spaces']:.2%} >= 50%"),
            (m["symbols"] >= 10, f"chars {m['symbols']} < 10"),
            (math.isfinite(m["loss"]), "nonfinite loss"),
        ):
            if not ok:
                issues.append(f"{lang} {reason}")
    return issues


def eligible(metrics, hours):
    return not blockers(metrics, hours)


def explain(history, hours):
    lines = []
    for step, cer, metrics in history[-2:]:
        reason = ", ".join(blockers(metrics, hours)) or "eligible"
        lines.append(f"step {step} CER {cer:.2%} · {reason}")
    return lines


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
    cap = s.get("epoch_cap", PLAN[hours][0])
    plateau = s["stale"] >= 5 and not passed and s.get("config", {}).get("recipe") != PILOT25
    s["done"] = s["passed"] or s["epoch"] >= cap or plateau
    return better


def load_seed(path, data, hours, recipe=RECIPE):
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
    if recipe == PILOT25:
        if (
            hours != 25
            or cfg.get("recipe") != V3
            or old["step"] != 1015
            or old["best_step"] != 1015
            or old["epoch"] != 7
            or old["passed"]
        ):
            raise p.Hold("SOURCE_MISMATCH · expected V3 best 1015.")
    elif hours == 5 and recipe == V3:
        if (
            cfg.get("recipe") != RECIPE
            or old["epoch"] != 14
            or old["step"] != 2030
            or old["best_step"] != 2030
            or old["passed"]
        ):
            raise p.Hold("SOURCE_MISMATCH · V3 expects V2 best 2030.")
    elif hours == 5:
        if (
            cfg.get("recipe") != r.RECIPE
            or old["epoch"] != r.EPOCHS
            or old["step"] != 2175
            or old["best_step"] != 2175
        ):
            raise p.Hold("SOURCE_MISMATCH · expected recovery best 2175.")
    elif cfg.get("recipe") != recipe or not eligible(old["validation"][-1][2], prev):
        raise p.Hold("SOURCE_MISMATCH · previous best did not qualify.")
    return seed


def train(work, data, path, hours, ui, device, recipe=RECIPE):
    seed = load_seed(path, data, hours, recipe)
    retry = hours == 5 and recipe == V3
    lr = V3_LR if retry else r.LR
    old = seed["state"]
    files = [data / f"{hours}-{part}.jsonl" for part in ("train", "dev")]
    cfg = dict(
        seed["config"],
        recipe=recipe,
        source_sha=p.digest(path),
        manifest=p.digest(files[0]),
        validation=p.digest(files[1]),
    )
    rows, dev = map(p.groups_from, files)
    if {r[1] for r in rows}.intersection(r[1] for r in dev):
        raise p.Hold("DATA_MISMATCH · train/dev overlap.")
    epochs, limit = PLAN[hours]
    if retry:
        epochs = V3_EPOCHS
    torch.manual_seed(312)
    model = p.ASR(cfg["width"], cfg["depth"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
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
            "lr": lr,
            "epoch_cap": epochs,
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
    # AdamW.load_state_dict restores the previous learning rate as well as moments.
    for group in opt.param_groups:
        group["lr"] = s["lr"]
    torch.set_rng_state(start["rng"])
    if device == "cuda" and start["gpu_rng"] is not None:
        torch.cuda.set_rng_state(start["gpu_rng"])
    del saved, start, old, seed
    s["cuda"] = device == "cuda"
    if not s["cuda"]:
        s["micro"] = min(2, s["micro"])
    cap = epochs * math.ceil(len(rows) / p.BATCH)
    ui.update(
        stage=label(hours, recipe),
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
            first_epoch = 35 if retry else (20 if hours == 5 else hours)
            order = p.batches(rows, first_epoch + s["epoch"])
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
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--v3", action="store_true")
    experiment.add_argument("--pilot25", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(2)
    ui = p.Status(a.work)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: setattr(ui, "stopping", True))
    ui.update(state="Starting", deadline=time.time() + 3600 * a.budget_hours)
    try:
        train(
            a.work,
            a.data,
            a.seed,
            a.hours,
            ui,
            "cuda" if torch.cuda.is_available() else "cpu",
            PILOT25 if a.pilot25 else V3 if a.v3 else RECIPE,
        )
    except p.Hold as exc:
        ui.update(state="Paused")
        ui.event(str(exc))


if __name__ == "__main__":
    main()
