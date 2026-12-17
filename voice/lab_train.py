"""Isolated scratch comparison and controlled continuation. Epoch order is replayable."""

import math
import time
import hashlib
import json
import torch
from . import pipeline as p, recovery
from .lab_model import build, augment
from .advance import blockers
from .quality import LANGS


def primary(m):
    return (m["hi_in"]["cer"] + m["hinglish"]["cer"]) / 2


def macro(m):
    return sum(m[g]["cer"] for g in LANGS) / 3


def config(name, rows, steps, source, arch, augment_on):
    return dict(
        task="asr",
        symbols=p.SYMBOLS,
        architecture=arch,
        version=2,
        recipe="lab-1",
        width=256,
        depth=9 if arch == "conformer" else 12,
        name=name,
        steps=steps,
        source=source,
        augment=augment_on,
        data=hashlib.sha256(
            json.dumps(rows, separators=(",", ":")).encode()
        ).hexdigest(),
    )


def snapshot(model, opt, cfg, state, device):
    return dict(
        config=cfg,
        model=model.state_dict(),
        optimizer=opt.state_dict(),
        state=state,
        rng=torch.get_rng_state(),
        gpu_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
    )


def restore(blob, cfg, model, opt, device):
    if blob["config"] != cfg:
        raise p.Hold("RUN_MISMATCH · input or recipe changed")
    model.load_state_dict(blob["model"])
    opt.load_state_dict(blob["optimizer"])
    torch.set_rng_state(blob["rng"])
    if device == "cuda" and blob["gpu_rng"] is not None:
        torch.cuda.set_rng_state(blob["gpu_rng"])
    return blob["state"]


def fit(lab, cfg, rows, dev, source=None):
    device = lab.device
    name = cfg["name"]
    torch.manual_seed(2307)
    model = build(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015)
    state = dict(
        step=0,
        epoch=0,
        offset=0,
        micro=8,
        lr_scale=1.0,
        streak=0,
        history=[],
        best=9.0,
        best_step=0,
    )
    if lab.has(name):
        state = restore(lab.read(name), cfg, model, opt, device)
    elif source is not None:
        model.load_state_dict(source["model"])
    lab.begin(name, state, cfg["steps"])
    if state.get("done"):
        return state
    started = time.monotonic()
    samples = 0
    saved_at = started

    def save(best=False):
        nonlocal saved_at
        lab.write(name, snapshot(model, opt, cfg, state, device), best)
        saved_at = time.monotonic()

    def assess(record):
        metrics = recovery.measure(model, lab.data, dev, device)
        if record:
            state["epoch"] += 1
            state["history"].append([state["step"], metrics])
            state["streak"] = 0 if blockers(metrics, 25) else state["streak"] + 1
            better = primary(metrics) < state["best"]
            if better:
                state.update(
                    best=primary(metrics), best_step=state["step"], best_metrics=metrics
                )
            state["done"] = state["step"] >= cfg["steps"]
            save(better)
        lab.validation(state, metrics, "Epoch" if record else "Preview")

    try:
        while state["step"] < cfg["steps"]:
            order = p.batches(rows, state["epoch"])
            while state["offset"] < len(order) and state["step"] < cfg["steps"]:
                action = lab.poll()
                if action == "HALVE_LR":
                    state["lr_scale"] = max(0.125, state["lr_scale"] * 0.5)
                    save()
                if action == "VALIDATE":
                    assess(False)
                if action == "SAVE":
                    save()
                if action == "RESTORE_BEST":
                    if lab.has(name + "-best"):
                        # Resume from that snapshot in a new explicitly selected experiment.
                        save()
                        raise p.Hold(
                            "BEST_AVAILABLE · keep latest intact. Use --fork-best with a new run name."
                        )
                    raise p.Hold("NO_BEST · wait for an epoch")
                if action:
                    lab.ack(action)
                indexes = order[state["offset"]]
                items = [p.feature(lab.data, rows[i]) for i in indexes]
                s = state["step"]
                if cfg["augment"]:
                    items = [
                        augment(v, 40000 + s * 16 + i) for i, v in enumerate(items)
                    ]
                lr = (
                    0.00005
                    if source is not None
                    else 0.00035 * min((s + 1) / 500, math.sqrt(500 / (s + 1)))
                ) * state["lr_scale"]
                for group in opt.param_groups:
                    group["lr"] = lr
                loss = recovery.step(model, opt, items, state, device, lab)
                samples += sum(rows[i][3] for i in indexes)
                state.update(step=s + 1, offset=state["offset"] + 1)
                lab.progress(
                    state,
                    loss,
                    lr,
                    samples / 16000 / max(0.001, time.monotonic() - started),
                )
                if time.monotonic() - saved_at >= 300:
                    save()
            state["offset"] = 0
            assess(True)
    except (p.Hold, KeyboardInterrupt):
        # Recover the last fully completed optimizer step on cooperative pause.
        if state["step"] and not state.get("done"):
            save()
        raise
    return state


def gain(baseline, control, candidate):
    return all(
        primary(candidate) <= primary(ref) - 0.03
        and all(candidate[g]["cer"] <= ref[g]["cer"] for g in LANGS[:2])
        and candidate["en_us"]["cer"] <= ref["en_us"]["cer"] + 0.02
        for ref in (baseline, control)
    )


def winner(results):
    return min(results, key=lambda k: primary(results[k]["best_metrics"]))
