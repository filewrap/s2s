"""Kaggle entry point. All writes scoped to a separate private lab folder and dashboard."""

import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
import uuid

import torch

from ops.advance import PILOT_FOLDER, BackedPool, get_hf
from ops.cloud import Cloud, FOLDER, SHEET, sha
from ops.connection import describe
from ops.snapshots import restore_data
from ops.lab_board import Board
from voice import pipeline as p, recovery, benchmark, quality as q, lab_train as t
from voice.corpus import Hold, sources
from voice.lab_model import build
from voice.s3 import load_model


class Lab:
    def __init__(self, drive, state, root, board, deadline):
        self.drive, self.state, self.root, self.board, self.deadline = (
            drive,
            state,
            root,
            board,
            deadline,
        )
        self.data = root / "data"
        self.data.mkdir()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.view = {
            4: "Running",
            5: "S3.3-A",
            14: torch.cuda.get_device_name() if self.device == "cuda" else "CPU",
            27: uuid.uuid4().hex[:12],
        }
        self.next_poll = self.next_publish = 0
        self.last_command = None
        self.training = False
        self.start = time.monotonic()

    def event(self, message):
        print(message, flush=True)
        self.view[6] = message

    def ack(self, cmd):
        self.last_command = cmd
        self.view[26] = cmd + " done · select RUN to re-arm"
        self.board.event(
            self.view[5], self.view.get(10, 0), self.view.get(7, 0), None, cmd
        )
        self.board.report(self.view)

    def poll(self, force=False):
        now = time.time()
        if now >= self.deadline - 240:
            raise Hold("TIME · rerun the same cell")
        if now < self.next_poll and not force:
            return None
        self.next_poll = now + 15
        if now >= self.next_publish:
            self.drive.publish(self.state)
            self.next_publish = now + 180
        cmd = self.board.command()
        if cmd in ("PAUSE", "STOP"):
            raise Hold(cmd + " · select RUN and rerun the cell")
        if cmd == "RUN":
            self.last_command = None
        self.view[28] = round(shutil.disk_usage(self.root).free / 1e9, 1)
        if self.view[28] < 2:
            raise Hold("DISK · less than 2 GB available")
        if self.device == "cuda":
            try:
                self.view[15] = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                        "--format=csv,noheader",
                    ],
                    timeout=3,
                    text=True,
                ).splitlines()[0]
            except (OSError, subprocess.SubprocessError, IndexError):
                pass
        self.board.report(self.view)
        print(
            self.view[5],
            self.view.get(7, 0),
            "/",
            self.view.get(8, "—"),
            self.view.get(6, ""),
            flush=True,
        )
        if cmd != "RUN" and cmd != self.last_command:
            if not self.training:
                raise Hold("Select RUN for preparation or evaluation")
            return cmd

    def guard(self, msg, totals=None, force=False):
        self.view[6] = msg
        self.poll(force)

    def begin(self, name, state, total):
        self.training = True
        self.start = time.monotonic()
        self.initial = state["step"]
        for i in [*range(9, 14), *range(16, 23), 30, 31]:
            self.view.pop(i, None)
        self.view.update(
            {
                5: name,
                6: "Training",
                7: state["step"],
                8: total,
                9: state["step"],
                10: state["epoch"],
                30: state["best_step"],
            }
        )
        self.next_poll = 0

    def progress(self, state, loss, lr, speed):
        n = state["step"]
        self.view.update(
            {
                6: "Training",
                7: n,
                10: state["epoch"] + 1,
                11: round(loss, 5),
                12: lr,
                13: round(speed, 1),
                31: round(
                    (time.monotonic() - self.start)
                    * (self.view[8] - n)
                    / max(1, n - self.initial)
                    / 60,
                    1,
                ),
            }
        )

    def validation(self, state, m, event):
        vals = [m[k] for k in q.LANGS]
        for i, v in enumerate(vals):
            self.view[16 + i] = f"{v['cer']:.2%}"
            self.view[19 + i] = f"{v['wer']:.2%}"
        self.view[22] = " / ".join(f"{v['blank_fraction']:.1%}" for v in vals)
        self.view[30] = state["best_step"]
        self.event(f"{event} · step {state['step']} · raw CER {t.macro(m):.2%}")
        self.board.event(self.view[5], state["epoch"], state["step"], m, event)
        self.board.report(self.view)

    def has(self, name):
        return name in self.state.get("files", {})

    def read(self, name):
        entry = self.state["files"][name]
        path = self.root / (name + ".pt")
        if not path.exists() or sha(path) != entry["sha"]:
            self.drive.get(entry, path)
        return torch.load(path, weights_only=True, map_location="cpu")

    def write(self, name, obj, best=False):
        # Never overwrite the active latest, previous or best during upload.
        files = self.state.setdefault("files", {})
        path = self.root / (name + ".pt")
        tmp = path.with_suffix(".part")
        torch.save(obj, tmp)
        tmp.replace(path)
        spare = self.state.setdefault("spares", {}).get(name)
        self.drive.publish(self.state)
        active = {v["id"] for v in files.values()}
        uploaded = self.drive.put(path, spare if spare not in active else None)
        prev = name + "-previous"
        recycle = files.get(prev)
        if name in files:
            files[prev] = files[name]
        files[name] = uploaded
        if best:
            files[name + "-best"] = uploaded
        self.state["spares"][name] = (
            recycle["id"] if recycle and recycle not in files.values() else None
        )
        self.drive.publish(self.state)
        if "state" in obj:
            self.view[9] = obj["state"]["step"]


def audit(lab, rows, dev, name):
    signature = hashlib.sha256(
        json.dumps([rows, dev, "whisper-small-2"]).encode()
    ).hexdigest()
    key = "audit-" + name
    data = lab.read(key) if lab.has(key) else dict(signature=signature, cache={})
    if data["signature"] != signature:
        raise Hold("AUDIT_MISMATCH")
    cache = data["cache"]
    lab.view.update(
        {
            5: "S3.3-B · " + name,
            6: "Language and alignment screening",
            7: len(cache),
            8: len(rows) + len(dev),
        }
    )
    last = time.monotonic()

    def tick(n, total):
        nonlocal last
        lab.view[7] = n
        if time.time() >= lab.next_poll or n == total:
            counts = q.Counter(v["status"] for v in cache.values())
            lab.view.update(
                {23: counts["PASS"], 24: counts["REVIEW"], 25: counts["REJECT"]}
            )
        lab.poll()
        if time.monotonic() - last > 240:
            lab.write(key, data)
            last = time.monotonic()

    if name != "pilot" and not cache and lab.has("audit-pilot"):
        # Reuse inference only for byte-identical pilot records; recompute new rows.
        old = lab.read("audit-pilot")["cache"]
        pilot = p.groups_from(lab.data / "25-train.jsonl") + dev
        keys = {tuple(r) for r in pilot}
        cache.update(
            {r[1]: old[r[1]] for r in rows + dev if tuple(r) in keys and r[1] in old}
        )
    if len(cache) != len(rows) + len(dev):
        lab.guard("Loading multilingual audio screener", force=True)
        listener = q.Listener(lab.device)
        try:
            q.screen(lab.data, rows, dev, listener, cache, tick)
        except (Hold, KeyboardInterrupt):
            lab.write(key, data)
            raise
        del listener
        if lab.device == "cuda":
            torch.cuda.empty_cache()
        lab.write(key, data)
    clean = [r for r in rows if cache[r[1]]["status"] == "PASS"]
    lab.view[32] = round(sum(r[3] for r in clean) / q.HOUR, 3)
    counts = q.Counter(v["status"] for v in cache.values())
    lab.view.update({23: counts["PASS"], 24: counts["REVIEW"], 25: counts["REJECT"]})
    lab.state.setdefault("audit", {})[name] = dict(
        counts=counts,
        dev_review=sum(cache[r[1]]["status"] != "PASS" for r in dev),
        accepted_hours={
            g: sum(r[3] for r in clean if r[0] == g) / q.HOUR for g in q.LANGS
        },
    )
    lab.drive.publish(lab.state)
    print("Audit", lab.state["audit"][name], flush=True)
    return clean


def expand(lab, hours):
    # Only extend the isolated SQLite copy. Keep original 25h manifests byte-identical.
    lab.training = False
    lab.view[5] = f"S3.4 · {hours}h intake"
    targets = {50: (30, 15, 5), 100: (60, 30, 10)}[hours]
    pool = BackedPool(lab.data, lab)
    rows = []
    with closing(pool.db):
        for g, h in zip(q.LANGS, targets):
            for key, item in sources(g):
                if pool.totals().get(g, 0) >= h:
                    break
                if item.get("gated"):
                    get_hf()
                pool.ingest(g, key, item, lab.guard)
            n = 0
            for row in pool.db.execute(
                "SELECT lang,sha,label,samples,source,speaker FROM clips WHERE lang=? AND part='train' ORDER BY id",
                (g,),
            ):
                rows.append(list(row))
                n += row[3]
                if n >= h * q.HOUR:
                    break
            if n < h * q.HOUR:
                raise Hold(f"DATA_SHORT · {g} {n / q.HOUR:.2f} of {h} h available")
    return rows


def verified_source(lab):
    path = lab.root / "held.pt"
    lab.drive.get(lab.state["held"], path)
    if sha(path) != q.HELD:
        raise Hold("HELD_MISMATCH")
    train, dev = [lab.data / ("25-" + x + ".jsonl") for x in ["train", "dev"]]
    if sha(train) != q.TRAIN or sha(dev) != q.DEV:
        raise Hold("MANIFEST_MISMATCH")
    model, record = load_model(path, lab.device)
    rows, dev = map(p.groups_from, (train, dev))
    for r in dev:
        q.pcm(lab.data, r)
    m = recovery.measure(model, lab.data, dev, lab.device)
    if record["state"]["step"] != 10944 or abs(t.macro(m) - 0.7187786) > 0.005:
        raise Hold("BASELINE_MISMATCH · stop before training")
    lab.validation(record["state"], m, "Held reproduction")
    return rows, dev, m, record


def train(lab, name, rows, dev, steps, arch, seed=None, augment=True):
    source = (
        q.HELD if seed == "held" else lab.state["files"][seed]["sha"] if seed else None
    )
    cfg = t.config(name, rows, steps, source, arch, augment)
    blob = (
        lab.read(seed)
        if seed and seed != "held"
        else torch.load(lab.root / "held.pt", map_location="cpu", weights_only=True)
        if seed
        else None
    )
    result = t.fit(lab, cfg, rows, dev, blob)
    lab.training = False
    lab.state.setdefault("results", {})[name] = result
    lab.drive.publish(lab.state)
    return result


def independent(lab, chosen, excluded, path):
    lab.view[5] = "S3.5 · locked test"
    lab.guard("Checking benchmark", force=True)
    if lab.state.get("final"):
        return lab.state["final"]["outcome"]
    samples, negatives = benchmark.load(path, excluded)
    digest = sha(path / "benchmark.jsonl")
    entry = lab.state["files"][chosen + "-best"]
    lock = [digest, entry["sha"]]
    if lab.state.setdefault("test_lock", lock) != lock:
        raise Hold("TEST_LOCKED")
    lab.drive.publish(lab.state)
    listener = q.Listener(lab.device)
    hits = 0
    for r, code in negatives:
        lab.poll()
        hits += listener.batch([(r, q.pcm(path, r))])[0]["language"] == code
    del listener
    best = lab.read(chosen + "-best")
    model = build(best["config"]).to(lab.device)
    model.load_state_dict(best["model"])
    metrics = recovery.measure(model, path, samples, lab.device)
    outcome = benchmark.result(metrics)
    lab.state["final"] = dict(
        outcome=outcome,
        metrics=metrics,
        lid_hits=hits,
        lid_total=len(negatives),
        candidate=chosen,
        lock=lock,
    )
    lab.drive.publish(lab.state)
    lab.validation(best["state"], metrics, outcome)
    return outcome


def campaign(lab, args):
    if lab.state.get("final"):
        print(lab.state["final"]["outcome"])
        return lab.state["final"]["outcome"]
    lab.guard("Restoring verified private pilot", force=True)
    restore_data(
        lab.data,
        lab.drive,
        lab.state,
        on_pack=lambda i, _: lab.guard(f"Restore pack {i + 1}", force=True),
    )
    train_rows, dev, base, record = verified_source(lab)
    flags = q.index_rows(train_rows, dev)
    print("Labels", q.summary(train_rows, flags), flush=True)
    if args.labels:
        return "LABEL_AUDIT_COMPLETE"
    if (args.fork_best or args.run) and lab.device != "cuda":
        raise Hold("GPU_REQUIRED · use a GPU runtime")
    if args.fork_best:
        seed = args.fork_best + "-best"
        if not lab.has(seed):
            raise Hold("BEST_MISSING")
        cfg = lab.read(seed)["config"]
        choices = {"control": [r for r in train_rows if not flags[r[1]]]}
        if args.fork_best != "control":
            raw = (
                expand(lab, int(args.fork_best[5:]))
                if args.fork_best.startswith("scale")
                else train_rows
            )
            choices[args.fork_best] = audit(
                lab, raw, dev, "pilot" if raw is train_rows else args.fork_best[5:]
            )
        result = train(
            lab,
            "fork-" + args.fork_best,
            choices[args.fork_best],
            dev,
            912,
            cfg["architecture"],
            seed,
        )
        return f"FORK_REVIEW · {result['best']:.2%} primary CER"
    clean = audit(lab, train_rows, dev, "pilot")
    if args.audit:
        return "AUDIT_COMPLETE · no updates to model weights"
    control = [r for r in train_rows if not flags[r[1]]]
    a = train(lab, "control", control, dev, 2736, "transformer", "held", False)
    if any(sum(r[3] for r in clean if r[0] == g) < 0.5 * q.HOUR for g in q.LANGS):
        raise Hold(
            "COVERAGE_HOLD · fewer than 30 min accepted in a group. Inspect private review queue."
        )
    b = train(lab, "filtered", clean, dev, 2736, "transformer", "held", False)
    lab.state["filter_gain"] = t.gain(base, a["best_metrics"], b["best_metrics"])
    print("Filter gain >=3pp vs both:", lab.state["filter_gain"])
    if args.until == "compare":
        return "COMPARISON_COMPLETE"
    steps = 12 * math.ceil(len(clean) / 16)
    results = {
        arch: train(lab, arch, clean, dev, steps, arch)
        for arch in ("transformer", "conformer")
    }
    results["filtered"] = b
    chosen = t.winner(results)
    print("Best clean arm", chosen, results[chosen]["best"], flush=True)
    excluded = train_rows + dev
    for hours in (50, 100):
        if int(args.until) < hours:
            break
        current = results[chosen]
        if (
            current["best"] >= t.primary(base)
            or current["best_metrics"]["en_us"]["cer"] > base["en_us"]["cer"] + 0.02
        ):
            return "QUALITY_HOLD · no better clean candidate with stable English"
        larger = expand(lab, hours)
        expanded = audit(lab, larger, dev, str(hours))
        excluded += larger
        if sum(r[3] for r in expanded) < 1.1 * sum(r[3] for r in clean):
            raise Hold("DATA_SHORT · accepted hours grew by less than 10%")
        source = chosen + "-best"
        arch = lab.read(source)["config"]["architecture"]
        name = "scale" + str(hours)
        results[name] = train(
            lab, name, expanded, dev, 8 * math.ceil(len(expanded) / 16), arch, source
        )
        if results[name]["best"] >= current["best"]:
            return "QUALITY_HOLD · expanded model did not improve"
        chosen = name
        clean = expanded
    if args.until != "100":
        return "RESEARCH_COMPLETE · no promotion"
    best = results[chosen]
    idx = next(i for i, (s, m) in enumerate(best["history"]) if s == best["best_step"])
    if idx == 0 or any(
        t.blockers(m, 100) for _, m in best["history"][idx - 1 : idx + 1]
    ):
        return "QUALITY_HOLD · two qualifying validation epochs required at best"
    return independent(lab, chosen, excluded, args.benchmark)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=10.5)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--labels", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument(
        "--fork-best",
        choices=[
            "control",
            "filtered",
            "transformer",
            "conformer",
            "scale50",
            "scale100",
        ],
    )
    parser.add_argument(
        "--until", choices=["compare", "25", "50", "100"], default="100"
    )
    parser.add_argument(
        "--benchmark", type=Path, default=Path("/kaggle/input/s2s-benchmark")
    )
    args = parser.parse_args()
    if not 0.25 <= args.hours <= 11:
        parser.error("Use 0.25–11 hours")
    deadline = time.time() + args.hours * 3600
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    drive = Cloud()
    parent = drive.root
    drive.root = drive.locate(PILOT_FOLDER, parent, FOLDER, False)
    pilot = drive.read()
    best = pilot["weights"]["25-best.pt"]
    if (
        pilot.get("expires", 0) > time.time()
        or best["sha"] != q.HELD
        or len(pilot["packs"]) != 8
    ):
        raise Hold("HELD_MISMATCH · busy or unexpected archive")
    drive.root = drive.locate("S3-Lab-v1", parent, FOLDER, True)
    drive.board = drive.locate("S2S Lab", drive.root, SHEET, True)
    print(
        "NEW PRIVATE DASHBOARD · https://docs.google.com/spreadsheets/d/"
        + drive.board
        + "/edit#gid=353300",
        flush=True,
    )
    board = Board(drive)
    drive.ensure_state()
    if board.command() != "RUN":
        print(
            "Waiting up to 10 min · select RUN in Lab B2. Do not edit archived Sheet1.",
            flush=True,
        )
        end = min(deadline - 240, time.time() + 600)
        while board.command() != "RUN":
            if time.time() > end:
                raise Hold("Paused · select RUN and rerun the same cell")
            time.sleep(10)
    with TemporaryDirectory(prefix="s2s-private-", dir="/tmp") as temp:
        state = drive.acquire()
        lab = None
        outcome = "Stopped"
        try:
            if "held" not in state:
                state.update(held=best, packs=list(pilot["packs"]), hours=25)
            if state["held"]["sha"] != q.HELD or state["packs"][:8] != pilot["packs"]:
                raise Hold("SOURCE_MISMATCH")
            lab = Lab(drive, state, Path(temp), board, deadline)
            outcome = campaign(lab, args)
            print(outcome, flush=True)
        except Hold as exc:
            outcome = str(exc)
            raise
        except BaseException as exc:
            outcome = "Stopped · " + type(exc).__name__
            raise
        finally:
            state["notice"] = outcome
            drive.publish(state, finish=True)
            if lab:
                lab.view.update(
                    {
                        4: "Complete"
                        if outcome == "TARGET_MET" or "_COMPLETE" in outcome
                        else "Paused",
                        6: outcome,
                    }
                )
                board.report(lab.view)
                board.event(
                    lab.view[5], lab.view.get(10, 0), lab.view.get(7, 0), None, outcome
                )


if __name__ == "__main__":
    try:
        main()
    except Hold as e:
        print("S2S HOLD ·", str(e), flush=True)
    except Exception as e:
        raise SystemExit(describe(e, "S3_LAB")) from None
