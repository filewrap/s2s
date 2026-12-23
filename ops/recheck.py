"""S3.6 entry point. Isolated Drive destination, resumable checks and matched training."""

import argparse
import gc
import json
import math
import os
import time
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ops.cloud import FOLDER, SHEET, Cloud, execute, sha
from ops.lab import Lab, train
from ops.lab_board import Board
from ops.recheck_data import inventory, report, require, source_id
from ops.recheck_votes import render
from voice import benchmark, pipeline, recovery
from voice import quality as q
from voice.corpus import Hold
from voice.lab_model import build
from voice.recheck_asr import listener
from voice.recheck_policy import VERSION, decide, digest, reviewed, sample, verdict


class Isolated(Lab):
    def poll(self, force=False):
        action = super().poll(force)
        if action:
            raise Hold("Use only RUN, PAUSE or STOP for a matched experiment")

    def read(self, name):
        if name == "origin":
            return torch.load(
                self.root / "scale300-best", map_location="cpu", weights_only=True
            )
        return super().read(name)

    def write(self, name, obj, best=False):
        require(name in ("control36", "trial36", "screen36"), "Protected source")
        # Never recycle a Drive ID supplied by an input manifest.
        self.state.setdefault("spares", {}).clear()
        super().write(name, obj, best)


def fetch(lab, key, entry):
    path = lab.root / key
    if not path.exists() or sha(path) != entry["sha"]:
        lab.guard("Restoring " + key)
        lab.drive.get(entry, path)
    return path


def clips(lab, src, rows, skip=()):
    wanted = {r[1]: r for r in rows}
    for i, item in enumerate(src["packs"]):
        if not wanted:
            break
        if i in skip:
            continue
        lab.guard(f"Pack {i + 1}/{len(src['packs'])}")
        path = fetch(lab, str(i), item)
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                h = Path(info.filename).stem
                if h not in wanted or info.filename != f"clips/{h[:2]}/{h}.flac":
                    continue
                r = wanted.pop(h)
                p = lab.data / info.filename
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(z.read(info))
                yield i, r, p, q.pcm(lab.data, r)
        path.unlink()
        yield i, None, None, None
    require(not wanted, "Missing audio in source archive")


def screen(lab, src, rows, cache, identity):
    todo = [r for r in rows if cache[r[1]]["status"] == "REVIEW"]
    progress = (
        lab.read("screen36")
        if lab.has("screen36")
        else {"identity": identity, "done": [], "results": {}}
    )
    require(progress["identity"] == identity, "Screening policy changed")
    results = progress["results"]
    remain = [r for r in todo if r[1] not in results]
    lab.view.update(
        {5: "S3.6 audio checks", 7: len(results), 8: len(todo), 9: len(results)}
    )
    last = time.monotonic()

    def save():
        nonlocal last
        lab.write("screen36", progress)
        lab.view[9] = len(results)
        last = time.monotonic()

    if remain:
        listeners = {}
        try:
            for idx, row, path, audio in clips(lab, src, remain, progress["done"]):
                if row is None:
                    progress["done"].append(idx)
                    continue
                lab.guard("Cross-checking REVIEW audio")
                require(not q.signal_flags(audio), "Unexpected audio defect")

                def hear(k, audio=audio):
                    if k not in listeners:
                        listeners[k] = listener(k, lab.device)
                    return listeners[k](audio)

                w = hear("turbo")
                hi = hear("hi") if row[0] != "en_us" else ""
                en = hear("en") if row[0] != "hi_in" else ""
                v = decide(row, cache[row[1]], w, hi, en)
                results[row[1]] = [v, w["language"], w["confidence"]]
                path.unlink()
                lab.view[7] = len(results)
                if time.monotonic() - last >= 240:
                    save()
        finally:
            if len(results) > lab.view[9]:
                save()
            listeners.clear()
            gc.collect()
            if lab.device == "cuda":
                torch.cuda.empty_cache()
    require(set(results) == {r[1] for r in todo}, "Incomplete recheck")
    decisions = {r[1]: cache[r[1]]["status"] for r in rows}
    decisions.update({k: v[0] for k, v in results.items()})
    summary = {}
    for g in q.LANGS:
        part = [r for r in rows if r[0] == g]
        summary[g] = {
            "counts": dict(Counter(decisions[r[1]] for r in part)),
            "candidate_hours": sum(r[3] for r in part if decisions[r[1]] == "CANDIDATE")
            / q.HOUR,
        }
    lab.state["screening"] = summary
    print(summary, flush=True)
    return decisions


def votes(lab, src, panel):
    lab.view[5] = "S3.6 human review"
    if "panel" not in lab.state:
        for _, row, _, _ in clips(lab, src, [r for r, _ in panel.values()]):
            if row:
                lab.poll()
        path = lab.root / "listen.html"
        render(panel, lab.data, path)
        lab.state["panel"] = {"digest": digest(panel), "entry": lab.drive.put(path)}
        lab.drive.publish(lab.state)
    require(lab.state["panel"]["digest"] == digest(panel), "Panel changed")
    c = lab.drive
    tabs = execute(
        c.sheets.get(spreadsheetId=c.board, fields="sheets(properties(title))")
    )["sheets"]
    if not any(tab["properties"]["title"] == "Votes" for tab in tabs):
        execute(
            c.sheets.batchUpdate(
                spreadsheetId=c.board,
                body={"requests": [{"addSheet": {"properties": {"title": "Votes"}}}]},
            )
        )
        c.cells(
            "Votes!A1",
            [
                ["Reviewer", "Paste each complete JSON response in one cell"],
                ["A"],
                ["B"],
            ],
        )
    values = execute(
        c.sheet.get(
            spreadsheetId=c.board, range="Votes!B2:B3", valueRenderOption="FORMULA"
        )
    ).get("values", [])
    require(
        len(values) == 2
        and all(
            r and isinstance(r[0], str) and r[0].strip().startswith("{") for r in values
        ),
        "REVIEW_PENDING · paste independent answers into Votes B2 and B3",
    )
    forms = [json.loads(r[0]) for r in values]
    require(
        lab.state.setdefault("votes", digest(forms)) == digest(forms),
        "Vote set changed",
    )
    return forms


def matched(lab, src, base, enriched, dev):
    lab.view[5] = "S3.6 restore approved audio"
    for _, row, _, _ in clips(lab, src, enriched + dev):
        if row:
            lab.poll()
    lab.state.setdefault("files", {})["origin"] = src["files"]["scale300-best"]
    steps = math.ceil(len(enriched) / pipeline.BATCH)
    seed = lab.read("origin")
    arch = seed["config"]["architecture"]
    reference = seed["state"]["best_metrics"]
    del seed
    runs = []
    for name, data in [("control36", base), ("trial36", enriched)]:
        result = train(lab, name, data, dev, steps, arch, "origin")
        require(
            result["done"] and result["history"][-1][0] == steps, "Unmatched endpoints"
        )
        runs.append(result["history"][-1][1])
    lab.state["comparison"] = verdict(reference, *runs)
    lab.state["comparison"]["endpoints"] = dict(
        zip(("source", "control", "trial"), [reference, *runs], strict=True)
    )
    lab.drive.publish(lab.state)
    return lab.state["comparison"]["use_for_locked_test"]


def locked(lab, path, excluded):
    lab.view[5] = "S3.6 locked benchmark"
    lab.guard("Checking independent data", force=True)
    if lab.state.get("final"):
        return "ALREADY_EVALUATED"
    samples, negatives = benchmark.load(path, excluded)
    lock = [sha(path / "benchmark.jsonl"), lab.state["files"]["trial36"]["sha"]]
    require(lab.state.setdefault("lock", lock) == lock, "Benchmark locked")
    lab.drive.publish(lab.state)
    lid = q.Listener(lab.device)
    hits = 0
    for r, code in negatives:
        lab.poll()
        hits += lid.batch([(r, q.pcm(path, r))])[0]["language"] == code
    del lid
    record = lab.read("trial36")
    model = build(record["config"]).to(lab.device)
    model.load_state_dict(record["model"])
    metrics = recovery.measure(model, path, samples, lab.device)
    passed = all(0 <= metrics[g]["cer"] <= 0.25 for g in q.LANGS)
    lab.state["final"] = {
        "metrics": metrics,
        "all_at_25": passed,
        "lid_hits": hits,
        "lid_total": len(negatives),
    }
    lab.drive.publish(lab.state)
    lab.validation(record["state"], metrics, "Locked evaluation")
    return "ALL_THREE_AT_25" if passed else "QUALITY_HOLD"


def run(lab, src, path):
    identity = digest([VERSION, source_id(src)])
    require(
        lab.state.setdefault("source", identity) == identity, "Different locked source"
    )
    if lab.state.get("final"):
        return "ALREADY_EVALUATED"
    lab.view[5] = "S3.6 verify source"
    rows, dev, cache = inventory(src, lab.root, lambda k, e: fetch(lab, k, e))
    report(rows, cache)
    decisions = screen(lab, src, rows, cache, identity)
    forms = votes(lab, src, sample(rows, decisions, identity))
    base, enriched = reviewed(rows, decisions, identity, forms)
    lab.view[32] = sum(r[3] for r in enriched) / q.HOUR
    if "comparison" not in lab.state:
        matched(lab, src, base, enriched, dev)
    if not lab.state["comparison"]["use_for_locked_test"]:
        return "QUALITY_HOLD"
    return locked(lab, path, rows + dev)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=10.5)
    parser.add_argument(
        "--benchmark", type=Path, default=Path("/kaggle/input/s2s-benchmark")
    )
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args()
    require(
        0.25 <= args.hours <= 11 and torch.cuda.is_available(),
        "GPU and valid time budget required",
    )
    deadline = time.time() + 3600 * args.hours
    torch.set_num_threads(min(3, os.cpu_count() or 1))
    c = Cloud()
    parent = c.root
    c.root = c.locate("S3-Lab-v1", parent, FOLDER, False)
    source_root = c.root
    src = c.read()
    source_id(src)
    c.root = c.locate("S3-Recheck-v1", parent, FOLDER, True)
    require(source_root != c.root, "Destination must be separate")
    c.board = c.locate("S2S Recheck", c.root, SHEET, True)
    print(
        "Private dashboard https://docs.google.com/spreadsheets/d/"
        + c.board
        + "/edit#gid=353300",
        flush=True,
    )
    print("Review files https://drive.google.com/drive/folders/" + c.root, flush=True)
    board = Board(c)
    c.ensure_state()
    if board.command() != "RUN":
        print("Select RUN in the new Recheck Lab B2 within 10 minutes", flush=True)
        end = min(time.time() + 600, deadline - 240)
        while board.command() != "RUN":
            require(time.time() < end, "Paused")
            time.sleep(10)
    with TemporaryDirectory(dir="/tmp") as tmp:
        state = c.acquire()
        outcome = "Stopped"
        lab = None
        try:
            lab = Isolated(c, state, Path(tmp), board, deadline)
            outcome = run(lab, src, args.benchmark)
        except Hold as e:
            outcome = str(e)
        finally:
            state["notice"] = outcome
            c.publish(state, finish=True)
            if lab:
                lab.view.update(
                    {4: "Complete" if state.get("final") else "Paused", 6: outcome}
                )
                board.report(lab.view)
                board.event(
                    lab.view[5], lab.view.get(10, 0), lab.view.get(7, 0), None, outcome
                )
        print(outcome, flush=True)


if __name__ == "__main__":
    main()
