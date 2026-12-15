"""One Kaggle invocation per session. Continue only verified, eligible ASR stages."""

import argparse
import io
import math
import os
import shutil
import sys
import time
import zipfile
from contextlib import closing, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ops.cloud import FOLDER, Cloud, sha
from ops.connection import LABELS, describe
from ops.decode_check import BASE, evaluate, mean, predict
from ops.kaggle import supervise
from ops.recovery import NAME
from ops.snapshots import SAFE, restore_data, restore_weights, upload_weights
from voice import pipeline as p
from voice import recovery as r
from voice.advance import (
    PILOT25,
    PLAN,
    RECIPE,
    V3,
    V3_EPOCHS,
    V3_LR,
    eligible,
    explain,
    label,
    load_seed,
)
from voice.corpus import Hold, Pool, check_disk
from voice.s3 import load_model

FOLDER_NAME = "S3-Advance-v2"
V3_FOLDER = "S3-Advance-v3"
PILOT_FOLDER = "S3.3-Data-Pilot"


def origin(drive):
    parent = drive.root
    base = drive.read()
    drive.root = drive.locate(NAME, parent, FOLDER, False)
    prev = drive.read()
    drive.root = parent
    if any(s.get("expires", 0) > time.time() for s in (base, prev)):
        raise Hold("BUSY · original or recovery run is active.")
    source = base.get("weights", {}).get("5-latest.pt", {})
    best = prev.get("weights", {}).get("5-best.pt", {})
    result = prev.get("result", {})
    if not (
        base.get("hours") == 5
        and base.get("packs")
        and source.get("sha")
        and source["sha"] == prev.get("source")
        and source.get("step") == 725
        and prev.get("recipe") == r.RECIPE
        and result.get("outcome") == "REVIEW"
        and prev.get("step")
        == result.get("step")
        == result.get("best_step")
        == best.get("step")
        == 2175
    ):
        raise Hold("SOURCE_MISMATCH · expected verified recovery 2175 from step 725.")
    return base, best, source["sha"]


def v2_source(drive, v1):
    parent = drive.root
    drive.root = drive.locate(FOLDER_NAME, parent, FOLDER, False)
    try:
        s = drive.read()
    finally:
        drive.root = parent
    if s.get("expires", 0) > time.time():
        raise Hold("BUSY · V2 still has an active lease.")
    result = s.get("results", {}).get("5", {})
    best = s.get("weights", {}).get("5-best.pt", {})
    last = s.get("weights", {}).get("5-latest.pt", {})
    if not (
        s.get("recipe") == RECIPE
        and s.get("source") == v1["sha"]
        and s.get("hours") == s.get("prepared") == 5
        and result.get("outcome") == "QUALITY_HOLD"
        and s.get("step") == result.get("step") == last.get("step") == 2175
        and result.get("best_step") == best.get("step") == 2030
        and best.get("sha")
        and last.get("sha")
        and best["sha"] != last["sha"]
    ):
        raise Hold("SOURCE_MISMATCH · expected V2 QUALITY_HOLD, best 2030 / latest 2175.")
    return best, last


def v3_source(drive, v2):
    parent = drive.root
    drive.root = drive.locate(V3_FOLDER, parent, FOLDER, False)
    try:
        saved = drive.read()
    finally:
        drive.root = parent
    if saved.get("expires", 0) > time.time():
        raise Hold("BUSY · V3 still has an active lease.")
    result = saved.get("results", {}).get("5", {})
    best = saved.get("weights", {}).get("5-best.pt", {})
    if not (
        saved.get("recipe") == V3
        and saved.get("source") == v2["sha"]
        and saved.get("hours") == saved.get("prepared") == 5
        and result.get("outcome") == "QUALITY_HOLD"
        and result.get("step") == saved.get("step") == 1160
        and result.get("best_step") == best.get("step") == 1015
        and best.get("sha")
    ):
        raise Hold("SOURCE_MISMATCH · expected held V3 latest 1160 / best 1015.")
    return best


def diagnose_v2(drive, item, path, seed, v1_sha):
    """Read the end of the held run. A historical validation cannot count towards V3."""
    drive.get(item, path)
    last = torch.load(path, map_location="cpu", weights_only=True)
    s = last["state"]
    best = seed["state"]
    history = s["validation"]
    if not (
        last["config"] == seed["config"]
        and last["config"]["source_sha"] == v1_sha
        and s["step"] == 2175
        and s["best_step"] == best["step"] == 2030
        and s["hours"] == 5
        and s["epoch"] == 15
        and s["offset"] == 0
        and s["done"]
        and not s["passed"]
        and len(history) == 15
        and best["validation"] == history[:-1]
        and [n for n, _, _ in history[-2:]] == [2030, 2175]
    ):
        raise Hold("SOURCE_MISMATCH · V2 history or lineage differs.")
    for _, cer, metrics in history[-2:]:
        if (
            set(metrics) != set(p.GROUPS)
            or any(m["n"] != 32 or not math.isfinite(m["loss"]) for m in metrics.values())
            or not math.isclose(cer, mean(metrics))
        ):
            raise Hold("DATA_MISMATCH · V2 validation is incomplete.")
    reasons = explain(history, 5)
    print("V2 checks · two consecutive eligible epochs required", *reasons, sep="\n", flush=True)
    if all(eligible(m, 5) for _, _, m in history[-2:]):
        raise Hold("SYNC · both V2 checks passed despite hold. Inspect state.")
    _, cer, metrics = history[-2]
    if cer > PLAN[5][1] or any(
        m["cer"] > 0.85
        or m["empty"] >= 16
        or m["length_ratio"] < 0.2
        or m["blank_fraction"] >= 0.99
        for m in metrics.values()
    ):
        raise Hold("QUALITY_HOLD · best outside the V3 trial range. No training.")
    return reasons


def report(drive, state, phase, message, **extra):
    print(label(state["hours"], state.get("recipe")), phase, "·", message, flush=True)
    drive.report(
        dict(
            stage=label(state["hours"], state.get("recipe")), state=phase, message=message, **extra
        ),
        state.get("step", 0),
    )


class Session:
    def __init__(self, drive, state, deadline):
        self.drive, self.state, self.deadline = drive, state, deadline
        self.tick = 0

    def guard(self, msg, totals=None, force=False):
        now = time.time()
        if now >= self.deadline - 180:
            raise Hold("TIME · rerun the same cell in a fresh session.")
        if not force and now < self.tick:
            return
        if self.drive.command() != "RUN":
            raise Hold("PAUSE · set B2 to RUN and rerun the same cell.")
        self.drive.publish(self.state)
        if totals:
            msg += " · pool h " + "/".join(f"{totals.get(g, 0):.1f}" for g in p.GROUPS)
        report(self.drive, self.state, "Preparing", msg)
        self.tick = now + 30


class BackedPool(Pool):
    """Append only new audio. A published pack group ends with a new committed SQLite image."""

    def __init__(self, root, session):
        super().__init__(root)
        self.session = session

    def save(self, names, final=False):
        state, drive = self.session.state, self.session.drive
        parts = []
        files = iter(names)
        more = True
        with TemporaryDirectory(dir=self.root) as tmp:
            while more:
                path = Path(tmp) / f"delta-{len(state['packs']) + len(parts):04}.zip"
                with zipfile.ZipFile(path, "w") as z:
                    for name in files:
                        if not SAFE.fullmatch(name):
                            raise Hold("DATA_MISMATCH · unexpected pack member.")
                        z.write(self.root / name, name)
                        if z.fp.tell() >= 384 * 1024**2:
                            break
                    else:
                        more = False
                if path.stat().st_size > 22:
                    self.session.guard("Backing up " + path.name, force=True)
                    parts.append(drive.put(path))
                path.unlink()
        state["packs"].extend(parts)
        if final:
            state["prepared"] = state["hours"]
        drive.publish(state)

    def ingest(self, group, key, item, notify):
        if self.db.execute("SELECT 1 FROM done WHERE name=?", (key,)).fetchone():
            return
        before = self.db.execute("SELECT coalesce(max(id),0) FROM clips").fetchone()[0]
        super().ingest(group, key, item, notify)
        if item.get("gated"):
            # This directory belongs to the disposable session, never the user's shared Hub cache.
            cache = self.cache / "hub"
            if cache.is_dir():
                shutil.rmtree(cache)
        audio = [
            f"clips/{h[:2]}/{h}.flac"
            for (h,) in self.db.execute("SELECT sha FROM clips WHERE id>? ORDER BY id", (before,))
        ]
        self.save([*audio, "pool.sqlite"])

    def prepare(self, hours):
        if self.session.state["prepared"] == hours:
            return
        paths = self.stage(hours, self.session.guard)
        if sha(paths[1]) != sha(self.root / "5-dev.jsonl"):
            raise Hold("DATA_MISMATCH · validation set changed.")
        self.save([path.name for path in paths], final=True)


def probe(pool, seed, device):
    # Never use this sample to select weights or decoder parameters.
    ignored = {r[1] for r in p.groups_from(pool.root / "5-dev.jsonl")}
    rows = []
    for g in p.GROUPS:
        records = pool.db.execute(
            "SELECT lang,sha,label,samples FROM clips WHERE part='dev' AND lang=? ORDER BY id", (g,)
        )
        extra = [x for x in records if x[1] not in ignored][:12]
        if not extra:
            return "No extra dev clips for all groups · probe skipped"
        rows.extend(extra)
    model, _ = load_model(seed, device)
    data = predict(model.eval(), pool.root, rows, device)
    return (
        f"Extra dev n={len(rows)} · raw CER {mean(evaluate(data, BASE)):.2%} · "
        f"blank -1 CER {mean(evaluate(data, (1.0, 0.0))):.2%} · diagnostic only"
    )


def get_hf():
    if os.environ.get("HF_TOKEN", "").strip():
        return
    try:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret("HF_TOKEN")
        if not value or not value.strip():
            raise ValueError
        os.environ["HF_TOKEN"] = value.strip()
    except Exception:  # noqa: BLE001 - keep secret provider errors private
        raise Hold(
            "HF_TOKEN · enable a read token with approved dataset access, then rerun."
        ) from None


def verify(work, drive, state, seed):
    h = state["hours"]
    upload_weights(work, drive, state)
    remote = drive.read()
    if remote.get("owner") != state["owner"] or remote.get("step") != state.get("step"):
        raise Hold("SYNC · could not verify Drive state.")
    if not remote.get("step"):
        return None

    def check(name):
        path = work / "weights" / f"{h}-{name}.pt"
        item = remote["weights"][path.name]
        if sha(path) != item["sha"]:
            raise Hold("SYNC · checkpoint hash mismatch.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        s, cfg = saved["state"], saved["config"]
        if (
            s["step"] != item["step"]
            or s["hours"] != h
            or cfg["recipe"] != state.get("recipe", RECIPE)
            or cfg["source_sha"] != sha(seed)
        ):
            raise Hold("SYNC · invalid checkpoint lineage.")
        return s

    latest = check("latest")
    if latest["step"] != remote["step"]:
        raise Hold("SYNC · latest step differs.")
    print("Drive verified ·", label(h, state.get("recipe")), "· step", latest["step"], flush=True)
    if not latest["done"]:
        return None
    best = check("best")
    metrics = best["validation"][-1][2]
    if latest["best_step"] != best["step"] or best["step"] != best["validation"][-1][0]:
        raise Hold("SYNC · best step differs.")
    if latest["passed"] and (
        not eligible(metrics, h)
        or len(latest["validation"]) < 2
        or not all(eligible(m, h) for _, _, m in latest["validation"][-2:])
    ):
        raise Hold("SYNC · validation history does not confirm pass.")
    print(r.describe(metrics), flush=True)
    return {
        "recipe": state.get("recipe", RECIPE),
        "checks": explain(latest["validation"], h),
        "outcome": "PASS" if latest["passed"] else "QUALITY_HOLD",
        "step": latest["step"],
        "best_step": best["step"],
        "cer": best["validation"][-1][1],
        "metrics": metrics,
    }


def summary(h, result):
    return f"{label(h, result.get('recipe'))} {result['outcome']} · verified {result['step']} · best {result['best_step']} · raw CER {result['cer']:.2%}"


def run(root, session, until, recovery, source, latest_v2=None):
    state, drive = session.state, session.drive
    recipe = state.get("recipe", RECIPE)
    data = root / "data"
    data.mkdir()

    def restoring(i, item):
        check_disk(root, 3 + 2 * item.get("size", 0) / 1e9)
        session.guard(f"Restoring pack {i + 1}/{len(state['packs'])}")

    restore_data(data, drive, state, on_pack=restoring)
    if state.get("step"):
        current = state.get("weights", {}).get(f"{state['hours']}-latest.pt", {})
        if current.get("step") != state["step"]:
            raise Hold("SYNC · missing current stage checkpoint, refusing to reset.")
    restore_weights(root, drive, state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for index, h in enumerate(PLAN):
        if recipe == PILOT25 and h < 25:
            continue
        if h > until:
            break
        if str(h) in state["results"]:
            result = state["results"][str(h)]
            if result["outcome"] != "PASS":
                raise Hold(summary(h, result))
            continue
        if h != state["hours"]:
            if h < state["hours"]:
                raise Hold("SOURCE_MISMATCH · incomplete earlier stage.")
            state.update(hours=h, step=0)
        session.guard("Checking stage inputs", force=True)
        if h == 5:
            seed = root / "seed.pt"
            drive.get(recovery, seed)
            record = load_seed(seed, data, 5, recipe)
            if record["config"]["source_sha"] != source:
                raise Hold("SOURCE_MISMATCH · wrong original.")
            if recipe == V3:
                checks = diagnose_v2(drive, latest_v2, root / "held.pt", record, source)
                state["v2_checks"] = checks
                print(
                    f"V3 · seed 2030 · LR {V3_LR:g} · max {V3_EPOCHS} epochs · fresh streak 0/2",
                    flush=True,
                )
            del record
        elif recipe == PILOT25:
            seed = root / "seed.pt"
            drive.get(recovery, seed)
            record = load_seed(seed, data, 25, recipe)
            if record["config"].get("source_sha") != source:
                raise Hold("SOURCE_MISMATCH · V3 seed does not match V2.")
            cfg = record["config"]
            count = sum(w.numel() for w in record["model"].values())
            print(
                f"25 h pilot · V3 best 1015 · width {cfg['width']} · depth {cfg['depth']} · {count:,} parameters",
                flush=True,
            )
            del record
            if state["prepared"] != h:
                get_hf()
        else:
            seed = root / "weights" / f"{list(PLAN)[index - 1]}-best.pt"
            if sha(seed) != state["weights"][seed.name]["sha"]:
                raise Hold("SOURCE_MISMATCH · seed hash mismatch.")
            if state["prepared"] != h:
                get_hf()
        pool = BackedPool(data, session)
        with closing(pool.db):
            if h == 5 and "probe" not in state:
                state["probe"] = probe(pool, seed, device)
                print(state["probe"], flush=True)
                drive.publish(state)
            pool.prepare(h)
        session.guard("Data verified · starting worker", force=True)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (*LABELS, "HF_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY")
        }
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "voice.advance",
            "--work",
            str(root),
            "--data",
            str(data),
            "--seed",
            str(seed),
            "--hours",
            str(h),
            "--budget-hours",
            "0",
        ]
        if recipe == V3:
            cmd.append("--v3")
        if recipe == PILOT25:
            cmd.append("--pilot25")
        d = supervise(root, cmd, (session.deadline - time.time()) / 3600, env, drive, state)
        result = verify(root, drive, state, seed)
        if not result:
            state["notice"] = d.get("message") or "WORKER_STOPPED"
            reason = d.get("message", "")
            if reason.startswith(("Time budget", "Stopped safely")) or drive.command() != "RUN":
                state["notice"] = "TIME / PAUSE · set B2 to RUN and repeat the cell."
                d.update(
                    stage=label(h, state.get("recipe")), state="Paused", message=state["notice"]
                )
                drive.report(d, state["step"])
                print(state["notice"], flush=True)
                return
            if d.get("state") == "Paused":
                raise Hold(reason)
            raise Hold("WORKER_STOPPED · inspect the session before restarting.")
        state["results"][str(h)] = result
        drive.publish(state)
        done = result["outcome"] == "PASS"
        msg = summary(h, result)
        print(msg, *result["checks"], sep="\n", flush=True)
        if not done:
            msg += " · " + " | ".join(result["checks"])
        d.update(
            state="Complete" if done else "Paused",
            message=msg,
            valid=[[result["best_step"], result["cer"], result["metrics"]]],
        )
        drive.report(d, result["step"])
        if not done:
            print("Do not repeat or scale. Both source runs preserved.", flush=True)
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=10)
    parser.add_argument("--until", type=int, choices=PLAN, default=300)
    parser.add_argument("--status", action="store_true")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--pilot25", action="store_true")
    experiment.add_argument(
        "--v3", action="store_true", help="Separate short trial from held V2 best 2030"
    )
    parser.add_argument(
        "--require-cuda", action="store_true", help="Stop before restore if CUDA is unavailable"
    )
    a = parser.parse_args()
    recipe = PILOT25 if a.pilot25 else V3 if a.v3 else RECIPE
    if a.pilot25:
        a.until = 25
    if not a.status and (a.require_cuda or a.pilot25) and not torch.cuda.is_available():
        raise SystemExit("CUDA_REQUIRED · no training started. Check accelerator and quota.")
    latest_v2 = None
    if not 0.1 <= a.hours <= 11:
        parser.error("Use 0.1–11 session hours.")
    deadline = time.time() + a.hours * 3600
    print("Checking private Drive · original + recovery read only", flush=True)
    with redirect_stdout(io.StringIO()):
        drive = Cloud(setup=False)
    try:
        base, recovery, source = origin(drive)
        if a.v3 or a.pilot25:
            source = recovery["sha"]
            recovery, latest_v2 = v2_source(drive, recovery)
        if a.pilot25:
            source = recovery["sha"]
            recovery = v3_source(drive, recovery)
    except Hold as exc:
        raise SystemExit(str(exc)) from None
    folder = PILOT_FOLDER if a.pilot25 else V3_FOLDER if a.v3 else FOLDER_NAME
    drive.root = drive.locate(folder, drive.root, FOLDER, not a.status)
    if a.status:
        s = drive.read()
        for line in s.get("v2_checks", []):
            print("V2", line)
        for key, value in s.get("results", {}).items():
            print(summary(int(key), value), *value.get("checks", []), sep="\n")
        print(
            "Current hours", s.get("hours"), "· Drive step", s.get("step"), "·", s.get("notice", "")
        )
        return
    drive.ensure_state()
    state = drive.acquire()
    try:
        if "recipe" not in state:
            if set(state) - {"owner", "expires", "claim"}:
                raise Hold("SOURCE_MISMATCH · nonempty destination.")
            state.update(
                recipe=recipe,
                source=recovery["sha"],
                hours=25 if a.pilot25 else 5,
                step=0,
                results={},
                prepared=5,
                packs=base["packs"],
            )
        if state["recipe"] != recipe or state["source"] != recovery["sha"]:
            raise Hold("SOURCE_MISMATCH · another experiment.")
        for h in PLAN:
            if a.pilot25 and h < 25:
                continue
            if h > a.until:
                return
            result = state["results"].get(str(h))
            if not result:
                break
            print(summary(h, result), *result.get("checks", []), sep="\n", flush=True)
            if result["outcome"] != "PASS":
                return
        else:
            return
        if drive.command() != "RUN":
            raise Hold("PAUSE · change B2 to RUN and rerun.")
        state["notice"] = "Running"
        drive.publish(state)
        options = [Path("/tmp"), Path("/kaggle/temp")]
        scratch = max(
            (x for x in options if x.is_dir() and os.access(x, os.W_OK)),
            key=lambda x: shutil.disk_usage(x).free,
        )
        with TemporaryDirectory(prefix="s2s-advance-", dir=scratch) as tmp:
            run(Path(tmp), Session(drive, state, deadline), a.until, recovery, source, latest_v2)
        if state["notice"] == "Running":
            state["notice"] = "See verified results"
    except Hold as exc:
        state["notice"] = str(exc)
        report(drive, state, "Paused", state["notice"])
    except Exception as exc:
        state["notice"] = describe(exc, "ADVANCE")
        report(drive, state, "Stopped", state["notice"])
        raise
    finally:
        drive.publish(state, finish=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - sanitize private service errors
        raise SystemExit(describe(exc, "ADVANCE")) from None
