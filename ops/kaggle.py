"""Interactive, private Kaggle sessions. Run with %run from the same notebook."""

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/kaggle/working/s2s-run")


def status(work):
    path = work / "status.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def command(work, gpu, hours, resume, until):
    if not math.isfinite(hours) or hours <= 0.05:
        raise ValueError("Allow more than three minutes, within the current session quota.")
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "voice.pipeline",
        "--work",
        str(work),
        "--until",
        str(until),
        "--budget-hours",
        str(hours),
        "--threads",
        "2",
    ]
    weights = work / "weights"
    saved = any((weights / f"5-{name}.pt").is_file() for name in ("latest", "previous"))
    if resume and not saved:
        raise RuntimeError(
            "Missing S3.2 checkpoint. Use --connect for Drive recovery or first training. Only resume after a saved step."
        )
    if resume and not gpu:
        raise RuntimeError("Select a GPU before resuming training.")
    if until == 25 and not saved:
        raise RuntimeError("Complete S3.2 in this notebook before requesting 25 hours.")
    if not gpu:
        return cmd + ["--prepare-only"]
    required = ["pool.sqlite", "clips"] + [
        f"{h}-{part}.jsonl" for h in (5, 25) if h <= until for part in ("train", "dev")
    ]
    if not all((work / name).exists() for name in required):
        raise RuntimeError(
            "Data missing in this session. If already uploaded, run --connect. Otherwise use Accelerator None and --connect first."
        )
    if not saved:
        if status(work).get("saved_step") or any(weights.glob("*.pt")):
            raise RuntimeError("Existing run is incomplete. Restore the last checkpoint first.")
        cmd += ["--steps", "100"]
    return cmd


def panel(d):
    def pct(x):
        return "—" if x is None else f"{x:.1%}"

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    now = d.get("step", 0)
    cap = d.get("total") or 0
    last = (d.get("history") or [None])[-1]
    dev = (d.get("valid") or [None])[-1]
    rows = [
        ("Step", f"{now:,} / {cap:,}" if cap else "—"),
        ("Loss", fmt(last[1] if last else None)),
        ("Speed", fmt(d.get("speed")) + "×" if d.get("speed") else "—"),
        ("Saved step", str(d.get("saved_step") or "—")),
        ("Free disk", str(d.get("free_gb", "—")) + " GB"),
    ]
    if dev:
        rows.extend(
            (name + " CER", pct(dev[2][key]["cer"]))
            for name, key in [("Hindi", "hi_in"), ("Hinglish", "hinglish"), ("English", "en_us")]
        )
    age = max(0, int(time.time() - d.get("updated", time.time())))
    if d.get("state") in ("Preparing", "Prepared"):
        pool = d.get("pool") or {}
        limits = (2.5, 1.5, 1) if d.get("hours") == 5 else (14, 8, 3)
        ready = [
            min(pool.get(k, 0), goal) for k, goal in zip(("hi_in", "hinglish", "en_us"), limits)
        ]
        now, cap = sum(ready), sum(limits)
        rows = [
            ("Usable audio", f"{now:.2f} / {cap} h"),
            ("Free disk", str(d.get("free_gb", "—")) + " GB"),
        ]
    rows.extend(
        [
            ("Update age", f"{age}s"),
            ("Restarts", str(d.get("restarts", 0))),
            ("Clock", time.strftime("%H:%M:%S UTC", time.gmtime())),
        ]
    )
    if "drive_step" in d:
        rows.append(("Drive step", str(d["drive_step"])))
    if age >= 180 and d.get("state") in ("Preparing", "Training", "Validating"):
        rows.append(("Watchdog", "No recent progress"))
    title = " · ".join(str(d.get(k) or "") for k in ("stage", "state", "hardware"))
    cards = "".join(f"<div><small>{k}</small><br><b>{escape(v)}</b></div>" for k, v in rows)
    return f"""<div style="background:white;color:#151515;font:14px system-ui;border:1px solid #ddd;border-radius:14px;padding:18px">
    <b>S2S · {escape(title)}</b>
    <div style="height:5px;background:#eee;margin:16px 0"><div style="height:5px;background:#111;width:{min(100, 100 * now / cap) if cap else 0}%"></div></div>
    <div style="display:flex;gap:18px;flex-wrap:wrap">{cards}</div>
    <p>{escape(d.get("message") or "Starting…")}</p></div>"""


def day_allowed(state, today):
    first = datetime.fromisoformat(state.get("first_day", today))
    return (
        first <= datetime.fromisoformat(today) < first + timedelta(days=3)
        and state.get("last_day") != today
        and not state.get("hold")
    )


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def active_worker(work):
    with (work / "lock").open("a") as check:
        try:
            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True


def diagnostic(work):
    d = status(work)
    print(
        "Worker lock:",
        "busy" if active_worker(work) else "free",
        "· last update:",
        round(time.time() - d["updated"]) if d.get("updated") else "—",
        "s ago",
        "·",
        d.get("state"),
        d.get("message"),
        "· saved step",
        d.get("saved_step"),
    )
    print("FLAC files:", clip_count(work))
    if d.get("state") == "Error":
        print(worker_hint(work))
    for path in sorted((work / "cache" / "train").glob("*.parquet*")):
        try:
            print(path.name, f"{path.stat().st_size / 1e6:.1f} MB")
        except FileNotFoundError:
            pass  # The worker can rename a completed download during inspection.


def worker_hint(work):
    # Never echo raw exceptions, HTTP URLs or user environment values.
    log = work / "worker.log"
    if log.is_file():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 4096))
            tail = f.read().decode(errors="ignore").strip().splitlines()
        last = tail[-1].lower() if tail else ""
        for signal, hint in (
            ("modulenotfounderror", "DEPENDENCY · check requirements.txt"),
            ("no space left", "DISK · check the working directory"),
            ("sha256 mismatch", "DOWNLOAD · checksum mismatch, retry --local"),
            ("incomplete download", "DOWNLOAD · interrupted, retry --local"),
            ("httperror", "HTTP · check Kaggle Internet and source availability"),
            ("urlerror", "NETWORK · check Kaggle Internet and DNS"),
            ("timed out", "TIMEOUT · retry --local"),
        ):
            if signal in last:
                return hint
    return "Check worker.log privately."


def clip_count(work):
    return sum(1 for _ in (work / "clips").glob("*/*.flac"))


def supervise(work, cmd, hours, env, cloud, state):
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        view = (
            display(HTML(panel({"state": "Starting"})), display_id=True) if get_ipython() else None
        )
    except ImportError:
        view = None

    from ops.snapshots import upload_weights

    log = work / "worker.log"
    started = time.time()
    end = started + hours * 3600
    next_sync = next_report = 0
    recovery = "voice.recovery" in cmd or "voice.advance" in cmd
    tries = failures = 0
    requested = False
    while True:
        # Retry the same absolute deadline, never a fresh session budget.
        cmd[cmd.index("--budget-hours") + 1] = str(max(1, end - time.time()) / 3600)
        launch = time.time()
        stalled = False
        with log.open("a") as output:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                while True:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    d = status(work)
                    now = time.time()
                    if d.get("updated", 0) < launch:
                        d = {"state": "Starting", "updated": launch}
                    d["restarts"] = tries
                    if cloud:
                        d["drive_step"] = state.get("step", 0)
                    if view is not None:
                        view.update(HTML(panel(d)))
                    if proc.poll() is not None:
                        break
                    if now >= next_report:
                        preparing = "--prepare-only" in cmd
                        detail = (
                            f"FLAC {clip_count(work)}"
                            if preparing
                            else f"step {d.get('step', 0)} · saved {d.get('saved_step')}"
                        )
                        print(
                            time.strftime("%H:%M:%S UTC", time.gmtime()),
                            d.get("state"),
                            d.get("message", ""),
                            "·",
                            detail,
                            flush=True,
                        )
                        if recovery and d.get("valid"):
                            n, cer, metrics = d["valid"][-1]
                            empty = sum(v["empty"] for v in metrics.values())
                            print(
                                f"Validation step {n} · CER {cer:.2%} · empty {empty}/96",
                                flush=True,
                            )
                            d["message"] += f" · dev CER {cer:.2%} · empty {empty}/96"
                        next_report = now + (
                            30 if recovery else 15 if preparing and not cloud else 60
                        )
                        if cloud:
                            try:
                                cloud.publish(state)
                                cloud.report(d, state.get("step", 0))
                                if cloud.command() != "RUN":
                                    requested = True
                                    stop(proc)
                                    break
                                if (
                                    d.get("saved_step")
                                    and now >= next_sync
                                    and "--prepare-only" not in cmd
                                ):
                                    upload_weights(work, cloud, state)
                                    next_sync = time.time() + (300 if recovery else 900)
                                failures = 0
                            except Exception as exc:
                                failures += 1
                                print("Drive sync retry", failures, type(exc).__name__, flush=True)
                                if failures >= 3 or isinstance(exc, RuntimeError):
                                    raise
                    if now >= end or (work / "PAUSE").exists():
                        requested = True
                        stop(proc)
                        break
                    if now - d["updated"] > 600:
                        stalled = True
                        stop(proc)
                        break
            finally:
                stop(proc)
        d = status(work)
        d["restarts"] = tries
        if requested or (proc.returncode == 0 and not stalled):
            return d
        if tries >= 2 or time.time() >= end - 150:
            print(worker_hint(work), flush=True)
            raise RuntimeError(f"Worker stopped. Check {log} privately before resuming.")
        tries += 1
        print("Restart", tries, "of 2 from the latest local save", flush=True)
        time.sleep(10 * tries)


def run(work, args, gpu, drive, state):
    from ops.snapshots import restore_data, restore_weights, upload_data, upload_weights

    until = args.until
    if drive:
        if state.get("hours", 0) > until:
            raise RuntimeError("Use --until 25 for the existing larger Drive run.")
        if drive.command() != "RUN":
            print("Paused from S2S Live. Set B2 to RUN when ready.")
            return
        if args.daily:
            today = datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
            if not day_allowed(state, today):
                print("Already started today, review required or three-day window closed.")
                return
            if state.get("hours") != until or not state.get("weights"):
                raise RuntimeError(
                    "Run CPU preparation and a checkpoint warm-up with --drive first."
                )
        drive.report(
            {"state": "Restoring", "message": "Verifying data and weights"}, state.get("step", 0)
        )
        restore_data(work, drive, state)
        restore_weights(work, drive, state)
    train = gpu or args.daily or getattr(args, "train", False)
    cmd = command(work, train, args.hours, args.resume or args.daily, until)
    if train and not gpu:
        cmd.append("--cpu")
    if args.daily:
        state.setdefault("first_day", today)
        state["last_day"] = today
        drive.publish(state)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("S2S_CLIENT_ID", "S2S_CLIENT_SECRET", "S2S_REFRESH_TOKEN")
    }
    if until == 25 and not train:
        from kaggle_secrets import UserSecretsClient

        env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        env.pop("HF_TOKEN", None)
    try:
        if drive and getattr(args, "repair", False):
            # The local phase already completed under this same supervisor lock.
            from ops.local_data import audit

            audit(work)
            d = status(work)
        else:
            d = supervise(work, cmd, args.hours, env, drive, state)
    except KeyboardInterrupt:
        if drive and train:
            upload_weights(work, drive, state)
        raise
    if drive:
        if d.get("state") == "Prepared":
            drive.report(
                {"state": "Uploading", "message": "Saving verified audio packs"},
                state.get("step", 0),
            )
            upload_data(work, until, drive, state)
        if train and state.get("hours") != until:
            raise RuntimeError("Save the prepared data with --drive on CPU first.")
        if state.get("hours") == until:
            upload_weights(work, drive, state)
        if train:
            state["hold"] = d.get("state") == "Complete" or (
                d.get("state") == "Paused"
                and not any(
                    x in d.get("message", "")
                    for x in ("Time budget", "Requested benchmark", "Stopped safely")
                )
            )
        drive.publish(state)
        drive.report(d, state.get("step", 0))
        print("Drive verified · saved step", state.get("step", 0))
    print(d.get("state"), "·", d.get("message"))
    if d.get("state") == "Prepared" and not (
        getattr(args, "repair", False) or getattr(args, "local", False)
    ):
        print("Select GPU and run the same cell again.")
    if d.get("saved_step"):
        print("Local step", d["saved_step"], "·", work / "weights")
        if "Validation gate not met" in (d.get("message") or "") and until == 5:
            print("S3.2 quality hold · keep both checkpoints. Do not resume or scale yet.")
            print(
                "Review from the repo directory: python -u -m ops.review"
                + (" --drive" if drive else f" --work {work}")
            )
        elif train and d.get("state") == "Paused":
            print(
                "For time or benchmark pauses use --resume. Review quality holds before restarting."
            )
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--until", type=int, choices=[5, 25], default=5)
    for flag in ["resume", "drive", "drive-test", "daily", "status", "connect", "repair"]:
        parser.add_argument("--" + flag, action="store_true")
    rescue = parser.add_mutually_exclusive_group()
    for flag in ["local", "audit", "secrets-check", "train"]:
        rescue.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.train:
        if any((args.daily, args.connect, args.status, args.drive_test, args.repair)):
            parser.error("Use --train alone or with --resume, --hours and --until.")
        args.drive = True
    if args.local or args.audit or args.secrets_check:
        if any(
            (
                args.drive,
                args.daily,
                args.resume,
                args.connect,
                args.status,
                args.drive_test,
                args.repair,
                args.until != 5,
            )
        ):
            parser.error("Use one S3.2 recovery action at a time.")
    if args.repair:
        if (
            args.connect
            or args.resume
            or args.daily
            or args.drive_test
            or args.status
            or args.until != 5
        ):
            parser.error("Use --repair alone for S3.2.")
        args.connect = True
    if args.connect:
        if args.resume or args.daily or args.drive_test:
            parser.error("Use --connect alone. The launcher determines the next step.")
        args.drive = True
    WORK.mkdir(exist_ok=True, parents=True)
    if args.status:
        diagnostic(WORK)
        return
    if not 0.05 < args.hours <= 11:
        parser.error("Choose more than three minutes and at most eleven hours.")
    sys.path.insert(0, str(ROOT))
    if args.secrets_check:
        from ops.connection import credentials

        credentials()
        print("Secrets readable · format OK · Google authorization not tested")
        return

    from ops.cloud import Cloud
    from ops.local_data import audit

    with (WORK / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active_worker(WORK):
            raise RuntimeError("Existing worker. Use --status first.")
        if args.drive_test:
            Cloud(setup=True).probe()
            return
        if args.audit:
            audit(WORK)
            return
        if args.local or args.repair:
            print("S3.2 · preparing local audio · Drive is not required", flush=True)
            local = run(WORK, args, False, None, {})
            if local.get("state") != "Prepared":
                print(
                    "LOCAL PAUSED · check the message above. Drive was not contacted.", flush=True
                )
                return
            audit(WORK)
            if args.local:
                return
            print("Local files ready · trying Drive backup now", flush=True)
        import torch

        gpu = not args.repair and torch.cuda.is_available()
        if args.connect or args.train:
            diagnostic(WORK)
            if args.train:
                print("Training requested · verifying Drive backup", flush=True)
            elif not args.repair:
                print(
                    "GPU · restore before training"
                    if gpu
                    else "CPU · verify Drive, prepare and back up data",
                    flush=True,
                )
            prepare = not (gpu or args.train)
            drive = Cloud(setup=prepare)
            if prepare:
                drive.probe()
            else:
                preview = drive.read()
                if preview.get("hours") != args.until or not preview.get("packs"):
                    print(
                        "S2S ERROR · NO_DRIVE_DATA · Select Accelerator None and run this same cell first."
                    )
                    return
                print(
                    "Drive audio packs",
                    len(preview["packs"]),
                    "· checkpoint step",
                    preview.get("step", 0),
                    flush=True,
                )
                if preview.get("step") and not preview.get("weights", {}).get(
                    f"{args.until}-latest.pt"
                ):
                    print("S2S ERROR · INCOMPLETE_BACKUP · Check the original Drive folder.")
                    return
        else:
            drive = Cloud() if args.drive or args.daily else None
        state = drive.acquire() if drive else {}
        try:
            if (
                drive
                and (gpu or args.train)
                and not args.daily
                and state.get("hours") != args.until
            ):
                raise RuntimeError("Prepare this stage with --drive on CPU first.")
            run(WORK, args, gpu, drive, state)
            if args.connect and not gpu:
                confirmed = drive.read()
                if (
                    confirmed.get("hours") == args.until
                    and confirmed.get("packs")
                    and status(WORK).get("state") == "Prepared"
                    and drive.command() == "RUN"
                ):
                    if args.repair:
                        print(
                            "S2S READY · Drive and prepared data verified. No training started.",
                            flush=True,
                        )
                    else:
                        print("GPU READY · Select T4 and run this same cell again.", flush=True)
                else:
                    print("Backup not confirmed. Check PAUSE and preparation status.", flush=True)
        except BaseException as exc:
            if drive:
                try:
                    drive.report(
                        {
                            "state": "Stopped",
                            "message": type(exc).__name__ + " · inspect private notebook",
                        },
                        state.get("step", 0),
                    )
                except Exception:
                    pass
            raise
        finally:
            if drive:
                drive.publish(state, finish=True)


def entry():
    if not any(
        x in sys.argv
        for x in (
            "--train",
            "--secrets-check",
            "--connect",
            "--drive",
            "--drive-test",
            "--daily",
            "--repair",
        )
    ):
        return main()
    try:
        return main()
    except Exception as exc:
        from ops.connection import describe

        # Keep raw OAuth exceptions and tracebacks out of the notebook and version logs.
        message = describe(exc, "KAGGLE_DRIVE")
    raise RuntimeError(message) from None


if __name__ == "__main__":
    # %run may share a kernel with an older checkout even after a successful git pull.
    # Refresh only this runner's helpers; leave unrelated notebook modules alone.
    for module in ("ops.local_data", "ops.connection", "ops.cloud", "ops.snapshots"):
        sys.modules.pop(module, None)
    if "ops" in sys.modules and str(ROOT / "ops") not in getattr(
        sys.modules["ops"], "__path__", ()
    ):
        sys.modules.pop("ops", None)
    try:
        entry()
    except RuntimeError as exc:
        if not any(
            flag in sys.argv for flag in ("--repair", "--secrets-check", "--drive-test")
        ) or not str(exc).startswith("S2S ERROR"):
            raise
        print(str(exc), flush=True)
        if "IPython" not in sys.modules or not sys.modules["IPython"].get_ipython():
            raise SystemExit(1) from None
