"""Interactive, private Kaggle sessions. Run with %run from the same notebook."""

import argparse
import json
import math
import os
import subprocess
import sys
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
        raise RuntimeError("Missing S3.2 checkpoint. Check Files only or restore the private run.")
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
            "Data missing. Select None and run the preparation cell first. Check Files only."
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
    title = " · ".join(str(d.get(k) or "") for k in ("stage", "state", "hardware"))
    cards = "".join(f"<div><small>{k}</small><br><b>{escape(v)}</b></div>" for k, v in rows)
    return f"""<div style="background:white;color:#151515;font:14px system-ui;border:1px solid #ddd;border-radius:14px;padding:18px">
    <b>S2S · {escape(title)}</b>
    <div style="height:5px;background:#eee;margin:16px 0"><div style="height:5px;background:#111;width:{min(100, 100 * now / cap) if cap else 0}%"></div></div>
    <div style="display:flex;gap:18px;flex-wrap:wrap">{cards}</div>
    <p>{escape(d.get("message") or "Starting…")}</p></div>"""


def launch(work, gpu, hours, resume, until):
    cmd = command(work, gpu, hours, resume, until)
    env = os.environ.copy()
    if until == 25 and not gpu:
        from kaggle_secrets import UserSecretsClient

        env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    else:
        env.pop("HF_TOKEN", None)
    work.mkdir(exist_ok=True, parents=True)
    from IPython.display import HTML, display

    view = display(HTML(panel({"state": "Starting"})), display_id=True)
    log = work / "worker.log"

    def show():
        d = status(work)
        if view is not None:
            view.update(HTML(panel(d)))
        else:
            print(d.get("state"), d.get("step"), d.get("message"), flush=True)

    with log.open("a") as output:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    show()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            show()
    if proc.returncode:
        raise RuntimeError(f"Worker exited with code {proc.returncode}. Check {log} privately.")
    d = status(work)
    print(d["state"], "·", d["message"])
    if d["state"] == "Prepared":
        print("Keep Files only enabled. Select GPU and rerun this cell.")
    elif d.get("saved_step"):
        print("Saved step", d["saved_step"], "·", work / "weights")
        if d["state"] == "Paused":
            print(
                "For a time or step limit, resume with --resume. Check other pause reasons first."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--until", type=int, choices=[5, 25], default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import torch

    launch(WORK, torch.cuda.is_available(), args.hours, args.resume, args.until)
