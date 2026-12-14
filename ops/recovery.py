"""Run one private S3.2 retry. Read the held source, write a separate Drive run."""

import argparse
import fcntl
import os
import sys

from ops.cloud import FOLDER, Cloud, sha
from ops.connection import LABELS, SetupIssue, describe
from ops.kaggle import WORK, active_worker, supervise
from ops.local_data import audit
from ops.review import inputs
from ops.snapshots import restore_weights, upload_weights
from voice.recovery import EPOCHS, RECIPE, checked_seed
from voice.recovery import describe as detail

NAME = "S3.2-Recovery-v1"
ROOT = WORK.parent / "s2s-recovery-v1"


def summary(result):
    print("S2S RECOVERY ·", result["outcome"], flush=True)
    print(
        "Original step",
        result["source_step"],
        "· verified recovery step",
        result["step"],
        "· best recovery step",
        result["best_step"],
        flush=True,
    )
    if result.get("metrics"):
        print(f"Last epoch {result['last_epoch']} · last mean CER {result['last_cer']:.2%}")
        print("Selected checkpoint ·", detail(result["metrics"]), flush=True)
    print(result["message"], flush=True)
    if result["outcome"] == "PASS":
        print(
            "Keep recovery best. S3.3 was not started. Do not use the original --until 25 runner."
        )
    elif result["outcome"] == "REVIEW":
        metrics = result["metrics"]
        for lang, m in metrics.items():
            flags = []
            if m["empty"] * 2 >= m["n"] or m["length_ratio"] < 0.2:
                flags.append("short/empty")
            if m["length_ratio"] > 2:
                flags.append("overlong")
            if m["spaces"] >= 0.5 or m["space_frames"] >= 0.5:
                flags.append("space-heavy")
            if m["symbols"] < 10:
                flags.append("few characters")
            if m["blank_fraction"] >= 0.99:
                flags.append("blank-heavy")
            if m["cer"] >= 0.98:
                flags.append("high CER")
            if flags:
                print(lang, "·", ", ".join(flags))
        print("Quality hold. Keep both runs. Do not repeat training or scale.")
    elif result["message"].startswith(("Time budget", "Stopped safely")):
        print("Set B2 to RUN and repeat the recovery cell to continue.")
    else:
        print("Check the pause reason before retrying.")
    print("Original checkpoint unchanged.", flush=True)


def verified_result(root, cloud, state, d):
    from torch import load

    upload_weights(root, cloud, state)
    cloud.publish(state)
    remote = cloud.read()
    if remote.get("owner") != state["owner"]:
        raise SetupIssue("BUSY · Drive writer changed.")
    tip = remote.get("step", 0)
    if tip != (d.get("saved_step") or 0):
        raise SetupIssue("SYNC · local and remote saved steps differ. Rerun the same cell.")
    result = dict(
        source_step=state["source_step"],
        step=tip,
        best_step=0,
        outcome="PAUSED",
        message=d.get("message", ""),
    )
    if tip:
        for name in ("latest", "best"):
            path = root / "weights" / f"5-{name}.pt"
            if name == "best" and not d.get("valid"):
                continue
            item = remote.get("weights", {}).get(path.name, {})
            if not path.is_file() or item.get("sha") != sha(path):
                raise SetupIssue("SYNC · backup verification incomplete. Rerun this cell.")
            record = load(path, map_location="cpu", weights_only=True)
            s = record["state"]
            if (
                s["step"] != item["step"]
                or record["config"].get("source_sha") != state["source"]
                or record["config"].get("recipe") != RECIPE
            ):
                raise SetupIssue("SOURCE_MISMATCH · inspect recovery files.")
            if name == "latest":
                result["best_step"] = s["best_step"]
                if s["validation"]:
                    result["last_cer"] = s["validation"][-1][1]
                    result["last_epoch"] = s["epoch"]
                if s["epoch"] == EPOCHS:
                    result["outcome"] = "PASS" if s["passed"] else "REVIEW"
            else:
                if s["step"] != result["best_step"]:
                    raise SetupIssue("SYNC · best checkpoint step differs. Keep both copies.")
                result["metrics"] = s["validation"][-1][2]
            del record
    if result["outcome"] != "PAUSED" and not result.get("metrics"):
        raise SetupIssue("SYNC · missing final metrics.")
    return result


def experiment(root, base, cloud, hours):
    if cloud.command() != "RUN":
        print("PAUSED · set S2S Live B2 to RUN and repeat the same cell.")
        return
    scratch = root / "source"
    scratch.mkdir(exist_ok=True)
    print("Checking original Drive snapshot · read only", flush=True)
    data, paths = inputs(base, scratch, cloud)
    seed = paths["latest"]
    source = sha(seed)
    original = checked_seed(seed, data)
    origin = original["state"]["step"]
    del original
    if origin != 725:
        raise SetupIssue("SOURCE_MISMATCH · expected the held step 725. No reset attempted.")
    audit(data)
    cloud.root = cloud.locate(NAME, cloud.root, FOLDER, True)
    print("Recovery backup ·", NAME, flush=True)
    cloud.ensure_state()
    state = cloud.acquire()
    try:
        if state.get("source", source) != source or state.get("recipe", RECIPE) != RECIPE:
            raise SetupIssue("SOURCE_MISMATCH · wrong recovery folder.")
        if state.get("result", {}).get("outcome") in ("PASS", "REVIEW"):
            summary(state["result"])
            return
        state.pop("result", None)
        state.update(hours=5, source=source, source_step=origin, recipe=RECIPE)
        cloud.publish(state)
        restore_weights(root, cloud, state)
        preflight(root, source, state)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "voice.recovery",
            "--work",
            str(root),
            "--seed",
            str(seed),
            "--data",
            str(data),
            "--budget-hours",
            str(hours),
        ]
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (*LABELS, "HF_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY")
        }
        print("Step 725 → separate recovery · max 15 epochs · LR 0.00015", flush=True)
        d = supervise(root, cmd, hours, env, cloud, state)
        print("Verifying recovery backup…", flush=True)
        result = verified_result(root, cloud, state, d)
        state["result"] = result
        cloud.publish(state)
        try:
            cloud.report(d, result["step"])
        except Exception:
            print("Backup verified · dashboard refresh failed.", flush=True)
        summary(result)
    finally:
        cloud.publish(state, finish=True)


def preflight(root, source, state):
    from torch import load

    for name in ("latest", "best"):
        path = root / "weights" / f"5-{name}.pt"
        if not path.exists():
            if name == "latest" and (state.get("step") or (path.parent / "5-best.pt").exists()):
                raise SetupIssue("SYNC · missing latest recovery checkpoint. Keep the backup.")
            continue
        saved = load(path, map_location="cpu", weights_only=True)
        if saved["config"].get("source_sha") != source or saved["config"].get("recipe") != RECIPE:
            raise SetupIssue("SOURCE_MISMATCH · local recovery belongs to another run.")
        if name == "latest" and saved["state"]["step"] < state.get("step", 0):
            raise SetupIssue("SYNC · refusing to roll back.")
        del saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if not 0.05 < args.hours <= 11:
        parser.error("Choose a budget between 0.05 and 11 hours.")
    cloud = Cloud(setup=False)
    if args.status:
        cloud.root = cloud.locate(NAME, cloud.root, FOLDER, False)
        state = cloud.read()
        if state.get("result") and state["result"]["step"] == state.get("step", 0):
            summary(state["result"])
        else:
            print("Recovery · last Drive step", state.get("step", 0), "· see S2S Live")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active_worker(WORK) or active_worker(ROOT):
            raise SetupIssue("BUSY · existing worker.")
        experiment(ROOT, WORK, cloud, args.hours)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Keep local files. Rerun the recovery cell.") from None
    except BlockingIOError:
        raise SystemExit("BUSY · another local worker is running.") from None
    except Exception as exc:
        from voice.pipeline import Hold

        message = str(exc) if isinstance(exc, Hold) else describe(exc, "RECOVERY")
        raise SystemExit(message) from None
