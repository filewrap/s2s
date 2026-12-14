"""Restore verified snapshots from a trusted backup onto a new, pre-prepared volume."""

import argparse
import fcntl
import shutil
from pathlib import Path

import torch

from .pipeline import PLAN, digest


def recover(work, mirror):
    with (work / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = work / "weights"
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit("Destination has weights. Use a fresh work directory.")
        files = []
        for hours, _, _ in PLAN:
            latest = mirror / f"{hours}-latest.pt"
            if not latest.exists():
                continue
            best = mirror / f"{hours}-best.pt"
            cfg = {}
            for part, key in [("train", "manifest"), ("dev", "validation")]:
                name = f"{hours}-{part}.jsonl"
                if not (work / name).is_file() or digest(work / name) != digest(mirror / name):
                    raise SystemExit(f"Prepare matching data before restoring {name}.")
                cfg[key] = digest(work / name)
            need_best = False
            for src in [latest, best]:
                if src == best and not src.exists():
                    if need_best:
                        raise SystemExit(f"Missing {best.name}.")
                    break
                record = torch.load(src, weights_only=True, map_location="cpu")
                state = record["state"]
                need_best = state["best"] is not None
                if state["hours"] != hours or any(record["config"][k] != v for k, v in cfg.items()):
                    raise SystemExit(f"Incompatible {src.name}.")
                files.append(src)
        if not files:
            raise SystemExit("No snapshots in backup.")
        staging = work / "weights.restore"
        staging.mkdir()
        try:
            for src in files:
                dst = staging / src.name
                shutil.copyfile(src, dst)
                if digest(src) != digest(dst):
                    raise SystemExit("Restore verification failed.")
            staging.replace(folder)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        print(f"Verified and restored {len(files)} snapshots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("experiments/field"))
    parser.add_argument("--mirror", type=Path, required=True)
    a = parser.parse_args()
    recover(a.work, a.mirror)
