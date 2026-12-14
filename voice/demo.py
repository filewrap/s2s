"""Compare exact predictions on six training examples, with no fresh corpus download."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .prepare import ASR, digest
from .s3 import load_model, scores, select
from .train import dataset


def export(root, dest):
    groups, _ = select(dataset(root / "asr.jsonl", "asr"))
    arrays = {}
    for i, group in enumerate(groups):
        for j, (x, y, _) in enumerate(group):
            arrays[f"x{i}_{j}"] = x.numpy()
            arrays[f"y{i}_{j}"] = y.numpy()
    np.savez_compressed(dest, **arrays)


def compare(folder):
    index = json.loads((folder / "SHA256.json").read_text())
    for key in ["s3/six.npz", "pilot-40/asr.pt", "s3/six.pt"]:
        if digest(folder / key) != index[key]:
            raise ValueError("Reference file mismatch: " + key)
    with np.load(folder / "s3/six.npz", allow_pickle=False) as z:
        groups = [
            [
                (torch.from_numpy(z[f"x{i}_{j}"]), torch.from_numpy(z[f"y{i}_{j}"]), i)
                for j in range(2)
            ]
            for i in range(len(ASR))
        ]
    counts = []
    for key in ["pilot-40/asr.pt", "s3/six.pt"]:
        model, state = load_model(folder / key, "cpu")
        measurements = scores(model, groups, "cpu")
        exact = sum(row["exact"] for row in measurements.values())
        print(f"Step {state['step']}: {exact}/6 exact on practice clips")
        for name, row in measurements.items():
            print(name, row["examples"][0]["decoded"] or "[blank]")
        counts.append(exact)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.export:
        export(Path("data"), Path("checkpoints/s3/six.npz"))
    else:
        compare(Path("checkpoints"))
