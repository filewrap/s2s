"""Isolated CTC learnability test. Never persist the experimental model."""

import torch

from ops.cloud import sha
from voice.pipeline import GROUPS, feature, groups_from, step_once
from voice.s3 import load_model, scores


def sample(root):
    rows = groups_from(root / "5-train.jsonl")
    dev = groups_from(root / "5-dev.jsonl")
    reserved = {row[1] for row in dev}
    prompts = {row[2] for row in dev}
    groups = []
    for lang in GROUPS:
        group = []
        for row in sorted((r for r in rows if r[0] == lang), key=lambda r: r[3]):
            if row[1] in reserved or row[2] in prompts:
                continue
            group.append(feature(root, row))
            reserved.add(row[1])
            prompts.add(row[2])
            if len(group) == 2:
                break
        if len(group) != 2:
            raise ValueError("Need two independent training clips per language.")
        groups.append(group)
    return groups


def run(root, paths, device, steps=200):
    torch.manual_seed(312)
    model, record = load_model(paths["latest"], device)
    cfg = record["config"]
    if record["state"]["hours"] != 5 or any(
        cfg[key] != sha(root / f"5-{split}.jsonl")
        for key, split in (("manifest", "train"), ("validation", "dev"))
    ):
        raise ValueError("Checkpoint and manifests differ.")
    state = record["state"]
    curve = [(s, round(c * 100, 2)) for s, c, _ in state["validation"]]
    print(f"Source step {state['step']} · stale {state['stale']} · CER % {curve}", flush=True)
    if curve and min(curve, key=lambda x: x[1])[0] == 10 and len(curve) > 1:
        print(
            "Step 10 had the lowest recorded mean CER. Check early repetitive predictions before changing patience."
        )
    if state["validation"]:
        last = state["validation"][-1][2]
        for lang in GROUPS:
            print(
                f"{lang} · last dev CER {last[lang]['cer']:.1%} · blank frames {last[lang]['blank_fraction']:.1%}"
            )
    del record
    groups = sample(root)
    items = [item for group in groups for item in group]
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0)
    best = 0
    for i in range(steps + 1):
        if i:
            model.train()
            loss = step_once(model, opt, items, 2, device)
            opt.step()
        if i % 20 and i != steps:
            continue
        metrics = scores(model, groups, device)
        exact = sum(m["exact"] for m in metrics.values())
        best = max(best, exact)
        cer = sum(m["cer"] for m in metrics.values()) / len(GROUPS)
        empty = sum(not e["decoded"] for m in metrics.values() for e in m["examples"])
        if i == 0:
            initial = cer
        print(
            f"Trial {i} · CER {cer:.1%} · exact {exact}/6 · empty {empty}/6",
            f"· loss {loss:.3f}" if i else "",
            flush=True,
        )
        if exact == len(items):
            break
    print(f"S2S MICROFIT · initial CER {initial:.1%} · final CER {cer:.1%} · best exact {best}/6")
    print("Trial discarded. Original training and Drive state unchanged.")
    return best
