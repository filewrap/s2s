"""S3 recognition check. Continue one pilot in an isolated six-clip experiment."""

import argparse
import json
from pathlib import Path

import torch

from .models import ASR
from .prepare import ASR as LANGS
from .prepare import digest
from .text import SYMBOLS, greedy
from .train import batch, dataset, objective, save


def distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        prev, row = row, [i]
        for j, y in enumerate(hyp, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
    return row[-1]


@torch.inference_mode()
def scores(model, groups, device, *, diagnostics=False):
    model.eval()
    result = {}
    for name, items in zip(LANGS, groups, strict=True):
        wrong = words = bad_chars = chars = blanks = frames = exact = 0
        examples = []
        losses = []
        space_frames = 0
        for x, ids, _ in items:
            out, _ = model(x[None].to(device), torch.tensor([len(x)], device=device))
            if diagnostics:
                losses.append(
                    torch.nn.functional.ctc_loss(
                        out.transpose(0, 1), ids.to(device), [out.size(1)], [len(ids)]
                    ).item()
                )
            path = out[0].argmax(-1).tolist()
            if diagnostics:
                space_frames += path.count(SYMBOLS.index(" "))
            ref = "".join(SYMBOLS[i] for i in ids.tolist())
            hyp = greedy(path)
            wrong += distance(ref.split(), hyp.split())
            words += len(ref.split())
            bad_chars += distance(ref, hyp)
            chars += len(ref)
            blanks += path.count(0)
            frames += len(path)
            exact += int(hyp == ref)
            examples.append({"reference": ref, "decoded": hyp})
        result[name] = dict(
            n=len(items),
            exact=exact,
            wer=wrong / words,
            cer=bad_chars / chars,
            blank_fraction=blanks / frames,
            examples=examples,
        )
        if diagnostics:
            texts = [e["decoded"] for e in examples]
            emitted = "".join(texts)
            result[name].update(
                loss=sum(losses) / len(items),
                empty=texts.count(""),
                length_ratio=len(emitted) / chars,
                space_frames=space_frames / frames,
                spaces=emitted.count(" ") / max(1, len(emitted)),
                symbols=len(set(emitted) - {" "}),
            )
    return result


def select(groups):
    ordered = [sorted(g, key=lambda x: len(x[0])) for g in groups]
    if any(len(g) < 3 for g in ordered):
        raise ValueError("Need at least three clips per language")
    return [g[:2] for g in ordered], [g[2:] for g in ordered]


def load_model(path, device):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    if cfg["task"] != "asr" or cfg["symbols"] != SYMBOLS or cfg["version"] != 1:
        raise ValueError("Wrong recognition checkpoint")
    model = ASR(cfg["width"], cfg["depth"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved


def experiment(root, seed, out, target, device):
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "recognition.pt"
    if dest.resolve() == seed.resolve():
        raise ValueError("Keep the original checkpoint separate")
    model, state = load_model(dest if dest.exists() else seed, device)
    cfg = state["config"]
    if cfg["manifest"] != digest(root / "asr.jsonl") or cfg["batch"] != 3:
        raise ValueError("Use the original step-40 ASR pilot and its matching 96 clips")
    tag = dict(recipe="shortest-two-per-group-v1", seed=digest(seed))
    if dest.exists() and cfg.get("experiment") != tag:
        raise ValueError("Different experiment already exists. Use a fresh output directory.")
    if not dest.exists() and (state["step"] != 40 or "experiment" in cfg):
        raise ValueError("This check starts at pilot step 40")
    cfg["experiment"] = tag
    train, rest = select(dataset(root / "asr.jsonl", "asr"))
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if device == "cuda" and state["gpu_rng"] is not None:
        torch.cuda.set_rng_state(state["gpu_rng"])
    step = state["step"]
    for end in range(step, max(step, target) + 1):
        if end > step:
            model.train()
            b = batch(train, 3, end - 1, device)
            opt.zero_grad(set_to_none=True)
            loss = objective(model, b, "asr")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite CTC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
        if end in (step, target) or end % 25 == 0:
            report = scores(model, train, device)
            correct = sum(r["exact"] for r in report.values())
            print(
                f"step {end} | exact {correct}/6 | "
                + " ".join(f"{k} CER {v['cer']:.1%}" for k, v in report.items()),
                flush=True,
            )
            if end > step:
                save(dest, model, opt, end, cfg, device)
            if end == 40:
                (out / "before.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
            if correct == 6 or end >= target:
                break
    metrics = {
        "step": end,
        "device": device,
        "memorization": report,
        "previously_seen": scores(model, rest, device),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    for group in report.values():
        print(group["examples"][0])
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--seed", type=Path, default=Path("runs/asr.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/s3"))
    p.add_argument("--target", type=int, default=600)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    experiment(
        a.root,
        a.seed,
        a.out,
        a.target,
        "cuda" if not a.cpu and torch.cuda.is_available() else "cpu",
    )
