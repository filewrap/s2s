"""Build a separate human-reviewed comparison manifest, never start training.

Use trusted, verified train and dev inventories. Panel hashes bind answers to the
exact rows. They do not authenticate a reviewer. Supply all historical exclusions.
"""

import hashlib
import json
import re
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{64}")


def digest(obj):
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    """Read external votes or a panel, refusing silently duplicated answers."""

    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON field")
        return obj

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique
    )


def _row(row):
    require(isinstance(row, (list, tuple)) and len(row) == 6, "Invalid manifest row")
    group, sha, text, count, source, speaker = row
    require(group in ("hi_in", "hinglish", "en_us"), "Unknown language")
    require(isinstance(sha, str) and SHA.fullmatch(sha), "Invalid PCM hash")
    require(isinstance(text, str) and text.strip(), "Missing transcript")
    require(isinstance(source, str) and source.strip(), "Missing source")
    require(type(count) is int and count > 0, "Invalid sample count")
    require(type(speaker) in (str, int, type(None)), "Invalid speaker")
    return list(row)


def _index(rows):
    result = {}
    for item in rows:
        row = _row(item)
        require(row[1] not in result, "Duplicate audio in split")
        result[row[1]] = row
    require(result, "Missing split or panel")
    return result


def make_panel(rows, namespace="calibration-v1"):
    """Use a separate namespace for each new blind batch."""
    require(isinstance(namespace, str) and namespace.strip(), "Missing namespace")
    panel = {digest([namespace, key]): (r, "BLIND") for key, r in _index(rows).items()}
    return dict(sorted(panel.items()))


def stratified(rows, status, per_group, seed="clean-v1", seen=()):
    """Draw a deterministic sample per language, source and earlier verdict."""
    require(type(per_group) is int and per_group > 0, "Invalid group size")
    strata = defaultdict(list)
    seen = set(seen)
    for key, row in _index(rows).items():
        old = status[key]
        require(old in ("PASS", "REVIEW", "REJECT"), "Unknown verdict")
        if old != "REJECT" and key not in seen:
            strata[row[0], row[4], old].append(row)
    result = []
    for group in sorted(strata):
        result.extend(
            sorted(strata[group], key=lambda r: digest([seed, r[1]]))[:per_group]
        )
    return result


def pcm_reader(root):
    """Return canonical PCM bytes without resampling or mixing channels."""
    root = Path(root)

    def decode(row):
        _, key, _, samples, *_ = _row(row)
        path = root / "clips" / key[:2] / (key + ".flac")
        with path.open("rb") as f:
            header = f.read(42)
        require(
            len(header) == 42
            and header[:4] == b"fLaC"
            and header[4] & 127 == 0
            and header[5:8] == b"\x00\x00\x22",
            "Invalid FLAC",
        )
        # The first STREAMINFO block packs rate, channels-1, bits-1 and sample count.
        meta = int.from_bytes(header[18:26], "big")
        require(
            (meta >> 36) == ((16000 << 8) | 15) and (meta & ((1 << 36) - 1)) == samples,
            "Wrong FLAC format or duration",
        )
        return subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-f",
                "flac",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "-",
            ],
            timeout=60,
        )

    return decode


def _votes(panel, form):
    require(
        isinstance(panel, dict) and panel and isinstance(form, dict), "Invalid panel"
    )
    require(set(form) == {"reviewer", "panel", "answers"}, "Invalid vote fields")
    require(
        isinstance(form["reviewer"], str) and form["reviewer"].strip(),
        "Missing reviewer",
    )
    require(form["panel"] == digest(panel), "Stale panel")
    answers = form["answers"]
    require(
        isinstance(answers, dict) and answers.keys() == panel.keys(),
        "Incomplete answers",
    )
    seen = set()
    for key, (item, bucket) in panel.items():
        require(
            SHA.fullmatch(key) and isinstance(bucket, str) and bucket, "Invalid item"
        )
        row = _row(item)
        require(row[1] not in seen, "Repeated clip on panel")
        seen.add(row[1])
        require(answers[key] in ("OK", "WRONG", "UNSURE"), "Unknown vote")
        yield row, answers[key]


def _prompt(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def reviewed_split(rows, dev, panels, *, verify_pcm, previous=(), blocked=()):
    """Return (approved rows, exclusions by audio SHA). No implicit PASS.

    Each panel pair contains (panel, completed form). Prior panels may only
    veto clips. Pass hard-rejected or quarantined hashes as blocked.
    """
    train = _index(rows)
    held = _index(dev)
    prompts = {_prompt(r[2]) for r in held.values()}
    speakers = {(r[0], str(r[5])) for r in held.values() if r[5] not in ("", None)}
    veto = set(blocked)
    require(all(SHA.fullmatch(k) for k in veto), "Invalid exclusion")
    for panel, form in previous:
        for row, answer in _votes(panel, form):
            if answer != "OK":
                veto.add(row[1])
    votes = {}
    for panel, form in panels:
        for row, answer in _votes(panel, form):
            key = row[1]
            require(
                train.get(key) == row, "Reviewed item differs from training inventory"
            )
            require(key not in votes, "Conflicting or duplicate review")
            votes[key] = answer
    approved, excluded = [], {}
    for key, row in train.items():
        decision = votes.get(key, "UNREVIEWED")
        if key in veto:
            excluded[key] = "BLOCKED"
        elif (
            key in held
            or _prompt(row[2]) in prompts
            or (row[0], str(row[5])) in speakers
        ):
            excluded[key] = "DEV_OVERLAP"
        elif decision != "OK":
            excluded[key] = decision
        else:
            pcm = verify_pcm(row.copy())
            require(
                isinstance(pcm, bytes)
                and len(pcm) == 2 * row[3]
                and hashlib.sha256(pcm).hexdigest() == key,
                "PCM mismatch",
            )
            approved.append(row)
    return approved, excluded


def export(destination, rows, dev, panels, **kwargs):
    """Write a fresh private comparison directory. The final file marks completion."""
    selected, excluded = reviewed_split(rows, dev, panels, **kwargs)
    require(selected, "No verified clips")
    path = Path(destination)
    path.mkdir(mode=0o700, exist_ok=False)
    (path / "excluded.json").write_text(
        json.dumps(excluded, sort_keys=True), encoding="utf-8"
    )
    temp = path / "reviewed.part"
    with temp.open("x", encoding="utf-8") as file:
        for row in selected:
            print(json.dumps(row, ensure_ascii=False), file=file)
    temp.rename(path / "reviewed.jsonl")
    return len(selected), len(excluded)
