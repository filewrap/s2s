import copy
import hashlib
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from ops import recheck as rc
from ops.cloud import sha
from ops.recheck_data import source_id, verify
from ops.recheck_votes import render
from voice import quality as q
from voice.corpus import Hold
from voice.recheck_policy import decide, digest, reviewed, sample, verdict


def row(i=1, group="hi_in", text="आज मौसम अच्छा है"):
    return [group, format(i, "064x"), text, 100 * q.HOUR, "test", str(i)]


def heard(text="आज मौसम अच्छा है", language="hi"):
    return {"language": language, "confidence": 0.91, "text": text, "no_speech": 0.01}


OLD = {
    "status": "REVIEW",
    "flags": ["alignment_review"],
    "language": "hi",
    "confidence": 0.7,
}


@pytest.mark.parametrize("lang", ["mr", "ta", "gu", "ur", "en"])
def test_wrong_language(lang):
    assert decide(row(), OLD, heard(language=lang), row()[2]) == "HOLD_LANGUAGE"


@pytest.mark.parametrize("status", ["PASS", "REJECT"])
def test_preserve_original(status):
    assert decide(row(), {"status": status}, None) == status


def test_evidence():
    r = row()
    old = r.copy()
    assert decide(r, OLD, heard(), r[2]) == "CANDIDATE"
    assert r == old
    assert decide(r, OLD, heard(), "") == "HOLD_CTC"
    assert decide(r, OLD, heard("")) == "HOLD_SHORT"
    assert decide(r, OLD, heard("कुछ और बोला गया")) == "HOLD_TRANSCRIPT"
    assert decide(r, OLD, dict(heard(), confidence=float("nan"))) == "HOLD_LANGUAGE"
    assert (
        decide(r, dict(OLD, language="mr", confidence=0.92), heard(), r[2])
        == "HOLD_CONFLICT"
    )
    assert (
        decide(r, dict(OLD, flags=["text_language"]), heard(), r[2]) == "HOLD_CONFLICT"
    )


def test_numbers_and_english():
    r = row(1, "en_us", "we need 24 minutes")
    assert decide(r, OLD, heard(r[2], "en"), en=r[2]) == "CANDIDATE"
    assert decide(r, OLD, heard("we need 25 minutes", "en"), en=r[2]) == "HOLD_NUMBER"
    assert decide(r, OLD, heard(r[2], "en"), en="we need 25 minutes") == "HOLD_CTC"


def test_spoken_switch():
    r = row(2, "hinglish", "आज meeting है")
    assert decide(r, OLD, heard(r[2]), "आज है", "meeting") == "CANDIDATE"
    assert decide(r, OLD, heard(r[2]), "आज है", "") == "HOLD_SWITCH"
    assert decide(r, OLD, heard(r[2]), "आज", "meeting") == "HOLD_ANCHORS"


def packet():
    rows = [row(i) for i in range(4)]
    status = dict(
        zip(
            [r[1] for r in rows],
            ["CANDIDATE", "HOLD_LANGUAGE", "PASS", "REJECT"],
            strict=True,
        )
    )
    panel = sample(rows, status, "origin")
    assert panel == sample(rows[::-1], status, "origin")
    assert len(panel) == 3
    forms = [
        {
            "panel": digest(panel),
            "reviewer": name,
            "answers": dict.fromkeys(panel, "OK"),
        }
        for name in ("A", "B")
    ]
    return rows, status, panel, forms


def test_enriched():
    rows, status, _, forms = packet()
    assert reviewed(rows, status, "origin", forms) == ([rows[2]], [rows[2], rows[0]])


@pytest.mark.parametrize(
    "mode", ["missing", "same", "wrong", "partial", "source", "short", "invalid"]
)
def test_bad_vote(mode):
    rows, status, panel, forms = packet()
    k = next(k for k, v in panel.items() if v[1] == "CANDIDATE")
    if mode == "missing":
        forms.pop()
    if mode == "same":
        forms[1]["reviewer"] = " a "
    if mode == "wrong":
        forms[1]["answers"][k] = "UNSURE"
    if mode == "partial":
        del forms[1]["answers"][k]
    if mode == "invalid":
        forms[1]["answers"][k] = "yes"
    if mode == "short":
        rows[0][3] -= 1
        for v in forms:
            v["panel"] = digest(panel)
    with pytest.raises(Hold):
        reviewed(rows, status, "changed" if mode == "source" else "origin", forms)


def test_blind(tmp_path):
    _, _, panel, _ = packet()
    for r, _ in panel.values():
        path = tmp_path / "clips" / r[1][:2] / (r[1] + ".flac")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"data")
    page = tmp_path / "listen.html"
    render(panel, tmp_path, page)
    text = page.read_text()
    assert (
        digest(panel) in text
        and "CANDIDATE" not in text
        and "HOLD_LANGUAGE" not in text
    )
    assert text.count("<audio") == 3 and "https://" not in text


def test_threshold():
    ref = {g: {"cer": 0.35, "wer": 0.6} for g in q.LANGS}
    trial = {g: {"cer": 0.25, "wer": 0.59} for g in q.LANGS}
    assert all(verdict(ref, ref, trial).values())
    trial["en_us"]["cer"] = 0.250001
    assert not verdict(ref, ref, trial)["all_at_25"]
    trial["en_us"]["wer"] = 0.61
    assert not verdict(ref, ref, trial)["use_for_locked_test"]
    trial["hi_in"]["cer"] = float("nan")
    with pytest.raises(Hold):
        verdict(ref, ref, trial)


def test_source_lease():
    with pytest.raises(Hold):
        source_id({"expires": 1e16})


def test_no_overwrite():
    with pytest.raises(Hold):
        rc.Isolated.write(None, "scale300", {})


def test_missing_benchmark(tmp_path):
    lab = SimpleNamespace(state={}, view={}, guard=lambda *args, **kwargs: None)
    with pytest.raises(Hold, match="BENCHMARK_PENDING"):
        rc.locked(lab, tmp_path, [])


def test_resume(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    archive = tmp_path / "archive"
    with zipfile.ZipFile(archive, "w") as z:
        for i in range(3):
            samples = np.random.default_rng(i).integers(
                -2000, 2000, 8000, dtype=np.int16
            )
            key = hashlib.sha256(samples.tobytes()).hexdigest()
            sf.write(tmp_path / "a.flac", samples, 16000)
            z.write(tmp_path / "a.flac", f"clips/{key[:2]}/{key}.flac")
            rows.append(["hi_in", key, row()[2], len(samples), "source", str(i)])
    entry = {"size": archive.stat().st_size, "sha": sha(archive)}
    verify(archive, entry)
    with pytest.raises(Hold):
        verify(archive, dict(entry, sha="bad"))
    writes = {}

    def guard(msg):
        if msg.startswith("Cross") and lab.view[7] == 1 and not writes:
            raise Hold("PAUSE")

    lab = SimpleNamespace(
        data=data,
        root=tmp_path,
        view={},
        device="cpu",
        state={},
        guard=guard,
        drive=SimpleNamespace(get=lambda _, p: p.write_bytes(archive.read_bytes())),
        has=writes.__contains__,
        read=writes.get,
        write=lambda n, v: writes.update({n: copy.deepcopy(v)}),
    )
    calls = []

    def mock_listener(kind, device):
        def decode(audio):
            calls.append(kind)
            return heard() if kind == "turbo" else row()[2]

        return decode

    monkeypatch.setattr(rc, "listener", mock_listener)
    args = lab, {"packs": [entry]}, rows, {r[1]: OLD for r in rows}
    with pytest.raises(Hold, match="PAUSE"):
        rc.screen(*args, "id")
    assert len(writes["screen36"]["results"]) == 1
    with pytest.raises(Hold, match="policy"):
        rc.screen(*args, "different")
    assert set(rc.screen(*args, "id").values()) == {"CANDIDATE"}
    assert calls == ["turbo", "hi"] * 3
    rc.screen(*args, "id")
    assert len(calls) == 6


def test_blind_calibration():
    from ops.recheck_calibration import compare

    rows = [
        {
            "blind_pilot_key": k,
            "group": "hi_in",
            "s35_status": "PASS",
            "s36_diagnostic_if_review": "HOLD_LANGUAGE",
        }
        for k in ("a", "b", "c")
    ]
    a = {
        "reviewer": "a",
        "panel": "v1",
        "answers": {"a": "OK", "b": "WRONG", "c": "OK"},
    }
    b = {
        "reviewer": "b",
        "panel": "v1",
        "answers": {"a": "OK", "b": "WRONG", "c": "UNSURE"},
    }
    assert {k[-1]: n for k, n in compare(rows, a, b).items()} == {
        "both_ok": 1,
        "both_wrong": 1,
        "unresolved": 1,
    }
    for invalid in [
        a,
        dict(b, panel="v2"),
        dict(b, answers={"a": "OK"}),
        dict(b, answers=dict(b["answers"], a="bad")),
    ]:
        with pytest.raises(Hold):
            compare(rows, a, invalid)
