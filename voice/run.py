"""Run a pilot checkpoint on a WAV/FLAC or on text, with no pretrained weights."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .models import ASR, Acoustic, frontend, mel_bank
from .prepare import TTS as VOICES
from .text import SYMBOLS, encode, greedy, normalize


def reconstruct(mel, iterations=16):
    # Diagnostic Griffin-Lim, not a neural vocoder.
    n, bank = mel_bank(24000)
    hop = 240
    window = torch.hann_window(n)
    magnitude = (torch.linalg.pinv(bank) @ mel.T.clamp(-11, 5).exp()).clamp_min(0)
    phase = torch.rand(magnitude.shape, generator=torch.Generator().manual_seed(7)) * 2 * torch.pi
    for _ in range(iterations):
        wave = torch.istft(torch.polar(magnitude, phase), n, hop, window=window)
        phase = torch.stft(wave, n, hop, window=window, return_complex=True).angle()
    return 0.65 * wave / wave.abs().max().clamp_min(0.001)


@torch.inference_mode()
def run(path, audio=None, text=None, voice="hi_F", wav=Path("runs/debug.wav")):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    task = "asr" if audio else "tts"
    if cfg["task"] != task or cfg["symbols"] != SYMBOLS or cfg["version"] != 1:
        raise ValueError("Incompatible checkpoint, task or vocabulary")
    model = (ASR if audio else Acoustic)(cfg["width"], cfg["depth"])
    model.load_state_dict(saved["model"])
    model.eval()
    if audio:
        x, sr = sf.read(audio, dtype="float32", always_2d=True)
        if not 0.1 <= len(x) / sr <= 30 or not np.isfinite(x).all():
            raise ValueError("Use a 0.1 to 30 second clip with finite samples")
        features = frontend(torch.tensor(resample_poly(x.mean(1), 16000, sr)), 16000)
        features = (features - features.mean(0)) / features.std(0).clamp_min(0.01)
        scores, _ = model(features[None], torch.tensor([len(features)]))
        return greedy(scores[0].argmax(-1).tolist())
    ids = encode(normalize(text, spoken=True))
    if len(ids) > 256:
        raise ValueError("Use at most 256 normalized characters for this pilot")
    mel, _ = model(torch.tensor([ids]), torch.tensor([VOICES.index(voice)]))
    if mel.shape[1] < 5:
        raise ValueError("Insufficient predicted duration. Use a longer utterance.")
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav, reconstruct(mel[0]).numpy(), 24000)
    return f"Diagnostic only, may be noise. Low playback volume. Saved {wav}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", type=Path)
    inputs.add_argument("--text")
    p.add_argument("--voice", choices=VOICES, default=VOICES[0])
    p.add_argument("--wav", type=Path, default=Path("runs/debug.wav"))
    a = p.parse_args()
    torch.set_num_threads(2)
    print(run(a.checkpoint, a.audio, a.text, a.voice, a.wav) or "[empty CTC output]")
