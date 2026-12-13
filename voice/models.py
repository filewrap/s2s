"""Random-init speech pilots. Width/depth are experiment settings, not deployment limits."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .text import SYMBOLS

BINS = 80


def mel_bank(rate):
    # One frame per 10 ms. All waveforms in a batch are featurized before padding.
    n = 512 if rate == 16000 else 1024
    freq = torch.linspace(0, rate / 2, n // 2 + 1)
    hz = 700 * (torch.exp(torch.linspace(0, math.log1p(rate / 1400), BINS + 2)) - 1)
    slopes = (freq[None, :] - hz[:-1, None]) / hz.diff()[:, None]
    filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
    return n, filters


def frontend(wave, rate):
    n, filters = mel_bank(rate)
    spec = torch.stft(wave, n, rate // 100, window=torch.hann_window(n), return_complex=True).abs()
    return (filters @ spec).clamp_min(1e-5).log().T.contiguous()


def positions(x):
    time = torch.arange(x.size(1), device=x.device)[:, None]
    phase = time * torch.exp(
        -math.log(10000) * torch.arange(0, x.size(-1), 2, device=x.device) / x.size(-1)
    )
    return x + torch.cat([phase.sin(), phase.cos()], dim=-1)


def pad_mask(lengths, size):
    return torch.arange(size, device=lengths.device)[None, :] >= lengths[:, None]


def encoder(width, depth):
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            width, 4, width * 4, batch_first=True, norm_first=True, activation="gelu"
        ),
        depth,
        norm=nn.LayerNorm(width),
        enable_nested_tensor=False,
    )


class ASR(nn.Module):
    """Offline baseline. Twofold stride keeps enough frames for character CTC."""

    def __init__(self, width, depth):
        super().__init__()
        self.conv = nn.Conv1d(BINS, width, 5, stride=2, padding=2)
        self.encoder = encoder(width, depth)
        self.head = nn.Linear(width, len(SYMBOLS))

    def forward(self, audio, lengths):
        x = self.conv(audio.transpose(1, 2)).transpose(1, 2)
        lengths = (lengths + 1) // 2
        x = self.encoder(positions(x), src_key_padding_mask=pad_mask(lengths, x.size(1)))
        return self.head(x).log_softmax(-1), lengths


class Acoustic(nn.Module):
    """Two voices. Predict durations and interpolate text states on a monotone time axis."""

    def __init__(self, width, depth):
        super().__init__()
        self.text = nn.Embedding(len(SYMBOLS), width, padding_idx=0)
        self.voice = nn.Embedding(2, width)
        self.encoder = encoder(width, depth)
        self.duration = nn.Linear(width, 1)
        self.decoder = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(width, BINS, 1),
        )

    def forward(self, ids, speakers, frames=None, size=None):
        mask = ids.eq(0)
        h = positions(self.text(ids)) + self.voice(speakers)[:, None]
        h = self.encoder(h, src_key_padding_mask=mask)
        durations = (F.softplus(self.duration(h).squeeze(-1)) * 8 + 1).masked_fill(mask, 0)
        total = durations.sum(1)
        if frames is None:
            frames = total.round().long().clamp(1, 1500)
            size = int(frames.max())
        # Use only target length for training, never target audio as decoder input.
        d = durations * (frames / total)[:, None]
        centers = d.cumsum(1) - d / 2
        time = torch.arange(size, device=h.device)[None, :, None] + 0.5
        logits = -0.5 * ((time - centers[:, None]) / (1 + 0.5 * d[:, None])) ** 2
        weights = logits.masked_fill(mask[:, None], -torch.inf).softmax(-1)
        aligned = positions(weights @ h).masked_fill(pad_mask(frames, size)[:, :, None], 0)
        mel = self.decoder(aligned.transpose(1, 2)).transpose(1, 2)
        return mel, total
