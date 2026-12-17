"""Scratch CTC models sharing a frontend, alphabet, padding semantics and stride."""

import torch
from torch import nn
from .models import ASR, BINS, pad_mask, positions
from .text import SYMBOLS


def ff(w):
    return nn.Sequential(
        nn.LayerNorm(w),
        nn.Linear(w, 4 * w),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(4 * w, w),
        nn.Dropout(0.1),
    )


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.first, self.last = ff(w), ff(w)
        self.attnorm = nn.LayerNorm(w)
        self.att = nn.MultiheadAttention(w, 4, dropout=0.1, batch_first=True)
        self.expand = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w * 2), nn.GLU(-1))
        self.local = nn.Conv1d(w, w, 15, padding=7, groups=w)
        self.project = nn.Sequential(
            nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, w), nn.Dropout(0.1)
        )
        self.norm = nn.LayerNorm(w)

    def forward(self, x, mask):
        x = x + 0.5 * self.first(x)
        q = self.attnorm(x)
        x = x + self.att(q, q, q, key_padding_mask=mask, need_weights=False)[0]
        local = self.expand(x).masked_fill(mask.unsqueeze(-1), 0)
        x = x + self.project(self.local(local.transpose(1, 2)).transpose(1, 2))
        return self.norm(x + 0.5 * self.last(x)).masked_fill(mask.unsqueeze(-1), 0)


class ConformerCTC(nn.Module):
    def __init__(self, width=256, depth=9):
        super().__init__()
        self.conv = nn.Conv1d(BINS, width, 5, stride=2, padding=2)
        self.layers = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, len(SYMBOLS))

    def forward(self, audio, lengths):
        audio = audio.masked_fill(pad_mask(lengths, audio.size(1)).unsqueeze(-1), 0)
        x = positions(self.conv(audio.transpose(1, 2)).transpose(1, 2))
        lengths = (lengths + 1) // 2
        mask = pad_mask(lengths, x.size(1))
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(x).log_softmax(-1), lengths


def build(cfg):
    if cfg["symbols"] != SYMBOLS or cfg["task"] != "asr":
        raise ValueError("Unexpected alphabet")
    cls = {"conformer": ConformerCTC, "transformer": ASR}[cfg["architecture"]]
    return cls(cfg["width"], cfg["depth"])


def augment(item, seed):
    x, y, g = item
    x = x.clone()
    rng = torch.Generator().manual_seed(seed)
    for axis, width in [(0, min(30, len(x) // 10)), (1, 8)]:
        n = int(torch.randint(width + 1, (1,), generator=rng))
        offset = int(torch.randint(x.size(axis) - n + 1, (1,), generator=rng))
        x.narrow(axis, offset, n).zero_()
    return x, y, g
