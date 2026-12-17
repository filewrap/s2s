# S2S evidence ledger

Version 1 · Held S3.3 baseline and isolated follow-ups

This is a record of what was tested, not a training plan or a promotion record.
**Current state: QUALITY_HOLD.** Keep the archived pilot and its gate unchanged.
Do not present code shipped, an operator-reported run, and reproduced model
quality as the same event.

## Pinned comparison inputs

- Checkpoint: private S2S Drive archive, `S3.3-Data-Pilot/25-best.pt`. Held best
  and latest both point to pilot step **10,944**, epoch 12. Best originates from
  V3 best 1,015. It is a 9,619,609-parameter ASR model, not an S2S release.
- Best checkpoint SHA-256:
  `e40f6307d16b4d95d91d42c53880638570ed359ee3a73ef19cbbe2c90bd93f1d`
- `25-train.jsonl` SHA-256:
  `1161576d71f9dff8f7bccc4e711bcf5166b80633891e158bbccd67a6d54da134`
- `25-dev.jsonl` SHA-256:
  `e9707918d6ea262ae6d7bb78b6ed186b66e1e71966a05075377a8da5bc8cdba3`
- Local use requires the corresponding `clips/` from the same archive. Train
  has 14,580 clips (8,811 Hindi, 4,523 Hinglish, 1,246 US English), about
  14/8/3 hours. Dev stays at 96 clips, 32 per group. Do not treat that dev set
  as an independent speaker test.

## Versioned results

### 25-hour S3.3 held pilot

[495f28e36fc26fdd91033b5f53984bbe61545588](https://github.com/filewrap/s2s/commit/495f28e36fc26fdd91033b5f53984bbe61545588)
added a separate S3.3 pilot seeded from held V3 best 1,015. It prepared the
25-hour data mix, isolated the pilot's state, capped training at 12 epochs,
and stopped instead of advancing when validation did not qualify. Entry:
`python -m ops.advance --pilot25`; runbook: `docs/S33-PILOT.md`.

**Measured and verified from the archived validation history.** Raw greedy
macro CER was 73.45% at 10,032 and **71.88%** at 10,944, above the **68%** gate.
At 10,944:

| Group | CER | Output/reference length | Distinct non-space symbols | Blank frames |
| --- | ---: | ---: | ---: | ---: |
| Hindi | 68.67% | 65.92% | 30 | 85.31% |
| Hinglish | 73.53% | 43.81% | 42 | 90.94% |
| US English | 73.44% | 39.98% | 8 | 88.86% |

US English also fell short of 40% output length and 10 distinct symbols.
Blank frames are not printed spaces; the distinct symbol count is not
necessarily a count of Latin letters. The gate still requires two consecutive
eligible raw validations and includes a per-language CER maximum of 78% plus
the other existing quality checks.

### Read-only decode audit

[3a1ab84bde59d0eacab45607ada1cab189846488](https://github.com/filewrap/s2s/commit/3a1ab84bde59d0eacab45607ada1cab189846488)
adds a held-25h mode to `ops/decode_check.py`, pins the checkpoint and
matching manifests, reproduces raw greedy metrics, and tests one blank/space
score adjustment selected on 72 train clips. Entry:
`python -m ops.decode_check --pilot25`; runbook: `docs/PILOT-DECODE.md`.
No weights, dashboard, or gate changes.

**Operator-reported run on the same 96 dev clips.** Subtracting 0.5 from the
blank log score, leaving space unchanged, moved macro CER **71.88% → 70.32%**
(1.56 percentage points; below the pre-set 2-point threshold).
Hindi 68.67% → 68.17%; Hinglish 73.53% → 71.76%; US English
73.44% → 71.03%. Result: **NO_CLEAR_GAIN**; the held gate does not change.

**Separate measured Hindi check.** On 64 independent FLEURS Hindi clips, the
same adjustment gave 69.10% → 68.78% CER. Deletions 38.24% → 26.05%,
substitutions 30.72% → 41.71%, insertions 0.14% → 1.02%. Many fewer deletions
were replaced by wrong characters. This is Hindi-only evidence, not evidence
for Hinglish or for promotion.

### Matched English sampling trial

[f9d5c1f3c67107cf74f9c4bdd4340b9bdf3de361](https://github.com/filewrap/s2s/commit/f9d5c1f3c67107cf74f9c4bdd4340b9bdf3de361)
adds an opt-in disposable GPU comparison. Both arms start from the same held
weights with a fresh matched optimizer and exactly 912 updates of 16 draws.
The matched control uses uniform sampling; the treatment uses 8 Hindi,
4 Hinglish, and 4 English per batch. Entry:
`python -m ops.pilot_balance`; runbook: `docs/S33-BALANCE.md`.
Neither arm writes output checkpoints, controls, or dashboard status.

**Verified offline sampler plan.** English draws: 1,247 uniform vs 3,648
balanced. Total batch draws were matched; unique clips and audio exposure were
not (25.02 h vs 26.84 h).

**Operator-reported GPU result on the same 96 dev clips, one seed.**

| Comparison | Macro CER | Hindi CER | Hinglish CER | US English CER |
| --- | ---: | ---: | ---: | ---: |
| Held | 71.88% | 68.67% | 73.53% | 73.44% |
| Uniform | 73.51% | 70.5% | 74.4% | 75.7% |
| Balanced | 73.31% | 69.7% | 73.9% | 76.3% |

Both arms regressed against the held checkpoint; balanced worsened English
versus uniform. Result: **NO_CLEAR_GAIN**. No weights selected and no promotion.
An alternate operator report (Handoff ref `1797522583800-0`, 73.26% uniform /
73.29% balanced) conflicts with the designated result above. The operator's
correction (`1797522633745-0`) explicitly excludes it. Keep the reference for
traceability only; do not pool or average its metrics with the designated run.

### Frozen acoustic probe

[ab3a12d76f124447f0fa220b459fd9773e2f0281](https://github.com/filewrap/s2s/commit/ab3a12d76f124447f0fa220b459fd9773e2f0281)
adds inference-only checks for exact PCM and manifest hashes, raw CER
reproduction, CTC frame margin, substitutions/deletions/insertions, true
versus matched wrong-target CTC likelihood, and single-versus-padded valid
logits. Entry: `python -m ops.acoustic_probe`; local mode accepts
`--checkpoint /path/to/25-best.pt --data-root /path/to/pilot-corpus`.
Runbook: `docs/S33-ACOUSTIC-PROBE.md`.

**Implementation verified, real result pending in this revision.** The
operator reported starting the pinned acoustic audit (Handoff ref
`1797522646818-0`); no terminal result has been supplied. The 74-test suite passed. An offline smoke check matched the genuine checkpoint
and manifests and correctly stopped without dev audio. A separate
manifest-only calculation found no train or dev clip within 10 CTC frames
of infeasible under the current frontend formula; this is not a logits test.
Do not infer that labels, acoustics, or batching are fixed until the real
96-clip probe is recorded.

## Append one record per future comparison

Record date; full commit, checkpoint and manifest hashes; one change against
which control; split and counts; macro and per-language raw CER, deletion and
length; measured versus operator-reported evidence; and decision against the
unchanged gate. Record failures and unmatched comparisons explicitly. Keep
audio, transcripts, credentials, private file IDs, and private logs out of the
ledger.
