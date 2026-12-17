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

## Run receipt: Held S3.3 acoustic probe

Append to the [v1 evidence ledger](https://github.com/filewrap/s2s/commit/6d12e386318597f0e0b039b4c228de5dff1ff502); do not replace its pending-state record.

Musie reported completion of run `383095748` (Handoff `1797523109402-0`).
The run restored the archived data from Drive, used the exact probe commit
`ab3a12d76f124447f0fa220b459fd9773e2f0281`, and finished in **222.651 s**.
It audited held checkpoint **10,944** on 96 unchanged dev clips, 32 per group.

| Language | Greedy CER | Substitution / deletion / insertion | CTC slack, min / median frames | True target lower CTC NLL | Median wrong − true NLL per symbol |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hindi | 68.70% | 34.26% / 34.26% / 0.18% | 226 / 392 | 23/30 | +0.0928 |
| Hinglish | 73.53% | 17.22% / 56.25% / 0.06% | 99 / 208.5 | 21/30 | +0.2441 |
| US English | 73.44% | 13.39% / 60.05% / 0.00% | 151 / 321 | 18/30 | +0.0489 |

Every group had zero padded-evaluation mismatches, impossible or near-limit
CTC alignments (at most 10 slack frames), ties, and nonfinite pairs. Two of
32 clips per group had no eligible wrong target. Positive NLL differences
favor the true target; they do not verify the reference transcript. The
observed deletion burden is not explained by insufficient CTC frames or
the tested padding path on these clips. The audit did not train, change the
archive, validate label correctness, or change **QUALITY_HOLD**.

**Separate preparation attempt: blocked before execution.** Musie reported
the archive notebook showed **Failed to save draft** twice (Handoff
`1797523388849-0`). No preparation run started; this is not a model or
checkpoint failure. A separate private, disposable notebook is proposed for
a retry, without editing the archived notebook or changing the held model.
It has not been run.

Dot posted the one-shot private-notebook fallback in Handoff `1797523823207-0`. At this ledger revision, execution and preparation results are unconfirmed. No new CER or checkpoint promotion.

## Correction receipt: S3.3 audit and preparation provenance

Append to the existing receipts; do not delete or overwrite either report.

Musie's correction (Handoff `1797523908942-0`) reports that, at 21:40–21:42
IST, the original notebook view still showed run `383095748` as a running
CPU draft. The second cell was pinned to `ab3a12d`, and visible output stopped
at **restore 2/8**, with no terminal result or error. No preparation cell was
visible. It is unresolved whether the earlier completion and save-blocker
reports refer to a duplicate run or a mismatched UI/run view. Retain the
earlier numbers as **operator-reported, unreconciled**; do not use them for
training or promotion decisions.

The separate private CPU fallback stopped before inserting or executing a
cell because the new notebook did not have approved `HF_TOKEN` access
(Handoff `1797524463274-0`). No training or data output was produced.

The last observed **S2S Live** entry is unchanged: December 15 at 13:05:50 IST,
step 10,944, **Paused / QUALITY_HOLD**. `B2=RUN` is a control setting, not a
heartbeat or proof that a job started.
