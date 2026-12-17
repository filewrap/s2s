# Read-only S3.3 acoustic probe

Use this on the held step-10,944 checkpoint and its unchanged 96 dev clips.
The command runs frozen inference on CPU. It prints aggregate metrics only.
It does not train, save weights, change the quality gate, run Kaggle jobs, or
change Drive state or the dashboard.

With a matching local corpus and the archived checkpoint:

```sh
python -m ops.acoustic_probe --checkpoint /path/to/25-best.pt --data-root /path/to/pilot-corpus
```

The local corpus must contain both `25-train.jsonl` and `25-dev.jsonl` plus the
original dev FLACs under `clips/`. Checkpoint and manifests are hashed; the
probe checks the actual PCM hashes of all 96 dev clips. Without local weights,
`python -m ops.acoustic_probe` reuses the existing read-only Drive snapshot path
and private authorization in the configured environment. It stages data in a
temporary local directory. Adding `--data-root` to the Drive form can reuse a
matching prepared local corpus; it may otherwise restore multiple gigabytes.

The probe first reproduces the saved raw greedy CER and output diagnostics, or
stops with `BASELINE_MISMATCH`. It then prints substitutions, deletions and
insertions as percentages of reference characters, and the minimum/median
available CTC frames beyond those required by the reference. CTC requires an
extra frame between adjacent repeated symbols. A shortage can prevent learning
the full target; a large positive margin rules out this hard capacity limit,
not other acoustic or label issues.

On the same clip, the probe scores the real target and a different target from
the same language, preferring the same source if supplied, then similar target
length and script mix. The pair is chosen before using model scores. It reports
how often the real target had lower CTC negative log likelihood per symbol,
and the median wrong-minus-real gap. No-match and nonfinite pairs are counted
separately. Likelihood separation is not proof that source transcripts are
correct and should not decide a training run by itself.

Finally, it compares only valid frames for individually scored audio and
mixed-length padded pairs. It reports tolerance failures and maximum numerical
delta, not recordings, transcripts, per-clip scores, or source IDs. If margins
and padding are sound, investigate a private bilingual review of high-deletion
clips against controls, or a separately frozen train/independent-test probe,
rather than re-running the failed sampler or changing stride blindly.
