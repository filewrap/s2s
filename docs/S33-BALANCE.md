# S3.3 balanced-English A/B

A separate, opt-in experiment for the held S3.3 best checkpoint at step 10,944.
It does not run automatically, resume any job, change the corpus, upload weights,
alter Drive or the dashboard, or promote the model. Run only on a GPU Musie has
approved for this test, with this checkout and PyTorch dependencies available.

Use the verified `25-best.pt` and an already-extracted local corpus containing the
exact `25-train.jsonl`, `25-dev.jsonl`, and `clips/`. The local-input command does
not fetch data, use credentials, or need network access.

```sh
python -m ops.pilot_balance --checkpoint /path/to/25-best.pt --data-root /path/to/corpus --plan-only
python -m ops.pilot_balance --checkpoint /path/to/25-best.pt --data-root /path/to/corpus --minutes 45
```

If those artifacts are not already local, use the existing S2S Drive
credentials on Musie's GPU notebook and run this instead:

```sh
python -m ops.pilot_balance --restore-drive --minutes 45
```

This uses the read-only pilot snapshot path to restore the exact held checkpoint,
manifests and audio to a disposable scratch directory. It neither acquires a
Drive lease nor changes any remote state. The time limit includes the download;
allow free scratch space for the corpus and one additional archive at a time.
The parent removes the scratch directory when the worker exits.

The first local-input command checks checkpoint and manifest SHA-256 and shows the exposure
counts without accessing audio. The GPU command then checks the actual PCM
against manifest hashes and reproduces the held checkpoint's original raw
CTC metrics on the 96 unchanged dev clips. It stops on mismatch instead of
training. A parent process kills the worker after the given 1–60 minute cap.
There is no resume state. A timeout, missing artifact, incomplete arm, or
failure is not a paired result.

Both arms initialize from the identical held weights and identical fresh AdamW
optimizer (learning rate 0.00015, no weight decay), with the same batch and
microbatch size, seed, and 912 updates. Uniform uses the standard next-epoch
order and pads its one short batch with deterministic repeats to match total
draws. The balanced arm draws 8 Hindi, 4 Hinglish, and 4 English samples per
batch, cycling randomly shuffled language pools when needed. Equal draw counts
do not imply equal audio duration or unique-clip counts; the plan prints both.

Use the final paired macro and per-language greedy CER, length, blank/space,
and symbol counts. The screen labels a result promising only when English CER
improves by at least 2 percentage points, English reaches the current length
and symbol minimums, macro CER does not worsen, and neither other language
worsens by more than 1 point. These are pilot comparison criteria, not a new
promotion gate. One seed and the original dev set cannot establish
generalization; any gain still needs independent evaluation.
