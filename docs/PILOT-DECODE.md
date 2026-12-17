# Read-only S3.3 decode audit

From this checkout, in the same credentialed environment used for S3.3:

```sh
python -m ops.decode_check --pilot25
```

If the exact prepared corpus is still available locally, add
`--data-root /path/to/corpus` to avoid downloading the Drive archives.
The directory must contain the matching `25-train.jsonl`, `25-dev.jsonl`, and
the corresponding `clips/`. Otherwise the audit restores the archives into
temporary local storage. Existing Drive authorization is required; the audit
does not change the dashboard, remote state, or checkpoints.

This audit is for the held pilot at step 10,944, seeded from V3 best 1,015.
It verifies the archived best checkpoint and both manifest hashes. It selects
one small blank/space adjustment on 72 training clips, then compares that
adjustment with unchanged greedy decoding on the original 96 validation clips.
English output length, deletions, blank frames, emitted spaces and Latin-letter
coverage are distinct measures.

Treat BASELINE_MISMATCH as a stop, and DECODE_GAIN as a result to verify on
independent audio, not as a change to the training gate or permission to run
S3.4. This command never trains or promotes a checkpoint.
