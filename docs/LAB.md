# S3.3-A → S3.5 / Kaggle guide

This branch implements an isolated research route. It leaves the archived S3.2
and S3.3 workers and their promotion rules alone. It does not claim a trained
S3.5 release. Read [measured checks](../reports/s33-checks.md) first.

## एक बार का सेटअप

Use a private Kaggle Python notebook with Internet, a GPU and the same three
enabled secrets as the working pilot. Use S2S_CLIENT_ID, S2S_CLIENT_SECRET and
S2S_REFRESH_TOKEN. Add HF_TOKEN with approved IndicVoices access for expansion.
Never paste secret values into a cell or log. Launch only one lab worker.

Copy the cell in [kaggle_lab.ipynb](../notebooks/kaggle_lab.ipynb). The complete
path is also available as python -m ops.lab --run --hours 10.5 --until 300
from a checkout with requirements-lab.txt installed. A time budget limits
the invocation. It does not extend a Kaggle session or schedule another.

1. Open **NEW PRIVATE DASHBOARD** in the cell output. The earlier Dashboard
   line identifies the archive. Leave the old sheet untouched.
2. In the **Lab** tab change **B2** from PAUSE to RUN within ten minutes.
   If the cell has exited, set RUN and launch the identical cell again.
3. Check Lab rows 3–9 and History. A command is a request. Check worker,
   timestamp, step and Drive step to confirm progress. During an audio audit,
   step counts checked clips and Drive step counts saved decisions. During
   training these count optimizer updates. Older builds may show a dash for
   saved decisions. First setup creates
   S2S-Kaggle-v1 / S3-Lab-v1 / S2S Lab. Audio, labels and checkpoints stay
   out of the repository and public notebook outputs.
4. SAVE, VALIDATE and HALVE_LR are one-shot training requests. Wait for row
   26 to acknowledge before returning to RUN. The LR multiplier bottoms at
   1/8. PAUSE and STOP exit at a cooperative boundary. An abrupt disconnect
   reuses the last verified Drive snapshot. RESTORE_BEST saves and stops.
   Launch with --fork-best filtered (or another completed arm) in place of
   --run for a separate 912-update continuation with a fresh optimizer.
   Use RUN to re-arm. The archive is never replaced.
5. Polling targets 15 seconds between batches. Slow downloads, inference,
   checkpoint uploads and evaluations can delay it. STALE after three
   minutes warrants checking the notebook. Do not launch two sessions.
   A stale Drive lease expires after 30 minutes. Re-run the same cell on
   TIME or interruption. An interrupted shard can replay. Completed arms
   and finished tests do not retrain on relaunch.

## Experiments and holds

- --labels restores and checks the pilot, its hashes, 96 dev rows and held
  model. --audit additionally checks the audio. Both modes skip training.
  The multilingual Whisper small checkpoint and langid are QA tools only.
  A pass means screen acceptance. It is not proof of a person's language.
  Language probability below 0.5, mismatched language, or proxy CER over
  65% sends a clip to review. Mixed speech needs both Hindi and English
  lexical evidence, with a second language-conditioned pass. Thresholds
  are experimental. The screen can be biased against accents or code switches.
  Silence, clipping and low activity are simple signal checks. Overlapping
  speakers and music are not reliably detected. Do not edit original labels.
- The private audit-pilot.pt snapshot contains statuses by PCM digest.
  With restored private clips and manifests, python -m ops.listen DATA_DIR
  AUDIT_PATH LOCAL_OUTPUT.html creates an offline review page locally with
  the original dev recordings and flagged examples. Keep it private.
- --run --until compare runs a label-screened control and an audio-screened
  candidate from identical held weights with fresh AdamW for 2,736 updates
  each. They share a step budget, not necessarily the same audio hours or
  language mix. COVERAGE_HOLD after the control means less than 30 minutes
  survived in a language. Inspect the audit before another experiment.
  The filter gain flag requires at least three percentage points versus
  control and baseline on the HI/MIX mean, no primary regression and English
  within two points. This diagnostic does not decide model promotion.
- --until 25 also trains a 9.62M Transformer and 13.81M Conformer variant
  from random weights for 12 epochs each on the screened pool with the same
  ordering and time/frequency masks. No pretrained weights enter either.
  Both use stride 2 and raw greedy CTC. A single seed is exploratory.
- The expansion stages keep the exact 25 h pilot records, then add unique
  records in index order. Reuse requires an intact prior manifest signature
  and an identical full record. The single English shard provided 4.41 h in
  the pilot pool, so each stage retains its original 3 h training slice.
  If version f9ba99c stops at DATA_SHORT for English, use the updated lab
  notebook once the old job exits. Saved shards and completed 25 h arms
  are reused. Never run the versions concurrently.

| Last stage | Gross Hindi / Hinglish / English hours | Epochs | Check before proceeding |
|---|---|---|---|
| --until 50 | 32 / 15 / 3 | 8 | Better Hindi + Hinglish mean |
| --until 100 | 65 / 32 / 3 | 8 | Two valid epochs ending at best, macro CER ≤52% |
| --until 300 | 237 / 60 / 3 | 5 | Two valid epochs ending at best, macro CER ≤40% |

The 100 h command stops before the locked test. Use --until 300 for the
full route including S3.5. Each stage checks raw CER improvement and the
existing coverage and validation rules in code. These are gross targets,
not guaranteed accepted hours. Inspect individual accepted hours, WER,
empty predictions and language balance. The private HF_TOKEN needs read
access for gated Hindi shards. DATA_SHORT means sources or accepted hours
fell short. QUALITY_HOLD calls for review. Neither is a reason to erase
weights or blindly restart. A session may end well before expansion finishes.

## Independent benchmark

BENCHMARK_PENDING means the external, human-verified set still needs to be
collected. Mount it privately at /kaggle/input/s2s-benchmark or pass --benchmark
PATH. Supply benchmark.jsonl and clips/HH/SHA256.flac following the pilot
convention (HH = first two hash digits, mono 16 kHz signed little-endian PCM16
digest). Every row needs category, group, sha256, samples, source, speaker,
session, text and rights, plus true human_verified, language_verified and
speaker_disjoint attestations. Provide globally consistent speaker identities.
Mixed speech additionally needs spoken_codeswitch_verified. Other-language
controls require a two-letter language code in language. Never fill review
fields using model guesses.

| Category | Group | Clips |
|---|---|---:|
| standard | hi_in | 200 |
| conversation | hi_in | 150 |
| mixed | hinglish | 200 |
| technical | hinglish | 100 |
| accent | hi_in or hinglish | 100 |
| noise | hi_in or hinglish | 100 |
| english | en_us | 100 |
| other | other | 50 |

Require at least ten speakers per scored group, no matching PCM or normalized
prompts, and no known speaker overlap. Unknown upstream identities still need
human exclusion. The held-out set and candidate are locked by hash. The 50
other-language controls are scored for language ID only. TARGET_MET requires
raw greedy Hindi, Hinglish and three-group mean CER each strictly below 50%
on the 950 scored clips. No repeated tuning on this test set.

## Optional mobile web view

The private Lab sheet already supports the controls. For a standalone view,
bind dashboard/Code.gs and dashboard/Index.html to the **new** S2S Lab sheet
in Apps Script as Code and Index. Run setup once from the bound editor. Use
the S2S menu after reopening, or deploy as a web app restricted to **Only
myself**. Never publish the sheet, audio or OAuth material. No web deployment
is required for training.
