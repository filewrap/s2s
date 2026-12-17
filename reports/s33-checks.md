# S3.3 · 17 December 2026

The held 9,619,609-parameter Transformer was loaded with weights-only mode. The
source SHA-256 and both manifest digests matched the constants in voice/quality.py.
The checkpoint reports 71.87786% macro greedy CER at 10,944. Only the Hindi dev
group could be replayed here. CPU greedy scoring produced 2,318 edits across
3,374 reference characters (68.70% CER) and 120.88% WER. Recorded Hindi CER
was 68.67%. No improvement is claimed.

All 14,580 training labels and 96 dev labels passed through the text and split
checks. See s33-labels.json. Exclude 308 Hindi labels containing a placeholder
(28.64 minutes including surrounding speech). Three contained only that label.
Zero text flags elsewhere does not imply correct speech labels.

Three of seven audio archives could be retrieved here. 4,519 manifest clips
passed PCM digest, mono, sampling rate, length and simple silence/clipping checks.
Four other audio archives exceeded this connector's 256 MiB per-file limit.
Kaggle uses a separate chunked download path.

Whisper small identified Hindi as dominant in 28 of 32 Hindi dev clips. Four
(1-based Hindi rows 5, 12, 26 and 28) were labeled Urdu. A second, forced-Hindi
decode had CER 26.47%, 36.67%, 28.8% and 25% respectively against their Hindi
references. These four remain unresolved. Keep all 32 in the original dev set.
On 24 convenience-sampled mixed training clips, detected dominant language was
Hindi in 23 and Urdu in one. Automatic single-pass text did not establish code
switching for any. The lab adds a second forced-language lexical screen for
Hinglish. Screen results are triage, never ground truth.

Both full-size scratch architectures completed one CPU forward/backward AdamW
step with two real recordings. Temporary models were discarded. This is a
runtime check, not an acoustic performance comparison. Full GPU training,
live notebook and Drive integration tests, independent test collection and
sub-50% quality are outstanding.
