# What this pilot decides

## Product target

- Understand Hindi, conversational Hindi–English switching and English. Answer in Hindi or Hinglish. English transcripts are recognition labels, never a request to add an English output voice.
- Two initial Hindi speakers, `hi_F` and `hi_M`. A consented custom voice can follow. Speaker IDs alone do not enable cloning.
- Train, resume, run and listen before building an API. The existing VPS, a friend's storage and a large personal Drive are optional. No architecture or quality ceiling is set by those machines.

## Decisions

| Stage | Implemented now | Reason and next decision |
|---|---|---|
| S0 | CPU or single GPU, CLI, notebook, atomic save and resume, tests | Validate the exact experiment before spending a scarce GPU window. A host's LLM tokens/s does not predict ASR training throughput. |
| S1 | Pinned HF files, train-only selection, FLAC, hashes and manifests | Reproduce a small subset and avoid copying entire corpora into Git. [Data terms](DATA.md) follow each source. |
| S2 | Mixed-script character vocabulary, Unicode handling, Hindi number and time expansion, small pronunciation dictionary | Keep Latin words in ASR. Provide a separate spoken form for TTS. Unknown Latin words are retained. Romanized Hindi, contextual schwa deletion, ambiguous numbers and English pronunciation remain open. |
| ASR experiment | Convolution plus offline Transformer and CTC, random weights | No forced aligner or precomputed timestamps. Check blank collapse on tiny data before scaling. This is not a streaming Conformer. |
| TTS experiment | Speaker embeddings, text Transformer, predicted soft monotonic durations, frame decoder | Exercise both speaker paths and length prediction without an external pretrained aligner. A small diagnostic model can fail to learn alignment. Compare to an independently trained VITS or duration-based model and train a waveform decoder before a voice-quality claim. |

## Why existing models are separate

[Whisper](https://github.com/openai/whisper) and [IndicF5](https://huggingface.co/ai4bharat/IndicF5) are useful future comparisons on the same held-out inputs. Installing their trained weights would change the from-scratch experiment. [Human-1](https://huggingface.co/VoiceArena/Human-1) is useful for Hindi turn-taking research and builds on an existing model. Training from scratch is a project constraint, not evidence of higher quality. We reuse PyTorch, published ideas, licensed recordings and standard signal processing. No teacher-generated audio or downloaded model weights enter these two runs.

## When an accelerator is available

1. Before starting the timed allocation, verify the data and checkpoint restore. Use one account per service as allowed. Do not rotate accounts for extra GPU time.
2. Check the GPU model, actual VRAM, session duration and persistent storage. Start with the notebook. Record samples/s, step time, peak allocation and the duration of checkpoint writes. CPU timing here excludes audio preparation and cannot predict a different GPU.
3. First prove that a fixed handful of clips can be deliberately memorized. Inspect the decoded transcript and blank rate, both speaker outputs, and predicted lengths. If CTC stays blank or durations collapse, fix the cause before spending the rest of the session.
4. Only then expand data and compare widths/depths at matched training budgets. Use unseen speakers for STT, independent texts for TTS, WER/CER by language and human listening by voice. Keep time, names and numbers as separate checks. Create a fresh output directory for every incompatible change.
5. Add consented Hindi/Hinglish conversational data, including English requests paired with Hindi or Hinglish answers. STT and TTS examples alone do not teach meaning or response generation. Train and evaluate a response model, then compare a cascade to joint training on paired dialogue. Preserve separate STT and TTS endpoints as testable tasks. Full duplex needs overlapping channels and interruption tests.
6. Export checkpoints before shutdown. Use a private, permissioned destination for any later remote backups. A second server is optional. Do not publish other people's recordings or access keys.
