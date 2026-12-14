# Pilot data and attribution

The catalog in [sources.json](../voice/sources.json) pins the upstream paths, revisions, licenses, byte counts and SHA-256 digests. Only the training split is sampled. The 160-record pilot is for testing data and training mechanics. It is too small and too biased to measure generalization. No recording is a pre-trained weight.

| Local group | Source and credits | Terms |
| --- | --- | --- |
| hi_in, en_us | [Google FLEURS](https://huggingface.co/datasets/google/fleurs), Alexis Conneau et al., [FLEURS, Few-shot Learning Evaluation of Universal Representations of Speech](https://arxiv.org/abs/2205.12446). Hindi and US English train files. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| hinglish | [MUCS 2021, Hindi-English subtask 2, OpenSLR 104](https://www.openslr.org/104/), MUCS organizers and Spoken Tutorial contributors. [Parquet split by dianavdavidson](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish-traintestblindsplit), first train file only. | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) applies to these clips and adapted records. Keep this group identifiable. |
| hi_F, hi_M | [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) by Praveen Srinivasa Varadhan, Ashwin Sankar, Giri Raju and Mitesh M. Khapra (Interspeech 2024). [Sulabh Katiyar, indic-tts-mini-24k](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-mini-24k) via [the prepared corpus](https://huggingface.co/datasets/sulabhkatiyar/indic-tts-multilingual-prepared). Only the two Rasa Hindi voices, index and first shard of each. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Other parts of the collection have different terms. |

Upstream TTS preparation includes filtering, text normalization, resampling and conversion to 24 kHz. This project selects subsets, checks the upstream splits, mixes down channels, resamples where needed and stores 16-bit mono FLAC (16 kHz for STT, 24 kHz for TTS). Transcripts have a raw field and a separate normalized training target. Preserve credits and the applicable terms on reuse. No endorsement by the speakers or original publishers is implied.

## Handling and limits

- One local source cache can serve several runs. A partial download can resume if the host honors HTTP range requests. Final size and SHA-256 must match. The trainer reads the local FLAC subset and validates its PCM fingerprints. No data, credentials, weights or private paths are pushed by the trainer.
- Audio outside 1–12 seconds, nonfinite values, near silence and excessive clipping are filtered. Hashes remove repeated PCM, and identical normalized prompts within each group are skipped. MUCS uses a seeded round-robin over the available speaker IDs. FLEURS speaker IDs are unavailable in this loader. Avoid reporting speaker-independent scores on these clips.
- The English group covers US English. Add Indian-accented English before judging English input. MUCS is technical speech, so add consented everyday code-switching. For later scale consider [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) and [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) after accepting their conditions. Keep [LAHAJA](https://huggingface.co/datasets/ai4bharat/Lahaja) for an independent evaluation.
- For larger experiments, build new immutable manifests, isolate speaker/session and prompt leakage, and use sharded loading. The pilot trainer precomputes features in RAM. Do not point it at hundreds of hours.

## S3 evaluation and practice features

[Probe sources](../voice/eval_sources.json) pin the first FLEURS test shards for Hindi and US English and the first MUCS test shard from the same publishers cited above. The 36 test recordings are retrieved only for evaluation. The original pilot still uses train-only sampling. User audio is not part of this run.

The compact practice file `checkpoints/s3/six.npz` holds normalized 80-bin log-Mel features and character labels from these public training examples. It is a transformed selection under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with the original FLEURS and MUCS credits above. No endorsement is implied.

| Source | Training IDs |
|---|---|
| FLEURS Hindi | 10515483002929390667.wav, 10215529999081655569.wav |
| MUCS Hindi-English | 116077_xDrH2GG7J8zvYJbX_0056, 109686_HILoR2Or4G6QybRM_0002 |
| FLEURS US English | 10064500262384950128.wav, 100511566475978219.wav |
