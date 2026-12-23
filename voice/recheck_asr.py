"""Pinned, local, reference-blind listeners. Never upload recordings or use remote code."""

from pathlib import Path

import torch

from ops.cloud import sha
from voice.corpus import Hold

TURBO = "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a"
CTC = {
    "hi": (
        "theainerd/Wav2Vec2-large-xlsr-hindi",
        "5840cb557ebf26e6eca5dd99b1d2956eac54cff9",
        "c9469047fff51aa63e2ac40bdcef19ad5a5ab62fdfa04d14c05840e7398d1532",
    ),
    "en": (
        "facebook/wav2vec2-base-960h",
        "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
    ),
}


def listener(kind, device, folder=None):
    if kind == "turbo":
        import whisper

        name = "large-v3-turbo"
        if whisper._MODELS[name].split("/")[-2] != TURBO:
            raise Hold("Whisper revision changed")
        if folder:
            name = str(Path(folder) / (name + ".pt"))
            if sha(Path(name)) != TURBO:
                raise Hold("Whisper weights mismatch")
        model = whisper.load_model(name, device=device).eval()

        @torch.inference_mode()
        def decode(audio):
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(audio), n_mels=model.dims.n_mels
            ).to(device)
            options = whisper.DecodingOptions(
                without_timestamps=True, fp16=device == "cuda", temperature=0
            )
            features = model.encoder((mel.half() if options.fp16 else mel)[None])
            _, probs = model.detect_language(features)
            out = whisper.decode(model, features, options)[0]
            return {
                "text": out.text,
                "language": out.language,
                "confidence": float(probs[0][out.language]),
                "no_speech": out.no_speech_prob,
            }

        return decode
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    repo, ref, digest = CTC[kind]
    if folder:
        path = Path(folder) / kind
    else:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                repo,
                revision=ref,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "preprocessor_config.json",
                    "vocab.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                ],
            )
        )
    if sha(path / "model.safetensors") != digest:
        raise Hold("CTC weights mismatch")
    processor = Wav2Vec2Processor.from_pretrained(path, local_files_only=True)
    model = (
        Wav2Vec2ForCTC.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        )
        .to(device)
        .eval()
    )

    @torch.inference_mode()
    def decode(audio):
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to(device)
        ids = model(**inputs).logits.argmax(-1)
        return processor.batch_decode(ids)[0]

    return decode
