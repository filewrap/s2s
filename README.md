# s2s / हिंदी और Hinglish

**[Colab पर वॉर्म‑अप खोलें](https://colab.research.google.com/github/filewrap/s2s/blob/main/notebooks/warmup.ipynb)** · [Notebook](notebooks/warmup.ipynb) · [Sources and credits](docs/DATA.md) · [Design decisions](docs/PLAN.md)

हिंदी, Hinglish और English सुनकर हिंदी या Hinglish में जवाब देना हमारा लक्ष्य है। पहले दिन से एक महिला और एक पुरुष आवाज़ रखी गई है। अभी दो अलग प्रयोग चल रहे हैं। पहला आवाज़ से टेक्स्ट निकालता है, दूसरा टेक्स्ट और आवाज़ की ID से ध्वनि के पैटर्न सीखता है। बातचीत और पूर्ण speech-to-speech मॉडल अभी बाकी हैं।

## कल का पहला रन

1. Colab में ऊपर का लिंक खोलें। यदि आपके पास `S2S-Pilot-160.zip` है तो बाएँ Files पैनल में यही मूल ZIP अपलोड करें। इसे खोलने की ज़रूरत नहीं है।
2. **Runtime → Run all** दबाएँ। ZIP मिलने पर दोनों मॉडल अपने 30वें स्टेप से 40वें तक चलेंगे। नाम बदलने पर ऊपर `PILOT` में पूरा पथ दें। Kaggle में notebook import करके Internet चालू करें।
3. अंत में `s2s-resume.zip` को अपने पास रखें। नए सेशन में मूल pilot ZIP और अपनी resume ZIP अपलोड करें। `RESTORE` में resume ZIP का पथ रखें और `TARGET` को 40 से ऊपर करें। मौजूदा स्थानीय checkpoint को प्राथमिकता मिलेगी।

मूल ZIP के बिना पहली बार लगभग 4.69 GB के सार्वजनिक स्रोत डाउनलोड होंगे। 7 GB खाली डिस्क रखें। केवल दोनों आवाज़ों के प्रयोग के लिए `MODE = "tts"` पर लगभग 1.05 GB लगेगा। डाउनलोड रुकने पर वही सेल दोबारा चलाएँ। अस्थायी मशीन हटने पर स्थानीय डेटा मिट सकता है। CPU पर्याप्त है। पहला रन सफल होने से पहले उधार का GPU समय खर्च करने की ज़रूरत नहीं है।

## Local quick start

Python 3.12 and PyTorch 2.8 CPU were used locally. On a GPU machine use a PyTorch build compatible with that machine. Run from the repository root in an isolated environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m voice.prepare --count 32
python -m voice.train asr --steps 10
python -m voice.train asr --steps 40 --resume
python -m voice.train tts --steps 40
```

Alternatively, in a fresh checkout after installation, use the private pilot bundle to continue the two locally trained checkpoints.

```bash
python -m voice.pilot /path/to/S2S-Pilot-160.zip
python -m voice.train asr --steps 40 --resume
python -m voice.train tts --steps 40 --resume
```

Pass `--data-only` to the pilot importer for a fresh initialization in a clean directory. The ZIP fingerprint is checked before extraction. The repo contains no audio or model weights. The original [research note](hindi-voice-model-build-2026-12-13.md) is preserved.

```bash
python -m voice.run runs/asr.pt --audio /path/to/short.wav
python -m voice.run runs/tts.pt --voice hi_F --text 'कल की meeting कब है' --wav runs/f.wav
python -m voice.run runs/tts.pt --voice hi_M --text 'कल की meeting कब है' --wav runs/m.wav
```

**Expect empty text or noise at this stage.** These commands verify tensor shapes, file decoding and the inference route. Use low playback volume. Griffin-Lim is a diagnostic waveform reconstruction. There is no trained neural vocoder yet.

## Results from the first local CPU run

| Experiment | Data | Parameters | Loss at step 1 → 30 |
|---|---|---:|---:|
| ASR / CTC | 96 clips, 744.26 s | 277,209 | 17.76438 → 4.11658 |
| Two-voice acoustic model | 64 clips, 371.00 s | 338,961 | 2.29747 → 1.82575 |

These are training losses on different objectives. They are not WER, intelligibility or quality scores. The first training clip decoded to empty text at step 30. The CPU weights of each interrupted run matched its uninterrupted 30-step control exactly. GPU reproducibility can differ. The portable archive contains the 30-step states and credits. No paid resources, provider logins or private-server credentials are needed for the data.

Checkpoints save model, AdamW state, step, vocabulary, manifest hash, architecture, batch and RNG. The deterministic sampler reconstructs batch order from the step. Resume rejects changed data or architecture. Use a separate `--out` directory for new experiments. `--steps` is a total target. Defaults checkpoint every 10 steps and at the end. For real training, set `--out` to storage that survives the session or export while the machine is still available.
