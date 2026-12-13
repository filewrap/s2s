# Building his own dedicated Hindi live voice model — time + money research
Date: 2026-12-13. 22 search workers, search only, no testing/signups. Facts sourced; estimates marked [EST].

## TIME + MONEY TABLE (three routes)

| | A. Pipeline mix, no training | B. Fine-tune dedicated Hindi STT+TTS | C. True voice-to-voice model |
|---|---|---|---|
| What | sherpa-onnx Nemotron 3.5 streaming Hindi STT (or IndicConformer int8) + LLM + Kokoro/Piper Hindi TTS, glued by Pipecat/LiveKit, self-hosted VPS/Qualia | Fine-tune Whisper-small/medium or IndicConformer on Hindi data + Kokoro (kikiri recipe) or IndicF5/Chatterbox-hi voice on Rasa/SYSPIN; then same pipeline | Modular: LLaMA-Omni2-style (Whisper encoder + Hindi LLM + speech decoder, 200k synthetic dialogues). Native full-duplex: Moshi Hindi (J-Moshi recipe) |
| Calendar, solo part-time [EST] | 1–2 weeks to working live Hindi; demo in days | 3–6 weeks (data prep + 2–3 training iterations + eval) | Modular: 2–4 months. Moshi Hindi: 6–12 months, data project first |
| GPU hours | 0 | STT 2–40 (small 135h data = 98 min on 4090, reported; medium 1,000h ≈ 36h [EST]); TTS 7–13 (Kokoro 10h data ≈ 7h L40S reported; IndicF5 adapter 10h on 2×T4 reported) | Modular: 4 GPUs × ~3 days ≈ 300 GPU-h [EST from LLaMA-Omni 65h on 4×L40]. Moshi: ~1,000–2,000 H100-h [EST] + 60k h Hindi audio scrape |
| Money, free route | ₹0 (existing VPS/Qualia; CPU inference) | ₹0 on Kaggle 30 GPU-h/week T4×2 + Colab T4; Modal $30/mo credit if card on file | Modular: ₹0 only stretched over months of Kaggle weeks — impractical; realistic paid. Moshi: not free |
| Money, paid route | ₹0–VPS only | 4090 $0.34/h RunPod Community: whole route ≈ $5–25 total. A100 spot $0.80/h | Modular ≈ $100–400 (4090/A100 spot). Moshi ≈ $2,000–5,000+ GPU alone [EST], data curation dominates |
| Quality / latency expected | STT Hindi FLEURS WER ~7–8% streaming (Nemotron, vendor) / IndicConformer ~10–14% clean, 25%+ noisy; TTS Kokoro Hindi grade C thin, Piper fast robotic; e2e 600–1,000ms optimized, p95 1.2–1.5s | STT WER mid-teens Indic-norm realistic (IndicWhisper avg 13.6% Vistaar); TTS MOS ~3.7–4.0 achievable (IndicF5 reported); same pipeline latency | Modular half-duplex ~600ms claimed class, voice = TTS quality. Moshi full-duplex ~200ms class but Hindi quality below English Moshi (J-Moshi precedent) |
| Biggest risk | Endpointing/turn-taking tuning; Kokoro Hindi voice quality; Hinglish script handling | Data prep human time (proofread 4–10h per 10h audio); license traps (XTTS/F5 NC); overfit synthetic | Hindi stereo dialogue data does not exist open; synthetic dependency; months of engineering |

## Key facts behind the table

### Data exists, free, licensed
- STT Hindi: ULCA ~2,399h transcribed (per-dataset license), IndicVoices Hindi ~376h+ CC-BY, Kathbath ~150h, GramVaani 100h labelled telephone, MUCS Hinglish 90h CC-BY-SA, Common Voice 15.7h CC0.
- TTS Hindi studio: SYSPIN ~50h/speaker CC-BY, Rasa 27h F + 24h M CC-BY gated, IndicVoices-R Hindi 72h CC-BY.
- Solo proof: Indic Tiny TTS Hindi from scratch, 16h Rasa, ~10h on 1×T4, CPU realtime. LetsVoice Hinglish fine-tune one evening on RTX 3060 laptop. goonj Kokoro Hindi 10h synthetic, 7h L40S.

### Free GPU reality Dec 2026
- Kaggle ~30 GPU-h/week 2×T4 16GB, 12h sessions — the one countable free training quota.
- Colab free T4 ≤12h, unpublished throttling. Modal $30/mo recurring credit (card on file). Lightning grant uncertain/withdrawn. HF ZeroGPU 5 min/day inference only. SageMaker Studio Lab closed to new users.
- Paid: 4090 $0.34/h RunPod Community / $0.37 Vast spot; A100 80GB $0.80 spot / $1.39 RunPod; H100 $2.00 spot / $2.69 RunPod.

### License traps (decide before training)
- Safe commercial: Whisper/IndicWhisper/IndicConformer MIT, Kokoro Apache-2.0, Chatterbox-hi MIT, IndicF5 MIT-tagged gated (provenance caveat vs F5 NC base), Indic Parler Apache-2.0; datasets CC0/CC-BY above.
- Blocked commercial: XTTS-v2 CPML (model + outputs NC), stock F5-TTS weights CC-BY-NC, MMS/Seamless NC, Emilia NC.
- Synthetic teachers: Gemini/Sarvam/ElevenLabs terms bar training use. Clean teachers: IndicF5 + Indic Parler + Kokoro. Synthetic ≤50% mix, final fine-tune on real.

### Hinglish
- Pick one script convention (mixed Devanagari+Latin recommended). Code-switch fine-tune roughly halves WER (~30% → 11–14%). Never feed Roman Hinglish raw into Devanagari TTS — transliterate + override lexicon.

### Deployment on his hardware
- Qualia/VPS CPU: sherpa-onnx int8 RTF ~0.04–0.06, Piper Hindi RTF 0.05–0.15, Kokoro fp16 RTF ~0.18–0.3 modern CPU, faster-whisper small int8 viable 4 vCPU. 2 vCPU/4GB floor for light stack; 4 vCPU/8GB comfortable.
- Bhashini free APIs PoC-only; IndiaAI compute subsidy needs DPIIT/student/researcher eligibility — not an individual route today.

## Recommendation [EST, from facts above]
Route A first (1–2 weeks, ₹0) to have live Hindi working; Route B next (3–6 weeks, ₹0 Kaggle or ~$5–25 paid) for his dedicated voice + better STT; Route C modular only if A+B latency/quality fails him; Moshi Hindi is a data-collection project, not a solo part-time build.
