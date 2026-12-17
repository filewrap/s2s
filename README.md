# s2s / हिंदी और Hinglish

**[S3.3-A → S3.5 · Private Kaggle Lab](docs/LAB.md)** · [Run cell](notebooks/kaggle_lab.ipynb) · [Measured checks](reports/s33-checks.md)

**[V2 QUALITY_HOLD और best 2030 के बाद V3](docs/V3.md)** · [Notebook](notebooks/kaggle_v3.ipynb)

**[Recovery 2175 के बाद एक Kaggle सेल से S3.5 तक](docs/ADVANCE.md)** · [Notebook](notebooks/kaggle_advance.ipynb)

**[Step 725 पर रुके मॉडल के लिए अलग रिकवरी सेल](docs/RECOVERY.md)** · 6/6 Microfit के बाद का प्रयोग।

**[Colab में खोलें](https://colab.research.google.com/github/filewrap/s2s/blob/main/notebooks/warmup.ipynb)** · [S3 results](docs/S3.md) · [Data and credits](docs/DATA.md) · [Plan](docs/PLAN.md)

हमारा लक्ष्य है हिंदी, Hinglish और English सुनकर हिंदी या Hinglish में जवाब देना। दो हिंदी आवाज़ों के लिए शुरुआती acoustic model है। अभी खुली बातचीत और स्पष्ट synthesized speech बाकी हैं।

## Kaggle और Google Drive

**[ट्रेनिंग शुरू हो चुकी है? यहाँ से आगे बढ़ें](docs/HANDOFF.md)** · लाइव प्रगति, रुकने का कारण, बैकअप, रिकवरी और Daily शेड्यूल।

**[FLAC files 0 या OAuth error के लिए दस अलग सेल](docs/RESCUE.md)** · [रिकवरी notebook](notebooks/kaggle_rescue.ipynb)

**[रुकी हुई सेल, Drive सेटअप और रिकवरी](docs/DRIVE.md)** · [पहली जाँच](notebooks/kaggle_drive.ipynb) · [तीन दिन की CPU ट्रेनिंग](notebooks/kaggle_daily.ipynb)

निजी Google Sheet से प्रगति देखें और B2 में PAUSE लिखकर worker रोकें। एक बार अपने खाते की अनुमति देना ज़रूरी है। Kaggle का quota और session सीमा लागू रहेंगी।

## एक अकाउंट पर Kaggle

**[Kaggle में S3.2 शुरू करें](docs/KAGGLE.md)** · पहले CPU से डेटा तैयार करें। फिर उसी private notebook में GPU पर 100 स्टेप और उसके बाद checkpoint से आगे चलाएँ। प्रगति notebook में दिखेगी। ZIP या VPS की ज़रूरत नहीं है।

## S3.2–S3.5 · लगातार GPU ट्रेनिंग

**[सेटअप और रिकवरी गाइड](docs/CONTINUOUS.md)** · [फ़ोन और डेस्कटॉप के डैशबोर्ड की झलक](docs/training-dashboard.png)

Linux GPU सर्वर पर Hindi, Hinglish और English की speech recognition के लिए 5 → 25 → 100 → 300 घंटे का क्रम है। 500 घंटे वैकल्पिक हैं। पहली बार 5 घंटे के लिए `bash ops/install.sh 5` चलाएँ। पहले से दोनों डेटा स्रोतों का एक्सेस हो और पूरा क्रम चलाना हो तो `bash ops/install.sh 300` चुनें। अगला चरण तभी खुलेगा जब अलग रखे डेटा पर जाँच पास हो। अभी नया मॉडल CPU पर शुरुआती जाँच तक पहुँचा है।

## Colab में पुराना पायलट बिना ZIP के

Colab में ऊपर का लिंक खोलकर **Runtime → Run all** करें। पुरानी notebook की कॉपी इस्तेमाल कर रहे हैं तो नया लिंक खोलें। कोई ZIP, Google Drive, secret या GPU आवश्यक नहीं है। डिफ़ॉल्ट रन छह अभ्यास क्लिप के features पर असली decoding करता है, 36 अलग क्लिप के दर्ज परिणाम दिखाता है और 1,600 स्टेप का STT checkpoint लोड करता है। यह अतिरिक्त ट्रेनिंग शुरू नहीं करता।

- अभ्यास वाले छह वाक्यों पर 6/6 सही। ये मॉडल को याद हो गए हैं।
- 96 क्लिप वाले अलग प्रयोग में 36 नई क्लिप पर 0/36 पूरे सही। इसे सामान्य speech recognition के लिए इस्तेमाल करना अभी बहुत जल्दी है।
- आगे ट्रेनिंग चलानी हो तो पहले cell में `EXTRA_STEPS = 100` चुनें। `TASK = "asr"` या `"tts"` तय करता है कि कौन सा मॉडल चलेगा। सार्वजनिक स्रोत अपने आप डाउनलोड होंगे। GPU कोटा तभी इस्तेमाल करें जब उसकी ज़रूरत हो।

### अगली बार अपने आप सेव करना

रेपो के मालिक के लिए वैकल्पिक विकल्प है। [Fine-grained GitHub token](https://github.com/settings/personal-access-tokens/new) को सिर्फ़ इस रेपो पर Contents read/write अनुमति दें। Colab के Secrets में इसका नाम `S2S_GITHUB_TOKEN` रखें और इस notebook को access दें। इसे chat, Git या किसी cell में न लिखें। भरोसेमंद कोड की समीक्षा के बाद `SYNC=True` करें। हर 100 अतिरिक्त स्टेप और आखिरी स्टेप पर चुना मॉडल [colab-checkpoints](https://github.com/filewrap/s2s/tree/colab-checkpoints/pilot) में सेव होगा। अगली बार इसी विकल्प से नया checkpoint मिलेगा। यह branch सार्वजनिक है। सिर्फ़ इसी सार्वजनिक पायलट के लिए प्रयोग करें। SYNC बंद होने पर काम केवल मौजूदा runtime में रहता है।

## Local verification

Python 3.12 and PyTorch 2.8 CPU were tested. The default demo uses repository snapshots and no external training corpus.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m voice.demo
python -m voice.run checkpoints/s3/asr.pt --audio /path/to/short.wav
```

The separate [reproduction instructions](docs/S3.md) cover the original pilot, fresh training, restart, data and evaluation. The [original planning note](hindi-voice-model-build-2026-12-13.md) is retained.
