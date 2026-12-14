# S3.2 में शून्य FLAC से रिकवरी

उसी निजी Kaggle notebook में Internet चालू रखकर एक बार में एक सेल चलाएँ। कोई फ़ाइल अपलोड करने की ज़रूरत नहीं है। पहले सिर्फ़ 1 और 2 चलाएँ। 3 से 7 स्थानीय जाँच हैं। 8 से 10 केवल Drive के लिए हैं। इनसे ट्रेनिंग शुरू नहीं होगी।

सभी डाउनलोड नए हों तो करीब 3.64 GB आएगा। पहले 1,722 MB का en_us स्रोत पूरा डाउनलोड और सत्यापित होता है। उस दौरान FLAC 0 सामान्य है। उसके बाद Checking और फ़ाइलों की बढ़ती संख्या दिखेंगी। 15 सेकंड के अंतराल पर प्रगति प्रिंट होती है। पहले से उपलब्ध स्रोतों का दोबारा उपयोग होता है। अधूरे डाउनलोड के लिए सर्वर उपलब्ध होने पर वहीं से प्रयास होता है। नेटवर्क के लिए Internet और कम से कम 5 GB खाली स्थानीय जगह रखें।

**LOCAL READY** पर मौजूदा session में डेटा तैयार है। **S2S READY** पर Drive बैकअप की पुष्टि हुई। बीच में session रीसेट हुआ तो स्थानीय डेटा खो सकता है। Drive में जाँच सफल होने से पहले notebook या उसका output सार्वजनिक न करें। कोई token, secret या Playground लिंक साझा न करें।

### 1. कोड अपडेट करें। Git की error आए तो यहीं रुकें।

```python
!if [ -d /kaggle/working/s2s/.git ]; then git -C /kaggle/working/s2s pull --ff-only; else git clone --depth 1 https://github.com/filewrap/s2s.git /kaggle/working/s2s; fi
```

### 2. डेटा बनाएँ। इस सेल के लिए Drive या Secrets की ज़रूरत नहीं है।

```python
!python -u /kaggle/working/s2s/ops/kaggle.py --local
```

### 3. फ़ाइलों की गिनती, बचा हुआ डाउनलोड और आखिरी अपडेट देखें।

```python
!python /kaggle/working/s2s/ops/kaggle.py --status
```

### 4. डिस्क पर ऑडियो, कैश और बाकी फ़ाइलों का आकार देखें।

```python
!du -sh /kaggle/working/s2s-run/*
```

### 5. ट्रेनिंग और जाँच के लिए चुनी गई रिकॉर्डिंग गिनें।

```python
!wc -l /kaggle/working/s2s-run/5-*.jsonl
```

### 6. ऑडियो की लंबाई, नमूना दर और सूचियों का मिलान जाँचें।

```python
!python -u /kaggle/working/s2s/ops/kaggle.py --audit
```

### 7. एक असली हिंदी क्लिप सुनें।

```python
from pathlib import Path
import json, soundfile as sf
from IPython.display import Audio, display
root = Path("/kaggle/working/s2s-run")
manifest = root / "5-train.jsonl"
if manifest.is_file() and manifest.stat().st_size:
    _, key, text, *_ = json.loads(manifest.read_text().splitlines()[0])
    path = root / "clips" / key[:2] / (key + ".flac")
    if path.is_file():
        samples, rate = sf.read(path)
        print(text)
        display(Audio(samples, rate=rate))
    else:
        print("Missing audio · run cell 2")
else:
    print("No manifest · check cells 2 and 3")
```

### 8. तीनों Secrets की उपलब्धता और फ़ॉर्मैट जाँचें। उनकी वैल्यू प्रिंट नहीं होगी।

```python
!python /kaggle/working/s2s/ops/kaggle.py --secrets-check
```

### 9. Google से अनुमति, 8 MiB का ट्रांसफ़र और Sheet जाँचें।

```python
!python -u /kaggle/working/s2s/ops/kaggle.py --drive-test
```

### 10. Drive + Sheets OK मिलने पर ही बैकअप करें। अंत में S2S READY देखें।

```python
!python -u /kaggle/working/s2s/ops/kaggle.py --repair
```

## समस्या कहाँ रुकी

- **LOCAL PAUSED** के ठीक ऊपर कारण देखें। जगह या समय की समस्या ठीक होने पर सेल 2 फिर चलाएँ। अगर आपने PAUSE फ़ाइल रखी है तो उसे अपनी सुविधा से हटाकर ही आगे बढ़ें।
- **WORKER_STOPPED** या बार-बार एक ही संख्या पर रुकने पर सेल 3 और 4 देखें। निजी worker.log में आखिरी error देखें। लॉग सार्वजनिक न करें।
- **LOCAL READY** के बाद 5,043 indexed FLAC में से हमारी जाँच में 2,309 train और 96 dev निकले। बाक़ी रिकॉर्डिंग निजी संग्रह में हैं। फ़ाइलों की गिनती और चुनी हुई सूची की गिनती अलग होती हैं।
- **Secrets readable** का अर्थ है कि फ़ॉर्मैट ठीक है। अनुमति की वास्तविक जाँच सेल 9 करता है। **OAUTH_CLIENT_TYPE** का मतलब है कि Google ने unauthorized_client लौटाया। इससे किसी एक Secret को गलत नहीं ठहराया जा सकता।
- [Google OAuth Playground](https://developers.google.com/oauthplayground/) में अपने उसी Web application client का उपयोग करें। उसके अधिकृत redirect URI में `https://developers.google.com/oauthplayground` दर्ज हो। Server-side, Offline, Consent Screen और Use your own OAuth credentials चुनें। केवल `https://www.googleapis.com/auth/drive.file` के लिए अनुमति दें। Exchange के बाद **Refresh access token** आज़माएँ। सफल होने पर उसी client के ID और secret के साथ उसी का refresh_token Kaggle में लगाएँ। तीनों नाम `S2S_CLIENT_ID`, `S2S_CLIENT_SECRET`, `S2S_REFRESH_TOKEN` हैं। फिर सिर्फ़ 8 से 10 चलाएँ।
- **Drive + Sheets OK** का अर्थ है कि कनेक्शन तैयार है। डेटा बैकअप की पुष्टि सेल 10 में होगी। अगर पहले से Drive पर पूरा बैकअप है और केवल उसे वापस लाना है तो [Drive की गाइड](DRIVE.md) देखें।
