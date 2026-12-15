# 25 घंटे का S3.3 प्रयोग

S3.2 Recovery V3 के verified step 1160 और best step 1015 से आगे बढ़ने का Kaggle प्रयोग। नया रन V3 के best checkpoint की weights और optimizer से शुरू होता है। 25 घंटे के डेटा के लिए लक्ष्य 14 घंटे हिंदी, 8 घंटे हिंग्लिश और 3 घंटे अंग्रेज़ी है। इसी दौरान Kaggle का `HF_TOKEN` पहली बार gated shard पढ़ने के काम आ सकता है। कमांड में token डालने की जरूरत नहीं है।

इस प्रयोग की अधिकतम ट्रेनिंग 12 epochs है। दो लगातार योग्य validations पर PASS मिलेगा। औसत CER ≤68% और प्रत्येक समूह का CER ≤78% होना चाहिए। आउटपुट की लंबाई, खाली उत्तर और अन्य शर्तें [S3.3 के नियमों](ADVANCE.md#पास-होने-के-नियम) जैसी हैं। यह प्रयोग 25 घंटे पर रुकता है। पुराने V3 की जाँच वाली रिपोर्ट अपने स्थान पर बनी रहती है।

## चलाना और जारी रखना

उसी private Kaggle notebook में T4, Internet, तीन Drive Secrets और `HF_TOKEN` रखें। S2S Live में B2 को RUN रखें। पुराने रन की सेल बदलें और Save Version → Save & Run All चुनें।

```python
import importlib.util, subprocess, sys, tempfile

with tempfile.TemporaryDirectory() as src:
    subprocess.check_call(["git", "clone", "-q", "--depth=1", "https://github.com/filewrap/s2s.git", src])
    if not importlib.util.find_spec("googleapiclient"):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "google-api-python-client>=2.130,<3"])
    subprocess.check_call([sys.executable, "-u", "-m", "ops.advance", "--pilot25", "--hours", "10"], cwd=src)
```

वास्तविक पैरामीटर की संख्या पहली बार seed पढ़ने पर सेल में आएगी। बैकअप `S3.3-Data-Pilot` में है। समय या PAUSE के बाद वही सेल चलाएँ। इसी में `--status` जोड़ने से पहले से बने रन की स्थिति दिखती है। PASS या QUALITY_HOLD पर चरण पूरा है। HF_TOKEN अथवा source-access त्रुटि दिखे तो उसी खाते की अनुमति और Kaggle secret जाँचें। पहला सफल gated shard Kaggle से वास्तविक पढ़ने की पुष्टि करेगा। स्रोत में कम उपयोगी ऑडियो या स्थानीय डिस्क कम पड़ने पर तैयारी रुक सकती है।
