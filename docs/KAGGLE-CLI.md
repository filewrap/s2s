# VPS से Kaggle की निगरानी

यह वैकल्पिक है। मौजूदा S3.2 की [गुणवत्ता जाँच](HANDOFF.md) सीधे Kaggle में चल सकती है। इसके लिए VPS की ज़रूरत नहीं है।

Kaggle notebook ट्रेनिंग करती है। VPS पर CLI केवल काम भेजने और स्थिति देखने के लिए चल सकता है। 8 GB RAM और 60 GB खाली जगह इस भूमिका के लिए पर्याप्त हैं। आउटपुट डाउनलोड करने से पहले उसका आकार जाँचें। प्रशिक्षण का डेटा और Google के Secrets VPS पर कॉपी करने की ज़रूरत नहीं है।

## निजी VPS पर एक बार

अपने सामान्य Linux user से चलाएँ। Python 3.11+ और venv चाहिए। Kaggle का डिफ़ॉल्ट OAuth scope व्यापक है। केवल अपनी भरोसेमंद मशीन पर लॉगिन करें।

```bash
umask 077
python3 -m venv "$HOME/s2s-cli"
"$HOME/s2s-cli/bin/python" -m pip install "kaggle==2.2.5"
"$HOME/s2s-cli/bin/kaggle" auth login --no-launch-browser
"$HOME/s2s-cli/bin/kaggle" kernels list --mine
```

लिंक अपने ब्राउज़र में खोलें और कोड उसी VPS के टर्मिनल में दर्ज करें। किसी चैट, notebook या Git commit में token, लॉगिन लिंक या code न डालें। VPS पर लॉगिन से ChatGPT को VPS या Kaggle का स्वतः एक्सेस नहीं मिलता।

## सेव हुए रन की जाँच

लिस्ट से सही पहचान लेकर `owner/notebook-slug` की जगह डालें। काम भेजने से पहले सही private notebook की पहचान करें।

```bash
RUN='owner/notebook-slug'
"$HOME/s2s-cli/bin/kaggle" kernels status "$RUN"
"$HOME/s2s-cli/bin/kaggle" kernels logs "$RUN" --follow
```

ये कमांड स्थिति और उपलब्ध लॉग पढ़ती हैं। लॉग में निजी लिंक हो सकते हैं। Draft में चल रही किसी सेल का पूरा आउटपुट यहाँ उपलब्ध होने की गारंटी नहीं है। `kernels push` नया रन शुरू करता है। मौजूदा quality hold पर इसका उपयोग न करें। Google Drive की अनुमति अलग रहती है। नई notebook को उसके Secrets अलग से देने पड़ सकते हैं।

[CLI लॉगिन](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md) · [Notebook कमांड](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/kernels.md)
