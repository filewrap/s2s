# Step 725 से एक अलग S3.2 प्रयोग

यह गाइड उस रन के लिए है जहाँ latest step 725, पाँच चक्कर और stale 5 थे। छह छोटे वाक्यों को याद करने की जाँच सफल हुई थी। इससे नई आवाज़ पर सही ट्रांसक्रिप्शन की गारंटी नहीं मिलती।

**शुरू करने और अधूरा काम आगे बढ़ाने की सेल एक ही है।** [सिंगल सेल Notebook](../notebooks/kaggle_recovery.ipynb) में कोड भी उपलब्ध है। [S2S Live खोजें](https://drive.google.com/drive/search?q=S2S%20Live) और B2 में RUN रखें। एक समय पर एक ही रन रखें। पुराना Daily schedule बंद रखें।

किसी चालू private notebook में केवल नीचे की सेल चलाएँ। अगर फ़ोन बंद करना है तो अलग private notebook में **सिर्फ़ यही सेल** रखें। Internet और Kaggle Secrets में S2S_CLIENT_ID, S2S_CLIENT_SECRET और S2S_REFRESH_TOKEN की अनुमति दें। [Kaggle](https://www.kaggle.com/docs/notebooks) में Save Version → Save & Run All एक अलग session में सारी सेल चलाता है। इसे चलती सेल के साथ शुरू न करें। कोई भी credential सेल में पेस्ट न करें।

```python
import importlib.util, subprocess, sys, tempfile
rev = "510b0a1f91095c02e1c09ca1aa54439fbbb83170"
src = tempfile.mkdtemp(prefix="s2s-code-")
def git(*args):
    return subprocess.check_output(["git", "-C", src, *args], text=True).strip()
git("init", "-q")
git("fetch", "-q", "--depth=1", "https://github.com/filewrap/s2s.git", rev)
git("checkout", "-q", "--detach", "FETCH_HEAD")
assert git("rev-parse", "HEAD") == rev
if not importlib.util.find_spec("googleapiclient"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "google-api-python-client>=2.130,<3"])
!cd {src} && python -u -m ops.recovery --hours 6
```

## क्या अपने आप होगा

- कोड 510b0a1 पर स्थिर है। स्थानीय कॉपी मिले तो SHA-256 मिलाकर इस्तेमाल करेगा। नया session हो तो मूल पैक और weights Drive से वापस आएँगे। Internet, कुछ GB खाली जगह और काम पूरा होने के बाद sync के लिए समय रखें। शुरुआत में लगभग 6 GB खाली रखना सुविधाजनक है।
- मूल स्रोत S2S-Kaggle-v1 में रहता है। नई फाइलें उसके अंदर **S3.2-Recovery-v1** में जाती हैं। दोनों जगह फाइलों के नाम समान हो सकते हैं। पहचान फ़ोल्डर और उसकी state.json से होती है। इन्हें हाथ से न हटाएँ या बदलें। मूल डेटा भी संभालकर रखें।
- उसी 5 घंटे के डेटा पर fresh AdamW, weight decay 0 और स्थिर learning rate 0.00015 के साथ अधिकतम 15 अतिरिक्त चक्कर चलते हैं। 145 कदम प्रति चक्कर, कुल 2,175 नए कदम। **B9 और B12 की गिनती इस प्रयोग में शून्य से है।** छह घंटे हर बार की ऊपरी ट्रेनिंग सीमा है। यह दैनिक शेड्यूल नहीं बनाती।
- पहले 10 कदम से कोई best तय नहीं होता। हर चक्कर पर 96 अलग dev clips जाँची जाती हैं। पुराना पाँच चक्कर वाला stop और LR आधा करना इस प्रयोग में बंद है। मेमोरी की समस्या पर छोटा microbatch आज़माया जाता है। ग़ैर-संख्यात्मक loss या gradient पर रन रुकता है।
- Sheet में B5 स्थिति, B7 गतिविधि, B9 कदम, B11 स्थानीय सेव, B12 Drive पर सेव, B13 हाल का ट्रेनिंग loss, B14 गति और B20–B22 भाषा के CER हैं। लगभग 30 सेकंड के अंतर से अपडेट का प्रयास होता है। B2 में PAUSE डालकर इंतज़ार करें। बीच के sync लगभग पाँच मिनट के अंतर से और अंतिम sync सामान्य अंत में होता है। अचानक session खत्म हो जाए तो कुछ कदम फिर चल सकते हैं। पूरा session अपने आप नहीं खुलेगा।
- worker crash या 10 मिनट तक ताज़ा अपडेट न मिलने पर चालू session में दोबारा शुरू करने की अधिकतम दो कोशिशें। पूरा runtime चला जाए तो उसी एक सेल को दोबारा चलाएँ। समय सीमा से लगभग दो मिनट पहले सुरक्षित विराम की कोशिश होती है।

## नतीजा पढ़ना

**S2S RECOVERY** और **verified recovery step** का इंतज़ार करें। worker के संदेश और अंतिम Drive पुष्टि में फ़र्क है। निजी लिंक या transcript भेजने की ज़रूरत नहीं है।

| अंतिम संदेश | अगला काम |
|---|---|
| PASS | चयनित 5-best.pt को रिकवरी फ़ोल्डर में रखें। पहले नई, अनदेखी आवाज़ों पर जाँच करें। पुरानी S3.3 कमांड मूल रन पढ़ती है। उसे अभी न चलाएँ। |
| REVIEW | प्रयोग पूरा हुआ और गुणवत्ता की शर्तें पूरी नहीं हुईं। यह पुराना छह घंटे वाला समय विराम नहीं है। वही सेल दोहराने से केवल सहेजा नतीजा मिलेगा। आगे की जाँच के लिए अंतिम सार रखें। |
| PAUSED और Time budget या Stopped safely | B2 में RUN रखें। पिछले रन के खत्म होने पर वही सेल चलाएँ। इससे बंद प्रयोग के बाकी कदम चलेंगे। |
| PAUSED और Non-finite या MEMORY | बार-बार न चलाएँ। पहले कारण देखें। सर्वाधिक हाल का स्वस्थ checkpoint बचाकर रखें। |
| BUSY | चल रहे दूसरे रन का इंतज़ार करें। अचानक बंद होने पर पुराना लॉक 30 मिनट तक रह सकता है। |
| SECRET या OAuth | उसी खाते के तीन Secrets और उनकी notebook अनुमति जाँचें। [Drive की गाइड](DRIVE.md) से केवल संबंधित OAuth समस्या ठीक करें। पुरानी ट्रेनिंग और repair साथ न चलाएँ। |
| NETWORK, 429, 5xx, SYNC या अपलोड बीच में रुका | स्थानीय फाइलें बचाएँ। इंटरनेट, Drive की खाली जगह और पिछले worker की स्थिति जाँचें। कुछ देर रुककर वही सेल फिर चलाएँ। |
| SOURCE_MISMATCH, DATA_MISMATCH, बार-बार checksum, WORKER_STOPPED या checkpoint गायब | फ़ाइलें न बदलें। मूल खाते और फ़ोल्डर की जाँच करें। निजी worker.log देखें। शेयर करने से पहले टोकन और लिंक हटाएँ। |
| Low disk या LOCAL_DISK | जगह खाली करें। पुष्टि के बिना स्थानीय checkpoints न हटाएँ। |
| STALE | B4 का समय और Kaggle लॉग जाँचें। अपलोड के दौरान अपडेट देर से आ सकता है। दूसरी कॉपी शुरू करने से पहले पहली के बंद होने की पुष्टि करें। |

सिर्फ़ Drive पर पिछला नतीजा देखने के लिए ऊपर की सेल की आखिरी लाइन में `--hours 6` को `--status` से बदलें। जब तक रिकवरी फ़ोल्डर नहीं बना है तब तक यह विकल्प उपलब्ध नहीं होगा।

## CER, खाली उत्तर और स्पेस

CER अक्षरों की त्रुटि दर है और यह 100% से ऊपर भी हो सकती है। कम बेहतर है। loss सीखने का संकेत है। कोई एक निश्चित loss पास होने का प्रमाण नहीं है। blank फ्रेम CTC में सामान्य हैं। **empty** पूरा टेक्स्ट खाली होने की गिनती है। **length** सही वाक्यों की तुलना में निकले अक्षरों का अनुपात है। **space-frames** डिकोड करने से पहले स्पेस बने फ्रेम हैं। **spaces** निकले टेक्स्ट में स्पेस का अनुपात है। **chars** स्पेस के अलावा अलग-अलग चिह्नों की संख्या है।

मूल शर्तें औसत CER अधिकतम 85%, हर भाषा का CER 98% से कम और blank frames 99% से कम हैं। इस प्रयोग में खराब आउटपुट को best बनने से रोकने के लिए अतिरिक्त अनुमानित जाँच रखी है। हर भाषा में आधे से कम खाली वाक्य, 20–200% लंबाई, आधे से कम स्पेस और कम से कम 10 अलग चिह्न चाहिए। ये शोध में तय सार्वभौमिक सीमाएँ नहीं हैं। पहले पास हुए checkpoint, फिर उपयोगी आउटपुट वाले checkpoint कम औसत CER पर चुने जाते हैं। सबमें आउटपुट खराब हो तो जाँच के लिए कम dev loss वाला checkpoint बचता है। ऐसा checkpoint पास नहीं होता।

## VPS पर क्या करना है

मौजूदा प्रयोग को VPS, नया token या SSH की आवश्यकता नहीं है। CLI में लॉगिन हुआ है तो [VPS के निर्देश](KAGGLE-CLI.md) के अनुसार सही saved notebook का status और logs देख सकते हैं। अपने s2s user से चलाएँ।

```bash
"$HOME/s2s-cli/bin/kaggle" kernels list --mine
RUN='owner/notebook-slug'
"$HOME/s2s-cli/bin/kaggle" kernels status "$RUN"
"$HOME/s2s-cli/bin/kaggle" kernels logs "$RUN" --follow
```

RUN में अपनी लिस्ट का सही नाम भरें। लॉग देखने से नया रन शुरू नहीं होता। Draft के लिए Sheet इस्तेमाल करें। VPS पर login से ChatGPT को shell access नहीं मिलता। कोई नया controller, Tailscale tunnel या cron इस सेल से नहीं लगाया जाता।

## 2175 पर REVIEW मिलने के बाद

जब मूल step 725 और recovery का verified और best step 2175 हो, तो उसी private Kaggle notebook में **केवल यह नई सेल** चलाएँ। पहले की training, repair या daily सेल साथ में न चलाएँ। Internet और वही तीन Secrets चाहिए।

```python
import importlib.util, subprocess, sys, tempfile
if not importlib.util.find_spec("googleapiclient"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "google-api-python-client>=2.130,<3"])
with tempfile.TemporaryDirectory() as src:
    subprocess.check_call(["git", "clone", "-q", "--depth=1", "https://github.com/filewrap/s2s.git", src])
    subprocess.check_call([sys.executable, "-u", "-m", "ops.decode_check"], cwd=src)
```

यह जाँच recovery के 5-best.pt और डेटा की पहचान मिलाती है। स्थानीय कॉपी न मिले तो Drive से अस्थायी कॉपी लेती है। कोई ट्रेनिंग, अपलोड, Sheet अपडेट या प्रमोशन नहीं होता। प्रगति और परिणाम सेल में दिखेंगे। निजी टेक्स्ट और लिंक छापने की ज़रूरत नहीं है।

हर समूह की 24 ट्रेनिंग क्लिप पर blank और space के log scores घटाकर 11 विकल्प आज़माए जाते हैं। इनसे चुने गए एक विकल्प की तुलना सामान्य greedy decoding से उन्हीं 96 dev क्लिप पर होती है जो recovery में इस्तेमाल हुई थीं। ये नए स्वतंत्र टेस्ट डेटा नहीं हैं। deleted, replaced और inserted एक न्यूनतम दूरी वाले मिलान में छूटे, बदले और अतिरिक्त चिह्न हैं। इनका योग राउंडिंग से पहले CER है।

| अंतिम संकेत | अगला निर्णय |
|---|---|
| DECODE_GAIN | औसत CER कम से कम 2 अंक सुधरा और कोई समूह 1 अंक से अधिक नहीं बिगड़ा। इसी सेटिंग को अलग ऑडियो पर जाँचें। |
| MIXED | औसत सुधरा पर किसी समूह को नुकसान हुआ। साझा सेटिंग अभी लागू न करें। |
| NO_CLEAR_GAIN | औसत सुधार 2 अंक से कम है। इसी बदलाव को दोहराने से बचें। ट्रेन और dev की त्रुटियाँ और पिछले चार epoch का रुझान देखकर अगला प्रयोग तय करें। |
| BASELINE_MISMATCH | किसी समूह का मूल CER सेव हुए मान से 0.5 अंक से अधिक अलग है। पहले परिणाम दोबारा मिलने की जाँच करें। |
| BUSY | सक्रिय रन के पूरा होने का इंतज़ार करें। |
| SOURCE_MISMATCH या DATA_MISMATCH | जाँच रोकें। मूल और recovery फ़ाइलें सुरक्षित रखें। सही खाता और पिछला status जाँचें। |

ये सीमाएँ तुलना में मदद करती हैं। कोई भी परिणाम अपने आप S3.3 की अनुमति नहीं देता।
