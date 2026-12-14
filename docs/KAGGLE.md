# एक Kaggle अकाउंट से S3.2 शुरू करें

[Private notebook बनाएँ](https://www.kaggle.com/code/new) और इसी notebook में हर बार **Edit** खोलें। कोई ZIP, GitHub token या VPS नहीं चाहिए। यह interactive session के लिए है। [GPU का बचा कोटा](https://www.kaggle.com/docs/efficient-gpu-usage) Settings में देखें। कई दिन चलने वाले systemd installer की यहाँ ज़रूरत नहीं है।

**निजी Drive बैकअप, लाइव Google Sheet, पहले से चल रही पुरानी सेल को अपडेट करने या तीन दिन का CPU schedule लगाने के लिए [यह गाइड खोलें](DRIVE.md)।** नीचे का तरीका केवल स्थानीय Files only वाला है।

## 1 · पहले डेटा तैयार करें

Settings में **Internet → On**, **Persistence → Files only** और **Accelerator → None** रखें। पहली बार 5 घंटे के लिए लगभग 3.64 GB सार्वजनिक डेटा डाउनलोड होगा। नीचे का cell चलाएँ।

```python
!test -f /kaggle/working/s2s/ops/kaggle.py || git clone --depth 1 https://github.com/filewrap/s2s.git /kaggle/working/s2s
%run /kaggle/working/s2s/ops/kaggle.py
```

**Prepared · Data ready** आने दें। डेटा और मॉडल का काम `/kaggle/working/s2s-run` में, कोड अलग `/kaggle/working/s2s` में रहेगा। स्क्रिप्ट CPU पर सिर्फ़ तैयारी करती है। कोई बाहरी अपलोड नहीं है। सामान्य Kaggle Python image की PyTorch, NumPy, SciPy, SoundFile और PyArrow लाइब्रेरी इस्तेमाल होती हैं। कोई import गायब हो तो उसी पैकेज को इंस्टॉल करें। पहले से लगा CUDA PyTorch बनाए रखें।

## 2 · पहला GPU रन

उसी notebook में उपलब्ध GPU चुनें। T4 ×2 दिखे तो चुन सकते हैं। अभी ट्रेनर एक GPU इस्तेमाल करता है। ऊपर का वही cell चलाएँ। पहली बार अधिकतम 100 स्टेप या लगभग दो घंटे में रुकेगा। समय कम हो तो आखिरी लाइन में `--hours 0.5` जोड़कर 30 मिनट का बजट रखें। Kaggle में दिख रहे बचे समय से कम बजट चुनें।

Cell में हर पाँच सेकंड में प्रगति दिखेगी। Step 10 पर पहली जाँच होगी। **Saved step** और **Speed** देखें। 100 पर Paused और benchmark वाली सूचना सामान्य है। अगर Prepared ही दिखता है तो CUDA उपलब्धता और GPU सेटिंग जाँचें। GPU पर डेटा गायब मिला तो पहले Files only और पुरानी notebook की जाँच करें।

## 3 · अगली बार इसी checkpoint से

GPU चालू रखते हुए **सिर्फ़ यह cell** चलाएँ। हर बार दो घंटे का नया बजट मिलेगा। कोटा बचाने के लिए काम पूरा होने पर GPU session बंद करें।

```python
%run /kaggle/working/s2s/ops/kaggle.py --resume --hours 2
```

`--resume` पुराना checkpoint गायब होने पर रुकता है। पुराना checkpoint मिला तो मॉडल, optimizer और batch की स्थिति वापस आएगी। 100 स्टेप की शुरुआती सीमा हट जाएगी। समय सीमा पर वही cell फिर चला सकते हैं। **Validation gate not met** पर पहले गुणवत्ता देखें। **Complete** का अर्थ इस चरण की जाँच पास होना है।

[Files only](https://www.kaggle.com/discussions/product-feedback/355440) उसी interactive notebook के बीच फाइलें रखने की सुविधा है। यह अलग बैकअप नहीं है। session क्रैश, डिस्क भरने या notebook बदलने पर काम खो सकता है। नई session में खुद cell चलाना होगा। Save & Run All नया batch run चला सकता है। पहले छोटे रन का resume जाँचें। लंबे प्रयोग से पहले अपनी निजी स्थायी जगह पर weights और संबंधित train/dev JSONL की अतिरिक्त कॉपी रखें। Notebook, ऑडियो, सूचियाँ और logs निजी रखें।

## 4 · S3.2 पास होने के बाद

25 घंटे का विकल्प सिर्फ़ पर्याप्त खाली डिस्क, कोटा और स्वीकृत स्रोतों पर आज़माएँ। Kaggle Secrets में read-only `HF_TOKEN` जोड़कर इस private notebook को access दें। कुंजी cell में न लिखें। [स्रोत और शर्तें](DATA.md) देखें। पहले CPU पर तैयारी करें।

```python
%run /kaggle/working/s2s/ops/kaggle.py --until 25 --hours 2
```

Prepared के बाद GPU पर चलाएँ।

```python
%run /kaggle/working/s2s/ops/kaggle.py --until 25 --resume --hours 2
```

Kaggle विकल्प अभी 5 और 25 घंटे तक है। 100–500 घंटे के लिए [बड़ी डिस्क वाला सेटअप](CONTINUOUS.md) या अलग-अलग हिस्सों में डेटा लोड करने की व्यवस्था चाहिए। किसी चरण का समय या गुणवत्ता पहले से निश्चित नहीं है।
