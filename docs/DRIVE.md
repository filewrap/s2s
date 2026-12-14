# Kaggle से Google Drive पर ट्रेनिंग सेव करना

पहले CPU से डेटा बनाना है। फिर GPU पर पहली जाँच करनी है। उसके बाद चाहें तो तीन दिन तक रोज़ एक तय समय पर CPU से ट्रेनिंग आगे बढ़ा सकते हैं। हर बार वही निजी Drive फ़ोल्डर और **S2S Live** वाली Google Sheet इस्तेमाल होगी। किसी VPS की ज़रूरत नहीं है।

**[100 कदम के बाद की गाइड और सही कमांड](HANDOFF.md)**

## S2S READY के बाद ट्रेनिंग

S2S Live में B2 को RUN रखें। इसी निजी notebook में एक सेल चलाएँ। खाली session में पहले repo फिर से clone करें। `--train` Drive की जाँच करके उपलब्ध मशीन पर ट्रेनिंग शुरू करता है। ऑडियो पहले से स्थानीय हो तो दोबारा डाउनलोड नहीं होता। पहली बार अधिकतम 100 कदम चलेंगे। पहले से checkpoint हो तो उसी से आगे बढ़ेगा।

```python
!git -C /kaggle/working/s2s pull --ff-only
%run /kaggle/working/s2s/ops/kaggle.py --train --hours 2
```

**Drive verified · saved step** के साथ शून्य से बड़ी संख्या और **Requested benchmark** या **Time budget** मिलने पर अगली सेल चलाएँ। **Complete** या **Validation gate not met** पर पहले नतीजा देखें।

```python
%run /kaggle/working/s2s/ops/kaggle.py --train --resume --hours 2
```

## ऑडियो ZIP पर RedirectMissingLocation आए तो

पहले वाली 8 MiB फ़ाइल एक हिस्से में चली जाती थी। बड़ी फ़ाइल के बीच में Drive का HTTP 308 अगले हिस्से का संकेत है। पुराने क्लाइंट ने इसके लिए Location माँगी थी। अब Google का HTTP क्लाइंट यह जवाब संभालता है। उसी निजी notebook में नीचे की सेल चलाएँ। स्थानीय ऑडियो और Secrets वैसे ही रखें।

```python
!git -C /kaggle/working/s2s pull --ff-only && python -u /kaggle/working/s2s/ops/kaggle.py --repair
```

पहले warmup.bin पर 4 / 8 MiB और फिर SHA-256 OK आएगा। हर ZIP का प्रतिशत और जाँच अलग दिखेगी। अधूरी ZIP का अपलोड शुरुआत से हो सकता है। पूरे बैकअप की पुष्टि **S2S READY** से करें। BUSY आए तो दूसरे सक्रिय रन को पूरा होने दें। पिछले रन के अचानक रुकने पर उसका लॉक 30 मिनट तक रह सकता है।

## RefreshError आने पर

**[FLAC files 0 के लिए दस अलग-अलग सेल](RESCUE.md)** · पहले `--local` से ऑडियो बनाएँ। Drive की जाँच अलग कर सकते हैं।

उसी खुली private notebook में एक नई सेल से यह चलाएँ। यह वर्तमान मशीन की सेटिंग बदले बिना ताज़े Python प्रोसेस में काम करता है। पहले से जुड़े तीनों Secrets इस्तेमाल होंगे। टोकन या JSON सेल में न लिखें।

```python
!git -C /kaggle/working/s2s pull --ff-only && python -u /kaggle/working/s2s/ops/kaggle.py --repair
```

**S2S READY** आने पर Drive की जाँच और S3.2 का डेटा बैकअप पूरा हुआ। यह पहले स्थानीय डेटा तैयार करके जाँचता है। फिर Drive से मिलान या बैकअप करता है। अगर स्थानीय डेटा नहीं था तो लगभग 3.64 GB सार्वजनिक स्रोत डाउनलोड होंगे। यह कमांड ट्रेनिंग शुरू नहीं करती है।

- **OAUTH_GRANT** पर उसी Web client से दोबारा consent देकर केवल refresh token बदलें।
- **OAUTH_CLIENT** या **OAUTH_CLIENT_TYPE** पर OAuth Playground के Web client और Kaggle में रखे client की जोड़ी जाँचें।
- **OAUTH_SCOPE** पर drive.file की अनुमति जाँचें।
- **OAUTH_REPLY** पर केवल HTTP कोड सहित S2S ERROR लाइन साझा करें। उस कोड से पहले अपने Secrets न बदलें।
- **OAUTH_RETRY** पर कुछ देर बाद फिर चलाएँ। अगर एक ही समस्या बार-बार आए तो सिर्फ़ S2S ERROR वाली लाइन दें।

## GPU पर FLAC files 0 या Missing S3.2 checkpoint

पुरानी सेल `--drive` के बिना केवल उसी session की फाइलें देखती है। CPU पर Prepared का अर्थ है कि स्थानीय डेटा तैयार है। GPU पर पहली ट्रेनिंग शुरू होने से पहले saved step खाली होना सामान्य है। नीचे के **एक ही cell** से CPU तैयारी और GPU restore करें। पुरानी cells साथ में न चलाएँ।

1. Accelerator **None**, Internet **On**, Persistence **Files only** रखें। नीचे दिए गए तीनों Secrets को इसी private notebook में enable करें। Refresh token की value या उसके साथ मिला पूरा वैध JSON पढ़ा जा सकता है। Access token अलग से नहीं चाहिए।
2. यह सेल चलाएँ। डेटा पहले से Drive पर है तो वह वापस आएगा। वरना CPU पर फिर तैयार होकर upload होगा। सिर्फ़ `Drive + Sheets OK` पर GPU न चुनें। **GPU READY** का इंतज़ार करें।
3. T4 चुनें और यही सेल फिर चलाएँ। तैयार डेटा मिलने पर पहला परीक्षण अधिकतम 100 स्टेप चलेगा। अगली बार उसी सेल से checkpoint वापस आएगा। अगर अभी CPU वाली तैयारी अधूरी थी तो GPU को बंद करके पहले उसे पूरा करें।

```python
!if [ -d /kaggle/working/s2s/.git ]; then git -C /kaggle/working/s2s pull --ff-only; else git clone --depth 1 https://github.com/filewrap/s2s.git /kaggle/working/s2s; fi
%run /kaggle/working/s2s/ops/kaggle.py --connect
```

| अंतिम संदेश | क्या जाँचें |
|---|---|
| SECRET_UNAVAILABLE | Add-ons → Secrets में बताए गए नाम की अनुमति इसी notebook को दें। |
| MISSING_FIELD या ACCESS_TOKEN | केवल refresh_token की value रखें। पुराना Access Token कॉपी करने की ज़रूरत नहीं है। |
| OAUTH_GRANT | उसी Web client से नया refresh token लें। |
| OAUTH_CLIENT | Client ID और Client secret एक ही Web client के हों। |
| OAUTH_SCOPE | उसी खाते में drive.file scope की अनुमति दें। |
| SHEETS_403 या DRIVE_403 | उसी Google Cloud प्रोजेक्ट में संबंधित API और अनुमति जाँचें। |
| DEPENDENCY | पहले `%pip install -q google-api-python-client google-auth-httplib2` चलाएँ। |
| NO_DRIVE_DATA | Accelerator None पर इसी सेल से डेटा सेव करें। |

मदद के लिए केवल `S2S ERROR` वाली लाइन भेजें। टोकन, JSON या private URLs साझा न करें। नीचे दिए गए अलग-अलग commands विशेष जाँच के लिए हैं।

## मौजूदा notebook में प्रगति रुकी है

**Preparing** का मतलब डेटा जाँच है। उस समय Step, Loss और Saved step खाली रहेंगे। एक बार CPU 0% दिखना निर्णायक नहीं है। अगर पुरानी सेल में दस मिनट से क्लिप, डिस्क और गतिविधि तीनों में कोई बदलाव नहीं हो रहा है तो एक बार **Cancel Run** दबाएँ। पहले सेल रुकने दें। Session को reset या delete न करें। Settings में **Internet On**, **Persistence → Files only**, **Accelerator → None** और notebook को **Private** रखें।

पहले वाले clone में पुराना कोड रह जाता है। उसी notebook में नई सेल से यह चलाएँ।

```python
!git -C /kaggle/working/s2s pull --ff-only
%run /kaggle/working/s2s/ops/kaggle.py --status
```

- **Worker lock busy** का मतलब एक पुराना worker अभी अपना काम समेट रहा हो सकता है। दूसरी ट्रेनिंग शुरू न करें। एक मिनट बाद `--status` फिर देखें।
- **Worker lock free** और अधूरा डेटा हो तो नीचे की सेल से CPU तैयारी जारी रखें। नए संस्करण में हर 100 जाँची हुई क्लिप पर स्थानीय स्थिति सेव होती है। पुराने कोड से छूटी फ़ाइल पहली बार शुरू से जाँची जा सकती है।
- पहले ही **Prepared** दिख रहा हो तो सीधे Drive सेटअप पर जाएँ।

```python
%run /kaggle/working/s2s/ops/kaggle.py
```

नई पट्टी तैयारी के दौरान इस्तेमाल लायक ऑडियो घंटे दिखाती है। अगली क्लिप की जाँच जारी होने पर भी किसी भाषा का लक्ष्य पूरा होते ही उसके घंटे गिनना रुक सकता है। नीचे क्लिप का नंबर, अपडेट की उम्र और हर मिनट का लॉग देखें।

## 1. अपने Google खाते से एक बार अनुमति दें

कंप्यूटर या फ़ोन के Chrome में Desktop site से करना आसान रहेगा। केवल अपने निजी प्रोजेक्ट और खाते का इस्तेमाल करें।

1. [Google Cloud Console](https://console.cloud.google.com/projectcreate) में एक अलग प्रोजेक्ट बनाएँ और उसे चुनें। उसी प्रोजेक्ट में [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com) और [Google Sheets API](https://console.cloud.google.com/apis/library/sheets.googleapis.com) को Enable करें।
2. [Google Auth Platform](https://console.cloud.google.com/auth/overview) में Get started से ऐप का नाम और अपना ईमेल भरें। Audience में External चुनें और Testing में अपना 5 TB वाला ईमेल Test users में जोड़ें। Data Access में केवल नीचे वाला scope रखें। यह अनुमति ऐप से बनी या उसके लिए चुनी हुई फाइलों तक सीमित है।
3. [Clients](https://console.cloud.google.com/auth/clients) में Create client → Web application चुनें। **Authorized redirect URIs** में ठीक `https://developers.google.com/oauthplayground` डालें। आखिरी slash न लगाएँ। बन जाने पर Client ID और Client secret सुरक्षित रखें।
4. [Google OAuth Playground](https://developers.google.com/oauthplayground/) की ⚙ सेटिंग खोलें। **Use your own OAuth credentials** चालू करें। अपने Client ID और Client secret भरें। Access type **Offline** और Prompt **Consent** चुनें। Google के default endpoints ही रखें।
5. Step 1 में नीचे का पूरा URL डालकर **Authorize APIs** दबाएँ। उसी Google खाते से अपने ऐप को अनुमति दें। Step 2 में **Exchange authorization code for tokens** दबाएँ और **Refresh token** लें। Access token से इसे बदलें नहीं।
6. Private Kaggle notebook में **Add-ons → Secrets** खोलें। नीचे के तीन नाम और उनकी अपनी-अपनी values सेव करें और इसी notebook की अनुमति चालू करें। दूसरी notebook में इन्हीं secrets को फिर से enable करें। इनकी values सेल, चैट, screenshot, GitHub, लॉग या Drive में कभी न डालें।

```text
https://www.googleapis.com/auth/drive.file
```

| Kaggle Secret का नाम | कहाँ से मिलेगा |
|---|---|
| S2S_CLIENT_ID | Google Auth Platform → Clients |
| S2S_CLIENT_SECRET | उसी OAuth client का secret |
| S2S_REFRESH_TOKEN | OAuth Playground → Step 2 |

[Google के OAuth नियम](https://developers.google.com/identity/protocols/oauth2#expiration) के अनुसार External और Testing में Drive वाला refresh token सामान्यतः सात दिन में समाप्त होता है। तीन दिन की शुरुआत से पहले नया token लें। `invalid_grant` पर उसी client से फिर अनुमति लें और केवल Kaggle में token बदलें। OAuth Playground का तैयार default client इस्तेमाल न करें।

## 2. छोटी जाँच और पहला बैकअप

मौजूदा notebook में पहले वाली तैयारी के बाद ये दो सेल क्रम से चलाएँ। अगर पहले से कुछ भी नहीं बना है तो [नई interactive notebook](../notebooks/kaggle_drive.ipynb) का कोड अपनी private Kaggle notebook में इस्तेमाल कर सकते हैं। वह पहली बार CPU पर दोनों काम करती है। कोड GitHub से आता है। ZIP की ज़रूरत नहीं है।

```python
%run /kaggle/working/s2s/ops/kaggle.py --drive-test
```

इससे निजी **S2S-Kaggle-v1** फ़ोल्डर और **S2S Live** Sheet बनेंगे। 8 MiB की random फ़ाइल 4 MiB के दो हिस्सों में upload होगी। उसे download करके SHA-256 जाँचेगा और अपनी test फ़ाइल हटाएगा। Drive में जगह, transfer speed और दो links दिखेंगे। **Drive + Sheets OK** मिलने पर अगली सेल चलाएँ। अगर googleapiclient उपलब्ध नहीं हो तो पहले `%pip install -q "google-api-python-client>=2.130,<3"` चलाएँ।

```python
%run /kaggle/working/s2s/ops/kaggle.py --drive
```

CPU पर यह डेटा तैयार करके लगभग 384 MiB के हिस्सों में **processed FLAC, SQLite की सूची और train/dev manifests** सेव करेगा। मूल Parquet cache, टोकन और निजी logs अपलोड नहीं होते। पहली बार **Prepared** और **Drive verified** के बाद ही GPU पर जाएँ। शून्य saved step यहाँ सामान्य है। Folder, spreadsheet, उनके नाम और state.json को निजी और उसी जगह रखें।

## 3. GPU वार्म-अप

उसी notebook में GPU चुनकर पिछली `--drive` सेल फिर चलाएँ। पहली बार अधिकतम 100 स्टेप या दो घंटे का बजट है। GPU बदलने से कोड वाली डायरेक्टरी गायब हो तो `!git clone https://github.com/filewrap/s2s.git /kaggle/working/s2s` चलाएँ। नया रन Drive में तैयार डेटा ढूँढ़ेगा। वापस लाते समय पैकेट के SHA-256 की जाँच होगी। **Drive verified · saved step 100** या वास्तविक saved step की पुष्टि करें।

अगले GPU session में नीचे वाली सेल चलाएँ। अपने बचे हुए session और साप्ताहिक quota से कम समय रखें। डाउनलोड और आखिरी backup के लिए अलग समय छोड़ें।

```python
%run /kaggle/working/s2s/ops/kaggle.py --drive --resume --hours 6
```

अगर runtime पूरी तरह खाली हो तो पहले कोड clone करना और Secrets attach रखना ज़रूरी है। शून्य से अनचाही ट्रेनिंग रोकने के लिए `--resume` रखें। एक ही समय में दो notebook से एक रन न चलाएँ।

## 4. फ़ोन पर निगरानी और रोकना

Drive में **S2S Live** को स्टार कर लें। S2S के डैशबोर्ड में IST समय, stage, काम की स्थिति, कदम, CTC loss, तीन भाषाओं की CER, ट्रेनिंग गति, खाली डिस्क, दोबारा शुरू होने की गिनती और transfer MiB दिखते हैं।

| संकेत | क्या करें |
|---|---|
| LIVE | अपडेट मिल रहे हैं। Saved locally और Drive step की तुलना करें। |
| STALE | आखिरी अपडेट पुराना है। बड़े transfer में देर हो सकती है। Kaggle Logs देखें। |
| PAUSE | रोकने के लिए B2 में `PAUSE` लिखें। worker सामान्यतः अगले एक मिनट में इसे पढ़ेगा। चल रहा transfer या step पूरा होने दें। |
| Paused | कारण पढ़ें। समय या benchmark पूरा हुआ तो B2 में `RUN` रखें और resume करें। RUN अकेला नया session शुरू नहीं करता। |
| Validation gate not met | मॉडल का परिणाम जाँचें। रोज़ का ऑटो रन भी आगे नहीं बढ़ेगा। |
| Worker stopped | Kaggle के निजी worker.log में वजह देखें। Drive access, खाली जगह और कोटा जाँचें। |
| Complete | उस चरण की जाँच पास हुई है। अगला चरण अलग से चुनें। |

स्थानीय सेव सामान्यतः 200 स्टेप, पाँच मिनट या validation में जो पहले आए उस समय होता है। Drive पर बदले हुए latest और best को लगभग 15 मिनट के अंतर पर और सामान्य अंत में जाँचा जाता है। Drive की दो कॉपियाँ बारी-बारी से अपडेट होती हैं। लंबे transfer के दौरान समय बढ़ सकता है। केवल **Drive step** तक की रिकवरी दूसरी मशीन पर भरोसेमंद मानें। जबरन session बंद करने से बीच के कदम खो सकते हैं।

अगर worker दस मिनट तक कोई प्रगति दर्ज नहीं करता है या अचानक बंद होता है तो चलती notebook के अंदर दो बार तक restart की कोशिश होती है। समय का बजट हर retry पर नहीं बढ़ता। पूरी notebook बंद होने पर Drive lock को छूटने में 30 मिनट तक लग सकते हैं। किसी दूसरे रन का lock हाथ से न हटाएँ।

## 5. अगले तीन दिन के लिए शेड्यूल

पहले कम से कम एक checkpoint Drive पर सत्यापित करें। [Kaggle Daily की एकमात्र सेल](../notebooks/kaggle_daily.ipynb) को एक **अलग private Kaggle notebook** में रखें। इसमें केवल इसी काम का code हो। पुराने warm-up cells इसमें न डालें।

1. Internet On, Accelerator None और तीनों Secrets की अनुमति चुनें। B2 में RUN रखें। पुराने चल रहे GPU या CPU worker को पहले रुकने दें।
2. अंतिम लाइन में `--hours` के बाद 6 का अर्थ उस दिन अधिकतम छह घंटे का ट्रेनिंग बजट है। पहले परीक्षण के लिए कम समय चुन सकते हैं। Save Version → Save & Run All से पहली तारीख का रन शुरू हो सकता है।
3. Notebook Settings में **Schedule a notebook to run → Daily** चुनें। अगर विकल्प उपलब्ध नहीं है तो अपने खाते में शेड्यूलिंग की उपलब्धता जाँचें। [Kaggle की सूचना](https://www.kaggle.com/product-feedback/273569) के अनुसार GPU scheduling पर भरोसा न करें। यह क्रम CPU पर भी उसी checkpoint से ट्रेनिंग करता है। CPU धीमा होगा।
4. पहली तारीख और अगली दो IST तारीखों में रोज़ अधिकतम एक शुरुआत होती है। एक तारीख छूटने पर वह बाद में दो बार नहीं चलेगी। तीसरे दिन के बाद Kaggle में schedule बंद करें। स्क्रिप्ट खुद आगे ट्रेनिंग रोक देती है। Kaggle का अपना schedule हटाने का अधिकार इस स्क्रिप्ट के पास नहीं है।

वास्तविक GPU session बंद होने पर अगला GPU session हाथ से शुरू करना पड़ सकता है। quota, मशीन उपलब्धता, नेटवर्क या token की दिक्कतों के दौरान निर्बाध ट्रेनिंग का वादा नहीं है।

## 6. कितना डेटा जाएगा

S3.2 की जाँच में 5,043 स्वीकृत क्लिप और सूचियाँ लगभग 629 MB में पैक हुईं। latest और best लगभग 116 MB प्रति फ़ाइल थे। खाली runtime पर दोनों के साथ लगभग 861 MB वापस आएँगे। छह घंटे में 24 बार दोनों बदलें तो लगभग 5.6 GB upload और आखिरी sync अलग होगा। नहीं बदली फ़ाइल दोबारा नहीं भेजी जाती। ये ट्रैफ़िक के उदाहरण हैं। Google Drive में पुराने revisions भी जगह ले सकते हैं।

[Drive API quotas](https://developers.google.com/workspace/drive/api/guides/quotas) में 750 GB की upload/copy सीमा Google Workspace के लिए लिखी है। इसे निजी Google AI Pro खाते पर पक्की सीमा न मानें। Drive API का 1 TiB प्रतिदिन प्रति प्रोजेक्ट egress दस्तावेज़ में अभी लागू नहीं दिखता। किसी एक दिन की सुनिश्चित स्पीड या क्षमता मानकर कोई कोटा भरने वाला परीक्षण न करें। HTTP 403, 429 या जगह की दिक्कत मिलने पर quota और access की समीक्षा करें।

अभी लक्ष्य पाँच घंटे है। S3.2 पास हो जाए तो `--until 25` के लिए [अतिरिक्त तैयारी](KAGGLE.md) और HF_TOKEN चाहिए। CPU और GPU दोनों commands में `--drive` भी रखें। 100–500 घंटे के लिए अभी यह Kaggle विकल्प तैयार नहीं है। आर्काइव बाँटे गए हैं, लेकिन ट्रेनिंग वाला चरण स्थानीय डिस्क में समाना चाहिए।
