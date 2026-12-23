"""Private standalone review form with no network calls or model predictions."""

import base64
import html
from pathlib import Path

from voice.recheck_policy import digest


def render(panel, root, target):
    with Path(target).open("w", encoding="utf-8") as f:
        f.write("""<!doctype html><html lang="hi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>S3.6 • निजी श्रवण जाँच</title>
<style>body{max-width:42rem;margin:auto;padding:16px;font:18px/1.6 sans-serif;background:#faf8f1;color:#1a2726}
article{background:white;border:1px solid #ccc;padding:16px;margin:20px 0;border-radius:16px}audio{width:100%}
button,input,select{font:inherit;padding:8px;border-radius:10px;max-width:100%}button{background:#165647;color:white}</style>
<h1>निजी श्रवण जाँच</h1><p>अकेले सुनें। पहले भाषा पहचानें, फिर नीचे पाठ खोलें।
भाषा और सभी बोले गए शब्द, अंक और नाम मेल खाएँ तभी सही चुनें। Hinglish में दोनों भाषाएँ सुनाई देनी चाहिए।
संदेह हो तो अनिश्चित चुनें। फ़ाइल किसी सार्वजनिक साइट पर न रखें। पेज बंद करने से पहले जवाब डाउनलोड करें।</p>
<form id="form"><label>अपना अलग कोड <input id="who" required maxlength="64" pattern=".*\\S.*"></label>""")
        for i, (key, (row, _)) in enumerate(panel.items(), 1):
            group, h, ref = row[:3]
            data = base64.b64encode(
                (root / "clips" / h[:2] / (h + ".flac")).read_bytes()
            ).decode()
            f.write(f"""<article>{i} / {len(panel)}<audio controls preload="none" src="data:audio/flac;base64,{data}"></audio>
<details><summary>पाठ देखें</summary>{html.escape(group)} · {html.escape(ref)}</details>
<select required name="{key}" aria-label="निर्णय {i}"><option value="">चुनें</option><option value="OK">सही</option><option value="WRONG">गलत</option><option value="UNSURE">अनिश्चित</option></select></article>""")
        f.write(
            """<button>जवाब डाउनलोड करें</button></form><textarea id="json" rows="4" readonly placeholder="जवाब यहाँ से कॉपी करें"></textarea><script>
document.querySelector('form').onsubmit=function(e){
e.preventDefault();
const data={reviewer:document.querySelector('#who').value.trim(),panel:'"""
            + digest(panel)
            + """',answers:Object.fromEntries(new FormData(this))};
document.querySelector('#json').value=JSON.stringify(data);
const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
a.download='votes.json'; a.click();
};</script></html>"""
        )
