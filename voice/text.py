"""Two text views: a mixed-script CTC target and a spoken Hindi rendering."""

import re
import unicodedata as ud

# Keep combining marks as code points. 0 is CTC blank and sequence padding.
SYMBOLS = (
    ["<blank>"]
    + list(" abcdefghijklmnopqrstuvwxyz0123456789")
    + [chr(i) for i in range(0x900, 0x980) if ud.category(chr(i))[0] in "LM"]
)
IDS = {c: i for i, c in enumerate(SYMBOLS)}
DIGITS = "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split()
NUM = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्नासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
WORDS = {
    "upi": "यू पी आई",
    "vps": "वी पी एस",
    "ai": "ए आई",
    "pdf": "पी डी एफ",
    "gpu": "जी पी यू",
    "cpu": "सी पी यू",
    "api": "ए पी आई",
    "otp": "ओ टी पी",
    "meeting": "मीटिंग",
    "payment": "पेमेंट",
    "time": "टाइम",
    "call": "कॉल",
    "hello": "हेलो",
    "file": "फ़ाइल",
    "download": "डाउनलोड",
    "wifi": "वाई फाई",
    "train": "ट्रेन",
    "model": "मॉडल",
    "save": "सेव",
    "please": "प्लीज़",
}


def cardinal(n):
    if n < 100:
        return NUM[n]
    for unit, name in [(10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")]:
        if n >= unit:
            top, rest = divmod(n, unit)
            return cardinal(top) + " " + name + (" " + cardinal(rest) if rest else "")


def number(raw):
    whole, _, decimal = raw.replace(",", "").partition(".")
    if len(whole) > 9 or (len(whole) > 1 and whole.startswith("0")):
        words = " ".join(DIGITS[int(d)] for d in whole)
    else:
        words = cardinal(int(whole))
    return words + (" दशमलव " + " ".join(DIGITS[int(d)] for d in decimal) if decimal else "")


def normalize(raw, spoken=False):
    s = ud.normalize("NFC", raw).lower().translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    s = s.replace("\u200c", "").replace("\u200d", "").replace("’", "'")
    s = re.sub(r"(?<=[a-z])'(?=[a-z])", "", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    if spoken:
        s = re.sub(r"₹\s*([0-9]+(?:\.[0-9]+)?)", lambda m: number(m[1]) + " रुपये ", s)
        s = re.sub(
            r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?:\s*बजे)?",
            lambda m: (
                cardinal(int(m[1]))
                + (" बजकर " + cardinal(int(m[2])) + " मिनट" if int(m[2]) else " बजे")
            ),
            s,
        )
        s = re.sub(r"[0-9]+(?:\.[0-9]+)?", lambda m: " " + number(m[0]) + " ", s)
        s = s.replace("%", " प्रतिशत ").replace("wi-fi", "wifi")
        s = re.sub("[a-z]+", lambda m: WORDS.get(m[0], m[0]), s)
    s = ud.normalize("NFC", s)
    return " ".join("".join(c if c in IDS else " " for c in s).split())


def encode(text):
    if not text:
        raise ValueError("Empty transcript after normalization")
    return [IDS[c] for c in text]


def greedy(path):
    return "".join(
        SYMBOLS[c] for i, c in enumerate(path) if c and (not i or c != path[i - 1])
    ).strip()
