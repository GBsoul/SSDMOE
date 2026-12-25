"""2026-12-05: per-model token lists for questions about other languages + join classes (engine v42 commands J / A).
Files are cached in viz/keep_cache/ next to this file (built once per model, ~1-3 s)."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.join(HERE, "keep_cache")
R = {"han": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x3000, 0x303F), (0xFF00, 0xFFEF)],
     "kana": [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0x3000, 0x303F), (0xFF00, 0xFFEF)],
     "hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0x3000, 0x303F)],
     "cyrillic": [(0x0400, 0x04FF)], "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F)], "devanagari": [(0x0900, 0x097F)],
     "greek": [(0x0370, 0x03FF)], "hebrew": [(0x0590, 0x05FF)], "lao": [(0x0E80, 0x0EFF)], "khmer": [(0x1780, 0x17FF)],
     "myanmar": [(0x1000, 0x109F)], "viet": [(0x00C0, 0x024F), (0x1EA0, 0x1EFF)]}
LEAD = {"han": range(0xE3, 0xEA), "kana": (0xE3,), "hangul": range(0xEA, 0xEE), "cyrillic": range(0xD0, 0xD4), "arabic": range(0xD8, 0xDC),
        "devanagari": (0xE0,), "greek": range(0xCD, 0xD0), "hebrew": (0xD6, 0xD7), "lao": (0xE0,), "khmer": (0xE1,), "myanmar": (0xE1,), "viet": range(0xC3, 0xCA)}
NAMES = [(r"จีน|แมนดาริน|กวางตุ้ง|ฮกเกี้ยน|แต้จิ๋ว|พินอิน|chinese|mandarin|cantonese|pinyin|hanzi", ("han",)),
         (r"ญี่ปุ่น|คันจิ|ฮิรางานะ|คาตาคานะ|japanese|kanji|hiragana|katakana", ("han", "kana")),
         (r"เกาหลี|ฮันกึล|korean|hangul", ("hangul",)), (r"รัสเซีย|ยูเครน|russian|ukrainian|cyrillic", ("cyrillic",)),
         (r"อาหรับ|เปอร์เซีย|อูรดู|arabic|persian|urdu", ("arabic",)), (r"ฮินดี|สันสกฤต|เนปาล|hindi|sanskrit|nepali", ("devanagari",)),
         (r"กรีก|greek", ("greek",)), (r"ฮีบรู|hebrew", ("hebrew",)), (r"ภาษาลาว|อักษรลาว|lao\b", ("lao",)), (r"เขมร|กัมพูชา|khmer", ("khmer",)),
         (r"พม่า|เมียนมา|burmese|myanmar", ("myanmar",)), (r"เวียดนาม|vietnamese", ("viet",))]


def _script(c):
    o = ord(c)
    for s, rr in R.items():
        if s in ("viet",): continue
        if any(a <= o <= b for a, b in rr): return s
    if 0x1EA0 <= o <= 0x1EFF: return "viet"
    return None


def wanted(question):
    """scripts the answer may need: named languages + scripts that appear in the question; empty = Thai/Latin filter is enough"""
    out = set()
    for rx, ss in NAMES:
        if re.search(rx, question, re.I): out.update(ss)
    for c in question:
        s = _script(c)
        if s: out.add(s)
    return sorted(out)


def _decode(tk, t):
    try: return bytes(tk.u2b[c] for c in t)
    except KeyError: return None


def _tag(model):
    return os.path.basename(model).replace(".gguf", "")


def join_file(tk, model):
    """per-token byte: 1 starts with a foreign letter, 2 ends with one, 4 starts with a Thai char, 8 ends with one.
    Foreign letter = Latin, and since 2026-12-06 also Han / kana / Hangul / Cyrillic (stops "กัมซาฮัม니다": no such letter glued to Thai);
    their punctuation and full-width forms are not letters. Cache name .join2 (the old .join files had Latin only)."""
    os.makedirs(CACHE, exist_ok=True); p = os.path.join(CACHE, _tag(model) + ".join2")
    if os.path.exists(p): return p
    FOR = [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x3041, 0x3096), (0x30A1, 0x30FA), (0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F), (0x0400, 0x04FF)]
    lat = lambda c: ("a" <= c <= "z") or ("A" <= c <= "Z") or (0xC0 <= ord(c) <= 0x24F and c.isalpha()) or any(x <= ord(c) <= y for x, y in FOR)
    thai = lambda c: 0x0E01 <= ord(c) <= 0x0E4E
    out = bytearray(tk.n_vocab if hasattr(tk, "n_vocab") else len(tk.tokens))
    for i, t in enumerate(tk.tokens):
        if i in tk.special_ids or t.startswith("<"): continue
        b = _decode(tk, t)
        if not b: continue
        s = b.decode("utf-8", "ignore")
        if not s or len(s.encode()) != len(b): continue
        f = 0
        if lat(s[0]): f |= 1
        if lat(s[-1]): f |= 2
        if thai(s[0]): f |= 4
        if thai(s[-1]): f |= 8
        out[i] = f
    open(p, "wb").write(out); return p


def allow_file(tk, model, base_keep, scripts):
    """base Thai keep list + every token made only of base-kept chars and the given scripts"""
    os.makedirs(CACHE, exist_ok=True); p = os.path.join(CACHE, "%s.%s.txt" % (_tag(model), "+".join(scripts)))
    if os.path.exists(p): return p
    keep = set(int(x) for x in open(base_keep).read().split())
    rr = [r for s in scripts for r in R[s]]; leads = set(x for s in scripts for x in LEAD[s])
    for i, t in enumerate(tk.tokens):
        if i in keep: continue
        b = _decode(tk, t)
        if b is None: continue
        s = b.decode("utf-8", "ignore")
        if not s or len(s.encode()) != len(b):   # piece of a character: keep if it starts like one of the wanted scripts
            c = b.lstrip(b" ")
            if c and all(x >= 0x80 for x in c) and (c[0] in leads or 0x80 <= c[0] <= 0xBF): keep.add(i)
            continue
        if all(ord(c) < 0x80 or 0x0E00 <= ord(c) <= 0x0E7F or 0x2000 <= ord(c) <= 0x2BFF or any(a <= ord(c) <= b2 for a, b2 in rr) for c in s): keep.add(i)
    open(p, "w").write("\n".join(map(str, sorted(keep))) + "\n"); return p
