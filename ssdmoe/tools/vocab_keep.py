# keep tokens whose decoded bytes are ASCII / Thai / Latin-ext / common punctuation+symbols; drop CJK, Cyrillic, Arabic, etc.
import sys, importlib.util, unicodedata
ssd = sys.argv[1]; model = sys.argv[2]; out = sys.argv[3]
spec = importlib.util.spec_from_file_location("chat", ssd + "/chat.py"); chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)
tk = chat.Tokenizer(model)
def ok_char(c):
    o = ord(c)
    if o < 0x80 or o in (0xA0,0xB0,0xB7,0xD7,0xE9,0xF7): return True
    if 0x0E00 <= o <= 0x0E7F: return True # Thai
    if 0x2000 <= o <= 0x2BFF: return True # punctuation, arrows, math, box drawing, misc symbols
    if 0x1F300 <= o <= 0x1FAFF: return True # emoji
    if o in (0xFFFD,): return True
    if 0x0300 <= o <= 0x036F: return True # combining marks
    pass
    return False
keep = []; ty = None
for i, t in enumerate(tk.tokens):
    if i in tk.special_ids: keep.append(i); continue
    if t.startswith("<0x") or t.startswith("<|"): keep.append(i); continue
    try: b = bytes(tk.u2b[c] for c in t)
    except KeyError: keep.append(i); continue
    s = b.decode("utf-8", "ignore")
    if len(s) == 0 or len(s.encode()) != len(b):  # partial UTF-8 piece: keep only if bytes could belong to Thai/kept chars
        # Thai is E0 B8/B9 xx ; keep fragments starting with Thai-ish lead or continuation bytes
        c = b.lstrip(b" ")
        if c and all(x >= 0x80 for x in c) and (c[0] in (0xe0, 0xe2, 0xf0) or 0x80 <= c[0] <= 0xbf): keep.append(i)
        continue
    if all(ok_char(c) for c in s): keep.append(i)
# keep extra vocab ids beyond tokens list (padding)
print("vocab", len(tk.tokens), "keep", len(keep), "%.1f%%" % (100 * len(keep) / len(tk.tokens)))
open(out, "w").write("\n".join(map(str, keep)) + "\n")
