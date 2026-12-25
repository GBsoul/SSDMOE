#!/usr/bin/env python3
"""Text front-end for the ssdmoe engine: GGUF byte-level BPE tokenizer (qwen2 pre-tokenizer),
Qwen3 chat template, streaming output. Standard library only.

  python3 -I chat.py MODEL.gguf                      # interactive chat (/think /more /save /reset /quit)
  python3 -I chat.py MODEL.gguf --prompt "..." [--n 64] [--temp 0]   # one shot
  python3 -I chat.py MODEL.gguf --doc report.txt --save-state report -- --ctx 17000   # read a long document once, keep it on SSD
  python3 -I chat.py MODEL.gguf --load-state report -- --ctx 17000                   # ask about it later, no re-reading
  interactive: /savestate NAME, /loadstate NAME, /states
Extra engine options go after --, e.g.  -- --cache-mb 1500 --ctx 2048
"""
import codecs, json, os, re, struct, subprocess, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ GGUF vocab reader
def read_vocab(path):
    want = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.pre", "tokenizer.ggml.model"}
    out = {}
    with open(path, "rb") as f:
        def r(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        def s():
            return f.read(r("Q")).decode("utf-8", "replace")
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        assert f.read(4) == b"GGUF"
        r("I"); r("Q"); nkv = r("Q")
        for _ in range(nkv):
            k = s(); t = r("I")
            if t == 8:
                v = s()
            elif t == 9:
                at = r("I"); n = r("Q")
                if at == 8:
                    v = [s() for _ in range(n)]
                elif k in want:
                    v = list(struct.unpack("<%d%s" % (n, fm[at]), f.read(sz[at] * n)))
                else:
                    f.seek(sz[at] * n, 1); v = None
            else:
                v = r(fm[t])
            if k in want:
                out[k] = v
            if len(out) == len(want):
                break
    return out

# ------------------------------------------------------------------ tokenizer
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

LETTER_CATS = ("L",)  # qwen35 pre-tokenizer also counts combining marks (\p{M}, e.g. Thai vowels/tones) as letters
def _L(c): return unicodedata.category(c)[0] in LETTER_CATS
def _N(c): return unicodedata.category(c)[0] == "N"
def _S(c): return c.isspace()

def pretokenize(s):
    """Hand-written equivalent of the qwen2 pre-tokenizer regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"""
    out = []; i = 0; n = len(s)
    while i < n:
        c = s[i]
        if c == "'":
            m = None
            for suf in ("re", "ve", "ll", "s", "t", "m", "d"):
                if s[i + 1:i + 1 + len(suf)].lower() == suf:
                    m = suf; break
            if m:
                out.append(s[i:i + 1 + len(m)]); i += 1 + len(m); continue
        j = i + 1 if (c not in "\r\n" and not _L(c) and not _N(c)) else i
        if j < n and _L(s[j]):
            k = j
            while k < n and _L(s[k]): k += 1
            out.append(s[i:k]); i = k; continue
        if _N(c):
            out.append(c); i += 1; continue
        j = i + 1 if c == " " else i
        k = j
        while k < n and not (_S(s[k]) or _L(s[k]) or _N(s[k])): k += 1
        if k > j:
            while k < n and s[k] in "\r\n": k += 1
            out.append(s[i:k]); i = k; continue
        if _S(c):
            k = i
            while k < n and _S(s[k]): k += 1
            last_nl = -1
            for q in range(i, k):
                if s[q] in "\r\n": last_nl = q
            if last_nl >= 0:
                e = last_nl + 1
                out.append(s[i:e]); i = e; continue
            if k == n:
                out.append(s[i:k]); i = k; continue
            if k - 1 > i:
                out.append(s[i:k - 1]); i = k - 1; continue
            out.append(s[i:k]); i = k; continue
        out.append(c); i += 1
    return out

class Tokenizer:
    def __init__(self, path):
        global LETTER_CATS
        v = read_vocab(path)
        LETTER_CATS = ("L", "M") if v.get("tokenizer.ggml.pre") in ("qwen35", "qwen4") else ("L",)
        self.tokens = v["tokenizer.ggml.tokens"]
        types = v["tokenizer.ggml.token_type"]
        self.id = {t: i for i, t in enumerate(self.tokens)}
        self.gemma = v.get("tokenizer.ggml.model") == "gemma4"
        self.oss = v.get("tokenizer.ggml.pre") == "gpt-4o"  # gpt-oss: o200k byte-level BPE + harmony template
        self.ling = v.get("tokenizer.ggml.pre") == "bailingmoe2"  # Ling/Ring 2.0: <role>..</role> template
        self.ink = v.get("tokenizer.ggml.pre") == "inkling2"  # Inkling 2: o200k split, whole-piece lookup first (ignore_merges), <|message_*|> template
        self.q4 = v.get("tokenizer.ggml.pre") == "qwen4"  # Qwen4: qwen35 split + whole-piece lookup first (ignore_merges), "Reasoning effort" system line
        self.kimi = v.get("tokenizer.ggml.pre") == "kimi-k2"  # Kimi: tiktoken-style split with Han runs, <|im_user|> template  # SPM-style BPE: spaces -> ▁, raw UTF-8, <0xXX> byte fallback
        def split_merge(m):
            k = m.find(" ", 1); return (m[:k], m[k + 1:])
        self.ranks = {split_merge(m): i for i, m in enumerate(v["tokenizer.ggml.merges"])}
        self.special = sorted((t for t, ty in zip(self.tokens, types) if ty in (3, 4)), key=len, reverse=True)
        self.special_ids = {self.id[t] for t in self.special}
        self.b2u = bytes_to_unicode(); self.u2b = {u: b for b, u in self.b2u.items()}
        self.eos = v.get("tokenizer.ggml.eos_token_id", self.id.get("<|im_end|>"))
        self.cache = {}

    def _bpe(self, word):
        if word in self.cache: return self.cache[word]
        sym = list(word)
        while len(sym) > 1:
            best = None; br = None
            for k in range(len(sym) - 1):
                rk = self.ranks.get((sym[k], sym[k + 1]))
                if rk is not None and (br is None or rk < br):
                    br = rk; best = k
            if best is None: break
            sym[best:best + 2] = [sym[best] + sym[best + 1]]
        ids = []
        for t in sym:
            if t in self.id: ids.append(self.id[t])
            elif self.gemma:
                for ch in t:
                    if ch in self.id: ids.append(self.id[ch])
                    else: ids.extend(self.id["<0x%02X>" % b] for b in ch.encode("utf-8"))
            else: ids.extend(self.id[ch] for ch in t)
        self.cache[word] = ids
        return ids

    def encode(self, text):
        ids = []; i = 0; n = len(text); seg = 0
        while i < n:
            hit = None
            if text[i] == "<":
                for sp in self.special:
                    if text.startswith(sp, i): hit = sp; break
            if hit:
                ids += self._encode_plain(text[seg:i]); ids.append(self.id[hit]); i += len(hit); seg = i
            else:
                i += 1
        ids += self._encode_plain(text[seg:])
        return ids

    def _encode_plain(self, text):
        if self.gemma:
            ids = []
            for run in re.findall(r"[^\n]+|\n+", text.replace(" ", "\u2581")):
                if run[0] == "\n" and run in self.id: ids.append(self.id[run])
                else: ids += self._bpe(run)
            return ids
        ids = []
        for piece in (pretokenize_o200k(text, k2=self.kimi) if (self.oss or self.kimi or self.ink) else pretokenize(text)):
            w = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            if (self.ink or self.q4) and w in self.id: ids.append(self.id[w]); continue  # llama.cpp ignore_merges
            ids += self._bpe(w)
        return ids

    def token_bytes(self, i):
        t = self.tokens[i]
        if i in self.special_ids: return t.encode("utf-8")
        if self.gemma:
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"): return bytes([int(t[3:5], 16)])
            return t.replace("\u2581", " ").encode("utf-8")
        return bytes(self.u2b.get(ch, 63) for ch in t)

    # ---- chat template (Qwen3 ChatML / Gemma 4)
    def eos_ids(self):
        if self.ink: return sorted({self.id["<|content_model_end_sampling|>"], self.id["<|endoftext|>"]})
        if self.kimi: return sorted({self.eos, self.id["<|im_end|>"]})
        if self.ling: return sorted({self.eos, self.id["<|role_end|>"], self.id.get("<|endoftext|>", self.eos)})
        if self.oss: return [self.id["<|return|>"], self.id["<|call|>"]]
        if self.gemma: return [self.id["<turn|>"], self.id["<eos>"]]
        im_end = self.id["<|im_end|>"]; return [im_end, self.id.get("<|endoftext|>", im_end)]

    @property
    def think_end(self): return "<channel|>" if self.gemma else "</think>"

    def turn_text(self, user, think, first, system=None):
        """one user turn + the start of the model's answer; the previous answer's end token is closed here"""
        if self.ink:  # effort 0 = no thinking; the answer header is forced when thinking is off
            s = ""
            if first:
                if system: s += "<|message_system|><|content_text|>" + system + "<|end_message|>"
                s += "<|message_system|><|content_text|>Thinking effort level: " + ("0.9" if think else "0") + "<|end_message|>"
            else: s += "<|content_model_end_sampling|>"
            return s + "<|message_user|><|content_text|>" + user + "<|end_message|>" + ("" if think else "<|message_model|><|content_text|>")
        if self.kimi:
            s = ("<|im_system|>system<|im_middle|>" + system + "<|im_end|>" if (first and system) else "") if first else "<|im_end|>"
            return s + "<|im_user|>user<|im_middle|>" + user + "<|im_end|><|im_assistant|>assistant<|im_middle|>"
        if self.ling:
            s = ("<role>SYSTEM</role>" + (system + "\n" if system else "") + "detailed thinking " + ("on" if think else "off") + "<|role_end|>") if first else "<|role_end|>"
            return s + "<role>HUMAN</role>" + user + "<|role_end|><role>ASSISTANT</role>"
        if self.oss:  # harmony; reasoning always runs in the analysis channel, think=True asks for more of it
            s = ""
            if first:
                s += ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n"
                      "Current date: " + time.strftime("%Y-%m-%d") + "\n\nReasoning: " + ("high" if think else "low") + "\n\n"
                      "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>")
                if system: s += "<|start|>developer<|message|># Instructions\n\n" + system + "<|end|>"
            else: s += "<|end|>"
            return s + "<|start|>user<|message|>" + user + "<|end|><|start|>assistant"
        if self.gemma:
            s = ""
            if first:
                s += "<bos>"
                if think or system: s += "<|turn>system\n" + ("<|think|>\n" if think else "") + (system or "") + "<turn|>\n"
            else: s += "<turn|>\n"
            return s + "<|turn>user\n" + user + "<turn|>\n<|turn>model\n" + ("" if think else "<|channel>thought\n<channel|>")
        if self.q4:  # the template always opens with the effort line; <think> is opened (and closed when thinking is off) by the template
            s = ""
            if first:
                s += "<|im_start|>system\nReasoning effort is set to " + ("high" if think else "off") + ".<|im_end|>\n"
                if system: s += "<|im_start|>system\n" + system + "<|im_end|>\n"
            else: s += "<|im_end|>\n"
            return s + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>" + ("" if think else "</think>")
        s = ""
        if first and system: s += "<|im_start|>system\n" + system + "<|im_end|>\n"
        s += ("" if first else "<|im_end|>\n") + "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
        return s + ("<think>\n" if think else "<think>\n\n</think>\n\n")  # Qwen3.6 needs <think> opened by the template

# ------------------------------------------------------------------ gpt-4o / o200k pre-tokenizer (gpt-oss)
def _cat(c): return unicodedata.category(c)
def _UP(c): k = _cat(c); return k in ("Lu", "Lt", "Lm", "Lo") or k[0] == "M"
def _LO(c): k = _cat(c); return k in ("Ll", "Lm", "Lo") or k[0] == "M"
def _LET(c): k = _cat(c); return k[0] == "L"
def _contr(s, i):
    if i < len(s) and s[i] == "'":
        for suf in ("s", "t", "re", "ve", "m", "ll", "d"):
            if s[i + 1:i + 1 + len(suf)].lower() == suf: return i + 1 + len(suf)
    return i

def _HAN(c):
    o = ord(c)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2EBEF or 0xF900 <= o <= 0xFAFF or 0x2F800 <= o <= 0x2FA1F
            or 0x2E80 <= o <= 0x2FDF or o == 0x3007 or 0x3021 <= o <= 0x3029 or 0x3038 <= o <= 0x303B)

def pretokenize_o200k(s, k2=False):
    """hand-written equivalent of the gpt-4o regex:
    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:...)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"""
    out = []; i = 0; n = len(s)
    UP = (lambda c: _UP(c) and not _HAN(c)) if k2 else _UP   # kimi-k2: Han runs are their own pieces
    LO = (lambda c: _LO(c) and not _HAN(c)) if k2 else _LO
    def letters_at(j):  # alternatives 1 and 2 starting exactly at j (no prefix); returns end or -1
        k = j
        while k < n and UP(s[k]): k += 1
        for sp in range(k, j - 1, -1):  # alt 1: A* B+ (backtrack A*)
            if sp < n and LO(s[sp]):
                e = sp
                while e < n and LO(s[e]): e += 1
                return _contr(s, e)
        if k > j:  # alt 2: A+ B*
            e = k
            while e < n and LO(s[e]): e += 1
            return _contr(s, e)
        return -1
    while i < n:
        c = s[i]
        if k2 and _HAN(c):
            k = i
            while k < n and _HAN(s[k]): k += 1
            out.append(s[i:k]); i = k; continue
        e = -1
        if c not in "\r\n" and not _LET(c) and not _N(c) and i + 1 < n:
            e2 = letters_at(i + 1)
            if e2 > 0: e = e2
        if e < 0: e = letters_at(i)
        if e > i: out.append(s[i:e]); i = e; continue
        if _N(c):
            k = i
            while k < n and k - i < 3 and _N(s[k]): k += 1
            out.append(s[i:k]); i = k; continue
        j = i + 1 if c == " " else i
        k = j
        while k < n and not (_S(s[k]) or _LET(s[k]) or _N(s[k])): k += 1
        if k > j:
            while k < n and s[k] in ("\r\n" if k2 else "\r\n/"): k += 1
            out.append(s[i:k]); i = k; continue
        if _S(c):
            k = i
            while k < n and _S(s[k]): k += 1
            last_nl = -1
            for q in range(i, k):
                if s[q] in "\r\n": last_nl = q
            if last_nl >= 0: out.append(s[i:last_nl + 1]); i = last_nl + 1; continue
            if k == n or k - 1 == i: out.append(s[i:k]); i = k; continue
            out.append(s[i:k - 1]); i = k - 1; continue
        out.append(c); i += 1
    return out

class ReplyFilter:
    """generated token ids -> (text, is_thinking, event) pieces; hides template control tokens"""
    def __init__(self, tok, think):
        self.tok = tok; self.think = think or tok.oss; self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.hdr = tok.oss; self.chan = ""
    def feed(self, t):
        tok = self.tok
        if tok.oss:
            if t in tok.special_ids:
                name = tok.tokens[t]
                if name in ("<|channel|>", "<|start|>"): self.hdr = True; self.chan = ""
                elif name == "<|message|>":
                    self.hdr = False; th = not self.chan.strip().startswith("final")
                    ev = [("", False, "end_think")] if self.think and not th else []
                    self.think = th; return ev
                return []
            piece = self.dec.decode(tok.token_bytes(t))
            if self.hdr: self.chan += piece; return []
            return [(piece, self.think, None)]
        if tok.ink and t in tok.special_ids:  # <|content_thinking|> opens reasoning, <|content_text|> the answer; other control tokens hidden
            name = tok.tokens[t]
            if name == "<|content_thinking|>": self.think = True; return []
            if name == "<|content_text|>":
                if self.think: self.think = False; return [("", False, "end_think")]
                return []
            return []
        piece = self.dec.decode(tok.token_bytes(t))
        if tok.gemma and t in tok.special_ids and piece != tok.think_end: return []
        if tok.think_end in piece: self.think = False; return [("", False, "end_think")]
        return [(piece, self.think, None)]

# ------------------------------------------------------------------ engine client
class Engine:
    def __init__(self, model, extra):
        exe = os.environ.get("SSDMOE_EXE") or os.path.join(HERE, "ssdmoe")
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        self.guard_log = os.path.join(HERE, "logs", "guard.log")
        self.p = subprocess.Popen([exe, model, "--guard-log", self.guard_log] + extra,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self._read()
        if not line.startswith("READY"):
            raise SystemExit("engine did not start: " + line)
        self.info = line

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            rc = self.p.wait()
            msg = "engine exited (rc=%s)" % rc
            try:
                tail = open(self.guard_log, encoding="utf-8").read().strip().splitlines()[-1:]
                if tail and rc == -9 and abs(time.time() - os.path.getmtime(self.guard_log)) < 30: msg += "\nguard: " + tail[0]
            except OSError:
                pass
            raise SystemExit(msg)
        return line.rstrip("\n")

    def cmd(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def prefill(self, ids):
        self.cmd("P " + " ".join(map(str, ids)))
        while True:
            l = self._read()
            if l.startswith("S "): sys.stderr.write("  [" + l[2:] + "]\n")
            elif l == "OK": return True
            elif l.startswith("E "): self.last_err = l[2:]; print("\n[stopped: %s]" % l[2:]); return False   # 12-24: reason kept for the page

    def image(self, path):
        """engine v44+: append the image embeddings of an .imb file (tools/vision/imgembd) -> tokens used, or None"""
        self.cmd("I " + path)
        while True:
            l = self._read()
            if l.startswith("S "): sys.stderr.write("  [" + l[2:] + "]\n")
            elif l.startswith("OK"): return int(l.split()[1])
            elif l.startswith("E "): sys.stderr.write("[image: %s]\n" % l[2:]); return None

    def state(self, cmd, path):
        """W/O path -> (n_past, MB, secs); raises RuntimeError with the engine's reason"""
        self.cmd("%s %s" % (cmd, path))
        l = self._read()
        if l.startswith("E "): raise RuntimeError(l[2:])
        _, n, mb, secs = l.split(); return int(n), float(mb), float(secs)

    def vocab(self, on):
        """2026-12-05 (engine v41+): Thai-only token filter on/off; send before prefill. Older engines ignore it."""
        self.cmd("V %d" % (1 if on else 0)); return self._read() == "OK"

    def load(self, letter, path):
        """engine v42+: J = join classes, A = allowed ids while the filter is off ("-" clears)"""
        self.cmd("%s %s" % (letter, path)); l = self._read()
        if l != "OK": raise RuntimeError(l)

    def generate(self, n, temp, top_k, top_p, eos):
        self.cmd("G %d %g %d %g %s" % (n, temp, top_k, top_p, ",".join(map(str, eos))))
        while True:
            l = self._read()
            if l.startswith("T "): yield int(l[2:])
            elif l.startswith("S "): sys.stderr.write("\n  [" + l[2:] + "]\n")
            elif l.startswith("E "):
                self.last_end = l[2:]; return

# ------------------------------------------------------------------ main
def main():
    args = sys.argv[1:]
    extra = []
    if "--" in args:
        k = args.index("--"); extra = args[k + 1:]; args = args[:k]
    if not args: print(__doc__); return
    model = args[0]; prompt = None; nmax = 4096; temp = 0.7; think = False; out_path = None; system = None
    doc = None; save_state = None; load_state = None
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--prompt": prompt = args[i + 1]; i += 2
        elif a == "--n": nmax = int(args[i + 1]); i += 2
        elif a == "--temp": temp = float(args[i + 1]); i += 2
        elif a == "--think": think = True; i += 1
        elif a == "--raw": prompt = ("RAW", args[i + 1]); i += 2
        elif a == "--prompt-file": prompt = open(args[i + 1], encoding="utf-8").read(); i += 2
        elif a == "--out": out_path = args[i + 1]; i += 2
        elif a == "--system": system = args[i + 1]; i += 2
        elif a == "--doc": doc = open(args[i + 1], encoding="utf-8").read(); i += 2
        elif a == "--save-state": save_state = args[i + 1]; i += 2
        elif a == "--load-state": load_state = args[i + 1]; i += 2
        else: raise SystemExit("unknown arg " + a)
    t0 = time.time(); tok = Tokenizer(model)
    sys.stderr.write("tokenizer loaded in %.1fs\n" % (time.time() - t0))
    eng = Engine(model, extra)
    sys.stderr.write(eng.info + "\n")
    eos = tok.eos_ids()
    first = True

    reply = []  # text of the last answer (grows with /more)

    def stream():
        rf = ReplyFilter(tok, think); n = 0; was = None
        for t in eng.generate(nmax, temp, 20, 0.8 if temp > 0 else 1.0, eos):
            if t in eos: continue  # keep reading until the engine's "E" line so the protocol stays in sync
            n += 1
            for piece, th, ev in rf.feed(t):
                if ev == "end_think": sys.stdout.write("\n\n"); continue
                if th and was is not True: sys.stdout.write("[คิด] ")
                was = th
                if not th: reply.append(piece)
                sys.stdout.write(piece); sys.stdout.flush()
        tail = rf.dec.decode(b"", final=True); reply.append(tail); sys.stdout.write(tail + "\n")
        end = eng.last_end
        if end == "length": print("[ตัดที่ %d token (--n %d) — พิมพ์ /more เพื่อให้เขียนต่อ]" % (n, nmax))
        elif end == "ctx_full": print("[context เต็มแล้ว — พิมพ์ /save เก็บที่ได้ แล้วเริ่มใหม่ด้วย -- --ctx ที่มากขึ้น เช่น 8192]")
        elif end != "eos": print("[stopped: %s]" % end)

    def turn(user_text):
        nonlocal first
        text = tok.turn_text(user_text, think, first, system)
        first = False
        ids = tok.encode(text)
        if not eng.prefill(ids): return
        reply.clear(); stream()

    def save(path):
        text = "".join(reply)
        blocks = re.findall(r"```[a-zA-Z0-9]*\n(.*?)(?:```|$)", text, re.S)
        body = max(blocks, key=len) if blocks else text  # biggest code block, else the whole answer
        if not path:
            os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
            ext = ".html" if re.search(r"<html|<!doctype", body, re.I) else ".txt"
            path = os.path.join(HERE, "outputs", time.strftime("reply-%Y%m%d-%H%M%S") + ext)
        open(path, "w", encoding="utf-8").write(body)
        print("[บันทึกแล้ว: %s]" % path)
        if path.endswith(".html"): subprocess.run(["open", path])

    states_dir = os.path.join(HERE, "states")

    def state_path(name):
        name = os.path.basename(name.strip()) or "default"
        return os.path.join(states_dir, name + ".state"), os.path.join(states_dir, name + ".json")

    def save_st(name):
        os.makedirs(states_dir, exist_ok=True); sp, jp = state_path(name)
        try: n, mb, secs = eng.state("W", sp)
        except RuntimeError as e: print("[บันทึกสถานะไม่ได้: %s]" % e); return
        json.dump({"first": first, "tokens": n, "model": os.path.basename(model), "saved": time.strftime("%Y-%m-%d %H:%M"),
                   "note": note[0][:200]}, open(jp, "w", encoding="utf-8"), ensure_ascii=False)
        print("[บันทึกสถานะ '%s': %d token, %.0f MB, %.2f วิ → %s]" % (os.path.basename(sp)[:-6], n, mb, secs, sp))

    def load_st(name):
        nonlocal first
        sp, jp = state_path(name)
        try: n, mb, secs = eng.state("O", sp)
        except RuntimeError as e: print("[โหลดสถานะไม่ได้: %s]" % e); return False
        meta = json.load(open(jp, encoding="utf-8")) if os.path.exists(jp) else {}
        first = meta.get("first", False); note[0] = meta.get("note", "")
        print("[โหลดสถานะ '%s': %d token, %.0f MB ใน %.2f วิ%s]" % (os.path.basename(sp)[:-6], n, mb, secs, (" — " + note[0][:60]) if note[0] else ""))
        return True

    def list_st():
        if not os.path.isdir(states_dir): print("[ยังไม่มีสถานะที่บันทึกไว้]"); return
        for f in sorted(os.listdir(states_dir)):
            if f.endswith(".json"):
                m = json.load(open(os.path.join(states_dir, f), encoding="utf-8"))
                print("  %-20s %6d token  %s  %s" % (f[:-5], m.get("tokens", 0), m.get("saved", ""), m.get("note", "")[:50]))

    note = [""]
    if load_state and not load_st(load_state): return
    if doc is not None:  # one user turn holding the document, answered with a short acknowledgement
        nonlocal_first = first
        text = tok.turn_text("นี่คือเอกสาร อ่านแล้วรอคำถามเกี่ยวกับเอกสารนี้:\n\n" + doc.strip(), False, nonlocal_first) + "อ่านเอกสารแล้วครับ ถามได้เลย"
        ids = tok.encode(text); sys.stderr.write("document: %d tokens\n" % len(ids)); t0 = time.time()
        if not eng.prefill(ids): return
        first = False; note[0] = doc.strip().splitlines()[0] if doc.strip() else ""
        sys.stderr.write("document read in %.1fs\n" % (time.time() - t0))
    if save_state and doc is not None: save_st(save_state)

    if isinstance(prompt, tuple):  # raw completion, no chat template
        ids = tok.encode(prompt[1]); sys.stderr.write("ids: %s\n" % ids)
        if eng.prefill(ids):
            out = b""
            for t in eng.generate(nmax, temp, 20, 1.0, eos):
                out += tok.token_bytes(t)
            print(prompt[1] + out.decode("utf-8", "replace"))
    elif prompt is not None:
        turn(prompt)
        if out_path: save(out_path)
        if save_state and doc is None: save_st(save_state)
    else:
        print("พิมพ์ข้อความ (/more เขียนต่อ, /save [ไฟล์] เก็บโค้ด/คำตอบล่าสุด, /think สลับโหมดคิด, /reset ล้างบทสนทนา, /quit ออก)")
        print("สถานะบน SSD: /savestate ชื่อ  /loadstate ชื่อ  /states (ดูรายการ)")
        while True:
            try: u = input("\n> ").strip()
            except EOFError: break
            if not u: continue
            if u == "/quit": break
            if u == "/think": think = not think; print("think =", think); continue
            if u == "/reset": eng.cmd("R"); eng._read(); first = True; print("reset"); continue
            if u == "/more":
                if getattr(eng, "last_end", "") == "length": stream()
                else: print("[ไม่มีคำตอบที่ถูกตัดค้างไว้]")
                continue
            if u.startswith("/savestate"): save_st(u[10:].strip()); continue
            if u.startswith("/loadstate"): load_st(u[10:].strip()); continue
            if u == "/states": list_st(); continue
            if u.startswith("/save"): save(u[5:].strip()); continue
            turn(u)
    try: eng.cmd("Q")
    except BrokenPipeError: pass

if __name__ == "__main__":
    main()
