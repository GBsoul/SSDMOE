"""ssdmoe live view: runs the engine and streams what every part of the Mac is doing to a local web page.

  cd ssdmoe && python3 -I viz/server.py ../models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf [--port 8767] [-- engine options]
  then open http://127.0.0.1:8767

Sources: engine --viz file (experts per layer and where they came from, timings, which experts sit in RAM),
macmon (CPU/GPU temperature, power, frequency; sudo-less), mach host_processor_info (per-core load),
vm_stat / sysctl (memory, swap, pressure).
"""
import codecs, collections, ctypes, ctypes.util, http.server, importlib.util, json, os, queue, re, shutil, signal, socketserver, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSD = os.path.dirname(HERE)
sys.path.insert(0, HERE); import memory, scripts, routecli, pair, central, pending; NOTES = memory.Notebook()   # 2026-12-04: summary on context overflow + notebook

# ------------------------------------------------------------------ fan-out to browsers
clients = []; clients_lock = threading.Lock(); last = {}  # last event of each kind, replayed to new clients


RECENT = collections.deque(maxlen=20000); BOOT = "%x" % int(time.time()); SEQ = [0]   # 12-25: a browser / bot that lost the connection gets the missed text on reconnect (Last-Event-ID)


def emit(ev, keep=None):
    if pending.TERM and ev.get("t") == "phase" and ev.get("p") in ("done", "stopped"): return   # 12-25: the page is closing; the answer goes on after the next start
    if keep: last[keep] = ev
    data = json.dumps(ev, ensure_ascii=False)
    with clients_lock:
        n = 0; pending.saw(ev)
        if ev.get("t") in ("tok", "phase", "fix", "pair", "warn", "resume"): SEQ[0] += 1; n = SEQ[0]; RECENT.append((n, data))
        for q in clients:
            if n or q.qsize() < 2000: q.put((n, data))


# ------------------------------------------------------------------ system sampler
class CpuLoad:
    """per-core load via host_processor_info (no subprocess)"""
    def __init__(self):
        self.lib = ctypes.CDLL(ctypes.util.find_library("System"))
        self.lib.mach_host_self.restype = ctypes.c_uint
        self.lib.mach_task_self.restype = ctypes.c_uint
        self.prev = None

    def sample(self):
        ncpu = ctypes.c_uint(); info = ctypes.POINTER(ctypes.c_int)(); cnt = ctypes.c_uint()
        if self.lib.host_processor_info(self.lib.mach_host_self(), 2, ctypes.byref(ncpu), ctypes.byref(info), ctypes.byref(cnt)) != 0:
            return []
        ticks = [[info[i * 4 + k] & 0xffffffff for k in range(4)] for i in range(ncpu.value)]
        self.lib.vm_deallocate(self.lib.mach_task_self(), ctypes.cast(info, ctypes.c_void_p), ctypes.c_size_t(cnt.value * 4))
        out = []
        if self.prev:
            for a, b in zip(ticks, self.prev):
                d = [(x - y) & 0xffffffff for x, y in zip(a, b)]; tot = sum(d)
                out.append(round(100.0 * (tot - d[2]) / tot, 1) if tot else 0.0)
        self.prev = ticks
        return out


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True).stdout


def vm():
    s = sh("vm_stat"); page = int(re.search(r"page size of (\d+)", s).group(1))
    g = lambda k: int(re.search(k + r":\s+(\d+)", s).group(1)) * page / 1048576 if re.search(k + r":\s+(\d+)", s) else 0
    sw = sh("sysctl", "-n", "vm.swapusage"); m = re.search(r"used = ([\d.]+)M", sw)
    pl = int((sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip() or 1))
    return {"free": g("Pages free"), "active": g("Pages active"), "inactive": g("Pages inactive"), "wired": g("Pages wired down"),
            "compressed": g("Pages occupied by compressor"), "file": g("File-backed pages"), "purgeable": g("Pages purgeable"),
            "swap": float(m.group(1)) if m else 0.0, "pressure": pl}


macmon_last = {}


def macmon_reader():
    exe = shutil.which("macmon")
    if not exe:
        emit({"t": "warn", "msg": "ไม่มี macmon: ไม่มีค่าอุณหภูมิ/วัตต์ (brew install macmon)"}); return
    p = subprocess.Popen([exe, "pipe", "-i", "1000"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        try: macmon_last.update(json.loads(line))
        except ValueError: pass


def sys_loop():
    cpu = CpuLoad(); cpu.sample()
    while True:
        time.sleep(0.5)
        try:
            ev = {"t": "sys", "cores": cpu.sample(), "vm": vm(), "mm": macmon_last}
            emit(ev, keep="sys")
        except Exception as e:  # keep sampling even if one source hiccups
            emit({"t": "warn", "msg": "sys: %s" % e})


# ------------------------------------------------------------------ engine + viz tail
VIZ_GEN = [0]


def tail_viz(path, gen):
    while not os.path.exists(path):
        if VIZ_GEN[0] != gen: return
        time.sleep(0.1)
    f = open(path, encoding="utf-8")
    buf = ""
    xbuf = []
    while True:
        if VIZ_GEN[0] != gen: f.close(); return
        chunk = f.readline()
        if not chunk: time.sleep(0.02); continue
        buf += chunk
        if not buf.endswith("\n"): continue
        line = buf.rstrip("\n"); buf = ""
        k, _, rest = line.partition(" ")
        if k != "X" and xbuf: emit({"t": "xb", "evs": xbuf}); xbuf = []  # 2026-11-11: flush the per-token batch of expert events
        if k == "I":
            emit({"t": "info", **{a: float(b) for a, b in (x.split("=") for x in rest.split())}}, keep="info")
        elif k == "X":
            p = rest.split(); e = [[int(a), s, float(w)] for a, s, w in (x.split(":") for x in p[2:])]
            tok = int(p[0])
            if xbuf and xbuf[-1]["tok"] != tok: emit({"t": "xb", "evs": xbuf}); xbuf = []  # one SSE message per token instead of one per layer (40x fewer)
            xbuf.append({"t": "x", "tok": tok, "layer": int(p[1]), "e": e})
        elif k == "Y":
            p = rest.split(); e = [[int(a), s, int(c)] for a, s, c in (x.split(":") for x in p[2:])]
            emit({"t": "y", "T": int(p[0]), "layer": int(p[1]), "e": e})
        elif k == "K":
            p = rest.split()
            names = ["phase", "n", "secs", "read_mb", "hits", "misses", "pf_used", "pf_issued", "io_wait", "attn", "moe", "route", "out", "footprint", "swap", "pressure"]
            ev = {"t": "k"}
            for n, v in zip(names, p): ev[n] = v if n == "phase" else float(v)
            emit(ev, keep="k")
        elif k == "M":
            emit({"t": "m", "bits": rest.strip()}, keep="m")


# ------------------------------------------------------------------ images (2026-12-09, engine v44)
# The vision tower runs in a short-lived helper (tools/vision/imgembd = llama.cpp mtmd) that writes an .imb file the engine reads with "I path".
IMG_DIR = os.path.join(SSD, "logs", "img")
IMG_EXE = os.path.join(SSD, "tools", "vision", "imgembd")
IMG_MARK = "<|vision_start|><|image_pad|><|vision_end|>"
IMG_MAX_TOKENS = int(os.environ.get("SSDMOE_IMG_TOKENS", "1024"))   # per image; 300 tokens read in ~13 s on the M2 Pro


def mmproj_for(model):
    """vision file that belongs to a model: mmproj*.gguf in the same folder (None = this model cannot read images here)"""
    import glob
    c = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(model)), "mmproj*.gguf")))
    return c[0] if c and os.path.exists(IMG_EXE) else None


def image_source(src):
    """a local file path or a data: URL from the browser -> path of a local file (None = not usable)"""
    import base64, hashlib
    if isinstance(src, str) and src.startswith("data:image/") and ";base64," in src:
        head, b64 = src.split(";base64,", 1); ext = {"jpeg": "jpg", "png": "png", "webp": "webp", "gif": "gif"}.get(head[11:].lower())
        if not ext or len(b64) > 40_000_000: return None
        try: raw = base64.b64decode(b64)
        except ValueError: return None
        os.makedirs(IMG_DIR, exist_ok=True)
        path = os.path.join(IMG_DIR, hashlib.sha1(raw).hexdigest()[:16] + "." + ext)
        if not os.path.exists(path): open(path, "wb").write(raw)
        return path
    if isinstance(src, str) and os.path.isfile(src) and src.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")): return src
    return None


def encode_image(model, mmproj, path):
    """-> (imb path, tokens) or (None, reason). Cached by file content."""
    import hashlib, struct
    os.makedirs(IMG_DIR, exist_ok=True)
    h = hashlib.sha1(open(path, "rb").read() + os.path.basename(mmproj).encode() + str(IMG_MAX_TOKENS).encode()).hexdigest()[:16]
    out = os.path.join(IMG_DIR, h + ".imb")
    if not os.path.exists(out):
        try: r = subprocess.run([IMG_EXE, model, mmproj, path, out + ".tmp", str(IMG_MAX_TOKENS)], capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired: return None, "หมดเวลา"
        if r.returncode != 0 or not os.path.exists(out + ".tmp"): return None, (r.stderr.strip().splitlines() or ["อ่านไฟล์ภาพไม่ได้"])[-1][:120]
        os.replace(out + ".tmp", out)
    try: magic, n, e, npos = struct.unpack("<4i", open(out, "rb").read(16))
    except (OSError, struct.error): return None, "ไฟล์ผลลัพธ์เสีย"
    return out, n


def remembering(text): return memory.remember_cmd(text) is not None


SILENT = int(os.environ.get("SSDMOE_SILENT") or 120)   # seconds without a token before the engine counts as hung


class Chat:
    """All engine work happens on one worker thread: type-ahead prefill of the draft, answering, idle warm-up."""
    CHUNK = 256          # type-ahead prefill granularity (tokens)
    WARM_EVERY = 10.0    # seconds between idle residency checks

    def __init__(self, model, extra):
        spec = importlib.util.spec_from_file_location("chat", os.path.join(SSD, "chat.py"))
        chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)
        self.tok = chat.Tokenizer(model); self.chatmod = chat; self.temp = 0.2 if any(w in os.path.basename(model).lower() for w in ("qwen4", "srida")) else 0.7   # 12-18: Qwen4-TH hard sets +1.5 at 0.2
        self.vizpath = os.path.join(HERE, "live.viz")
        if os.path.exists(self.vizpath): os.remove(self.vizpath)
        VIZ_GEN[0] += 1
        threading.Thread(target=tail_viz, args=(self.vizpath, VIZ_GEN[0]), daemon=True).start()
        self.model = model; self.alive = True
        self.eng = chat.Engine(model, ["--viz", self.vizpath] + extra)
        name = os.path.basename(model).replace(".gguf", "")
        self.name = name; self.extra = extra
        self.eos = self.tok.eos_ids()
        self.mmproj = mmproj_for(model) if getattr(self.tok, "q4", False) else None; self.turn_imgs = []   # images of the turn being answered: [(imb, tokens)]
        pad = self.tok.encode("<|image_pad|>") if self.mmproj else []; self.img_pad = pad[0] if len(pad) == 1 else None
        self.first = True; self.busy = False; self.stop_req = False
        self.done = threading.Event(); self.last_ans = None   # 2026-12-07 pair check: lets another thread wait for the end of an answer
        self.cv = threading.Condition()
        self.draft = None; self.job = None; self.reset_req = False
        self.committed = []; self.have_ck = False   # tokens of the current turn already prefilled (type-ahead)
        self.pos = 0   # tokens in the engine context (n_past), tracked here to plan long answers
        self.hist = []; self.summary = None; self.dirty = 0; self.noted = set(); self.mem_req = False   # memory: (question, answer) texts, summary of older turns, exchanges not yet summarised, note ids already in the context
        self.typeahead = not (self.tok.gemma or self.tok.oss or self.tok.ling or self.tok.kimi or self.tok.ink or self.tok.q4)  # gemma4: think flag lives in the first system turn and SWA rows are a ring -> no type-ahead
        self.limit = 0   # 12-25: time by which the engine must show a sign of life while answering
        threading.Thread(target=self._worker, daemon=True).start(); threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        """an engine that is alive but silent for minutes would hold the answer for ever: kill it, the answer then goes on in a new one"""
        while self.alive:
            time.sleep(2)
            if self.limit and time.time() > self.limit:
                self.limit = 0; sys.stderr.write("[viz] engine silent too long -> killed\n"); sys.stderr.flush()
                try: self.eng.p.kill()
                except OSError: pass

    # ---- requests from http threads
    def set_draft(self, text):
        with self.cv: self.draft = text; self.cv.notify()

    def ask(self, text, think, nmax, images=None, aid=None, old=None):
        with self.cv:
            if self.busy or self.job or not self.alive or self.eng.p.poll() is not None: return False   # 11-13: dead engine -> refuse (bot waited forever)
            self.job = (text, think, nmax, images or [], aid, old); self.cv.notify(); return True

    def restore(self, j): self.hist = [tuple(x) for x in j.get("hist") or []]; self.summary = j.get("summary"); self.use_central = j.get("central", True)

    def reset(self):
        with self.cv:
            if self.busy: return False
            self.reset_req = True; self.cv.notify(); return True

    # ---- worker
    def _header(self):
        return ("" if self.first else "<|im_end|>\n") + "<|im_start|>user\n"

    def _stable_prefix(self, text):
        """part of the draft that will not change its tokens: up to the last whitespace that has text after it"""
        cut = max(text.rfind(" "), text.rfind("\n"), text.rfind("\t"))
        return text[:cut] if cut > 0 else ""

    def _ensure_ck(self):
        if not self.have_ck:
            self.eng.cmd("C"); self.eng._read(); self.have_ck = True

    def _rollback(self):
        self.eng.cmd("U"); r = self.eng._read(); self.committed = []
        if r.startswith("OK "): self.pos = int(r.split()[1])
        emit({"t": "draft", "committed": 0, "note": "แก้ข้อความ: ย้อนกลับ"})

    def _prefill(self, ids):
        self.limit = time.time() + 240 + 0.4 * len(ids) + (120 if self.turn_imgs else 0)
        try: return self._prefill1(ids)
        finally: self.limit = 0

    def _prefill1(self, ids):
        imgs = list(self.turn_imgs)
        if not imgs or self.img_pad not in ids:
            ok = self.eng.prefill(ids)
            if ok: self.pos += len(ids)
            return ok
        seg = []   # an <|image_pad|> of this turn stands for one image: text before it, the image embeddings, then the rest
        for t in list(ids) + [None]:
            if t is not None and not (t == self.img_pad and imgs): seg.append(t); continue
            if seg:
                if not self.eng.prefill(seg): return False
                self.pos += len(seg); seg = []
            if t is not None:
                n = self.eng.image(imgs.pop(0)[0])
                if n is None: return False
                self.pos += n
        return True

    def _ctx(self):
        return int(self.eng.info.split("ctx=")[1].split()[0])

    def _fresh(self):
        """empty the engine context (new conversation inside the engine)"""
        self.eng.cmd("R"); self.eng._read(); self.first = True; self.committed = []; self.have_ck = False; self.pos = 0; self.noted = set()

    def _advance_draft(self, text):
        """prefill at most one chunk of the stable part of the draft; returns True if more work is left"""
        if not self.typeahead: return False
        stable = self._stable_prefix(text)
        target = self.tok.encode(self._header() + stable) if stable else []
        if len(target) > 1: target = target[:-1]  # last token may still merge with what comes next
        c = self.committed
        if c and target[:len(c)] != c:
            self._rollback(); c = self.committed
        todo = target[len(c):]
        if not todo: return False
        if self.pos + len(todo) + self.PLAN_ANS >= self._ctx(): return False
        self._ensure_ck()
        part = todo[:self.CHUNK]; t0 = time.time()
        if not self._prefill(part): self.committed = []; self.have_ck = False; return False
        self.committed = c + part
        emit({"t": "draft", "committed": len(self.committed), "secs": time.time() - t0})
        return len(todo) > len(part)

    # ---- memory (viz/memory.py): summary of older turns + notebook
    def _gen_text(self, n, temp):
        """generate without showing it in the chat (thinking off); returns the text"""
        rf = self.chatmod.ReplyFilter(self.tok, False); out = []; k = 0; sent = False
        for t in self.eng.generate(n, temp, 20, 0.9, self.eos):
            if self.stop_req and not sent:
                try: os.kill(self.eng.p.pid, signal.SIGUSR1); sent = True
                except OSError: pass
            k += 1
            if t in self.eos: continue
            for piece, th, ev in rf.feed(t):
                if piece and not th: out.append(piece)
        self.pos += k - (1 if self.eng.last_end in ("eos", "ctx_full") else 0)
        return "".join(out)

    def _summarize(self, why):
        """self.summary (+ notebook facts) from the conversation so far. With room left the live context is used
        (nothing is read again); without room a text transcript is read in a fresh context."""
        if not self.hist or not self.dirty: return bool(self.summary)
        t0 = time.time(); ctx = self._ctx()
        emit({"t": "phase", "p": "note", "msg": why + " → กำลังย่อบทสนทนาเก่าเป็นสรุป…", "mid": True})
        prompt = memory.sum_prompt(NOTES.state()["notes"])
        ids = self.tok.encode(self.tok.turn_text(prompt, False, self.first))
        if not self.first and self.pos + len(ids) + memory.SUM_MAX + 8 < ctx:
            if not self._prefill(ids): return False
            summ, facts = memory.parse_summary(self._gen_text(memory.SUM_MAX, 0.3))
            if self.stop_req or len(summ) < 10: return False
        else:   # no room: read the text of the turns again, oldest first, in as many rounds as it takes (each round folds into the summary)
            hist = list(self.hist); summ = self.summary; facts = []; budget = ctx - memory.SUM_MAX - 64
            while hist:
                k = len(hist); per = 1200
                while True:
                    ids = self.tok.encode(self.tok.turn_text(memory.transcript(summ, hist[:k], per) + "\n\n" + prompt, False, True))
                    if len(ids) <= budget: break
                    if k > 1: k -= 1
                    elif per > 150: per //= 2
                    else: return False
                self._fresh()
                if not self._prefill(ids): return False
                self.first = False
                s1, f1 = memory.parse_summary(self._gen_text(memory.SUM_MAX, 0.3))
                if self.stop_req or len(s1) < 10: return False
                summ = memory.cut(s1, 1500); facts += f1; hist = hist[k:]
        self.summary = memory.cut(summ, 1500); self.dirty = 0; self.hist = self.hist[-2:]
        added = 0
        if NOTES.state()["auto"]:
            for f in facts: added += 1 if NOTES.add(f, "auto") else 0
        emit({"t": "memory", "summary": self.summary, "added": added})
        emit({"t": "phase", "p": "note", "msg": "ย่อบทสนทนาเก่าแล้ว ใช้ %.0f วิ" % (time.time() - t0) + (" · จดลงสมุดความจำ %d ข้อ" % added if added else "")})
        return True

    def _fix_leaks(self, text, ans):
        """foreign words that slipped into a Thai answer -> ask the model for the Thai words (hidden, rolled back afterwards) and return the repaired text"""
        words = memory.leaks(text, ans)
        if not words or self.stop_req: return None
        ids = self.tok.encode(self.tok.turn_text(memory.leak_prompt(words), False, False)); n = 16 * len(words) + 8
        if self.pos + len(ids) + n + 8 >= self._ctx(): return None
        t0 = time.time(); self.eng.cmd("C"); ck = self.eng._read().startswith("OK"); pos0 = self.pos
        try:
            if not self._prefill(ids): return None
            reply = self._gen_text(n, 0.2)
        finally:
            if ck:
                try:
                    self.eng.cmd("U"); r = self.eng._read()
                    if r.startswith("OK "): self.pos = int(r.split()[1])
                except OSError: pass   # 12-24: engine gone
            self.have_ck = False; self.committed = []
            sys.stderr.write("[viz] leak fix %s -> pos %d (was %d) %.1fs\n" % (words, self.pos, pos0, time.time() - t0)); sys.stderr.flush()
        fixed, k = memory.apply_leaks(ans, words, reply)
        return fixed if k else None

    def _restart_block(self, text):
        """memory text for the first turn of a restarted context, kept under a quarter of the context"""
        lim = max(200, self._ctx() // 4); notes = NOTES.pick(text, set(), True); b = ""
        for nrec, per in ((2, 700), (2, 350), (1, 350), (1, 150), (0, 0)):
            b = memory.block_before(self.summary, self.hist[-nrec:] if nrec else [], notes, per)
            if len(self.tok.encode(b)) <= lim: break
        self.noted = {n["id"] for n in notes}
        return b

    def _with_notes(self, text):
        notes = NOTES.pick(text, self.noted, self.first)
        self.noted |= {n["id"] for n in notes}; extra = ""
        if self.first: self.cfiles = set()
        if getattr(self, "use_central", True) and NOTES.state().get("central", True) and not remembering(text):   # 12-25: central memory (viz/central.py)
            try:
                extra, files = central.block(text, getattr(self, "cfiles", set()))
                if files: self.cfiles = getattr(self, "cfiles", set()) | set(files); emit({"t": "phase", "p": "note", "msg": "ใช้ความจำกลาง: " + ", ".join(files)})
            except Exception as e: sys.stderr.write("[viz] central memory: %s\n" % e)
        self.turn_extra = extra; return text + memory.block_after(notes) + extra

    def remember(self):
        """page button: write notebook facts from this chat now"""
        with self.cv:
            if self.busy or self.job: return False
            self.mem_req = True; self.cv.notify(); return True

    def stop(self):
        """ask the engine to stop generating after the current token (SIGUSR1); a stop during prefill is applied at the first token"""
        if not self.busy: return False
        self.stop_req = True; return True

    def _script_mode(self, text):
        """2026-12-05 (engine v42): no Thai/Latin glued inside a word (J, all answers); a question about another language opens only that
        language's scripts on top of the Thai list (V 0 + A); a language question with no other script (English ...) keeps the Thai filter."""
        try:
            if not getattr(self, "j_done", False):
                self.j_done = True; self.eng.load("J", scripts.join_file(self.tok, self.model))
            vk = self.extra[self.extra.index("--vocab-keep") + 1] if "--vocab-keep" in self.extra else None
            rt = routecli.route(text)   # 2026-12-06: optional SystemOne router (router/serve.py); None = not running -> regex rules as before
            if rt: emit({"t": "phase", "p": "note", "msg": "router: %s%s (%d ms)" % (routecli.TH.get(rt["type"], rt["type"]), " · เกี่ยวกับภาษาอื่น" if rt["lang_on"] else "", rt.get("ms", 0))})
            self.last_route = rt
            is_lang = rt["lang_on"] if rt else memory.lang_question(text)
            sc = scripts.wanted(text) if vk and is_lang else []
            if sc:
                self.eng.load("A", scripts.allow_file(self.tok, self.model, vk, sc))
                emit({"t": "phase", "p": "note", "msg": "คำถามเกี่ยวกับภาษาอื่น → เปิดตัวอักษร %s ในคำตอบนี้" % ", ".join(sc)})
            off = bool(sc)
            if off != getattr(self, "vk_off", False): self.eng.vocab(not off); self.vk_off = off
        except (Exception, SystemExit) as e: sys.stderr.write("[viz] script mode failed: %s\n" % e)

    PLAN_ANS = 2048    # room an answer should have; if the context has less, start a fresh one first
    CONT_TAIL = 1024   # when the context fills mid-answer: keep the question + this many last tokens and keep writing
    HARD_CAP = 100000   # n=0 ("until done"); 12-25: was 16000, real endless loops are caught by pending.looping()

    # ---- 2026-12-25 (user: "ถึงตัด พอว่างลง ก็กลับมาตอบต่อ"): an answer that was cut is parked and goes on by itself
    WAIT_MAX = 12 * 3600    # seconds to wait for the Mac to calm down before giving up
    self_heals = True  # main loop: leave a dead engine alone while this chat is answering

    @staticmethod
    def _pressure():
        f = os.environ.get("SSDMOE_PRESSFAKE")   # tests
        try: return int(open(f).read() if f else sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip() or 1)
        except (OSError, ValueError): return 1

    def _recover(self, why, ntok, extra=0):
        """wait until RAM is free again, bring the engine back (new process if it died) with an empty context. False = stopped by the user / gave up"""
        dead = self.eng.p.poll() is not None
        sys.stderr.write("[viz] answer parked at %d tokens (%s): %s\n" % (ntok, "engine dead" if dead else "engine stopped it", why)); sys.stderr.flush()
        t0 = time.time(); calm = 0; told = -99; loads = 0
        while True:
            if self.stop_req or not self.alive: return False
            if time.time() - t0 > self.WAIT_MAX: return False
            if time.time() - told >= 30:
                told = time.time(); emit({"t": "phase", "p": "note", "mid": True, "park": True, "msg": "⏸ เครื่องไม่ว่าง พักคำตอบไว้ที่ %d token จะเขียนต่อเองเมื่อว่าง (รอมา %d วิ)" % (ntok, time.time() - t0)})
            pl = self._pressure(); ok = pl <= 1 or (pl == 2 and avail_mb() > 3000)
            calm = calm + 1 if ok else 0
            if calm < (6 if pl <= 1 else 15) + extra: time.sleep(1); continue
            try:
                if self.eng.p.poll() is not None:
                    VIZ_GEN[0] += 1
                    if os.path.exists(self.vizpath): os.remove(self.vizpath)
                    threading.Thread(target=tail_viz, args=(self.vizpath, VIZ_GEN[0]), daemon=True).start()
                    loads += 1; self.eng = self.chatmod.Engine(self.model, ["--viz", self.vizpath] + self.extra); self.j_done = False; self.vk_off = False
                self._fresh(); break
            except (SystemExit, OSError, ValueError) as e:   # could not load / died again: wait more
                sys.stderr.write("[viz] recover: %s\n" % e); calm = -min(10 * max(1, loads), 300)
                if loads >= 60: return False
        emit({"t": "phase", "p": "note", "mid": True, "park": False, "msg": "▶ เครื่องว่างแล้ว เขียนต่อจากเดิม (พักไป %d วิ)" % (time.time() - t0)})
        return True

    def _gen_safe(self, *a):
        self.limit = time.time() + SILENT
        try:
            for t in self.eng.generate(*a): self.limit = time.time() + SILENT; yield t
        except (SystemExit, OSError) as e:
            try: self.eng.p.wait(5)
            except subprocess.TimeoutExpired: raise e
            self.eng.last_end = "engine died: %s" % str(e).split("\n")[0]
        finally: self.limit = 0

    def _engine_try(self, f, *a):
        """run an engine call; a dead engine becomes False instead of ending the answer"""
        try: return f(*a)
        except (SystemExit, OSError) as e:
            try: self.eng.p.wait(5)
            except subprocess.TimeoutExpired: raise e
            self.eng.last_err = str(e); return False

    def _answer(self, text, think, nmax, images=(), aid=None, old=None):
        """12-25: any engine failure the body does not handle itself comes back here: wait, start the engine again, go on from the last word"""
        self.busy = True; self.stop_req = False; self.last_ans = None; self.gen_now = list(old or []); tries = 0
        try:
            if aid:
                pending.start(aid, text, think)
                pending.begin({"aid": aid, "q": text, "think": think, "n": nmax, "images": list(images), "central": getattr(self, "use_central", True), "file": relm(self.model), "hist": self.hist, "summary": self.summary, "t": time.time()}, self.gen_now)
            while True:
                why = self._answer1(text, think, nmax, images, old)
                if why is None: return
                tries += 1; dead = self.eng.p.poll() is not None
                if self.stop_req: emit({"t": "phase", "p": "stopped", "msg": "หยุดตามที่กด · คำตอบที่เขียนไว้ยังอยู่"}); return
                if tries > (6 if dead else 2) or not self._recover(why, len(self.gen_now)): emit({"t": "phase", "p": "stopped", "msg": "หยุดตามที่กด · คำตอบที่เขียนไว้ยังอยู่" if self.stop_req else "ทำต่อไม่สำเร็จ (%s) · คำตอบที่เขียนไว้ยังอยู่" % why}); return
                old = list(self.gen_now)
        finally:
            pending.end(); self.turn_imgs = []; self.busy = False; self.done.set()

    def _answer1(self, text, think, nmax, images=(), old=None):
        """old = tokens already written (list) when the answer goes on after a failure; returns None when finished, else the reason it broke"""
        sent = False; self.turn_imgs = []; utext = text; loop = False
        cap = nmax if nmax > 0 else self.HARD_CAP
        try:
            ctx = self._ctx()
            want = memory.remember_cmd(text) if old is None else None
            if want and getattr(self, "use_central", True) and NOTES.state().get("central", True):
                try: central.add(want)
                except OSError as e: sys.stderr.write("[viz] central memory write: %s\n" % e)
            if want and NOTES.add(want, "user"):
                emit({"t": "memory", "added": 1}); emit({"t": "phase", "p": "note", "msg": "จดลงสมุดความจำแล้ว"})
            noted0 = set(self.noted); pre = ""
            if images:
                if not self.mmproj or self.img_pad is None:
                    emit({"t": "phase", "p": "prefill", "n": 0, "reused": 0, "think": False}); emit({"t": "phase", "p": "stopped", "msg": "โมเดลนี้ยังอ่านภาพไม่ได้ (ไม่มีไฟล์ mmproj ในโฟลเดอร์โมเดล) ใช้ Qwen4 เพื่ออ่านภาพ"}); return
                for i, src in enumerate(images[:4]):
                    emit({"t": "phase", "p": "note", "msg": "กำลังแปลงภาพ %d/%d…" % (i + 1, min(len(images), 4)), "mid": True})
                    path = image_source(src); imb, n = encode_image(self.model, self.mmproj, path) if path else (None, "ไม่ใช่ไฟล์ภาพที่รองรับ")
                    if not imb:
                        emit({"t": "phase", "p": "prefill", "n": 0, "reused": 0, "think": False}); emit({"t": "phase", "p": "stopped", "msg": "อ่านภาพไม่สำเร็จ: %s" % n}); return
                    self.turn_imgs.append((imb, n))
                text = IMG_MARK * len(self.turn_imgs) + text
            xt = sum(n - 1 for _, n in self.turn_imgs)   # context cells the images take beyond their pad tokens
            if xt + 512 >= ctx:
                emit({"t": "phase", "p": "prefill", "n": 0, "reused": 0, "think": False}); emit({"t": "phase", "p": "stopped", "msg": "ภาพใช้ %d token เกิน context ที่ตั้งไว้" % xt}); return
            withn = self._with_notes(text); full = self.tok.encode(self.tok.turn_text(withn, think, self.first))
            if self.first and self.hist:   # 12-25: the engine was restarted between two questions: give it the conversation back as text
                pre = self._restart_block(text); full = self.tok.encode(self.tok.turn_text(pre + text + self.turn_extra, think, True))
            c = self.committed; reused = 0
            if c and full[:len(c)] == c: reused = len(c); rest = full[len(c):]
            else:
                if c: self._rollback()
                rest = full
            # plan first: question + a full answer must fit in what is left, else start a fresh context now
            if not self.first and self.pos + len(rest) + xt + min(cap, self.PLAN_ANS) >= ctx:
                left = ctx - self.pos; self.noted = noted0
                if NOTES.state()["summarize"]:
                    if c and reused: self._rollback()   # the draft read ahead sits in the context as an open user turn
                    ok = self._summarize("context เหลือ %d token" % left)
                    if self.stop_req: emit({"t": "phase", "p": "stopped", "msg": "หยุดระหว่างย่อบทสนทนา"}); return
                    self._fresh(); pre = self._restart_block(text)
                    emit({"t": "phase", "p": "note", "msg": "เริ่มบริบทใหม่พร้อมสรุปและข้อความล่าสุด" if ok else "ย่อไม่สำเร็จ → เริ่มบริบทใหม่พร้อมข้อความล่าสุดเท่าที่มี"})
                    full = self.tok.encode(self.tok.turn_text(pre + text, think, True))
                else:
                    self._fresh(); self.hist = []; self.summary = None; self.dirty = 0
                    full = self.tok.encode(self.tok.turn_text(self._with_notes(text), think, True))
                    emit({"t": "phase", "p": "note", "msg": "context เหลือ %d token ไม่พอสำหรับคำตอบยาว → เริ่มบริบทใหม่ (ลืมบทสนทนาก่อนหน้า)" % left})
                rest = full; reused = 0
            self._script_mode(utext)
            rf = self.chatmod.ReplyFilter(self.tok, think); gen = self.gen_now = list(old or []); ans_at = None; atext = []
            for k, t in enumerate(gen):   # what was written before the failure
                if t in self.eos: continue
                for piece, th, ev in rf.feed(t):
                    if ev == "end_think": ans_at = k + 1
                    elif not th: atext.append(piece)
            def again():   # question + older turns as text + the end of what is written
                in_ans = ans_at is not None or not think; pre = self._restart_block(text); self._script_mode(utext)
                head = self.tok.encode(self.tok.turn_text(pre + text + getattr(self, "turn_extra", ""), think and not in_ans, True))
                keep = max(0, min(self.CONT_TAIL * 2, (ctx - len(head)) // 3))
                return head + ((gen[max(ans_at or 0, len(gen) - keep):] if in_ans else gen[-keep:]) if keep and gen else [])
            if old is not None and pending.LAST.get("state") == "busy":
                with clients_lock: pending.LAST.update(text="".join(atext), think=think and ans_at is None)
                emit(dict(pending.snapshot()))
            if gen: self._fresh(); rest = again(); reused = 0
            emit({"t": "phase", "p": "prefill", "n": len(rest) + xt, "reused": reused, "think": think, **({"cont": True} if old is not None else {})})
            if think and not gen: emit({"t": "tok", "s": "", "think": True})
            t0 = time.time()
            ready = self._engine_try(self._prefill, rest); parks = 0
            while not ready and parks < 12 and self._recover("prompt: %s" % getattr(self.eng, "last_err", "?"), len(gen), 20 * parks):   # 12-25: read the question again, with the older turns as text
                parks += 1; ready = self._engine_try(self._prefill, again())
            if not ready and self.stop_req: emit({"t": "phase", "p": "stopped", "msg": "หยุดตามที่กด"}); return
            if not ready:
                if self.eng.p.poll() is None: self._fresh()
                emit({"t": "phase", "p": "stopped", "msg": "อ่านคำถามไม่จบ (เอนจินหยุด: %s) · ล้างบริบทแล้ว ถามใหม่ได้เลย" % getattr(self.eng, "last_err", "?")}); return   # 12-24
            self.first = False; self.committed = []; self.have_ck = False
            emit({"t": "phase", "p": "gen", "prefill_s": time.time() - t0, "reused": reused})
            shifts = 0; parked = []; stuck = 0; nocut = ("length", "ctx_full", "eos", "user_stop", "loop"); end = "length"; gsec = 0.0; n_old = len(gen)
            def go_on(why):   # park until the Mac is calm, then read the question + tail again; False = give up / stopped
                nonlocal stuck
                while True:
                    stuck = stuck + 1 if parked and len(gen) - parked[-1] < 20 else 0; parked.append(len(gen))
                    if stuck >= 10 or not self._recover(why, len(gen), 30 * stuck): return False
                    if self._engine_try(self._prefill, again()): self.first = False; return True
            while True:
                if gen and (gen[-1] in self.eos or len(gen) >= cap): end = "eos" if gen[-1] in self.eos else "length"; break
                croom = ctx - self.pos - 1; room = min(cap - len(gen), croom)   # 12-24: croom = what the context allows
                sys.stderr.write("[viz] round shifts=%d pos=%d room=%d gen=%d\n" % (shifts, self.pos, room, len(gen))); sys.stderr.flush()
                if croom <= 16: end = "ctx_full"
                else:
                    n0 = len(gen); tg = time.time(); self.eng.last_end = "?"
                    for t in self._gen_safe(room, float(os.environ.get("SSDMOE_TEMP") or (0.6 if think else self.temp)), 20, 0.95 if think else 0.8, self.eos):
                        if (self.stop_req or loop) and not sent:
                            try: os.kill(self.eng.p.pid, signal.SIGUSR1); sent = True
                            except OSError: pass
                        gen.append(t); pending.add(t)
                        if not loop and len(gen) % 200 == 0 and pending.looping(gen): loop = True
                        if t in self.eos: continue
                        for piece, th, ev in rf.feed(t):
                            if ev == "end_think": ans_at = len(gen); emit({"t": "tok", "s": "", "think": False, "end_think": True})
                            else:
                                emit({"t": "tok", "s": piece, "think": th})
                                if not th: atext.append(piece)
                    end = self.eng.last_end; gsec += time.time() - tg
                    self.pos += (len(gen) - n0) - (1 if end in ("eos", "ctx_full") else 0)
                if loop: end = "loop"; break
                if end not in nocut and not self.stop_req and len(gen) < cap:   # 12-25: cut by the RAM guard or the engine died -> park, then go on from the last word
                    if go_on(end): continue
                # context full (not the user's cap, not a stop) -> fresh context: question + tail of the answer, keep writing
                if self.stop_req or len(gen) >= cap or end not in ("length", "ctx_full"): break
                in_ans = ans_at is not None or not think
                if NOTES.state()["summarize"] and self.hist:   # older turns would be lost here: keep them as a summary in front of the question
                    self._summarize("context เต็มระหว่างตอบ")
                    if self.stop_req: break
                    pre = memory.block_before(self.summary, [], [])
                    if len(self.tok.encode(pre)) > ctx // 4: pre = ""
                head = self.tok.encode(self.tok.turn_text(pre + text, think and not in_ans, True))
                keep = min(self.CONT_TAIL, (ctx - len(head)) // 3)   # leave >= 2/3 of the context for new text
                if keep < 32: break
                tail = gen[max(ans_at or 0, len(gen) - keep):] if in_ans else gen[-keep:]
                ids = head + tail
                shifts += 1
                emit({"t": "phase", "p": "note", "msg": "context เต็ม → เปิดบริบทใหม่ (คำถาม + ท้ายคำตอบ %d token) แล้วเขียนต่อ · ครั้งที่ %d" % (len(tail), shifts), "mid": True})
                if not self._engine_try(lambda: (self._fresh(), self._prefill(ids))[1]):   # 12-25: used to end the answer here
                    if go_on("shift: %s" % getattr(self.eng, "last_err", "?")): continue
                    end = "engine stopped"; break
                self.first = False
            if end not in nocut and not self.stop_req: return end
            if end not in nocut: end = "user_stop"
            if self.eng.p.poll() is not None and self.stop_req: raise SystemExit("หยุดตามที่กด · คำตอบที่เขียนไว้ยังอยู่")
            if self.eng.p.poll() is not None: raise SystemExit("เอนจินหยุดและเปิดใหม่ไม่สำเร็จ (%s) · คำตอบที่เขียนไว้ยังอยู่" % end)
            ans = "".join(atext).strip()
            if ans and end in ("eos", "length") and not self.stop_req and NOTES.state().get("fixleak", True):
                fixed = self._engine_try(self._fix_leaks, utext, ans)
                if fixed: ans = fixed.strip(); emit({"t": "fix", "text": ans})
            if ans:
                self.hist.append((("[แนบภาพ %d ภาพ] " % len(self.turn_imgs) if self.turn_imgs else "") + utext, ans)); self.hist = self.hist[-40:]; self.dirty += 1
            self.last_ans = ans
            tps = (len(gen) - n_old) / gsec if gsec > 0 else 0
            if len(gen) - n_old >= 100 and end in ("eos", "length", "ctx_full"):
                try: save_speed(self.model, tps, len(gen))
                except OSError: pass
            emit({"t": "phase", "p": "done", "end": end, "tokens": len(gen), "shifts": shifts, "parks": len(parked), "tps": round(tps, 1)}); return None
        except SystemExit as e:
            if self.stop_req: emit({"t": "phase", "p": "stopped", "msg": str(e)}); return None
            return str(e).split("\n")[0]
        except Exception as e:   # 12-24: used to kill the worker thread silently (later questions were accepted and never answered)
            import traceback; traceback.print_exc()
            return "ข้อผิดพลาดภายใน: %s: %s" % (type(e).__name__, e)

    def announce(self, quiet=False):
        """tell browsers the model is loaded AND assigned (so /models, /ask already work)"""
        info = self.eng.info
        slots = re.search(r"slots=(\d+)", info); cmb = re.search(r"cache_mb=(\d+)", info)
        last.pop("switching", None)
        emit({"t": "ready", "info": info, "model": self.name, "file": relm(self.model),
              "gb": round(os.path.getsize(self.model) / 1e9, 1), "extra": " ".join(self.extra),
              "slots": int(slots.group(1)) if slots else None, "cache_mb": int(cmb.group(1)) if cmb else None, "quiet": quiet}, keep="ready")

    def shutdown(self):
        """stop the worker and the engine process, wait until its memory is released"""
        self.stop_req = True
        with self.cv:
            self.alive = False; self.cv.notify()
        deadline = time.time() + 120
        while self.busy and time.time() < deadline: time.sleep(0.1)
        try: self.eng.cmd("Q")
        except Exception: pass
        try: self.eng.p.wait(timeout=15)
        except subprocess.TimeoutExpired: self.eng.p.kill(); self.eng.p.wait()

    def _warm(self):
        self.eng.cmd("H 0"); _, pct, _, _ = self.eng._read().split()
        pct = float(pct); mb = 0.0; secs = 0.0
        if pct < 99.0:
            self.eng.cmd("H 1"); _, _, mb, secs = self.eng._read().split(); mb = float(mb); secs = float(secs)
        emit({"t": "dense", "pct": pct, "warmed_mb": mb, "secs": secs}, keep="dense")

    def _worker(self):
        last_warm = 0.0; more = False
        while self.alive:
            with self.cv:
                if not (self.job or self.reset_req or more or (self.draft is not None)):
                    self.cv.wait(timeout=max(0.5, self.WARM_EVERY - (time.time() - last_warm)))
                job, self.job = self.job, None
                reset, self.reset_req = self.reset_req, False
                memreq, self.mem_req = self.mem_req, False
                draft, self.draft = self.draft, None
            try:
                if reset:
                    self._fresh(); self.hist = []; self.summary = None; self.dirty = 0
                    emit({"t": "reset"}); more = False
                    if not job and not memreq: continue   # 2026-12-11: /reset then /ask taken in the same wake-up used to DROP the question (client waited until its timeout)
                if memreq:
                    self.busy = True; self.stop_req = False; ok = False; emit({"t": "membusy", "on": True})
                    try:
                        if self.committed: self._rollback()
                        ok = self._summarize("สั่งจดความจำ")
                    finally:
                        self.busy = False; emit({"t": "membusy", "on": False, "ok": bool(ok)})
                    more = False
                    if not job: continue   # 12-24: a question that came with it is answered next
                if job:
                    self._answer(*job); more = False; self.pending_draft = None; continue
                if draft is not None: self.pending_draft = draft
                pd = getattr(self, "pending_draft", None)
                if pd is not None:
                    more = self._advance_draft(pd)
                    if not more: self.pending_draft = None
                    continue
                if time.time() - last_warm >= self.WARM_EVERY:
                    self._warm(); last_warm = time.time()
            except SystemExit as e:
                if self.alive: emit({"t": "phase", "p": "stopped", "msg": str(e)})
                return
            except Exception as e:   # 12-24: keep the worker alive
                import traceback; traceback.print_exc(); self.busy = False; more = False; self.pending_draft = None
                emit({"t": "phase", "p": "stopped", "msg": "ข้อผิดพลาดภายใน: %s: %s" % (type(e).__name__, e)})
            if not self.alive: return


# ------------------------------------------------------------------ models
CHAT = None
MODELS_DIR = os.path.abspath(os.path.join(SSD, "..", "models"))
SWITCH = {"busy": False}
EXTRA = []
def make_chat(path, extra):
    """models/dense/*.gguf -> llama-server (viz/dense.py, 2026-11-13); everything else -> ssdmoe engine"""
    if os.path.basename(os.path.dirname(os.path.abspath(path))) == "dense":
        sys.path.insert(0, HERE); import dense
        return dense.DenseChat(os.path.abspath(path), emit, save_speed, relm, pressure=Chat._pressure, avail_mb=avail_mb)
    return Chat(path, model_extra(path, extra))


def model_extra(model, extra):  # per-model engine options from <model>.opts (one arg per line), e.g. packed experts / vocab-keep
    f = model + ".opts"
    if not os.path.exists(f): return list(extra)
    return list(extra) + [l.strip() for l in open(f) if l.strip() and not l.startswith("#")] + os.environ.get("SSDMOE_OPTS_TAIL", "").split()   # tests: last word wins


def gguf_arch(path):
    """read general.architecture from the GGUF header (scalar/string keys only; stops at the first array)"""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF": return None
            f.read(4 + 8); n = struct.unpack("<Q", f.read(8))[0]
            for _ in range(min(n, 64)):
                kl = struct.unpack("<Q", f.read(8))[0]; key = f.read(kl).decode("utf-8", "replace")
                t = struct.unpack("<I", f.read(4))[0]
                if t == 8:
                    vl = struct.unpack("<Q", f.read(8))[0]; v = f.read(vl).decode("utf-8", "replace")
                    if key == "general.architecture": return v
                elif t in sizes: f.read(sizes[t])
                else: return None
    except OSError:
        return None
    return None


SPEEDS = os.path.join(HERE, "speeds.json")   # measured tok/s per model (relpath -> {tps, src, when}); shown in the model menu


def load_speeds():
    try: return json.load(open(SPEEDS, encoding="utf-8"))
    except (OSError, ValueError): return {}


def save_speed(model, tps, ntok):
    if not 0 < tps < 1000: return   # 12-25: a mock-engine test once wrote 486,314 tok/s here
    d = load_speeds(); k = relm(model); old = d.get(k) or {}
    rec = {"last": round(tps, 1), "last_when": time.strftime("%Y-%m-%d %H:%M"), "n": ntok}
    if tps >= old.get("tps", 0): rec.update(tps=round(tps, 1), src="live", when=time.strftime("%Y-%m-%d"))   # menu shows the best run
    else: rec.update(tps=old["tps"], src=old.get("src", "live"), when=old.get("when", ""))
    d[k] = rec
    tmp = SPEEDS + ".tmp"; json.dump(d, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False); os.replace(tmp, SPEEDS)


def relm(p):
    """model path as the selector lists it (keeps the subfolder)"""
    try: return os.path.relpath(os.path.abspath(p), MODELS_DIR)
    except ValueError: return os.path.basename(p)


def list_models():
    out = []; sp = load_speeds()
    names = sorted(os.listdir(MODELS_DIR))
    den = os.path.join(MODELS_DIR, "dense")   # 2026-11-13: dense models run through llama-server
    if os.path.isdir(den): names += ["dense/" + f for f in sorted(os.listdir(den))]
    q4d = os.path.join(MODELS_DIR, "qwen4")   # 2026-12-04: Qwen4 (qwen4exp, engine v33) lives in its own subfolder
    if os.path.isdir(q4d): names += ["qwen4/" + f for f in sorted(os.listdir(q4d))]
    for fn in names:
        if not fn.endswith((".gguf", ".litertlm")) or (re.search(r"-\d{5}-of-\d{5}\.gguf$", fn) and not re.search(r"(^|/)Qwen4.*-00001-of-00002\.gguf$", fn)): continue   # multi-part: only Qwen4 two-part files (engine v34 reads the per-layer table from part 2); list part 1 only
        p = os.path.join(MODELS_DIR, fn)
        if fn.startswith(("dense/", "litert/")) or gguf_arch(p) in ("qwen3moe", "qwen35moe", "gemma4", "gpt-oss", "bailingmoe2", "kimi-linear", "inkling2_loop", "qwen4exp"):
            out.append({"file": fn, "name": os.path.splitext(fn)[0], "gb": round(os.path.getsize(p) / 1e9, 1),
                        "tuned": os.path.exists(p + ".opts"), "tps": (sp.get(fn) or {}).get("tps"), "tps_src": (sp.get(fn) or {}).get("src"), "tps_last": (sp.get(fn) or {}).get("last")})
    return out


def avail_mb():
    """same formula as the engine: free + speculative + purgeable + file-backed pages"""
    s = sh("vm_stat"); page = int(re.search(r"page size of (\d+)", s).group(1))
    g = lambda k: int(re.search(k + r":\s+(\d+)", s).group(1)) if re.search(k + r":\s+(\d+)", s) else 0
    return (g("Pages free") + g("Pages speculative") + g("Pages purgeable") + g("File-backed pages")) * page / 1048576


def settle_memory(limit=25.0):
    """after the old engine exits the kernel needs a few seconds to hand its pages back; wait until free memory stops rising"""
    t0 = time.time(); prev = avail_mb(); stable = 0
    emit({"t": "warn", "msg": "รอแรมคืนจากโมเดลเดิม…"})
    while time.time() - t0 < limit:
        time.sleep(1.0); cur = avail_mb()
        stable = stable + 1 if cur - prev < 40 else 0
        prev = cur
        if stable >= 3: break
    emit({"t": "warn", "msg": "แรมพร้อม %.0f MB (รอ %.0f วิ)" % (prev, time.time() - t0)})


def switch_model(fn):
    global CHAT
    new = os.path.join(MODELS_DIR, fn); old = CHAT.model if CHAT else None; mem = (CHAT.hist, CHAT.summary) if CHAT and relm(CHAT.model) == fn and isinstance(CHAT, Chat) else None
    t0 = time.time()
    def stage(st, **kw):
        emit({"t": "switching", "model": os.path.splitext(fn)[0], "file": fn, "stage": st, "t0": t0, **kw}, keep="switching")
    stage("stop")
    fail = None; SWITCH["cancel"] = False
    try:
        if CHAT: CHAT.shutdown(); CHAT = None
        stage("ram")
        settle_memory()
        if SWITCH["cancel"]: fail = "ยกเลิกการโหลดแล้ว · ตอนนี้ไม่มีโมเดลทำงาน เลือกโมเดลแล้วกด ▶ โหลด"; return
        for k in ("info", "m", "k", "dense"): last.pop(k, None)
        stage("load", avail=round(avail_mb()))
        try:
            CHAT = make_chat(new, EXTRA)
            if mem: CHAT.hist, CHAT.summary = mem   # 12-25: same model restarted: keep the conversation
        except SystemExit as e:
            if SWITCH["cancel"]: fail = "ยกเลิกการโหลดแล้ว · ตอนนี้ไม่มีโมเดลทำงาน เลือกโมเดลแล้วกด ▶ โหลด"; return
            fail = str(e)
            emit({"t": "warn", "msg": "โหลด %s ไม่สำเร็จ: %s · กลับไปตัวเดิม" % (fn, e)})
            stage("fallback", msg=fail)
            if old:
                settle_memory()
                try: CHAT = make_chat(old, EXTRA)
                except SystemExit as e2:
                    fail += " · ตัวเดิมก็โหลดไม่ได้ (%s) — ตอนนี้ไม่มีโมเดลทำงาน ปิดแอปอื่นแล้วเลือกโมเดลใหม่จากเมนู" % e2
    finally:
        SWITCH["busy"] = False; SWITCH["cancel"] = False
        last.pop("switching", None)
        if fail: emit({"t": "switch_fail", "model": os.path.splitext(fn)[0], "msg": fail, "avail": round(avail_mb()), "nomodel": CHAT is None}, keep="ready" if CHAT is None else None)
        if CHAT: CHAT.announce(quiet=bool(fail))


def eject_model():
    """unload the engine (frees its RAM); the page stays up and a model can be loaded again from the menu"""
    global CHAT
    try:
        if CHAT: name = CHAT.name; CHAT.shutdown(); CHAT = None
        else: name = ""
        for k in ("info", "m", "k", "dense"): last.pop(k, None)
        emit({"t": "ejected", "model": name}, keep="ready")
    finally:
        SWITCH["busy"] = False


# ------------------------------------------------------------------ http


# ------------------------------------------------------------------ pair check (2026-12-07): two model families answer, a tool compares, a judge step settles differences
PAIR = {"busy": False, "stop": False}
PAIR_FILES = ["qwen4/Qwen4-35B-A3B-TH-Q4_K_M.gguf", "gemma-4-26B-A4B-it-IQ4_NL.gguf"]
def _pnote(msg): emit({"t": "phase", "p": "note", "msg": "คู่ตรวจ · " + msg})
def _pair_ask(prompt, n, think=False):
    c = CHAT
    if not c or PAIR["stop"]: return None
    c.done.clear()
    for _ in range(150):
        if c.ask(prompt, think, n): break
        time.sleep(0.2)
    else: return None
    told = False
    while not c.done.wait(0.5):
        if PAIR["stop"] and not told: c.stop(); told = True
        if c.eng.p.poll() is not None: return None
    return None if PAIR["stop"] else c.last_ans
def _pair_reset():
    c = CHAT
    if not c: return
    for _ in range(100):
        if c.reset(): break
        time.sleep(0.2)
    for _ in range(100):
        if not c.reset_req: break
        time.sleep(0.1)
    time.sleep(0.3)
def pair_run(q, think, nmax):
    t0 = time.time(); final = None; rec = {"q": q, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    def end(pick, why):
        emit({"t": "pair", "pick": pick, "msg": why, "secs": round(time.time() - t0)})
        try:   # every pair run is kept for review: logs/pair_log.jsonl
            rec.update(pick=pick, why=why, secs=round(time.time() - t0))
            with open(os.path.join(SSD, "logs", "pair_log.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError: pass
    try:
        first = relm(CHAT.model); n1 = CHAT.name
        _pnote("ขั้น 1/4 %s ตอบก่อน" % n1)
        a = _pair_ask(q, nmax, think)
        if not a: return end(0, "หยุดก่อนได้คำตอบแรก")
        final = a; kind = pair.kind_of(q, a); rec.update(first=n1, a=a, kind=kind)
        if kind == "long": return end(1, "งานเขียนยาว ไม่มีอะไรให้เทียบอัตโนมัติ → ใช้คำตอบแรก")
        second = PAIR_FILES[1] if first != PAIR_FILES[1] else PAIR_FILES[0]
        if not os.path.exists(os.path.join(MODELS_DIR, second)): return end(1, "ไม่พบไฟล์โมเดลคู่ตรวจ → ใช้คำตอบแรก")
        _pnote("ขั้น 2/4 สลับไปโมเดลคู่ตรวจ แล้วให้ตอบโจทย์เดียวกันโดยไม่เห็นคำตอบแรก")
        SWITCH["busy"] = True; switch_model(second)
        if not CHAT or relm(CHAT.model) != second: return end(1, "โหลดโมเดลคู่ตรวจไม่สำเร็จ → ใช้คำตอบแรก")
        n2 = CHAT.name
        b = _pair_ask(q, nmax, False)
        rec.update(second=n2, b=b)
        if not b: return end(1, "โมเดลคู่ตรวจไม่ได้คำตอบ → ใช้คำตอบแรก")
        def chk(prompt, n):
            _pair_reset(); return _pair_ask(prompt, n)
        final2, pick, why, info = pair.settle(q, a, b, chk, lambda m: _pnote("ขั้น 3/4 " + m), n1, n2); rec.update(info)
        if PAIR["stop"]: return end(1, "ถูกสั่งหยุดระหว่างตรวจ → ใช้คำตอบแรก")
        final = final2
        _pair_reset()
        if CHAT: CHAT.hist = [(q, final)]   # the checking prompts must not stay in the conversation
        emit({"t": "pairfinal", "text": final, "who": n1 if pick == 1 else n2, "pick": pick})
        end(pick, why)
    except Exception as e:
        end(1 if final else 0, "คู่ตรวจขัดข้อง (%s) → ใช้คำตอบแรก" % type(e).__name__)
    finally:
        PAIR["busy"] = False; PAIR["stop"] = False


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        want = (re.findall(r"[?&]aid=([\w-]+)", self.path) or [None])[0]; self.path = self.path.split("?")[0]
        if self.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if self.path == "/models":
            return self._send(200, json.dumps({"models": list_models(), "current": relm(CHAT.model) if CHAT and CHAT.eng.p.poll() is None else None,
                                               "switching": SWITCH["busy"]}, ensure_ascii=False))
        if self.path == "/last":   # 12-25: the current / last answer as text (bot, tests)
            with clients_lock: d = dict(pending.LAST)
            return self._send(200, json.dumps(d, ensure_ascii=False))
        if self.path == "/memory":
            d = NOTES.state(); d["summary"] = getattr(CHAT, "summary", None); d["turns"] = len(getattr(CHAT, "hist", []) or [])
            return self._send(200, json.dumps(d, ensure_ascii=False))
        if self.path == "/events":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            q = queue.Queue()
            for k in ("ready", "switching", "info", "sys", "k", "m", "dense"):
                if k in last: q.put((0, json.dumps(dict(last[k], busy=bool(CHAT and CHAT.busy)) if k == "ready" and last[k].get("t") == "ready" else last[k], ensure_ascii=False)))   # 12-25: busy = an answer is being written (the page kept no stop button after a reconnect)
            lid = (self.headers.get("Last-Event-ID") or "").split("-")
            with clients_lock:
                snap = pending.snapshot()
                if len(lid) == 2 and lid[0] == BOOT and lid[1].isdigit() and (not RECENT or RECENT[0][0] <= int(lid[1]) + 1):
                    for it in RECENT:
                        if it[0] > int(lid[1]): q.put(it)
                elif snap and (snap["state"] == "busy" or len(lid) == 2 or want == snap["id"]): q.put((SEQ[0], json.dumps(snap, ensure_ascii=False)))   # new page process / opened in the middle: the whole answer so far
                clients.append(q)
            try:
                while True:
                    try: d = q.get(timeout=15)
                    except queue.Empty: d = None
                    self.wfile.write(b": ping\n\n" if d is None else (("id: %s-%d\n" % (BOOT, d[0]) if d[0] else "") + "data: " + d[1] + "\n\n").encode()); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with clients_lock: clients.remove(q)
            return
        self._send(404, "{}")

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.loads(raw or b"{}")
        if PAIR["busy"] and self.path in ("/ask", "/model", "/reset", "/eject", "/memory"): return self._send(409, json.dumps({"ok": False, "msg": "กำลังทำคู่ตรวจอยู่"}))
        if self.path == "/ask" and body.get("pair"):
            if not CHAT or CHAT.busy or SWITCH["busy"] or not str(body.get("q", "")).strip(): return self._send(409, json.dumps({"ok": False}))
            PAIR["busy"] = True; PAIR["stop"] = False
            threading.Thread(target=pair_run, args=(body.get("q", ""), bool(body.get("think")), int(body.get("n", 0))), daemon=True).start()
            return self._send(200, json.dumps({"ok": True, "pair": True}))
        if self.path == "/ask":
            imgs = body.get("images") if isinstance(body.get("images"), list) else []   # local file paths or data: URLs (engine v44, Qwen4 + mmproj)
            if not isinstance(body.get("q", ""), str): return self._send(400, json.dumps({"ok": False, "msg": "q must be text"}))   # 12-24
            aid = "%s-%d" % (BOOT, time.time() * 1000)
            if CHAT and not CHAT.busy: CHAT.use_central = body.get("central", True) is not False
            ok = CHAT and not SWITCH["busy"] and CHAT.ask(body.get("q", ""), bool(body.get("think")), int(body.get("n", 0)), imgs, aid=aid)   # 12-24: not during a model switch (the question was accepted, then lost)
            return self._send(200 if ok else 409, json.dumps({"ok": True, "id": aid} if ok else {"ok": False}))
        if self.path == "/model":
            fn = body.get("file", ""); fn = fn if (fn.startswith("dense/") and "/" not in fn[6:] or fn.startswith("qwen4/") and "/" not in fn[6:] or fn.startswith("litert/") and "/" not in fn[7:]) and ".." not in fn else os.path.basename(fn)
            if fn not in [m["file"] for m in list_models()]: return self._send(400, json.dumps({"ok": False, "msg": "ไม่รู้จักไฟล์นี้"}))
            if SWITCH["busy"] or (CHAT and CHAT.busy): return self._send(409, json.dumps({"ok": False, "msg": "ยังไม่ว่าง"}))
            if CHAT and relm(CHAT.model) == fn and CHAT.eng.p.poll() is None: return self._send(200, json.dumps({"ok": True, "same": True}))
            SWITCH["busy"] = True
            threading.Thread(target=switch_model, args=(fn,), daemon=True).start()
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/memory":
            op = body.get("op"); ok = True
            if op == "add": ok = NOTES.add(str(body.get("text", "")), "user") is not None
            elif op == "del": ok = NOTES.delete(int(body.get("id", 0)))
            elif op == "set": NOTES.set(str(body.get("key")), bool(body.get("on")))
            elif op == "extract": ok = bool(CHAT and hasattr(CHAT, "remember") and CHAT.remember())
            else: ok = False
            if ok and op != "extract": emit({"t": "memory"})
            return self._send(200 if ok else 409, json.dumps({"ok": bool(ok)}))
        if self.path == "/draft":
            if CHAT: CHAT.set_draft(body.get("q", ""))
            return self._send(200, "{}")
        if self.path == "/typeahead":
            if CHAT: CHAT.typeahead = bool(body.get("on", True)) and not (CHAT.tok.gemma or CHAT.tok.oss or CHAT.tok.ling or CHAT.tok.kimi or CHAT.tok.ink or getattr(CHAT.tok, "q4", False))
            return self._send(200, "{}")
        if self.path == "/stop":
            if PAIR["busy"]: PAIR["stop"] = True
            ok = (CHAT and CHAT.stop()) or PAIR["busy"]
            return self._send(200 if ok else 409, json.dumps({"ok": bool(ok)}))
        if self.path == "/eject":
            if SWITCH["busy"]: return self._send(409, json.dumps({"ok": False, "msg": "กำลังสลับโมเดลอยู่"}))
            if not CHAT: return self._send(200, json.dumps({"ok": True, "none": True}))
            SWITCH["busy"] = True
            threading.Thread(target=eject_model, daemon=True).start()
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/cancel":
            if not SWITCH["busy"]: return self._send(409, json.dumps({"ok": False, "msg": "ไม่ได้กำลังโหลด"}))
            SWITCH["cancel"] = True
            subprocess.run(["pkill", "-P", str(os.getpid()), "ssdmoe"])  # the engine that is still loading
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/reset":
            ok = CHAT and CHAT.reset()
            return self._send(200 if ok else 409, json.dumps({"ok": bool(ok)}))
        self._send(404, "{}")


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True; allow_reuse_address = True


def main():
    global CHAT
    a = sys.argv[1:]; extra = []
    if "--" in a: k = a.index("--"); extra = a[k + 1:]; a = a[:k]
    if not a: print(__doc__); return
    model = a[0]; port = int(a[a.index("--port") + 1]) if "--port" in a else 8767
    if "--ctx" not in extra: extra += ["--ctx", "4096"]
    SWITCH["busy"] = True   # 12-24 / 12-25: before the first request can come in
    srv = Server(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=macmon_reader, daemon=True).start()
    threading.Thread(target=sys_loop, daemon=True).start()
    print("live view: http://127.0.0.1:%d  (loading model...)" % port, flush=True)
    EXTRA[:] = extra
    SWITCH["busy"] = True   # 12-24
    settle_memory()   # a just-killed previous server may still be handing its pages back (11-13: 2 GB free -> 190 MB cache)
    def _term(*a):   # pkill -f viz/server.py: also stop a llama-server child (it runs in its own session)
        pending.TERM = True   # closing in the middle of an answer: keep it on disk
        try: CHAT and CHAT.shutdown()
        finally: os._exit(0)
    signal.signal(signal.SIGTERM, _term)
    pending.init(port); left = pending.load()
    if left and left[0].get("file") and os.path.exists(os.path.join(MODELS_DIR, left[0]["file"])): model = os.path.join(MODELS_DIR, left[0]["file"])
    for k in range(40):   # 12-25: right after a reboot RAM may still be short
        try: CHAT = make_chat(os.path.abspath(model), extra); break
        except SystemExit as e:
            print("load failed:", e, flush=True)
            if k == 39: raise
            time.sleep(15)
    if left:   # a page that died in the middle of an answer: go on from the last word
        j, old = left; print("resuming answer %s at %d pieces" % (j["aid"], len(old)), flush=True)
        CHAT.restore(j); pending.start(j["aid"], j["q"], j["think"])
        CHAT.ask(j["q"], j["think"], j["n"], j.get("images") or [], aid=j["aid"], old=old)
    SWITCH["busy"] = False; CHAT.announce()
    print("engine ready:", CHAT.eng.info, flush=True)
    try:
        dead = None   # keep the page up even when no engine runs (user can pick a model again)
        restarts = []   # 11-13: auto-reload a dead engine (guard kill), at most 3 times per 10 min
        while True:
            time.sleep(0.5)
            if CHAT and not SWITCH["busy"] and CHAT.eng.p.poll() is not None and dead is not CHAT and not (CHAT.busy and getattr(CHAT, "self_heals", False)):
                dead = CHAT; print("engine exited rc=%s" % CHAT.eng.p.returncode, flush=True)
                restarts = [t for t in restarts if time.time() - t < 600]
                gm = getattr(CHAT, "guard_msg", None)   # LiteRT stopped by its RAM guard: loading 10 GB again would hit the same wall
                if gm:
                    emit({"t": "switch_fail", "model": CHAT.name, "msg": gm, "nomodel": True}, keep="ready")
                elif len(restarts) < 3:
                    restarts.append(time.time()); SWITCH["busy"] = True
                    emit({"t": "warn", "msg": "เอนจินหยุด (rc=%s) → โหลดใหม่อัตโนมัติ ครั้งที่ %d" % (CHAT.eng.p.returncode, len(restarts))})
                    print("auto-restart", len(restarts), flush=True)
                    threading.Thread(target=switch_model, args=(relm(CHAT.model),), daemon=True).start()
                else:
                    emit({"t": "switch_fail", "model": CHAT.name, "msg": "เอนจินหยุดทำงาน (rc=%s) ดู logs/guard.log · เลือกโมเดลจากเมนูเพื่อเริ่มใหม่" % CHAT.eng.p.returncode, "nomodel": True}, keep="ready")
    except KeyboardInterrupt:
        pass
    finally:
        try: CHAT and CHAT.eng.cmd("Q")
        except Exception: pass


if __name__ == "__main__":
    main()
