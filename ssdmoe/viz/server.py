"""ssdmoe live view: runs the engine and streams what every part of the Mac is doing to a local web page.

  cd ssdmoe && python3 -I viz/server.py ../models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf [--port 8765] [-- engine options]
  then open http://127.0.0.1:8765

Sources: engine --viz file (experts per layer and where they came from, timings, which experts sit in RAM),
macmon (CPU/GPU temperature, power, frequency; sudo-less), mach host_processor_info (per-core load),
vm_stat / sysctl (memory, swap, pressure).
"""
import codecs, ctypes, ctypes.util, http.server, importlib.util, json, os, queue, re, shutil, signal, socketserver, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
SSD = os.path.dirname(HERE)

# ------------------------------------------------------------------ fan-out to browsers
clients = []; clients_lock = threading.Lock(); last = {}  # last event of each kind, replayed to new clients


def emit(ev, keep=None):
    if keep: last[keep] = ev
    data = json.dumps(ev, ensure_ascii=False)
    with clients_lock:
        for q in clients:
            if q.qsize() < 2000: q.put(data)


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


class Chat:
    """All engine work happens on one worker thread: type-ahead prefill of the draft, answering, idle warm-up."""
    CHUNK = 256          # type-ahead prefill granularity (tokens)
    WARM_EVERY = 10.0    # seconds between idle residency checks

    def __init__(self, model, extra):
        spec = importlib.util.spec_from_file_location("chat", os.path.join(SSD, "chat.py"))
        chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)
        self.tok = chat.Tokenizer(model); self.chatmod = chat
        self.vizpath = os.path.join(HERE, "live.viz")
        if os.path.exists(self.vizpath): os.remove(self.vizpath)
        VIZ_GEN[0] += 1
        threading.Thread(target=tail_viz, args=(self.vizpath, VIZ_GEN[0]), daemon=True).start()
        self.model = model; self.alive = True
        self.eng = chat.Engine(model, ["--viz", self.vizpath] + extra)
        name = os.path.basename(model).replace(".gguf", "")
        self.name = name; self.extra = extra
        self.eos = self.tok.eos_ids()
        self.first = True; self.busy = False; self.stop_req = False
        self.cv = threading.Condition()
        self.draft = None; self.job = None; self.reset_req = False
        self.committed = []; self.have_ck = False   # tokens of the current turn already prefilled (type-ahead)
        self.pos = 0   # tokens in the engine context (n_past), tracked here to plan long answers
        self.typeahead = not (self.tok.gemma or self.tok.oss or self.tok.ling or self.tok.kimi)  # gemma4: think flag lives in the first system turn and SWA rows are a ring -> no type-ahead
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- requests from http threads
    def set_draft(self, text):
        with self.cv: self.draft = text; self.cv.notify()

    def ask(self, text, think, nmax):
        with self.cv:
            if self.busy or self.job or self.eng.p.poll() is not None: return False   # 11-13: dead engine -> refuse (bot waited forever)
            self.job = (text, think, nmax); self.cv.notify(); return True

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
        ok = self.eng.prefill(ids)
        if ok: self.pos += len(ids)
        return ok

    def _ctx(self):
        return int(self.eng.info.split("ctx=")[1].split()[0])

    def _fresh(self):
        """empty the engine context (new conversation inside the engine)"""
        self.eng.cmd("R"); self.eng._read(); self.first = True; self.committed = []; self.have_ck = False; self.pos = 0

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

    def stop(self):
        """ask the engine to stop generating after the current token (SIGUSR1); a stop during prefill is applied at the first token"""
        if not self.busy: return False
        self.stop_req = True; return True

    PLAN_ANS = 2048    # room an answer should have; if the context has less, start a fresh one first
    CONT_TAIL = 1024   # when the context fills mid-answer: keep the question + this many last tokens and keep writing
    HARD_CAP = 16000   # n=0 ("until done") still stops here

    def _answer(self, text, think, nmax):
        self.busy = True; self.stop_req = False; sent = False
        cap = nmax if nmax > 0 else self.HARD_CAP
        try:
            ctx = self._ctx()
            full = self.tok.encode(self.tok.turn_text(text, think, self.first))
            c = self.committed; reused = 0
            if c and full[:len(c)] == c: reused = len(c); rest = full[len(c):]
            else:
                if c: self._rollback()
                rest = full
            # plan first: question + a full answer must fit in what is left, else start a fresh context now
            if not self.first and self.pos + len(rest) + min(cap, self.PLAN_ANS) >= ctx:
                left = ctx - self.pos
                self._fresh(); full = self.tok.encode(self.tok.turn_text(text, think, True)); rest = full; reused = 0
                emit({"t": "phase", "p": "note", "msg": "context เหลือ %d token ไม่พอสำหรับคำตอบยาว → เริ่มบริบทใหม่ (ลืมบทสนทนาก่อนหน้า)" % left})
            emit({"t": "phase", "p": "prefill", "n": len(rest), "reused": reused, "think": think})
            if think: emit({"t": "tok", "s": "", "think": True})
            t0 = time.time()
            if not self._prefill(rest):
                emit({"t": "phase", "p": "stopped"}); return
            self.first = False; self.committed = []; self.have_ck = False
            emit({"t": "phase", "p": "gen", "prefill_s": time.time() - t0, "reused": reused})
            rf = self.chatmod.ReplyFilter(self.tok, think)
            gen = []; ans_at = None; shifts = 0; end = "length"; gsec = 0.0
            while True:
                room = min(cap - len(gen), ctx - self.pos - 1)
                sys.stderr.write("[viz] round shifts=%d pos=%d room=%d gen=%d\n" % (shifts, self.pos, room, len(gen))); sys.stderr.flush()
                if room <= 16: end = "ctx_full"
                else:
                    n0 = len(gen); tg = time.time()
                    for t in self.eng.generate(room, 0.6 if think else 0.7, 20, 0.95 if think else 0.8, self.eos):
                        if self.stop_req and not sent:
                            try: os.kill(self.eng.p.pid, signal.SIGUSR1); sent = True
                            except OSError: pass
                        gen.append(t)
                        if t in self.eos: continue
                        for piece, th, ev in rf.feed(t):
                            if ev == "end_think": ans_at = len(gen); emit({"t": "tok", "s": "", "think": False, "end_think": True})
                            else: emit({"t": "tok", "s": piece, "think": th})
                    end = self.eng.last_end; gsec += time.time() - tg
                    self.pos += (len(gen) - n0) - (1 if end in ("eos", "ctx_full") else 0)
                # context full (not the user's cap, not a stop) -> fresh context: question + tail of the answer, keep writing
                if self.stop_req or len(gen) >= cap or end not in ("length", "ctx_full"): break
                in_ans = ans_at is not None or not think
                head = self.tok.encode(self.tok.turn_text(text, think and not in_ans, True))
                keep = min(self.CONT_TAIL, (ctx - len(head)) // 3)   # leave >= 2/3 of the context for new text
                if keep < 32: break
                tail = gen[max(ans_at or 0, len(gen) - keep):] if in_ans else gen[-keep:]
                ids = head + tail
                shifts += 1
                emit({"t": "phase", "p": "note", "msg": "context เต็ม → เปิดบริบทใหม่ (คำถาม + ท้ายคำตอบ %d token) แล้วเขียนต่อ · ครั้งที่ %d" % (len(tail), shifts), "mid": True})
                self._fresh()
                if not self._prefill(ids):
                    emit({"t": "phase", "p": "stopped"}); return
                self.first = False
            tps = len(gen) / gsec if gsec > 0 else 0
            if len(gen) >= 100 and end in ("eos", "length", "ctx_full"):
                try: save_speed(self.model, tps, len(gen))
                except OSError: pass
            emit({"t": "phase", "p": "done", "end": end, "tokens": len(gen), "shifts": shifts, "tps": round(tps, 1)})
        except SystemExit as e:
            emit({"t": "phase", "p": "stopped", "msg": str(e)})
        finally:
            self.busy = False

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
                draft, self.draft = self.draft, None
            try:
                if reset:
                    self._fresh()
                    emit({"t": "reset"}); more = False; continue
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
        return dense.DenseChat(os.path.abspath(path), emit, save_speed, relm)
    return Chat(path, model_extra(path, extra))


def model_extra(model, extra):  # per-model engine options from <model>.opts (one arg per line), e.g. packed experts / vocab-keep
    f = model + ".opts"
    if not os.path.exists(f): return list(extra)
    return list(extra) + [l.strip() for l in open(f) if l.strip() and not l.startswith("#")]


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
    d = load_speeds(); k = relm(model); old = d.get(k) or {}
    rec = {"last": round(tps, 1), "last_when": time.strftime("%Y-%m-%d %H:%M"), "n": ntok}
    if tps >= old.get("tps", 0): rec.update(tps=round(tps, 1), src="live", when=time.strftime("%Y-%m-%d"))   # menu shows the best run
    else: rec.update(tps=old["tps"], src=old.get("src", "live"), when=old.get("when", ""))
    d[k] = rec
    tmp = SPEEDS + ".tmp"; json.dump(d, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False); os.replace(tmp, SPEEDS)


def relm(p):
    """model path as the selector lists it (keeps the uncensored/ subfolder)"""
    try: return os.path.relpath(os.path.abspath(p), MODELS_DIR)
    except ValueError: return os.path.basename(p)


def list_models():
    out = []; sp = load_speeds()
    names = sorted(os.listdir(MODELS_DIR))
    unc = os.path.join(MODELS_DIR, "uncensored")  # 2026-11-11: community uncensored MoE models live in a subfolder
    if os.path.isdir(unc): names += ["uncensored/" + f for f in sorted(os.listdir(unc))]
    den = os.path.join(MODELS_DIR, "dense")   # 2026-11-13: dense models run through llama-server
    if os.path.isdir(den): names += ["dense/" + f for f in sorted(os.listdir(den))]
    for fn in names:
        if not fn.endswith(".gguf"): continue
        p = os.path.join(MODELS_DIR, fn)
        if fn.startswith("dense/") or gguf_arch(p) in ("qwen3moe", "qwen35moe", "gemma4", "gpt-oss", "bailingmoe2", "kimi-linear"):
            out.append({"file": fn, "name": fn[:-5], "gb": round(os.path.getsize(p) / 1e9, 1),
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
    new = os.path.join(MODELS_DIR, fn); old = CHAT.model if CHAT else None
    t0 = time.time()
    def stage(st, **kw):
        emit({"t": "switching", "model": fn[:-5], "file": fn, "stage": st, "t0": t0, **kw}, keep="switching")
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
        if fail: emit({"t": "switch_fail", "model": fn[:-5], "msg": fail, "avail": round(avail_mb()), "nomodel": CHAT is None}, keep="ready" if CHAT is None else None)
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


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self.path = self.path.split("?")[0]
        if self.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
        if self.path == "/models":
            return self._send(200, json.dumps({"models": list_models(), "current": relm(CHAT.model) if CHAT and CHAT.eng.p.poll() is None else None,
                                               "switching": SWITCH["busy"]}, ensure_ascii=False))
        if self.path == "/events":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            q = queue.Queue()
            for k in ("ready", "switching", "info", "sys", "k", "m", "dense"):
                if k in last: q.put(json.dumps(last[k], ensure_ascii=False))
            with clients_lock: clients.append(q)
            try:
                while True:
                    try: d = q.get(timeout=15)
                    except queue.Empty: d = None
                    self.wfile.write(b": ping\n\n" if d is None else ("data: " + d + "\n\n").encode()); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with clients_lock: clients.remove(q)
            return
        self._send(404, "{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/ask":
            ok = CHAT and CHAT.ask(body.get("q", ""), bool(body.get("think")), int(body.get("n", 0)))
            return self._send(200 if ok else 409, json.dumps({"ok": bool(ok)}))
        if self.path == "/model":
            fn = body.get("file", ""); fn = fn if (fn.startswith("uncensored/") and "/" not in fn[11:] or fn.startswith("dense/") and "/" not in fn[6:]) and ".." not in fn else os.path.basename(fn)
            if fn not in [m["file"] for m in list_models()]: return self._send(400, json.dumps({"ok": False, "msg": "ไม่รู้จักไฟล์นี้"}))
            if SWITCH["busy"] or (CHAT and CHAT.busy): return self._send(409, json.dumps({"ok": False, "msg": "ยังไม่ว่าง"}))
            if CHAT and relm(CHAT.model) == fn and CHAT.eng.p.poll() is None: return self._send(200, json.dumps({"ok": True, "same": True}))
            SWITCH["busy"] = True
            threading.Thread(target=switch_model, args=(fn,), daemon=True).start()
            return self._send(200, json.dumps({"ok": True}))
        if self.path == "/draft":
            if CHAT: CHAT.set_draft(body.get("q", ""))
            return self._send(200, "{}")
        if self.path == "/typeahead":
            if CHAT: CHAT.typeahead = bool(body.get("on", True)) and not (CHAT.tok.gemma or CHAT.tok.oss or CHAT.tok.ling or CHAT.tok.kimi)
            return self._send(200, "{}")
        if self.path == "/stop":
            ok = CHAT and CHAT.stop()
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
    model = a[0]; port = int(a[a.index("--port") + 1]) if "--port" in a else 8765
    if "--ctx" not in extra: extra += ["--ctx", "4096"]
    srv = Server(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=macmon_reader, daemon=True).start()
    threading.Thread(target=sys_loop, daemon=True).start()
    print("live view: http://127.0.0.1:%d  (loading model...)" % port, flush=True)
    EXTRA[:] = extra
    settle_memory()   # a just-killed previous server may still be handing its pages back (11-13: 2 GB free -> 190 MB cache)
    def _term(*a):   # pkill -f viz/server.py: also stop a llama-server child (it runs in its own session)
        try: CHAT and CHAT.shutdown()
        finally: os._exit(0)
    signal.signal(signal.SIGTERM, _term)
    CHAT = make_chat(os.path.abspath(model), extra)
    CHAT.announce()
    print("engine ready:", CHAT.eng.info, flush=True)
    try:
        dead = None   # keep the page up even when no engine runs (user can pick a model again)
        restarts = []   # 11-13: auto-reload a dead engine (guard kill), at most 3 times per 10 min
        while True:
            time.sleep(0.5)
            if CHAT and not SWITCH["busy"] and CHAT.eng.p.poll() is not None and dead is not CHAT:
                dead = CHAT; print("engine exited rc=%s" % CHAT.eng.p.returncode, flush=True)
                restarts = [t for t in restarts if time.time() - t < 600]
                if len(restarts) < 3:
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
