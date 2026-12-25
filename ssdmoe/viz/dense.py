"""Dense models (models/dense/*.gguf) on the live page: run them with llama.cpp's llama-server (Metal GPU, whole model in RAM)
instead of the ssdmoe engine. DenseChat has the same surface the server uses on Chat (ask/stop/reset/shutdown/announce, eng.p, eng.info).
2026-11-13. Emits the same SSE events (phase/tok/ready) so index.html works unchanged; the expert/SSD panels just stay idle.
"""
import json, os, shutil, socket, subprocess, sys, threading, time, urllib.error, urllib.request
import pending

PORT = int(os.environ.get("DENSE_PORT") or 8769)   # 12-25: was 8766 = the port of the test pages


class _Eng:
    """what server.py touches on CHAT.eng: p (the process), info (status line), cmd() (no-op here)"""
    def __init__(self, p, info): self.p = p; self.info = info
    def cmd(self, *a): pass


class _Tok:
    gemma = oss = ling = kimi = True   # makes server.py keep type-ahead off


class DenseChat:
    def __init__(self, model, emit, save_speed, relm, ctx=8192, pressure=None, avail_mb=None):
        exe = shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
        if not os.path.exists(exe): raise SystemExit("ไม่มี llama-server (brew install llama.cpp)")
        self.model = model; self.emit = emit; self.save_speed = save_speed; self.relm = relm
        self.name = os.path.basename(model).replace(".gguf", ""); self.extra = ["llama.cpp", "-ngl 99", "-c %d" % ctx]
        self.tok = _Tok(); self.typeahead = False
        self.busy = False; self.stop_req = False; self.msgs = []; self.lock = threading.Lock()
        self.log = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "llama_server.log"), "a")
        self.exe = exe; self.ctx = ctx; self.pressure = pressure or (lambda: 1); self.avail_mb = avail_mb; self.self_heals = True
        self._start()

    def _start(self):
        exe, model, ctx = self.exe, self.model, self.ctx
        p = subprocess.Popen([exe, "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", str(ctx), "-ngl", "99",
                              "--jinja", "--reasoning-format", "deepseek", "-np", "1", "--no-webui"],
                             stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 180:
            if p.poll() is not None: raise SystemExit("llama-server ปิดตัวเอง rc=%s (ดู logs/llama_server.log)" % p.returncode)
            try:
                if json.loads(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2).read()).get("status") == "ok": break
            except (OSError, ValueError): pass
            time.sleep(0.5)
        else:
            p.kill(); raise SystemExit("llama-server โหลดไม่ทันใน 180 วิ")
        self.eng = _Eng(p, "dense llama.cpp ctx=%d load_s=%.1f" % (ctx, time.time() - t0))

    # ---- requests from http threads
    def set_draft(self, text): pass

    def ask(self, text, think, nmax, images=None, aid=None, old=None):   # 2026-12-17: server.py passes images since v44; without this every question to a dense model failed
        with self.lock:
            if self.busy: return False
            self.busy = True
        threading.Thread(target=self._answer, args=(text, think, nmax, aid, old), daemon=True).start(); return True

    def restore(self, j): self.msgs = j.get("hist") or []

    def reset(self):
        if self.busy: return False
        self.msgs = []; self.emit({"t": "reset"}); return True

    def stop(self):
        if not self.busy: return False
        self.stop_req = True; return True

    def _recover(self, ntok, tries):
        """2026-12-25: wait until the Mac is calm, start llama-server again if it died. False = stopped by the user / gave up"""
        t0 = time.time(); calm = 0; told = -99; need = 4 + 15 * tries
        while not self.stop_req and time.time() - t0 < 12 * 3600:
            if time.time() - told >= 30:
                told = time.time(); self.emit({"t": "phase", "p": "note", "mid": True, "park": True, "msg": "⏸ พักคำตอบไว้ที่ %d token จะเขียนต่อเอง (รอมา %d วิ)" % (ntok, time.time() - t0)})
            calm = calm + 1 if self.pressure() <= 2 else 0
            if calm < need: time.sleep(1); continue
            try:
                if self.eng.p.poll() is not None: self._start()
                self.emit({"t": "phase", "p": "note", "mid": True, "park": False, "msg": "▶ เขียนต่อจากเดิม (พักไป %d วิ)" % (time.time() - t0)}); return True
            except SystemExit: calm = -30
        return False

    def _answer(self, text, think, nmax, aid=None, old=None):
        """12-25: goes on by itself when llama-server dies, the connection breaks or the context is full (the text so far is given back as the start of the answer)"""
        self.stop_req = False; ans = list(old or []); end = "eos"; n = 0; secs = 0.0; parks = shifts = tries = 0; hist = list(self.msgs)
        try:
            if aid:
                pending.start(aid, text, think)
                pending.begin({"aid": aid, "q": text, "think": think, "n": nmax, "file": self.relm(self.model), "hist": hist, "t": time.time()}, ans)
            if old is not None: pending.LAST.update(text="".join(ans), think=think and not ans); self.emit(dict(pending.snapshot() or {"t": "resume"}))
            self.emit({"t": "phase", "p": "prefill", "n": 0, "reused": 0, "think": think, **({"cont": True} if old is not None else {})})
            if think and not ans: self.emit({"t": "tok", "s": "", "think": True})
            while True:
                part = "".join(ans); th = think and not part; n0 = n; got = 0; fin = None; err = None; tg = None
                msgs = hist + [{"role": "user", "content": text}] + ([{"role": "assistant", "content": part[-6000:] if shifts else part}] if part else [])
                body = {"messages": msgs, "stream": True, "temperature": 0.6 if th else 0.7, "top_k": 20, "top_p": 0.95 if th else 0.8,
                        "chat_template_kwargs": {"enable_thinking": bool(th)}, "timings_per_token": False}
                if nmax > 0: body["max_tokens"] = max(1, nmax - n)
                r = None; t0 = time.time(); in_think = bool(th)
                try:
                    r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"), timeout=3600)
                    for line in r:
                        if self.stop_req: end = fin = "user_stop"; break
                        line = line.decode("utf-8", "ignore").strip()
                        if not line.startswith("data:"): continue
                        d = line[5:].strip()
                        if d == "[DONE]": break
                        try: j = json.loads(d)
                        except ValueError: continue
                        if j.get("error"): err = str(j["error"])[:200]; break
                        ch = (j.get("choices") or [{}])[0]; dl = ch.get("delta") or {}; rc, c = dl.get("reasoning_content"), dl.get("content")
                        if (rc or c) and tg is None: tg = time.time(); self.emit({"t": "phase", "p": "gen", "prefill_s": tg - t0, "reused": 0})
                        if rc: got += 1; self.emit({"t": "tok", "s": rc, "think": True})
                        if c:
                            if in_think: in_think = False; self.emit({"t": "tok", "s": "", "think": False, "end_think": True})
                            got += 1; ans.append(c); pending.add(c); self.emit({"t": "tok", "s": c, "think": False})
                            if got % 200 == 0 and pending.looping(ans): end = fin = "loop"; break
                        fin = ch.get("finish_reason") or fin
                except urllib.error.HTTPError as e: err = "HTTP %d %s" % (e.code, e.read()[:200].decode("utf-8", "replace"))
                except Exception as e: err = str(e)[:200]
                finally:
                    if r is not None:
                        try: r.close()
                        except Exception: pass
                n = n0 + got; secs += time.time() - tg if tg else 0
                if self.stop_req: end = "user_stop"; break
                if fin == "stop": end = "eos"; break
                if fin == "loop": break
                if nmax > 0 and n >= nmax: end = "length"; break
                if fin == "length" or (err and "context" in err.lower()):   # window full: drop the oldest turns, then keep only the end of the answer
                    if not hist and not ans: raise RuntimeError(err or "คำถามยาวเกิน context %d" % self.ctx) if err else RuntimeError("คิดนานจนเต็ม context %d" % self.ctx)
                    if not hist and shifts and got < 20: raise RuntimeError(err or "context เต็ม")
                    hist = []; shifts += 1; self.emit({"t": "phase", "p": "note", "mid": True, "msg": "context เต็ม → เขียนต่อจากท้ายคำตอบ ครั้งที่ %d" % shifts}); continue
                tries = 0 if got >= 20 else tries + 1; parks += 1   # server died / connection broke
                if err and err.startswith("HTTP 4") or tries > 8: raise RuntimeError(err or "llama-server หยุดซ้ำ")
                if not self._recover(n, tries): end = "user_stop"; break
            tps = n / secs if secs > 0 else 0.0
            self.msgs = hist + [{"role": "user", "content": text}, {"role": "assistant", "content": "".join(ans)}]
            if n >= 100 and end in ("eos", "length"):
                try: self.save_speed(self.model, tps, n)
                except OSError: pass
            self.emit({"t": "phase", "p": "done", "end": end, "tokens": n, "shifts": shifts, "parks": parks, "tps": round(tps, 1)})
        except Exception as e:
            self.emit({"t": "phase", "p": "stopped", "msg": "llama-server: %s" % e})
        finally:
            pending.end(); self.busy = False

    def announce(self, quiet=False):
        self.emit({"t": "ready", "info": self.eng.info, "model": self.name, "file": self.relm(self.model),
                   "gb": round(os.path.getsize(self.model) / 1e9, 1), "extra": " ".join(self.extra),
                   "slots": None, "cache_mb": None, "quiet": quiet, "dense": True}, keep="ready")

    def shutdown(self):
        self.stop_req = True
        t = time.time() + 30
        while self.busy and time.time() < t: time.sleep(0.1)
        self.eng.p.terminate()
        try: self.eng.p.wait(timeout=15)
        except subprocess.TimeoutExpired: self.eng.p.kill(); self.eng.p.wait()
