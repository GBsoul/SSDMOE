"""Dense models (models/dense/*.gguf) on the live page: run them with llama.cpp's llama-server (Metal GPU, whole model in RAM)
instead of the ssdmoe engine. DenseChat has the same surface the server uses on Chat (ask/stop/reset/shutdown/announce, eng.p, eng.info).
2026-11-13. Emits the same SSE events (phase/tok/ready) so index.html works unchanged; the expert/SSD panels just stay idle.
"""
import json, os, shutil, socket, subprocess, sys, threading, time, urllib.request

PORT = 8766


class _Eng:
    """what server.py touches on CHAT.eng: p (the process), info (status line), cmd() (no-op here)"""
    def __init__(self, p, info): self.p = p; self.info = info
    def cmd(self, *a): pass


class _Tok:
    gemma = oss = ling = kimi = True   # makes server.py keep type-ahead off


class DenseChat:
    def __init__(self, model, emit, save_speed, relm, ctx=8192):
        exe = shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
        if not os.path.exists(exe): raise SystemExit("ไม่มี llama-server (brew install llama.cpp)")
        self.model = model; self.emit = emit; self.save_speed = save_speed; self.relm = relm
        self.name = os.path.basename(model).replace(".gguf", ""); self.extra = ["llama.cpp", "-ngl 99", "-c %d" % ctx]
        self.tok = _Tok(); self.typeahead = False
        self.busy = False; self.stop_req = False; self.msgs = []; self.lock = threading.Lock()
        self.log = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "llama_server.log"), "a")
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

    def ask(self, text, think, nmax):
        with self.lock:
            if self.busy: return False
            self.busy = True
        threading.Thread(target=self._answer, args=(text, think, nmax), daemon=True).start(); return True

    def reset(self):
        if self.busy: return False
        self.msgs = []; self.emit({"t": "reset"}); return True

    def stop(self):
        if not self.busy: return False
        self.stop_req = True; return True

    def _answer(self, text, think, nmax):
        self.stop_req = False; out = []; ans = []; end = "eos"; n = 0; tps = 0.0
        try:
            msgs = self.msgs + [{"role": "user", "content": text}]
            body = {"messages": msgs, "stream": True, "temperature": 0.6 if think else 0.7, "top_k": 20, "top_p": 0.95 if think else 0.8,
                    "chat_template_kwargs": {"enable_thinking": bool(think)}, "timings_per_token": False}
            if nmax > 0: body["max_tokens"] = nmax
            self.emit({"t": "phase", "p": "prefill", "n": 0, "reused": 0, "think": think})
            if think: self.emit({"t": "tok", "s": "", "think": True})
            req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            t0 = time.time(); r = urllib.request.urlopen(req, timeout=3600); first = True; in_think = bool(think); tg = None
            for line in r:
                if self.stop_req: end = "user_stop"; r.close(); break
                line = line.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"): continue
                d = line[5:].strip()
                if d == "[DONE]": break
                try: j = json.loads(d)
                except ValueError: continue
                if j.get("timings"):
                    n = j["timings"].get("predicted_n", n); tps = j["timings"].get("predicted_per_second", tps)
                ch = (j.get("choices") or [{}])[0]; dl = ch.get("delta") or {}
                rc, c = dl.get("reasoning_content"), dl.get("content")
                if (rc or c) and first:
                    first = False; tg = time.time(); self.emit({"t": "phase", "p": "gen", "prefill_s": tg - t0, "reused": 0})
                if rc: out.append(rc); self.emit({"t": "tok", "s": rc, "think": True})
                if c:
                    if in_think: in_think = False; self.emit({"t": "tok", "s": "", "think": False, "end_think": True})
                    ans.append(c); self.emit({"t": "tok", "s": c, "think": False})
                if ch.get("finish_reason") == "length": end = "length"
            if not n: n = len(out) + len(ans)
            if not tps and tg: tps = n / max(1e-6, time.time() - tg)
            self.msgs = msgs + [{"role": "assistant", "content": "".join(ans)}]
            if n >= 100 and end in ("eos", "length"):
                try: self.save_speed(self.model, tps, n)
                except OSError: pass
            self.emit({"t": "phase", "p": "done", "end": end, "tokens": n, "shifts": 0, "tps": round(tps, 1)})
        except Exception as e:
            self.emit({"t": "phase", "p": "stopped", "msg": "llama-server: %s" % e})
        finally:
            self.busy = False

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
