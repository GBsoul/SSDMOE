#!/usr/bin/env python3
"""Telegram bot -> ssdmoe live page (viz/server.py on :8765). Long-polls Telegram, forwards each text message to POST /ask,
streams the answer from /events and edits a Telegram message every ~1.5 s until done (long answers continue in new messages).
stdlib only. Config: ~/.config/ssdmoe-telegram.json {"token", "allowed": [chat ids], "pair": "<6-digit code>"} (chmod 600)
(created on first run with TELEGRAM_BOT_TOKEN). Env TELEGRAM_BOT_TOKEN / TELEGRAM_ALLOWED still override.
Pairing: while "pair" is set, a chat that sends exactly that code is added to "allowed" and the code is cleared. Everyone else is refused.
Commands: /start /help /think on|off /models /model <n> /reset /stop /status
2026-11-13 v2 (backup bot.v1.py): config file + pairing, /events opened before /ask (no lost first tokens), thinking hidden,
answer until done, tok/s from the page."""
import json, os, re, sys, time, threading, urllib.request, urllib.parse, urllib.error
CFG = os.path.expanduser("~/.config/ssdmoe-telegram.json")


def load_cfg():
    try: c = json.load(open(CFG))
    except (OSError, ValueError): c = {}
    if os.environ.get("TELEGRAM_BOT_TOKEN"): c["token"] = os.environ["TELEGRAM_BOT_TOKEN"]
    if os.environ.get("TELEGRAM_ALLOWED"): c["allowed"] = [s.strip() for s in os.environ["TELEGRAM_ALLOWED"].split(",") if s.strip()]
    c.setdefault("allowed", []); return c


def save_cfg(c):
    os.makedirs(os.path.dirname(CFG), exist_ok=True)
    tmp = CFG + ".tmp"; fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f: json.dump(c, f, indent=1)
    os.replace(tmp, CFG)


C = load_cfg(); TOKEN = C.get("token", "")
LIVE = sys.argv[sys.argv.index("--live") + 1] if "--live" in sys.argv else "http://127.0.0.1:8765"
API = "https://api.telegram.org/bot%s/" % TOKEN
if not TOKEN: sys.exit("ยังไม่มี token: รันด้วย TELEGRAM_BOT_TOKEN=<token> python3 -I telegram/bot.py (ดู telegram/README.md)")


def tg(method, **kw):
    data = urllib.parse.urlencode({k: v for k, v in kw.items() if v is not None}).encode()
    try:
        with urllib.request.urlopen(API + method, data, timeout=70) as r: return json.load(r)
    except urllib.error.HTTPError as e: return {"ok": False, "err": e.read()[:200].decode("utf-8", "replace")}
    except Exception as e: return {"ok": False, "err": str(e)}


def live(path, body=None, timeout=10):
    req = urllib.request.Request(LIVE + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)
    except urllib.error.HTTPError as e:
        try: return json.loads(e.read() or b"{}")
        except ValueError: return {"ok": False}


STATE = {"think": False, "busy": False}
LIMIT = 3800   # Telegram max 4096 chars per message


FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(```|$)", re.S)
EXT = {"html": "html", "htm": "html", "css": "css", "js": "js", "javascript": "js", "python": "py", "py": "py", "json": "json", "sh": "sh", "bash": "sh"}


def view(full):
    """what the chat shows: code blocks replaced by a short placeholder (the code itself is sent as a file at the end)"""
    def rep(m):
        n = m.group(2).count("\n") + 1; lang = m.group(1) or "code"
        return ("\n📄 [โค้ด %s %d บรรทัด → ส่งเป็นไฟล์ตอนจบ]\n" if m.group(3) else "\n✍️ กำลังเขียนโค้ด %s… %d บรรทัด\n") % (lang, n)
    return FENCE.sub(rep, full)


def send_file(chat_id, name, data, caption=""):
    b = "----ssdmoe%d" % int(time.time() * 1000)
    parts = []
    for k, v in (("chat_id", chat_id), ("caption", caption)):
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (b, k, v)).encode())
    parts.append(("--%s\r\nContent-Disposition: form-data; name=\"document\"; filename=\"%s\"\r\nContent-Type: application/octet-stream\r\n\r\n" % (b, name)).encode() + data + b"\r\n")
    body = b"".join(parts) + ("--%s--\r\n" % b).encode()
    req = urllib.request.Request(API + "sendDocument", data=body, headers={"Content-Type": "multipart/form-data; boundary=" + b})
    try:
        with urllib.request.urlopen(req, timeout=120) as r: return json.load(r)
    except Exception as e: return {"ok": False, "err": str(e)}


def stream_answer(chat_id, q):
    """open the page's event stream first, then ask, and relay the growing answer into Telegram messages;
    code blocks are not pasted into the chat but sent as files (11-13: a web page answer arrived as a wall of raw code)"""
    try: r = urllib.request.urlopen(urllib.request.Request(LIVE + "/events"), timeout=3600)
    except Exception as e: tg("sendMessage", chat_id=chat_id, text="หน้า live ไม่ตอบ (เปิดอยู่ไหม?): %s" % e); return
    try:
        ok = live("/ask", {"q": q, "think": STATE["think"], "n": 0}).get("ok")
        if not ok: tg("sendMessage", chat_id=chat_id, text="เอนจินไม่ว่าง หรือยังไม่ได้โหลดโมเดล (ลอง /status)"); return
        tg("sendChatAction", chat_id=chat_id, action="typing")
        mids = [tg("sendMessage", chat_id=chat_id, text="💭 คิดอยู่…" if STATE["think"] else "…").get("result", {}).get("message_id")]
        full = ""; shown = [""]; last = time.time(); done = {}; t_ask = time.time(); t_ev = time.time(); warned = False

        def show(extra=""):
            v = view(full).strip() + extra
            chunks = [v[i:i + LIMIT] for i in range(0, max(len(v), 1), LIMIT)] or ["…"]
            for i, c in enumerate(chunks):
                if i >= len(mids): mids.append(tg("sendMessage", chat_id=chat_id, text=c).get("result", {}).get("message_id")); shown.append(c)
                elif c != shown[i] and mids[i] and c.strip():
                    tg("editMessageText", chat_id=chat_id, message_id=mids[i], text=c); shown[i] = c
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            # watchdog (11-13): the page pings every 15 s; no answer events for a long time = engine stuck/dead
            if not warned and time.time() - t_ask > 45 and not full:
                warned = True; tg("sendMessage", chat_id=chat_id, text="⏳ ยังไม่เริ่มตอบ (โมเดลอาจกำลังโหลด/อ่านคำถามยาว) รอต่ออีกนิด หรือ /status")
            if time.time() - t_ev > 180:
                done = {"p": "stopped", "msg": "ไม่มีความเคลื่อนไหว 3 นาที (เอนจินอาจหยุด) ลอง /status"}; break
            if not line.startswith("data: "): continue
            try: ev = json.loads(line[6:])
            except ValueError: continue
            t = ev.get("t")
            if t in ("tok", "phase", "xb", "k"): t_ev = time.time()
            if t == "tok" and not ev.get("think"): full += ev.get("s", "")
            elif t == "phase" and ev.get("p") in ("done", "stopped"): done = ev; break
            if time.time() - last > 2.0 and full.strip(): show(); last = time.time()
        if done.get("p") == "done":
            tail = "\n\n⏱ %s token · %s tok/s%s" % (done.get("tokens", "?"), done.get("tps", "?"), " · ยาวเกินเพดาน ตัดจบ" if done.get("end") == "length" else "")
        else:
            tail = "\n\n⏹ หยุด" + (": %s" % done["msg"] if done.get("msg") else "")
        show(tail)
        stamp = time.strftime("%H%M%S")
        for i, m in enumerate(FENCE.finditer(full)):
            code = m.group(2)
            if code.count("\n") < 3: continue
            ext = EXT.get(m.group(1).lower(), "html" if "<html" in code.lower() else "txt")
            res = send_file(chat_id, "answer-%s-%d.%s" % (stamp, i + 1, ext), code.encode("utf-8"),
                            "เปิดไฟล์นี้ได้เลย" + ("" if m.group(3) else " (โค้ดยังไม่จบ — คำตอบถูกตัด)"))
            if not res.get("ok"): tg("sendMessage", chat_id=chat_id, text="ส่งไฟล์ไม่ได้: %s" % res.get("err"))
    finally:
        r.close()


def handle(chat_id, txt):
    if txt.startswith("/start") or txt.startswith("/help"):
        m = {}
        try: m = live("/models")
        except Exception: pass
        return tg("sendMessage", chat_id=chat_id, text="ส่งข้อความมาได้เลย ผมส่งต่อให้ AI บน Mac mini (โมเดลตอนนี้: %s)\n\n"
                  "/think on|off คิดก่อนตอบ\n/models รายชื่อโมเดล\n/model <เลข> สลับโมเดล\n/reset เริ่มบทสนทนาใหม่\n/stop หยุดตอบ\n/status ดูสถานะ" % (m.get("current") or "?"))
    if txt.startswith("/think"):
        STATE["think"] = txt.strip().endswith("on")
        return tg("sendMessage", chat_id=chat_id, text="คิดก่อนตอบ: %s" % ("เปิด" if STATE["think"] else "ปิด"))
    if txt.startswith("/status"):
        try:
            m = live("/models")
            return tg("sendMessage", chat_id=chat_id, text="โมเดลที่โหลด: %s%s · คิดก่อนตอบ: %s" % (
                m.get("current") or "ยังไม่มี", " (กำลังสลับ)" if m.get("switching") else "", "เปิด" if STATE["think"] else "ปิด"))
        except Exception as e: return tg("sendMessage", chat_id=chat_id, text="หน้า live ไม่ตอบ: %s" % e)
    if txt.startswith("/models"):
        m = live("/models")
        lines = ["%d. %s%s%s" % (i + 1, x["name"], " · %.1f tok/s" % x["tps"] if x.get("tps") else "", "  ◀ ตอนนี้" if x["file"] == m.get("current") else "")
                 for i, x in enumerate(m["models"])]
        return tg("sendMessage", chat_id=chat_id, text="\n".join(lines) + "\n\nเลือกด้วย /model <เลข>")
    if txt.startswith("/model "):
        m = live("/models")
        try: f = m["models"][int(txt.split()[1]) - 1]["file"]
        except (ValueError, IndexError): return tg("sendMessage", chat_id=chat_id, text="เลขไม่ถูก ดู /models")
        r = live("/model", {"file": f})
        return tg("sendMessage", chat_id=chat_id, text="กำลังสลับไป %s (รอ ~10–30 วิ แล้วดู /status)" % f if r.get("ok") else "สลับไม่ได้: %s" % r.get("msg"))
    if txt.startswith("/reset"): live("/reset", {}); return tg("sendMessage", chat_id=chat_id, text="ล้างบทสนทนาแล้ว")
    if txt.startswith("/stop"): live("/stop", {}); return
    if STATE["busy"]: return tg("sendMessage", chat_id=chat_id, text="กำลังตอบข้อความก่อนหน้าอยู่ รอสักครู่ (หรือ /stop)")
    STATE["busy"] = True
    try: stream_answer(chat_id, txt)
    except Exception as e: tg("sendMessage", chat_id=chat_id, text="ผิดพลาด: %s" % e)
    finally: STATE["busy"] = False


def main():
    me = tg("getMe")
    if not me.get("ok"): sys.exit("token ใช้ไม่ได้: %s" % me.get("err"))
    print("บอท: @%s · หน้า live: %s · อนุญาต: %s" % (me["result"].get("username"), LIVE, ", ".join(C["allowed"]) or "ยังไม่มี"), flush=True)
    if C.get("pair"): print("รอจับคู่: ส่งรหัส %s ให้บอทใน Telegram" % C["pair"], flush=True)
    tg("setMyCommands", commands=json.dumps([{"command": c, "description": d} for c, d in [
        ("models", "รายชื่อโมเดล"), ("status", "สถานะ"), ("think", "on/off คิดก่อนตอบ"), ("reset", "เริ่มบทสนทนาใหม่"), ("stop", "หยุดตอบ")]]))
    offset = None
    while True:
        r = tg("getUpdates", offset=offset, timeout=50)
        if not r.get("ok"): print("getUpdates:", r.get("err"), flush=True); time.sleep(5); continue
        for u in r.get("result", []):
            offset = u["update_id"] + 1; m = u.get("message") or {}; chat_id = str(m.get("chat", {}).get("id")); txt = (m.get("text") or "").strip()
            if chat_id not in C["allowed"]:
                if C.get("pair") and txt == C["pair"]:
                    C["allowed"].append(chat_id); C.pop("pair", None); save_cfg(C)
                    print(time.strftime("%H:%M:%S"), "จับคู่สำเร็จ chat id", chat_id, flush=True)
                    tg("sendMessage", chat_id=chat_id, text="✅ จับคู่สำเร็จ ส่งคำถามมาได้เลย (/help ดูคำสั่ง)")
                else:
                    print(time.strftime("%H:%M:%S"), "ปฏิเสธ chat id", chat_id, flush=True)
                    tg("sendMessage", chat_id=chat_id, text="ไม่ได้รับอนุญาต")
                continue
            print(time.strftime("%H:%M:%S"), "ข้อความ", len(txt), "ตัวอักษร", flush=True)
            if txt: threading.Thread(target=handle, args=(chat_id, txt), daemon=True).start()


if __name__ == "__main__": main()
