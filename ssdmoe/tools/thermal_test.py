#!/usr/bin/env python3
"""ทดสอบความร้อนต่อเนื่อง: ให้หน้าไลฟ์ (:8765) ตอบยาวไม่หยุด N นาที + เก็บอุณหภูมิ/ไฟ/พัดลม/ความถี่ P-core จาก macmon
แล้วเขียนรายงาน HTML (tests/thermal/thermal_<เวลา>.html) ว่า tok/s ตกลงเมื่อร้อนไหม (throttle)

  python3 -I tools/thermal_test.py [นาที=10]
ต้องมีหน้าไลฟ์รันอยู่ ถ้าไม่มีโมเดลในแรมจะโหลด Qwen3.8 Q3_K_M ให้
"""
import json, os, signal, subprocess, sys, threading, time, urllib.request

URL = "http://127.0.0.1:8765"
HERE = os.path.dirname(os.path.abspath(__file__))
SSD = os.path.dirname(HERE)
OUT = os.path.join(SSD, "tests", "thermal")
DEFAULT_MODEL = "Qwen3.8-35B-A3B-Distill-Q3_K_M.gguf"
QUESTIONS = [
    "เขียนเรียงความภาษาไทยเรื่อง ประวัติการเดินทางด้วยรถไฟในประเทศไทย ยาวประมาณ 1500 คำ แบ่ง 8 หัวข้อ",
    "อธิบายวิธีปลูกผักสวนครัว 10 ชนิดในกระถางสำหรับคนอยู่คอนโด แต่ละชนิดบอกดิน น้ำ แดด และปัญหาที่พบบ่อย ให้ละเอียด",
    "เล่านิทานภาษาไทยยาว ๆ เรื่องเด็กชายกับช้างป่าที่หลงทาง มีบทสนทนา และข้อคิดตอนจบ",
    "สรุปหลักการลงทุนสำหรับมือใหม่ 12 ข้อ อธิบายแต่ละข้อพร้อมตัวอย่างตัวเลขเป็นเงินบาท",
]


def get(path, timeout=5):
    return json.loads(urllib.request.urlopen(URL + path, timeout=timeout).read())


def post(path, body=None, timeout=10):
    req = urllib.request.Request(URL + path, data=json.dumps(body or {}).encode(), method="POST")
    try: return json.loads(urllib.request.urlopen(req, timeout=timeout).read() or b"{}")
    except urllib.error.HTTPError as e: return {"http": e.code}


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    os.makedirs(OUT, exist_ok=True)
    try: d = get("/models")
    except OSError:
        print("✗ หน้าไลฟ์ไม่ได้รัน (http://127.0.0.1:8765) — เปิดก่อนแล้วลองใหม่"); return 1
    if not d.get("current"):
        print("ไม่มีโมเดลในแรม → โหลด", DEFAULT_MODEL); post("/model", {"file": DEFAULT_MODEL})
        for _ in range(120):
            time.sleep(2)
            d = get("/models")
            if d.get("current") and not d.get("switching"): break
        else: print("✗ โหลดโมเดลไม่สำเร็จ"); return 1
    model = d["current"]; print("โมเดล:", model, "· ทดสอบ", minutes, "นาที")

    stamp = time.strftime("%Y%m%d-%H%M")
    mm_path = os.path.join(OUT, "macmon_%s.jsonl" % stamp)
    mm = subprocess.Popen(["macmon", "pipe", "-i", "2000"], stdout=open(mm_path, "w"), stderr=subprocess.DEVNULL, start_new_session=True)

    toks = []   # time of each answer token
    answers = []  # (t_start, t_end, tokens, tps)
    state = {"done": threading.Event(), "stop": False}

    def listen():
        r = urllib.request.urlopen(URL + "/events", timeout=minutes * 60 + 600)
        for line in r:
            if state["stop"]: return
            line = line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"): continue
            ev = json.loads(line[5:])
            if ev.get("t") == "tok" and ev.get("s"): toks.append(time.time())
            elif ev.get("t") == "xb": pass
            elif ev.get("t") == "phase" and ev.get("p") in ("done", "stopped"):
                answers.append((state.get("t_ask", 0), time.time(), ev.get("tokens", 0), ev.get("tps", 0), ev.get("p")))
                state["done"].set()
    threading.Thread(target=listen, daemon=True).start(); time.sleep(1)

    t0 = time.time(); end_at = t0 + minutes * 60; i = 0
    try:
        while time.time() < end_at:
            post("/reset"); state["done"].clear(); state["t_ask"] = time.time()
            r = post("/ask", {"q": QUESTIONS[i % len(QUESTIONS)], "think": False, "n": 0})
            if r.get("http"): time.sleep(3); continue
            i += 1
            while not state["done"].wait(5):
                el = time.time() - t0
                print("\r  %4.1f/%g นาที · คำตอบที่ %d · %d token" % (el / 60, minutes, i, len(toks)), end="", flush=True)
                if time.time() > end_at: post("/stop"); state["done"].wait(60); break
            if answers: print("\n  คำตอบ %d: %d token %.1f tok/s" % (i, answers[-1][2], answers[-1][3]))
    except KeyboardInterrupt:
        post("/stop")
    finally:
        state["stop"] = True
        os.killpg(mm.pid, signal.SIGTERM)
    t1 = time.time()
    path = report(model, minutes, t0, t1, mm_path, toks, answers, stamp)
    print("\nรายงาน:", path)
    subprocess.run(["open", path]); subprocess.run(["open", OUT])
    return 0


def report(model, minutes, t0, t1, mm_path, toks, answers, stamp):
    S = []
    for l in open(mm_path):
        try: d = json.loads(l)
        except ValueError: continue
        S.append(d)
    n = len(S); dt = (t1 - t0) / max(n, 1)
    cpu = [d["temp"]["cpu_temp_avg"] for d in S]; gpu = [d["temp"]["gpu_temp_avg"] for d in S]
    pw = [d.get("all_power", 0) for d in S]; fan = [(d.get("fans") or [{}])[0].get("rpm", 0) for d in S]
    pf = [d.get("pcpu_freq_mhz", 0) for d in S]
    # tok/s per 30 s window
    W = 30; tps = []
    k = 0
    while t0 + (k + 1) * W <= t1 + 1:
        a, b = t0 + k * W, t0 + (k + 1) * W
        tps.append(sum(1 for t in toks if a <= t < b) / W); k += 1
    busy = [x for x in tps if x > 1]
    first = busy[:4]; last = busy[-4:]
    f_avg = sum(first) / len(first) if first else 0; l_avg = sum(last) / len(last) if last else 0
    drop = (1 - l_avg / f_avg) * 100 if f_avg else 0
    pf_busy = [p for p in pf if p > 0]
    verdict = ("ไม่มีอาการลดความเร็วเพราะร้อน (tok/s ช่วงท้ายต่างจากช่วงแรก %.0f%%)" % drop) if drop < 8 else \
              ("tok/s ช่วงท้ายตกลง %.0f%% — อาจเพราะความร้อนหรือ SSD/แคช ดูกราฟความถี่ P-core ประกอบ" % drop)

    def svg(series, colors, labels, unit, lo=None, hi=None, w=900, h=220):
        allv = [v for s in series for v in s] or [0]
        lo = min(allv) if lo is None else lo; hi = max(allv) if hi is None else hi
        if hi - lo < 1e-6: hi = lo + 1
        out = ['<svg viewBox="0 0 %d %d" width="100%%" role="img">' % (w, h + 24)]
        for g in range(5):
            y = h - g * h / 4; v = lo + g * (hi - lo) / 4
            out.append('<line x1="40" x2="%d" y1="%.1f" y2="%.1f" stroke="#e5e5e5"/><text x="34" y="%.1f" text-anchor="end" font-size="11" fill="#777">%.0f</text>' % (w, y, y, y + 4, v))
        for s, c, lab in zip(series, colors, labels):
            if len(s) < 2: continue
            pts = " ".join("%.1f,%.1f" % (40 + i * (w - 40) / (len(s) - 1), h - (v - lo) / (hi - lo) * h) for i, v in enumerate(s))
            out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2"/>' % (pts, c))
            out.append('<text x="%d" y="%.1f" font-size="12" fill="%s" text-anchor="end">%s %.1f%s</text>' % (w - 4, max(12, h - (s[-1] - lo) / (hi - lo) * h - 6), c, lab, s[-1], unit))
        out.append('<text x="40" y="%d" font-size="11" fill="#777">0 นาที</text><text x="%d" y="%d" font-size="11" fill="#777" text-anchor="end">%.1f นาที</text>' % (h + 18, w, h + 18, (t1 - t0) / 60))
        return "".join(out) + "</svg>"

    def stat(label, v, sub=""):
        return '<div class="s"><div class="l">%s</div><div class="v">%s</div><div class="u">%s</div></div>' % (label, v, sub)

    rows = "".join("<tr><td>%d</td><td>%.1f</td><td>%d</td><td>%.1f</td><td>%s</td></tr>" % (i + 1, (a[0] - t0) / 60, a[2], a[3], a[4]) for i, a in enumerate(answers))
    html = """<!doctype html><html lang="th"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ทดสอบความร้อน %(stamp)s</title>
<style>body{font-family:-apple-system,"Sukhumvit Set",sans-serif;background:#fafafa;color:#222;max-width:960px;margin:24px auto;padding:0 16px}
h1{font-size:22px;margin:0 0 4px}.sub{color:#777;margin-bottom:16px}.v8{background:#fff;border:1px solid #e5e5e5;border-radius:8px;padding:14px 16px;margin:12px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}.s{background:#fff;border:1px solid #e5e5e5;border-radius:8px;padding:10px 12px}
.l{color:#777;font-size:12px}.v{font-size:22px;font-weight:700}.u{color:#999;font-size:12px}h2{font-size:15px;margin:0 0 6px}
table{border-collapse:collapse;width:100%%;font-size:13px}td,th{border-bottom:1px solid #eee;padding:4px 6px;text-align:right}th{color:#777;font-weight:500}</style>
<h1>ทดสอบความร้อน · Mac mini M2 Pro 16GB</h1><div class="sub">%(model)s · %(mins).1f นาที · %(when)s</div>
<div class="v8"><b>สรุป:</b> %(verdict)s</div>
<div class="grid">%(stats)s</div>
<div class="v8"><h2>อุณหภูมิ (°C)</h2>%(svg_t)s</div>
<div class="v8"><h2>ความเร็วตอบ (tok/s ต่อ 30 วินาที)</h2>%(svg_s)s</div>
<div class="v8"><h2>ความถี่ P-core (MHz) — ถ้าตกตอนร้อน = throttle</h2>%(svg_f)s</div>
<div class="v8"><h2>ไฟ (W) และพัดลม (รอบ/นาที ÷100)</h2>%(svg_p)s</div>
<div class="v8"><h2>คำตอบแต่ละรอบ</h2><table><tr><th>#</th><th>เริ่มนาทีที่</th><th>token</th><th>tok/s</th><th>จบ</th></tr>%(rows)s</table></div>
<div class="sub">ข้อมูลดิบ: %(raw)s · ไม่มีตัวเลขเครื่อง M2 8GB เก่าให้เทียบ</div></html>""" % dict(
        stamp=stamp, model=model, mins=(t1 - t0) / 60, when=time.strftime("%Y-%m-%d %H:%M"), verdict=verdict,
        stats=stat("CPU สูงสุด", "%.0f°" % max(cpu or [0]), "เฉลี่ย %.0f°" % (sum(cpu) / max(len(cpu), 1))) +
              stat("GPU สูงสุด", "%.0f°" % max(gpu or [0])) +
              stat("tok/s ช่วงแรก", "%.1f" % f_avg, "2 นาทีแรก") + stat("tok/s ช่วงท้าย", "%.1f" % l_avg, "2 นาทีท้าย") +
              stat("ไฟเฉลี่ย", "%.1f W" % (sum(pw) / max(len(pw), 1)), "สูงสุด %.1f W" % max(pw or [0])) +
              stat("พัดลมสูงสุด", "%d" % max(fan or [0]), "รอบ/นาที (เต็ม 5,000)") +
              stat("P-core ต่ำสุด", "%d" % min(pf_busy or [0]), "MHz (ปกติ 3,504)"),
        svg_t=svg([cpu, gpu], ["#d9480f", "#1971c2"], ["CPU", "GPU"], "°", 40, 105),
        svg_s=svg([tps], ["#2b8a3e"], ["tok/s"], "", 0),
        svg_f=svg([pf], ["#7048e8"], ["P-core"], "", 0, 3600),
        svg_p=svg([pw, [f / 100 for f in fan]], ["#e67700", "#868e96"], ["W", "พัดลม"], "", 0),
        rows=rows, raw=os.path.basename(mm_path))
    path = os.path.join(OUT, "thermal_%s.html" % stamp)
    open(path, "w", encoding="utf-8").write(html)
    return path


if __name__ == "__main__":
    sys.exit(main())
