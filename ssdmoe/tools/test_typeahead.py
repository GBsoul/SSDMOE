"""measure Enter->first-token wait with and without type-ahead prefill (viz server must be running)"""
import json, sys, threading, time, urllib.request
B = "http://127.0.0.1:8767"
ev = []; lock = threading.Lock()
def listen():
    for raw in urllib.request.urlopen(B + "/events", timeout=3600):
        l = raw.decode().strip()
        if l.startswith("data: "):
            e = json.loads(l[6:])
            if e["t"] in ("phase", "draft", "tok", "dense", "reset"):
                with lock: ev.append((time.time(), e))
threading.Thread(target=listen, daemon=True).start(); time.sleep(1)
post = lambda p, b: urllib.request.urlopen(urllib.request.Request(B + p, data=json.dumps(b).encode()), timeout=60).read()
def wait_phase(p, t0, timeout=1800):
    while time.time() - t0 < timeout:
        with lock:
            for t, e in ev:
                if t >= t0 and e["t"] == "phase" and e["p"] == p: return t, e
        time.sleep(0.2)
def run(text, typeahead, label):
    post("/reset", {}); time.sleep(1)
    post("/typeahead", {"on": typeahead})
    if typeahead:  # user pastes the document, then spends time typing the question
        draft = text[: text.rindex("รหัส")]
        t0 = time.time(); post("/draft", {"q": draft})
        while True:  # wait until type-ahead has been quiet for 20s (simulates the time spent typing the question)
            time.sleep(2)
            with lock: ds = [(t, e["committed"]) for t, e in ev if t >= t0 and e["t"] == "draft"]
            if ds and time.time() - ds[-1][0] > 20: c = ds[-1][1]; break
        print("%s: type-ahead read %d tokens in %.0fs while 'typing'" % (label, c, time.time() - t0 - 20))
    t0 = time.time(); post("/ask", {"q": text, "think": False, "n": 40})
    tg, eg = wait_phase("gen", t0); td, ed = wait_phase("done", t0)
    with lock: ans = "".join(e["s"] for t, e in ev if t >= t0 and e["t"] == "tok")
    with lock: first_tok = min(t for t, e in ev if t >= t0 and e["t"] == "tok" and e["s"])
    print("%s: Enter->first word %.1fs (prefill after Enter %.1fs, reused %s) | answer: %s" % (label, first_tok - t0, eg["prefill_s"], eg.get("reused"), ans.strip()))
text = open(sys.argv[1], encoding="utf-8").read()
run(text, False, "ไม่อ่านล่วงหน้า")
run(text, True, "อ่านล่วงหน้า")
