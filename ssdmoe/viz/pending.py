"""pending.py (2026-12-25): the answer being written is kept on disk, so a page crash, reboot or power cut does not lose it.
viz/pending-<port>.json = the question and the conversation; viz/pending-<port>.tok = one line per piece written (token id, or JSON text for llama.cpp / LiteRT).
LAST = id, question and text of the current / last answer: clients that reconnect get it as one "resume" event."""
import json, os, time

HERE = os.path.dirname(os.path.abspath(__file__)); MAX_AGE = 12 * 3600
BASE = None; TERM = False; LAST = {}; _f = None; _sync = 0.0


def init(port):
    global BASE
    BASE = os.path.join(HERE, "pending-%d" % port)


def _dump(path, d):
    with open(path + ".tmp", "w", encoding="utf-8") as f: json.dump(d, f, ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def begin(job, tail=()):
    """job: aid q think n images central file hist summary t; tail = lines already written (a resumed answer)"""
    global _f
    if not BASE or not job.get("aid"): return
    try:
        end(); _f = open(BASE + ".tok", "w", encoding="utf-8")
        for x in tail: _f.write(json.dumps(x, ensure_ascii=False) + "\n")
        _f.flush(); _dump(BASE + ".json", job)
    except (OSError, TypeError, ValueError): _f = None


def add(x):
    global _sync
    if not _f: return
    try:
        _f.write(json.dumps(x, ensure_ascii=False) + "\n"); _f.flush()   # survives a killed process
        if time.time() - _sync > 5: _sync = time.time(); os.fsync(_f.fileno())   # survives a power cut
    except (OSError, ValueError): pass


def end():
    """the answer is finished (or stopped by the user): nothing to go on with"""
    global _f
    if TERM: return
    if _f:
        try: _f.close()
        except OSError: pass
        _f = None
    for x in (".json", ".tok"):
        try: BASE and os.remove(BASE + x)
        except OSError: pass


def load():
    """(job, pieces) left behind by a page that died in the middle of an answer, or None"""
    try:
        job = json.load(open(BASE + ".json", encoding="utf-8")); out = []
        if time.time() - job.get("t", 0) > MAX_AGE: end(); return None
        for l in open(BASE + ".tok", encoding="utf-8", errors="replace"):
            if not l.endswith("\n"): break   # half a line: the power went away here
            try: out.append(json.loads(l))
            except ValueError: break
        return job, out
    except (OSError, ValueError): return None


# ---- LAST: called by server.emit() under its lock
def start(aid, q, think, text="", th=None): LAST.clear(); LAST.update(id=aid, q=q, think=bool(think) if th is None else th, text=text, state="busy", done=None)


def saw(ev):
    if LAST.get("state") != "busy": return
    t = ev.get("t")
    if t == "tok":
        if ev.get("end_think"): LAST["think"] = False
        elif not ev.get("think"): LAST["text"] += ev.get("s", "")
    elif t == "fix": LAST["text"] = ev["text"]
    elif t == "phase" and ev.get("p") in ("done", "stopped"): LAST["state"] = "done"; LAST["done"] = ev


def snapshot(): return dict(LAST, t="resume") if LAST.get("id") else None


LOOP_MIN = 3000


def looping(gen):
    """the last 1200 tokens are the same block of up to 300 tokens over and over: the model is stuck, more text would only repeat it"""
    if len(gen) < LOOP_MIN: return False
    w = gen[-1200:]; n = len(w)
    return any(w[-1] == w[-1 - p] and w[p:] == w[:n - p] for p in range(1, 301))
