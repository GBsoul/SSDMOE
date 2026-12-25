"""Chat memory for the live page (2026-12-04).

Notebook = long-term notes kept in viz/memory.json (survive new chats, model switches, restarts).
Helpers build the text blocks that server.py puts into a user turn:
  - block_before(): summary of the older conversation + the last exchanges (used when a context is restarted)
  - block_after():  notebook notes appended after the question (keeps type-ahead prefill valid)
No model calls here; everything is plain text so it can be tested without the engine.
"""
import json, os, re, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.environ.get("SSDMOE_MEMORY") or os.path.join(HERE, "memory.json")

SUM_PROMPT = ("สรุปบทสนทนาทั้งหมดข้างต้น (รวมสรุปก่อนหน้าถ้ามี) ไว้เป็นความจำสำหรับคุยต่อ ตอบตามรูปแบบนี้เท่านั้น ห้ามมีข้อความอื่น\n"
              "สรุป: ย่อหน้าเดียวไม่เกิน 120 คำ ต้องเก็บข้อมูลเฉพาะที่ผู้ใช้ให้มาให้ครบทุกตัว (ชื่อ รหัส ตัวเลข วันที่ งบ สถานที่ สิ่งที่ตกลงกัน งานที่ยังค้าง) "
              "ส่วนคำตอบยาวของผู้ช่วยย่อเหลือหัวข้อละประโยคเดียว\n"
              "จำ:\n- ข้อเท็จจริงถาวรเกี่ยวกับผู้ใช้ที่ผู้ใช้บอกเองตรง ๆ และควรจำข้ามแชท เช่น ชื่อ อาชีพ ความชอบ ข้อละหนึ่งบรรทัด ห้ามเดา ถ้าไม่มีให้เขียน - ไม่มี")


def sum_prompt(notes):
    """summary request; lists what the notebook already holds so the model does not write it again"""
    have = "; ".join(n["text"] for n in notes)[:400]
    return SUM_PROMPT + ("\n(จดไว้แล้ว ไม่ต้องเขียนซ้ำ: " + have + ")" if have else "")


SUM_MAX = 400          # tokens the summary may use
REMEMBER = re.compile(r"^\s*(?:/จำ|จำไว้ว่า|จำไว้นะว่า|จำไว้|ช่วยจำว่า|ช่วยจำ|remember that|remember)\s*[:：]?\s*(.+)", re.I | re.S)
NONE_WORDS = ("ไม่มี", "none", "n/a", "-")


def grams(s, n=2):
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def similar(a, b):
    A, B = grams(a), grams(b)
    return len(A & B) / max(1, min(len(A), len(B)))


def cut(s, n):
    s = s.strip()
    return s if len(s) <= n else s[:n].rstrip() + "…"


class Notebook:
    def __init__(self, path=PATH):
        self.path = path; self.lock = threading.Lock()
        self.d = {"use": True, "auto": True, "summarize": True, "fixleak": True, "central": True, "next": 1, "notes": []}
        try:
            self.d.update(json.load(open(path, encoding="utf-8")))
        except (OSError, ValueError):
            pass

    def _save(self):
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f: json.dump(self.d, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def state(self):
        with self.lock: return json.loads(json.dumps(self.d))

    def set(self, key, on):
        with self.lock:
            if key in ("use", "auto", "summarize", "fixleak", "central"): self.d[key] = bool(on); self._save()

    def add(self, text, src="user"):
        """returns the new note id, or None when it is empty / already known"""
        text = cut(re.sub(r"\s+", " ", text).strip(" -•*\t"), 300)
        if len(text) < 3 or text.lower() in NONE_WORDS: return None
        with self.lock:
            for n in self.d["notes"]:
                if similar(n["text"], text) >= 0.85: return None
            i = self.d["next"]; self.d["next"] = i + 1
            self.d["notes"].append({"id": i, "text": text, "src": src, "ts": time.strftime("%Y-%m-%d %H:%M")})
            self._save(); return i

    def delete(self, i):
        with self.lock:
            k = len(self.d["notes"]); self.d["notes"] = [n for n in self.d["notes"] if n["id"] != i]
            if len(self.d["notes"]) != k: self._save(); return True
            return False

    def pick(self, query, have, first, budget=1200, extra=400):
        """notes to put into this turn. first turn of a context: everything that fits `budget` characters
        (most relevant first when it does not fit). later turns: only notes not yet in the context that are
        new or match the question."""
        with self.lock:
            if not self.d["use"]: return []
            notes = [n for n in self.d["notes"] if n["id"] not in have]
        if not notes: return []
        q = grams(query)
        def score(n):
            g = grams(n["text"]); return len(g & q) / max(1, len(g))
        if first:
            total = sum(len(n["text"]) + 3 for n in notes)
            if total <= budget: return notes
            ranked = sorted(notes, key=lambda n: (-score(n), -n["id"]))
        else:
            ranked = sorted([n for n in notes if score(n) >= 0.34], key=lambda n: -score(n)); budget = extra
        out = []; used = 0
        for n in ranked:
            if used + len(n["text"]) + 3 > budget: continue
            out.append(n); used += len(n["text"]) + 3
        return sorted(out, key=lambda n: n["id"])


def remember_cmd(text):
    """'จำไว้ว่า ...' -> the thing to remember, else None"""
    m = REMEMBER.match(text)
    return m.group(1).strip() if m and len(m.group(1).strip()) >= 3 else None


def parse_summary(text):
    """model output -> (summary, [facts]); tolerant of missing labels"""
    t = text.strip()
    m = re.search(r"(?:^|\n)\s*\**จำ\**\s*[:：]", t)
    head, tail = (t[:m.start()], t[m.end():]) if m else (t, "")
    head = re.sub(r"^\s*\**สรุป\**\s*[:：]\s*", "", head.strip()).strip()
    facts = []
    for line in tail.splitlines():
        line = line.strip().lstrip("-•*0123456789. ").strip()
        if len(line) >= 3 and line.lower() not in NONE_WORDS and not line.startswith("ไม่มี"): facts.append(line)
    return head, facts[:8]


def notes_text(notes):
    return "\n".join("- " + n["text"] for n in notes)


def block_after(notes):
    if not notes: return ""
    return "\n\n[สมุดจดความจำ: ข้อมูลที่ผู้ใช้เคยให้จำไว้ ใช้เมื่อเกี่ยวข้องกับคำถามเท่านั้น ไม่ต้องทวนซ้ำ]\n" + notes_text(notes)


def block_before(summary, recent, notes, per_msg=700):
    """summary + last exchanges (+ notes) placed in front of the new question after a context restart"""
    parts = []
    if summary: parts.append("สรุปสิ่งที่คุยกันมาก่อนหน้า: " + summary.strip())
    if notes: parts.append("สิ่งที่ผู้ใช้ให้จำไว้:\n" + notes_text(notes))
    if recent:
        parts.append("ข้อความล่าสุดก่อนหน้านี้:\n" + "\n".join("ผู้ใช้: %s\nผู้ช่วย: %s" % (cut(u, per_msg), cut(a, per_msg)) for u, a in recent))
    if not parts: return ""
    return "[ความจำของบทสนทนานี้ ใช้เป็นข้อมูลประกอบ คุยต่อได้เลยโดยไม่ต้องทวน]\n" + "\n\n".join(parts) + "\n[จบความจำ]\n\n"


def transcript(summary, hist, per_msg=1200):
    """text form of the conversation, for summarising when the engine context has no room left"""
    s = ("สรุปก่อนหน้า: " + summary.strip() + "\n\n") if summary else ""
    return s + "\n".join("ผู้ใช้: %s\nผู้ช่วย: %s" % (cut(u, per_msg), cut(a, per_msg)) for u, a in hist)


# ---- foreign words that slip into a Thai answer (2026-12-04): found here, translated by the model, replaced in the text
_CJK = "\u2e80-\u2fdf\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"
_OTHER = "\u0400-\u04ff\u0590-\u06ff\u0900-\u097f"            # Cyrillic, Hebrew, Arabic, Devanagari
_VIET = "\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff"                             # Latin letters with marks (Vietnamese, also café)
LEAK = re.compile("[%s]+|[%s]+|(?:[A-Za-z%s]*[%s][A-Za-z%s]*)(?: [A-Za-z%s]*[%s][A-Za-z%s]*)*" % (_CJK, _OTHER, _VIET, _VIET, _VIET, _VIET, _VIET, _VIET))
_THAI = re.compile("[\u0e00-\u0e7f]")
_ANYLEAK = re.compile("[%s%s%s]" % (_CJK, _OTHER, _VIET))


LANG_Q = re.compile(r"แปล|ภาษา(?!ไทย)|translate|คำอ่าน|พินอิน|อ่านว่า|ออกเสียง|สะกด|อักษร|คันจิ|ฮิรางานะ|คาตาคานะ|ฮันกึล|ตัวเขียน|"
                    r"chinese|japanese|korean|kanji|hiragana|katakana|hangul|pinyin|mandarin|vietnamese|russian|arabic|hindi", re.I)


def lang_question(question):
    """2026-12-05: the question is about another language (learning, translating, reading, writing, a word's meaning ...) or contains
    another script -> answer with all tokens (Thai-only filter off) and no leak translation."""
    return bool(_ANYLEAK.search(question) or LANG_Q.search(question))


def leaks(question, answer, limit=8):
    """foreign words in a Thai answer, in order, unique. Nothing when the user wrote in / asked about another script,
    when the answer is not mainly Thai, or inside code blocks."""
    if lang_question(question): return []
    text = re.sub(r"```.*?```", " ", answer, flags=re.S)
    if len(_THAI.findall(text)) < 0.3 * max(1, len(re.sub(r"\s", "", text))): return []
    out = []
    for m in LEAK.finditer(text):
        w = m.group(0).strip()
        if w and w not in out: out.append(w)
    return out[:limit]


def leak_prompt(words):
    return ("ในคำตอบล่าสุดของคุณมีคำภาษาอื่นหลุดมาปนกับภาษาไทย:\n" + "\n".join("%d) %s" % (i + 1, w) for i, w in enumerate(words)) +
            "\nเขียนคำไทยที่ควรใช้แทนแต่ละคำให้เข้ากับประโยคเดิม ตอบบรรทัดละข้อในรูปแบบ 1) คำไทย เท่านั้น ห้ามอธิบาย")


def apply_leaks(answer, words, reply):
    """put the model's Thai words in place of the foreign ones; a line that is missing, too long or still foreign is skipped"""
    fix = {}
    for line in reply.splitlines():
        m = re.match(r"\s*(\d+)\s*[).:\-]\s*(.+)", line)
        if not m: continue
        i = int(m.group(1)) - 1; t = m.group(2).strip().strip("*\"'“” ")
        if 0 <= i < len(words) and 0 < len(t) <= 40 and _THAI.search(t) and not _ANYLEAK.search(t): fix[words[i]] = t
    n = 0
    for w in sorted(fix, key=len, reverse=True):
        if w in answer: answer = answer.replace(w, fix[w]); n += 1
    return answer, n
