# pair.py — "คู่ตรวจ" (pair check): two model families answer the same question, a tool compares them, a judge step settles differences.
# Pure logic, no engine calls: used by viz/server.py (live page, toggle "คู่ตรวจ") and tests/hard/run_pair.py (offline measuring).
#   kind_of(q, ans)            -> "code" | "final" | "short" | "long"
#   cases_prompt(q)            -> prompt asking the second model for test calls only (CASES = ["f(1)", ...])
#   parse_cases(text)          -> list of case strings
#   run_cases(code, cases)     -> list of result strings (repr of the value, or "ERR:<type>"), model code runs in a macOS sandbox:
#                                 no network, no file writes outside its own temp folder, 2 s per case, 20 s in total
#   diff_cases(cases, ra, rb)  -> [(case, result_a, result_b)] that differ
#   judge_code_prompt(q, diffs) / judge_text_prompt(q, a, b) -> prompt; verdict(text) -> 1 | 2 | 0 (0 = cannot tell)
#   same_text(q, a, b)         -> True if two non-code answers say the same thing
import ast, json, os, re, subprocess, sys, tempfile

LONG = 1500   # answers longer than this with no code and no "คำตอบ:" line are free writing: not pair-checked


def code_of(ans):
    b = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", ans or "", re.S)
    b = [x for x in b if re.search(r"^\s*(def|class)\s+\w+", x, re.M)]
    return max(b, key=len) if b else None


def final_of(ans):
    m = re.findall(r"คำตอบ\s*[:：]\s*(.+)", ans or "")
    return m[-1].strip() if m else None


def norm(s):
    s = re.sub(r"```\w*", "", s or ""); s = s.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", s).strip().rstrip(".。 ").lower()


def kind_of(q, ans):
    if code_of(ans): return "code"
    if final_of(ans) is not None: return "final"
    return "short" if len(ans or "") <= LONG else "long"


def same_text(q, a, b):
    fa, fb = final_of(a), final_of(b)
    if fa is not None and fb is not None: return norm(fa) == norm(fb)
    return norm(a) == norm(b)


def cases_prompt(q):
    return ("โจทย์เขียนโปรแกรม:\n" + q + "\n\n"
            "งานของคุณ: ไม่ต้องเขียนคำตอบของโจทย์ ให้เขียนเฉพาะ \"ชุดเรียกทดสอบ\" สำหรับตรวจคำตอบของคนอื่น\n"
            "- ตอบเป็นบล็อก ```python บล็อกเดียว มีเพียงตัวแปร CASES เป็นรายการข้อความ แต่ละข้อความคือโค้ด Python หนึ่งกรณี\n"
            "- แต่ละกรณีต้องจบด้วยนิพจน์ที่ให้ค่าออกมา เช่น \"f(3)\" ถ้าต้องเตรียมหลายขั้น (เช่น สร้างออบเจ็กต์แล้วเรียกเมธอด) ให้คั่นด้วย ; เช่น \"c = C(2); c.put(1, 'a'); c.get(1)\"\n"
            "- ใช้ชื่อฟังก์ชัน/คลาสตามโจทย์เป๊ะ ๆ ห้ามใส่ค่าที่คาดหวัง ห้ามใส่ assert\n"
            "- 12 ถึง 16 กรณี กรณีละหนึ่งบรรทัด เขียนให้สั้น: ต้องมีทุกตัวอย่างที่โจทย์ยกมา ทุกรูปแบบข้อมูลเข้าที่โจทย์ระบุ และกรณีขอบ (ค่าว่าง ค่าติดลบ ค่าซ้ำ ค่าเสมอกัน ลำดับพิเศษ)\n"
            "- ทุกกรณีต้องเป็นข้อมูลเข้าที่ถูกต้องตามโจทย์ และต้องจบได้ภายในเสี้ยววินาที")


def parse_cases(text):
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)
    for blk in m or [text or ""]:
        try:
            tree = ast.parse(blk)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
                out = []
                for e in node.value.elts:
                    if isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.strip(): out.append(e.value.strip())
                if out: return out[:24]
    out = []   # list cut off by the token cap (or broken by one bad line): keep every line that is a complete string literal
    for line in (text or "").splitlines():
        line = line.strip().rstrip(",")
        if len(line) > 2 and line[0] in "\"'" and line[-1] == line[0]:
            try:
                v = ast.literal_eval(line)
                if isinstance(v, str) and v.strip(): out.append(v.strip())
            except (SyntaxError, ValueError): pass
    return out[:24]


RUNNER = r'''
import ast, json, signal, sys
SRC = open("solution.py", encoding="utf-8").read(); CASES = json.load(open("cases.json", encoding="utf-8")); out = []
class TO(Exception): pass
def alarm(*a): raise TO()
signal.signal(signal.SIGALRM, alarm)
def show(v):
    if isinstance(v, float): v = round(v, 9) + 0.0
    r = repr(v)
    return r if len(r) <= 400 else r[:400] + "..."
try:
    signal.setitimer(signal.ITIMER_REAL, 4.0); base = {"__name__": "solution"}; exec(compile(SRC, "solution.py", "exec"), base); signal.setitimer(signal.ITIMER_REAL, 0)
except BaseException as e:
    signal.setitimer(signal.ITIMER_REAL, 0); print(json.dumps(["ERR:load " + type(e).__name__] * len(CASES))); sys.exit(0)
for c in CASES:
    try:
        tree = ast.parse(c); g = dict(base)
        if not tree.body or not isinstance(tree.body[-1], ast.Expr): out.append("ERR:case"); continue
        last = ast.Expression(tree.body[-1].value); tree.body = tree.body[:-1]
        signal.setitimer(signal.ITIMER_REAL, 2.0)
        exec(compile(tree, "case", "exec"), g); v = eval(compile(last, "case", "eval"), g)
        signal.setitimer(signal.ITIMER_REAL, 0); out.append(show(v))
    except TO: out.append("ERR:timeout")
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0); out.append("ERR:" + type(e).__name__)
print(json.dumps(out, ensure_ascii=False))
'''


def run_cases(code, cases, total=20):
    """Run model-written code on the cases inside a sandbox. Returns one result string per case."""
    if not cases: return []
    if not code: return ["ERR:no code"] * len(cases)
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(code)
        json.dump(cases, open(os.path.join(d, "cases.json"), "w", encoding="utf-8"), ensure_ascii=False)
        open(os.path.join(d, "runner.py"), "w", encoding="utf-8").write(RUNNER)
        prof = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "%s") (literal "/dev/null"))' % d.replace('"', "")
        cmd = [sys.executable, "-I", "runner.py"]
        if os.path.exists("/usr/bin/sandbox-exec"): cmd = ["/usr/bin/sandbox-exec", "-p", prof] + cmd
        else: return ["ERR:no sandbox"] * len(cases)   # never run model code unguarded
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=total, cwd=d, env={"PATH": "/usr/bin:/bin", "HOME": d})
            out = json.loads(r.stdout.strip().splitlines()[-1])
            if isinstance(out, list) and len(out) == len(cases): return [str(x) for x in out]
        except subprocess.TimeoutExpired: return ["ERR:timeout"] * len(cases)
        except Exception: pass
        return ["ERR:crash"] * len(cases)


def bad(r): return r.startswith("ERR:")


def usable(cases, ra, rb):
    """Drop cases that both solutions reject (most likely an invalid test call)."""
    return [(c, a, b) for c, a, b in zip(cases, ra, rb) if not (bad(a) and bad(b))]


def diff_cases(cases, ra, rb):
    return [(c, a, b) for c, a, b in usable(cases, ra, rb) if a != b]


def auto_pick(diffs):
    """If every difference is 'one side crashed or timed out, the other returned a value' -> the working side wins without a judge."""
    if not diffs: return 0
    if all(bad(a) and not bad(b) for _, a, b in diffs): return 2
    if all(bad(b) and not bad(a) for _, a, b in diffs): return 1
    return 0


def judge_code_prompt(q, diffs):
    rows = "\n".join("กรณี %d: %s\n  โปรแกรม 1 ได้: %s\n  โปรแกรม 2 ได้: %s" % (i + 1, c, a.replace("ERR:", "ข้อผิดพลาด "), b.replace("ERR:", "ข้อผิดพลาด ")) for i, (c, a, b) in enumerate(diffs[:6]))
    return ("โจทย์:\n" + q + "\n\nมีโปรแกรมสองตัวที่เขียนตามโจทย์นี้ เมื่อรันแล้วได้ผลต่างกันในกรณีต่อไปนี้:\n" + rows +
            "\n\nอ่านโจทย์ทีละเงื่อนไข แล้วคิดเองว่าแต่ละกรณีผลที่ถูกต้องตามโจทย์คืออะไร (คิดสั้น ๆ ทีละกรณี) "
            "จากนั้นบรรทัดสุดท้ายให้ตอบว่าโปรแกรมไหนถูกตามโจทย์มากกว่า ในรูป \"สรุป: 1\" หรือ \"สรุป: 2\" ถ้าผิดทั้งคู่หรือบอกไม่ได้ให้ตอบ \"สรุป: 0\"")


def judge_text_prompt(q, a, b):
    return ("โจทย์:\n" + q + "\n\nมีคำตอบสองแบบที่ไม่ตรงกัน\n\n=== คำตอบ 1 ===\n" + (a or "")[:2500] + "\n\n=== คำตอบ 2 ===\n" + (b or "")[:2500] +
            "\n\nตรวจทั้งสองคำตอบเทียบกับโจทย์ทีละเงื่อนไข คำนวณหรือไล่ตรวจใหม่เองสั้น ๆ อย่าเชื่อคำตอบใดไว้ก่อน "
            "จากนั้นบรรทัดสุดท้ายให้ตอบว่าคำตอบไหนถูก ในรูป \"สรุป: 1\" หรือ \"สรุป: 2\" ถ้าผิดทั้งคู่หรือบอกไม่ได้ให้ตอบ \"สรุป: 0\"")


def verdict(text):
    m = re.findall(r"สรุป\s*[:：]\s*\**\s*([012])", text or "")
    return int(m[-1]) if m else 0


# ---------------------------------------------------------------- v2 (2026-12-07): expected values + repair step
MAXD = 12   # differing cases sent to the checker


def expected_prompt(q, diffs):
    rows = "\n".join("กรณี %d: %s" % (i + 1, c) for i, (c, a, b) in enumerate(diffs[:MAXD]))
    return ("โจทย์:\n" + q + "\n\nต่อไปนี้คือการเรียกใช้ %d กรณี ให้คุณคิดเองจากโจทย์ว่าแต่ละกรณี \"ต้อง\" ได้ค่าอะไร (ยังไม่มีใครบอกคำตอบ)\n" % len(diffs[:MAXD]) + rows +
            "\n\nคิดสั้น ๆ ทีละกรณีโดยยึดเงื่อนไขในโจทย์ทีละข้อ จากนั้นปิดท้ายด้วยบล็อก ```python บล็อกเดียว มีเพียงตัวแปร EXPECTED เป็นรายการค่า Python ตามลำดับกรณี "
            "(จำนวนเท่ากับจำนวนกรณีพอดี ชนิดข้อมูลตามที่โจทย์กำหนด) กรณีที่โจทย์ไม่ได้กำหนดผลไว้ชัดหรือคุณไม่แน่ใจ ให้ใส่ None")


def parse_expected(text, n):
    for blk in reversed(re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text or "", re.S)):
        try: tree = ast.parse(blk)
        except SyntaxError: continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
                try: v = ast.literal_eval(node.value)
                except (ValueError, SyntaxError): continue
                if len(v) == n: return list(v)
    return None


def match(r, e):
    """does a result string (repr from run_cases) equal the expected value?"""
    if e is None or bad(r): return False
    try: v = ast.literal_eval(r)
    except (ValueError, SyntaxError): return False
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if num(v) and num(e): return abs(v - e) <= 1e-6 * max(1.0, abs(e))
    if isinstance(v, (list, tuple)) and isinstance(e, (list, tuple)): return len(v) == len(e) and all(match(repr(x), y) for x, y in zip(v, e))
    return type(v) == type(e) and v == e


def repair_prompt(q, code, fails):
    rows = "\n".join("- %s\n  โปรแกรมได้: %s\n  ที่ควรได้ตามโจทย์: %r" % (c, got.replace("ERR:", "ข้อผิดพลาด "), exp) for c, got, exp in fails[:8])
    return ("โจทย์:\n" + q + "\n\nโปรแกรมที่เขียนไว้:\n```python\n" + code.strip() + "\n```\n\nเมื่อรันแล้วมีกรณีที่ผลไม่ตรงกับโจทย์:\n" + rows +
            "\n\nหาสาเหตุแล้วแก้โปรแกรมให้ถูกตามโจทย์ทุกเงื่อนไข (ต้องไม่ทำให้กรณีอื่นที่ถูกอยู่แล้วเสีย) ตอบเป็นโค้ด Python ฉบับเต็มในบล็อก ```python เพียงบล็อกเดียว ไม่ต้องมีตัวอย่างการเรียกใช้")


def settle(q, a, b, ask, note=lambda m: None, n1="โมเดลแรก", n2="โมเดลคู่ตรวจ", repairs=2):
    """Decide the final answer from two answers. ask(prompt, n) -> text in a fresh context of the checking model (n2).
    Returns (final_text, pick, why, rec) with pick 1 = first answer, 2 = second answer, 3 = repaired program."""
    rec = {"kind": kind_of(q, a if code_of(a) else b if code_of(b) else a)}; kind = rec["kind"]
    if kind == "long": return a, 1, "งานเขียนยาว ไม่มีอะไรให้เทียบอัตโนมัติ → ใช้คำตอบแรก", rec
    if kind != "code":
        if same_text(q, a, b): return a, 1, "คำตอบสองโมเดลตรงกัน → ใช้คำตอบแรก (%s)" % n1, rec
        note("คำตอบไม่ตรงกัน → ให้ %s ไล่ตรวจทั้งสองคำตอบกับโจทย์" % n2)
        jt = ask(judge_text_prompt(q, a, b), 900) or ""; v = verdict(jt); rec.update(judge=jt[-1500:], verdict=v)
        if not v: return a, 1, "ตัดสินไม่ได้ → ใช้คำตอบแรก (%s) · ควรตรวจเองอีกครั้ง" % n1, rec
        return (a if v == 1 else b), v, "ตัดสินว่าคำตอบของ %s ถูก" % (n1 if v == 1 else n2), rec
    note("ให้ %s เขียนชุดเรียกทดสอบ แล้วรันโค้ดทั้งสองในกล่องทราย" % n2)
    ct = ask(cases_prompt(q), 800) or ""; cases = parse_cases(ct); ca, cb = code_of(a), code_of(b)
    ra = run_cases(ca, cases); rb = run_cases(cb, cases); use = usable(cases, ra, rb); d = diff_cases(cases, ra, rb)
    rec.update(cases=cases, ra=ra, rb=rb, usable=len(use), diff=len(d))
    if not use: return a, 1, "ไม่มีกรณีทดสอบที่ใช้ได้ → ใช้คำตอบแรก (%s)" % n1, rec
    if not d: return a, 1, "โค้ดสองตัวให้ผลตรงกันทั้ง %d กรณี → ใช้คำตอบแรก (%s)" % (len(use), n1), rec
    d = d[:MAXD]
    note("ผลต่างกัน %d จาก %d กรณี → ให้ %s คิดค่าที่ถูกของแต่ละกรณีจากโจทย์" % (rec["diff"], len(use), n2))
    et = ask(expected_prompt(q, d), 1400) or ""; exp = parse_expected(et, len(d)); rec.update(expected_text=et[-1500:], expected=repr(exp))
    if exp is None or all(e is None for e in exp):   # no expected values: fall back to the simple rules of v1
        if auto_pick(d):
            p = auto_pick(d); return (a if p == 1 else b), p, "ผลต่างกัน %d กรณี โดยโค้ดของ %s รันไม่ผ่าน → ใช้คำตอบของ %s" % (len(d), n2 if p == 1 else n1, n1 if p == 1 else n2), rec
        jt = ask(judge_code_prompt(q, d), 900) or ""; v = verdict(jt); rec.update(judge=jt[-1500:], verdict=v)
        if not v: return a, 1, "ตัดสินไม่ได้ → ใช้คำตอบแรก (%s) · ควรตรวจเองอีกครั้ง" % n1, rec
        return (a if v == 1 else b), v, "ตัดสินว่าโค้ดของ %s ถูกตามโจทย์" % (n1 if v == 1 else n2), rec
    known = [i for i, e in enumerate(exp) if e is not None]
    sa = sum(match(d[i][1], exp[i]) for i in known); sb = sum(match(d[i][2], exp[i]) for i in known); rec.update(score_a=sa, score_b=sb, known=len(known))
    pick = 1 if sa >= sb else 2; tie = ""
    if sa == sb and any(not match(x[1], exp[i]) for i, x in enumerate(d) if i in known):   # expected values cannot separate the two (and neither is fully right): ask for a plain verdict
        jt = ask(judge_code_prompt(q, d), 900) or ""; v = verdict(jt); rec.update(judge=jt[-1500:], verdict=v)
        if v: pick = v; tie = " (คะแนนเสมอ จึงให้ตัดสินตรง ๆ)"
    code = ca if pick == 1 else cb; name = n1 if pick == 1 else n2
    why = "ผลต่างกัน %d กรณี เทียบกับค่าที่คิดจากโจทย์: %s ตรง %d, %s ตรง %d จาก %d → ใช้โค้ดของ %s%s" % (rec["diff"], n1, sa, n2, sb, len(known), name, tie)
    final = a if pick == 1 else b
    agreed = [(c, x) for c, x, y in zip(cases, ra, rb) if x == y and not bad(x)]   # must stay the same after a repair
    dcases = [c for c, _, _ in d]; cur = [x[pick] for x in d]; best = sa if pick == 1 else sb
    for rnd in range(repairs):
        fails = [(dcases[i], cur[i], exp[i]) for i in known if not match(cur[i], exp[i])]
        if not fails or not code: break
        note("โค้ดที่เลือกยังไม่ตรง %d กรณี → ให้ %s แก้ (รอบ %d)" % (len(fails), n2, rnd + 1))
        new = code_of(ask(repair_prompt(q, code, fails), 1600) or "")
        if not new: rec.setdefault("repair", []).append("ไม่ได้โค้ด"); break
        rn = run_cases(new, dcases); keep = run_cases(new, [c for c, _ in agreed]) if agreed else []
        sn = sum(match(rn[i], exp[i]) for i in known); broke = sum(1 for (c, x), y in zip(agreed, keep) if x != y)
        rec.setdefault("repair", []).append({"round": rnd + 1, "score": sn, "before": best, "broke": broke})
        if sn > best and not broke:
            code, cur, best, pick = new, rn, sn, 3
            final = "โค้ดที่ผ่านคู่ตรวจและแก้แล้ว:\n\n```python\n" + new.strip() + "\n```"
            why = "ผลต่างกัน %d กรณี → เลือกโค้ดของ %s แล้วให้ %s แก้จนตรงค่าที่คิดจากโจทย์ %d จาก %d กรณี (เดิม %d) โดยกรณีที่ตรงกันอยู่แล้ว %d กรณีไม่เปลี่ยน" % (rec["diff"], name, n2, sn, len(known), sa if name == n1 else sb, len(agreed))
        else: break
    return final, pick, why, rec
