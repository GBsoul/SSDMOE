# routecli.py — client for the optional question router (router/serve.py on 127.0.0.1:8767, OpenThai-SystemOne).
# route(q) -> dict (type, lang_on, ...) or None when the service is not running; the caller then falls back to the regex rules.
import json, urllib.request
URL = "http://127.0.0.1:8767/route"
TH = {"code": "โค้ด", "reasoning": "คิดคำนวณ/เหตุผล", "routine": "งานเขียน/จัดข้อมูล", "chat": "คุยทั่วไป"}
def route(q, timeout=2.5):
    try:
        req = urllib.request.Request(URL, data=json.dumps({"q": q}).encode(), headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
        return r if "type" in r else None
    except Exception: return None
