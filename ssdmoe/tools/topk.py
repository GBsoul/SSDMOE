# usage: python3 -I tools/topk.py MODEL "text" [engine opts...] -> top-10 next tokens with probabilities
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chat
model, text, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
tok = chat.Tokenizer(model); eng = chat.Engine(model, extra)
eng.prefill(tok.encode(text)); eng.cmd("L 10")
while True:
    l = eng._read()
    if l == "OK": break
    _, i, lg, p = l.split(); print("%-20r logit=%8s p=%s" % (tok.token_bytes(int(i)).decode("utf-8", "replace"), lg, p))
eng.cmd("Q")
