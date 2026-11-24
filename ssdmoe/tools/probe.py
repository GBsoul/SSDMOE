# usage: python3 -I tools/probe.py MODEL "user prompt" N [engine opts...]
# greedy-generate N tokens (chat template, no-think) and print the top-3 probabilities at every step
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import chat
model, prompt, n, extra = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
tok = chat.Tokenizer(model); eng = chat.Engine(model, extra)
text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
eng.prefill(tok.encode(text))
def tb(i): return tok.token_bytes(i).decode("utf-8", "backslashreplace")
for step in range(n):
    eng.cmd("L 3"); top = []
    while True:
        l = eng._read()
        if l == "OK": break
        _, i, lg, p = l.split(); top.append((int(i), float(p)))
    print("%3d  %s" % (step, "  |  ".join("%-14r %.3f" % (tb(i), p) for i, p in top)), flush=True)
    for t in eng.generate(1, 0, 1, 1.0, []): pass
eng.cmd("Q")
