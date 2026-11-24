"""check C/U (checkpoint/undo) gives the same greedy answer as a straight prefill, and H (dense residency)"""
import importlib.util, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SSD = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("chat", os.path.join(SSD, "chat.py")); chat = importlib.util.module_from_spec(spec); spec.loader.exec_module(chat)
model = sys.argv[1]
tok = chat.Tokenizer(model); eng = chat.Engine(model, ["--ctx", "2048"])
eos = [tok.id["<|im_end|>"]]
def ask(ids):
    eng.prefill(ids); return tok and "".join(tok.token_bytes(t).decode("utf-8", "replace") for t in eng.generate(30, 0, 1, 1.0, eos) if t not in eos)
def H(t): eng.cmd("H %d" % t); return eng._read()
print("H0 at start:", H(0))
head = "<|im_start|>user\nสรุปสั้นๆ ว่า"; good = " ทำไมท้องฟ้าเป็นสีฟ้า<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; bad = " ทำไมทะเลถึงเค็มและมีคลื่นตลอดเวลา"
a = ask(tok.encode(head + good)); print("straight:", a)
eng.cmd("R"); eng._read()
eng.prefill(tok.encode(head)); eng.cmd("C"); print("C:", eng._read())
eng.prefill(tok.encode(bad)); eng.cmd("U"); print("U:", eng._read())
b = ask(tok.encode(good)); print("undo path:", b)
print("SAME" if a == b else "DIFFERENT")
print("H0 after:", H(0), " H1:", H(1))
eng.cmd("Q")
