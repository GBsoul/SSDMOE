"""Minimal GGUF tensor-type dump: python3 -I tools/ggufdump.py FILE [pattern]"""
import struct, sys, collections
T = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16"}
f = open(sys.argv[1], "rb"); pat = sys.argv[2] if len(sys.argv) > 2 else None
def u(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def s(): n = u("Q"); return f.read(n).decode("utf-8", "replace")
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:8,10:8,11:8,12:8}
def val(t):
    if t == 8: return s()
    if t == 9:
        et = u("I"); n = u("Q"); return [val(et) for _ in range(n)]
    return u({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])
assert f.read(4) == b"GGUF"; u("I"); nt = u("Q"); nkv = u("Q")
for _ in range(nkv):
    k = s(); t = u("I"); v = val(t)
    if k in ("general.architecture",) or k.endswith("expert_count"): print(k, v)
cnt = collections.Counter()
for _ in range(nt):
    name = s(); nd = u("I"); dims = [u("Q") for _ in range(nd)]; ty = u("I"); u("Q")
    gen = ".".join(p if not p.isdigit() else "N" for p in name.split("."))
    cnt[(gen, T.get(ty, ty))] += 1
    if pat and pat in name and ".0." in name: print(name, dims, T.get(ty, ty))
for (g, t), n in sorted(cnt.items()): print("%-40s %-8s x%d" % (g, t, n))
