# simulate expert-cache policies + prefetch-guess accuracy on ssdmoe --trace files
import sys, collections
NE = 128
def load(p):
    A = collections.defaultdict(dict); G = {c: collections.defaultdict(dict) for c in "BCD"}
    for line in open(p):
        f = line.split(); t, l = int(f[1]), int(f[2]); ids = list(map(int, f[3:]))
        (A if f[0] == "A" else G[f[0]])[t][l] = ids
    return A, G
def stream(A):
    for t in sorted(A):
        for l in sorted(A[t]): yield t, l, A[t][l]
def lru(A, n):
    c = collections.OrderedDict(); h = m = 0
    for t, l, ids in stream(A):
        for e in ids:
            k = l * NE + e
            if k in c: c.move_to_end(k); h += 1
            else:
                m += 1; c[k] = 1
                if len(c) > n: c.popitem(last=False)
    return h / (h + m)
def lfu(A, n, decay=0.0):  # frequency with optional exponential aging, LRU tiebreak
    cnt = collections.defaultdict(float); c = {}; h = m = 0; clock = 0
    for t, l, ids in stream(A):
        for e in ids:
            k = l * NE + e; clock += 1; cnt[k] += 1
            if k in c: h += 1; c[k] = clock
            else:
                m += 1
                if len(c) >= n:
                    v = min(c, key=lambda x: (cnt[x], c[x])); del c[v]
                c[k] = clock
        if decay:
            for k in cnt: cnt[k] *= (1 - decay) ** (1 / 48)
    return h / (h + m)
def perlayer_quota(A, n):  # equal slots per layer, LRU inside layer
    q = n // 48; cs = [collections.OrderedDict() for _ in range(48)]; h = m = 0
    for t, l, ids in stream(A):
        c = cs[l]
        for e in ids:
            if e in c: c.move_to_end(e); h += 1
            else:
                m += 1; c[e] = 1
                if len(c) > q: c.popitem(last=False)
    return h / (h + m)
for p in sys.argv[1:]:
    A, G = load(p); print("==", p, "tokens", len(A))
    for c, name in (("B", "pre-MoE same layer state -> next layer"), ("C", "post-MoE -> next layer (current)"), ("D", "post-MoE -> layer+2")):
        hit = tot = 0
        for t in G[c]:
            for l, g in G[c][t].items():
                a = A.get(t, {}).get(l)
                if a: hit += len(set(a) & set(g)); tot += len(a)
        print("  guess %s %-40s recall %.1f%%" % (c, name, 100 * hit / max(tot, 1)))
    for n in (400, 600, 800, 1000, 1400):
        print("  slots %4d  LRU %.1f%%  LFU %.1f%%  LFU-aging %.1f%%  per-layer-LRU %.1f%%" % (n, 100 * lru(A, n), 100 * lfu(A, n), 100 * lfu(A, n, 0.02), 100 * perlayer_quota(A, n)))
