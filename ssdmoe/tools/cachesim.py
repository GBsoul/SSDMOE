"""Offline expert-cache policy simulator. Input: a --viz file (X = decode, Y = prefill batch lines).
  python3 -I tools/cachesim.py viz/live.viz [--slots 633]
Counts decode misses (what costs token time) for several eviction policies."""
import sys, heapq, collections
path = sys.argv[1]; slots = int(sys.argv[sys.argv.index("--slots") + 1]) if "--slots" in sys.argv else 633
ev = []  # (kind, [keys])
for line in open(path):
    if line[0] not in "XY": continue
    p = line.split(); L = int(p[2])
    ev.append((line[0], [L * 256 + int(t.split(":")[0]) for t in p[3:]]))
dec = sum(len(k) for t, k in ev if t == "X")
print("events: decode accesses %d (%d tokens), prefill layer-batches %d" % (dec, dec // 320, sum(1 for t, _ in ev if t == "Y")))

def run(policy, bypass=False):
    cache = {}; t = 0; miss = 0; freq = collections.Counter(); hist = {}
    for kind, keys in ev:
        for k in keys:
            t += 1
            if kind == "X": freq[k] += 1
            if t % 20000 == 0:
                for kk in list(freq): freq[kk] //= 2
            prev = hist.get(k); hist[k] = (t, prev[0] if prev else -10**9)
            if k in cache:
                cache[k] = t; continue
            if kind == "X": miss += 1
            if bypass and kind == "Y" and len(cache) >= slots:
                continue  # prefill reads go to a scratch buffer, don't evict decode-hot experts
            if len(cache) >= slots:
                if policy == "lru": v = min(cache, key=cache.get)
                elif policy == "lfu": v = min(cache, key=lambda x: (freq[x], cache[x]))
                elif policy == "lru2": v = min(cache, key=lambda x: hist[x][1])
                del cache[v]
            cache[k] = t
    return miss

for pol in ("lru", "lfu", "lru2"):
    for bp in (False, True):
        m = run(pol, bp)
        print("%-5s prefill-bypass=%-5s decode misses %6d  hit %.1f%%  (%.1f misses/token)" % (pol, bp, m, 100 - 100.0 * m / dec, m / (dec / 320)))
