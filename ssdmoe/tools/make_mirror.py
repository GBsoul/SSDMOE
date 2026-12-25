#!/usr/bin/env python3
# make_mirror.py MODEL.gguf DEST_DIR — sparse copy of a GGUF for ssdmoe --mirror: same size, but only the expert tensors
# (blk.N.ffn_{gate,up,down,gate_up}_exps.weight) hold data; everything else is a hole, so the copy takes far less disk.
import struct, sys, os, time
src, dst_dir = sys.argv[1], sys.argv[2]
RB = {2: (32, 18), 3: (32, 20), 0: (1, 4), 1: (1, 2), 30: (1, 2), 12: (256, 144), 13: (256, 176), 14: (256, 210), 11: (256, 110), 8: (32, 34), 7: (32, 24), 6: (32, 22), 10: (256, 84), 21: (256, 110), 39: (32, 17), 20: (32, 18), 40: (64, 36)}
f = open(src, 'rb')
def r(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
def s(): n = r('Q'); return f.read(n).decode('utf8', 'replace')
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
assert f.read(4) == b'GGUF'; r('I'); nt = r('Q'); nkv = r('Q'); align = 32
for _ in range(nkv):
    k = s(); t = r('I')
    if t == 8: s()
    elif t == 9:
        at = r('I'); n = r('Q')
        if at == 8:
            for _ in range(n): s()
        else: f.seek(SZ[at] * n, 1)
    else:
        v = f.read(SZ[t])
        if k == 'general.alignment': align = struct.unpack('<I', v)[0]
tens = []
for _ in range(nt):
    name = s(); nd = r('I'); ne = [r('Q') for _ in range(nd)]; ty = r('I'); off = r('Q'); tens.append((name, ne, ty, off))
data = (f.tell() + align - 1) // align * align
size = os.path.getsize(src)
regs = []
for name, ne, ty, off in tens:
    if name.startswith('blk.') and '_exps.' in name:
        per, b = RB[ty]; n = 1
        for d in ne[1:]: n *= d
        regs.append((data + off, n * (ne[0] // per) * b))
regs.sort(); total = sum(x[1] for x in regs)
os.makedirs(dst_dir, exist_ok=True)
open(os.path.join(dst_dir, '.metadata_never_index'), 'a').close()
dst = os.path.join(dst_dir, os.path.basename(src))
st = os.statvfs(dst_dir); free = st.f_bavail * st.f_frsize
print('expert data %.1f GB of %.1f GB; free on destination %.1f GB' % (total / 1e9, size / 1e9, free / 1e9))
if free - total < 30e9: sys.exit('refusing: less than 30 GB would stay free on the destination')
o = open(dst + '.part', 'wb'); o.truncate(size); done = 0; t0 = time.time()
for off, n in regs:
    f.seek(off); o.seek(off); left = n
    while left:
        b = f.read(min(left, 64 << 20)); o.write(b); left -= len(b); done += len(b)
    print('\r%.1f / %.1f GB  %.0f MB/s' % (done / 1e9, total / 1e9, done / 1e6 / (time.time() - t0)), end='', flush=True)
o.flush(); os.fsync(o.fileno()); o.close(); os.rename(dst + '.part', dst)
print('\nwrote', dst)
