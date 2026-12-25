// ssdmoe v47 Metal kernels: decode (one token) of qwen4exp on the GPU. 2026-12-19.
// Weights stay in their GGUF formats (Q4_K, Q6_K, Q8_0, F32, BF16) or the engine's int8 mixer copies (QM: int8 rows +
// one F32 scale per block of 32). Activations are F32. Every matvec: one simdgroup per output row, lanes split the row
// into "units" (Q4_K: 64 values, Q6_K: 32, Q8_0 / QM / BF16 / F32: 32) and simd_sum the partial dots.
#include <metal_stdlib>
using namespace metal;

#define T_F32 0
#define T_Q8_0 8
#define T_Q4_K 12
#define T_Q6_K 14
#define T_BF16 30
#define T_QM 100

struct MV { uint n_in, n_out; ulong rowb; float scale; uint acc; }; // y[r] = scale * dot (+ y[r] if acc)

static inline float h2f(device const uchar *p) { return float(*(device const half *)p); }

static inline void scale_min_k4(int j, device const uchar *q, thread float &d, thread float &m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// one unit of a row: returns the partial dot with x (x already offset to the row start)
static inline float unit_q4k(device const uchar *row, device const float *x, uint u) { // 64 values: block u/4, part u%4
    const uint b = u >> 2, j = u & 3; device const uchar *blk = row + b * 144;
    const float d = h2f(blk), dmin = h2f(blk + 2); device const uchar *sc = blk + 4, *q = blk + 16 + j * 32;
    float s1, m1, s2, m2; scale_min_k4(2 * j, sc, s1, m1); scale_min_k4(2 * j + 1, sc, s2, m2);
    device const float *xa = x + b * 256 + j * 64, *xb = xa + 32;
    float a = 0, c = 0, sa = 0, sb = 0;
    for (int l = 0; l < 32; l++) { const uchar v = q[l]; a += float(v & 0xF) * xa[l]; c += float(v >> 4) * xb[l]; sa += xa[l]; sb += xb[l]; }
    return d * (s1 * a + s2 * c) - dmin * (m1 * sa + m2 * sb);
}
static inline float unit_q6k(device const uchar *row, device const float *x, uint u) { // 32 values: block u/8, half (u/4)%2, l-chunk u%4 (8 l's x 4 outputs)
    const uint b = u >> 3, hf = (u >> 2) & 1, lc = u & 3; device const uchar *blk = row + b * 210;
    device const uchar *ql = blk + hf * 64, *qh = blk + 128 + hf * 32; device const char *sc = (device const char *)(blk + 192) + hf * 8;
    const float d = h2f(blk + 208); device const float *y = x + b * 256 + hf * 128;
    float acc = 0; const int l0 = lc * 8, is = l0 / 16;
    float a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    for (int l = l0; l < l0 + 8; l++) {
        const int q1 = int((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int q3 = int((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        a1 += q1 * y[l]; a2 += q2 * y[l + 32]; a3 += q3 * y[l + 64]; a4 += q4 * y[l + 96];
    }
    acc = d * (sc[is] * a1 + sc[is + 2] * a2 + sc[is + 4] * a3 + sc[is + 6] * a4);
    return acc;
}
static inline float unit_q8(device const uchar *row, device const float *x, uint u) {
    device const uchar *blk = row + u * 34; const float d = h2f(blk); device const char *q = (device const char *)(blk + 2); device const float *y = x + u * 32;
    float a = 0; for (int i = 0; i < 32; i++) a += float(q[i]) * y[i]; return d * a;
}
static inline float unit_bf16(device const uchar *row, device const float *x, uint u) {
    device const ushort *w = (device const ushort *)row + u * 32; device const float *y = x + u * 32;
    float a = 0; for (int i = 0; i < 32; i++) a += as_type<float>(uint(w[i]) << 16) * y[i]; return a;
}
static inline float unit_f32(device const uchar *row, device const float *x, uint u) {
    device const float *w = (device const float *)row + u * 32; device const float *y = x + u * 32;
    float a = 0; for (int i = 0; i < 32; i++) a += w[i] * y[i]; return a;
}
static inline uint units(int type, uint n) { return type == T_Q4_K ? n / 64 : n / 32; }
static inline float row_dot(int type, device const uchar *row, device const float *x, uint n, uint lane) {
    float s = 0; const uint nu = units(type, n);
    for (uint u = lane; u < nu; u += 32) {
        if (type == T_Q4_K) s += unit_q4k(row, x, u);
        else if (type == T_Q6_K) s += unit_q6k(row, x, u);
        else if (type == T_Q8_0) s += unit_q8(row, x, u);
        else if (type == T_BF16) s += unit_bf16(row, x, u);
        else s += unit_f32(row, x, u);
    }
    return simd_sum(s);
}
// QM: q int8 [n_out][n_in], d f32 [n_out][n_in/32]
static inline float row_dot_qm(device const char *q, device const float *d, device const float *x, uint n, uint lane) {
    float s = 0; const uint nb = n / 32;
    for (uint b = lane; b < nb; b += 32) { device const char *qq = q + b * 32; device const float *y = x + b * 32; float a = 0; for (int i = 0; i < 32; i++) a += float(qq[i]) * y[i]; s += d[b] * a; }
    return simd_sum(s);
}

#define MV_ARGS device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant MV &p [[buffer(3)]], \
                uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]
#define MV_BODY(T) const uint r = tg * nsg + sg; if (r >= p.n_out) return; \
    const float v = p.scale * row_dot(T, w + (ulong)r * p.rowb, x, p.n_in, lane); if (lane == 0) y[r] = p.acc ? y[r] + v : v;
kernel void mv_q4k(MV_ARGS) { MV_BODY(T_Q4_K) }
kernel void mv_q6k(MV_ARGS) { MV_BODY(T_Q6_K) }
kernel void mv_q8_0(MV_ARGS) { MV_BODY(T_Q8_0) }
kernel void mv_bf16(MV_ARGS) { MV_BODY(T_BF16) }
kernel void mv_f32(MV_ARGS) { MV_BODY(T_F32) }
kernel void mv_qm(device const char *q [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant MV &p [[buffer(3)]], device const float *d [[buffer(4)]],
                  uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint r = tg * nsg + sg; if (r >= p.n_out) return;
    const float v = p.scale * row_dot_qm(q + (ulong)r * p.n_in, d + (ulong)r * (p.n_in / 32), x, p.n_in, lane); if (lane == 0) y[r] = p.acc ? y[r] + v : v;
}

// ---- experts: slot table written by the CPU after routing: n, then per expert slot byte offset (gate rows), weight
struct ET { uint n; uint pad; ulong off[16]; float w[16]; };
struct EP { uint n_in, n_ff, gt, ut, dt; ulong grb, urb, drb, uprel, drel; };
// gate+up rows of every chosen expert: grid.y = expert k, 2 * n_ff rows (gate then up); out GU[k][2][n_ff]
kernel void ex_gu(device const uchar *slots [[buffer(0)]], device const float *x [[buffer(1)]], device float *gu [[buffer(2)]], constant EP &e [[buffer(3)]], device const ET &t [[buffer(4)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint k = tg.y; if (k >= t.n) return; const uint r = tg.x * nsg + sg; if (r >= 2 * e.n_ff) return;
    device const uchar *base = slots + t.off[k]; const bool up = r >= e.n_ff; const uint rr = up ? r - e.n_ff : r;
    const float v = up ? row_dot(e.ut, base + e.uprel + (ulong)rr * e.urb, x, e.n_in, lane) : row_dot(e.gt, base + (ulong)rr * e.grb, x, e.n_in, lane);
    if (lane == 0) gu[(ulong)k * 2 * e.n_ff + r] = v;
}
kernel void ex_act(device float *gu [[buffer(0)]], constant uint &n_ff [[buffer(1)]], uint i [[thread_position_in_grid]]) { // ACT[k][f] = silu(g) * u, in place of g
    const uint k = i / n_ff, f = i % n_ff; device float *g = gu + (ulong)k * 2 * n_ff; const float a = g[f]; g[f] = a / (1.f + exp(-a)) * g[n_ff + f];
}
// down rows: out[r] = sum_k w_k * dot(down_k row r, act_k)
kernel void ex_down(device const uchar *slots [[buffer(0)]], device const float *gu [[buffer(1)]], device float *y [[buffer(2)]], constant EP &e [[buffer(3)]], device const ET &t [[buffer(4)]], constant uint &n_out [[buffer(5)]],
                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint r = tg * nsg + sg; if (r >= n_out) return; float s = 0;
    for (uint k = 0; k < t.n; k++) s += t.w[k] * row_dot(e.dt, slots + t.off[k] + e.drel + (ulong)r * e.drb, gu + (ulong)k * 2 * e.n_ff, e.n_ff, lane);
    if (lane == 0) y[r] = s;
}
// shared expert: act on SG[0..f) (gate) and SG[f..2f) (up); then MOE += sigmoid(gs) * down(act) is a mv with acc + scale from gsv
kernel void sh_act(device float *g [[buffer(0)]], constant uint &n_ff [[buffer(1)]], uint f [[thread_position_in_grid]]) { const float a = g[f]; g[f] = a / (1.f + exp(-a)) * g[n_ff + f]; }
// y[r] += sigmoid(*gs) * dot(row r, x): shared expert down with its input-dependent gate
kernel void mv_gated(MV_ARGS, device const float *gs [[buffer(4)]], constant int &type [[buffer(5)]]) {
    const uint r = tg * nsg + sg; if (r >= p.n_out) return;
    const float g = 1.f / (1.f + exp(-gs[0]));
    const float v = g * row_dot(type, w + (ulong)r * p.rowb, x, p.n_in, lane); if (lane == 0) y[r] += v;
}

// ---- hyper-connection mixer
// grouped RMSNorm: XH[s][e] = HC[s][e] * rms(HC[s]) * wn[s][e]; one threadgroup (256 threads) per stream
kernel void hc_norm(device const float *hc [[buffer(0)]], device const float *wn [[buffer(1)]], device float *xh [[buffer(2)]], constant uint &E [[buffer(3)]], constant float &eps [[buffer(4)]],
                    uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[32]; device const float *x = hc + (ulong)s * E; float a = 0;
    for (uint i = tid; i < E; i += nt) a += x[i] * x[i];
    a = simd_sum(a); if (lane == 0) part[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) { float b = lane < nt / 32 ? part[lane] : 0; b = simd_sum(b); if (lane == 0) part[0] = b; } threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = 1.f / sqrt(part[0] / E + eps);
    for (uint i = tid; i < E; i += nt) xh[(ulong)s * E + i] = x[i] * r * wn[(ulong)s * E + i];
}
// LO[0..lr) <- silu (in place), INJ[s] = LO[lr + s]
kernel void hc_lo(device float *lo [[buffer(0)]], device float *inj [[buffer(1)]], constant uint &lr [[buffer(2)]], constant uint &hc [[buffer(3)]], constant uint &lo_n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < lr) { const float a = lo[i]; lo[i] = a / (1.f + exp(-a)); }
    else if (i < lo_n) inj[i - lr] = lo[i];
}
// mixed[e] = mean_s XH[s][e] * sigmoid(G[s][e])
kernel void hc_out(device const float *xh [[buffer(0)]], device const float *g [[buffer(1)]], device float *mo [[buffer(2)]], constant uint &E [[buffer(3)]], constant uint &hc [[buffer(4)]], uint e [[thread_position_in_grid]]) {
    float a = 0; for (uint s = 0; s < hc; s++) a += xh[(ulong)s * E + e] / (1.f + exp(-g[(ulong)s * E + e])); mo[e] = a / hc;
}
// HC[s][e] += out[e] * 2 sigmoid(INJ[s])
kernel void hc_comb(device float *hc [[buffer(0)]], device const float *o [[buffer(1)]], device const float *inj [[buffer(2)]], constant uint &E [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint s = i / E, e = i % E; hc[i] += o[e] * (2.f / (1.f + exp(-inj[s])));
}

// ---- full attention
// per head h (threadgroup of hd threads): q = rmsnorm(QKV[h][0..hd)) * qn, rope; gate kept; k/v heads (h < n_kv): norm + rope, store fp16 at pos
struct AP { uint n_head, n_kv, hd, n_rot, pos_cell, kv_stride; int pos; float eps, scale; uint npos; };
kernel void at_qk(device const float *qkv [[buffer(0)]], device const float *kb [[buffer(1)]], device const float *vb [[buffer(2)]], device float *qb [[buffer(3)]], device float *gtb [[buffer(4)]],
                  device half *kc [[buffer(5)]], device half *vc [[buffer(6)]], device const float *qn [[buffer(7)]], device const float *kn [[buffer(8)]], device const float *invf [[buffer(9)]], constant AP &p [[buffer(10)]],
                  uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[16]; threadgroup float v[512];
    const uint hd = p.hd; const bool isq = h < p.n_head; const uint kh = h - p.n_head;
    float x = isq ? qkv[(ulong)h * 2 * hd + i] : kb[(ulong)kh * hd + i];
    if (isq) gtb[(ulong)h * hd + i] = qkv[(ulong)h * 2 * hd + hd + i];
    float a = simd_sum(x * x); if (lane == 0) part[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) { float b = lane < hd / 32 ? part[lane] : 0; b = simd_sum(b); if (lane == 0) part[0] = b; } threadgroup_barrier(mem_flags::mem_threadgroup);
    x = x * (1.f / sqrt(part[0] / hd + p.eps)) * (isq ? qn[i] : kn[i]);
    v[i] = x; threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_ = p.n_rot / 2;
    if (i < p.n_rot) { const uint j = i < half_ ? i : i - half_; const float ang = float(p.pos) * invf[j], c = precise::cos(ang), s = precise::sin(ang);
        x = i < half_ ? v[i] * c - v[i + half_] * s : v[i - half_] * s + v[i] * c; }
    if (isq) qb[(ulong)h * hd + i] = x;
    else { kc[(ulong)p.pos_cell * p.kv_stride + kh * hd + i] = half(x); vc[(ulong)p.pos_cell * p.kv_stride + kh * hd + i] = half(vb[(ulong)kh * hd + i]); }
}
// attention for one query head (threadgroup 256 threads = 8 simdgroups): scores over npos cells, softmax, weighted V; out *= sigmoid(gate)
kernel void at_attn(device const float *qb [[buffer(0)]], device const half *kc [[buffer(1)]], device const half *vc [[buffer(2)]], device const float *gtb [[buffer(3)]], device float *at [[buffer(4)]],
                    device float *scr [[buffer(5)]], constant AP &p [[buffer(6)]],
                    uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float q[256]; threadgroup float part[32]; threadgroup float acc[8][256];
    const uint hd = p.hd, G = p.n_head / p.n_kv, kvh = h / G, n = p.npos, nsg = nt / 32;
    for (uint i = tid; i < hd; i += nt) q[i] = qb[(ulong)h * hd + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *sc = scr + (ulong)h * p.kv_stride * 0 + (ulong)h * (ulong)(n + 1); // scores of this head (scratch sized n_head * (ctx + 1))
    float mx = -INFINITY;
    for (uint c = sg; c < n; c += nsg) { // one simdgroup per cell: lanes split hd
        device const half *k = kc + (ulong)c * p.kv_stride + kvh * hd; float a = 0;
        for (uint d = lane; d < hd; d += 32) a += float(k[d]) * q[d];
        a = simd_sum(a) * p.scale; if (lane == 0) sc[c] = a; mx = max(mx, a);
    }
    if (lane == 0) part[sg] = mx; threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) { float m = -INFINITY; for (uint s = 0; s < nsg; s++) m = max(m, part[s]); part[16] = m; } threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = part[16]; float sum = 0;
    for (uint c = tid; c < n; c += nt) { const float e = exp(sc[c] - mx); sc[c] = e; sum += e; }
    sum = simd_sum(sum); threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); if (lane == 0) part[sg] = sum; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float s2 = 0; for (uint s = 0; s < nsg; s++) s2 += part[s]; part[17] = s2; } threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.f / part[17];
    // weighted V: simdgroup sg takes cells sg, sg+nsg, ...; each lane owns hd/32 dims
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint c = sg; c < n; c += nsg) { device const half *v = vc + (ulong)c * p.kv_stride + kvh * hd; const float w = sc[c];
        for (uint j = 0; j < hd / 32; j++) o[j] += w * float(v[lane + 32 * j]); }
    for (uint j = 0; j < hd / 32; j++) acc[sg][lane + 32 * j] = o[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < hd; d += nt) { float a = 0; for (uint s = 0; s < nsg; s++) a += acc[s][d];
        const float g = gtb[(ulong)h * hd + d]; at[(ulong)h * hd + d] = a * inv / (1.f + exp(-g)); }
}

// ---- gated delta net (linear attention)
struct LP { uint S, G, HV, K, C, E; float eps; };
// conv (kernel K, rolling state) + SiLU on every channel of QKV: one thread per channel
kernel void ln_conv(device float *x [[buffer(0)]], device float *cs [[buffer(1)]], device const float *w [[buffer(2)]], constant LP &p [[buffer(3)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.C) return; const uint K = p.K; device const float *wc = w + (ulong)c * K; device float *sc = cs + (ulong)c * (K - 1);
    const float xc = x[c]; float a = xc * wc[K - 1];
    for (uint k = 0; k < K - 1; k++) a += sc[k] * wc[k];
    for (uint k = 0; k + 2 < K; k++) sc[k] = sc[k + 1];
    sc[K - 2] = xc; x[c] = a / (1.f + exp(-a));
}
// l2norm of q and k per group (q also * 1/sqrt(S)); one threadgroup (S threads) per (group, q|k)
kernel void ln_l2(device float *x [[buffer(0)]], constant LP &p [[buffer(1)]], uint g2 [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8]; const uint g = g2 % p.G, isk = g2 / p.G; device float *v = x + isk * p.G * p.S + g * p.S;
    const float a0 = v[i]; float a = simd_sum(a0 * a0); if (lane == 0) part[sg] = a; threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0; for (uint s = 0; s < p.S / 32; s++) t += part[s];
    float r = 1.f / sqrt(t + p.eps); if (!isk) r *= 1.f / sqrt(float(p.S));
    v[i] = a0 * r;
}
// beta / decay per value head from the F32 [beta (HV rows) | alpha (HV rows)] projection BA (computed by mv_f32)
// delta rule for one value head h (threadgroup of S threads, thread i owns state row i), then rmsnorm(o) * sigmoid(z)
kernel void ln_delta(device const float *x [[buffer(0)]], device float *st [[buffer(1)]], device const float *ba [[buffer(2)]], device const float *dtb [[buffer(3)]], device const float *ssa [[buffer(4)]],
                     device const float *z [[buffer(5)]], device const float *nw [[buffer(6)]], device float *o [[buffer(7)]], constant LP &p [[buffer(8)]],
                     uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float qs[128], ks[128]; threadgroup float part[8];
    const uint S = p.S, kh = h % p.G;
    qs[i] = x[kh * S + i]; ks[i] = x[p.G * S + kh * S + i]; const float vi = x[2 * p.G * S + h * S + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = 1.f / (1.f + exp(-ba[h])); const float a = ba[p.HV + h] + dtb[h];
    const float dec = exp((a > 20.f ? a : log(1.f + exp(a))) * ssa[h]);
    device float *row = st + (ulong)h * S * S + (ulong)i * S;
    float ak = 0; for (uint xx = 0; xx < S; xx++) { const float r = row[xx] * dec; row[xx] = r; ak += r * ks[xx]; }
    const float d = (vi - ak) * beta; float ao = 0;
    for (uint xx = 0; xx < S; xx++) { const float r = row[xx] + ks[xx] * d; row[xx] = r; ao += r * qs[xx]; }
    float s2 = simd_sum(ao * ao); if (lane == 0) part[sg] = s2; threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0; for (uint s = 0; s < S / 32; s++) t += part[s];
    const float rn = 1.f / sqrt(t / S + p.eps); const float zz = z[h * S + i];
    o[h * S + i] = ao * rn * nw[i] / (1.f + exp(-zz));
}

// ---- PLE (one token): per stream gate from key/query norms, gated value, grouped norm, dilated causal conv over the ring, add
struct PP { uint E, hc, K, dil, hist, pos; float eps; };
kernel void ple_apply(device const float *key [[buffer(0)]], device const float *val [[buffer(1)]], device float *hcs [[buffer(2)]], device float *ring [[buffer(3)]],
                      device const float *nk [[buffer(4)]], device const float *nq [[buffer(5)]], device const float *nc [[buffer(6)]], device const float *conv [[buffer(7)]], constant PP &p [[buffer(8)]],
                      uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[4][32]; threadgroup float res[4];
    const uint E = p.E, HE = p.hc * E; device const float *ks = key + (ulong)s * E; device float *hs = hcs + (ulong)s * E;
    float a = 0, b = 0, c = 0, vv = 0;
    for (uint e = tid; e < E; e += nt) { a += ks[e] * ks[e]; b += hs[e] * hs[e]; vv += val[e] * val[e]; }
    a = simd_sum(a); b = simd_sum(b); vv = simd_sum(vv);
    if (lane == 0) { part[0][sg] = a; part[1][sg] = b; part[3][sg] = vv; } threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float x0 = 0, x1 = 0, x3 = 0; for (uint i = 0; i < nt / 32; i++) { x0 += part[0][i]; x1 += part[1][i]; x3 += part[3][i]; } res[0] = 1.f / sqrt(x0 / E + p.eps); res[1] = 1.f / sqrt(x1 / E + p.eps); res[3] = x3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kr = res[0], qr = res[1];
    for (uint e = tid; e < E; e += nt) c += (ks[e] * kr * nk[(ulong)s * E + e]) * (hs[e] * qr * nq[(ulong)s * E + e]);
    c = simd_sum(c); if (lane == 0) part[2][sg] = c; threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) { float x2 = 0; for (uint i = 0; i < nt / 32; i++) x2 += part[2][i]; res[2] = x2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sd = res[2] / sqrt(float(E)), mag = sqrt(max(fabs(sd), 1e-6f)); const float gate = 1.f / (1.f + exp(-(sd > 0 ? mag : sd < 0 ? -mag : 0.f)));
    const float ss = res[3] * gate * gate; const float gr = 1.f / sqrt(ss / E + p.eps);
    const uint K = p.K, hist = p.hist, pos = p.pos;
    device float *cur = ring + (ulong)(pos % hist) * HE + (ulong)s * E;
    for (uint e = tid; e < E; e += nt) {
        const float g = val[e] * gate, x = g * gr * nc[(ulong)s * E + e]; device const float *w = conv + ((ulong)s * E + e) * K;
        float acc = w[K - 1] * x;
        for (uint k = 0; k + 1 < K; k++) { const int back = int((K - 1 - k) * p.dil); acc += w[k] * ring[(ulong)((int(pos) - back + int(hist)) % int(hist)) * HE + (ulong)s * E + e]; }
        cur[e] = x; hs[e] += g + acc / (1.f + exp(-acc));
    }
}

// ---- v2 matvecs: vector loads, several rows per simdgroup (x reused from registers). rows_*: lane partials acc[i] += row i . x
static inline float4 lo4(uchar4 v) { return float4(v & 0xF); }
static inline float4 hi4(uchar4 v) { return float4(v >> 4); }
template <int N> static inline void rows_q4k(device const uchar *w, ulong rowb, device const float *x, uint n_in, uint lane, uint nr, thread float *acc) {
    const uint nu = n_in / 64;
    for (uint u = lane; u < nu; u += 32) {
        const uint b = u >> 2, j = u & 3;
        device const float4 *xa = (device const float4 *)(x + b * 256 + j * 64), *xb = xa + 8;
        float4 xs[16]; float sa = 0, sb = 0;
        for (int i = 0; i < 8; i++) { xs[i] = xa[i]; xs[8 + i] = xb[i]; sa += xs[i].x + xs[i].y + xs[i].z + xs[i].w; sb += xs[8 + i].x + xs[8 + i].y + xs[8 + i].z + xs[8 + i].w; }
        for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break;
            device const uchar *blk = w + (ulong)rr * rowb + b * 144; const float d = h2f(blk), dmin = h2f(blk + 2); device const uchar *sc = blk + 4;
            float s1, m1, s2, m2; scale_min_k4(2 * j, sc, s1, m1); scale_min_k4(2 * j + 1, sc, s2, m2);
            device const uchar4 *q = (device const uchar4 *)(blk + 16 + j * 32); float a = 0, c = 0;
            for (int i = 0; i < 8; i++) { const uchar4 v = q[i]; a += dot(lo4(v), xs[i]); c += dot(hi4(v), xs[8 + i]); }
            acc[rr] += d * (s1 * a + s2 * c) - dmin * (m1 * sa + m2 * sb); }
    }
}
template <int N> static inline void rows_q6k(device const uchar *w, ulong rowb, device const float *x, uint n_in, uint lane, uint nr, thread float *acc) {
    const uint nu = n_in / 32;
    for (uint u = lane; u < nu; u += 32) {
        const uint b = u >> 3, hf = (u >> 2) & 1, lc = u & 3; const int l0 = lc * 8, is = l0 / 16;
        device const float *yv = x + b * 256 + hf * 128 + l0;
        const float4 y1a = *(device const float4 *)(yv), y1b = *(device const float4 *)(yv + 4), y2a = *(device const float4 *)(yv + 32), y2b = *(device const float4 *)(yv + 36);
        const float4 y3a = *(device const float4 *)(yv + 64), y3b = *(device const float4 *)(yv + 68), y4a = *(device const float4 *)(yv + 96), y4b = *(device const float4 *)(yv + 100);
        for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break;
            device const uchar *blk = w + (ulong)rr * rowb + b * 210; device const uchar *ql = blk + hf * 64 + l0, *qh = blk + 128 + hf * 32 + l0; device const char *sc = (device const char *)(blk + 192) + hf * 8;
            const float d = h2f(blk + 208);
            const uchar4 la0 = *(device const uchar4 *)ql, la1 = *(device const uchar4 *)(ql + 4), lb0 = *(device const uchar4 *)(ql + 32), lb1 = *(device const uchar4 *)(ql + 36);
            const uchar4 h0 = *(device const uchar4 *)qh, h1 = *(device const uchar4 *)(qh + 4);
            const float4 q1a = float4((la0 & 0xF) | ((h0 & 3) << 4)) - 32.f, q1b = float4((la1 & 0xF) | ((h1 & 3) << 4)) - 32.f;
            const float4 q2a = float4((lb0 & 0xF) | (((h0 >> 2) & 3) << 4)) - 32.f, q2b = float4((lb1 & 0xF) | (((h1 >> 2) & 3) << 4)) - 32.f;
            const float4 q3a = float4((la0 >> 4) | (((h0 >> 4) & 3) << 4)) - 32.f, q3b = float4((la1 >> 4) | (((h1 >> 4) & 3) << 4)) - 32.f;
            const float4 q4a = float4((lb0 >> 4) | (((h0 >> 6) & 3) << 4)) - 32.f, q4b = float4((lb1 >> 4) | (((h1 >> 6) & 3) << 4)) - 32.f;
            acc[rr] += d * (sc[is] * (dot(q1a, y1a) + dot(q1b, y1b)) + sc[is + 2] * (dot(q2a, y2a) + dot(q2b, y2b)) + sc[is + 4] * (dot(q3a, y3a) + dot(q3b, y3b)) + sc[is + 6] * (dot(q4a, y4a) + dot(q4b, y4b))); }
    }
}
template <int N> static inline void rows_q8(device const uchar *w, ulong rowb, device const float *x, uint n_in, uint lane, uint nr, thread float *acc) {
    const uint nb = n_in / 32;
    for (uint b = lane; b < nb; b += 32) {
        device const float4 *xv = (device const float4 *)(x + b * 32); float4 xs[8]; for (int i = 0; i < 8; i++) xs[i] = xv[i];
        for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break;
            device const uchar *blk = w + (ulong)rr * rowb + b * 34; const float d = h2f(blk); device const char *q = (device const char *)(blk + 2); float a = 0;
            for (int i = 0; i < 8; i++) a += dot(float4(q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]), xs[i]);
            acc[rr] += d * a; }
    }
}
template <int N> static inline void rows_any(int type, device const uchar *w, ulong rowb, device const float *x, uint n_in, uint lane, uint nr, thread float *acc) {
    if (type == T_Q4_K) rows_q4k<N>(w, rowb, x, n_in, lane, nr, acc);
    else if (type == T_Q6_K) rows_q6k<N>(w, rowb, x, n_in, lane, nr, acc);
    else if (type == T_Q8_0) rows_q8<N>(w, rowb, x, n_in, lane, nr, acc);
    else if (type == T_BF16) { const uint nu = n_in / 8;
        for (uint u = lane; u < nu; u += 32) { const float4 xa = ((device const float4 *)x)[2 * u], xb = ((device const float4 *)x)[2 * u + 1];
            for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break; const ushort4 a = ((device const ushort4 *)(w + (ulong)rr * rowb))[2 * u], b = ((device const ushort4 *)(w + (ulong)rr * rowb))[2 * u + 1];
                acc[rr] += dot(as_type<float4>(uint4(a) << 16), xa) + dot(as_type<float4>(uint4(b) << 16), xb); } } }
    else { const uint nu = n_in / 4;
        for (uint u = lane; u < nu; u += 32) { const float4 xv = ((device const float4 *)x)[u];
            for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break; acc[rr] += dot(((device const float4 *)(w + (ulong)rr * rowb))[u], xv); } } }
}
#define RPS 4 // rows per simdgroup
kernel void mv2(MV_ARGS, constant int &type [[buffer(4)]]) {
    const uint r0 = (tg * nsg + sg) * RPS; if (r0 >= p.n_out) return; const uint nr = min((uint)RPS, p.n_out - r0);
    float acc[RPS] = {0, 0, 0, 0}; rows_any<RPS>(type, w + (ulong)r0 * p.rowb, p.rowb, x, p.n_in, lane, nr, acc);
    for (uint rr = 0; rr < nr; rr++) { const float v = p.scale * simd_sum(acc[rr]); if (lane == 0) y[r0 + rr] = p.acc ? y[r0 + rr] + v : v; }
}
kernel void mv2_qm(device const char *q [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant MV &p [[buffer(3)]], device const float *d [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint r0 = (tg * nsg + sg) * RPS; if (r0 >= p.n_out) return; const uint nr = min((uint)RPS, p.n_out - r0);
    const uint nb = p.n_in / 32; float acc[RPS] = {0, 0, 0, 0};
    for (uint b = lane; b < nb; b += 32) {
        device const float4 *xv = (device const float4 *)(x + b * 32); float4 xs[8]; for (int i = 0; i < 8; i++) xs[i] = xv[i];
        for (uint rr = 0; rr < nr; rr++) { const uint r = r0 + rr;
            device const char4 *qq = (device const char4 *)(q + (ulong)r * p.n_in + b * 32); float a = 0;
            for (int i = 0; i < 8; i++) a += dot(float4(qq[i]), xs[i]);
            acc[rr] += d[(ulong)r * nb + b] * a; }
    }
    for (uint rr = 0; rr < nr; rr++) { const float v = p.scale * simd_sum(acc[rr]); if (lane == 0) y[r0 + rr] = p.acc ? y[r0 + rr] + v : v; }
}
// experts v2: grid.y = expert k; rows of a threadgroup never straddle gate | up (n_ff % (8 * RPS) == 0)
kernel void ex2_gu(device const uchar *slots [[buffer(0)]], device const float *x [[buffer(1)]], device float *gu [[buffer(2)]], constant EP &e [[buffer(3)]], device const ET &t [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint k = tg.y; if (k >= t.n) return; const uint r0 = (tg.x * nsg + sg) * RPS; if (r0 >= 2 * e.n_ff) return;
    device const uchar *base = slots + t.off[k]; const bool up = r0 >= e.n_ff; const uint rr0 = up ? r0 - e.n_ff : r0;
    float acc[RPS] = {0, 0, 0, 0};
    if (up) rows_any<RPS>(e.ut, base + e.uprel + (ulong)rr0 * e.urb, e.urb, x, e.n_in, lane, RPS, acc);
    else rows_any<RPS>(e.gt, base + (ulong)rr0 * e.grb, e.grb, x, e.n_in, lane, RPS, acc);
    for (uint rr = 0; rr < RPS; rr++) { const float v = simd_sum(acc[rr]); if (lane == 0) gu[(ulong)k * 2 * e.n_ff + r0 + rr] = v; }
}
kernel void ex2_down(device const uchar *slots [[buffer(0)]], device const float *gu [[buffer(1)]], device float *y [[buffer(2)]], constant EP &e [[buffer(3)]], device const ET &t [[buffer(4)]], constant uint &n_out [[buffer(5)]],
                     uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint r0 = (tg * nsg + sg) * RPS; if (r0 >= n_out) return; float tot[RPS] = {0, 0, 0, 0};
    for (uint k = 0; k < t.n; k++) { float acc[RPS] = {0, 0, 0, 0};
        rows_any<RPS>(e.dt, slots + t.off[k] + e.drel + (ulong)r0 * e.drb, e.drb, gu + (ulong)k * 2 * e.n_ff, e.n_ff, lane, RPS, acc);
        for (int rr = 0; rr < RPS; rr++) tot[rr] += t.w[k] * acc[rr]; }
    for (uint rr = 0; rr < RPS; rr++) { const float v = simd_sum(tot[rr]); if (lane == 0) y[r0 + rr] = v; }
}
kernel void mv2_gated(MV_ARGS, device const float *gs [[buffer(4)]], constant int &type [[buffer(5)]]) {
    const uint r0 = (tg * nsg + sg) * RPS; if (r0 >= p.n_out) return; const uint nr = min((uint)RPS, p.n_out - r0);
    const float g = 1.f / (1.f + exp(-gs[0])); float acc[RPS] = {0, 0, 0, 0}; rows_any<RPS>(type, w + (ulong)r0 * p.rowb, p.rowb, x, p.n_in, lane, nr, acc);
    for (uint rr = 0; rr < nr; rr++) { const float v = g * simd_sum(acc[rr]); if (lane == 0) y[r0 + rr] += v; }
}
// ---- split-K matvecs for few rows x long rows: a threadgroup (8 simdgroups) owns RPS rows, simdgroup s takes every 8th unit
template <int N> static inline void rows_any_k(int type, device const uchar *w, ulong rowb, device const float *x, uint n_in, uint li, uint nl, uint nr, thread float *acc) {
    // li = lane + 32 * simdgroup, nl = threads in the group: same unit loops as rows_* with a stride of nl instead of 32
    if (type == T_Q4_K) { const uint nu = n_in / 64;
        for (uint u = li; u < nu; u += nl) { const uint b = u >> 2, j = u & 3;
            device const float4 *xa = (device const float4 *)(x + b * 256 + j * 64), *xb = xa + 8; float4 xs[16]; float sa = 0, sb = 0;
            for (int i = 0; i < 8; i++) { xs[i] = xa[i]; xs[8 + i] = xb[i]; sa += xs[i].x + xs[i].y + xs[i].z + xs[i].w; sb += xs[8 + i].x + xs[8 + i].y + xs[8 + i].z + xs[8 + i].w; }
            for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break;
                device const uchar *blk = w + (ulong)rr * rowb + b * 144; const float d = h2f(blk), dmin = h2f(blk + 2); device const uchar *sc = blk + 4;
                float s1, m1, s2, m2; scale_min_k4(2 * j, sc, s1, m1); scale_min_k4(2 * j + 1, sc, s2, m2);
                device const uchar4 *q = (device const uchar4 *)(blk + 16 + j * 32); float a = 0, c = 0;
                for (int i = 0; i < 8; i++) { const uchar4 v = q[i]; a += dot(lo4(v), xs[i]); c += dot(hi4(v), xs[8 + i]); }
                acc[rr] += d * (s1 * a + s2 * c) - dmin * (m1 * sa + m2 * sb); } } }
    else if (type == T_F32) { const uint nu = n_in / 4;
        for (uint u = li; u < nu; u += nl) { const float4 xv = ((device const float4 *)x)[u];
            for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break; acc[rr] += dot(((device const float4 *)(w + (ulong)rr * rowb))[u], xv); } } }
    else { const uint nu = type == T_Q4_K ? n_in / 64 : n_in / 32; // others: generic units
        for (uint u = li; u < nu; u += nl) for (int rr = 0; rr < N; rr++) { if ((uint)rr >= nr) break;
            device const uchar *row = w + (ulong)rr * rowb;
            acc[rr] += type == T_Q6_K ? unit_q6k(row, x, u) : type == T_Q8_0 ? unit_q8(row, x, u) : unit_bf16(row, x, u); } }
}
static inline void k_reduce(thread float *acc, uint nr, uint lane, uint sg, uint nsg, threadgroup float (*red)[8], float scale, device float *y, uint r0, uint accm) {
    for (uint rr = 0; rr < nr; rr++) { const float v = simd_sum(acc[rr]); if (lane == 0) red[rr][sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nr) { float a = 0; for (uint s = 0; s < nsg; s++) a += red[lane][s]; a *= scale; y[r0 + lane] = accm ? y[r0 + lane] + a : a; }
}
kernel void mvk(MV_ARGS, constant int &type [[buffer(4)]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[RPS][8]; const uint r0 = tg * RPS; if (r0 >= p.n_out) return; const uint nr = min((uint)RPS, p.n_out - r0);
    float acc[RPS] = {0, 0, 0, 0}; rows_any_k<RPS>(type, w + (ulong)r0 * p.rowb, p.rowb, x, p.n_in, tid, nt, nr, acc);
    k_reduce(acc, nr, lane, sg, nsg, red, p.scale, y, r0, p.acc);
}
kernel void mvk_qm(device const char *q [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]], constant MV &p [[buffer(3)]], device const float *d [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]], uint tid [[thread_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
    threadgroup float red[RPS][8]; const uint r0 = tg * RPS; if (r0 >= p.n_out) return; const uint nr = min((uint)RPS, p.n_out - r0);
    const uint nb = p.n_in / 32; float acc[RPS] = {0, 0, 0, 0};
    for (uint b = tid; b < nb; b += nt) {
        device const float4 *xv = (device const float4 *)(x + b * 32); float4 xs[8]; for (int i = 0; i < 8; i++) xs[i] = xv[i];
        for (uint rr = 0; rr < nr; rr++) { const uint r = r0 + rr; device const char4 *qq = (device const char4 *)(q + (ulong)r * p.n_in + b * 32); float a = 0;
            for (int i = 0; i < 8; i++) a += dot(float4(qq[i]), xs[i]); acc[rr] += d[(ulong)r * nb + b] * a; }
    }
    k_reduce(acc, nr, lane, sg, nsg, red, p.scale, y, r0, p.acc);
}

// delta rule v2: one simdgroup per state row (lanes own 4 columns each, coalesced); raw o -> O; then ln_norm per head
kernel void ln_delta2(device const float *x [[buffer(0)]], device float *st [[buffer(1)]], device const float *ba [[buffer(2)]], device const float *dtb [[buffer(3)]], device const float *ssa [[buffer(4)]],
                      device float *o [[buffer(5)]], constant LP &p [[buffer(6)]],
                      uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint S = p.S, per = S / nsg, h = tg / per, i = (tg % per) * nsg + sg, kh = h % p.G; // row i of head h
    device const float4 *q4 = (device const float4 *)(x + kh * S), *k4 = (device const float4 *)(x + p.G * S + kh * S);
    const float vi = x[2 * p.G * S + h * S + i];
    const float beta = 1.f / (1.f + exp(-ba[h])); const float a = ba[p.HV + h] + dtb[h];
    const float dec = exp((a > 20.f ? a : log(1.f + exp(a))) * ssa[h]);
    device float4 *row = (device float4 *)(st + (ulong)h * S * S + (ulong)i * S);
    float4 r = row[lane] * dec; const float4 kk = k4[lane];
    const float ak = simd_sum(dot(r, kk)); const float d = (vi - ak) * beta;
    r += kk * d; row[lane] = r;
    const float ao = simd_sum(dot(r, q4[lane])); if (lane == 0) o[h * S + i] = ao;
}
kernel void ln_norm(device float *o [[buffer(0)]], device const float *z [[buffer(1)]], device const float *nw [[buffer(2)]], constant LP &p [[buffer(3)]],
                    uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8]; const uint S = p.S; const float v = o[h * S + i];
    float s2 = simd_sum(v * v); if (lane == 0) part[sg] = s2; threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0; for (uint s = 0; s < S / 32; s++) t += part[s];
    o[h * S + i] = v * (1.f / sqrt(t / S + p.eps)) * nw[i] / (1.f + exp(-z[h * S + i]));
}
// experts down v3: grid.y = expert k -> D[k][n_out] (unweighted); ex_sum adds them with the routing weights
kernel void ex3_down(device const uchar *slots [[buffer(0)]], device const float *gu [[buffer(1)]], device float *dk [[buffer(2)]], constant EP &e [[buffer(3)]], device const ET &t [[buffer(4)]], constant uint &n_out [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint nsg [[simdgroups_per_threadgroup]]) {
    const uint k = tg.y; if (k >= t.n) return; const uint r0 = (tg.x * nsg + sg) * RPS; if (r0 >= n_out) return; float acc[RPS] = {0, 0, 0, 0};
    rows_any<RPS>(e.dt, slots + t.off[k] + e.drel + (ulong)r0 * e.drb, e.drb, gu + (ulong)k * 2 * e.n_ff, e.n_ff, lane, RPS, acc);
    for (uint rr = 0; rr < RPS; rr++) { const float v = simd_sum(acc[rr]); if (lane == 0) dk[(ulong)k * n_out + r0 + rr] = v; }
}
kernel void ex_sum(device const float *dk [[buffer(0)]], device float *y [[buffer(1)]], device const ET &t [[buffer(2)]], constant uint &n_out [[buffer(3)]], uint r [[thread_position_in_grid]]) {
    float s = 0; for (uint k = 0; k < t.n; k++) s += t.w[k] * dk[(ulong)k * n_out + r]; y[r] = s;
}
