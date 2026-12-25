// g3 (2026-12-24): expert matmuls of the batched prompt-reading path. mm kernel adapted from ggml-metal kernel_mul_mm (MIT, llama.cpp).
// Same kernels as tests/b1224/pf.metal (reviewed 12-24) plus an output row stride, so gate and up can be two separate matrices
// writing into one [pair][gate n_ff | up n_ff] buffer.
#include <metal_stdlib>
using namespace metal;
#define FOR_UNROLL _Pragma("clang loop unroll(full)") for
struct block_q4_K { uchar scales_d[4]; uchar scales[12]; uchar qs[128]; };
struct block_q6_K { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };
static inline uchar2 sc2(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}
static inline void deq4(device const uchar *xb, short il, thread half4x4 &reg) {
    device const half *hd = (device const half *)xb; device const uchar *scales = xb + 4, *q = xb + 16;
    short is = (il/4) * 2; q = q + (il/4) * 32 + 16 * (il&1); il = il & 3;
    const uchar2 sc = sc2(is, il/2, scales);
    const float d = il < 2 ? hd[0] : hd[0] / 16.h, dl = d * sc[0], ml = float(hd[1]) * sc[1]; const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) reg[i/4][i%4] = dl * (q[i] & mask) - ml;
}
static inline void deq6(device const uchar *xb, short il, thread half4x4 &reg) {
    const float d_all = *(device const half *)(xb + 208); device const uchar *ql = xb, *qh = xb + 128; device const char *scales = (device const char *)(xb + 192);
    ql += 64*(il/8) + 32*((il/2)&1) + 16*(il&1); qh += 32*(il/8) + 16*(il&1);
    const float dl = d_all * scales[(il%2) + 2 * (il/2)]; il = (il/2) & 3;
    const short shh = 2 * il, shl = il > 1 ? 4 : 0;
    for (int i = 0; i < 16; ++i) reg[i/4][i%4] = dl * (float(((ql[i] >> shl) & 0xF) | (((qh[i] >> shh) & 3) << 4)) - 32.f);
}
struct MM { uint n_in, n_out, n1, stride; ulong rowb; uint blk; uint gather; }; // dst[r1 * stride + r0] = row r0 . x[r1]; x row = gather ? map[r1] : r1; n_out % 64 == 0, n_in % 256 == 0
template <int TYPE> static inline void mm_body(device const uchar *w, device const half *xx, device float *dst, constant MM &a, device const int *map,
        threadgroup char *shmem, uint2 tg, ushort tiitg, ushort sgitg) {
    threadgroup half *sa = (threadgroup half *)shmem; threadgroup half *sb = (threadgroup half *)(shmem + 4096);
    constexpr int NR0 = 64, NR1 = 32, NK = 32, NL0 = NK/16, NL1 = NK/8; const short nl = 16;
    const int r0 = tg.y*NR0, r1 = tg.x*NR1; const short nr1 = min(int(a.n1) - r1, NR1);
    const short lr0 = tiitg/NL0, lr1 = min(short(tiitg/NL1), short(nr1 - 1)), il0 = tiitg % NL0; short il = il0;
    device const uchar *x = w + a.rowb*(r0 + lr0);
    const short iy = 8*(tiitg % NL1); const uint yr = a.gather ? uint(map[r1 + lr1]) : uint(r1 + lr1);
    device const half *y = xx + (ulong)yr * a.n_in + iy;
    simdgroup_half8x8 ma[4], mb[2]; simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int loop_k = 0; loop_k < int(a.n_in); loop_k += NK) {
        half4x4 t; if (TYPE == 12) deq4(x, il, t); else deq6(x, il, t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < 16; i++) { const short sx = 2*il0 + i/8, sy = (tiitg/NL0)/8, lx = (tiitg/NL0)%8, ly = i%8, ib = 8*sx + sy; *(sa + 64*ib + 8*ly + lx) = t[i/4][i%4]; }
        { const short sx = tiitg%NL1, sy = (tiitg/NL1)/8, ly = (tiitg/NL1)%8, ib = 4*sx + sy; *(threadgroup half2x4 *)(sb + 64*ib + 8*ly) = *((device const half2x4 *)y); }
        il = (il + 2 < nl) ? il + 2 : il % 2; x = (il < 2) ? x + a.blk : x; y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + 4*64*(sgitg%2), *lsmb = sb + 2*64*(sgitg/2);
        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none); FOR_UNROLL (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none); FOR_UNROLL (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none); FOR_UNROLL (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64; lsmb += 4*64; }
    }
    if (nr1 == NR1) {
        device float *C = dst + (r0 + 32*(sgitg & 1)) + (ulong)(r1 + 16*(sgitg >> 1)) * a.stride;
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], C + 8*(i%4) + 8*a.stride*(i/4), a.stride, 0, false);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *ts = (threadgroup float *)shmem, *my = ts + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;
        for (short i = 0; i < 8; i++) simdgroup_store(mc[i], my + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tiitg / 16; j < nr1; j += 8) { const int c = (tiitg % 16) * 4; *(device float4 *)(dst + r0 + c + (ulong)(r1 + j)*a.stride) = *(threadgroup float4 *)(ts + j*NR0 + c); }
    }
}
#define MMARGS device const uchar *w [[buffer(0)]], device const half *x [[buffer(1)]], device float *dst [[buffer(2)]], constant MM &a [[buffer(3)]], device const int *map [[buffer(4)]], \
    threadgroup char *shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]
kernel void mm_q4k(MMARGS) { mm_body<12>(w, x, dst, a, map, shmem, tg, ti, sg); }
kernel void mm_q6k(MMARGS) { mm_body<14>(w, x, dst, a, map, shmem, tg, ti, sg); }
// GU[p] = [gate n_ff | up n_ff] -> A[p][f] = silu(g) * u (half, input of the down matmul)
kernel void act(device const float *gu [[buffer(0)]], device half *o [[buffer(1)]], constant uint &nff [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const uint p = i / nff, f = i % nff; const float g = gu[(ulong)p * 2 * nff + f], u = gu[(ulong)p * 2 * nff + nff + f]; o[i] = half(g / (1.f + exp(-g)) * u); }
// y[t][e] = sum over the token's pairs of w * D[pair][e]; pt[t*8+k] = pair index or -1
kernel void gather(device const float *D [[buffer(0)]], device const int *pt [[buffer(1)]], device const float *pw [[buffer(2)]], device float *y [[buffer(3)]], constant uint2 &a [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    const uint E = a.x, K = a.y, t = i / E, e = i % E; float s = 0; for (uint k = 0; k < K; k++) { const int p = pt[t * K + k]; if (p >= 0) s += pw[t * K + k] * D[(ulong)p * E + e]; } y[i] = s; }
