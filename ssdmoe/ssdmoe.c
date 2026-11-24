// ssdmoe.c — minimal SSD-streaming MoE inference engine (qwen3moe GGUF, Q4_K/Q6_K/F32) for Apple Silicon.
//
// Design (ideas taken from InferSSD, code written from scratch):
//  * Dense weights (attention, norms, router, embeddings, output) stay in a read-only mmap: clean,
//    file-backed pages that macOS can drop under pressure without ever writing them to swap.
//    Nothing is repacked or copied.
//  * Routed experts (~95% of the file) are NEVER mmapped. They are read on demand with pread() on
//    fds opened with F_NOCACHE into a fixed-size slot cache (LRU). The cache size is decided once at
//    startup from the memory that is actually available, so the process footprint has a hard ceiling.
//  * Prompt tokens are processed in batches layer by layer so every needed expert is read once per
//    batch, not once per token. Decode speculatively prefetches the next layer's experts.
//  * A separate guardian process watches the engine's footprint, swap growth, free space on the swap
//    volume and kernel memory pressure, and SIGKILLs the engine before the machine gets into trouble.
//
// Build: clang -O3 -mcpu=apple-m2 -o ssdmoe ssdmoe.c
#define _DARWIN_C_SOURCE
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

// ---------------------------------------------------------------- utils
static void logi(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[ssdmoe] "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
}
static void die(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "[ssdmoe] FATAL: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
    printf("X fatal\n"); fflush(stdout);
    exit(2);
}
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *xmalloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, n ? n : 64)) die("out of memory (%zu bytes)", n); return p; }
static inline float h2f(const uint8_t *p) { __fp16 h; memcpy(&h, p, 2); return (float)h; }

// ---------------------------------------------------------------- system probes (shared by guardian)
static long long swap_used_mb(void) {
    struct xsw_usage u; size_t sz = sizeof u;
    if (sysctlbyname("vm.swapusage", &u, &sz, NULL, 0)) return 0;
    return (long long)(u.xsu_used >> 20);
}
static int pressure_level(void) { // 1 normal, 2 warn, 4 critical
    int v = 0; size_t sz = sizeof v;
    sysctlbyname("kern.memorystatus_vm_pressure_level", &v, &sz, NULL, 0);
    return v;
}
static long long vm_free_mb(void) { // free space on the volume that holds swap files
    struct statfs s;
    if (statfs("/System/Volumes/VM", &s) != 0 && statfs("/", &s) != 0) return 1 << 30;
    return (long long)((uint64_t)s.f_bavail * s.f_bsize >> 20);
}
static long long footprint_mb(pid_t p) {
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(p, RUSAGE_INFO_V4, (rusage_info_t *)&ri)) return -1;
    return (long long)(ri.ri_phys_footprint >> 20);
}
static long long avail_mb(void) { // memory obtainable without swapping: free + file cache + purgeable
    vm_statistics64_data_t vs; mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &c) != KERN_SUCCESS) return 0;
    uint64_t pages = (uint64_t)vs.free_count + vs.speculative_count + vs.purgeable_count + vs.external_page_count;
    return (long long)((pages * vm_page_size) >> 20);
}

// ---------------------------------------------------------------- guardian
typedef struct {
    long long max_footprint_mb;   // engine phys_footprint ceiling
    long long max_swap_growth_mb; // swap growth within the last 10 min (v24b)
    long long min_vm_free_mb;     // free space on the swap volume
    int crit_ms;                  // continuous "critical" pressure tolerated
    long long swap0_mb;
    char log_path[1024];
} Guard;
static Guard G;

static void guard_log(const char *path, const char *msg) {
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) { (void)!write(fd, msg, strlen(msg)); close(fd); }
    (void)!write(2, msg, strlen(msg));
}
// v24b (2026-11-13): swap growth is measured over the last 10 minutes (current swap minus the lowest swap seen in that
// window), not since engine start. Same 1024 MB limit; a fast burst is still caught, but swap that other apps add slowly
// over a long session no longer adds up to a kill (18:19 kill: +1025 MB over ~1 h, pressure normal).
enum { SWW = 60 };                       // 60 samples x 10 s = 10 min; static, so the guardian still never allocates
static long long g_swh[SWW]; static int g_swn = 0, g_swi = 0; static double g_swt = 0;
static long long swap_base_mb(long long sw, long long start) {
    double t = now_s(); int i; long long m = sw;
    if (g_swn == 0) { g_swh[0] = start; g_swn = 1; g_swi = 1 % SWW; g_swt = t; }
    if (t - g_swt >= 10.0) { g_swh[g_swi] = sw; g_swi = (g_swi + 1) % SWW; if (g_swn < SWW) g_swn++; g_swt = t; }
    for (i = 0; i < g_swn; i++) if (g_swh[i] < m) m = g_swh[i];
    return m;
}
static int guard_violation(pid_t pid, const Guard *g, char *why, size_t n, double frac, int *crit_ms_acc, int step_ms) {
    long long sw_now = swap_used_mb();
    long long fp = footprint_mb(pid), sw = sw_now - swap_base_mb(sw_now, g->swap0_mb), vf = vm_free_mb();
    int pl = pressure_level();
    if (pl >= 4) *crit_ms_acc += step_ms; else *crit_ms_acc = 0;
    double ffrac = frac < 1.0 ? 0.95 : 1.0; // the cache alone is ~75% of the footprint limit, so the soft stop only fires near the hard limit
    if (fp > g->max_footprint_mb * ffrac) { snprintf(why, n, "engine footprint %lld MB > limit %lld MB", fp, (long long)(g->max_footprint_mb * ffrac)); return 1; }
    if (sw > g->max_swap_growth_mb * frac) { snprintf(why, n, "swap grew %lld MB in 10 min > limit %lld MB", sw, (long long)(g->max_swap_growth_mb * frac)); return 1; }
    if (vf < g->min_vm_free_mb / frac) { snprintf(why, n, "swap disk free %lld MB < %lld MB", vf, (long long)(g->min_vm_free_mb / frac)); return 1; }
    if (*crit_ms_acc >= g->crit_ms * frac) { snprintf(why, n, "memory pressure CRITICAL for %d ms", *crit_ms_acc); return 1; }
    return 0;
}
static void guardian_main(pid_t parent) {
    // Tiny, single-threaded, never allocates. Its pages are touched every 100 ms so they stay resident.
    signal(SIGPIPE, SIG_IGN);
    setpriority(PRIO_PROCESS, 0, -5); // best effort (fails without root, harmless)
    int crit = 0; char why[256], msg[512];
    for (;;) {
        usleep(100000);
        if (getppid() != parent || kill(parent, 0) != 0) _exit(0);
        if (guard_violation(parent, &G, why, sizeof why, 1.0, &crit, 100)) {
            kill(parent, SIGKILL);
            time_t t = time(NULL); char ts[64]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
            snprintf(msg, sizeof msg, "%s GUARD KILLED ssdmoe pid %d: %s (footprint %lld MB, swap used %lld MB, swap-disk free %lld MB, pressure %d)\n",
                     ts, parent, why, footprint_mb(parent), swap_used_mb(), vm_free_mb(), pressure_level());
            guard_log(G.log_path, msg);
            _exit(0);
        }
    }
}

// ---------------------------------------------------------------- GGUF
enum { T_F32 = 0, T_F16 = 1, T_Q5_1 = 7, T_Q8_0 = 8, T_Q2_K = 10, T_IQ4_NL = 20, T_IQ3_S = 21, T_MXFP4 = 39, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };
typedef struct { char name[96]; int type, nd; uint64_t ne[4]; uint64_t off; } Tensor;
static const char *g_path_model; static int g_fd; static uint8_t *g_map; static size_t g_size; static uint64_t g_data;
static Tensor *g_t; static int g_nt;
static const uint8_t *g_cur;

// bounds-checked header reads: a truncated or crafted GGUF must die cleanly, never read/write out of range
static void need(uint64_t n) { if (n > (uint64_t)(g_map + g_size - g_cur)) die("corrupt GGUF header (read past end of file)"); }
static uint32_t rd32(void) { need(4); uint32_t v; memcpy(&v, g_cur, 4); g_cur += 4; return v; }
static uint64_t rd64(void) { need(8); uint64_t v; memcpy(&v, g_cur, 8); g_cur += 8; return v; }
static void rdstr(const char **s, uint64_t *n) { *n = rd64(); need(*n); *s = (const char *)g_cur; g_cur += *n; }
static size_t gguf_scalar_size(uint32_t t) {
    switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4; case 10: case 11: case 12: return 8; }
    return 0;
}
typedef struct { double num; int has; } KV;
#define MAXKV 256
static const char *kv_names[MAXKV]; static KV kv_vals[MAXKV]; static int n_kv_want;
static void want(const char *k) { if (n_kv_want >= MAXKV) die("too many GGUF keys"); kv_names[n_kv_want++] = k; }
static double kv_get(const char *k, double def) {
    for (int i = 0; i < n_kv_want; i++) if (!strcmp(kv_names[i], k) && kv_vals[i].has) return kv_vals[i].num;
    return def;
}
static void skip_value(uint32_t t, double *num, int *has) {
    *has = 0;
    if (t == 8) { const char *s; uint64_t n; rdstr(&s, &n); return; }
    if (t == 9) {
        uint32_t at = rd32(); uint64_t n = rd64();
        if (at == 8) { for (uint64_t i = 0; i < n; i++) { const char *s; uint64_t l; rdstr(&s, &l); } }
        else { size_t es = gguf_scalar_size(at); if (!es) die("corrupt GGUF header (bad array type %u)", at);
               if (n > UINT64_MAX / es) die("corrupt GGUF header (array too large)"); need(es * n); g_cur += es * n; }
        return;
    }
    size_t sz = gguf_scalar_size(t); if (!sz) die("corrupt GGUF header (bad value type %u)", t);
    need(sz); const uint8_t *p = g_cur; g_cur += sz; *has = 1;
    switch (t) {
        case 0: *num = *(uint8_t *)p; break; case 1: *num = *(int8_t *)p; break;
        case 2: { uint16_t v; memcpy(&v, p, 2); *num = v; } break; case 3: { int16_t v; memcpy(&v, p, 2); *num = v; } break;
        case 4: { uint32_t v; memcpy(&v, p, 4); *num = v; } break; case 5: { int32_t v; memcpy(&v, p, 4); *num = v; } break;
        case 6: { float v; memcpy(&v, p, 4); *num = v; } break; case 7: *num = *p; break;
        case 10: { uint64_t v; memcpy(&v, p, 8); *num = (double)v; } break; case 11: { int64_t v; memcpy(&v, p, 8); *num = (double)v; } break;
        case 12: { double v; memcpy(&v, p, 8); *num = v; } break;
    }
}
static size_t row_bytes(int type, uint64_t n) {
    switch (type) {
        case T_F32: return n * 4; case T_F16: return n * 2;
        case T_Q4_K: return n / 256 * 144; case T_Q6_K: return n / 256 * 210;
        case T_Q5_K: return n / 256 * 176; case T_Q3_K: return n / 256 * 110; case T_Q8_0: return n / 32 * 34; case T_Q5_1: return n / 32 * 24; case T_Q2_K: return n / 256 * 84; case T_IQ3_S: return n / 256 * 110; case T_MXFP4: return n / 32 * 17; case T_IQ4_NL: return n / 32 * 18;
    }
    die("unsupported tensor type %d", type); return 0;
}
static uint64_t tensor_bytes_opt(const Tensor *t) {
    switch (t->type) { case T_F32: case T_F16: case T_Q4_K: case T_Q6_K: case T_Q5_K: case T_Q3_K: case T_Q8_0: case T_Q5_1: case T_Q2_K: case T_IQ3_S: case T_MXFP4: case T_IQ4_NL: break; default: return 0; }
    uint64_t rows = 1;
    for (int d = 1; d < t->nd; d++) { if (rows > UINT64_MAX / t->ne[d]) return UINT64_MAX; rows *= t->ne[d]; }
    uint64_t rb = row_bytes(t->type, t->ne[0]);
    return rb && rows > UINT64_MAX / rb ? UINT64_MAX : rows * rb;
}
static void gguf_open(const char *path) {
    g_fd = open(path, O_RDONLY);
    if (g_fd < 0) die("cannot open %s: %s", path, strerror(errno));
    struct stat st; fstat(g_fd, &st); g_size = st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_SHARED, g_fd, 0);
    if (g_map == MAP_FAILED) die("mmap failed: %s", strerror(errno));
    madvise(g_map, g_size, MADV_RANDOM); // no big readahead clusters; we prefetch dense ranges explicitly
    g_cur = g_map;
    if (g_size < 24 || memcmp(g_cur, "GGUF", 4)) die("not a GGUF file");
    g_cur += 4; uint32_t ver = rd32(); (void)ver;
    uint64_t nt = rd64(), nkv = rd64();
    for (uint64_t i = 0; i < nkv; i++) {
        const char *k; uint64_t kl; rdstr(&k, &kl);
        uint32_t t = rd32(); double num = 0; int has = 0;
        skip_value(t, &num, &has);
        for (int j = 0; j < n_kv_want; j++)
            if (strlen(kv_names[j]) == kl && !memcmp(kv_names[j], k, kl)) { kv_vals[j].num = num; kv_vals[j].has = has; }
    }
    if (nt == 0 || nt > 1000000 || nt > g_size / 24) die("corrupt GGUF header (tensor count %llu)", (unsigned long long)nt);
    g_nt = (int)nt; g_t = calloc(nt, sizeof(Tensor)); if (!g_t) die("out of memory");
    for (uint64_t i = 0; i < nt; i++) {
        const char *s; uint64_t l; rdstr(&s, &l);
        if (l >= sizeof g_t[i].name) die("tensor name too long");
        memcpy(g_t[i].name, s, l);
        uint32_t nd = rd32();
        if (nd < 1 || nd > 4) die("corrupt GGUF: tensor %s has %u dims", g_t[i].name, nd);
        g_t[i].nd = (int)nd;
        for (int d = 0; d < g_t[i].nd; d++) { g_t[i].ne[d] = rd64(); if (!g_t[i].ne[d] || g_t[i].ne[d] > (1ull << 40)) die("corrupt GGUF: tensor %s bad shape", g_t[i].name); }
        g_t[i].type = rd32(); g_t[i].off = rd64();
    }
    uint64_t align = (uint64_t)kv_get("general.alignment", 32);
    if (align == 0 || align > 65536) die("corrupt GGUF: alignment %llu", (unsigned long long)align);
    uint64_t pos = g_cur - g_map;
    g_data = (pos + align - 1) / align * align;
    for (int i = 0; i < g_nt; i++) { // every tensor we can size must lie inside the file
        uint64_t b = tensor_bytes_opt(&g_t[i]);
        if (b && (g_t[i].off > g_size || g_data > g_size - g_t[i].off || b > g_size - g_data - g_t[i].off))
            die("corrupt or truncated GGUF: tensor %s is outside the file", g_t[i].name);
    }
}
static Tensor *tensor_opt(const char *name) {
    for (int i = 0; i < g_nt; i++) if (!strcmp(g_t[i].name, name)) return &g_t[i];
    return NULL;
}
static Tensor *tensor(const char *name) {
    for (int i = 0; i < g_nt; i++) if (!strcmp(g_t[i].name, name)) return &g_t[i];
    die("tensor %s not found", name); return NULL;
}
static uint64_t tensor_bytes(const Tensor *t) {
    uint64_t rows = 1; for (int d = 1; d < t->nd; d++) rows *= t->ne[d];
    return rows * row_bytes(t->type, t->ne[0]);
}

// ---------------------------------------------------------------- quantized dot products
typedef struct { int8_t *q; float *d; int32_t *s; int n; } Q8; // activations, blocks of 32
static void q8_alloc(Q8 *a, int n) { a->n = n; a->q = xmalloc(n); a->d = xmalloc(n / 32 * 4); a->s = xmalloc(n / 32 * 4); }
static void q8_quant(Q8 *a, const float *x) {
    for (int b = 0; b < a->n / 32; b++) {
        const float *xb = x + b * 32; float amax = 0;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(xb[i]));
        float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f; int s = 0;
        for (int i = 0; i < 32; i++) { int v = (int)lrintf(xb[i] * id); a->q[b * 32 + i] = (int8_t)v; s += v; }
        a->d[b] = d; a->s[b] = s;
    }
}
static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
static float dot_q4k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; const uint8x16_t m4 = vdupq_n_u8(0xF); float sum = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144; const float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t *sc = blk + 4, *q = blk + 16;
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; const int32_t *xs = x->s + b * 8;
        float acc = 0, accm = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2; scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
            uint8x16_t q0 = vld1q_u8(q + 32 * j), q1 = vld1q_u8(q + 32 * j + 16);
            int8x16_t l0 = vreinterpretq_s8_u8(vandq_u8(q0, m4)), l1 = vreinterpretq_s8_u8(vandq_u8(q1, m4));
            int8x16_t h0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), h1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8_t *xa = xq + 64 * j, *xb = xa + 32;
            int32x4_t va = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xa)), l1, vld1q_s8(xa + 16));
            int32x4_t vb = vdotq_s32(vdotq_s32(vdupq_n_s32(0), h0, vld1q_s8(xb)), h1, vld1q_s8(xb + 16));
            acc += s1 * xd[2 * j] * (float)vaddvq_s32(va) + s2 * xd[2 * j + 1] * (float)vaddvq_s32(vb);
            accm += m1 * xd[2 * j] * (float)xs[2 * j] + m2 * xd[2 * j + 1] * (float)xs[2 * j + 1];
        }
        sum += d * acc - dmin * accm;
    }
    return sum;
}
static float dot_q6k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; float sum = 0;
    const uint8x16_t m4 = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3); const int8x16_t m32 = vdupq_n_s8(32);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 210, *ql = blk, *qh = blk + 128; const int8_t *sc = (const int8_t *)(blk + 192);
        const float d = h2f(blk + 208); const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8;
        float acc = 0;
        for (int n = 0; n < 2; n++) {
            const uint8_t *l = ql + 64 * n, *h = qh + 32 * n; const int8_t *s = sc + 8 * n, *xx = xq + 128 * n; const float *dd = xd + 4 * n;
            uint8x16_t L0 = vld1q_u8(l), L1 = vld1q_u8(l + 16), L2 = vld1q_u8(l + 32), L3 = vld1q_u8(l + 48);
            uint8x16_t H0 = vld1q_u8(h), H1 = vld1q_u8(h + 16);
            uint8x16_t u[8];
            u[0] = vorrq_u8(vandq_u8(L0, m4), vshlq_n_u8(vandq_u8(H0, m3), 4));
            u[1] = vorrq_u8(vandq_u8(L1, m4), vshlq_n_u8(vandq_u8(H1, m3), 4));
            u[2] = vorrq_u8(vandq_u8(L2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H0, 2), m3), 4));
            u[3] = vorrq_u8(vandq_u8(L3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H1, 2), m3), 4));
            u[4] = vorrq_u8(vshrq_n_u8(L0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H0, 4), m3), 4));
            u[5] = vorrq_u8(vshrq_n_u8(L1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H1, 4), m3), 4));
            u[6] = vorrq_u8(vshrq_n_u8(L2, 4), vshlq_n_u8(vshrq_n_u8(H0, 6), 4));
            u[7] = vorrq_u8(vshrq_n_u8(L3, 4), vshlq_n_u8(vshrq_n_u8(H1, 6), 4));
            for (int k = 0; k < 8; k++) {
                int8x16_t v = vsubq_s8(vreinterpretq_s8_u8(u[k]), m32);
                int is = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v, vld1q_s8(xx + 16 * k)));
                acc += s[k] * dd[k / 2] * (float)is;
            }
        }
        sum += d * acc;
    }
    return sum;
}
static float dot_q5k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; const uint8x16_t m4 = vdupq_n_u8(0xF), b16 = vdupq_n_u8(16); float sum = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 176; const float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; const int32_t *xs = x->s + b * 8;
        const uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
        float acc = 0, accm = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t s1, m1, s2, m2; scale_min_k4(2 * j, sc, &s1, &m1); scale_min_k4(2 * j + 1, sc, &s2, &m2);
            const uint8x16_t u1 = vdupq_n_u8((uint8_t)(1 << (2 * j))), u2 = vdupq_n_u8((uint8_t)(2 << (2 * j)));
            uint8x16_t q0 = vld1q_u8(ql + 32 * j), q1 = vld1q_u8(ql + 32 * j + 16);
            int8x16_t l0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m4), vandq_u8(vtstq_u8(h0, u1), b16)));
            int8x16_t l1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m4), vandq_u8(vtstq_u8(h1, u1), b16)));
            int8x16_t g0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(h0, u2), b16)));
            int8x16_t g1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(h1, u2), b16)));
            const int8_t *xa = xq + 64 * j, *xb = xa + 32;
            int32x4_t va = vdotq_s32(vdotq_s32(vdupq_n_s32(0), l0, vld1q_s8(xa)), l1, vld1q_s8(xa + 16));
            int32x4_t vb = vdotq_s32(vdotq_s32(vdupq_n_s32(0), g0, vld1q_s8(xb)), g1, vld1q_s8(xb + 16));
            acc += s1 * xd[2 * j] * (float)vaddvq_s32(va) + s2 * xd[2 * j + 1] * (float)vaddvq_s32(vb);
            accm += m1 * xd[2 * j] * (float)xs[2 * j] + m2 * xd[2 * j + 1] * (float)xs[2 * j + 1];
        }
        sum += d * acc - dmin * accm;
    }
    return sum;
}
static float dot_q8_0(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 32; float sum = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 34; const int8_t *q = (const int8_t *)(blk + 2), *xq = x->q + b * 32;
        int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), vld1q_s8(xq)), vld1q_s8(q + 16), vld1q_s8(xq + 16));
        sum += h2f(blk) * x->d[b] * (float)vaddvq_s32(v);
    }
    return sum;
}

// Q5_1 block (24 B / 32 values): d(f16) m(f16) qh[4] qs[16]; x = d*q + m, q = nibble | high bit << 4
static uint8_t q51_tbl[256][8];
static void q51_init(void) { for (int b = 0; b < 256; b++) for (int i = 0; i < 8; i++) q51_tbl[b][i] = ((b >> i) & 1) << 4; }
static float dot_q5_1(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 32; float sum = 0; const uint8x16_t m4 = vdupq_n_u8(0xF);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 24; const float d = h2f(blk), m = h2f(blk + 2);
        uint8_t hb[32]; for (int i = 0; i < 4; i++) memcpy(hb + 8 * i, q51_tbl[blk[4 + i]], 8);
        const uint8x16_t qs = vld1q_u8(blk + 8);
        int8x16_t lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), vld1q_u8(hb)));
        int8x16_t hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), vld1q_u8(hb + 16)));
        const int8_t *xq = x->q + b * 32;
        int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xq)), hi, vld1q_s8(xq + 16));
        sum += x->d[b] * (d * (float)vaddvq_s32(v) + m * (float)x->s[b]);
    }
    return sum;
}
static void deq_q5_1(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 32; b++) {
        const uint8_t *blk = row + b * 24; const float d = h2f(blk), m = h2f(blk + 2); uint32_t qh; memcpy(&qh, blk + 4, 4); const uint8_t *qs = blk + 8;
        for (int j = 0; j < 16; j++) {
            y[j] = d * (float)((qs[j] & 0xF) | (((qh >> j) & 1) << 4)) + m;
            y[j + 16] = d * (float)((qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4)) + m;
        }
        y += 32;
    }
}
// Q2_K block (84 B / 256): scales[16] (lo 4 bits scale, hi 4 bits min) qs[64] d dmin; x = d*sc*q - dmin*m
static float dot_q2k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; float sum = 0; const uint8x16_t m3 = vdupq_n_u8(3);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 84, *sc = blk; const float d = h2f(blk + 80), dmin = h2f(blk + 82);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; float acc = 0, accm = 0;
        for (int n = 0; n < 2; n++) {
            const uint8x16_t Q0 = vld1q_u8(blk + 16 + 32 * n), Q1 = vld1q_u8(blk + 16 + 32 * n + 16);
            for (int j = 0; j < 4; j++) {
                uint8x16_t a0, a1;
                switch (j) {
                    case 0: a0 = Q0; a1 = Q1; break;
                    case 1: a0 = vshrq_n_u8(Q0, 2); a1 = vshrq_n_u8(Q1, 2); break;
                    case 2: a0 = vshrq_n_u8(Q0, 4); a1 = vshrq_n_u8(Q1, 4); break;
                    default: a0 = vshrq_n_u8(Q0, 6); a1 = vshrq_n_u8(Q1, 6); break;
                }
                const int c = 4 * n + j; const int8_t *xx = xq + 32 * c; const int8x16_t x0 = vld1q_s8(xx), x1 = vld1q_s8(xx + 16);
                int s0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a0, m3)), x0));
                int s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(a1, m3)), x1));
                const uint8_t c0 = sc[2 * c], c1 = sc[2 * c + 1];
                acc += xd[c] * (float)((c0 & 0xF) * s0 + (c1 & 0xF) * s1);
                accm += xd[c] * (float)((c0 >> 4) * vaddlvq_s8(x0) + (c1 >> 4) * vaddlvq_s8(x1));
            }
        }
        sum += d * acc - dmin * accm;
    }
    return sum;
}
static void deq_q2k(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 84, *q = blk + 16; const float d = h2f(blk + 80), mn = h2f(blk + 82); int is = 0;
        for (int nn = 0; nn < 256; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blk[is++]; float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l] >> shift) & 3) - ml;
                sc = blk[is++]; dl = d * (sc & 0xF); ml = mn * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}
// IQ3_S block (110 B / 256): d qs[64] qh[8] signs[32] scales[4]; 8 chunks of 32, grid lookups of 4 values + sign bits
#include "iq3s_grid.h"
static uint8_t sgn_tbl[256][8];
static void sgn_init(void) { for (int b = 0; b < 256; b++) for (int i = 0; i < 8; i++) sgn_tbl[b][i] = ((b >> i) & 1) ? 0xFF : 0; }
static inline void iq3s_chunk(const uint8_t *qs, uint8_t qh, const uint8_t *signs, int8_t *v) { // 32 signed values of one chunk
    uint8_t g[32], m[32];
    for (int l = 0; l < 4; l++) {
        uint32_t a = iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)], c = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
        memcpy(g + 8 * l, &a, 4); memcpy(g + 8 * l + 4, &c, 4); memcpy(m + 8 * l, sgn_tbl[signs[l]], 8);
    }
    for (int h = 0; h < 2; h++) {
        int8x16_t gv = vreinterpretq_s8_u8(vld1q_u8(g + 16 * h)), mv = vreinterpretq_s8_u8(vld1q_u8(m + 16 * h));
        vst1q_s8(v + 16 * h, vsubq_s8(veorq_s8(gv, mv), mv)); // conditional negate
    }
}
static float dot_iq3s(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; float sum = 0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 110, *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *sc = blk + 106; const float d = h2f(blk);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; float acc = 0;
        for (int c = 0; c < 8; c++) {
            int8_t v[32]; iq3s_chunk(qs + 8 * c, qh[c], signs + 4 * c, v);
            int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(v), vld1q_s8(xq + 32 * c)), vld1q_s8(v + 16), vld1q_s8(xq + 32 * c + 16));
            acc += xd[c] * (float)(1 + 2 * ((sc[c / 2] >> (4 * (c & 1))) & 0xF)) * (float)vaddvq_s32(s);
        }
        sum += d * acc;
    }
    return sum;
}
static void deq_iq3s(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 110, *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *sc = blk + 106; const float d = h2f(blk);
        for (int c = 0; c < 8; c++) {
            int8_t v[32]; iq3s_chunk(qs + 8 * c, qh[c], signs + 4 * c, v);
            float db = d * (1 + 2 * ((sc[c / 2] >> (4 * (c & 1))) & 0xF));
            for (int i = 0; i < 32; i++) *y++ = db * v[i];
        }
    }
}
// MXFP4 block (17 B / 32): e (E8M0 scale, value = 2^(e-128) incl. the 1/2 of the doubled E2M1 table) qs[16]
static const int8_t kv_mxfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static inline float e8m0_half(uint8_t x) { uint32_t b = x < 2 ? 0x00200000u << x : (uint32_t)(x - 1) << 23; float f; memcpy(&f, &b, 4); return f; }
static float dot_mxfp4(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 32; float sum = 0; const int8x16_t tbl = vld1q_s8(kv_mxfp4); const uint8x16_t m4 = vdupq_n_u8(0xF);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 17; const uint8x16_t q = vld1q_u8(blk + 1);
        int8x16_t lo = vqtbl1q_s8(tbl, vandq_u8(q, m4)), hi = vqtbl1q_s8(tbl, vshrq_n_u8(q, 4));
        const int8_t *xq = x->q + b * 32;
        int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xq)), hi, vld1q_s8(xq + 16));
        sum += e8m0_half(blk[0]) * x->d[b] * (float)vaddvq_s32(v);
    }
    return sum;
}
static void deq_mxfp4(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 32; b++) {
        const uint8_t *blk = row + b * 17; const float d = e8m0_half(blk[0]);
        for (int j = 0; j < 16; j++) { y[j] = d * kv_mxfp4[blk[1 + j] & 0xF]; y[j + 16] = d * kv_mxfp4[blk[1 + j] >> 4]; }
        y += 32;
    }
}
// IQ4_NL block (18 B / 32): d(f16) qs[16], non-linear 4-bit table
static const int8_t kv_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
static float dot_iq4nl(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 32; float sum = 0; const int8x16_t tbl = vld1q_s8(kv_iq4nl); const uint8x16_t m4 = vdupq_n_u8(0xF);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 18; const uint8x16_t q = vld1q_u8(blk + 2);
        int8x16_t lo = vqtbl1q_s8(tbl, vandq_u8(q, m4)), hi = vqtbl1q_s8(tbl, vshrq_n_u8(q, 4));
        const int8_t *xq = x->q + b * 32;
        int32x4_t v = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(xq)), hi, vld1q_s8(xq + 16));
        sum += h2f(blk) * x->d[b] * (float)vaddvq_s32(v);
    }
    return sum;
}
static void deq_iq4nl(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 32; b++) {
        const uint8_t *blk = row + b * 18; const float d = h2f(blk);
        for (int j = 0; j < 16; j++) { y[j] = d * kv_iq4nl[blk[2 + j] & 0xF]; y[j + 16] = d * kv_iq4nl[blk[2 + j] >> 4]; }
        y += 32;
    }
}
// Q3_K block (110 B / 256 values): hmask[32] qs[64] scales[12] d(f16). 16 groups of 16, 6-bit scales (minus 32).
static inline void q3k_scales(const uint8_t *sc12, int8_t *out) {
    uint32_t aux[4]; memcpy(aux, sc12, 12); uint32_t tmp = aux[2];
    const uint32_t k1 = 0x03030303, k2 = 0x0f0f0f0f;
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    memcpy(out, aux, 16);
}
static float dot_q3k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; float sum = 0;
    const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 110, *hm = blk, *qs = blk + 32; const float d = h2f(blk + 108);
        int8_t sc[16]; q3k_scales(blk + 96, sc);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8;
        const uint8x16_t H0 = vld1q_u8(hm), H1 = vld1q_u8(hm + 16);
        float acc = 0;
        for (int n = 0; n < 2; n++) {
            const uint8x16_t Q0 = vld1q_u8(qs + 32 * n), Q1 = vld1q_u8(qs + 32 * n + 16);
            for (int j = 0; j < 4; j++) {
                const uint8x16_t bit = vdupq_n_u8((uint8_t)(1 << (4 * n + j)));
                uint8x16_t a0, a1;
                switch (j) { // vshrq_n needs a constant shift
                    case 0: a0 = Q0; a1 = Q1; break;
                    case 1: a0 = vshrq_n_u8(Q0, 2); a1 = vshrq_n_u8(Q1, 2); break;
                    case 2: a0 = vshrq_n_u8(Q0, 4); a1 = vshrq_n_u8(Q1, 4); break;
                    default: a0 = vshrq_n_u8(Q0, 6); a1 = vshrq_n_u8(Q1, 6); break;
                }
                int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(a0, m3)), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(H0, bit))));
                int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(a1, m3)), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(H1, bit))));
                const int8_t *xx = xq + 32 * (4 * n + j);
                int s0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(xx)));
                int s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), v1, vld1q_s8(xx + 16)));
                int k = 8 * n + 2 * j;
                acc += xd[4 * n + j] * (float)((sc[k] - 32) * s0 + (sc[k + 1] - 32) * s1);
            }
        }
        sum += d * acc;
    }
    return sum;
}
static void deq_q3k(const uint8_t *row, float *y, int n) { // scalar reference (ggml dequantize_row_q3_K)
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 110, *hm = blk, *q = blk + 32; const float d_all = h2f(blk + 108);
        int8_t sc[16]; q3k_scales(blk + 96, sc); int is = 0; uint8_t m = 1;
        for (int nn = 0; nn < 256; nn += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (sc[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                dl = d_all * (sc[is++] - 32);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2; m <<= 1;
            }
            q += 32;
        }
    }
}
// Q4_K decode kernel v2 (2026-11-07): scales decoded at once, no per-sub-block horizontal adds; +16% in tools/kbench
static inline void k4_scales(const uint8_t *sc12, uint8_t *sc, uint8_t *mn) { // ggml get_scale_min_k4 for all 8 at once
    uint32_t u[4]; memcpy(u, sc12, 12);
    const uint32_t km1 = 0x3f3f3f3f, km2 = 0x0f0f0f0f, km3 = 0x03030303;
    u[3] = ((u[2] >> 4) & km2) | (((u[1] >> 6) & km3) << 4);
    uint32_t ua = u[1] & km1;
    u[1] = (u[2] & km2) | (((u[0] >> 6) & km3) << 4);
    u[2] = ua; u[0] &= km1;
    memcpy(sc, u, 8); memcpy(mn, u + 2, 8);
}
static inline float32x4_t u8x4_f(const uint8_t *p) { return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vld1_u8(p))))); }
static inline float32x4_t red4(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) { // [sum a, sum b, sum c, sum d]
    return vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)));
}
static float dot_q4k_v2(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; const uint8x16_t m4 = vdupq_n_u8(0xF);
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 144; const float d = h2f(blk), dmin = h2f(blk + 2);
        const uint8_t *q = blk + 16; uint8_t sc[8] __attribute__((aligned(8))), mn[8] __attribute__((aligned(8)));
        k4_scales(blk + 4, sc, mn);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; const int32_t *xs = x->s + b * 8;
        int32x4_t r[8];
        for (int j = 0; j < 4; j++) {
            uint8x16_t q0 = vld1q_u8(q + 32 * j), q1 = vld1q_u8(q + 32 * j + 16);
            const int8_t *xa = xq + 64 * j;
            r[2 * j]     = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4)), vld1q_s8(xa)),      vreinterpretq_s8_u8(vandq_u8(q1, m4)), vld1q_s8(xa + 16));
            r[2 * j + 1] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(xa + 32)), vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(xa + 48));
        }
        const float32x4_t xd0 = vld1q_f32(xd), xd1 = vld1q_f32(xd + 4);
        const float32x4_t s0 = vmulq_f32(red4(r[0], r[1], r[2], r[3]), vmulq_f32(u8x4_f(sc), xd0));
        const float32x4_t s1 = vmulq_f32(red4(r[4], r[5], r[6], r[7]), vmulq_f32(u8x4_f(sc + 4), xd1));
        const float32x4_t m0 = vmulq_f32(vmulq_f32(u8x4_f(mn), xd0), vcvtq_f32_s32(vld1q_s32(xs)));
        const float32x4_t m1 = vmulq_f32(vmulq_f32(u8x4_f(mn + 4), xd1), vcvtq_f32_s32(vld1q_s32(xs + 4)));
        acc = vfmaq_n_f32(acc, vaddq_f32(s0, s1), d);
        acc = vfmsq_n_f32(acc, vaddq_f32(m0, m1), dmin);
    }
    return vaddvq_f32(acc);
}

// ---- v24 (2026-11-11, round 14): Q3_K / Q6_K kernels without per-sub-block horizontal adds (same trick as Q4_K v2):
//      all 16 sub-block dot products of a 256-block stay in int32x4 lanes, are reduced once with red4 and scaled as float4 vectors.
static inline float32x4_t s8x4_f(int8x8_t v) { return vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(v)))); }
static float dot_q3k_v2(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; const uint8x16_t m3 = vdupq_n_u8(3), four = vdupq_n_u8(4); const int8x16_t m32 = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 110, *hm = blk, *qs = blk + 32; const float d = h2f(blk + 108);
        int8_t sc[16] __attribute__((aligned(16))); q3k_scales(blk + 96, sc);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8;
        const uint8x16_t H0 = vld1q_u8(hm), H1 = vld1q_u8(hm + 16);
        int32x4_t r[16];
        for (int n = 0; n < 2; n++) {
            const uint8x16_t Q0 = vld1q_u8(qs + 32 * n), Q1 = vld1q_u8(qs + 32 * n + 16);
#define Q3STEP(j, a0, a1) { const uint8x16_t bit = vdupq_n_u8((uint8_t)(1 << (4 * n + (j)))); \
            int8x16_t v0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8((a0), m3)), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(H0, bit)))); \
            int8x16_t v1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8((a1), m3)), vreinterpretq_s8_u8(vbicq_u8(four, vtstq_u8(H1, bit)))); \
            const int8_t *xx = xq + 32 * (4 * n + (j)); \
            r[8 * n + 2 * (j)] = vdotq_s32(vdupq_n_s32(0), v0, vld1q_s8(xx)); r[8 * n + 2 * (j) + 1] = vdotq_s32(vdupq_n_s32(0), v1, vld1q_s8(xx + 16)); }
            Q3STEP(0, Q0, Q1) Q3STEP(1, vshrq_n_u8(Q0, 2), vshrq_n_u8(Q1, 2)) Q3STEP(2, vshrq_n_u8(Q0, 4), vshrq_n_u8(Q1, 4)) Q3STEP(3, vshrq_n_u8(Q0, 6), vshrq_n_u8(Q1, 6))
#undef Q3STEP
        }
        const int8x16_t scv = vsubq_s8(vld1q_s8(sc), m32); const int8x8_t sl = vget_low_s8(scv), sh = vget_high_s8(scv);
        const float32x4_t xd0 = vld1q_f32(xd), xd1 = vld1q_f32(xd + 4);
        float32x4_t t = vmulq_f32(vmulq_f32(red4(r[0], r[1], r[2], r[3]), s8x4_f(sl)), vzip1q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[4], r[5], r[6], r[7]), s8x4_f(vext_s8(sl, sl, 4))), vzip2q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[8], r[9], r[10], r[11]), s8x4_f(sh)), vzip1q_f32(xd1, xd1));
        t = vfmaq_f32(t, vmulq_f32(red4(r[12], r[13], r[14], r[15]), s8x4_f(vext_s8(sh, sh, 4))), vzip2q_f32(xd1, xd1));
        acc = vfmaq_n_f32(acc, t, d);
    }
    return vaddvq_f32(acc);
}
static float dot_q6k_v2(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; const uint8x16_t m4 = vdupq_n_u8(0xF), m3 = vdupq_n_u8(3); const int8x16_t m32 = vdupq_n_s8(32);
    float32x4_t acc = vdupq_n_f32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 210, *ql = blk, *qh = blk + 128; const int8_t *sc = (const int8_t *)(blk + 192);
        const float d = h2f(blk + 208); const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8;
        int32x4_t r[16];
        for (int n = 0; n < 2; n++) {
            const uint8_t *l = ql + 64 * n, *h = qh + 32 * n; const int8_t *xx = xq + 128 * n;
            uint8x16_t L0 = vld1q_u8(l), L1 = vld1q_u8(l + 16), L2 = vld1q_u8(l + 32), L3 = vld1q_u8(l + 48);
            uint8x16_t H0 = vld1q_u8(h), H1 = vld1q_u8(h + 16);
            uint8x16_t u[8];
            u[0] = vorrq_u8(vandq_u8(L0, m4), vshlq_n_u8(vandq_u8(H0, m3), 4));
            u[1] = vorrq_u8(vandq_u8(L1, m4), vshlq_n_u8(vandq_u8(H1, m3), 4));
            u[2] = vorrq_u8(vandq_u8(L2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H0, 2), m3), 4));
            u[3] = vorrq_u8(vandq_u8(L3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H1, 2), m3), 4));
            u[4] = vorrq_u8(vshrq_n_u8(L0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H0, 4), m3), 4));
            u[5] = vorrq_u8(vshrq_n_u8(L1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(H1, 4), m3), 4));
            u[6] = vorrq_u8(vshrq_n_u8(L2, 4), vshlq_n_u8(vshrq_n_u8(H0, 6), 4));
            u[7] = vorrq_u8(vshrq_n_u8(L3, 4), vshlq_n_u8(vshrq_n_u8(H1, 6), 4));
            for (int k = 0; k < 8; k++) r[8 * n + k] = vdotq_s32(vdupq_n_s32(0), vsubq_s8(vreinterpretq_s8_u8(u[k]), m32), vld1q_s8(xx + 16 * k));
        }
        const int8x16_t scv = vld1q_s8(sc); const int8x8_t sl = vget_low_s8(scv), sh = vget_high_s8(scv);
        const float32x4_t xd0 = vld1q_f32(xd), xd1 = vld1q_f32(xd + 4);
        float32x4_t t = vmulq_f32(vmulq_f32(red4(r[0], r[1], r[2], r[3]), s8x4_f(sl)), vzip1q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[4], r[5], r[6], r[7]), s8x4_f(vext_s8(sl, sl, 4))), vzip2q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[8], r[9], r[10], r[11]), s8x4_f(sh)), vzip1q_f32(xd1, xd1));
        t = vfmaq_f32(t, vmulq_f32(red4(r[12], r[13], r[14], r[15]), s8x4_f(vext_s8(sh, sh, 4))), vzip2q_f32(xd1, xd1));
        acc = vfmaq_n_f32(acc, t, d);
    }
    return vaddvq_f32(acc);
}
static inline float dot_row(int type, const uint8_t *row, const Q8 *x) {
    switch (type) { case T_Q4_K: return dot_q4k_v2(row, x); case T_Q6_K: return dot_q6k_v2(row, x); case T_Q5_K: return dot_q5k(row, x); case T_Q3_K: return dot_q3k_v2(row, x); case T_Q5_1: return dot_q5_1(row, x); case T_Q2_K: return dot_q2k(row, x); case T_IQ3_S: return dot_iq3s(row, x); case T_MXFP4: return dot_mxfp4(row, x); case T_IQ4_NL: return dot_iq4nl(row, x); default: return dot_q8_0(row, x); }
}
static inline float dot_f32(const float *a, const float *b, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < n; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + i), vld1q_f32(b + i)); a1 = vfmaq_f32(a1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)); a3 = vfmaq_f32(a3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}
// scalar reference dequantizers (embedding lookup + self test)
static void deq_q4k(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 144; float d = h2f(blk), dmin = h2f(blk + 2); const uint8_t *sc = blk + 4, *q = blk + 16;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, q += 32) {
            uint8_t s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
            for (int l = 0; l < 32; l++) *y++ = d * s1 * (q[l] & 0xF) - dmin * m1;
            for (int l = 0; l < 32; l++) *y++ = d * s2 * (q[l] >> 4) - dmin * m2;
        }
    }
}
static void deq_q5k(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 176; float d = h2f(blk), dmin = h2f(blk + 2); const uint8_t *sc = blk + 4, *qh = blk + 16, *ql = blk + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t s1, m1, s2, m2; scale_min_k4(is, sc, &s1, &m1); scale_min_k4(is + 1, sc, &s2, &m2);
            for (int l = 0; l < 32; l++) *y++ = d * s1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - dmin * m1;
            for (int l = 0; l < 32; l++) *y++ = d * s2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - dmin * m2;
        }
    }
}
static void deq_q8_0(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 32; b++) { const uint8_t *blk = row + b * 34; float d = h2f(blk); for (int i = 0; i < 32; i++) *y++ = d * ((const int8_t *)(blk + 2))[i]; }
}
static void deq_q6k(const uint8_t *row, float *y, int n);
static void deq_row(int type, const uint8_t *row, float *y, int n);
static void deq_q6k(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *blk = row + b * 210, *ql = blk, *qh = blk + 128; const int8_t *sc = (const int8_t *)(blk + 192); float d = h2f(blk + 208);
        for (int nn = 0; nn < 256; nn += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1; y[l + 32] = d * sc[is + 2] * q2; y[l + 64] = d * sc[is + 4] * q3; y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void deq_row(int type, const uint8_t *row, float *y, int n) {
    switch (type) { case T_Q4_K: deq_q4k(row, y, n); break; case T_Q6_K: deq_q6k(row, y, n); break; case T_Q5_K: deq_q5k(row, y, n); break; case T_Q3_K: deq_q3k(row, y, n); break;
        case T_Q8_0: deq_q8_0(row, y, n); break; case T_Q5_1: deq_q5_1(row, y, n); break; case T_Q2_K: deq_q2k(row, y, n); break; case T_IQ3_S: deq_iq3s(row, y, n); break; case T_MXFP4: deq_mxfp4(row, y, n); break; case T_IQ4_NL: deq_iq4nl(row, y, n); break; case T_F32: memcpy(y, row, n * 4); break; default: die("deq type %d", type); }
}

// ---------------------------------------------------------------- model
typedef struct { const uint8_t *p; int type, n_in, n_out; size_t rowb; } W;
typedef struct {
    W q, k, v, o;
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm, *router;
    int lin, kvl;                                   // qwen35moe: gated-delta-net layer? / index into the KV cache (-1 = none)
    W qkv, zg, sout; const float *alpha, *beta, *ssm_a, *dt_bias, *conv, *ssm_norm; // linear attention
    W sh_gate, sh_up, sh_down; const float *sh_inp; // shared expert
    uint64_t gate_off, up_off, down_off; int gate_t, up_t, down_t; size_t gate_eb, up_eb, down_eb, gate_rb, up_rb, down_rb;
    size_t up_rel;                                  // byte offset of the up rows inside a cache slot (gemma4: fused gate_up)
    int swa, hdl, nkvl, has_v;                      // gemma4: sliding-window layer, head dim, kv heads, separate V projection
    const float *post_attn_norm, *post_ffw_norm, *post_ffw_norm1, *pre_ffw_norm2, *post_ffw_norm2, *rscale, *dscale; float out_scale;
    const float *bq, *bk, *bv, *bo, *sinks, *router_b, *gate_b, *up_b, *down_b; // gpt-oss biases + attention sinks
    const float *eb; int dense;                     // bailingmoe2: expert selection bias, dense (non-MoE) layer
    W fa, fb, ga, gb, wbeta, kva, kb, vb; const float *convq, *convk, *convv, *kva_norm; // kimi-linear KDA / MLA
} Layer;
static struct {
    int n_layer, n_embd, n_head, n_kv, hd, n_exp, n_used, n_ff, vocab, ctx, qdim, kvdim;
    float eps, rope_base;
    int arch, n_rot, n_attn, n_lin, sh_ff;           // arch 0 qwen3moe, 1 qwen35moe
    int d_inner, d_state, n_group, dt_rank, conv_k, conv_ch, hv; // gated delta net dims
    Layer *L; W embd, out; const float *out_norm;
    uint64_t dense_bytes;
    int tied, hd_swa, hd_full, swa_win, ring, n_swa_l, n_full_l, kvd_swa, kvd_full; // gemma4 (arch 2)
    float rope_base_swa, softcap; const float *rope_ff;
    float yarn_factor, yarn_mscale, yarn_lo, yarn_hi; int yarn_orig;  // gpt-oss (arch 3)
    int n_egroup, n_egroup_used, dense_ff; float wscale;               // bailingmoe2 (arch 4)
    int kda_hd, kda_h, lora, rope_mla, qk_mla, v_mla;                  // kimi-linear (arch 5)
} M;

static W wload(const char *name) {
    Tensor *t = tensor(name); W w;
    w.p = g_map + g_data + t->off; w.type = t->type; w.n_in = (int)t->ne[0]; w.n_out = (int)t->ne[1];
    w.rowb = row_bytes(t->type, t->ne[0]);
    if (w.type != T_Q3_K && w.type != T_Q4_K && w.type != T_Q6_K && w.type != T_Q5_K && w.type != T_Q8_0 && w.type != T_Q5_1 && w.type != T_Q2_K && w.type != T_IQ3_S && w.type != T_MXFP4 && w.type != T_IQ4_NL) die("%s: dense type %d unsupported", name, w.type);
    M.dense_bytes += tensor_bytes(t);
    return w;
}
static const float *fload(const char *name) {
    Tensor *t = tensor(name);
    if (t->type != T_F32) die("%s must be F32", name);
    M.dense_bytes += tensor_bytes(t);
    return (const float *)(g_map + g_data + t->off);
}
static const float *fload_any(const char *name) { // F32 as-is; small quantized tensors are dequantized once into RAM
    Tensor *t = tensor(name);
    if (t->type == T_F32) return fload(name);
    W w = wload(name);
    float *y = xmalloc((size_t)w.n_in * w.n_out * sizeof(float));
    for (int r = 0; r < w.n_out; r++) deq_row(w.type, w.p + (size_t)r * w.rowb, y + (size_t)r * w.n_in, w.n_in);
    return y;
}
static void willneed(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)16383; size_t len = ((uintptr_t)p + n) - a;
    madvise((void *)a, len, MADV_WILLNEED);
}
static void model_load_qwen35(void);
static void model_load_gemma4(void);
static void model_load_oss(void);
static void model_load_ling(void);
static void model_load_kimi(void);
static void model_load(void) {
    if (kv_get("kimi-linear.block_count", 0) > 0) { model_load_kimi(); return; }
    if (kv_get("bailingmoe2.block_count", 0) > 0) { model_load_ling(); return; }
    if (kv_get("gpt-oss.block_count", 0) > 0) { model_load_oss(); return; }
    if (kv_get("qwen35moe.block_count", 0) > 0) { model_load_qwen35(); return; }
    if (kv_get("gemma4.block_count", 0) > 0) { model_load_gemma4(); return; }
    M.n_layer = (int)kv_get("qwen3moe.block_count", 0);
    if (!M.n_layer) die("only qwen3moe / qwen35moe / gemma4 / gpt-oss / bailingmoe2 / kimi-linear GGUF is supported");
    M.n_embd = (int)kv_get("qwen3moe.embedding_length", 0);
    M.n_head = (int)kv_get("qwen3moe.attention.head_count", 0);
    M.n_kv = (int)kv_get("qwen3moe.attention.head_count_kv", 0);
    M.hd = (int)kv_get("qwen3moe.attention.key_length", 128);
    M.n_exp = (int)kv_get("qwen3moe.expert_count", 0);
    M.n_used = (int)kv_get("qwen3moe.expert_used_count", 0);
    M.n_ff = (int)kv_get("qwen3moe.expert_feed_forward_length", 0);
    M.eps = (float)kv_get("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
    M.rope_base = (float)kv_get("qwen3moe.rope.freq_base", 1e6);
    M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd; M.n_rot = M.hd; M.n_attn = M.n_layer;
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight"); M.out_norm = fload("output_norm.weight");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->kvl = l;
        L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight")); L->o = wload(N("attn_output.weight"));
        L->attn_norm = fload(N("attn_norm.weight")); L->q_norm = fload(N("attn_q_norm.weight")); L->k_norm = fload(N("attn_k_norm.weight"));
        L->ffn_norm = fload(N("ffn_norm.weight")); L->router = fload(N("ffn_gate_inp.weight"));
        Tensor *g = tensor(N("ffn_gate_exps.weight")), *u = tensor(N("ffn_up_exps.weight")), *d = tensor(N("ffn_down_exps.weight"));
#undef N
        L->gate_t = g->type; L->up_t = u->type; L->down_t = d->type;
        L->gate_rb = row_bytes(g->type, g->ne[0]); L->up_rb = row_bytes(u->type, u->ne[0]); L->down_rb = row_bytes(d->type, d->ne[0]);
        L->gate_eb = L->gate_rb * g->ne[1]; L->up_eb = L->up_rb * u->ne[1]; L->down_eb = L->down_rb * d->ne[1];
        L->gate_off = g_data + g->off; L->up_off = g_data + u->off; L->down_off = g_data + d->off; L->up_rel = L->gate_eb;
        if (g->ne[0] != (uint64_t)M.n_embd || g->ne[1] != (uint64_t)M.n_ff || d->ne[0] != (uint64_t)M.n_ff || d->ne[1] != (uint64_t)M.n_embd)
            die("layer %d: unexpected expert shapes", l);
        if (L->gate_t != T_Q4_K && L->gate_t != T_Q6_K) die("expert type unsupported");
    }
    if (M.n_embd % 256 || M.n_ff % 256 || M.qdim % 256) die("dims must be multiples of 256");
}
static void load_experts(Layer *L, int l) {
    char nm[128];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
    Tensor *g = tensor(N("ffn_gate_exps.weight")), *u = tensor(N("ffn_up_exps.weight")), *d = tensor(N("ffn_down_exps.weight"));
#undef N
    L->gate_t = g->type; L->up_t = u->type; L->down_t = d->type;
    L->gate_rb = row_bytes(g->type, g->ne[0]); L->up_rb = row_bytes(u->type, u->ne[0]); L->down_rb = row_bytes(d->type, d->ne[0]);
    L->gate_eb = L->gate_rb * g->ne[1]; L->up_eb = L->up_rb * u->ne[1]; L->down_eb = L->down_rb * d->ne[1];
    L->gate_off = g_data + g->off; L->up_off = g_data + u->off; L->down_off = g_data + d->off; L->up_rel = L->gate_eb;
    if (g->ne[0] != (uint64_t)M.n_embd || g->ne[1] != (uint64_t)M.n_ff || d->ne[0] != (uint64_t)M.n_ff || d->ne[1] != (uint64_t)M.n_embd)
        die("layer %d: unexpected expert shapes", l);
}
static void model_load_qwen35(void) {
    M.arch = 1;
#define K(s) kv_get("qwen35moe." s, 0)
    M.n_layer = (int)K("block_count") - (int)K("nextn_predict_layers"); // MTP (next-token-prediction) layers at the end are not part of the forward pass
    M.n_embd = (int)K("embedding_length"); M.n_head = (int)K("attention.head_count");
    M.n_kv = (int)K("attention.head_count_kv"); M.hd = (int)K("attention.key_length"); M.n_exp = (int)K("expert_count");
    M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length"); M.sh_ff = (int)K("expert_shared_feed_forward_length");
    M.eps = (float)kv_get("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6); M.rope_base = (float)kv_get("qwen35moe.rope.freq_base", 1e7);
    M.n_rot = (int)K("rope.dimension_count"); M.d_inner = (int)K("ssm.inner_size"); M.d_state = (int)K("ssm.state_size");
    M.n_group = (int)K("ssm.group_count"); M.dt_rank = (int)K("ssm.time_step_rank"); M.conv_k = (int)K("ssm.conv_kernel");
    int interval = (int)kv_get("qwen35moe.full_attention_interval", 4);
#undef K
    M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd;
    M.hv = M.d_inner / M.dt_rank; M.conv_ch = M.d_inner + 2 * M.n_group * M.d_state;
    if (M.d_state != M.hv || M.dt_rank % M.n_group) die("unexpected gated-delta-net dims");
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight"); M.out_norm = fload("output_norm.weight");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->lin = (l + 1) % interval != 0;
        L->attn_norm = fload(N("attn_norm.weight")); L->ffn_norm = fload(N("post_attention_norm.weight"));
        L->router = fload(N("ffn_gate_inp.weight"));
        L->sh_gate = wload(N("ffn_gate_shexp.weight")); L->sh_up = wload(N("ffn_up_shexp.weight")); L->sh_down = wload(N("ffn_down_shexp.weight"));
        L->sh_inp = fload(N("ffn_gate_inp_shexp.weight"));
        if (L->lin) {
            L->kvl = M.n_lin++; // index into the recurrent-state arrays
            L->qkv = wload(N("attn_qkv.weight")); L->zg = wload(N("attn_gate.weight")); L->sout = wload(N("ssm_out.weight"));
            L->alpha = fload_any(N("ssm_alpha.weight")); L->beta = fload_any(N("ssm_beta.weight")); L->ssm_a = fload(N("ssm_a"));
            L->dt_bias = fload(N("ssm_dt.bias")); L->conv = fload(N("ssm_conv1d.weight")); L->ssm_norm = fload(N("ssm_norm.weight"));
            if (L->qkv.n_out != M.conv_ch || L->zg.n_out != M.d_inner) die("layer %d: unexpected linear-attention shapes", l);
        } else {
            L->kvl = M.n_attn++;
            L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight")); L->o = wload(N("attn_output.weight"));
            L->q_norm = fload(N("attn_q_norm.weight")); L->k_norm = fload(N("attn_k_norm.weight"));
            if (L->q.n_out != 2 * M.qdim || L->k.n_out != M.kvdim) die("layer %d: unexpected attention shapes", l);
        }
#undef N
        load_experts(L, l);
    }
    if (M.n_embd % 256 || M.n_ff % 256 || M.qdim % 256 || M.sh_ff % 256) die("dims must be multiples of 256");
}
static void model_load_gemma4(void) {
    M.arch = 2;
#define K(s) kv_get("gemma4." s, 0)
    M.n_layer = (int)K("block_count"); M.n_embd = (int)K("embedding_length"); M.n_head = (int)K("attention.head_count");
    M.n_exp = (int)K("expert_count"); M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length");
    M.sh_ff = (int)K("feed_forward_length"); M.swa_win = (int)K("attention.sliding_window"); M.softcap = (float)K("final_logit_softcapping");
    M.hd_full = (int)K("attention.key_length"); M.hd_swa = (int)K("attention.key_length_swa");
    M.eps = (float)kv_get("gemma4.attention.layer_norm_rms_epsilon", 1e-6);
    M.rope_base = (float)kv_get("gemma4.rope.freq_base", 1e6); M.rope_base_swa = (float)kv_get("gemma4.rope.freq_base_swa", 1e4);
#undef K
    if (!M.n_embd || !M.n_head || !M.hd_full || !M.hd_swa || !M.swa_win) die("gemma4: missing hyper-parameters");
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    if (tensor_opt("output.weight")) M.out = wload("output.weight"); else { M.out = M.embd; M.tied = 1; }
    M.out_norm = fload("output_norm.weight"); M.rope_ff = fload("rope_freqs.weight");
    if (tensor("rope_freqs.weight")->ne[0] != (uint64_t)M.hd_full / 2) die("gemma4: rope_freqs size");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->o = wload(N("attn_output.weight"));
        L->q_norm = fload(N("attn_q_norm.weight")); L->k_norm = fload(N("attn_k_norm.weight"));
        L->hdl = (int)tensor(N("attn_q_norm.weight"))->ne[0]; L->swa = L->hdl == M.hd_swa && M.hd_swa != M.hd_full;
        if (L->hdl != M.hd_swa && L->hdl != M.hd_full) die("layer %d: unexpected head dim %d", l, L->hdl);
        L->nkvl = L->k.n_out / L->hdl;
        if (L->q.n_out != M.n_head * L->hdl || L->k.n_out % L->hdl || M.n_head % L->nkvl) die("layer %d: unexpected attention shapes", l);
        L->has_v = tensor_opt(N("attn_v.weight")) != NULL; if (L->has_v) L->v = wload(N("attn_v.weight"));
        L->attn_norm = fload(N("attn_norm.weight")); L->post_attn_norm = fload(N("post_attention_norm.weight"));
        L->ffn_norm = fload(N("ffn_norm.weight")); L->post_ffw_norm1 = fload(N("post_ffw_norm_1.weight"));
        L->pre_ffw_norm2 = fload(N("pre_ffw_norm_2.weight")); L->post_ffw_norm2 = fload(N("post_ffw_norm_2.weight")); L->post_ffw_norm = fload(N("post_ffw_norm.weight"));
        L->sh_gate = wload(N("ffn_gate.weight")); L->sh_up = wload(N("ffn_up.weight")); L->sh_down = wload(N("ffn_down.weight"));
        L->router = fload(N("ffn_gate_inp.weight")); L->rscale = fload(N("ffn_gate_inp.scale")); L->dscale = fload(N("ffn_down_exps.scale"));
        L->out_scale = *fload(N("layer_output_scale.weight"));
        Tensor *gu = tensor(N("ffn_gate_up_exps.weight")), *d = tensor(N("ffn_down_exps.weight"));
#undef N
        if (gu->ne[0] != (uint64_t)M.n_embd || gu->ne[1] != (uint64_t)2 * M.n_ff || d->ne[0] != (uint64_t)M.n_ff || d->ne[1] != (uint64_t)M.n_embd)
            die("layer %d: unexpected expert shapes", l);
        L->gate_t = L->up_t = gu->type; L->down_t = d->type;
        L->gate_rb = L->up_rb = row_bytes(gu->type, gu->ne[0]); L->down_rb = row_bytes(d->type, d->ne[0]);
        L->gate_eb = L->gate_rb * gu->ne[1]; L->up_eb = 0; L->down_eb = L->down_rb * d->ne[1]; L->up_rel = L->gate_rb * M.n_ff;
        L->gate_off = L->up_off = g_data + gu->off; L->down_off = g_data + d->off;
        L->kvl = L->swa ? M.n_swa_l++ : M.n_full_l++;
        if (L->swa) M.kvd_swa = L->k.n_out; else M.kvd_full = L->k.n_out;
        if (L->sh_gate.n_out != M.sh_ff) die("layer %d: unexpected shared mlp", l);
    }
    M.hd = M.hd_full; M.n_kv = 1; M.qdim = M.n_head * M.hd_full; M.kvdim = M.kvd_swa > M.kvd_full ? M.kvd_swa : M.kvd_full;
    M.n_rot = M.hd_full;
    if (M.n_embd % 256 || M.n_ff % 32 || M.sh_ff % 32) die("dims must be multiples of 256/32");
}
static void model_load_ling(void) {
    M.arch = 4;
#define K(s) kv_get("bailingmoe2." s, 0)
    M.n_layer = (int)K("block_count") - (int)K("nextn_predict_layers"); M.n_embd = (int)K("embedding_length");
    M.n_head = (int)K("attention.head_count"); M.n_kv = (int)K("attention.head_count_kv"); M.hd = (int)K("attention.key_length");
    M.n_exp = (int)K("expert_count"); M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length");
    M.sh_ff = (int)K("expert_shared_feed_forward_length"); M.dense_ff = (int)K("feed_forward_length");
    M.n_egroup = (int)kv_get("bailingmoe2.expert_group_count", 1); M.n_egroup_used = (int)kv_get("bailingmoe2.expert_group_used_count", 1);
    M.wscale = (float)kv_get("bailingmoe2.expert_weights_scale", 1); M.n_rot = (int)K("rope.dimension_count");
    M.eps = (float)kv_get("bailingmoe2.attention.layer_norm_rms_epsilon", 1e-6); M.rope_base = (float)kv_get("bailingmoe2.rope.freq_base", 1e6);
    int lead = (int)K("leading_dense_block_count");
    if ((int)kv_get("bailingmoe2.expert_gating_func", 2) != 2 || !(int)kv_get("bailingmoe2.expert_weights_norm", 1)) die("bailingmoe2: only sigmoid gating with normalised weights is supported");
#undef K
    if (!M.n_rot) M.n_rot = M.hd;
    M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd; M.n_attn = M.n_layer;
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight"); M.out_norm = fload("output_norm.weight");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->kvl = l;
        L->qkv = wload(N("attn_qkv.weight")); L->o = wload(N("attn_output.weight"));
        L->q_norm = fload(N("attn_q_norm.weight")); L->k_norm = fload(N("attn_k_norm.weight"));
        L->attn_norm = fload(N("attn_norm.weight")); L->ffn_norm = fload(N("ffn_norm.weight"));
        if (L->qkv.n_out != M.qdim + 2 * M.kvdim) die("layer %d: unexpected qkv shape", l);
        if (l < lead) { // dense FFN instead of experts
            L->dense = 1;
            L->sh_gate = wload(N("ffn_gate.weight")); L->sh_up = wload(N("ffn_up.weight")); L->sh_down = wload(N("ffn_down.weight"));
        } else {
            L->router = fload_any(N("ffn_gate_inp.weight")); L->eb = fload(N("exp_probs_b.bias"));
            L->sh_gate = wload(N("ffn_gate_shexp.weight")); L->sh_up = wload(N("ffn_up_shexp.weight")); L->sh_down = wload(N("ffn_down_shexp.weight"));
            load_experts(L, l);
        }
#undef N
    }
    if (M.n_embd % 256 || M.n_ff % 256 || M.qdim % 256 || M.n_exp % M.n_egroup) die("unexpected dims");
}
static void model_load_kimi(void) {
    M.arch = 5;
#define K(s) kv_get("kimi-linear." s, 0)
    M.n_layer = (int)K("block_count"); M.n_embd = (int)K("embedding_length"); M.n_head = (int)K("attention.head_count");
    M.n_exp = (int)K("expert_count"); M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length");
    M.dense_ff = (int)K("feed_forward_length"); M.wscale = (float)kv_get("kimi-linear.expert_weights_scale", 1);
    M.n_egroup = (int)kv_get("kimi-linear.expert_group_count", 1); M.n_egroup_used = (int)kv_get("kimi-linear.expert_group_used_count", 1);
    if (M.n_egroup < 1) M.n_egroup = 1;
    M.eps = (float)kv_get("kimi-linear.attention.layer_norm_rms_epsilon", 1e-5); M.conv_k = (int)K("ssm.conv_kernel");
    M.kda_hd = (int)K("kda.head_dim"); M.lora = (int)K("attention.kv_lora_rank"); M.rope_mla = (int)K("rope.dimension_count");
    M.qk_mla = (int)K("attention.key_length_mla"); M.v_mla = (int)K("attention.value_length_mla");
    int lead = (int)K("leading_dense_block_count");
    if ((int)kv_get("kimi-linear.expert_gating_func", 2) != 2) die("kimi-linear: only sigmoid gating is supported");
#undef K
    M.kda_h = M.n_head; M.qdim = M.n_head * M.kda_hd; M.kvdim = M.qdim;
    if (M.n_head * M.qk_mla > M.qdim) M.qdim = M.n_head * M.qk_mla;
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight"); M.out_norm = fload("output_norm.weight");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->attn_norm = fload(N("attn_norm.weight")); L->ffn_norm = fload(N("ffn_norm.weight"));
        L->q = wload(N("attn_q.weight")); L->o = wload(N("attn_output.weight"));
        L->lin = tensor_opt(N("attn_kv_a_mqa.weight")) == NULL;
        if (L->lin) { // KDA
            L->kvl = M.n_lin++;
            L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight"));
            L->fa = wload(N("ssm_f_a.weight")); L->fb = wload(N("ssm_f_b.weight")); L->ga = wload(N("ssm_g_a.weight")); L->gb = wload(N("ssm_g_b.weight"));
            L->wbeta = wload(N("ssm_beta.weight"));
            L->convq = fload(N("ssm_conv1d_q.weight")); L->convk = fload(N("ssm_conv1d_k.weight")); L->convv = fload(N("ssm_conv1d_v.weight"));
            L->dt_bias = fload(N("ssm_dt.bias")); L->ssm_a = fload(N("ssm_a")); L->ssm_norm = fload(N("ssm_norm.weight"));
            if (L->q.n_out != M.kda_h * M.kda_hd || L->k.n_out != L->q.n_out || L->fb.n_out != L->q.n_out || L->wbeta.n_out != M.kda_h) die("layer %d: unexpected KDA shapes", l);
        } else { // MLA without rope
            L->kvl = M.n_attn++;
            L->kva = wload(N("attn_kv_a_mqa.weight")); L->kva_norm = fload(N("attn_kv_a_norm.weight"));
            L->kb = wload(N("attn_k_b.weight")); L->vb = wload(N("attn_v_b.weight"));
            L->kb.n_out *= (int)tensor(N("attn_k_b.weight"))->ne[2]; L->vb.n_out *= (int)tensor(N("attn_v_b.weight"))->ne[2]; // 3D per-head tensors
            if (L->q.n_out != M.n_head * M.qk_mla || L->kva.n_out != M.lora + M.rope_mla || L->kb.n_in != M.qk_mla - M.rope_mla || L->kb.n_out != M.lora * M.n_head ||
                L->vb.n_in != M.lora || L->vb.n_out != M.v_mla * M.n_head) die("layer %d: unexpected MLA shapes", l);
        }
        if (l < lead) { L->dense = 1; L->sh_gate = wload(N("ffn_gate.weight")); L->sh_up = wload(N("ffn_up.weight")); L->sh_down = wload(N("ffn_down.weight")); }
        else {
            L->router = fload_any(N("ffn_gate_inp.weight")); L->eb = fload(N("exp_probs_b.bias"));
            L->sh_gate = wload(N("ffn_gate_shexp.weight")); L->sh_up = wload(N("ffn_up_shexp.weight")); L->sh_down = wload(N("ffn_down_shexp.weight"));
            load_experts(L, l);
        }
#undef N
    }
    M.sh_ff = M.L[M.n_layer - 1].sh_gate.n_out;
    M.dt_rank = M.kda_h; M.d_state = M.kda_hd; M.conv_ch = 3 * M.qdim; // state sizes (SSM_S / CONV_S)
    if (M.n_embd % 256 || M.n_ff % 256 || M.kda_hd % 32 || M.lora % 256) die("unexpected dims");
}
static void model_load_oss(void) {
    M.arch = 3;
#define K(s) kv_get("gpt-oss." s, 0)
    M.n_layer = (int)K("block_count"); M.n_embd = (int)K("embedding_length"); M.n_head = (int)K("attention.head_count");
    M.n_kv = (int)K("attention.head_count_kv"); M.hd = (int)K("attention.key_length"); M.n_exp = (int)K("expert_count");
    M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length"); M.swa_win = (int)K("attention.sliding_window");
    M.eps = (float)kv_get("gpt-oss.attention.layer_norm_rms_epsilon", 1e-5); M.rope_base = (float)kv_get("gpt-oss.rope.freq_base", 150000);
    M.yarn_factor = (float)kv_get("gpt-oss.rope.scaling.factor", 1); M.yarn_orig = (int)kv_get("gpt-oss.rope.scaling.original_context_length", 4096);
    float bf = (float)kv_get("gpt-oss.rope.scaling.yarn_beta_fast", 32), bs = (float)kv_get("gpt-oss.rope.scaling.yarn_beta_slow", 1);
#undef K
    if (!M.n_embd || !M.hd || !M.n_kv) die("gpt-oss: missing hyper-parameters");
    M.n_rot = M.hd; M.hd_swa = M.hd_full = M.hd; M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd; M.kvd_swa = M.kvd_full = M.kvdim;
    // YaRN (ggml_rope_yarn_corr_dims + mscale 1 + 0.1 ln factor; llama.cpp cancels its attn_factor so only this remains)
    #define CORR(beta) (M.n_rot * logf(M.yarn_orig / ((beta) * 2 * (float)M_PI)) / (2 * logf(M.rope_base)))
    M.yarn_lo = fmaxf(0, floorf(CORR(bf))); M.yarn_hi = fminf(M.n_rot - 1, ceilf(CORR(bs)));
    #undef CORR
    M.yarn_mscale = M.yarn_factor > 1 ? 1.f + 0.1f * logf(M.yarn_factor) : 1.f;
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight"); M.out_norm = fload("output_norm.weight");
    M.L = calloc(M.n_layer, sizeof(Layer));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->swa = (l % 2) == 0; L->hdl = M.hd; L->nkvl = M.n_kv; L->has_v = 1; // llama.cpp set_swa_pattern(2): even layers slide
        L->kvl = L->swa ? M.n_swa_l++ : M.n_full_l++;
        L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight")); L->o = wload(N("attn_output.weight"));
        L->bq = fload(N("attn_q.bias")); L->bk = fload(N("attn_k.bias")); L->bv = fload(N("attn_v.bias")); L->bo = fload(N("attn_output.bias"));
        L->sinks = fload(N("attn_sinks.weight"));
        L->attn_norm = fload(N("attn_norm.weight")); L->ffn_norm = fload(N("post_attention_norm.weight"));
        L->router = fload(N("ffn_gate_inp.weight")); L->router_b = fload(N("ffn_gate_inp.bias"));
        L->gate_b = fload(N("ffn_gate_exps.bias")); L->up_b = fload(N("ffn_up_exps.bias")); L->down_b = fload(N("ffn_down_exps.bias"));
#undef N
        if (L->q.n_out != M.qdim || L->k.n_out != M.kvdim) die("layer %d: unexpected attention shapes", l);
        load_experts(L, l);
    }
    if (M.n_embd % 32 || M.n_ff % 32 || M.qdim % 32) die("dims must be multiples of 32");
}
static void prefetch_dense(void) { // sequential readahead of everything that is used for every token
    willneed(M.out.p, M.out.rowb * M.out.n_out);
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; const W *ws[] = { &L->q, &L->k, &L->v, &L->o, &L->qkv, &L->zg, &L->sout, &L->sh_gate, &L->sh_up, &L->sh_down };
        for (size_t i = 0; i < sizeof ws / sizeof *ws; i++) if (ws[i]->p) willneed(ws[i]->p, ws[i]->rowb * ws[i]->n_out);
        if (L->router) willneed(L->router, (size_t)M.n_embd * M.n_exp * 4);
    }
}

// dense residency: how much of the always-used weights is still in RAM; optionally fault the missing pages back in
static void dense_range(const void *p, size_t n, int touch, uint64_t *tot, uint64_t *res, uint64_t *loaded) {
    if (!p || !n) return;
    const size_t pg = (size_t)getpagesize(); uintptr_t a = (uintptr_t)p & ~(uintptr_t)(pg - 1), e = ((uintptr_t)p + n + pg - 1) & ~(uintptr_t)(pg - 1);
    size_t np = (e - a) / pg; static char *vec; static size_t vcap;
    if (np > vcap) { free(vec); vcap = np; vec = xmalloc(vcap); }
    if (mincore((void *)a, e - a, vec) != 0) return;
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < np; i++) {
        (*tot)++;
        if (vec[i] & 1) (*res)++;
        else if (touch) { sink ^= *(volatile uint8_t *)(a + i * pg); (*loaded)++; }
    }
    (void)sink;
}
static double dense_scan(int touch, double *mb_loaded) {
    uint64_t tot = 0, res = 0, ld = 0;
    dense_range(M.out.p, M.out.rowb * M.out.n_out, touch, &tot, &res, &ld);
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; const W *ws[] = { &L->q, &L->k, &L->v, &L->o, &L->qkv, &L->zg, &L->sout, &L->sh_gate, &L->sh_up, &L->sh_down };
        for (size_t i = 0; i < sizeof ws / sizeof *ws; i++) if (ws[i]->p) dense_range(ws[i]->p, ws[i]->rowb * ws[i]->n_out, touch, &tot, &res, &ld);
        dense_range(L->router, (size_t)M.n_embd * M.n_exp * 4, touch, &tot, &res, &ld);
    }
    if (mb_loaded) *mb_loaded = ld * (double)getpagesize() / 1048576.0;
    return tot ? 100.0 * res / tot : 100.0;
}

// ---------------------------------------------------------------- expert cache (pread + F_NOCACHE)
enum { S_EMPTY = 0, S_LOADING = 1, S_READY = 2 };
typedef struct { int key, state, pins; uint64_t last; int alt; } Slot; // alt: holds the smaller alternative-quant copy
static Slot *slots; static int nslots; static uint8_t *slotmem; static size_t slot_bytes;
static int g_active; // elastic cache: only slots [0, g_active) are used; nslots = capacity (virtual memory only)
static int *slot_of;
static pthread_mutex_t cmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ccv = PTHREAD_COND_INITIALIZER, qcv = PTHREAD_COND_INITIALIZER;
static int *rq; static int rq_head, rq_tail, rq_n;
static uint64_t ctick;
static struct { uint64_t hits, misses, bytes, pf_issued, pf_used; double io_wait, t_attn, t_moe, t_out, t_route; } ST;
static int *pf_mark; // key -> 1 if loaded by prefetch and not yet used
static uint32_t *kfreq; static uint64_t g_nacc; static int g_evict = 0; // 0 LRU, 1 LFU with aging (decode-demand counts, halved every 32 tokens)
static int g_nio = 4;
static char g_last_src; // viz: c = RAM cache, p = prefetched+ready, w = prefetch still loading, s = demand read from SSD
static FILE *g_viz;

static void read_full(int fd, uint8_t *dst, size_t n, uint64_t off) {
    while (n) {
        ssize_t r = pread(fd, dst, n, (off_t)off);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; die("pread failed at %llu: %s", (unsigned long long)off, strerror(errno)); }
        dst += r; n -= r; off += r;
    }
}
// ---- packed expert files: each expert stored contiguously [gate|up|down] (one pread instead of three),
//      optionally split over two files on two different SSDs (key % 10 < split -> file 1) so both drives read in parallel
#define PK_HDR 16384
typedef struct { char magic[8]; uint64_t model_size; int32_t n_layer, n_exp, split, fidx, npack; uint64_t bytes; } PkHdr;
static char g_pack_path[2][1024]; static int g_npack, g_pack_split, g_pack_write;
static uint8_t *pk_file; static uint64_t *pk_off, pk_total[2];
typedef struct { int32_t t[3], pad; uint64_t rb[3], eb[3]; } LMeta; // per-layer expert layout, stored at offset 1024 of a pack header
typedef struct { int gt, ut, dt; size_t grb, urb, drb, uprel, drel, bytes; } ED;  // how to compute with an expert copy in a slot
static ED *EDP, *EDA; // primary / alternative layout per layer
static char g_alt_path[2][1024]; static int g_nalt, g_alt_rank = 2; static uint8_t *ak_file; static uint64_t *ak_off, ak_total[2];
static uint64_t g_alt_reads;
static size_t key_bytes(int key) { const Layer *L = &M.L[key / M.n_exp]; return L->gate_eb + L->up_eb + L->down_eb; }
static void pack_layout(void) {
    int nk = M.n_layer * M.n_exp; pk_file = malloc(nk); pk_off = malloc(sizeof(uint64_t) * nk);
    pk_total[0] = pk_total[1] = PK_HDR;
    for (int k = 0; k < nk; k++) {
        int f = (g_npack > 1 && (k % 10) < g_pack_split) ? 1 : 0;
        pk_file[k] = (uint8_t)f; pk_off[k] = pk_total[f]; pk_total[f] += (key_bytes(k) + 16383) & ~(uint64_t)16383;
    }
}
static void pack_check(void) {
    for (int f = 0; f < g_npack; f++) {
        int fd = open(g_pack_path[f], O_RDONLY); if (fd < 0) die("cannot open pack %s", g_pack_path[f]);
        PkHdr h; if (pread(fd, &h, sizeof h, 0) != (ssize_t)sizeof h) die("pack %s: short header", g_pack_path[f]);
        struct stat st; fstat(fd, &st); close(fd);
        if (memcmp(h.magic, "SSDPACK1", 8) || h.model_size != (uint64_t)g_size || h.n_layer != M.n_layer || h.n_exp != M.n_exp ||
            h.split != (g_npack > 1 ? g_pack_split : 0) || h.fidx != f || h.npack != g_npack || h.bytes != pk_total[f] || (uint64_t)st.st_size < pk_total[f])
            die("pack %s does not match this model / split (rebuild with --pack-write)", g_pack_path[f]);
    }
}
static void pack_write(const char *model) {
    int in = open(model, O_RDONLY); if (in < 0) die("open model"); fcntl(in, F_NOCACHE, 1);
    int out[2];
    for (int f = 0; f < g_npack; f++) {
        out[f] = open(g_pack_path[f], O_WRONLY | O_CREAT | O_TRUNC, 0644); if (out[f] < 0) die("cannot create %s", g_pack_path[f]);
        fcntl(out[f], F_NOCACHE, 1);
    }
    const int C = 16; size_t mx = 0; for (int l = 0; l < M.n_layer; l++) if (key_bytes(l * M.n_exp) > mx) mx = key_bytes(l * M.n_exp);
    uint8_t *buf = xmalloc(mx * C), *one = xmalloc(mx + 16384); double t0 = now_s(); uint64_t done = 0;
    for (int l = 0; l < M.n_layer; l++) {
        const Layer *L = &M.L[l];
        for (int e0 = 0; e0 < M.n_exp; e0 += C) {
            int c = M.n_exp - e0 < C ? M.n_exp - e0 : C;
            uint8_t *g = buf, *u = g + L->gate_eb * c, *d = u + L->up_eb * c;
            read_full(in, g, L->gate_eb * c, L->gate_off + (uint64_t)e0 * L->gate_eb);
            read_full(in, u, L->up_eb * c, L->up_off + (uint64_t)e0 * L->up_eb);
            read_full(in, d, L->down_eb * c, L->down_off + (uint64_t)e0 * L->down_eb);
            for (int i = 0; i < c; i++) {
                int key = l * M.n_exp + e0 + i; size_t kb = key_bytes(key), pad = (kb + 16383) & ~(size_t)16383;
                memcpy(one, g + i * L->gate_eb, L->gate_eb); memcpy(one + L->gate_eb, u + i * L->up_eb, L->up_eb);
                memcpy(one + L->gate_eb + L->up_eb, d + i * L->down_eb, L->down_eb); memset(one + kb, 0, pad - kb);
                if (pwrite(out[pk_file[key]], one, pad, (off_t)pk_off[key]) != (ssize_t)pad) die("pack write failed: %s", strerror(errno));
                done += pad;
            }
        }
        fprintf(stderr, "pack: layer %d/%d  %.1f GB  %.0f MB/s\n", l + 1, M.n_layer, done / 1e9, done / 1048576.0 / (now_s() - t0));
    }
    for (int f = 0; f < g_npack; f++) {
        PkHdr h; memset(&h, 0, sizeof h); memcpy(h.magic, "SSDPACK1", 8); h.model_size = g_size; h.n_layer = M.n_layer; h.n_exp = M.n_exp;
        h.split = g_npack > 1 ? g_pack_split : 0; h.fidx = f; h.npack = g_npack; h.bytes = pk_total[f];
        static uint8_t hb[PK_HDR]; memset(hb, 0, sizeof hb); memcpy(hb, &h, sizeof h);
        if (M.n_layer * (int)sizeof(LMeta) + 1024 > PK_HDR) die("too many layers for pack meta");
        for (int l = 0; l < M.n_layer; l++) { const Layer *L = &M.L[l]; LMeta m = { { L->gate_t, L->up_t, L->down_t }, 0, { L->gate_rb, L->up_rb, L->down_rb }, { L->gate_eb, L->up_eb, L->down_eb } };
            memcpy(hb + 1024 + l * sizeof(LMeta), &m, sizeof m); }
        if (pwrite(out[f], hb, PK_HDR, 0) != PK_HDR) die("pack header write failed");
        fsync(out[f]); close(out[f]);
        fprintf(stderr, "pack: wrote %s (%.2f GB)\n", g_pack_path[f], pk_total[f] / 1e9);
    }
    close(in);
}
static void ed_init(void) {
    EDP = calloc(M.n_layer, sizeof(ED));
    for (int l = 0; l < M.n_layer; l++) { const Layer *L = &M.L[l];
        EDP[l] = (ED){ L->gate_t, L->up_t, L->down_t, L->gate_rb, L->up_rb, L->down_rb, L->up_rel, L->gate_eb + L->up_eb, L->gate_eb + L->up_eb + L->down_eb }; }
}
// alternative (smaller) quant of the same model, packed by --pack-write on that GGUF: used for low-rank experts that miss the cache
static void alt_load(void) {
    EDA = calloc(M.n_layer, sizeof(ED)); static uint8_t hb[PK_HDR];
    for (int f = 0; f < g_nalt; f++) {
        int fd = open(g_alt_path[f], O_RDONLY); if (fd < 0) die("cannot open alt pack %s", g_alt_path[f]);
        if (pread(fd, hb, PK_HDR, 0) != PK_HDR) die("alt pack: short header"); close(fd);
        PkHdr h; memcpy(&h, hb, sizeof h);
        if (memcmp(h.magic, "SSDPACK1", 8) || h.n_layer != M.n_layer || h.n_exp != M.n_exp || h.npack != g_nalt || h.fidx != f || h.split != (g_nalt > 1 ? g_pack_split : 0))
            die("alt pack %s does not match (layers/experts/split)", g_alt_path[f]);
        if (f == 0) for (int l = 0; l < M.n_layer; l++) {
            LMeta m; memcpy(&m, hb + 1024 + l * sizeof(LMeta), sizeof m);
            if (!m.rb[0] || !m.rb[2] || m.eb[0] / m.rb[0] != (uint64_t)M.n_ff || m.eb[2] / m.rb[2] != (uint64_t)M.n_embd) die("alt pack: layer %d has no/odd layout meta", l);
            if (M.L[l].up_rel != M.L[l].gate_eb) die("alt pack: fused gate_up layouts not supported");
            EDA[l] = (ED){ m.t[0], m.t[1], m.t[2], m.rb[0], m.rb[1], m.rb[2], m.eb[0], m.eb[0] + m.eb[1], m.eb[0] + m.eb[1] + m.eb[2] };
            if (EDA[l].bytes > slot_bytes && slot_bytes) die("alt expert larger than a slot");
        }
        ak_total[f] = h.bytes;
    }
    int nk = M.n_layer * M.n_exp; ak_file = malloc(nk); ak_off = malloc(sizeof(uint64_t) * nk); uint64_t t[2] = { PK_HDR, PK_HDR };
    for (int k = 0; k < nk; k++) { int f = (g_nalt > 1 && (k % 10) < g_pack_split) ? 1 : 0; ak_file[k] = (uint8_t)f; ak_off[k] = t[f]; t[f] += (EDA[k / M.n_exp].bytes + 16383) & ~(uint64_t)16383; }
    for (int f = 0; f < g_nalt; f++) if (t[f] != ak_total[f]) die("alt pack %s: size mismatch", g_alt_path[f]);
    logi("alt pack: %d file(s); ranks >= %d that miss the cache are read in the smaller quant (%.2f MB instead of %.2f MB per expert)",
         g_nalt, g_alt_rank, EDA[0].bytes / 1048576.0, EDP[0].bytes / 1048576.0);
}
static void *io_thread(void *arg) {
    int fd = open((const char *)arg, O_RDONLY);
    if (fd < 0) die("io open failed");
    fcntl(fd, F_NOCACHE, 1); fcntl(fd, F_RDAHEAD, 0);
    int pfd[2] = { -1, -1 };
    for (int f = 0; f < g_npack; f++) { pfd[f] = open(g_pack_path[f], O_RDONLY); if (pfd[f] < 0) die("pack open failed"); fcntl(pfd[f], F_NOCACHE, 1); fcntl(pfd[f], F_RDAHEAD, 0); }
    int afd[2] = { -1, -1 };
    for (int f = 0; f < g_nalt; f++) { afd[f] = open(g_alt_path[f], O_RDONLY); if (afd[f] < 0) die("alt pack open failed"); fcntl(afd[f], F_NOCACHE, 1); fcntl(afd[f], F_RDAHEAD, 0); }
    for (;;) {
        pthread_mutex_lock(&cmu);
        while (rq_n == 0) pthread_cond_wait(&qcv, &cmu);
        int s = rq[rq_head]; rq_head = (rq_head + 1) % nslots; rq_n--;
        int key = slots[s].key, alt = slots[s].alt;
        pthread_mutex_unlock(&cmu);
        const Layer *L = &M.L[key / M.n_exp]; int e = key % M.n_exp;
        uint8_t *dst = slotmem + (size_t)s * slot_bytes;
        if (alt) {
            size_t nb = EDA[key / M.n_exp].bytes; read_full(afd[ak_file[key]], dst, nb, ak_off[key]);
            pthread_mutex_lock(&cmu); slots[s].state = S_READY; ST.bytes += nb; g_alt_reads++; pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu);
            continue;
        }
        if (g_npack) read_full(pfd[pk_file[key]], dst, L->gate_eb + L->up_eb + L->down_eb, pk_off[key]); else {
        read_full(fd, dst, L->gate_eb, L->gate_off + (uint64_t)e * L->gate_eb);
        read_full(fd, dst + L->gate_eb, L->up_eb, L->up_off + (uint64_t)e * L->up_eb);
        read_full(fd, dst + L->gate_eb + L->up_eb, L->down_eb, L->down_off + (uint64_t)e * L->down_eb); }
        pthread_mutex_lock(&cmu);
        slots[s].state = S_READY; ST.bytes += L->gate_eb + L->up_eb + L->down_eb;
        pthread_cond_broadcast(&ccv);
        pthread_mutex_unlock(&cmu);
    }
    return NULL;
}
// Returns slot or -1 if every slot is busy. Caller holds cmu.
static int acquire_locked(int key, int pin, int prefetch, int alt) {
    if (!prefetch) {
        kfreq[key]++;
        if (++g_nacc % ((uint64_t)32 * M.n_layer * M.n_used) == 0) for (int i = 0; i < M.n_layer * M.n_exp; i++) kfreq[i] >>= 1;
    }
    int s = slot_of[key];
    if (s >= 0) {
        slots[s].last = ++ctick; if (pin) slots[s].pins++;
        if (!prefetch) { g_last_src = pf_mark[key] ? (slots[s].state == S_READY ? 'p' : 'w') : (slots[s].state == S_READY ? 'c' : 'w');
                         ST.hits++; if (pf_mark[key]) { ST.pf_used++; pf_mark[key] = 0; } }
        return s;
    }
    int best = -1; uint64_t bl = UINT64_MAX;
    for (int i = 0; i < g_active; i++) {
        if (slots[i].pins || slots[i].state == S_LOADING) continue;
        uint64_t l = slots[i].state == S_EMPTY ? 0 : (g_evict ? ((uint64_t)(pf_mark[slots[i].key] ? 8 + kfreq[slots[i].key] : kfreq[slots[i].key]) << 40) + slots[i].last : slots[i].last);
        if (l < bl) { bl = l; best = i; if (!l) break; }
    }
    // the cache just shrank while many slots are pinned (prompt window): a demand read may borrow an idle slot above the
    // active range instead of waiting forever; the memory thread hands it back afterwards
    if (best < 0 && !prefetch) for (int i = g_active; i < nslots; i++) if (!slots[i].pins && slots[i].state != S_LOADING) { best = i; break; }
    if (best < 0) return -1;
    if (slots[best].state != S_EMPTY) { slot_of[slots[best].key] = -1; pf_mark[slots[best].key] = 0; }
    slots[best] = (Slot){ key, S_LOADING, pin ? 1 : 0, ++ctick, alt };
    slot_of[key] = best;
    if (prefetch) { rq[rq_tail] = best; rq_tail = (rq_tail + 1) % nslots; }
    else { rq_head = (rq_head + nslots - 1) % nslots; rq[rq_head] = best; } // demand reads jump the queue
    rq_n++;
    if (prefetch) { ST.pf_issued++; pf_mark[key] = 1; } else { ST.misses++; g_last_src = 's'; }
    pthread_cond_signal(&qcv);
    return best;
}
static int acquire2(int key, int alt) {
    pthread_mutex_lock(&cmu);
    int s;
    while ((s = acquire_locked(key, 1, 0, alt)) < 0) pthread_cond_wait(&ccv, &cmu);
    pthread_mutex_unlock(&cmu);
    return s;
}
static int acquire(int key) { return acquire2(key, 0); }
static void prefetch2(int key, int alt) {
    pthread_mutex_lock(&cmu);
    if (slot_of[key] < 0) acquire_locked(key, 0, 1, alt);
    pthread_mutex_unlock(&cmu);
}
static void wait_ready(int s) {
    pthread_mutex_lock(&cmu);
    if (slots[s].state == S_LOADING) {
        double t0 = now_s();
        while (slots[s].state == S_LOADING) pthread_cond_wait(&ccv, &cmu);
        ST.io_wait += now_s() - t0;
    }
    pthread_mutex_unlock(&cmu);
}
static void unpin(int s) {
    pthread_mutex_lock(&cmu); slots[s].pins--; pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu);
}
static void cache_init(const char *path, size_t cache_mb, size_t init_mb) {
    slot_bytes = 0;
    for (int l = 0; l < M.n_layer; l++) {
        size_t b = M.L[l].gate_eb + M.L[l].up_eb + M.L[l].down_eb;
        if (b > slot_bytes) slot_bytes = b;
    }
    slot_bytes = (slot_bytes + 16383) & ~(size_t)16383;
    nslots = (int)((cache_mb << 20) / slot_bytes);
    g_active = (int)((init_mb << 20) / slot_bytes); if (g_active > nslots) g_active = nslots; if (g_active < 1) g_active = 1;
    // anonymous mapping: pages are only counted when filled, and a slot range can be handed back to macOS (mmap MAP_FIXED over it)
    slotmem = mmap(NULL, (size_t)nslots * slot_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (slotmem == MAP_FAILED) die("cannot reserve expert cache (%zu MB)", cache_mb);
    slots = calloc(nslots, sizeof(Slot)); rq = calloc(nslots, sizeof(int));
    slot_of = malloc(sizeof(int) * M.n_layer * M.n_exp); pf_mark = calloc(M.n_layer * M.n_exp, sizeof(int)); kfreq = calloc(M.n_layer * M.n_exp, sizeof(uint32_t));
    for (int i = 0; i < M.n_layer * M.n_exp; i++) slot_of[i] = -1;
    static char pathbuf[2048]; snprintf(pathbuf, sizeof pathbuf, "%s", path);
    for (int i = 0; i < g_nio; i++) { pthread_t t; pthread_create(&t, NULL, io_thread, pathbuf); pthread_detach(t); }
}

// ---------------------------------------------------------------- elastic cache: follow free RAM while running
// A background thread checks free RAM / pressure / swap 4x a second. When other apps (a browser tab) need memory it hands
// cache slots back to macOS instead of letting the machine swap or the guard stop the answer; when RAM frees up again it
// grows back (up to the capacity set at start). Only idle slots (not pinned, not loading) are ever released.
static long long g_reserve_mb = 512; static int g_elastic = 1, g_min_slots = 32; static int g_cache_events;
static void slot_release(int i) { // caller holds cmu; slot i must be idle
    if (slots[i].state != S_EMPTY) { slot_of[slots[i].key] = -1; pf_mark[slots[i].key] = 0; }
    slots[i] = (Slot){ 0, S_EMPTY, 0, 0, 0 };
    void *a = slotmem + (size_t)i * slot_bytes;
    if (mmap(a, slot_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) madvise(a, slot_bytes, MADV_FREE);
}
static int cache_set_active(int want, const char *why, long long av) { // returns new active count
    if (want < g_min_slots) want = g_min_slots; if (want > nslots) want = nslots;
    pthread_mutex_lock(&cmu);
    int old = g_active; g_active = want;
    for (int i = want; i < nslots; i++) if (slots[i].state != S_EMPTY && !slots[i].pins && slots[i].state != S_LOADING) slot_release(i);
    pthread_cond_broadcast(&ccv);
    pthread_mutex_unlock(&cmu);
    if (want != old) { g_cache_events++;
        fprintf(stderr, "[ssdmoe] cache %s: %d -> %d slots (%.0f MB), free RAM %lld MB, pressure %d\n", why, old, want,
                want * (double)slot_bytes / 1048576.0, av, pressure_level()); }
    return want;
}
static void *mem_thread(void *arg) {
    (void)arg; double t_grow = 0, t_shrink = 0, t_swapshrink = -1e9; int ceil_slots = nslots; // ceiling learnt from swap pushback
    enum { W = 60 }; long long swh[W]; int wi = 0; for (int i = 0; i < W; i++) swh[i] = swap_used_mb(); // swap history, 15 s at 4 Hz
    const int step = (int)((128LL << 20) / slot_bytes) > 1 ? (int)((128LL << 20) / slot_bytes) : 1;
    for (;;) {
        usleep(250000);
        long long av = avail_mb(), sw = swap_used_mb(); int pl = pressure_level(); double t = now_s();
        swh[wi] = sw; wi = (wi + 1) % W;
        long long g15 = sw - swh[wi], g10 = sw - swh[(wi + W / 3) % W];               // swap growth over the last 15 s / 10 s
        if (g15 < 0) g15 = 0; if (g10 < 0) g10 = 0;
        int act = g_active;
        int low = av < g_reserve_mb / 2, crit = pl >= 4, swapping = g10 > 128;
        if ((low || crit || swapping) && act > g_min_slots && t - t_shrink > (swapping && !low && !crit ? 3.0 : 0.5)) {
            long long need = g_reserve_mb - av; if (need < 128) need = 128;           // free at least 128 MB per step
            if (swapping && g10 > need) need = g10;                                   // give back about what was pushed to swap
            int drop = (int)((need << 20) / slot_bytes); if (crit) drop *= 2;
            cache_set_active(act - drop, crit ? "shrink (pressure critical)" : low ? "shrink (low free RAM)" : "shrink (swap growing)", av);
            t_shrink = t_grow = t;
            if (swapping) { for (int i = 0; i < W; i++) swh[i] = sw;                   // measure afresh after giving memory back
                            ceil_slots = g_active; t_swapshrink = t; }                 // this size was too big: stay at or below it
        } else if (av > g_reserve_mb + 384 && pl < 4 && act < nslots && t - t_grow > 3.0 && g15 < 24 &&
                   (act < ceil_slots || t - t_swapshrink > 120.0)) {            // above the learnt ceiling only after 2 min without swap pushback

            // grow only while swap is quiet: the free-RAM number counts file cache that macOS may not give up
            long long room = av - g_reserve_mb - 256; int add = (int)((room << 20) / slot_bytes); if (add > step) add = step;
            if (act < ceil_slots && act + add > ceil_slots) add = ceil_slots - act;
            if (act >= ceil_slots) { ceil_slots = act + add; t_swapshrink = t - 60.0; } // probing above: next step needs another 1 min quiet
            if (add > 0) cache_set_active(act + add, "grow", av);
            t_grow = t;
        } else {
            pthread_mutex_lock(&cmu); // finish releases that were busy when the cache shrank
            for (int i = g_active; i < nslots; i++) if (slots[i].state != S_EMPTY && !slots[i].pins && slots[i].state != S_LOADING) slot_release(i);
            pthread_mutex_unlock(&cmu);
        }
    }
    return NULL;
}

// ---------------------------------------------------------------- compute
#define BMAX 256 // max prompt tokens per batched forward (each expert read once per batch)
static int g_batch = 256;
static FILE *g_trace; static int g_tok_no;
static int g_drop_rank = 0, g_pf_n = 0; // decode: ranks >= drop_rank are used only if already in RAM; prefetch at most pf_n experts per layer
static float g_skip_w = 0; static uint64_t g_skipped; // decode: skip experts below this routing weight unless already cached
static dispatch_queue_t gq;
// ---- v22 (2026-11-11, round 14): persistent spinning worker pool instead of dispatch_apply. GCD wakes threads per dispatch
//      (~20-50 us each, ~300 dispatches/token = 10-15 ms of a 50 ms token on the M2 Pro); spinning workers pick up a job in ~1-4 us.
//      Workers spin --spin-us (default 2000) after the last job, then sleep on a condvar so an idle engine burns no CPU.
#include <stdatomic.h>
typedef void (*par_fn)(void *, size_t);
static struct { par_fn fn; void *ctx; size_t n; _Atomic size_t next; _Atomic int done; _Atomic unsigned gen; int nth; _Atomic int sleepers;
                pthread_mutex_t mu; pthread_cond_t cv; int spin_us; } PP = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .spin_us = 2000 };
static int g_threads = 0; // 0 = auto (performance cores)
static void *pp_worker(void *a) {
    (void)a; unsigned seen = 0;
    for (;;) {
        double t0 = now_s(); int it = 0;
        while (atomic_load_explicit(&PP.gen, memory_order_acquire) == seen) {
            if ((++it & 255) == 0 && now_s() - t0 > PP.spin_us * 1e-6) {
                pthread_mutex_lock(&PP.mu); atomic_fetch_add(&PP.sleepers, 1);
                while (atomic_load(&PP.gen) == seen) pthread_cond_wait(&PP.cv, &PP.mu);
                atomic_fetch_sub(&PP.sleepers, 1); pthread_mutex_unlock(&PP.mu); break;
            }
            __asm__ volatile("yield");
        }
        seen = atomic_load_explicit(&PP.gen, memory_order_acquire);
        for (;;) { size_t i = atomic_fetch_add(&PP.next, 1); if (i >= PP.n) break; PP.fn(PP.ctx, i); }
        atomic_fetch_add_explicit(&PP.done, 1, memory_order_release);
    }
}
static void pool_start(void) {
    int nth = g_threads;
    if (nth <= 0) { int v = 0; size_t sz = sizeof v; if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &sz, NULL, 0) || v < 2) { sz = sizeof v; sysctlbyname("hw.physicalcpu", &v, &sz, NULL, 0); } nth = v > 1 ? v : 4; }
    if (nth > 32) nth = 32;
    PP.nth = nth; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_set_qos_class_np(&at, QOS_CLASS_USER_INTERACTIVE, 0);
    for (int t = 0; t < nth - 1; t++) { pthread_t th; pthread_create(&th, &at, pp_worker, NULL); pthread_detach(th); }
}
static void par_apply(size_t n, void *ctx, par_fn fn) { // called from the main thread only; fn must not call par_apply
    if (PP.nth <= 1 || n <= 1) { for (size_t i = 0; i < n; i++) fn(ctx, i); return; }
    PP.fn = fn; PP.ctx = ctx; PP.n = n; atomic_store(&PP.next, 0); atomic_store(&PP.done, 0);
    atomic_fetch_add_explicit(&PP.gen, 1, memory_order_release);
    if (atomic_load(&PP.sleepers) > 0) { pthread_mutex_lock(&PP.mu); pthread_cond_broadcast(&PP.cv); pthread_mutex_unlock(&PP.mu); }
    for (;;) { size_t i = atomic_fetch_add(&PP.next, 1); if (i >= n) break; fn(ctx, i); }
    while (atomic_load_explicit(&PP.done, memory_order_acquire) < PP.nth - 1) __asm__ volatile("yield");
}
#define dispatch_apply_f(n, q, c, f) par_apply((n), (c), (f))
static float *H, *XN, *QB, *KB, *VB, *AT, *TMP, *MOE, *GB, *UB, *LOGITS, *inv_freq;
static float *QKV, *ZB, *GTB, *SGB, *SUB, *SSM_S, *CONV_S; // qwen35moe
static float *RIN, *MLPB, *invf_swa, *invf_full; static __fp16 *KS, *VS, *KF, *VF; static int g_hi_past; // gemma4
static Q8 XQ[BMAX], AQ[BMAX], ACTQ[BMAX];
static __fp16 *KC, *VC;
static int n_past;

typedef struct {
    const uint8_t *base; size_t rowb; int type, nrows, ntok;
    const int *xmap; Q8 *x;                // x index = xmap ? xmap[l] : l
    float *out; int ostride;               // out[l*ostride + r]   (when acc == NULL)
    float *acc; const int *amap; const float *aw; int astride; // acc[amap[l]*astride + r] += aw[l]*dot
} RowJob;
#define CHR 32
static void rowjob_fn(void *c, size_t ci) {
    RowJob *j = c; int r0 = (int)ci * CHR, r1 = r0 + CHR < j->nrows ? r0 + CHR : j->nrows;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = j->base + (size_t)r * j->rowb;
        for (int l = 0; l < j->ntok; l++) {
            float v = dot_row(j->type, row, &j->x[j->xmap ? j->xmap[l] : l]);
            if (j->acc) j->acc[(size_t)j->amap[l] * j->astride + r] += j->aw[l] * v;
            else j->out[(size_t)l * j->ostride + r] = v;
        }
    }
}
static void run_rows(RowJob *j) { dispatch_apply_f((j->nrows + CHR - 1) / CHR, gq, j, rowjob_fn); }
typedef struct { RowJob j[4]; size_t start[5]; int n; } MultiJob;
static void multijob_fn(void *c, size_t ci) {
    MultiJob *m = c; int k = 0; while (k + 1 < m->n && ci >= m->start[k + 1]) k++;
    rowjob_fn(&m->j[k], ci - m->start[k]);
}
// several matmuls on the same input in ONE dispatch: decode does ~4 small matmuls per layer, and each separate
// dispatch pays a thread wake-up; fusing them keeps the cores busy (measured: attention matmuls ran at 33 vs 50 GB/s)
static void matmul_n(int n, const W *const *w, int T, Q8 *x, float *const *out, const int *ostride) {
    MultiJob m; m.n = n; m.start[0] = 0;
    for (int k = 0; k < n; k++) {
        m.j[k] = (RowJob){ w[k]->p, w[k]->rowb, w[k]->type, w[k]->n_out, T, NULL, x, out[k], ostride[k], NULL, NULL, NULL, 0 };
        m.start[k + 1] = m.start[k] + (w[k]->n_out + CHR - 1) / CHR;
    }
    dispatch_apply_f(m.start[n], gq, &m, multijob_fn);
}
static void matmul2(const W *a, float *oa, int sa, const W *b, float *ob, int sb, int T, Q8 *x) {
    const W *w[2] = { a, b }; float *o[2] = { oa, ob }; int st[2] = { sa, sb }; matmul_n(2, w, T, x, o, st);
}
static void matmul3(const W *a, float *oa, int sa, const W *b, float *ob, int sb, const W *c, float *oc, int sc, int T, Q8 *x) {
    const W *w[3] = { a, b, c }; float *o[3] = { oa, ob, oc }; int st[3] = { sa, sb, sc }; matmul_n(3, w, T, x, o, st);
}
static void matmul(const W *w, int T, Q8 *x, float *out, int ostride) {
    RowJob j = { w->p, w->rowb, w->type, w->n_out, T, NULL, x, out, ostride, NULL, NULL, NULL, 0 };
    run_rows(&j);
}
static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * ss * w[i];
}
static void rope(float *v, int pos) { // NEOX pairs over the first n_rot dims (partial rotary for qwen35moe)
    int half = M.n_rot / 2;
    for (int i = 0; i < half; i++) {
        float a = pos * inv_freq[i], c = cosf(a), s = sinf(a), x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s; v[i + half] = x0 * s + x1 * c;
    }
}
typedef struct { int l, T, pos0, nch, chl; float *scr; } AttnJob;
// One job = (token t, kv head, chunk of positions); it serves all G query heads that share the kv head, so every
// K/V row is read once per group. Each job keeps a partial softmax (max, sum, weighted V) that is merged afterwards.
#define GMAX 16
static void attn_fn(void *c, size_t ji) {
    AttnJob *a = c; const int G = M.n_head / M.n_kv, hd = M.hd;
    int ch = (int)(ji % a->nch), tk = (int)(ji / a->nch), t = tk / M.n_kv, kvh = tk % M.n_kv, pos = a->pos0 + t;
    int p0 = ch * a->chl, p1 = p0 + a->chl; if (p1 > pos + 1) p1 = pos + 1;
    float *out = a->scr + (size_t)ji * G * (hd + 2); // per head: [m, s, o[hd]]
    for (int g = 0; g < G; g++) { out[g * (hd + 2)] = -INFINITY; out[g * (hd + 2) + 1] = 0; memset(out + g * (hd + 2) + 2, 0, sizeof(float) * hd); }
    if (p0 >= p1) return;
    const float scale = 1.f / sqrtf((float)hd); const int n = p1 - p0;
    const float *q[GMAX]; for (int g = 0; g < G; g++) q[g] = QB + (size_t)t * M.qdim + (size_t)(kvh * G + g) * hd;
    float *sc = malloc(sizeof(float) * G * n);
    const size_t lstride = (size_t)M.ctx * M.kvdim;
    const __fp16 *Kb = KC + a->l * lstride + kvh * hd, *Vb = VC + a->l * lstride + kvh * hd;
    for (int p = 0; p < n; p++) {
        const __fp16 *k = Kb + (size_t)(p0 + p) * M.kvdim; float32x4_t acc[GMAX];
        for (int g = 0; g < G; g++) acc[g] = vdupq_n_f32(0);
        for (int d = 0; d < hd; d += 8) {
            float16x8_t kh = vld1q_f16((const float16_t *)(k + d)); float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh)), k1 = vcvt_high_f32_f16(kh);
            for (int g = 0; g < G; g++) acc[g] = vfmaq_f32(vfmaq_f32(acc[g], k0, vld1q_f32(q[g] + d)), k1, vld1q_f32(q[g] + d + 4));
        }
        for (int g = 0; g < G; g++) sc[g * n + p] = vaddvq_f32(acc[g]) * scale;
    }
    for (int g = 0; g < G; g++) {
        float *sg = sc + (size_t)g * n, mx = -INFINITY, sum = 0;
        for (int p = 0; p < n; p++) if (sg[p] > mx) mx = sg[p];
        for (int p = 0; p < n; p++) { sg[p] = expf(sg[p] - mx); sum += sg[p]; }
        out[g * (hd + 2)] = mx; out[g * (hd + 2) + 1] = sum;
    }
    for (int p = 0; p < n; p++) {
        const __fp16 *v = Vb + (size_t)(p0 + p) * M.kvdim;
        for (int d = 0; d < hd; d += 8) {
            float16x8_t vh = vld1q_f16((const float16_t *)(v + d)); float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh)), v1 = vcvt_high_f32_f16(vh);
            for (int g = 0; g < G; g++) {
                float *o = out + g * (hd + 2) + 2 + d; float32x4_t w = vdupq_n_f32(sc[(size_t)g * n + p]);
                vst1q_f32(o, vfmaq_f32(vld1q_f32(o), v0, w)); vst1q_f32(o + 4, vfmaq_f32(vld1q_f32(o + 4), v1, w));
            }
        }
    }
    free(sc);
}
static void attention(int kvl, int T, int pos0) { // writes AT[t][h*hd]
    const int G = M.n_head / M.n_kv, hd = M.hd, npos = pos0 + T;
    if (G > GMAX || hd % 8) die("attention: unsupported head layout");
    AttnJob a = { kvl, T, pos0, 1, npos, NULL };
    if (T * M.n_kv < 32) { a.chl = 256; if ((npos + 63) / 64 > a.chl) a.chl = (npos + 63) / 64; a.nch = (npos + a.chl - 1) / a.chl; } // decode: split positions
    size_t jobs = (size_t)T * M.n_kv * a.nch;
    a.scr = malloc(sizeof(float) * jobs * G * (hd + 2));
    dispatch_apply_f(jobs, gq, &a, attn_fn);
    for (int t = 0; t < T; t++) for (int h = 0; h < M.n_head; h++) {
        int kvh = h / G, g = h % G; float mx = -INFINITY, sum = 0; float *o = AT + (size_t)t * M.qdim + (size_t)h * hd;
        for (int c = 0; c < a.nch; c++) { float m = a.scr[(((size_t)t * M.n_kv + kvh) * a.nch + c) * G * (hd + 2) + g * (hd + 2)]; if (m > mx) mx = m; }
        memset(o, 0, sizeof(float) * hd);
        for (int c = 0; c < a.nch; c++) {
            const float *pc = a.scr + (((size_t)t * M.n_kv + kvh) * a.nch + c) * G * (hd + 2) + g * (hd + 2);
            if (pc[1] == 0) continue;
            float f = expf(pc[0] - mx); sum += pc[1] * f;
            for (int d = 0; d < hd; d++) o[d] += f * pc[2 + d];
        }
        float inv = 1.f / sum; for (int d = 0; d < hd; d++) o[d] *= inv;
    }
    free(a.scr);
}
typedef struct { const Layer *L; const float *xn; float *lg; } RouteJob;
static void route_fn(void *c, size_t ci) { // v23: router logits for 32 experts per job (2 MB of F32 per layer used to run serially on the main thread, x2 with the prefetch guess)
    RouteJob *j = c; int e0 = (int)ci * 32, e1 = e0 + 32 < M.n_exp ? e0 + 32 : M.n_exp;
    for (int e = e0; e < e1; e++) {
        const float *r = j->L->router + (size_t)e * M.n_embd, *xn = j->xn;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < M.n_embd; i += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(r + i), vld1q_f32(xn + i)); a1 = vfmaq_f32(a1, vld1q_f32(r + i + 4), vld1q_f32(xn + i + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(r + i + 8), vld1q_f32(xn + i + 8)); a3 = vfmaq_f32(a3, vld1q_f32(r + i + 12), vld1q_f32(xn + i + 12));
        }
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        if (j->L->router_b) s += j->L->router_b[e];
        j->lg[e] = s;
    }
}
static void route(const Layer *L, const float *xn, int *ids, float *ws) {
    float lg[512]; float mx = -INFINITY;
    RouteJob rj = { L, xn, lg }; par_apply((M.n_exp + 31) / 32, &rj, route_fn);
    for (int e = 0; e < M.n_exp; e++) if (lg[e] > mx) mx = lg[e];
    if (M.arch == 4 || M.arch == 5) { // bailingmoe2 / kimi-linear: sigmoid scores, +bias for selection, best n_egroup_used groups (sum of top-2), weights = scores renormalised * scale
        float pr[512], sel[512], gsc[64]; const int G = M.n_egroup, per = M.n_exp / G;
        for (int e = 0; e < M.n_exp; e++) { pr[e] = 1.f / (1.f + expf(-lg[e])); sel[e] = pr[e] + L->eb[e]; }
        if (G > 1) {
            for (int g = 0; g < G; g++) { float a = -INFINITY, b = -INFINITY; for (int e = g * per; e < (g + 1) * per; e++) { if (sel[e] > a) { b = a; a = sel[e]; } else if (sel[e] > b) b = sel[e]; } gsc[g] = a + b; }
            char keep[64] = {0};
            for (int k = 0; k < M.n_egroup_used; k++) { int bg = -1; for (int g = 0; g < G; g++) if (!keep[g] && (bg < 0 || gsc[g] > gsc[bg])) bg = g; keep[bg] = 1; }
            for (int g = 0; g < G; g++) if (!keep[g]) for (int e = g * per; e < (g + 1) * per; e++) sel[e] = -INFINITY;
        }
        float ts = 0;
        for (int k = 0; k < M.n_used; k++) { int best = 0; for (int e = 1; e < M.n_exp; e++) if (sel[e] > sel[best]) best = e; ids[k] = best; ws[k] = pr[best]; ts += pr[best]; sel[best] = -INFINITY; }
        if (ts < 6.103515625e-5f) ts = 6.103515625e-5f;
        for (int k = 0; k < M.n_used; k++) ws[k] = ws[k] / ts * M.wscale;
        return;
    }
    if (M.arch == 3) { // gpt-oss: top-k on raw logits, then softmax over the chosen k
        for (int k = 0; k < M.n_used; k++) { int best = 0; for (int e = 1; e < M.n_exp; e++) if (lg[e] > lg[best]) best = e; ids[k] = best; ws[k] = lg[best]; lg[best] = -INFINITY; }
        float m0 = ws[0], ts = 0; for (int k = 0; k < M.n_used; k++) { ws[k] = expf(ws[k] - m0); ts += ws[k]; }
        for (int k = 0; k < M.n_used; k++) ws[k] /= ts;
        return;
    }
    float sum = 0; for (int e = 0; e < M.n_exp; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
    for (int k = 0; k < M.n_used; k++) {
        int best = 0; for (int e = 1; e < M.n_exp; e++) if (lg[e] > lg[best]) best = e;
        ids[k] = best; ws[k] = lg[best] / sum; lg[best] = -1;
    }
    float ts = 0; for (int k = 0; k < M.n_used; k++) ts += ws[k];
    for (int k = 0; k < M.n_used; k++) ws[k] /= ts; // norm_topk_prob
    if (L->dscale) for (int k = 0; k < M.n_used; k++) ws[k] *= L->dscale[ids[k]]; // gemma4 per-expert output scale
}
static inline float gelu_t(float x) { return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x))); }
static inline float actf2(float g, float u) { // gated activation per architecture
    if (M.arch == 2) return gelu_t(g) * u;
    if (M.arch == 3) { float x = fminf(g, 7.f), y = fmaxf(-7.f, fminf(u, 7.f)); return x / (1.f + expf(-1.702f * x)) * (y + 1.f); } // swiglu_oai
    return g / (1.f + expf(-g)) * u;
}
typedef struct { const Layer *L; const uint8_t *base[16]; const ED *ed[16]; int kidx[16]; int n, m, sh; const float *w; float gs; } MJ;
#define SHQ 16 // ACTQ slot of the shared expert's activations (decode)
static void gu_fn(void *c, size_t ci) { // gate+up rows of several experts in one dispatch (decode)
    MJ *j = c; int per = M.n_ff / CHR;
    if (ci >= (size_t)j->m * 2 * per) { // shared expert gate/up rows ride along in the first dispatch
        size_t sc = ci - (size_t)j->m * 2 * per; int spr = M.sh_ff / CHR, sup = (int)(sc / spr), s0 = (int)(sc % spr) * CHR;
        const W *w = sup ? &j->L->sh_up : &j->L->sh_gate; float *so = sup ? SUB : SGB;
        for (int r = s0; r < s0 + CHR; r++) so[r] = dot_row(w->type, w->p + (size_t)r * w->rowb, &XQ[0]);
        return;
    }
    int k = j->kidx[ci / (2 * per)], up = (ci / per) % 2, r0 = (int)(ci % per) * CHR;
    const ED *d = j->ed[k]; const uint8_t *b = j->base[k] + (up ? d->uprel : 0); size_t rb = up ? d->urb : d->grb; int ty = up ? d->ut : d->gt;
    float *o = (up ? UB : GB) + (size_t)k * M.n_ff;
    for (int r = r0; r < r0 + CHR; r++) o[r] = dot_row(ty, b + (size_t)r * rb, &XQ[0]);
}
static void down_fn(void *c, size_t ci) { // down rows summed over all experts (decode)
    MJ *j = c; int r0 = (int)ci * CHR;
    for (int r = r0; r < r0 + CHR; r++) {
        float s = 0;
        for (int k = 0; k < j->n; k++) { const ED *d = j->ed[k]; s += j->w[k] * dot_row(d->dt, j->base[k] + d->drel + (size_t)r * d->drb, &ACTQ[k]); }
        if (j->sh) { const W *w = &j->L->sh_down; s += j->gs * dot_row(w->type, w->p + (size_t)r * w->rowb, &ACTQ[SHQ]); }
        MOE[r] = s;
    }
}
static inline float sigm(float x);
static void moe_decode(int l) {
    const Layer *L = &M.L[l]; int ids[16]; float ws[16]; MJ j; j.L = L; j.n = M.n_used; j.w = ws; j.sh = 0; j.gs = 0;
    int shpend = M.arch == 1 && M.sh_ff % CHR == 0; // shared expert still to do (folded into the dispatches below)
    route(L, M.arch == 2 ? RIN : XN, ids, ws);
    if (g_skip_w > 0 || g_drop_rank > 0) { // cache-aware top-k: drop low-weight / low-rank experts that would have to be read from SSD
        int n = 0; float ts = 0, tall = 0; for (int k = 0; k < M.n_used; k++) tall += ws[k]; // keep the router's total weight (Ling/Kimi scale it)
        pthread_mutex_lock(&cmu);
        for (int k = 0; k < M.n_used; k++) {
            int key = l * M.n_exp + ids[k], s = slot_of[key];
            int low = (g_skip_w > 0 && ws[k] < g_skip_w) || (g_drop_rank > 0 && k >= g_drop_rank);
            if (k > 0 && low && (s < 0 || slots[s].state != S_READY)) { g_skipped++; continue; }
            ids[n] = ids[k]; ws[n] = ws[k]; ts += ws[k]; n++;
        }
        pthread_mutex_unlock(&cmu);
        for (int k = 0; k < n; k++) ws[k] *= tall / ts;
        j.n = n;
    }
    if (g_trace) { fprintf(g_trace, "A %d %d", g_tok_no, l); for (int k = 0; k < M.n_used; k++) fprintf(g_trace, " %d", ids[k]); fprintf(g_trace, "\n"); }
    int sl[16], done[16] = {0}, left = j.n;
    char src[16];
    for (int k = 0; k < j.n; k++) { sl[k] = acquire2(l * M.n_exp + ids[k], g_nalt && k >= g_alt_rank); src[k] = g_last_src; j.base[k] = slotmem + (size_t)sl[k] * slot_bytes;
                                    j.ed[k] = slots[sl[k]].alt ? &EDA[l] : &EDP[l]; }
    if (g_viz) { fprintf(g_viz, "X %d %d", g_tok_no, l); for (int k = 0; k < j.n; k++) fprintf(g_viz, " %d:%c:%.3f", ids[k], src[k], ws[k]); fprintf(g_viz, "\n"); }
    while (left) { // compute whatever has arrived, then wait for the rest
        int m = 0;
        pthread_mutex_lock(&cmu);
        for (int k = 0; k < j.n; k++) if (!done[k] && slots[sl[k]].state == S_READY) j.kidx[m++] = k;
        if (!m) { double t0 = now_s(); while (!m) { pthread_cond_wait(&ccv, &cmu); for (int k = 0; k < j.n; k++) if (!done[k] && slots[sl[k]].state == S_READY) j.kidx[m++] = k; } ST.io_wait += now_s() - t0; }
        pthread_mutex_unlock(&cmu);
        j.m = m;
        dispatch_apply_f((size_t)m * 2 * (M.n_ff / CHR) + (shpend ? 2 * (M.sh_ff / CHR) : 0), gq, &j, gu_fn);
        if (shpend) {
            for (int f = 0; f < M.sh_ff; f++) SGB[f] = SGB[f] / (1.f + expf(-SGB[f])) * SUB[f];
            ACTQ[SHQ].n = M.sh_ff; q8_quant(&ACTQ[SHQ], SGB);
            j.gs = sigm(dot_f32(L->sh_inp, XN, M.n_embd)); j.sh = 1; shpend = 0;
        }
        for (int i = 0; i < m; i++) {
            int k = j.kidx[i]; float *gg = GB + (size_t)k * M.n_ff, *uu = UB + (size_t)k * M.n_ff;
            if (L->gate_b) { const float *gb = L->gate_b + (size_t)ids[k] * M.n_ff, *ub = L->up_b + (size_t)ids[k] * M.n_ff; for (int f = 0; f < M.n_ff; f++) { gg[f] += gb[f]; uu[f] += ub[f]; } }
            for (int f = 0; f < M.n_ff; f++) gg[f] = actf2(gg[f], uu[f]);
            ACTQ[k].n = M.n_ff; q8_quant(&ACTQ[k], gg); done[k] = 1; left--;
        }
    }
    dispatch_apply_f(M.n_embd / CHR, gq, &j, down_fn);
    if (L->down_b) for (int k = 0; k < j.n; k++) { const float *db = L->down_b + (size_t)ids[k] * M.n_embd; for (int r = 0; r < M.n_embd; r++) MOE[r] += ws[k] * db[r]; }
    for (int k = 0; k < j.n; k++) unpin(sl[k]);
}
static void moe_layer(int l, int T) {
    if (T == 1 && M.n_used <= 16) { moe_decode(l); return; }
    const Layer *L = &M.L[l];
    static int ecnt[512], etok[512][BMAX], order[512]; static float ew[512][BMAX];
    memset(ecnt, 0, sizeof(int) * M.n_exp);
    for (int t = 0; t < T; t++) {
        int ids[16]; float ws[16];
        route(L, (M.arch == 2 ? RIN : XN) + (size_t)t * M.n_embd, ids, ws);
        if (g_trace && T == 1) { fprintf(g_trace, "A %d %d", g_tok_no, l); for (int k = 0; k < M.n_used; k++) fprintf(g_trace, " %d", ids[k]); fprintf(g_trace, "\n"); }
        for (int k = 0; k < M.n_used; k++) { int e = ids[k]; etok[e][ecnt[e]] = t; ew[e][ecnt[e]] = ws[k]; ecnt[e]++; }
    }
    int m = 0; // cached experts first so their compute overlaps the reads of the missing ones
    for (int pass = 0; pass < 2; pass++)
        for (int e = 0; e < M.n_exp; e++)
            if (ecnt[e] && ((slot_of[l * M.n_exp + e] >= 0) == (pass == 0))) order[m++] = e;
    memset(MOE, 0, sizeof(float) * T * M.n_embd);
    int win = g_active / 2; if (win > 64) win = 64; if (win > m) win = m;
    int sl[512]; static char psrc[512];
    for (int i = 0; i < win; i++) { sl[i] = acquire(l * M.n_exp + order[i]); psrc[i] = g_last_src; }
    for (int i = 0; i < m; i++) {
        int e = order[i], n = ecnt[e];
        wait_ready(sl[i]);
        const uint8_t *base = slotmem + (size_t)sl[i] * slot_bytes; const ED *ed = slots[sl[i]].alt ? &EDA[l] : &EDP[l];
        RowJob g = { base, ed->grb, ed->gt, M.n_ff, n, etok[e], XQ, GB, M.n_ff, NULL, NULL, NULL, 0 };
        RowJob u = { base + ed->uprel, ed->urb, ed->ut, M.n_ff, n, etok[e], XQ, UB, M.n_ff, NULL, NULL, NULL, 0 };
        run_rows(&g); run_rows(&u);
        for (int k = 0; k < n; k++) {
            float *gg = GB + (size_t)k * M.n_ff, *uu = UB + (size_t)k * M.n_ff;
            if (L->gate_b) { const float *gb = L->gate_b + (size_t)e * M.n_ff, *ub = L->up_b + (size_t)e * M.n_ff; for (int f = 0; f < M.n_ff; f++) { gg[f] += gb[f]; uu[f] += ub[f]; } }
            for (int f = 0; f < M.n_ff; f++) gg[f] = actf2(gg[f], uu[f]);
            ACTQ[k].n = M.n_ff; q8_quant(&ACTQ[k], gg);
        }
        if (L->down_b) { const float *db = L->down_b + (size_t)e * M.n_embd; for (int k = 0; k < n; k++) { float *mo = MOE + (size_t)etok[e][k] * M.n_embd; for (int r = 0; r < M.n_embd; r++) mo[r] += ew[e][k] * db[r]; } }
        RowJob d = { base + ed->drel, ed->drb, ed->dt, M.n_embd, n, NULL, ACTQ, NULL, 0, MOE, etok[e], ew[e], M.n_embd };
        run_rows(&d);
        unpin(sl[i]);
        if (i + win < m) { sl[i + win] = acquire(l * M.n_exp + order[i + win]); psrc[i + win] = g_last_src; }
    }
    if (g_viz) { fprintf(g_viz, "Y %d %d", T, l); for (int i = 0; i < m; i++) fprintf(g_viz, " %d:%c:%d", order[i], psrc[i], ecnt[order[i]]); fprintf(g_viz, "\n"); }
}
static inline float sigm(float x) { return 1.f / (1.f + expf(-x)); }
static inline float32x4_t vexpq(float32x4_t x) { // NEON exp, rel err ~2e-7 (cephes-style)
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.7f));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f)); r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r); p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r); p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), vmulq_f32(r, r), p);
    int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), e));
}
static inline void silu_inplace(float *x, int n) { // x *= sigmoid(x)
    int i = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t v = vld1q_f32(x + i), d = vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(v))); vst1q_f32(x + i, vdivq_f32(v, d)); }
    for (; i < n; i++) x[i] = x[i] / (1.f + expf(-x[i]));
}
static inline void mul_silu(float *o, const float *z, int n) { // o *= silu(z)
    int i = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t v = vld1q_f32(z + i), d = vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(v))); vst1q_f32(o + i, vmulq_f32(vld1q_f32(o + i), vdivq_f32(v, d))); }
    for (; i < n; i++) o[i] *= z[i] / (1.f + expf(-z[i]));
}
typedef struct { const float *qkv; float *o; const float *g, *b; float *st; const Layer *L; const float *xn, *z; float *x, *cs; } DJ;
static void rmsnorm(float *o, const float *x, const float *w, int n, float eps);
static void l2norm(float *x, int n, float eps) { float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i]; ss = 1.f / sqrtf(ss + eps); for (int i = 0; i < n; i++) x[i] *= ss; }
static void conv_rows(const Layer *L, float *x, float *cs, int c0, int n) { // causal depthwise conv (kernel K) on channels c0..c0+n, rolling state, then SiLU
    const int K = M.conv_k;
    for (int c = c0; c < c0 + n; c++) {
        const float *w = L->conv + (size_t)c * K; float *sc = cs + (size_t)c * (K - 1), acc = x[c] * w[K - 1];
        for (int k = 0; k < K - 1; k++) acc += sc[k] * w[k];
        for (int k = 0; k < K - 2; k++) sc[k] = sc[k + 1];
        sc[K - 2] = x[c]; x[c] = acc;
    }
    silu_inplace(x + c0, n);
}
static void delta_fn(void *c, size_t h);
static void group_fn(void *c, size_t g) { // one q/k head group: its conv/SiLU/l2norm, then the delta rule for every value head that reads it
    DJ *j = c; const int S = M.d_state, G = M.n_group;
    conv_rows(j->L, j->x, j->cs, (int)g * S, S); conv_rows(j->L, j->x, j->cs, G * S + (int)g * S, S);
    float *q = j->x + g * S, *k = j->x + G * S + g * S; const float qs = 1.f / sqrtf((float)S);
    l2norm(q, S, M.eps); l2norm(k, S, M.eps); for (int i = 0; i < S; i++) q[i] *= qs;
    for (int h = (int)g; h < M.dt_rank; h += G) { conv_rows(j->L, j->x, j->cs, 2 * G * S + h * S, S); delta_fn(c, h); }
}
static void delta_fn(void *c, size_t h) { // gated delta rule for one value head: S = S*exp(g); S += k (beta (v - S k))^T; o = S q
    DJ *j = c; const int S = M.d_state, kh = (int)h % M.n_group;
    const float *q = j->qkv + kh * S, *k = j->qkv + M.n_group * S + kh * S, *v = j->qkv + 2 * M.n_group * S + h * S;
    float *st = j->st + h * (size_t)S * S, *o = j->o + h * S; float dec, beta;
    if (j->L) { // per-head alpha/beta projections + gate, computed here so they run in parallel
        const Layer *L = j->L;
        beta = sigm(dot_f32(L->beta + h * (size_t)M.n_embd, j->xn, M.n_embd));
        float a = dot_f32(L->alpha + h * (size_t)M.n_embd, j->xn, M.n_embd) + L->dt_bias[h];
        dec = expf((a > 20.f ? a : log1pf(expf(a))) * L->ssm_a[h]);
    } else { dec = expf(j->g[h]); beta = j->b[h]; }
    const float32x4_t vd = vdupq_n_f32(dec);
    for (int i = 0; i < S; i++) {
        float *row = st + (size_t)i * S; float32x4_t a = vdupq_n_f32(0);
        for (int x = 0; x < S; x += 4) { float32x4_t r = vmulq_f32(vld1q_f32(row + x), vd); vst1q_f32(row + x, r); a = vfmaq_f32(a, r, vld1q_f32(k + x)); }
        const float d = (v[i] - vaddvq_f32(a)) * beta; const float32x4_t dd = vdupq_n_f32(d); float32x4_t ao = vdupq_n_f32(0);
        for (int x = 0; x < S; x += 4) { float32x4_t r = vfmaq_f32(vld1q_f32(row + x), vld1q_f32(k + x), dd); vst1q_f32(row + x, r); ao = vfmaq_f32(ao, r, vld1q_f32(q + x)); }
        o[i] = vaddvq_f32(ao);
    }
    if (j->L) { rmsnorm(o, o, j->L->ssm_norm, S, M.eps); mul_silu(o, j->z + h * S, S); } // gated RMSNorm: norm(o_h) * silu(z_h)
}
static void lin_attn(const Layer *L, int T) { // qwen35moe gated delta net layer; result in TMP
    const int S = M.d_state, K = M.conv_k, C = M.conv_ch, HV = M.dt_rank;
    matmul2(&L->qkv, QKV, C, &L->zg, ZB, M.d_inner, T, XQ);
    float *cs = CONV_S + (size_t)L->kvl * (K - 1) * C, *st = SSM_S + (size_t)L->kvl * HV * S * S;
    (void)K; (void)C;
    for (int t = 0; t < T; t++) {
        const float *xn = XN + (size_t)t * M.n_embd;
        float *x = QKV + (size_t)t * C;
        float *o = AT + (size_t)t * M.qdim; DJ dj = { x, o, NULL, NULL, st, L, xn, ZB + (size_t)t * M.d_inner, x, cs };
        dispatch_apply_f(M.n_group, gq, &dj, group_fn); // conv, SiLU, l2norm and delta rule in one dispatch
        q8_quant(&AQ[t], o);
    }
    matmul(&L->sout, T, AQ, TMP, M.n_embd);
}
static void shared_expert(const Layer *L, int T) { // MOE += sigmoid(g . x) * down(silu(gate x) * up x)
    matmul2(&L->sh_gate, SGB, M.sh_ff, &L->sh_up, SUB, M.sh_ff, T, XQ);
    for (int t = 0; t < T; t++) {
        float *gg = SGB + (size_t)t * M.sh_ff, *uu = SUB + (size_t)t * M.sh_ff;
        for (int f = 0; f < M.sh_ff; f++) gg[f] = gg[f] / (1.f + expf(-gg[f])) * uu[f];
        q8_quant(&ACTQ[t], gg);
    }
    matmul(&L->sh_down, T, ACTQ, TMP, M.n_embd);
    for (int t = 0; t < T; t++) {
        float gs = sigm(dot_f32(L->sh_inp, XN + (size_t)t * M.n_embd, M.n_embd));
        for (int i = 0; i < M.n_embd; i++) MOE[(size_t)t * M.n_embd + i] += gs * TMP[(size_t)t * M.n_embd + i];
    }
}
// ---- trimmed output head: only the token ids listed in --vocab-keep are scored (others get -inf); the compact
//      head is written once to <keepfile>.head and mmapped, so ~45% of the 417 MB head never has to stay in RAM
static int g_vk_n; static int *g_vk_ids; static W g_outk; static float *g_logk;
static void out_logits(void) {
    if (!g_vk_n) { matmul(&M.out, 1, XQ, LOGITS, M.vocab); return; }
    matmul(&g_outk, 1, XQ, g_logk, g_vk_n);
    for (int i = 0; i < M.vocab; i++) LOGITS[i] = -1e30f;
    for (int i = 0; i < g_vk_n; i++) LOGITS[g_vk_ids[i]] = g_logk[i];
}
static void vocab_trim(const char *keep) {
    FILE *f = fopen(keep, "r"); if (!f) die("cannot open %s", keep);
    g_vk_ids = malloc(sizeof(int) * M.vocab); int v, last = -1;
    while (fscanf(f, "%d", &v) == 1) { if (v < 0 || v >= M.out.n_out || v <= last) die("vocab-keep: ids must be ascending and < %d", M.out.n_out); g_vk_ids[g_vk_n++] = last = v; }
    fclose(f);
    char hp[1100]; snprintf(hp, sizeof hp, "%s.head", keep);
    size_t rb = M.out.rowb, need = 4096 + (size_t)g_vk_n * rb;
    struct stat st; int ok = stat(hp, &st) == 0 && (size_t)st.st_size == need;
    if (ok) { int fd = open(hp, O_RDONLY); uint64_t h[2] = {0}; if (pread(fd, h, 16, 0) != 16 || h[0] != (uint64_t)g_size || h[1] != (uint64_t)g_vk_n) ok = 0; close(fd); }
    if (!ok) { // build: copy the kept rows (read with F_NOCACHE so the full head is not pulled into the page cache)
        int in = open(g_path_model, O_RDONLY); fcntl(in, F_NOCACHE, 1);
        int out = open(hp, O_WRONLY | O_CREAT | O_TRUNC, 0644); if (out < 0) die("cannot create %s", hp);
        static uint8_t hb[4096]; uint64_t h[2] = { g_size, (uint64_t)g_vk_n }; memcpy(hb, h, 16); if (pwrite(out, hb, 4096, 0) != 4096) die("head write");
        uint64_t base = (uint64_t)(M.out.p - g_map); const int CH = 4096; uint8_t *buf = xmalloc((size_t)CH * rb), *ob = xmalloc((size_t)CH * rb);
        size_t w = 4096; int j = 0;
        for (int r0 = 0; r0 < M.out.n_out; r0 += CH) {
            int c = M.out.n_out - r0 < CH ? M.out.n_out - r0 : CH, m = 0;
            read_full(in, buf, (size_t)c * rb, base + (uint64_t)r0 * rb);
            while (j < g_vk_n && g_vk_ids[j] < r0 + c) { memcpy(ob + (size_t)m * rb, buf + (size_t)(g_vk_ids[j] - r0) * rb, rb); m++; j++; }
            if (m && pwrite(out, ob, (size_t)m * rb, (off_t)w) != (ssize_t)((size_t)m * rb)) die("head write");
            w += (size_t)m * rb;
        }
        fsync(out); close(out); close(in); free(buf); free(ob);
        logi("vocab-keep: built %s (%d of %d rows, %.0f MB)", hp, g_vk_n, M.out.n_out, (double)need / 1048576.0);
    }
    int fd = open(hp, O_RDONLY); uint8_t *mp = mmap(NULL, need, PROT_READ, MAP_SHARED, fd, 0); if (mp == MAP_FAILED) die("mmap head");
    g_outk = M.out; g_outk.p = mp + 4096; g_outk.n_out = g_vk_n;
    M.dense_bytes -= (uint64_t)M.out.rowb * M.out.n_out; M.dense_bytes += (uint64_t)g_vk_n * rb;
    M.out = g_outk; // prefetch / residency scans now cover only the compact head
    g_logk = xmalloc(sizeof(float) * g_vk_n);
    logi("vocab-keep: scoring %d of %d tokens (head %.0f MB instead of %.0f MB)", g_vk_n, M.vocab, g_vk_n * (double)rb / 1048576.0, M.vocab * (double)rb / 1048576.0);
}
static int g_prefetch = 1, g_pf_depth = 1, g_pf_mode = 1; // mode 0 early+late, 1 early only, 2 late only
static int guess(int l, const float *h, int *ids) { // route layer l from residual state h (prefetch prediction); returns #experts worth prefetching
    float xn[8192], ws[16];
    if (M.arch == 2) { // gemma4 router input: rms_norm(h) / sqrt(n_embd) * scale
        float ss = 0; for (int i = 0; i < M.n_embd; i++) ss += h[i] * h[i];
        ss = 1.f / sqrtf(ss / M.n_embd + M.eps) / sqrtf((float)M.n_embd);
        for (int i = 0; i < M.n_embd; i++) xn[i] = h[i] * ss * M.L[l].rscale[i];
    } else rmsnorm(xn, h, M.L[l].ffn_norm, M.n_embd, M.eps);
    route(&M.L[l], xn, ids, ws);
    int n = M.n_used; if (g_skip_w > 0) { n = 1; while (n < M.n_used && ws[n] >= g_skip_w * 0.7f) n++; } // small margin: guesses are noisy
    if (g_pf_n > 0 && n > g_pf_n) n = g_pf_n;
    return n;
}
static void forward_gemma(const int *tok, int T, int want_logits);
static void forward_oss(const int *tok, int T, int want_logits);
static void forward_ling(const int *tok, int T, int want_logits);
static void forward_kimi(const int *tok, int T, int want_logits);
static void forward(const int *tok, int T, int want_logits) {
    if (M.arch == 2) { forward_gemma(tok, T, want_logits); return; }
    if (M.arch == 3) { forward_oss(tok, T, want_logits); return; }
    if (M.arch == 4) { forward_ling(tok, T, want_logits); return; }
    if (M.arch == 5) { forward_kimi(tok, T, want_logits); return; }
    int pos0 = n_past;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, H + (size_t)t * M.n_embd, M.n_embd);
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; double ta = now_s();
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * M.n_embd, H + (size_t)t * M.n_embd, L->attn_norm, M.n_embd, M.eps); q8_quant(&XQ[t], XN + (size_t)t * M.n_embd); }
        if (L->lin) lin_attn(L, T);
        else {
        if (M.arch == 1) matmul3(&L->q, QKV, 2 * M.qdim, &L->k, KB, M.kvdim, &L->v, VB, M.kvdim, T, XQ);
        else matmul3(&L->q, QB, M.qdim, &L->k, KB, M.kvdim, &L->v, VB, M.kvdim, T, XQ);
        if (M.arch == 1) { // joint [q | gate] projection per head
            for (int t = 0; t < T; t++) for (int h = 0; h < M.n_head; h++) {
                memcpy(QB + (size_t)t * M.qdim + h * M.hd, QKV + (size_t)t * 2 * M.qdim + h * 2 * M.hd, sizeof(float) * M.hd);
                memcpy(GTB + (size_t)t * M.qdim + h * M.hd, QKV + (size_t)t * 2 * M.qdim + h * 2 * M.hd + M.hd, sizeof(float) * M.hd);
            }
        }
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < M.n_head; h++) { float *q = QB + (size_t)t * M.qdim + h * M.hd; rmsnorm(q, q, L->q_norm, M.hd, M.eps); rope(q, pos0 + t); }
            for (int h = 0; h < M.n_kv; h++) { float *k = KB + (size_t)t * M.kvdim + h * M.hd; rmsnorm(k, k, L->k_norm, M.hd, M.eps); rope(k, pos0 + t); }
            __fp16 *kc = KC + ((size_t)L->kvl * M.ctx + pos0 + t) * M.kvdim, *vc = VC + ((size_t)L->kvl * M.ctx + pos0 + t) * M.kvdim;
            for (int i = 0; i < M.kvdim; i++) { kc[i] = (__fp16)KB[(size_t)t * M.kvdim + i]; vc[i] = (__fp16)VB[(size_t)t * M.kvdim + i]; }
        }
        attention(L->kvl, T, pos0);
        if (M.arch == 1) for (size_t i = 0; i < (size_t)T * M.qdim; i++) AT[i] *= sigm(GTB[i]); // output gate
        for (int t = 0; t < T; t++) q8_quant(&AQ[t], AT + (size_t)t * M.qdim);
        matmul(&L->o, T, AQ, TMP, M.n_embd);
        }
        for (int i = 0; i < T * M.n_embd; i++) H[i] += TMP[i];
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * M.n_embd, H + (size_t)t * M.n_embd, L->ffn_norm, M.n_embd, M.eps); q8_quant(&XQ[t], XN + (size_t)t * M.n_embd); }
        double tm = now_s(); ST.t_attn += tm - ta;
        if (g_prefetch && g_pf_mode != 2 && T == 1) for (int dl = 1; dl <= g_pf_depth && l + dl < M.n_layer; dl++) { // early guess: IO overlaps this layer's MoE
            int ids[16], n = guess(l + dl, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + dl) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        moe_layer(l, T);
        if (M.arch == 1 && !(T == 1 && M.n_used <= 16 && M.sh_ff % CHR == 0)) shared_expert(L, T); // decode: folded into moe_decode
        for (int i = 0; i < T * M.n_embd; i++) H[i] += MOE[i];
        double tr = now_s(); ST.t_moe += tr - tm;
        if (g_prefetch && g_pf_mode != 1 && T == 1 && l + 1 < M.n_layer) { // guess next layer's experts from the current state
            int ids[16], n = guess(l + 1, H, ids); // refined guess from the post-MoE state
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        ST.t_route += now_s() - tr;
    }
    n_past += T; if (T == 1) g_tok_no++;
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * M.n_embd, M.out_norm, M.n_embd, M.eps);
        q8_quant(&XQ[0], XN);
        out_logits(); ST.t_out += now_s() - to;
    }
}

// ---------------------------------------------------------------- gemma4 (arch 2)
static void rms_plain(float *o, const float *x, int n, float eps) {
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.f / sqrtf(ss / n + eps); for (int i = 0; i < n; i++) o[i] = x[i] * ss;
}
static void rope_g(float *v, int pos, int hd, const float *invf) { // NEOX over the whole head
    int half = hd / 2;
    for (int i = 0; i < half; i++) {
        float a = pos * invf[i], c = cosf(a), s = sinf(a), x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s; v[i + half] = x0 * s + x1 * c;
    }
}
typedef struct { const __fp16 *K, *V; int kvd, hd, nkv, ring, win, T, pos0, nch, chl, qd; float *scr, scale; const float *sinks; } GAJ;
static void gattn_fn(void *c, size_t ji) {
    GAJ *a = c; const int G = M.n_head / a->nkv, hd = a->hd;
    int ch = (int)(ji % a->nch), tk = (int)(ji / a->nch), t = tk / a->nkv, kvh = tk % a->nkv, pos = a->pos0 + t;
    int lo = a->win ? pos - a->win + 1 : 0; if (lo < 0) lo = 0;
    int p0 = lo + ch * a->chl, p1 = p0 + a->chl; if (p1 > pos + 1) p1 = pos + 1;
    float *out = a->scr + (size_t)ji * G * (hd + 2);
    for (int g = 0; g < G; g++) { out[g * (hd + 2)] = -INFINITY; out[g * (hd + 2) + 1] = 0; memset(out + g * (hd + 2) + 2, 0, sizeof(float) * hd); }
    if (p0 >= p1) return;
    const int n = p1 - p0; const float *q[GMAX];
    for (int g = 0; g < G; g++) q[g] = QB + (size_t)t * a->qd + (size_t)(kvh * G + g) * hd;
    float *sc = malloc(sizeof(float) * G * n);
    for (int p = 0; p < n; p++) {
        int pp = p0 + p, row = a->ring ? pp % a->ring : pp;
        const __fp16 *k = a->K + (size_t)row * a->kvd + kvh * hd; float32x4_t acc[GMAX];
        for (int g = 0; g < G; g++) acc[g] = vdupq_n_f32(0);
        for (int d = 0; d < hd; d += 8) {
            float16x8_t kh = vld1q_f16((const float16_t *)(k + d)); float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kh)), k1 = vcvt_high_f32_f16(kh);
            for (int g = 0; g < G; g++) acc[g] = vfmaq_f32(vfmaq_f32(acc[g], k0, vld1q_f32(q[g] + d)), k1, vld1q_f32(q[g] + d + 4));
        }
        for (int g = 0; g < G; g++) sc[g * n + p] = vaddvq_f32(acc[g]) * a->scale; // gemma4 1.0, gpt-oss 1/sqrt(hd)
    }
    for (int g = 0; g < G; g++) {
        float *sg = sc + (size_t)g * n, mx = -INFINITY, sum = 0;
        for (int p = 0; p < n; p++) if (sg[p] > mx) mx = sg[p];
        for (int p = 0; p < n; p++) { sg[p] = expf(sg[p] - mx); sum += sg[p]; }
        out[g * (hd + 2)] = mx; out[g * (hd + 2) + 1] = sum;
    }
    for (int p = 0; p < n; p++) {
        int pp = p0 + p, row = a->ring ? pp % a->ring : pp;
        const __fp16 *v = a->V + (size_t)row * a->kvd + kvh * hd;
        for (int d = 0; d < hd; d += 8) {
            float16x8_t vh = vld1q_f16((const float16_t *)(v + d)); float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vh)), v1 = vcvt_high_f32_f16(vh);
            for (int g = 0; g < G; g++) {
                float *o = out + g * (hd + 2) + 2 + d; float32x4_t w = vdupq_n_f32(sc[(size_t)g * n + p]);
                vst1q_f32(o, vfmaq_f32(vld1q_f32(o), v0, w)); vst1q_f32(o + 4, vfmaq_f32(vld1q_f32(o + 4), v1, w));
            }
        }
    }
    free(sc);
}
static void gattention(const Layer *L, int T, int pos0) { // writes AT[t][h*hd] (stride n_head*hd)
    const int hd = L->hdl, nkv = L->nkvl, G = M.n_head / nkv, qd = M.n_head * hd, kvd = nkv * hd;
    GAJ a; a.hd = hd; a.nkv = nkv; a.kvd = kvd; a.T = T; a.pos0 = pos0; a.qd = qd; a.sinks = L->sinks; a.scale = M.arch == 3 ? 1.f / sqrtf((float)hd) : 1.f;
    if (L->swa) { a.K = KS + (size_t)L->kvl * M.ring * kvd; a.V = VS + (size_t)L->kvl * M.ring * kvd; a.ring = M.ring; a.win = M.swa_win; }
    else { a.K = KF + (size_t)L->kvl * M.ctx * kvd; a.V = VF + (size_t)L->kvl * M.ctx * kvd; a.ring = 0; a.win = 0; }
    if (G > GMAX || hd % 8) die("attention: unsupported head layout");
    int span = pos0 + T; if (a.win && span > a.win) span = a.win;
    a.nch = 1; a.chl = pos0 + T;
    if (T * nkv < 32) { a.chl = 256; if ((span + 63) / 64 > a.chl) a.chl = (span + 63) / 64; a.nch = (span + a.chl - 1) / a.chl; }
    size_t jobs = (size_t)T * nkv * a.nch;
    a.scr = malloc(sizeof(float) * jobs * G * (hd + 2));
    dispatch_apply_f(jobs, gq, &a, gattn_fn);
    for (int t = 0; t < T; t++) for (int h = 0; h < M.n_head; h++) {
        int kvh = h / G, g = h % G; float mx = -INFINITY, sum = 0; float *o = AT + (size_t)t * qd + (size_t)h * hd;
        for (int c = 0; c < a.nch; c++) { float m = a.scr[(((size_t)t * nkv + kvh) * a.nch + c) * G * (hd + 2) + g * (hd + 2)]; if (m > mx) mx = m; }
        if (a.sinks && a.sinks[h] > mx) mx = a.sinks[h];
        memset(o, 0, sizeof(float) * hd);
        for (int c = 0; c < a.nch; c++) {
            const float *pc = a.scr + (((size_t)t * nkv + kvh) * a.nch + c) * G * (hd + 2) + g * (hd + 2);
            if (pc[1] == 0) continue;
            float f = expf(pc[0] - mx); sum += pc[1] * f;
            for (int d = 0; d < hd; d++) o[d] += f * pc[2 + d];
        }
        if (a.sinks) sum += expf(a.sinks[h] - mx); // attention sink: an extra logit that takes probability mass, no value
        float inv = 1.f / sum; for (int d = 0; d < hd; d++) o[d] *= inv;
    }
    free(a.scr);
}
static void ffn_silu(const Layer *L, int T, float *out) { // out = down(silu(gate x) * up x), x = XQ; sizes from the weights
    const int ff = L->sh_gate.n_out;
    matmul2(&L->sh_gate, SGB, ff, &L->sh_up, SUB, ff, T, XQ);
    for (int t = 0; t < T; t++) {
        float *gg = SGB + (size_t)t * ff, *uu = SUB + (size_t)t * ff;
        for (int f = 0; f < ff; f++) gg[f] = gg[f] / (1.f + expf(-gg[f])) * uu[f];
        ACTQ[t].n = ff; q8_quant(&ACTQ[t], gg);
    }
    matmul(&L->sh_down, T, ACTQ, out, M.n_embd);
}
static void forward_ling(const int *tok, int T, int want_logits) {
    const int pos0 = n_past, E = M.n_embd, qd = M.qdim, kvd = M.kvdim, hd = M.hd;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, H + (size_t)t * E, E);
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; double ta = now_s();
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->attn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        matmul(&L->qkv, T, XQ, QKV, qd + 2 * kvd);
        for (int t = 0; t < T; t++) {
            const float *x = QKV + (size_t)t * (qd + 2 * kvd); float *q = QB + (size_t)t * qd, *k = KB + (size_t)t * kvd, *v = VB + (size_t)t * kvd;
            memcpy(q, x, sizeof(float) * qd); memcpy(k, x + qd, sizeof(float) * kvd); memcpy(v, x + qd + kvd, sizeof(float) * kvd);
            for (int h = 0; h < M.n_head; h++) { rmsnorm(q + h * hd, q + h * hd, L->q_norm, hd, M.eps); rope(q + h * hd, pos0 + t); }
            for (int h = 0; h < M.n_kv; h++) { rmsnorm(k + h * hd, k + h * hd, L->k_norm, hd, M.eps); rope(k + h * hd, pos0 + t); }
            __fp16 *kc = KC + ((size_t)L->kvl * M.ctx + pos0 + t) * kvd, *vc = VC + ((size_t)L->kvl * M.ctx + pos0 + t) * kvd;
            for (int i = 0; i < kvd; i++) { kc[i] = (__fp16)k[i]; vc[i] = (__fp16)v[i]; }
        }
        attention(L->kvl, T, pos0);
        for (int t = 0; t < T; t++) q8_quant(&AQ[t], AT + (size_t)t * qd);
        matmul(&L->o, T, AQ, TMP, E);
        for (int i = 0; i < T * E; i++) H[i] += TMP[i];
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->ffn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        double tm = now_s(); ST.t_attn += tm - ta;
        if (L->dense) { ffn_silu(L, T, TMP); for (int i = 0; i < T * E; i++) H[i] += TMP[i]; ST.t_moe += now_s() - tm; continue; }
        if (g_prefetch && g_pf_mode != 2 && T == 1) for (int dl = 1; dl <= g_pf_depth && l + dl < M.n_layer; dl++) {
            if (M.L[l + dl].dense) continue;
            int ids[16], n = guess(l + dl, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + dl) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        moe_layer(l, T);
        ffn_silu(L, T, TMP); // shared expert (no gate scalar)
        for (int i = 0; i < T * E; i++) H[i] += MOE[i] + TMP[i];
        double tr = now_s(); ST.t_moe += tr - tm;
        if (g_prefetch && g_pf_mode != 1 && T == 1 && l + 1 < M.n_layer && !M.L[l + 1].dense) {
            int ids[16], n = guess(l + 1, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        ST.t_route += now_s() - tr;
    }
    n_past += T; if (T == 1) g_tok_no++;
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * E, M.out_norm, E, M.eps);
        q8_quant(&XQ[0], XN);
        out_logits(); ST.t_out += now_s() - to;
    }
}
// ---- kimi-linear
static size_t g_ssm_floats, g_conv_floats; // recurrent state sizes (reset)
static float *KQ, *KK, *KDV, *FA, *G1, *GA, *G2, *BET, *KVA, *QABS; static __fp16 *MLAC; static Q8 HQ[64], HL[64], SQ[BMAX];
typedef struct { const float *q, *k, *v, *g; float *st, *o; } KJ;
static void kda_fn(void *c, size_t h) { // KDA delta rule for one head: S[v][k] *= exp(g[k]); S += (beta (v - S k)) k^T; o = S q
    KJ *j = c; const int S = M.kda_hd; const float *q = j->q + h * S, *k = j->k + h * S, *v = j->v + h * S, *g = j->g + h * S;
    float *st = j->st + h * (size_t)S * S, *o = j->o + h * S; float eg[256];
    for (int x = 0; x < S; x++) eg[x] = expf(g[x]);
    for (int i = 0; i < S; i++) {
        float *row = st + (size_t)i * S; float32x4_t a = vdupq_n_f32(0);
        for (int x = 0; x < S; x += 4) { float32x4_t r = vmulq_f32(vld1q_f32(row + x), vld1q_f32(eg + x)); vst1q_f32(row + x, r); a = vfmaq_f32(a, r, vld1q_f32(k + x)); }
        const float d = (v[i] - vaddvq_f32(a)) * BET[h]; const float32x4_t dd = vdupq_n_f32(d); float32x4_t ao = vdupq_n_f32(0);
        for (int x = 0; x < S; x += 4) { float32x4_t r = vfmaq_f32(vld1q_f32(row + x), vld1q_f32(k + x), dd); vst1q_f32(row + x, r); ao = vfmaq_f32(ao, r, vld1q_f32(q + x)); }
        o[i] = vaddvq_f32(ao);
    }
}
static void kda_layer(const Layer *L, int T) { // result in TMP
    const int S = M.kda_hd, HH = M.kda_h, D = HH * S, K = M.conv_k;
    matmul(&L->q, T, XQ, KQ, D); matmul(&L->k, T, XQ, KK, D); matmul(&L->v, T, XQ, KDV, D);
    matmul(&L->fa, T, XQ, FA, L->fa.n_out); matmul(&L->ga, T, XQ, GA, L->ga.n_out);
    float *bet_all = xmalloc(sizeof(float) * T * HH); matmul(&L->wbeta, T, XQ, bet_all, HH);
    for (int t = 0; t < T; t++) { SQ[t].n = L->fa.n_out; q8_quant(&SQ[t], FA + (size_t)t * L->fa.n_out); }
    matmul(&L->fb, T, SQ, G1, D);
    for (int t = 0; t < T; t++) { SQ[t].n = L->ga.n_out; q8_quant(&SQ[t], GA + (size_t)t * L->ga.n_out); }
    matmul(&L->gb, T, SQ, G2, D);
    float *cs = CONV_S + (size_t)L->kvl * 3 * (K - 1) * D, *st = SSM_S + (size_t)L->kvl * HH * S * S;
    const float qs = 1.f / sqrtf((float)S);
    for (int t = 0; t < T; t++) {
        float *xs[3] = { KQ + (size_t)t * D, KK + (size_t)t * D, KDV + (size_t)t * D }; const float *ws[3] = { L->convq, L->convk, L->convv };
        for (int m = 0; m < 3; m++) { // causal depthwise conv + SiLU, separate state for q / k / v
            float *x = xs[m], *csm = cs + (size_t)m * (K - 1) * D;
            for (int c = 0; c < D; c++) {
                const float *w = ws[m] + (size_t)c * K; float *sc = csm + (size_t)c * (K - 1), acc = x[c] * w[K - 1];
                for (int k = 0; k < K - 1; k++) acc += sc[k] * w[k];
                for (int k = 0; k < K - 2; k++) sc[k] = sc[k + 1];
                sc[K - 2] = x[c]; x[c] = acc / (1.f + expf(-acc));
            }
        }
        for (int h = 0; h < HH; h++) { l2norm(xs[0] + h * S, S, M.eps); l2norm(xs[1] + h * S, S, M.eps); for (int i = 0; i < S; i++) xs[0][h * S + i] *= qs; }
        float *g = G1 + (size_t)t * D;
        for (int c = 0; c < D; c++) { float a = g[c] + L->dt_bias[c]; g[c] = (a > 20.f ? a : log1pf(expf(a))) * L->ssm_a[c / S]; }
        for (int h = 0; h < HH; h++) BET[h] = 1.f / (1.f + expf(-bet_all[(size_t)t * HH + h]));
        float *o = AT + (size_t)t * D; KJ kj = { xs[0], xs[1], xs[2], g, st, o };
        dispatch_apply_f(HH, gq, &kj, kda_fn);
        const float *g2 = G2 + (size_t)t * D;
        for (int h = 0; h < HH; h++) { float *oh = o + h * S; rmsnorm(oh, oh, L->ssm_norm, S, M.eps); for (int i = 0; i < S; i++) oh[i] *= 1.f / (1.f + expf(-g2[h * S + i])); }
        AQ[t].n = D; q8_quant(&AQ[t], o);
    }
    free(bet_all);
    matmul(&L->o, T, AQ, TMP, M.n_embd);
}
typedef struct { const Layer *L; int t, pos; const float *qpe; } MJA;
static void kabs_fn(void *c, size_t h) { // q_abs[h] = W_kb[h] (lora x nope) . q_nope[h]
    MJA *a = c; const Layer *L = a->L; const int R = M.lora;
    for (int r = 0; r < R; r++) QABS[h * R + r] = dot_row(L->kb.type, L->kb.p + ((size_t)h * R + r) * L->kb.rowb, &HQ[h]);
}
static void mla_fn(void *c, size_t h) { // scores over the latent cache, o_lat = sum p * c_kv, out = W_vb[h] . o_lat
    MJA *a = c; const Layer *L = a->L; const int R = M.lora, P = M.rope_mla, row = R + P, n = a->pos + 1;
    const float *qa = QABS + h * R, *qp = a->qpe + h * M.qk_mla + (M.qk_mla - P); const __fp16 *base = MLAC + (size_t)L->kvl * M.ctx * row;
    const float scale = 1.f / sqrtf((float)M.qk_mla);
    float *sc = malloc(sizeof(float) * n), mx = -INFINITY, sum = 0;
    for (int p = 0; p < n; p++) {
        const __fp16 *r = base + (size_t)p * row; float32x4_t acc = vdupq_n_f32(0);
        for (int d = 0; d < R; d += 8) { float16x8_t kh = vld1q_f16((const float16_t *)(r + d)); acc = vfmaq_f32(vfmaq_f32(acc, vcvt_f32_f16(vget_low_f16(kh)), vld1q_f32(qa + d)), vcvt_high_f32_f16(kh), vld1q_f32(qa + d + 4)); }
        float s2 = vaddvq_f32(acc); for (int d = 0; d < P; d++) s2 += (float)r[R + d] * qp[d];
        sc[p] = s2 * scale; if (sc[p] > mx) mx = sc[p];
    }
    float ol[1024]; memset(ol, 0, sizeof(float) * R);
    for (int p = 0; p < n; p++) {
        float w = expf(sc[p] - mx); sum += w; const __fp16 *r = base + (size_t)p * row; const float32x4_t ww = vdupq_n_f32(w);
        for (int d = 0; d < R; d += 8) { float16x8_t kh = vld1q_f16((const float16_t *)(r + d));
            vst1q_f32(ol + d, vfmaq_f32(vld1q_f32(ol + d), vcvt_f32_f16(vget_low_f16(kh)), ww)); vst1q_f32(ol + d + 4, vfmaq_f32(vld1q_f32(ol + d + 4), vcvt_high_f32_f16(kh), ww)); }
    }
    free(sc);
    for (int d = 0; d < R; d++) ol[d] /= sum;
    q8_quant(&HL[h], ol);
    float *out = AT + (size_t)a->t * M.n_head * M.v_mla + h * M.v_mla;
    for (int c2 = 0; c2 < M.v_mla; c2++) out[c2] = dot_row(L->vb.type, L->vb.p + ((size_t)h * M.v_mla + c2) * L->vb.rowb, &HL[h]);
}
static void mla_layer(const Layer *L, int T, int pos0) { // result in TMP
    const int R = M.lora, P = M.rope_mla, row = R + P, qh = M.qk_mla, nope = qh - P;
    matmul(&L->q, T, XQ, QB, M.n_head * qh); matmul(&L->kva, T, XQ, KVA, row);
    for (int t = 0; t < T; t++) { // cache: normalised latent + shared pe part
        float *kv = KVA + (size_t)t * row; rmsnorm(kv, kv, L->kva_norm, R, M.eps);
        __fp16 *dst = MLAC + ((size_t)L->kvl * M.ctx + pos0 + t) * row; for (int i = 0; i < row; i++) dst[i] = (__fp16)kv[i];
    }
    for (int t = 0; t < T; t++) {
        const float *q = QB + (size_t)t * M.n_head * qh;
        for (int h = 0; h < M.n_head; h++) q8_quant(&HQ[h], q + h * qh); // HQ n = nope: quantises the first `nope` values
        MJA a = { L, t, pos0 + t, q };
        dispatch_apply_f(M.n_head, gq, &a, kabs_fn);
        dispatch_apply_f(M.n_head, gq, &a, mla_fn);
        AQ[t].n = M.n_head * M.v_mla; q8_quant(&AQ[t], AT + (size_t)t * M.n_head * M.v_mla);
    }
    (void)nope;
    matmul(&L->o, T, AQ, TMP, M.n_embd);
}
static void forward_kimi(const int *tok, int T, int want_logits) {
    const int pos0 = n_past, E = M.n_embd;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, H + (size_t)t * E, E);
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; double ta = now_s();
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->attn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        if (L->lin) kda_layer(L, T); else mla_layer(L, T, pos0);
        for (int i = 0; i < T * E; i++) H[i] += TMP[i];
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->ffn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        double tm = now_s(); ST.t_attn += tm - ta;
        if (L->dense) { ffn_silu(L, T, TMP); for (int i = 0; i < T * E; i++) H[i] += TMP[i]; ST.t_moe += now_s() - tm; continue; }
        if (g_prefetch && g_pf_mode != 2 && T == 1) for (int dl = 1; dl <= g_pf_depth && l + dl < M.n_layer; dl++) {
            if (M.L[l + dl].dense) continue;
            int ids[16], n = guess(l + dl, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + dl) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        moe_layer(l, T);
        ffn_silu(L, T, TMP);
        for (int i = 0; i < T * E; i++) H[i] += MOE[i] + TMP[i];
        double tr = now_s(); ST.t_moe += tr - tm;
        if (g_prefetch && g_pf_mode != 1 && T == 1 && l + 1 < M.n_layer && !M.L[l + 1].dense) {
            int ids[16], n = guess(l + 1, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        ST.t_route += now_s() - tr;
    }
    n_past += T; if (T == 1) g_tok_no++;
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * E, M.out_norm, E, M.eps);
        q8_quant(&XQ[0], XN);
        out_logits(); ST.t_out += now_s() - to;
    }
}
static void rope_yarn_vec(float *v, int pos) { // gpt-oss NEOX rope with YaRN (ggml rope_yarn)
    const int half = M.n_rot / 2; const float fs = 1.f / M.yarn_factor;
    for (int i = 0; i < half; i++) {
        float te = pos * powf(M.rope_base, -2.f * i / M.n_rot), ti = fs * te;
        float y = (i - M.yarn_lo) / fmaxf(0.001f, M.yarn_hi - M.yarn_lo), ramp = 1 - fminf(1, fmaxf(0, y));
        float th = M.yarn_factor > 1 ? ti * (1 - ramp) + te * ramp : te;
        float c = cosf(th) * M.yarn_mscale, s = sinf(th) * M.yarn_mscale, x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s; v[i + half] = x0 * s + x1 * c;
    }
}
static void forward_oss(const int *tok, int T, int want_logits) {
    const int pos0 = n_past, E = M.n_embd, qd = M.qdim, kvd = M.kvdim, hd = M.hd;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, H + (size_t)t * E, E);
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; double ta = now_s();
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->attn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        matmul3(&L->q, QB, qd, &L->k, KB, kvd, &L->v, VB, kvd, T, XQ);
        for (int t = 0; t < T; t++) {
            const int pos = pos0 + t; float *q = QB + (size_t)t * qd, *k = KB + (size_t)t * kvd, *v = VB + (size_t)t * kvd;
            for (int i = 0; i < qd; i++) q[i] += L->bq[i];
            for (int i = 0; i < kvd; i++) { k[i] += L->bk[i]; v[i] += L->bv[i]; }
            for (int h = 0; h < M.n_head; h++) rope_yarn_vec(q + h * hd, pos);
            for (int h = 0; h < M.n_kv; h++) rope_yarn_vec(k + h * hd, pos);
            __fp16 *kc, *vc;
            if (L->swa) { size_t r = ((size_t)L->kvl * M.ring + pos % M.ring) * kvd; kc = KS + r; vc = VS + r; }
            else { size_t r = ((size_t)L->kvl * M.ctx + pos) * kvd; kc = KF + r; vc = VF + r; }
            for (int i = 0; i < kvd; i++) { kc[i] = (__fp16)k[i]; vc[i] = (__fp16)v[i]; }
        }
        gattention(L, T, pos0);
        for (int t = 0; t < T; t++) { AQ[t].n = qd; q8_quant(&AQ[t], AT + (size_t)t * qd); }
        matmul(&L->o, T, AQ, TMP, E);
        for (int t = 0; t < T; t++) { float *o = TMP + (size_t)t * E, *h = H + (size_t)t * E; for (int i = 0; i < E; i++) h[i] += o[i] + L->bo[i]; }
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->ffn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        double tm = now_s(); ST.t_attn += tm - ta;
        if (g_prefetch && g_pf_mode != 2 && T == 1) for (int dl = 1; dl <= g_pf_depth && l + dl < M.n_layer; dl++) {
            int ids[16], n = guess(l + dl, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + dl) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        moe_layer(l, T);
        for (int i = 0; i < T * E; i++) H[i] += MOE[i];
        double tr = now_s(); ST.t_moe += tr - tm;
        if (g_prefetch && g_pf_mode != 1 && T == 1 && l + 1 < M.n_layer) {
            int ids[16], n = guess(l + 1, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        ST.t_route += now_s() - tr;
    }
    n_past += T; if (n_past > g_hi_past) g_hi_past = n_past; if (T == 1) g_tok_no++;
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * E, M.out_norm, E, M.eps);
        q8_quant(&XQ[0], XN);
        out_logits(); ST.t_out += now_s() - to;
    }
}
static void forward_gemma(const int *tok, int T, int want_logits) {
    const int pos0 = n_past, E = M.n_embd; const float es = sqrtf((float)E);
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        float *h = H + (size_t)t * E;
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, h, E);
        for (int i = 0; i < E; i++) h[i] *= es;
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; double ta = now_s();
        const int hd = L->hdl, nkv = L->nkvl, qd = M.n_head * hd, kvd = nkv * hd;
        const float *invf = L->swa ? invf_swa : invf_full;
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->attn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        matmul(&L->q, T, XQ, QB, qd); matmul(&L->k, T, XQ, KB, kvd);
        if (L->has_v) matmul(&L->v, T, XQ, VB, kvd); else memcpy(VB, KB, sizeof(float) * T * kvd); // no v_proj: V = raw K
        for (int t = 0; t < T; t++) {
            const int pos = pos0 + t;
            for (int h = 0; h < M.n_head; h++) { float *q = QB + (size_t)t * qd + h * hd; rmsnorm(q, q, L->q_norm, hd, M.eps); rope_g(q, pos, hd, invf); }
            for (int h = 0; h < nkv; h++) {
                float *k = KB + (size_t)t * kvd + h * hd, *v = VB + (size_t)t * kvd + h * hd;
                rmsnorm(k, k, L->k_norm, hd, M.eps); rope_g(k, pos, hd, invf); rms_plain(v, v, hd, M.eps);
            }
            __fp16 *kc, *vc;
            if (L->swa) { size_t r = ((size_t)L->kvl * M.ring + pos % M.ring) * kvd; kc = KS + r; vc = VS + r; }
            else { size_t r = ((size_t)L->kvl * M.ctx + pos) * kvd; kc = KF + r; vc = VF + r; }
            for (int i = 0; i < kvd; i++) { kc[i] = (__fp16)KB[(size_t)t * kvd + i]; vc[i] = (__fp16)VB[(size_t)t * kvd + i]; }
        }
        gattention(L, T, pos0);
        for (int t = 0; t < T; t++) { AQ[t].n = qd; q8_quant(&AQ[t], AT + (size_t)t * qd); }
        matmul(&L->o, T, AQ, TMP, E);
        for (int t = 0; t < T; t++) {
            float *o = TMP + (size_t)t * E, *h = H + (size_t)t * E;
            rmsnorm(o, o, L->post_attn_norm, E, M.eps); for (int i = 0; i < E; i++) h[i] += o[i]; // H = attn_out
        }
        // dense MLP (always on)
        for (int t = 0; t < T; t++) { rmsnorm(XN + (size_t)t * E, H + (size_t)t * E, L->ffn_norm, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E); }
        matmul2(&L->sh_gate, SGB, M.sh_ff, &L->sh_up, SUB, M.sh_ff, T, XQ);
        for (int t = 0; t < T; t++) {
            float *gg = SGB + (size_t)t * M.sh_ff, *uu = SUB + (size_t)t * M.sh_ff;
            for (int f = 0; f < M.sh_ff; f++) gg[f] = gelu_t(gg[f]) * uu[f];
            ACTQ[t].n = M.sh_ff; q8_quant(&ACTQ[t], gg);
        }
        matmul(&L->sh_down, T, ACTQ, MLPB, E);
        for (int t = 0; t < T; t++) { float *m = MLPB + (size_t)t * E; rmsnorm(m, m, L->post_ffw_norm1, E, M.eps); }
        // MoE: experts see pre_ffw_norm_2(attn_out), the router sees rms_norm(attn_out)/sqrt(E)*scale
        for (int t = 0; t < T; t++) {
            const float *h = H + (size_t)t * E; float *r = RIN + (size_t)t * E;
            rmsnorm(XN + (size_t)t * E, h, L->pre_ffw_norm2, E, M.eps); q8_quant(&XQ[t], XN + (size_t)t * E);
            rms_plain(r, h, E, M.eps); for (int i = 0; i < E; i++) r[i] *= L->rscale[i] / es;
        }
        double tm = now_s(); ST.t_attn += tm - ta;
        if (g_prefetch && g_pf_mode != 2 && T == 1) for (int dl = 1; dl <= g_pf_depth && l + dl < M.n_layer; dl++) {
            int ids[16], n = guess(l + dl, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + dl) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        moe_layer(l, T);
        for (int t = 0; t < T; t++) {
            float *mo = MOE + (size_t)t * E, *m = MLPB + (size_t)t * E, *h = H + (size_t)t * E;
            rmsnorm(mo, mo, L->post_ffw_norm2, E, M.eps);
            for (int i = 0; i < E; i++) m[i] += mo[i];
            rmsnorm(m, m, L->post_ffw_norm, E, M.eps);
            for (int i = 0; i < E; i++) h[i] = (h[i] + m[i]) * L->out_scale;
        }
        double tr = now_s(); ST.t_moe += tr - tm;
        if (g_prefetch && g_pf_mode != 1 && T == 1 && l + 1 < M.n_layer) {
            int ids[16], n = guess(l + 1, H, ids);
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + ids[k], g_nalt && k >= g_alt_rank);
        }
        ST.t_route += now_s() - tr;
    }
    n_past += T; if (n_past > g_hi_past) g_hi_past = n_past; if (T == 1) g_tok_no++;
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * E, M.out_norm, E, M.eps);
        q8_quant(&XQ[0], XN);
        matmul(&M.out, 1, XQ, LOGITS, M.vocab);
        if (M.softcap > 0) for (int i = 0; i < M.vocab; i++) LOGITS[i] = M.softcap * tanhf(LOGITS[i] / M.softcap);
        ST.t_out += now_s() - to;
    }
}

// ---------------------------------------------------------------- sampling
static int sample(float temp, int top_k, float top_p) {
    int V = M.vocab;
    if (temp <= 0) { int b = 0; for (int i = 1; i < V; i++) if (LOGITS[i] > LOGITS[b]) b = i; return b; }
    if (top_k <= 0 || top_k > 256) top_k = 256;
    int idx[256]; float val[256]; int n = 0;
    for (int i = 0; i < V; i++) {
        float v = LOGITS[i];
        if (n < top_k) { int j = n++; while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; } val[j] = v; idx[j] = i; }
        else if (v > val[n - 1]) { int j = n - 1; while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--; } val[j] = v; idx[j] = i; }
    }
    float sum = 0, vmax = val[0]; for (int i = 0; i < n; i++) { val[i] = expf((val[i] - vmax) / temp); sum += val[i]; }
    float cum = 0; int keep = n;
    for (int i = 0; i < n; i++) { cum += val[i] / sum; if (cum >= top_p) { keep = i + 1; break; } }
    float s2 = 0; for (int i = 0; i < keep; i++) s2 += val[i];
    float r = (float)arc4random() / 4294967296.f * s2;
    for (int i = 0; i < keep; i++) { r -= val[i]; if (r <= 0) return idx[i]; }
    return idx[keep - 1];
}

// ---------------------------------------------------------------- self test
static void selftest(void) {
    float x[8192], ref[8192]; Q8 q; q8_alloc(&q, M.n_embd); Q8 q2; q8_alloc(&q2, M.n_ff);
    for (int i = 0; i < M.n_embd; i++) x[i] = sinf(i * 0.37f) * (1 + (i % 7));
    q8_quant(&q, x); q8_quant(&q2, x);
    const Layer *L0 = &M.L[0]; const W *cand[] = { &L0->q, &L0->v, &L0->qkv, &L0->sout, &L0->sh_up, &M.out }; const W *ws[8]; int nw = 0;
    for (size_t i = 0; i < sizeof cand / sizeof *cand; i++) if (cand[i]->p && cand[i]->n_in == M.n_embd) ws[nw++] = cand[i];
    for (int w = 0; w < nw; w++) {
        double maxrel = 0;
        for (int r = 0; r < 8; r++) {
            const uint8_t *row = ws[w]->p + (size_t)r * ws[w]->rowb;
            deq_row(ws[w]->type, row, ref, ws[w]->n_in);
            double a = 0, na = 0; for (int i = 0; i < ws[w]->n_in; i++) { a += ref[i] * x[i]; na += fabs(ref[i] * x[i]); }
            double b = dot_row(ws[w]->type, row, &q), rel = fabs(a - b) / (na + 1e-9);
            if (rel > maxrel) maxrel = rel;
        }
        logi("selftest dense #%d (type %d): max rel err %.5f %s", w, ws[w]->type, maxrel, maxrel < 0.01 ? "OK" : "BAD");
    }
    // expert down tensor of the first MoE layer, read with pread exactly like the cache does
    const Layer *L = &M.L[0]; for (int l = 0; l < M.n_layer && !L->down_eb; l++) L = &M.L[l]; uint8_t *buf = xmalloc(L->down_rb * 4);
    read_full(g_fd, buf, L->down_rb * 4, L->down_off + 5 * L->down_eb);
    double maxrel = 0;
    for (int r = 0; r < 4; r++) {
        deq_row(L->down_t, buf + r * L->down_rb, ref, M.n_ff);
        double a = 0, na = 0; for (int i = 0; i < M.n_ff; i++) { a += ref[i] * x[i]; na += fabs(ref[i] * x[i]); }
        double b = dot_row(L->down_t, buf + r * L->down_rb, &q2), rel = fabs(a - b) / (na + 1e-9);
        if (rel > maxrel) maxrel = rel;
    }
    logi("selftest expert down (type %d): max rel err %.5f %s", L->down_t, maxrel, maxrel < 0.01 ? "OK" : "BAD");
    // expert gate (Q4_K) read the same way
    read_full(g_fd, buf, L->gate_rb * 4 > L->down_rb * 4 ? L->down_rb * 4 : L->gate_rb * 4, L->gate_off + 7 * L->gate_eb);
    maxrel = 0;
    for (int r = 0; r < 2; r++) {
        deq_row(L->gate_t, buf + r * L->gate_rb, ref, M.n_embd);
        double a = 0, na = 0; for (int i = 0; i < M.n_embd; i++) { a += ref[i] * x[i]; na += fabs(ref[i] * x[i]); }
        double b = dot_row(L->gate_t, buf + r * L->gate_rb, &q), rel = fabs(a - b) / (na + 1e-9);
        if (rel > maxrel) maxrel = rel;
    }
    logi("selftest expert gate (type %d): max rel err %.5f %s", L->gate_t, maxrel, maxrel < 0.01 ? "OK" : "BAD");
}

// ---------------------------------------------------------------- main
static int soft_stop(char *why, size_t n) { // softer limits checked between tokens: stop cleanly before the guardian has to kill
    static int crit = 0;
    if (guard_violation(getpid(), &G, why, n, 0.8, &crit, 0)) return 1;
    if (pressure_level() >= 4 && (!g_elastic || g_active <= g_min_slots)) { snprintf(why, n, "memory pressure CRITICAL (cache already at minimum)"); return 1; }
    return 0;
}
static void viz_tick(const char *phase, int ntok, double secs) { // per token / batch: cumulative stats + which experts sit in RAM now
    if (!g_viz) return;
    uint64_t lookups = ST.hits + ST.misses;
    fprintf(g_viz, "K %s %d %.3f %.0f %llu %llu %llu %llu %.3f %.3f %.3f %.3f %.3f %lld %lld %d\n", phase, ntok, secs, ST.bytes / 1048576.0,
            (unsigned long long)ST.hits, (unsigned long long)ST.misses, (unsigned long long)ST.pf_used, (unsigned long long)ST.pf_issued,
            ST.io_wait, ST.t_attn, ST.t_moe, ST.t_route, ST.t_out, footprint_mb(getpid()), swap_used_mb(), pressure_level());
    (void)lookups;
    static unsigned char bits[65536]; int nk = M.n_layer * M.n_exp, nb = (nk + 7) / 8; memset(bits, 0, nb);
    pthread_mutex_lock(&cmu);
    for (int i = 0; i < nslots; i++) if (slots[i].state == S_READY) bits[slots[i].key >> 3] |= 1 << (slots[i].key & 7);
    pthread_mutex_unlock(&cmu);
    fprintf(g_viz, "M "); for (int i = 0; i < nb; i++) fprintf(g_viz, "%02x", bits[i]); fprintf(g_viz, "\n");
    fflush(g_viz);
}
// ---------------------------------------------------------------- conversation state on SSD (KV cache + DeltaNet state + last logits)
typedef struct { char magic[8]; uint64_t file_size; int32_t n_layer, n_exp, n_embd, kvdim, n_attn, n_lin, vocab, arch, n_past, have_logits; uint64_t ssm_n, conv_n; } StHdr;
static uint64_t st_ssm_n(void) { return M.arch == 1 ? (uint64_t)M.n_lin * M.dt_rank * M.d_state * M.d_state : 0; }
static uint64_t st_conv_n(void) { return M.arch == 1 ? (uint64_t)M.n_lin * (M.conv_k - 1) * M.conv_ch : 0; }
static void st_hdr(StHdr *h, int have_logits) {
    memset(h, 0, sizeof *h); memcpy(h->magic, "SSMOEST1", 8); h->file_size = g_size;
    h->n_layer = M.n_layer; h->n_exp = M.n_exp; h->n_embd = M.n_embd; h->kvdim = M.kvdim; h->n_attn = M.n_attn ? M.n_attn : M.n_layer;
    h->n_lin = M.n_lin; h->vocab = M.vocab; h->arch = M.arch; h->n_past = n_past; h->have_logits = have_logits; h->ssm_n = st_ssm_n(); h->conv_n = st_conv_n();
}
static int st_save(const char *path, int have_logits, char *err, size_t en, double *mb) {
    char tmp[1100]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb"); if (!f) { snprintf(err, en, "cannot write %s: %s", tmp, strerror(errno)); return -1; }
    static char buf[1 << 22]; setvbuf(f, buf, _IOFBF, sizeof buf);
    StHdr h; st_hdr(&h, have_logits); size_t ok = fwrite(&h, sizeof h, 1, f);
    ok &= fwrite(LOGITS, sizeof(float), M.vocab, f) == (size_t)M.vocab;
    size_t row = (size_t)n_past * M.kvdim;
    for (int l = 0; l < h.n_attn && row; l++) {
        ok &= fwrite(KC + (size_t)l * M.ctx * M.kvdim, sizeof(__fp16), row, f) == row;
        ok &= fwrite(VC + (size_t)l * M.ctx * M.kvdim, sizeof(__fp16), row, f) == row;
    }
    if (h.ssm_n) ok &= fwrite(SSM_S, sizeof(float), h.ssm_n, f) == h.ssm_n;
    if (h.conv_n) ok &= fwrite(CONV_S, sizeof(float), h.conv_n, f) == h.conv_n;
    long long bytes = ftello(f);
    if (fclose(f) != 0 || !ok) { unlink(tmp); snprintf(err, en, "write failed (disk full?)"); return -1; }
    if (rename(tmp, path) != 0) { unlink(tmp); snprintf(err, en, "rename failed: %s", strerror(errno)); return -1; }
    *mb = bytes / 1048576.0; return 0;
}
static int st_load(const char *path, int *have_logits, char *err, size_t en, double *mb) {
    FILE *f = fopen(path, "rb"); if (!f) { snprintf(err, en, "cannot open %s: %s", path, strerror(errno)); return -1; }
    static char buf[1 << 22]; setvbuf(f, buf, _IOFBF, sizeof buf);
    StHdr h, me; st_hdr(&me, 0);
    if (fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, me.magic, 8)) { fclose(f); snprintf(err, en, "not a state file"); return -1; }
    if (h.file_size != me.file_size || h.n_layer != me.n_layer || h.kvdim != me.kvdim || h.n_attn != me.n_attn || h.vocab != me.vocab || h.ssm_n != me.ssm_n || h.conv_n != me.conv_n) {
        fclose(f); snprintf(err, en, "state was saved with a different model"); return -1; }
    if (h.n_past >= M.ctx) { fclose(f); snprintf(err, en, "state has %d tokens but --ctx is %d: start with a bigger --ctx", h.n_past, M.ctx); return -1; }
    size_t ok = fread(LOGITS, sizeof(float), M.vocab, f) == (size_t)M.vocab;
    size_t row = (size_t)h.n_past * M.kvdim;
    for (int l = 0; l < h.n_attn && row; l++) {
        ok &= fread(KC + (size_t)l * M.ctx * M.kvdim, sizeof(__fp16), row, f) == row;
        ok &= fread(VC + (size_t)l * M.ctx * M.kvdim, sizeof(__fp16), row, f) == row;
    }
    if (h.ssm_n) ok &= fread(SSM_S, sizeof(float), h.ssm_n, f) == h.ssm_n;
    if (h.conv_n) ok &= fread(CONV_S, sizeof(float), h.conv_n, f) == h.conv_n;
    long long bytes = ftello(f); fclose(f);
    if (!ok) { n_past = 0; *have_logits = 0; snprintf(err, en, "state file is truncated"); return -1; }
    n_past = h.n_past; *have_logits = h.have_logits; *mb = bytes / 1048576.0; return 0;
}
static void print_stats(const char *tag, int ntok, double secs) {
    uint64_t lookups = ST.hits + ST.misses;
    printf("S %s tokens=%d secs=%.2f tok_s=%.3f read_MB=%.0f hit=%.1f%% pf_used=%llu/%llu io_wait=%.2fs attn=%.2fs moe=%.2fs(incl io) route=%.2fs out=%.2fs skipped=%llu footprint_MB=%lld swap_MB=%lld pressure=%d cache_slots=%d cache_changes=%d\n",
           tag, ntok, secs, ntok / (secs > 0 ? secs : 1), ST.bytes / 1048576.0, lookups ? 100.0 * ST.hits / lookups : 0,
           (unsigned long long)ST.pf_used, (unsigned long long)ST.pf_issued, ST.io_wait, ST.t_attn, ST.t_moe, ST.t_route, ST.t_out, (unsigned long long)g_skipped, footprint_mb(getpid()), swap_used_mb(), pressure_level(), g_active, g_cache_events);
    fflush(stdout);
}
static volatile sig_atomic_t g_user_stop; // SIGUSR1 from the live page: stop generating after the current token
static void on_usr1(int sig) { (void)sig; g_user_stop = 1; }
static void reset_stats(void) { memset(&ST, 0, sizeof ST); }

int main(int argc, char **argv) {
    const char *model = NULL, *vk_path = NULL; long long cache_req = 0; int ctx = 4096, test = 0;
    long long reserve_mb = 512, budget_mb = 0; // budget 0 = auto from physical RAM (set after arg parsing)
    G.max_swap_growth_mb = 1024; G.min_vm_free_mb = 8192; G.crit_ms = 2000; G.max_footprint_mb = 0;
    snprintf(G.log_path, sizeof G.log_path, "guard.log");
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--cache-mb") && i + 1 < argc) cache_req = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--reserve-mb") && i + 1 < argc) reserve_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--budget-mb") && i + 1 < argc) budget_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--max-swap-growth-mb") && i + 1 < argc) G.max_swap_growth_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--min-swap-disk-free-mb") && i + 1 < argc) G.min_vm_free_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--max-footprint-mb") && i + 1 < argc) G.max_footprint_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--guard-log") && i + 1 < argc) snprintf(G.log_path, sizeof G.log_path, "%s", argv[++i]);
        else if (!strcmp(argv[i], "--no-prefetch")) g_prefetch = 0;
        else if (!strcmp(argv[i], "--no-elastic")) g_elastic = 0;
        else if (!strcmp(argv[i], "--evict") && i + 1 < argc) { i++; g_evict = !strcmp(argv[i], "lfu"); }
        else if (!strcmp(argv[i], "--io") && i + 1 < argc) { g_nio = atoi(argv[++i]); if (g_nio < 1 || g_nio > 16) die("--io must be 1..16"); }
        else if (!strcmp(argv[i], "--pf-depth") && i + 1 < argc) g_pf_depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pf-mode") && i + 1 < argc) g_pf_mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) { g_batch = atoi(argv[++i]); if (g_batch < 1 || g_batch > BMAX) die("--batch must be 1..%d", BMAX); }
        else if (!strcmp(argv[i], "--skip-w") && i + 1 < argc) g_skip_w = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--drop-rank") && i + 1 < argc) g_drop_rank = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pf-n") && i + 1 < argc) g_pf_n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vocab-keep") && i + 1 < argc) vk_path = argv[++i];
        else if (!strcmp(argv[i], "--pack") && i + 1 < argc) { char *a = argv[++i], *c = strchr(a, ','); g_npack = 1;
            if (c) { *c = 0; snprintf(g_pack_path[1], sizeof g_pack_path[1], "%s", c + 1); g_npack = 2; } snprintf(g_pack_path[0], sizeof g_pack_path[0], "%s", a); }
        else if (!strcmp(argv[i], "--pack-split") && i + 1 < argc) g_pack_split = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--alt-pack") && i + 1 < argc) { char *a = argv[++i], *c = strchr(a, ','); g_nalt = 1;
            if (c) { *c = 0; snprintf(g_alt_path[1], sizeof g_alt_path[1], "%s", c + 1); g_nalt = 2; } snprintf(g_alt_path[0], sizeof g_alt_path[0], "%s", a); }
        else if (!strcmp(argv[i], "--alt-rank") && i + 1 < argc) g_alt_rank = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pack-write")) g_pack_write = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) g_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spin-us") && i + 1 < argc) PP.spin_us = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trace") && i + 1 < argc) { g_trace = fopen(argv[++i], "w"); if (!g_trace) die("cannot open trace"); }
        else if (!strcmp(argv[i], "--viz") && i + 1 < argc) { g_viz = fopen(argv[++i], "w"); if (!g_viz) die("cannot open viz"); }
        else if (!strcmp(argv[i], "--selftest")) test = 1;
        else if (argv[i][0] != '-') model = argv[i];
        else die("unknown option %s", argv[i]);
    }
    if (!model) {
        fprintf(stderr, "usage: ssdmoe MODEL.gguf [--cache-mb N] [--ctx N] [--reserve-mb N] [--max-swap-growth-mb N]\n"
                        "              [--min-swap-disk-free-mb N] [--max-footprint-mb N] [--guard-log PATH] [--no-prefetch] [--selftest]\n");
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    signal(SIGUSR1, on_usr1);
    G.swap0_mb = swap_used_mb();

    // refuse to start when the machine is already in trouble
    {
        char why[256]; int crit = 0; Guard pre = G; pre.max_footprint_mb = 1LL << 40;
        if (guard_violation(getpid(), &pre, why, sizeof why, 1.0, &crit, 0)) die("not starting: %s", why);
        if (pressure_level() >= 4) die("not starting: memory pressure is CRITICAL — close some apps first");
    }

    const char *keys[] = { "general.alignment", "qwen3moe.block_count", "qwen3moe.embedding_length", "qwen3moe.attention.head_count",
        "qwen3moe.attention.head_count_kv", "qwen3moe.attention.key_length", "qwen3moe.expert_count", "qwen3moe.expert_used_count",
        "qwen3moe.expert_feed_forward_length", "qwen3moe.attention.layer_norm_rms_epsilon", "qwen3moe.rope.freq_base",
        "qwen35moe.block_count", "qwen35moe.embedding_length", "qwen35moe.attention.head_count", "qwen35moe.attention.head_count_kv",
        "qwen35moe.attention.key_length", "qwen35moe.expert_count", "qwen35moe.expert_used_count", "qwen35moe.expert_feed_forward_length",
        "qwen35moe.expert_shared_feed_forward_length", "qwen35moe.attention.layer_norm_rms_epsilon", "qwen35moe.rope.freq_base",
        "qwen35moe.rope.dimension_count", "qwen35moe.ssm.inner_size", "qwen35moe.ssm.state_size", "qwen35moe.ssm.group_count",
        "qwen35moe.ssm.time_step_rank", "qwen35moe.ssm.conv_kernel", "qwen35moe.full_attention_interval", "qwen35moe.nextn_predict_layers",
        "gemma4.block_count", "gemma4.embedding_length", "gemma4.feed_forward_length", "gemma4.attention.head_count", "gemma4.expert_count",
        "gemma4.expert_used_count", "gemma4.expert_feed_forward_length", "gemma4.attention.layer_norm_rms_epsilon", "gemma4.rope.freq_base",
        "gemma4.rope.freq_base_swa", "gemma4.attention.sliding_window", "gemma4.final_logit_softcapping", "gemma4.attention.key_length",
        "gemma4.attention.key_length_swa",
        "gpt-oss.block_count", "gpt-oss.embedding_length", "gpt-oss.attention.head_count", "gpt-oss.attention.head_count_kv",
        "gpt-oss.attention.key_length", "gpt-oss.expert_count", "gpt-oss.expert_used_count", "gpt-oss.expert_feed_forward_length",
        "gpt-oss.attention.sliding_window", "gpt-oss.attention.layer_norm_rms_epsilon", "gpt-oss.rope.freq_base", "gpt-oss.rope.scaling.factor",
        "gpt-oss.rope.scaling.original_context_length", "gpt-oss.rope.scaling.yarn_beta_fast", "gpt-oss.rope.scaling.yarn_beta_slow",
        "bailingmoe2.block_count", "bailingmoe2.nextn_predict_layers", "bailingmoe2.embedding_length", "bailingmoe2.attention.head_count",
        "bailingmoe2.attention.head_count_kv", "bailingmoe2.attention.key_length", "bailingmoe2.expert_count", "bailingmoe2.expert_used_count",
        "bailingmoe2.expert_feed_forward_length", "bailingmoe2.expert_shared_feed_forward_length", "bailingmoe2.feed_forward_length",
        "bailingmoe2.expert_group_count", "bailingmoe2.expert_group_used_count", "bailingmoe2.expert_weights_scale", "bailingmoe2.rope.dimension_count",
        "bailingmoe2.attention.layer_norm_rms_epsilon", "bailingmoe2.rope.freq_base", "bailingmoe2.leading_dense_block_count",
        "bailingmoe2.expert_gating_func", "bailingmoe2.expert_weights_norm",
        "kimi-linear.block_count", "kimi-linear.embedding_length", "kimi-linear.attention.head_count", "kimi-linear.expert_count",
        "kimi-linear.expert_used_count", "kimi-linear.expert_feed_forward_length", "kimi-linear.feed_forward_length", "kimi-linear.expert_weights_scale",
        "kimi-linear.expert_group_count", "kimi-linear.expert_group_used_count", "kimi-linear.attention.layer_norm_rms_epsilon", "kimi-linear.ssm.conv_kernel",
        "kimi-linear.kda.head_dim", "kimi-linear.attention.kv_lora_rank", "kimi-linear.rope.dimension_count", "kimi-linear.attention.key_length_mla",
        "kimi-linear.attention.value_length_mla", "kimi-linear.leading_dense_block_count", "kimi-linear.expert_gating_func" };
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++) want(keys[i]);
    q51_init(); sgn_init();
    gguf_open(model); g_path_model = model;
    model_load();
    M.ctx = ctx;
    if (g_npack) {
        if (g_npack > 1 && (g_pack_split < 1 || g_pack_split > 9)) die("--pack-split must be 1..9 (tenths of the experts in the 2nd file)");
        pack_layout();
        if (g_pack_write) { pack_write(model); return 0; }
        pack_check();
        logi("pack: %d file(s), split %d/10 -> %s%s%s", g_npack, g_npack > 1 ? g_pack_split : 0, g_pack_path[0], g_npack > 1 ? " + " : "", g_npack > 1 ? g_pack_path[1] : "");
    } else if (g_pack_write) die("--pack-write needs --pack FILE[,FILE2]");
    ed_init();
    if (g_nalt) { if (M.arch > 1) die("--alt-pack: only qwen3moe / qwen35moe"); alt_load(); }
    if (vk_path) { if (M.tied) die("--vocab-keep: tied embeddings are not supported"); vocab_trim(vk_path); }
    pool_start(); logi("worker pool: %d threads (spin %d us, then sleep)", PP.nth, PP.spin_us);
    if (test) { gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0); selftest(); return 0; }

    // ---- admission: size the expert cache from memory that is really available
    long long dense_mb = (long long)((M.dense_bytes - (M.tied ? 0 : (uint64_t)M.embd.rowb * M.embd.n_out)) >> 20); // embedding: only looked-up rows are touched (unless it doubles as output)
    long long kv_mb = (long long)(2ULL * M.n_attn * ctx * M.kvdim * 2 >> 20)
                    + (long long)(((uint64_t)M.n_lin * (M.dt_rank * M.d_state * M.d_state + (M.conv_k - 1) * M.conv_ch) * 4) >> 20);
    if (M.arch == 5) kv_mb = (long long)((((uint64_t)M.n_attn * ctx * (M.lora + M.rope_mla) * 2) + (uint64_t)M.n_lin * (M.kda_h * M.kda_hd * M.kda_hd + 3 * (M.conv_k - 1) * M.kda_h * M.kda_hd) * 4) >> 20);
    else if (M.arch >= 2) { // sliding layers keep a ring of (window + batch) rows, full layers keep ctx rows
        M.ring = M.swa_win + BMAX; if (M.ring > ctx) M.ring = ctx;
        kv_mb = (long long)((((uint64_t)M.n_swa_l * M.ring * M.kvd_swa + (uint64_t)M.n_full_l * ctx * M.kvd_full) * 2 * 2) >> 20);
    }
    long long work_mb = 200;
    long long av = avail_mb();
    long long room = av - reserve_mb - dense_mb - kv_mb - work_mb;
    // v21 (2026-11-11): auto cap + budget scale with physical RAM. 8 GB Mac: cap 2300 / budget 3300 (measured, swap grew above);
    // 16 GB Mac mini M2 Pro: cap 36% = 5898 MB, budget 45% = 7372 MB -> Q3_K_M cache ~5.9 GB, leaves ~8 GB for macOS + a browser.
    long long phys_mb = 8192; { uint64_t ms = 0; size_t sz = sizeof ms; if (!sysctlbyname("hw.memsize", &ms, &sz, NULL, 0) && ms) phys_mb = (long long)(ms >> 20); }
    long long auto_cap = phys_mb > 9000 ? phys_mb * 36 / 100 : 2300;
    if (budget_mb <= 0) budget_mb = phys_mb > 9000 ? phys_mb * 45 / 100 : 3300;
    long long cache_mb = cache_req > 0 ? cache_req : auto_cap; // auto cap (see above)
    if (cache_mb > room) cache_mb = room;
    // dense pages must stay resident (otherwise every token re-reads them from SSD): keep cache + dense + kv inside a budget
    // measured on the 8 GB Mac: ~3.3 GB works (Qwen3: 2.3 GB cache, Qwen3.6 with 1.9 GB dense: ~1.1-1.3 GB cache)
    if (cache_req <= 0 && cache_mb > budget_mb - dense_mb - kv_mb) cache_mb = budget_mb - dense_mb - kv_mb;
    size_t one = 0; for (int l = 0; l < M.n_layer; l++) { size_t b = M.L[l].gate_eb + M.L[l].up_eb + M.L[l].down_eb; if (b > one) one = b; }
    long long min_cache = (long long)((one * 4 * M.n_used) >> 20) + 1;
    logi("model: %d layers, %d experts (%d used), dense %lld MB in mmap, expert slot %.2f MB", M.n_layer, M.n_exp, M.n_used, dense_mb, one / 1048576.0);
    logi("memory: physical %lld MB, available %lld MB, reserve %lld, kv(ctx %d) %lld, work %lld, budget %lld -> expert cache %lld MB (requested %lld)",
         phys_mb, av, reserve_mb, ctx, kv_mb, work_mb, budget_mb, cache_mb, cache_req);
    long long cap_mb = cache_req > 0 ? cache_req : auto_cap; // elastic: capacity the cache may grow back to while running
    if (cache_req <= 0 && cap_mb > budget_mb - dense_mb - kv_mb) cap_mb = budget_mb - dense_mb - kv_mb;
    if (cap_mb < min_cache) cap_mb = min_cache;
    if (!g_elastic) {
        if (cache_mb < min_cache) die("not enough free memory: expert cache would be %lld MB, need at least %lld MB. Close apps (Chrome) or lower --ctx.", cache_mb, min_cache);
        cap_mb = cache_mb;
    } else {
        // start small instead of refusing: the cache grows by itself when RAM frees up (only refuse when even kv + work don't fit)
        if (av - reserve_mb / 2 - kv_mb - work_mb < min_cache)
            die("not enough free memory: only %lld MB free, need at least %lld MB even with the smallest cache. Close apps (Chrome) or lower --ctx.",
                av, reserve_mb / 2 + kv_mb + work_mb + min_cache);
        if (cache_mb < min_cache) { logi("memory is tight: starting with a small %lld MB cache, it grows back when RAM frees up (up to %lld MB)", min_cache, cap_mb); cache_mb = min_cache; }
        if (cache_mb > cap_mb) cache_mb = cap_mb;
    }
    g_reserve_mb = reserve_mb; g_min_slots = (int)(((long long)min_cache << 20) / (long long)one); if (g_min_slots < 2 * M.n_used + 4) g_min_slots = 2 * M.n_used + 4;
    if (!G.max_footprint_mb) G.max_footprint_mb = cap_mb + kv_mb + work_mb + 400;
    logi("guard: footprint<=%lld MB, swap growth<=%lld MB, swap-disk free>=%lld MB, critical pressure<=%d ms, log %s",
         G.max_footprint_mb, G.max_swap_growth_mb, G.min_vm_free_mb, G.crit_ms, G.log_path);

    // ---- guardian process (forked before any thread exists)
    pid_t parent = getpid(), gp = fork();
    if (gp < 0) die("fork failed");
    if (gp == 0) { guardian_main(parent); _exit(0); }

    gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    cache_init(model, (size_t)cap_mb, (size_t)cache_mb);
    logi("expert cache: %d slots x %.2f MB%s (capacity %d slots = %lld MB, minimum %d)", g_active, slot_bytes / 1048576.0,
         g_elastic ? ", elastic" : "", nslots, cap_mb, g_min_slots);
    if (g_elastic) { pthread_t mt; pthread_create(&mt, NULL, mem_thread, NULL); pthread_detach(mt); }
    prefetch_dense();

    H = xmalloc(sizeof(float) * BMAX * M.n_embd); XN = xmalloc(sizeof(float) * BMAX * M.n_embd);
    QB = xmalloc(sizeof(float) * BMAX * M.qdim); KB = xmalloc(sizeof(float) * BMAX * M.kvdim); VB = xmalloc(sizeof(float) * BMAX * M.kvdim);
    AT = xmalloc(sizeof(float) * BMAX * M.qdim); TMP = xmalloc(sizeof(float) * BMAX * M.n_embd); MOE = xmalloc(sizeof(float) * BMAX * M.n_embd);
    GB = xmalloc(sizeof(float) * BMAX * M.n_ff); UB = xmalloc(sizeof(float) * BMAX * M.n_ff); LOGITS = xmalloc(sizeof(float) * M.vocab);
    for (int t = 0; t < BMAX; t++) { q8_alloc(&XQ[t], M.n_embd); q8_alloc(&AQ[t], M.qdim); q8_alloc(&ACTQ[t], M.sh_ff > M.n_ff ? M.sh_ff : M.n_ff); ACTQ[t].n = M.n_ff; }
    if (M.arch == 5) {
        const int D = M.kda_h * M.kda_hd, mf = M.dense_ff > M.sh_ff ? M.dense_ff : M.sh_ff;
        KQ = xmalloc(sizeof(float) * BMAX * D); KK = xmalloc(sizeof(float) * BMAX * D); KDV = xmalloc(sizeof(float) * BMAX * D);
        G1 = xmalloc(sizeof(float) * BMAX * D); G2 = xmalloc(sizeof(float) * BMAX * D); FA = xmalloc(sizeof(float) * BMAX * 1024); GA = xmalloc(sizeof(float) * BMAX * 1024);
        BET = xmalloc(sizeof(float) * 256); KVA = xmalloc(sizeof(float) * BMAX * (M.lora + M.rope_mla)); QABS = xmalloc(sizeof(float) * M.n_head * M.lora);
        MLAC = xmalloc((size_t)(M.n_attn ? M.n_attn : 1) * ctx * (M.lora + M.rope_mla) * 2);
        g_ssm_floats = (size_t)M.n_lin * M.kda_h * M.kda_hd * M.kda_hd; g_conv_floats = (size_t)M.n_lin * 3 * (M.conv_k - 1) * D;
        SSM_S = calloc(g_ssm_floats, sizeof(float)); CONV_S = calloc(g_conv_floats, sizeof(float));
        for (int h = 0; h < 64; h++) { q8_alloc(&HQ[h], M.qk_mla); HQ[h].n = M.qk_mla - M.rope_mla; q8_alloc(&HL[h], M.lora); }
        for (int t = 0; t < BMAX; t++) q8_alloc(&SQ[t], 1024);
        SGB = xmalloc(sizeof(float) * BMAX * mf); SUB = xmalloc(sizeof(float) * BMAX * mf);
        for (int t = 0; t < BMAX; t++) { free(ACTQ[t].q); free(ACTQ[t].d); free(ACTQ[t].s); q8_alloc(&ACTQ[t], mf > M.n_ff ? mf : M.n_ff); }
        if (M.n_head > 64) die("too many heads");
    }
    if (M.arch == 4) {
        int mf = M.dense_ff > M.sh_ff ? M.dense_ff : M.sh_ff;
        QKV = xmalloc(sizeof(float) * BMAX * (M.qdim + 2 * M.kvdim)); SGB = xmalloc(sizeof(float) * BMAX * mf); SUB = xmalloc(sizeof(float) * BMAX * mf);
        for (int t = 0; t < BMAX; t++) { free(ACTQ[t].q); free(ACTQ[t].d); free(ACTQ[t].s); q8_alloc(&ACTQ[t], mf > M.n_ff ? mf : M.n_ff); }
    }
    if (M.arch == 3) {
        KS = xmalloc((size_t)M.n_swa_l * M.ring * M.kvd_swa * 2); VS = xmalloc((size_t)M.n_swa_l * M.ring * M.kvd_swa * 2);
        KF = xmalloc((size_t)M.n_full_l * ctx * M.kvd_full * 2); VF = xmalloc((size_t)M.n_full_l * ctx * M.kvd_full * 2);
    } else if (M.arch == 2) {
        KS = xmalloc((size_t)M.n_swa_l * M.ring * M.kvd_swa * 2); VS = xmalloc((size_t)M.n_swa_l * M.ring * M.kvd_swa * 2);
        KF = xmalloc((size_t)M.n_full_l * ctx * M.kvd_full * 2); VF = xmalloc((size_t)M.n_full_l * ctx * M.kvd_full * 2);
        SGB = xmalloc(sizeof(float) * BMAX * M.sh_ff); SUB = xmalloc(sizeof(float) * BMAX * M.sh_ff);
        RIN = xmalloc(sizeof(float) * BMAX * M.n_embd); MLPB = xmalloc(sizeof(float) * BMAX * M.n_embd);
        invf_swa = xmalloc(sizeof(float) * M.hd_swa / 2); invf_full = xmalloc(sizeof(float) * M.hd_full / 2);
        for (int i = 0; i < M.hd_swa / 2; i++) invf_swa[i] = powf(M.rope_base_swa, -2.f * i / M.hd_swa);
        for (int i = 0; i < M.hd_full / 2; i++) invf_full[i] = powf(M.rope_base, -2.f * i / M.hd_full) / M.rope_ff[i]; // proportional rope
    } else if (M.arch != 5) { KC = xmalloc((size_t)(M.n_attn ? M.n_attn : 1) * ctx * M.kvdim * 2); VC = xmalloc((size_t)(M.n_attn ? M.n_attn : 1) * ctx * M.kvdim * 2); }
    if (M.arch == 1) {
        if (M.d_inner != M.qdim || M.sh_ff != M.n_ff) die("qwen35moe: d_inner must equal q dim and shared ff must equal expert ff");
        QKV = xmalloc(sizeof(float) * BMAX * (M.conv_ch > 2 * M.qdim ? M.conv_ch : 2 * M.qdim));
        ZB = xmalloc(sizeof(float) * BMAX * M.d_inner); GTB = xmalloc(sizeof(float) * BMAX * M.qdim);
        SGB = xmalloc(sizeof(float) * BMAX * M.sh_ff); SUB = xmalloc(sizeof(float) * BMAX * M.sh_ff);
        SSM_S = calloc((size_t)M.n_lin * M.dt_rank * M.d_state * M.d_state, sizeof(float));
        CONV_S = calloc((size_t)M.n_lin * (M.conv_k - 1) * M.conv_ch, sizeof(float));
    }
    inv_freq = xmalloc(sizeof(float) * M.n_rot / 2);
    for (int i = 0; i < M.n_rot / 2; i++) inv_freq[i] = powf(M.rope_base, -2.f * i / M.n_rot);

    printf("READY vocab=%d ctx=%d cache_mb=%lld slots=%d\n", M.vocab, ctx, cache_mb, nslots);
    if (g_viz) { fprintf(g_viz, "I layers=%d experts=%d used=%d slots=%d cache_mb=%lld dense_mb=%lld kv_mb=%lld ctx=%d slot_mb=%.3f lin=%d attn=%d file_mb=%lld\n",
                         M.n_layer, M.n_exp, M.n_used, nslots, cache_mb, dense_mb, kv_mb, ctx, slot_bytes / 1048576.0, M.n_lin, M.n_attn, (long long)(g_size >> 20)); fflush(g_viz); }

    // ---- line protocol on stdin
    //   P id id ...            append tokens to the context (batched prefill)
    //   G n temp top_k top_p eos1,eos2,...   generate; prints "T id" per token then "E reason"
    //   R                      reset context        Q   quit
    //   C / U                  checkpoint the conversation state in RAM / roll back to it
    //   H 0|1                  dense weights resident %% (1 = warm the missing pages) -> "OK pct MB secs"
    //   W path / O path        save / load the conversation state (KV + DeltaNet state + logits) -> "OK n_past MB secs"
    char *line = NULL; size_t cap = 0; int have_logits = 0;
    int *toks = malloc(sizeof(int) * ctx);
    while (getline(&line, &cap, stdin) > 0) {
        char why[256];
        if (line[0] == 'Q') break;
        if (line[0] == 'R') {
            n_past = 0; have_logits = 0;
            if (M.arch == 1) { memset(SSM_S, 0, sizeof(float) * M.n_lin * M.dt_rank * M.d_state * M.d_state); memset(CONV_S, 0, sizeof(float) * M.n_lin * (M.conv_k - 1) * M.conv_ch); }
            if (M.arch == 5) { memset(SSM_S, 0, sizeof(float) * g_ssm_floats); memset(CONV_S, 0, sizeof(float) * g_conv_floats); }
            printf("OK\n"); continue;
        }
        if (line[0] == 'C' || line[0] == 'U') { // C: checkpoint conversation state in RAM, U: roll back to it (type-ahead prefill)
            static float *ck_log, *ck_ssm, *ck_conv; static int ck_past = -1, ck_have;
            size_t ns = st_ssm_n(), nc = st_conv_n();
            if (!ck_log) { ck_log = xmalloc(sizeof(float) * M.vocab); if (ns) ck_ssm = xmalloc(sizeof(float) * ns); if (nc) ck_conv = xmalloc(sizeof(float) * nc); }
            if (line[0] == 'C') {
                memcpy(ck_log, LOGITS, sizeof(float) * M.vocab); if (ns) memcpy(ck_ssm, SSM_S, sizeof(float) * ns); if (nc) memcpy(ck_conv, CONV_S, sizeof(float) * nc);
                ck_past = n_past; ck_have = have_logits; g_hi_past = n_past; printf("OK %d\n", n_past);
            } else if (ck_past < 0) printf("E no_checkpoint\n");
            else if (M.arch == 5) printf("E rollback not supported for kimi-linear\n");
            else if (M.arch >= 2 && M.arch <= 3 && g_hi_past - ck_past > M.ring - M.swa_win) printf("E ring_overwritten\n"); // sliding-window rows already reused
            else { // KV rows past the checkpoint are simply overwritten by the next prefill
                memcpy(LOGITS, ck_log, sizeof(float) * M.vocab); if (ns) memcpy(SSM_S, ck_ssm, sizeof(float) * ns); if (nc) memcpy(CONV_S, ck_conv, sizeof(float) * nc);
                n_past = ck_past; have_logits = ck_have; printf("OK %d\n", n_past);
            }
            continue;
        }
        if (line[0] == 'H') { // H [0|1]: report dense residency, 1 = also fault missing dense pages back in (warm up while idle)
            int touch = atoi(line + 1); double mb = 0, t0 = now_s();
            double before = dense_scan(touch, &mb);
            printf("OK %.1f %.1f %.3f\n", before, mb, now_s() - t0);
            continue;
        }
        if (line[0] == 'W' || line[0] == 'O') { // W path: save conversation state, O path: load it
            char *path = line + 1; while (*path == ' ') path++;
            size_t pl = strlen(path); while (pl && (path[pl - 1] == '\n' || path[pl - 1] == '\r')) path[--pl] = 0;
            char err[1200]; double mb = 0, t0 = now_s(); int r;
            if (M.arch >= 2) { printf("E state files are not supported for this model yet\n"); continue; }
            if (line[0] == 'W') r = st_save(path, have_logits, err, sizeof err, &mb);
            else r = st_load(path, &have_logits, err, sizeof err, &mb);
            if (r) printf("E %s\n", err); else printf("OK %d %.1f %.3f\n", n_past, mb, now_s() - t0);
            continue;
        }
        if (line[0] == 'P') {
            int n = 0; char *p = line + 1, *e;
            for (;;) { long v = strtol(p, &e, 10); if (e == p) break; if (n >= ctx) break; toks[n++] = (int)v; p = e; }
            if (n_past + n >= ctx) { printf("E ctx_full\n"); continue; }
            reset_stats(); double t0 = now_s(); int stopped = 0;
            for (int i = 0; i < n; i += g_batch) {
                int T = n - i < g_batch ? n - i : g_batch;
                forward(toks + i, T, i + T == n);
                if (n > g_batch) { printf("S progress %d/%d tokens %.0fs\n", i + T, n, now_s() - t0); fflush(stdout); }
                viz_tick("prefill", i + T, now_s() - t0);
                if (soft_stop(why, sizeof why)) { stopped = 1; break; }
            }
            if (stopped) { have_logits = 0; printf("E guard %s\n", why); continue; }
            have_logits = n > 0;
            print_stats("prefill", n, now_s() - t0);
            printf("OK\n");
            continue;
        }
        if (line[0] == 'G') {
            int nmax = 256, top_k = 20; float temp = 0.7f, top_p = 0.8f; char eos[256] = "";
            sscanf(line + 1, "%d %f %d %f %255s", &nmax, &temp, &top_k, &top_p, eos);
            int eid[16], ne = 0; for (char *p = strtok(eos, ","); p && ne < 16; p = strtok(NULL, ",")) eid[ne++] = atoi(p);
            if (!have_logits) { printf("E no_context\n"); continue; }
            reset_stats(); double t0 = now_s(); int n = 0; const char *reason = "length"; g_user_stop = 0;
            for (; n < nmax; n++) {
                int id = sample(temp, top_k, top_p);
                printf("T %d\n", id);
                int stop = 0; for (int k = 0; k < ne; k++) if (id == eid[k]) stop = 1;
                if (stop) { reason = "eos"; break; }
                if (n_past + 1 >= ctx) { reason = "ctx_full"; break; }
                forward(&id, 1, 1);
                viz_tick("gen", n + 1, now_s() - t0);
                if (g_user_stop) { g_user_stop = 0; reason = "user_stop"; n++; break; }
                if (soft_stop(why, sizeof why)) { reason = why; have_logits = 0; break; }
            }
            print_stats("gen", n, now_s() - t0);
            printf("E %s\n", reason);
            continue;
        }
        if (line[0] == 'L') { // debug: top-k of current logits with softmax probabilities
            int k = atoi(line + 1); if (k <= 0 || k > 50) k = 10;
            float mx = -INFINITY; for (int i = 0; i < M.vocab; i++) if (LOGITS[i] > mx) mx = LOGITS[i];
            double z = 0; for (int i = 0; i < M.vocab; i++) z += exp(LOGITS[i] - mx);
            static char used[262144]; memset(used, 0, M.vocab);
            for (int j = 0; j < k; j++) { int b = -1; for (int i = 0; i < M.vocab; i++) if (!used[i] && (b < 0 || LOGITS[i] > LOGITS[b])) b = i; used[b] = 1;
                printf("L %d %.4f %.6f\n", b, LOGITS[b], exp(LOGITS[b] - mx) / z); }
            printf("OK\n"); continue;
        }
        printf("E bad_command\n");
    }
    if (g_trace) fclose(g_trace);
    kill(gp, SIGTERM);
    return 0;
}
