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
//  * v32: for inkling2 every cache slot is its own purgeable VM object, volatile while idle, so macOS drops idle slots under memory
//    pressure instead of compressing/swapping them (--purgeable 0|1). The engine re-reads a dropped expert from the SSD.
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
#include <mach/mach_vm.h>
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
    { static const char *fk; static int fi; if (!fi) { fi = 1; fk = getenv("SSDMOE_SWAPFAKE"); } // v46 test hook
      if (fk) { long long v = 0; FILE *f = fopen(fk, "r"); if (f) { if (fscanf(f, "%lld", &v) != 1) v = 0; fclose(f); } return v; } }
    struct xsw_usage u; size_t sz = sizeof u;
    if (sysctlbyname("vm.swapusage", &u, &sz, NULL, 0)) return 0;
    return (long long)(u.xsu_used >> 20);
}
static int pressure_level(void) { // 1 normal, 2 warn, 4 critical
    int v = 0; size_t sz = sizeof v;
    { static const char *fk; static int fi; if (!fi) { fi = 1; fk = getenv("SSDMOE_PRESSFAKE"); } // v50 test hook
      if (fk) { v = 1; FILE *f = fopen(fk, "r"); if (f) { if (fscanf(f, "%d", &v) != 1) v = 1; fclose(f); } return v; } }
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
enum { SWSTOP_MB = 8192, CRIT_PAUSE_S = 20 }; // v50: swap growth that really stops an answer (max_swap_growth_mb now only shrinks the cache); wait this long at critical pressure
static long long swap_stop_mb(const Guard *g) { return g->max_swap_growth_mb > SWSTOP_MB ? g->max_swap_growth_mb : SWSTOP_MB; }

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
static double g_swstep = 10.0; // v46: seconds per sample (SSDMOE_SWSTEP, tests only)
static pthread_mutex_t g_swmu = PTHREAD_MUTEX_INITIALIZER; // v46: main thread, mem_thread and the sampler share the history
static long long swap_base_mb(long long sw, long long start) {
    pthread_mutex_lock(&g_swmu);
    double t = now_s(); int i; long long m = sw;
    if (g_swn == 0) { g_swh[0] = start; g_swn = 1; g_swi = 1 % SWW; g_swt = t; }
    if (t - g_swt >= g_swstep) { g_swh[g_swi] = sw; g_swi = (g_swi + 1) % SWW; if (g_swn < SWW) g_swn++; g_swt = t; }
    for (i = 0; i < g_swn; i++) if (g_swh[i] < m) m = g_swh[i];
    pthread_mutex_unlock(&g_swmu);
    return m;
}
static long long swap_recent_mb(long long sw) { // v39: growth over the last 10-20 s (sample before the newest)
    pthread_mutex_lock(&g_swmu);
    long long r = g_swn < 2 ? sw - g_swh[0] : sw - g_swh[(g_swi - 2 + SWW) % SWW];
    pthread_mutex_unlock(&g_swmu);
    return r;
}
static int guard_violation(pid_t pid, const Guard *g, char *why, size_t n, double frac, int *crit_ms_acc, int step_ms) {
    long long sw_now = swap_used_mb();
    long long fp = footprint_mb(pid), sw = sw_now - swap_base_mb(sw_now, g->swap0_mb), vf = vm_free_mb();
    int pl = pressure_level();
    if (pl >= 4) *crit_ms_acc += step_ms; else *crit_ms_acc = 0;
    double ffrac = frac < 1.0 ? 0.95 : 1.0; // the cache alone is ~75% of the footprint limit, so the soft stop only fires near the hard limit
    if (fp > g->max_footprint_mb * ffrac) { snprintf(why, n, "engine footprint %lld MB > limit %lld MB", fp, (long long)(g->max_footprint_mb * ffrac)); return 1; }
    const long long sws = swap_stop_mb(g); // v50: was max_swap_growth_mb (1024): macOS moving other apps to swap is normal and must not cut the answer
    if (sw > sws * frac && swap_recent_mb(sw_now) > 48) { snprintf(why, n, "swap grew %lld MB in 10 min > limit %lld MB", sw, (long long)(sws * frac)); return 1; }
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
            const long long kfp = footprint_mb(parent), ksw = swap_used_mb(), kvf = vm_free_mb(); const int kpl = pressure_level(); // v46: read before the kill
            kill(parent, SIGKILL);
            time_t t = time(NULL); char ts[64]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
            snprintf(msg, sizeof msg, "%s GUARD KILLED ssdmoe pid %d: %s (footprint %lld MB, swap used %lld MB, swap-disk free %lld MB, pressure %d)\n",
                     ts, parent, why, kfp, ksw, kvf, kpl);
            guard_log(G.log_path, msg);
            _exit(0);
        }
    }
}

// ---------------------------------------------------------------- GGUF
enum { T_F32 = 0, T_F16 = 1, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q2_K = 10, T_IQ4_NL = 20, T_IQ3_S = 21, T_MXFP4 = 39, T_BF16 = 30, T_NVFP4 = 40, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14 };
typedef struct { char name[96]; int type, nd; uint64_t ne[4]; uint64_t off; } Tensor;
static const char *g_path_model, *g_path_split; static int g_fd; static uint8_t *g_map; static size_t g_size; static uint64_t g_data;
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
typedef struct { const char *k; const uint8_t *p; uint32_t at; uint64_t n; } KA; // numeric header arrays we need (qwen4exp)
static KA g_ka[8]; static int g_nka;
static void want_arr(const char *k) { if (g_nka < 8) g_ka[g_nka++].k = k; }
static uint64_t arr_n(const char *k) { for (int i = 0; i < g_nka; i++) if (!strcmp(g_ka[i].k, k)) return g_ka[i].p ? g_ka[i].n : 0; return 0; }
static uint64_t arr_u64(const char *k, uint64_t i) {
    for (int a = 0; a < g_nka; a++) if (!strcmp(g_ka[a].k, k)) { const KA *x = &g_ka[a]; if (!x->p || i >= x->n) die("header array %s: index out of range", k);
        switch (x->at) { case 0: case 7: return x->p[i]; case 2: { uint16_t v; memcpy(&v, x->p + 2 * i, 2); return v; } case 4: case 5: { uint32_t v; memcpy(&v, x->p + 4 * i, 4); return v; }
                         case 10: case 11: { uint64_t v; memcpy(&v, x->p + 8 * i, 8); return v; } default: die("header array %s: unsupported type", k); } }
    die("header array %s not found", k); return 0;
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
        case T_Q5_K: return n / 256 * 176; case T_Q3_K: return n / 256 * 110; case T_Q8_0: return n / 32 * 34; case T_Q5_1: return n / 32 * 24; case T_Q5_0: return n / 32 * 22; case T_Q2_K: return n / 256 * 84; case T_IQ3_S: return n / 256 * 110; case T_MXFP4: return n / 32 * 17; case T_IQ4_NL: return n / 32 * 18; case T_NVFP4: return n / 64 * 36; case T_BF16: return n * 2;
    }
    die("unsupported tensor type %d", type); return 0;
}
static uint64_t tensor_bytes_opt(const Tensor *t) {
    switch (t->type) { case T_F32: case T_F16: case T_Q4_K: case T_Q6_K: case T_Q5_K: case T_Q3_K: case T_Q8_0: case T_Q5_1: case T_Q2_K: case T_IQ3_S: case T_MXFP4: case T_IQ4_NL: case T_NVFP4: case T_BF16: case T_Q5_0: break; default: return 0; }
    uint64_t rows = 1;
    for (int d = 1; d < t->nd; d++) { if (rows > UINT64_MAX / t->ne[d]) return UINT64_MAX; rows *= t->ne[d]; }
    uint64_t rb = row_bytes(t->type, t->ne[0]);
    return rb && rows > UINT64_MAX / rb ? UINT64_MAX : rows * rb;
}
static void gguf_open(const char *path) {
    g_fd = open(path, O_RDONLY); g_path_split = path;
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
        const uint8_t *v0 = g_cur;
        skip_value(t, &num, &has);
        if (t == 9) for (int j = 0; j < g_nka; j++) if (strlen(g_ka[j].k) == kl && !memcmp(g_ka[j].k, k, kl)) { memcpy(&g_ka[j].at, v0, 4); memcpy(&g_ka[j].n, v0 + 4, 8); g_ka[j].p = v0 + 12; }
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
typedef struct { int8_t *q; float *d; int32_t *s; int n; const float *f; } Q8; // activations, blocks of 32 (f: the unquantized source, debug only)
static int g_exact; // SSDMOE_EXACT=1: dequantized F32 weights x unquantized activations (slow reference path for checking a port)
static void q8_alloc(Q8 *a, int n) { a->n = n; a->q = xmalloc(n); a->d = xmalloc(n / 32 * 4); a->s = xmalloc(n / 32 * 4); }
static void q8_quant_range(Q8 *a, const float *x, int b0, int b1) { // blocks [b0, b1): scale = amax / 127, round to nearest even (as lrintf)
    for (int b = b0; b < b1; b++) {
        const float *xb = x + b * 32; float32x4_t m = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + i)));
        const float amax = vmaxvq_f32(m), d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f; const float32x4_t vid = vdupq_n_f32(id); int32x4_t sum = vdupq_n_s32(0);
        for (int i = 0; i < 32; i += 16) {
            int32x4_t v0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), vid)), v1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vid));
            int32x4_t v2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 8), vid)), v3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vid));
            sum = vaddq_s32(vaddq_s32(sum, vaddq_s32(v0, v1)), vaddq_s32(v2, v3));
            vst1q_s8(a->q + b * 32 + i, vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(v0), vmovn_s32(v1))), vmovn_s16(vcombine_s16(vmovn_s32(v2), vmovn_s32(v3)))));
        }
        a->d[b] = d; a->s[b] = vaddvq_s32(sum);
    }
}
static void q8_quant(Q8 *a, const float *x) { a->f = x; q8_quant_range(a, x, 0, a->n / 32); }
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
// NVFP4 block (36 B / 64): d[4] (UE4M3 per 16, incl. the 1/2 of the doubled E2M1 table) qs[32]; sub-block s: qs[8s..8s+7], lo nibble = elem j, hi = j+8
static float ue4m3_tab[256];
static void ue4m3_init(void) {
    for (int x = 0; x < 256; x++) { int e = (x >> 3) & 0xF, m = x & 7; float r;
        if (x == 0 || x == 0x7F) r = 0; else if (e == 0) r = ldexpf((float)m, -9); else r = ldexpf(1.f + m / 8.f, e - 7);
        ue4m3_tab[x] = r * 0.5f; }
}
static float dot_nvfp4(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 64; const int8x16_t tbl = vld1q_s8(kv_mxfp4); const uint8x16_t m4 = vdupq_n_u8(0xF);
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = acc0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + b * 36;
        float32x4_t s4 = { ue4m3_tab[blk[0]], ue4m3_tab[blk[1]], ue4m3_tab[blk[2]], ue4m3_tab[blk[3]] };
        const uint8x16_t q0 = vld1q_u8(blk + 4), q1 = vld1q_u8(blk + 20);
        const int8_t *xq = x->q + b * 64;
        int8x16_t a0 = vld1q_s8(xq), c0 = vld1q_s8(xq + 16), a1 = vld1q_s8(xq + 32), c1 = vld1q_s8(xq + 48);
        int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q0, m4)), vcombine_s8(vget_low_s8(a0), vget_low_s8(c0))), vqtbl1q_s8(tbl, vshrq_n_u8(q0, 4)), vcombine_s8(vget_high_s8(a0), vget_high_s8(c0)));
        int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q1, m4)), vcombine_s8(vget_low_s8(a1), vget_low_s8(c1))), vqtbl1q_s8(tbl, vshrq_n_u8(q1, 4)), vcombine_s8(vget_high_s8(a1), vget_high_s8(c1)));
        acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(v0), vmulq_n_f32(vzip1q_f32(s4, s4), x->d[2 * b]));
        acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(v1), vmulq_n_f32(vzip2q_f32(s4, s4), x->d[2 * b + 1]));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
}
// two rows per call: x loads/shuffles shared (measured +36% per core, bit-identical to dot_nvfp4)
static void dot_nvfp4_x2(const uint8_t *r0, const uint8_t *r1, const Q8 *x, float *o0, float *o1) {
    const int nb = x->n / 64; const int8x16_t tbl = vld1q_s8(kv_mxfp4); const uint8x16_t m4 = vdupq_n_u8(0xF);
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, b0 = a0, b1 = a0;
    for (int b = 0; b < nb; b++) {
        const int8_t *xq = x->q + b * 64;
        int8x16_t p0 = vld1q_s8(xq), c0 = vld1q_s8(xq + 16), p1 = vld1q_s8(xq + 32), c1 = vld1q_s8(xq + 48);
        int8x16_t xl0 = vcombine_s8(vget_low_s8(p0), vget_low_s8(c0)), xh0 = vcombine_s8(vget_high_s8(p0), vget_high_s8(c0));
        int8x16_t xl1 = vcombine_s8(vget_low_s8(p1), vget_low_s8(c1)), xh1 = vcombine_s8(vget_high_s8(p1), vget_high_s8(c1));
        const float d0 = x->d[2 * b], d1 = x->d[2 * b + 1];
        { const uint8_t *k = r0 + b * 36; float32x4_t s4 = { ue4m3_tab[k[0]], ue4m3_tab[k[1]], ue4m3_tab[k[2]], ue4m3_tab[k[3]] };
          uint8x16_t q0 = vld1q_u8(k + 4), q1 = vld1q_u8(k + 20);
          int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q0, m4)), xl0), vqtbl1q_s8(tbl, vshrq_n_u8(q0, 4)), xh0);
          int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q1, m4)), xl1), vqtbl1q_s8(tbl, vshrq_n_u8(q1, 4)), xh1);
          a0 = vfmaq_f32(a0, vcvtq_f32_s32(v0), vmulq_n_f32(vzip1q_f32(s4, s4), d0)); a1 = vfmaq_f32(a1, vcvtq_f32_s32(v1), vmulq_n_f32(vzip2q_f32(s4, s4), d1)); }
        { const uint8_t *k = r1 + b * 36; float32x4_t s4 = { ue4m3_tab[k[0]], ue4m3_tab[k[1]], ue4m3_tab[k[2]], ue4m3_tab[k[3]] };
          uint8x16_t q0 = vld1q_u8(k + 4), q1 = vld1q_u8(k + 20);
          int32x4_t v0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q0, m4)), xl0), vqtbl1q_s8(tbl, vshrq_n_u8(q0, 4)), xh0);
          int32x4_t v1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(tbl, vandq_u8(q1, m4)), xl1), vqtbl1q_s8(tbl, vshrq_n_u8(q1, 4)), xh1);
          b0 = vfmaq_f32(b0, vcvtq_f32_s32(v0), vmulq_n_f32(vzip1q_f32(s4, s4), d0)); b1 = vfmaq_f32(b1, vcvtq_f32_s32(v1), vmulq_n_f32(vzip2q_f32(s4, s4), d1)); }
    }
    *o0 = vaddvq_f32(vaddq_f32(a0, a1)); *o1 = vaddvq_f32(vaddq_f32(b0, b1));
}
static void deq_nvfp4(const uint8_t *row, float *y, int n) {
    for (int b = 0; b < n / 64; b++) {
        const uint8_t *blk = row + b * 36;
        for (int s = 0; s < 4; s++) { const float d = ue4m3_tab[blk[s]]; const uint8_t *q = blk + 4 + s * 8;
            for (int j = 0; j < 8; j++) { y[j] = d * kv_mxfp4[q[j] & 0xF]; y[j + 8] = d * kv_mxfp4[q[j] >> 4]; } y += 16; }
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
#define T_I8K 100 // per block of 256: 16 F32 sub-scales, 1 F32 d, 256 int8 (q - 32) = 324 bytes
static float dot_i8k(const uint8_t *row, const Q8 *x) {
    const int nb = x->n / 256; float32x4_t acc = vdupq_n_f32(0); const int32x4_t z = vdupq_n_s32(0);
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 324; const float *sc = (const float *)blk; const int8_t *w = (const int8_t *)(blk + 68);
        const int8_t *xq = x->q + b * 256; const float *xd = x->d + b * 8; int32x4_t r[16];
        for (int k = 0; k < 16; k++) r[k] = vdotq_s32(z, vld1q_s8(w + 16 * k), vld1q_s8(xq + 16 * k));
        const float32x4_t xd0 = vld1q_f32(xd), xd1 = vld1q_f32(xd + 4);
        float32x4_t t = vmulq_f32(vmulq_f32(red4(r[0], r[1], r[2], r[3]), vld1q_f32(sc)), vzip1q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[4], r[5], r[6], r[7]), vld1q_f32(sc + 4)), vzip2q_f32(xd0, xd0));
        t = vfmaq_f32(t, vmulq_f32(red4(r[8], r[9], r[10], r[11]), vld1q_f32(sc + 8)), vzip1q_f32(xd1, xd1));
        t = vfmaq_f32(t, vmulq_f32(red4(r[12], r[13], r[14], r[15]), vld1q_f32(sc + 12)), vzip2q_f32(xd1, xd1));
        acc = vfmaq_n_f32(acc, t, sc[16]);
    }
    return vaddvq_f32(acc);
}
static void deq_row(int type, const uint8_t *row, float *y, int n);
static float dot_exact(int type, const uint8_t *row, const Q8 *x) { float w[8192]; deq_row(type, row, w, x->n); double s = 0; for (int i = 0; i < x->n; i++) s += (double)w[i] * x->f[i]; return (float)s; }
static inline float dot_row(int type, const uint8_t *row, const Q8 *x) {
    if (__builtin_expect(g_exact, 0)) return dot_exact(type, row, x);
    switch (type) { case T_I8K: return dot_i8k(row, x); case T_Q4_K: return dot_q4k_v2(row, x); case T_Q6_K: return dot_q6k_v2(row, x); case T_Q5_K: return dot_q5k(row, x); case T_Q3_K: return dot_q3k_v2(row, x); case T_Q5_1: return dot_q5_1(row, x); case T_Q2_K: return dot_q2k(row, x); case T_IQ3_S: return dot_iq3s(row, x); case T_MXFP4: return dot_mxfp4(row, x); case T_IQ4_NL: return dot_iq4nl(row, x); case T_NVFP4: return dot_nvfp4(row, x); default: return dot_q8_0(row, x); }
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
static void deq_q5_0(const uint8_t *row, float *y, int n);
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

static void deq_q5_0(const uint8_t *row, float *y, int n) { // ggml dequantize_row_q5_0
    for (int b = 0; b < n / 32; b++) { const uint8_t *p = row + (size_t)b * 22, *qs = p + 6; const float d = h2f(p); uint32_t qh; memcpy(&qh, p + 2, 4);
        for (int j = 0; j < 16; j++) { const uint8_t h0 = ((qh >> j) << 4) & 0x10, h1 = (qh >> (j + 12)) & 0x10;
            y[b * 32 + j] = (float)(((qs[j] & 0x0F) | h0) - 16) * d; y[b * 32 + j + 16] = (float)(((qs[j] >> 4) | h1) - 16) * d; } }
}
static void deq_row(int type, const uint8_t *row, float *y, int n) {
    switch (type) { case T_Q4_K: deq_q4k(row, y, n); break; case T_Q6_K: deq_q6k(row, y, n); break; case T_Q5_K: deq_q5k(row, y, n); break; case T_Q3_K: deq_q3k(row, y, n); break;
        case T_Q8_0: deq_q8_0(row, y, n); break; case T_Q5_1: deq_q5_1(row, y, n); break; case T_Q2_K: deq_q2k(row, y, n); break; case T_IQ3_S: deq_iq3s(row, y, n); break; case T_MXFP4: deq_mxfp4(row, y, n); break; case T_IQ4_NL: deq_iq4nl(row, y, n); break; case T_NVFP4: deq_nvfp4(row, y, n); break; case T_Q5_0: deq_q5_0(row, y, n); break; case T_F32: memcpy(y, row, n * 4); break; default: die("deq type %d", type); }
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
    int split;                                      // v29: expert lives in two cache slots (gate_up | down)
    const float *gscale;                            // inkling2: per-expert gate_up output scale (NVFP4)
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
    int hc; uint64_t ram_bytes;                                        // qwen4exp: number of residual streams (arch 1 + hyper-connections); weights copied into RAM
} M;

static W wload(const char *name) {
    Tensor *t = tensor(name); W w;
    w.p = g_map + g_data + t->off; w.type = t->type; w.n_in = (int)t->ne[0]; w.n_out = (int)t->ne[1];
    w.rowb = row_bytes(t->type, t->ne[0]);
    if (w.type != T_Q3_K && w.type != T_Q4_K && w.type != T_Q6_K && w.type != T_Q5_K && w.type != T_Q8_0 && w.type != T_Q5_1 && w.type != T_Q2_K && w.type != T_IQ3_S && w.type != T_MXFP4 && w.type != T_IQ4_NL && w.type != T_NVFP4) die("%s: dense type %d unsupported", name, w.type);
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
static void model_load_ink(void);
static void model_load_q4(void);
static void model_load(void) {
    if (kv_get("qwen4exp.block_count", 0) > 0) { model_load_q4(); return; }
    if (kv_get("inkling2_loop.block_count", 0) > 0) { model_load_ink(); return; }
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
#define XRMAX 512
static struct { const void *p; size_t n; } g_xr[XRMAX]; static int g_nxr; // further always-used dense ranges (qwen4exp BF16 mixers)
static void xr_add(const void *p, size_t n) { if (g_nxr < XRMAX) { g_xr[g_nxr].p = p; g_xr[g_nxr].n = n; g_nxr++; } }
static void prefetch_dense(void) { // sequential readahead of everything that is used for every token
    for (int i = 0; i < g_nxr; i++) willneed(g_xr[i].p, g_xr[i].n);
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
    for (int i = 0; i < g_nxr; i++) dense_range(g_xr[i].p, g_xr[i].n, touch, &tot, &res, &ld);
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
typedef struct { int key, state, pins; uint64_t last; int alt, vol; } Slot; // alt: holds the smaller alternative-quant copy; vol: marked discardable (v32)
static Slot *slots; static int nslots; static uint8_t *slotmem; static size_t slot_bytes;
static int g_active; // elastic cache: only slots [0, g_active) are used; nslots = capacity (virtual memory only)
static int g_pfg_keepmap; static uint8_t *g3_reus; // g3: the GPU maps the whole slot cache -> a released slot keeps its mapping (pages given back with madvise); g3_reus[i] = slot i was given back
// v31: wire the active part of the expert cache. Unwired, macOS compresses slots it thinks are cold as soon as other apps want RAM and every later
// use decompresses them page by page (measured: 2.4M soft faults and 60 s of kernel time per 240 tokens at 5 GB with Chrome open). Wired, the
// squeeze shows up as low free RAM / swap growth instead, which the elastic controller already answers by shrinking.
static int g_careful = -1; // --careful 0|1 (default: on for inkling2)
static int g_lock_cache = -1; // --lock-cache 1 to wire the cache (default off)
static void cache_lock_range(int from, int to) { // slots [from, to)
    if (g_lock_cache <= 0 || to <= from) return;
    if (mlock(slotmem + (size_t)from * slot_bytes, (size_t)(to - from) * slot_bytes)) { fprintf(stderr, "[ssdmoe] cannot lock the expert cache (%s): continuing unlocked\n", strerror(errno)); g_lock_cache = 0; }
}
// v32: discardable cache. Each slot is its own purgeable VM object. Idle slots are marked volatile: when other apps need RAM macOS simply drops
// them (no compression, no swap) and the engine reads the expert from the SSD again. Before v32 the cache was plain anonymous memory, which macOS
// had to compress and swap because weights do not compress: that is what slowed the engine down and tripped the swap guard with Chrome open.
// A slot is non-volatile whenever it is pinned or loading, so data in use can never disappear.
static long long g_purge_low = 700; static int g_purge = -1, g_purge_tol = 16; static double g_purge_wait = 3.0; static uint64_t g_purged; // --purgeable 0|1
static inline mach_vm_address_t slot_addr(int s) { return (mach_vm_address_t)(uintptr_t)(slotmem + (size_t)s * slot_bytes); }
// v32b: slots are volatile only while the Mac is short of RAM (g_vol_on, set by the memory thread on swap growth / pressure / low free RAM).
// Always-volatile lost up to 40% speed on long answers: macOS drops volatile memory before it shrinks its own file cache, so any file activity
// of other apps ate the cache (934 -> 34 slots with 3+ GB "free"). Normally the cache is plain memory again; in trouble it becomes droppable.
static volatile int g_vol_on;
static void slot_make_vol(int s) { // caller holds cmu; slot is READY and unpinned
    if (g_purge <= 0 || !g_vol_on || slots[s].vol) return;
    int st = VM_PURGABLE_VOLATILE; if (mach_vm_purgable_control(mach_task_self(), slot_addr(s), VM_PURGABLE_SET_STATE, &st) == KERN_SUCCESS) slots[s].vol = 1;
}
static int slot_make_nonvol(int s) { // caller holds cmu; returns 1 when macOS had discarded the contents
    if (g_purge <= 0) return 0;
    int st = VM_PURGABLE_NONVOLATILE; kern_return_t k = mach_vm_purgable_control(mach_task_self(), slot_addr(s), VM_PURGABLE_SET_STATE, &st);
    slots[s].vol = 0; return k == KERN_SUCCESS && (st & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_EMPTY;
}
static int slot_is_gone(int s) { // caller holds cmu; volatile slot: has macOS discarded it?
    int st = 0; return mach_vm_purgable_control(mach_task_self(), slot_addr(s), VM_PURGABLE_GET_STATE, &st) == KERN_SUCCESS && (st & VM_PURGABLE_STATE_MASK) == VM_PURGABLE_EMPTY;
}
static int *slot_of;
static pthread_mutex_t cmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ccv = PTHREAD_COND_INITIALIZER, qcv = PTHREAD_COND_INITIALIZER;
static int *rq; static int rq_head, rq_tail, rq_n;
static uint64_t ctick;
static struct { uint64_t hits, misses, bytes, pf_issued, pf_used; double io_wait, t_attn, t_moe, t_out, t_route; } ST;
static int *pf_mark; // key -> 1 if loaded by prefetch and not yet used
static uint32_t *kfreq; static uint64_t g_nacc; static int g_evict = 0; // 0 LRU, 1 LFU with aging (decode-demand counts, halved every 32 tokens)
static int g_nio = 4; static const char *g_io_path;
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
static int g_nk; static int g_split; // v29: keys >= g_nk = the down half of a split layer's expert (key - g_nk = primary key)
static inline int is_split(int l) { return g_split && M.L[l].split; }
static size_t key_bytes(int key) {
    if (g_nk && key >= g_nk) return M.L[(key - g_nk) / M.n_exp].down_eb;
    const Layer *L = &M.L[key / M.n_exp]; return L->split ? L->gate_eb + L->up_eb : L->gate_eb + L->up_eb + L->down_eb; }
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
#include <dispatch/dispatch.h>
static int g_mir_pct = 60, g_mir_par = 4; // share of each expert read from the mirror disk, and how many parallel chunks it is cut into there
typedef struct { int fd; uint8_t *dst; size_t n; uint64_t off; } RSeg;
static void rseg_fn(void *c) { RSeg *r = c; read_full(r->fd, r->dst, r->n, r->off); }
// one expert = up to 3 file segments laid out back to back in dst; the head comes from fd (this thread), the tail from mfd in parallel chunks
static void read_two(int fd, int mfd, uint8_t *dst, const uint64_t *off, const size_t *len, int ns) {
    size_t tot = 0; for (int i = 0; i < ns; i++) tot += len[i];
    size_t cutA = (tot * (100 - g_mir_pct) / 100) & ~(size_t)16383, chunk = ((tot - cutA) / g_mir_par + 16383) & ~(size_t)16383;
    RSeg job[16]; int nj = 0; RSeg mine[4]; int nm = 0; size_t pos = 0;
    dispatch_group_t g = dispatch_group_create(); dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (int i = 0; i < ns; i++) { size_t o = 0;
        while (o < len[i]) { size_t gp = pos + o, n;
            if (gp < cutA) { n = cutA - gp; if (n > len[i] - o) n = len[i] - o; mine[nm++] = (RSeg){ fd, dst + gp, n, off[i] + o }; }
            else { size_t inb = (gp - cutA) % chunk; n = chunk - inb; if (n > len[i] - o) n = len[i] - o;
                   if (nj < 16) { job[nj] = (RSeg){ mfd, dst + gp, n, off[i] + o }; dispatch_group_async_f(g, q, &job[nj], rseg_fn); nj++; } else read_full(mfd, dst + gp, n, off[i] + o); }
            o += n; }
        pos += len[i]; }
    for (int i = 0; i < nm; i++) rseg_fn(&mine[i]);
    dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
#if !__has_feature(objc_arc)
    dispatch_release(g);
#endif
}
static const char *g_mirror; // --mirror: identical copy of the GGUF on a second disk, half of the io threads read from it
static void *io_thread(void *arg) {
    (void)arg; int fd = open(g_io_path, O_RDONLY), mfd = -1;
    if (fd < 0) die("io open failed");
    if (g_mirror) { mfd = open(g_mirror, O_RDONLY); if (mfd < 0) die("mirror open failed"); fcntl(mfd, F_NOCACHE, 1); fcntl(mfd, F_RDAHEAD, 0); }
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
        uint8_t *dst = slotmem + (size_t)s * slot_bytes;
        if (key >= g_nk) { // down half of a split expert
            const int pk = key - g_nk; const Layer *L = &M.L[pk / M.n_exp]; int e = pk % M.n_exp;
            if (mfd >= 0) { uint64_t o1[1] = { L->down_off + (uint64_t)e * L->down_eb }; size_t l1[1] = { L->down_eb }; read_two(fd, mfd, dst, o1, l1, 1); } else
            read_full(fd, dst, L->down_eb, L->down_off + (uint64_t)e * L->down_eb);
            pthread_mutex_lock(&cmu); slots[s].state = S_READY; if (!slots[s].pins) slot_make_vol(s); ST.bytes += L->down_eb; pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu);
            continue;
        }
        const Layer *L = &M.L[key / M.n_exp]; int e = key % M.n_exp;
        if (alt) {
            size_t nb = EDA[key / M.n_exp].bytes; read_full(afd[ak_file[key]], dst, nb, ak_off[key]);
            pthread_mutex_lock(&cmu); slots[s].state = S_READY; if (!slots[s].pins) slot_make_vol(s); ST.bytes += nb; g_alt_reads++; pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu);
            continue;
        }
        if (mfd >= 0 && !g_npack) { uint64_t o3[3] = { L->gate_off + (uint64_t)e * L->gate_eb, L->up_off + (uint64_t)e * L->up_eb, L->down_off + (uint64_t)e * L->down_eb };
            size_t l3[3] = { L->gate_eb, L->up_eb, L->down_eb }; int ns = 0; uint64_t oo[3]; size_t ll[3];
            for (int i = 0; i < (L->split ? 2 : 3); i++) if (l3[i]) { oo[ns] = o3[i]; ll[ns] = l3[i]; ns++; }
            read_two(fd, mfd, dst, oo, ll, ns); } else
        if (g_npack) read_full(pfd[pk_file[key]], dst, L->gate_eb + L->up_eb + L->down_eb, pk_off[key]); else {
        read_full(fd, dst, L->gate_eb, L->gate_off + (uint64_t)e * L->gate_eb);
        read_full(fd, dst + L->gate_eb, L->up_eb, L->up_off + (uint64_t)e * L->up_eb);
        if (!L->split) read_full(fd, dst + L->gate_eb + L->up_eb, L->down_eb, L->down_off + (uint64_t)e * L->down_eb); }
        pthread_mutex_lock(&cmu);
        slots[s].state = S_READY; if (!slots[s].pins) slot_make_vol(s); ST.bytes += L->gate_eb + L->up_eb + (L->split ? 0 : L->down_eb);
        pthread_cond_broadcast(&ccv);
        pthread_mutex_unlock(&cmu);
    }
    return NULL;
}
// Returns slot or -1 if every slot is busy. Caller holds cmu.
static int acquire_locked(int key, int pin, int prefetch, int alt) {
    if (!prefetch) {
        kfreq[key]++;
        if (++g_nacc % ((uint64_t)32 * M.n_layer * M.n_used) == 0) for (int i = 0; i < g_nk * (g_split ? 2 : 1); i++) kfreq[i] >>= 1;
    }
    int s = slot_of[key];
    if (s >= 0) {
        if (pin && slots[s].vol && slot_make_nonvol(s)) { // macOS discarded this slot while it was idle: read it again (counts as a miss)
            slots[s].last = ++ctick; slots[s].pins++; slots[s].state = S_LOADING; g_purged++;
            rq_head = (rq_head + nslots - 1) % nslots; rq[rq_head] = s; rq_n++;
            if (!prefetch) { ST.misses++; g_last_src = 's'; pf_mark[key] = 0; }
            pthread_cond_signal(&qcv);
            return s;
        }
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
    slot_make_nonvol(best);
    if (g3_reus && g3_reus[best]) { madvise(slotmem + (size_t)best * slot_bytes, slot_bytes, MADV_FREE_REUSE); g3_reus[best] = 0; } // g3
    slots[best] = (Slot){ key, S_LOADING, pin ? 1 : 0, ++ctick, alt, 0 };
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
    int s = slot_of[key];
    if (s < 0) acquire_locked(key, 0, 1, alt);
    else if (slots[s].vol && slot_is_gone(s)) { // cached on paper but macOS discarded it: reload ahead of time
        slot_make_nonvol(s); slots[s].state = S_LOADING; slots[s].last = ++ctick; g_purged++;
        rq[rq_tail] = s; rq_tail = (rq_tail + 1) % nslots; rq_n++; ST.pf_issued++; pf_mark[key] = 1; pthread_cond_signal(&qcv);
    }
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
    pthread_mutex_lock(&cmu); if (--slots[s].pins == 0 && slots[s].state == S_READY) slot_make_vol(s); pthread_cond_broadcast(&ccv); pthread_mutex_unlock(&cmu);
}
static void cache_init(const char *path, size_t cache_mb, size_t init_mb) {
    slot_bytes = 0; g_nk = M.n_layer * M.n_exp;
    if (M.arch == 6 && !g_npack && !g_nalt && !getenv("SSDMOE_NOSPLIT")) { // v29: slot = the common (smallest) expert; bigger layers split into gate_up | down
        size_t tmin = (size_t)-1; for (int l = 0; l < M.n_layer; l++) { size_t b = M.L[l].gate_eb + M.L[l].down_eb; if (b < tmin) tmin = b; }
        for (int l = 0; l < M.n_layer; l++) { const Layer *L = &M.L[l];
            if (L->gate_eb + L->down_eb > tmin && L->gate_eb <= tmin && L->down_eb <= tmin) { M.L[l].split = 1; g_split = 1; } }
        if (g_split) { int ns = 0; for (int l = 0; l < M.n_layer; l++) ns += M.L[l].split; logi("split experts: %d layers keep gate_up and down in separate slots", ns); }
    }
    for (int l = 0; l < M.n_layer; l++) {
        const Layer *L = &M.L[l]; size_t b = L->split ? (L->gate_eb > L->down_eb ? L->gate_eb : L->down_eb) : L->gate_eb + L->up_eb + L->down_eb;
        if (b > slot_bytes) slot_bytes = b;
    }
    slot_bytes = (slot_bytes + 16383) & ~(size_t)16383;
    nslots = (int)((cache_mb << 20) / slot_bytes);
    g_active = (int)((init_mb << 20) / slot_bytes); if (g_active > nslots) g_active = nslots; if (g_active < 1) g_active = 1;
    // anonymous mapping: pages are only counted when filled, and a slot range can be handed back to macOS (mmap MAP_FIXED over it)
    slotmem = mmap(NULL, (size_t)nslots * slot_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (slotmem == MAP_FAILED) die("cannot reserve expert cache (%zu MB)", cache_mb);
    if (g_careful < 0) g_careful = M.arch == 6;
    if (g_purge < 0) g_purge = M.arch == 6; // default: on for inkling2 (its cache is the part of the engine that does not fit beside a browser), off for the others
    if (g_lock_cache > 0) g_purge = 0; // a wired cache cannot be discardable
    if (g_purge > 0) { // one purgeable VM object per slot, placed over the reserved range
        for (int i = 0; i < nslots && g_purge > 0; i++) { mach_vm_address_t a = (mach_vm_address_t)(uintptr_t)(slotmem + (size_t)i * slot_bytes);
            if (mach_vm_allocate(mach_task_self(), &a, slot_bytes, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE | VM_FLAGS_PURGABLE) != KERN_SUCCESS) {
                fprintf(stderr, "[ssdmoe] cannot make the expert cache discardable (slot %d): using plain memory\n", i);
                if (mmap(slotmem, (size_t)nslots * slot_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) die("cannot reserve expert cache");
                g_purge = 0; } }
        if (g_purge > 0) fprintf(stderr, "[ssdmoe] expert cache is discardable: when the Mac runs short of RAM, macOS can drop idle slots instead of swapping them (--purgeable 0 to disable)\n");
    }
    if (g_lock_cache < 0) g_lock_cache = 0; // off by default: wiring the cache makes macOS swap out other apps (measured: swap +2.5 GB in a few runs, guard stops)
    cache_lock_range(0, g_active); if (g_lock_cache > 0) fprintf(stderr, "[ssdmoe] expert cache is locked in RAM (--lock-cache 0 to disable)\n");
    slots = calloc(nslots, sizeof(Slot)); rq = calloc(nslots, sizeof(int));
    const int nkt = g_nk * (g_split ? 2 : 1);
    slot_of = malloc(sizeof(int) * nkt); pf_mark = calloc(nkt, sizeof(int)); kfreq = calloc(nkt, sizeof(uint32_t));
    for (int i = 0; i < nkt; i++) slot_of[i] = -1;
    static char pathbuf[2048]; snprintf(pathbuf, sizeof pathbuf, "%s", path);
    g_io_path = pathbuf;
    if (g_mirror && g_npack) g_mirror = NULL;
    if (g_mirror) { struct stat ms; if (stat(g_mirror, &ms) || (size_t)ms.st_size != g_size) { fprintf(stderr, "[ssdmoe] mirror %s is missing or not the same size as the model: reading from one disk\n", g_mirror); g_mirror = NULL; } }
    if (g_mirror) {
        if (g_nio < 2) g_nio = 2; fprintf(stderr, "[ssdmoe] mirror: %d%% of every expert read comes from %s (%d parallel chunks)\n", g_mir_pct, g_mirror, g_mir_par); }
    for (int i = 0; i < g_nio; i++) { pthread_t t; pthread_create(&t, NULL, io_thread, (void *)(intptr_t)i); pthread_detach(t); }
}

// ---------------------------------------------------------------- elastic cache: follow free RAM while running
// A background thread checks free RAM / pressure / swap 4x a second. When other apps (a browser tab) need memory it hands
// cache slots back to macOS instead of letting the machine swap or the guard stop the answer; when RAM frees up again it
// grows back (up to the capacity set at start). Only idle slots (not pinned, not loading) are ever released.
static int g_base_slots; static long long g_reserve_mb = 512; static int g_elastic = 1, g_min_slots = 32; static int g_cache_events;
static long long g_thrash_pages = 0; // experimental, off: own decompressions per second above which the cache shrinks (--thrash-pages N). Tested 3000: ran away to 113 slots
static void slot_release(int i) { // caller holds cmu; slot i must be idle
    if (slots[i].state != S_EMPTY) { slot_of[slots[i].key] = -1; pf_mark[slots[i].key] = 0; }
    slots[i] = (Slot){ 0, S_EMPTY, 0, 0, 0, 0 };
    void *a = slotmem + (size_t)i * slot_bytes;
    if (g_purge > 0) { int st = VM_PURGABLE_EMPTY; mach_vm_purgable_control(mach_task_self(), slot_addr(i), VM_PURGABLE_SET_STATE, &st); return; } // frees the pages now
    if (g_pfg_keepmap) { madvise(a, slot_bytes, MADV_FREE_REUSABLE); g3_reus[i] = 1; return; } // g3: a new mapping here would leave the GPU buffer on the old pages
    if (mmap(a, slot_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE | MAP_FIXED, -1, 0) == MAP_FAILED) madvise(a, slot_bytes, MADV_FREE);
}
static int cache_set_active(int want, const char *why, long long av) { // returns new active count
    if (want < g_min_slots) want = g_min_slots; if (want > nslots) want = nslots;
    pthread_mutex_lock(&cmu);
    int old = g_active; g_active = want;
    for (int i = want; i < nslots; i++) if (slots[i].state != S_EMPTY && !slots[i].pins && slots[i].state != S_LOADING) slot_release(i);
    pthread_cond_broadcast(&ccv);
    pthread_mutex_unlock(&cmu);
    if (want > old) cache_lock_range(old, want);
    if (want != old) { g_cache_events++;
        fprintf(stderr, "[ssdmoe] cache %s: %d -> %d slots (%.0f MB), free RAM %lld MB, pressure %d\n", why, old, want,
                want * (double)slot_bytes / 1048576.0, av, pressure_level()); }
    return want;
}
static long long own_decompressions(void) { // pages of THIS process that macOS had compressed and we had to fault back in
    task_vm_info_data_t ti; mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&ti, &c) != KERN_SUCCESS) return -1;
    return (long long)(uint32_t)ti.decompressions;
}
static volatile long long g_decomp_rate;
static volatile double g_softshrink_t; // v46 (defined below) // pages / s, last second
static void *mem_thread(void *arg) {
    (void)arg; double t_grow = 0, t_shrink = 0, t_swapshrink = -1e9; int ceil_slots = nslots; // ceiling learnt from swap pushback
    enum { W = 60 }; long long swh[W]; int wi = 0; for (int i = 0; i < W; i++) swh[i] = swap_used_mb(); // swap history, 15 s at 4 Hz
    const int step = (int)((128LL << 20) / slot_bytes) > 1 ? (int)((128LL << 20) / slot_bytes) : 1;
    for (;;) {
        usleep(250000);
        long long av = avail_mb(), sw = swap_used_mb(); int pl = pressure_level(); double t = now_s();
        if (g_purge > 0) { // v32: our own idle slots show up as "purgeable" in the free-RAM number; they are not room to grow into
            // 4x a second: find the slots macOS discarded, so they are reused first (an empty slot is the cheapest one to fill) and the map is right.
            // They are refilled on demand: macOS takes ~4 slots/s on a busy desktop while the engine turns over ~250/s, so the cache stays full
            // unless another app really needs the RAM, and then the next discard simply follows. Nothing here ever goes to swap.
            // relief mode: on while swap grows, pressure is up or free RAM is low; off again after 20 quiet seconds
            static long long sw_prev = -1; static double t_trouble = -1e9; if (sw_prev < 0) sw_prev = sw;
            static long long own_vol_mb; const int trouble = sw - sw_prev > 8 || pl >= 4 || /* not at pressure 2 ("warn"): that fires with 3+ GB free and cost 15-25% for nothing */ av - own_vol_mb < g_purge_low; sw_prev = sw;
            if (trouble) t_trouble = t;
            const int want_on = t - t_trouble < 20.0;
            int gone = 0, nvol = 0; pthread_mutex_lock(&cmu);
            if (want_on != g_vol_on) { g_vol_on = want_on;
                if (want_on) { for (int i = 0; i < nslots; i++) if (slots[i].state == S_READY && !slots[i].pins) slot_make_vol(i); }
                else for (int i = 0; i < nslots; i++) if (slots[i].vol && slot_make_nonvol(i)) { slot_of[slots[i].key] = -1; pf_mark[slots[i].key] = 0; slots[i] = (Slot){ 0, S_EMPTY, 0, 0, 0, 0 }; gone++; }
                fprintf(stderr, "[ssdmoe] cache relief %s (swap %lld MB, pressure %d, free RAM %lld MB)\n", want_on ? "ON: idle slots can be dropped by macOS instead of swapped" : "off", sw, pl, av);
            }
            for (int i = 0; i < nslots; i++) if (slots[i].vol && slots[i].state == S_READY && !slots[i].pins) {
                if (slot_is_gone(i)) { slot_of[slots[i].key] = -1; pf_mark[slots[i].key] = 0; slots[i] = (Slot){ 0, S_EMPTY, 0, 0, 0, 0 }; gone++; } else nvol++; }
            g_purged += gone; pthread_mutex_unlock(&cmu);
            own_vol_mb = (long long)(((uint64_t)nvol * slot_bytes) >> 20); av -= own_vol_mb; if (av < 0) av = 0;
            static int pg_acc, pg_tick; static double pg_last; pg_acc += gone;
            if (++pg_tick >= 40) { // report at most every 10 s
                if (pg_acc) { g_cache_events++; fprintf(stderr, "[ssdmoe] macOS took back %d idle cache slots (%.0f MB) in the last %.0f s for other apps, no swap used; free RAM %lld MB\n",
                                                       pg_acc, pg_acc * (double)slot_bytes / 1048576.0, t - pg_last, av); }
                pg_acc = 0; pg_tick = 0; pg_last = t; }
            // every refill of a discarded slot takes fresh pages, and at the RAM floor macOS answers by discarding another slot: the cache is bigger
            // than the RAM that is really free. Settle just below that size so the engine's own (frequency-based) eviction decides what stays.
            static int g4[4], gi; g4[gi] = gone; gi = (gi + 1) & 3; const int g1 = g4[0] + g4[1] + g4[2] + g4[3]; // discards in the last second
            static double t_pg = -1e9;
            if (g1 > g_purge_tol && g_active > g_min_slots && t - t_pg > 1.0) {
                int drop = g1 / 2; if (drop < 4) drop = 4; if (drop > 96) drop = 96;
                cache_set_active(g_active - drop, "shrink (macOS is taking slots back)", av);
                t_pg = t; t_grow = t + g_purge_wait; for (int i = 0; i < 4; i++) g4[i] = 0;
                continue;
            }
        }
        swh[wi] = sw; wi = (wi + 1) % W;
        long long g15 = sw - swh[wi], g10 = sw - swh[(wi + W / 3) % W];               // swap growth over the last 15 s / 10 s
        if (g15 < 0) g15 = 0; if (g10 < 0) g10 = 0;
        int act = g_active;
        // v31: macOS compresses cache slots it thinks are cold when other apps want RAM; using them again costs a fault per page (measured 2.4M
        // faults and 40-110 s of kernel time per run). A high decompression rate of our own pages = the cache is bigger than the RAM we really get.
        static long long dch[4], dlast = -1; static int di; long long dnow = own_decompressions(), drate = 0;
        if (dnow >= 0) { if (dlast < 0) dlast = dnow; long long dd = dnow - dlast; if (dd < 0) dd = 0; dlast = dnow; dch[di] = dd; di = (di + 1) & 3; drate = dch[0] + dch[1] + dch[2] + dch[3]; }
        g_decomp_rate = drate;
        static double t_thrash = -1e9; const int thrash = g_thrash_pages > 0 && g_lock_cache <= 0 && drate > g_thrash_pages;
        if (thrash && act > g_min_slots && t - t_thrash > 1.5) {
            long long need = drate * (long long)vm_page_size / 1048576 * 2; if (need < 192) need = 192; if (need > 768) need = 768;
            cache_set_active(act - (int)((need << 20) / slot_bytes), "shrink (macOS is compressing the cache)", av);
            t_thrash = t_shrink = t_grow = t; ceil_slots = g_active; t_swapshrink = t + 180.0; // probe above this size again only after 5 quiet minutes
            continue;
        }
        // a locked cache cannot be squeezed by macOS, so other apps get swapped instead: back off earlier and harder, and grow only into really free RAM
        const int lk = g_lock_cache > 0;
        // careful mode (default for inkling2): when the Mac swaps, part of what goes to swap is this cache (weights do not compress), which is slower than
        // re-reading the model file and trips the swap guard. Give RAM back early and in big steps, grow back slowly.
        const int cf = g_careful > 0;
        { long long g1 = sw - swh[(wi + W - 5) % W]; // v38: swap growth in the last second
          if (g_base_slots > 0 && act > g_base_slots && (g1 > 8 || pl >= 4)) {
              cache_set_active(g_base_slots, "shrink (another program needs RAM: back to the safe size at once)", av);
              for (int i = 0; i < W; i++) swh[i] = sw; ceil_slots = g_base_slots; t_swapshrink = t; t_shrink = t_grow = t; continue; } }
        int low = av < (lk ? 900 : g_reserve_mb / 2), crit = pl >= 4, swapping = g10 > (lk || cf ? 40 : 128);
        if ((low || crit || swapping) && act > g_min_slots && t - t_shrink > (swapping && !low && !crit ? 3.0 : 0.5)) {
            long long need = g_reserve_mb - av; if (need < 128) need = 128;           // free at least 128 MB per step
            if (swapping && g10 > need) need = g10;                                   // give back about what was pushed to swap
            if (swapping && g10 > 256) { if (need < 3 * g10) need = 3 * g10; if (need < 768) need = 768; } // v39: heavy push (an app opening): back off hard
            if ((lk || cf) && swapping) { if (need < 3 * g10) need = 3 * g10; if (need < 384) need = 384; }
            if (lk && low && need < 900 - av + 256) need = 900 - av + 256;
            int drop = (int)((need << 20) / slot_bytes); if (crit) drop *= 2;
            cache_set_active(act - drop, crit ? "shrink (pressure critical)" : low ? "shrink (low free RAM)" : "shrink (swap growing)", av);
            t_shrink = t_grow = t;
            if (swapping) { for (int i = 0; i < W; i++) swh[i] = sw;                   // measure afresh after giving memory back
                            ceil_slots = g_active; t_swapshrink = t; }                 // this size was too big: stay at or below it
        } else if (av > (lk ? 2200 : cf ? 1500 : g_reserve_mb + 384) && pl < (lk ? 2 : 4) && act < nslots && t - g_softshrink_t > 20.0 && t - t_grow > (g_purge > 0 ? 1.0 : 3.0) && g15 < (lk || cf ? 8 : 24) &&
                   (act < ceil_slots || t - t_swapshrink > (lk ? 900.0 : cf ? 600.0 : 120.0) ||
                    (!lk && g_base_slots > 0 && act < g_base_slots && av > g_reserve_mb + 2048 && t - t_swapshrink > 15.0))) { // v40: RAM is free again: back to the safe size quickly            // above the learnt ceiling only after 2 min without swap pushback

            // grow only while swap is quiet: the free-RAM number counts file cache that macOS may not give up
            long long room = lk ? av - 2000 : cf ? av - 1300 : av - g_reserve_mb - 256; int add = (int)((room << 20) / slot_bytes); const int stepmax = (!lk && g_base_slots > 0 && act < g_base_slots && av > g_reserve_mb + 2048) ? 4 * step : g_purge > 0 ? 2 * step : step; if (add > stepmax) add = stepmax; // discardable cache: growing is safe, worst case macOS drops the slots again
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

static double ab_iowait(void) { return ST.io_wait; }
// ---------------------------------------------------------------- compute
#define BMAX 1024 // max prompt tokens per batched forward (each expert read once per batch); v36: 256 -> 1024
static int g_batch = 1024;
static FILE *g_trace; static int g_tok_no;
static int g_drop_rank = 0, g_pf_n = 0; // decode: ranks >= drop_rank are used only if already in RAM; prefetch at most pf_n experts per layer
static float g_skip_w = 0; static uint64_t g_skipped; // decode: skip experts below this routing weight unless already cached
static dispatch_queue_t gq;
// ---- v22 (2026-11-11, round 14): persistent spinning worker pool instead of dispatch_apply. GCD wakes threads per dispatch
//      (~20-50 us each, ~300 dispatches/token = 10-15 ms of a 50 ms token on the M2 Pro); spinning workers pick up a job in ~1-4 us.
//      Workers spin --spin-us (default 2000) after the last job, then sleep on a condvar so an idle engine burns no CPU.
#include <stdatomic.h>
typedef void (*par_fn)(void *, size_t);
// v31 pool: a job is finished when all its CHUNKS are done (old: when every worker had reported back, so one worker that lost its
// core to another app stalled all the others). State = generation << 32 | next chunk; an odd generation means "descriptor being written".
static struct { par_fn fn; void *ctx; size_t n; int nth; _Atomic int act; _Atomic int sleepers;
                pthread_mutex_t mu; pthread_cond_t cv; int spin_us; } PP = { .mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .spin_us = 2000 };
static _Atomic uint64_t PS; static _Atomic size_t PDONE; static _Atomic int PACK;
static int g_threads = 0; // 0 = auto (performance cores)
static int g_pool_mode = 1, g_ab = 0, g_ab_var = 0, g_act2 = 0, g_pstat = 0; // mode 0 = also wait for every worker (old behaviour)
static double pst_wall[2], pst_tail[2]; static _Atomic uint64_t pst_cpu[2]; static uint64_t pst_jobs[2];
#include <sched.h>
#include <mach/mach.h>
#include <mach/thread_switch.h>
// A waiting thread that only spins keeps its core, so a worker that was pushed off its core by another app (while holding a chunk) cannot get back on.
// g_yield: every g_yield_n idle spins give the core away (1 = sched_yield, 2 = thread_switch with a short priority depress).
static int g_yield = 1, g_yield_n = 256, g_yield_on = 1;
static inline void idle_spin(int *it) {
    if (g_yield_on && ++*it >= g_yield_n) { *it = 0; if (g_yield == 2) thread_switch(MACH_PORT_NULL, SWITCH_OPTION_DEPRESS, 1); else sched_yield(); }
    else __asm__ volatile("yield");
}
static inline uint64_t ns_now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline int pp_run(unsigned g, par_fn fn, void *ctx, size_t n) { // take chunks of generation g until none are left
    int did = 0; uint64_t cur = atomic_load_explicit(&PS, memory_order_acquire);
    for (;;) {
        if ((unsigned)(cur >> 32) != g) break;
        size_t i = (uint32_t)cur; if (i >= n) break;
        if (!atomic_compare_exchange_weak_explicit(&PS, &cur, cur + 1, memory_order_acq_rel, memory_order_acquire)) continue;
        fn(ctx, i); atomic_fetch_add_explicit(&PDONE, 1, memory_order_release); did++;
        cur = atomic_load_explicit(&PS, memory_order_acquire);
    }
    return did;
}
static void *pp_worker(void *a) {
    const int me = (int)(intptr_t)a; unsigned seen = 0;
    for (;;) {
        double t0 = now_s(); int it = 0; unsigned g;
        while ((g = (unsigned)(atomic_load_explicit(&PS, memory_order_acquire) >> 32)) == seen || (g & 1)) {
            if ((++it & 255) == 0 && now_s() - t0 > PP.spin_us * 1e-6) {
                pthread_mutex_lock(&PP.mu); atomic_fetch_add(&PP.sleepers, 1);
                while ((g = (unsigned)(atomic_load(&PS) >> 32)) == seen || (g & 1)) pthread_cond_wait(&PP.cv, &PP.mu);
                atomic_fetch_sub(&PP.sleepers, 1); pthread_mutex_unlock(&PP.mu); break;
            }
            { static _Thread_local int yi; idle_spin(&yi); }
        }
        par_fn fn = PP.fn; void *ctx = PP.ctx; size_t n = PP.n;
        if ((unsigned)(atomic_load_explicit(&PS, memory_order_acquire) >> 32) != g) continue; // descriptor changed under us: look again
        if (me < atomic_load_explicit(&PP.act, memory_order_relaxed)) {
            if (g_pstat) { uint64_t c0 = ns_now(); int v = g_ab_var; if (pp_run(g, fn, ctx, n)) atomic_fetch_add(&pst_cpu[v], ns_now() - c0); }
            else pp_run(g, fn, ctx, n);
        }
        seen = g; atomic_fetch_add_explicit(&PACK, 1, memory_order_release);
    }
}
static void pool_start(void) {
    int nth = g_threads;
    if (nth <= 0) { int v = 0; size_t sz = sizeof v; if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &sz, NULL, 0) || v < 2) { sz = sizeof v; sysctlbyname("hw.physicalcpu", &v, &sz, NULL, 0); } nth = v > 1 ? v : 4; }
    if (nth > 32) nth = 32;
    PP.nth = nth; atomic_store(&PP.act, nth); pthread_attr_t at; pthread_attr_init(&at); pthread_attr_set_qos_class_np(&at, QOS_CLASS_USER_INTERACTIVE, 0);
    for (int t = 0; t < nth - 1; t++) { pthread_t th; pthread_create(&th, &at, pp_worker, (void *)(intptr_t)(t + 1)); pthread_detach(th); }
}
static void par_apply(size_t n, void *ctx, par_fn fn) { // called from the main thread only; fn must not call par_apply
    if (PP.nth <= 1 || n <= 1) { for (size_t i = 0; i < n; i++) fn(ctx, i); return; }
    const int v = g_ab_var; double t0 = g_pstat ? now_s() : 0;
    const unsigned g = (unsigned)(atomic_load(&PS) >> 32);
    atomic_store_explicit(&PS, (uint64_t)(g + 1) << 32, memory_order_release); // odd: workers keep off the descriptor
    PP.fn = fn; PP.ctx = ctx; PP.n = n; atomic_store(&PDONE, 0); atomic_store(&PACK, 0);
    atomic_store_explicit(&PS, (uint64_t)(g + 2) << 32, memory_order_release);
    if (atomic_load(&PP.sleepers) > 0) { pthread_mutex_lock(&PP.mu); pthread_cond_broadcast(&PP.cv); pthread_mutex_unlock(&PP.mu); }
    if (g_pstat) { uint64_t c0 = ns_now(); pp_run(g + 2, fn, ctx, n); atomic_fetch_add(&pst_cpu[v], ns_now() - c0); } else pp_run(g + 2, fn, ctx, n);
    double t1 = g_pstat ? now_s() : 0;
    int yi = 0;
    while (atomic_load_explicit(&PDONE, memory_order_acquire) < n) idle_spin(&yi);
    if (!g_pool_mode) while (atomic_load_explicit(&PACK, memory_order_acquire) < PP.nth - 1) __asm__ volatile("yield");
    if (g_pstat) { double t2 = now_s(); pst_wall[v] += t2 - t0; pst_tail[v] += t2 - t1; pst_jobs[v]++; }
}
// in-process A/B (SSDMOE_AB=mode|act:N): the variant flips every 8 decoded tokens, so both see the same background load
static double ab_t[2], ab_last, ab_io[2], ab_io_last; static int ab_n[2]; static int ab_mir[2][2]; // [variant][pct, par]
static double ab_iowait(void);
static void ab_tick(int tok) {
    if (!g_ab) return;
    double t = now_s(), io = ab_iowait(); if (ab_last > 0) { ab_t[g_ab_var] += t - ab_last; ab_io[g_ab_var] += io - ab_io_last; ab_n[g_ab_var]++; } ab_last = t; ab_io_last = io;
    g_ab_var = (tok / 8) & 1;
    if (g_ab == 4) { g_mir_pct = ab_mir[g_ab_var][0]; g_mir_par = ab_mir[g_ab_var][1]; return; }
    if (g_ab == 1) g_pool_mode = g_ab_var; else if (g_ab == 3) g_yield_on = g_ab_var; else atomic_store(&PP.act, g_ab_var ? g_act2 : PP.nth);
}
static void ab_report(void) {
    if (!g_pstat) return;
    if (g_ab == 4) for (int v = 0; v < 2; v++) fprintf(stderr, "[ssdmoe] mirror %d%%/%d: tokens %d  %.1f ms/token  io wait %.1f ms/token\n", ab_mir[v][0], ab_mir[v][1], ab_n[v], ab_n[v] ? ab_t[v] / ab_n[v] * 1e3 : 0., ab_n[v] ? ab_io[v] / ab_n[v] * 1e3 : 0.);
    for (int v = 0; v < 2; v++) fprintf(stderr, "[ssdmoe] pool stats %s: tokens %d  %.1f ms/token  par wall %.2fs (tail wait %.2fs)  chunk cpu %.2fs  jobs %llu\n",
        g_ab == 1 ? (v ? "new" : "old") : g_ab == 3 ? (v ? "yield" : "spin") : g_ab == 2 ? (v ? "act2" : "full") : (v ? "-" : "all"), ab_n[v], ab_n[v] ? ab_t[v] / ab_n[v] * 1e3 : 0., pst_wall[v], pst_tail[v], atomic_load(&pst_cpu[v]) * 1e-9, (unsigned long long)pst_jobs[v]);
}
#define dispatch_apply_f(n, q, c, f) par_apply((n), (c), (f))
static float *H, *XN, *QB, *KB, *VB, *AT, *TMP, *MOE, *GB, *UB, *LOGITS, *inv_freq;
static float *QKV, *ZB, *GTB, *SGB, *SUB, *SSM_S, *CONV_S; // qwen35moe
static float *RIN, *MLPB, *invf_swa, *invf_full; static __fp16 *KS, *VS, *KF, *VF; static int g_hi_past; // gemma4
static Q8 XQ[BMAX], AQ[BMAX], ACTQ[BMAX];
static __fp16 *KC, *VC;
static int n_past;
static int (*g_p3)[3], g_npos, g_pos_set, g_img_tok = -1; static uint8_t g_sec[256]; static const float *g_embd_in; // v44: per-cell (t, h, w), next text position, image embeddings of the running batch

typedef struct {
    const uint8_t *base; size_t rowb; int type, nrows, ntok;
    const int *xmap; Q8 *x;                // x index = xmap ? xmap[l] : l
    float *out; int ostride;               // out[l*ostride + r]   (when acc == NULL)
    float *acc; const int *amap; const float *aw; int astride; // acc[amap[l]*astride + r] += aw[l]*dot
} RowJob;
#define CHR 32
static void rowjob_fn(void *c, size_t ci) {
    RowJob *j = c; int r0 = (int)ci * CHR, r1 = r0 + CHR < j->nrows ? r0 + CHR : j->nrows;
    if (j->type == T_NVFP4) { int r = r0;
        for (; r + 1 < r1; r += 2) { const uint8_t *ra = j->base + (size_t)r * j->rowb, *rb2 = ra + j->rowb;
            for (int l = 0; l < j->ntok; l++) { float a, b2; dot_nvfp4_x2(ra, rb2, &j->x[j->xmap ? j->xmap[l] : l], &a, &b2);
                if (j->acc) { float *o = j->acc + (size_t)j->amap[l] * j->astride; o[r] += j->aw[l] * a; o[r + 1] += j->aw[l] * b2; }
                else { j->out[(size_t)l * j->ostride + r] = a; j->out[(size_t)l * j->ostride + r + 1] = b2; } } }
        r0 = r; }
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
#include <mach-o/dyld.h>
// pfd.inc (2026-12-25, experiment g4): GPU for the dense matmuls. Included right before matmul_n; g3core.inc gives device, queue and the mm kernels.
// SSDMOE_PFDENSE=1: batches of >= 64 tokens (prompt reading): the dense Q4_K / Q6_K matmuls run on the GPU.
// SSDMOE_SPLIT=p[,q]: one-token steps: the GPU does the last p % of the rows of big matrices (4096+ rows; q = the output head) WHILE the CPU does the rest.
// g3core.inc (2026-12-24): GPU side of the batched expert computation. Knows nothing about the engine: it gets slot addresses,
// counts and row layouts. Included by pfg3.inc (engine glue) and by g3test.m (synthetic check). Needs BMAX defined.
#import <Metal/Metal.h>
typedef struct { int gt, ut, dt; size_t grb, urb, drb, uprel, drel; } G3ED; // types (12 = Q4_K, 14 = Q6_K), row bytes, offsets of up / down inside the slot
typedef struct { uint32_t n_in, n_out, n1, stride; uint64_t rowb; uint32_t blk, gather; } G3MM; // = struct MM in g3.metal (32 bytes)
static id<MTLDevice> g3d; static id<MTLCommandQueue> g3q; static id<MTLComputePipelineState> g3p4, g3p6, g3pact, g3pgat;
static id<MTLBuffer> g3X, g3GU, g3A, g3D, g3Map, g3Pt, g3Pw, g3Y, g3Slots; // g3Slots: one NoCopy buffer over the whole slot cache (nil = one buffer per slot per use)
static int g3E, g3F, g3K, g3TMAX, g3off[513]; static uint8_t *g3_slotmem; static size_t g3_slotb;
static int g3_type_ok(int t) { return t == 12 || t == 14; }
// 0 = ok. perslot: 0 = one NoCopy buffer over [slotmem, nslots * slot_bytes) (falls to per-slot when it is too big for the device), 1 = always per slot.
static int g3_init(const char *metal_path, int E, int F, int K, int TMAX, uint8_t *slotmem, size_t slot_bytes, int nslots, int perslot, char *err, size_t errn) {
    @autoreleasepool {
    if (E % 256 || F % 256 || E % 64 || F % 64 || K < 1 || K > 16) { snprintf(err, errn, "unsupported sizes (width %d, ff %d, used %d)", E, F, K); return 1; }
    if (((uintptr_t)slotmem & 16383) || (slot_bytes & 16383)) { snprintf(err, errn, "slot cache is not page aligned"); return 1; }
    g3d = MTLCreateSystemDefaultDevice(); if (!g3d) { snprintf(err, errn, "no Metal device"); return 1; }
    NSError *e = nil; NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:metal_path] encoding:NSUTF8StringEncoding error:&e];
    if (!src) { snprintf(err, errn, "cannot read %s", metal_path); return 1; }
    id<MTLLibrary> lib = [g3d newLibraryWithSource:src options:nil error:&e]; if (!lib) { snprintf(err, errn, "kernel compile failed: %s", [[e description] UTF8String]); return 1; }
    const char *names[4] = { "mm_q4k", "mm_q6k", "act", "gather" }; id<MTLComputePipelineState> ps[4];
    for (int i = 0; i < 4; i++) { id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
        ps[i] = fn ? [g3d newComputePipelineStateWithFunction:fn error:&e] : nil; if (!ps[i]) { snprintf(err, errn, "pipeline %s failed", names[i]); return 1; } }
    g3p4 = ps[0]; g3p6 = ps[1]; g3pact = ps[2]; g3pgat = ps[3];
    if (g3p4.maxTotalThreadsPerThreadgroup < 128 || g3p6.maxTotalThreadsPerThreadgroup < 128) { snprintf(err, errn, "GPU allows fewer than 128 threads per group"); return 1; }
    g3q = [g3d newCommandQueue]; g3E = E; g3F = F; g3K = K; g3TMAX = TMAX; g3_slotmem = slotmem; g3_slotb = slot_bytes;
    const size_t P = (size_t)TMAX * K; const MTLResourceOptions sh = MTLResourceStorageModeShared, pv = MTLResourceStorageModePrivate;
    g3X = [g3d newBufferWithLength:(size_t)TMAX * E * 2 options:sh]; g3GU = [g3d newBufferWithLength:P * 2 * F * 4 options:pv]; g3A = [g3d newBufferWithLength:P * F * 2 options:pv];
    g3D = [g3d newBufferWithLength:P * E * 4 options:pv]; g3Map = [g3d newBufferWithLength:P * 4 options:sh]; g3Pt = [g3d newBufferWithLength:P * 4 options:sh];
    g3Pw = [g3d newBufferWithLength:P * 4 options:sh]; g3Y = [g3d newBufferWithLength:(size_t)TMAX * E * 4 options:sh];
    if (!g3X || !g3GU || !g3A || !g3D || !g3Map || !g3Pt || !g3Pw || !g3Y) { snprintf(err, errn, "cannot allocate GPU work buffers"); return 1; }
    g3Slots = nil;
    if (!perslot && (uint64_t)nslots * slot_bytes <= (uint64_t)g3d.maxBufferLength)
        g3Slots = [g3d newBufferWithBytesNoCopy:slotmem length:(size_t)nslots * slot_bytes options:sh deallocator:nil];
    }
    return 0;
}
static size_t g3_work_bytes(int E, int F, int K, int TMAX) { const size_t P = (size_t)TMAX * K; return (size_t)TMAX * E * 6 + P * (2 * F * 4 + F * 2 + E * 4 + 12); }
// Start of a layer: experts ord[0..m), expert e is used by cnt[e] tokens etok[e][..] with weights ew[e][..]; xn = [T][E] float input.
static int g3_begin(const float *xn, int T, int m, const int *ord, const int *cnt, int (*etok)[BMAX], float (*ew)[BMAX]) { // returns the number of (token, expert) pairs, -1 when a token has more than K experts
    const int K = g3K; int *map = g3Map.contents, *pt = g3Pt.contents; float *pw = g3Pw.contents; static int fill[BMAX];
    memset(fill, 0, sizeof(int) * T); for (int i = 0; i < T * K; i++) pt[i] = -1;
    int P = 0;
    for (int i = 0; i < m; i++) { const int e = ord[i]; g3off[i] = P;
        for (int k = 0; k < cnt[e]; k++, P++) { const int t = etok[e][k]; if (fill[t] >= K || P >= g3TMAX * K) return -1; map[P] = t; pt[t * K + fill[t]] = P; pw[t * K + fill[t]++] = ew[e][k]; } }
    g3off[m] = P;
    __fp16 *x = g3X.contents; const size_t N = (size_t)T * g3E; for (size_t i = 0; i < N; i++) x[i] = (__fp16)xn[i];
    return P;
}
// One command buffer for experts ord[i0..i1): gate + up -> act -> down into the per-pair buffer. slot[i] = cache slot of ord[i] (must stay valid until the buffer completes).
static id<MTLCommandBuffer> g3_submit(const G3ED *ed, int i0, int i1, const int *ord, const int *cnt, const int *slot) {
    const int E = g3E, F = g3F; const MTLSize tg = MTLSizeMake(128, 1, 1);
    NSMutableArray<id<MTLBuffer>> *own = nil; // per-slot mode: one buffer per expert of this window, alive until the command buffer has finished
    if (!g3Slots) { own = [NSMutableArray arrayWithCapacity:i1 - i0];
        for (int i = i0; i < i1; i++) { id<MTLBuffer> b = [g3d newBufferWithBytesNoCopy:g3_slotmem + (size_t)slot[i] * g3_slotb length:g3_slotb options:MTLResourceStorageModeShared deallocator:nil]; if (!b) return nil; [own addObject:b]; } }
#define G3W(i, rel) [ce setBuffer:(own ? own[(i) - i0] : g3Slots) offset:(own ? (size_t)(rel) : (size_t)slot[i] * g3_slotb + (rel)) atIndex:0]
    id<MTLCommandBuffer> cb = [g3q commandBuffer]; if (!cb) return nil;
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [ce setThreadgroupMemoryLength:8192 atIndex:0];
    for (int pass = 0; pass < 2; pass++) { // gate rows, then up rows (same input, two halves of GU)
        const int ty = pass ? ed->ut : ed->gt; [ce setComputePipelineState:ty == 14 ? g3p6 : g3p4]; [ce setBuffer:g3X offset:0 atIndex:1];
        for (int i = i0; i < i1; i++) { const int n = cnt[ord[i]]; G3MM a = { E, F, n, 2 * F, pass ? ed->urb : ed->grb, ty == 14 ? 210 : 144, 1 };
            G3W(i, pass ? ed->uprel : 0);
            [ce setBuffer:g3GU offset:((size_t)g3off[i] * 2 * F + (pass ? F : 0)) * 4 atIndex:2]; [ce setBytes:&a length:sizeof a atIndex:3]; [ce setBuffer:g3Map offset:(size_t)g3off[i] * 4 atIndex:4];
            [ce dispatchThreadgroups:MTLSizeMake((n + 31) / 32, F / 64, 1) threadsPerThreadgroup:tg]; } }
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const int p0 = g3off[i0], np = g3off[i1] - p0; uint32_t nff = F;
    [ce setComputePipelineState:g3pact]; [ce setBuffer:g3GU offset:(size_t)p0 * 2 * F * 4 atIndex:0]; [ce setBuffer:g3A offset:(size_t)p0 * F * 2 atIndex:1]; [ce setBytes:&nff length:4 atIndex:2];
    [ce dispatchThreads:MTLSizeMake((size_t)np * F, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [ce setComputePipelineState:ed->dt == 14 ? g3p6 : g3p4];
    for (int i = i0; i < i1; i++) { const int n = cnt[ord[i]]; G3MM a = { F, E, n, E, ed->drb, ed->dt == 14 ? 210 : 144, 0 };
        G3W(i, ed->drel);
        [ce setBuffer:g3A offset:(size_t)g3off[i] * F * 2 atIndex:1]; [ce setBuffer:g3D offset:(size_t)g3off[i] * E * 4 atIndex:2]; [ce setBytes:&a length:sizeof a atIndex:3]; [ce setBuffer:g3Map offset:0 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((n + 31) / 32, E / 64, 1) threadsPerThreadgroup:tg]; }
#undef G3W
    [ce endEncoding]; [cb commit]; return cb;
}
// After every window of the layer was submitted: y[t] = sum of the token's weighted expert outputs -> g3Y ([T][E] float, shared)
static id<MTLCommandBuffer> g3_gather(int T) {
    id<MTLCommandBuffer> cb = [g3q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder]; uint32_t ga[2] = { g3E, g3K };
    [ce setComputePipelineState:g3pgat]; [ce setBuffer:g3D offset:0 atIndex:0]; [ce setBuffer:g3Pt offset:0 atIndex:1]; [ce setBuffer:g3Pw offset:0 atIndex:2]; [ce setBuffer:g3Y offset:0 atIndex:3]; [ce setBytes:ga length:8 atIndex:4];
    [ce dispatchThreads:MTLSizeMake((size_t)T * g3E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [ce endEncoding]; [cb commit]; return cb;
}

static int g_pfd = -1, g_spl, g_splh; static id<MTLBuffer> pfdX, pfdY, splX, splY; static id<MTLComputePipelineState> splP; static id<MTLSharedEvent> splE; static uint64_t splV;
static struct { long n, sn; double t, cpu, wait; } PD;
enum { PFD_IN = 4096, PFD_OUT = 12288 + 4096, PFDH = 1024 };
static struct { const uint8_t *p; void *b; size_t off; } pfdH[PFDH];
static id<MTLBuffer> pfd_buf(const uint8_t *p, size_t len, size_t *off) { // weights stay in the file mapping: one buffer object per tensor
    size_t h = ((uintptr_t)p >> 5) * 2654435761u % PFDH; while (pfdH[h].p && pfdH[h].p != p) h = (h + 1) % PFDH;
    if (!pfdH[h].p) { const uintptr_t a = (uintptr_t)p & ~(uintptr_t)16383, z = ((uintptr_t)p + len + 16383) & ~(uintptr_t)16383;
        id<MTLBuffer> b = [g3d newBufferWithBytesNoCopy:(void *)a length:z - a options:MTLResourceStorageModeShared deallocator:nil]; if (!b) return nil;
        pfdH[h].b = (void *)CFBridgingRetain(b); pfdH[h].off = (uintptr_t)p - a; pfdH[h].p = p; }
    *off = pfdH[h].off; return (__bridge id<MTLBuffer>)pfdH[h].b;
}
static char v51_q4[1100];
static void pfd_start(void) { { char x[1024]; uint32_t n = sizeof x; if (_NSGetExecutablePath(x, &n)) x[0] = 0; char *q = strrchr(x, '/'); if (q) *q = 0; snprintf(v51_q4, sizeof v51_q4, "%s/metal/q4.metal", x[0] ? x : "."); } // called once from pfg_startup when the GPU is ready
    const char *e = getenv("SSDMOE_PFDENSE"), *s = getenv("SSDMOE_SPLIT"); g_pfd = e && atoi(e) > 0;
    if (g_pfd) { pfdX = [g3d newBufferWithLength:(size_t)BMAX * PFD_IN * 2 options:MTLResourceStorageModeShared]; pfdY = [g3d newBufferWithLength:(size_t)BMAX * PFD_OUT * 4 options:MTLResourceStorageModeShared]; if (!pfdX || !pfdY) g_pfd = 0; }
    if (s) { g_spl = atoi(s); const char *c = strchr(s, ','); g_splh = c ? atoi(c + 1) : g_spl; NSError *er = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:getenv("SSDMOE_SPLIT_SRC") ? getenv("SSDMOE_SPLIT_SRC") : v51_q4] encoding:NSUTF8StringEncoding error:&er];
        id<MTLLibrary> lib = src ? [g3d newLibraryWithSource:src options:nil error:&er] : nil; id<MTLFunction> fn = [lib newFunctionWithName:@"mv2"]; splP = fn ? [g3d newComputePipelineStateWithFunction:fn error:&er] : nil;
        splX = [g3d newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared]; splY = [g3d newBufferWithLength:262144 * 4 options:MTLResourceStorageModeShared]; splE = [g3d newSharedEvent];
        if (!splP) { fprintf(stderr, "[g4] split OFF: %s\n", [[er description] UTF8String]); g_spl = g_splh = 0; } }
    fprintf(stderr, "[g4] dense prompt matmuls on GPU: %d, answer split %d%% / head %d%%\n", g_pfd, g_spl, g_splh);
}
static int pfd_mm(int n, const W *const *w, int T, Q8 *x, float *const *out, const int *os) { // 1 = done
    if (g_pfd <= 0 || T < 64 || T > BMAX) return 0;
    const int N = w[0]->n_in; int tot = 0; if (N % 256 || N > PFD_IN || !x[0].f) return 0;
    for (int k = 0; k < n; k++) { if (!g3_type_ok(w[k]->type) || w[k]->n_out % 64 || w[k]->n_in != N) return 0; tot += w[k]->n_out; }
    if (tot > PFD_OUT) return 0;
    const double t0 = now_s(); __fp16 *hx = pfdX.contents; for (int t = 0; t < T; t++) { const float *f = x[t].f; __fp16 *h = hx + (size_t)t * N; for (int i = 0; i < N; i++) h[i] = (__fp16)f[i]; }
    int ok = 1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g3q commandBuffer]; id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [ce setThreadgroupMemoryLength:8192 atIndex:0]; [ce setBuffer:pfdX offset:0 atIndex:1]; [ce setBuffer:pfdX offset:0 atIndex:4]; size_t o = 0;
        for (int k = 0; k < n; k++) { size_t off; id<MTLBuffer> b = pfd_buf(w[k]->p, w[k]->rowb * w[k]->n_out, &off); if (!b) { ok = 0; break; }
            G3MM a = { N, w[k]->n_out, T, w[k]->n_out, w[k]->rowb, w[k]->type == 14 ? 210 : 144, 0 };
            [ce setComputePipelineState:w[k]->type == 14 ? g3p6 : g3p4]; [ce setBuffer:b offset:off atIndex:0]; [ce setBuffer:pfdY offset:o * 4 atIndex:2]; [ce setBytes:&a length:sizeof a atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake((T + 31) / 32, w[k]->n_out / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)]; o += (size_t)T * w[k]->n_out; }
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { fprintf(stderr, "[g4] GPU error: %s\n", [[cb.error description] UTF8String]); ok = 0; }
    }
    if (!ok) { g_pfd = 0; fprintf(stderr, "[g4] dense prompt matmuls OFF, CPU path is used\n"); return 0; }
    const float *y = pfdY.contents;
    for (int k = 0; k < n; k++) { const int R = w[k]->n_out; if (os[k] == R) memcpy(out[k], y, sizeof(float) * (size_t)T * R); else for (int t = 0; t < T; t++) memcpy(out[k] + (size_t)t * os[k], y + (size_t)t * R, sizeof(float) * R); y += (size_t)T * R; }
    PD.n++; PD.t += now_s() - t0; return 1;
}
// one-token split: starts the GPU part (tail rows of every big matrix) and shortens the CPU jobs in m; spl_end waits and copies the GPU rows
typedef struct { int n, k[4], r0[4], cnt[4]; size_t off[4]; id<MTLCommandBuffer> cb; double t; } SplJ;
static int spl_begin(SplJ *s, int n, const W *const *w, int T, const Q8 *x) {
    s->n = 0; if (T != 1 || !(g_spl | g_splh) || !x[0].f || w[0]->n_in > 16384) return 0;
    size_t o = 0;
    for (int k = 0; k < n; k++) { const int R = w[k]->n_out, pc = R > 65536 ? g_splh : g_spl; if (R < 4096 || pc <= 0 || !(w[k]->type == 12 || w[k]->type == 14 || w[k]->type == 8)) continue;
        const int c = (int)((long long)R * pc / 100) / 32 * 32; if (!c) continue; s->k[s->n] = k; s->cnt[s->n] = c; s->r0[s->n] = R - c; s->off[s->n++] = o; o += c; }
    if (!s->n) return 0;
    memcpy(splX.contents, x[0].f, sizeof(float) * w[0]->n_in);
    s->cb = [g3q commandBufferWithUnretainedReferences]; id<MTLComputeCommandEncoder> ce = [s->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [ce setComputePipelineState:splP]; [ce setBuffer:splX offset:0 atIndex:1];
    for (int i = 0; i < s->n; i++) { const W *a = w[s->k[i]]; size_t off; id<MTLBuffer> b = pfd_buf(a->p, a->rowb * a->n_out, &off); struct { uint32_t n_in, n_out; uint64_t rowb; float scale; uint32_t acc; } mv = { a->n_in, s->cnt[i], a->rowb, 1.f, 0 };
        [ce setBuffer:b offset:off + a->rowb * s->r0[i] atIndex:0]; [ce setBuffer:splY offset:s->off[i] * 4 atIndex:2]; [ce setBytes:&mv length:sizeof mv atIndex:3]; [ce setBytes:&a->type length:4 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake((s->cnt[i] + 32 - 1) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }
    [ce endEncoding]; [s->cb encodeSignalEvent:splE value:++splV]; [s->cb commit]; s->t = now_s(); return 1;
}
static void spl_end(SplJ *s, float *const *out) {
    const double a = now_s(); while (splE.signaledValue < splV) { if (s->cb.status == MTLCommandBufferStatusError) die("[g4] split: GPU error %s", [[s->cb.error description] UTF8String]); __asm__ volatile("yield"); }
    for (int i = 0; i < s->n; i++) memcpy(out[s->k[i]] + s->r0[i], (float *)splY.contents + s->off[i], sizeof(float) * s->cnt[i]);
    PD.sn++; PD.cpu += a - s->t; PD.wait += now_s() - a;
}
static void pfd_report(void) { if (PD.n) fprintf(stderr, "[g4] dense GPU matmuls %ld, %.2f s\n", PD.n, PD.t); if (PD.sn) fprintf(stderr, "[g4] split calls %ld: CPU part %.2f s, then waited for GPU %.2f s\n", PD.sn, PD.cpu, PD.wait); memset(&PD, 0, sizeof PD); }

static void matmul_n(int n, const W *const *w, int T, Q8 *x, float *const *out, const int *ostride) {
    if (pfd_mm(n, w, T, x, out, ostride)) return;
    SplJ sj; const int spl = spl_begin(&sj, n, w, T, x); int rows[4]; for (int k = 0; k < n; k++) rows[k] = w[k]->n_out; if (spl) for (int i = 0; i < sj.n; i++) rows[sj.k[i]] = sj.r0[i];
    MultiJob m; m.n = n; m.start[0] = 0;
    for (int k = 0; k < n; k++) {
        m.j[k] = (RowJob){ w[k]->p, w[k]->rowb, w[k]->type, rows[k], T, NULL, x, out[k], ostride[k], NULL, NULL, NULL, 0 };
        m.start[k + 1] = m.start[k] + (rows[k] + CHR - 1) / CHR;
    }
    dispatch_apply_f(m.start[n], gq, &m, multijob_fn);
    if (spl) spl_end(&sj, out);
}
static void matmul2(const W *a, float *oa, int sa, const W *b, float *ob, int sb, int T, Q8 *x) {
    const W *w[2] = { a, b }; float *o[2] = { oa, ob }; int st[2] = { sa, sb }; matmul_n(2, w, T, x, o, st);
}
static void matmul3(const W *a, float *oa, int sa, const W *b, float *ob, int sb, const W *c, float *oc, int sc, int T, Q8 *x) {
    const W *w[3] = { a, b, c }; float *o[3] = { oa, ob, oc }; int st[3] = { sa, sb, sc }; matmul_n(3, w, T, x, o, st);
}
static void matmul(const W *w, int T, Q8 *x, float *out, int ostride) {
    if (T >= 64 || (T == 1 && (g_spl | g_splh))) { float *o1 = out; const int s1 = ostride; matmul_n(1, &w, T, x, &o1, &s1); return; }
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
static void rope_s(float *v, int cell) { // v44: rotary by the cell's own (t, h, w); text cells have all three equal
    const int *p = g_p3[cell]; if (p[0] == p[1] && p[0] == p[2]) { rope(v, p[0]); return; }
    int half = M.n_rot / 2;
    for (int i = 0; i < half; i++) {
        float a = p[g_sec[i]] * inv_freq[i], c = cosf(a), s = sinf(a), x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s; v[i + half] = x0 * s + x1 * c;
    }
}
typedef struct { int l, T, pos0, nch, chl; float *scr; } AttnJob;
static const int *const *g_asel; static const int *g_aseln; // per token of the batch: list of visible cells (NULL = all cells up to its own)
// One job = (token t, kv head, chunk of positions); it serves all G query heads that share the kv head, so every
// K/V row is read once per group. Each job keeps a partial softmax (max, sum, weighted V) that is merged afterwards.
#define GMAX 16
static void attn_fn(void *c, size_t ji) {
    AttnJob *a = c; const int G = M.n_head / M.n_kv, hd = M.hd;
    int ch = (int)(ji % a->nch), tk = (int)(ji / a->nch), t = tk / M.n_kv, kvh = tk % M.n_kv, pos = a->pos0 + t;
    const int *sel = g_asel ? g_asel[t] : NULL; const int lim = sel ? g_aseln[t] : pos + 1;
    int p0 = ch * a->chl, p1 = p0 + a->chl; if (p1 > lim) p1 = lim;
    float *out = a->scr + (size_t)ji * G * (hd + 2); // per head: [m, s, o[hd]]
    for (int g = 0; g < G; g++) { out[g * (hd + 2)] = -INFINITY; out[g * (hd + 2) + 1] = 0; memset(out + g * (hd + 2) + 2, 0, sizeof(float) * hd); }
    if (p0 >= p1) return;
    const float scale = 1.f / sqrtf((float)hd); const int n = p1 - p0;
    const float *q[GMAX]; for (int g = 0; g < G; g++) q[g] = QB + (size_t)t * M.qdim + (size_t)(kvh * G + g) * hd;
    float *sc = malloc(sizeof(float) * G * n);
    const size_t lstride = (size_t)M.ctx * M.kvdim;
    const __fp16 *Kb = KC + a->l * lstride + kvh * hd, *Vb = VC + a->l * lstride + kvh * hd;
    for (int p = 0; p < n; p++) {
        const __fp16 *k = Kb + (size_t)(sel ? sel[p0 + p] : p0 + p) * M.kvdim; float32x4_t acc[GMAX];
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
        const __fp16 *v = Vb + (size_t)(sel ? sel[p0 + p] : p0 + p) * M.kvdim;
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
    if (M.arch == 4 || M.arch == 5 || M.arch == 6) { // bailingmoe2 / kimi-linear: sigmoid scores, +bias for selection, best n_egroup_used groups (sum of top-2), weights = scores renormalised * scale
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
        if (L->dscale) for (int k = 0; k < M.n_used; k++) ws[k] *= L->dscale[ids[k]]; // inkling2: per-expert down scale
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
    if (M.arch == 6) { const float b = 4.f, lb = 25.f; return b * tanhf(g / b) / (1.f + expf(-g)) * lb * tanhf(u / lb); } // inkling2 SITU (beta 4, linear beta 25)
    if (M.arch == 2) return gelu_t(g) * u;
    if (M.arch == 3) { float x = fminf(g, 7.f), y = fmaxf(-7.f, fminf(u, 7.f)); return x / (1.f + expf(-1.702f * x)) * (y + 1.f); } // swiglu_oai
    return g / (1.f + expf(-g)) * u;
}
static void situ_vec(float *g, float *u, int n, float s); // inkling2 SITU on n values (NEON), inputs pre-scaled by s
typedef struct { const Layer *L; const uint8_t *base[16], *dbase[16]; const ED *ed[16]; int kidx[16]; int n, m, sh; const float *w; float gs; } MJ;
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
    if (ty == T_NVFP4) { for (int r = r0; r < r0 + CHR; r += 2) dot_nvfp4_x2(b + (size_t)r * rb, b + (size_t)(r + 1) * rb, &XQ[0], &o[r], &o[r + 1]); return; }
    for (int r = r0; r < r0 + CHR; r++) o[r] = dot_row(ty, b + (size_t)r * rb, &XQ[0]);
}
static void down_fn(void *c, size_t ci) { // down rows summed over all experts (decode)
    MJ *j = c; int r0 = (int)ci * CHR;
    if (!j->sh && j->n && j->ed[0]->dt == T_NVFP4) { int same = 1; for (int k = 1; k < j->n; k++) if (j->ed[k]->dt != T_NVFP4) same = 0;
        if (same) { for (int r = r0; r < r0 + CHR; r += 2) { float s0 = 0, s1 = 0;
            for (int k = 0; k < j->n; k++) { const ED *d = j->ed[k]; float a, b2; dot_nvfp4_x2(j->dbase[k] + (size_t)r * d->drb, j->dbase[k] + (size_t)(r + 1) * d->drb, &ACTQ[k], &a, &b2); s0 += j->w[k] * a; s1 += j->w[k] * b2; }
            MOE[r] = s0; MOE[r + 1] = s1; } return; } }
    for (int r = r0; r < r0 + CHR; r++) {
        float s = 0;
        for (int k = 0; k < j->n; k++) { const ED *d = j->ed[k]; s += j->w[k] * dot_row(d->dt, j->dbase[k] + (size_t)r * d->drb, &ACTQ[k]); }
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
    int sl[16], sl2[16], done[16] = {0}, left = j.n; const int sp = is_split(l);
    char src[16];
    for (int k = 0; k < j.n; k++) { sl[k] = acquire2(l * M.n_exp + ids[k], g_nalt && k >= g_alt_rank); src[k] = g_last_src; j.base[k] = slotmem + (size_t)sl[k] * slot_bytes;
                                    j.ed[k] = slots[sl[k]].alt ? &EDA[l] : &EDP[l]; j.dbase[k] = j.base[k] + j.ed[k]->drel; }
    if (sp) for (int k = 0; k < j.n; k++) { sl2[k] = acquire2(g_nk + l * M.n_exp + ids[k], 0); j.dbase[k] = slotmem + (size_t)sl2[k] * slot_bytes; }
    if (g_viz) { fprintf(g_viz, "X %d %d", g_tok_no, l); for (int k = 0; k < j.n; k++) fprintf(g_viz, " %d:%c:%.3f", ids[k], src[k], ws[k]); fprintf(g_viz, "\n"); }
    while (left) { // compute whatever has arrived, then wait for the rest
        int m = 0;
        pthread_mutex_lock(&cmu);
        for (int k = 0; k < j.n; k++) if (!done[k] && slots[sl[k]].state == S_READY) j.kidx[m++] = k;
        if (!m) { double t0 = now_s(); while (!m) { pthread_cond_wait(&ccv, &cmu); for (int k = 0; k < j.n; k++) if (!done[k] && slots[sl[k]].state == S_READY) j.kidx[m++] = k; } ST.io_wait += now_s() - t0; }
        if (sp && left == m) { double t0 = now_s(); int all = 0; while (!all) { all = 1; for (int k = 0; k < j.n; k++) if (slots[sl2[k]].state != S_READY) all = 0; if (!all) pthread_cond_wait(&ccv, &cmu); } ST.io_wait += now_s() - t0; }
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
            if (M.arch == 6) situ_vec(gg, uu, M.n_ff, L->gscale ? L->gscale[ids[k]] : 1.f);
            else for (int f = 0; f < M.n_ff; f++) gg[f] = actf2(gg[f], uu[f]);
            ACTQ[k].n = M.n_ff; q8_quant(&ACTQ[k], gg); done[k] = 1; left--;
        }
    }
    dispatch_apply_f(M.n_embd / CHR, gq, &j, down_fn);
    if (L->down_b) for (int k = 0; k < j.n; k++) { const float *db = L->down_b + (size_t)ids[k] * M.n_embd; for (int r = 0; r < M.n_embd; r++) MOE[r] += ws[k] * db[r]; }
    for (int k = 0; k < j.n; k++) { unpin(sl[k]); if (sp) unpin(sl2[k]); }
}
// pfg3.inc (2026-12-24): engine glue for GPU experts in batched prompt reading (moe_layer, T >= 64). Step 3 of the GPU plan.
// env SSDMOE_PFGPU: unset/0 = off (v46 behaviour), 1 = GPU experts, 2 = check (GPU and CPU both, CPU result used, per-layer error printed).
// env SSDMOE_PFGPU_BUF=1: one NoCopy buffer per slot per use (cache code untouched) instead of one buffer over the whole cache.
// env SSDMOE_PFGPU_SRC: path of g3.metal (default: next to the binary).  env SSDMOE_PFGPU_WIN: experts per window (default 64).
#include <mach-o/dyld.h>
static int g_pfg_mode = -1, g_pfg_on, g_pfg_winmax = 64;
static struct { long layers, experts, windows, fb_small, fb_other; double t_gpu_wait, t_total, t_prep; } PG; // per P command
static struct { int valid; double t_gpu, io_gpu, t0, io0; } PGC; // check mode, current layer
static int pfg_env_mode(void) { if (g_pfg_mode < 0) { const char *e = getenv("SSDMOE_PFGPU"); g_pfg_mode = e ? atoi(e) : 0; if (g_pfg_mode < 0 || g_pfg_mode > 2) g_pfg_mode = 0; } return g_pfg_mode; }
static long long pfg_extra_mb(void) { return (long long)(g3_work_bytes(M.n_embd, M.n_ff, M.n_used > 0 ? M.n_used : 8, BMAX) >> 20) + 64; } // GPU work buffers, counted in the footprint
static void pfg_off(const char *why) { fprintf(stderr, "[ssdmoe] GPU prompt experts OFF: %s (CPU path is used)\n", why); g_pfg_on = 0; g_pfg_keepmap = 0; }
static void pfg_startup(void) { // main thread, after cache_init, before the memory thread starts
    if (pfg_env_mode() == 0) return;
    char why[300] = "";
    if (M.arch != 1) snprintf(why, sizeof why, "model family not supported (only qwen35moe / qwen4exp)");
    else if (g_purge > 0) snprintf(why, sizeof why, "discardable cache (--purgeable 1) is on");
    else if (g_split) snprintf(why, sizeof why, "split expert slots");
    else if (g_nalt) snprintf(why, sizeof why, "--alt-pack is in use");
    else if (M.n_used > 16 || M.n_exp > 512) snprintf(why, sizeof why, "too many experts");
    else for (int l = 0; l < M.n_layer && !why[0]; l++) { const ED *d = &EDP[l]; const Layer *L = &M.L[l];
        if (L->dense) continue;
        if (!g3_type_ok(d->gt) || !g3_type_ok(d->ut) || !g3_type_ok(d->dt)) snprintf(why, sizeof why, "layer %d expert types %d/%d/%d (need Q4_K or Q6_K)", l, d->gt, d->ut, d->dt);
        else if (L->gate_b || L->up_b || L->down_b) snprintf(why, sizeof why, "layer %d has expert biases", l);
        else if (d->bytes > slot_bytes) snprintf(why, sizeof why, "layer %d expert larger than a slot", l); }
    if (why[0]) { pfg_off(why); return; }
    char src[1200]; const char *e = getenv("SSDMOE_PFGPU_SRC");
    if (e) snprintf(src, sizeof src, "%s", e);
    else { char exe[1024]; uint32_t n = sizeof exe; if (_NSGetExecutablePath(exe, &n)) exe[0] = 0; char *s = strrchr(exe, '/'); if (s) *s = 0; snprintf(src, sizeof src, "%s/metal/g3.metal", exe[0] ? exe : "."); }
    const int perslot = getenv("SSDMOE_PFGPU_BUF") && atoi(getenv("SSDMOE_PFGPU_BUF")) == 1;
    if (g3_init(src, M.n_embd, M.n_ff, M.n_used, BMAX, slotmem, slot_bytes, nslots, perslot, why, sizeof why)) { pfg_off(why); return; }
    if (getenv("SSDMOE_PFGPU_WIN")) { g_pfg_winmax = atoi(getenv("SSDMOE_PFGPU_WIN")); if (g_pfg_winmax < 4) g_pfg_winmax = 4; if (g_pfg_winmax > 128) g_pfg_winmax = 128; }
    if (g3Slots) { g3_reus = calloc(nslots, 1); g_pfg_keepmap = g3_reus != NULL; if (!g_pfg_keepmap) { pfg_off("out of memory"); return; } } // from now on released slots keep their mapping
    g_pfg_on = 1;
    pfd_start();
    fprintf(stderr, "[ssdmoe] GPU prompt experts ON (mode %d%s): %s, weights read from the slot cache %s, window <= %d experts, work buffers %lld MB\n", g_pfg_mode, g_pfg_mode == 2 ? " = check, CPU result is used" : "",
            [[g3d name] UTF8String], g3Slots ? "through one buffer" : "through one buffer per slot", g_pfg_winmax, pfg_extra_mb());
}
// returns 1 when MOE holds the layer's expert output (mode 1), 0 when the CPU path must run (off, fallback, error, or check mode)
static int pfg_layer(int l, int T, int m, const int *order, const int *ecnt, int (*etok)[BMAX], float (*ew)[BMAX]) {
    PGC.valid = 0;
    if (!g_pfg_on || T < 64 || m < 1) return 0;
    const Layer *L = &M.L[l]; if (is_split(l) || L->gate_b || L->down_b) { PG.fb_other++; return 0; }
    int W = g_active / 4; if (W > g_pfg_winmax) W = g_pfg_winmax; // two windows are pinned at a time: never more than half of the active cache
    if (W < 4 || 2 * W + 2 > nslots) { PG.fb_small++; return 0; }
    const double t0 = now_s(), io0 = ST.io_wait; int ok = 1, pinned0 = 0, pinned1 = 0; // slots sl[pinned0 .. pinned1) are pinned
    static int sl[512]; const ED *d = &EDP[l]; const G3ED ed = { d->gt, d->ut, d->dt, d->grb, d->urb, d->drb, d->uprel, d->drel };
    @autoreleasepool {
        if (g3_begin(XN, T, m, order, ecnt, etok, ew) < 0) ok = 0;
        PG.t_prep += now_s() - t0;
        id<MTLCommandBuffer> prev = nil; int prev0 = 0, prev1 = 0; const int nw = (m + W - 1) / W;
        if (ok) { const int e1 = W < m ? W : m; for (int i = 0; i < e1; i++) { sl[i] = acquire(l * M.n_exp + order[i]); if (slots[sl[i]].alt) ok = 0; } pinned1 = e1; }
        for (int w = 0; ok && w < nw; w++) {
            const int i0 = w * W, i1 = i0 + W < m ? i0 + W : m;
            for (int i = i0; i < i1; i++) wait_ready(sl[i]);
            id<MTLCommandBuffer> cb = g3_submit(&ed, i0, i1, order, ecnt, sl);
            if (!cb) { ok = 0; break; }
            PG.windows++;
            if (prev) { double tw = now_s(); [prev waitUntilCompleted]; PG.t_gpu_wait += now_s() - tw; if (prev.error) ok = 0; for (int i = prev0; i < prev1; i++) unpin(sl[i]); pinned0 = prev1; }
            prev = cb; prev0 = i0; prev1 = i1;
            if (ok && i1 < m) { const int e1 = i1 + W < m ? i1 + W : m; for (int i = i1; i < e1; i++) { sl[i] = acquire(l * M.n_exp + order[i]); if (slots[sl[i]].alt) ok = 0; } pinned1 = e1; }
        }
        if (prev) { double tw = now_s(); [prev waitUntilCompleted]; PG.t_gpu_wait += now_s() - tw; if (prev.error) ok = 0; }
        for (int i = pinned0; i < pinned1; i++) unpin(sl[i]);
        if (ok) { id<MTLCommandBuffer> cb = g3_gather(T); double tw = now_s(); [cb waitUntilCompleted]; PG.t_gpu_wait += now_s() - tw; if (cb.error) ok = 0; }
    }
    if (!ok) { pfg_off("a GPU command failed or the layer could not be laid out; this layer is redone on the CPU"); PG.fb_other++; return 0; }
    PG.layers++; PG.experts += m; PG.t_total += now_s() - t0;
    if (g_pfg_mode == 2) { PGC.valid = 1; PGC.t_gpu = now_s() - t0; PGC.io_gpu = ST.io_wait - io0; PGC.t0 = now_s(); PGC.io0 = ST.io_wait; return 0; }
    memcpy(MOE, g3Y.contents, sizeof(float) * (size_t)T * M.n_embd);
    return 1;
}
static void pfg_check(int l, int T) { // check mode, end of the CPU pass of the same layer: MOE = CPU result, g3Y = GPU result
    if (!PGC.valid) return; PGC.valid = 0;
    const float *y = g3Y.contents; const size_t N = (size_t)T * M.n_embd; double dd = 0, ss = 0, mx = 0;
    for (size_t i = 0; i < N; i++) { const double d = (double)y[i] - MOE[i]; dd += d * d; ss += (double)MOE[i] * MOE[i]; if (fabs(d) > mx) mx = fabs(d); }
    const double tc = now_s() - PGC.t0, ioc = ST.io_wait - PGC.io0;
    fprintf(stderr, "PFG3 layer %d T %d relerr %.5f maxabs %.4g | gpu %.1f ms (io wait %.1f) | cpu %.1f ms (io wait %.1f)%s\n", l, T, ss > 0 ? sqrt(dd / ss) : -1., mx,
            PGC.t_gpu * 1e3, PGC.io_gpu * 1e3, tc * 1e3, ioc * 1e3, ss > 0 && sqrt(dd / ss) < 0.02 ? "" : "  <-- ABOVE 0.02");
}
static void pfg_report(void) { // once per P command
    if (pfg_env_mode() == 0) return;
    fprintf(stderr, "PFG3 summary: mode %d %s | layers on GPU %ld, experts %ld, windows %ld | GPU path %.2f s (waiting for GPU %.2f, prepare %.2f) | fallbacks: cache too small %ld, other %ld\n",
            g_pfg_mode, g_pfg_on ? "on" : "OFF", PG.layers, PG.experts, PG.windows, PG.t_total, PG.t_gpu_wait, PG.t_prep, PG.fb_small, PG.fb_other);
    memset(&PG, 0, sizeof PG); pfd_report();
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
    static char incache[512]; for (int e = 0; e < M.n_exp; e++) incache[e] = ecnt[e] && slot_of[l * M.n_exp + e] >= 0; // v46: read once (mem_thread may shrink the cache meanwhile)
    for (int pass = 0; pass < 2; pass++)
        for (int e = 0; e < M.n_exp; e++)
            if (ecnt[e] && ((incache[e] != 0) == (pass == 0))) order[m++] = e;
    memset(MOE, 0, sizeof(float) * T * M.n_embd);
    if (g_pfg_on && pfg_layer(l, T, m, order, ecnt, etok, ew)) { // g3: experts done on the GPU, MOE is filled
        if (g_viz) { fprintf(g_viz, "Y %d %d", T, l); for (int i = 0; i < m; i++) fprintf(g_viz, " %d:g:%d", order[i], ecnt[order[i]]); fprintf(g_viz, "\n"); }
        return; }
    int win = g_active / 2; if (win > 64) win = 64; if (win > m) win = m;
    int sl[512], sl2[512]; static char psrc[512]; const int sp = is_split(l);
    if (sp && win > 1) win /= 2; // two slots per expert
    for (int i = 0; i < win; i++) { sl[i] = acquire(l * M.n_exp + order[i]); psrc[i] = g_last_src; if (sp) sl2[i] = acquire(g_nk + l * M.n_exp + order[i]); }
    for (int i = 0; i < m; i++) {
        int e = order[i], n = ecnt[e];
        wait_ready(sl[i]); if (sp) wait_ready(sl2[i]);
        const uint8_t *base = slotmem + (size_t)sl[i] * slot_bytes; const ED *ed = slots[sl[i]].alt ? &EDA[l] : &EDP[l];
        const uint8_t *dbase = sp ? slotmem + (size_t)sl2[i] * slot_bytes : base + ed->drel;
        RowJob g = { base, ed->grb, ed->gt, M.n_ff, n, etok[e], XQ, GB, M.n_ff, NULL, NULL, NULL, 0 };
        RowJob u = { base + ed->uprel, ed->urb, ed->ut, M.n_ff, n, etok[e], XQ, UB, M.n_ff, NULL, NULL, NULL, 0 };
        run_rows(&g); run_rows(&u);
        for (int k = 0; k < n; k++) {
            float *gg = GB + (size_t)k * M.n_ff, *uu = UB + (size_t)k * M.n_ff;
            if (L->gate_b) { const float *gb = L->gate_b + (size_t)e * M.n_ff, *ub = L->up_b + (size_t)e * M.n_ff; for (int f = 0; f < M.n_ff; f++) { gg[f] += gb[f]; uu[f] += ub[f]; } }
            if (M.arch == 6) situ_vec(gg, uu, M.n_ff, L->gscale ? L->gscale[e] : 1.f);
            else for (int f = 0; f < M.n_ff; f++) gg[f] = actf2(gg[f], uu[f]);
            ACTQ[k].n = M.n_ff; q8_quant(&ACTQ[k], gg);
        }
        if (L->down_b) { const float *db = L->down_b + (size_t)e * M.n_embd; for (int k = 0; k < n; k++) { float *mo = MOE + (size_t)etok[e][k] * M.n_embd; for (int r = 0; r < M.n_embd; r++) mo[r] += ew[e][k] * db[r]; } }
        RowJob d = { dbase, ed->drb, ed->dt, M.n_embd, n, NULL, ACTQ, NULL, 0, MOE, etok[e], ew[e], M.n_embd };
        run_rows(&d);
        unpin(sl[i]); if (sp) unpin(sl2[i]);
        if (i + win < m) { sl[i + win] = acquire(l * M.n_exp + order[i + win]); psrc[i + win] = g_last_src; if (sp) sl2[i + win] = acquire(g_nk + l * M.n_exp + order[i + win]); }
    }
    pfg_check(l, T); // g3 check mode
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
static void situ_vec(float *g, float *u, int n, float s) { // b*tanh(gs/b)*sigmoid(gs) * lb*tanh(us/lb), tanh(y) = 1 - 2/(1+e^2y)
    const float b = 4.f, lb = 25.f; const float32x4_t one = vdupq_n_f32(1.f), two = vdupq_n_f32(2.f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vmulq_n_f32(vld1q_f32(g + i), s), y = vmulq_n_f32(vld1q_f32(u + i), s);
        float32x4_t tg = vsubq_f32(one, vdivq_f32(two, vaddq_f32(one, vexpq(vmulq_n_f32(x, 2.f / b)))));
        float32x4_t sg = vdivq_f32(one, vaddq_f32(one, vexpq(vnegq_f32(x))));
        float32x4_t tu = vsubq_f32(one, vdivq_f32(two, vaddq_f32(one, vexpq(vmulq_n_f32(y, 2.f / lb)))));
        vst1q_f32(g + i, vmulq_n_f32(vmulq_f32(vmulq_f32(tg, sg), tu), b * lb));
    }
    for (; i < n; i++) g[i] = b * tanhf(g[i] * s / b) / (1.f + expf(-g[i] * s)) * lb * tanhf(u[i] * s / lb);
}
static inline void silu_inplace(float *x, int n) { // x *= sigmoid(x)
    int i = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t v = vld1q_f32(x + i), d = vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(v))); vst1q_f32(x + i, vdivq_f32(v, d)); }
    for (; i < n; i++) x[i] = x[i] / (1.f + expf(-x[i]));
}
static inline void mul_sigm(float *o, const float *z, int n) { // o *= sigmoid(z)
    int i = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t d = vaddq_f32(vdupq_n_f32(1.f), vexpq(vnegq_f32(vld1q_f32(z + i)))); vst1q_f32(o + i, vdivq_f32(vld1q_f32(o + i), d)); }
    for (; i < n; i++) o[i] /= 1.f + expf(-z[i]);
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
    if (j->L) { rmsnorm(o, o, j->L->ssm_norm, S, M.eps); if (M.hc) mul_sigm(o, j->z + h * S, S); else mul_silu(o, j->z + h * S, S); } // gated RMSNorm: norm(o_h) * silu(z_h)
}
static double g_lt[4];
static void lin_attn(const Layer *L, int T) { // qwen35moe gated delta net layer; result in TMP
    const int S = M.d_state, K = M.conv_k, C = M.conv_ch, HV = M.dt_rank;
    double lt0 = now_s();
    matmul2(&L->qkv, QKV, C, &L->zg, ZB, M.d_inner, T, XQ);
    double lt1 = now_s(); g_lt[0] += lt1 - lt0;
    static int ldbg = -1; if (ldbg < 0) ldbg = getenv("SSDMOE_DBG") != NULL; double dq = 0, dz = 0, dqn = 0, dkn = 0, dv = 0, dfo = 0;
    if (ldbg) { for (size_t i = 0; i < (size_t)T * C; i++) dq += QKV[i]; for (size_t i = 0; i < (size_t)T * M.d_inner; i++) dz += ZB[i]; }
    float *cs = CONV_S + (size_t)L->kvl * (K - 1) * C, *st = SSM_S + (size_t)L->kvl * HV * S * S;
    (void)K; (void)C;
    for (int t = 0; t < T; t++) {
        const float *xn = XN + (size_t)t * M.n_embd;
        float *x = QKV + (size_t)t * C;
        float *o = AT + (size_t)t * M.qdim; DJ dj = { x, o, NULL, NULL, st, L, xn, ZB + (size_t)t * M.d_inner, x, cs };
        dispatch_apply_f(M.n_group, gq, &dj, group_fn); // conv, SiLU, l2norm and delta rule in one dispatch
        if (ldbg) { for (int i = 0; i < M.n_group * S; i++) { dqn += x[i] * sqrtf((float)S); dkn += x[M.n_group * S + i]; } for (int i = 0; i < M.d_inner; i++) { dv += x[2 * M.n_group * S + i]; dfo += o[i]; } }
        q8_quant(&AQ[t], o);
    }
    if (ldbg) fprintf(stderr, "DBG lin kvl %d: qkv %f z %f q_predelta %f k_predelta %f v %f final_output %f\n", L->kvl, dq, dz, dqn, dkn, dv, dfo);
    double lt2 = now_s(); g_lt[1] += lt2 - lt1;
    matmul(&L->sout, T, AQ, TMP, M.n_embd);
    g_lt[2] += now_s() - lt2;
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
static W g_outfull; static int g_vk_on = 1; // v41: full head kept for "V 0"
static uint8_t *g_allow, *g_cls; // v42: allowed ids while the filter is off; per-token script-join classes
static void out_logits(void) {
    if (!g_vk_n || !g_vk_on) { matmul(g_vk_n ? &g_outfull : &M.out, 1, XQ, LOGITS, M.vocab);
        if (g_allow && !g_vk_on) for (int i = 0; i < M.vocab; i++) if (!g_allow[i]) LOGITS[i] = -1e30f;
        return; }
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
    g_outfull = M.out; M.out = g_outk; // prefetch / residency scans now cover only the compact head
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
static void forward_ink(const int *tok, int T, int want_logits);
static float *ink_f32(const char *name, size_t *n_out);
static void moe_layer(int l, int T);
// ---------------------------------------------------------------- qwen4exp (arch 1 + hyper-connections + PLE), 2026-12-04
// Qwen4-35B-A3B: the qwen35moe layer bodies (gated delta net / gated full attention / MoE + shared expert), but the residual is
// hc (4) parallel streams. Every block reads one mixed stream (grouped RMSNorm -> low-rank gate -> mean) and writes its output back
// to all streams with per-stream weights 2*sigmoid(inject). Layer ple_layer adds an n-gram hash embedding (16 rows of a 14 GB table
// per token, read straight from the SSD mmap). Reference: llama.cpp src/models/qwen4exp.cpp.
typedef struct { const uint16_t *p; int n_in, n_out, type; } BW; // BF16 matrix inside the mmap, n_out rows of n_in (v34: or Q8_0 rows, mixers only; p then points at the Q8_0 blocks)
typedef struct { float *d; int8_t *q; int n_in, n_out; } QM; // int8 copy of a BF16 matrix in RAM: per row and block of 32 one F32 scale
typedef struct { const float *wn; BW bd, bu; QM qd, qu; } Mixer; // grouped-norm gammas, [down | inject], up
typedef struct {
    Mixer a, f;                                                  // hyper-connection mixers before the token mixer / before the MoE
    int ple; W pkey, pval; const float *pnk, *pnq, *pnc, *pconv; // PLE layer
    BW ikp, iqp; const float *ikn, *iqn; int ratio;              // sparse indexer (QSA) of a full-attention layer
} Q4L;
static Q4L *Q4;
static struct {
    int lr; Mixer head; int hcq, q8mix; Q8 XQ8[BMAX], LQ[BMAX];
    const uint8_t *ple; int ple_type, ple_dim, ple_heads, ple_per, ple_ng, ple_k, ple_eos, ple_hist; size_t ple_rb; uint64_t ple_rows;
    uint64_t mult[8], off[32], vsz[32];
    float *HC, *XH, *LO, *INJ, *EMB, *KEYB, *VALB, *PH, *PHCK; int *toks; Q8 PQ[BMAX];
    int idx_h, idx_d, idx_topk, kpool, qsa; uint64_t qm_bytes;
    float *IKR, *IKP, *IQ, *ISC; int *sel[BMAX], seln[BMAX]; const int *selp[BMAX]; // indexer: raw keys [n_attn][ctx][D], pooled keys [n_attn][ctx / kpool][D]
} Q;
static void xr_add(const void *p, size_t n);
static int q4_kq(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q6_K; } // v45: mixer formats that are dequantized at load
static BW bwload(const char *name, int n_in, int n_out, int kind) {
    Tensor *t = tensor(name);
    const int q8 = kind >= 0 && Q.q8mix && t->type == T_Q8_0; // v34 (UD files): mixers stored as Q8_0 = already int8 with a scale per 32 -> copied as they are
    const int kq = kind >= 0 && Q.q8mix && q4_kq(t->type) && n_in % 256 == 0; // v45
    if ((t->type != T_BF16 && !q8 && !kq) || t->nd != 2 || (int)t->ne[0] != n_in || (int)t->ne[1] != n_out) die("%s: expected BF16%s [%d, %d]", name, Q.q8mix ? " or Q8_0 / Q4_K / Q5_K / Q6_K" : "", n_in, n_out);
    BW w = { (const uint16_t *)(g_map + g_data + t->off), n_in, n_out, t->type };
    if (kq && !(Q.hcq >> kind & 1)) { // v45, test path (SSDMOE_HCQ without this mixer's bit): K-quant -> BF16 copy in RAM, then the float code of the BF16 files
        const uint8_t *src = g_map + g_data + t->off; const size_t rb = row_bytes(t->type, n_in); uint16_t *dst = xmalloc((size_t)n_in * n_out * 2); float *v = xmalloc(sizeof(float) * n_in);
        for (int r = 0; r < n_out; r++) { deq_row(t->type, src + (size_t)r * rb, v, n_in);
            for (int i = 0; i < n_in; i++) { uint32_t u; memcpy(&u, &v[i], 4); u += 0x7FFF + ((u >> 16) & 1); dst[(size_t)r * n_in + i] = (uint16_t)(u >> 16); } }
        free(v); M.ram_bytes += (uint64_t)n_in * n_out * 2; BW wb = { dst, n_in, n_out, T_BF16 }; return wb; }
    const uint64_t qb = (uint64_t)n_in * n_out / 32 * 36;
    if (kind >= 0 && (Q.hcq >> kind & 1)) { Q.qm_bytes += qb; M.ram_bytes += qb; }
    else { M.dense_bytes += tensor_bytes(t); xr_add(w.p, (size_t)n_in * n_out * 2); }
    return w;
}
// v34: a dense matrix stored as BF16 / F16 (UD files: ple_key, ple_value) -> Q8_0 rows in RAM (scale per 32 = amax / 127)
static W q4_wload(const char *name) {
    Tensor *t = tensor(name);
    if (t->type != T_BF16 && t->type != T_F16) return wload(name);
    if (t->nd != 2 || t->ne[0] % 32) die("%s: unexpected shape", name);
    W w; w.n_in = (int)t->ne[0]; w.n_out = (int)t->ne[1]; w.type = T_Q8_0; w.rowb = row_bytes(T_Q8_0, t->ne[0]);
    const uint8_t *src = g_map + g_data + t->off; uint8_t *dst = xmalloc(w.rowb * w.n_out); const int nb = w.n_in / 32;
    for (int r = 0; r < w.n_out; r++) for (int b = 0; b < nb; b++) { float v[32], amax = 0; const uint8_t *in = src + ((size_t)r * w.n_in + (size_t)b * 32) * 2; uint8_t *o = dst + (size_t)r * w.rowb + (size_t)b * 34;
        for (int i = 0; i < 32; i++) { if (t->type == T_F16) v[i] = h2f(in + 2 * i); else { uint32_t u = (uint32_t)(in[2 * i] | (in[2 * i + 1] << 8)) << 16; memcpy(&v[i], &u, 4); } amax = fmaxf(amax, fabsf(v[i])); }
        const float d = amax / 127.f, id = d > 0 ? 1.f / d : 0.f; __fp16 h = (__fp16)d; memcpy(o, &h, 2); const float dh = (float)h, idh = dh > 0 ? 1.f / dh : 0.f; (void)id;
        for (int i = 0; i < 32; i++) { long q = lrintf(v[i] * idh); o[2 + i] = (uint8_t)(int8_t)(q > 127 ? 127 : q < -127 ? -127 : q); } }
    w.p = dst; M.ram_bytes += w.rowb * w.n_out;
    return w;
}
// v34: "<name>-00001-of-00002.gguf" -> the per-layer n-gram table lives alone in part 2; map that file and return its tensor
static Tensor *q4_split_ple(const uint8_t **base) {
    static Tensor pt; char p2[1100]; snprintf(p2, sizeof p2, "%s", g_path_split);
    char *m = strstr(p2, "-00001-of-00002"); if (!m) die("tensor per_layer_token_embd.weight not found (and the file is not part 1 of 2)");
    m[5] = '2';
    int fd = open(p2, O_RDONLY); if (fd < 0) die("cannot open %s: %s", p2, strerror(errno));
    struct stat st; fstat(fd, &st); uint8_t *mp = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (mp == MAP_FAILED) die("mmap failed: %s", p2);
    madvise(mp, st.st_size, MADV_RANDOM);
    uint8_t *m0 = g_map; size_t s0 = g_size; const uint8_t *c0 = g_cur; g_map = mp; g_size = st.st_size; g_cur = mp; // the header readers work on g_map
    if (g_size < 24 || memcmp(g_cur, "GGUF", 4)) die("%s: not a GGUF file", p2);
    g_cur += 4; rd32(); uint64_t nt = rd64(), nkv = rd64(); int found = 0;
    for (uint64_t i = 0; i < nkv; i++) { const char *k; uint64_t kl; rdstr(&k, &kl); uint32_t ty = rd32(); double num; int has; skip_value(ty, &num, &has); }
    for (uint64_t i = 0; i < nt; i++) { Tensor x; memset(&x, 0, sizeof x); const char *s; uint64_t l; rdstr(&s, &l); if (l >= sizeof x.name) die("tensor name too long"); memcpy(x.name, s, l);
        uint32_t nd = rd32(); if (nd < 1 || nd > 4) die("%s: corrupt header", p2); x.nd = (int)nd; for (int d = 0; d < x.nd; d++) x.ne[d] = rd64(); x.type = rd32(); x.off = rd64();
        if (!strcmp(x.name, "per_layer_token_embd.weight")) { pt = x; found = 1; } }
    if (!found) die("%s: per_layer_token_embd.weight not found", p2);
    const uint64_t data = ((uint64_t)(g_cur - g_map) + 31) / 32 * 32, tb = tensor_bytes_opt(&pt);
    if (!tb || pt.off > g_size || data > g_size - pt.off || tb > g_size - data - pt.off) die("%s: table is outside the file", p2);
    *base = mp + data; g_map = m0; g_size = s0; g_cur = c0;
    logi("qwen4exp: per-layer table read from part 2 (%s, %.1f GB)", p2, (double)st.st_size / 1e9);
    return &pt;
}
static const float *q4_f32(const char *name, uint64_t want) { size_t n = 0; float *y = ink_f32(name, &n); if (n != want) die("%s: unexpected size", name); return y; }
static void model_load_q4(void) {
    M.arch = 1;
#define K(s) kv_get("qwen4exp." s, 0)
    M.n_layer = (int)K("block_count") - (int)K("nextn_predict_layers");
    M.n_embd = (int)K("embedding_length"); M.n_head = (int)K("attention.head_count");
    M.n_kv = (int)K("attention.head_count_kv"); M.hd = (int)K("attention.key_length"); M.n_exp = (int)K("expert_count");
    M.n_used = (int)K("expert_used_count"); M.n_ff = (int)K("expert_feed_forward_length"); M.sh_ff = (int)K("expert_shared_feed_forward_length");
    M.eps = (float)kv_get("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6); M.rope_base = (float)kv_get("qwen4exp.rope.freq_base", 1e7);
    M.n_rot = (int)K("rope.dimension_count"); M.d_inner = (int)K("ssm.inner_size"); M.d_state = (int)K("ssm.state_size");
    M.n_group = (int)K("ssm.group_count"); M.dt_rank = (int)K("ssm.time_step_rank"); M.conv_k = (int)K("ssm.conv_kernel");
    M.hc = (int)K("hyper_connection.count"); Q.lr = (int)K("hyper_connection.low_rank");
    Q.idx_h = (int)K("attention.indexer.head_count"); Q.idx_d = (int)K("attention.indexer.key_length"); Q.idx_topk = (int)K("attention.indexer.top_k");
    Q.ple_ng = (int)K("ple.ngram_size"); Q.ple_per = (int)K("ple.heads_per_ngram"); Q.ple_k = (int)K("ple.conv_kernel"); Q.ple_eos = (int)K("ple.eos_token_id");
    Q.ple_dim = (int)K("embedding_length_per_layer_input");
    int interval = (int)kv_get("qwen4exp.full_attention_interval", 4);
#undef K
    const int E = M.n_embd, hc = M.hc, HE = hc * E;
    // v33: the [down | inject] mixer matrices (BF16, 340 MB) are replaced by int8 copies in RAM (9 bytes per 8 weights): measured -20 us per mixer and the
    // same output noise as BF16. The up matrices stay BF16 (int8 there doubled the noise). SSDMOE_HCQ = bit 0 down, bit 1 up.
    Q.hcq = Q.lr % 128 == 0 ? (getenv("SSDMOE_HCQ") ? atoi(getenv("SSDMOE_HCQ")) & 3 : 1) : 0;
    if (tensor("output_hc_down.weight")->type == T_Q8_0 || tensor("blk.0.hc_attn_up.weight")->type == T_Q8_0 || tensor("blk.0.hc_attn_down_inject.weight")->type == T_Q8_0) { /* v43: block mixers alone may be Q8_0 */ if (Q.lr % 128) die("qwen4exp: Q8_0 mixers need low_rank % 128 == 0"); Q.q8mix = 1; Q.hcq = 3; }
    { const char *mx[] = { "output_hc_down.weight", "output_hc_up.weight", "blk.0.hc_attn_up.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_ffn_up.weight", "blk.0.hc_ffn_down_inject.weight" }; // v45: K-quant mixers
      for (int i = 0; i < 6; i++) if (q4_kq(tensor(mx[i])->type)) { if (Q.lr % 256) die("qwen4exp: K-quant mixers need low_rank % 256 == 0"); if (!Q.q8mix && getenv("SSDMOE_HCQ")) { Q.q8mix = 1; Q.hcq = atoi(getenv("SSDMOE_HCQ")) & 3; break; } Q.q8mix = 1; Q.hcq = 3; } }
    if (hc < 2 || hc > 8 || Q.lr < 16 || Q.lr % 16 || E % 16) die("qwen4exp: unexpected hyper-connection dims");
    M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd;
    M.hv = M.d_inner / M.dt_rank; M.conv_ch = M.d_inner + 2 * M.n_group * M.d_state;
    if (M.d_state != M.hv || M.dt_rank % M.n_group) die("unexpected gated-delta-net dims");
    M.embd = wload("token_embd.weight"); M.vocab = M.embd.n_out;
    M.out = wload("output.weight");
    Q.head.wn = fload("output_hc_norm.weight"); Q.head.bd = bwload("output_hc_down.weight", HE, Q.lr, 0); Q.head.bu = bwload("output_hc_up.weight", Q.lr, HE, 1);
    M.L = calloc(M.n_layer, sizeof(Layer)); Q4 = calloc(M.n_layer, sizeof(Q4L));
    int ple_layer = -1; { uint64_t n = arr_n("qwen4exp.ple.layers"); if (n > 1) die("qwen4exp: only one PLE layer is supported"); if (n == 1) ple_layer = (int)arr_u64("qwen4exp.ple.layers", 0); }
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; Q4L *X = &Q4[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->lin = (l + 1) % interval != 0;
        X->a.wn = fload(N("hc_attn_norm.weight")); X->a.bu = bwload(N("hc_attn_up.weight"), Q.lr, HE, 1); X->a.bd = bwload(N("hc_attn_down_inject.weight"), HE, Q.lr + hc, 0);
        X->f.wn = fload(N("hc_ffn_norm.weight")); X->f.bu = bwload(N("hc_ffn_up.weight"), Q.lr, HE, 1); X->f.bd = bwload(N("hc_ffn_down_inject.weight"), HE, Q.lr + hc, 0);
        L->router = fload(N("ffn_gate_inp.weight"));
        L->sh_gate = wload(N("ffn_gate_shexp.weight")); L->sh_up = wload(N("ffn_up_shexp.weight")); L->sh_down = wload(N("ffn_down_shexp.weight"));
        L->sh_inp = fload(N("ffn_gate_inp_shexp.weight"));
        if (L->lin) {
            L->kvl = M.n_lin++;
            L->qkv = wload(N("attn_qkv_gate.weight")); // one matrix: the qkv rows, then the z (output gate) rows
            if (L->qkv.n_out != M.conv_ch + M.d_inner) die("layer %d: unexpected linear-attention shapes", l);
            L->zg = L->qkv; L->zg.p += (size_t)M.conv_ch * L->qkv.rowb; L->zg.n_out = M.d_inner; L->qkv.n_out = M.conv_ch;
            L->sout = wload(N("ssm_out.weight"));
            const float *ba = q4_f32(N("ssm_beta_alpha.weight"), (uint64_t)2 * M.dt_rank * E); L->beta = ba; L->alpha = ba + (size_t)M.dt_rank * E;
            L->ssm_a = fload(N("ssm_a")); L->dt_bias = fload(N("ssm_dt.bias")); L->conv = fload(N("ssm_conv1d.weight")); L->ssm_norm = fload(N("ssm_norm.weight"));
        } else {
            L->kvl = M.n_attn++;
            L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight")); L->o = wload(N("attn_output.weight"));
            L->q_norm = fload(N("attn_q_norm.weight")); L->k_norm = fload(N("attn_k_norm.weight"));
            if (L->q.n_out != 2 * M.qdim || L->k.n_out != M.kvdim) die("layer %d: unexpected attention shapes", l);
            if (tensor_opt(N("indexer.k_proj.weight"))) {
                X->ikp = bwload(N("indexer.k_proj.weight"), E, Q.idx_d, -1); X->iqp = bwload(N("indexer.q_proj.weight"), E, Q.idx_h * Q.idx_d, -1);
                X->ikn = fload(N("indexer.k_norm.weight")); X->iqn = fload(N("indexer.q_norm.weight"));
                X->ratio = (int)arr_u64("qwen4exp.attention.compress_ratios", l);
                if (X->ratio > 1) { if (Q.kpool && Q.kpool != X->ratio) die("qwen4exp: the indexer layers must share one compress ratio"); Q.kpool = X->ratio; }
            }
        }
        if (l == ple_layer) {
            if (!L->lin) die("qwen4exp: the PLE layer must be a linear-attention layer");
            X->ple = 1; X->pkey = q4_wload(N("ple_key.weight")); X->pval = q4_wload(N("ple_value.weight"));
            X->pnk = fload(N("ple_norm_key.weight")); X->pnq = fload(N("ple_norm_query.weight")); X->pnc = fload(N("ple_norm_conv.weight"));
            X->pconv = q4_f32(N("ple_conv1d.weight"), (uint64_t)Q.ple_k * HE);
            if (X->pkey.n_out != HE || X->pval.n_out != E) die("qwen4exp: unexpected PLE shapes");
        }
#undef N
        load_experts(L, l);
    }
    if (ple_layer >= 0) {
        const uint8_t *base = g_map + g_data;
        Tensor *t = tensor_opt("per_layer_token_embd.weight"); if (!t) t = q4_split_ple(&base); // v34: two-part files keep the table alone in part 2
        if (tensor_opt("per_layer_token_embd.scale")) die("qwen4exp: scaled (FP8) PLE tables are not supported");
        Q.ple_heads = (Q.ple_ng - 1) * Q.ple_per; Q.ple_hist = (Q.ple_k - 1) * Q.ple_ng;
        if ((int)t->ne[0] != Q.ple_dim || Q.ple_heads < 1 || Q.ple_heads > 32 || Q.ple_ng < 2 || Q.ple_ng > 8 || Q.ple_heads * Q.ple_dim != Q4[ple_layer].pkey.n_in) die("qwen4exp: unexpected PLE table");
        Q.ple = base + t->off; Q.ple_type = t->type; Q.ple_rb = row_bytes(t->type, t->ne[0]); Q.ple_rows = t->ne[1];
        if (arr_n("qwen4exp.ple.layer_multipliers") < (uint64_t)Q.ple_ng || arr_n("qwen4exp.ple.head_offsets") < (uint64_t)Q.ple_heads || arr_n("qwen4exp.ple.head_vocab_sizes") < (uint64_t)Q.ple_heads) die("qwen4exp: PLE hash constants are missing");
        for (int i = 0; i < Q.ple_ng; i++) Q.mult[i] = arr_u64("qwen4exp.ple.layer_multipliers", i);
        for (int h = 0; h < Q.ple_heads; h++) { Q.off[h] = arr_u64("qwen4exp.ple.head_offsets", h); Q.vsz[h] = arr_u64("qwen4exp.ple.head_vocab_sizes", h);
            if (!Q.vsz[h] || Q.off[h] + Q.vsz[h] > Q.ple_rows) die("qwen4exp: PLE head %d is outside the table", h); }
    }
    if (M.n_embd % 256 || M.n_ff % 256 || M.qdim % 256 || M.sh_ff % 256) die("dims must be multiples of 256");
}
static QM qm_make(const BW *w) { QM m; m.n_in = w->n_in; m.n_out = w->n_out; const size_t nb = (size_t)w->n_in / 32;
    m.d = xmalloc(sizeof(float) * nb * w->n_out); m.q = xmalloc((size_t)w->n_in * w->n_out); return m; }
typedef struct { Mixer *m[256]; int n; } QMJ;
static void qm_fn(void *c, size_t ci) { // one matrix: BF16 -> int8 with a scale per block of 32 (amax / 127, like Q8_0)
    QMJ *j = c; Mixer *m = j->m[ci / 2]; const BW *w = ci % 2 ? &m->bu : &m->bd; QM *o = ci % 2 ? &m->qu : &m->qd; const int nb = w->n_in / 32;
    if (!(Q.hcq >> (ci % 2) & 1)) return;
    if (w->type == T_Q8_0) { const uint8_t *src = (const uint8_t *)w->p; // blocks of [f16 scale | 32 x int8]: an exact copy
        for (int r = 0; r < w->n_out; r++) for (int b = 0; b < nb; b++) { const uint8_t *blk = src + ((size_t)r * nb + b) * 34;
            o->d[(size_t)r * nb + b] = h2f(blk); memcpy(o->q + (size_t)r * w->n_in + (size_t)b * 32, blk + 2, 32); }
        madvise((void *)((uintptr_t)src & ~(uintptr_t)16383), (size_t)w->n_out * nb * 34, MADV_DONTNEED); return; }
    if (w->type != T_BF16) { const uint8_t *src = (const uint8_t *)w->p; const size_t rb = row_bytes(w->type, w->n_in); float *v = xmalloc(sizeof(float) * w->n_in); // v45: K-quant row -> float -> int8
        for (int r = 0; r < w->n_out; r++) { int8_t *q = o->q + (size_t)r * w->n_in; float *d = o->d + (size_t)r * nb;
            deq_row(w->type, src + (size_t)r * rb, v, w->n_in);
            for (int b = 0; b < nb; b++) { float amax = 0; for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[b * 32 + i]));
                const float dd = amax / 127.f, id = dd > 0 ? 1.f / dd : 0.f; d[b] = dd;
                for (int i = 0; i < 32; i++) q[b * 32 + i] = (int8_t)lrintf(v[b * 32 + i] * id); } }
        free(v); madvise((void *)((uintptr_t)src & ~(uintptr_t)16383), (size_t)w->n_out * rb, MADV_DONTNEED); return; }
    for (int r = 0; r < w->n_out; r++) { const uint16_t *row = w->p + (size_t)r * w->n_in; int8_t *q = o->q + (size_t)r * w->n_in; float *d = o->d + (size_t)r * nb;
        for (int b = 0; b < nb; b++) { float v[32], amax = 0;
            for (int i = 0; i < 32; i++) { uint32_t u = (uint32_t)row[b * 32 + i] << 16; memcpy(&v[i], &u, 4); amax = fmaxf(amax, fabsf(v[i])); }
            const float dd = amax / 127.f, id = dd > 0 ? 1.f / dd : 0.f; d[b] = dd;
            for (int i = 0; i < 32; i++) q[b * 32 + i] = (int8_t)lrintf(v[i] * id); } }
    madvise((void *)((uintptr_t)w->p & ~(uintptr_t)16383), (size_t)w->n_in * w->n_out * 2, MADV_DONTNEED); // the BF16 pages are not needed again
}
static void i8k_fn(void *c, size_t ci) { // one gated-delta layer: its Q6_K [qkv | gate] matrix -> T_I8K rows
    int n = 0; Layer *L = NULL; for (int l = 0; l < M.n_layer; l++) if (M.L[l].lin && n++ == (int)ci) { L = &M.L[l]; break; }
    if (L->qkv.type != T_Q6_K) return; // Q4_K_M files keep some layers in Q4_K
    const int nb = M.n_embd / 256, rows = M.conv_ch + M.d_inner; const size_t rb = (size_t)nb * 324; uint8_t *dst = xmalloc(rb * rows);
    for (int r = 0; r < rows; r++) for (int b = 0; b < nb; b++) {
        const uint8_t *blk = L->qkv.p + (size_t)r * L->qkv.rowb + (size_t)b * 210, *ql = blk, *qh = blk + 128; const int8_t *sc = (const int8_t *)(blk + 192);
        uint8_t *o = dst + (size_t)r * rb + (size_t)b * 324; float *fs = (float *)o; int8_t *w = (int8_t *)(o + 68);
        for (int k = 0; k < 16; k++) fs[k] = (float)sc[k];
        fs[16] = h2f(blk + 208);
        for (int n2 = 0; n2 < 2; n2++) for (int i = 0; i < 32; i++) { const uint8_t *l = ql + 64 * n2, *h = qh + 32 * n2; int8_t *y = w + 128 * n2;
            y[i] = (int8_t)((l[i] & 0xF) | ((h[i] & 3) << 4)) - 32; y[i + 32] = (int8_t)((l[i + 32] & 0xF) | (((h[i] >> 2) & 3) << 4)) - 32;
            y[i + 64] = (int8_t)((l[i] >> 4) | (((h[i] >> 4) & 3) << 4)) - 32; y[i + 96] = (int8_t)((l[i + 32] >> 4) | ((h[i] >> 6) << 4)) - 32; }
    }
    madvise((void *)((uintptr_t)L->qkv.p & ~(uintptr_t)16383), L->qkv.rowb * rows, MADV_DONTNEED);
    L->qkv.p = dst; L->qkv.rowb = rb; L->qkv.type = T_I8K; L->zg.p = dst + (size_t)M.conv_ch * rb; L->zg.rowb = rb; L->zg.type = T_I8K;
}
static void q4_alloc(int ctx) {
    const int HE = M.hc * M.n_embd;
    Q.HC = xmalloc(sizeof(float) * BMAX * HE); Q.XH = xmalloc(sizeof(float) * BMAX * HE); Q.LO = xmalloc(sizeof(float) * BMAX * (Q.lr + M.hc)); Q.INJ = xmalloc(sizeof(float) * BMAX * M.hc);
    Q.toks = xmalloc(sizeof(int) * (ctx + 1));
    g_p3 = xmalloc(sizeof(*g_p3) * (ctx + 1)); // v44
    { int s[4], tot = 0; for (int i = 0; i < 4; i++) { s[i] = arr_n("qwen4exp.rope.dimension_sections") == 4 ? (int)arr_u64("qwen4exp.rope.dimension_sections", i) : 0; tot += s[i]; }
      g_img_tok = (int)kv_get("qwen4exp.ple.image_token_id", 0); if (g_img_tok <= 0) g_img_tok = Q.ple_eos;
      if (tot <= 0 || M.n_rot / 2 > 256) g_img_tok = -1; // no M-RoPE sections: images are refused
      else for (int i = 0; i < M.n_rot / 2; i++) { int sc = i % tot; g_sec[i] = sc % 3 == 1 && sc < 3 * s[1] ? 1 : sc % 3 == 2 && sc < 3 * s[2] ? 2 : sc % 3 == 0 && sc < 3 * s[0] ? 0 : 3;
          if (g_sec[i] == 3) { g_img_tok = -1; break; } } } // a 4th (extra) section is not handled
    if (getenv("SSDMOE_QKV8") && M.L[0].qkv.type == T_Q6_K && M.n_embd % 256 == 0) { double t0 = now_s(); par_apply(M.n_lin, NULL, i8k_fn); logi("qwen4exp: %d qkv matrices unpacked to int8 (%.1f s)", M.n_lin, now_s() - t0); }
    Q.qsa = Q.kpool > 1 && Q.idx_topk >= Q.kpool && Q.idx_topk % Q.kpool == 0 && Q.idx_d % 16 == 0 && !getenv("SSDMOE_NOQSA");
    if (Q.qsa) { const int D = Q.idx_d, np = ctx / Q.kpool + 1;
        Q.IKR = xmalloc(sizeof(float) * (size_t)M.n_attn * ctx * D); Q.IKP = xmalloc(sizeof(float) * (size_t)M.n_attn * np * D);
        Q.IQ = xmalloc(sizeof(float) * BMAX * Q.idx_h * D); Q.ISC = xmalloc(sizeof(float) * 2 * np);
        for (int t = 0; t < BMAX; t++) Q.sel[t] = xmalloc(sizeof(int) * (Q.idx_topk + Q.kpool)); }
    if (Q.hcq) { double t0 = now_s(); QMJ j; j.n = 0;
        for (int l = 0; l < M.n_layer; l++) { j.m[j.n++] = &Q4[l].a; j.m[j.n++] = &Q4[l].f; } j.m[j.n++] = &Q.head;
        for (int i = 0; i < j.n; i++) { if (Q.hcq & 1) j.m[i]->qd = qm_make(&j.m[i]->bd); if (Q.hcq & 2) j.m[i]->qu = qm_make(&j.m[i]->bu); }
        par_apply((size_t)j.n * 2, &j, qm_fn);
        for (int t = 0; t < BMAX; t++) { q8_alloc(&Q.XQ8[t], HE); q8_alloc(&Q.LQ[t], Q.lr); }
        logi("qwen4exp: %d hyper-connection mixers converted to int8 in RAM (%llu MB, %.1f s)", j.n, (unsigned long long)(Q.qm_bytes >> 20), now_s() - t0); }
    if (Q.ple) {
        const int ED = Q.ple_heads * Q.ple_dim;
        Q.EMB = xmalloc(sizeof(float) * BMAX * ED); Q.KEYB = xmalloc(sizeof(float) * BMAX * HE); Q.VALB = xmalloc(sizeof(float) * BMAX * M.n_embd);
        Q.PH = calloc((size_t)Q.ple_hist * HE, sizeof(float)); Q.PHCK = calloc((size_t)Q.ple_hist * HE, sizeof(float));
        for (int t = 0; t < BMAX; t++) q8_alloc(&Q.PQ[t], ED);
    }
}
static void q4_reset(void) { if (Q.PH) memset(Q.PH, 0, sizeof(float) * Q.ple_hist * M.hc * M.n_embd); }
static inline float dot_bf16(const uint16_t *w, const float *x, int n) { // n % 16 == 0; BF16 -> F32 is a 16-bit shift
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < n; i += 16) {
        uint16x8_t u0 = vld1q_u16(w + i), u1 = vld1q_u16(w + i + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}
static inline float rms_inv(const float *x, int n, float eps) {
    float32x4_t a = vdupq_n_f32(0), b = a; for (int i = 0; i < n; i += 8) { float32x4_t v = vld1q_f32(x + i), w = vld1q_f32(x + i + 4); a = vfmaq_f32(a, v, v); b = vfmaq_f32(b, w, w); }
    return 1.f / sqrtf(vaddvq_f32(vaddq_f32(a, b)) / n + eps);
}
static inline float dot_qm(const float *wd, const int8_t *wq, const Q8 *x, int nb) { // nb % 4 == 0: four blocks of 32 per step
    float32x4_t acc = vdupq_n_f32(0); const int32x4_t z = vdupq_n_s32(0);
    for (int b = 0; b < nb; b += 4) { const int8_t *q = wq + b * 32, *xq = x->q + b * 32;
        int32x4_t s0 = vdotq_s32(vdotq_s32(z, vld1q_s8(q), vld1q_s8(xq)), vld1q_s8(q + 16), vld1q_s8(xq + 16));
        int32x4_t s1 = vdotq_s32(vdotq_s32(z, vld1q_s8(q + 32), vld1q_s8(xq + 32)), vld1q_s8(q + 48), vld1q_s8(xq + 48));
        int32x4_t s2 = vdotq_s32(vdotq_s32(z, vld1q_s8(q + 64), vld1q_s8(xq + 64)), vld1q_s8(q + 80), vld1q_s8(xq + 80));
        int32x4_t s3 = vdotq_s32(vdotq_s32(z, vld1q_s8(q + 96), vld1q_s8(xq + 96)), vld1q_s8(q + 112), vld1q_s8(xq + 112));
        acc = vfmaq_f32(acc, red4(s0, s1, s2, s3), vmulq_f32(vld1q_f32(wd + b), vld1q_f32(x->d + b))); }
    return vaddvq_f32(acc);
}
static void q8_quant_range(Q8 *a, const float *x, int b0, int b1);
typedef struct { const float *hc; const Mixer *m; int T, lo_n; float *mixed; int ms; } HJ;
#define HCD_R 4
#define HCU_E 32
static void hcn_fn(void *c, size_t ci) { // grouped RMSNorm of one (token, stream) -> XH
    HJ *j = c; const int E = M.n_embd, t = (int)ci / M.hc, s = (int)ci % M.hc;
    const float *x = j->hc + ((size_t)t * M.hc + s) * E, *w = j->m->wn + (size_t)s * E; float *o = Q.XH + ((size_t)t * M.hc + s) * E;
    const float32x4_t r = vdupq_n_f32(rms_inv(x, E, M.eps));
    for (int i = 0; i < E; i += 4) vst1q_f32(o + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), r), vld1q_f32(w + i)));
    if (Q.hcq & 1) q8_quant_range(&Q.XQ8[t], Q.XH + (size_t)t * M.hc * E, s * (E / 32), (s + 1) * (E / 32));
}
static void hcd_fn(void *c, size_t ci) { // rows of [down | inject] for every token, scaled by 1/hc
    HJ *j = c; const int HE = M.hc * M.n_embd, r0 = (int)ci * HCD_R, r1 = r0 + HCD_R < j->lo_n ? r0 + HCD_R : j->lo_n; const float sc = 1.f / M.hc;
    if (Q.hcq & 1) { const QM *m = &j->m->qd; const int nb = HE / 32;
        for (int r = r0; r < r1; r++) for (int t = 0; t < j->T; t++) Q.LO[(size_t)t * j->lo_n + r] = dot_qm(m->d + (size_t)r * nb, m->q + (size_t)r * HE, &Q.XQ8[t], nb) * sc;
        return; }
    for (int r = r0; r < r1; r++) { const uint16_t *w = j->m->bd.p + (size_t)r * HE;
        for (int t = 0; t < j->T; t++) Q.LO[(size_t)t * j->lo_n + r] = dot_bf16(w, Q.XH + (size_t)t * HE, HE) * sc; }
}
static void hcu_fn(void *c, size_t ci) { // gate = up . silu(lo); mixed[e] = mean over streams of xn * sigmoid(gate)
    HJ *j = c; const int E = M.n_embd, hc = M.hc, lr = Q.lr, e0 = (int)ci * HCU_E; const float sc = 1.f / hc;
    for (int t = 0; t < j->T; t++) { const float *lo = Q.LO + (size_t)t * j->lo_n, *xh = Q.XH + (size_t)t * hc * E; float *mo = j->mixed + (size_t)t * j->ms;
        float g[8][HCU_E];
        if (Q.hcq & 2) { const QM *m = &j->m->qu; const int nb = lr / 32;
            for (int s = 0; s < hc; s++) for (int e = 0; e < HCU_E; e++) { const size_t r = (size_t)s * E + e0 + e; g[s][e] = dot_qm(m->d + r * nb, m->q + r * lr, &Q.LQ[t], nb); } }
        else for (int s = 0; s < hc; s++) for (int e = 0; e < HCU_E; e++) g[s][e] = dot_bf16(j->m->bu.p + ((size_t)s * E + e0 + e) * lr, lo, lr);
        const float32x4_t one = vdupq_n_f32(1.f), vsc = vdupq_n_f32(sc);
        for (int e = 0; e < HCU_E; e += 4) { float32x4_t a = vdupq_n_f32(0);
            for (int s = 0; s < hc; s++) a = vaddq_f32(a, vdivq_f32(vld1q_f32(xh + (size_t)s * E + e0 + e), vaddq_f32(one, vexpq(vnegq_f32(vld1q_f32(&g[s][e]))))));
            vst1q_f32(mo + e0 + e, vmulq_f32(a, vsc)); } }
}
// mixed [T][ms] <- streams hc [T][hc][E]; Q.INJ [T][hc] <- scatter logits when the down matrix carries the inject rows
static void hc_mix(const float *hcs, const Mixer *m, int T, float *mixed, int ms) {
    HJ j = { hcs, m, T, m->bd.n_out, mixed, ms };
    if (T == 1) for (int i = 0; i < M.hc; i++) hcn_fn(&j, i); else par_apply((size_t)T * M.hc, &j, hcn_fn);
    par_apply((j.lo_n + HCD_R - 1) / HCD_R, &j, hcd_fn);
    for (int t = 0; t < T; t++) { float *lo = Q.LO + (size_t)t * j.lo_n; if (j.lo_n > Q.lr) memcpy(Q.INJ + (size_t)t * M.hc, lo + Q.lr, sizeof(float) * M.hc); silu_inplace(lo, Q.lr);
                                  if (Q.hcq & 2) q8_quant(&Q.LQ[t], lo); }
    par_apply(M.n_embd / HCU_E, &j, hcu_fn);
}
typedef struct { const float *out; } CJ;
static void hcc_fn(void *c, size_t ci) { // stream s of token t += block output * 2 sigmoid(inject)
    CJ *j = c; const int E = M.n_embd, t = (int)ci / M.hc, s = (int)ci % M.hc;
    float *h = Q.HC + ((size_t)t * M.hc + s) * E; const float *o = j->out + (size_t)t * E; const float32x4_t w = vdupq_n_f32(2.f / (1.f + expf(-Q.INJ[(size_t)t * M.hc + s])));
    for (int i = 0; i < E; i += 4) vst1q_f32(h + i, vfmaq_f32(vld1q_f32(h + i), vld1q_f32(o + i), w));
}
static void hc_combine(const float *out, int T) { CJ j = { out }; if (T == 1) for (int i = 0; i < M.hc; i++) hcc_fn(&j, i); else par_apply((size_t)T * M.hc, &j, hcc_fn); }
static void deq_q5_0(const uint8_t *row, float *y, int n);
static int g_q4dbg = -1;
typedef struct { const Q4L *X; int pos0; } PJ;
static void ple_fn(void *c, size_t t) { // per token: gate per stream, gated value, grouped norm, dilated causal conv, add to the streams
    PJ *j = c; const Q4L *X = j->X; const int E = M.n_embd, hc = M.hc, HE = hc * E, K = Q.ple_k, dil = Q.ple_ng, hist = Q.ple_hist, pos = j->pos0 + (int)t;
    const float *key = Q.KEYB + t * (size_t)HE, *val = Q.VALB + t * (size_t)E; float *h = Q.HC + t * (size_t)HE;
    const float vr = rms_inv(val, E, 0.f); (void)vr;
    for (int s = 0; s < hc; s++) {
        const float *ks = key + (size_t)s * E; float *hs = h + (size_t)s * E; const float *nk = X->pnk + (size_t)s * E, *nq = X->pnq + (size_t)s * E, *nc = X->pnc + (size_t)s * E;
        const float kr = rms_inv(ks, E, M.eps), qr = rms_inv(hs, E, M.eps);
        double d = 0; for (int e = 0; e < E; e++) d += (double)(ks[e] * kr * nk[e]) * (double)(hs[e] * qr * nq[e]);
        float sd = (float)d / sqrtf((float)E), mag = sqrtf(fmaxf(fabsf(sd), 1e-6f)), gate = sigm(sd > 0 ? mag : sd < 0 ? -mag : 0.f);
        if (g_q4dbg > 0) fprintf(stderr, "DBG ple_gate t%d s%d = %.4f\n", (int)t, s, gate);
        float ss = 0; for (int e = 0; e < E; e++) { float g = val[e] * gate; ss += g * g; }
        const float gr = 1.f / sqrtf(ss / E + M.eps);
        float *ring = Q.PH; // [hist][HE], slot (p % hist) holds the normalized input of position p
        float *cur = ring + (size_t)(pos % hist) * HE + (size_t)s * E; // still x[pos - hist] until it is overwritten below
        for (int e = 0; e < E; e++) {
            const float g = val[e] * gate, x = g * gr * nc[e]; const float *w = X->pconv + ((size_t)s * E + e) * K;
            float a = w[K - 1] * x;
            for (int k = 0; k < K - 1; k++) { int back = (K - 1 - k) * dil; a += w[k] * ring[(size_t)((pos - back + hist) % hist) * HE + (size_t)s * E + e]; }
            cur[e] = x; hs[e] += g + a / (1.f + expf(-a));
        }
    }
}
static void q4_ple(const Q4L *X, const int *tok, int T, int pos0) {
    const int nh = Q.ple_heads, D = Q.ple_dim, ng = Q.ple_ng; static uint64_t rows[BMAX * 32];
    for (int t = 0; t < T; t++) {
        int64_t ctx[8]; ctx[0] = tok[t]; int cut = 0;
        for (int s = 1; s < ng; s++) { int p = pos0 + t - s; int64_t pt = cut || p < 0 ? -1 : Q.toks[p]; cut = cut || pt < 0 || pt == Q.ple_eos; ctx[s] = cut ? Q.ple_eos : pt; }
        for (int n = 2; n <= ng; n++) {
            uint64_t mixed = (uint64_t)ctx[0] * Q.mult[0]; for (int i = 1; i < n; i++) mixed ^= (uint64_t)ctx[i] * Q.mult[i];
            for (int g = 0; g < Q.ple_per; g++) { int h = (n - 2) * Q.ple_per + g; rows[t * nh + h] = mixed % Q.vsz[h] + Q.off[h]; }
        }
    }
    for (int i = 0; i < T * nh; i++) willneed(Q.ple + rows[i] * Q.ple_rb, Q.ple_rb); // the kernel reads the 16 KB pages in parallel
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < nh; h++) deq_row(Q.ple_type, Q.ple + rows[t * nh + h] * Q.ple_rb, Q.EMB + ((size_t)t * nh + h) * D, D);
        q8_quant(&Q.PQ[t], Q.EMB + (size_t)t * nh * D);
    }
    matmul2(&X->pkey, Q.KEYB, M.hc * M.n_embd, &X->pval, Q.VALB, M.n_embd, T, Q.PQ);
    PJ j = { X, pos0 };
    if (T >= Q.ple_ng) for (int t = 0; t < T; t++) ple_fn(&j, t); // the conv reads positions written by earlier tokens of the batch: keep it serial
    else for (int t = 0; t < T; t++) ple_fn(&j, t);
}
static double q4t[6]; // profile: ple, mix, lin, full attn, combine, head
static void q4_dbg(const char *name, int l, const float *x, size_t n) { double s = 0; for (size_t i = 0; i < n; i++) s += x[i]; fprintf(stderr, "DBG %s-%d sum = %f\n", name, l, s); }
// Sparse attention (QSA): a token attends to the idx_topk / kpool best blocks of kpool earlier cells plus the unfinished tail block.
// A block is scored by one pooled key (mean of its raw indexer keys, normed, rotated to its first member) against 4 query heads:
// score = sum_h relu(q_h . k) / sqrt(D). While every block fits the budget (n <= idx_topk + kpool - 1 cells) this is plain dense attention.
typedef struct { const Q4L *X; int T, need_q; float *kraw; } IJ;
#define IDX_R 16
static void idx_fn(void *c, size_t ci) { // rows of k_proj (first) and q_proj for every token
    IJ *j = c; const int E = M.n_embd, D = Q.idx_d, r0 = (int)ci * IDX_R;
    for (int r = r0; r < r0 + IDX_R; r++) for (int t = 0; t < j->T; t++) {
        if (r < D) j->kraw[(size_t)t * D + r] = dot_bf16(j->X->ikp.p + (size_t)r * E, XN + (size_t)t * E, E);
        else if (j->need_q) Q.IQ[(size_t)t * Q.idx_h * D + (r - D)] = dot_bf16(j->X->iqp.p + (size_t)(r - D) * E, XN + (size_t)t * E, E); }
}
static int q4_qsa(const Layer *L, const Q4L *X, int T, int pos0) { // returns 1 when at least one token of the batch needs a selection
    const int D = Q.idx_d, kp = Q.kpool, ntop = Q.idx_topk / kp, np_max = M.ctx / kp + 1;
    float *kr = Q.IKR + ((size_t)L->kvl * M.ctx + pos0) * D, *kpl = Q.IKP + (size_t)L->kvl * np_max * D;
    const int need_q = (pos0 + T) / kp > ntop;
    IJ j = { X, T, need_q, kr }; par_apply((D + (need_q ? Q.idx_h * D : 0)) / IDX_R, &j, idx_fn);
    for (int i = pos0 / kp; i * kp + kp <= pos0 + T; i++) { // blocks completed by this batch
        if (i * kp + kp - 1 < pos0) continue;
        const float *m = Q.IKR + ((size_t)L->kvl * M.ctx + (size_t)i * kp) * D; float *o = kpl + (size_t)i * D;
        for (int d = 0; d < D; d++) { float a = 0; for (int k = 0; k < kp; k++) a += m[(size_t)k * D + d]; o[d] = a / kp; }
        rmsnorm(o, o, X->ikn, D, M.eps); rope_s(o, i * kp);
    }
    if (!need_q) return 0;
    const float sc = 1.f / sqrtf((float)D); float *s = Q.ISC, *tmp = Q.ISC + np_max;
    for (int t = 0; t < T; t++) { const int pos = pos0 + t, nv = (pos + 1) / kp; Q.selp[t] = NULL; Q.seln[t] = 0;
        if (nv <= ntop) continue;
        float *q = Q.IQ + (size_t)t * Q.idx_h * D;
        for (int h = 0; h < Q.idx_h; h++) { rmsnorm(q + h * D, q + h * D, X->iqn, D, M.eps); rope_s(q + h * D, pos); }
        for (int i = 0; i < nv; i++) { float a = 0; for (int h = 0; h < Q.idx_h; h++) { float d = dot_f32(q + h * D, kpl + (size_t)i * D, D); if (d > 0) a += d; } s[i] = a * sc; }
        memcpy(tmp, s, sizeof(float) * nv); int lo = 0, hi = nv - 1; const int kth = nv - ntop; // quickselect: tmp[kth] = smallest kept score
        while (lo < hi) { float pv = tmp[(lo + hi) / 2]; int a = lo, b = hi;
            while (a <= b) { while (tmp[a] < pv) a++; while (tmp[b] > pv) b--; if (a <= b) { float x = tmp[a]; tmp[a] = tmp[b]; tmp[b] = x; a++; b--; } }
            if (kth <= b) hi = b; else if (kth >= a) lo = a; else break; }
        const float thr = tmp[kth]; int n = 0, *sl = Q.sel[t], nb = 0;
        for (int i = 0; i < nv && nb < ntop; i++) if (s[i] > thr) { for (int k = 0; k < kp; k++) sl[n++] = i * kp + k; nb++; }
        for (int i = 0; i < nv && nb < ntop; i++) if (s[i] == thr) { for (int k = 0; k < kp; k++) sl[n++] = i * kp + k; nb++; } // ties: earliest blocks
        for (int c2 = nv * kp; c2 <= pos; c2++) sl[n++] = c2;
        Q.selp[t] = sl; Q.seln[t] = n;
        { static int dq = -1; if (dq < 0) dq = getenv("SSDMOE_QSADBG") != NULL; if (dq) { long si = 0; for (int k = 0; k < ntop * kp; k += kp) si += sl[k] / kp; fprintf(stderr, "QSA %d %d %ld\n", (int)(L - M.L), pos, si); } }
    }
    return 1;
}
static void forward_q4(const int *tok, int T, int want_logits) {
    if (g_q4dbg < 0) g_q4dbg = getenv("SSDMOE_DBG") != NULL;
    const int E = M.n_embd, hc = M.hc, HE = hc * E; int pos0 = n_past;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        Q.toks[pos0 + t] = tok[t];
        float *h = Q.HC + (size_t)t * HE;
        if (g_embd_in) memcpy(h, g_embd_in + (size_t)t * E, sizeof(float) * E); else deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, h, E);
        if (!g_pos_set) g_p3[pos0 + t][0] = g_p3[pos0 + t][1] = g_p3[pos0 + t][2] = g_npos + t;
        for (int s = 1; s < hc; s++) memcpy(h + (size_t)s * E, h, sizeof(float) * E);
    }
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; const Q4L *X = &Q4[l]; double ta = now_s();
        double p0 = now_s();
        if (X->ple) { q4_ple(X, tok, T, pos0); if (g_q4dbg) q4_dbg("ple_out", l, Q.HC, (size_t)T * HE); }
        double p1 = now_s(); q4t[0] += p1 - p0;
        hc_mix(Q.HC, &X->a, T, XN, E);
        double p2 = now_s(); q4t[1] += p2 - p1;
        if (g_q4dbg) { q4_dbg("hc_mixed_a", l, XN, (size_t)T * E); q4_dbg("hc_inject_a", l, Q.INJ, (size_t)T * hc); }
        for (int t = 0; t < T; t++) q8_quant(&XQ[t], XN + (size_t)t * E);
        if (L->lin) lin_attn(L, T);
        else {
            matmul3(&L->q, QKV, 2 * M.qdim, &L->k, KB, M.kvdim, &L->v, VB, M.kvdim, T, XQ);
            for (int t = 0; t < T; t++) for (int h = 0; h < M.n_head; h++) {
                memcpy(QB + (size_t)t * M.qdim + h * M.hd, QKV + (size_t)t * 2 * M.qdim + h * 2 * M.hd, sizeof(float) * M.hd);
                memcpy(GTB + (size_t)t * M.qdim + h * M.hd, QKV + (size_t)t * 2 * M.qdim + h * 2 * M.hd + M.hd, sizeof(float) * M.hd);
            }
            for (int t = 0; t < T; t++) {
                for (int h = 0; h < M.n_head; h++) { float *q = QB + (size_t)t * M.qdim + h * M.hd; rmsnorm(q, q, L->q_norm, M.hd, M.eps); rope_s(q, pos0 + t); }
                for (int h = 0; h < M.n_kv; h++) { float *k = KB + (size_t)t * M.kvdim + h * M.hd; rmsnorm(k, k, L->k_norm, M.hd, M.eps); rope_s(k, pos0 + t); }
                __fp16 *kc = KC + ((size_t)L->kvl * M.ctx + pos0 + t) * M.kvdim, *vc = VC + ((size_t)L->kvl * M.ctx + pos0 + t) * M.kvdim;
                for (int i = 0; i < M.kvdim; i++) { kc[i] = (__fp16)KB[(size_t)t * M.kvdim + i]; vc[i] = (__fp16)VB[(size_t)t * M.kvdim + i]; }
            }
            g_asel = Q.qsa && X->ratio > 1 && q4_qsa(L, X, T, pos0) ? Q.selp : NULL; g_aseln = Q.seln;
            attention(L->kvl, T, pos0); g_asel = NULL;
            for (size_t i = 0; i < (size_t)T * M.qdim; i++) AT[i] *= sigm(GTB[i]);
            for (int t = 0; t < T; t++) q8_quant(&AQ[t], AT + (size_t)t * M.qdim);
            matmul(&L->o, T, AQ, TMP, E);
        }
        if (g_q4dbg) q4_dbg(L->lin ? "linear_attn_out" : "attn_output", l, TMP, (size_t)T * E);
        double p3 = now_s(); q4t[L->lin ? 2 : 3] += p3 - p2;
        hc_combine(TMP, T);
        double p4 = now_s(); q4t[4] += p4 - p3;
        hc_mix(Q.HC, &X->f, T, XN, E);
        q4t[1] += now_s() - p4;
        if (g_q4dbg) q4_dbg("hc_mixed_f", l, XN, (size_t)T * E);
        for (int t = 0; t < T; t++) q8_quant(&XQ[t], XN + (size_t)t * E);
        double tm = now_s(); ST.t_attn += tm - ta;
        if (g_prefetch && T == 1 && l + 1 < M.n_layer) { // read the next layer's experts while this layer's MoE computes
            // pf-mode 1: the next layer's own mixer on the streams as they are now (measured: 4.6 of its first 6 guesses are in the true top-6);
            // pf-mode 3: the next router on this layer's mixed input (free, 3.8 of 6)
            int gid[16]; float gw[16]; static float *gx; if (!gx) gx = xmalloc(sizeof(float) * E);
            if (g_pf_mode == 3) route(&M.L[l + 1], XN, gid, gw);
            else { float inj[8]; memcpy(inj, Q.INJ, sizeof(float) * hc); hc_mix(Q.HC, &Q4[l + 1].f, 1, gx, E); memcpy(Q.INJ, inj, sizeof(float) * hc);
                   route(&M.L[l + 1], gx, gid, gw); }
            int n = g_pf_n > 0 ? g_pf_n : (g_drop_rank > 0 && g_drop_rank < M.n_used ? g_drop_rank : M.n_used); if (n > M.n_used) n = M.n_used;
            for (int k = 0; k < n; k++) prefetch2((l + 1) * M.n_exp + gid[k], 0);
            double tg = now_s(); ST.t_route += tg - tm; tm = tg;
        }
        moe_layer(l, T);
        if (!(T == 1 && M.n_used <= 16 && M.sh_ff % CHR == 0)) shared_expert(L, T);
        if (g_q4dbg) q4_dbg("ffn_out", l, MOE, (size_t)T * E);
        double p5 = now_s(); hc_combine(MOE, T); q4t[4] += now_s() - p5;
        if (g_q4dbg) q4_dbg("l_last", l, Q.HC, (size_t)T * HE);
        ST.t_moe += now_s() - tm;
    }
    n_past += T; if (!g_pos_set) g_npos += T; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
    if (getenv("SSDMOE_PROF") && T == 1 && g_tok_no % 100 == 0) fprintf(stderr, "PROF tok %d: ple %.2f mix %.2f lin %.2f fattn %.2f combine %.2f head %.2f s\n", g_tok_no, q4t[0], q4t[1], q4t[2], q4t[3], q4t[4], q4t[5]);
    if (getenv("SSDMOE_PROF") && T == 1 && g_tok_no % 100 == 0) fprintf(stderr, "PROFLIN qkvz %.2f delta %.2f sout %.2f\n", g_lt[0], g_lt[1], g_lt[2]);
    if (want_logits) { double to = now_s();
        hc_mix(Q.HC + (size_t)(T - 1) * HE, &Q.head, 1, XN, E); q4t[5] += now_s() - to;
        q8_quant(&XQ[0], XN);
        out_logits(); ST.t_out += now_s() - to;
    }
}
static void forward(const int *tok, int T, int want_logits) {
    if (M.hc) { forward_q4(tok, T, want_logits); return; }
    if (M.arch == 2) { forward_gemma(tok, T, want_logits); return; }
    if (M.arch == 3) { forward_oss(tok, T, want_logits); return; }
    if (M.arch == 4) { forward_ling(tok, T, want_logits); return; }
    if (M.arch == 5) { forward_kimi(tok, T, want_logits); return; }
    if (M.arch == 6) { forward_ink(tok, T, want_logits); return; }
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
    n_past += T; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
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
    n_past += T; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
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
    n_past += T; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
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
    n_past += T; if (n_past > g_hi_past) g_hi_past = n_past; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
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
    n_past += T; if (n_past > g_hi_past) g_hi_past = n_past; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
    if (want_logits) { double to = now_s();
        rmsnorm(XN, H + (size_t)(T - 1) * E, M.out_norm, E, M.eps);
        q8_quant(&XQ[0], XN);
        matmul(&M.out, 1, XQ, LOGITS, M.vocab);
        if (M.softcap > 0) for (int i = 0; i < M.vocab; i++) LOGITS[i] = M.softcap * tanhf(LOGITS[i] / M.softcap);
        ST.t_out += now_s() - to;
    }
}

// ---------------------------------------------------------------- inkling2_loop (arch 6), 2026-11-28
// Port of llama.cpp src/models/inkling2.cpp + inkling2-loop.cpp (Thinking Machines Inkling 2 Mini).
// No RoPE: a learned relative-position bias per head + attention sinks; short causal convs on K/V/attn-out/ffn-out;
// block attention residuals ("mix" over earlier block states); middle layers [ls, le) run np times, passes > 0 get
// cross-pass "messages" through low-rank gain/forget controllers. Experts: fused gate_up, sigmoid router + bias, SITU.
typedef struct {
    W gate, rel;
    const float *sinkp, *qclip, *relclip, *relb, *kconv, *vconv, *aconv, *fconv, *kcp, *vcp;
    const float *an, *qn, *kn, *vn, *arq, *frq; int narq, swa, nh, nkv;
    const float *msgq, *cdown[4], *cgain[4], *cforget[4]; // loop core layers only
} InkL;
static InkL *IK;
static struct {
    int ls, le, np, rank, nv, bsz, nrel, rext, conv; float qkclip, relclipv, lsalpha, lsfloor, sbeta, slbeta;
    const float *tokn, *orq; int vl[160], vp[160], vkv[160];
    // work buffers
    float *in3, *mixb, *gb, *rb, *sk, *dk, *dv, *tau, *aout, *ffi, *cur, *pre, *msg, *ext;
    float *blk[12]; int nblk;            // normalized block states [BMAX*E] each
    float *bank[12]; int nbank; float *bank_out; // previous pass (normalized)
    float *convs; size_t conv_per;       // conv history per visit: 3 rows x (2 kvd + 2 E)
    Q8 IQ1[BMAX], IQ2[BMAX];
} KI;
static float *g_ink_curn; // normalized cur per token [T*E]
static int g_ink_pf = 0; // --ink-prefetch: off by default (measured 11-28: the extra reads slowed attention/out more than they saved)
static float g_ink_fx[8192]; // ffn input of token 0 before ffn_norm (prefetch guess)
static float *ink_f32(const char *name, size_t *n_out) { // any small tensor -> F32 copy (F32 / F16 / BF16 / quantized rows)
    Tensor *t = tensor(name); uint64_t n = 1; for (int d = 0; d < t->nd; d++) n *= t->ne[d];
    const uint8_t *p = g_map + g_data + t->off; float *y = xmalloc(n * sizeof(float));
    if (t->type == T_F32) memcpy(y, p, n * 4);
    else if (t->type == T_F16) for (uint64_t i = 0; i < n; i++) y[i] = h2f(p + 2 * i);
    else if (t->type == T_BF16) for (uint64_t i = 0; i < n; i++) { uint32_t b = (uint32_t)(p[2 * i] | (p[2 * i + 1] << 8)) << 16; memcpy(y + i, &b, 4); }
    else { uint64_t rows = n / t->ne[0]; size_t rb = row_bytes(t->type, t->ne[0]); for (uint64_t r = 0; r < rows; r++) deq_row(t->type, p + r * rb, y + r * t->ne[0], (int)t->ne[0]); }
    M.dense_bytes += tensor_bytes(t);
    if (n_out) *n_out = n;
    return y;
}
static void model_load_ink(void) {
    M.arch = 6;
#define K(s) kv_get("inkling2_loop." s, 0)
    M.n_layer = (int)K("block_count"); M.n_embd = (int)K("embedding_length"); M.n_exp = (int)K("expert_count"); M.n_used = (int)K("expert_used_count");
    M.n_ff = (int)K("expert_feed_forward_length"); M.swa_win = (int)K("attention.sliding_window"); M.softcap = (float)K("final_logit_softcapping");
    M.hd = (int)K("attention.key_length"); M.eps = (float)kv_get("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    KI.ls = (int)K("loop.start"); KI.le = (int)K("loop.end"); KI.np = (int)K("loop.count"); KI.rank = (int)K("loop.gate_rank");
    KI.bsz = (int)K("attn_res.block_size"); KI.nrel = (int)K("attention.relative_length"); KI.rext = (int)K("attention.relative_extent");
    KI.conv = (int)K("shortconv.l_cache"); KI.qkclip = (float)K("attention.qk_clip"); KI.relclipv = (float)K("attention.relative_clip");
    KI.lsalpha = (float)K("attention.log_scale_alpha"); KI.lsfloor = (float)K("attention.log_scale_floor");
    KI.sbeta = (float)K("activation.situ_beta"); KI.slbeta = (float)K("activation.situ_linear_beta"); M.wscale = (float)kv_get("inkling2_loop.expert_weights_scale", 1);
    int vun = (int)K("vocab_size_unpadded");
    if (kv_get("inkling2_loop.loop.varying", 0)) die("inkling2_loop: varying loops are not supported");
#undef K
    if (!M.n_layer || !M.n_embd || !M.hd || !KI.np || KI.conv != 4 || KI.ls <= 0 || KI.le <= KI.ls || KI.le > M.n_layer || KI.ls % KI.bsz || KI.le % KI.bsz || KI.nrel != 16)
        die("inkling2_loop: unexpected hyper-parameters");
    M.n_egroup = 1; M.n_egroup_used = 1;
    M.embd = wload("token_embd.weight"); M.out = wload("output.weight"); M.vocab = vun ? vun : M.out.n_out;
    if (M.vocab > M.out.n_out) die("inkling2_loop: vocabulary");
    M.out.n_out = M.vocab; // padded rows of the head are never computed
    M.out_norm = fload("output_norm.weight"); KI.tokn = fload("token_embd_norm.weight"); KI.orq = fload("output_res_query.weight");
    M.L = calloc(M.n_layer, sizeof(Layer)); IK = calloc(M.n_layer, sizeof(InkL));
    char nm[128];
    for (int l = 0; l < M.n_layer; l++) {
        Layer *L = &M.L[l]; InkL *I = &IK[l];
#define N(s) (snprintf(nm, sizeof nm, "blk.%d." s, l), nm)
        L->q = wload(N("attn_q.weight")); L->k = wload(N("attn_k.weight")); L->v = wload(N("attn_v.weight")); L->o = wload(N("attn_output.weight"));
        I->gate = wload(N("attn_gate.weight")); I->rel = wload(N("attn_rel.weight"));
        I->nh = (int)tensor(N("attn_q_clip.weight"))->ne[1]; I->nkv = L->k.n_out / M.hd;
        if (L->q.n_out != I->nh * M.hd || I->rel.n_out != I->nh * KI.nrel || I->nh % I->nkv) die("layer %d: attention shapes", l);
        I->sinkp = ink_f32(N("attn_sink_proj.weight"), NULL); I->qclip = ink_f32(N("attn_q_clip.weight"), NULL);
        I->relclip = ink_f32(N("attn_rel_clip.weight"), NULL);
        size_t nb; I->relb = ink_f32(N("attn_rel_bias.weight"), &nb); if (nb != (size_t)KI.nrel * KI.rext && nb != (size_t)KI.nrel * M.swa_win) die("layer %d: rel bias", l);
        I->kconv = ink_f32(N("attn_k_conv.weight"), NULL); I->vconv = ink_f32(N("attn_v_conv.weight"), NULL);
        I->aconv = ink_f32(N("attn_post_conv.weight"), NULL); I->fconv = ink_f32(N("ffn_post_conv.weight"), NULL);
        I->swa = tensor_opt(N("attn_norm.weight")) != NULL;
        if (I->swa) I->an = fload(N("attn_norm.weight"));
        else { I->qn = fload(N("attn_q_inp_norm.weight")); I->kn = fload(N("attn_k_inp_norm.weight")); I->vn = fload(N("attn_v_inp_norm.weight"));
               I->kcp = ink_f32(N("attn_k_conv_proj.weight"), NULL); I->vcp = ink_f32(N("attn_v_conv_proj.weight"), NULL); }
        if (l > 0) { Tensor *t = tensor(N("attn_res_query.weight")); I->narq = t->nd > 1 ? (int)t->ne[1] : 1; I->arq = fload(N("attn_res_query.weight"));
                     if (I->narq != (I->swa ? 1 : 3)) die("layer %d: attn_res_query", l); }
        I->frq = fload(N("ffn_res_query.weight"));
        L->ffn_norm = fload(N("ffn_norm.weight")); L->router = fload(N("ffn_gate_inp.weight"));
        L->eb = tensor_opt(N("exp_probs_b.bias")) ? fload(N("exp_probs_b.bias")) : NULL;
        L->gscale = tensor_opt(N("ffn_gate_up_exps.scale")) ? fload(N("ffn_gate_up_exps.scale")) : NULL;
        L->dscale = tensor_opt(N("ffn_down_exps.scale")) ? fload(N("ffn_down_exps.scale")) : NULL;
        if (l >= KI.ls && l < KI.le) {
            static const char *cn[4] = { "q", "k", "v", "ffn" };
            I->msgq = fload(N("loop_msg_query.weight"));
            for (int c = 0; c < 4; c++) {
                snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_down.weight", l, cn[c]); I->cdown[c] = ink_f32(nm, NULL);
                snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_gain.weight", l, cn[c]); I->cgain[c] = ink_f32(nm, NULL);
                snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_forget.weight", l, cn[c]); I->cforget[c] = ink_f32(nm, NULL);
            }
        }
        Tensor *gu = tensor(N("ffn_gate_up_exps.weight")), *d = tensor(N("ffn_down_exps.weight"));
#undef N
        if (gu->ne[0] != (uint64_t)M.n_embd || gu->ne[1] != (uint64_t)2 * M.n_ff || d->ne[0] != (uint64_t)M.n_ff || d->ne[1] != (uint64_t)M.n_embd)
            die("layer %d: unexpected expert shapes", l);
        L->gate_t = L->up_t = gu->type; L->down_t = d->type;
        L->gate_rb = L->up_rb = row_bytes(gu->type, gu->ne[0]); L->down_rb = row_bytes(d->type, d->ne[0]);
        L->gate_eb = L->gate_rb * gu->ne[1]; L->up_eb = 0; L->down_eb = L->down_rb * d->ne[1]; L->up_rel = L->gate_rb * M.n_ff;
        L->gate_off = L->up_off = g_data + gu->off; L->down_off = g_data + d->off;
    }
    // visit order: prelude, np passes of the core, coda; each visit has its own KV + conv state
    int v = 0;
    for (int l = 0; l < KI.ls; l++) { KI.vl[v] = l; KI.vp[v++] = 0; }
    for (int p = 0; p < KI.np; p++) for (int l = KI.ls; l < KI.le; l++) { KI.vl[v] = l; KI.vp[v++] = p; }
    for (int l = KI.le; l < M.n_layer; l++) { KI.vl[v] = l; KI.vp[v++] = 0; }
    KI.nv = v; if (v > 160) die("inkling2_loop: too many layer visits");
    for (int i = 0; i < v; i++) { if (IK[KI.vl[i]].swa) KI.vkv[i] = M.n_swa_l++; else KI.vkv[i] = M.n_full_l++; }
    M.n_head = IK[0].nh; M.n_kv = IK[0].nkv; M.qdim = M.n_head * M.hd; M.kvdim = M.n_kv * M.hd; M.kvd_swa = M.kvd_full = M.kvdim; M.n_rot = 0;
    for (int l = 0; l < M.n_layer; l++) if (IK[l].nh != M.n_head || IK[l].nkv != M.n_kv) die("inkling2_loop: per-layer head counts differ");
    if (M.n_embd % 64 || M.n_ff % 64 || M.n_embd % 256) die("dims must be multiples of 256/64");
    logi("inkling2_loop: %d layers, core [%d,%d) x%d -> %d visits (%d sliding, %d full), heads %d/%d, vocab %d",
         M.n_layer, KI.ls, KI.le, KI.np, KI.nv, M.n_swa_l, M.n_full_l, M.n_head, M.n_kv, M.vocab);
}
static void ink_alloc(int ctx) {
    const int E = M.n_embd, T = BMAX;
    (void)ctx;
    KI.in3 = xmalloc(sizeof(float) * 3 * T * E); KI.mixb = xmalloc(sizeof(float) * 4 * E);
    KI.gb = xmalloc(sizeof(float) * T * M.qdim); KI.rb = xmalloc(sizeof(float) * T * M.n_head * KI.nrel);
    KI.sk = xmalloc(sizeof(float) * T * M.n_head); KI.dk = xmalloc(sizeof(float) * T * 4 * M.n_kv); KI.dv = xmalloc(sizeof(float) * T * 4 * M.n_kv);
    KI.tau = xmalloc(sizeof(float) * T); KI.aout = xmalloc(sizeof(float) * T * E); KI.ffi = xmalloc(sizeof(float) * T * E);
    KI.cur = xmalloc(sizeof(float) * T * E); KI.pre = xmalloc(sizeof(float) * T * E); KI.msg = xmalloc(sizeof(float) * T * 4 * E);
    KI.ext = xmalloc(sizeof(float) * (T + 3) * (E > M.kvdim ? E : M.kvdim));
    g_ink_curn = xmalloc(sizeof(float) * T * E);
    for (int i = 0; i < 12; i++) KI.blk[i] = xmalloc(sizeof(float) * T * E);
    for (int i = 0; i < 12; i++) KI.bank[i] = xmalloc(sizeof(float) * T * E);
    KI.bank_out = xmalloc(sizeof(float) * T * E);
    KI.conv_per = (size_t)(KI.conv - 1) * (2 * M.kvdim + 2 * E);
    KI.convs = calloc((size_t)KI.nv * KI.conv_per, sizeof(float));
    for (int t = 0; t < T; t++) { q8_alloc(&KI.IQ1[t], E); q8_alloc(&KI.IQ2[t], E); }
    AT = xmalloc(sizeof(float) * T * M.qdim);
}
static void ink_reset(void) { memset(KI.convs, 0, sizeof(float) * KI.nv * KI.conv_per); }

// ---- small helpers
static inline void ink_rms(float *o, const float *x, const float *w, int n) { // rms norm, eps 1e-6, optional weight
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.f / sqrtf(ss / n + 1e-6f);
    if (w) for (int i = 0; i < n; i++) o[i] = x[i] * s * w[i]; else for (int i = 0; i < n; i++) o[i] = x[i] * s;
}
static inline void ink_clip(float *x, const float *scale, int n, float thr) { // x*scale, then L2 norm capped at thr
    if (scale) for (int i = 0; i < n; i++) x[i] *= scale[i];
    float ss = 0; for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float nn = sqrtf(ss); float f = thr / (nn > thr ? nn : thr);
    for (int i = 0; i < n; i++) x[i] *= f;
}
// attention over depth for token t: states = normalized blocks + norm(cur); out_j = sum softmax(states.q_j / sqrt(E)) states
static void ink_mix(float *const *st, int ns, const float *curn, const float *qry, int nq, int t, float *out) {
    const int E = M.n_embd; const float isq = 1.f / sqrtf((float)E);
    for (int j = 0; j < nq; j++) {
        const float *q = qry + (size_t)j * E; float sc[16], mx = -INFINITY, sum = 0;
        for (int s = 0; s <= ns; s++) { const float *x = s < ns ? st[s] + (size_t)t * E : curn; sc[s] = dot_f32(x, q, E) * isq; if (sc[s] > mx) mx = sc[s]; }
        for (int s = 0; s <= ns; s++) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
        float *o = out + (size_t)j * E; memset(o, 0, sizeof(float) * E);
        for (int s = 0; s <= ns; s++) { const float *x = s < ns ? st[s] + (size_t)t * E : curn; float p = sc[s] / sum; for (int i = 0; i < E; i++) o[i] += p * x[i]; }
    }
}
// controller: x' = x - tanh(F g) * x + tanh(G g) * m,  g = D [norm(x); norm(m)]
static void ink_control(float *x, const float *m, const InkL *I, int c) {
    const int E = M.n_embd, R = KI.rank; float cat[8192], g[256], gain, fg;
    ink_rms(cat, x, NULL, E); ink_rms(cat + E, m, NULL, E);
    for (int r = 0; r < R; r++) g[r] = dot_f32(I->cdown[c] + (size_t)r * 2 * E, cat, 2 * E);
    for (int i = 0; i < E; i++) {
        gain = tanhf(dot_f32(I->cgain[c] + (size_t)i * R, g, R)); fg = tanhf(dot_f32(I->cforget[c] + (size_t)i * R, g, R));
        x[i] = x[i] - fg * x[i] + gain * m[i];
    }
}
typedef struct { const InkL *I; int ctrl, vis, swa, has_msg; const float *curn_all; } PreJob;
static void ink_pre_fn(void *c, size_t t) { // per token: residual mix, messages, controllers, input norms -> KI.in3
    PreJob *j = c; const InkL *I = j->I; const int E = M.n_embd; float *in = KI.in3 + (size_t)t * 3 * E;
    const float *cur = KI.cur + (size_t)t * E; const float *curn = g_ink_curn + (size_t)t * E;
    if (I->arq) {
        float mx[8192];
        ink_mix(KI.blk, KI.nblk, curn, I->arq, I->narq, (int)t, mx);
        for (int k = 0; k < 3; k++) memcpy(in + k * E, mx + (size_t)(j->swa ? 0 : k) * E, sizeof(float) * E);
    } else for (int k = 0; k < 3; k++) memcpy(in + k * E, cur, sizeof(float) * E);
    if (j->has_msg && j->ctrl == 1) {
        const float *ms = KI.msg + (size_t)t * 4 * E;
        for (int k = 0; k < 3; k++) ink_control(in + k * E, ms + (size_t)k * E, I, k);
    }
    if (j->ctrl == 2) return; // phase 1 only (controllers + norms run as separate jobs)
    if (j->swa && j->has_msg) for (int k = 0; k < 3; k++) ink_rms(in + k * E, in + k * E, I->an, E);
    else if (j->swa) { ink_rms(in, in, I->an, E); memcpy(in + E, in, sizeof(float) * E); memcpy(in + 2 * E, in, sizeof(float) * E); }
    else { ink_rms(in, in, I->qn, E); ink_rms(in + E, in + E, I->kn, E); ink_rms(in + 2 * E, in + 2 * E, I->vn, E); }
}
static void ink_ctrl_fn(void *c, size_t ji) { // one (token, controller q/k/v)
    PreJob *j = c; const int E = M.n_embd, t = (int)(ji / 3), k = (int)(ji % 3);
    ink_control(KI.in3 + (size_t)t * 3 * E + (size_t)k * E, KI.msg + (size_t)t * 4 * E + (size_t)k * E, j->I, k);
}
static void ink_norm_fn(void *c, size_t t) {
    PreJob *j = c; const InkL *I = j->I; const int E = M.n_embd; float *in = KI.in3 + (size_t)t * 3 * E;
    if (j->swa) for (int k = 0; k < 3; k++) ink_rms(in + k * E, in + k * E, I->an, E);
    else { ink_rms(in, in, I->qn, E); ink_rms(in + E, in + E, I->kn, E); ink_rms(in + 2 * E, in + 2 * E, I->vn, E); }
}
typedef struct { const float *x; int xs; const float *w; int n_in, n_out; float *o; int os; int T; } F32MV;
static void f32mv_fn(void *c, size_t ci) { F32MV *j = c; int t = (int)(ci % j->T), r0 = (int)(ci / j->T) * 8, r1 = r0 + 8 < j->n_out ? r0 + 8 : j->n_out;
    for (int r = r0; r < r1; r++) j->o[(size_t)t * j->os + r] = dot_f32(j->w + (size_t)r * j->n_in, j->x + (size_t)t * j->xs, j->n_in); }
static void f32mv(const float *w, int n_in, int n_out, const float *x, int xs, float *o, int os, int T) {
    F32MV j = { x, xs, w, n_in, n_out, o, os, T }; par_apply((size_t)T * ((n_out + 7) / 8), &j, f32mv_fn);
}
// causal short conv over T tokens with history hist[3][C]; dyn (optional) = per-token taps [T][nh*4]; result -> out (+ residual, scaled)
static void ink_conv(const float *x, int xs, float *out, int os, int T, int C, const float *w, float *hist, const float *dyn, int nh) {
    const int K = KI.conv; float *ext = KI.ext;
    memcpy(ext, hist, sizeof(float) * (K - 1) * C);
    for (int t = 0; t < T; t++) memcpy(ext + (size_t)(K - 1 + t) * C, x + (size_t)t * xs, sizeof(float) * C);
    const float sc = 1.f / sqrtf((float)((dyn ? 2 : 1) * K + 1)); const int chh = dyn ? C / nh : C;
    for (int t = 0; t < T; t++) {
        float *o = out + (size_t)t * os; const float *cur = ext + (size_t)(K - 1 + t) * C;
        for (int ch = 0; ch < C; ch++) {
            float s = 0; for (int k = 0; k < K; k++) s += ext[(size_t)(t + k) * C + ch] * w[(size_t)ch * K + k];
            if (dyn) { const float *tp = dyn + (size_t)t * nh * K + (ch / chh) * K; for (int lag = 0; lag < K; lag++) s += tp[lag] * ext[(size_t)(K - 1 + t - lag) * C + ch]; }
            o[ch] = (cur[ch] + s) * sc;
        }
    }
    memcpy(hist, ext + (size_t)T * C, sizeof(float) * (K - 1) * C);
}
typedef struct { const InkL *I; int vis, T, pos0, swa; } IAJ;
static void ink_attn_fn(void *c, size_t ji) { // one (token, head): scores + rel bias + sink
    IAJ *j = c; const InkL *I = j->I; const int t = (int)(ji / M.n_head), h = (int)(ji % M.n_head), hd = M.hd, kvd = M.kvdim, nrel = KI.nrel;
    const int pos = j->pos0 + t, kvh = h / (M.n_head / M.n_kv);
    const int ext = j->swa ? M.swa_win : KI.rext;
    const float *q = QB + (size_t)t * M.qdim + h * hd, *r = KI.rb + ((size_t)t * M.n_head + h) * nrel;
    const int lo = j->swa ? (pos - M.swa_win + 1 > 0 ? pos - M.swa_win + 1 : 0) : 0;
    float sbuf[16384]; float *sc = sbuf; static __thread float *big; static __thread int bign;
    int n = pos - lo + 1; if (n > 16384) { if (bign < n) { free(big); big = xmalloc(sizeof(float) * n); bign = n; } sc = big; }
    const float ks = 1.f / sqrtf((float)hd); float mx = I->sinkp ? KI.sk[(size_t)t * M.n_head + h] : -INFINITY;
    const float sink = mx;
    for (int p = lo; p <= pos; p++) {
        const __fp16 *kr = j->swa ? KS + ((size_t)KI.vkv[j->vis] * M.ring + p % M.ring) * kvd + kvh * hd : KF + ((size_t)KI.vkv[j->vis] * M.ctx + p) * kvd + kvh * hd;
        float s = 0; for (int i = 0; i < hd; i++) s += q[i] * (float)kr[i];
        s *= ks; int d = pos - p;
        if (d < ext) { const float *rb = I->relb + (size_t)d * nrel; float b = 0; for (int i = 0; i < nrel; i++) b += rb[i] * r[i]; s += b; }
        sc[p - lo] = s; if (s > mx) mx = s;
    }
    float sum = expf(sink - mx); float acc[256] = {0};
    for (int p = lo; p <= pos; p++) {
        float e = expf(sc[p - lo] - mx); sum += e;
        const __fp16 *vr = j->swa ? VS + ((size_t)KI.vkv[j->vis] * M.ring + p % M.ring) * kvd + kvh * hd : VF + ((size_t)KI.vkv[j->vis] * M.ctx + p) * kvd + kvh * hd;
        for (int i = 0; i < hd; i++) acc[i] += e * (float)vr[i];
    }
    float *o = AT + (size_t)t * M.qdim + h * hd; for (int i = 0; i < hd; i++) o[i] = acc[i] / sum;
}
static void ink_push_block(const float *raw, int T) { // normalized copy of raw [T*E]
    const int E = M.n_embd; if (KI.nblk >= 12) die("inkling2_loop: too many blocks");
    float *b = KI.blk[KI.nblk++]; for (int t = 0; t < T; t++) ink_rms(b + (size_t)t * E, raw + (size_t)t * E, NULL, E);
}
static void ink_layer(int vis, int T, int pos0) {
    const int l = KI.vl[vis], pass = KI.vp[vis], ip = l, E = M.n_embd, kvd = M.kvdim; Layer *L = &M.L[l]; const InkL *I = &IK[l];
    const int has_msg = pass > 0, swa = I->swa; double ta = now_s();
    float *hist = KI.convs + (size_t)vis * KI.conv_per, *hk = hist, *hv = hk + 3 * kvd, *ha = hv + 3 * kvd, *hf = ha + 3 * E;
    for (int t = 0; t < T; t++) ink_rms(g_ink_curn + (size_t)t * E, KI.cur + (size_t)t * E, NULL, E);
    if (has_msg) for (int t = 0; t < T; t++) { // messages from the previous pass: mix(bank, bank_out, msg_query)
        ink_mix(KI.bank, KI.nbank, KI.bank_out + (size_t)t * E, I->msgq, 4, t, KI.msg + (size_t)t * 4 * E);
    }
    if (has_msg && T < 4) { // decode: the 3 controllers of each token run in parallel instead of one after another
        PreJob pj = { I, 2, vis, swa, has_msg, NULL }; par_apply(T, &pj, ink_pre_fn); // mixes only (ctrl==2: skip controllers, stop before norms)
        par_apply((size_t)T * 3, &pj, ink_ctrl_fn); par_apply(T, &pj, ink_norm_fn);
    } else { PreJob pj = { I, 1, vis, swa, has_msg, NULL }; par_apply(T, &pj, ink_pre_fn); }
    // projections: in0 -> q, rel, gate, sinks ; in1 -> k (+conv taps) ; in2 -> v (+conv taps)
    const int same = swa && !has_msg;
    for (int t = 0; t < T; t++) { const float *in = KI.in3 + (size_t)t * 3 * E; q8_quant(&XQ[t], in);
        if (!same) { q8_quant(&KI.IQ1[t], in + E); q8_quant(&KI.IQ2[t], in + 2 * E); } }
    matmul3(&L->q, QB, M.qdim, &I->rel, KI.rb, M.n_head * KI.nrel, &I->gate, KI.gb, M.qdim, T, XQ);
    if (same) matmul2(&L->k, KB, kvd, &L->v, VB, kvd, T, XQ);
    else { matmul(&L->k, T, KI.IQ1, KB, kvd); matmul(&L->v, T, KI.IQ2, VB, kvd); }
    f32mv(I->sinkp, E, M.n_head, KI.in3, 3 * E, KI.sk, M.n_head, T);
    if (!swa) { f32mv(I->kcp, E, 4 * M.n_kv, KI.in3 + E, 3 * E, KI.dk, 4 * M.n_kv, T); f32mv(I->vcp, E, 4 * M.n_kv, KI.in3 + 2 * E, 3 * E, KI.dv, 4 * M.n_kv, T); }
    // short convs on K and V (in place: conv reads its own copy)
    ink_conv(KB, kvd, KB, kvd, T, kvd, I->kconv, hk, swa ? NULL : KI.dk, M.n_kv);
    ink_conv(VB, kvd, VB, kvd, T, kvd, I->vconv, hv, swa ? NULL : KI.dv, M.n_kv);
    for (int t = 0; t < T; t++) {
        const int pos = pos0 + t; const float tau = swa ? 1.f : 1.f + KI.lsalpha * logf(fmaxf(1.f, (pos + 1) / KI.lsfloor));
        for (int h = 0; h < M.n_head; h++) {
            float *q = QB + (size_t)t * M.qdim + h * M.hd; ink_clip(q, I->qclip + (size_t)h * M.hd, M.hd, KI.qkclip);
            float *r = KI.rb + ((size_t)t * M.n_head + h) * KI.nrel; ink_clip(r, I->relclip + (size_t)h * KI.nrel, KI.nrel, KI.relclipv);
            if (!swa) { for (int i = 0; i < M.hd; i++) q[i] *= tau; for (int i = 0; i < KI.nrel; i++) r[i] *= tau; }
        }
        for (int h = 0; h < M.n_kv; h++) {
            float *k = KB + (size_t)t * kvd + h * M.hd, *v = VB + (size_t)t * kvd + h * M.hd;
            ink_clip(k, NULL, M.hd, KI.qkclip); ink_rms(v, v, NULL, M.hd);
        }
        __fp16 *kc, *vc;
        if (swa) { size_t rr = ((size_t)KI.vkv[vis] * M.ring + pos % M.ring) * kvd; kc = KS + rr; vc = VS + rr; }
        else { size_t rr = ((size_t)KI.vkv[vis] * M.ctx + pos) * kvd; kc = KF + rr; vc = VF + rr; }
        for (int i = 0; i < kvd; i++) { kc[i] = (__fp16)KB[(size_t)t * kvd + i]; vc[i] = (__fp16)VB[(size_t)t * kvd + i]; }
    }
    IAJ aj = { I, vis, T, pos0, swa }; par_apply((size_t)T * M.n_head, &aj, ink_attn_fn);
    for (size_t i = 0; i < (size_t)T * M.qdim; i++) AT[i] *= sigm(KI.gb[i]);
    for (int t = 0; t < T; t++) { AQ[t].n = M.qdim; q8_quant(&AQ[t], AT + (size_t)t * M.qdim); }
    matmul(&L->o, T, AQ, TMP, E);
    ink_conv(TMP, E, KI.aout, E, T, E, I->aconv, ha, NULL, 1);
    // residual: the first layer of each block starts a new stream, the old one joins the blocks
    if (ip % KI.bsz == 0) { ink_push_block(KI.cur, T); memcpy(KI.cur, KI.aout, sizeof(float) * T * E); }
    else for (size_t i = 0; i < (size_t)T * E; i++) KI.cur[i] += KI.aout[i];
    memcpy(KI.ffi, KI.cur, sizeof(float) * T * E);
    // MoE input: mix(blocks, cur, ffn_res_query) (+ controller), ffn_norm
    for (int t = 0; t < T; t++) {
        float cn[8192], *x = XN + (size_t)t * E; ink_rms(cn, KI.cur + (size_t)t * E, NULL, E);
        ink_mix(KI.blk, KI.nblk, cn, I->frq, 1, t, x);
        if (has_msg) ink_control(x, KI.msg + (size_t)t * 4 * E + 3 * E, I, 3);
        if (t == 0) memcpy(g_ink_fx, x, sizeof(float) * E);
        ink_rms(x, x, L->ffn_norm, E); q8_quant(&XQ[t], x);
    }
    double tm = now_s(); ST.t_attn += tm - ta;
    if (g_ink_pf && g_prefetch && T == 1 && vis + 1 < KI.nv) { // next visit's router on this visit's ffn input (residual streams change slowly)
        int nl = KI.vl[vis + 1], ids[16]; float ws[16], xn[8192];
        ink_rms(xn, g_ink_fx, M.L[nl].ffn_norm, E); route(&M.L[nl], xn, ids, ws);
        int n = M.n_used; if (g_pf_n > 0 && n > g_pf_n) n = g_pf_n;
        for (int k = 0; k < n; k++) prefetch2(nl * M.n_exp + ids[k], 0);
    }
    moe_layer(l, T);
    ink_conv(MOE, E, TMP, E, T, E, I->fconv, hf, NULL, 1);
    for (size_t i = 0; i < (size_t)T * E; i++) KI.cur[i] = KI.ffi[i] + TMP[i];
    ST.t_moe += now_s() - tm;
}
static int g_lock_dense = -1; // --lock-dense 0|1 (default: on for inkling2): wire the per-token dense weights so a busy Mac cannot evict them
static void ink_lock_dense(void) {
    size_t tot = 0; int fail = 0;
#define LK(p, n) do { const void *pp_ = (p); size_t n_ = (n); if (pp_ && n_) { uintptr_t a_ = (uintptr_t)pp_ & ~(uintptr_t)16383; size_t l_ = ((uintptr_t)pp_ + n_) - a_; if (mlock((void *)a_, l_)) fail++; else tot += l_; } } while (0)
    LK(M.out.p, M.out.rowb * M.out.n_out);
    for (int l = 0; l < M.n_layer; l++) { const Layer *L = &M.L[l]; const InkL *I = &IK[l]; const W *ws[] = { &L->q, &L->k, &L->v, &L->o, &I->gate, &I->rel };
        for (int i = 0; i < 6; i++) LK(ws[i]->p, ws[i]->rowb * ws[i]->n_out);
        LK(L->router, (size_t)M.n_embd * M.n_exp * 4); }
#undef LK
    logi("inkling2: locked %.0f MB of dense weights in RAM%s", tot / 1048576.0, fail ? " (some ranges failed)" : "");
}
static void forward_ink(const int *tok, int T, int want_logits) {
    const int pos0 = n_past, E = M.n_embd;
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= M.vocab) die("token id %d out of range", tok[t]);
        float *h = KI.cur + (size_t)t * E;
        deq_row(M.embd.type, M.embd.p + (size_t)tok[t] * M.embd.rowb, h, E);
        ink_rms(h, h, KI.tokn, E);
    }
    KI.nblk = 0; KI.nbank = 0;
    int v = 0;
    for (; v < KI.ls; v++) ink_layer(v, T, pos0);
    const int nprel = KI.nblk; memcpy(KI.pre, KI.cur, sizeof(float) * T * E);
    for (int p = 0; p < KI.np; p++) {
        if (p > 0) { // bank = previous pass blocks after the first core block + its output
            KI.nbank = 0;
            for (int b = nprel + 1; b < KI.nblk; b++) { float *tmpp = KI.bank[KI.nbank]; KI.bank[KI.nbank] = KI.blk[b]; KI.blk[b] = tmpp; KI.nbank++; }
            for (int t = 0; t < T; t++) ink_rms(KI.bank_out + (size_t)t * E, KI.cur + (size_t)t * E, NULL, E);
            memcpy(KI.cur, KI.pre, sizeof(float) * T * E); KI.nblk = nprel;
        }
        for (int l = KI.ls; l < KI.le; l++, v++) ink_layer(v, T, pos0);
    }
    for (; v < KI.nv; v++) ink_layer(v, T, pos0);
    n_past += T; if (n_past > g_hi_past) g_hi_past = n_past; if (T == 1) { g_tok_no++; ab_tick(g_tok_no); }
    if (want_logits) { double to = now_s();
        float cn[8192]; const float *last = KI.cur + (size_t)(T - 1) * E; ink_rms(cn, last, NULL, E);
        ink_mix(KI.blk, KI.nblk, cn, KI.orq, 1, T - 1, XN);
        ink_rms(XN, XN, M.out_norm, E);
        q8_quant(&XQ[0], XN);
        out_logits();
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
static volatile double g_softshrink_t = -1e9; // v46: when soft_stop last dropped the cache to the floor
static void *swap_sampler(void *arg) { // v46: keeps the 10-minute swap history true while the engine is idle
    (void)arg; for (;;) { usleep((useconds_t)((g_swstep < 2.0 ? g_swstep : 2.0) * 1e6)); long long sw = swap_used_mb(); (void)swap_base_mb(sw, G.swap0_mb); }
    return NULL;
}
static volatile sig_atomic_t g_user_stop; // v50: defined below
static int soft_stop(char *why, size_t n) { // softer limits checked between tokens: stop cleanly before the guardian has to kill
    static int crit = 0;
    if (g_elastic && g_base_slots > 0) { // v39: swap filling up because of another program: drop the cache to the floor first, keep answering
        const int floor = g_base_slots / 3 > g_min_slots ? g_base_slots / 3 : g_min_slots;
        long long sw_now = swap_used_mb(), grow = sw_now - swap_base_mb(sw_now, G.swap0_mb);
        if (grow > G.max_swap_growth_mb * 0.6 && swap_recent_mb(sw_now) > 48 && g_active > floor) { cache_set_active(floor, "shrink (swap near the guard limit: cache to the floor, answer goes on)", avail_mb()); g_softshrink_t = now_s(); }
    }
    if (guard_violation(getpid(), &G, why, n, 0.8, &crit, 0)) return 1;
    if (pressure_level() >= 4) { // v50: pause (the memory thread gives the cache back meanwhile), go on when the Mac recovers; stop only if it does not
        const double t0 = now_s(); fprintf(stderr, "[ssdmoe] pause: memory pressure critical, waiting up to %d s\n", CRIT_PAUSE_S);
        while (pressure_level() >= 4 && !g_user_stop && now_s() - t0 < CRIT_PAUSE_S) usleep(200000);
        if (pressure_level() >= 4 && !g_user_stop) { snprintf(why, n, "memory pressure CRITICAL for %d s", CRIT_PAUSE_S); return 1; }
        fprintf(stderr, "[ssdmoe] pause over after %.1f s, the answer goes on\n", now_s() - t0);
    }
    return 0;
}
static void viz_tick(const char *phase, int ntok, double secs) { // per token / batch: cumulative stats + which experts sit in RAM now
    if (!g_viz) return;
    uint64_t lookups = ST.hits + ST.misses;
    long long fp = footprint_mb(getpid());
    if (g_purge > 0) { int nv = 0; pthread_mutex_lock(&cmu); for (int i = 0; i < nslots; i++) nv += slots[i].vol == 1 && slots[i].state == S_READY; pthread_mutex_unlock(&cmu);
                       fp += (long long)(((uint64_t)nv * slot_bytes) >> 20); } // macOS does not count discardable slots in the footprint; the page shows RAM really held
    fprintf(g_viz, "K %s %d %.3f %.0f %llu %llu %llu %llu %.3f %.3f %.3f %.3f %.3f %lld %lld %d\n", phase, ntok, secs, ST.bytes / 1048576.0,
            (unsigned long long)ST.hits, (unsigned long long)ST.misses, (unsigned long long)ST.pf_used, (unsigned long long)ST.pf_issued,
            ST.io_wait, ST.t_attn, ST.t_moe, ST.t_route, ST.t_out, fp, swap_used_mb(), pressure_level());
    (void)lookups;
    static unsigned char bits[65536]; int nk = M.n_layer * M.n_exp, nb = (nk + 7) / 8; memset(bits, 0, nb);
    pthread_mutex_lock(&cmu);
    for (int i = 0; i < nslots; i++) if (slots[i].state == S_READY) { int k = slots[i].key % nk; bits[k >> 3] |= 1 << (k & 7); }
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
    ab_report();
    printf("S %s tokens=%d secs=%.2f tok_s=%.3f read_MB=%.0f hit=%.1f%% pf_used=%llu/%llu io_wait=%.2fs attn=%.2fs moe=%.2fs(incl io) route=%.2fs out=%.2fs skipped=%llu footprint_MB=%lld swap_MB=%lld pressure=%d cache_slots=%d cache_changes=%d\n",
           tag, ntok, secs, ntok / (secs > 0 ? secs : 1), ST.bytes / 1048576.0, lookups ? 100.0 * ST.hits / lookups : 0,
           (unsigned long long)ST.pf_used, (unsigned long long)ST.pf_issued, ST.io_wait, ST.t_attn, ST.t_moe, ST.t_route, ST.t_out, (unsigned long long)g_skipped, footprint_mb(getpid()), swap_used_mb(), pressure_level(), g_active, g_cache_events);
    fflush(stdout);
}
static volatile sig_atomic_t g_user_stop; // SIGUSR1 from the live page: stop generating after the current token
static void on_usr1(int sig) { (void)sig; g_user_stop = 1; }
static void reset_stats(void) { memset(&ST, 0, sizeof ST); }

int main(int argc, char **argv) {
    setenv("SSDMOE_PFGPU", "1", 0); setenv("SSDMOE_PFDENSE", "1", 0); setenv("SSDMOE_SPLIT", "0,30", 0); // v51: GPU parts on by default
    const char *model = NULL, *vk_path = NULL; long long cache_req = 0; int ctx = 4096, test = 0;
    long long reserve_mb = 512, budget_mb = 0; // budget 0 = auto from physical RAM (set after arg parsing)
    G.max_swap_growth_mb = 1024; G.min_vm_free_mb = 8192; G.crit_ms = 30000; G.max_footprint_mb = 0;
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
        else if (!strcmp(argv[i], "--ink-prefetch")) g_ink_pf = 1;
        else if (!strcmp(argv[i], "--mirror") && i + 1 < argc) g_mirror = argv[++i];
        else if (!strcmp(argv[i], "--mirror-pct") && i + 1 < argc) g_mir_pct = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mirror-par") && i + 1 < argc) { g_mir_par = atoi(argv[++i]); if (g_mir_par < 1 || g_mir_par > 8) die("--mirror-par must be 1..8"); }
        else if (!strcmp(argv[i], "--lock-dense") && i + 1 < argc) g_lock_dense = atoi(argv[++i]);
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
        else if (!strcmp(argv[i], "--pool-mode") && i + 1 < argc) g_pool_mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lock-cache") && i + 1 < argc) g_lock_cache = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--thrash-pages") && i + 1 < argc) g_thrash_pages = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--careful") && i + 1 < argc) g_careful = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--purgeable") && i + 1 < argc) g_purge = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--purge-low") && i + 1 < argc) g_purge_low = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--purge-tol") && i + 1 < argc) g_purge_tol = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--purge-wait") && i + 1 < argc) g_purge_wait = atof(argv[++i]);
        else if (!strcmp(argv[i], "--yield") && i + 1 < argc) { g_yield = atoi(argv[++i]); g_yield_on = g_yield > 0; }
        else if (!strcmp(argv[i], "--yield-n") && i + 1 < argc) { g_yield_n = atoi(argv[++i]); if (g_yield_n < 1) g_yield_n = 1; }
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
    { const char *e = getenv("SSDMOE_SWSTEP"); if (e && atof(e) >= 0.2) g_swstep = atof(e); }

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
        "kimi-linear.attention.value_length_mla", "kimi-linear.leading_dense_block_count", "kimi-linear.expert_gating_func",
        "inkling2_loop.block_count", "inkling2_loop.embedding_length", "inkling2_loop.expert_count", "inkling2_loop.expert_used_count",
        "inkling2_loop.expert_feed_forward_length", "inkling2_loop.attention.sliding_window", "inkling2_loop.final_logit_softcapping",
        "inkling2_loop.attention.key_length", "inkling2_loop.attention.layer_norm_rms_epsilon", "inkling2_loop.loop.start", "inkling2_loop.loop.end",
        "inkling2_loop.loop.count", "inkling2_loop.loop.gate_rank", "inkling2_loop.loop.varying", "inkling2_loop.attn_res.block_size",
        "inkling2_loop.attention.relative_length", "inkling2_loop.attention.relative_extent", "inkling2_loop.shortconv.l_cache",
        "inkling2_loop.attention.qk_clip", "inkling2_loop.attention.relative_clip", "inkling2_loop.attention.log_scale_alpha",
        "inkling2_loop.attention.log_scale_floor", "inkling2_loop.activation.situ_beta", "inkling2_loop.activation.situ_linear_beta",
        "inkling2_loop.expert_weights_scale", "inkling2_loop.vocab_size_unpadded",
        "qwen4exp.block_count", "qwen4exp.nextn_predict_layers", "qwen4exp.embedding_length", "qwen4exp.attention.head_count", "qwen4exp.attention.head_count_kv",
        "qwen4exp.attention.key_length", "qwen4exp.expert_count", "qwen4exp.expert_used_count", "qwen4exp.expert_feed_forward_length",
        "qwen4exp.expert_shared_feed_forward_length", "qwen4exp.attention.layer_norm_rms_epsilon", "qwen4exp.rope.freq_base", "qwen4exp.rope.dimension_count",
        "qwen4exp.ssm.inner_size", "qwen4exp.ssm.state_size", "qwen4exp.ssm.group_count", "qwen4exp.ssm.time_step_rank", "qwen4exp.ssm.conv_kernel",
        "qwen4exp.full_attention_interval", "qwen4exp.hyper_connection.count", "qwen4exp.hyper_connection.low_rank", "qwen4exp.attention.indexer.head_count",
        "qwen4exp.attention.indexer.key_length", "qwen4exp.attention.indexer.top_k", "qwen4exp.ple.ngram_size", "qwen4exp.ple.heads_per_ngram",
        "qwen4exp.ple.conv_kernel", "qwen4exp.ple.eos_token_id", "qwen4exp.embedding_length_per_layer_input" };
    want_arr("qwen4exp.ple.layers"); want_arr("qwen4exp.ple.layer_multipliers"); want_arr("qwen4exp.ple.head_offsets"); want_arr("qwen4exp.ple.head_vocab_sizes");
    want_arr("qwen4exp.attention.compress_ratios"); want_arr("qwen4exp.rope.dimension_sections"); want("qwen4exp.ple.image_token_id");
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++) want(keys[i]);
    q51_init(); sgn_init(); ue4m3_init(); g_exact = getenv("SSDMOE_EXACT") != NULL;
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
    if (M.n_exp > 512 || M.n_used > 16 || M.n_embd > 8192) die("model outside the engine's fixed buffers: experts %d (max 512), used per token %d (max 16), width %d (max 8192)", M.n_exp, M.n_used, M.n_embd); // v46
    ed_init();
    if (g_nalt) { if (M.arch > 1) die("--alt-pack: only qwen3moe / qwen35moe"); alt_load(); }
    if (vk_path) { if (M.tied) die("--vocab-keep: tied embeddings are not supported"); vocab_trim(vk_path); }
    { const char *e = getenv("SSDMOE_AB"); if (e) { g_pstat = 1; if (!strcmp(e, "mode")) g_ab = 1; else if (!strcmp(e, "yield")) g_ab = 3; else if (!strncmp(e, "mir:", 4)) { g_ab = 4; ab_mir[0][0] = g_mir_pct; ab_mir[0][1] = g_mir_par; sscanf(e + 4, "%d:%d", &ab_mir[1][0], &ab_mir[1][1]); } else if (!strncmp(e, "act:", 4)) { g_ab = 2; g_act2 = atoi(e + 4); } } }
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
    long long work_mb = 200 + (long long)(M.ram_bytes >> 20) + (g_batch > 256 ? (long long)(g_batch - 256) * 340 / 1024 : 0); // v36: batch buffers above 256 tokens, ~0.33 MB per token (measured 60-195 MB at 1024)
    long long av = avail_mb();
    long long room = av - reserve_mb - dense_mb - kv_mb - work_mb;
    // v21 (2026-11-11): auto cap + budget scale with physical RAM. 8 GB Mac: cap 2300 / budget 3300 (measured, swap grew above);
    // 16 GB Mac mini M2 Pro: cap 36% = 5898 MB, budget 45% = 7372 MB -> Q3_K_M cache ~5.9 GB, leaves ~8 GB for macOS + a browser.
    long long phys_mb = 8192; { uint64_t ms = 0; size_t sz = sizeof ms; if (!sysctlbyname("hw.memsize", &ms, &sz, NULL, 0) && ms) phys_mb = (long long)(ms >> 20); }
    const long long base_cap = phys_mb > 9000 ? phys_mb * 36 / 100 : 2300; // the ceiling up to v36
    long long auto_cap = phys_mb > 9000 ? phys_mb * 45 / 100 : 2300; // v37: 16 GB Mac may use up to 7.4 GB when it is free; 50% (8.2 GB) pushed 175 MB to swap on Qwen4 (measured: +5% Qwen4, +21% Qwen3.8 on 2500-token code, swap flat)
    if (budget_mb <= 0) budget_mb = phys_mb > 9000 ? phys_mb * 55 / 100 : 3300;
    long long cache_mb = cache_req > 0 ? cache_req : auto_cap; // auto cap (see above)
    if (cache_mb > room) cache_mb = room;
    if (cache_req <= 0 && cache_mb > base_cap) { long long soft = room - 1024; if (soft < base_cap) soft = base_cap; if (cache_mb > soft) cache_mb = soft; } // v37: above the old ceiling keep 1 GB more free
    // dense pages must stay resident (otherwise every token re-reads them from SSD): keep cache + dense + kv inside a budget
    // measured on the 8 GB Mac: ~3.3 GB works (Qwen3: 2.3 GB cache, Qwen3.6 with 1.9 GB dense: ~1.1-1.3 GB cache)
    if (cache_req <= 0 && cache_mb > budget_mb - dense_mb - kv_mb) cache_mb = budget_mb - dense_mb - kv_mb;
    size_t one = 0; for (int l = 0; l < M.n_layer; l++) { size_t b = M.L[l].gate_eb + M.L[l].up_eb + M.L[l].down_eb; if (b > one) one = b; } // (split layers: an upper bound)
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
    { long long bc = base_cap, ob = phys_mb > 9000 ? phys_mb * 45 / 100 : 3300; if (bc > ob - dense_mb - kv_mb) bc = ob - dense_mb - kv_mb; g_base_slots = cache_req > 0 || bc <= 0 ? 0 : (int)((bc << 20) / (long long)one); }
    g_reserve_mb = reserve_mb; g_min_slots = (int)(((long long)min_cache << 20) / (long long)one); if (g_min_slots < 2 * M.n_used + 4) g_min_slots = 2 * M.n_used + 4;
    if (!G.max_footprint_mb) G.max_footprint_mb = cap_mb + kv_mb + work_mb + 400;
    if (pfg_env_mode() > 0 && M.arch == 1) G.max_footprint_mb += pfg_extra_mb(); // g3: GPU work buffers count in the footprint
    logi("guard: footprint<=%lld MB, swap growth: shrink cache at %lld MB, stop at %lld MB, swap-disk free>=%lld MB, critical pressure<=%d ms, log %s",
         G.max_footprint_mb, G.max_swap_growth_mb, swap_stop_mb(&G), G.min_vm_free_mb, G.crit_ms, G.log_path);

    // ---- guardian process (forked before any thread exists)
    pid_t parent = getpid(), gp = fork();
    if (gp < 0) die("fork failed");
    if (gp == 0) { guardian_main(parent); _exit(0); }

    gq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    cache_init(model, (size_t)cap_mb, (size_t)cache_mb);
    logi("expert cache: %d slots x %.2f MB%s (capacity %d slots = %lld MB, minimum %d)", g_active, slot_bytes / 1048576.0,
         g_elastic ? ", elastic" : "", nslots, cap_mb, g_min_slots);
    pfg_startup(); // g3
    if (g_elastic) { pthread_t mt; pthread_create(&mt, NULL, mem_thread, NULL); pthread_detach(mt); }
    { pthread_t st; pthread_create(&st, NULL, swap_sampler, NULL); pthread_detach(st); } // v46
    if (g_nalt) for (int l = 0; l < M.n_layer; l++) if (EDA[l].bytes > slot_bytes) die("--alt-pack: expert of layer %d (%zu bytes) is larger than a cache slot (%zu)", l, (size_t)EDA[l].bytes, slot_bytes); // v46
    prefetch_dense();
    if (M.arch == 6 && g_lock_dense != 0) ink_lock_dense();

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
    if (M.arch == 3 || M.arch == 6) {
        if (M.arch == 6) ink_alloc(ctx);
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
        if (M.hc) q4_alloc(ctx);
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
        if (line[0] == 'J' || line[0] == 'A') { // v42
            char *pth = line + 1; while (*pth == ' ') pth++; pth[strcspn(pth, "\r\n")] = 0;
            if (line[0] == 'A' && !strcmp(pth, "-")) { free(g_allow); g_allow = NULL; printf("OK\n"); continue; }
            FILE *f = fopen(pth, "rb"); if (!f) { printf("E cannot_open\n"); continue; }
            uint8_t *m = calloc(M.vocab, 1); int bad = 0;
            if (line[0] == 'J') { if (fread(m, 1, M.vocab, f) != (size_t)M.vocab) bad = 1; }
            else { int v; while (fscanf(f, "%d", &v) == 1) { if (v >= 0 && v < M.vocab) m[v] = 1; } }
            fclose(f);
            if (bad) { free(m); printf("E bad_file\n"); continue; }
            if (line[0] == 'J') { free(g_cls); g_cls = m; } else { free(g_allow); g_allow = m; }
            fprintf(stderr, "[ssdmoe] %s loaded: %s\n", line[0] == 'J' ? "join classes" : "allowed tokens", pth);
            printf("OK\n"); continue;
        }
        if (line[0] == 'V') { // v41: V 0 = all tokens, V 1 = --vocab-keep list again; send before P (the first answer token uses the logits of the last P)
            int on = atoi(line + 1) != 0; if (g_vk_n && on != g_vk_on) { g_vk_on = on; fprintf(stderr, "[ssdmoe] vocab filter %s\n", on ? "ON (kept list)" : "OFF (all tokens)"); }
            printf("OK\n"); continue;
        }
        if (line[0] == 'R') {
            n_past = 0; have_logits = 0; g_npos = 0;
            if (M.arch == 1) { memset(SSM_S, 0, sizeof(float) * M.n_lin * M.dt_rank * M.d_state * M.d_state); memset(CONV_S, 0, sizeof(float) * M.n_lin * (M.conv_k - 1) * M.conv_ch); }
            if (M.arch == 5) { memset(SSM_S, 0, sizeof(float) * g_ssm_floats); memset(CONV_S, 0, sizeof(float) * g_conv_floats); }
            if (M.arch == 6) ink_reset();
            if (M.hc) q4_reset();
            printf("OK\n"); continue;
        }
        if (line[0] == 'C' || line[0] == 'U') { // C: checkpoint conversation state in RAM, U: roll back to it (type-ahead prefill)
            static float *ck_log, *ck_ssm, *ck_conv; static int ck_past = -1, ck_have, ck_npos;
            size_t ns = st_ssm_n(), nc = st_conv_n();
            if (!ck_log) { ck_log = xmalloc(sizeof(float) * M.vocab); if (ns) ck_ssm = xmalloc(sizeof(float) * ns); if (nc) ck_conv = xmalloc(sizeof(float) * nc); }
            if (line[0] == 'C') {
                memcpy(ck_log, LOGITS, sizeof(float) * M.vocab); if (ns) memcpy(ck_ssm, SSM_S, sizeof(float) * ns); if (nc) memcpy(ck_conv, CONV_S, sizeof(float) * nc);
                if (M.hc && Q.PH) memcpy(Q.PHCK, Q.PH, sizeof(float) * Q.ple_hist * M.hc * M.n_embd);
                ck_past = n_past; ck_have = have_logits; ck_npos = g_npos; g_hi_past = n_past; printf("OK %d\n", n_past);
            } else if (ck_past < 0) printf("E no_checkpoint\n");
            else if (M.arch == 5) printf("E rollback not supported for kimi-linear\n");
            else if (M.arch == 6) printf("E rollback not supported for inkling2\n");
            else if (M.arch >= 2 && M.arch <= 3 && g_hi_past - ck_past > M.ring - M.swa_win) printf("E ring_overwritten\n"); // sliding-window rows already reused
            else { // KV rows past the checkpoint are simply overwritten by the next prefill
                memcpy(LOGITS, ck_log, sizeof(float) * M.vocab); if (ns) memcpy(SSM_S, ck_ssm, sizeof(float) * ns); if (nc) memcpy(CONV_S, ck_conv, sizeof(float) * nc);
                if (M.hc && Q.PH) memcpy(Q.PH, Q.PHCK, sizeof(float) * Q.ple_hist * M.hc * M.n_embd);
                n_past = ck_past; have_logits = ck_have; g_npos = ck_npos; printf("OK %d\n", n_past);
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
            if (M.arch >= 2 || M.hc) { printf("E state files are not supported for this model yet\n"); continue; }
            if (line[0] == 'W') r = st_save(path, have_logits, err, sizeof err, &mb);
            else r = st_load(path, &have_logits, err, sizeof err, &mb);
            if (r) printf("E %s\n", err); else printf("OK %d %.1f %.3f\n", n_past, mb, now_s() - t0);
            continue;
        }
        if (line[0] == 'I') { // v44: I path -> append the image embeddings of an .imb file (tools/vision/imgembd)
            char *pth = line + 1; while (*pth == ' ') pth++; pth[strcspn(pth, "\r\n")] = 0;
            if (!M.hc || g_img_tok < 0) { printf("E images are not supported for this model\n"); continue; }
            FILE *f = fopen(pth, "rb"); int hdr[4];
            if (!f) { printf("E cannot_open\n"); continue; }
            if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x31424d49 || hdr[1] < 1 || hdr[2] != M.n_embd || hdr[3] < 1) { fclose(f); printf("E bad_file\n"); continue; }
            const int n = hdr[1], E = M.n_embd;
            if (n_past + n >= ctx) { fclose(f); printf("E ctx_full\n"); continue; }
            int (*rp)[3] = malloc(sizeof(*rp) * n); float *em = malloc(sizeof(float) * (size_t)n * E);
            if (fread(rp, sizeof(*rp), n, f) != (size_t)n || fread(em, sizeof(float), (size_t)n * E, f) != (size_t)n * E) { fclose(f); free(rp); free(em); printf("E bad_file\n"); continue; }
            fclose(f);
            for (int k = 0; k < n; k++) { toks[k] = g_img_tok; for (int d = 0; d < 3; d++) g_p3[n_past + k][d] = g_npos + rp[k][d]; }
            reset_stats(); double t0 = now_s(); int stopped = 0; g_pos_set = 1;
            for (int i = 0; i < n; i += g_batch) {
                int T = n - i < g_batch ? n - i : g_batch;
                g_embd_in = em + (size_t)i * E; forward(toks + i, T, i + T == n); g_embd_in = NULL;
                if (n > g_batch) { printf("S progress %d/%d tokens %.0fs\n", i + T, n, now_s() - t0); fflush(stdout); }
                viz_tick("prefill", i + T, now_s() - t0);
                if (soft_stop(why, sizeof why)) { stopped = 1; break; }
            }
            g_pos_set = 0; free(rp); free(em);
            if (stopped) { have_logits = 0; printf("E guard %s\n", why); continue; } // (the context is unusable after this: reset)
            g_npos += hdr[3]; have_logits = 1;
            print_stats("prefill", n, now_s() - t0); pfg_report();
            printf("OK %d %d\n", n, hdr[3]);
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
            print_stats("prefill", n, now_s() - t0); pfg_report();
            printf("OK\n");
            continue;
        }
        if (line[0] == 'G') {
            int nmax = 256, top_k = 20; float temp = 0.7f, top_p = 0.8f; char eos[256] = "";
            sscanf(line + 1, "%d %f %d %f %255s", &nmax, &temp, &top_k, &top_p, eos);
            int eid[16], ne = 0; for (char *p = strtok(eos, ","); p && ne < 16; p = strtok(NULL, ",")) eid[ne++] = atoi(p);
            if (!have_logits) { printf("E no_context\n"); continue; }
            reset_stats(); double t0 = now_s(); int n = 0; const char *reason = "length"; g_user_stop = 0;
            int prev = -1;
            for (; n < nmax; n++) {
                if (g_cls && prev >= 0) { const int pf = g_cls[prev]; // v42: no Thai/Latin glued inside one word
                    if (pf & 10) for (int i = 0; i < M.vocab; i++) if (((pf & 8) && (g_cls[i] & 1)) || ((pf & 2) && (g_cls[i] & 4))) LOGITS[i] = -1e30f; }
                int id = sample(temp, top_k, top_p); prev = id;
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
