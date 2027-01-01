/*
 * Portable zero-dependency C99 DSP & branch-cached DX7 engine for synth-match.
 * Synthesis stays IEEE-754 float64 (<2e-8 parity vs NumPy/TS).
 * STFT/Mel loss uses 4-frame SoA float32 Radix-4/2 RFFT + minimax fast_logf (<1e-5 parity vs float64).
 */
#include <stddef.h>
#include <stdint.h>
#if defined(__wasm__)
#include <wasm_simd128.h>

extern unsigned char __heap_base;
static uint32_t WASM_HEAP_PTR = 0;

static void *w_memset(void *dst, int c, size_t n) {
    unsigned char *p = (unsigned char *)dst;
    for (size_t i = 0; i < n; i++) p[i] = (unsigned char)c;
    return dst;
}
static void *w_memcpy(void *dst, const void *src, size_t n) {
    unsigned char *d = (unsigned char *)dst;
    const unsigned char *s = (const unsigned char *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
    return dst;
}
#define memset w_memset
#define memcpy w_memcpy

void *wasm_alloc(size_t sz) {
    if (WASM_HEAP_PTR == 0) {
        WASM_HEAP_PTR = ((uint32_t)(uintptr_t)&__heap_base + 15U) & ~15U;
    }
    uint32_t aligned = ((uint32_t)sz + 15U) & ~15U;
    uint32_t ptr = WASM_HEAP_PTR;
    uint32_t next = ptr + aligned;
    uint32_t cur_bytes = (uint32_t)__builtin_wasm_memory_size(0) << 16;
    if (next > cur_bytes) {
        uint32_t need_pages = ((next - cur_bytes) + 65535U) >> 16;
        if (__builtin_wasm_memory_grow(0, (int)need_pages) < 0) return NULL;
    }
    WASM_HEAP_PTR = next;
    return (void *)(uintptr_t)ptr;
}
uint32_t wasm_heap_mark(void) {
    if (WASM_HEAP_PTR == 0) {
        WASM_HEAP_PTR = ((uint32_t)(uintptr_t)&__heap_base + 15U) & ~15U;
    }
    return WASM_HEAP_PTR;
}
void wasm_heap_restore(uint32_t mark) {
    if (mark >= ((uint32_t)(uintptr_t)&__heap_base)) WASM_HEAP_PTR = mark;
}
static inline void *malloc(size_t sz) { return wasm_alloc(sz); }
static inline void *calloc(size_t n, size_t sz) { size_t t = n * sz; void *p = wasm_alloc(t); memset(p, 0, t); return p; }
static inline void free(void *p) { (void)p; }

#define sqrt __builtin_sqrt
#define sqrtf __builtin_sqrtf
#define fabs __builtin_fabs
#define fabsf __builtin_fabsf
#define rint __builtin_rint
#define floor __builtin_floor
#define copysign __builtin_copysign

static inline long long llround(double x) {
    return x >= 0.0 ? (long long)floor(x + 0.5) : -(long long)floor(-x + 0.5);
}
static inline double w_exp2(double x) {
    if (x <= -1022.0) return 0.0;
    if (x >= 1023.0) x = 1023.0;
    double kf = rint(x);
    int k = (int)kf;
    double u = (x - kf) * 0.693147180559945309417232121458;
    double p = 1.0 + u * (1.0 + u * (0.5 + u * (0.16666666666666666 + u * (0.041666666666666664
        + u * (0.008333333333333333 + u * (0.001388888888888889 + u * (0.0001984126984126984 + u * 2.48015873015873e-5)))))));
    uint64_t scale_bits = (uint64_t)(k + 1023) << 52;
    double scale;
    memcpy(&scale, &scale_bits, 8);
    return p * scale;
}
static inline double w_log2(double x) {
    uint64_t bits;
    memcpy(&bits, &x, 8);
    uint64_t adj = bits + (0x3FF0000000000000ULL - 0x3FE6A09E667F3BCDULL);
    int e = (int)((adj >> 52) & 0x7FFULL) - 1023;
    uint64_t mbits = (adj & 0x000FFFFFFFFFFFFFULL) + 0x3FE6A09E667F3BCDULL;
    double m;
    memcpy(&m, &mbits, 8);
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double ln_m = 2.0 * t * (1.0 + t2 * (0.3333333333333333 + t2 * (0.2 + t2 * (0.14285714285714285
        + t2 * (0.1111111111111111 + t2 * 0.09090909090909091)))));
    return (double)e + ln_m * 1.4426950408889634073599246810019;
}
static inline double w_pow(double a, double b) {
    if (a <= 0.0) return 0.0;
    return w_exp2(b * w_log2(a));
}
#define exp2 w_exp2
#define log2 w_log2
#define pow w_pow
#else
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HAVE_VEC4 1
typedef float f32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef int32_t i32x4 __attribute__((vector_size(16)));

static inline f32x4 v4_splat(float x) { f32x4 v = {x, x, x, x}; return v; }
static inline f32x4 v4_abs(f32x4 x) {
    u32x4 b; memcpy(&b, &x, 16);
    b &= (u32x4){0x7FFFFFFFU, 0x7FFFFFFFU, 0x7FFFFFFFU, 0x7FFFFFFFU};
    f32x4 r; memcpy(&r, &b, 16);
    return r;
}
static inline f32x4 v4_sqrt(f32x4 x) {
#if defined(__wasm_simd128__)
    return (f32x4)wasm_f32x4_sqrt((v128_t)x);
#elif defined(__ARM_NEON)
    return (f32x4)vsqrtq_f32((float32x4_t)x);
#elif defined(__SSE2__)
    return (f32x4)_mm_sqrt_ps((__m128)x);
#else
    f32x4 r = {sqrtf(x[0]), sqrtf(x[1]), sqrtf(x[2]), sqrtf(x[3])};
    return r;
#endif
}
static inline f32x4 v4_max(f32x4 a, f32x4 b) {
#if defined(__wasm_simd128__)
    return (f32x4)wasm_f32x4_pmax((v128_t)a, (v128_t)b);
#elif defined(__ARM_NEON)
    return (f32x4)vmaxq_f32((float32x4_t)a, (float32x4_t)b);
#elif defined(__SSE2__)
    return (f32x4)_mm_max_ps((__m128)a, (__m128)b);
#else
    f32x4 r = {a[0] > b[0] ? a[0] : b[0], a[1] > b[1] ? a[1] : b[1], a[2] > b[2] ? a[2] : b[2], a[3] > b[3] ? a[3] : b[3]};
    return r;
#endif
}
static inline f32x4 fast_logf4(f32x4 x) {
    u32x4 bits; memcpy(&bits, &x, 16);
    u32x4 adj = bits + (u32x4){0x004AFB0DU, 0x004AFB0DU, 0x004AFB0DU, 0x004AFB0DU};
    i32x4 ei = (i32x4)(adj >> 23) - (i32x4){127, 127, 127, 127};
#if defined(__wasm_simd128__)
    f32x4 ef = (f32x4)wasm_f32x4_convert_i32x4((v128_t)ei);
#elif defined(__ARM_NEON)
    f32x4 ef = (f32x4)vcvtq_f32_s32((int32x4_t)ei);
#elif defined(__SSE2__)
    f32x4 ef = (f32x4)_mm_cvtepi32_ps((__m128i)ei);
#else
    f32x4 ef = {(float)ei[0], (float)ei[1], (float)ei[2], (float)ei[3]};
#endif
    u32x4 mbits = (adj & (u32x4){0x007FFFFFU, 0x007FFFFFU, 0x007FFFFFU, 0x007FFFFFU})
                + (u32x4){0x3F3504F3U, 0x3F3504F3U, 0x3F3504F3U, 0x3F3504F3U};
    f32x4 m; memcpy(&m, &mbits, 16);
    f32x4 u = m - v4_splat(1.0f);
    f32x4 p = v4_splat(-0.101763606f);
    p = p * u + v4_splat(0.163733944f);
    p = p * u + v4_splat(-0.172878161f);
    p = p * u + v4_splat(0.198789552f);
    p = p * u + v4_splat(-0.249645069f);
    p = p * u + v4_splat(0.333359420f);
    p = p * u + v4_splat(-0.500005186f);
    p = p * u + v4_splat(0.999999821f);
    return ef * v4_splat(0.6931471805599453f) + u * p;
}
#endif

#define TWO_PI 6.283185307179586476925286766559
#define INV_TWO_PI 0.15915494309189533576888376337251
#define PI_VAL 3.1415926535897932384626433832795
#define HALF_PI 1.5707963267948966192313216916398
#define MAX_MOD_INDEX 12.566370614359172953850573533118 /* 4 * pi */
#define LN2_F 0.6931471805599453f

static double SLOPE_FALL[100];
static double SLOPE_RISE[100];
static double OL_GAIN_INT[100];
static double FB_RAD_LUT[8];
static double BASE20_VAL = 0.0;
static double FIXED_HZ_BASE[4] = {1.0, 10.0, 100.0, 1000.0};
static int TABLES_READY = 0;

/* All 32 Yamaha DX7 algorithm topologies (1-indexed op numbers, identical to algorithms.py & algorithms.ts) */
typedef struct {
    int n_carriers;
    int carriers[6];
    int inc_cnt[7];
    int inc[7][5];
    int fb_src;
    int fb_dst;
} AlgTopo;

static AlgTopo ALG_TABLE[33];
static int ALG_READY = 0;

static void add_alg(int id, int nc, const int *c, int ne, const int (*e)[2], int fbs, int fbd) {
    AlgTopo *a = &ALG_TABLE[id];
    memset(a, 0, sizeof(*a));
    a->n_carriers = nc;
    for (int i = 0; i < nc; i++) a->carriers[i] = c[i];
    for (int i = 0; i < ne; i++) {
        int src = e[i][0], dst = e[i][1];
        a->inc[dst][a->inc_cnt[dst]++] = src;
    }
    a->fb_src = fbs;
    a->fb_dst = fbd;
}

static void init_algorithms(void) {
    if (ALG_READY) return;
    { const int c[]={1,3}; const int e[][2]={{2,1},{6,5},{5,4},{4,3}}; add_alg(1,2,c,4,e,6,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{6,5},{5,4},{4,3}}; add_alg(2,2,c,4,e,2,2); }
    { const int c[]={1,4}; const int e[][2]={{3,2},{2,1},{6,5},{5,4}}; add_alg(3,2,c,4,e,6,6); }
    { const int c[]={1,4}; const int e[][2]={{3,2},{2,1},{6,5},{5,4}}; add_alg(4,2,c,4,e,4,6); }
    { const int c[]={1,3,5}; const int e[][2]={{2,1},{4,3},{6,5}}; add_alg(5,3,c,3,e,6,6); }
    { const int c[]={1,3,5}; const int e[][2]={{2,1},{4,3},{6,5}}; add_alg(6,3,c,3,e,5,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{4,3},{6,5},{5,3}}; add_alg(7,2,c,4,e,6,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{4,3},{6,5},{5,3}}; add_alg(8,2,c,4,e,4,4); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{4,3},{6,5},{5,3}}; add_alg(9,2,c,4,e,2,2); }
    { const int c[]={1,4}; const int e[][2]={{3,2},{2,1},{5,4},{6,4}}; add_alg(10,2,c,4,e,3,3); }
    { const int c[]={1,4}; const int e[][2]={{3,2},{2,1},{5,4},{6,4}}; add_alg(11,2,c,4,e,6,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{4,3},{5,3},{6,3}}; add_alg(12,2,c,4,e,2,2); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{4,3},{5,3},{6,3}}; add_alg(13,2,c,4,e,6,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{5,4},{6,4},{4,3}}; add_alg(14,2,c,4,e,6,6); }
    { const int c[]={1,3}; const int e[][2]={{2,1},{5,4},{6,4},{4,3}}; add_alg(15,2,c,4,e,2,2); }
    { const int c[]={1}; const int e[][2]={{2,1},{4,3},{3,1},{6,5},{5,1}}; add_alg(16,1,c,5,e,6,6); }
    { const int c[]={1}; const int e[][2]={{2,1},{4,3},{3,1},{6,5},{5,1}}; add_alg(17,1,c,5,e,2,2); }
    { const int c[]={1}; const int e[][2]={{2,1},{3,1},{6,5},{5,4},{4,1}}; add_alg(18,1,c,5,e,3,3); }
    { const int c[]={1,4,5}; const int e[][2]={{3,2},{2,1},{6,4},{6,5}}; add_alg(19,3,c,4,e,6,6); }
    { const int c[]={1,2,4}; const int e[][2]={{3,1},{3,2},{5,4},{6,4}}; add_alg(20,3,c,4,e,3,3); }
    { const int c[]={1,2,4,5}; const int e[][2]={{3,1},{3,2},{6,4},{6,5}}; add_alg(21,4,c,4,e,3,3); }
    { const int c[]={1,3,4,5}; const int e[][2]={{2,1},{6,3},{6,4},{6,5}}; add_alg(22,4,c,4,e,6,6); }
    { const int c[]={1,2,4,5}; const int e[][2]={{3,2},{6,4},{6,5}}; add_alg(23,4,c,3,e,6,6); }
    { const int c[]={1,2,3,4,5}; const int e[][2]={{6,3},{6,4},{6,5}}; add_alg(24,5,c,3,e,6,6); }
    { const int c[]={1,2,3,4,5}; const int e[][2]={{6,4},{6,5}}; add_alg(25,5,c,2,e,6,6); }
    { const int c[]={1,2,4}; const int e[][2]={{3,2},{5,4},{6,4}}; add_alg(26,3,c,3,e,6,6); }
    { const int c[]={1,2,4}; const int e[][2]={{3,2},{5,4},{6,4}}; add_alg(27,3,c,3,e,3,3); }
    { const int c[]={1,3,6}; const int e[][2]={{2,1},{5,4},{4,3}}; add_alg(28,3,c,3,e,5,5); }
    { const int c[]={1,2,3,5}; const int e[][2]={{4,3},{6,5}}; add_alg(29,4,c,2,e,6,6); }
    { const int c[]={1,2,3,6}; const int e[][2]={{5,4},{4,3}}; add_alg(30,4,c,2,e,5,5); }
    { const int c[]={1,2,3,4,5}; const int e[][2]={{6,5}}; add_alg(31,5,c,1,e,6,6); }
    { const int c[]={1,2,3,4,5,6}; add_alg(32,6,c,0,NULL,6,6); }
    ALG_READY = 1;
}

static inline double ol_to_gain(double ol) {
    if (ol <= 0.0) return 0.0;
    if (ol >= 99.0) return 1.0;
    if (ol >= 20.0) return exp2((ol - 99.0) * 0.125);
    double r = ol * 0.05;
    return BASE20_VAL * r * r;
}

static void ensure_tables(void) {
    if (TABLES_READY) return;
    init_algorithms();
    BASE20_VAL = pow(2.0, (20.0 - 99.0) / 8.0);
    for (int r = 0; r < 100; r++) {
        SLOPE_FALL[r] = 0.8 * pow(2.0, (double)r / 6.8);
        SLOPE_RISE[r] = 3.0 * SLOPE_FALL[r];
        OL_GAIN_INT[r] = ol_to_gain((double)r);
    }
    FB_RAD_LUT[0] = 0.0;
    for (int fb = 1; fb < 8; fb++) {
        FB_RAD_LUT[fb] = 1.85 * pow(2.0, ((double)fb - 7.0) * 0.78);
    }
    TABLES_READY = 1;
}

#if !defined(HAVE_VEC4)
/* Branchless division-free minimax logf(x): max err < 8e-8 (scalar fallback) */
static inline float fast_logf(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t adj = bits + (0x3F800000U - 0x3F3504F3U);
    int e = (int)(adj >> 23) - 127;
    uint32_t mbits = (adj & 0x007FFFFFU) + 0x3F3504F3U;
    float m;
    memcpy(&m, &mbits, sizeof(m));
    float u = m - 1.0f;
    float p = -0.101763606f;
    p = p * u + 0.163733944f;
    p = p * u - 0.172878161f;
    p = p * u + 0.198789552f;
    p = p * u - 0.249645069f;
    p = p * u + 0.333359420f;
    p = p * u - 0.500005186f;
    p = p * u + 0.999999821f;
    return (float)e * LN2_F + u * p;
}
#endif

/* Branchless degree-11 polynomial float64 sin(x): ZERO LUT, max err < 6e-8, SIMD vectorizable */
static inline double fast_sin(double x) {
    double k = rint(x * INV_TWO_PI);
    double r = x - k * TWO_PI;
    double ar = fabs(r);
    double fold = (ar > HALF_PI) ? (copysign(PI_VAL, r) - r) : r;
    double x2 = fold * fold;
    return fold * (1.0 + x2 * (-1.666666666640169e-1 + x2 * (8.333333316490113e-3
         + x2 * (-1.984126600659171e-4 + x2 * (2.755690114917375e-6 - 2.502845227292692e-8 * x2)))));
}

/* Precomputed float32 packed Real-to-Complex FFT plans for N = 256, 512, 1024 */
typedef struct {
    int n;
    int h;
    int q;
    int is_radix4;
    uint16_t *bit_rev;
    float *cos_h;
    float *sin_h;
    float *cos_u;
    float *sin_u;
    float *hann;
} RfftPlanF;

static RfftPlanF PLANF_256 = {0};
static RfftPlanF PLANF_512 = {0};
static RfftPlanF PLANF_1024 = {0};

static void init_plan_f(RfftPlanF *p, int n) {
    if (p->n == n) return;
    int h = n >> 1;
    int q = n >> 2;
    p->n = n;
    p->h = h;
    p->q = q;
    p->is_radix4 = (h == 256) ? 1 : ((h == 128 || h == 512) ? 2 : 0);
    p->bit_rev = (uint16_t *)malloc((size_t)h * sizeof(uint16_t));
    p->cos_h = (float *)malloc((size_t)h * sizeof(float));
    p->sin_h = (float *)malloc((size_t)h * sizeof(float));
    p->cos_u = (float *)malloc((size_t)(q + 1) * sizeof(float));
    p->sin_u = (float *)malloc((size_t)(q + 1) * sizeof(float));
    p->hann = (float *)malloc((size_t)n * sizeof(float));

    if (p->is_radix4 == 1) {
        for (int i = 0; i < h; i++) {
            p->bit_rev[i] = (uint16_t)(((i & 3) << 6) | (((i >> 2) & 3) << 4) | (((i >> 4) & 3) << 2) | ((i >> 6) & 3));
        }
    } else if (p->is_radix4 == 2) {
        if (h == 128) {
            for (int i = 0; i < h; i++) {
                p->bit_rev[i] = (uint16_t)(((i & 3) << 5) | (((i >> 2) & 3) << 3) | (((i >> 4) & 3) << 1) | ((i >> 6) & 1));
            }
        } else {
            for (int i = 0; i < h; i++) {
                p->bit_rev[i] = (uint16_t)(((i & 3) << 7) | (((i >> 2) & 3) << 5) | (((i >> 4) & 3) << 3) | (((i >> 6) & 3) << 1) | ((i >> 8) & 1));
            }
        }
    } else {
        p->bit_rev[0] = 0;
        for (int i = 1, j = 0; i < h; i++) {
            int bit = h >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            p->bit_rev[i] = (uint16_t)j;
        }
    }
    for (int k = 0; k < h; k++) {
        double a = (-TWO_PI * (double)k) / (double)h;
        p->cos_h[k] = (float)fast_sin(a + HALF_PI);
        p->sin_h[k] = (float)fast_sin(a);
    }
    for (int k = 0; k <= q; k++) {
        double a = (-TWO_PI * (double)k) / (double)n;
        p->cos_u[k] = (float)fast_sin(a + HALF_PI);
        p->sin_u[k] = (float)fast_sin(a);
    }
    for (int i = 0; i < n; i++) {
        p->hann[i] = (float)(0.5 - 0.5 * fast_sin((TWO_PI * (double)i) / (double)n + HALF_PI));
    }
}

void wasm_init_static(void) {
    ensure_tables();
    init_plan_f(&PLANF_256, 256);
    init_plan_f(&PLANF_512, 512);
    init_plan_f(&PLANF_1024, 1024);
}

#if defined(HAVE_VEC4)
/* True 4-wide NEON/SSE 4-frame SoA float32 Radix-4/2 RFFT */
static void rfft_mag4_v4_into(const RfftPlanF * restrict p, const float * restrict src,
                              const int starts[4], int src_len,
                              f32x4 * restrict re, f32x4 * restrict im, f32x4 * restrict mag) {
    const int n = p->n;
    const int h = p->h;
    const int q = p->q;
    const uint16_t * restrict bit_rev = p->bit_rev;
    const float * restrict hann = p->hann;
    const int s0 = starts[0], s1 = starts[1], s2 = starts[2], s3 = starts[3];

    if (s0 + n <= src_len && s1 + n <= src_len && s2 + n <= src_len && s3 + n <= src_len) {
        const float *p0 = src + s0, *p1 = src + s1, *p2 = src + s2, *p3 = src + s3;
        for (int k = 0; k < h; k++) {
            int i2 = k << 1;
            int rev = bit_rev[k];
            f32x4 w0 = v4_splat(hann[i2]), w1 = v4_splat(hann[i2 + 1]);
            f32x4 a = {p0[i2], p1[i2], p2[i2], p3[i2]};
            f32x4 b = {p0[i2 + 1], p1[i2 + 1], p2[i2 + 1], p3[i2 + 1]};
            re[rev] = a * w0;
            im[rev] = b * w1;
        }
    } else {
        for (int k = 0; k < h; k++) {
            int i2 = k << 1;
            int rev = bit_rev[k];
            float w0 = hann[i2], w1 = hann[i2 + 1];
            f32x4 a = {
                s0 + i2 < src_len ? src[s0 + i2] * w0 : 0.0f,
                s1 + i2 < src_len ? src[s1 + i2] * w0 : 0.0f,
                s2 + i2 < src_len ? src[s2 + i2] * w0 : 0.0f,
                s3 + i2 < src_len ? src[s3 + i2] * w0 : 0.0f
            };
            f32x4 b = {
                s0 + i2 + 1 < src_len ? src[s0 + i2 + 1] * w1 : 0.0f,
                s1 + i2 + 1 < src_len ? src[s1 + i2 + 1] * w1 : 0.0f,
                s2 + i2 + 1 < src_len ? src[s2 + i2 + 1] * w1 : 0.0f,
                s3 + i2 + 1 < src_len ? src[s3 + i2 + 1] * w1 : 0.0f
            };
            re[rev] = a;
            im[rev] = b;
        }
    }

    const float * restrict cos_h = p->cos_h;
    const float * restrict sin_h = p->sin_h;

    int start_len4;
    if (p->is_radix4 == 1) {
        for (int i = 0; i < h; i += 4) {
            f32x4 r0 = re[i], i0 = im[i], r1 = re[i + 1], i1 = im[i + 1];
            f32x4 r2 = re[i + 2], i2 = im[i + 2], r3 = re[i + 3], i3 = im[i + 3];
            f32x4 t0r = r0 + r2, t0i = i0 + i2, t1r = r0 - r2, t1i = i0 - i2;
            f32x4 t2r = r1 + r3, t2i = i1 + i3, t3r = r1 - r3, t3i = i1 - i3;
            re[i] = t0r + t2r;     im[i] = t0i + t2i;
            re[i + 1] = t1r + t3i; im[i + 1] = t1i - t3r;
            re[i + 2] = t0r - t2r; im[i + 2] = t0i - t2i;
            re[i + 3] = t1r - t3i; im[i + 3] = t1i + t3r;
        }
        start_len4 = 16;
    } else {
        for (int i = 0; i < h; i += 2) {
            f32x4 r0 = re[i], i0 = im[i], r1 = re[i + 1], i1 = im[i + 1];
            re[i] = r0 + r1;     im[i] = i0 + i1;
            re[i + 1] = r0 - r1; im[i + 1] = i0 - i1;
        }
        start_len4 = 8;
    }

    for (int len4 = start_len4; len4 <= h; len4 <<= 2) {
        int q4 = len4 >> 2;
        int step = h / len4;
        for (int i = 0; i < h; i += len4) {
            for (int j = 0, tw = 0; j < q4; j++, tw += step) {
                int idx0 = i + j, idx1 = idx0 + q4, idx2 = idx1 + q4, idx3 = idx2 + q4;
                f32x4 c1 = v4_splat(cos_h[tw]), sn1 = v4_splat(sin_h[tw]);
                int tw2 = tw << 1, tw3 = tw2 + tw;
                f32x4 c2 = v4_splat(cos_h[tw2]), sn2 = v4_splat(sin_h[tw2]);
                f32x4 c3 = v4_splat(cos_h[tw3]), sn3 = v4_splat(sin_h[tw3]);
                f32x4 r0 = re[idx0], i0 = im[idx0];
                f32x4 a1 = re[idx1], b1 = im[idx1];
                f32x4 a2 = re[idx2], b2 = im[idx2];
                f32x4 a3 = re[idx3], b3 = im[idx3];
                f32x4 r1 = a1 * c1 - b1 * sn1, i1 = a1 * sn1 + b1 * c1;
                f32x4 r2 = a2 * c2 - b2 * sn2, i2 = a2 * sn2 + b2 * c2;
                f32x4 r3 = a3 * c3 - b3 * sn3, i3 = a3 * sn3 + b3 * c3;
                f32x4 t0r = r0 + r2, t0i = i0 + i2, t1r = r0 - r2, t1i = i0 - i2;
                f32x4 t2r = r1 + r3, t2i = i1 + i3, t3r = r1 - r3, t3i = i1 - i3;
                re[idx0] = t0r + t2r; im[idx0] = t0i + t2i;
                re[idx1] = t1r + t3i; im[idx1] = t1i - t3r;
                re[idx2] = t0r - t2r; im[idx2] = t0i - t2i;
                re[idx3] = t1r - t3i; im[idx3] = t1i + t3r;
            }
        }
    }

    const float * restrict cos_u = p->cos_u;
    const float * restrict sin_u = p->sin_u;
    const f32x4 half = v4_splat(0.5f);
    mag[0] = v4_abs(re[0] + im[0]);
    mag[h] = v4_abs(re[0] - im[0]);
    mag[q] = v4_sqrt(re[q] * re[q] + im[q] * im[q]);
    for (int k = 1; k < q; k++) {
        int nk = h - k;
        f32x4 ck = v4_splat(cos_u[k]), sk = v4_splat(sin_u[k]);
        f32x4 rk = re[k], ik = im[k], rnk = re[nk], ink = im[nk];
        f32x4 er = half * (rk + rnk), ei = half * (ik - ink);
        f32x4 or_ = half * (ik + ink), oi = half * (rnk - rk);
        f32x4 tr = or_ * ck - oi * sk;
        f32x4 ti = or_ * sk + oi * ck;
        f32x4 xr = er + tr, xi = ei + ti;
        f32x4 yr = er - tr, yi = ti - ei;
        mag[k] = v4_sqrt(xr * xr + xi * xi);
        mag[nk] = v4_sqrt(yr * yr + yi * yi);
    }
}
#else
/* Portable scalar 4-frame fallback */
static void rfft_mag4_into(const RfftPlanF * restrict p, const float * restrict src,
                           const int starts[4], int src_len,
                           float (* restrict re)[4], float (* restrict im)[4], float (* restrict mag)[4]) {
    const int n = p->n;
    const int h = p->h;
    const int q = p->q;
    const uint16_t * restrict bit_rev = p->bit_rev;
    const float * restrict hann = p->hann;
    const int s0 = starts[0], s1 = starts[1], s2 = starts[2], s3 = starts[3];

    if (s0 + n <= src_len && s1 + n <= src_len && s2 + n <= src_len && s3 + n <= src_len) {
        const float *p0 = src + s0, *p1 = src + s1, *p2 = src + s2, *p3 = src + s3;
        for (int k = 0; k < h; k++) {
            int i2 = k << 1;
            int rev = bit_rev[k];
            float w0 = hann[i2], w1 = hann[i2 + 1];
            re[rev][0] = p0[i2] * w0;     im[rev][0] = p0[i2 + 1] * w1;
            re[rev][1] = p1[i2] * w0;     im[rev][1] = p1[i2 + 1] * w1;
            re[rev][2] = p2[i2] * w0;     im[rev][2] = p2[i2 + 1] * w1;
            re[rev][3] = p3[i2] * w0;     im[rev][3] = p3[i2 + 1] * w1;
        }
    } else {
        for (int k = 0; k < h; k++) {
            int i2 = k << 1;
            int rev = bit_rev[k];
            float w0 = hann[i2], w1 = hann[i2 + 1];
            for (int v = 0; v < 4; v++) {
                int st = starts[v];
                re[rev][v] = (st + i2 < src_len) ? src[st + i2] * w0 : 0.0f;
                im[rev][v] = (st + i2 + 1 < src_len) ? src[st + i2 + 1] * w1 : 0.0f;
            }
        }
    }

    const float * restrict cos_h = p->cos_h;
    const float * restrict sin_h = p->sin_h;

    int start_len4;
    if (p->is_radix4 == 1) {
        for (int i = 0; i < h; i += 4) {
            for (int v = 0; v < 4; v++) {
                float r0 = re[i][v], i0 = im[i][v], r1 = re[i + 1][v], i1 = im[i + 1][v];
                float r2 = re[i + 2][v], i2 = im[i + 2][v], r3 = re[i + 3][v], i3 = im[i + 3][v];
                float t0r = r0 + r2, t0i = i0 + i2, t1r = r0 - r2, t1i = i0 - i2;
                float t2r = r1 + r3, t2i = i1 + i3, t3r = r1 - r3, t3i = i1 - i3;
                re[i][v] = t0r + t2r;     im[i][v] = t0i + t2i;
                re[i + 1][v] = t1r + t3i; im[i + 1][v] = t1i - t3r;
                re[i + 2][v] = t0r - t2r; im[i + 2][v] = t0i - t2i;
                re[i + 3][v] = t1r - t3i; im[i + 3][v] = t1i + t3r;
            }
        }
        start_len4 = 16;
    } else {
        for (int i = 0; i < h; i += 2) {
            for (int v = 0; v < 4; v++) {
                float r0 = re[i][v], i0 = im[i][v], r1 = re[i + 1][v], i1 = im[i + 1][v];
                re[i][v] = r0 + r1;     im[i][v] = i0 + i1;
                re[i + 1][v] = r0 - r1; im[i + 1][v] = i0 - i1;
            }
        }
        start_len4 = 8;
    }

    for (int len4 = start_len4; len4 <= h; len4 <<= 2) {
        int q4 = len4 >> 2;
        int step = h / len4;
        for (int i = 0; i < h; i += len4) {
            for (int j = 0, tw = 0; j < q4; j++, tw += step) {
                int idx0 = i + j, idx1 = idx0 + q4, idx2 = idx1 + q4, idx3 = idx2 + q4;
                float c1 = cos_h[tw], sn1 = sin_h[tw];
                int tw2 = tw << 1, tw3 = tw2 + tw;
                float c2 = cos_h[tw2], sn2 = sin_h[tw2];
                float c3 = cos_h[tw3], sn3 = sin_h[tw3];
                for (int v = 0; v < 4; v++) {
                    float r0 = re[idx0][v], i0 = im[idx0][v];
                    float a1 = re[idx1][v], b1 = im[idx1][v];
                    float a2 = re[idx2][v], b2 = im[idx2][v];
                    float a3 = re[idx3][v], b3 = im[idx3][v];
                    float r1 = a1 * c1 - b1 * sn1, i1 = a1 * sn1 + b1 * c1;
                    float r2 = a2 * c2 - b2 * sn2, i2 = a2 * sn2 + b2 * c2;
                    float r3 = a3 * c3 - b3 * sn3, i3 = a3 * sn3 + b3 * c3;
                    float t0r = r0 + r2, t0i = i0 + i2, t1r = r0 - r2, t1i = i0 - i2;
                    float t2r = r1 + r3, t2i = i1 + i3, t3r = r1 - r3, t3i = i1 - i3;
                    re[idx0][v] = t0r + t2r; im[idx0][v] = t0i + t2i;
                    re[idx1][v] = t1r + t3i; im[idx1][v] = t1i - t3r;
                    re[idx2][v] = t0r - t2r; im[idx2][v] = t0i - t2i;
                    re[idx3][v] = t1r - t3i; im[idx3][v] = t1i + t3r;
                }
            }
        }
    }

    const float * restrict cos_u = p->cos_u;
    const float * restrict sin_u = p->sin_u;
    for (int v = 0; v < 4; v++) {
        mag[0][v] = fabsf(re[0][v] + im[0][v]);
        mag[h][v] = fabsf(re[0][v] - im[0][v]);
        mag[q][v] = sqrtf(re[q][v] * re[q][v] + im[q][v] * im[q][v]);
    }
    for (int k = 1; k < q; k++) {
        int nk = h - k;
        float ck = cos_u[k], sk = sin_u[k];
        for (int v = 0; v < 4; v++) {
            float rk = re[k][v], ik = im[k][v], rnk = re[nk][v], ink = im[nk][v];
            float er = 0.5f * (rk + rnk), ei = 0.5f * (ik - ink);
            float or_ = 0.5f * (ik + ink), oi = 0.5f * (rnk - rk);
            float tr = or_ * ck - oi * sk;
            float ti = or_ * sk + oi * ck;
            float xr = er + tr, xi = ei + ti;
            float yr = er - tr, yi = -ei + ti;
            mag[k][v] = sqrtf(xr * xr + xi * xi);
            mag[nk][v] = sqrtf(yr * yr + yi * yi);
        }
    }
}
#endif

/* ---- Standalone C99 array helpers ---- */

void dx7_fast_sin_arr(const double *phase, const double *mod_in, int n, double *out) {
    ensure_tables();
    if (mod_in) {
        for (int i = 0; i < n; i++) out[i] = fast_sin(phase[i] + mod_in[i]);
    } else {
        for (int i = 0; i < n; i++) out[i] = fast_sin(phase[i]);
    }
}

void dx7_mul_env_scale(const double *env, const double *raw_sin, double scale, int n, double *unit_out, double *op_out) {
    if (op_out) {
        for (int i = 0; i < n; i++) {
            double u = env[i] * raw_sin[i];
            unit_out[i] = u;
            op_out[i] = scale * u;
        }
    } else {
        for (int i = 0; i < n; i++) unit_out[i] = env[i] * raw_sin[i];
    }
}

void dx7_scale_arr(const double *src, double scale, int n, double *dst) {
    for (int i = 0; i < n; i++) dst[i] = scale * src[i];
}

void dx7_mix_carriers(int n_carriers, const double *const *ptrs, const double *weights, int n, double *out) {
    if (n_carriers <= 0) {
        memset(out, 0, (size_t)n * sizeof(double));
        return;
    }
    if (n_carriers == 1) {
        const double *p0 = ptrs[0]; const double w0 = weights[0];
        for (int i = 0; i < n; i++) out[i] = w0 * p0[i];
    } else if (n_carriers == 2) {
        const double *p0 = ptrs[0], *p1 = ptrs[1]; const double w0 = weights[0], w1 = weights[1];
        for (int i = 0; i < n; i++) out[i] = w0 * p0[i] + w1 * p1[i];
    } else if (n_carriers == 3) {
        const double *p0 = ptrs[0], *p1 = ptrs[1], *p2 = ptrs[2];
        const double w0 = weights[0], w1 = weights[1], w2 = weights[2];
        for (int i = 0; i < n; i++) out[i] = w0 * p0[i] + w1 * p1[i] + w2 * p2[i];
    } else if (n_carriers == 4) {
        const double *p0 = ptrs[0], *p1 = ptrs[1], *p2 = ptrs[2], *p3 = ptrs[3];
        const double w0 = weights[0], w1 = weights[1], w2 = weights[2], w3 = weights[3];
        for (int i = 0; i < n; i++) out[i] = w0 * p0[i] + w1 * p1[i] + w2 * p2[i] + w3 * p3[i];
    } else {
        const double *p0 = ptrs[0]; const double w0 = weights[0];
        for (int i = 0; i < n; i++) out[i] = w0 * p0[i];
        for (int c = 1; c < n_carriers; c++) {
            const double *pc = ptrs[c]; const double wc = weights[c];
            for (int i = 0; i < n; i++) out[i] += wc * pc[i];
        }
    }
}

void dx7_self_fb_unit(const double * restrict phase, const double * restrict fb_env, const double * restrict ext_mod,
                      int n, double fb_rad, double * restrict out_s, double * restrict tmp_base, double * restrict tmp_next) {
    ensure_tables();
    if (ext_mod) {
        for (int i = 0; i < n; i++) {
            double b = phase[i] + ext_mod[i];
            tmp_base[i] = b;
            out_s[i] = fast_sin(b);
        }
    } else {
        for (int i = 0; i < n; i++) {
            double b = phase[i];
            tmp_base[i] = b;
            out_s[i] = fast_sin(b);
        }
    }
    if (fb_rad <= 0.0) return;
    int n_iter = fb_rad < 0.85 ? 6 : 10;
    double alpha = fb_rad < 0.85 ? 0.65 : 0.45;
    double oma = 1.0 - alpha;
    double * restrict cur = out_s;
    double * restrict nxt = tmp_next;
    for (int it = 0; it < n_iter; it++) {
        nxt[0] = oma * cur[0] + alpha * fast_sin(tmp_base[0]);
        if (n > 1) nxt[1] = oma * cur[1] + alpha * fast_sin(tmp_base[1] + 0.5 * fb_env[1] * cur[0]);
        for (int i = 2; i < n; i++) {
            double fp = 0.5 * fb_env[i] * (cur[i - 1] + cur[i - 2]);
            nxt[i] = oma * cur[i] + alpha * fast_sin(tmp_base[i] + fp);
        }
        double *sw = cur; cur = nxt; nxt = sw;
    }
}

/* ---- Persistent O(1) 2-Way Set-Associative Slab-Backed C99 DX7 Synth Engine ---- */

#define ENV_BUCKETS 64
#define ENV_SLOTS (ENV_BUCKETS * 2)
#define PHASE_BUCKETS 32
#define PHASE_SLOTS (PHASE_BUCKETS * 2)
#define PEG_CAP 16
#define OP_BUCKETS 16
#define OP_SLOTS (OP_BUCKETS * 2)
#define SLAB_SLOTS 32
#define MAX_SLABS 64

static inline uint64_t hash_u64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

static inline uint64_t mix_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return k;
}

static inline uint64_t double_bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof(b));
    return b;
}

typedef struct {
    int n_samples;
    int note_off_sample;
    int sample_rate;
    int n_ctrl;
    int ctrl_off;
    double dt_ctrl;
    double f0_hz;
    double midi_base;
    double velocity;
    int vel_is_one;

    double *t_lin;
    double *env_ctrl_buf;
    double *mix_buf;
    double *mod_buf;
    double *fb_env_buf;
    double *fb_base_buf;
    double *fb_next_buf;
    double *zeros_buf;

    /* Slab allocator for cache buffers (eliminates hundreds of per-miss malloc page faults) */
    double *slabs[MAX_SLABS];
    int n_slabs;
    int slab_used;

    /* O(1) 2-way set-associative env cache */
    uint64_t env_keys[ENV_SLOTS];
    uint8_t env_valid[ENV_SLOTS];
    uint8_t env_repl[ENV_BUCKETS];
    double *env_vals[ENV_SLOTS];

    /* Pitch EG cache */
    uint64_t peg_keys[PEG_CAP];
    double *peg_vals[PEG_CAP];
    int peg_cnt;
    int peg_next;

    /* O(1) 2-way set-associative phase + lazy unmod_sin cache */
    uint64_t phase_keys[PHASE_SLOTS];
    uint8_t phase_valid[PHASE_SLOTS];
    uint8_t phase_repl[PHASE_BUCKETS];
    double *phase_vals[PHASE_SLOTS];
    double *unmod_sin_vals[PHASE_SLOTS];
    uint8_t unmod_valid[PHASE_SLOTS];

    /* Per-operator O(1) 2-way set-associative caches (raw_sin, unit_out, op_out) */
    uint64_t raw_keys[6][OP_SLOTS];
    uint8_t raw_valid[6][OP_SLOTS];
    uint8_t raw_repl[6][OP_BUCKETS];
    double *raw_vals[6][OP_SLOTS];

    uint64_t unit_keys[6][OP_SLOTS];
    uint8_t unit_valid[6][OP_SLOTS];
    uint8_t unit_repl[6][OP_BUCKETS];
    double *unit_vals[6][OP_SLOTS];

    uint64_t out_keys[6][OP_SLOTS];
    uint8_t out_valid[6][OP_SLOTS];
    uint8_t out_repl[6][OP_BUCKETS];
    double *out_vals[6][OP_SLOTS];
} DX7EngineC;

static double *slab_alloc_vec(DX7EngineC *e) {
    if (e->n_slabs == 0 || e->slab_used >= SLAB_SLOTS) {
        if (e->n_slabs >= MAX_SLABS) return (double *)malloc((size_t)e->n_samples * sizeof(double));
        e->slabs[e->n_slabs++] = (double *)malloc((size_t)SLAB_SLOTS * (size_t)e->n_samples * sizeof(double));
        e->slab_used = 0;
    }
    return e->slabs[e->n_slabs - 1] + (size_t)(e->slab_used++) * (size_t)e->n_samples;
}

DX7EngineC *dx7_engine_create(double f0_hz, int n_samples, int note_off_sample, int sample_rate, double velocity) {
    ensure_tables();
    DX7EngineC *e = (DX7EngineC *)calloc(1, sizeof(DX7EngineC));
    if (!e) return NULL;
    e->n_samples = n_samples;
    e->note_off_sample = note_off_sample;
    e->sample_rate = sample_rate;
    e->n_ctrl = (n_samples + 63) / 64 + 1;
    e->ctrl_off = note_off_sample / 64;
    if (e->ctrl_off < 1) e->ctrl_off = 1;
    e->dt_ctrl = 64.0 / (double)sample_rate;
    e->f0_hz = f0_hz;
    e->midi_base = 69.0 + 12.0 * log2(f0_hz > 1e-6 ? f0_hz / 440.0 : 1e-6 / 440.0);
    e->velocity = velocity < 0.05 ? 0.05 : (velocity > 1.0 ? 1.0 : velocity);
    e->vel_is_one = e->velocity >= 1.0 - 1e-9 ? 1 : 0;

    e->env_ctrl_buf = (double *)malloc((size_t)e->n_ctrl * sizeof(double));
    e->t_lin = slab_alloc_vec(e);
    e->mix_buf = slab_alloc_vec(e);
    e->mod_buf = slab_alloc_vec(e);
    e->fb_env_buf = slab_alloc_vec(e);
    e->fb_base_buf = slab_alloc_vec(e);
    e->fb_next_buf = slab_alloc_vec(e);
    e->zeros_buf = slab_alloc_vec(e);
    memset(e->zeros_buf, 0, (size_t)n_samples * sizeof(double));
    double inv_sr = 1.0 / (double)sample_rate;
    for (int i = 0; i < n_samples; i++) e->t_lin[i] = (double)i * inv_sr;
    return e;
}

void dx7_engine_destroy(DX7EngineC *e) {
    if (!e) return;
    free(e->env_ctrl_buf);
    for (int i = 0; i < e->n_slabs; i++) free(e->slabs[i]);
    free(e);
}

static void render_env_c(DX7EngineC *e, int r1, int r2, int r3, int r4, int l1, int l2, int l3, int l4, int as_gain, double *out) {
    const int n_ctrl = e->n_ctrl;
    const int ctrl_off = e->ctrl_off;
    const double dt = e->dt_ctrl;
    double *ec = e->env_ctrl_buf;
    double cur = (double)l4;
    int stage = 0;
    for (int idx = 0; idx < n_ctrl; idx++) {
        if (idx >= ctrl_off && stage < 4) stage = 4;
        ec[idx] = cur;
        double target;
        int rate;
        if (stage == 0) { target = (double)l1; rate = r1; }
        else if (stage == 1) { target = (double)l2; rate = r2; }
        else if (stage == 2) { target = (double)l3; rate = r3; }
        else if (stage == 3) { continue; }
        else { target = (double)l4; rate = r4; }
        double diff = target - cur;
        if (fabs(diff) <= 1e-6) {
            cur = target;
            if (stage < 3) stage++;
        } else {
            int rc = rate < 0 ? 0 : (rate > 99 ? 99 : rate);
            double step = (diff > 0.0 ? SLOPE_RISE[rc] : SLOPE_FALL[rc]) * dt;
            if (fabs(diff) <= step) {
                cur = target;
                if (stage < 3) stage++;
            } else {
                cur += diff > 0.0 ? step : -step;
            }
        }
    }
    if (as_gain) {
        for (int i = 0; i < n_ctrl; i++) ec[i] = ol_to_gain(ec[i]);
    }
    const int n = e->n_samples;
    const int n_blk = n >> 6;
    const double inv64 = 1.0 / 64.0;
    int pos = 0;
    for (int b = 0; b < n_blk; b++) {
        double v0 = ec[b];
        double dv = (ec[b + 1] - v0) * inv64;
        for (int j = 0; j < 64; j++) out[pos++] = v0 + (double)j * dv;
    }
    if (pos < n) {
        double v0 = ec[n_blk];
        double dv = (ec[n_blk + 1] - v0) * inv64;
        for (int j = 0; pos < n; j++) out[pos++] = v0 + (double)j * dv;
    }
}

static double *get_env_gain_c(DX7EngineC *e, int r1, int r2, int r3, int r4, int l1, int l2, int l3, int l4, uint64_t *out_key) {
    uint64_t key = ((uint64_t)(r1 & 127)) | ((uint64_t)(r2 & 127) << 7) | ((uint64_t)(r3 & 127) << 14) | ((uint64_t)(r4 & 127) << 21)
                 | ((uint64_t)(l1 & 127) << 28) | ((uint64_t)(l2 & 127) << 35) | ((uint64_t)(l3 & 127) << 42) | ((uint64_t)(l4 & 127) << 49);
    *out_key = key;
    int bkt = (int)(mix_u64(key) & (ENV_BUCKETS - 1));
    int s0 = bkt << 1, s1 = s0 + 1;
    if (e->env_valid[s0] && e->env_keys[s0] == key) { e->env_repl[bkt] = 1; return e->env_vals[s0]; }
    if (e->env_valid[s1] && e->env_keys[s1] == key) { e->env_repl[bkt] = 0; return e->env_vals[s1]; }
    int slot = !e->env_valid[s0] ? s0 : (!e->env_valid[s1] ? s1 : (s0 + e->env_repl[bkt]));
    e->env_repl[bkt] = (uint8_t)((slot == s0) ? 1 : 0);
    if (!e->env_vals[slot]) e->env_vals[slot] = slab_alloc_vec(e);
    e->env_valid[slot] = 1;
    e->env_keys[slot] = key;
    render_env_c(e, r1, r2, r3, r4, l1, l2, l3, l4, 1, e->env_vals[slot]);
    return e->env_vals[slot];
}

static double *get_cum_pitch_c(DX7EngineC *e, int pr1, int pr2, int pr3, int pr4, int pl1, int pl2, int pl3, int pl4, uint64_t *out_key) {
    uint64_t key = ((uint64_t)(pr1 & 127)) | ((uint64_t)(pr2 & 127) << 7) | ((uint64_t)(pr3 & 127) << 14) | ((uint64_t)(pr4 & 127) << 21)
                 | ((uint64_t)(pl1 & 127) << 28) | ((uint64_t)(pl2 & 127) << 35) | ((uint64_t)(pl3 & 127) << 42) | ((uint64_t)(pl4 & 127) << 49);
    *out_key = key;
    for (int i = 0; i < e->peg_cnt; i++) {
        if (e->peg_keys[i] == key) return e->peg_vals[i];
    }
    int slot;
    double *buf;
    if (e->peg_cnt < PEG_CAP) {
        slot = e->peg_cnt++;
        buf = slab_alloc_vec(e);
        e->peg_vals[slot] = buf;
    } else {
        slot = e->peg_next;
        e->peg_next = (e->peg_next + 1) % PEG_CAP;
        buf = e->peg_vals[slot];
    }
    e->peg_keys[slot] = key;
    render_env_c(e, pr1, pr2, pr3, pr4, pl1, pl2, pl3, pl4, 0, buf);
    double acc = 0.0;
    const double inv_sr = 1.0 / (double)e->sample_rate;
    const double scale = 0.48 / 12.0;
    for (int i = 0; i < e->n_samples; i++) {
        acc += exp2((buf[i] - 50.0) * scale) * inv_sr;
        buf[i] = acc;
    }
    return buf;
}

static int get_phase_slot_c(DX7EngineC *e, int osc_mode, int coarse, int fine, int detune, int transpose,
                            double eff_f0, uint64_t peg_key, const double *cum_pitch) {
    uint64_t key = 0x123456789ABCDEF0ULL;
    key = hash_u64(key, (uint64_t)osc_mode);
    key = hash_u64(key, (uint64_t)coarse);
    key = hash_u64(key, (uint64_t)fine);
    if (osc_mode == 0) {
        key = hash_u64(key, (uint64_t)detune);
        key = hash_u64(key, (uint64_t)transpose);
        key = hash_u64(key, peg_key);
    }
    int bkt = (int)(mix_u64(key) & (PHASE_BUCKETS - 1));
    int s0 = bkt << 1, s1 = s0 + 1;
    if (e->phase_valid[s0] && e->phase_keys[s0] == key) { e->phase_repl[bkt] = 1; return s0; }
    if (e->phase_valid[s1] && e->phase_keys[s1] == key) { e->phase_repl[bkt] = 0; return s1; }
    int slot = !e->phase_valid[s0] ? s0 : (!e->phase_valid[s1] ? s1 : (s0 + e->phase_repl[bkt]));
    e->phase_repl[bkt] = (uint8_t)((slot == s0) ? 1 : 0);
    if (!e->phase_vals[slot]) e->phase_vals[slot] = slab_alloc_vec(e);
    e->phase_valid[slot] = 1;
    e->phase_keys[slot] = key;
    e->unmod_valid[slot] = 0;

    double freq;
    if (osc_mode == 1) {
        freq = FIXED_HZ_BASE[coarse & 3] * pow(10.0, (double)fine / 100.0);
    } else {
        double base_r = (coarse == 0) ? 0.5 : (double)coarse;
        double ratio = base_r * (1.0 + (double)fine / 100.0);
        double det_hz = ((double)detune - 7.0) * 0.08 * (1.0 + eff_f0 / 440.0);
        freq = eff_f0 * ratio + det_hz;
        if (freq < 0.5) freq = 0.5;
    }
    const double w = TWO_PI * freq;
    const int n = e->n_samples;
    double *buf = e->phase_vals[slot];
    if (osc_mode == 0 && cum_pitch) {
        for (int i = 0; i < n; i++) buf[i] = w * cum_pitch[i];
    } else {
        const double *tl = e->t_lin;
        for (int i = 0; i < n; i++) buf[i] = w * tl[i];
    }
    return slot;
}

static inline double kls_delta_c(int bp, int ld, int rd, int lc, int rc, double midi_note) {
    if (ld <= 0 && rd <= 0) return 0.0;
    double diff = midi_note - ((double)bp + 21.0);
    int depth, curve;
    double dist;
    if (diff < 0.0) { depth = ld; curve = lc; dist = -diff; }
    else if (diff > 0.0) { depth = rd; curve = rc; dist = diff; }
    else return 0.0;
    if (depth <= 0) return 0.0;
    double x = dist / 36.0;
    if (x > 1.5) x = 1.5;
    double mag;
    if (curve == 0 || curve == 3) {
        mag = ((double)depth / 99.0) * 32.0 * x;
    } else {
        double eb = pow(2.0, -2.5);
        mag = ((double)depth / 99.0) * 32.0 * (pow(2.0, 2.5 * (x - 1.0)) - eb) / (1.0 - eb);
    }
    return (curve == 0 || curve == 1) ? -mag : mag;
}

static inline int krs_offset_c(int krs, double midi_note) {
    if (krs <= 0) return 0;
    if (krs > 7) krs = 7;
    double nk = (midi_note - 21.0) / 84.0;
    if (nk < 0.0) nk = 0.0;
    else if (nk > 1.0) nk = 1.0;
    double raw = (double)krs * 2.2 * nk;
    double fl = floor(raw);
    double frac = raw - fl;
    if (fabs(frac - 0.5) < 1e-12) return (((int)fl) & 1) ? (int)fl + 1 : (int)fl;
    return (int)llround(raw);
}

static inline double *op_cache_lookup(uint64_t *keys, uint8_t *valid, uint8_t *repl, double **vals, uint64_t key, int *out_slot) {
    int bkt = (int)(mix_u64(key) & (OP_BUCKETS - 1));
    int s0 = bkt << 1, s1 = s0 + 1;
    if (valid[s0] && keys[s0] == key) { repl[bkt] = 1; *out_slot = s0; return vals[s0]; }
    if (valid[s1] && keys[s1] == key) { repl[bkt] = 0; *out_slot = s1; return vals[s1]; }
    int slot = !valid[s0] ? s0 : (!valid[s1] ? s1 : (s0 + repl[bkt]));
    repl[bkt] = (uint8_t)((slot == s0) ? 1 : 0);
    *out_slot = slot;
    return NULL;
}

static void dx7_engine_render_internal(DX7EngineC *e, const int32_t *p, int normalize_peak) {
    const int n = e->n_samples;
    int alg_id = p[0];
    if (alg_id < 1) alg_id = 1;
    else if (alg_id > 32) alg_id = 32;
    const AlgTopo *alg = &ALG_TABLE[alg_id];
    int fb = p[1] < 0 ? 0 : (p[1] > 7 ? 7 : p[1]);
    int transpose = p[2];
    double eff_f0 = (transpose == 24) ? e->f0_hz : e->f0_hz * pow(2.0, ((double)transpose - 24.0) / 12.0);
    double midi_note = (transpose == 24) ? e->midi_base : (69.0 + 12.0 * log2(eff_f0 > 1e-6 ? eff_f0 / 440.0 : 1e-6 / 440.0));

    int has_peg = (p[7] != 50 || p[8] != 50 || p[9] != 50 || p[10] != 50);
    uint64_t peg_key = 0;
    const double *cum_pitch = has_peg ? get_cum_pitch_c(e, p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], &peg_key) : NULL;

    double fb_rad = FB_RAD_LUT[fb];
    int multi_op_fb = (fb_rad > 0.0 && alg->fb_src != alg->fb_dst);

    int is_carrier[7] = {0};
    for (int c = 0; c < alg->n_carriers; c++) is_carrier[alg->carriers[c]] = 1;

    if (multi_op_fb) {
        double *op_ph[6] = {NULL};
        double *op_amp[6] = {NULL};
        double *op_out[6];
        for (int i = 0; i < 6; i++) op_out[i] = e->zeros_buf;
        for (int i = 0; i < 6; i++) {
            const int32_t *op = p + 11 + i * 20;
            int ol = op[8];
            if (ol <= 0) continue;
            double kd = kls_delta_c(op[15], op[16], op[17], op[18], op[19], midi_note);
            double vd = (e->vel_is_one || op[13] <= 0) ? 0.0 : -((double)op[13] / 7.0) * 34.0 * (1.0 - e->velocity);
            double bg = ol_to_gain((double)ol + kd + vd);
            if (bg <= 0.0) continue;
            int pslot = get_phase_slot_c(e, op[9], op[10], op[11], op[12], transpose, eff_f0, peg_key, cum_pitch);
            op_ph[i] = e->phase_vals[pslot];
            int kb = krs_offset_c(op[14], midi_note);
            int r1 = op[0] + kb; if (r1 > 99) r1 = 99;
            int r2 = op[1] + kb; if (r2 > 99) r2 = 99;
            int r3 = op[2] + kb; if (r3 > 99) r3 = 99;
            int r4 = op[3] + kb; if (r4 > 99) r4 = 99;
            uint64_t ek;
            double *eg = get_env_gain_c(e, r1, r2, r3, r4, op[4], op[5], op[6], op[7], &ek);
            double scale = is_carrier[i + 1] ? bg : bg * MAX_MOD_INDEX;
            op_amp[i] = (double *)malloc((size_t)n * sizeof(double));
            for (int k = 0; k < n; k++) op_amp[i][k] = scale * eg[k];
            op_out[i] = (double *)malloc((size_t)n * sizeof(double));
        }
        double *fb_buf = (double *)calloc((size_t)n, sizeof(double));
        double max_src = 0.0;
        double *sa = op_amp[alg->fb_src - 1];
        if (sa) {
            for (int k = 0; k < n; k++) { double a = fabs(sa[k]); if (a > max_src) max_src = a; }
        }
        double fb_scale = fb_rad / (max_src > 1e-6 ? max_src : 1.0);
        for (int pass = 0; pass < 8; pass++) {
            for (int op_idx = 6; op_idx >= 1; op_idx--) {
                int i = op_idx - 1;
                if (!op_amp[i]) continue;
                double *ph = op_ph[i];
                double *amp = op_amp[i];
                double *out = op_out[i];
                int has_mod = 0;
                for (int j = 0; j < alg->inc_cnt[op_idx]; j++) {
                    int s = alg->inc[op_idx][j] - 1;
                    if (!op_amp[s]) continue;
                    if (!has_mod) { memcpy(e->mod_buf, op_out[s], (size_t)n * sizeof(double)); has_mod = 1; }
                    else { for (int k = 0; k < n; k++) e->mod_buf[k] += op_out[s][k]; }
                }
                if (op_idx == alg->fb_dst) {
                    if (!has_mod) { for (int k = 0; k < n; k++) e->mod_buf[k] = fb_buf[k] * fb_scale; has_mod = 1; }
                    else { for (int k = 0; k < n; k++) e->mod_buf[k] += fb_buf[k] * fb_scale; }
                }
                if (has_mod) { for (int k = 0; k < n; k++) out[k] = amp[k] * fast_sin(ph[k] + e->mod_buf[k]); }
                else { for (int k = 0; k < n; k++) out[k] = amp[k] * fast_sin(ph[k]); }
            }
            double *fsrc = op_out[alg->fb_src - 1];
            fb_buf[0] *= 0.5;
            for (int k = 1; k < n; k++) fb_buf[k] = 0.5 * fb_buf[k] + 0.5 * fsrc[k - 1];
        }
        double inv_c = 1.0 / sqrt((double)alg->n_carriers);
        memset(e->mix_buf, 0, (size_t)n * sizeof(double));
        for (int c = 0; c < alg->n_carriers; c++) {
            double *co = op_out[alg->carriers[c] - 1];
            for (int k = 0; k < n; k++) e->mix_buf[k] += co[k];
        }
        for (int k = 0; k < n; k++) e->mix_buf[k] *= inv_c;
        free(fb_buf);
        for (int i = 0; i < 6; i++) {
            if (op_amp[i]) { free(op_amp[i]); free(op_out[i]); }
        }
        if (normalize_peak) {
            double pk = 0.0;
            for (int k = 0; k < n; k++) { double a = fabs(e->mix_buf[k]); if (a > pk) pk = a; }
            if (pk > 1e-8) { double g = 0.92 / pk; for (int k = 0; k < n; k++) e->mix_buf[k] *= g; }
        }
        return;
    }

    double *op_out_arr[6] = {NULL};
    uint64_t op_out_key[6] = {0};
    double *unit_out_arr[6] = {NULL};
    double scales[6] = {0.0};

    for (int op_idx = 6; op_idx >= 1; op_idx--) {
        int i = op_idx - 1;
        const int32_t *op = p + 11 + i * 20;
        int ol = op[8];
        if (ol <= 0) continue;
        double kd = kls_delta_c(op[15], op[16], op[17], op[18], op[19], midi_note);
        double vd = (e->vel_is_one || op[13] <= 0) ? 0.0 : -((double)op[13] / 7.0) * 34.0 * (1.0 - e->velocity);
        double bg = (kd == 0.0 && vd == 0.0) ? OL_GAIN_INT[ol > 99 ? 99 : ol] : ol_to_gain((double)ol + kd + vd);
        if (bg <= 0.0) continue;

        int is_c = is_carrier[op_idx];
        double scale = is_c ? bg : bg * MAX_MOD_INDEX;
        scales[i] = scale;

        int kb = krs_offset_c(op[14], midi_note);
        int r1 = op[0] + kb; if (r1 > 99) r1 = 99;
        int r2 = op[1] + kb; if (r2 > 99) r2 = 99;
        int r3 = op[2] + kb; if (r3 > 99) r3 = 99;
        int r4 = op[3] + kb; if (r4 > 99) r4 = 99;
        uint64_t env_key;
        double *env_gain = get_env_gain_c(e, r1, r2, r3, r4, op[4], op[5], op[6], op[7], &env_key);
        int pslot = get_phase_slot_c(e, op[9], op[10], op[11], op[12], transpose, eff_f0, peg_key, cum_pitch);
        uint64_t pkey = e->phase_keys[pslot];
        double *ph = e->phase_vals[pslot];

        int n_mods = 0;
        double *mod_ptrs[5];
        uint64_t mod_hash = 0x517CC1B727220A95ULL;
        for (int j = 0; j < alg->inc_cnt[op_idx]; j++) {
            int s_idx = alg->inc[op_idx][j];
            int si = s_idx - 1;
            if (op_out_arr[si]) {
                mod_ptrs[n_mods++] = op_out_arr[si];
                mod_hash = hash_u64(mod_hash, (uint64_t)s_idx);
                mod_hash = hash_u64(mod_hash, op_out_key[si]);
            }
        }

        int is_sfb = (fb_rad > 0.0 && op_idx == alg->fb_src);
        double *raw_sin = NULL;
        uint64_t raw_key;

        if (!is_sfb && n_mods == 0) {
            raw_key = hash_u64(0x101ULL, pkey);
            if (!e->unmod_valid[pslot]) {
                if (!e->unmod_sin_vals[pslot]) e->unmod_sin_vals[pslot] = slab_alloc_vec(e);
                double *us = e->unmod_sin_vals[pslot];
                for (int k = 0; k < n; k++) us[k] = fast_sin(ph[k]);
                e->unmod_valid[pslot] = 1;
            }
            raw_sin = e->unmod_sin_vals[pslot];
        } else {
            if (is_sfb) {
                raw_key = hash_u64(hash_u64(hash_u64(hash_u64(0x202ULL, pkey), env_key), (uint64_t)fb), mod_hash);
            } else {
                raw_key = hash_u64(hash_u64(0x303ULL, pkey), mod_hash);
            }
            int rslot;
            raw_sin = op_cache_lookup(e->raw_keys[i], e->raw_valid[i], e->raw_repl[i], e->raw_vals[i], raw_key, &rslot);
            if (!raw_sin) {
                if (!e->raw_vals[i][rslot]) e->raw_vals[i][rslot] = slab_alloc_vec(e);
                raw_sin = e->raw_vals[i][rslot];
                e->raw_valid[i][rslot] = 1;
                e->raw_keys[i][rslot] = raw_key;

                const double *mod_in = NULL;
                if (n_mods == 1) {
                    mod_in = mod_ptrs[0];
                } else if (n_mods > 1) {
                    double *mb = e->mod_buf;
                    const double *m0 = mod_ptrs[0], *m1 = mod_ptrs[1];
                    for (int k = 0; k < n; k++) mb[k] = m0[k] + m1[k];
                    for (int m = 2; m < n_mods; m++) {
                        const double *mm = mod_ptrs[m];
                        for (int k = 0; k < n; k++) mb[k] += mm[k];
                    }
                    mod_in = mb;
                }
                if (is_sfb) {
                    double *fbe = e->fb_env_buf;
                    for (int k = 0; k < n; k++) fbe[k] = fb_rad * env_gain[k];
                    dx7_self_fb_unit(ph, fbe, mod_in, n, fb_rad, raw_sin, e->fb_base_buf, e->fb_next_buf);
                } else {
                    for (int k = 0; k < n; k++) raw_sin[k] = fast_sin(ph[k] + mod_in[k]);
                }
            }
        }

        uint64_t ukey = hash_u64(raw_key, env_key);
        int uslot;
        double *uout = op_cache_lookup(e->unit_keys[i], e->unit_valid[i], e->unit_repl[i], e->unit_vals[i], ukey, &uslot);
        if (!is_c) {
            uint64_t okey = hash_u64(ukey, double_bits(scale));
            int oslot;
            double *oout = op_cache_lookup(e->out_keys[i], e->out_valid[i], e->out_repl[i], e->out_vals[i], okey, &oslot);
            if (!uout) {
                if (!e->unit_vals[i][uslot]) e->unit_vals[i][uslot] = slab_alloc_vec(e);
                uout = e->unit_vals[i][uslot];
                e->unit_valid[i][uslot] = 1;
                e->unit_keys[i][uslot] = ukey;
                if (!e->out_vals[i][oslot]) e->out_vals[i][oslot] = slab_alloc_vec(e);
                oout = e->out_vals[i][oslot];
                e->out_valid[i][oslot] = 1;
                e->out_keys[i][oslot] = okey;
                for (int k = 0; k < n; k++) {
                    double u = env_gain[k] * raw_sin[k];
                    uout[k] = u;
                    oout[k] = scale * u;
                }
            } else if (!oout) {
                if (!e->out_vals[i][oslot]) e->out_vals[i][oslot] = slab_alloc_vec(e);
                oout = e->out_vals[i][oslot];
                e->out_valid[i][oslot] = 1;
                e->out_keys[i][oslot] = okey;
                for (int k = 0; k < n; k++) oout[k] = scale * uout[k];
            }
            unit_out_arr[i] = uout;
            op_out_arr[i] = oout;
            op_out_key[i] = okey;
        } else {
            if (!uout) {
                if (!e->unit_vals[i][uslot]) e->unit_vals[i][uslot] = slab_alloc_vec(e);
                uout = e->unit_vals[i][uslot];
                e->unit_valid[i][uslot] = 1;
                e->unit_keys[i][uslot] = ukey;
                for (int k = 0; k < n; k++) uout[k] = env_gain[k] * raw_sin[k];
            }
            unit_out_arr[i] = uout;
        }
    }

    const double *c_ptrs[6];
    double c_weights[6];
    int nc = 0;
    double inv_c = 1.0 / sqrt((double)alg->n_carriers);
    for (int c = 0; c < alg->n_carriers; c++) {
        int ci = alg->carriers[c] - 1;
        if (unit_out_arr[ci]) {
            c_ptrs[nc] = unit_out_arr[ci];
            c_weights[nc] = scales[ci] * inv_c;
            nc++;
        }
    }
    dx7_mix_carriers(nc, c_ptrs, c_weights, n, e->mix_buf);
    if (normalize_peak) {
        double pk = 0.0;
        for (int k = 0; k < n; k++) { double a = fabs(e->mix_buf[k]); if (a > pk) pk = a; }
        if (pk > 1e-8) { double g = 0.92 / pk; for (int k = 0; k < n; k++) e->mix_buf[k] *= g; }
    }
}

void dx7_engine_render_into(DX7EngineC *e, const int32_t *p, int normalize_peak, double *out_buf) {
    dx7_engine_render_internal(e, p, normalize_peak);
    if (out_buf) memcpy(out_buf, e->mix_buf, (size_t)e->n_samples * sizeof(double));
}

double *dx7_engine_mix_ptr(DX7EngineC *e) {
    return e->mix_buf;
}

/* ---- 4-Frame SIMD STFT/Mel Perceptual Loss Kernels ---- */

double fast_loss_ds_c(
    const double *cand,
    int cand_len,
    int n,
    int hop,
    int n_frames,
    int n_mels,
    double target_rms,
    double mel_floor,
    double bin_hz,
    double inv_cent_scale,
    const double *stft_log_shift,
    const double *mel_lin_shift,
    const double *mel_log_tgt,
    const int32_t *mel_starts,
    const int32_t *mel_ends,
    const int32_t *mel_offsets,
    const double *mel_weights,
    const double *rms_env_tgt,
    const double *rms_env_centered,
    double rms_env_norm,
    int n_env_frames,
    const double *centroid_tgt,
    double *scratch_y,
    double *scratch_env
) {
    if (n <= 0 || n_frames <= 0 || n_mels <= 0 || n_env_frames <= 0) return 20.0;
    ensure_tables();
    init_plan_f(&PLANF_512, 512);
    int cpy = cand_len < n ? cand_len : n;
    double rms_sq = 0.0;
    for (int i = 0; i < cpy; i++) {
        double v = cand[i];
        rms_sq += v * v;
    }
    double c_rms = sqrt(rms_sq / (double)n);
    if (c_rms < 1e-7) return 20.0;
    float gain_f = (float)(target_rms / c_rms);

    float y_stack[16384];
    float *y32 = (n <= 16384) ? y_stack : (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < cpy; i++) y32[i] = (float)cand[i] * gain_f;
    for (int i = cpy; i < n; i++) y32[i] = 0.0f;
    (void)scratch_y;

    const int n_bins = 257;
    const float inv12_f = 1.0f / 12.0f;
    const float mf_f = (float)mel_floor;
    const float bhz_f = (float)bin_hz;
    const float ics_f = (float)inv_cent_scale;
    double stft_sum = 0.0, mel_lin_sum = 0.0, mel_log_sum = 0.0, cent_sum = 0.0;

#if defined(HAVE_VEC4)
    f32x4 re[256], im[256], mag[257];
    const f32x4 v_01 = v4_splat(0.1f);
    const f32x4 v_inv12 = v4_splat(inv12_f);
    const f32x4 v_mf = v4_splat(mf_f);
    const f32x4 v_zero = v4_splat(0.0f);
    for (int f0 = 0; f0 < n_frames; f0 += 4) {
        int cnt = n_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * hop, fidx[1] * hop, fidx[2] * hop, fidx[3] * hop };
        rfft_mag4_v4_into(&PLANF_512, y32, starts, n, re, im, mag);

        const double *sr0 = stft_log_shift + (size_t)fidx[0] * n_bins;
        const double *sr1 = stft_log_shift + (size_t)fidx[1] * n_bins;
        const double *sr2 = stft_log_shift + (size_t)fidx[2] * n_bins;
        const double *sr3 = stft_log_shift + (size_t)fidx[3] * n_bins;
        f32x4 s_acc = v_zero;
        f32x4 c_num = v_zero;
        f32x4 c_den = v4_splat(1e-8f);
        for (int b = 0; b < n_bins; b++) {
            f32x4 mv = mag[b];
            f32x4 tgt = {(float)sr0[b], (float)sr1[b], (float)sr2[b], (float)sr3[b]};
            s_acc += v4_abs(fast_logf4(mv + v_01) - tgt);
            c_num += mv * v4_splat((float)b * bhz_f);
            c_den += mv;
        }

        const double *mln0 = mel_lin_shift + (size_t)fidx[0] * n_mels;
        const double *mln1 = mel_lin_shift + (size_t)fidx[1] * n_mels;
        const double *mln2 = mel_lin_shift + (size_t)fidx[2] * n_mels;
        const double *mln3 = mel_lin_shift + (size_t)fidx[3] * n_mels;
        const double *mlg0 = mel_log_tgt + (size_t)fidx[0] * n_mels;
        const double *mlg1 = mel_log_tgt + (size_t)fidx[1] * n_mels;
        const double *mlg2 = mel_log_tgt + (size_t)fidx[2] * n_mels;
        const double *mlg3 = mel_log_tgt + (size_t)fidx[3] * n_mels;
        f32x4 mlin_acc = v_zero;
        f32x4 mlog_acc = v_zero;
        for (int m = 0; m < n_mels; m++) {
            int s = mel_starts[m];
            int e = mel_ends[m];
            const double *w = mel_weights + mel_offsets[m];
            f32x4 acc = v_zero;
            for (int b = s; b < e; b++) acc += mag[b] * v4_splat((float)w[b - s]);
            acc = v4_max(acc, v_zero);
            f32x4 tln = {(float)mln0[m], (float)mln1[m], (float)mln2[m], (float)mln3[m]};
            f32x4 tlg = {(float)mlg0[m], (float)mlg1[m], (float)mlg2[m], (float)mlg3[m]};
            mlin_acc += v4_abs(fast_logf4(acc + v_inv12) - tln);
            mlog_acc += v4_abs(fast_logf4(acc + v_mf) - tlg);
        }

        for (int v = 0; v < cnt; v++) {
            stft_sum += (double)s_acc[v];
            mel_lin_sum += (double)mlin_acc[v];
            mel_log_sum += (double)mlog_acc[v];
            float cn = (c_num[v] / c_den[v]) * ics_f;
            if (cn < 0.0f) cn = 0.0f;
            else if (cn > 1.0f) cn = 1.0f;
            cent_sum += fabs((double)cn - centroid_tgt[fidx[v]]);
        }
    }
#else
    float re[256][4], im[256][4], mag[257][4];
    for (int f0 = 0; f0 < n_frames; f0 += 4) {
        int cnt = n_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * hop, fidx[1] * hop, fidx[2] * hop, fidx[3] * hop };
        rfft_mag4_into(&PLANF_512, y32, starts, n, re, im, mag);

        const double *sr0 = stft_log_shift + (size_t)fidx[0] * n_bins;
        const double *sr1 = stft_log_shift + (size_t)fidx[1] * n_bins;
        const double *sr2 = stft_log_shift + (size_t)fidx[2] * n_bins;
        const double *sr3 = stft_log_shift + (size_t)fidx[3] * n_bins;
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c_num[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c_den[4] = {1e-8f, 1e-8f, 1e-8f, 1e-8f};
        for (int b = 0; b < n_bins; b++) {
            float fb_hz = (float)b * bhz_f;
            float tgt[4] = { (float)sr0[b], (float)sr1[b], (float)sr2[b], (float)sr3[b] };
            for (int v = 0; v < 4; v++) {
                float mv = mag[b][v];
                s_acc[v] += fabsf(fast_logf(mv + 0.1f) - tgt[v]);
                c_num[v] += mv * fb_hz;
                c_den[v] += mv;
            }
        }

        const double *mln0 = mel_lin_shift + (size_t)fidx[0] * n_mels;
        const double *mln1 = mel_lin_shift + (size_t)fidx[1] * n_mels;
        const double *mln2 = mel_lin_shift + (size_t)fidx[2] * n_mels;
        const double *mln3 = mel_lin_shift + (size_t)fidx[3] * n_mels;
        const double *mlg0 = mel_log_tgt + (size_t)fidx[0] * n_mels;
        const double *mlg1 = mel_log_tgt + (size_t)fidx[1] * n_mels;
        const double *mlg2 = mel_log_tgt + (size_t)fidx[2] * n_mels;
        const double *mlg3 = mel_log_tgt + (size_t)fidx[3] * n_mels;
        float mlin_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mlog_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int m = 0; m < n_mels; m++) {
            int s = mel_starts[m];
            int e = mel_ends[m];
            const double *w = mel_weights + mel_offsets[m];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = s; b < e; b++) {
                float wb = (float)w[b - s];
                for (int v = 0; v < 4; v++) acc[v] += mag[b][v] * wb;
            }
            float tln[4] = { (float)mln0[m], (float)mln1[m], (float)mln2[m], (float)mln3[m] };
            float tlg[4] = { (float)mlg0[m], (float)mlg1[m], (float)mlg2[m], (float)mlg3[m] };
            for (int v = 0; v < 4; v++) {
                float a = acc[v] > 0.0f ? acc[v] : 0.0f;
                mlin_acc[v] += fabsf(fast_logf(a + inv12_f) - tln[v]);
                mlog_acc[v] += fabsf(fast_logf(a + mf_f) - tlg[v]);
            }
        }

        for (int v = 0; v < cnt; v++) {
            stft_sum += (double)s_acc[v];
            mel_lin_sum += (double)mlin_acc[v];
            mel_log_sum += (double)mlog_acc[v];
            float cn = (c_num[v] / c_den[v]) * ics_f;
            if (cn < 0.0f) cn = 0.0f;
            else if (cn > 1.0f) cn = 1.0f;
            cent_sum += fabs((double)cn - centroid_tgt[fidx[v]]);
        }
    }
#endif

    double stft_l1 = stft_sum / (double)(n_frames * n_bins);
    double mel_lin_l1 = mel_lin_sum / (double)(n_frames * n_mels);
    double mel_log_l1 = mel_log_sum / (double)(n_frames * n_mels);
    double cent_l1 = cent_sum / (double)n_frames;

    const double inv128 = 1.0 / 128.0;
    double prev_blk = 0.0;
    int lim0 = 64 < n ? 64 : n;
    for (int i = 0; i < lim0; i++) prev_blk += (double)y32[i] * (double)y32[i];
    double e_peak = 0.0;
    for (int f = 0; f < n_env_frames; f++) {
        int off = (f + 1) * 64;
        double cur_blk = 0.0;
        int end = off + 64 <= n ? off + 64 : n;
        for (int i = off; i < end; i++) cur_blk += (double)y32[i] * (double)y32[i];
        double ev = sqrt((prev_blk + cur_blk) * inv128 + 1e-12);
        scratch_env[f] = ev;
        if (ev > e_peak) e_peak = ev;
        prev_blk = cur_blk;
    }
    if (y32 != y_stack) free(y32);

    double inv_peak = 1.0 / (e_peak + 1e-8);
    double env_l1_sum = 0.0, e_mean = 0.0;
    for (int f = 0; f < n_env_frames; f++) {
        double yn = scratch_env[f] * inv_peak;
        scratch_env[f] = yn;
        env_l1_sum += fabs(yn - rms_env_tgt[f]);
        e_mean += yn;
    }
    double env_l1 = env_l1_sum / (double)n_env_frames;
    e_mean /= (double)n_env_frames;
    double dot = 0.0, en_sq = 0.0;
    for (int f = 0; f < n_env_frames; f++) {
        double d = scratch_env[f] - e_mean;
        dot += d * rms_env_centered[f];
        en_sq += d * d;
    }
    double env_corr = dot / ((sqrt(en_sq) + 1e-8) * rms_env_norm);

    return 1.15 * mel_lin_l1 + 0.45 * mel_log_l1 + 2.80 * stft_l1 + 2.00 * env_l1 + 0.35 * (1.0 - env_corr) + 0.85 * cent_l1;
}

double full_loss_16k_c(
    const double *cand,
    int cand_len,
    int n,
    int n_short_frames,
    int n_long_frames,
    int n_mels,
    double target_rms,
    double p_floor,
    double bin_hz_long,
    double inv_cent_scale,
    const double *stft_short_shift,
    const double *stft_long_shift,
    const double *t_mel_lin_shift,
    const double *t_mel_p_log,
    const int32_t *mel_starts,
    const int32_t *mel_ends,
    const int32_t *mel_offsets,
    const double *mel_weights,
    const double *rms_env_tgt,
    int n_env_frames,
    const double *centroid_tgt,
    double *scratch_y,
    double *scratch_env
) {
    if (n <= 0 || n_short_frames <= 0 || n_long_frames <= 0 || n_mels <= 0 || n_env_frames <= 0) return 20.0;
    ensure_tables();
    init_plan_f(&PLANF_256, 256);
    init_plan_f(&PLANF_1024, 1024);
    int cpy = cand_len < n ? cand_len : n;
    double rms_sq = 0.0;
    for (int i = 0; i < cpy; i++) {
        double v = cand[i];
        rms_sq += v * v;
    }
    double c_rms = sqrt(rms_sq / (double)n);
    if (c_rms < 1e-7) return 20.0;
    float gain_f = (float)(target_rms / c_rms);

    float y_stack[24576];
    float *y32 = (n <= 24576) ? y_stack : (float *)malloc((size_t)n * sizeof(float));
    for (int i = 0; i < cpy; i++) y32[i] = (float)cand[i] * gain_f;
    for (int i = cpy; i < n; i++) y32[i] = 0.0f;
    (void)scratch_y;

    double short_sum = 0.0;
    const float inv12_f = 1.0f / 12.0f;
    const float pf_f = (float)p_floor;
    const float bhz_f = (float)bin_hz_long;
    const float ics_f = (float)inv_cent_scale;
    double long_sum = 0.0, mel_lin_sum = 0.0, p_mel_sum = 0.0, cent_sum = 0.0;

#if defined(HAVE_VEC4)
    f32x4 re_s[128], im_s[128], mag_s[129];
    const f32x4 v_01 = v4_splat(0.1f);
    const f32x4 v_inv12 = v4_splat(inv12_f);
    const f32x4 v_pf = v4_splat(pf_f);
    const f32x4 v_eps = v4_splat(1e-8f);
    const f32x4 v_zero = v4_splat(0.0f);
    for (int f0 = 0; f0 < n_short_frames; f0 += 4) {
        int cnt = n_short_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * 128, fidx[1] * 128, fidx[2] * 128, fidx[3] * 128 };
        rfft_mag4_v4_into(&PLANF_256, y32, starts, n, re_s, im_s, mag_s);

        const double *r0 = stft_short_shift + (size_t)fidx[0] * 129;
        const double *r1 = stft_short_shift + (size_t)fidx[1] * 129;
        const double *r2 = stft_short_shift + (size_t)fidx[2] * 129;
        const double *r3 = stft_short_shift + (size_t)fidx[3] * 129;
        f32x4 acc = v_zero;
        for (int b = 0; b < 129; b++) {
            f32x4 tgt = {(float)r0[b], (float)r1[b], (float)r2[b], (float)r3[b]};
            acc += v4_abs(fast_logf4(mag_s[b] + v_01) - tgt);
        }
        for (int v = 0; v < cnt; v++) short_sum += (double)acc[v];
    }

    f32x4 re_l[512], im_l[512], mag_l[513];
    for (int f0 = 0; f0 < n_long_frames; f0 += 4) {
        int cnt = n_long_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * 256, fidx[1] * 256, fidx[2] * 256, fidx[3] * 256 };
        rfft_mag4_v4_into(&PLANF_1024, y32, starts, n, re_l, im_l, mag_l);

        const double *r0 = stft_long_shift + (size_t)fidx[0] * 513;
        const double *r1 = stft_long_shift + (size_t)fidx[1] * 513;
        const double *r2 = stft_long_shift + (size_t)fidx[2] * 513;
        const double *r3 = stft_long_shift + (size_t)fidx[3] * 513;
        f32x4 l_acc = v_zero;
        f32x4 c_num = v_zero;
        f32x4 c_den = v_eps;
        for (int b = 0; b < 513; b++) {
            f32x4 mv = mag_l[b];
            f32x4 tgt = {(float)r0[b], (float)r1[b], (float)r2[b], (float)r3[b]};
            l_acc += v4_abs(fast_logf4(mv + v_01) - tgt);
            c_num += mv * v4_splat((float)b * bhz_f);
            c_den += mv;
        }

        const double *mln0 = t_mel_lin_shift + (size_t)fidx[0] * n_mels;
        const double *mln1 = t_mel_lin_shift + (size_t)fidx[1] * n_mels;
        const double *mln2 = t_mel_lin_shift + (size_t)fidx[2] * n_mels;
        const double *mln3 = t_mel_lin_shift + (size_t)fidx[3] * n_mels;
        const double *mp0 = t_mel_p_log + (size_t)fidx[0] * n_mels;
        const double *mp1 = t_mel_p_log + (size_t)fidx[1] * n_mels;
        const double *mp2 = t_mel_p_log + (size_t)fidx[2] * n_mels;
        const double *mp3 = t_mel_p_log + (size_t)fidx[3] * n_mels;
        f32x4 mlin_acc = v_zero;
        f32x4 pmel_acc = v_zero;
        for (int m = 0; m < n_mels; m++) {
            int s = mel_starts[m];
            int e = mel_ends[m];
            const double *w = mel_weights + mel_offsets[m];
            f32x4 acc = v_zero;
            for (int b = s; b < e; b++) acc += mag_l[b] * v4_splat((float)w[b - s]);
            acc = v4_max(acc, v_eps);
            f32x4 tln = {(float)mln0[m], (float)mln1[m], (float)mln2[m], (float)mln3[m]};
            f32x4 tmp = {(float)mp0[m], (float)mp1[m], (float)mp2[m], (float)mp3[m]};
            mlin_acc += v4_abs(fast_logf4(acc + v_inv12) - tln);
            pmel_acc += v4_abs(fast_logf4(acc + v_pf) - tmp);
        }

        for (int v = 0; v < cnt; v++) {
            long_sum += (double)l_acc[v];
            mel_lin_sum += (double)mlin_acc[v];
            p_mel_sum += (double)pmel_acc[v];
            float cn = (c_num[v] / c_den[v]) * ics_f;
            if (cn < 0.0f) cn = 0.0f;
            else if (cn > 1.0f) cn = 1.0f;
            cent_sum += fabs((double)cn - centroid_tgt[fidx[v]]);
        }
    }
#else
    float re_s[128][4], im_s[128][4], mag_s[129][4];
    for (int f0 = 0; f0 < n_short_frames; f0 += 4) {
        int cnt = n_short_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * 128, fidx[1] * 128, fidx[2] * 128, fidx[3] * 128 };
        rfft_mag4_into(&PLANF_256, y32, starts, n, re_s, im_s, mag_s);

        const double *r0 = stft_short_shift + (size_t)fidx[0] * 129;
        const double *r1 = stft_short_shift + (size_t)fidx[1] * 129;
        const double *r2 = stft_short_shift + (size_t)fidx[2] * 129;
        const double *r3 = stft_short_shift + (size_t)fidx[3] * 129;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < 129; b++) {
            float tgt[4] = { (float)r0[b], (float)r1[b], (float)r2[b], (float)r3[b] };
            for (int v = 0; v < 4; v++) acc[v] += fabsf(fast_logf(mag_s[b][v] + 0.1f) - tgt[v]);
        }
        for (int v = 0; v < cnt; v++) short_sum += (double)acc[v];
    }

    float re_l[512][4], im_l[512][4], mag_l[513][4];
    for (int f0 = 0; f0 < n_long_frames; f0 += 4) {
        int cnt = n_long_frames - f0;
        if (cnt > 4) cnt = 4;
        int fidx[4] = { f0, f0 + (cnt > 1 ? 1 : 0), f0 + (cnt > 2 ? 2 : 0), f0 + (cnt > 3 ? 3 : 0) };
        int starts[4] = { fidx[0] * 256, fidx[1] * 256, fidx[2] * 256, fidx[3] * 256 };
        rfft_mag4_into(&PLANF_1024, y32, starts, n, re_l, im_l, mag_l);

        const double *r0 = stft_long_shift + (size_t)fidx[0] * 513;
        const double *r1 = stft_long_shift + (size_t)fidx[1] * 513;
        const double *r2 = stft_long_shift + (size_t)fidx[2] * 513;
        const double *r3 = stft_long_shift + (size_t)fidx[3] * 513;
        float l_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c_num[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c_den[4] = {1e-8f, 1e-8f, 1e-8f, 1e-8f};
        for (int b = 0; b < 513; b++) {
            float fb_hz = (float)b * bhz_f;
            float tgt[4] = { (float)r0[b], (float)r1[b], (float)r2[b], (float)r3[b] };
            for (int v = 0; v < 4; v++) {
                float mv = mag_l[b][v];
                l_acc[v] += fabsf(fast_logf(mv + 0.1f) - tgt[v]);
                c_num[v] += mv * fb_hz;
                c_den[v] += mv;
            }
        }

        const double *mln0 = t_mel_lin_shift + (size_t)fidx[0] * n_mels;
        const double *mln1 = t_mel_lin_shift + (size_t)fidx[1] * n_mels;
        const double *mln2 = t_mel_lin_shift + (size_t)fidx[2] * n_mels;
        const double *mln3 = t_mel_lin_shift + (size_t)fidx[3] * n_mels;
        const double *mp0 = t_mel_p_log + (size_t)fidx[0] * n_mels;
        const double *mp1 = t_mel_p_log + (size_t)fidx[1] * n_mels;
        const double *mp2 = t_mel_p_log + (size_t)fidx[2] * n_mels;
        const double *mp3 = t_mel_p_log + (size_t)fidx[3] * n_mels;
        float mlin_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float pmel_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int m = 0; m < n_mels; m++) {
            int s = mel_starts[m];
            int e = mel_ends[m];
            const double *w = mel_weights + mel_offsets[m];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int b = s; b < e; b++) {
                float wb = (float)w[b - s];
                for (int v = 0; v < 4; v++) acc[v] += mag_l[b][v] * wb;
            }
            float tln[4] = { (float)mln0[m], (float)mln1[m], (float)mln2[m], (float)mln3[m] };
            float tmp[4] = { (float)mp0[m], (float)mp1[m], (float)mp2[m], (float)mp3[m] };
            for (int v = 0; v < 4; v++) {
                float mp = acc[v] > 1e-8f ? acc[v] : 1e-8f;
                mlin_acc[v] += fabsf(fast_logf(mp + inv12_f) - tln[v]);
                pmel_acc[v] += fabsf(fast_logf(mp + pf_f) - tmp[v]);
            }
        }

        for (int v = 0; v < cnt; v++) {
            long_sum += (double)l_acc[v];
            mel_lin_sum += (double)mlin_acc[v];
            p_mel_sum += (double)pmel_acc[v];
            float cn = (c_num[v] / c_den[v]) * ics_f;
            if (cn < 0.0f) cn = 0.0f;
            else if (cn > 1.0f) cn = 1.0f;
            cent_sum += fabs((double)cn - centroid_tgt[fidx[v]]);
        }
    }
#endif
    double mr_short = short_sum / (double)(n_short_frames * 129);
    double mr_long = long_sum / (double)(n_long_frames * 513);
    double mr_stft = 0.5 * (mr_short + mr_long);
    double mel_lin_l1 = mel_lin_sum / (double)(n_long_frames * n_mels);
    double p_mel_l1 = p_mel_sum / (double)(n_long_frames * n_mels);
    double cent_l1 = cent_sum / (double)n_long_frames;

    const double inv256 = 1.0 / 256.0;
    double prev_blk = 0.0;
    int lim0 = 128 < n ? 128 : n;
    for (int i = 0; i < lim0; i++) prev_blk += (double)y32[i] * (double)y32[i];
    double e_peak = 0.0;
    for (int f = 0; f < n_env_frames; f++) {
        int off = (f + 1) * 128;
        double cur_blk = 0.0;
        int end = off + 128 <= n ? off + 128 : n;
        for (int i = off; i < end; i++) cur_blk += (double)y32[i] * (double)y32[i];
        double ev = sqrt((prev_blk + cur_blk) * inv256 + 1e-12);
        scratch_env[f] = ev;
        if (ev > e_peak) e_peak = ev;
        prev_blk = cur_blk;
    }
    if (y32 != y_stack) free(y32);

    double inv_peak = 1.0 / (e_peak + 1e-8);
    double env_l1_sum = 0.0;
    for (int f = 0; f < n_env_frames; f++) {
        env_l1_sum += fabs(scratch_env[f] * inv_peak - rms_env_tgt[f]);
    }
    double env_l1 = env_l1_sum / (double)n_env_frames;

    return 1.15 * mel_lin_l1 + 0.45 * p_mel_l1 + 2.60 * mr_stft + 2.20 * env_l1 + 0.90 * cent_l1;
}

/* Fused single-call render + 8 kHz fast loss (zero Python overhead!) */
double dx7_engine_eval_fast_c(
    DX7EngineC *e,
    const int32_t *patch_ints,
    int n,
    int hop,
    int n_frames,
    int n_mels,
    double target_rms,
    double mel_floor,
    double bin_hz,
    double inv_cent_scale,
    const double *stft_log_shift,
    const double *mel_lin_shift,
    const double *mel_log_tgt,
    const int32_t *mel_starts,
    const int32_t *mel_ends,
    const int32_t *mel_offsets,
    const double *mel_weights,
    const double *rms_env_tgt,
    const double *rms_env_centered,
    double rms_env_norm,
    int n_env_frames,
    const double *centroid_tgt,
    double *scratch_y,
    double *scratch_env
) {
    dx7_engine_render_internal(e, patch_ints, 0);
    return fast_loss_ds_c(
        e->mix_buf, e->n_samples, n, hop, n_frames, n_mels,
        target_rms, mel_floor, bin_hz, inv_cent_scale,
        stft_log_shift, mel_lin_shift, mel_log_tgt,
        mel_starts, mel_ends, mel_offsets, mel_weights,
        rms_env_tgt, rms_env_centered, rms_env_norm, n_env_frames,
        centroid_tgt, scratch_y, scratch_env
    );
}

/* Fused single-call render + 16 kHz full loss (zero Python overhead!) */
double dx7_engine_eval_full_c(
    DX7EngineC *e,
    const int32_t *patch_ints,
    int n,
    int n_short_frames,
    int n_long_frames,
    int n_mels,
    double target_rms,
    double p_floor,
    double bin_hz_long,
    double inv_cent_scale,
    const double *stft_short_shift,
    const double *stft_long_shift,
    const double *t_mel_lin_shift,
    const double *t_mel_p_log,
    const int32_t *mel_starts,
    const int32_t *mel_ends,
    const int32_t *mel_offsets,
    const double *mel_weights,
    const double *rms_env_tgt,
    int n_env_frames,
    const double *centroid_tgt,
    double *scratch_y,
    double *scratch_env
) {
    dx7_engine_render_internal(e, patch_ints, 0);
    return full_loss_16k_c(
        e->mix_buf, e->n_samples, n, n_short_frames, n_long_frames, n_mels,
        target_rms, p_floor, bin_hz_long, inv_cent_scale,
        stft_short_shift, stft_long_shift, t_mel_lin_shift, t_mel_p_log,
        mel_starts, mel_ends, mel_offsets, mel_weights,
        rms_env_tgt, n_env_frames, centroid_tgt, scratch_y, scratch_env
    );
}
