#include "kernels.h"
#include "config.h"
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define FTE_INLINE inline __attribute__((always_inline))
#define FTE_CAT_(a, b) a##_##b
#define FTE_CAT(a, b) FTE_CAT_(a, b)

/* ---- portable C --------------------------------------------------------------------- */
#define FTE_FN(n) FTE_CAT(n, scalar)
#include "kernels_impl.h"
#undef FTE_FN
static const fte_kernels k_scalar = {
    "scalar", 0, matmul_scalar, matmul_f32_scalar, h2f_scalar, NULL, add_bias_scalar,
    layernorm_scalar, skip_layernorm_scalar, fastgelu_scalar, softmax_scalar};

/* ---- x86: AVX2 + FMA + F16C, compiled in regardless of the build flags -------------- */
#if defined(__x86_64__)
#define FTE_HAVE_AVX2 1
#include <cpuid.h>
#include <immintrin.h>
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
#else
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#endif
#define FTE_ISA_AVX2
#define FTE_FN(n) FTE_CAT(n, avx2)
#include "kernels_impl.h"
#undef FTE_FN
#undef FTE_ISA_AVX2
#if defined(__clang__)
#pragma clang attribute pop
#else
#pragma GCC pop_options
#endif
static const fte_kernels k_avx2 = {
    "avx2", 0, matmul_avx2, matmul_f32_avx2, h2f_avx2, NULL, add_bias_avx2,
    layernorm_avx2, skip_layernorm_avx2, fastgelu_avx2, softmax_avx2};

static int cpu_has_avx2(void) {
    unsigned a, b, c, d, lo, hi;
    const unsigned need = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29); /* FMA OSXSAVE AVX F16C */
    if (!__get_cpuid(1, &a, &b, &c, &d) || (c & need) != need) return 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 6) != 6) return 0;                      /* OS saves the ymm registers */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b >> 5) & 1;                              /* AVX2 */
}
#endif

/* ---- ARM64: NEON is baseline; fp16 arithmetic (Armv8.2+) is optional ---------------- */
#if defined(__aarch64__)
#define FTE_HAVE_NEON 1
#include <arm_neon.h>
#define FTE_ISA_NEON
#define FTE_FN(n) FTE_CAT(n, neon)
#include "kernels_impl.h"
#undef FTE_FN
#undef FTE_ISA_NEON
static const fte_kernels k_neon = {
    "neon", 0, matmul_neon, matmul_f32_neon, h2f_neon, NULL, add_bias_neon,
    layernorm_neon, skip_layernorm_neon, fastgelu_neon, softmax_neon};

/* The fp16-accumulating matmul can be compiled if the build already targets such a CPU
 * (e.g. Apple Silicon) or if the compiler can enable it for a few functions (GCC). */
#if !defined(FTE_FP32_ACCUM) && \
    (defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || (defined(__GNUC__) && !defined(__clang__)))
#define FTE_HAVE_FP16 1
#if !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define FTE_FP16_PRAGMA 1
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+fp16")
#endif
static inline void store_h2f(float *dst, float16x8_t v) {
    vst1q_f32(dst, vcvt_f32_f16(vget_low_f16(v)));
    vst1q_f32(dst + 4, vcvt_f32_f16(vget_high_f16(v)));
}
static FTE_INLINE void tile_fp16(const float16_t *A, size_t lda, const float16_t *bp, float *C,
                                 size_t ldc, int K, const int R) {
    float16x8_t lo[4], hi[4];
    for (int r = 0; r < R; r++) lo[r] = hi[r] = vdupq_n_f16(0);
    for (int k = 0; k < K; k++, bp += 16) {
        float16x8_t bl = vld1q_f16(bp), bh = vld1q_f16(bp + 8);
        for (int r = 0; r < R; r++) {
            float16x8_t a = vdupq_n_f16(A[(size_t)r * lda + k]);
            lo[r] = vfmaq_f16(lo[r], bl, a);
            hi[r] = vfmaq_f16(hi[r], bh, a);
        }
    }
    for (int r = 0; r < R; r++) {
        store_h2f(C + (size_t)r * ldc, lo[r]);
        store_h2f(C + (size_t)r * ldc + 8, hi[r]);
    }
}
/* fp16-ACCUMULATE variant (matches ONNX Runtime MLAS HalfGemmKernelNeon): 8-wide FMA, about
 * 2x the fp32 kernel per core, at slightly lower precision. */
static void matmul_fp16(const void *Av, const fte_f16 *Bv, float *C,
                        int M, int K, int N, int nb0, int nb1) {
    const float16_t *A = Av, *Bp = (const float16_t *)Bv;
    int m = 0;
    for (; m + 4 <= M; m += 4)
        for (int nb = nb0; nb < nb1; nb++)
            tile_fp16(A + (size_t)m * K, (size_t)K, Bp + (size_t)nb * K * 16,
                      C + (size_t)m * N + nb * 16, (size_t)N, K, 4);
    for (; m < M; m++)
        for (int nb = nb0; nb < nb1; nb++)
            tile_fp16(A + (size_t)m * K, (size_t)K, Bp + (size_t)nb * K * 16,
                      C + (size_t)m * N + nb * 16, (size_t)N, K, 1);
}
static void f2h_fp16(fte_f16 *dst, const float *src, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    for (; i < n; i++) { float16_t h = (float16_t)src[i]; memcpy(dst + i, &h, 2); }
}
#ifdef FTE_FP16_PRAGMA
#pragma GCC pop_options
#endif
static const fte_kernels k_fp16 = {
    "neon+fp16", 1, matmul_fp16, matmul_f32_neon, h2f_neon, f2h_fp16, add_bias_neon,
    layernorm_neon, skip_layernorm_neon, fastgelu_neon, softmax_neon};

#if defined(__linux__)
#include <sys/auxv.h>
static int cpu_has_fp16(void) { return (getauxval(AT_HWCAP) >> 10) & 1; }  /* HWCAP_ASIMDHP */
#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static int cpu_has_fp16(void) { return 1; }   /* the build's baseline already requires it */
#else
static int cpu_has_fp16(void) { return 0; }
#endif
#endif
#endif /* __aarch64__ */

/* ---- dispatch ----------------------------------------------------------------------- */
const fte_kernels *fte_kernels_at(int i) {
    const fte_kernels *have[3];
    int n = 0;
    have[n++] = &k_scalar;
#ifdef FTE_HAVE_AVX2
    if (cpu_has_avx2()) have[n++] = &k_avx2;
#endif
#ifdef FTE_HAVE_NEON
    have[n++] = &k_neon;
#endif
#ifdef FTE_HAVE_FP16
    if (cpu_has_fp16()) have[n++] = &k_fp16;
#endif
    return i >= 0 && i < n ? have[i] : NULL;
}

const fte_kernels *fte_kernels_get(void) {
    static _Atomic(const fte_kernels *) chosen;
    const fte_kernels *k = atomic_load_explicit(&chosen, memory_order_acquire);
    if (k) return k;
    const char *want = getenv("FTE_ISA");
    const fte_kernels *c;
    for (int i = 0; (c = fte_kernels_at(i)); i++) {
        k = c;
        if (want && strcmp(want, c->name) == 0) break;
    }
    atomic_store_explicit(&chosen, k, memory_order_release);  /* idempotent if raced */
    return k;
}
