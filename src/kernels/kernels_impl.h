/* Kernel bodies, included once per instruction set by kernels.c (no include guard).
 *
 * The includer defines FTE_FN(name) (a per-ISA symbol suffix) and one of
 * FTE_ISA_AVX2 / FTE_ISA_NEON / neither (portable C). */

#if defined(FTE_ISA_AVX2)
#define VW 8
#define V __m256
#define VLOAD(p)       _mm256_loadu_ps(p)
#define VSTORE(p, v)   _mm256_storeu_ps(p, v)
#define VSET(x)        _mm256_set1_ps(x)
#define VADD(a, b)     _mm256_add_ps(a, b)
#define VSUB(a, b)     _mm256_sub_ps(a, b)
#define VMUL(a, b)     _mm256_mul_ps(a, b)
#define VDIV(a, b)     _mm256_div_ps(a, b)
#define VMIN(a, b)     _mm256_min_ps(a, b)
#define VMAX(a, b)     _mm256_max_ps(a, b)
#define VFMA(acc, a, b)  _mm256_fmadd_ps(a, b, acc)     /* acc + a*b */
#define VFMS(acc, a, b)  _mm256_fnmadd_ps(a, b, acc)    /* acc - a*b */
#define VROUND(a)      _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
#define VPOW2(k)       _mm256_castsi256_ps(_mm256_slli_epi32( \
                           _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23))
#define VLOADH(p)      _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
static inline float FTE_FN(hsum)(V v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
#elif defined(FTE_ISA_NEON)
#define VW 4
#define V float32x4_t
#define VLOAD(p)       vld1q_f32(p)
#define VSTORE(p, v)   vst1q_f32(p, v)
#define VSET(x)        vdupq_n_f32(x)
#define VADD(a, b)     vaddq_f32(a, b)
#define VSUB(a, b)     vsubq_f32(a, b)
#define VMUL(a, b)     vmulq_f32(a, b)
#define VDIV(a, b)     vdivq_f32(a, b)
#define VMIN(a, b)     vminq_f32(a, b)
#define VMAX(a, b)     vmaxq_f32(a, b)
#define VFMA(acc, a, b)  vfmaq_f32(acc, a, b)
#define VFMS(acc, a, b)  vfmsq_f32(acc, a, b)
#define VROUND(a)      vrndnq_f32(a)
#define VPOW2(k)       vreinterpretq_f32_s32(vshlq_n_s32( \
                           vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)), 23))
#define VLOADH(p)      vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)))
static inline float FTE_FN(hsum)(V v) { return vaddvq_f32(v); }
#endif

#ifdef VW
/* exp (fp32, ~1e-6 rel error): exp(x) = 2^k * e^r, r = x - k*ln2, e^r by Horner. */
static inline V FTE_FN(vexp)(V x) {
    x = VMIN(VMAX(x, VSET(-87.0f)), VSET(87.0f));
    V k = VROUND(VMUL(x, VSET(1.4426950408f)));
    V r = VFMS(x, k, VSET(0.6931471805f));
    V p = VSET(0.0083333337f);
    p = VFMA(VSET(0.041666668f), p, r);
    p = VFMA(VSET(0.16666667f), p, r);
    p = VFMA(VSET(0.5f), p, r);
    p = VFMA(VSET(1.0f), p, r);
    p = VFMA(VSET(1.0f), p, r);
    return VMUL(p, VPOW2(k));
}
#endif

static void FTE_FN(h2f)(float *dst, const fte_f16 *src, size_t n) {
    size_t i = 0;
#ifdef VW
    for (; i + VW <= n; i += VW) VSTORE(dst + i, VLOADH(src + i));
#endif
    for (; i < n; i++) dst[i] = fte_h2f(src[i]);
}

/* One tile: R (1..4, a compile-time constant after inlining) rows by one 16-column panel.
 * Accumulation is fp32 and ascends in k, so the result does not depend on R. */
#ifdef VW
#define NV (16 / VW)
#define TILE_BODY(LOADB)                                                                   \
    V c[4][NV];                                                                            \
    for (int r = 0; r < R; r++) for (int v = 0; v < NV; v++) c[r][v] = VSET(0.0f);         \
    for (int k = 0; k < K; k++, bp += 16) {                                                \
        V b[NV];                                                                           \
        for (int v = 0; v < NV; v++) b[v] = LOADB(bp + v * VW);                            \
        for (int r = 0; r < R; r++) {                                                      \
            V va = VSET(A[(size_t)r * lda + k]);                                           \
            for (int v = 0; v < NV; v++) c[r][v] = VFMA(c[r][v], va, b[v]);                \
        }                                                                                  \
    }                                                                                      \
    for (int r = 0; r < R; r++)                                                            \
        for (int v = 0; v < NV; v++) VSTORE(C + (size_t)r * ldc + v * VW, c[r][v]);
#else
#define TILE_BODY(LOADB)                                                                   \
    float c[4][16] = {{0}};                                                                \
    for (int k = 0; k < K; k++, bp += 16) {                                                \
        float b[16];                                                                       \
        for (int j = 0; j < 16; j++) b[j] = LOADB(bp + j);                                 \
        for (int r = 0; r < R; r++) {                                                      \
            float a = A[(size_t)r * lda + k];                                              \
            for (int j = 0; j < 16; j++) c[r][j] += a * b[j];                              \
        }                                                                                  \
    }                                                                                      \
    for (int r = 0; r < R; r++)                                                            \
        for (int j = 0; j < 16; j++) C[(size_t)r * ldc + j] = c[r][j];
#define VLOAD(p)  (*(p))
#endif

static FTE_INLINE void FTE_FN(tile_f)(const float *A, size_t lda, const float *bp,
                                      float *C, size_t ldc, int K, const int R) {
    TILE_BODY(VLOAD)
}

#ifdef VW
static FTE_INLINE void FTE_FN(tile_h)(const float *A, size_t lda, const fte_f16 *bp,
                                      float *C, size_t ldc, int K, const int R) {
    TILE_BODY(VLOADH)
}
static void FTE_FN(matmul)(const void *Av, const fte_f16 *Bp, float *C,
                           int M, int K, int N, int nb0, int nb1) {
    const float *A = Av;
    int m = 0;
    for (; m + 4 <= M; m += 4)
        for (int nb = nb0; nb < nb1; nb++)
            FTE_FN(tile_h)(A + (size_t)m * K, (size_t)K, Bp + (size_t)nb * K * 16,
                           C + (size_t)m * N + nb * 16, (size_t)N, K, 4);
    for (; m < M; m++)
        for (int nb = nb0; nb < nb1; nb++)
            FTE_FN(tile_h)(A + (size_t)m * K, (size_t)K, Bp + (size_t)nb * K * 16,
                           C + (size_t)m * N + nb * 16, (size_t)N, K, 1);
}
#else
/* Without hardware fp16 conversion, widening the weights dominates. Widen a small block once
 * and reuse it for every row. k still ascends, so results match the tiled form exactly. */
#define KBLOCK 64
static void FTE_FN(matmul)(const void *Av, const fte_f16 *Bp, float *C,
                           int M, int K, int N, int nb0, int nb1) {
    const float *A = Av;
    float b[KBLOCK * 16];
    for (int nb = nb0; nb < nb1; nb++) {
        for (int m = 0; m < M; m++)
            for (int j = 0; j < 16; j++) C[(size_t)m * N + nb * 16 + j] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += KBLOCK) {
            int kn = K - k0 < KBLOCK ? K - k0 : KBLOCK;
            FTE_FN(h2f)(b, Bp + ((size_t)nb * K + k0) * 16, (size_t)kn * 16);
            for (int m = 0; m < M; m++) {
                const float *a = A + (size_t)m * K + k0;
                float *o = C + (size_t)m * N + nb * 16, c[16];
                for (int j = 0; j < 16; j++) c[j] = o[j];
                for (int k = 0; k < kn; k++)
                    for (int j = 0; j < 16; j++) c[j] += a[k] * b[k * 16 + j];
                for (int j = 0; j < 16; j++) o[j] = c[j];
            }
        }
    }
}
#undef KBLOCK
#endif

static void FTE_FN(matmul_f32)(const float *A, size_t lda, const float *Bp, float *C, size_t ldc,
                               int M, int K, int N) {
    int m = 0;
    for (; m + 4 <= M; m += 4)
        for (int nb = 0; nb < N / 16; nb++)
            FTE_FN(tile_f)(A + (size_t)m * lda, lda, Bp + (size_t)nb * K * 16,
                           C + (size_t)m * ldc + nb * 16, ldc, K, 4);
    for (; m < M; m++)
        for (int nb = 0; nb < N / 16; nb++)
            FTE_FN(tile_f)(A + (size_t)m * lda, lda, Bp + (size_t)nb * K * 16,
                           C + (size_t)m * ldc + nb * 16, ldc, K, 1);
}

static void FTE_FN(add_bias)(float *C, const float *bias, int M, int N) {
    for (int m = 0; m < M; m++) {
        float *row = C + (size_t)m * N;
        int n = 0;
#ifdef VW
        for (; n + VW <= N; n += VW) VSTORE(row + n, VADD(VLOAD(row + n), VLOAD(bias + n)));
#endif
        for (; n < N; n++) row[n] += bias[n];
    }
}

static inline void FTE_FN(layernorm_row)(float *o, const float *g, const float *b, int D, float eps) {
    int d = 0;
    float mean = 0.0f, var = 0.0f;
#ifdef VW
    V vs = VSET(0.0f);
    for (; d + VW <= D; d += VW) vs = VADD(vs, VLOAD(o + d));
    mean = FTE_FN(hsum)(vs);
#endif
    for (; d < D; d++) mean += o[d];
    mean /= (float)D;
    d = 0;
#ifdef VW
    V vm = VSET(mean), vv = VSET(0.0f);
    for (; d + VW <= D; d += VW) { V t = VSUB(VLOAD(o + d), vm); vv = VFMA(vv, t, t); }
    var = FTE_FN(hsum)(vv);
#endif
    for (; d < D; d++) { float t = o[d] - mean; var += t * t; }
    var /= (float)D;
    float inv = 1.0f / sqrtf(var + eps);
    d = 0;
#ifdef VW
    V vinv = VSET(inv);
    for (; d + VW <= D; d += VW) {
        V t = VMUL(VSUB(VLOAD(o + d), vm), vinv);
        VSTORE(o + d, VFMA(VLOAD(b + d), t, VLOAD(g + d)));
    }
#endif
    for (; d < D; d++) o[d] = (o[d] - mean) * inv * g[d] + b[d];
}

static void FTE_FN(layernorm)(float *X, const float *g, const float *b, int M, int D, float eps) {
    for (int m = 0; m < M; m++) FTE_FN(layernorm_row)(X + (size_t)m * D, g, b, D, eps);
}

static void FTE_FN(skip_layernorm)(const float *X, const float *skip, const float *bias,
                                   const float *g, const float *b, float *OUT,
                                   int M, int D, float eps) {
    for (int m = 0; m < M; m++) {
        const float *xr = X + (size_t)m * D, *sr = skip + (size_t)m * D;
        float *o = OUT + (size_t)m * D;
        int d = 0;
#ifdef VW
        for (; d + VW <= D; d += VW)
            VSTORE(o + d, VADD(VADD(VLOAD(xr + d), VLOAD(sr + d)), VLOAD(bias + d)));
#endif
        for (; d < D; d++) o[d] = xr[d] + sr[d] + bias[d];
        FTE_FN(layernorm_row)(o, g, b, D, eps);
    }
}

static void FTE_FN(fastgelu)(float *X, const float *bias, int M, int D) {
    for (int m = 0; m < M; m++) {
        float *row = X + (size_t)m * D;
        int d = 0;
#ifdef VW
        const V one = VSET(1.0f);
        for (; d + VW <= D; d += VW) {
            V x = VADD(VLOAD(row + d), VLOAD(bias + d));
            V inner = VFMA(x, VSET(FTE_GELU_A), VMUL(VMUL(x, x), x));      /* x + A x^3 */
            V e = FTE_FN(vexp)(VMUL(VMUL(VSET(FTE_GELU_C), inner), VSET(2.0f)));
            V t = VDIV(VSUB(e, one), VADD(e, one));                         /* tanh */
            VSTORE(row + d, VMUL(VMUL(VSET(0.5f), x), VADD(one, t)));
        }
#endif
        for (; d < D; d++) {
            float x = row[d] + bias[d];
            float t = FTE_GELU_C * (x + FTE_GELU_A * x * x * x);
            row[d] = 0.5f * x * (1.0f + tanhf(t));
        }
    }
}

static void FTE_FN(softmax)(float *X, int rows, int cols, int valid) {
    for (int r = 0; r < rows; r++) {
        float *row = X + (size_t)r * cols, mx = row[0], sum = 0.0f;
        int c;
        for (c = 1; c < valid; c++) if (row[c] > mx) mx = row[c];
        c = 0;
#ifdef VW
        V vs = VSET(0.0f), vm = VSET(mx);
        for (; c + VW <= valid; c += VW) {
            V e = FTE_FN(vexp)(VSUB(VLOAD(row + c), vm));
            VSTORE(row + c, e);
            vs = VADD(vs, e);
        }
        sum = FTE_FN(hsum)(vs);
#endif
        for (; c < valid; c++) { row[c] = expf(row[c] - mx); sum += row[c]; }
        float inv = 1.0f / sum;
        for (c = 0; c < valid; c++) row[c] *= inv;
        for (; c < cols; c++) row[c] = 0.0f;
    }
}

#undef VW
#undef NV
#undef V
#undef VLOAD
#undef VLOADH
#undef VSTORE
#undef VSET
#undef VADD
#undef VSUB
#undef VMUL
#undef VDIV
#undef VMIN
#undef VMAX
#undef VFMA
#undef VFMS
#undef VROUND
#undef VPOW2
#undef TILE_BODY
