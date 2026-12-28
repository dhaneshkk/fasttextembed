#ifndef FTE_KERNELS_H
#define FTE_KERNELS_H
#include <stddef.h>
#include "fp16.h"

/* All matrices are row-major. "Packed" means 16-column panels (see pack.h):
 *   Bp[nb*K*16 + k*16 + j] = B[k, nb*16 + j],  N a multiple of 16.
 *
 * Each kernel exists once per instruction set (kernels_impl.h). The best one this CPU
 * supports is chosen at run time, so one portable binary is both fast and safe everywhere:
 * no -march=native, and no illegal-instruction crash on a CPU older than the build host. */
typedef struct {
    const char *name;           /* "scalar", "avx2", "neon", "neon+fp16" */
    int fp16_accum;             /* weight matmul accumulates in fp16 (A is converted first) */

    /* C[M,N] = A[M,K] * B, B packed fp16, output panels [nb0,nb1) only.
     * A is fp32, or fp16 (via f2h) when fp16_accum is set. */
    void (*matmul)(const void *A, const fte_f16 *Bp, float *C, int M, int K, int N, int nb0, int nb1);
    /* C[M,N] = A[M,K] * B, B packed fp32; rows of A and C are lda/ldc apart. */
    void (*matmul_f32)(const float *A, size_t lda, const float *Bp, float *C, size_t ldc,
                       int M, int K, int N);
    void (*h2f)(float *dst, const fte_f16 *src, size_t n);
    void (*f2h)(fte_f16 *dst, const float *src, size_t n);  /* NULL unless fp16_accum */

    void (*add_bias)(float *C, const float *bias, int M, int N);          /* C[m,n] += bias[n] */
    /* LayerNorm over D with gamma g, beta b (population variance), in place */
    void (*layernorm)(float *X, const float *g, const float *b, int M, int D, float eps);
    /* OUT = LayerNorm(X + skip + bias); OUT may alias skip */
    void (*skip_layernorm)(const float *X, const float *skip, const float *bias,
                           const float *g, const float *b, float *OUT, int M, int D, float eps);
    void (*fastgelu)(float *X, const float *bias, int M, int D);          /* FastGelu(x + bias) */
    /* softmax over each row's first `valid` entries, rest set to 0 */
    void (*softmax)(float *X, int rows, int cols, int valid);
} fte_kernels;

/* Best kernels for this CPU. Thread-safe. FTE_ISA=<name> forces a slower set (for tests);
 * a set this CPU cannot run is never returned. */
const fte_kernels *fte_kernels_get(void);

/* i-th set this CPU can run, slowest first; NULL past the end. For tests. */
const fte_kernels *fte_kernels_at(int i);

#endif
