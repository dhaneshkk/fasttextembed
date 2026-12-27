#include "tensor.h"
#include "kernels/kernels.h"
#include "test_util.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

static int approx(float a, float b, float tol) { return fabsf(a - b) <= tol; }

static void test_arena(void) {
    fte_arena a;
    CHECK(fte_arena_init(&a, 1 << 20) == 0);
    float *p = fte_arena_alloc(&a, 100);
    CHECK(p);
    CHECK(((uintptr_t)p % 64) == 0);
    float *q = fte_arena_alloc(&a, 10);
    CHECK(((uintptr_t)q % 64) == 0);
    CHECK(q >= p + 100);
    fte_arena_reset(&a);
    float *r = fte_arena_alloc(&a, 5);
    CHECK(r == p);
    fte_arena_free(&a);
}

static void test_layernorm(const fte_kernels *k) {
    float x[6] = {1, 2, 3, 4, 5, 6}; /* [2,3] */
    float g[3] = {1, 1, 1}, b[3] = {0, 0, 0};
    k->layernorm(x, g, b, 2, 3, 1e-12f);
    CHECK(approx(x[0], -1.224745f, 1e-4f));
    CHECK(approx(x[1], 0.0f, 1e-4f));
    CHECK(approx(x[2], 1.224745f, 1e-4f));
}

static void test_fastgelu(const fte_kernels *k) {
    float x[9], bias[9] = {0};
    for (int i = 0; i < 9; i++) x[i] = 1.0f;   /* covers the vector body and the scalar tail */
    k->fastgelu(x, bias, 1, 9);
    for (int i = 0; i < 9; i++) CHECK(approx(x[i], 0.8411920f, 1e-5f));
}

static void test_softmax(const fte_kernels *k) {
    float x[4] = {1, 1, 1, 1};
    k->softmax(x, 1, 4, 2);
    CHECK(approx(x[0], 0.5f, 1e-6f));
    CHECK(approx(x[1], 0.5f, 1e-6f));
    CHECK(x[2] == 0.0f && x[3] == 0.0f);
    float y[33], sum = 0;
    for (int i = 0; i < 33; i++) y[i] = (float)i * 3.0f - 300.0f;
    k->softmax(y, 1, 33, 33);
    for (int i = 0; i < 33; i++) sum += y[i];
    CHECK(approx(sum, 1.0f, 1e-5f));
    CHECK(approx(y[31] / y[32], 0.0497871f, 1e-5f));  /* e^-3 */
}

/* both matmuls against the textbook triple loop, for every row remainder */
static void test_matmul(const fte_kernels *k) {
    enum { K = 70, N = 48 };
    static float A[9 * K], Af[K * N], C[9 * N], C2[9 * N];
    static fte_f16 Bh[K * N], Ah[9 * K];
    unsigned seed = 1;
#define RND() (seed = seed * 1103515245u + 12345u, (float)(seed >> 16 & 255) / 256.0f - 0.5f)
    for (int i = 0; i < 9 * K; i++) A[i] = RND();
    for (int i = 0; i < K * N; i++) {              /* fp16 values in [-1,1), exactly known */
        Bh[i] = (fte_f16)((seed = seed * 1103515245u + 12345u) >> 16 & 0xBBFF);
        Af[i] = fte_h2f(Bh[i]);
    }
    for (int M = 1; M <= 9; M++) {
        const void *src = A;
        if (k->fp16_accum) { k->f2h(Ah, A, (size_t)M * K); src = Ah; }
        memset(C, 0, sizeof C);
        k->matmul(src, Bh, C, M, K, N, 0, 1);      /* in two panel ranges, as the pool does */
        k->matmul(src, Bh, C, M, K, N, 1, N / 16);
        k->matmul_f32(A, K, Af, C2, N, M, K, N);
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                double want = 0;
                for (int q = 0; q < K; q++)
                    want += (double)A[m * K + q] * Af[(n / 16 * K + q) * 16 + n % 16];
                CHECK(approx(C[m * N + n], (float)want, k->fp16_accum ? 5e-2f : 1e-5f));
                CHECK(approx(C2[m * N + n], (float)want, 1e-5f));
            }
    }
}

static void test_h2f(const fte_kernels *k) {
    static fte_f16 h[65536];
    static float f[65536];
    for (int i = 0; i < 65536; i++) h[i] = (fte_f16)i;
    k->h2f(f, h, 65536);
    int bad = 0;
    for (int i = 0; i < 65536; i++) {
        int e = i >> 10 & 31, m = i & 1023;
        double v = e == 31 ? (m ? NAN : INFINITY) : e ? ldexp(1024 + m, e - 25) : ldexp(m, -24);
        if (i >> 15) v = -v;
        if (!(isnan(v) ? isnan(f[i]) : (double)f[i] == v)) bad++;
    }
    CHECK(bad == 0);
}

int main(void) {
    test_arena();
    const fte_kernels *k;
    for (int i = 0; (k = fte_kernels_at(i)); i++) {
        int before = fails;
        test_layernorm(k);
        test_fastgelu(k);
        test_softmax(k);
        test_matmul(k);
        test_h2f(k);
        printf("%s: %s\n", k->name, fails == before ? "ok" : "FAILED");
    }
    CHECK(fte_kernels_get() != NULL);
    return report();
}
