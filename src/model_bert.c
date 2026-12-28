#include "model_bert.h"
#include "kernels/kernels.h"
#include "config.h"
#include <math.h>
#include <stdio.h>

/* Dev-only timing; the counters are plain globals, so use it with one caller at a time. */
#ifdef FTE_PROFILE
#include <time.h>
double g_t_conv, g_t_mm, g_t_attn, g_t_other; long g_n;
static double pnow(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e9+t.tv_nsec; }
void fte_profile_dump(void){
    double tot=g_t_conv+g_t_mm+g_t_attn+g_t_other;
    if(g_n==0||tot==0) return;
    fprintf(stderr,"PROFILE over %ld docs (us/doc):  conv=%.1f(%.0f%%)  matmul=%.1f(%.0f%%)  attn=%.1f(%.0f%%)  other=%.1f(%.0f%%)  total=%.1f\n",
        g_n, g_t_conv/g_n/1e3,100*g_t_conv/tot, g_t_mm/g_n/1e3,100*g_t_mm/tot,
        g_t_attn/g_n/1e3,100*g_t_attn/tot, g_t_other/g_n/1e3,100*g_t_other/tot, tot/g_n/1e3);
}
#define PT_START double _t0=pnow()
#define PT_ADD(acc) do{ acc += pnow()-_t0; }while(0)
#else
#define PT_START
#define PT_ADD(acc)
#endif

typedef struct {
    const fte_kernels *k;
    const void *A;
    const fte_f16 *Bp;
    float *C;
    int M, K, N;
} mm_args;

static void mm_body(void *v, int nb0, int nb1) {
    const mm_args *a = v;
    a->k->matmul(a->A, a->Bp, a->C, a->M, a->K, a->N, nb0, nb1);
}

/* C[M,N] = A[M,K] * packed B, split across the pool by output column-panel. Ah is fp16
 * scratch, used only by the fp16-accumulating kernel. */
static void mm(const fte_kernels *k, fte_pool *pool, fte_f16 *Ah, const float *A,
               const fte_f16 *Bp, float *C, int M, int K, int N) {
    const void *src = A;
    if (k->fp16_accum) { PT_START; k->f2h(Ah, A, (size_t)M * K); src = Ah; PT_ADD(g_t_conv); }
    mm_args a = {k, src, Bp, C, M, K, N};
    { PT_START; fte_pool_parallel_for(pool, N / 16, mm_body, &a); PT_ADD(g_t_mm); }
}

/* Attention works on a few query rows at a time, so its scratch stays in cache and grows
 * linearly (not quadratically) with the document. */
#define ATT_ROWS 16
#define PAD16(n) (((n) + 15) / 16 * 16)

static size_t att_scratch(int seq) {   /* floats per head: packed K^T, packed V, score rows */
    return (size_t)PAD16(seq) * FTE_HEAD_DIM + (size_t)seq * FTE_HEAD_DIM +
           (size_t)ATT_ROWS * PAD16(seq);
}

typedef struct {
    const fte_kernels *k;
    const float *qkv;
    float *ctx, *scratch;
    int seq;
} att_args;

static void att_body(void *v, int h0, int h1) {
    const att_args *a = v;
    const int H = FTE_HIDDEN, D = FTE_HEAD_DIM, seq = a->seq, cols = PAD16(seq);
    for (int hd = h0; hd < h1; hd++) {
        const float *q = a->qkv + hd * D, *key = q + H, *val = q + 2 * H;
        float *kt = a->scratch + (size_t)hd * att_scratch(seq);
        float *vp = kt + (size_t)cols * D;
        float *scores = vp + (size_t)seq * D;
        /* K^T [D, cols] packed (scaled, zero-padded) and V [seq, D] packed */
        for (int j = 0; j < cols; j++)
            for (int d = 0; d < D; d++)
                kt[(size_t)(j / 16) * D * 16 + d * 16 + j % 16] =
                    j < seq ? key[(size_t)j * 3 * H + d] * FTE_ATTN_SCALE : 0.0f;
        for (int nb = 0; nb < D / 16; nb++)
            for (int j = 0; j < seq; j++)
                for (int d = 0; d < 16; d++)
                    vp[((size_t)nb * seq + j) * 16 + d] = val[(size_t)j * 3 * H + nb * 16 + d];
        for (int i = 0; i < seq; i += ATT_ROWS) {
            int rows = seq - i < ATT_ROWS ? seq - i : ATT_ROWS;
            a->k->matmul_f32(q + (size_t)i * 3 * H, (size_t)3 * H, kt, scores, (size_t)cols, rows, D, cols);
            a->k->softmax(scores, rows, cols, seq);   /* single doc: all tokens valid */
            a->k->matmul_f32(scores, (size_t)cols, vp, a->ctx + (size_t)i * H + hd * D, (size_t)H,
                             rows, seq, D);
        }
    }
}

typedef struct { const fte_kernels *k; float *X; const float *bias; int D; } gelu_args;
static void gelu_body(void *v, int m0, int m1) {
    const gelu_args *a = v;
    a->k->fastgelu(a->X + (size_t)m0 * a->D, a->bias, m1 - m0, a->D);
}

#define ALIGN_SLACK 64   /* fte_arena_alloc may skip up to 63 bytes per block */

size_t fte_bert_scratch(int seq) {
    size_t s = (size_t)seq, H = FTE_HIDDEN, I = FTE_INTERMEDIATE;
    size_t floats = s * (H + 3 * H + H + I + H + I / 2) + FTE_HEADS * att_scratch(seq);
    return floats * sizeof(float) + 7 * ALIGN_SLACK;
}

int fte_bert_embed(const fte_packed *p, fte_pool *pool, fte_arena *a,
                   const int *ids, int seq, float *out) {
    const int H = FTE_HIDDEN;
    const fte_kernels *k = fte_kernels_get();

    float *x   = fte_arena_alloc(a, (size_t)seq * H);
    float *qkv = fte_arena_alloc(a, (size_t)seq * 3 * H);
    float *ctx = fte_arena_alloc(a, (size_t)seq * H);
    float *tmp = fte_arena_alloc(a, (size_t)seq * FTE_INTERMEDIATE);
    float *h2  = fte_arena_alloc(a, (size_t)seq * H);
    float *att = fte_arena_alloc(a, FTE_HEADS * att_scratch(seq));
    fte_f16 *Ah = (fte_f16 *)fte_arena_alloc(a, (size_t)seq * FTE_INTERMEDIATE / 2);
    if (!x || !qkv || !ctx || !tmp || !h2 || !att || !Ah) return -1;
#ifdef FTE_PROFILE
    double _cw = pnow(), _c0 = g_t_conv, _m0 = g_t_mm, _a0 = g_t_attn;
#endif

    /* embeddings: word + token_type(0) + position, then LayerNorm */
    float type0[FTE_HIDDEN], posv[FTE_HIDDEN];
    k->h2f(type0, p->type, (size_t)H);
    for (int s = 0; s < seq; s++) {
        float *row = x + (size_t)s * H;
        k->h2f(row, p->word + (size_t)ids[s] * H, (size_t)H);
        k->h2f(posv, p->pos + (size_t)s * H, (size_t)H);
        for (int d = 0; d < H; d++) row[d] = row[d] + type0[d] + posv[d];
    }
    k->layernorm(x, p->emb_ln_g, p->emb_ln_b, seq, H, FTE_LN_EPS);

    for (int L = 0; L < FTE_LAYERS; L++) {
        const fte_layer *l = &p->layer[L];
        mm(k, pool, Ah, x, l->qkv, qkv, seq, H, 3 * H);
        k->add_bias(qkv, l->qkv_bias, seq, 3 * H);

        { PT_START;
          att_args aa = {k, qkv, ctx, att, seq};
          fte_pool_parallel_for(pool, FTE_HEADS, att_body, &aa);
          PT_ADD(g_t_attn); }

        /* attention output dense + skip-LN (skip = x) */
        mm(k, pool, Ah, ctx, l->attn_out, h2, seq, H, H);
        k->skip_layernorm(h2, x, l->attn_bias, l->attn_ln_g, l->attn_ln_b, x, seq, H, FTE_LN_EPS);

        /* FFN */
        mm(k, pool, Ah, x, l->inter, tmp, seq, H, FTE_INTERMEDIATE);
        gelu_args ga = {k, tmp, l->inter_bias, FTE_INTERMEDIATE};
        fte_pool_parallel_for(pool, seq, gelu_body, &ga);
        mm(k, pool, Ah, tmp, l->out, h2, seq, FTE_INTERMEDIATE, H);
        k->skip_layernorm(h2, x, l->out_bias, l->out_ln_g, l->out_ln_b, x, seq, H, FTE_LN_EPS);
    }

    /* CLS (row 0) + L2 normalize */
    float nrm = 0.0f;
    for (int d = 0; d < H; d++) nrm += x[d] * x[d];
    nrm = 1.0f / sqrtf(nrm > 1e-24f ? nrm : 1e-24f);
    for (int d = 0; d < H; d++) out[d] = x[d] * nrm;
#ifdef FTE_PROFILE
    g_t_other += (pnow() - _cw) - ((g_t_conv - _c0) + (g_t_mm - _m0) + (g_t_attn - _a0));
    g_n++;
#endif
    return 0;
}
