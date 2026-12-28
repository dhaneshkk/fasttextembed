#include "pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const char *fte_layer_matmul_name(int layer, int which); /* generated */

/* repack W[K,N] (row-major fp16) into 16-column panels */
static int pack_named(const fte_weights *w, const char *name, int K, int N, fte_f16 **out) {
    const fte_f16 *W = fte_weight_checked(w, name, FTE_DT_F16, K, N);
    if (!W) return -2;
    fte_f16 *P = malloc((size_t)K * N * sizeof(fte_f16));
    if (!P) return -1;
    int nblocks = N / 16; /* N is a multiple of 16 for this model */
    for (int nb = 0; nb < nblocks; nb++)
        for (int k = 0; k < K; k++)
            memcpy(P + ((size_t)nb * K + k) * 16, W + (size_t)k * N + (size_t)nb * 16,
                   16 * sizeof(fte_f16));
    *out = P;
    return 0;
}

static int vec(const fte_weights *w, const char *fmt, int L, int n, const float **out) {
    char nm[96];
    snprintf(nm, sizeof nm, fmt, L);
    *out = fte_weight_checked(w, nm, FTE_DT_F32, n, 0);
    return *out ? 0 : -2;
}

int fte_pack_build(const fte_weights *w, fte_packed *p) {
    const int H = FTE_HIDDEN, I = FTE_INTERMEDIATE;
    int rc;
    memset(p, 0, sizeof *p);
    p->word = fte_weight_checked(w, "embeddings.word_embeddings.weight", FTE_DT_F16, FTE_VOCAB, H);
    p->type = fte_weight_checked(w, "embeddings.token_type_embeddings.weight", FTE_DT_F16, FTE_TYPE_VOCAB, H);
    p->pos  = fte_weight_checked(w, "embeddings.position_embeddings.weight", FTE_DT_F16, FTE_MAX_POS, H);
    p->emb_ln_g = fte_weight_checked(w, "embeddings.LayerNorm.weight", FTE_DT_F32, H, 0);
    p->emb_ln_b = fte_weight_checked(w, "embeddings.LayerNorm.bias", FTE_DT_F32, H, 0);
    if (!p->word || !p->type || !p->pos || !p->emb_ln_g || !p->emb_ln_b) return -2;

    for (int L = 0; L < FTE_LAYERS; L++) {
        fte_layer *l = &p->layer[L];
        char nm[96];
        snprintf(nm, sizeof nm, "Attention_%d_qkv_weight", L);
        if ((rc = pack_named(w, nm, H, 3 * H, &l->qkv)) ||
            (rc = pack_named(w, fte_layer_matmul_name(L, 0), H, H, &l->attn_out)) ||
            (rc = pack_named(w, fte_layer_matmul_name(L, 1), H, I, &l->inter)) ||
            (rc = pack_named(w, fte_layer_matmul_name(L, 2), I, H, &l->out)) ||
            (rc = vec(w, "Attention_%d_qkv_bias", L, 3 * H, &l->qkv_bias)) ||
            (rc = vec(w, "encoder.layer.%d.attention.output.dense.bias", L, H, &l->attn_bias)) ||
            (rc = vec(w, "encoder.layer.%d.attention.output.LayerNorm.weight", L, H, &l->attn_ln_g)) ||
            (rc = vec(w, "encoder.layer.%d.attention.output.LayerNorm.bias", L, H, &l->attn_ln_b)) ||
            (rc = vec(w, "encoder.layer.%d.intermediate.dense.bias", L, I, &l->inter_bias)) ||
            (rc = vec(w, "encoder.layer.%d.output.dense.bias", L, H, &l->out_bias)) ||
            (rc = vec(w, "encoder.layer.%d.output.LayerNorm.weight", L, H, &l->out_ln_g)) ||
            (rc = vec(w, "encoder.layer.%d.output.LayerNorm.bias", L, H, &l->out_ln_b)))
            return rc;
    }
    return 0;
}

void fte_pack_free(fte_packed *p) {
    for (int L = 0; L < FTE_LAYERS; L++) {
        fte_layer *l = &p->layer[L];
        free(l->qkv); free(l->attn_out); free(l->inter); free(l->out);
    }
    memset(p, 0, sizeof *p);
}
