#ifndef FTE_PACK_H
#define FTE_PACK_H
#include "loader.h"
#include "fp16.h"
#include "config.h"

/* Pre-packed matmul weights for the register-blocked microkernel.
 * Each weight [K,N] is repacked once at init into panels of 16 columns:
 *   packed[nb*K*16 + k*16 + j] = W[k, nb*16 + j]
 * so the kernel streams contiguous fp16 over k while holding a 16-wide C tile
 * in registers. Weights are constant, so this is a one-time cost.
 *
 * Every other tensor is resolved (name, dtype and shape checked) here too, so the forward
 * pass never looks a tensor up by name and can never see a missing one. */
typedef struct {
    fte_f16 *qkv;                       /* [384,1152] packed */
    fte_f16 *attn_out;                  /* [384,384]  packed */
    fte_f16 *inter;                     /* [384,1536] packed */
    fte_f16 *out;                       /* [1536,384] packed */
    const float *qkv_bias, *attn_bias, *attn_ln_g, *attn_ln_b;
    const float *inter_bias, *out_bias, *out_ln_g, *out_ln_b;
} fte_layer;

typedef struct {
    const fte_f16 *word, *type, *pos;   /* embedding tables, in the mmap */
    const float *emb_ln_g, *emb_ln_b;
    fte_layer layer[FTE_LAYERS];
} fte_packed;

/* 0 ok, -1 OOM, -2 a tensor is missing or has the wrong dtype/shape.
 * On failure *p is safe to pass to fte_pack_free. */
int  fte_pack_build(const fte_weights *w, fte_packed *p);
void fte_pack_free(fte_packed *p);

#endif
