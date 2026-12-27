#ifndef FTE_MODEL_BERT_H
#define FTE_MODEL_BERT_H
#include "loader.h"
#include "tensor.h"
#include "pack.h"
#include "threadpool.h"

/* Bytes of arena needed for a document of `seq` tokens. */
size_t fte_bert_scratch(int seq);

/* Runs the encoder for one document. ids[seq] are token ids (incl CLS/SEP), each in
 * [0, FTE_VOCAB), seq <= FTE_MAX_POS. Writes the CLS embedding, L2-normalized, into out384.
 * `pool` (may be NULL) parallelizes across cores for low single-document latency.
 * Reentrant: all mutable state is in `a` and `pool`. Returns 0, -1 on arena OOM. */
int fte_bert_embed(const fte_packed *p, fte_pool *pool, fte_arena *a,
                   const int *ids, int seq, float *out384);

#endif
