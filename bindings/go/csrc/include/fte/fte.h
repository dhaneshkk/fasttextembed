#ifndef FTE_H
#define FTE_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct fte_model fte_model;

typedef enum {
    FTE_OK = 0,
    FTE_ERR_IO,
    FTE_ERR_FORMAT,
    FTE_ERR_ARCH_MISMATCH,
    FTE_ERR_OOM,
    FTE_ERR_INPUT
} fte_status;

#define FTE_DIM 384

/* Load a model. Both files are fully validated; a truncated or corrupt one is reported as
 * FTE_ERR_FORMAT. On failure *out is NULL. */
fte_status  fte_init(const char *fte_path, const char *vocab_tsv, fte_model **out);

/* Embed one NUL-terminated UTF-8 document into out384 (unit length). Text beyond 512 tokens
 * is ignored; invalid UTF-8 bytes are skipped.
 * Thread-safe: any number of threads may share one model. One caller at a time uses the
 * intra-document thread pool, concurrent callers run on their own thread. */
fte_status  fte_embed(fte_model *m, const char *text, float *out384);

/* Embed n documents into out[n*384], in parallel across `threads` threads (<=0 means every
 * CPU available to the process). Thread-safe. If this fails, out is unspecified. */
fte_status  fte_embed_batch(fte_model *m, const char *const *texts, size_t n,
                            float *out, int threads);

/* Instruction set in use: "scalar", "avx2", "neon" or "neon+fp16". */
const char *fte_isa(void);

/* Must not run while another thread is still using the model. */
void        fte_free(fte_model *m);
const char *fte_strerror(fte_status s);

#ifdef __cplusplus
}
#endif
#endif
