#ifndef FTE_TOKENIZER_H
#define FTE_TOKENIZER_H

typedef struct fte_tokenizer fte_tokenizer;

/* 0 ok, -1 io, -2 not the expected vocabulary (every id 0..FTE_VOCAB-1 exactly once), -3 OOM */
int  fte_tokenizer_load(const char *vocab_tsv, fte_tokenizer **out);
void fte_tokenizer_free(fte_tokenizer *t);

/* Encode UTF-8 `text` into ids (incl [CLS]/[SEP]); writes up to max_len (>= 2) ids and returns
 * the count, always >= 2. Read-only on `t`, so safe from many threads. */
int  fte_tokenizer_encode(const fte_tokenizer *t, const char *text, int *ids_out, int max_len);

#endif
