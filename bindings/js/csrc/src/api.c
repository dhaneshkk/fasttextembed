#include "fte/fte.h"
#include "loader.h"
#include "tokenizer/tokenizer.h"
#include "model_bert.h"
#include "kernels/kernels.h"
#include "threadpool.h"
#include "config.h"
#include "cpu.h"
#ifndef FTE_NO_THREADS
#include <pthread.h>
#include <stdatomic.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define FTE_MAX_THREADS 256

struct fte_model {
    fte_weights w;
    fte_packed packed;
    fte_tokenizer *tok;
    /* Everything above is read-only after init and shared freely between threads. The pool
     * and arena serve one fte_embed at a time and are guarded by `mu`. */
    fte_arena arena;
    fte_pool *pool;
    pid_t pid;        /* pool threads do not survive fork() */
#ifndef FTE_NO_THREADS
    pthread_mutex_t mu;
#endif
};

/* Threads for intra-document parallelism:
 *   - FTE_THREADS env var overrides the default.
 *   - Apple Silicon: performance cores only minus 2 (efficiency cores straggle at the
 *     fork/join barrier; leaving headroom avoids preempting the main thread).
 *   - Otherwise every CPU this process may use (affinity and container quota included).
 * More threads than usable CPUs can only slow a fork/join pass down, so both are capped. */
static int fte_intra_threads(void) {
    int cpus = fte_cpu_count();
    if (cpus > FTE_MAX_THREADS) cpus = FTE_MAX_THREADS;
    const char *env = getenv("FTE_THREADS");
    if (env) {
        int v = atoi(env);
        if (v >= 1) return v < cpus ? v : cpus;
    }
#if defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof v;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &sz, NULL, 0) == 0 && v > 2)
        return v - 2;
#endif
    return cpus;
}

fte_status fte_init(const char *fte_path, const char *vocab, fte_model **out) {
    if (out) *out = NULL;
    if (!fte_path || !vocab || !out) return FTE_ERR_INPUT;
    fte_model *m = calloc(1, sizeof *m);
    if (!m) return FTE_ERR_OOM;

    fte_status st = FTE_OK;
    int r = fte_weights_open(fte_path, &m->w);
    if (r != 0) {
        st = r == -3 ? FTE_ERR_ARCH_MISMATCH : r == -2 ? FTE_ERR_FORMAT : FTE_ERR_IO;
    } else if ((r = fte_tokenizer_load(vocab, &m->tok)) != 0) {
        st = r == -3 ? FTE_ERR_OOM : r == -2 ? FTE_ERR_FORMAT : FTE_ERR_IO;
    } else if ((r = fte_pack_build(&m->w, &m->packed)) != 0) {
        st = r == -2 ? FTE_ERR_FORMAT : FTE_ERR_OOM;
    } else if (fte_arena_init(&m->arena, fte_bert_scratch(FTE_MAX_POS)) != 0) {
        st = FTE_ERR_OOM;
    }
#ifndef FTE_NO_THREADS
    if (st == FTE_OK && pthread_mutex_init(&m->mu, NULL) != 0) st = FTE_ERR_OOM;
#endif
    if (st != FTE_OK) {
        fte_arena_free(&m->arena);
        fte_pack_free(&m->packed);
        fte_tokenizer_free(m->tok);
        fte_weights_close(&m->w);
        free(m);
        return st;
    }
    m->pid = getpid();
    m->pool = fte_pool_create(fte_intra_threads()); /* NULL (serial) if 1 */
    *out = m;
    return FTE_OK;
}

/* Embed with private scratch and no pool: safe from any number of threads at once. */
static fte_status embed_ids_private(const fte_model *m, const int *ids, int seq, float *out) {
    fte_arena a;
    if (fte_arena_init(&a, fte_bert_scratch(seq)) != 0) return FTE_ERR_OOM;
    int rc = fte_bert_embed(&m->packed, NULL, &a, ids, seq, out);
    fte_arena_free(&a);
    return rc == 0 ? FTE_OK : FTE_ERR_OOM;
}

fte_status fte_embed(fte_model *m, const char *text, float *out) {
    if (!m || !text || !out) return FTE_ERR_INPUT;
    int ids[FTE_MAX_POS];
    int seq = fte_tokenizer_encode(m->tok, text, ids, FTE_MAX_POS);
#ifndef FTE_NO_THREADS
    /* The pool and shared arena go to whichever caller gets there first. Concurrent callers
     * already keep the cores busy, so the others run serially instead of queueing. */
    if (m->pid != getpid() || pthread_mutex_trylock(&m->mu) != 0)
        return embed_ids_private(m, ids, seq, out);
#endif
    fte_arena_reset(&m->arena);
    fte_pool_begin(m->pool);
    int rc = fte_bert_embed(&m->packed, m->pool, &m->arena, ids, seq, out);
    fte_pool_end(m->pool);
#ifndef FTE_NO_THREADS
    pthread_mutex_unlock(&m->mu);
#endif
    return rc == 0 ? FTE_OK : FTE_ERR_OOM;
}

static int any_null(const char *const *texts, size_t n) {
    for (size_t i = 0; i < n; i++) if (!texts[i]) return 1;
    return 0;
}

#ifdef FTE_NO_THREADS
/* Single-threaded batch (e.g. WebAssembly): embed each doc on the caller. */
fte_status fte_embed_batch(fte_model *m, const char *const *texts, size_t n,
                           float *out, int threads) {
    (void)threads;
    if (!m || !texts || !out || any_null(texts, n)) return FTE_ERR_INPUT;
    for (size_t i = 0; i < n; i++) {
        fte_status st = fte_embed(m, texts[i], out + i * FTE_DIM);
        if (st != FTE_OK) return st;
    }
    return FTE_OK;
}
#else

typedef struct {
    const fte_model *m;
    const char *const *texts;
    float *out;
    size_t n;
    atomic_size_t next;     /* shared work-stealing doc counter */
    atomic_int err;
} batch_job;

static void *batch_worker(void *p) {
    batch_job *j = p;
    fte_arena a;
    if (fte_arena_init(&a, fte_bert_scratch(FTE_MAX_POS)) != 0) { atomic_store(&j->err, 1); return NULL; }
    int ids[FTE_MAX_POS];
    /* Work-stealing: grab the next document dynamically. On asymmetric CPUs (e.g. Apple
     * Silicon's perf+efficiency cores) this stops slow cores from stalling the whole batch. */
    while (!atomic_load_explicit(&j->err, memory_order_relaxed)) {
        size_t i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (i >= j->n) break;
        int seq = fte_tokenizer_encode(j->m->tok, j->texts[i], ids, FTE_MAX_POS);
        fte_arena_reset(&a);
        if (fte_bert_embed(&j->m->packed, NULL, &a, ids, seq, j->out + i * FTE_DIM) != 0)
            atomic_store(&j->err, 1);
    }
    fte_arena_free(&a);
    return NULL;
}

fte_status fte_embed_batch(fte_model *m, const char *const *texts, size_t n,
                           float *out, int threads) {
    if (!m || (n > 0 && (!texts || !out)) || any_null(texts, n)) return FTE_ERR_INPUT;
    if (n == 0) return FTE_OK;
    if (threads <= 0) threads = fte_cpu_count();
    if (threads > FTE_MAX_THREADS) threads = FTE_MAX_THREADS;
    if ((size_t)threads > n) threads = (int)n;

    batch_job job = {.m = m, .texts = texts, .out = out, .n = n};
    atomic_init(&job.next, 0);
    atomic_init(&job.err, 0);
    pthread_t tid[FTE_MAX_THREADS];
    int spawned = 0;
    for (int t = 1; t < threads; t++)
        if (pthread_create(&tid[spawned], NULL, batch_worker, &job) == 0) spawned++;
    batch_worker(&job);     /* the caller works too, so this succeeds even if no thread starts */
    for (int t = 0; t < spawned; t++) pthread_join(tid[t], NULL);
    return atomic_load(&job.err) ? FTE_ERR_OOM : FTE_OK;
}
#endif /* FTE_NO_THREADS */

const char *fte_isa(void) { return fte_kernels_get()->name; }

#ifdef FTE_PROFILE
extern void fte_profile_dump(void);
#endif

void fte_free(fte_model *m) {
    if (!m) return;
#ifdef FTE_PROFILE
    fte_profile_dump();
#endif
    if (m->pid == getpid()) fte_pool_destroy(m->pool); /* in a forked child the threads are gone */
#ifndef FTE_NO_THREADS
    pthread_mutex_destroy(&m->mu);
#endif
    fte_arena_free(&m->arena);
    fte_pack_free(&m->packed);
    fte_tokenizer_free(m->tok);
    fte_weights_close(&m->w);
    free(m);
}

const char *fte_strerror(fte_status s) {
    switch (s) {
        case FTE_OK: return "ok";
        case FTE_ERR_IO: return "io error";
        case FTE_ERR_FORMAT: return "bad format (model.fte or vocab.tsv is corrupt, truncated or a Git LFS pointer)";
        case FTE_ERR_ARCH_MISMATCH: return "arch mismatch";
        case FTE_ERR_OOM: return "out of memory";
        default: return "bad input";
    }
}
