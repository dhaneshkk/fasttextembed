#ifndef FTE_THREADPOOL_H
#define FTE_THREADPOOL_H

/* Minimal fork/join thread pool for intra-document parallelism (low single-query
 * latency). Workers wait on-CPU only for a short, bounded time and then park on a condvar.
 * parallel_for splits [0,n) into coarse chunks consumed dynamically; bodies write disjoint
 * output, so there are no reductions/races and results are deterministic.
 *
 * A pool runs one parallel_for at a time: callers must hold a lock around begin..end. */
typedef struct fte_pool fte_pool;

fte_pool *fte_pool_create(int nthreads);   /* nthreads total incl. caller; NULL if <=1 */
void      fte_pool_destroy(fte_pool *p);
int       fte_pool_threads(const fte_pool *p);

void      fte_pool_begin(fte_pool *p);     /* wake workers ahead of a forward pass */
void      fte_pool_end(fte_pool *p);       /* leave the pass (workers park when idle) */

/* Run body(arg, start, end) over a partition of [0,n). Blocks until done.
 * If p is NULL, runs serially on the caller. */
void      fte_pool_parallel_for(fte_pool *p, int n,
                                void (*body)(void *arg, int start, int end), void *arg);

#endif
