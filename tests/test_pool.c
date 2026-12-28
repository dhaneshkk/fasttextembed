/* The pool must stay correct and prompt with many more threads than cores. */
#include "threadpool.h"
#include "test_util.h"
#include <stdatomic.h>
#include <unistd.h>

static atomic_int hits[100];
static void body(void *arg, int a, int b) { (void)arg; for (int i = a; i < b; i++) atomic_fetch_add(&hits[i], 1); }

int main(void) {
    alarm(120);
    for (int nt = 2; nt <= 64; nt *= 2) {
        fte_pool *p = fte_pool_create(nt);
        CHECK(p);
        for (int i = 0; i < 100; i++) atomic_store(&hits[i], 0);
        for (int r = 0; r < 300; r++) {
            if (r % 50 == 0) { fte_pool_end(p); usleep(2000); fte_pool_begin(p); } /* let workers block */
            fte_pool_parallel_for(p, 1 + r % 100, body, NULL);
        }
        for (int i = 0; i < 100; i++) CHECK(atomic_load(&hits[i]) == 300 - 3 * i);
        fte_pool_destroy(p);
    }
    fte_pool_parallel_for(NULL, 100, body, NULL);
    return report();
}
