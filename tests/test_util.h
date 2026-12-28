#ifndef FTE_TEST_UTIL_H
#define FTE_TEST_UTIL_H
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

#define EXIT_SKIP 77   /* CTest SKIP_RETURN_CODE: reported as "Skipped", never as "Passed" */

/* Tests that need the weights call this first. Without them the test is skipped loudly, or
 * fails if FTE_REQUIRE_MODEL is set (as in CI). */
static inline void require_model(void) {
    struct stat st;
    if (stat("model.fte", &st) == 0 && st.st_size > 1024) return;
    printf("%s: model.fte is missing or only a Git LFS pointer; run tools/fetch_model.sh\n",
           getenv("FTE_REQUIRE_MODEL") ? "FAIL" : "SKIP");
    exit(getenv("FTE_REQUIRE_MODEL") ? 1 : EXIT_SKIP);
}

static inline int report(void) {
    if (fails) printf("%d FAIL\n", fails); else printf("OK\n");
    return fails ? 1 : 0;
}
#endif
