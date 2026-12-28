/* Regression tests for concurrency, oversubscription, corrupt files, bad input and fork. */
#include "fte/fte.h"
#include "fte_format.h"
#include "test_util.h"
#include <math.h>
#include <pthread.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define NTHREADS 8
#define NTEXT 4
static const char *TEXT[NTEXT] = {
    "hello world", "a gas leak was reported near the crane, please evacuate now",
    "The patient\xe2\x80\x99s temperature was 38.5\xc2\xb0""C",
    "machine learning turns text into numerical vectors and this sentence is a bit longer"};
static fte_model *M;
static float gold[NTEXT][FTE_DIM];

static float cosine(const float *a, const float *b) {
    float d = 0;
    for (int i = 0; i < FTE_DIM; i++) d += a[i] * b[i];
    return d;
}

static void *hammer(void *arg) {
    long id = (long)arg, bad = 0;
    float v[2 * FTE_DIM];
    for (int k = 0; k < 12; k++) {
        int t = (int)(id + k) % NTEXT, u = (t + 1) % NTEXT;
        memset(v, 0, sizeof v);
        if (k % 4 == 3) {                                   /* mix in batch calls */
            const char *two[2] = {TEXT[t], TEXT[u]};
            if (fte_embed_batch(M, two, 2, v, 2) != FTE_OK) bad++;
            if (!(cosine(v + FTE_DIM, gold[u]) > 0.9999f)) bad++;
        } else if (fte_embed(M, TEXT[t], v) != FTE_OK) bad++;
        if (!(cosine(v, gold[t]) > 0.9999f)) bad++;
    }
    return (void *)bad;
}

static void test_concurrent(void) {
    pthread_t th[NTHREADS];
    for (long i = 0; i < NTHREADS; i++) CHECK(pthread_create(&th[i], NULL, hammer, (void *)i) == 0);
    for (int i = 0; i < NTHREADS; i++) {
        void *bad;
        pthread_join(th[i], &bad);
        CHECK(bad == NULL);
    }
}

static void test_input(void) {
    float v[2 * FTE_DIM];
    const char *with_null[2] = {"a", NULL};
    CHECK(fte_embed(M, NULL, v) == FTE_ERR_INPUT);
    CHECK(fte_embed_batch(M, with_null, 2, v, 1) == FTE_ERR_INPUT);
    CHECK(fte_embed_batch(M, NULL, 0, NULL, 0) == FTE_OK);
    CHECK(fte_embed(M, "", v) == FTE_OK && fabsf(cosine(v, v) - 1) < 1e-4f);
    float a[FTE_DIM], b[FTE_DIM];                           /* used to be identical vectors */
    CHECK(fte_embed(M, "\xe5\xae\x89\xe5\x85\xa8", a) == FTE_OK);
    CHECK(fte_embed(M, "\xe7\x81\xab\xe7\x81\xbe", b) == FTE_OK);
    CHECK(cosine(a, b) < 0.999f);
}

static void test_fork(void) {                               /* pool threads do not survive fork */
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(60);
        float v[FTE_DIM];
        int ok = fte_embed(M, TEXT[0], v) == FTE_OK && cosine(v, gold[0]) > 0.9999f;
        fte_free(M);
        _exit(ok ? 0 : 1);
    }
    int st = -1;
    CHECK(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

/* fte_init on the first `len` bytes of the model, with 8 bytes at `at` overwritten */
static fte_status init_mutated(const char *data, size_t len, long at, uint64_t value) {
    const char *path = "test_model.tmp";
    FILE *f = fopen(path, "wb");
    if (!f) return (fte_status)99;
    fwrite(data, 1, len, f);
    if (at >= 0) { fseek(f, at, SEEK_SET); fwrite(&value, 1, 8, f); }
    fclose(f);
    fte_model *m;
    fte_status s = fte_init(path, "vocab.tsv", &m);
    CHECK((s == FTE_OK) == (m != NULL));
    fte_free(m);
    remove(path);
    return s;
}

static void test_corrupt(void) {
    FILE *f = fopen("model.fte", "rb");
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f);
    rewind(f);
    char *d = malloc(n);
    CHECK(fread(d, 1, n, f) == n);
    fclose(f);
    fte_header h;
    memcpy(&h, d, sizeof h);
    const size_t cut[] = {0, 1, 20, sizeof h, (size_t)h.table_offset + 50, (size_t)h.blob_offset, n / 2, n - 1};
    for (size_t i = 0; i < sizeof cut / sizeof *cut; i++)
        CHECK(init_mutated(d, cut[i], -1, 0) == FTE_ERR_FORMAT);
    long e0 = (long)h.table_offset;                         /* first tensor entry */
    CHECK(init_mutated(d, n, 0, UINT64_MAX - 7) == FTE_ERR_FORMAT);          /* table offset */
    CHECK(init_mutated(d, n, e0, UINT64_MAX - 3) == FTE_ERR_FORMAT);         /* tensor offset */
    CHECK(init_mutated(d, n, e0 + 8, UINT64_MAX) == FTE_ERR_FORMAT);         /* tensor size */
    CHECK(init_mutated(d, n, e0 + 16, 0x4141414141414141u) == FTE_ERR_FORMAT); /* renamed */
    CHECK(init_mutated(d, n, e0 + 80, UINT64_MAX) == FTE_ERR_FORMAT);        /* ndim, shape */
    free(d);
    fte_model *m;
    CHECK(fte_init("does/not/exist", "vocab.tsv", &m) == FTE_ERR_IO && m == NULL);
    CHECK(fte_init("model.fte", "tests/data/golden_docs.txt", &m) == FTE_ERR_FORMAT && m == NULL);
}

int main(void) {
    require_model();
    alarm(280);                                             /* a hang is a failure */
    /* far more threads than any CPU count: used to stall for minutes */
    setenv("FTE_THREADS", "64", 1);
    fte_status s = fte_init("model.fte", "vocab.tsv", &M);
    if (s != FTE_OK) { printf("FAIL init: %s\n", fte_strerror(s)); return 1; }
    for (int i = 0; i < NTEXT; i++) CHECK(fte_embed(M, TEXT[i], gold[i]) == FTE_OK);
    test_concurrent();
    test_input();
    test_fork();
    fte_free(M);
    test_corrupt();
    return report();
}
