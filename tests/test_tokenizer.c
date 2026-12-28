#include "tokenizer/tokenizer.h"
#include "test_util.h"
#include <string.h>


static void test_basic(const fte_tokenizer *t) {
    int ids[512];
    int n = fte_tokenizer_encode(t, "hello world", ids, 512);
    /* [CLS] hello world [SEP] = 101 7592 2088 102 */
    CHECK(n == 4);
    CHECK(ids[0] == 101);
    CHECK(ids[1] == 7592);
    CHECK(ids[2] == 2088);
    CHECK(ids[3] == 102);
}

/* golden_tokens.txt lines: "text<TAB>id1,id2,..." */
static void test_golden(const fte_tokenizer *t, const char *path, int min_rows) {
    FILE *f = fopen(path, "rb");
    CHECK(f);
    if (!f) return;
    char line[8192];
    int row = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        char *tab = strrchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        const char *text = line;
        int expect[512], en = 0;
        for (char *p = strtok(tab + 1, ","); p; p = strtok(NULL, ",")) expect[en++] = atoi(p);
        int got[512];
        int gn = fte_tokenizer_encode(t, text, got, 512);
        if (gn != en) { printf("FAIL row %d: len %d != %d (\"%s\")\n", row, gn, en, text); fails++; }
        else
            for (int i = 0; i < en; i++)
                if (got[i] != expect[i]) {
                    printf("FAIL row %d pos %d: %d != %d (\"%s\")\n", row, i, got[i], expect[i], text);
                    fails++;
                    break;
                }
        row++;
    }
    fclose(f);
    CHECK(row >= min_rows);
    printf("checked %d rows of %s\n", row, path);
}

static int load_status(const char *content) {       /* load a vocabulary with this content */
    const char *path = "test_vocab.tmp";
    FILE *f = fopen(path, "wb");
    if (!f) return 99;
    fputs(content, f);
    fclose(f);
    fte_tokenizer *t = NULL;
    int rc = fte_tokenizer_load(path, &t);
    CHECK((rc == 0) == (t != NULL));
    fte_tokenizer_free(t);
    remove(path);
    return rc;
}

static void test_bad_vocab(void) {
    CHECK(load_status("") == -2);
    CHECK(load_status("[PAD]\t0\n[unused0]\t1\n") == -2);       /* truncated */
    CHECK(load_status("[PAD]\t0\nx\t0\n") == -2);               /* duplicate id */
    CHECK(load_status("[PAD]\t99999999\n") == -2);              /* id out of range */
    CHECK(load_status("no tab here\n") == -2);
    CHECK(load_status("version https://git-lfs.github.com/spec/v1\n") == -2);
    fte_tokenizer *t;
    CHECK(fte_tokenizer_load("does/not/exist", &t) == -1);
}

static void test_limits(const fte_tokenizer *t) {
    int ids[513];
    ids[512] = -7;
    static char big[60001];
    for (int i = 0; i < 60000; i++) big[i] = i % 2 ? ' ' : 'a';
    CHECK(fte_tokenizer_encode(t, big, ids, 512) == 512);       /* truncated, [SEP] kept */
    CHECK(ids[511] == 102 && ids[512] == -7);
    memset(big, 'a', 60000);                                     /* one enormous word */
    CHECK(fte_tokenizer_encode(t, big, ids, 512) == 3 && ids[1] == 100);
    CHECK(fte_tokenizer_encode(t, "", ids, 512) == 2);
    /* malformed UTF-8 is skipped and never read past the terminator */
    const char *bad[] = {"\xff", "\xc3", "\xe2\x82", "\xf0\x9f\x98", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80"};
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        char *heap = malloc(strlen(bad[i]) + 1);                 /* exact size: ASan sees overreads */
        strcpy(heap, bad[i]);
        CHECK(fte_tokenizer_encode(t, heap, ids, 512) == 2);
        free(heap);
    }
}

int main(void) {
    fte_tokenizer *t;
    CHECK(fte_tokenizer_load("vocab.tsv", &t) == 0);
    if (fails) return report();
    test_basic(t);
    test_golden(t, "tests/data/golden_tokens.txt", 4);
    test_golden(t, "tests/data/golden_unicode.txt", 20);
    test_limits(t);
    test_bad_vocab();
    fte_tokenizer_free(t);
    return report();
}
