#include "tokenizer.h"
#include "unicode_tables.h"
#include "config.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* BERT uncased WordPiece tokenizer: the same steps, in the same order and with the same
 * Unicode data (unicode_tables.h), as Hugging Face's BertNormalizer + BertPreTokenizer +
 * WordPiece. One deliberate difference: text such as "[SEP]" inside a document is treated as
 * ordinary text, never as a control token, so documents cannot inject special tokens. */

#define MAX_WORD_CHARS 100          /* longer words become [UNK], as in the reference */
#define HSIZE (1 << 16)

typedef struct node { struct node *next; int id; char tok[]; } node;
struct fte_tokenizer { node *buckets[HSIZE]; int cls, sep, unk; };

/* ---- vocabulary --------------------------------------------------------------------- */

static unsigned hash(const char *s, int len) {
    unsigned h = 2166136261u;
    for (int i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 16777619u; }
    return h & (HSIZE - 1);
}

static int get(const fte_tokenizer *t, const char *s, int len) {
    for (const node *n = t->buckets[hash(s, len)]; n; n = n->next)
        if (strncmp(n->tok, s, (size_t)len) == 0 && n->tok[len] == 0) return n->id;
    return -1;
}

static int put(fte_tokenizer *t, const char *s, int id) {
    int len = (int)strlen(s);
    if (get(t, s, len) >= 0) return -2;                   /* duplicate token */
    node *n = malloc(sizeof(node) + (size_t)len + 1);
    if (!n) return -3;
    memcpy(n->tok, s, (size_t)len + 1);
    n->id = id;
    unsigned b = hash(s, len);
    n->next = t->buckets[b];
    t->buckets[b] = n;
    return 0;
}

int fte_tokenizer_load(const char *path, fte_tokenizer **out) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fte_tokenizer *t = calloc(1, sizeof *t);
    char *seen = calloc(FTE_VOCAB, 1);
    int rc = t && seen ? 0 : -3, count = 0;
    char line[256];
    while (rc == 0 && fgets(line, sizeof line, f)) {      /* "token<TAB>id\n" */
        char *tab = strrchr(line, '\t'), *end;
        if (!tab || tab == line) { rc = -2; break; }
        *tab = 0;
        long id = strtol(tab + 1, &end, 10);
        if (end == tab + 1 || (*end != '\n' && *end != '\r' && *end != 0) ||
            id < 0 || id >= FTE_VOCAB || seen[id]) { rc = -2; break; }
        seen[id] = 1;
        rc = put(t, line, (int)id);
        count++;
    }
    if (rc == 0 && ferror(f)) rc = -1;
    fclose(f);
    free(seen);
    if (rc == 0) {
        t->cls = get(t, "[CLS]", 5);
        t->sep = get(t, "[SEP]", 5);
        t->unk = get(t, "[UNK]", 5);
        if (count != FTE_VOCAB || t->cls < 0 || t->sep < 0 || t->unk < 0) rc = -2;
    }
    if (rc != 0) { fte_tokenizer_free(t); return rc; }
    *out = t;
    return 0;
}

void fte_tokenizer_free(fte_tokenizer *t) {
    if (!t) return;
    for (int i = 0; i < HSIZE; i++)
        for (node *n = t->buckets[i], *x; n; n = x) { x = n->next; free(n); }
    free(t);
}

/* ---- Unicode ------------------------------------------------------------------------ */

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

static int in_ranges(const uint32_t (*r)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (c > r[mid][1]) lo = mid + 1;
        else if (c < r[mid][0]) hi = mid;
        else return 1;
    }
    return 0;
}

static const uc_map_entry *find_map(uint32_t c) {
    size_t lo = 0, hi = COUNT(uc_map);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (uc_map[mid].cp < c) lo = mid + 1; else hi = mid;
    }
    return lo < COUNT(uc_map) && uc_map[lo].cp == c ? &uc_map[lo] : NULL;
}

/* Decode one code point and advance *p. Malformed, overlong and surrogate sequences return
 * U+FFFD (which the normalizer drops) and consume one byte. Never reads past the NUL. */
static uint32_t next_cp(const unsigned char **p) {
    const unsigned char *s = *p;
    uint32_t c = s[0], min;
    int extra;
    if (c < 0x80) { *p = s + 1; return c; }
    if (c >= 0xC2 && c <= 0xDF)      { extra = 1; c &= 0x1F; min = 0x80; }
    else if ((c & 0xF0) == 0xE0)     { extra = 2; c &= 0x0F; min = 0x800; }
    else if (c >= 0xF0 && c <= 0xF4) { extra = 3; c &= 0x07; min = 0x10000; }
    else { *p = s + 1; return 0xFFFD; }
    for (int i = 1; i <= extra; i++) {
        if ((s[i] & 0xC0) != 0x80) { *p = s + 1; return 0xFFFD; }
        c = (c << 6) | (s[i] & 0x3Fu);
    }
    if (c < min || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) { *p = s + 1; return 0xFFFD; }
    *p = s + 1 + extra;
    return c;
}

static int put_utf8(char *o, uint32_t c) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xC0 | c >> 6); o[1] = (char)(0x80 | (c & 63)); return 2; }
    if (c < 0x10000) {
        o[0] = (char)(0xE0 | c >> 12); o[1] = (char)(0x80 | (c >> 6 & 63));
        o[2] = (char)(0x80 | (c & 63)); return 3;
    }
    o[0] = (char)(0xF0 | c >> 18); o[1] = (char)(0x80 | (c >> 12 & 63));
    o[2] = (char)(0x80 | (c >> 6 & 63)); o[3] = (char)(0x80 | (c & 63));
    return 4;
}

/* ---- encoding ----------------------------------------------------------------------- */

typedef struct {
    const fte_tokenizer *t;
    int *ids, n, cap;                       /* cap excludes the final [SEP] */
    char word[2 + MAX_WORD_CHARS * 4];      /* "##" prefix space, then the word */
    int len, chars;                         /* bytes / characters in the current word */
} enc;

/* Greedy longest-match WordPiece for the current word, then start a new word. */
static void flush(enc *e) {
    int len = e->len, chars = e->chars;
    e->len = e->chars = 0;
    if (chars == 0 || e->n >= e->cap) return;
    int pieces[MAX_WORD_CHARS], cnt = 0;
    char *w = e->word + 2;
    int start = chars > MAX_WORD_CHARS ? -1 : 0;
    while (start >= 0 && start < len) {
        int end = len, id = -1;
        char save[2] = {0, 0}, *s = w + start;
        int extra = start > 0 ? 2 : 0;      /* put "##" in front, over consumed bytes */
        if (extra) { s -= 2; memcpy(save, s, 2); s[0] = s[1] = '#'; }
        while (end > start && (id = get(e->t, s, end - start + extra)) < 0)
            do end--; while (end > start && ((unsigned char)w[end] & 0xC0) == 0x80);
        if (extra) memcpy(s, save, 2);
        if (id < 0) { start = -1; break; }
        pieces[cnt++] = id;
        start = end;
    }
    if (start < 0) { pieces[0] = e->t->unk; cnt = 1; }     /* the whole word is unknown */
    for (int i = 0; i < cnt && e->n < e->cap; i++) e->ids[e->n++] = pieces[i];
}

static void add_char(enc *e, uint32_t c) {
    if (e->chars < MAX_WORD_CHARS) e->len += put_utf8(e->word + 2 + e->len, c);
    e->chars++;                             /* over the limit only the count matters */
}

/* One character of normalized output: punctuation stands alone, the rest extends the word. */
static void emit(enc *e, uint32_t c) {
    if (in_ranges(uc_punct, COUNT(uc_punct), c)) { flush(e); add_char(e, c); flush(e); }
    else add_char(e, c);
}

static void emit_mapped(enc *e, uint32_t c) {
    if (c >= 0xAC00 && c <= 0xD7A3) {       /* Hangul syllable -> jamo */
        uint32_t s = c - 0xAC00;
        emit(e, 0x1100 + s / 588);
        emit(e, 0x1161 + s % 588 / 28);
        if (s % 28) emit(e, 0x11A7 + s % 28);
        return;
    }
    const uc_map_entry *m = find_map(c);
    if (!m) { emit(e, c); return; }
    for (int i = 0; i < m->len; i++) emit(e, uc_pool[m->off + i]);
}

int fte_tokenizer_encode(const fte_tokenizer *t, const char *text, int *ids, int max_len) {
    enc e;
    e.t = t; e.ids = ids; e.n = 0; e.cap = max_len - 1; e.len = e.chars = 0;
    ids[e.n++] = t->cls;
    const unsigned char *p = (const unsigned char *)text;
    while (*p && e.n < e.cap) {             /* stop early once the token budget is spent */
        uint32_t c = *p;
        if (c < 0x80) {                     /* ASCII fast path */
            p++;
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) add_char(&e, c);
            else if (c >= 'A' && c <= 'Z') add_char(&e, c + 32);
            else if (c == ' ' || c == '\t' || c == '\n' || c == '\r') flush(&e);
            else if (c > ' ' && c < 0x7F) { flush(&e); add_char(&e, c); flush(&e); }
            /* other control characters are dropped */
            continue;
        }
        c = next_cp(&p);
        if (in_ranges(uc_drop, COUNT(uc_drop), c)) continue;
        if (in_ranges(uc_space, COUNT(uc_space), c)) { flush(&e); continue; }
        if (in_ranges(uc_cjk, COUNT(uc_cjk), c)) { flush(&e); emit_mapped(&e, c); flush(&e); continue; }
        emit_mapped(&e, c);
    }
    flush(&e);
    ids[e.n++] = t->sep;
    return e.n;
}
