/* Node N-API binding to the C engine (max-speed, Node-only). The portable WASM backend
 * is the fallback when this native addon isn't built. */
#include <node_api.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "fte/fte.h"

/* The JS side holds a box, not the model, so that free() can clear it: a second free() or a
 * use after free() is then an exception, not a crash. */
typedef struct { fte_model *m; } box;

#define THROW(msg) do { napi_throw_error(env, NULL, msg); return NULL; } while (0)
/* a failed call leaves an exception pending in most cases; make sure there is one */
#define TRY(call) do { if ((call) != napi_ok) return fail(env); } while (0)

static napi_value fail(napi_env env) {
    bool pending = false;
    napi_is_exception_pending(env, &pending);
    if (!pending) napi_throw_error(env, NULL, "fasttextembed: invalid argument");
    return NULL;
}

static void finalize(napi_env env, void *data, void *hint) {
    (void)env; (void)hint;
    box *b = data;
    fte_free(b->m);
    free(b);
}

static box *box_of(napi_env env, napi_value v) {
    napi_valuetype t;
    void *p = NULL;
    if (napi_typeof(env, v, &t) != napi_ok || t != napi_external) return NULL;
    napi_get_value_external(env, v, &p);
    return p;
}

/* malloc'd UTF-8 copy without NUL characters (the BERT normalizer drops them); NULL if v is
 * not a string or memory ran out */
static char *string_of(napi_env env, napi_value v) {
    size_t len, n, w = 0;
    if (napi_get_value_string_utf8(env, v, NULL, 0, &len) != napi_ok) return NULL;
    char *s = malloc(len + 1);
    if (!s) return NULL;
    if (napi_get_value_string_utf8(env, v, s, len + 1, &n) != napi_ok) { free(s); return NULL; }
    for (size_t i = 0; i < n; i++) if (s[i]) s[w++] = s[i];
    s[w] = 0;
    return s;
}

/* init(modelPath, vocabPath) -> external handle */
static napi_value Init(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2], ext;
    TRY(napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    char *path = string_of(env, args[0]), *vocab = string_of(env, args[1]);
    box *b = calloc(1, sizeof *b);
    fte_status st = path && vocab && b ? fte_init(path, vocab, &b->m) : FTE_ERR_INPUT;
    free(path);
    free(vocab);
    if (st != FTE_OK) { free(b); THROW(fte_strerror(st)); }
    if (napi_create_external(env, b, finalize, NULL, &ext) != napi_ok) {
        finalize(env, b, NULL);
        return fail(env);
    }
    return ext;
}

static napi_status f32array(napi_env env, const float *src, napi_value *out) {
    napi_value buf;
    void *data;
    napi_status s = napi_create_arraybuffer(env, FTE_DIM * sizeof(float), &data, &buf);
    if (s != napi_ok) return s;
    memcpy(data, src, FTE_DIM * sizeof(float));
    return napi_create_typedarray(env, napi_float32_array, FTE_DIM, buf, 0, out);
}

/* embedOne(handle, text) -> Float32Array(384) */
static napi_value EmbedOne(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2], ta;
    TRY(napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    box *b = box_of(env, args[0]);
    if (!b || !b->m) THROW("fasttextembed: the model was freed");
    char *txt = string_of(env, args[1]);
    if (!txt) THROW("fasttextembed: text must be a string");
    float out[FTE_DIM];
    fte_status st = fte_embed(b->m, txt, out);
    free(txt);
    if (st != FTE_OK) THROW(fte_strerror(st));
    TRY(f32array(env, out, &ta));
    return ta;
}

/* embedBatch(handle, [text,...]) -> [Float32Array(384), ...] */
static napi_value EmbedBatch(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2], result = NULL;
    TRY(napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    box *b = box_of(env, args[0]);
    if (!b || !b->m) THROW("fasttextembed: the model was freed");
    uint32_t count = 0;
    TRY(napi_get_array_length(env, args[1], &count));
    const char *err = NULL;
    char **texts = calloc(count ? count : 1, sizeof *texts);
    float *out = malloc((count ? count : 1) * (size_t)FTE_DIM * sizeof(float));
    if (!texts || !out) err = "out of memory";
    for (uint32_t i = 0; i < count && !err; i++) {
        napi_value s;
        if (napi_get_element(env, args[1], i, &s) != napi_ok || !(texts[i] = string_of(env, s)))
            err = "fasttextembed: texts must be an array of strings";
    }
    if (!err) {
        fte_status st = fte_embed_batch(b->m, (const char *const *)texts, count, out, 0);
        if (st != FTE_OK) err = fte_strerror(st);
    }
    int bad = 0;
    if (!err) {
        bad = napi_create_array_with_length(env, count, &result) != napi_ok;
        for (uint32_t i = 0; i < count && !bad; i++) {
            napi_handle_scope scope;                 /* keep big batches from piling up handles */
            napi_value ta;
            if (napi_open_handle_scope(env, &scope) != napi_ok) { bad = 1; break; }
            bad = f32array(env, out + (size_t)i * FTE_DIM, &ta) != napi_ok ||
                  napi_set_element(env, result, i, ta) != napi_ok;
            napi_close_handle_scope(env, scope);
        }
    }
    if (texts) for (uint32_t i = 0; i < count; i++) free(texts[i]);
    free(texts);
    free(out);
    if (err) THROW(err);
    return bad ? fail(env) : result;
}

static napi_value Free(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    TRY(napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    box *b = box_of(env, args[0]);
    if (b) { fte_free(b->m); b->m = NULL; }
    return NULL;
}

static napi_value Register(napi_env env, napi_value exports) {
    const struct { const char *name; napi_callback cb; } fns[] = {
        {"init", Init}, {"embedOne", EmbedOne}, {"embedBatch", EmbedBatch}, {"free", Free}};
    for (size_t i = 0; i < sizeof fns / sizeof *fns; i++) {
        napi_value fn;
        TRY(napi_create_function(env, fns[i].name, NAPI_AUTO_LENGTH, fns[i].cb, NULL, &fn));
        TRY(napi_set_named_property(env, exports, fns[i].name, fn));
    }
    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Register)
