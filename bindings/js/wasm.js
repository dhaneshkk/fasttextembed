// WASM-backed TextEmbedding (portable: Node + browser). Single-threaded.
"use strict";
const createFTE = require("./wasm/fte.js");

const DIM = 384;
// The C API is NUL-terminated and the BERT normalizer drops U+0000, so drop it here.
const clean = (t) => {
  if (typeof t !== "string") throw new TypeError("fasttextembed: text must be a string");
  return t.includes("\0") ? t.replace(/\0/g, "") : t;
};

const ERRORS = { 1: "io error", 2: "bad format", 3: "arch mismatch", 4: "out of memory", 5: "bad input" };

class TextEmbedding {
  constructor(Module, handle) {
    this._m = Module;
    this._h = handle;
  }

  // opts: { fte: Uint8Array, vocab: Uint8Array }  (raw model bytes). In Node you can omit and
  // it will resolve/download via ./model.js.
  static async create(opts = {}) {
    const Module = await createFTE();
    let { fte, vocab } = opts;
    if (!fte || !vocab) {
      const m = require("./model.js");
      ({ fte, vocab } = await m.resolveModelBytes());
    }
    Module.FS.writeFile("/model.fte", fte);
    Module.FS.writeFile("/vocab.tsv", vocab);

    const outPtr = Module._malloc(4);
    const rc = Module.ccall("fte_init", "number",
      ["string", "string", "number"], ["/model.fte", "/vocab.tsv", outPtr]);
    const handle = Module.getValue(outPtr, "i32");
    Module._free(outPtr);
    if (rc !== 0) throw new Error("fte_init failed: " + (ERRORS[rc] || rc));
    return new TextEmbedding(Module, handle);
  }

  embedOne(text) {
    return this.embed([text])[0];
  }

  embed(texts) {
    if (!this._h) throw new Error("fasttextembed: the model was freed");
    const M = this._m;
    const n = texts.length;
    if (n === 0) return [];
    const cleaned = Array.from(texts, clean);
    const ptrs = [];
    const alloc = (bytes) => {
      const p = M._malloc(bytes);
      if (!p) throw new Error("fasttextembed: out of memory");
      ptrs.push(p);
      return p;
    };
    try {
      const arr = alloc(n * 4);
      cleaned.forEach((t, i) => {
        const len = M.lengthBytesUTF8(t) + 1;
        const p = alloc(len);
        M.stringToUTF8(t, p, len);
        M.setValue(arr + i * 4, p, "i32");
      });
      const out = alloc(n * DIM * 4);
      const rc = M.ccall("fte_embed_batch", "number",
        ["number", "number", "number", "number", "number"], [this._h, arr, n, out, 0]);
      if (rc !== 0) throw new Error("fte_embed_batch failed: " + (ERRORS[rc] || rc));
      return Array.from({ length: n }, (_, i) =>
        Array.from({ length: DIM }, (_, d) => M.getValue(out + (i * DIM + d) * 4, "float")));
    } finally {
      ptrs.forEach((p) => M._free(p));
    }
  }

  free() {
    if (this._h) { this._m.ccall("fte_free", null, ["number"], [this._h]); this._h = 0; }
  }
}

module.exports = { TextEmbedding, DIM };
