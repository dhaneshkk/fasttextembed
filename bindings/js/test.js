// node test.js  (set FTE_MODEL_DIR to local model.fte/vocab.tsv, or it downloads).
// FTE_BACKEND=native|wasm tests one backend; the default is what index.js picks.
"use strict";
const assert = require("assert");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");
const b = process.env.FTE_BACKEND;
const { TextEmbedding, DIM } = require(b ? `./${b}.js` : "./index.js");
const { download } = require("./model.js");

const cos = (x, y) => x.reduce((s, v, i) => s + v * y[i], 0);

(async () => {
  const m = await TextEmbedding.create();
  const texts = ["hello world", "38.5°C — café", "بناء", "حريق"];
  const batch = m.embed(texts);
  assert.strictEqual(batch.length, 4);
  texts.forEach((t, i) => {
    const v = m.embedOne(t);
    assert.strictEqual(v.length, DIM);
    assert(cos(v, batch[i]) > 0.9999);
  });
  assert(Math.abs(batch[0][0] - 0.0152) < 2e-3 && Math.abs(batch[0][3] + 0.0742) < 2e-3); // reference
  assert(cos(batch[2], batch[3]) < 0.999, "different Arabic words must differ");
  assert(cos(m.embedOne("hello\0 world"), batch[0]) > 0.9999);
  m.embedOne("word ".repeat(50000)); // far beyond 512 tokens and the WASM stack
  assert.deepStrictEqual(m.embed([]), []);
  assert.throws(() => m.embedOne(42));
  assert.throws(() => m.embed(["ok", null]));
  m.free();
  m.free();
  assert.throws(() => m.embedOne("x"));

  // a tampered or truncated download must never end up in the cache
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "fte-"));
  const srv = http.createServer((q, r) => {
    if (q.url === "/short") { r.writeHead(200, { "Content-Length": 1000 }); r.write("x"); setTimeout(() => r.destroy(), 50); }
    else if (q.url === "/moved") { r.writeHead(302, { Location: "/tampered" }); r.end(); }
    else r.end("not the model");
  });
  await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
  for (const p of ["tampered", "short", "moved"])
    await assert.rejects(download(`http://127.0.0.1:${srv.address().port}/${p}`, path.join(dir, "model.fte"), "00"));
  assert.deepStrictEqual(fs.readdirSync(dir), []);
  srv.close();
  fs.rmdirSync(dir);
  console.log(`OK (${b || "default"} backend)`);
})().catch((e) => {
  console.error("FAIL:", e);
  process.exit(1);
});
