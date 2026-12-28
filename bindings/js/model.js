// Resolves model.fte + vocab.tsv for Node: local dir, cache, or download-on-first-use.
"use strict";
const crypto = require("crypto");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { Transform } = require("stream");
const { pipeline } = require("stream/promises");

const RELEASE_URL = "https://github.com/cemsina/fasttextembed/releases/download/v1.0.0";
const BASE_URL = process.env.FTE_MODEL_URL || RELEASE_URL;

// Size and SHA-256 of the release files; checked whenever they come from the release.
const RELEASE_FILES = {
  "model.fte": { size: 66561280, sha: "a527daa2fe5cf8424f02d8d32e50836b0f1b8e9fcf29f24ae087182c2cbe3411" },
  "vocab.tsv": { size: 403530, sha: "9eb3a1e8659e4192a5b17e66fd8d108b07ca932a8951a14ec9b9150f98b676b7" },
};

function cacheDir() {
  const d = process.env.FTE_CACHE || path.join(os.homedir(), ".cache", "fasttextembed");
  fs.mkdirSync(d, { recursive: true });
  return d;
}

function get(url, redirects = 5) {
  const client = url.startsWith("http:") ? require("http") : require("https");
  return new Promise((resolve, reject) => {
    client.get(url, (res) => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        res.resume(); // follow redirect (GitHub release -> S3)
        if (redirects === 0) return reject(new Error(`too many redirects for ${url}`));
        return resolve(get(new URL(res.headers.location, url).href, redirects - 1));
      }
      if (res.statusCode !== 200) {
        res.resume();
        return reject(new Error(`HTTP ${res.statusCode} for ${url}`));
      }
      resolve(res);
    }).on("error", reject);
  });
}

// Download to a private temporary file, verify it, then rename it into place, so that an
// interrupted or tampered download never ends up in the cache.
async function download(url, dst, sha) {
  const tmp = `${dst}.${process.pid}.${crypto.randomBytes(4).toString("hex")}.part`;
  process.stderr.write(`fasttextembed: downloading ${path.basename(dst)} ...\n`);
  try {
    const res = await get(url);
    const hash = crypto.createHash("sha256");
    let got = 0;
    const tap = new Transform({
      transform(chunk, _enc, cb) { hash.update(chunk); got += chunk.length; cb(null, chunk); },
    });
    await pipeline(res, tap, fs.createWriteStream(tmp)); // rejects if the connection breaks
    const want = res.headers["content-length"];
    if (want !== undefined && got !== Number(want)) throw new Error(`incomplete download of ${url}`);
    if (sha && hash.digest("hex") !== sha) throw new Error(`checksum mismatch for ${url}`);
    fs.renameSync(tmp, dst);
  } catch (e) {
    fs.rmSync(tmp, { force: true });
    throw e;
  }
}

// Returns { fte: <path>, vocab: <path> }, downloading+caching on first use.
async function resolveModelPaths() {
  const dir = process.env.FTE_MODEL_DIR;
  if (dir) return { fte: path.join(dir, "model.fte"), vocab: path.join(dir, "vocab.tsv") };
  const cache = cacheDir();
  const release = BASE_URL === RELEASE_URL;
  for (const [name, { size, sha }] of Object.entries(RELEASE_FILES)) {
    const dst = path.join(cache, name);
    // a cached file of the wrong size is a leftover from an interrupted download
    const st = fs.existsSync(dst) ? fs.statSync(dst) : null;
    if (!st || (release && st.size !== size)) await download(`${BASE_URL}/${name}`, dst, release ? sha : null);
  }
  return { fte: path.join(cache, "model.fte"), vocab: path.join(cache, "vocab.tsv") };
}

// Returns { fte: Uint8Array, vocab: Uint8Array } (for the WASM backend).
async function resolveModelBytes() {
  const { fte, vocab } = await resolveModelPaths();
  return { fte: new Uint8Array(fs.readFileSync(fte)), vocab: new Uint8Array(fs.readFileSync(vocab)) };
}

module.exports = { resolveModelBytes, resolveModelPaths, download };
