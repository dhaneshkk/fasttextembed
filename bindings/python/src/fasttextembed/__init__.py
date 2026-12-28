"""fasttextembed — fast, dependency-free text embeddings (BAAI/bge-small-en-v1.5).

    from fasttextembed import TextEmbedding
    model = TextEmbedding()                      # downloads the model on first use, caches it
    vecs = model.embed(["hello world", "fast"])  # -> list of 384-float lists
    one  = model.embed_one("hello world")        # -> a single 384-float list

The heavy lifting is a small pure-C library (loaded via ctypes); no PyTorch, no ONNX Runtime.
"""
import ctypes
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

__version__ = "0.0.0"  # placeholder — CI stamps the real version from the release tag
DIM = 384

# Where to fetch the model on first use. Override with FTE_MODEL_URL (a directory URL that
# contains model.fte and vocab.tsv) or point FTE_MODEL_DIR at local files.
_RELEASE_URL = "https://github.com/cemsina/fasttextembed/releases/download/v1.0.0"
DEFAULT_MODEL_URL = os.environ.get("FTE_MODEL_URL", _RELEASE_URL)

# (size, SHA-256) of the release files; checked whenever they come from the release.
_RELEASE_FILES = {
    "model.fte": (66561280, "a527daa2fe5cf8424f02d8d32e50836b0f1b8e9fcf29f24ae087182c2cbe3411"),
    "vocab.tsv": (403530, "9eb3a1e8659e4192a5b17e66fd8d108b07ca932a8951a14ec9b9150f98b676b7"),
}

FTE_OK = 0
_ERRORS = {1: "io error", 2: "bad format", 3: "arch mismatch", 4: "out of memory", 5: "bad input"}


def _find_library():
    """Locate libfte (packaged next to this file, an env override, or a local build dir)."""
    names = ["libfte.so", "libfte.dylib", "fte.dll", "libfte.dll"]
    here = Path(__file__).parent
    candidates = []
    if os.environ.get("FTE_LIB"):
        candidates.append(Path(os.environ["FTE_LIB"]))
    dirs = [here, here / "lib"]
    if len(here.parents) > 3:  # running from a source checkout: <repo>/build
        dirs.append(here.parents[3] / "build")
    for d in dirs:
        candidates += [d / n for n in names]
    for c in candidates:
        if c.is_file():
            return str(c)
    raise OSError("libfte shared library not found; set FTE_LIB to its path")


def _cache_dir():
    base = os.environ.get("FTE_CACHE", os.path.join(Path.home(), ".cache", "fasttextembed"))
    Path(base).mkdir(parents=True, exist_ok=True)
    return base


def _download(name, dst):
    """Download to a private temporary file, verify it, then move it into place atomically."""
    url = f"{DEFAULT_MODEL_URL}/{name}"
    sys.stderr.write(f"fasttextembed: downloading {name} from {url} ...\n")
    fd, tmp = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=os.path.dirname(dst))
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=60) as r:
            length, got = r.headers.get("Content-Length"), 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
                got += len(chunk)
                f.write(chunk)
        if length is not None and got != int(length):
            raise OSError(f"incomplete download of {url}: {got} of {length} bytes")
        if DEFAULT_MODEL_URL == _RELEASE_URL and digest.hexdigest() != _RELEASE_FILES[name][1]:
            raise OSError(f"checksum mismatch for {url}")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _resolve_model_files():
    """Return (model.fte path, vocab.tsv path), downloading+caching on first use."""
    d = os.environ.get("FTE_MODEL_DIR")
    if d:
        return os.path.join(d, "model.fte"), os.path.join(d, "vocab.tsv")
    cache = _cache_dir()
    out = {}
    for name in ("model.fte", "vocab.tsv"):
        dst = os.path.join(cache, name)
        # a cached file of the wrong size is a leftover from an interrupted download
        ok = os.path.exists(dst) and (
            DEFAULT_MODEL_URL != _RELEASE_URL or os.path.getsize(dst) == _RELEASE_FILES[name][0])
        if not ok:
            _download(name, dst)
        out[name] = dst
    return out["model.fte"], out["vocab.tsv"]


def _encode(text):
    # The C API is NUL-terminated. The BERT normalizer drops U+0000, so dropping it here gives
    # the reference result instead of silently cutting the text short.
    return text.encode("utf-8").replace(b"\0", b"")


class _Lib:
    _inst = None

    @classmethod
    def get(cls):
        if cls._inst is None:
            lib = ctypes.CDLL(_find_library())
            lib.fte_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
            lib.fte_init.restype = ctypes.c_int
            lib.fte_embed.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float)]
            lib.fte_embed.restype = ctypes.c_int
            lib.fte_embed_batch.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            lib.fte_embed_batch.restype = ctypes.c_int
            lib.fte_free.argtypes = [ctypes.c_void_p]
            cls._inst = lib
        return cls._inst


class TextEmbedding:
    """Embeds text with bge-small-en-v1.5 into 384-dim unit vectors.

    One instance can be shared by any number of threads."""

    def __init__(self, model_path=None, vocab_path=None):
        if model_path is None or vocab_path is None:
            model_path, vocab_path = _resolve_model_files()
        self._lib = _Lib.get()
        self._h = ctypes.c_void_p()
        rc = self._lib.fte_init(os.fsencode(model_path), os.fsencode(vocab_path), ctypes.byref(self._h))
        if rc != FTE_OK:
            raise RuntimeError(f"fte_init failed: {_ERRORS.get(rc, rc)} ({model_path}, {vocab_path})")

    def embed_one(self, text):
        out = (ctypes.c_float * DIM)()
        rc = self._lib.fte_embed(self._h, _encode(text), out)
        if rc != FTE_OK:
            raise RuntimeError(f"fte_embed failed: {_ERRORS.get(rc, rc)}")
        return list(out)

    def embed(self, texts, threads=0):
        """Embed a list of strings. Returns a list of 384-float lists. threads<=0 = all cores."""
        texts = list(texts)
        n = len(texts)
        if n == 0:
            return []
        arr = (ctypes.c_char_p * n)(*[_encode(t) for t in texts])
        out = (ctypes.c_float * (n * DIM))()
        rc = self._lib.fte_embed_batch(self._h, arr, n, out, threads)
        if rc != FTE_OK:
            raise RuntimeError(f"fte_embed_batch failed: {_ERRORS.get(rc, rc)}")
        return [list(out[i * DIM:(i + 1) * DIM]) for i in range(n)]

    def __del__(self):
        try:
            if getattr(self, "_h", None):
                self._lib.fte_free(self._h)
        except Exception:
            pass
