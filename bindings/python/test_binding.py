"""Binding tests: FTE_MODEL_DIR=<repo root> python bindings/python/test_binding.py"""
import functools
import http.server
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import fasttextembed as fte


def close(a, b):
    return sum(x * y for x, y in zip(a, b)) > 0.9999


m = fte.TextEmbedding()
texts = ["hello world", "gas leak near the crane", "38.5\u00b0C \u2014 caf\u00e9", "\u0628\u0646\u0627\u0621"]
gold = m.embed(texts)
assert all(len(v) == fte.DIM for v in gold)
with ThreadPoolExecutor(8) as ex:  # one shared instance, many threads
    res = list(ex.map(lambda i: close(m.embed_one(texts[i % 4]), gold[i % 4]), range(200)))
assert all(res), f"{res.count(False)} wrong vectors"
assert m.embed([]) == []
assert close(m.embed_one("hello\0 world"), gold[0])  # NUL is dropped, the text is not cut


# downloads: a truncated or tampered file must never end up in the cache
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


with tempfile.TemporaryDirectory() as srv, tempfile.TemporaryDirectory() as cache:
    for n in ("model.fte", "vocab.tsv"):
        with open(os.path.join(srv, n), "wb") as f:
            f.write(b"not the model")
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=srv))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    fte._RELEASE_URL = fte.DEFAULT_MODEL_URL = f"http://127.0.0.1:{httpd.server_port}"
    dst = os.path.join(cache, "model.fte")
    try:
        fte._download("model.fte", dst)
        raise SystemExit("tampered download was accepted")
    except OSError as e:
        assert "checksum" in str(e), e
    assert os.listdir(cache) == []
    httpd.shutdown()
print("python binding OK")
