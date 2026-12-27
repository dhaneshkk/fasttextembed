#!/usr/bin/env python3
"""Check the C tokenizer against Hugging Face `tokenizers` (dev only: `pip install tokenizers`).

    python tools/check_tokenizer.py          # every code point, then random mixed text
    python tools/check_tokenizer.py --golden # also rewrite tests/data/golden_unicode.txt
"""
import ctypes
import os
import random
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
vocab = {}
for line in open("vocab.tsv", encoding="utf-8", newline="\n"):
    tok, i = line.rstrip("\n").rsplit("\t", 1)
    vocab[tok] = int(i)
ref = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100))
ref.normalizer = normalizers.BertNormalizer(lowercase=True)
ref.pre_tokenizer = pre_tokenizers.BertPreTokenizer()


def ref_ids(s):
    return [101] + ref.encode(s).ids[:510] + [102]


so = os.path.join(tempfile.mkdtemp(), "libtok.so")
subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-Isrc", "src/tokenizer/tokenizer.c", "-o", so], check=True)
lib = ctypes.CDLL(so)
h = ctypes.c_void_p()
assert lib.fte_tokenizer_load(b"vocab.tsv", ctypes.byref(h)) == 0


def c_ids(s):
    buf = (ctypes.c_int * 512)()
    return buf[: lib.fte_tokenizer_encode(h, s.encode(), buf, 512)]


bad = total = 0


def check(s):
    global bad, total
    total += 1
    if c_ids(s) != ref_ids(s):
        bad += 1
        if bad <= 10:
            print("MISMATCH", ascii(s[:80]), c_ids(s)[:12], ref_ids(s)[:12])


for cp in range(1, 0x110000):
    if not 0xD800 <= cp < 0xE000:
        check("a" + chr(cp) + "b " + chr(cp))
print(f"code points: {total} checked, {bad} mismatches")

rng = random.Random(0)
blocks = [(0x20, 0x7F), (0x20, 0x7F), (0x61, 0x7B), (0xA0, 0x250), (0x300, 0x370), (0x370, 0x400), (0x400, 0x530),
          (0x590, 0x700), (0x900, 0xE00), (0xB80, 0xC00), (0x1E00, 0x2070), (0x20A0, 0x2200),
          (0x3000, 0x3100), (0x4E00, 0x4F00), (0xAC00, 0xAD00), (0x1F300, 0x1F700), (1, 0x20)]
for _ in range(100000):
    s = ""
    for _ in range(rng.randint(1, 12)):
        lo, hi = rng.choice(blocks)
        s += "".join(chr(rng.randrange(lo, hi)) for _ in range(rng.choice([1, 2, 5, 8, 120 if rng.random() < .02 else 3])))
        s += rng.choice(["", " ", ""])
    check(s)
words = [w for w in vocab if not w.startswith("[")]
for _ in range(20000):   # vocabulary words glued together, and long documents
    check("".join(w.removeprefix("##") + rng.choice(["", " "]) for w in rng.choices(words, k=rng.choice([2, 5, 30, 900 if rng.random() < .1 else 8]))))
print(f"total: {total} checked, {bad} mismatches")

if "--golden" in sys.argv:
    docs = ["café résumé naïve", "The patient’s “fall” was witnessed", "hard hats — mandatory on site",
            "38.5°C, 5 µg dose, price €50", "• wear gloves • wear helmet", "hello\u00a0world", "\ufeffhello\u200b world",
            "Müller fährt über die Straße", "السلامة في موقع العمل", "بناء", "حريق", "பாதுகாப்பு முதலில்", "安全第一 first",
            "한국어 안전", "ΣΑΣ Ωμέγα İstanbul", "hel\x01lo wor\x7fld", "ab字cd xyz😀 😀", "x" * 100, "x" * 101,
            "!!! ... ???", "   ", "UPPER lower MiXeD"]
    with open("tests/data/golden_unicode.txt", "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(d + "\t" + ",".join(map(str, ref_ids(d))) + "\n")
sys.exit(bad != 0)
