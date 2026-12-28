// Package fasttextembed provides fast, dependency-free text embeddings for
// BAAI/bge-small-en-v1.5, powered by a small pure-C engine (compiled via cgo).
// The model (~64 MB) is downloaded and cached on first use.
package fasttextembed

/*
#cgo CFLAGS: -I${SRCDIR}/csrc/include -I${SRCDIR}/csrc/src -I${SRCDIR}/../../include -I${SRCDIR}/../../src -O3
#cgo LDFLAGS: -lm -lpthread
#include <stdlib.h>
#include "fte/fte.h"
*/
import "C"

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"
)

// Dim is the embedding dimensionality.
const Dim = 384

const defaultURL = "https://github.com/cemsina/fasttextembed/releases/download/v1.0.0"

// Size and SHA-256 of the release files; checked whenever they come from the release.
var releaseFiles = []struct {
	name string
	size int64
	sha  string
}{
	{"model.fte", 66561280, "a527daa2fe5cf8424f02d8d32e50836b0f1b8e9fcf29f24ae087182c2cbe3411"},
	{"vocab.tsv", 403530, "9eb3a1e8659e4192a5b17e66fd8d108b07ca932a8951a14ec9b9150f98b676b7"},
}

// Model holds an initialized engine. One Model may be shared by any number of goroutines.
type Model struct {
	h *C.fte_model
}

func cacheDir() string {
	d := os.Getenv("FTE_CACHE")
	if d == "" {
		home, _ := os.UserHomeDir()
		d = filepath.Join(home, ".cache", "fasttextembed")
	}
	os.MkdirAll(d, 0o755)
	return d
}

// download writes to a private temporary file, verifies it (if sha is not empty), then renames
// it into place, so an interrupted or tampered download never ends up in the cache.
func download(url, dst, sha string) (err error) {
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("HTTP %d for %s", resp.StatusCode, url)
	}
	f, err := os.CreateTemp(filepath.Dir(dst), filepath.Base(dst)+".*.part")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(f.Name())
		}
	}()
	h := sha256.New()
	if _, err = io.Copy(io.MultiWriter(f, h), resp.Body); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); sha != "" && got != sha {
		return fmt.Errorf("checksum mismatch for %s", url)
	}
	if err = f.Chmod(0o644); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), dst)
}

// resolveModel returns (model.fte, vocab.tsv) paths, downloading+caching on first use.
func resolveModel() (string, string, error) {
	if dir := os.Getenv("FTE_MODEL_DIR"); dir != "" {
		return filepath.Join(dir, "model.fte"), filepath.Join(dir, "vocab.tsv"), nil
	}
	url := os.Getenv("FTE_MODEL_URL")
	if url == "" {
		url = defaultURL
	}
	cache := cacheDir()
	release := url == defaultURL
	for _, rf := range releaseFiles {
		dst := filepath.Join(cache, rf.name)
		// a cached file of the wrong size is a leftover from an interrupted download
		if st, err := os.Stat(dst); err == nil && (!release || st.Size() == rf.size) {
			continue
		}
		fmt.Fprintf(os.Stderr, "fasttextembed: downloading %s ...\n", rf.name)
		sha := ""
		if release {
			sha = rf.sha
		}
		if err := download(url+"/"+rf.name, dst, sha); err != nil {
			return "", "", err
		}
	}
	return filepath.Join(cache, "model.fte"), filepath.Join(cache, "vocab.tsv"), nil
}

// New initializes a Model (downloading the model on first use).
func New() (*Model, error) {
	fte, vocab, err := resolveModel()
	if err != nil {
		return nil, err
	}
	cf, cv := C.CString(fte), C.CString(vocab)
	defer C.free(unsafe.Pointer(cf))
	defer C.free(unsafe.Pointer(cv))
	var h *C.fte_model
	if err := check("fte_init", C.fte_init(cf, cv, &h)); err != nil {
		return nil, err
	}
	return &Model{h: h}, nil
}

func check(what string, rc C.fte_status) error {
	if rc == C.FTE_OK {
		return nil
	}
	return fmt.Errorf("%s failed: %s", what, C.GoString(C.fte_strerror(rc)))
}

var errFreed = errors.New("fasttextembed: use of a freed Model")

// cText drops NUL bytes: the C API is NUL-terminated and the BERT normalizer drops U+0000.
func cText(s string) *C.char { return C.CString(strings.ReplaceAll(s, "\x00", "")) }

// EmbedOne returns the 384-dim embedding of a single string. It panics if the engine fails
// (out of memory, or the Model was freed); use TryEmbedOne to get an error instead.
func (m *Model) EmbedOne(text string) []float32 {
	v, err := m.TryEmbedOne(text)
	if err != nil {
		panic(err)
	}
	return v
}

// TryEmbedOne is EmbedOne with an error result.
func (m *Model) TryEmbedOne(text string) ([]float32, error) {
	if m.h == nil {
		return nil, errFreed
	}
	ct := cText(text)
	defer C.free(unsafe.Pointer(ct))
	out := make([]float32, Dim)
	rc := C.fte_embed(m.h, ct, (*C.float)(unsafe.Pointer(&out[0])))
	runtime.KeepAlive(m)
	if err := check("fte_embed", rc); err != nil {
		return nil, err
	}
	return out, nil
}

// Embed embeds many strings (parallel across cores). Returns one 384-vector per input. It panics
// if the engine fails; use TryEmbed to get an error instead.
func (m *Model) Embed(texts []string) [][]float32 {
	v, err := m.TryEmbed(texts)
	if err != nil {
		panic(err)
	}
	return v
}

// TryEmbed is Embed with an error result.
func (m *Model) TryEmbed(texts []string) ([][]float32, error) {
	if m.h == nil {
		return nil, errFreed
	}
	n := len(texts)
	if n == 0 {
		return nil, nil
	}
	cstrs := make([]*C.char, n)
	for i, t := range texts {
		cstrs[i] = cText(t)
	}
	defer func() {
		for _, p := range cstrs {
			C.free(unsafe.Pointer(p))
		}
	}()
	out := make([]float32, n*Dim)
	rc := C.fte_embed_batch(m.h, (**C.char)(unsafe.Pointer(&cstrs[0])), C.size_t(n),
		(*C.float)(unsafe.Pointer(&out[0])), 0)
	runtime.KeepAlive(m)
	if err := check("fte_embed_batch", rc); err != nil {
		return nil, err
	}
	res := make([][]float32, n)
	for i := range res {
		res[i] = out[i*Dim : (i+1)*Dim : (i+1)*Dim]
	}
	return res, nil
}

// Free releases the engine. No other call may be in progress. Calling it twice is harmless.
func (m *Model) Free() {
	C.fte_free(m.h)
	m.h = nil
}
