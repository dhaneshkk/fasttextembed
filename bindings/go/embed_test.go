package fasttextembed

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

func TestEmbed(t *testing.T) {
	m, err := New()
	if err != nil {
		t.Fatal(err)
	}
	defer m.Free()
	v := m.EmbedOne("hello world")
	if len(v) != Dim {
		t.Fatalf("dim %d", len(v))
	}
	t.Logf("dim=%d first5=%v", len(v), v[:5])
	b := m.Embed([]string{"hello world", "the quick brown fox"})
	t.Logf("batch=%dx%d", len(b), len(b[0]))
}

func cosine(a, b []float32) (d float32) {
	for i := range a {
		d += a[i] * b[i]
	}
	return
}

func TestSharedBetweenGoroutines(t *testing.T) {
	m, err := New()
	if err != nil {
		t.Fatal(err)
	}
	texts := []string{"hello world", "gas leak near the crane", "38.5°C — café"}
	gold := m.Embed(texts)
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				k := (g + i) % len(texts)
				if c := cosine(m.EmbedOne(texts[k]), gold[k]); !(c > 0.9999) {
					t.Errorf("wrong vector for %q: cosine %f", texts[k], c)
				}
			}
		}(g)
	}
	wg.Wait()
	if c := cosine(m.EmbedOne("hello\x00 world"), gold[0]); !(c > 0.9999) {
		t.Errorf("NUL byte cut the text short: cosine %f", c)
	}
	m.Free()
	m.Free()
	if _, err := m.TryEmbedOne("x"); err == nil {
		t.Error("use after Free must be an error")
	}
}

func TestBadDownloadLeavesNothingBehind(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/short" {
			w.Header().Set("Content-Length", "1000")
		}
		w.Write([]byte("not the model"))
	}))
	defer srv.Close()
	dir := t.TempDir()
	for _, path := range []string{"/tampered", "/short"} {
		if err := download(srv.URL+path, filepath.Join(dir, "model.fte"), "00"); err == nil {
			t.Errorf("%s: bad download was accepted", path)
		}
	}
	if left, _ := os.ReadDir(dir); len(left) != 0 {
		t.Errorf("left behind: %v", left)
	}
}
