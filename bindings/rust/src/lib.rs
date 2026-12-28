//! Fast, dependency-free text embeddings for `BAAI/bge-small-en-v1.5`, powered by a small
//! pure-C engine. The model (~64 MB) is downloaded and cached on first use.
//!
//! ```no_run
//! use fasttextembed::TextEmbedding;
//! let model = TextEmbedding::new().unwrap();
//! let vecs = model.embed(&["hello world", "fast"]);   // Vec<Vec<f32>>, 384-dim
//! ```
mod sha256;

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

pub const DIM: usize = 384;

extern "C" {
    fn fte_init(path: *const c_char, vocab: *const c_char, out: *mut *mut c_void) -> c_int;
    fn fte_embed(m: *mut c_void, text: *const c_char, out: *mut f32) -> c_int;
    fn fte_embed_batch(m: *mut c_void, texts: *const *const c_char, n: usize, out: *mut f32, threads: c_int) -> c_int;
    fn fte_free(m: *mut c_void);
}

const DEFAULT_URL: &str = "https://github.com/cemsina/fasttextembed/releases/download/v1.0.0";

fn cache_dir() -> PathBuf {
    let base = std::env::var("FTE_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/fasttextembed"));
    let _ = std::fs::create_dir_all(&base);
    base
}

// (name, size, SHA-256) of the release files; checked whenever they come from the release.
const RELEASE_FILES: [(&str, u64, &str); 2] = [
    ("model.fte", 66561280, "a527daa2fe5cf8424f02d8d32e50836b0f1b8e9fcf29f24ae087182c2cbe3411"),
    ("vocab.tsv", 403530, "9eb3a1e8659e4192a5b17e66fd8d108b07ca932a8951a14ec9b9150f98b676b7"),
];

// Download to a private temporary file, verify it, then rename it into place, so that an
// interrupted or tampered download never ends up in the cache.
fn download(url: &str, dst: &Path, sha: Option<&str>) -> Result<(), String> {
    let tmp = dst.with_extension(format!("{}.part", std::process::id()));
    let run = || -> Result<(), String> {
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "-o"])
            .arg(&tmp)
            .arg("--")
            .arg(url)
            .status()
            .map_err(|e| format!("curl failed ({e}); set FTE_MODEL_DIR to local files"))?;
        if !status.success() {
            return Err(format!("download of {url} failed; set FTE_MODEL_DIR to local files"));
        }
        if let Some(want) = sha {
            let f = std::fs::File::open(&tmp).map_err(|e| e.to_string())?;
            if sha256::hex_digest(f).map_err(|e| e.to_string())? != want {
                return Err(format!("checksum mismatch for {url}"));
            }
        }
        std::fs::rename(&tmp, dst).map_err(|e| format!("cannot write {}: {e}", dst.display()))
    };
    let r = run();
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

// Returns (model.fte path, vocab.tsv path), downloading+caching on first use (via curl).
fn resolve_model() -> Result<(PathBuf, PathBuf), String> {
    if let Ok(dir) = std::env::var("FTE_MODEL_DIR") {
        let d = PathBuf::from(dir);
        return Ok((d.join("model.fte"), d.join("vocab.tsv")));
    }
    let url = std::env::var("FTE_MODEL_URL").unwrap_or_else(|_| DEFAULT_URL.to_string());
    let release = url == DEFAULT_URL;
    let cache = cache_dir();
    for (name, size, sha) in RELEASE_FILES {
        let dst = cache.join(name);
        // a cached file of the wrong size is a leftover from an interrupted download
        let ok = std::fs::metadata(&dst).map(|m| !release || m.len() == size).unwrap_or(false);
        if !ok {
            eprintln!("fasttextembed: downloading {name} ...");
            download(&format!("{url}/{name}"), &dst, release.then_some(sha))?;
        }
    }
    Ok((cache.join("model.fte"), cache.join("vocab.tsv")))
}

fn c_path(p: &Path) -> Result<CString, String> {
    let s = p.to_str().ok_or_else(|| format!("path is not UTF-8: {}", p.display()))?;
    CString::new(s).map_err(|_| "path contains a NUL byte".to_string())
}

// The C API is NUL-terminated. The BERT normalizer drops U+0000, so dropping it here gives the
// reference result.
fn c_text(text: &str) -> CString {
    let bytes: Vec<u8> = text.bytes().filter(|&b| b != 0).collect();
    CString::new(bytes).expect("NUL bytes were removed")
}

fn check(what: &str, rc: c_int) -> Result<(), String> {
    let msg = match rc {
        0 => return Ok(()),
        1 => "io error",
        2 => "bad format (corrupt or truncated model file)",
        3 => "arch mismatch",
        4 => "out of memory",
        _ => "bad input",
    };
    Err(format!("{what} failed: {msg}"))
}

/// A loaded model. Share one between threads (`&model`, `Arc<TextEmbedding>`).
pub struct TextEmbedding {
    h: *mut c_void,
}

// SAFETY: fte_embed and fte_embed_batch may be called concurrently on one model (see fte.h), and
// fte_free only runs in Drop, when no other reference exists.
unsafe impl Send for TextEmbedding {}
unsafe impl Sync for TextEmbedding {}

impl TextEmbedding {
    /// Load the model, downloading it on first use.
    pub fn new() -> Result<Self, String> {
        let (fte, vocab) = resolve_model()?;
        Self::from_files(fte, vocab)
    }

    /// Load the model from local files.
    pub fn from_files(fte: impl AsRef<Path>, vocab: impl AsRef<Path>) -> Result<Self, String> {
        let (cf, cv) = (c_path(fte.as_ref())?, c_path(vocab.as_ref())?);
        let mut h: *mut c_void = std::ptr::null_mut();
        check("fte_init", unsafe { fte_init(cf.as_ptr(), cv.as_ptr(), &mut h) })?;
        Ok(TextEmbedding { h })
    }

    /// Embed one string. Panics if the engine fails (out of memory); see [`Self::try_embed_one`].
    pub fn embed_one(&self, text: &str) -> Vec<f32> {
        self.try_embed_one(text).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_embed_one(&self, text: &str) -> Result<Vec<f32>, String> {
        let c = c_text(text);
        let mut out = vec![0f32; DIM];
        check("fte_embed", unsafe { fte_embed(self.h, c.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// Embed many strings on all available cores. Panics if the engine fails (out of memory); see
    /// [`Self::try_embed`].
    pub fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        self.try_embed(texts).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let n = texts.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let cstrs: Vec<CString> = texts.iter().map(|t| c_text(t)).collect();
        let ptrs: Vec<*const c_char> = cstrs.iter().map(|c| c.as_ptr()).collect();
        let mut out = vec![0f32; n * DIM];
        check("fte_embed_batch", unsafe { fte_embed_batch(self.h, ptrs.as_ptr(), n, out.as_mut_ptr(), 0) })?;
        Ok(out.chunks(DIM).map(|c| c.to_vec()).collect())
    }
}

impl Drop for TextEmbedding {
    fn drop(&mut self) {
        unsafe { fte_free(self.h) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>() > 0.9999
    }

    #[test] // needs FTE_MODEL_DIR, or downloads the model
    fn shared_between_threads() {
        let m = TextEmbedding::new().unwrap();
        let texts = ["hello world", "gas leak near the crane", "38.5°C — café"];
        let gold = m.embed(&texts);
        std::thread::scope(|s| {
            for t in 0..6 {
                let (m, gold) = (&m, &gold);
                s.spawn(move || (0..20).for_each(|i| assert!(close(&m.embed_one(texts[(t + i) % 3]), &gold[(t + i) % 3]))));
            }
        });
        assert!(close(&m.embed_one("hello\0 world"), &gold[0])); // NUL no longer panics
    }

    #[test]
    fn bad_files_are_errors() {
        assert!(TextEmbedding::from_files("does/not/exist", "x").is_err());
        assert!(TextEmbedding::from_files("Cargo.toml", "Cargo.toml").is_err());
    }

    #[test]
    fn bad_download_leaves_nothing_behind() {
        let dir = std::env::temp_dir().join(format!("fte-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = format!("file://{}/Cargo.toml", env!("CARGO_MANIFEST_DIR"));
        assert!(download(&src, &dir.join("model.fte"), Some("00")).unwrap_err().contains("checksum"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
