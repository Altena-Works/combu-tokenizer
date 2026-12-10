use ctok::{CombuTok, CtokDirBasis, CtokScratch, CtokV2Encoded};
use pyo3::exceptions::{PyFileNotFoundError, PyIndexError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

/// Lossless encoded output from `CtokTokenizer.encode_v2()`.
#[pyclass(name = "CtokEncoded", frozen)]
#[derive(Clone)]
struct PyCtokEncoded {
    #[pyo3(get)]
    ids: Vec<usize>,
    #[pyo3(get)]
    utf8_codepoints: Vec<u32>,
}

#[pymethods]
impl PyCtokEncoded {
    #[new]
    #[pyo3(signature = (ids, utf8_codepoints = Vec::new()))]
    fn new(ids: Vec<usize>, utf8_codepoints: Vec<u32>) -> Self {
        Self {
            ids,
            utf8_codepoints,
        }
    }

    fn __len__(&self) -> usize {
        self.ids.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "CtokEncoded(len={}, utf8_vec_count={})",
            self.ids.len(),
            self.utf8_codepoints.len()
        )
    }
}

/// Fast Rust-backed CTOK tokenizer with tiktoken / Hugging Face style API.
#[pyclass(name = "CtokTokenizer", frozen)]
struct PyCtokTokenizer {
    inner: CombuTok,
}

impl PyCtokTokenizer {
    fn is_special(&self, id: usize) -> bool {
        id == self.inner.pad_id
            || id == self.inner.bos_id
            || id == self.inner.rev_bos_id
            || id == self.inner.eos_id
    }

    fn encode_ids_one(&self, text: &str, add_special_tokens: bool) -> Vec<usize> {
        let mut scratch = CtokScratch::new();
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if add_special_tokens {
            ids.push(self.inner.bos_id);
        }
        self.inner.encode_with_scratch(text, &mut scratch, &mut ids);
        if add_special_tokens {
            ids.push(self.inner.eos_id);
        }
        ids
    }

    fn encode_v2_one(&self, text: &str, add_special_tokens: bool) -> PyCtokEncoded {
        let enc = self.inner.encode_v2(text);
        let mut ids = Vec::with_capacity(enc.ids.len() + if add_special_tokens { 2 } else { 0 });
        if add_special_tokens {
            ids.push(self.inner.bos_id);
        }
        ids.extend(enc.ids.iter().map(|&x| x as usize));
        if add_special_tokens {
            ids.push(self.inner.eos_id);
        }
        PyCtokEncoded {
            ids,
            utf8_codepoints: enc.utf8_codepoints,
        }
    }

    fn decode_ids_one(&self, ids: &[usize], skip_special_tokens: bool) -> String {
        if !skip_special_tokens {
            return self.inner.decode(ids);
        }
        let filtered: Vec<usize> = ids
            .iter()
            .copied()
            .filter(|&id| !self.is_special(id))
            .collect();
        self.inner.decode(&filtered)
    }

    fn decode_v2_one(
        &self,
        ids: &[usize],
        utf8_codepoints: &[u32],
        skip_special_tokens: bool,
    ) -> PyResult<String> {
        let mut u32_ids = Vec::with_capacity(ids.len());
        for &id in ids {
            if skip_special_tokens && self.is_special(id) {
                continue;
            }
            let tid = u32::try_from(id)
                .map_err(|_| PyValueError::new_err(format!("token id out of u32 range: {id}")))?;
            u32_ids.push(tid);
        }
        let enc = CtokV2Encoded {
            ids: u32_ids,
            utf8_codepoints: utf8_codepoints.to_vec(),
        };
        Ok(self.inner.decode_v2(&enc))
    }
}

#[pymethods]
impl PyCtokTokenizer {
    /// Load a `.ctok` model file from disk.
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        if !Path::new(path).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "CTOK model file not found: {path}"
            )));
        }
        let inner = CombuTok::load(path).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Load a `.ctok` model directly from raw bytes.
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CombuTok::from_bytes(data).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn version(&self) -> u32 {
        self.inner.version
    }

    #[getter]
    fn pad_token_id(&self) -> usize {
        self.inner.pad_id
    }

    #[getter]
    fn bos_token_id(&self) -> usize {
        self.inner.bos_id
    }

    #[getter]
    fn rev_bos_token_id(&self) -> usize {
        self.inner.rev_bos_id
    }

    #[getter]
    fn eos_token_id(&self) -> usize {
        self.inner.eos_id
    }

    #[getter]
    fn utf8_vec_token_id(&self) -> usize {
        self.inner.utf8_vec_id as usize
    }

    /// Encode text into a list of token IDs (standard `tiktoken` / HF style).
    ///
    /// Note: for `ver >= 4` models, out-of-vocabulary characters map to `utf8_vec_token_id`
    /// without returning the side-channel codepoints (so `decode(encode(x))` is lossy for OOV).
    /// Use `encode_v2` / `decode_v2` for 100% lossless roundtrip across all Unicode, digit runs,
    /// and bit-packed Hangul.
    #[pyo3(signature = (text, add_special_tokens = false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<usize> {
        self.encode_ids_one(text, add_special_tokens)
    }

    /// Decode a list of token IDs back to a string (OOV `<UTF8_VEC>` tokens render literally;
    /// use `decode_v2` with `CtokEncoded` for lossless reconstruction).
    #[pyo3(signature = (ids, skip_special_tokens = false))]
    fn decode(&self, ids: Vec<usize>, skip_special_tokens: bool) -> String {
        self.decode_ids_one(&ids, skip_special_tokens)
    }

    /// Losslessly encode text into `(ids, utf8_codepoints)` (`CtokEncoded`).
    #[pyo3(signature = (text, add_special_tokens = false))]
    fn encode_v2(&self, text: &str, add_special_tokens: bool) -> PyCtokEncoded {
        self.encode_v2_one(text, add_special_tokens)
    }

    /// Losslessly decode a `CtokEncoded` object back to the exact original string.
    #[pyo3(signature = (encoded, skip_special_tokens = false))]
    fn decode_v2(&self, encoded: &PyCtokEncoded, skip_special_tokens: bool) -> PyResult<String> {
        self.decode_v2_one(&encoded.ids, &encoded.utf8_codepoints, skip_special_tokens)
    }

    /// Parallel batch encode (releases the Python GIL and uses Rust Rayon threads).
    #[pyo3(signature = (texts, add_special_tokens = false))]
    fn encode_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        add_special_tokens: bool,
    ) -> Vec<Vec<usize>> {
        py.allow_threads(|| {
            texts
                .par_iter()
                .map(|t| self.encode_ids_one(t, add_special_tokens))
                .collect()
        })
    }

    /// Parallel lossless batch encode (releases the Python GIL).
    #[pyo3(signature = (texts, add_special_tokens = false))]
    fn encode_v2_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        add_special_tokens: bool,
    ) -> Vec<PyCtokEncoded> {
        py.allow_threads(|| {
            texts
                .par_iter()
                .map(|t| self.encode_v2_one(t, add_special_tokens))
                .collect()
        })
    }

    /// Batch decode lists of token IDs.
    #[pyo3(signature = (sequences, skip_special_tokens = false))]
    fn decode_batch(
        &self,
        py: Python<'_>,
        sequences: Vec<Vec<usize>>,
        skip_special_tokens: bool,
    ) -> Vec<String> {
        py.allow_threads(|| {
            sequences
                .par_iter()
                .map(|ids| self.decode_ids_one(ids, skip_special_tokens))
                .collect()
        })
    }

    /// Tokenize text into human-readable token piece strings (lossless for OOV chars).
    fn tokenize(&self, text: &str) -> Vec<String> {
        let enc = self.inner.encode_v2(text);
        let mut out = Vec::with_capacity(enc.ids.len());
        let mut cp_idx = 0usize;
        for &tid in &enc.ids {
            if tid == self.inner.utf8_vec_id {
                if let Some(&cp) = enc.utf8_codepoints.get(cp_idx) {
                    cp_idx += 1;
                    let mut s = String::with_capacity(7);
                    if ctok::try_unpack_side_channel_payload(cp, &mut s).is_ok() {
                        out.push(s);
                        continue;
                    }
                }
                out.push("<UTF8_VEC>".to_string());
            } else {
                out.push(self.inner.piece_str(tid as usize).to_string());
            }
        }
        out
    }

    /// Return the vocabulary string piece for a token ID.
    fn id_to_piece(&self, token_id: usize) -> PyResult<String> {
        if token_id >= self.inner.vocab_size {
            return Err(PyIndexError::new_err(format!(
                "token_id {token_id} out of range (vocab_size={})",
                self.inner.vocab_size
            )));
        }
        Ok(self.inner.piece_str(token_id).to_string())
    }

    /// Look up the token ID for an exact vocabulary piece, or `None` if absent.
    fn piece_to_id(&self, piece: &str) -> Option<usize> {
        if piece.is_empty() {
            return None;
        }
        if let Some(tid) = self.inner.lookup_whole_chunk(piece.as_bytes()) {
            return Some(tid as usize);
        }
        let mut chars = piece.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            if let Some(tid) = self.inner.lookup_char(ch) {
                return Some(tid as usize);
            }
        }
        (0..self.inner.vocab_size).find(|&tid| self.inner.piece_str(tid) == piece)
    }

    /// Return the full `{piece: id}` vocabulary mapping.
    fn get_vocab(&self) -> HashMap<String, usize> {
        let mut map = HashMap::with_capacity(self.inner.vocab_size);
        for tid in 0..self.inner.vocab_size {
            map.insert(self.inner.piece_str(tid).to_string(), tid);
        }
        map
    }

    fn __len__(&self) -> usize {
        self.inner.vocab_size
    }

    fn __repr__(&self) -> String {
        format!(
            "CtokTokenizer(vocab_size={}, version={})",
            self.inner.vocab_size, self.inner.version
        )
    }
}

/// Optional 32-dim per-token direction basis (`.glyph`, format `KGLY`).
#[pyclass(name = "CtokDirBasis", frozen)]
struct PyCtokDirBasis {
    inner: CtokDirBasis,
}

#[pymethods]
impl PyCtokDirBasis {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        if !Path::new(path).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "KGLY glyph file not found: {path}"
            )));
        }
        let inner = CtokDirBasis::load(path).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[pyo3(signature = (token_id, utf8_vec_id = 4, utf8_cp = None))]
    fn token_dir_vec(&self, token_id: u32, utf8_vec_id: u32, utf8_cp: Option<u32>) -> Vec<f32> {
        self.inner
            .token_dir_vec(token_id, utf8_vec_id, utf8_cp)
            .to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "CtokDirBasis(vocab_size={}, dim={})",
            self.inner.vocab_size, self.inner.dim
        )
    }
}

#[pymodule]
fn _ctok(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCtokTokenizer>()?;
    m.add_class::<PyCtokEncoded>()?;
    m.add_class::<PyCtokDirBasis>()?;
    Ok(())
}
