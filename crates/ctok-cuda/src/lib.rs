//! `ctok-cuda`: Zero-dependency Rust FFI bridge to the CTOK-CUDA Warp-Register BPE GPU engine.
//!
//! Dynamically loads `ctok_cuda.dll` (Windows) or `libctok_cuda.so` (Linux) from:
//!   1. `CTOK_CUDA_LIB` environment variable
//!   2. `<exe_dir>/ctok_cuda.dll` or `<exe_dir>/../cuda/ctok_cuda.dll`
//!   3. `target/cuda/ctok_cuda.dll` (workspace default output of `cuda/build_cuda.ps1`)
//!   4. Standard OS library search path

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[repr(C)]
struct RawEngine {
    _private: [u8; 0],
}

type FnDeviceCount = unsafe extern "C" fn() -> c_int;
type FnDeviceInfo = unsafe extern "C" fn(c_int, *mut c_char, usize) -> c_int;
type FnCreate = unsafe extern "C" fn(*const c_char, c_int) -> *mut RawEngine;
type FnDestroy = unsafe extern "C" fn(*mut RawEngine);
type FnVersion = unsafe extern "C" fn(*const RawEngine) -> u32;
type FnVocabSize = unsafe extern "C" fn(*const RawEngine) -> u32;
type FnEncodeBatch = unsafe extern "C" fn(
    *mut RawEngine,
    *const u8,
    u32,
    *const u32,
    u32,
    *mut u32,
    u32,
    *mut u32,
    *mut u32,
) -> c_int;
type FnEncodeBatchV2 = unsafe extern "C" fn(
    *mut RawEngine,
    *const u8,
    u32,
    *const u32,
    u32,
    *mut u32,
    u32,
    *mut u32,
    *mut u32,
    *mut u32,
    u32,
    *mut u32,
    *mut u32,
) -> c_int;
type FnBenchBatch = unsafe extern "C" fn(
    *mut RawEngine,
    *const u8,
    u32,
    *const u32,
    u32,
    c_int,
    *mut CudaBenchResult,
    *mut u32,
    u32,
) -> c_int;

struct CudaApi {
    _lib: *mut c_void,
    device_count: FnDeviceCount,
    device_info: FnDeviceInfo,
    create: FnCreate,
    destroy: FnDestroy,
    version: FnVersion,
    vocab_size: FnVocabSize,
    encode_batch: FnEncodeBatch,
    encode_batch_v2: Option<FnEncodeBatchV2>,
    bench_batch: FnBenchBatch,
}

unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

#[cfg(windows)]
mod dynlib {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open(path: &std::ffi::CStr) -> *mut c_void {
        LoadLibraryA(path.as_ptr())
    }

    pub unsafe fn sym(lib: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
        GetProcAddress(lib, name.as_ptr())
    }

    pub const LIB_FILENAME: &str = "ctok_cuda.dll";
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void};

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open(path: &std::ffi::CStr) -> *mut c_void {
        dlopen(path.as_ptr(), 2) // RTLD_NOW
    }

    pub unsafe fn sym(lib: *mut c_void, name: &std::ffi::CStr) -> *mut c_void {
        dlsym(lib, name.as_ptr())
    }

    pub const LIB_FILENAME: &str = "libctok_cuda.so";
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(env_p) = std::env::var("CTOK_CUDA_LIB") {
        if !env_p.is_empty() {
            paths.push(PathBuf::from(env_p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(dynlib::LIB_FILENAME));
            if let Some(parent) = dir.parent() {
                paths.push(parent.join("cuda").join(dynlib::LIB_FILENAME));
            }
        }
    }
    paths.push(
        PathBuf::from("target")
            .join("cuda")
            .join(dynlib::LIB_FILENAME),
    );
    paths.push(PathBuf::from(dynlib::LIB_FILENAME));
    paths
}

fn load_api() -> Result<&'static CudaApi, String> {
    static API: OnceLock<Result<CudaApi, String>> = OnceLock::new();
    let res = API.get_or_init(|| {
        let mut handle = std::ptr::null_mut();
        let mut tried = Vec::new();
        for p in candidate_lib_paths() {
            let s = p.to_string_lossy().to_string();
            tried.push(s.clone());
            let Ok(cs) = CString::new(s) else { continue };
            let h = unsafe { dynlib::open(&cs) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
        if handle.is_null() {
            return Err(format!(
                "failed to load {} (run `cuda/build_cuda.ps1` first). Tried: {:?}",
                dynlib::LIB_FILENAME,
                tried
            ));
        }

        macro_rules! load_sym {
            ($name:literal, $ty:ty) => {{
                let cs = CString::new($name).unwrap();
                let p = unsafe { dynlib::sym(handle, &cs) };
                if p.is_null() {
                    return Err(format!(
                        "missing symbol '{}' in {}",
                        $name,
                        dynlib::LIB_FILENAME
                    ));
                }
                unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
            }};
        }

        let encode_batch_v2 = {
            let cs = CString::new("ctok_cuda_encode_batch_v2").unwrap();
            let p = unsafe { dynlib::sym(handle, &cs) };
            if p.is_null() {
                None
            } else {
                Some(unsafe { std::mem::transmute::<*mut c_void, FnEncodeBatchV2>(p) })
            }
        };

        Ok(CudaApi {
            _lib: handle,
            device_count: load_sym!("ctok_cuda_device_count", FnDeviceCount),
            device_info: load_sym!("ctok_cuda_device_info", FnDeviceInfo),
            create: load_sym!("ctok_cuda_create", FnCreate),
            destroy: load_sym!("ctok_cuda_destroy", FnDestroy),
            version: load_sym!("ctok_cuda_version", FnVersion),
            vocab_size: load_sym!("ctok_cuda_vocab_size", FnVocabSize),
            encode_batch: load_sym!("ctok_cuda_encode_batch", FnEncodeBatch),
            encode_batch_v2,
            bench_batch: load_sym!("ctok_cuda_bench_batch", FnBenchBatch),
        })
    });
    res.as_ref().map_err(Clone::clone)
}

pub fn device_count() -> Result<i32, String> {
    let api = load_api()?;
    Ok(unsafe { (api.device_count)() })
}

pub fn device_info(device_id: i32) -> Result<String, String> {
    let api = load_api()?;
    let mut buf = [0u8; 256];
    let rc = unsafe {
        (api.device_info)(
            device_id as c_int,
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
        )
    };
    if rc != 0 {
        return Err(format!("CUDA device {device_id} not available (rc={rc})"));
    }
    let cs = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
    Ok(cs.to_string_lossy().into_owned())
}

/// Mirror of `CtokCudaBenchStats` in `cuda/ctok_cuda.h` (see that header for the exact
/// definition of each measurement; throughputs are decimal GB/s of UTF-8 input).
#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct CudaBenchResult {
    /// Line-ordered pipeline with text already in VRAM; dense tokens stay in VRAM.
    pub ordered_gpu_resident_gb_s: f64,
    pub ordered_gpu_resident_mtok_s: f64,
    /// Same pipeline plus pinned H2D of the text and D2H of all tokens + line offsets.
    pub ordered_e2e_gb_s: f64,
    pub ordered_e2e_mtok_s: f64,
    /// Kernel-only reference (unordered chunk placement, padded output, no transfers).
    pub unordered_kernel_gb_s: f64,
    pub total_toks: u64,
    pub iters: u32,
}

pub struct CtokCudaEngine {
    api: &'static CudaApi,
    raw: *mut RawEngine,
}

impl CtokCudaEngine {
    pub fn load<P: AsRef<Path>>(ctok_path: P, device_id: i32) -> Result<Self, String> {
        let api = load_api()?;
        let p_str = ctok_path.as_ref().to_string_lossy().to_string();
        let cs = CString::new(p_str.clone()).map_err(|_| "path contains NUL byte".to_string())?;
        let raw = unsafe { (api.create)(cs.as_ptr(), device_id as c_int) };
        if raw.is_null() {
            return Err(format!(
                "ctok_cuda_create failed for '{p_str}' on device {device_id}"
            ));
        }
        Ok(Self { api, raw })
    }

    pub fn version(&self) -> u32 {
        unsafe { (self.api.version)(self.raw) }
    }

    pub fn vocab_size(&self) -> u32 {
        unsafe { (self.api.vocab_size)(self.raw) }
    }

    fn flatten_lines(lines: &[&str]) -> Result<(Vec<u8>, Vec<u32>), String> {
        if lines.len() > u32::MAX as usize {
            return Err(format!("batch line count {} exceeds u32::MAX", lines.len()));
        }
        let mut total_bytes = 0usize;
        for &s in lines {
            total_bytes = total_bytes
                .checked_add(s.len())
                .ok_or_else(|| "batch total byte length overflow".to_string())?;
        }
        if total_bytes > u32::MAX as usize {
            return Err(format!(
                "batch total UTF-8 length ({total_bytes} bytes) exceeds CUDA u32 limit (4 GiB)"
            ));
        }
        let mut utf8 = Vec::with_capacity(total_bytes);
        let mut line_offs = Vec::with_capacity(lines.len() + 1);
        line_offs.push(0u32);
        for &s in lines {
            utf8.extend_from_slice(s.as_bytes());
            line_offs.push(utf8.len() as u32);
        }
        Ok((utf8, line_offs))
    }

    fn initial_buf_cap(base_len: usize, n_lines: usize) -> usize {
        base_len
            .saturating_add(n_lines)
            .saturating_add(256)
            .clamp(1024, u32::MAX as usize)
    }

    /// Encode a batch of UTF-8 lines in exact deterministic order on GPU (IDs-only mode,
    /// matching CPU `CombuTok::encode` — does not bit-pack digit runs or Hangul).
    /// Returns `(flat_token_ids, per_line_offsets)`.
    pub fn encode_batch(&self, lines: &[&str]) -> Result<(Vec<u32>, Vec<u32>), String> {
        let (utf8, line_offs) = Self::flatten_lines(lines)?;

        let mut cap = Self::initial_buf_cap(utf8.len(), lines.len());
        let mut out_toks = vec![0u32; cap];
        let mut out_line_offs = vec![0u32; lines.len() + 1];
        let mut total_toks = 0u32;

        for attempt in 0..2 {
            let rc = unsafe {
                (self.api.encode_batch)(
                    self.raw,
                    utf8.as_ptr(),
                    utf8.len() as u32,
                    line_offs.as_ptr(),
                    lines.len() as u32,
                    out_toks.as_mut_ptr(),
                    cap as u32,
                    out_line_offs.as_mut_ptr(),
                    &mut total_toks,
                )
            };
            if rc == 0 {
                out_toks.truncate(total_toks as usize);
                return Ok((out_toks, out_line_offs));
            }
            if attempt == 0 && rc == 1 && (total_toks as usize) > cap {
                cap = total_toks as usize;
                out_toks.resize(cap, 0);
                continue;
            }
            return Err(format!("ctok_cuda_encode_batch failed (rc={rc})"));
        }
        unreachable!()
    }

    /// Lossless `ver >= 4` GPU batch encoding: returns `CtokV2Encoded` (`ids` + `utf8_codepoints`)
    /// per line directly from GPU (`ctok_cuda_encode_batch_v2`) so GPU-encoded output is 100%
    /// bit-exact with CPU `CombuTok::encode_v2` and decodable via `CombuTok::decode_v2`.
    pub fn encode_batch_v2(
        &self,
        lines: &[&str],
        cpu_tok: &ctok::CombuTok,
    ) -> Result<Vec<ctok::CtokV2Encoded>, String> {
        if let Some(f_v2) = self.api.encode_batch_v2 {
            let (utf8, line_offs) = Self::flatten_lines(lines)?;
            let mut tok_cap = Self::initial_buf_cap(utf8.len(), lines.len());
            let mut cp_cap = Self::initial_buf_cap(utf8.len() / 2, lines.len());
            let mut out_toks = vec![0u32; tok_cap];
            let mut out_cps = vec![0u32; cp_cap];
            let mut out_line_tok_offs = vec![0u32; lines.len() + 1];
            let mut out_line_cp_offs = vec![0u32; lines.len() + 1];
            let mut total_toks = 0u32;
            let mut total_cps = 0u32;

            for attempt in 0..2 {
                let rc = unsafe {
                    f_v2(
                        self.raw,
                        utf8.as_ptr(),
                        utf8.len() as u32,
                        line_offs.as_ptr(),
                        lines.len() as u32,
                        out_toks.as_mut_ptr(),
                        tok_cap as u32,
                        out_line_tok_offs.as_mut_ptr(),
                        &mut total_toks,
                        out_cps.as_mut_ptr(),
                        cp_cap as u32,
                        out_line_cp_offs.as_mut_ptr(),
                        &mut total_cps,
                    )
                };
                if rc == 0 {
                    out_toks.truncate(total_toks as usize);
                    out_cps.truncate(total_cps as usize);
                    let mut out = Vec::with_capacity(lines.len());
                    for li in 0..lines.len() {
                        let ts = out_line_tok_offs[li] as usize;
                        let te = out_line_tok_offs[li + 1] as usize;
                        let cs = out_line_cp_offs[li] as usize;
                        let ce = out_line_cp_offs[li + 1] as usize;
                        out.push(ctok::CtokV2Encoded {
                            ids: out_toks[ts..te].to_vec(),
                            utf8_codepoints: out_cps[cs..ce].to_vec(),
                        });
                    }
                    return Ok(out);
                }
                if attempt == 0
                    && rc == 1
                    && ((total_toks as usize) > tok_cap || (total_cps as usize) > cp_cap)
                {
                    tok_cap = (total_toks as usize).max(tok_cap);
                    cp_cap = (total_cps as usize).max(cp_cap);
                    out_toks.resize(tok_cap, 0);
                    out_cps.resize(cp_cap, 0);
                    continue;
                }
                return Err(format!("ctok_cuda_encode_batch_v2 failed (rc={rc})"));
            }
            unreachable!()
        }

        // Legacy fallback when loaded against an older `ctok_cuda` library without `encode_batch_v2`
        let (flat_ids, line_offs) = self.encode_batch(lines)?;
        let uv_id = cpu_tok.utf8_vec_id;
        let mut out = Vec::with_capacity(lines.len());
        for (li, &line) in lines.iter().enumerate() {
            let s = line_offs[li] as usize;
            let e = line_offs[li + 1] as usize;
            let ids = flat_ids[s..e].to_vec();
            let uv_count = ids.iter().filter(|&&id| id == uv_id).count();
            let mut utf8_codepoints = Vec::with_capacity(uv_count);
            if cpu_tok.version >= 5 && uv_count > 0 {
                cpu_tok.collect_side_channel_v5(line, &mut utf8_codepoints);
            } else if cpu_tok.version >= 4 && uv_count > 0 {
                for ch in line.chars() {
                    if cpu_tok.lookup_char(ch).is_none() {
                        utf8_codepoints.push(ch as u32);
                    }
                }
            }
            if utf8_codepoints.len() != uv_count {
                return Err(format!(
                    "GPU/CPU side-channel count mismatch on line {li}: GPU emitted {uv_count} <UTF8_VEC> tokens but CPU side-channel has {} entries (rebuild ctok_cuda)",
                    utf8_codepoints.len()
                ));
            }
            out.push(ctok::CtokV2Encoded {
                ids,
                utf8_codepoints,
            });
        }
        Ok(out)
    }

    pub fn bench_batch(&self, lines: &[&str], iters: i32) -> Result<CudaBenchResult, String> {
        let (utf8, line_offs) = Self::flatten_lines(lines)?;
        let mut res = CudaBenchResult::default();
        let rc = unsafe {
            (self.api.bench_batch)(
                self.raw,
                utf8.as_ptr(),
                utf8.len() as u32,
                line_offs.as_ptr(),
                lines.len() as u32,
                iters as c_int,
                &mut res,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return Err(format!("ctok_cuda_bench_batch failed (rc={rc})"));
        }
        Ok(res)
    }
}

impl Drop for CtokCudaEngine {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { (self.api.destroy)(self.raw) };
        }
    }
}
