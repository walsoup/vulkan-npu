//! Just enough of the OpenVINO C API to run one graph on the NPU, with its state kept in NPU buffers.
use crate::net::Graph;
use libloading::os::windows as w;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr::null_mut;

type P = *mut c_void;
type R<T> = Result<T, Box<dyn std::error::Error>>;
#[repr(C)]
struct Shape { rank: i64, dims: *const i64 }

macro_rules! api { ($($name:ident($($a:ty),*) -> $r:ty;)*) => {
    #[allow(non_snake_case)]
    struct Api { compile: unsafe extern "C" fn(P, P, *const c_char, usize, *mut P, ...) -> i32, $($name: unsafe extern "C" fn($($a),*) -> $r,)* }
    impl Api { unsafe fn load(l: &w::Library) -> R<Api> { unsafe { Ok(Api { compile: *l.get(b"ov_core_compile_model\0")?, $($name: *l.get(concat!(stringify!($name), "\0").as_bytes())?,)* }) } } }
} }
api! {
    ov_get_last_err_msg() -> *const c_char;
    ov_core_create(*mut P) -> i32;
    ov_core_read_model_from_memory_buffer(P, *const c_char, usize, P, *mut P) -> i32;
    ov_compiled_model_create_infer_request(P, *mut P) -> i32;
    ov_infer_request_get_input_tensor_by_index(P, usize, *mut P) -> i32;
    ov_infer_request_get_output_tensor_by_index(P, usize, *mut P) -> i32;
    ov_infer_request_set_input_tensor_by_index(P, usize, P) -> i32;
    ov_infer_request_start_async(P) -> i32;
    ov_infer_request_wait(P) -> i32;
    ov_tensor_create_from_host_ptr(i32, Shape, *mut c_void, *mut P) -> i32;
    ov_tensor_data(P, *mut P) -> i32;
    ov_tensor_get_byte_size(P, *mut usize) -> i32;
}

/// The compiled game. Lives until the process ends, so nothing here is ever freed.
pub struct Npu { api: Api, reqs: [P; 2], turn: usize }

impl Npu {
    /// Input 0 is what the host writes each frame. Inputs 1.. are state and take the outputs of the
    /// same index from the previous frame; output 0 is the image.
    pub fn new(g: &Graph, states: usize) -> R<Npu> { unsafe {
        let dir = std::env::var_os("VKNPU_OPENVINO_DIR").map(PathBuf::from)
            .into_iter().chain(std::env::current_exe()?.ancestors().map(|d| d.join("runtime")))
            .find(|d| d.join("openvino_c.dll").exists()).ok_or("OpenVINO runtime not found; run setup.ps1")?;
        let lib = w::Library::load_with_flags(dir.join("openvino_c.dll"), w::LOAD_WITH_ALTERED_SEARCH_PATH)?;
        let api = Api::load(&lib)?;
        std::mem::forget(lib);
        let mut n = Npu { api, reqs: [null_mut(); 2], turn: 0 };
        let (mut core, mut weights, mut model, mut cm) = (null_mut(), null_mut(), null_mut(), null_mut());
        n.check((n.api.ov_core_create)(&mut core))?;
        let (xml, len) = (CString::new(g.xml())?, g.weights.len() as i64);
        n.check((n.api.ov_tensor_create_from_host_ptr)(16, Shape { rank: 1, dims: &len }, g.weights.as_ptr() as P, &mut weights))?; // 16 = u8
        n.check((n.api.ov_core_read_model_from_memory_buffer)(core, xml.as_ptr(), xml.as_bytes().len(), weights, &mut model))?;
        // Only the NPU: no AUTO or HETERO, so nothing can fall back to the CPU or GPU.
        // The compiled network is kept next to the program, so only the first start is slow.
        let exe = std::env::current_exe()?;
        let cache = CString::new(exe.with_file_name(format!("{}-cache", exe.file_stem().unwrap_or_default().to_string_lossy())).to_string_lossy().as_ref())?;
        n.check((n.api.compile)(core, model, c"NPU".as_ptr(), 4, &mut cm, c"NPU_TURBO".as_ptr(), c"YES".as_ptr(), c"CACHE_DIR".as_ptr(), cache.as_ptr()))?;
        for i in 0..2 { let mut r = null_mut(); n.check((n.api.ov_compiled_model_create_infer_request)(cm, &mut r))?; n.reqs[i] = r }
        // Two requests take turns, and each reads its state straight from the other's output buffers.
        for i in 0..2 { for s in 1..=states {
            let t = n.port(n.api.ov_infer_request_get_output_tensor_by_index, i, s)?;
            let b = n.bytes(t)?;
            b.fill(0);
            n.check((n.api.ov_infer_request_set_input_tensor_by_index)(n.reqs[1 - i], s, t))?;
        } }
        Ok(n)
    } }
    fn check(&self, status: i32) -> R<()> {
        if status == 0 { return Ok(()) }
        Err(format!("OpenVINO error {status}: {}", unsafe { CStr::from_ptr((self.api.ov_get_last_err_msg)()) }.to_string_lossy()).into())
    }
    fn port(&self, get: unsafe extern "C" fn(P, usize, *mut P) -> i32, req: usize, i: usize) -> R<P> { let mut t = null_mut(); self.check(unsafe { get(self.reqs[req], i, &mut t) })?; Ok(t) }
    fn bytes(&self, t: P) -> R<&'static mut [u8]> { unsafe {
        let (mut p, mut n) = (null_mut(), 0);
        self.check((self.api.ov_tensor_data)(t, &mut p))?;
        self.check((self.api.ov_tensor_get_byte_size)(t, &mut n))?;
        Ok(std::slice::from_raw_parts_mut(p as *mut u8, n))
    } }
    /// Puts an earlier state back; one of the wrong size is ignored.
    #[allow(dead_code)]
    pub fn restore(&mut self, state: &[u8]) -> R<()> {
        let b = self.bytes(self.port(self.api.ov_infer_request_get_input_tensor_by_index, self.turn, 1)?)?;
        if b.len() == state.len() { b.copy_from_slice(state) }
        Ok(())
    }
    /// Starts the next frame.
    pub fn start(&mut self, host: &[u16]) -> R<()> {
        let b = self.bytes(self.port(self.api.ov_infer_request_get_input_tensor_by_index, self.turn, 0)?)?;
        for (b, h) in b.chunks_exact_mut(2).zip(host) { b.copy_from_slice(&h.to_le_bytes()) }
        self.check(unsafe { (self.api.ov_infer_request_start_async)(self.reqs[self.turn]) })
    }
    /// Waits for it and returns its outputs. They stay valid until the next `finish`.
    pub fn finish(&mut self) -> R<(&'static [u8], &'static [u8])> {
        self.check(unsafe { (self.api.ov_infer_request_wait)(self.reqs[self.turn]) })?;
        let get = self.api.ov_infer_request_get_output_tensor_by_index;
        let r = (&*self.bytes(self.port(get, self.turn, 0)?)?, &*self.bytes(self.port(get, self.turn, 1)?)?);
        self.turn ^= 1;
        Ok(r)
    }
}
