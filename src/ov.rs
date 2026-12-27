//! Minimal runtime binding to the OpenVINO C API, pinned to the NPU device.
use crate::dispatch::timer;
use crate::queue::Shared;
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock};

type P = *mut c_void;
#[repr(C)]
#[derive(Clone, Copy)]
struct Shape { rank: i64, dims: *mut i64 }

macro_rules! api { ($($name:ident: fn($($a:ty),*) $(-> $r:ty)?;)*) => {
    #[allow(non_snake_case)]
    struct Api { compile: unsafe extern "C" fn(P, P, *const c_char, usize, *mut P, ...) -> i32, $($name: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
    impl Api { unsafe fn load(l: &'static Library) -> Result<Api, String> { unsafe { Ok(Api {
        compile: *l.get(b"ov_core_compile_model\0").map_err(|e| e.to_string())?,
        $($name: *l.get(concat!(stringify!($name), "\0").as_bytes()).map_err(|e| e.to_string())?,)*
    }) } } }
} }
api! {
    ov_get_last_err_msg: fn() -> *const c_char;
    ov_core_create: fn(*mut P) -> i32;
    ov_core_get_property: fn(P, *const c_char, *const c_char, *mut *mut c_char) -> i32;
    ov_core_read_model_from_memory_buffer: fn(P, *const c_char, usize, P, *mut P) -> i32;
    ov_model_free: fn(P);
    ov_compiled_model_create_infer_request: fn(P, *mut P) -> i32;
    ov_compiled_model_free: fn(P);
    ov_infer_request_get_input_tensor_by_index: fn(P, usize, *mut P) -> i32;
    ov_infer_request_get_output_tensor_by_index: fn(P, usize, *mut P) -> i32;
    ov_infer_request_start_async: fn(P) -> i32;
    ov_infer_request_wait: fn(P) -> i32;
    ov_infer_request_free: fn(P);
    ov_tensor_create: fn(i32, Shape, *mut P) -> i32;
    ov_tensor_data: fn(P, *mut P) -> i32;
    ov_tensor_get_size: fn(P, *mut usize) -> i32;
    ov_tensor_free: fn(P);
}

pub struct Npu { api: Api, core: P, pub name: String }
unsafe impl Send for Npu {}
unsafe impl Sync for Npu {}
const DEVICE: &CStr = c"NPU";
const U8: i32 = 16;

fn runtime_dir() -> Option<PathBuf> {
    let has = |p: &Path| p.join("openvino_c.dll").exists();
    if let Some(p) = std::env::var_os("VKNPU_OPENVINO_DIR").map(PathBuf::from) { return has(&p).then_some(p) }
    // Otherwise look for `runtime/` next to this DLL or in a parent directory.
    let me: libloading::os::windows::Library = {
        use libloading::os::windows::*;
        Library::open_already_loaded("vulkan_npu.dll").ok()?
    };
    let path = module_path(me)?;
    path.ancestors().skip(1).map(|d| d.join("runtime")).find(|p| has(p))
}

fn pin() {
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetModuleHandleExW(flags: u32, addr: *const c_void, h: *mut isize) -> i32; }
    // PIN | FROM_ADDRESS
    unsafe { GetModuleHandleExW(5, pin as *const c_void, &mut 0); }
}

fn module_path(l: libloading::os::windows::Library) -> Option<PathBuf> {
    #[link(name = "kernel32")]
    unsafe extern "system" { fn GetModuleFileNameW(h: isize, buf: *mut u16, n: u32) -> u32; }
    let h = l.into_raw();
    let mut b = [0u16; 2048];
    let n = unsafe { GetModuleFileNameW(h as isize, b.as_mut_ptr(), 2048) } as usize;
    (n > 0).then(|| PathBuf::from(String::from_utf16_lossy(&b[..n])))
}

pub fn npu() -> Result<&'static Npu, String> {
    static NPU: OnceLock<Result<Npu, String>> = OnceLock::new();
    NPU.get_or_init(|| unsafe { Npu::open() }).as_ref().map_err(|e| e.clone())
}

impl Npu {
    unsafe fn open() -> Result<Npu, String> { unsafe {
        let dir = runtime_dir().ok_or("OpenVINO runtime not found; run setup.ps1 or set VKNPU_OPENVINO_DIR")?;
        use libloading::os::windows as w;
        // Compiles run on their own threads and OpenVINO keeps state, so never unload this DLL.
        pin();
        let lib = w::Library::load_with_flags(dir.join("openvino_c.dll"), w::LOAD_WITH_ALTERED_SEARCH_PATH).map_err(|e| e.to_string())?;
        let api = Api::load(Box::leak(Box::new(lib.into())))?;
        let mut n = Npu { api, core: std::ptr::null_mut(), name: String::new() };
        let mut core = std::ptr::null_mut();
        n.check((n.api.ov_core_create)(&mut core))?;
        n.core = core;
        let mut s = std::ptr::null_mut();
        n.check((n.api.ov_core_get_property)(core, DEVICE.as_ptr(), c"FULL_DEVICE_NAME".as_ptr(), &mut s))?;
        n.name = CStr::from_ptr(s).to_string_lossy().into_owned();
        Ok(n)
    } }
    fn check(&self, status: i32) -> Result<(), String> {
        if status == 0 { return Ok(()) }
        let m = unsafe { (self.api.ov_get_last_err_msg)() };
        let m = if m.is_null() { "".into() } else { unsafe { CStr::from_ptr(m) }.to_string_lossy() };
        Err(format!("OpenVINO error {status}: {m}"))
    }
    unsafe fn tensor(&self, ty: i32, len: usize, data: &[u8]) -> Result<Tensor<'_>, String> { unsafe {
        let mut dim = len as i64;
        let mut t = std::ptr::null_mut();
        self.check((self.api.ov_tensor_create)(ty, Shape { rank: 1, dims: &mut dim }, &mut t))?;
        let t = Tensor { npu: self, t };
        let mut p = std::ptr::null_mut();
        self.check((self.api.ov_tensor_data)(t.t, &mut p))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, data.len());
        Ok(t)
    } }
    /// Compiles IR for the NPU only: no AUTO/HETERO, so there is no CPU or GPU fallback.
    /// `inputs` and `outputs` say which ports are fp16.
    pub fn compile(&'static self, xml: &str, bin: &[u8], inputs: Vec<bool>, outputs: Vec<bool>, single_tile: bool) -> Result<Program, String> { unsafe {
        let text = CString::new(xml).map_err(|e| e.to_string())?;
        let one = [0u8];
        let bin = if bin.is_empty() { &one[..] } else { bin };
        let w = self.tensor(U8, bin.len(), bin)?;
        let mut model = std::ptr::null_mut();
        self.check((self.api.ov_core_read_model_from_memory_buffer)(self.core, text.as_ptr(), xml.len(), w.t, &mut model))?;
        let mut cm = std::ptr::null_mut();
        // Turbo raises the NPU clock while we run. Small lane counts are faster on a single tile
        // because cross-tile sync exceeds compute; fall back if the driver rejects either option.
        let mut r = if single_tile {
            self.check((self.api.compile)(self.core, model, DEVICE.as_ptr(), 4, &mut cm, c"NPU_TURBO".as_ptr(), c"YES".as_ptr(), c"NPU_TILES".as_ptr(), c"1".as_ptr()))
        } else { Err(String::new()) };
        if r.is_err() { r = self.check((self.api.compile)(self.core, model, DEVICE.as_ptr(), 2, &mut cm, c"NPU_TURBO".as_ptr(), c"YES".as_ptr())) }
        if r.is_err() { r = self.check((self.api.compile)(self.core, model, DEVICE.as_ptr(), 0, &mut cm)) }
        (self.api.ov_model_free)(model);
        r?;
        let p = Program { npu: self, cm, inputs, outputs, slots: Default::default(), freed: Condvar::new() };
        let first = p.request(0)?;
        *p.slots.lock().unwrap() = (vec![first], 1);
        Ok(p)
    } }
}

struct Tensor<'a> { npu: &'a Npu, t: P }
impl Drop for Tensor<'_> { fn drop(&mut self) { unsafe { (self.npu.api.ov_tensor_free)(self.t) } } }

/// Data pointer and length of a port. The request owns its memory, which the NPU reads directly.
struct Port { _tensor: Tensor<'static>, data: *mut c_void, len: usize, half: bool }
unsafe impl Send for Port {}
unsafe impl Sync for Port {}
/// One inference request: a copy of the program's inputs and outputs that can be in flight.
pub struct Request { pub id: usize, req: P, ins: Vec<Port>, outs: Vec<Port>, wide: Vec<Vec<u32>>, npu: &'static Npu }
unsafe impl Send for Request {}
unsafe impl Sync for Request {}
impl Drop for Request {
    fn drop(&mut self) { self.ins.clear(); self.outs.clear(); unsafe { (self.npu.api.ov_infer_request_free)(self.req) } }
}
/// How many runs of one program may overlap.
const DEPTH: usize = 4;

/// Direct view of an NPU input tensor (fp16 or 32-bit words).
pub enum InBuf<'a> { F16(&'a mut [u16]), U32(&'a mut [u32]) }
/// Direct view of an NPU output tensor (fp16 or 32-bit words).
#[derive(Clone, Copy)]
pub enum OutBuf<'a> { F16(&'a [u16]), U32(&'a [u32]) }
impl OutBuf<'_> {
    #[inline] pub fn len(&self) -> usize { match self { OutBuf::F16(s) => s.len(), OutBuf::U32(s) => s.len() } }
}
/// A compiled shader. `slots` holds the idle requests and how many exist.
pub struct Program { npu: &'static Npu, cm: P, inputs: Vec<bool>, outputs: Vec<bool>, slots: Mutex<(Vec<Request>, usize)>, freed: Condvar }
unsafe impl Send for Program {}
unsafe impl Sync for Program {}
impl Drop for Program {
    fn drop(&mut self) { self.slots.lock().unwrap_or_else(|e| e.into_inner()).0.clear(); unsafe { (self.npu.api.ov_compiled_model_free)(self.cm) } }
}
impl Program {
    unsafe fn request(&self, id: usize) -> Result<Request, String> { unsafe {
        let npu = self.npu;
        let mut req = std::ptr::null_mut();
        npu.check((npu.api.ov_compiled_model_create_infer_request)(self.cm, &mut req))?;
        let mut r = Request { id, req, ins: vec![], outs: vec![], wide: vec![], npu };
        let port = |get: unsafe extern "C" fn(P, usize, *mut P) -> i32, i, half| {
            let mut t = std::ptr::null_mut();
            npu.check(get(req, i, &mut t))?;
            let t = Tensor { npu, t };
            let (mut data, mut len) = (std::ptr::null_mut(), 0);
            npu.check((npu.api.ov_tensor_data)(t.t, &mut data))?;
            npu.check((npu.api.ov_tensor_get_size)(t.t, &mut len))?;
            Ok::<_, String>(Port { _tensor: t, data, len, half })
        };
        r.ins = self.inputs.iter().enumerate().map(|(i, h)| port(npu.api.ov_infer_request_get_input_tensor_by_index, i, *h)).collect::<Result<_, _>>()?;
        r.outs = self.outputs.iter().enumerate().map(|(i, h)| port(npu.api.ov_infer_request_get_output_tensor_by_index, i, *h)).collect::<Result<_, _>>()?;
        Ok(r)
    } }
    /// Starts a run by writing directly into each input tensor (`InBuf::F16` or `InBuf::U32`).
    ///
    /// # Safety
    /// Inputs are filled in parallel, so `fill` must be safe to call from several threads at once.
    pub unsafe fn start_raw(&self, fill: impl Fn(usize, usize, InBuf) -> bool) -> Result<Request, String> { unsafe {
        let r = {
            let _t = timer("wait");
            let mut s = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(r) = s.0.pop() { break r }
                if s.1 < DEPTH { let r = self.request(s.1)?; s.1 += 1; break r }
                s = self.freed.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _t = timer("upload");
        let fill = Shared(fill);
        let one = |(i, p): (usize, &Port)| {
            let buf = if p.half { InBuf::F16(std::slice::from_raw_parts_mut(p.data as *mut u16, p.len)) } else { InBuf::U32(std::slice::from_raw_parts_mut(p.data as *mut u32, p.len)) };
            let _ = fill.get()(r.id, i, buf);
        };
        if r.ins.len() <= 1 || r.ins.iter().map(|p| p.len).sum::<usize>() < 20_000 { r.ins.iter().enumerate().for_each(one) } else { use rayon::prelude::*; r.ins.par_iter().enumerate().for_each(one) }
        if let Err(e) = self.npu.check((self.npu.api.ov_infer_request_start_async)(r.req)) { self.release(r); return Err(e) }
        Ok(r)
    } }
    /// Waits for a run and exposes raw fp16/u32 output tensors without widening.
    pub fn finish_raw<R>(&self, r: Request, done: impl FnOnce(&[OutBuf]) -> R) -> Result<R, String> { unsafe {
        let e = { let _t = timer("npu"); self.npu.check((self.npu.api.ov_infer_request_wait)(r.req)) };
        if let Err(e) = e { self.release(r); return Err(e) }
        let outs: Vec<OutBuf> = r.outs.iter().map(|p| if p.half { OutBuf::F16(std::slice::from_raw_parts(p.data as *const u16, p.len)) } else { OutBuf::U32(std::slice::from_raw_parts(p.data as *const u32, p.len)) }).collect();
        let x = done(&outs);
        drop(outs);
        self.release(r);
        Ok(x)
    } }
    /// Waits for a run and shows its outputs to `done`.
    pub fn finish<R>(&self, mut r: Request, done: impl FnOnce(&[&[u32]]) -> R) -> Result<R, String> { unsafe {
        let e = { let _t = timer("npu"); self.npu.check((self.npu.api.ov_infer_request_wait)(r.req)) };
        if let Err(e) = e { self.release(r); return Err(e) }
        r.wide.resize(r.outs.len(), vec![]);
        for (p, w) in r.outs.iter().zip(&mut r.wide) { if p.half { w.resize(p.len, 0); widen(std::slice::from_raw_parts(p.data as *const u16, p.len), w) } }
        let outs: Vec<&[u32]> = r.outs.iter().zip(&r.wide).map(|(p, w)| if p.half { &w[..] } else { std::slice::from_raw_parts(p.data as *const u32, p.len) }).collect();
        let x = done(&outs);
        drop(outs);
        self.release(r);
        Ok(x)
    } }
    fn release(&self, r: Request) { self.slots.lock().unwrap_or_else(|e| e.into_inner()).0.push(r); self.freed.notify_one() }
}

/// Float bits to fp16.
pub fn narrow(from: &[u32], to: &mut [u16]) {
    use std::arch::x86_64::*;
    let (a, b) = (from.chunks_exact(8), to.chunks_exact_mut(8));
    let tail = a.remainder();
    let at = from.len() - tail.len();
    for (a, b) in a.zip(b) { unsafe { _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(a.as_ptr() as *const f32))) } }
    for (a, b) in tail.iter().zip(&mut to[at..]) { *b = crate::format::f32_to_half(f32::from_bits(*a)) }
}
/// fp16 to float bits.
#[allow(dead_code)]
pub fn widen(from: &[u16], to: &mut [u32]) {
    use std::arch::x86_64::*;
    let (a, b) = (from.chunks_exact(8), to.chunks_exact_mut(8));
    let tail = a.remainder();
    let at = from.len() - tail.len();
    for (a, b) in a.zip(b) { unsafe { _mm256_storeu_ps(b.as_mut_ptr() as *mut f32, _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr() as *const __m128i))) } }
    for (a, b) in tail.iter().zip(&mut to[at..]) { *b = crate::format::half_to_f32(*a).to_bits() }
}
#[cfg(not(target_feature = "avx2"))]
compile_error!("build with -Ctarget-cpu=x86-64-v3, as .cargo/config.toml does");
