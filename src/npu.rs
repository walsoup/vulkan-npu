//! The NPU, whoever made it. A backend compiles tensor models for it and runs them; everything
//! above this file is the same for all of them.
use crate::dispatch::timer;
use crate::ir::{Dt, Model};
use crate::queue::Shared;
use crate::simd::*;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex, OnceLock};

/// How to compile a model.
#[derive(Default)]
pub struct Options { /// The model is so small that spreading it over several tiles costs more than it gains.
    pub single_tile: bool, /// A folder to keep the compiled model in, so that only the first start is slow.
    pub cache: Option<PathBuf> }
pub trait Backend: Send + Sync { fn compile(&'static self, m: &Model, o: &Options) -> Result<Box<dyn Compiled>, String>; }
pub trait Compiled: Send + Sync { fn request(&self) -> Result<Box<dyn Run>, String>; }
/// One copy of a model's inputs and outputs, which can be in flight.
pub trait Run: Send + Sync {
    fn inputs(&self) -> &[Port];
    fn outputs(&self) -> &[Port];
    /// Makes input `i` read an output of another request of the same model, without a copy. That
    /// output is cleared first.
    ///
    /// # Safety
    /// The other request must live as long as this one.
    unsafe fn link(&mut self, i: usize, from: &Port) -> Result<(), String>;
    fn start(&self) -> Result<(), String>;
    fn wait(&self) -> Result<(), String>;
}
/// An input or output in host memory. `handle` is the backend's.
#[derive(Clone)]
pub struct Port { pub data: *mut c_void, pub len: usize, pub dt: Dt, pub handle: *mut c_void }
unsafe impl Send for Port {}
unsafe impl Sync for Port {}
impl Port {
    #[allow(clippy::mut_from_ref)]
    pub fn bytes(&self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.data as *mut u8, self.len * self.dt.size()) } }
    /// Fills the port with fp16 numbers, whatever type the device wants them in.
    pub fn put(&self, x: &[u16]) {
        assert_eq!(x.len(), self.len);
        unsafe { match self.dt { Dt::F16 => std::slice::from_raw_parts_mut(self.data as *mut u16, self.len).copy_from_slice(x), Dt::F32 => widen(x, std::slice::from_raw_parts_mut(self.data as *mut u32, self.len)), t => panic!("{t:?} input") } }
    }
}

/// `vendor` and `device` are PCI IDs, or the closest thing to them.
pub struct Npu { pub name: String, pub vendor: u32, pub device: u32, backend: Box<dyn Backend> }
impl Npu {
    pub fn load(&'static self, m: &Model, o: &Options) -> Result<Box<dyn Compiled>, String> { self.backend.compile(m, o) }
    pub(crate) fn compile(&'static self, m: &Model, o: &Options) -> Result<Program, String> {
        let model = self.load(m, o)?;
        let first = Request { id: 0, run: model.request()?, wide: vec![] };
        Ok(Program { model, slots: Mutex::new((vec![first], 1)), freed: Condvar::new() })
    }
}

/// Text from the environment, if it is set to something.
pub fn var(name: &str) -> Option<String> { std::env::var(name).ok().filter(|v| !v.is_empty()) }

/// The device that everything runs on: Intel's through OpenVINO, any other through ONNX Runtime.
pub fn npu() -> Result<&'static Npu, String> {
    static NPU: OnceLock<Result<Npu, String>> = OnceLock::new();
    NPU.get_or_init(|| {
        let want = var("VKNPU_BACKEND");
        let mut errors = vec![];
        type Open = fn() -> Result<(Box<dyn Backend>, String, u32, u32), String>;
        for (id, open) in [("openvino", crate::ov::open as Open), ("onnxruntime", crate::ort::open)] {
            if want.as_ref().is_some_and(|w| w != id) { continue }
            match open() { Ok((backend, name, vendor, device)) => return Ok(Npu { name, vendor, device, backend }), Err(e) => errors.push(format!("{id}: {e}")) }
        }
        if errors.is_empty() { errors.push("VKNPU_BACKEND is openvino or onnxruntime".into()) }
        Err(errors.join("; "))
    }).as_ref().map_err(|e| e.clone())
}

// ---- Finding and loading libraries ----

/// Folders that may hold a runtime: the one in `var`, or else `runtime` next to this library or the
/// program, or in a parent directory of either; and their subfolders.
pub fn folders(name: &str) -> Vec<PathBuf> {
    let roots: Vec<PathBuf> = match var(name) {
        Some(p) => vec![p.into()],
        None => [module(), std::env::current_exe().ok()].into_iter().flatten().flat_map(|p| p.ancestors().skip(1).map(|d| d.join("runtime")).collect::<Vec<_>>()).filter(|p| p.is_dir()).collect(),
    };
    let mut all: Vec<PathBuf> = vec![];
    for r in roots {
        let subs = std::fs::read_dir(&r).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir());
        for p in std::iter::once(r.clone()).chain(subs) { if !all.contains(&p) { all.push(p) } }
    }
    all
}
/// The library `name` in one of the folders.
pub fn find(folders: &[PathBuf], name: &str) -> Option<PathBuf> { folders.iter().flat_map(|d| libraries(d)).find(|(n, _)| n == name).map(|l| l.1) }
/// The shared libraries in a folder with their bare names: no `lib`, extension or version.
pub fn libraries(dir: &Path) -> Vec<(String, PathBuf)> {
    let bare = |f: &str| if cfg!(windows) { f.strip_suffix(".dll").map(String::from) } else { f.strip_prefix("lib").and_then(|f| f.split_once(".so")).map(|f| f.0.into()) };
    let mut l: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| Some((bare(e.file_name().to_str()?)?, e.path()))).collect();
    l.sort();
    l
}
/// Loads a library together with the ones next to it. It stays loaded, and so do we: compiles run on
/// their own threads, and the runtimes keep state.
pub unsafe fn load(path: &Path) -> Result<&'static libloading::Library, String> {
    pin();
    #[cfg(windows)]
    let l = { use libloading::os::windows as w; unsafe { w::Library::load_with_flags(path, w::LOAD_WITH_ALTERED_SEARCH_PATH) }.map(libloading::Library::from) };
    #[cfg(not(windows))]
    let l = unsafe { libloading::Library::new(path) };
    l.map(|l| &*Box::leak(Box::new(l))).map_err(|e| format!("{}: {e}", path.display()))
}
#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" { fn GetModuleHandleExW(flags: u32, addr: *const c_void, h: *mut isize) -> i32; fn GetModuleFileNameW(h: isize, buf: *mut u16, n: u32) -> u32; }
/// The file that this code is in.
#[cfg(windows)]
fn module() -> Option<PathBuf> {
    let (mut h, mut b) = (0, [0u16; 2048]);
    let n = unsafe { GetModuleHandleExW(6, pin as *const c_void, &mut h); GetModuleFileNameW(h, b.as_mut_ptr(), 2048) } as usize; // UNCHANGED_REFCOUNT | FROM_ADDRESS
    (n > 0).then(|| String::from_utf16_lossy(&b[..n]).into())
}
#[cfg(windows)]
fn pin() { unsafe { GetModuleHandleExW(5, pin as *const c_void, &mut 0); } } // PIN | FROM_ADDRESS
#[cfg(not(windows))]
fn module() -> Option<PathBuf> {
    use std::ffi::{c_char, CStr};
    #[repr(C)]
    struct Info { file: *const c_char, base: *mut c_void, name: *const c_char, addr: *mut c_void }
    unsafe extern "C" { fn dladdr(addr: *const c_void, i: *mut Info) -> i32; }
    unsafe {
        let mut i: Info = std::mem::zeroed();
        if dladdr(pin as *const c_void, &mut i) == 0 { return None }
        std::fs::canonicalize(CStr::from_ptr(i.file).to_str().ok()?).ok()
    }
}
#[cfg(not(windows))]
fn pin() {
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" { fn dlopen(path: *const std::ffi::c_char, flags: i32) -> *mut c_void; }
    let Some(p) = module().and_then(|p| std::ffi::CString::new(p.as_os_str().as_bytes()).ok()) else { return };
    unsafe { dlopen(p.as_ptr(), 0x1006); } // NOW | NOLOAD | NODELETE
}

// ---- Shader programs ----

/// Direct view of an NPU input (fp16 or 32-bit words).
pub enum InBuf<'a> { F16(&'a mut [u16]), U32(&'a mut [u32]) }
/// Direct view of an NPU output (fp16 or 32-bit words).
#[derive(Clone, Copy)]
pub enum OutBuf<'a> { F16(&'a [u16]), U32(&'a [u32]) }
impl OutBuf<'_> {
    #[inline] pub fn len(&self) -> usize { match self { OutBuf::F16(s) => s.len(), OutBuf::U32(s) => s.len() } }
}
pub struct Request { id: usize, run: Box<dyn Run>, wide: Vec<Vec<u32>> }
/// How many runs of one program may overlap.
const DEPTH: usize = 4;
/// A compiled shader. `slots` holds the idle requests and how many exist.
pub struct Program { slots: Mutex<(Vec<Request>, usize)>, model: Box<dyn Compiled>, freed: Condvar }
impl Program {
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
                if s.1 < DEPTH { let r = Request { id: s.1, run: self.model.request()?, wide: vec![] }; s.1 += 1; break r }
                s = self.freed.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _t = timer("upload");
        let fill = Shared(fill);
        let one = |(i, p): (usize, &Port)| {
            let buf = if p.dt == Dt::F16 { InBuf::F16(std::slice::from_raw_parts_mut(p.data as *mut u16, p.len)) } else { InBuf::U32(std::slice::from_raw_parts_mut(p.data as *mut u32, p.len)) };
            let _ = fill.get()(r.id, i, buf);
        };
        let ins = r.run.inputs();
        if ins.len() <= 1 || ins.iter().map(|p| p.len).sum::<usize>() < 20_000 { ins.iter().enumerate().for_each(one) } else { use rayon::prelude::*; ins.par_iter().enumerate().for_each(one) }
        if let Err(e) = r.run.start() { self.release(r); return Err(e) }
        Ok(r)
    } }
    /// Waits for a run and exposes raw fp16/u32 output tensors without widening.
    pub fn finish_raw<R>(&self, r: Request, done: impl FnOnce(&[OutBuf]) -> R) -> Result<R, String> { unsafe {
        let e = { let _t = timer("npu"); r.run.wait() };
        if let Err(e) = e { self.release(r); return Err(e) }
        let outs: Vec<OutBuf> = r.run.outputs().iter().map(|p| if p.dt == Dt::F16 { OutBuf::F16(std::slice::from_raw_parts(p.data as *const u16, p.len)) } else { OutBuf::U32(std::slice::from_raw_parts(p.data as *const u32, p.len)) }).collect();
        let x = done(&outs);
        drop(outs);
        self.release(r);
        Ok(x)
    } }
    /// Waits for a run and shows its outputs to `done`.
    pub fn finish<R>(&self, mut r: Request, done: impl FnOnce(&[&[u32]]) -> R) -> Result<R, String> { unsafe {
        let e = { let _t = timer("npu"); r.run.wait() };
        if let Err(e) = e { self.release(r); return Err(e) }
        let ports = r.run.outputs();
        r.wide.resize(ports.len(), vec![]);
        for (p, w) in ports.iter().zip(&mut r.wide) { if p.dt == Dt::F16 { w.resize(p.len, 0); widen(std::slice::from_raw_parts(p.data as *const u16, p.len), w) } }
        let outs: Vec<&[u32]> = ports.iter().zip(&r.wide).map(|(p, w)| if p.dt == Dt::F16 { &w[..] } else { std::slice::from_raw_parts(p.data as *const u32, p.len) }).collect();
        let x = done(&outs);
        drop(outs);
        self.release(r);
        Ok(x)
    } }
    fn release(&self, r: Request) { self.slots.lock().unwrap_or_else(|e| e.into_inner()).0.push(r); self.freed.notify_one() }
}

/// Float bits to fp16.
pub fn narrow(from: &[u32], to: &mut [u16]) {
    let (a, b) = (from.chunks_exact(8), to.chunks_exact_mut(8));
    let tail = a.remainder();
    let at = from.len() - tail.len();
    for (a, b) in a.zip(b) { unsafe { _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(a.as_ptr() as *const f32))) } }
    for (a, b) in tail.iter().zip(&mut to[at..]) { *b = crate::format::f32_to_half(f32::from_bits(*a)) }
}
/// fp16 to float bits.
pub fn widen(from: &[u16], to: &mut [u32]) {
    let (a, b) = (from.chunks_exact(8), to.chunks_exact_mut(8));
    let tail = a.remainder();
    let at = from.len() - tail.len();
    for (a, b) in a.zip(b) { unsafe { _mm256_storeu_ps(b.as_mut_ptr() as *mut f32, _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr() as *const __m128i))) } }
    for (a, b) in tail.iter().zip(&mut to[at..]) { *b = crate::format::half_to_f32(*a).to_bits() }
}
