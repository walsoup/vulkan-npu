//! Every other vendor's NPU, through ONNX Runtime and the vendor's execution provider plugin.
//! What a device can do is measured with small models whose results are known, not looked up.
use crate::ir::{Caps, Dt, Model, T};
use crate::npu::{self, narrow, var, widen, Backend, Compiled as _, Options, Port};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

type P = *mut c_void;
type S = *const c_char;
type R<T> = Result<T, String>;

/// The API is a table of functions whose order never changes; these are places in it.
macro_rules! api { ($($name:ident = $at:literal ($($a:ty),*) $(-> $r:ty)?;)*) => {
    struct Api { $($name: unsafe extern "system" fn($($a),*) $(-> $r)?,)* }
    impl Api { unsafe fn load(t: *const P) -> Api { unsafe { Api { $($name: std::mem::transmute::<P, unsafe extern "system" fn($($a),*) $(-> $r)?>(*t.add($at)),)* } } } }
} }
api! {
    message = 2 (P) -> S;
    create_env = 3 (i32, S, *mut P) -> P;
    create_session = 8 (P, *const c_void, usize, P, *mut P) -> P;
    run = 9 (P, *const c_void, *const S, *const P, usize, *const S, usize, *mut P) -> P;
    create_options = 10 (*mut P) -> P;
    set_log_level = 22 (P, i32) -> P;
    set_threads = 24 (P, i32) -> P;
    create_tensor = 49 (P, *mut c_void, usize, *const i64, usize, i32, *mut P) -> P;
    tensor_data = 51 (P, *mut P) -> P;
    cpu_memory = 69 (i32, i32, *mut P) -> P;
    free_status = 93 (P);
    free_session = 95 (P);
    free_value = 96 (P);
    free_options = 100 (P);
    config = 130 (P, S, S) -> P;
    register = 301 (P, S, *const c_void) -> P;
    devices = 303 (P, *mut *const P, *mut usize) -> P;
    append = 304 (P, P, *const P, usize, *const S, *const S, usize) -> P;
    hardware_type = 307 (P) -> i32;
    hardware_vendor_id = 308 (P) -> u32;
    hardware_vendor = 309 (P) -> S;
    hardware_id = 310 (P) -> u32;
    hardware_metadata = 311 (P) -> P;
    value_of = 297 (P, S) -> S;
    ep_name = 312 (P) -> S;
    device = 316 (P) -> P;
}
/// The first version with execution provider plugins.
const VERSION: u32 = 22;

struct Runtime { api: Api, env: P, memory: P, /// None is ONNX Runtime's own CPU code, for tests.
    ep: Option<Ep>, options: Vec<(CString, CString)>, f16: OnceLock<bool>, ints: OnceLock<Caps>, wrap: OnceLock<bool>, cumsum: OnceLock<bool>, elements: OnceLock<bool> }
struct Ep { device: P, name: String }
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

fn c(s: impl AsRef<str>) -> CString { CString::new(s.as_ref().replace('\0', "")).unwrap() }
unsafe fn text(s: S) -> String { if s.is_null() { String::new() } else { unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned() } }
/// A path the way ONNX Runtime wants it: UTF-16 on Windows, bytes elsewhere.
fn native(p: &Path) -> Vec<u8> {
    #[cfg(windows)]
    { use std::os::windows::ffi::OsStrExt; p.as_os_str().encode_wide().chain([0]).flat_map(u16::to_ne_bytes).collect() }
    #[cfg(not(windows))]
    { use std::os::unix::ffi::OsStrExt; [p.as_os_str().as_bytes(), &[0]].concat() }
}

/// The plugins on this machine: (provider name, library).
fn plugins() -> Vec<(String, PathBuf)> {
    let name = |stem: &str| Some(match stem.strip_prefix("onnxruntime_providers_")?.trim_end_matches("_plugin") {
        "shared" => return None, "qnn" => "QNNExecutionProvider".into(), "vitisai" => "VitisAIExecutionProvider".into(), "openvino" => "OpenVINOExecutionProvider".into(), other => other.into(),
    });
    let mut dirs = npu::folders("VKNPU_ONNXRUNTIME_DIR");
    let mut found = vec![];
    if let Some(p) = var("VKNPU_EP_PATH") { for p in std::env::split_paths(&p) { if p.is_dir() { dirs.insert(0, p) } else {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        found.push((name(stem.trim_start_matches("lib")).unwrap_or(stem.to_string()), p.clone()));
    } } }
    found.extend(dirs.iter().flat_map(|d| npu::libraries(d)).filter_map(|(stem, p)| Some((name(&stem)?, p))));
    #[cfg(windows)]
    found.extend(windows_ml());
    let mut seen = vec![];
    found.retain(|(n, _)| if seen.contains(n) { false } else { seen.push(n.clone()); true });
    found
}
/// Windows Update installs providers for the NPUs it knows as packages, meant for Windows ML.
#[cfg(windows)]
fn windows_ml() -> Vec<(String, PathBuf)> {
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegOpenKeyExW(k: isize, sub: *const u16, o: u32, access: u32, out: *mut isize) -> i32;
        fn RegEnumKeyExW(k: isize, i: u32, name: *mut u16, n: *mut u32, r: P, class: P, cn: P, time: P) -> i32;
        fn RegGetValueW(k: isize, sub: *const u16, name: *const u16, flags: u32, ty: *mut u32, data: *mut u16, n: *mut u32) -> i32;
        fn RegCloseKey(k: isize) -> i32;
    }
    let w = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (mut key, mut found) = (0, vec![]);
    let path = r"Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages";
    unsafe {
        if RegOpenKeyExW(0x8000_0001u32 as i32 as isize, w(path).as_ptr(), 0, 0x20019, &mut key) != 0 { return found } // HKCU, KEY_READ
        for i in 0.. {
            let (mut name, mut n) = ([0u16; 256], 256);
            if RegEnumKeyExW(key, i, name.as_mut_ptr(), &mut n, null_mut(), null_mut(), null_mut(), null_mut()) != 0 { break }
            let package = String::from_utf16_lossy(&name[..n as usize]);
            if !(package.contains("WinML") && package.contains(".EP.")) { continue }
            let (mut root, mut n) = ([0u16; 1024], 2048);
            if RegGetValueW(key, name.as_ptr(), w("PackageRootFolder").as_ptr(), 2, null_mut(), root.as_mut_ptr(), &mut n) != 0 { continue } // RRF_RT_REG_SZ
            let root = PathBuf::from(String::from_utf16_lossy(&root[..(n as usize / 2).saturating_sub(1)]));
            let manifest = std::fs::read_to_string(root.join("AppxManifest.xml")).unwrap_or_default();
            let tag = |t: &str| Some(manifest.split_once(&format!("<{t}>"))?.1.split_once('<')?.0.trim().to_string());
            let public = manifest.split_once("PublicFolder=\"").and_then(|m| m.1.split_once('"')).map_or("", |m| m.0);
            if let (Some(name), Some(file)) = (tag("ProviderName"), tag("ProviderPath")) { found.push((name, [root.join(public).join(&file), root.join(&file)].into_iter().find(|p| p.exists()).unwrap_or(root.join(file)))) }
        }
        RegCloseKey(key);
    }
    found
}

pub fn open() -> R<(Box<dyn Backend>, String, u32, u32)> { unsafe {
    let lib = npu::find(&npu::folders("VKNPU_ONNXRUNTIME_DIR"), "onnxruntime").ok_or("no ONNX Runtime; run setup or set VKNPU_ONNXRUNTIME_DIR")?;
    #[repr(C)]
    struct Base { get: unsafe extern "system" fn(u32) -> *const P, version: unsafe extern "system" fn() -> S }
    let base = npu::load(&lib)?.get::<unsafe extern "system" fn() -> *const Base>(b"OrtGetApiBase\0").map_err(|e| e.to_string())?();
    let table = ((*base).get)(VERSION);
    if table.is_null() { return Err(format!("ONNX Runtime {} is too old; 1.{VERSION} is needed", text(((*base).version)()))) }
    let mut n = Runtime { api: Api::load(table), env: null_mut(), memory: null_mut(), ep: None, options: vec![], f16: OnceLock::new(), ints: OnceLock::new(), wrap: OnceLock::new(), cumsum: OnceLock::new(), elements: OnceLock::new() };
    let (mut env, mut memory) = (null_mut(), null_mut());
    n.check((n.api.create_env)(4, c"vulkan-npu".as_ptr(), &mut env))?;
    n.check((n.api.cpu_memory)(1, 0, &mut memory))?; // the arena allocator, default memory
    (n.env, n.memory) = (env, memory);

    let (kind, only) = (var("VKNPU_DEVICE").unwrap_or("NPU".into()), var("VKNPU_EP"));
    if kind == "CPU" && only.is_none() { return Ok((Box::new(n), "ONNX Runtime CPU".into(), 0x10005, 0)) }
    let kind = match kind.as_str() { "NPU" => 2, "GPU" => 1, "CPU" => 0, k => return Err(format!("VKNPU_DEVICE is NPU, GPU or CPU, not {k}")) };
    let mut errors = vec![];
    for (name, path) in plugins() {
        if only.as_ref().is_some_and(|o| !name.to_lowercase().contains(&o.to_lowercase())) { continue }
        if let Err(e) = n.check((n.api.register)(n.env, c(&name).as_ptr(), native(&path).as_ptr() as P)) { errors.push(format!("{name}: {e}")) }
    }
    let (mut list, mut count) = (null(), 0);
    n.check((n.api.devices)(n.env, &mut list, &mut count))?;
    for d in (0..count).map(|i| *list.add(i)) {
        let (name, hw) = (text((n.api.ep_name)(d)), (n.api.device)(d));
        // AUTO is Intel's way to pick any device, and the CPU and DirectML providers are built in.
        if (n.api.hardware_type)(hw) != kind || name.ends_with(".AUTO") || only.as_ref().is_some_and(|o| !name.to_lowercase().contains(&o.to_lowercase())) { continue }
        // The provider's own settings, then the user's, which win.
        let mut o: Vec<(String, String)> = match name.as_str() {
            "QNNExecutionProvider" => [("backend_type", "htp"), ("htp_performance_mode", "burst"), ("enable_htp_fp16_precision", "1"), ("offload_graph_io_quantization", "0")].map(|(k, v)| (k.into(), v.into())).to_vec(),
            _ => vec![],
        };
        for (k, v) in var("VKNPU_EP_OPTIONS").unwrap_or_default().split(';').filter_map(|o| o.split_once('=')) { o.retain(|x| x.0 != k); if !v.is_empty() { o.push((k.into(), v.into())) } }
        n.options = o.iter().map(|(k, v)| (c(k), c(v))).collect();
        n.ep = Some(Ep { device: d, name: name.clone() });
        // A provider can be listed without working, for lack of a driver for example.
        if let Err(e) = n.test(Caps::ALL, &[&[1, 2, 3]], |m, x| m.add("Add", 1, NUMPY, &[x[0], x[0]], Dt::I32, &[3])) { errors.push(format!("{name}: {e}")); continue }
        let metadata = (n.api.hardware_metadata)(hw);
        let label = ["Description", "description"].into_iter().map(|k| text((n.api.value_of)(metadata, c(k).as_ptr()))).find(|s| !s.is_empty()).unwrap_or_else(|| format!("{} NPU", text((n.api.hardware_vendor)(hw))));
        let vendor = match (n.api.hardware_vendor_id)(hw) { 0x4D4F_4351 => 0x5143, v => v }; // "QCOM"
        let id = (n.api.hardware_id)(hw);
        return Ok((Box::new(n), format!("{label}, {name}"), vendor, id));
    }
    errors.push(format!("no {} device found by any execution provider", ["CPU", "GPU", "NPU"][kind as usize]));
    Err(errors.join("; "))
} }

const NUMPY: &[(&str, &dyn std::fmt::Display)] = &[("auto_broadcast", &"numpy")];

impl Runtime {
    fn check(&self, s: P) -> R<()> {
        if s.is_null() { return Ok(()) }
        unsafe { let e = text((self.api.message)(s)); (self.api.free_status)(s); Err(format!("ONNX Runtime: {e}")) }
    }

    /// Runs a small integer model. `ins` are its inputs, all of them vectors.
    fn test(&self, caps: Caps, ins: &[&[i32]], f: impl FnOnce(&mut Model, &[T]) -> T) -> R<Vec<i32>> {
        let mut m = Model::default();
        let x: Vec<T> = ins.iter().map(|x| m.param(Dt::I32, &[x.len()])).collect();
        let y = f(&mut m, &x);
        m.result(y);
        // The models that tests make do not outlive them.
        let me: &'static Runtime = unsafe { &*(self as *const Runtime) };
        let r = me.session(&m, caps, None)?.request()?;
        for (p, x) in r.inputs().iter().zip(ins) { for (b, x) in p.bytes().chunks_exact_mut(4).zip(*x) { b.copy_from_slice(&x.to_le_bytes()) } }
        r.start()?;
        r.wait()?;
        Ok(r.outputs()[0].bytes().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    /// What the device is able to do by itself, as far as this model needs to know.
    fn caps(&self, m: &Model) -> Caps {
        if var("VKNPU_BASIC").is_some() { return Caps::NONE } // to test all the replacements
        const LEN: usize = 64;
        let mut x = 0x2545_F491u32;
        let mut random = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as i32 };
        let edge = [0, -1, 1, i32::MIN, i32::MAX, 0x5555_5555, 255, -256, 16_777_217, 65_535];
        let a: Vec<i32> = (0..LEN).map(|i| edge.get(i).copied().unwrap_or_else(&mut random)).collect();
        let b: Vec<i32> = (0..LEN).map(|i| if i < 10 { edge[(i + 3) % 10] } else { random() }).collect();
        let all = |f: &dyn Fn(usize) -> i32| (0..LEN).map(f).collect::<Vec<_>>();
        let note = |what: &str, r: &R<Vec<i32>>, ok: bool| { if crate::dispatch::verbose() { eprintln!("[vulkan-npu] {what}: {}", match r { Ok(_) if ok => "works".into(), Ok(_) => "wrong results".into(), Err(e) => e.clone() }) } ok };
        let exact = |what: &str, r: R<Vec<i32>>, want: &[i32]| { let ok = r.as_ref().is_ok_and(|r| r == want); note(what, &r, ok) };

        let mut caps = Caps::ALL;
        if m.has(Dt::F16) { caps.f16 = *self.f16.get_or_init(|| {
            let r = self.test(Caps::ALL, &[&all(&|i| i as i32)], |m, x| {
                let y = m.convert(x[0], Dt::F16);
                let k = m.constant(Dt::F16, &[1], &crate::format::f32_to_half(2.5).to_le_bytes());
                let y = m.add("Multiply", 1, NUMPY, &[y, k], Dt::F16, &[LEN]);
                let y = m.add("Multiply", 1, NUMPY, &[y, k], Dt::F16, &[LEN]);
                m.convert(y, Dt::I32)
            });
            let ok = r.as_ref().is_ok_and(|r| r.iter().enumerate().all(|(i, y)| (*y as f32 - i as f32 * 6.25).abs() <= 1.0));
            note("fp16", &r, ok)
        }) }
        let arithmetic = m.uses(&["Add", "Subtract", "Multiply", "BitwiseLeftShift"]);
        let sums = |caps: Caps, how: &str| {
            let op = |kind: &'static str| self.test(caps, &[&a, &b], |m, x| m.add(kind, 1, NUMPY, &[x[0], x[1]], Dt::I32, &[LEN]));
            exact(&format!("add, {how}"), op("Add"), &all(&|i| a[i].wrapping_add(b[i]))) && exact(&format!("subtract, {how}"), op("Subtract"), &all(&|i| a[i].wrapping_sub(b[i]))) && exact(&format!("multiply, {how}"), op("Multiply"), &all(&|i| a[i].wrapping_mul(b[i])))
        };
        if arithmetic { caps.wrap = *self.wrap.get_or_init(|| sums(Caps::ALL, "directly")) }
        if m.uses(&["BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseRightShift"]) || !caps.wrap {
            let k = *self.ints.get_or_init(|| {
                let op = |caps: Caps, kind: &'static str, by: &[i32]| self.test(caps, &[&a, by], |m, x| m.add(kind, 13, NUMPY, &[x[0], x[1]], Dt::I32, &[LEN]));
                let bits = |caps: Caps, how: &str| exact(&format!("and, {how}"), op(caps, "BitwiseAnd", &b), &all(&|i| a[i] & b[i])) && exact(&format!("xor, {how}"), op(caps, "BitwiseXor", &b), &all(&|i| a[i] ^ b[i]));
                let shift = |caps: Caps, how: &str| { let by = all(&|i| i as i32 % 32); exact(&format!("shift, {how}"), op(caps, "BitwiseRightShift", &by), &all(&|i| a[i] >> by[i])) };
                let mut k = Caps { bitwise: false, wrap: false, ..Caps::ALL };
                k.divide = bits(k, "by division") && shift(Caps { shift: false, ..k }, "by division");
                k.bitwise = bits(Caps::ALL, "directly") && exact("or, directly", op(Caps::ALL, "BitwiseOr", &b), &all(&|i| a[i] | b[i]));
                k.shift = shift(Caps { bitwise: k.bitwise, divide: k.divide, ..Caps::ALL }, "directly");
                if !k.divide && !(k.bitwise && k.shift) && !(bits(Caps::NONE, "by subtraction") && shift(Caps::NONE, "by subtraction")) { eprintln!("[vulkan-npu] this device does not calculate 32-bit integers exactly; shaders that need them will be wrong") }
                if !caps.wrap && !sums(Caps { wrap: false, ..k }, "from parts") { eprintln!("[vulkan-npu] this device does not wrap 32-bit integers around; shaders that need that will be wrong") }
                k
            });
            caps = Caps { f16: caps.f16, wrap: caps.wrap, ..k };
        }
        if m.uses(&["ScatterUpdate"]) { caps.elements = *self.elements.get_or_init(|| {
            let at = all(&|i| (i * 37 % LEN) as i32);
            let mut want = vec![0; LEN];
            for i in 0..LEN { want[at[i] as usize] = a[i] }
            let r = self.test(Caps::ALL, &[&vec![0; LEN], &at, &a], |m, x| { let axis = m.ints(&[], &[0]); m.add("ScatterUpdate", 3, &[], &[x[0], x[1], x[2], axis], Dt::I32, &[LEN]) });
            exact("scattering elements", r, &want)
        }) }
        if m.uses(&["CumSum"]) { caps.cumsum = *self.cumsum.get_or_init(|| {
            let small = all(&|i| a[i] >> 8);
            let r = self.test(Caps::ALL, &[&small], |m, x| { let axis = m.ints(&[], &[0]); m.add("CumSum", 3, &[], &[x[0], axis], Dt::I32, &[LEN]) });
            exact("running sums", r, &all(&|i| small[..i].iter().sum()))
        }) }
        caps
    }

    fn session(&'static self, m: &Model, caps: Caps, cache: Option<&Path>) -> R<Compiled> { unsafe {
        let onnx = m.onnx(caps);
        // The compiled model, next to others and named after everything that went into it.
        let kept = cache.zip(self.ep.as_ref()).map(|(d, ep)| {
            let hash = |seed: u64| onnx.iter().chain(ep.name.as_bytes()).chain(self.options.iter().flat_map(|(k, v)| k.as_bytes().iter().chain(v.as_bytes()))).fold(seed, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01b3));
            let _ = std::fs::create_dir_all(d);
            d.join(format!("{:016x}.onnx", hash(0xcbf2_9ce4_8422_2325)))
        });
        let old = kept.as_ref().and_then(|p| std::fs::read(p).ok()).and_then(|b| self.create(&b, None).ok());
        let session = match old { Some(s) => s, None => {
            if let Some(p) = &kept { let _ = std::fs::remove_file(p); }
            match self.create(&onnx, kept.as_deref()) { Err(_) if kept.is_some() => self.create(&onnx, None)?, r => r? }
        } };
        let ports = |l: &[T]| l.iter().map(|t| (m.dt(*t), if m.dt(*t) == Dt::F16 && !caps.f16 { Dt::F32 } else { m.dt(*t) }, m.shape(*t).to_vec())).collect::<Vec<_>>();
        let names = |s: &str, n: usize| (0..n).map(|i| c(format!("{s}{i}"))).collect();
        Ok(Compiled(Arc::new(Session { rt: self, session, inputs: ports(&m.params), outputs: ports(&m.results), names: [names("in", m.params.len()), names("out", m.results.len())] })))
    } }
    unsafe fn create(&self, onnx: &[u8], keep: Option<&Path>) -> R<P> { unsafe {
        let (mut o, mut s) = (null_mut(), null_mut());
        self.check((self.api.create_options)(&mut o))?;
        let r = (|| {
            self.check((self.api.set_log_level)(o, 4))?; // errors come back as results
            if let Some(ep) = &self.ep {
                self.check((self.api.set_threads)(o, 1))?;
                // Nothing may quietly run on the CPU instead.
                if var("VKNPU_ALLOW_CPU").is_none() { self.check((self.api.config)(o, c"session.disable_cpu_ep_fallback".as_ptr(), c"1".as_ptr()))? }
                if let Some(p) = keep { for (k, v) in [("ep.context_enable", "1"), ("ep.context_embed_mode", "1"), ("ep.context_file_path", &p.to_string_lossy())] { self.check((self.api.config)(o, c(k).as_ptr(), c(v).as_ptr()))? } }
                let (k, v): (Vec<S>, Vec<S>) = self.options.iter().map(|(k, v)| (k.as_ptr(), v.as_ptr())).unzip();
                self.check((self.api.append)(o, self.env, &ep.device, 1, k.as_ptr(), v.as_ptr(), k.len()))?;
            }
            self.check((self.api.create_session)(self.env, onnx.as_ptr() as P, onnx.len(), o, &mut s))
        })();
        (self.api.free_options)(o);
        r.map(|_| s)
    } }
}
impl Backend for Runtime {
    fn compile(&'static self, m: &Model, o: &Options) -> R<Box<dyn npu::Compiled>> { Ok(Box::new(self.session(m, self.caps(m), o.cache.as_deref())?)) }
}

/// The type the host sees, the type the device sees, and the shape.
type Shape = (Dt, Dt, Vec<usize>);
struct Session { rt: &'static Runtime, session: P, inputs: Vec<Shape>, outputs: Vec<Shape>, names: [Vec<CString>; 2] }
unsafe impl Send for Session {}
unsafe impl Sync for Session {}
impl Drop for Session { fn drop(&mut self) { unsafe { (self.rt.api.free_session)(self.session) } } }
struct Compiled(Arc<Session>);

/// Memory for one tensor, on a page of its own.
struct Memory(*mut u8, std::alloc::Layout);
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}
impl Memory { fn new(n: usize) -> Memory { let l = std::alloc::Layout::from_size_align(n.max(1).next_multiple_of(4096), 4096).unwrap(); let p = unsafe { std::alloc::alloc_zeroed(l) }; if p.is_null() { std::alloc::handle_alloc_error(l) } Memory(p, l) } }
impl Drop for Memory { fn drop(&mut self) { unsafe { std::alloc::dealloc(self.0, self.1) } } }

/// Tensors in and out of a run.
struct Job([Vec<P>; 2]);
unsafe impl Send for Job {}
struct Request { session: Arc<Session>, /// What the host sees.
    ins: Vec<Port>, outs: Vec<Port>, /// What the device sees; the same memory unless the types differ.
    real: [Vec<Port>; 2], values: Vec<P>, _memory: Vec<Memory>, jobs: Option<Sender<Job>>, results: Mutex<Receiver<R<()>>>, worker: Option<std::thread::JoinHandle<()>> }
unsafe impl Send for Request {}
unsafe impl Sync for Request {}

impl npu::Compiled for Compiled {
    fn request(&self) -> R<Box<dyn npu::Run>> {
        let (s, rt) = (self.0.clone(), self.0.rt);
        let (jobs, todo) = channel::<Job>();
        let (done, results) = channel();
        let mut r = Request { session: s.clone(), ins: vec![], outs: vec![], real: [vec![], vec![]], values: vec![], _memory: vec![], jobs: Some(jobs), results: Mutex::new(results), worker: None };
        for (side, shapes) in [&s.inputs, &s.outputs].into_iter().enumerate() { for (host, dt, shape) in shapes {
            let len: usize = shape.iter().product();
            let dims: Vec<i64> = shape.iter().map(|d| *d as i64).collect();
            let m = Memory::new(len * dt.size());
            let mut v = null_mut();
            rt.check(unsafe { (rt.api.create_tensor)(rt.memory, m.0 as P, len * dt.size(), dims.as_ptr(), dims.len(), dt.onnx(), &mut v) })?;
            r.values.push(v);
            let port = Port { data: m.0 as P, len, dt: *dt, handle: v };
            r._memory.push(m);
            let seen = if host == dt { port.clone() } else { let m = Memory::new(len * host.size()); let p = Port { data: m.0 as P, dt: *host, ..port.clone() }; r._memory.push(m); p };
            r.real[side].push(port);
            if side == 0 { r.ins.push(seen) } else { r.outs.push(seen) }
        } }
        // ONNX Runtime's calls block, so every request has a thread that makes them.
        r.worker = Some(std::thread::spawn(move || {
            let names = [0, 1].map(|k| s.names[k].iter().map(|n| n.as_ptr()).collect::<Vec<S>>());
            while let Ok(Job([ins, mut outs])) = todo.recv() {
                let e = unsafe { (s.rt.api.run)(s.session, null(), names[0].as_ptr(), ins.as_ptr(), ins.len(), names[1].as_ptr(), outs.len(), outs.as_mut_ptr()) };
                if done.send(s.rt.check(e)).is_err() { break }
            }
        }));
        Ok(Box::new(r))
    }
}
impl Drop for Request {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(w) = self.worker.take() { let _ = w.join(); }
        for v in &self.values { unsafe { (self.session.rt.api.free_value)(*v) } }
    }
}
unsafe fn slice<'a, T>(p: &Port) -> &'a mut [T] { unsafe { std::slice::from_raw_parts_mut(p.data as *mut T, p.len) } }
impl npu::Run for Request {
    fn inputs(&self) -> &[Port] { &self.ins }
    fn outputs(&self) -> &[Port] { &self.outs }
    unsafe fn link(&mut self, i: usize, from: &Port) -> R<()> {
        // The other request's output as the device sees it: the tensor behind the handle.
        let dt = self.real[0][i].dt;
        let real = if from.dt == dt { from.clone() } else {
            let mut data = null_mut();
            self.session.rt.check(unsafe { (self.session.rt.api.tensor_data)(from.handle, &mut data) })?;
            Port { data, dt, ..from.clone() }
        };
        real.bytes().fill(0);
        self.real[0][i] = real.clone();
        self.ins[i] = real;
        Ok(())
    }
    fn start(&self) -> R<()> {
        for (host, real) in self.ins.iter().zip(&self.real[0]) { if host.dt != real.dt { unsafe { widen(slice(host), slice(real)) } } }
        let job = Job([0, 1].map(|k| self.real[k].iter().map(|p| p.handle).collect()));
        self.jobs.as_ref().unwrap().send(job).map_err(|_| "the thread that runs the NPU has ended".to_string())
    }
    fn wait(&self) -> R<()> {
        self.results.lock().unwrap_or_else(|e| e.into_inner()).recv().map_err(|_| "the thread that runs the NPU has ended".to_string())??;
        for (host, real) in self.outs.iter().zip(&self.real[1]) { if host.dt != real.dt { unsafe { narrow(slice(real), slice(host)) } } }
        Ok(())
    }
}
