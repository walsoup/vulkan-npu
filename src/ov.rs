//! Intel NPUs, through a minimal runtime binding to the OpenVINO C API.
use crate::ir::{Dt, Model};
use crate::npu::{self, var, Backend, Options, Port};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;

type P = *mut c_void;
type R<T> = Result<T, String>;
#[repr(C)]
#[derive(Clone, Copy)]
struct Shape { rank: i64, dims: *mut i64 }

macro_rules! api { ($($name:ident: fn($($a:ty),*) $(-> $r:ty)?;)*) => {
    #[allow(non_snake_case)]
    struct Api { compile: unsafe extern "C" fn(P, P, *const c_char, usize, *mut P, ...) -> i32, $($name: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
    impl Api { unsafe fn load(l: &'static Library) -> R<Api> { unsafe { Ok(Api {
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
    ov_infer_request_set_input_tensor_by_index: fn(P, usize, P) -> i32;
    ov_infer_request_start_async: fn(P) -> i32;
    ov_infer_request_wait: fn(P) -> i32;
    ov_infer_request_free: fn(P);
    ov_tensor_create: fn(i32, Shape, *mut P) -> i32;
    ov_tensor_data: fn(P, *mut P) -> i32;
    ov_tensor_get_size: fn(P, *mut usize) -> i32;
    ov_tensor_free: fn(P);
}

struct Runtime { api: Api, core: P, device: CString }
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}
const U8: i32 = 16;

pub fn open() -> R<(Box<dyn Backend>, String, u32, u32)> { unsafe {
    let lib = npu::find(&npu::folders("VKNPU_OPENVINO_DIR"), "openvino_c").ok_or("no OpenVINO runtime; run setup or set VKNPU_OPENVINO_DIR")?;
    let api = Api::load(npu::load(&lib)?)?;
    let device = CString::new(var("VKNPU_DEVICE").unwrap_or("NPU".into())).map_err(|e| e.to_string())?;
    let mut n = Runtime { api, core: null_mut(), device };
    let mut core = null_mut();
    n.check((n.api.ov_core_create)(&mut core))?;
    n.core = core;
    let name = n.property(c"FULL_DEVICE_NAME")?;
    // The PCI ID that goes with the architecture.
    let id = match n.property(c"DEVICE_ARCHITECTURE").unwrap_or_default().as_str() { "3720" => 0x7d1d, "4000" => 0x643e, "5010" => 0xb03e, _ => 0 };
    Ok((Box::new(n), name, 0x8086, id))
} }

impl Runtime {
    fn check(&self, status: i32) -> R<()> {
        if status == 0 { return Ok(()) }
        let m = unsafe { (self.api.ov_get_last_err_msg)() };
        let m = if m.is_null() { "".into() } else { unsafe { CStr::from_ptr(m) }.to_string_lossy() };
        Err(format!("OpenVINO error {status}: {m}"))
    }
    fn property(&self, name: &CStr) -> R<String> { unsafe {
        let mut s = null_mut();
        self.check((self.api.ov_core_get_property)(self.core, self.device.as_ptr(), name.as_ptr(), &mut s))?;
        Ok(CStr::from_ptr(s).to_string_lossy().into_owned())
    } }
    unsafe fn tensor(&'static self, ty: i32, len: usize, data: &[u8]) -> R<Tensor> { unsafe {
        let (mut dim, mut t, mut p) = (len as i64, null_mut(), null_mut());
        self.check((self.api.ov_tensor_create)(ty, Shape { rank: 1, dims: &mut dim }, &mut t))?;
        let t = Tensor(self, t);
        self.check((self.api.ov_tensor_data)(t.1, &mut p))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), p as *mut u8, data.len());
        Ok(t)
    } }
}
impl Backend for Runtime {
    /// Compiles for the NPU only: no AUTO or HETERO, so nothing can fall back to the CPU or GPU.
    fn compile(&'static self, m: &Model, o: &Options) -> R<Box<dyn npu::Compiled>> { unsafe {
        let xml = CString::new(m.xml()).map_err(|e| e.to_string())?;
        let w = if m.weights.is_empty() { self.tensor(U8, 1, &[0]) } else { self.tensor(U8, m.weights.len(), &m.weights) }?;
        let (mut model, mut cm) = (null_mut(), null_mut());
        self.check((self.api.ov_core_read_model_from_memory_buffer)(self.core, xml.as_ptr(), xml.as_bytes().len(), w.1, &mut model))?;
        let cache = o.cache.as_ref().and_then(|c| CString::new(c.to_string_lossy().as_ref()).ok());
        // Turbo raises the NPU clock while we run. Small lane counts are faster on a single tile
        // because cross-tile sync exceeds compute; fall back if the driver rejects either option.
        let mut opts = vec![(c"NPU_TURBO", c"YES")];
        if let Some(c) = &cache { opts.push((c"CACHE_DIR", c)) } else if o.single_tile { opts.push((c"NPU_TILES", c"1")) }
        let (compile, dev) = (self.api.compile, self.device.as_ptr());
        let r = loop {
            let r = self.check(match opts[..] {
                [a, b] => compile(self.core, model, dev, 4, &mut cm, a.0.as_ptr(), a.1.as_ptr(), b.0.as_ptr(), b.1.as_ptr()),
                [a] => compile(self.core, model, dev, 2, &mut cm, a.0.as_ptr(), a.1.as_ptr()),
                _ => compile(self.core, model, dev, 0, &mut cm),
            });
            if r.is_ok() || opts.pop().is_none() { break r }
        };
        (self.api.ov_model_free)(model);
        r?;
        let dts = |l: &[crate::ir::T]| l.iter().map(|t| m.dt(*t)).collect();
        Ok(Box::new(Compiled { rt: self, cm, inputs: dts(&m.params), outputs: dts(&m.results) }))
    } }
}

struct Tensor(&'static Runtime, P);
impl Drop for Tensor { fn drop(&mut self) { unsafe { (self.0.api.ov_tensor_free)(self.1) } } }

struct Compiled { rt: &'static Runtime, cm: P, inputs: Vec<Dt>, outputs: Vec<Dt> }
unsafe impl Send for Compiled {}
unsafe impl Sync for Compiled {}
impl Drop for Compiled { fn drop(&mut self) { unsafe { (self.rt.api.ov_compiled_model_free)(self.cm) } } }
impl npu::Compiled for Compiled {
    fn request(&self) -> R<Box<dyn npu::Run>> { unsafe {
        let (rt, mut req) = (self.rt, null_mut());
        rt.check((rt.api.ov_compiled_model_create_infer_request)(self.cm, &mut req))?;
        let mut r = Request { rt, req, ins: vec![], outs: vec![], tensors: vec![] };
        let mut port = |get: unsafe extern "C" fn(P, usize, *mut P) -> i32, i, dt| {
            let (mut t, mut data, mut len) = (null_mut(), null_mut(), 0);
            rt.check(get(req, i, &mut t))?;
            r.tensors.push(Tensor(rt, t));
            rt.check((rt.api.ov_tensor_data)(t, &mut data))?;
            rt.check((rt.api.ov_tensor_get_size)(t, &mut len))?;
            Ok::<_, String>(Port { data, len, dt, handle: t })
        };
        r.ins = self.inputs.iter().enumerate().map(|(i, t)| port(rt.api.ov_infer_request_get_input_tensor_by_index, i, *t)).collect::<R<_>>()?;
        r.outs = self.outputs.iter().enumerate().map(|(i, t)| port(rt.api.ov_infer_request_get_output_tensor_by_index, i, *t)).collect::<R<_>>()?;
        Ok(Box::new(r))
    } }
}

/// The request owns its memory, which the NPU reads directly.
struct Request { rt: &'static Runtime, req: P, ins: Vec<Port>, outs: Vec<Port>, tensors: Vec<Tensor> }
unsafe impl Send for Request {}
unsafe impl Sync for Request {}
impl Drop for Request { fn drop(&mut self) { self.tensors.clear(); unsafe { (self.rt.api.ov_infer_request_free)(self.req) } } }
impl npu::Run for Request {
    fn inputs(&self) -> &[Port] { &self.ins }
    fn outputs(&self) -> &[Port] { &self.outs }
    unsafe fn link(&mut self, i: usize, from: &Port) -> R<()> {
        from.bytes().fill(0);
        self.rt.check(unsafe { (self.rt.api.ov_infer_request_set_input_tensor_by_index)(self.req, i, from.handle) })?;
        self.ins[i] = from.clone();
        Ok(())
    }
    fn start(&self) -> R<()> { self.rt.check(unsafe { (self.rt.api.ov_infer_request_start_async)(self.req) }) }
    fn wait(&self) -> R<()> { self.rt.check(unsafe { (self.rt.api.ov_infer_request_wait)(self.req) }) }
}
