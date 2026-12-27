//! Turns shader stages into cached NPU programs, and runs compute dispatches on them.
use crate::gfx::{View, ViewKey};
use crate::graph::{BufId, Input, LaneInput, Ty, Val};
use crate::npu::{self, narrow, InBuf, Options, OutBuf, Program, Request};
use crate::spirv::{Env, Error, ImageInfo, Kernel, Mem, Module, Out, SamplerInfo, Store, StoreKind, Texels, COMPUTE};
use crate::queue::OUTPUT;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// NPU compile time explodes somewhere between 1M and 4M elements.
pub const MAX_WORDS: u32 = 1 << 20;

/// A bound buffer range, in host memory.
#[derive(Clone, Copy)]
pub struct Range { pub ptr: *mut u32, pub words: u32 }

/// Everything a draw or dispatch has bound.
#[derive(Default)]
pub struct Resources { pub bufs: HashMap<BufId, Range>, pub images: HashMap<BufId, (ImageInfo, *mut View)>, pub samplers: HashMap<BufId, SamplerInfo> }

impl Resources {
    /// Catches up with everything drawn or dispatched so far.
    pub unsafe fn update(&mut self) { for (info, v) in self.images.values_mut() { unsafe { OUTPUT.touch(&[(**v).region()]); *info = (**v).info(true) } } }
}

pub struct Stage { pub module: Arc<Module>, pub entry: String, pub model: u32, pub spec: HashMap<u32, u32>, /// Fragment tests must wait for the shader (discard, depth output).
    pub late: bool, pending: Vec<(Shape, std::sync::mpsc::Receiver<Result<Compiled, String>>, Vec<Fact>)>, cache: Vec<(Shape, Vec<Fact>, Arc<Compiled>)> }

/// Lane counts graphics stages are compiled for; each one is a separate NPU program.
pub const BUCKETS: [u32; 18] = [64, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 98304, 131072];

/// `extent` is what num_workgroups reports; `lanes` only applies to graphics stages.
#[derive(PartialEq, Eq, Hash, Clone, Copy)]
pub struct Shape { pub extent: [u32; 3], pub groups: [u32; 3], pub lanes: u32, pub lift: bool }
/// Something about the bound resources that a translation asked for. A compiled program can be
/// reused whenever all of its facts still hold.
#[derive(PartialEq)]
enum Fact { Words(BufId, Option<u32>), Image(BufId, Option<ImageInfo>), Sampler(BufId, Option<SamplerInfo>), Word(BufId, u32, u32) }
impl Fact {
    fn holds(&self, r: &Resources) -> bool {
        match self {
            Fact::Words(b, w) => r.bufs.get(b).map(|r| r.words) == *w,
            Fact::Image(b, i) => r.images.get(b).map(|i| &i.0) == i.as_ref(),
            Fact::Sampler(b, s) => r.samplers.get(b) == s.as_ref(),
            Fact::Word(b, o, v) => r.bufs.get(b).is_some_and(|r| *o < r.words && unsafe { r.ptr.add(*o as usize).read_unaligned() } == *v),
        }
    }
}

pub enum Src { Const(u32), Out(usize) }
impl Src {
    #[inline]
    pub fn get(&self, outs: &[&[u32]], lane: usize) -> u32 { match self { Src::Const(x) => *x, Src::Out(o) => { let v = outs[*o]; if v.len() == 1 { v[0] } else { v[lane] } } } }
    #[inline]
    pub fn get_raw(&self, outs: &[OutBuf], lane: usize) -> u32 {
        match self {
            Src::Const(x) => *x,
            Src::Out(o) => match outs[*o] {
                OutBuf::U32(v) => if v.len() == 1 { v[0] } else { v[lane] },
                OutBuf::F16(v) => crate::format::half_to_f32(if v.len() == 1 { v[0] } else { v[lane] }).to_bits(),
            }
        }
    }
}
struct Commit { buf: BufId, kind: StoreKind, idx: Src, val: Src, mask: Src }
pub struct Compiled { program: Option<Program>, pub inputs: Vec<Input>, commits: Vec<Commit>, pub outputs: Vec<(Out, Src)>, pub live: Src, local: [u32; 3], pub lanes: usize,
    textures: Mutex<HashMap<BufId, Texture>>,
    /// Version of each texture that (request, input) holds.
    loaded: Mutex<HashMap<(usize, usize), u64>>,
    /// Base, size and first lane that each request's invocation IDs were written for.
    ids: Mutex<HashMap<(usize, LaneInput), ([u32; 3], [u32; 3], usize)>> }
/// Current contents of a bound texture; `version` changes with them.
struct Texture { view: ViewKey, raw: Vec<u8>, version: u64 }

pub fn verbose() -> bool { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var_os("VKNPU_LOG").is_some()) }

/// Adds up where a frame's time goes; printed with every present when VKNPU_LOG is set.
pub static TIMES: std::sync::Mutex<Vec<(&str, f64)>> = std::sync::Mutex::new(vec![]);
pub struct Timer(&'static str, std::time::Instant);
pub fn timer(name: &'static str) -> Timer { Timer(name, std::time::Instant::now()) }
impl Drop for Timer {
    fn drop(&mut self) {
        if !verbose() { return }
        let (mut t, d) = (TIMES.lock().unwrap(), self.1.elapsed().as_secs_f64() * 1e3);
        match t.iter_mut().find(|x| x.0 == self.0) { Some(x) => x.1 += d, None => t.push((self.0, d)) }
    }
}

impl Stage {
    /// Fails if the shader is something we cannot run.
    pub fn new(module: Arc<Module>, entry: String, model: u32, spec: HashMap<u32, u32>) -> Result<Stage, String> {
        let image = |_| Some(ImageInfo { layers: 1, levels: vec![(0, 4, 4)], texels: Texels::Float, constant: [None; 4] });
        let sampler = |_| Some(SamplerInfo { mag_linear: false, min_linear: false, mip_linear: false, wrap: [crate::spirv::Wrap::Clamp; 2], border: [0; 4], bias: 0, min_lod: 0, max_lod: 0 });
        let env = Env { entry: &entry, model, lanes: 64, spec: &spec, groups: [2; 3], words: &|_| Some(4096), image: &image, sampler: &sampler, bake: None, lift_uniforms: false };
        let late = match module.translate(&env) {
            Ok(k) => {
                if model != COMPUTE && k.stores.iter().any(|s| matches!(s.mem, Mem::Buf(_))) { return Err("unsupported shader: buffer writes outside compute shaders".into()) }
                k.live != Val::B(true) || k.outputs.iter().any(|o| o.0 == Out::FragDepth)
            }
            Err(Error::DynamicLoop) => true,
            Err(Error::Unsupported(s)) => return Err(format!("unsupported shader: {s}")),
        };
        Ok(Stage { module, entry, model, spec, late, pending: vec![], cache: vec![] })
    }

    fn cached(&self, shape: Shape, res: &Resources) -> Option<Arc<Compiled>> { self.cache.iter().find(|c| c.0 == shape && c.1.iter().all(|f| f.holds(res))).map(|c| c.2.clone()) }
    pub fn program(&mut self, shape: Shape, res: &Resources) -> Result<Arc<Compiled>, String> {
        if let Some(c) = self.cached(shape, res) { return Ok(c) }
        let (kernel, facts) = self.translate(shape, res)?;
        let c = Arc::new(compile(kernel, self.model != COMPUTE)?);
        self.cache.push((shape, facts, c.clone()));
        Ok(c)
    }
    /// A graphics program for up to `lanes` lanes. If only a larger one is ready, that is used
    /// while the right size compiles in the background, so draws do not stall.
    pub fn sized(&mut self, lanes: u32, res: &Resources) -> Result<Arc<Compiled>, String> { self.sized_lifted(lanes, res, false) }
    pub fn sized_lifted(&mut self, lanes: u32, res: &Resources, lift: bool) -> Result<Arc<Compiled>, String> {
        let shape = |lanes| Shape { extent: [0; 3], groups: [0; 3], lanes, lift };
        let mut k = 0;
        while k < self.pending.len() {
            match self.pending[k].1.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => k += 1,
                r => { let (s, _, facts) = self.pending.swap_remove(k); if let Ok(Ok(c)) = r { self.cache.push((s, facts, Arc::new(c))) } }
            }
        }
        if let Some(c) = self.cached(shape(lanes), res) { return Ok(c) }
        let Some(bigger) = BUCKETS.iter().filter(|b| **b > lanes).find_map(|b| self.cached(shape(*b), res)) else { return self.program(shape(lanes), res) };
        if !self.pending.iter().any(|p| p.0 == shape(lanes) && p.2.iter().all(|f| f.holds(res))) {
            let (kernel, facts) = self.translate(shape(lanes), res)?;
            let (tx, rx) = std::sync::mpsc::channel();
            let half = self.model != COMPUTE;
            std::thread::spawn(move || { let _ = tx.send(compile(kernel, half)); });
            self.pending.push((shape(lanes), rx, facts));
        }
        Ok(bigger)
    }
    fn translate(&self, shape: Shape, res: &Resources) -> Result<(Kernel, Vec<Fact>), String> {
        let facts = std::cell::RefCell::new(vec![]);
        let note = |f: Fact| { let mut l = facts.borrow_mut(); if !l.contains(&f) { l.push(f) } };
        let bake = |b: BufId, o: u32| { let v = unsafe { res.bufs[&b].ptr.add(o as usize).read_unaligned() }; note(Fact::Word(b, o, v)); v };
        let words = |b| { let w = res.bufs.get(&b).map(|r| r.words); note(Fact::Words(b, w)); w };
        let image = |b| { let i = res.images.get(&b).map(|i| i.0.clone()); note(Fact::Image(b, i.clone())); i };
        let sampler = |b| { let s = res.samplers.get(&b).cloned(); note(Fact::Sampler(b, s.clone())); s };
        let env = Env { entry: &self.entry, model: self.model, lanes: shape.lanes, spec: &self.spec, groups: shape.extent, bake: None, words: &words, image: &image, sampler: &sampler, lift_uniforms: shape.lift };
        let kernel = match self.module.translate(&env) {
            // Loops that depend on push or uniform data are unrolled for the current values.
            Err(Error::DynamicLoop) => self.module.translate(&Env { bake: Some(&bake), ..env }),
            k => k,
        }.map_err(|e| match e { Error::DynamicLoop => "unsupported shader: a loop is too long to unroll, or its count depends on per-invocation or storage-buffer data".into(), Error::Unsupported(s) => format!("unsupported shader: {s}") })?;
        Ok((kernel, facts.take()))
    }

    pub fn dispatch(&mut self, base: [u32; 3], groups: [u32; 3], res: &Resources) -> Result<(), String> {
        debug_assert_eq!(self.model, COMPUTE);
        if groups.contains(&0) { return Ok(()) }
        // A non-zero base only matters to IDs, so treat the extent as if it started at zero.
        let extent = [base[0] + groups[0], base[1] + groups[1], base[2] + groups[2]];
        let c = self.program(Shape { extent, groups, lanes: 0, lift: false }, res)?;
        run(&c, base, groups, res)
    }
}

/// `half` lets float outputs be handed over as fp16.
fn compile(k: Kernel, half: bool) -> Result<Compiled, String> {
    let lanes = k.graph.lanes as usize;
    let mut g = k.graph;
    let mut outs: Vec<Val> = vec![];
    // The plugin dislikes results fed straight from an input, so put a real operation in between.
    let mut src = |g: &mut crate::graph::Graph, v: Val| {
        let v = match v.ty() {
            Ty::B if matches!(v, Val::N(..)) => g.select(v, Val::I(1), Val::I(0)),
            t if g.as_input(v).is_some() => if t == Ty::I { g.layer("BitwiseOr", &[v, Val::I(0)], Ty::I) } else { g.layer("Multiply", &[v, Val::f(1.0)], Ty::F) },
            _ => v,
        };
        match v {
            Val::I(x) => Src::Const(x as u32), Val::F(x) => Src::Const(x), Val::B(b) => Src::Const(b as u32),
            n => Src::Out(outs.iter().position(|o| *o == n).unwrap_or_else(|| { outs.push(n); outs.len() - 1 })),
        }
    };
    let mut commits = vec![];
    for Store { mem, idx, val, mask, kind } in k.stores {
        let Mem::Buf(buf) = mem else { continue };
        commits.push(Commit { buf, kind, idx: src(&mut g, idx), val: src(&mut g, val), mask: src(&mut g, mask) });
    }
    let outputs = k.outputs.into_iter().map(|(o, v)| (o, src(&mut g, v))).collect();
    let live = src(&mut g, k.live);
    let mut c = Compiled { program: None, inputs: vec![], commits, outputs, live, local: k.local, lanes, textures: Default::default(), loaded: Default::default(), ids: Default::default() };
    if outs.is_empty() { return Ok(c) }
    let (model, inputs) = g.lower(&outs, half);
    for i in &inputs { if i.len(lanes as u32) > MAX_WORDS + 1 { return Err(format!("{i:?} is read by the shader and is larger than {MAX_WORDS} words")) } }
    if let Some(p) = std::env::var_os("VKNPU_DUMP") { // a path prefix; each program as OpenVINO IR and as ONNX
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let p = format!("{}{}-{lanes}", p.to_string_lossy(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let _ = std::fs::write(format!("{p}.xml"), model.xml());
        let _ = std::fs::write(format!("{p}.bin"), &model.weights);
        for (name, caps) in [("", crate::ir::Caps::ALL), ("-noshift", crate::ir::Caps { shift: false, ..crate::ir::Caps::ALL }), ("-basic", crate::ir::Caps::NONE)] { let _ = std::fs::write(format!("{p}{name}.onnx"), model.onnx(caps)); }
    }
    let t = std::time::Instant::now();
    let npu = npu::npu()?;
    c.program = Some(npu.compile(&model, &Options { single_tile: lanes <= 4096, cache: None })?);
    c.inputs = inputs;
    if verbose() { eprintln!("[vulkan-npu] compiled {} layers x {lanes} lanes for {} in {:.0?}", model.layers(), npu.name, t.elapsed()) }
    Ok(c)
}

impl Compiled {
    /// Starts one batch of lanes, writing directly into fp16/u32 NPU input buffers.
    ///
    /// # Safety
    /// `lane` is called from several threads at once.
    pub unsafe fn start_raw(&self, res: &Resources, lane: impl Fn(usize, LaneInput, InBuf) -> bool) -> Result<Option<Request>, String> {
        let Some(p) = &self.program else { return Ok(None) };
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for i in &self.inputs { if let Input::Image { id, .. } = i {
            // Decoding is slow next to comparing, so only do it when the texture changed.
            let (key, raw) = unsafe { (*res.images[id].1).raw() };
            let version = match textures.get(id) { Some(t) if t.view == key && t.raw == raw => continue, Some(t) => t.version + 1, None => 1 };
            textures.insert(*id, Texture { view: key, raw: raw.to_vec(), version });
        } }
        thread_local! { static TEX_SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) } }
        let fill = |slot: usize, k: usize, buf: InBuf| {
            match (&self.inputs[k], buf) {
                (Input::Lane(l), buf) => return lane(slot, *l, buf),
                (Input::Buf { id, words, .. }, InBuf::U32(out)) => unsafe {
                    std::ptr::copy_nonoverlapping(res.bufs[id].ptr as *const u8, out.as_mut_ptr() as *mut u8, *words as usize * 4);
                    out[*words as usize] = 0;
                },
                (Input::GroupSeq { .. }, InBuf::U32(out)) => for (i, o) in out.iter_mut().enumerate() { *o = i as u32 },
                (Input::Shared { .. }, InBuf::U32(out)) => out.fill(0),
                (Input::Image { id, comp, .. }, InBuf::F16(out)) => unsafe {
                    let v = textures[id].version;
                    if self.loaded.lock().unwrap_or_else(|e| e.into_inner()).insert((slot, k), v) == Some(v) { return false }
                    let (info, view) = &res.images[id];
                    let mut s = TEX_SCRATCH.take();
                    if s.len() < out.len() { s.resize(out.len(), 0) }
                    (**view).plane(info, *comp, &mut s[..out.len()]);
                    narrow(&s[..out.len()], out);
                    TEX_SCRATCH.set(s);
                },
                (Input::Image { id, comp, .. }, InBuf::U32(out)) => unsafe {
                    let v = textures[id].version;
                    if self.loaded.lock().unwrap_or_else(|e| e.into_inner()).insert((slot, k), v) == Some(v) { return false }
                    let (info, view) = &res.images[id];
                    (**view).plane(info, *comp, out);
                },
                _ => {}
            }
            true
        };
        unsafe { p.start_raw(fill) }.map(Some)
    }
    /// Starts one batch of lanes. `lane(request, input, words)` supplies per-lane inputs, or returns
    /// false if that request still has them.
    ///
    /// # Safety
    /// `lane` is called from several threads at once.
    pub unsafe fn start(&self, res: &Resources, lane: impl Fn(usize, LaneInput, &mut [u32]) -> bool) -> Result<Option<Request>, String> {
        thread_local! { static SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) } }
        unsafe { self.start_raw(res, |slot, k, buf| match buf {
            InBuf::F16(dst) => {
                let mut s = SCRATCH.take();
                if s.len() < dst.len() { s.resize(dst.len(), 0) }
                let changed = lane(slot, k, &mut s[..dst.len()]);
                if changed { narrow(&s[..dst.len()], dst) }
                SCRATCH.set(s);
                changed
            }
            InBuf::U32(dst) => lane(slot, k, dst),
        }) }
    }
    /// Waits for a batch and exposes raw fp16/u32 outputs without widening.
    pub fn finish_raw<R>(&self, r: Option<Request>, done: impl FnOnce(&[OutBuf]) -> R) -> Result<R, String> {
        match (&self.program, r) { (Some(p), Some(r)) => p.finish_raw(r, done), _ => Ok(done(&[])) }
    }
    /// Waits for a batch and shows its outputs to `done`.
    pub fn finish<R>(&self, r: Option<Request>, done: impl FnOnce(&[&[u32]]) -> R) -> Result<R, String> {
        match (&self.program, r) { (Some(p), Some(r)) => p.finish(r, done), _ => Ok(done(&[])) }
    }
}

fn run(c: &Compiled, base: [u32; 3], groups: [u32; 3], res: &Resources) -> Result<(), String> {
    let l = c.local.map(|x| x as usize);
    let n = groups.map(|x| x as usize);
    let per = l[0] * l[1] * l[2];
    let total = per * n[0] * n[1] * n[2];
    let t = std::time::Instant::now();
    // Multi-batch dispatches whose outputs are not read back can overlap the next batch's NPU run.
    let overlap = total > c.lanes && !c.commits.iter().any(|s| c.inputs.iter().any(|i| matches!(i, Input::Buf { id, .. } | Input::Lane(LaneInput::BufSlice { id, .. }) if *id == s.buf)));
    let start_batch = |start: usize| -> Result<(Option<Request>, usize), String> {
        let valid = c.lanes.min(total - start);
        let lane = |slot, k: LaneInput, out: &mut [u32]| {
            if let LaneInput::BufSlice { id, .. } = k {
                let r = res.bufs[&id];
                let off = base[0] as usize * l[0] + start;
                let w = r.words as usize;
                let avail = w.saturating_sub(off).min(valid);
                unsafe {
                    if avail > 0 { std::ptr::copy_nonoverlapping(r.ptr.add(off), out.as_mut_ptr(), avail) }
                    if avail < out.len() {
                        let last = if w > 0 { r.ptr.add(w - 1).read_unaligned() } else { 0 };
                        out[avail..].fill(last);
                    }
                }
                return true;
            }
            // Invocation IDs stay in the request's memory, so repeated dispatches can reuse them.
            if c.ids.lock().unwrap_or_else(|e| e.into_inner()).insert((slot, k), (base, groups, start)) == Some((base, groups, start)) { return false }
            for (i, o) in out.iter_mut().enumerate() {
                if k == LaneInput::BatchGroup { *o = (i / per) as u32; continue }
                // Pad the last batch with repeats of its own workgroups; their writes are dropped.
                let i = if i < valid { start + i } else { start + i % valid };
                let (g, i) = (i / per, i % per);
                let grp = [g % n[0], g / n[0] % n[1], g / n[0] / n[1]];
                let loc = [i % l[0], i / l[0] % l[1], i / l[0] / l[1]];
                *o = match k {
                    LaneInput::LocalIndex => i,
                    LaneInput::Local(a) => loc[a as usize],
                    LaneInput::Group(a) => base[a as usize] as usize + grp[a as usize],
                    LaneInput::Global(a) => (base[a as usize] as usize + grp[a as usize]) * l[a as usize] + loc[a as usize],
                    _ => 0,
                } as u32
            }
            true
        };
        Ok((unsafe { c.start(res, lane) }?, valid))
    };
    if overlap {
        let mut starts = (0..total).step_by(c.lanes);
        let mut cur = starts.next().map(&start_batch).transpose()?;
        while let Some((r, valid)) = cur {
            let next = starts.next().map(&start_batch).transpose()?;
            c.finish(r, |outs| c.commits.iter().try_for_each(|s| commit(s, outs, valid, res)))??;
            cur = next;
        }
    } else {
        for start in (0..total).step_by(c.lanes) {
            // Memory operations are committed in program order. Later batches may see the results of
            // earlier ones, which is one of the orders Vulkan allows.
            let (r, valid) = start_batch(start)?;
            c.finish(r, |outs| c.commits.iter().try_for_each(|s| commit(s, outs, valid, res)))??;
        }
    }
    if verbose() { eprintln!("[vulkan-npu] ran {total} invocations in {:.1?}", t.elapsed()) }
    Ok(())
}

fn commit(s: &Commit, outs: &[&[u32]], valid: usize, res: &Resources) -> Result<(), String> {
    let r = res.bufs.get(&s.buf).ok_or("unbound buffer")?;
    let all_live = matches!(s.mask, Src::Const(x) if x != 0);
    if all_live && s.kind == StoreKind::Set {
        let words = r.words;
        let ptr = r.ptr;
        match (&s.idx, &s.val) {
            (Src::Out(io), Src::Out(vo)) if outs[*io].len() >= valid && outs[*vo].len() >= valid => {
                let (idx, val) = (&outs[*io][..valid], &outs[*vo][..valid]);
                for (&i, &v) in idx.iter().zip(val) {
                    if i < words { unsafe { ptr.add(i as usize).write_unaligned(v) } }
                }
                return Ok(());
            }
            _ => {
                for lane in 0..valid {
                    let i = s.idx.get(outs, lane);
                    if i < words { unsafe { ptr.add(i as usize).write_unaligned(s.val.get(outs, lane)) } }
                }
                return Ok(());
            }
        }
    }
    for lane in 0..valid {
        if !all_live && s.mask.get(outs, lane) == 0 { continue }
        let (i, v) = (s.idx.get(outs, lane), s.val.get(outs, lane));
        if i >= r.words { continue }
        unsafe {
            let q = r.ptr.add(i as usize);
            let o = q.read_unaligned();
            q.write_unaligned(match s.kind {
                StoreKind::Set => v, StoreKind::Add => o.wrapping_add(v), StoreKind::And => o & v, StoreKind::Or => o | v, StoreKind::Xor => o ^ v,
                StoreKind::UMin => o.min(v), StoreKind::UMax => o.max(v),
                StoreKind::SMin => (o as i32).min(v as i32) as u32, StoreKind::SMax => (o as i32).max(v as i32) as u32,
            });
        }
    }
    Ok(())
}
