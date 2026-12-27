//! Symbolically executes a SPIR-V shader over all invocations at once.
//!
//! Each path carries its own mask and environment; paths fork at branches and are blended where
//! they re-join, and loops are unrolled. Buffer writes become (index, value, mask) outputs that
//! the host commits, so memory the shader does not touch keeps its exact bits.
use crate::graph::{BufId, Graph, Input, LaneInput, Ty, Val};
use std::collections::HashMap;
use std::rc::Rc;

type R<T> = Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A loop never finished unrolling, usually because its count is not known at compile time.
    /// Retrying with push/uniform data baked in may help.
    DynamicLoop,
    Unsupported(String),
}
fn no<T>(s: impl Into<String>) -> R<T> { Err(Error::Unsupported(s.into())) }

#[derive(Clone, Debug)]
enum Type {
    Void, Bool, Int, Float,
    Vec(u32, u32), Mat(u32, u32), Arr(u32, u32), RtArr(u32), Struct(Vec<u32>),
    /// Sampled image: dimensionality, arrayed.
    Image(u32, bool), Sampler, Sampled(u32),
    Ptr(u32), Func, Other(u32),
}

#[derive(Clone, Debug, PartialEq)]
enum V { S(Val), C(Rc<Vec<V>>), P(Rc<Ptr>), Img { image: Option<BufId>, sampler: Option<BufId>, ty: u32 }, Undef }
#[derive(Clone, Debug, PartialEq)]
enum Ptr {
    Local { var: u32, path: Vec<Val> },
    Builtin { kind: u32, path: Vec<Val> },
    /// Image or sampler descriptor.
    Res { set: u32, binding: u32, index: u32, ty: u32 },
    /// `off` is in 32-bit words. `mat` is (matrix stride, row major) inherited from the member.
    /// Workgroup memory; `off` is in scalars from the start of the group's block.
    Shared { off: Val, ty: u32 },
    Buf { set: u32, binding: u32, index: Option<u32>, push: bool, uniform: bool, off: Val, ty: u32, mat: Option<(u32, bool)> },
}

struct Ins { op: u16, w: Vec<u32> }
struct Block { body: Vec<Ins> }
struct Func { params: Vec<u32>, entry: u32, blocks: HashMap<u32, Block> }

#[derive(Default, Clone)]
struct Deco {
    set: u32, binding: u32, spec: Option<u32>, builtin: Option<u32>, array_stride: u32, buffer_block: bool,
    location: Option<u32>, component: u32, flat: bool, linear: bool,
    member: HashMap<u32, (u32, u32, bool)>, // offset, matrix stride, row major
    member_io: HashMap<u32, (Option<u32>, Option<u32>)>, // built-in, location
}

pub struct Module {
    types: HashMap<u32, Type>, decos: HashMap<u32, Deco>, consts: Vec<Ins>, globals: Vec<Ins>,
    funcs: HashMap<u32, Func>, entries: Vec<(String, u32, u32)>, local: HashMap<u32, (u16, [u32; 3])>, glsl: u32,
    pub early_tests: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StoreKind { Set, Add, SMin, UMin, SMax, UMax, And, Or, Xor }
#[derive(Clone, Copy, Debug)]
pub struct Store { pub mem: Mem, pub idx: Val, pub val: Val, pub mask: Val, pub kind: StoreKind }
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Mem { Buf(BufId), Shared }

/// Invocations per inference; larger dispatches run in several batches of whole workgroups.
const MAX_LANES: u32 = 65536;

/// A graphics stage output.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Out { Position(u8), PointSize, FragDepth, Loc { loc: u8, comp: u8 } }

pub struct Kernel { pub graph: Graph, pub stores: Vec<Store>, pub local: [u32; 3], pub outputs: Vec<(Out, Val)>, /// False for discarded fragments.
    pub live: Val }

/// What a shader needs to know about a bound texture. Texels are stored level by level, then layer
/// by layer, then row by row.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ImageInfo { pub layers: u32, /// (first texel, width, height)
    pub levels: Vec<(u32, u32, u32)>, pub texels: Texels, /// Channels that have the same value (as bits) in every texel.
    pub constant: [Option<u32>; 4] }
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Texels { Float, Int }
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Wrap { Repeat, Mirror, Clamp, Border }
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct SamplerInfo { pub mag_linear: bool, pub min_linear: bool, pub mip_linear: bool, pub wrap: [Wrap; 2], pub border: [u32; 4], pub bias: u32, pub min_lod: u32, pub max_lod: u32 }

pub const VERTEX: u32 = 0;
pub const FRAGMENT: u32 = 4;
pub const COMPUTE: u32 = 5;

/// Everything about a dispatch that the generated graph depends on.
pub struct Env<'a> {
    pub entry: &'a str,
    pub model: u32,
    /// Lanes per inference for graphics stages; compute derives it from the workgroups.
    pub lanes: u32,
    pub image: &'a dyn Fn(BufId) -> Option<ImageInfo>,
    pub sampler: &'a dyn Fn(BufId) -> Option<SamplerInfo>,
    pub spec: &'a HashMap<u32, u32>,
    pub groups: [u32; 3],
    /// Bound size in words, if the descriptor is bound.
    pub words: &'a dyn Fn(BufId) -> Option<u32>,
    /// When set, push constants and uniform buffers are read now and baked in as constants.
    pub bake: Option<&'a dyn Fn(BufId, u32) -> u32>,
    /// When set, small constant-offset uniform/push reads become per-lane inputs so multiple draws
    /// with different uniforms can share one NPU fragment inference.
    pub lift_uniforms: bool,
}

fn string(w: &[u32]) -> (String, usize) {
    let mut b = vec![];
    for (i, x) in w.iter().enumerate() {
        for c in x.to_le_bytes() { if c == 0 { return (String::from_utf8_lossy(&b).into(), i + 1) } b.push(c) }
    }
    (String::from_utf8_lossy(&b).into(), w.len())
}

impl Module {
    pub fn has_images(&self) -> bool { self.types.values().any(|t| matches!(t, Type::Image(..))) }
    pub fn parse(code: &[u32]) -> R<Module> {
        if code.len() < 5 || code[0] != 0x0723_0203 { return no("not a SPIR-V module") }
        let mut m = Module { types: HashMap::new(), decos: HashMap::new(), consts: vec![], globals: vec![], funcs: HashMap::new(), entries: vec![], local: HashMap::new(), glsl: 0, early_tests: false };
        let (mut i, mut func, mut block) = (5, None::<(u32, Func)>, 0);
        while i < code.len() {
            let (n, op) = ((code[i] >> 16) as usize, code[i] as u16);
            if n == 0 || i + n > code.len() { return no("truncated SPIR-V") }
            let w = code[i + 1..i + n].to_vec();
            i += n;
            match op {
                11 => { let (s, _) = string(&w[1..]); if s == "GLSL.std.450" { m.glsl = w[0] } else if !s.starts_with("NonSemantic") { return no(format!("extended instruction set {s}")) } }
                15 => m.entries.push((string(&w[2..]).0, w[1], w[0])),
                16 if w[1] == 9 => m.early_tests = true,
                16 | 331 => if w[1] == 17 || w[1] == 38 { m.local.insert(w[0], (if w[1] == 17 { 0 } else { 1 }, [w[2], w[3], w[4]])); },
                71 => { let d = m.decos.entry(w[0]).or_default(); match w[1] {
                    1 => d.spec = Some(w[2]), 3 => d.buffer_block = true, 6 => d.array_stride = w[2],
                    11 => d.builtin = Some(w[2]), 13 => d.linear = true, 14 => d.flat = true, 30 => d.location = Some(w[2]), 31 => d.component = w[2],
                    33 => d.binding = w[2], 34 => d.set = w[2], _ => {} } }
                72 if w[2] == 11 => m.decos.entry(w[0]).or_default().member_io.entry(w[1]).or_default().0 = Some(w[3]),
                72 if w[2] == 30 => m.decos.entry(w[0]).or_default().member_io.entry(w[1]).or_default().1 = Some(w[3]),
                72 => { let d = m.decos.entry(w[0]).or_default().member.entry(w[1]).or_default(); match w[2] {
                    4 => d.2 = true, 7 => d.1 = w[3], 35 => d.0 = w[3], _ => {} } }
                19 => { m.types.insert(w[0], Type::Void); }
                20 => { m.types.insert(w[0], Type::Bool); }
                21 => { m.types.insert(w[0], if w[1] == 32 { Type::Int } else { Type::Other(op as u32) }); }
                22 => { m.types.insert(w[0], if w[1] == 32 { Type::Float } else { Type::Other(op as u32) }); }
                23 => { m.types.insert(w[0], Type::Vec(w[1], w[2])); }
                24 => { m.types.insert(w[0], Type::Mat(w[1], w[2])); }
                28 => { m.types.insert(w[0], Type::Arr(w[1], w[2])); }
                29 => { m.types.insert(w[0], Type::RtArr(w[1])); }
                30 => { m.types.insert(w[0], Type::Struct(w[1..].to_vec())); }
                32 => { m.types.insert(w[0], Type::Ptr(w[2])); }
                33 => { m.types.insert(w[0], Type::Func); }
                25 => { m.types.insert(w[0], Type::Image(w[2], w[4] == 1)); }
                26 => { m.types.insert(w[0], Type::Sampler); }
                27 => { m.types.insert(w[0], Type::Sampled(w[1])); }
                31 => { m.types.insert(w[0], Type::Other(op as u32)); }
                41..=52 => m.consts.push(Ins { op, w }),
                1 if func.is_none() => m.consts.push(Ins { op, w }),
                59 if func.is_none() => m.globals.push(Ins { op, w }),
                54 => func = Some((w[1], Func { params: vec![], entry: 0, blocks: HashMap::new() })),
                55 => if let Some(f) = &mut func { f.1.params.push(w[1]) },
                56 => { if let Some((id, f)) = func.take() { m.funcs.insert(id, f); } }
                248 => if let Some((_, f)) = &mut func { block = w[0]; if f.entry == 0 { f.entry = block } f.blocks.insert(block, Block { body: vec![] }); },
                8 | 317 => {}
                _ => if let Some((_, f)) = &mut func { if let Some(b) = f.blocks.get_mut(&block) { b.body.push(Ins { op, w }) } },
            }
        }
        Ok(m)
    }

    pub fn translate(&self, env: &Env) -> R<Kernel> {
        let Some(&(_, f, _)) = self.entries.iter().find(|e| e.0 == env.entry && e.2 == env.model) else { return no(format!("no entry point '{}' for this stage", env.entry)) };
        let mut x = Exec { m: self, env, g: Graph::new(1), stores: vec![], versions: HashMap::new(), visible: 0, shared: 0, batch_groups: 1, local: [1; 3], consts: HashMap::new(), used: Default::default() };
        x.constants()?;
        x.local = match self.local.get(&f) {
            Some((0, l)) => *l,
            Some((_, l)) => { let mut r = [1; 3]; for k in 0..3 { r[k] = x.const_u32(l[k])? } r }
            None => [1; 3],
        };
        // A constant decorated WorkgroupSize overrides the execution mode.
        for (id, d) in &self.decos {
            if let (Some(25), Some(V::C(c))) = (d.builtin, x.consts.get(id)) { for k in 0..3 { if let V::S(Val::I(n)) = c[k] { x.local[k] = n as u32 } } }
        }
        let per = x.local.iter().try_fold(1u32, |a, b| a.checked_mul(*b)).filter(|p| *p <= MAX_LANES).ok_or(Error::Unsupported("workgroup too large".into()))?;
        let groups = env.groups.iter().map(|g| *g as u64).product::<u64>();
        x.batch_groups = groups.min((MAX_LANES / per) as u64) as u32;
        x.g.lanes = if env.model == COMPUTE { x.batch_groups * per } else { env.lanes };
        for f in self.funcs.values() { for b in f.blocks.values() { for i in &b.body { x.count_uses(i) } } }
        let mut st = St { mask: Val::B(true), vals: HashMap::new() };
        for g in &self.globals { x.global(g, &mut st)? }
        let st = x.call(f, st)?;
        let mut outputs = vec![];
        for g in self.globals.iter().filter(|g| g.w[2] == 3) {
            let (Type::Ptr(t), Some(v)) = (x.ty(g.w[0])?, st.vals.get(&(g.w[1] | 1 << 31))) else { continue };
            x.collect(*t, v, self.decos.get(&g.w[1]), &mut outputs)?;
        }
        Ok(Kernel { local: x.local, graph: x.g, stores: x.stores.into_iter().filter(|s| s.mem != Mem::Shared).collect(), outputs, live: st.mask })
    }
    /// Locations read without perspective interpolation: (flat, linear).
    pub fn interpolation(&self) -> (Vec<u8>, Vec<u8>) {
        let pick = |f: fn(&Deco) -> bool| self.globals.iter().filter(|g| g.w[2] == 1).filter_map(|g| self.decos.get(&g.w[1])).filter(|d| f(d)).filter_map(|d| d.location.map(|l| l as u8)).collect();
        (pick(|d| d.flat), pick(|d| d.linear))
    }
}

#[derive(Clone)]
struct St { mask: Val, vals: HashMap<u32, V> }
type Exits = HashMap<u32, Vec<(u32, St)>>;
const RET: u32 = 0; // id 0 is never valid SPIR-V: used for the return "block" and return value

struct Exec<'a> { m: &'a Module, env: &'a Env<'a>, g: Graph, stores: Vec<Store>,
    /// Contents of memory after the first n entries of `stores` (graph node, n).
    versions: HashMap<(Mem, Ty), (Val, usize)>,
    /// Stores before this point are visible to every invocation (they precede a barrier).
    visible: usize,
    shared: u32, batch_groups: u32, local: [u32; 3], consts: HashMap<u32, V>, used: std::collections::HashSet<u32> }

impl<'a> Exec<'a> {
    fn ty(&self, id: u32) -> R<&'a Type> { self.m.types.get(&id).ok_or(Error::Unsupported(format!("type %{id}"))) }
    fn count_uses(&mut self, i: &Ins) {
        let (skip, end) = match i.op { 227..=242 | 81 => (2, if i.op == 81 { 3 } else { i.w.len() }), 79 | 82 => (2, 4), 251 => (0, 1), 5 | 6 | 8 | 246 | 247 => return, _ => (0, i.w.len()) };
        self.used.extend(&i.w[skip..end.min(i.w.len())]);
    }
    /// Number of scalars in a type, for laying out workgroup memory.
    fn scalars(&self, t: u32) -> R<u32> {
        Ok(match self.ty(t)? {
            Type::Bool | Type::Int | Type::Float => 1,
            Type::Vec(e, n) | Type::Mat(e, n) => self.scalars(*e)? * n,
            Type::Arr(e, n) => self.scalars(*e)? * self.const_u32(*n)?,
            Type::Struct(m) => m.iter().map(|t| self.scalars(*t)).sum::<R<u32>>()?,
            t => return no(format!("{t:?} in workgroup memory")),
        })
    }
    fn zero(&self, t: u32) -> R<V> {
        Ok(match self.ty(t)? {
            Type::Bool => V::S(Val::B(false)), Type::Int => V::S(Val::I(0)), Type::Float => V::S(Val::f(0.0)),
            Type::Vec(e, n) | Type::Mat(e, n) => V::C(Rc::new(vec![self.zero(*e)?; *n as usize])),
            Type::Arr(e, n) => V::C(Rc::new(vec![self.zero(*e)?; self.const_u32(*n)? as usize])),
            Type::Struct(m) => V::C(Rc::new(m.iter().map(|t| self.zero(*t)).collect::<R<_>>()?)),
            Type::Other(21 | 22) => return no("8/16/64-bit scalar types"),
            t => return no(format!("value of type {t:?}")),
        })
    }
    fn const_u32(&self, id: u32) -> R<u32> { match self.consts.get(&id) { Some(V::S(Val::I(x))) => Ok(*x as u32), _ => no("non-constant size") } }

    fn constants(&mut self) -> R<()> {
        let mut st = St { mask: Val::B(true), vals: HashMap::new() };
        for c in &self.m.consts {
            let (t, id) = (c.w[0], c.w[1]);
            let spec = self.m.decos.get(&id).and_then(|d| d.spec).and_then(|s| self.env.spec.get(&s)).copied();
            let v = match c.op {
                41 | 48 => V::S(Val::B(spec.map_or(true, |x| x != 0))),
                42 | 49 => V::S(Val::B(spec.map_or(false, |x| x != 0))),
                43 | 50 => { let x = spec.unwrap_or(c.w[2]); match self.ty(t)? { Type::Float => V::S(Val::F(x)), Type::Int => V::S(Val::I(x as i32)), _ => V::Undef } }
                44 | 51 => V::C(Rc::new(c.w[2..].iter().map(|i| self.consts.get(i).cloned().unwrap_or(V::Undef)).collect())),
                1 | 46 => self.zero(t).unwrap_or(V::Undef),
                52 => { let mut w = vec![t, id]; w.extend(&c.w[3..]); self.instr(&Ins { op: c.w[2] as u16, w }, &mut st)?; st.vals[&id].clone() }
                _ => V::Undef,
            };
            self.consts.insert(id, v);
        }
        Ok(())
    }

    fn global(&mut self, i: &Ins, st: &mut St) -> R<()> {
        let (pt, id, sc) = (i.w[0], i.w[1], i.w[2]);
        let Type::Ptr(t) = *self.ty(pt)? else { return no("variable type") };
        let d = self.m.decos.get(&id).cloned().unwrap_or_default();
        let p = match sc {
            1 => match d.builtin {
                Some(b) => Ptr::Builtin { kind: b, path: vec![] },
                None => {
                    let Some(loc) = d.location else { return Ok(()) };
                    let v = self.attributes(t, &mut (loc as u8), d.component as u8)?;
                    st.vals.insert(id | 1 << 31, v);
                    Ptr::Local { var: id, path: vec![] }
                }
            },
            2 | 12 | 9 => {
                let mut elem = t;
                while let Type::Arr(e, _) | Type::RtArr(e) = self.ty(elem)? { elem = *e }
                let bb = self.m.decos.get(&elem).map_or(false, |d| d.buffer_block);
                Ptr::Buf { set: d.set, binding: d.binding, index: None, push: sc == 9, uniform: sc == 2 && !bb, off: Val::I(0), ty: t, mat: None }
            }
            3 | 6 => { let v = match i.w.get(3) { Some(c) => self.consts[c].clone(), None => self.zero(t)? }; st.vals.insert(id | 1 << 31, v); Ptr::Local { var: id, path: vec![] } }
            4 => { let off = self.shared; self.shared += self.scalars(t)?; Ptr::Shared { off: Val::I(off as i32), ty: t } }
            0 => {
                let mut elem = t;
                while let Type::Arr(e, _) | Type::RtArr(e) = self.ty(elem)? { elem = *e }
                Ptr::Res { set: d.set, binding: d.binding, index: 0, ty: elem }
            }
            _ => return no(format!("storage class {sc}")),
        };
        st.vals.insert(id, V::P(Rc::new(p)));
        Ok(())
    }

    /// Stage inputs starting at `loc`; each vector or matrix column takes one location.
    fn attributes(&mut self, t: u32, loc: &mut u8, comp: u8) -> R<V> {
        let scalar = |x: &Self, t: u32| match x.ty(t)? { Type::Float => Ok(Ty::F), Type::Int => Ok(Ty::I), _ => no("stage input type") };
        Ok(match self.ty(t)? {
            Type::Vec(e, n) => { let ty = scalar(self, *e)?; *loc += 1; let l = *loc - 1; V::C(Rc::new((0..*n as u8).map(|k| V::S(self.g.input(Input::Lane(LaneInput::Attr { loc: l, comp: comp + k, ty })))).collect())) }
            Type::Mat(e, n) => V::C(Rc::new((0..*n).map(|_| self.attributes(*e, loc, 0)).collect::<R<_>>()?)),
            Type::Arr(e, n) => { let n = self.const_u32(*n)?; V::C(Rc::new((0..n).map(|_| self.attributes(*e, loc, comp)).collect::<R<_>>()?)) }
            Type::Struct(m) => {
                let io = self.m.decos.get(&t).map(|d| d.member_io.clone()).unwrap_or_default();
                let mut c = vec![];
                for (k, e) in m.iter().enumerate() { if let Some((_, Some(l))) = io.get(&(k as u32)) { *loc = *l as u8 } c.push(self.attributes(*e, loc, 0)?) }
                V::C(Rc::new(c))
            }
            _ => { let ty = scalar(self, t)?; *loc += 1; V::S(self.g.input(Input::Lane(LaneInput::Attr { loc: *loc - 1, comp, ty }))) }
        })
    }
    fn collect(&self, t: u32, v: &V, d: Option<&Deco>, out: &mut Vec<(Out, Val)>) -> R<()> {
        if let (Type::Struct(m), V::C(c)) = (self.ty(t)?, v) {
            let io = self.m.decos.get(&t).map(|d| d.member_io.clone()).unwrap_or_default();
            let mut loc = d.and_then(|d| d.location).unwrap_or(0);
            for (k, (_, v)) in m.iter().zip(c.iter()).enumerate() {
                let (b, l) = io.get(&(k as u32)).copied().unwrap_or_default();
                if let Some(b) = b { Self::builtin_out(b, v, out)?; continue }
                loc = l.unwrap_or(loc);
                loc = Self::flatten(v, loc, 0, out)?;
            }
            return Ok(());
        }
        let d = d.cloned().unwrap_or_default();
        match (d.builtin, d.location) { (Some(b), _) => Self::builtin_out(b, v, out), (_, Some(l)) => Self::flatten(v, l, d.component, out).map(|_| ()), _ => Ok(()) }
    }
    fn builtin_out(b: u32, v: &V, out: &mut Vec<(Out, Val)>) -> R<()> {
        match (b, v) {
            (0, V::C(c)) => for (k, v) in c.iter().enumerate() { if let V::S(v) = v { out.push((Out::Position(k as u8), *v)) } },
            (1, V::S(v)) => out.push((Out::PointSize, *v)),
            (22, V::S(v)) => out.push((Out::FragDepth, *v)),
            _ => {} // clip distances and the like are not used by the rasteriser
        }
        Ok(())
    }
    fn flatten(v: &V, loc: u32, comp: u32, out: &mut Vec<(Out, Val)>) -> R<u32> {
        match v {
            V::S(v) => { out.push((Out::Loc { loc: loc as u8, comp: comp as u8 }, *v)); Ok(loc + 1) }
            V::C(c) if matches!(c[0], V::S(_)) => { for (k, v) in c.iter().enumerate() { if let V::S(v) = v { out.push((Out::Loc { loc: loc as u8, comp: (comp as usize + k) as u8 }, *v)) } } Ok(loc + 1) }
            V::C(c) => { let mut l = loc; for v in c.iter() { l = Self::flatten(v, l, comp, out)? } Ok(l) }
            _ => no("undefined stage output"),
        }
    }

    // ---- derivatives and textures ----
    /// Screen-space derivative. Subtracting fp16 neighbours loses almost everything, so
    /// differentiate the graph symbolically as far as possible and only then fall back to the quad.
    fn diff(&mut self, v: Val, axis: u8, depth: u32) -> Val {
        if self.g.len(v) == 1 { return Val::f(0.0) }
        match self.g.as_input(v) {
            Some(Input::Lane(LaneInput::Attr { loc, comp, ty: Ty::F })) => { let (d, s) = (LaneInput::AttrDeriv { loc: *loc, comp: *comp, axis }, LaneInput::AttrScale { loc: *loc }); let (d, s) = (self.g.input(Input::Lane(d)), self.g.input(Input::Lane(s))); return self.g.fbin("Multiply", d, s) }
            Some(Input::Lane(LaneInput::FragCoord(c))) if *c < 2 => return Val::f(if *c == axis { 1.0 } else { 0.0 }),
            _ => {}
        }
        if depth < 24 && self.g.unscale(v).1.is_none() { if let Some((name, a)) = self.g.float_op(v) {
            let d = |x: &mut Self, k: usize| x.diff(a[k], axis, depth + 1);
            match name {
                "Add" | "Subtract" => { let (x, y) = (d(self, 0), d(self, 1)); return self.g.fbin(name, x, y) }
                "Multiply" => { let (x, y) = (d(self, 0), d(self, 1)); let p = self.g.fbin("Multiply", x, a[1]); let q = self.g.fbin("Multiply", a[0], y); return self.g.fbin("Add", p, q) }
                "Divide" => { let (x, y) = (d(self, 0), d(self, 1)); let q = self.g.fbin("Multiply", v, y); let n = self.g.fbin("Subtract", x, q); return self.g.fbin("Divide", n, a[1]) }
                "Select" => { let (x, y) = (self.diff(a[1], axis, depth + 1), self.diff(a[2], axis, depth + 1)); return self.g.select(a[0], x, y) }
                _ => {}
            }
        } }
        let (hi, lo) = (self.g.input(Input::Lane(LaneInput::Quad { axis, high: true })), self.g.input(Input::Lane(LaneInput::Quad { axis, high: false })));
        let (hi, lo) = (self.g.take(v, hi), self.g.take(v, lo));
        self.g.fbin("Subtract", hi, lo)
    }
    fn image_info(&self, id: Option<BufId>) -> R<(BufId, ImageInfo)> {
        let id = id.ok_or(Error::Unsupported("image without descriptor".into()))?;
        (self.env.image)(id).map(|i| (id, i)).ok_or(Error::Unsupported(format!("texture {id:?} is not bound")))
    }
    /// Reads one texel. Coordinates must be in range; `lvl` is (first texel, width, height).
    fn texel(&mut self, id: BufId, info: &ImageInfo, lvl: [Val; 3], x: Val, y: Val, layer: Val) -> Vec<Val> {
        let total = info.levels.iter().map(|l| l.1 * l.2 * info.layers).sum::<u32>();
        let g = &mut self.g;
        let size = g.mul(lvl[1], lvl[2]);
        let (l, r) = (g.mul(size, layer), g.mul(y, lvl[1]));
        let i = g.add(lvl[0], x); let i = g.add(i, r); let i = g.add(i, l);
        // One plane per channel: the NPU gathers floats several times faster than packed integers,
        // and planes nobody reads are never uploaded. Coordinates are already clamped in range.
        let ty = if info.texels == Texels::Float { Ty::F } else { Ty::I };
        (0..4).map(|comp| { if let Some(c) = info.constant[comp as usize] { return if ty == Ty::F { Val::F(c) } else { Val::I(c as i32) } } let img = g.input(Input::Image { id, comp, ty, words: total }); g.take(img, i) }).collect()
    }
    /// Picks the (first texel, width, height) of a mip level.
    fn level(&mut self, info: &ImageInfo, l: Val) -> [Val; 3] {
        let v = |l: &(u32, u32, u32)| [Val::I(l.0 as i32), Val::I(l.1 as i32), Val::I(l.2 as i32)];
        let mut r = v(&info.levels[0]);
        for (k, x) in info.levels.iter().enumerate().skip(1) { let e = self.g.ieq(l, Val::I(k as i32)); let x = v(x); for j in 0..3 { r[j] = self.g.select(e, x[j], r[j]) } }
        r
    }
    fn wrap(&mut self, w: Wrap, i: Val, n: Val) -> (Val, Val) {
        let g = &mut self.g;
        let last = g.sub(n, Val::I(1));
        match w {
            Wrap::Repeat => { // coordinates were already reduced to one period, give or take a texel
                let lo = g.ilt(i, Val::I(0)); let a = g.add(i, n); let i = g.select(lo, a, i);
                let hi = g.ilt(last, i); let b = g.sub(i, n); (g.select(hi, b, i), Val::B(true))
            }
            Wrap::Border => { let ok = g.ult(i, n); let c = g.imax(i, Val::I(0)); (g.imin(c, last), ok) }
            _ => { let c = g.imax(i, Val::I(0)); (g.imin(c, last), Val::B(true)) }
        }
    }
    /// `wrap` for whole numbers held in floats, which the NPU handles faster than integers.
    fn wrap_f(&mut self, w: Wrap, f: Val, n: f32) -> Val {
        let g = &mut self.g;
        if w == Wrap::Repeat {
            let lo = g.fcmp("Less", f, Val::f(0.0)); let a = g.fbin("Add", f, Val::f(n)); let f = g.select(lo, a, f);
            let hi = g.fcmp("Greater", f, Val::f(n - 1.0)); let b = g.fbin("Subtract", f, Val::f(n)); g.select(hi, b, f)
        } else { let c = g.fbin("Maximum", f, Val::f(0.0)); g.fbin("Minimum", c, Val::f(n - 1.0)) }
    }
    fn sample_level(&mut self, id: BufId, info: &ImageInfo, smp: &SamplerInfo, uv: [Val; 2], layer: Val, lvl: Val, linear: Val, offset: [Val; 2]) -> Vec<Val> {
        let l = self.level(info, lvl);
        let (mut lo, mut hi, mut frac) = (vec![], vec![], vec![]);
        for k in 0..2 {
            let g = &mut self.g;
            let mut u = uv[k];
            // fp16 holds every whole number up to 2048 exactly.
            let small = match l[1 + k] { Val::I(n) if n <= 2048 && smp.wrap[k] != Wrap::Border && offset[k] == Val::I(0) => Some(n as f32), _ => None };
            if let (Some(n), Wrap::Clamp, Val::B(false)) = (small, smp.wrap[k], linear) {
                let x = g.fbin("Multiply", u, Val::f(n));
                let x = self.wrap_f(Wrap::Clamp, x, n);
                // x is clamped to [0, n - 1] >= 0, so truncating to i32 equals floor(x).
                let i = (self.g.to_i(x), Val::B(true));
                lo.push(i); hi.push(i); frac.push(Val::f(0.0));
                continue;
            }
            match smp.wrap[k] {
                Wrap::Repeat => { let f = g.layer("Floor", &[u], Ty::F); u = g.fbin("Subtract", u, f) }
                Wrap::Mirror => { let h = g.fbin("Multiply", u, Val::f(0.5)); let f = g.layer("Floor", &[h], Ty::F); let h = g.fbin("Subtract", h, f); let h = g.fbin("Multiply", h, Val::f(2.0)); let h = g.fbin("Subtract", h, Val::f(1.0)); let h = g.layer("Abs", &[h], Ty::F); u = g.fbin("Subtract", Val::f(1.0), h) }
                _ => { u = g.fbin("Maximum", u, Val::f(-1.0)); u = g.fbin("Minimum", u, Val::f(2.0)) }
            }
            let n = g.to_f(l[1 + k]);
            let x = g.fbin("Multiply", u, n);
            let half = g.select(linear, Val::f(0.5), Val::f(0.0));
            let x = g.fbin("Subtract", x, half);
            let f = g.layer("Floor", &[x], Ty::F);
            frac.push(g.fbin("Subtract", x, f));
            if let Some(n) = small {
                let next = g.fbin("Add", f, Val::f(1.0));
                for (f, to) in [(f, &mut lo), (next, &mut hi)] { let w = self.wrap_f(smp.wrap[k], f, n); to.push((self.g.to_i(w), Val::B(true))) }
                continue;
            }
            let i = g.to_i(f); let i = g.add(i, offset[k]);
            let j = g.add(i, Val::I(1));
            lo.push(self.wrap(smp.wrap[k], i, l[1 + k])); hi.push(self.wrap(smp.wrap[k], j, l[1 + k]));
        }
        let tap = |x: &mut Self, a: (Val, Val), b: (Val, Val)| {
            let t = x.texel(id, info, l, a.0, b.0, layer); let ok = x.g.band(a.1, b.1);
            t.into_iter().enumerate().map(|(k, v)| { let b = if v.ty() == Ty::F { Val::F(smp.border[k]) } else { Val::I(smp.border[k] as i32) }; x.g.select(ok, v, b) }).collect::<Vec<_>>()
        };
        let t00 = tap(self, lo[0], lo[1]);
        if linear == Val::B(false) || info.texels == Texels::Int { return t00 }
        let (t10, t01, t11) = (tap(self, hi[0], lo[1]), tap(self, lo[0], hi[1]), tap(self, hi[0], hi[1]));
        (0..4).map(|k| { let a = self.mix(t00[k], t10[k], frac[0]); let b = self.mix(t01[k], t11[k], frac[0]); let v = self.mix(a, b, frac[1]); self.g.select(linear, v, t00[k]) }).collect()
    }
    fn mix(&mut self, a: Val, b: Val, t: Val) -> Val { let d = self.g.fbin("Subtract", b, a); let d = self.g.fbin("Multiply", d, t); self.g.fbin("Add", a, d) }

    /// OpImageSample*: implicit, explicit, projective.
    fn sample(&mut self, w: &[u32], st: &St, proj: bool) -> R<V> {
        let V::Img { image, sampler, ty } = self.val(st, w[2])? else { return no("sampling something that is not an image") };
        let (id, info) = self.image_info(image)?;
        let smp = sampler.and_then(|s| (self.env.sampler)(s)).ok_or(Error::Unsupported("sampler is not bound".into()))?;
        let Type::Image(dim, arrayed) = *self.ty(ty)? else { return no("image type") };
        if dim != 1 { return no("only 2D textures can be sampled") }
        let mut c = self.comps(st, w[3])?;
        if proj { let q = *c.last().unwrap(); for x in &mut c { *x = self.g.fbin("Divide", *x, q) } }
        let layer = if arrayed { let l = self.g.layer("RoundEven", &[c[2]], Ty::F); let l = self.g.to_i(l); let l = self.g.imax(l, Val::I(0)); self.g.imin(l, Val::I(info.layers as i32 - 1)) } else { Val::I(0) };
        // Image operands follow in bit order.
        let (mut lod, mut bias, mut grad, mut offset) = (None, None, None, [Val::I(0); 2]);
        if let Some(&ops) = w.get(4) {
            let mut at = 5;
            if ops & 1 != 0 { bias = Some(self.s(st, w[at])?); at += 1 }
            if ops & 2 != 0 { lod = Some(self.s(st, w[at])?); at += 1 }
            if ops & 4 != 0 { grad = Some((self.comps(st, w[at])?, self.comps(st, w[at + 1])?)); at += 2 }
            if ops & 0x18 != 0 { let o = self.comps(st, w[at])?; offset = [o[0], o[1]] }
        }
        let single = info.levels.len() == 1;
        let lod = if single && smp.mag_linear == smp.min_linear { Val::f(0.0) } else { match lod {
            Some(l) => l,
            None => {
                let mut rho = Val::f(1e-4);
                for axis in 0..2u8 { for k in 0..2 {
                    let d = match &grad { Some(g) => if axis == 0 { g.0[k] } else { g.1[k] }, None => self.diff(c[k], axis, 0) };
                    let size = if k == 0 { info.levels[0].1 } else { info.levels[0].2 };
                    let d = self.g.fbin("Multiply", d, Val::f(size as f32));
                    let d = self.g.layer("Abs", &[d], Ty::F);
                    rho = self.g.fbin("Maximum", rho, d);
                } }
                let l = self.g.layer("Log", &[rho], Ty::F);
                self.g.fbin("Multiply", l, Val::f(std::f32::consts::LOG2_E))
            }
        } };
        let lod = match bias { Some(b) => self.g.fbin("Add", lod, b), None => lod };
        let lod = self.g.fbin("Add", lod, Val::F(smp.bias));
        let lod = self.g.fbin("Maximum", lod, Val::F(smp.min_lod));
        let lod = self.g.fbin("Minimum", lod, Val::F(smp.max_lod));
        let linear = if smp.mag_linear == smp.min_linear { Val::B(smp.mag_linear) } else { let min = self.g.fcmp("Greater", lod, Val::f(0.0)); self.g.select(min, Val::B(smp.min_linear), Val::B(smp.mag_linear)) };
        let uv = [c[0], c[1]];
        let r = if single { self.sample_level(id, &info, &smp, uv, layer, Val::I(0), linear, offset) } else {
            let top = Val::f(info.levels.len() as f32 - 1.0);
            let lod = self.g.fbin("Maximum", lod, Val::f(0.0)); let lod = self.g.fbin("Minimum", lod, top);
            if smp.mip_linear {
                let f = self.g.layer("Floor", &[lod], Ty::F); let t = self.g.fbin("Subtract", lod, f);
                let i = self.g.to_i(f); let j = self.g.add(i, Val::I(1)); let j = self.g.imin(j, Val::I(info.levels.len() as i32 - 1));
                let a = self.sample_level(id, &info, &smp, uv, layer, i, linear, offset); let b = self.sample_level(id, &info, &smp, uv, layer, j, linear, offset);
                a.into_iter().zip(b).map(|(a, b)| self.mix(a, b, t)).collect()
            } else { let r = self.g.fbin("Add", lod, Val::f(0.5)); let i = self.g.to_i(r); let i = self.g.imin(i, Val::I(info.levels.len() as i32 - 1)); self.sample_level(id, &info, &smp, uv, layer, i, linear, offset) }
        };
        Ok(V::C(Rc::new(r.into_iter().map(V::S).collect())))
    }

    // ---- control flow ----
    fn call(&mut self, f: u32, st: St) -> R<St> {
        let f = self.m.funcs.get(&f).ok_or(Error::Unsupported("missing function".into()))?;
        let mut ex = Exits::new();
        self.run(f, f.entry, 0, st, &mut vec![], &mut ex, false)?;
        match ex.remove(&RET) { Some(v) => self.join(f, RET, v), None => no("function never returns") }
    }

    /// Evaluates phis for each incoming path, then blends the paths into one state.
    fn join(&mut self, f: &Func, b: u32, mut from: Vec<(u32, St)>) -> R<St> {
        if let Some(bl) = f.blocks.get(&b) {
            for (pred, st) in &mut from {
                let mut new = vec![];
                for i in bl.body.iter().take_while(|i| i.op == 245) {
                    if let Some(p) = i.w[2..].chunks(2).find(|p| p[1] == *pred) { new.push((i.w[1], self.val(st, p[0])?)) }
                }
                st.vals.extend(new);
            }
        }
        let (_, mut acc) = from.pop().unwrap();
        while let Some((_, st)) = from.pop() {
            for (k, v) in st.vals {
                match acc.vals.get(&k) {
                    None => { acc.vals.insert(k, v); }
                    Some(o) if *o == v => {}
                    Some(o) => { let n = self.blend(st.mask, &v, &o.clone())?; acc.vals.insert(k, n); }
                }
            }
            acc.mask = self.g.bor(st.mask, acc.mask);
        }
        Ok(acc)
    }
    fn blend(&mut self, c: Val, a: &V, b: &V) -> R<V> {
        Ok(match (a, b) {
            _ if a == b => a.clone(),
            (V::S(x), V::S(y)) => V::S(self.g.select(c, *x, *y)),
            (V::C(x), V::C(y)) => V::C(Rc::new(x.iter().zip(y.iter()).map(|(x, y)| self.blend(c, x, y)).collect::<R<_>>()?)),
            // Pointers or undefined values that differ are only a problem if used afterwards.
            _ => V::Undef,
        })
    }

    /// Runs from block `b` until control reaches one of `targets`, collecting states in `ex`.
    fn run(&mut self, f: &'a Func, mut b: u32, mut pred: u32, mut st: St, targets: &mut Vec<u32>, ex: &mut Exits, mut in_header: bool) -> R<()> {
        let mut arrived = b == f.entry || in_header;
        loop {
            if !in_header && targets.contains(&b) { ex.entry(b).or_default().push((pred, st)); return Ok(()) }
            if !arrived { st = self.join(f, b, vec![(pred, st)])? }
            arrived = false;
            if self.g.over_budget() { return Err(Error::DynamicLoop) }
            let bl = f.blocks.get(&b).ok_or(Error::Unsupported("missing block".into()))?;
            let n = bl.body.len();
            let merge = if n >= 2 { match bl.body[n - 2].op { 246 | 247 => Some(&bl.body[n - 2]), _ => None } } else { None };

            if let (Some(m), false) = (merge.filter(|m| m.op == 246), in_header) {
                let (mb, cb) = (m.w[0], m.w[1]);
                let depth = targets.len();
                let mut count = 0;
                loop {
                    targets.push(mb);
                    targets.push(if cb == b { b } else { cb });
                    self.run(f, b, pred, st, targets, ex, true)?;
                    targets.truncate(depth);
                    let Some(c) = ex.remove(&cb) else { break };
                    let mut next = self.join(f, cb, c)?;
                    if cb != b {
                        targets.extend([mb, b]);
                        // Phis of the continue block were resolved by the join above.
                        self.run_from(f, cb, next, targets, ex)?;
                        targets.truncate(depth);
                        let Some(h) = ex.remove(&b) else { break };
                        next = self.join(f, b, h)?;
                    }
                    if next.mask == Val::B(false) { break }
                    st = next;
                    count += 1;
                    if count > 4096 || self.g.over_budget() { return Err(Error::DynamicLoop) }
                }
                let Some(e) = ex.remove(&mb) else { return Ok(()) };
                st = self.join(f, mb, e)?;
                b = mb;
                arrived = true;
                if targets.contains(&b) { ex.entry(b).or_default().push((0, st)); return Ok(()) }
                continue;
            }
            in_header = false;

            for i in &bl.body[..n.saturating_sub(1)] { if !matches!(i.op, 245..=247) { self.instr(i, &mut st)? } }
            let t = bl.body.last().ok_or(Error::Unsupported("empty block".into()))?;
            let arms: Vec<(u32, Val)> = match t.op {
                249 => { if merge.is_none() || merge.unwrap().op == 246 { pred = b; b = t.w[0]; continue } vec![(t.w[0], Val::B(true))] }
                250 => { let c = self.s(&st, t.w[0])?; let nc = self.g.bnot(c); vec![(t.w[1], c), (t.w[2], nc)] }
                251 => {
                    let s = self.s(&st, t.w[0])?;
                    let (mut arms, mut any): (Vec<(u32, Val)>, _) = (vec![], Val::B(false));
                    for c in t.w[2..].chunks(2) {
                        let e = self.g.ieq(s, Val::I(c[0] as i32));
                        any = self.g.bor(any, e);
                        match arms.iter().position(|a| a.0 == c[1]) { Some(p) => arms[p].1 = self.g.bor(arms[p].1, e), None => arms.push((c[1], e)) }
                    }
                    let d = self.g.bnot(any);
                    match arms.iter().position(|a| a.0 == t.w[1]) { Some(p) => arms[p].1 = self.g.bor(arms[p].1, d), None => arms.push((t.w[1], d)) }
                    arms
                }
                253 => { ex.entry(RET).or_default().push((b, st)); return Ok(()) }
                254 => { let v = self.val(&st, t.w[0])?; st.vals.insert(RET, v); ex.entry(RET).or_default().push((b, st)); return Ok(()) }
                252 | 255 => return Ok(()),
                o => return no(format!("terminator opcode {o}")),
            };
            let live: Vec<_> = arms.into_iter().filter_map(|(d, c)| { let m = self.g.band(st.mask, c); (m != Val::B(false)).then_some((d, m)) }).collect();
            let depth = targets.len();
            let sel = merge.filter(|m| m.op == 247).map(|m| m.w[0]);
            targets.extend(sel);
            if t.op == 251 {
                // Cases may fall through into the next one, so each case label is also a target.
                let labels: Vec<u32> = live.iter().map(|a| a.0).filter(|l| Some(*l) != sel).collect();
                let mut order: Vec<u32> = t.w[2..].chunks(2).map(|c| c[1]).collect();
                order.insert(0, t.w[1]);
                order.retain(|l| labels.contains(l));
                let mut seen = vec![]; order.retain(|l| !seen.contains(l) && { seen.push(*l); true });
                for (d, m) in &live { let mut s = st.clone(); s.mask = *m; ex.entry(*d).or_default().push((b, s)); }
                for (k, l) in order.iter().enumerate() {
                    let d2 = targets.len();
                    targets.extend(&order[k + 1..]);
                    if let Some(v) = ex.remove(l) { let s = self.join(f, *l, v)?; self.run_from(f, *l, s, targets, ex)?; }
                    targets.truncate(d2);
                }
            } else {
                for (d, m) in live { let mut s = st.clone(); s.mask = m; self.run(f, d, b, s, targets, ex, false)?; }
            }
            targets.truncate(depth);
            let Some(mb) = sel else { return Ok(()) };
            let Some(e) = ex.remove(&mb) else { return Ok(()) };
            st = self.join(f, mb, e)?;
            b = mb;
            arrived = true;
            if targets.contains(&b) { ex.entry(b).or_default().push((0, st)); return Ok(()) }
        }
    }
    /// Like `run`, for a block whose incoming paths have already been joined.
    fn run_from(&mut self, f: &'a Func, b: u32, st: St, targets: &mut Vec<u32>, ex: &mut Exits) -> R<()> { self.run(f, b, 0, st, targets, ex, false) }

    // ---- values ----
    fn val(&self, st: &St, id: u32) -> R<V> { st.vals.get(&id).or_else(|| self.consts.get(&id)).cloned().ok_or(Error::Unsupported(format!("undefined id %{id}"))) }
    fn s(&self, st: &St, id: u32) -> R<Val> { match self.val(st, id)? { V::S(v) => Ok(v), v => no(format!("scalar expected, found {v:?}")) } }
    fn comps(&self, st: &St, id: u32) -> R<Vec<Val>> {
        match self.val(st, id)? { V::S(v) => Ok(vec![v]), V::C(c) => c.iter().map(|v| if let V::S(v) = v { Ok(*v) } else { no("vector expected") }).collect(), v => no(format!("vector expected, found {v:?}")) }
    }
    fn pack(&self, t: u32, v: Vec<Val>) -> R<V> { Ok(if let Type::Vec(..) = self.ty(t)? { V::C(Rc::new(v.into_iter().map(V::S).collect())) } else { V::S(v[0]) }) }
    fn dynamic_get(&mut self, v: &V, path: &[Val]) -> R<V> {
        let Some((&i, rest)) = path.split_first() else { return Ok(v.clone()) };
        let V::C(c) = v else { return no("indexing a non-composite") };
        if let Val::I(k) = i { return match c.get(k as usize) { Some(x) => self.dynamic_get(x, rest), None => no("constant index out of range") } }
        let mut acc = self.dynamic_get(&c[0], rest)?;
        for k in 1..c.len() { let x = self.dynamic_get(&c[k], rest)?; let e = self.g.ieq(i, Val::I(k as i32)); acc = self.blend(e, &x, &acc)?; }
        Ok(acc)
    }
    fn dynamic_set(&mut self, v: &V, path: &[Val], new: &V) -> R<V> {
        let Some((&i, rest)) = path.split_first() else { return Ok(new.clone()) };
        let V::C(c) = v else { return no("indexing a non-composite") };
        let mut c = (**c).clone();
        match i {
            Val::I(k) => { let k = k as usize; if k >= c.len() { return no("constant index out of range") } c[k] = self.dynamic_set(&c[k], rest, new)?; }
            _ => for k in 0..c.len() { let x = self.dynamic_set(&c[k], rest, new)?; let e = self.g.ieq(i, Val::I(k as i32)); c[k] = self.blend(e, &x, &c[k])?; },
        }
        Ok(V::C(Rc::new(c)))
    }

    // ---- memory ----
    fn words(&self, bytes: u32) -> R<i32> { if bytes % 4 != 0 { no("sub-word buffer layout") } else { Ok(bytes as i32 / 4) } }
    fn chain(&mut self, mut p: Ptr, idx: &[Val]) -> R<Ptr> {
        for &i in idx {
            match &mut p {
                Ptr::Local { path, .. } | Ptr::Builtin { path, .. } => path.push(i),
                Ptr::Res { index, .. } => { let Val::I(k) = i else { return no("dynamic descriptor indexing") }; *index = k as u32 }
                Ptr::Shared { off, ty } => {
                    let (skip, e) = match self.ty(*ty)? {
                        Type::Struct(m) => {
                            let Val::I(k) = i else { return no("dynamic struct index") };
                            let before = m[..k as usize].iter().map(|t| self.scalars(*t)).sum::<R<u32>>()?;
                            (Val::I(before as i32), m[k as usize])
                        }
                        Type::Arr(e, _) | Type::Vec(e, _) | Type::Mat(e, _) => { let n = self.scalars(*e)?; (self.g.mul(i, Val::I(n as i32)), *e) }
                        t => return no(format!("access into {t:?}")),
                    };
                    *off = self.g.add(*off, skip);
                    *ty = e;
                }
                Ptr::Buf { set, index, push, off, ty, mat, .. } => {
                    let _ = set;
                    let d = self.m.decos.get(ty);
                    match self.ty(*ty)? {
                        Type::Struct(m) => {
                            let Val::I(k) = i else { return no("dynamic struct index") };
                            let (o, ms, rm) = d.and_then(|d| d.member.get(&(k as u32))).copied().unwrap_or_default();
                            let o = self.words(o)?;
                            *off = self.g.add(*off, Val::I(o));
                            if ms != 0 { *mat = Some((ms, rm)) }
                            *ty = m[k as usize];
                        }
                        Type::Arr(e, _) | Type::RtArr(e) => {
                            match d.map_or(0, |d| d.array_stride) {
                                // No stride: this is an array of descriptors, not of data.
                                0 if index.is_none() && !*push => { let Val::I(k) = i else { return no("dynamic descriptor indexing") }; *index = Some(k as u32) }
                                s => { let s = self.words(s)?; let o = self.g.mul(i, Val::I(s)); *off = self.g.add(*off, o); }
                            }
                            *ty = *e;
                        }
                        Type::Mat(e, _) => {
                            let (ms, rm) = mat.ok_or(Error::Unsupported("matrix without stride".into()))?;
                            let s = if rm { 1 } else { self.words(ms)? };
                            let o = self.g.mul(i, Val::I(s));
                            *off = self.g.add(*off, o);
                            *ty = *e;
                            if !rm { *mat = None }
                        }
                        Type::Vec(e, _) => {
                            let s = match *mat { Some((ms, true)) => self.words(ms)?, _ => 1 };
                            let o = self.g.mul(i, Val::I(s));
                            *off = self.g.add(*off, o);
                            *ty = *e;
                            *mat = None;
                        }
                        t => return no(format!("access into {t:?}")),
                    }
                }
            }
        }
        Ok(p)
    }
    fn members(&self, t: u32) -> R<Option<u32>> {
        Ok(match self.ty(t)? { Type::Struct(m) => Some(m.len() as u32), Type::Arr(_, n) => Some(self.const_u32(*n)?), Type::Vec(_, n) | Type::Mat(_, n) => Some(*n), Type::RtArr(_) => return no("copying a runtime array"), _ => None })
    }
    fn buf_id(p: &Ptr) -> BufId {
        match p { Ptr::Buf { push: true, .. } => BufId::Push, Ptr::Buf { set, binding, index, .. } => BufId::Desc { set: *set, binding: *binding, index: index.unwrap_or(0) }, _ => unreachable!() }
    }
    fn load(&mut self, st: &St, p: &Ptr) -> R<V> {
        match p {
            Ptr::Local { var, path } => { let v = self.val(st, var | 1 << 31)?; self.dynamic_get(&v, path) }
            Ptr::Builtin { kind, path } => { let v = self.builtin(*kind)?; self.dynamic_get(&v, path) }
            Ptr::Res { set, binding, index, ty } => {
                let id = Some(BufId::Desc { set: *set, binding: *binding, index: *index });
                Ok(match self.ty(*ty)? { Type::Sampler => V::Img { image: None, sampler: id, ty: 0 }, Type::Sampled(t) => V::Img { image: id, sampler: id, ty: *t }, _ => V::Img { image: id, sampler: None, ty: *ty } })
            }
            Ptr::Shared { ty, .. } | Ptr::Buf { ty, .. } => {
                if let Some(n) = self.members(*ty)? {
                    let mut c = vec![];
                    for k in 0..n { let q = self.chain(p.clone(), &[Val::I(k as i32)])?; c.push(self.load(st, &q)?) }
                    return Ok(V::C(Rc::new(c)));
                }
                let (t, is_bool) = match (self.ty(*ty)?, p) { (Type::Int, _) => (Ty::I, false), (Type::Float, _) => (Ty::F, false), (Type::Bool, Ptr::Shared { .. }) => (Ty::I, true), _ => return no("8/16/64-bit buffer access") };
                if let (Some(read), Ptr::Buf { off: Val::I(o), uniform, push, .. }) = (self.env.bake, p) {
                    if *uniform || *push {
                        let id = Self::buf_id(p);
                        let w = if (*o as u32) < self.words_of(id)? { read(id, *o as u32) } else { 0 };
                        return Ok(V::S(if t == Ty::F { Val::F(w) } else { Val::I(w as i32) }));
                    }
                }
                if self.env.lift_uniforms {
                    if let Ptr::Buf { off: Val::I(o), uniform, push, .. } = p {
                        if (*uniform || *push) && *o >= 0 {
                            let id = Self::buf_id(p);
                            let words = self.words_of(id)?;
                            if words <= 16 && (*o as u32) < words {
                                let v = self.g.input(Input::Lane(LaneInput::Uniform { id, off: *o as u32, ty: t }));
                                return Ok(V::S(if is_bool { let z = self.g.ieq(v, Val::I(0)); self.g.bnot(z) } else { v }));
                            }
                        }
                    }
                }
                let (mem, idx) = self.address(p)?;
                let v = self.read(mem, idx, t)?;
                Ok(V::S(if is_bool { let z = self.g.ieq(v, Val::I(0)); self.g.bnot(z) } else { v }))
            }
        }
    }
    fn words_of(&self, id: BufId) -> R<u32> {
        match (self.env.words)(id) { Some(0) => no(format!("{id:?} is empty")), Some(n) => Ok(n), None => no(format!("{id:?} is not bound")) }
    }
    /// The memory a pointer refers to and the scalar index within it.
    fn address(&mut self, p: &Ptr) -> R<(Mem, Val)> {
        match p {
            Ptr::Shared { off, .. } => {
                let g = if self.batch_groups == 1 { Val::I(0) } else { self.g.input(Input::Lane(LaneInput::BatchGroup)) };
                let base = self.g.mul(g, Val::I(self.shared as i32));
                Ok((Mem::Shared, self.g.add(base, *off)))
            }
            Ptr::Buf { off, .. } => Ok((Mem::Buf(Self::buf_id(p)), *off)),
            _ => no("memory operation on this pointer"),
        }
    }
    /// Memory contents with the first `upto` stores applied.
    fn version(&mut self, mem: Mem, t: Ty, upto: usize) -> R<Val> {
        let (mut v, done) = match self.versions.get(&(mem, t)) {
            Some(x) => *x,
            None => (match mem { Mem::Buf(id) => { let words = self.words_of(id)?; self.g.input(Input::Buf { id, ty: t, words }) } Mem::Shared => self.g.input(Input::Shared { ty: t, words: self.shared * self.batch_groups }) }, 0),
        };
        for k in done..upto.max(done) {
            let s = self.stores[k];
            if s.mem != mem { continue }
            if s.val.ty() != t {
                if mem == Mem::Shared { continue } // shared variables have one fixed type each
                return no("reading a buffer as float after writing it as int, or the reverse");
            }
            v = match s.kind {
                StoreKind::Set => self.g.write(v, s.idx, s.val, s.mask),
                StoreKind::Add if self.g.len(s.idx) == 1 => {
                    let words = self.g.len(v) - 1;
                    let old = self.g.gather(v, s.idx, words);
                    let x = self.g.select(s.mask, s.val, Val::I(0));
                    let x = self.g.total(x);
                    let x = self.g.add(old, x);
                    self.g.write(v, s.idx, x, Val::B(true))
                }
                _ => return no("reading a storage buffer after non-counter atomics on it in the same dispatch"),
            };
        }
        self.versions.insert((mem, t), (v, upto.max(done)));
        Ok(v)
    }
    fn read(&mut self, mem: Mem, idx: Val, t: Ty) -> R<Val> {
        let mut v = if let Mem::Buf(id) = mem && self.env.model == COMPUTE
            && self.env.groups[1] == 1 && self.env.groups[2] == 1 && self.local[1] == 1 && self.local[2] == 1
            && !self.stores[..self.visible].iter().any(|s| s.mem == mem)
            && self.g.as_input(idx) == Some(&Input::Lane(LaneInput::Global(0)))
        {
            let _ = self.words_of(id)?;
            self.g.input(Input::Lane(LaneInput::BufSlice { id, ty: t }))
        } else {
            let buf = self.version(mem, t, self.visible)?;
            let words = self.g.len(buf) - 1;
            self.g.gather(buf, idx, words)
        };
        let from = self.versions.get(&(mem, t)).map_or(0, |x| x.1);
        // Writes since the last barrier: this invocation must see its own.
        for k in from..self.stores.len() {
            let s = self.stores[k];
            if s.mem != mem { continue }
            let hit = self.g.ieq(s.idx, idx);
            let hit = self.g.band(s.mask, hit);
            if hit == Val::B(false) || (mem == Mem::Shared && s.val.ty() != t) { continue }
            if s.val.ty() != t || s.kind != StoreKind::Set { return no("reading back a value just written with another type or atomically") }
            v = self.g.select(hit, s.val, v);
        }
        Ok(v)
    }
    /// An atomic read-modify-write. Returns the previous value when `want` is set.
    fn atomic(&mut self, st: &St, p: &Ptr, kind: StoreKind, val: Val, cmp: Option<Val>, want: bool) -> R<Val> {
        let (mem, idx) = self.address(p)?;
        if let Mem::Buf(_) = mem {
            let plain = !want && cmp.is_none() && kind != StoreKind::Set;
            let counter = kind == StoreKind::Add && self.g.len(idx) == 1;
            let old = if plain { Val::I(0) } else if counter {
                // Invocations take their turn in lane order: previous value + sum of earlier ones.
                let n = self.stores.len();
                let v = self.version(mem, Ty::I, n)?;
                let words = self.g.len(v) - 1;
                let base = self.g.gather(v, idx, words);
                let x = self.g.select(st.mask, val, Val::I(0));
                let x = self.g.prefix_sum(x);
                self.g.add(base, x)
            } else { return no("using the result of a storage-buffer atomic at a varying index") };
            self.stores.push(Store { mem, idx, val, mask: st.mask, kind });
            return Ok(old);
        }
        // Workgroup memory: run local invocations one after another. Different groups never touch
        // the same address, so each step is an ordinary scatter.
        let per = self.local.iter().product::<u32>();
        if per > 256 { return no("workgroup atomics with more than 256 invocations per group") }
        let n = self.stores.len();
        let mut m = self.version(mem, Ty::I, n)?;
        let words = self.g.len(m) - 1;
        let groups = self.batch_groups;
        let seq = if groups == 1 { Val::I(0) } else { self.g.input(Input::GroupSeq { groups }) };
        let base = self.g.mul(seq, Val::I(per as i32));
        let mut olds = vec![];
        for l in 0..per {
            let lane = self.g.add(base, Val::I(l as i32));
            let pick = |g: &mut Graph, v: Val| if g.len(v) == 1 { v } else { g.take(v, lane) };
            let (i, x) = (pick(&mut self.g, idx), pick(&mut self.g, val));
            let k = self.g.select(st.mask, Val::I(1), Val::I(0));
            let k = pick(&mut self.g, k);
            let mut on = { let z = self.g.ieq(k, Val::I(0)); self.g.bnot(z) };
            let old = self.g.gather(m, i, words);
            if let Some(c) = cmp { let c = pick(&mut self.g, c); let e = self.g.ieq(old, c); on = self.g.band(on, e) }
            let g = &mut self.g;
            let new = match kind {
                StoreKind::Set => x, StoreKind::Add => g.add(old, x), StoreKind::And => g.and(old, x), StoreKind::Or => g.or(old, x), StoreKind::Xor => g.xor(old, x),
                StoreKind::SMin => g.imin(old, x), StoreKind::SMax => g.imax(old, x),
                StoreKind::UMin => { let c = g.ult(old, x); g.select(c, old, x) } StoreKind::UMax => { let c = g.ult(old, x); g.select(c, x, old) }
            };
            m = g.write(m, i, new, on);
            olds.push(old);
        }
        self.versions.insert((mem, Ty::I), (m, n));
        self.visible = self.visible.max(n);
        if !want { return Ok(Val::I(0)) }
        if groups == 1 && per == 1 { return Ok(olds[0]) }
        // olds[l][g] back to lane order g * per + l.
        let all = self.g.concat(olds);
        let l = if self.local == [1; 3] { Val::I(0) } else { self.g.input(Input::Lane(LaneInput::LocalIndex)) };
        let l = self.g.mul(l, Val::I(groups as i32));
        let g = if groups == 1 { Val::I(0) } else { self.g.input(Input::Lane(LaneInput::BatchGroup)) };
        let at = self.g.add(l, g);
        Ok(self.g.take(all, at))
    }
    fn store(&mut self, st: &mut St, p: &Ptr, v: &V) -> R<()> {
        match p {
            Ptr::Local { var, path } => { let k = var | 1 << 31; let old = self.val(st, k)?; let n = self.dynamic_set(&old, path, v)?; st.vals.insert(k, n); Ok(()) }
            Ptr::Builtin { .. } | Ptr::Res { .. } => no("write to a built-in or image"),
            Ptr::Buf { .. } | Ptr::Shared { .. } => match v {
                V::C(c) => { for (k, x) in c.iter().enumerate() { let q = self.chain(p.clone(), &[Val::I(k as i32)])?; self.store(st, &q, x)? } Ok(()) }
                V::S(x) => {
                    let (mem, idx) = self.address(p)?;
                    // Workgroup memory starts out zeroed, so zero-initialising it is free.
                    let fresh = mem == Mem::Shared && !self.versions.keys().any(|k| k.0 == mem) && !self.stores.iter().any(|s| s.mem == mem);
                    if fresh && matches!(x, Val::I(0) | Val::F(0) | Val::B(false)) { return Ok(()) }
                    let val = if x.ty() == Ty::B { self.g.select(*x, Val::I(1), Val::I(0)) } else { *x };
                    self.stores.push(Store { mem, idx, val, mask: st.mask, kind: StoreKind::Set });
                    Ok(())
                }
                _ => no("storing an undefined value"),
            },
        }
    }
    fn builtin(&mut self, kind: u32) -> R<V> {
        let (l, n) = (self.local, self.env.groups);
        let mut v3 = |f: fn(u8) -> LaneInput, ext: [u32; 3]| V::C(Rc::new((0..3u8).map(|k| V::S(if ext[k as usize] == 1 { Val::I(0) } else { self.g.input(Input::Lane(f(k))) })).collect()));
        Ok(match kind {
            24 => V::C(Rc::new(n.iter().map(|x| V::S(Val::I(*x as i32))).collect())),
            25 => V::C(Rc::new(l.iter().map(|x| V::S(Val::I(*x as i32))).collect())),
            26 => v3(LaneInput::Group, n),
            27 => v3(LaneInput::Local, l),
            28 => v3(LaneInput::Global, [l[0] * n[0], l[1] * n[1], l[2] * n[2]]),
            29 => V::S(if l == [1; 3] { Val::I(0) } else { self.g.input(Input::Lane(LaneInput::LocalIndex)) }),
            15 => V::C(Rc::new((0..4).map(|k| V::S(self.g.input(Input::Lane(LaneInput::FragCoord(k))))).collect())),
            17 => { let f = self.g.input(Input::Lane(LaneInput::FrontFacing)); let z = self.g.ieq(f, Val::I(0)); V::S(self.g.bnot(z)) }
            18 => V::S(Val::I(0)),
            23 => V::S(Val::B(false)),
            42 | 5 => V::S(self.g.input(Input::Lane(LaneInput::Vertex))),
            43 | 6 => V::S(self.g.input(Input::Lane(LaneInput::Instance))),
            _ => return no(format!("built-in {kind}")),
        })
    }

    // ---- instructions ----
    fn instr(&mut self, i: &Ins, st: &mut St) -> R<()> {
        let w = &i.w;
        let out = |st: &mut St, v: V| { st.vals.insert(w[1], v); Ok(()) };
        // Component-wise operation over scalars or vectors.
        macro_rules! map { ($n:expr, |$g:ident, $a:ident| $e:expr) => {{
            let ops: Vec<Vec<Val>> = (0..$n).map(|k| self.comps(st, w[2 + k])).collect::<R<_>>()?;
            let mut r = vec![];
            for c in 0..ops[0].len() { let $a: Vec<Val> = ops.iter().map(|o| if o.len() == 1 { o[0] } else { o[c] }).collect(); let $g = &mut self.g; r.push($e); }
            let v = self.pack(w[0], r)?;
            out(st, v)
        }} }
        let ptr = |x: &Self, st: &St, id: u32| -> R<Ptr> { match x.val(st, id)? { V::P(p) => Ok((*p).clone()), _ => no("ambiguous or missing pointer") } };
        match i.op {
            0 | 5 | 6 | 8 | 225 | 317 => Ok(()),
            1 => { let v = self.zero(w[0]).unwrap_or(V::Undef); out(st, v) }
            59 => {
                let Type::Ptr(t) = *self.ty(w[0])? else { return no("variable type") };
                let v = match w.get(3) { Some(c) => self.val(st, *c)?, None => self.zero(t)? };
                st.vals.insert(w[1] | 1 << 31, v);
                out(st, V::P(Rc::new(Ptr::Local { var: w[1], path: vec![] })))
            }
            61 => { let p = ptr(self, st, w[2])?; let v = self.load(st, &p)?; out(st, v) }
            62 => { let p = ptr(self, st, w[0])?; let v = self.val(st, w[1])?; self.store(st, &p, &v) }
            63 => { let (d, s) = (ptr(self, st, w[0])?, ptr(self, st, w[1])?); let v = self.load(st, &s)?; self.store(st, &d, &v) }
            65 | 66 => { let p = ptr(self, st, w[2])?; let idx = w[3..].iter().map(|x| self.s(st, *x)).collect::<R<Vec<_>>>()?; let q = self.chain(p, &idx)?; out(st, V::P(Rc::new(q))) }
            68 => {
                let Ptr::Buf { ty, .. } = ptr(self, st, w[2])? else { return no("array length") };
                let p = self.chain(ptr(self, st, w[2])?, &[Val::I(w[3] as i32)])?;
                let _ = ty;
                let Ptr::Buf { off: Val::I(o), ty: at, .. } = &p else { return no("array length") };
                let stride = self.words(self.m.decos.get(at).map_or(4, |d| d.array_stride))?;
                let n = (self.env.words)(Self::buf_id(&p)).unwrap_or(0) as i32;
                out(st, V::S(Val::I((n - o).max(0) / stride)))
            }
            57 => {
                let callee = &self.m.funcs[&w[2]];
                for (p, a) in callee.params.iter().zip(&w[3..]) { let v = self.val(st, *a)?; st.vals.insert(*p, v); }
                let r = self.call(w[2], st.clone())?;
                *st = r;
                if let Some(v) = st.vals.remove(&RET) { st.vals.insert(w[1], v); }
                Ok(())
            }
            77 => { let v = self.val(st, w[2])?; let k = self.s(st, w[3])?; let r = self.dynamic_get(&v, &[k])?; out(st, r) }
            78 => { let v = self.val(st, w[2])?; let x = self.val(st, w[3])?; let k = self.s(st, w[4])?; let r = self.dynamic_set(&v, &[k], &x)?; out(st, r) }
            79 => {
                let mut a = self.comps(st, w[2])?; a.extend(self.comps(st, w[3])?);
                let r = w[4..].iter().map(|k| a.get(*k as usize).copied().unwrap_or(a[0])).collect(); let v = self.pack(w[0], r)?; out(st, v)
            }
            80 => {
                let v = if let Type::Vec(..) = self.ty(w[0])? { let mut c = vec![]; for x in &w[2..] { c.extend(self.comps(st, *x)?) } self.pack(w[0], c)? }
                else { V::C(Rc::new(w[2..].iter().map(|x| self.val(st, *x)).collect::<R<_>>()?)) };
                out(st, v)
            }
            81 => { let v = self.val(st, w[2])?; let p: Vec<Val> = w[3..].iter().map(|k| Val::I(*k as i32)).collect(); let r = self.dynamic_get(&v, &p)?; out(st, r) }
            82 => { let x = self.val(st, w[2])?; let v = self.val(st, w[3])?; let p: Vec<Val> = w[4..].iter().map(|k| Val::I(*k as i32)).collect(); let r = self.dynamic_set(&v, &p, &x)?; out(st, r) }
            83 | 400 => { let v = self.val(st, w[2])?; out(st, v) }
            84 => { let V::C(cols) = self.val(st, w[2])? else { return no("transpose") }; let n = if let V::C(c) = &cols[0] { c.len() } else { return no("transpose") };
                let r = (0..n).map(|r| V::C(Rc::new(cols.iter().map(|c| if let V::C(c) = c { c[r].clone() } else { V::Undef }).collect()))).collect(); out(st, V::C(Rc::new(r))) }

            // fp16 tops out at 65504, so float -> uint never leaves the i32 range.
            109 | 110 => map!(1, |g, a| g.to_i(a[0])),
            111 => map!(1, |g, a| g.to_f(a[0])),
            112 => map!(1, |g, a| if let Val::I(x) = a[0] { Val::f(x as u32 as f32) } else { let f = g.to_f(a[0]); let n = g.ilt(a[0], Val::I(0)); g.select(n, Val::f(65504.0), f) }),
            113 | 114 | 115 => { let v = self.val(st, w[2])?; out(st, v) }
            124 => {
                let want = match self.ty(w[0])? { Type::Vec(e, _) => *e, _ => w[0] };
                let want = match self.ty(want)? { Type::Float => Ty::F, Type::Int => Ty::I, _ => return no("bitcast type") };
                let v = self.comps(st, w[2])?;
                let r = v.into_iter().map(|x| match x { _ if x.ty() == want => Ok(x), Val::I(b) => Ok(Val::F(b as u32)), Val::F(b) => Ok(Val::I(b as i32)), _ => no("bitcast between float and int (the NPU has no fp32 bit representation)") }).collect::<R<_>>()?;
                let v = self.pack(w[0], r)?; out(st, v)
            }
            126 => map!(1, |g, a| g.neg(a[0])),
            127 => map!(1, |g, a| g.fbin("Multiply", a[0], Val::f(-1.0))),
            128 => map!(2, |g, a| g.add(a[0], a[1])),
            129 => map!(2, |g, a| g.fbin("Add", a[0], a[1])),
            130 => map!(2, |g, a| g.sub(a[0], a[1])),
            131 => map!(2, |g, a| g.fbin("Subtract", a[0], a[1])),
            132 => map!(2, |g, a| g.mul(a[0], a[1])),
            133 | 142 => map!(2, |g, a| g.fbin("Multiply", a[0], a[1])),
            134 => map!(2, |g, a| g.udiv(a[0], a[1])),
            135 => map!(2, |g, a| g.sdiv(a[0], a[1])),
            136 => map!(2, |g, a| g.fbin("Divide", a[0], a[1])),
            137 => map!(2, |g, a| g.umod(a[0], a[1])),
            138 => map!(2, |g, a| g.srem(a[0], a[1])),
            139 => map!(2, |g, a| g.smod(a[0], a[1])),
            140 | 141 => { let floor = i.op == 141; map!(2, |g, a| { let q = g.fbin("Divide", a[0], a[1]); let q = if floor { g.layer("Floor", &[q], Ty::F) } else { trunc(g, q) }; let p = g.fbin("Multiply", q, a[1]); g.fbin("Subtract", a[0], p) }) }
            143 => { let V::C(c) = self.val(st, w[2])? else { return no("matrix") }; let s = self.s(st, w[3])?; let mut r = vec![];
                for col in c.iter() { let V::C(col) = col else { return no("matrix") }; r.push(V::C(Rc::new(col.iter().map(|x| if let V::S(x) = x { V::S(self.g.fbin("Multiply", *x, s)) } else { V::Undef }).collect()))) } out(st, V::C(Rc::new(r))) }
            144 => { let v = self.comps(st, w[2])?; let m = self.matrix(st, w[3])?; let mt: Vec<Vec<Val>> = (0..m[0].len()).map(|r| m.iter().map(|c| c[r]).collect()).collect(); let r = self.mat_vec(&mt, &v); let v = self.pack(w[0], r)?; out(st, v) }
            145 => { let m = self.matrix(st, w[2])?; let v = self.comps(st, w[3])?; let r = self.mat_vec(&m, &v); let v = self.pack(w[0], r)?; out(st, v) }
            146 => { let (a, b) = (self.matrix(st, w[2])?, self.matrix(st, w[3])?); let r = b.iter().map(|c| V::C(Rc::new(self.mat_vec(&a, c).into_iter().map(V::S).collect()))).collect(); out(st, V::C(Rc::new(r))) }
            148 => { let (a, b) = (self.comps(st, w[2])?, self.comps(st, w[3])?); let r = self.dot(&a, &b); out(st, V::S(r)) }
            149..=152 => {
                let (a, b) = (self.s(st, w[2]), self.s(st, w[3])); let (Ok(a), Ok(b)) = (a, b) else { return no("vector extended arithmetic") };
                let g = &mut self.g;
                let (lo, hi) = match i.op {
                    149 => { let s = g.add(a, b); let c = g.ult(s, a); (s, g.select(c, Val::I(1), Val::I(0))) }
                    150 => { let s = g.sub(a, b); let c = g.ult(a, b); (s, g.select(c, Val::I(1), Val::I(0))) }
                    151 => (g.mul(a, b), g.umulhi(a, b)),
                    _ => (g.mul(a, b), g.smulhi(a, b)),
                };
                out(st, V::C(Rc::new(vec![V::S(lo), V::S(hi)])))
            }
            154 | 155 => { let c = self.comps(st, w[2])?; let r = c[1..].iter().fold(c[0], |a, b| if i.op == 154 { self.g.bor(a, *b) } else { self.g.band(a, *b) }); out(st, V::S(r)) }
            156 => map!(1, |g, a| g.fcmp("NotEqual", a[0], a[0])),
            157 => map!(1, |g, a| { let x = g.layer("Abs", &[a[0]], Ty::F); g.fcmp("Equal", x, Val::f(f32::INFINITY)) }),
            164 => map!(2, |g, a| g.beq(a[0], a[1])),
            165 => map!(2, |g, a| { let e = g.beq(a[0], a[1]); g.bnot(e) }),
            166 => map!(2, |g, a| g.bor(a[0], a[1])),
            167 => map!(2, |g, a| g.band(a[0], a[1])),
            168 => map!(1, |g, a| g.bnot(a[0])),
            169 => {
                let c = self.comps(st, w[2])?; let (a, b) = (self.val(st, w[3])?, self.val(st, w[4])?);
                let v = match (&a, &b) {
                    (V::C(x), V::C(y)) if c.len() > 1 => V::C(Rc::new((0..x.len()).map(|k| self.blend(c[k], &x[k], &y[k])).collect::<R<_>>()?)),
                    _ => self.blend(c[0], &a, &b)?,
                };
                out(st, v)
            }
            170 => map!(2, |g, a| g.ieq(a[0], a[1])),
            171 => map!(2, |g, a| g.ine(a[0], a[1])),
            172 => map!(2, |g, a| g.ult(a[1], a[0])),
            173 => map!(2, |g, a| g.ilt(a[1], a[0])),
            174 => map!(2, |g, a| g.uge(a[0], a[1])),
            175 => map!(2, |g, a| g.ige(a[0], a[1])),
            176 => map!(2, |g, a| g.ult(a[0], a[1])),
            177 => map!(2, |g, a| g.ilt(a[0], a[1])),
            178 => map!(2, |g, a| g.ule(a[0], a[1])),
            179 => map!(2, |g, a| g.ile(a[0], a[1])),
            // Ordered comparisons; the unordered twins (odd opcodes) are the negated inverse.
            180 | 181 => map!(2, |g, a| g.fcmp("Equal", a[0], a[1])),
            182 | 183 => map!(2, |g, a| g.fcmp("NotEqual", a[0], a[1])),
            184 => map!(2, |g, a| g.fcmp("Less", a[0], a[1])),
            186 => map!(2, |g, a| g.fcmp("Greater", a[0], a[1])),
            188 => map!(2, |g, a| g.fcmp("LessEqual", a[0], a[1])),
            190 => map!(2, |g, a| g.fcmp("GreaterEqual", a[0], a[1])),
            185 => map!(2, |g, a| { let c = g.fcmp("GreaterEqual", a[0], a[1]); g.bnot(c) }),
            187 => map!(2, |g, a| { let c = g.fcmp("LessEqual", a[0], a[1]); g.bnot(c) }),
            189 => map!(2, |g, a| { let c = g.fcmp("Greater", a[0], a[1]); g.bnot(c) }),
            191 => map!(2, |g, a| { let c = g.fcmp("Less", a[0], a[1]); g.bnot(c) }),
            194 => map!(2, |g, a| g.lshr(a[0], a[1])),
            195 => map!(2, |g, a| g.ashr(a[0], a[1])),
            196 => map!(2, |g, a| g.shl(a[0], a[1])),
            197 => map!(2, |g, a| g.or(a[0], a[1])),
            198 => map!(2, |g, a| g.xor(a[0], a[1])),
            199 => map!(2, |g, a| g.and(a[0], a[1])),
            200 => map!(1, |g, a| g.not(a[0])),
            205 => map!(1, |g, a| popcount(g, a[0])),
            224 => { self.visible = self.stores.len(); Ok(()) }
            86 => { let (a, b) = (self.val(st, w[2])?, self.val(st, w[3])?); let (V::Img { image, ty, .. }, V::Img { sampler, .. }) = (a, b) else { return no("sampled image") }; out(st, V::Img { image, sampler, ty }) }
            87 | 88 => { let v = self.sample(w, st, false)?; out(st, v) }
            91 | 92 => { let v = self.sample(w, st, true)?; out(st, v) }
            95 => {
                let V::Img { image, .. } = self.val(st, w[2])? else { return no("image fetch") };
                let (id, info) = self.image_info(image)?;
                let c = self.comps(st, w[3])?;
                let lod = if w.get(4).is_some_and(|o| o & 2 != 0) { self.s(st, w[5])? } else { Val::I(0) };
                let l = self.level(&info, lod);
                let (x, y) = (self.wrap(Wrap::Clamp, c[0], l[1]).0, self.wrap(Wrap::Clamp, c[1], l[2]).0);
                let layer = c.get(2).copied().unwrap_or(Val::I(0));
                let layer = self.g.imax(layer, Val::I(0));
                let layer = self.g.imin(layer, Val::I(info.layers as i32 - 1));
                let v = self.texel(id, &info, l, x, y, layer);
                out(st, V::C(Rc::new(v.into_iter().map(V::S).collect())))
            }
            100 => { let V::Img { image, ty, .. } = self.val(st, w[2])? else { return no("image") }; out(st, V::Img { image, sampler: None, ty }) }
            103 | 104 => {
                let V::Img { image, .. } = self.val(st, w[2])? else { return no("image size") };
                let (_, info) = self.image_info(image)?;
                let lod = if i.op == 103 { self.s(st, w[3])? } else { Val::I(0) };
                let l = self.level(&info, lod);
                let n = match self.ty(w[0])? { Type::Vec(_, n) => *n as usize, _ => 1 };
                let v = self.pack(w[0], [l[1], l[2], Val::I(info.layers as i32)][..n].to_vec())?;
                out(st, v)
            }
            106 => { let V::Img { image, .. } = self.val(st, w[2])? else { return no("image levels") }; let n = self.image_info(image)?.1.levels.len(); out(st, V::S(Val::I(n as i32))) }
            207..=215 => {
                let a = self.comps(st, w[2])?;
                let r = a.into_iter().map(|v| match (i.op - 207) % 3 {
                    2 => { let (x, y) = (self.diff(v, 0, 0), self.diff(v, 1, 0)); let (x, y) = (self.g.layer("Abs", &[x], Ty::F), self.g.layer("Abs", &[y], Ty::F)); self.g.fbin("Add", x, y) }
                    axis => self.diff(v, axis as u8, 0),
                }).collect();
                let v = self.pack(w[0], r)?; out(st, v)
            }
            227 => { let p = ptr(self, st, w[2])?; let v = self.load(st, &p)?; out(st, v) }
            228 => { let p = ptr(self, st, w[0])?; let v = self.val(st, w[3])?; self.store(st, &p, &v) }
            229 | 230 | 232..=242 => {
                let p = ptr(self, st, w[2])?;
                let want = self.used.contains(&w[1]);
                let (mut kind, mut cmp) = (StoreKind::Set, None);
                let val = match i.op {
                    230 => { cmp = Some(self.s(st, w[7])?); self.s(st, w[6])? }
                    232 => { kind = StoreKind::Add; Val::I(1) }
                    233 => { kind = StoreKind::Add; Val::I(-1) }
                    _ => {
                        kind = match i.op {
                            229 => StoreKind::Set, 234 | 235 => StoreKind::Add, 236 => StoreKind::SMin, 237 => StoreKind::UMin,
                            238 => StoreKind::SMax, 239 => StoreKind::UMax, 240 => StoreKind::And, 241 => StoreKind::Or, _ => StoreKind::Xor,
                        };
                        let v = self.s(st, w[5])?;
                        if i.op == 235 { self.g.neg(v) } else { v }
                    }
                };
                if val.ty() != Ty::I { return no("float atomics") }
                let old = self.atomic(st, &p, kind, val, cmp, want)?;
                out(st, V::S(old))
            }
            12 if w[2] == self.m.glsl => self.glsl(w, st),
            12 => Ok(()),
            o => no(format!("SPIR-V opcode {o}")),
        }
    }
    fn matrix(&self, st: &St, id: u32) -> R<Vec<Vec<Val>>> {
        let V::C(c) = self.val(st, id)? else { return no("matrix expected") };
        c.iter().map(|c| if let V::C(c) = c { c.iter().map(|v| if let V::S(v) = v { Ok(*v) } else { no("matrix expected") }).collect() } else { no("matrix expected") }).collect()
    }
    fn dot(&mut self, a: &[Val], b: &[Val]) -> Val {
        let mut acc = self.g.fbin("Multiply", a[0], b[0]);
        for k in 1..a.len() { let p = self.g.fbin("Multiply", a[k], b[k]); acc = self.g.fbin("Add", acc, p) }
        acc
    }
    fn mat_vec(&mut self, m: &[Vec<Val>], v: &[Val]) -> Vec<Val> { self.g.mat_vec(m, v) }

    fn glsl(&mut self, w: &[u32], st: &mut St) -> R<()> {
        let op = w[3];
        let a: Vec<Vec<Val>> = w[4..].iter().map(|x| self.comps(st, *x)).collect::<R<_>>()?;
        match op {
            66 | 67 | 69 => {
                let d: Vec<Val> = if op == 67 { a[0].iter().zip(&a[1]).map(|(x, y)| self.g.fbin("Subtract", *x, *y)).collect() } else { a[0].clone() };
                // A positive factor common to all components does not change the direction.
                let parts: Vec<_> = d.iter().map(|x| self.g.unscale(*x)).collect();
                let d = if op == 69 && parts.iter().all(|p| p.1 == parts[0].1) { parts.iter().map(|p| p.0).collect() } else { d };
                // Scale by the largest component first: squares leave the fp16 range very easily.
                let mut big = self.g.layer("Abs", &[d[0]], Ty::F);
                for x in &d[1..] { let a = self.g.layer("Abs", &[*x], Ty::F); big = self.g.fbin("Maximum", big, a) }
                let big = self.g.fbin("Maximum", big, Val::f(6e-8));
                let d: Vec<Val> = d.iter().map(|x| self.g.fbin("Divide", *x, big)).collect();
                let s = self.dot(&d, &d);
                let len = self.g.layer("Sqrt", &[s], Ty::F);
                let v = if op == 69 { let inv = self.g.fbin("Divide", Val::f(1.0), len); let r = d.iter().map(|x| self.g.fbin("Multiply", *x, inv)).collect(); self.pack(w[0], r)? } else { V::S(self.g.fbin("Multiply", len, big)) };
                st.vals.insert(w[1], v);
                return Ok(());
            }
            68 => {
                let mut r = vec![];
                for (i, j) in [(1, 2), (2, 0), (0, 1)] { let x = self.g.fbin("Multiply", a[0][i], a[1][j]); let y = self.g.fbin("Multiply", a[0][j], a[1][i]); r.push(self.g.fbin("Subtract", x, y)) }
                let v = self.pack(w[0], r)?; st.vals.insert(w[1], v); return Ok(());
            }
            // Packed normalised vectors. Half and double packs would need float bit access.
            54..=57 => {
                let (signed, bits) = (op % 2 == 0, if op < 56 { 8 } else { 16 });
                let mut acc = Val::I(0);
                for (k, x) in a[0].iter().enumerate() {
                    let x = self.g.fbin("Maximum", *x, Val::f(if signed { -1.0 } else { 0.0 }));
                    let x = self.g.fbin("Minimum", x, Val::f(1.0));
                    // Wide values do not fit the NPU's fp16, so scale the last bits up as integers.
                    let steps = (1i32 << (bits - signed as i32)) - 1;
                    let v = if bits == 8 { let x = self.g.fbin("Multiply", x, Val::f(steps as f32)); let x = self.g.layer("RoundEven", &[x], Ty::F); self.g.to_i(x) } else {
                        let x = self.g.fbin("Multiply", x, Val::f(2048.0)); let x = self.g.layer("RoundEven", &[x], Ty::F); let i = self.g.to_i(x);
                        let i = self.g.shl(i, Val::I(if signed { 4 } else { 5 })); self.g.imin(i, Val::I(steps))
                    };
                    let v = self.g.and(v, Val::I(((1i64 << bits) - 1) as i32));
                    let v = self.g.shl(v, Val::I(k as i32 * bits));
                    acc = self.g.or(acc, v);
                }
                st.vals.insert(w[1], V::S(acc));
                return Ok(());
            }
            60 | 61 | 63 | 64 => {
                let (signed, bits) = (matches!(op, 60 | 63), if op < 63 { 16 } else { 8 });
                let mut r = vec![];
                for k in 0..32 / bits {
                    let v = self.g.shl(a[0][0], Val::I(32 - bits * (k + 1)));
                    // Keep 12 bits of the wide formats: all that fp16 can hold.
                    let keep = bits.min(12);
                    let v = if signed { self.g.ashr(v, Val::I(32 - keep)) } else { self.g.lshr(v, Val::I(32 - keep)) };
                    let v = self.g.to_f(v);
                    let max = ((1u32 << (bits - signed as i32)) - 1) as f32 / (1u32 << (bits - keep)) as f32;
                    let v = self.g.fbin("Multiply", v, Val::f(1.0 / max));
                    r.push(if signed { self.g.fbin("Maximum", v, Val::f(-1.0)) } else { v });
                }
                let v = self.pack(w[0], r)?; st.vals.insert(w[1], v); return Ok(());
            }
            _ => {}
        }
        let mut r = vec![];
        for c in 0..a[0].len() {
            let x: Vec<Val> = a.iter().map(|o| if o.len() == 1 { o[0] } else { o[c] }).collect();
            let g = &mut self.g;
            let one = |g: &mut Graph, n: &'static str| g.layer(n, &[x[0]], Ty::F);
            r.push(match op {
                1 | 2 => one(g, "RoundEven"),
                3 => trunc(g, x[0]),
                4 => one(g, "Abs"), 5 => g.iabs(x[0]), 6 => one(g, "Sign"),
                7 => { let p = g.imin(x[0], Val::I(1)); g.imax(p, Val::I(-1)) }
                8 => one(g, "Floor"), 9 => one(g, "Ceiling"),
                10 => { let f = one(g, "Floor"); g.fbin("Subtract", x[0], f) }
                11 => g.fbin("Multiply", x[0], Val::f(std::f32::consts::PI / 180.0)),
                12 => g.fbin("Multiply", x[0], Val::f(180.0 / std::f32::consts::PI)),
                13 => one(g, "Sin"), 14 => one(g, "Cos"),
                // The NPU's own Tan is wildly off near the poles.
                15 => { let (s, c) = (one(g, "Sin"), one(g, "Cos")); g.fbin("Divide", s, c) }
                16 => one(g, "Asin"), 17 => one(g, "Acos"), 18 => one(g, "Atan"),
                19 => one(g, "Sinh"), 20 => one(g, "Cosh"), 21 => one(g, "Tanh"),
                26 => g.fbin("Power", x[0], x[1]),
                27 => one(g, "Exp"), 28 => one(g, "Log"),
                29 => { let l = g.fbin("Multiply", x[0], Val::f(std::f32::consts::LN_2)); g.layer("Exp", &[l], Ty::F) }
                30 => { let l = one(g, "Log"); g.fbin("Multiply", l, Val::f(std::f32::consts::LOG2_E)) }
                31 => one(g, "Sqrt"),
                32 => { let s = one(g, "Sqrt"); g.fbin("Divide", Val::f(1.0), s) }
                37 | 79 => g.fbin("Minimum", x[0], x[1]),
                40 | 80 => g.fbin("Maximum", x[0], x[1]),
                38 => { let c = g.ult(x[0], x[1]); g.select(c, x[0], x[1]) }
                39 => g.imin(x[0], x[1]),
                41 => { let c = g.ult(x[0], x[1]); g.select(c, x[1], x[0]) }
                42 => g.imax(x[0], x[1]),
                43 | 81 => { let m = g.fbin("Maximum", x[0], x[1]); g.fbin("Minimum", m, x[2]) }
                44 => { let c = g.ult(x[0], x[1]); let m = g.select(c, x[1], x[0]); let c = g.ult(m, x[2]); g.select(c, m, x[2]) }
                45 => { let m = g.imax(x[0], x[1]); g.imin(m, x[2]) }
                46 => { let d = g.fbin("Subtract", x[1], x[0]); let p = g.fbin("Multiply", d, x[2]); g.fbin("Add", x[0], p) }
                48 => { let c = g.fcmp("Less", x[1], x[0]); g.select(c, Val::f(0.0), Val::f(1.0)) }
                49 => {
                    let n = g.fbin("Subtract", x[2], x[0]); let d = g.fbin("Subtract", x[1], x[0]); let t = g.fbin("Divide", n, d);
                    let t = g.fbin("Maximum", t, Val::f(0.0)); let t = g.fbin("Minimum", t, Val::f(1.0));
                    let t2 = g.fbin("Multiply", t, t); let k = g.fbin("Multiply", t, Val::f(-2.0)); let k = g.fbin("Add", k, Val::f(3.0)); g.fbin("Multiply", t2, k)
                }
                50 => { let p = g.fbin("Multiply", x[0], x[1]); g.fbin("Add", p, x[2]) }
                _ => return no(format!("GLSL.std.450 instruction {op}")),
            });
        }
        let v = self.pack(w[0], r)?;
        st.vals.insert(w[1], v);
        Ok(())
    }
}

fn trunc(g: &mut Graph, x: Val) -> Val {
    let (f, c) = (g.layer("Floor", &[x], Ty::F), g.layer("Ceiling", &[x], Ty::F));
    let n = g.fcmp("Less", x, Val::f(0.0));
    g.select(n, c, f)
}
fn popcount(g: &mut Graph, x: Val) -> Val {
    let a = g.lshr(x, Val::I(1)); let a = g.and(a, Val::I(0x5555_5555)); let x = g.sub(x, a);
    let a = g.and(x, Val::I(0x3333_3333)); let b = g.lshr(x, Val::I(2)); let b = g.and(b, Val::I(0x3333_3333)); let x = g.add(a, b);
    let a = g.lshr(x, Val::I(4)); let x = g.add(x, a); let x = g.and(x, Val::I(0x0f0f_0f0f));
    let x = g.mul(x, Val::I(0x0101_0101)); g.lshr(x, Val::I(24))
}
