//! Turns ordinary scalar code into a neural network.
//!
//! `S` is a scalar expression. Sums and products with constants stay symbolic (a linear form);
//! everything else becomes a node. `Graph::net` schedules the nodes into levels, and each level is
//! a constant 1x1 convolution (all the linear forms at once) followed by one nonlinearity, which is
//! what the NPU is built for. The same code can run once (game logic), once per row of the world
//! (geometry) or once per pixel (shading), depending on the shape of the input tensor.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::ops::{Add, Mul, Neg, Sub};

// ---- Scalar expressions ----

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind { Relu, Clamp, Mul, Sin, Floor, Recip }
/// A linear form: constant plus weighted nodes. Node ids below `INPUTS` are input channels.
#[derive(Clone, Default)]
struct Lin { c: f32, t: Vec<(u32, f32)> }
struct Node { kind: Kind, args: Vec<S>, level: usize }
const INPUTS: u32 = 1 << 16;
pub const BLOCK: usize = 16;
const MOST: usize = 2048;

#[derive(Clone, Copy)]
pub struct S(u32);
#[derive(Default)]
struct Arena { lins: Vec<Lin>, nodes: Vec<Node>, positive: bool }
thread_local!(static ARENA: RefCell<Arena> = RefCell::default());

fn lin(l: Lin) -> S { ARENA.with_borrow_mut(|a| { a.lins.push(l); S(a.lins.len() as u32 - 1) }) }
fn get(s: S) -> Lin { ARENA.with_borrow(|a| a.lins[s.0 as usize].clone()) }
fn node(kind: Kind, args: Vec<S>) -> S {
    let id = ARENA.with_borrow_mut(|a| {
        let level = args.iter().flat_map(|s| &a.lins[s.0 as usize].t).map(|(n, _)| if *n < INPUTS { 0 } else { a.nodes[(n - INPUTS) as usize].level }).max().unwrap_or(0) + 1;
        a.nodes.push(Node { kind, args, level });
        a.nodes.len() as u32 - 1
    });
    lin(Lin { c: 0.0, t: vec![(INPUTS + id, 1.0)] })
}
/// a + b * k
fn axpy(a: S, b: S, k: f32) -> S {
    let (a, b) = (get(a), get(b));
    let mut m: BTreeMap<u32, f32> = a.t.into_iter().collect();
    for (n, w) in b.t { *m.entry(n).or_default() += w * k }
    lin(Lin { c: a.c + b.c * k, t: m.into_iter().filter(|(_, w)| *w != 0.0).collect() })
}
pub fn k(c: f32) -> S { lin(Lin { c, t: vec![] }) }
fn input(i: usize) -> S { lin(Lin { c: 0.0, t: vec![(i as u32, 1.0)] }) }
impl Add for S { type Output = S; fn add(self, o: S) -> S { axpy(self, o, 1.0) } }
impl Sub for S { type Output = S; fn sub(self, o: S) -> S { axpy(self, o, -1.0) } }
impl Add<f32> for S { type Output = S; fn add(self, o: f32) -> S { axpy(self, k(o), 1.0) } }
impl Sub<f32> for S { type Output = S; fn sub(self, o: f32) -> S { axpy(self, k(o), -1.0) } }
impl Mul<f32> for S { type Output = S; fn mul(self, o: f32) -> S { axpy(k(0.0), self, o) } }
impl Neg for S { type Output = S; fn neg(self) -> S { self * -1.0 } }
impl Mul for S {
    type Output = S;
    fn mul(self, o: S) -> S {
        let (a, b) = (get(self), get(o));
        if a.t.is_empty() { o * a.c } else if b.t.is_empty() { self * b.c } else { node(Kind::Mul, vec![self, o]) }
    }
}
impl S {
    pub fn relu(self) -> S {
        // Nothing to do for a value that is already known to be positive.
        let same = ARENA.with_borrow(|a| { let l = &a.lins[self.0 as usize]; matches!(l.t[..], [(n, 1.0)] if l.c == 0.0 && if n < INPUTS { a.positive } else { a.nodes[(n - INPUTS) as usize].kind == Kind::Relu }) });
        if same { self } else { node(Kind::Relu, vec![self]) }
    }
    /// Clamps to 0..1.
    pub fn sat(self) -> S { node(Kind::Clamp, vec![self]) }
    pub fn sin(self) -> S { node(Kind::Sin, vec![self]) }
    #[allow(dead_code)]
    pub fn cos(self) -> S { (self + std::f32::consts::FRAC_PI_2).sin() }
    pub fn floor(self) -> S { node(Kind::Floor, vec![self]) }
    pub fn recip(self) -> S { node(Kind::Recip, vec![self]) }
    pub fn max(self, o: S) -> S { self + (o - self).relu() }
    /// The same as `max` when both are at least 0, but needs nothing older than the last level.
    pub fn maxp(self, o: S) -> S { self.relu() + (o - self).relu() }
    pub fn abs(self) -> S { self.relu() + (-self).relu() }
    /// 1 if positive, else 0.
    pub fn pos(self) -> S { (self * 2000.0).sat() }
    /// `self` is 0 or 1: picks `a` when 1, `b` when 0.
    pub fn pick(self, a: S, b: S) -> S { b + self * (a - b) }
}
pub fn sum(x: impl IntoIterator<Item = S>) -> S { x.into_iter().fold(k(0.0), |a, b| a + b) }

// ---- Tensor graph ----

#[derive(Clone, Copy, PartialEq)]
pub enum Ty { F16, I32, I64, U8 }
impl Ty { fn names(self) -> (&'static str, &'static str) { match self { Ty::F16 => ("FP16", "f16"), Ty::I32 => ("I32", "i32"), Ty::I64 => ("I64", "i64"), Ty::U8 => ("U8", "u8") } } }
/// A tensor in the graph.
#[derive(Clone, Copy)]
pub struct T(usize);
#[derive(Default)]
pub struct Graph { layers: String, edges: String, pub weights: Vec<u8>, info: Vec<(Ty, Vec<usize>, usize)> }

pub fn half(x: f32) -> u16 { unsafe { use std::arch::x86_64::*; _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 } }

impl Graph {
    pub fn shape(&self, t: T) -> &[usize] { &self.info[t.0].1 }
    fn layer(&mut self, op: &str, version: u32, attrs: &str, ins: &[T], out: Option<(Ty, Vec<usize>)>) -> T {
        let id = self.info.len();
        let ports = |ty: Ty, s: &[usize], i: usize| format!(r#"<port id="{i}" precision="{}">{}</port>"#, ty.names().0, s.iter().map(|d| format!("<dim>{d}</dim>")).collect::<String>());
        let _ = write!(self.layers, r#"<layer id="{id}" name="n{id}" type="{op}" version="opset{version}"><data {attrs}/>"#);
        if !ins.is_empty() {
            self.layers.push_str("<input>");
            for (i, t) in ins.iter().enumerate() {
                let (ty, s, port) = &self.info[t.0];
                self.layers.push_str(&ports(*ty, s, i));
                let _ = write!(self.edges, r#"<edge from-layer="{}" from-port="{port}" to-layer="{id}" to-port="{i}"/>"#, t.0);
            }
            self.layers.push_str("</input>");
        }
        let (ty, s) = out.clone().unwrap_or((Ty::F16, vec![]));
        if out.is_some() { let _ = write!(self.layers, "<output>{}</output>", ports(ty, &s, ins.len())); }
        self.layers.push_str("</layer>");
        self.info.push((ty, s, ins.len()));
        T(id)
    }
    pub fn xml(&self) -> String { format!(r#"<?xml version="1.0"?><net name="glider" version="11"><layers>{}</layers><edges>{}</edges></net>"#, self.layers, self.edges) }
    fn raw(&mut self, ty: Ty, shape: &[usize], bytes: &[u8]) -> T {
        while self.weights.len() % 64 != 0 { self.weights.push(0) }
        let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let attrs = format!(r#"element_type="{}" shape="{dims}" offset="{}" size="{}""#, ty.names().1, self.weights.len(), bytes.len());
        self.weights.extend(bytes);
        self.layer("Const", 1, &attrs, &[], Some((ty, shape.to_vec())))
    }
    pub fn f16(&mut self, shape: &[usize], x: &[f32]) -> T {
        assert_eq!(shape.iter().product::<usize>(), x.len());
        assert!(x.iter().all(|x| x.abs() < 65504.0), "a constant is too big for fp16");
        self.raw(Ty::F16, shape, &x.iter().flat_map(|x| half(*x).to_le_bytes()).collect::<Vec<_>>())
    }
    pub fn i32(&mut self, shape: &[usize], x: &[i32]) -> T { self.raw(Ty::I32, shape, &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()) }
    fn i64(&mut self, x: &[usize]) -> T { self.raw(Ty::I64, &[x.len()], &x.iter().flat_map(|x| (*x as i64).to_le_bytes()).collect::<Vec<_>>()) }
    /// An image of constants: `f(channel, y, x)`.
    pub fn image(&mut self, c: usize, h: usize, w: usize, f: impl Fn(usize, usize, usize) -> f32) -> T {
        let x: Vec<f32> = (0..c * h * w).map(|i| f(i / (h * w), i / w % h, i % w)).collect();
        self.f16(&[1, c, h, w], &x)
    }
    pub fn param(&mut self, ty: Ty, shape: &[usize]) -> T {
        let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        self.layer("Parameter", 1, &format!(r#"element_type="{}" shape="{dims}""#, ty.names().1), &[], Some((ty, shape.to_vec())))
    }
    pub fn result(&mut self, t: T) { self.layer("Result", 1, "", &[t], None); }
    /// Elementwise op; `b` may broadcast to `a`.
    pub fn bin(&mut self, op: &str, a: T, b: T) -> T { let o = (self.info[a.0].0, self.shape(a).to_vec()); self.layer(op, 1, r#"auto_broadcast="numpy""#, &[a, b], Some(o)) }
    fn un(&mut self, op: &str, attrs: &str, a: T) -> T { let o = (self.info[a.0].0, self.shape(a).to_vec()); self.layer(op, 1, attrs, &[a], Some(o)) }
    pub fn relu(&mut self, a: T) -> T { self.un("ReLU", "", a) }
    pub fn clamp(&mut self, a: T, lo: f32, hi: f32) -> T { self.un("Clamp", &format!(r#"min="{lo}" max="{hi}""#), a) }
    pub fn convert(&mut self, a: T, ty: Ty) -> T { let s = self.shape(a).to_vec(); self.layer("Convert", 1, &format!(r#"destination_type="{}""#, ty.names().1), &[a], Some((ty, s))) }
    pub fn concat(&mut self, axis: usize, x: &[T]) -> T {
        if x.len() == 1 { return x[0] }
        let mut s = self.shape(x[0]).to_vec();
        s[axis] = x.iter().map(|t| self.shape(*t)[axis]).sum();
        let ty = self.info[x[0].0].0;
        self.layer("Concat", 1, &format!(r#"axis="{axis}""#), x, Some((ty, s)))
    }
    pub fn slice(&mut self, a: T, axis: usize, from: usize, len: usize) -> T {
        let mut s = self.shape(a).to_vec();
        if from == 0 && s[axis] == len { return a }
        s[axis] = len;
        let i = [from, from + len, 1, axis].map(|x| self.i64(&[x]));
        self.layer("Slice", 8, "", &[a, i[0], i[1], i[2], i[3]], Some((self.info[a.0].0, s)))
    }
    pub fn reshape(&mut self, a: T, s: &[usize]) -> T {
        assert_eq!(self.shape(a).iter().product::<usize>(), s.iter().product());
        let d = self.i64(s);
        self.layer("Reshape", 1, r#"special_zero="false""#, &[a, d], Some((self.info[a.0].0, s.to_vec())))
    }
    pub fn transpose(&mut self, a: T, p: &[usize]) -> T {
        let s = p.iter().map(|i| self.shape(a)[*i]).collect();
        let d = self.i64(p);
        self.layer("Transpose", 1, "", &[a, d], Some((self.info[a.0].0, s)))
    }
    /// Adds rows of zeros to a filter until its outputs fill whole blocks.
    pub fn pad(&mut self, filter: T) -> T {
        let mut s = self.shape(filter).to_vec();
        s[0] = s[0].next_multiple_of(BLOCK) - s[0];
        if s[0] == 0 { return filter }
        let z = self.f16(&s, &vec![0.0; s.iter().product()]);
        self.concat(0, &[filter, z])
    }
    /// Per-pixel matrix product: filter `[out, in, 1, 1]` times image `[1, in, h, w]`.
    pub fn conv(&mut self, x: T, filter: T) -> T {
        let mut s = self.shape(x).to_vec();
        assert_eq!(s[1], self.shape(filter)[1]);
        s[1] = self.shape(filter)[0];
        self.layer("Convolution", 1, r#"strides="1,1" dilations="1,1" pads_begin="0,0" pads_end="0,0" auto_pad="explicit""#, &[x, filter], Some((Ty::F16, s)))
    }

    /// Compiles scalar code. The channels of `x` are its arguments, its results are the channels of
    /// the returned tensor, and it runs independently at every position of `x`.
    pub fn net(&mut self, x: T, code: impl FnOnce(&[S]) -> Vec<S>) -> T {
        ARENA.with_borrow_mut(|a| *a = Arena::default());
        let channels = self.shape(x)[1];
        let ins: Vec<S> = (0..channels).map(input).collect();
        let outs = code(&ins);
        let Arena { lins, nodes, .. } = ARENA.take();
        // Drop unused nodes, then group the rest by level and kind.
        let mut live = vec![false; nodes.len()];
        let mut todo: Vec<S> = outs.clone();
        while let Some(s) = todo.pop() { for (n, _) in &lins[s.0 as usize].t { if *n >= INPUTS && !std::mem::replace(&mut live[(n - INPUTS) as usize], true) { todo.extend(&nodes[(n - INPUTS) as usize].args) } } }
        let mut groups: BTreeMap<(usize, Kind), Vec<usize>> = BTreeMap::new();
        for (i, n) in nodes.iter().enumerate().filter(|(i, _)| live[*i]) { groups.entry((n.level, n.kind)).or_default().push(i) }
        // Where each node lives: (tensor, channel).
        let mut at: BTreeMap<u32, (usize, usize)> = (0..channels).map(|i| (i as u32, (0, i))).collect();
        let mut tensors = vec![x];
        // The groups of a level share one input: the compiler takes minutes for hundreds of joints.
        let (mut level, mut from) = (0, None);
        let all: Vec<((usize, Kind), Vec<usize>)> = groups.into_iter().collect();
        for ((lv, kind), ids) in &all {
            if *lv != level {
                level = *lv;
                let reads: Vec<&Lin> = all.iter().filter(|g| g.0.0 == level).flat_map(|g| &g.1).flat_map(|n| &nodes[*n].args).map(|s| &lins[s.0 as usize]).collect();
                from = Some(self.join(&tensors, &at, &reads));
            }
            let mut args = vec![];
            for i in 0..nodes[ids[0]].args.len() {
                let l: Vec<&Lin> = ids.iter().map(|n| &lins[nodes[*n].args[i].0 as usize]).collect();
                args.push(self.linear(from.as_ref().unwrap(), &at, &l));
            }
            let t = match kind {
                Kind::Relu => self.relu(args[0]),
                Kind::Clamp => self.clamp(args[0], 0.0, 1.0),
                Kind::Mul => self.bin("Multiply", args[0], args[1]),
                Kind::Sin => self.un("Sin", "", args[0]),
                Kind::Floor => self.un("Floor", "", args[0]),
                Kind::Recip => { let one = self.f16(&[1, 1, 1, 1], &[1.0]); let o = self.shape(args[0]).to_vec(); self.layer("Divide", 1, r#"auto_broadcast="numpy" m_pythondiv="true""#, &[one, args[0]], Some((Ty::F16, o))) }
            };
            for (c, n) in ids.iter().enumerate() { at.insert(INPUTS + *n as u32, (tensors.len(), c)); }
            tensors.push(t);
        }
        let l: Vec<&Lin> = outs.iter().map(|s| &lins[s.0 as usize]).collect();
        let from = self.join(&tensors, &at, &l);
        self.linear(&from, &at, &l)
    }
    /// Like `net` at a single position, for results that come in parts. Many of them are zero or equal,
    /// so each different one is computed once and then handed out to where it belongs.
    pub fn net_parts(&mut self, x: T, code: impl FnOnce(&[S]) -> Vec<Vec<S>>) -> Vec<T> {
        let mut which: Vec<Vec<usize>> = vec![];
        let t = self.net(x, |i| {
            let (mut known, mut all) = (BTreeMap::new(), vec![]);
            for part in code(i) { which.push(part.into_iter().map(|s| {
                let l = get(s);
                let key = (l.c.to_bits(), l.t.iter().map(|(n, w)| (*n, w.to_bits())).collect::<Vec<_>>());
                *known.entry(key).or_insert_with(|| { all.push(s); all.len() - 1 })
            }).collect()) }
            all
        });
        let n = self.shape(t)[1];
        let t = self.reshape(t, &[n, 1]);
        which.iter().map(|w| self.pick(t, w)).collect()
    }
    /// Like `net`, for per-pixel code made only of `relu`. Every level reads nothing but the one before
    /// it: values needed later are carried along, which needs them, and any input read after the first
    /// level, to be positive. That
    /// keeps the whole chain in the NPU's own memory; `net` would spill megabytes at each level.
    pub fn chain(&mut self, x: T, code: impl FnOnce(&[S]) -> Vec<S>) -> T {
        ARENA.with_borrow_mut(|a| *a = Arena { positive: true, ..Arena::default() });
        let channels = self.shape(x)[1];
        let ins: Vec<S> = (0..channels).map(input).collect();
        let outs = code(&ins);
        let Arena { lins, nodes, .. } = ARENA.take();
        let terms = |s: &S| lins[s.0 as usize].t.iter().map(|t| t.0);
        // The last level that reads each value; the outputs are read after all of them.
        let levels = outs.iter().flat_map(terms).filter(|n| *n >= INPUTS).map(|n| nodes[(n - INPUTS) as usize].level).max().unwrap_or(0);
        let mut last: BTreeMap<u32, usize> = BTreeMap::new();
        let mut todo: Vec<(S, usize)> = outs.iter().map(|s| (*s, levels + 1)).collect();
        while let Some((s, by)) = todo.pop() { for n in terms(&s) {
            let new = !last.contains_key(&n);
            let l = last.entry(n).or_default();
            *l = by.max(*l);
            if new && n >= INPUTS { let n = &nodes[(n - INPUTS) as usize]; assert!(n.kind == Kind::Relu); todo.push((n.args[0], n.level)) }
        } }
        let mut x = x;
        let mut at: BTreeMap<u32, (usize, usize)> = (0..channels).map(|i| (i as u32, (0, i))).collect();
        for level in 1..=levels {
            let mut l = vec![];
            let mut next = BTreeMap::new();
            for (&n, &by) in &last {
                if n >= INPUTS && nodes[(n - INPUTS) as usize].level == level { next.insert(n, (0, l.len())); l.push(lins[nodes[(n - INPUTS) as usize].args[0].0 as usize].clone()) }
                else if by > level && at.contains_key(&n) { next.insert(n, (0, l.len())); l.push(Lin { c: 0.0, t: vec![(n, 1.0)] }) }
            }
            let from = (x, BTreeMap::from([(0, 0)]));
            x = self.linear(&from, &at, &l.iter().collect::<Vec<_>>());
            x = self.relu(x);
            at = next;
        }
        self.linear(&(x, BTreeMap::from([(0, 0)])), &at, &outs.iter().map(|s| &lins[s.0 as usize]).collect::<Vec<_>>())
    }
    /// Keeps some of the entries along the first axis.
    pub fn pick(&mut self, a: T, which: &[usize]) -> T {
        let mut s = self.shape(a).to_vec();
        s[0] = which.len();
        let (i, axis) = (self.i64(which), self.i64(&[0]));
        self.layer("Gather", 8, r#"batch_dims="0""#, &[a, i, axis], Some((self.info[a.0].0, s)))
    }
    /// Looks up rows of `table` `[n, c]`: `at` holds row numbers, one per pixel of an image.
    #[allow(dead_code)]
    pub fn lookup(&mut self, table: T, at: T) -> T {
        let (c, s) = (self.shape(table)[1], self.shape(at).to_vec());
        let i = self.convert(at, Ty::I32);
        let (n, axis) = (s[2] * s[3], self.i64(&[0]));
        let i = self.reshape(i, &[n]);
        let t = self.layer("Gather", 8, r#"batch_dims="0""#, &[table, i, axis], Some((self.info[table.0].0, vec![n, c])));
        let t = self.reshape(t, &[1, s[2], s[3], c]);
        self.transpose(t, &[0, 3, 1, 2])
    }
    /// Joins the tensors that some linear forms read, and tells where each of them starts.
    fn join(&mut self, tensors: &[T], at: &BTreeMap<u32, (usize, usize)>, l: &[&Lin]) -> (T, BTreeMap<usize, usize>) {
        // Whole tensors only: the NPU compiler gets some small slices of channels wrong.
        let mut offset: BTreeMap<usize, usize> = l.iter().flat_map(|l| &l.t).map(|(n, _)| (at[n].0, 0)).collect();
        if offset.is_empty() { offset.insert(0, 0); }
        let (mut width, mut parts) = (0, vec![]);
        for (t, o) in &mut offset { *o = width; width += self.shape(tensors[*t])[1]; parts.push(tensors[*t]) }
        (self.concat(1, &parts), offset)
    }
    fn linear(&mut self, (x, offset): &(T, BTreeMap<usize, usize>), at: &BTreeMap<u32, (usize, usize)>, l: &[&Lin]) -> T {
        let (x, width) = (*x, self.shape(*x)[1]);
        // The hardware works on blocks of 16 channels. For images any other width costs extra copies,
        // and joining small tensors of other widths can mix up their channels.
        let n = l.len().next_multiple_of(BLOCK);
        let mut w = vec![0.0; n * width];
        for (o, l) in l.iter().enumerate() { for (n, k) in &l.t { let (t, c) = at[n]; w[o * width + offset[&t] + c] = *k } }
        // The NPU also gets layers with several thousand outputs wrong, so those are done in portions.
        let parts: Vec<T> = w.chunks(MOST * width).map(|w| { let w = self.f16(&[w.len() / width, width, 1, 1], w); self.conv(x, w) }).collect();
        let y = self.concat(1, &parts);
        if l.iter().all(|l| l.c == 0.0) { return y }
        let b = self.f16(&[1, n, 1, 1], &(0..n).map(|i| l.get(i).map_or(0.0, |l| l.c)).collect::<Vec<_>>());
        self.bin("Add", y, b)
    }
}
