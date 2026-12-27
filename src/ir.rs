//! A graph of tensor operations. It can be written as OpenVINO IR, for Intel's own runtime, or as
//! ONNX, for every other vendor's.
use std::fmt::{Display, Write};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Dt { F32, F16, I32, I64, U8, Bool }
impl Dt {
    /// OpenVINO's port precision and element type.
    fn names(self) -> (&'static str, &'static str) { match self { Dt::F32 => ("FP32", "f32"), Dt::F16 => ("FP16", "f16"), Dt::I32 => ("I32", "i32"), Dt::I64 => ("I64", "i64"), Dt::U8 => ("U8", "u8"), Dt::Bool => ("BOOL", "boolean") } }
    /// ONNX's TensorProto.DataType.
    pub fn onnx(self) -> i32 { match self { Dt::F32 => 1, Dt::F16 => 10, Dt::I32 => 6, Dt::I64 => 7, Dt::U8 => 2, Dt::Bool => 9 } }
    pub fn size(self) -> usize { match self { Dt::F32 | Dt::I32 => 4, Dt::F16 => 2, Dt::I64 => 8, Dt::U8 | Dt::Bool => 1 } }
}

/// One output of a layer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct T(pub usize);
struct Tensor { layer: usize, port: usize, dt: Dt, shape: Vec<usize>, max: Option<i32> }
/// `kind`, `opset` and `attrs` are OpenVINO's. Constants keep their place in `weights` in `data`.
struct Layer { kind: &'static str, opset: u8, attrs: Vec<(&'static str, String)>, ins: Vec<T>, outs: Vec<T>, data: (usize, usize) }

#[derive(Default)]
pub struct Model { layers: Vec<Layer>, tensors: Vec<Tensor>, pub weights: Vec<u8>, pub params: Vec<T>, pub results: Vec<T> }

fn list(s: &[usize]) -> String { s.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",") }

impl Model {
    pub fn dt(&self, t: T) -> Dt { self.tensors[t.0].dt }
    pub fn shape(&self, t: T) -> &[usize] { &self.tensors[t.0].shape }
    /// Promises that the integers in `t` are between 0 and `max`, which can make them cheaper to use.
    pub fn limit(&mut self, t: T, max: i32) { self.tensors[t.0].max = Some(max) }
    pub fn layers(&self) -> usize { self.layers.len() }
    /// Adds a layer with `n` outputs of the same type and shape.
    pub fn split(&mut self, kind: &'static str, opset: u8, attrs: &[(&'static str, &dyn Display)], ins: &[T], n: usize, dt: Dt, shape: &[usize]) -> Vec<T> {
        let layer = self.layers.len();
        let outs: Vec<T> = (0..n).map(|k| { self.tensors.push(Tensor { layer, port: ins.len() + k, dt, shape: shape.to_vec(), max: None }); T(self.tensors.len() - 1) }).collect();
        self.layers.push(Layer { kind, opset, attrs: attrs.iter().map(|(k, v)| (*k, v.to_string())).collect(), ins: ins.to_vec(), outs: outs.clone(), data: (0, 0) });
        outs
    }
    pub fn add(&mut self, kind: &'static str, opset: u8, attrs: &[(&'static str, &dyn Display)], ins: &[T], dt: Dt, shape: &[usize]) -> T { self.split(kind, opset, attrs, ins, 1, dt, shape)[0] }
    pub fn constant(&mut self, dt: Dt, shape: &[usize], bytes: &[u8]) -> T {
        while self.weights.len() % 64 != 0 { self.weights.push(0) }
        let at = self.weights.len();
        self.weights.extend(bytes);
        let t = self.add("Const", 1, &[("element_type", &dt.names().1), ("shape", &list(shape)), ("offset", &at), ("size", &bytes.len())], &[], dt, shape);
        self.layers.last_mut().unwrap().data = (at, bytes.len());
        t
    }
    pub fn ints(&mut self, shape: &[usize], x: &[i32]) -> T { self.constant(Dt::I32, shape, &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()) }
    pub fn param(&mut self, dt: Dt, shape: &[usize]) -> T { let t = self.add("Parameter", 1, &[("shape", &list(shape)), ("element_type", &dt.names().1)], &[], dt, shape); self.params.push(t); t }
    /// Whether some layer is one of these kinds, or some tensor is of this type.
    pub fn uses(&self, kinds: &[&str]) -> bool { self.layers.iter().any(|l| kinds.contains(&l.kind)) }
    pub fn has(&self, dt: Dt) -> bool { self.tensors.iter().any(|t| t.dt == dt) }
    pub fn result(&mut self, t: T) { self.split("Result", 1, &[], &[t], 0, Dt::F32, &[]); self.results.push(t) }
    pub fn convert(&mut self, t: T, to: Dt) -> T { let s = self.shape(t).to_vec(); self.add("Convert", 1, &[("destination_type", &to.names().1)], &[t], to, &s) }
    /// Contents of an integer constant.
    fn known(&self, t: T) -> Option<Vec<i64>> {
        let l = &self.layers[self.tensors[t.0].layer];
        let b = &self.weights[l.data.0..l.data.0 + l.data.1];
        match (l.kind, self.dt(t)) {
            ("Const", Dt::I32) => Some(b.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect()),
            ("Const", Dt::I64) => Some(b.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect()),
            _ => None,
        }
    }

    pub fn xml(&self) -> String {
        let (mut layers, mut edges) = (String::new(), String::new());
        let port = |s: &mut String, t: T, id: usize| { let t = &self.tensors[t.0]; let _ = write!(s, r#"<port id="{id}" precision="{}">"#, t.dt.names().0); for d in &t.shape { let _ = write!(s, "<dim>{d}</dim>"); } s.push_str("</port>") };
        for (id, l) in self.layers.iter().enumerate() {
            let _ = write!(layers, r#"<layer id="{id}" name="n{id}" type="{}" version="opset{}">"#, l.kind, l.opset);
            if !l.attrs.is_empty() { layers.push_str("<data"); for (k, v) in &l.attrs { let _ = write!(layers, r#" {k}="{v}""#); } layers.push_str("/>") }
            if !l.ins.is_empty() {
                layers.push_str("<input>");
                for (i, t) in l.ins.iter().enumerate() {
                    port(&mut layers, *t, i);
                    let from = &self.tensors[t.0];
                    let _ = write!(edges, r#"<edge from-layer="{}" from-port="{}" to-layer="{id}" to-port="{i}"/>"#, from.layer, from.port);
                }
                layers.push_str("</input>");
            }
            if !l.outs.is_empty() { layers.push_str("<output>"); for t in &l.outs { port(&mut layers, *t, self.tensors[t.0].port) } layers.push_str("</output>") }
            layers.push_str("</layer>");
        }
        format!(r#"<?xml version="1.0"?><net name="vulkan_npu" version="11"><layers>{layers}</layers><edges>{edges}</edges></net>"#)
    }
    pub fn onnx(&self, caps: Caps) -> Vec<u8> { Onnx::new(self, caps).finish() }
}

// ---- ONNX ----

/// What a device can do by itself. Everything else is put together from simpler operations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Caps { /// Without it, every fp16 tensor becomes fp32, the model's inputs and outputs included.
    pub f16: bool, pub bitwise: bool, pub shift: bool, /// Integer division is exact.
    pub divide: bool, /// Sums and products that do not fit lose their high bits; otherwise they become the closest number.
    pub wrap: bool, pub cumsum: bool, /// ScatterElements works; otherwise ScatterND has to.
    pub elements: bool }
impl Caps {
    pub const ALL: Caps = Caps { f16: true, bitwise: true, shift: true, divide: true, wrap: true, cumsum: true, elements: true };
    pub const NONE: Caps = Caps { f16: false, bitwise: false, shift: false, divide: false, wrap: false, cumsum: false, elements: false };
}

/// Protocol buffers: a varint field and a field of bytes.
fn varint(b: &mut Vec<u8>, mut v: u64) { while v > 127 { b.push(v as u8 | 128); v >>= 7 } b.push(v as u8) }
fn int(b: &mut Vec<u8>, field: u64, v: i64) { varint(b, field << 3); varint(b, v as u64) }
fn bytes(b: &mut Vec<u8>, field: u64, v: &[u8]) { varint(b, field << 3 | 2); varint(b, v.len() as u64); b.extend(v) }
enum Attr<'a> { Int(i64), Ints(&'a [i64]) }

/// What is known about the integers in a tensor: their range, and which bits are always 0.
#[derive(Clone, Copy, Debug)]
struct Fact { lo: i64, hi: i64, zero: u32 }
impl Fact {
    const ANY: Fact = Fact { lo: i32::MIN as i64, hi: i32::MAX as i64, zero: 0 };
    /// Results that may not fit can be anything.
    fn new(lo: i64, hi: i64, zero: u32) -> Fact {
        let mut f = if lo < Self::ANY.lo || hi > Self::ANY.hi { Fact { zero, ..Self::ANY } } else { Fact { lo, hi, zero } };
        if f.zero >> 31 != 0 { f.lo = f.lo.max(0); f.hi = f.hi.min(!f.zero as i64) }
        if f.lo >= 0 && f.hi > 0 { f.zero |= u32::MAX.checked_shl(64 - f.hi.leading_zeros()).unwrap_or(0) } else if f.lo == 0 && f.hi == 0 { f.zero = u32::MAX }
        f
    }
    fn fits(lo: i64, hi: i64) -> bool { lo >= Self::ANY.lo && hi <= Self::ANY.hi }
    fn join(self, o: Fact) -> Fact { Fact::new(self.lo.min(o.lo), self.hi.max(o.hi), self.zero & o.zero) }
    /// Every number is 0 or -1.
    fn mask(self) -> bool { self.lo >= -1 && self.hi <= 0 }
    fn known(self) -> Option<i32> { (self.lo == self.hi).then_some(self.lo as i32) }
}
/// The part of `x` below 2^16, from -2^15 up, and the rest.
fn halves(x: i32) -> (i32, i32) { let l = x as i16 as i32; (l, ((x as i64 - l as i64) >> 16) as i32) }

struct Onnx<'a> { m: &'a Model, caps: Caps, facts: Vec<Fact>, graph: Vec<u8>, names: Vec<String>, next: usize }
type N = String;
impl<'a> Onnx<'a> {
    fn new(m: &'a Model, caps: Caps) -> Self { Onnx { m, caps, facts: vec![Fact::ANY; m.tensors.len()], graph: vec![], names: vec![String::new(); m.tensors.len()], next: 0 } }
    fn dt(&self, d: Dt) -> Dt { if d == Dt::F16 && !self.caps.f16 { Dt::F32 } else { d } }
    fn node_to(&mut self, op: &str, ins: &[&N], outs: &[N], attrs: &[(&str, Attr)]) {
        let mut n = vec![];
        for i in ins { bytes(&mut n, 1, i.as_bytes()) }
        for o in outs { bytes(&mut n, 2, o.as_bytes()) }
        self.next += 1;
        bytes(&mut n, 3, format!("{op}_{}", self.next).as_bytes());
        bytes(&mut n, 4, op.as_bytes());
        for (name, v) in attrs {
            let mut a = vec![];
            bytes(&mut a, 1, name.as_bytes());
            match v { Attr::Int(i) => { int(&mut a, 3, *i); int(&mut a, 20, 2) } Attr::Ints(l) => { for i in *l { int(&mut a, 8, *i) } int(&mut a, 20, 7) } }
            bytes(&mut n, 5, &a);
        }
        bytes(&mut self.graph, 1, &n);
    }
    fn fresh(&mut self) -> N { self.next += 1; format!("x{}", self.next) }
    fn node(&mut self, op: &str, ins: &[&N], attrs: &[(&str, Attr)]) -> N { let o = self.fresh(); self.node_to(op, ins, std::slice::from_ref(&o), attrs); o }
    fn op(&mut self, op: &str, ins: &[&N]) -> N { self.node(op, ins, &[]) }
    fn tensor(&mut self, dt: Dt, shape: &[usize], data: &[u8]) -> N {
        let (name, mut t) = (self.fresh(), vec![]);
        for d in shape { int(&mut t, 1, *d as i64) }
        int(&mut t, 2, dt.onnx() as i64);
        bytes(&mut t, 8, name.as_bytes());
        bytes(&mut t, 9, data);
        bytes(&mut self.graph, 5, &t);
        name
    }
    fn i32s(&mut self, x: &[i32]) -> N { self.tensor(Dt::I32, &[x.len()], &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()) }
    fn i64s(&mut self, x: &[i64]) -> N { self.tensor(Dt::I64, &[x.len()], &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()) }
    fn i(&mut self, x: i32) -> N { self.i32s(&[x]) }
    /// A float of the same type as `like`.
    fn f(&mut self, x: f32, shape: &[usize], like: Dt) -> N { if self.dt(like) == Dt::F16 { self.tensor(Dt::F16, shape, &crate::format::f32_to_half(x).to_le_bytes()) } else { self.tensor(Dt::F32, shape, &x.to_le_bytes()) } }
    fn cast(&mut self, x: &N, to: i32) -> N { self.node("Cast", &[x], &[("to", Attr::Int(to as i64))]) }

    fn fact(&self, l: &Layer) -> Fact {
        let of = |k: usize| self.facts[l.ins[k].0];
        let shift = |k: usize| of(k).known().map(|s| s as u32 & 31);
        let known = match l.kind {
            "Const" => { let v = self.m.known(l.outs[0]).unwrap_or_default(); let (Some(lo), Some(hi)) = (v.iter().min(), v.iter().max()) else { return Fact::ANY }; Fact::new(*lo, *hi, !v.iter().fold(0, |a, x| a | *x as u32)) }
            "Add" => { let (a, b) = (of(0), of(1)); Fact::new(a.lo + b.lo, a.hi + b.hi, (1u32 << a.zero.trailing_ones().min(b.zero.trailing_ones()).min(31)) - 1) }
            "Subtract" => { let (a, b) = (of(0), of(1)); Fact::new(a.lo - b.hi, a.hi - b.lo, (1u32 << a.zero.trailing_ones().min(b.zero.trailing_ones()).min(31)) - 1) }
            "Multiply" => { let (a, b) = (of(0), of(1)); let c = [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi]; Fact::new(*c.iter().min().unwrap(), *c.iter().max().unwrap(), (1u32 << (a.zero.trailing_ones() + b.zero.trailing_ones()).min(31)) - 1) }
            "BitwiseAnd" => Fact::new(Fact::ANY.lo, Fact::ANY.hi, of(0).zero | of(1).zero),
            "BitwiseOr" | "BitwiseXor" => { let (a, b) = (of(0), of(1)); if a.mask() && b.mask() { Fact::new(-1, 0, 0) } else { Fact::new(Fact::ANY.lo, Fact::ANY.hi, a.zero & b.zero) } }
            "BitwiseLeftShift" => shift(1).map_or(Fact::ANY, |s| { let a = of(0); Fact::new(a.lo << s, a.hi << s, a.zero << s | ((1u32 << s) - 1)) }),
            "BitwiseRightShift" => { let a = of(0); shift(1).map_or(Fact::new(a.lo.min(0), a.hi.max(0), 0), |s| Fact::new(a.lo >> s, a.hi >> s, (a.zero as i32 >> s) as u32)) }
            "FloorMod" if of(0).lo >= 0 && of(1).lo > 0 => Fact::new(0, of(1).hi - 1, 0),
            "Minimum" => { let (a, b) = (of(0), of(1)); Fact::new(a.lo.min(b.lo), a.hi.min(b.hi), 0) }
            "Maximum" => { let (a, b) = (of(0), of(1)); Fact::new(a.lo.max(b.lo), a.hi.max(b.hi), 0) }
            "Select" => of(1).join(of(2)),
            "ScatterUpdate" => of(0).join(of(2)),
            "Concat" => l.ins.iter().map(|t| self.facts[t.0]).reduce(Fact::join).unwrap(),
            "Gather" | "Reshape" | "Broadcast" | "Transpose" | "Slice" | "Split" => of(0),
            "Convert" if self.m.dt(l.ins[0]) == Dt::Bool => Fact::new(0, 1, 0),
            _ => Fact::ANY,
        };
        match self.m.tensors[l.outs[0].0].max { Some(m) => Fact::new(known.lo.max(0), known.hi.min(m as i64), known.zero), None => known }
    }

    // Integer operations out of simpler ones. Only the first few rely on what happens on overflow.
    fn cond(&mut self, op: &str, a: &N, b: i32, yes: i32, no: i32) -> N { let c = self.with_int(op, a, b); let (yes, no) = (self.i(yes), self.i(no)); self.op("Where", &[&c, &yes, &no]) }
    /// a + b or a - b, modulo 2^32.
    fn sum(&mut self, op: &str, a: &N, b: &N, fa: Fact, fb: Fact) -> N {
        let add = op == "Add";
        if self.caps.wrap || (if add { Fact::fits(fa.lo + fb.lo, fa.hi + fb.hi) } else { Fact::fits(fa.lo - fb.hi, fa.hi - fb.lo) }) { return self.op(op, &[a, b]) }
        // s = MAX or MIN if there is a rest r that did not fit; adding it goes on from the other end.
        let s = self.op(op, &[a, b]);
        let r = if add { let d = self.op("Sub", &[&s, a]); self.op("Sub", &[b, &d]) } else { let d = self.op("Sub", &[a, &s]); self.op("Sub", &[&d, b]) };
        let w = self.op("Sub", &[&r, &s]);
        let two = self.cond("Greater", &r, 0, 2, 0);
        let w = self.op("Sub", &[&w, &two]);
        let fit = self.with_int("Equal", &r, 0);
        self.op("Where", &[&fit, &s, &w])
    }
    /// x / 2^16, rounded down, and what is left.
    fn split16(&mut self, x: &N) -> (N, N) {
        let by = self.i(16);
        let h = self.right(x, &by, Some(16), false); // not Div: how that rounds negative numbers differs
        let l = self.with_int("Mul", &h, 1 << 16);
        (self.op("Sub", &[x, &l]), h)
    }
    /// Like the function `halves`.
    fn halves(&mut self, x: &N) -> (N, N) {
        let (l, h) = self.split16(x);
        let up = self.cond("Less", &l, 1 << 15, 0, 1);
        let h = self.op("Add", &[&h, &up]);
        let up = self.with_int("Mul", &up, 1 << 16);
        (self.op("Sub", &[&l, &up]), h)
    }
    /// a * b, modulo 2^32.
    fn product(&mut self, a: &N, b: &N, fa: Fact, fb: Fact) -> N {
        let c = [fa.lo * fb.lo, fa.lo * fb.hi, fa.hi * fb.lo, fa.hi * fb.hi];
        if self.caps.wrap || c.iter().all(|c| Fact::fits(*c, *c)) { return self.op("Mul", &[a, b]) }
        if fa.known().is_some() && fb.known().is_none() { return self.product(b, a, fb, fa) }
        let small = |f: Fact| f.lo >= -(1 << 15) && f.hi < 1 << 15;
        if small(fa) && !small(fb) { return self.product(b, a, fb, fa) }
        // With halves this small, neither the products nor the sum of the middle two can overflow.
        let (al, ah) = self.halves(a);
        let (bl, bh) = match fb.known() {
            Some(k) => { let (l, h) = halves(k); (self.i(l), (h != 0).then(|| self.i(h))) }
            None if small(fb) => (b.clone(), None),
            None => { let (l, h) = self.halves(b); (l, Some(h)) }
        };
        let low = self.op("Mul", &[&al, &bl]);
        let mut mid = self.op("Mul", &[&ah, &bl]);
        if let Some(bh) = bh { let m = self.op("Mul", &[&al, &bh]); mid = self.op("Add", &[&mid, &m]) }
        let (l, carry) = self.split16(&low);
        let h = self.op("Add", &[&mid, &carry]);
        let h = self.halves(&h).0;
        let h = self.with_int("Mul", &h, 1 << 16);
        self.op("Add", &[&h, &l])
    }
    fn with_int(&mut self, op: &str, a: &N, b: i32) -> N { let b = self.i(b); self.op(op, &[a, &b]) }
    /// Clears the sign bit. Also returns whether it was set.
    fn unsign(&mut self, x: &N) -> (N, N) {
        let neg = self.with_int("Less", x, 0);
        let y = self.with_int("Add", x, i32::MAX);
        let y = self.with_int("Add", &y, 1);
        (self.op("Where", &[&neg, &y, x]), neg)
    }
    /// The digits of the 32 bits of `x`, lowest first.
    fn digits(&mut self, x: &N, bits: u32) -> Vec<N> {
        let (y, neg) = self.unsign(x);
        let n = 32 / bits;
        if !self.caps.divide {
            // Join single bits.
            let b = self.bits(&y);
            return (0..n).map(|d| {
                let part: Vec<N> = (0..bits).filter_map(|k| { let i = d * bits + k; if i == 31 { let (one, zero) = (self.i(1), self.i(0)); Some(self.op("Where", &[&neg, &one, &zero])) } else { b.get(i as usize).cloned() } }).collect();
                self.weigh(&part, 0)
            }).collect();
        }
        let mut q: Vec<N> = vec![y.clone()];
        for i in 1..n { let v = self.with_int("Div", &y, 1 << (i * bits)); q.push(v) }
        for i in 0..n as usize - 1 { let hi = self.with_int("Mul", &q[i + 1], 1 << bits); q[i] = self.op("Sub", &[&q[i], &hi]) }
        let (set, unset) = (self.i(1 << (bits - 1)), self.i(0));
        let top = self.op("Where", &[&neg, &set, &unset]);
        let last = q.pop().unwrap();
        q.push(self.op("Add", &[&last, &top]));
        q
    }
    /// The low 31 bits of a number that is not negative, found by taking powers of two away from it.
    fn bits(&mut self, x: &N) -> Vec<N> {
        let (mut x, one, zero) = (x.clone(), self.i(1), self.i(0));
        let mut b: Vec<N> = (0..31).rev().map(|i| {
            let less = self.with_int("Less", &x, 1 << i);
            let y = self.with_int("Sub", &x, 1 << i);
            x = self.op("Where", &[&less, &x, &y]);
            self.op("Where", &[&less, &zero, &one])
        }).collect();
        b.reverse();
        b
    }
    /// The number that these bits make, leaving the lowest `skip` out.
    fn weigh(&mut self, b: &[N], skip: usize) -> N {
        let mut sum = b[skip].clone();
        for (i, b) in b.iter().enumerate().skip(skip + 1) { let v = self.with_int("Mul", b, 1 << (i - skip)); sum = self.op("Add", &[&sum, &v]) }
        sum
    }
    fn table(&mut self, t: &[i32], at: &N) -> N { let t = self.i32s(t); self.node("Gather", &[&t, at], &[("axis", Attr::Int(0))]) }
    fn bitwise(&mut self, op: &str, a: &N, b: &N, fa: Fact, fb: Fact) -> N {
        let f = |x: i32, y: i32| match op { "BitwiseAnd" => x & y, "BitwiseOr" => x | y, _ => x ^ y };
        let known = fb.known();
        if fa.known().is_some() && known.is_none() { return self.bitwise(op, b, a, fb, fa) }
        // No bit is in both of them.
        if fa.zero | fb.zero == u32::MAX { return if op == "BitwiseAnd" { self.with_int("Mul", a, 0) } else { self.op("Add", &[a, b]) } }
        if op == "BitwiseAnd" && known.is_some_and(|k| k as u32 | fa.zero == u32::MAX) { return a.clone() }
        // One of them is 0 or -1: all bits or none.
        if known.is_none() {
            let (x, m) = if fb.mask() { (a, b) } else { (b, a) };
            if fa.mask() || fb.mask() {
                let off = self.with_int("Equal", m, 0);
                let (zero, ones) = (self.i(0), self.i(-1));
                return match op {
                    "BitwiseAnd" => self.op("Where", &[&off, &zero, x]),
                    "BitwiseOr" => self.op("Where", &[&off, x, &ones]),
                    _ => { let n = self.not(x); self.op("Where", &[&off, x, &n]) }
                };
            }
        }
        match (op, known) {
            ("BitwiseXor", Some(-1)) => return self.not(a),
            ("BitwiseXor", Some(i32::MIN)) => {
                let (y, neg) = self.unsign(a);
                let z = self.with_int("Sub", a, i32::MAX);
                let z = self.with_int("Sub", &z, 1);
                return self.op("Where", &[&neg, &y, &z]);
            }
            ("BitwiseAnd", Some(k)) if self.caps.divide && k > 0 && k < i32::MAX && (k + 1).count_ones() == 1 => {
                let y = if fa.lo >= 0 { a.clone() } else { self.unsign(a).0 };
                let q = self.with_int("Div", &y, k + 1);
                let q = self.with_int("Mul", &q, k + 1);
                return self.op("Sub", &[&y, &q]);
            }
            _ => {}
        }
        // Look the result of each digit up in a table.
        let bits = if known.is_some() { 8 } else { 4 };
        let (x, y) = (self.digits(a, bits), if known.is_none() { self.digits(b, bits) } else { vec![] });
        let (n, size) = (x.len(), 1i32 << bits);
        let mut sum: Option<N> = None;
        for i in 0..n {
            // The top digit is signed, so that putting it in its place does not overflow.
            let sign = |v: i32| if i == n - 1 && v >= size / 2 { v - size } else { v };
            // Digits that are 0 in both give 0.
            if fa.zero & fb.zero | !((size as u32 - 1) << (i as u32 * bits)) == u32::MAX { continue }
            let d = match known {
                Some(k) => { let k = k >> (i as u32 * bits) & (size - 1); if (0..size).all(|v| f(v, k) == 0) { continue } let t: Vec<i32> = (0..size).map(|v| sign(f(v, k))).collect(); self.table(&t, &x[i]) }
                None => { let at = self.with_int("Mul", &x[i], size); let at = self.op("Add", &[&at, &y[i]]); let t: Vec<i32> = (0..size * size).map(|v| sign(f(v / size, v % size))).collect(); self.table(&t, &at) }
            };
            let d = if i > 0 { self.with_int("Mul", &d, 1 << (i as u32 * bits)) } else { d };
            sum = Some(match sum { Some(s) => self.op("Add", &[&s, &d]), None => d });
        }
        sum.unwrap_or_else(|| self.with_int("Mul", a, 0))
    }
    fn power(&mut self, s: &N, known: Option<i32>, top: i32) -> N { match known { Some(s) => self.i(if s == 31 { top } else { 1 << s }), None => { let t: Vec<i32> = (0..32).map(|s| if s == 31 { top } else { 1 << s }).collect(); self.table(&t, s) } } }
    /// Subtraction would do anywhere, but Intel's compiler cannot fuse it with some multiplications.
    fn not(&mut self, a: &N) -> N { let m = self.i(-1); if self.caps.bitwise { self.op("BitwiseXor", &[a, &m]) } else { self.op("Sub", &[&m, a]) } }
    fn left(&mut self, a: &N, s: &N, fa: Fact, fs: Fact) -> N {
        let Some(k) = fs.known() else { let p = self.power(s, None, i32::MIN); return self.product(a, &p, fa, Fact::ANY) };
        if !self.caps.wrap && !Fact::fits(fa.lo << k, fa.hi << k) {
            if k == 1 { return self.sum("Add", a, a, fa, fa) }
            // Keep only the bits that stay. The highest of them becomes the sign.
            let (zero, n) = (fa.zero, 32 - k);
            let mask = ((1u32 << n) - 1) as i32;
            let low = self.bitwise("BitwiseAnd", a, a, Fact { zero, ..fa }, Fact::new(mask as i64, mask as i64, !mask as u32));
            let high = self.cond("Less", &low, 1 << (n - 1), 0, if n == 31 { i32::MIN } else { -(1 << n) });
            let low = self.op("Add", &[&low, &high]);
            return self.with_int("Mul", &low, if k == 31 { i32::MIN } else { 1 << k });
        }
        self.with_int("Mul", a, if k == 31 { i32::MIN } else { 1 << k })
    }
    fn right(&mut self, a: &N, s: &N, known: Option<i32>, positive: bool) -> N {
        if known == Some(31) { return if positive { self.with_int("Mul", a, 0) } else { self.cond("Less", a, 0, -1, 0) } }
        // For negative numbers, shift the complement, which is positive.
        let neg = self.with_int("Less", a, 0);
        let x = if positive { a.clone() } else { let not = self.not(a); self.op("Where", &[&neg, &not, a]) };
        let r = if self.caps.shift {
            let (x, s) = (self.cast(&x, 12), self.cast(s, 12));
            let (out, dir) = (self.fresh(), b"RIGHT");
            let (mut n, mut at) = (vec![], vec![]);
            for (f, v) in [(1, &x), (1, &s), (2, &out)] { bytes(&mut n, f, v.as_bytes()) }
            bytes(&mut n, 4, b"BitShift");
            bytes(&mut at, 1, b"direction"); bytes(&mut at, 4, dir); int(&mut at, 20, 3);
            bytes(&mut n, 5, &at);
            bytes(&mut self.graph, 1, &n);
            self.cast(&out, 6)
        } else if !self.caps.divide {
            let b = self.bits(&x);
            match known {
                Some(s) => self.weigh(&b, s as usize),
                None => {
                    let parts: Vec<N> = b.iter().enumerate().map(|(i, b)| { let t: Vec<i32> = (0..32).map(|s| if s <= i { 1 << (i - s) } else { 0 }).collect(); let p = self.table(&t, s); self.op("Mul", &[b, &p]) }).collect();
                    parts[1..].to_vec().iter().fold(parts[0].clone(), |a, b| self.op("Add", &[&a, b]))
                }
            }
        } else {
            // 2^31 is out of range, but nothing is left after such a shift.
            let p = self.power(s, known, 1 << 30);
            let r = self.op("Div", &[&x, &p]);
            match known { Some(_) => r, None => { let (all, zero) = (self.with_int("Equal", s, 31), self.i(0)); self.op("Where", &[&all, &zero, &r]) } }
        };
        if positive { return r }
        let not = self.not(&r);
        self.op("Where", &[&neg, &not, &r])
    }

    fn layer(&mut self, l: &Layer) {
        let m = self.m;
        let ins: Vec<N> = l.ins.iter().map(|t| self.names[t.0].clone()).collect();
        let args: Vec<&N> = ins.iter().collect();
        let known = |k: usize| m.known(l.ins[k]).unwrap_or_else(|| panic!("{} needs a constant", l.kind));
        let whole = !l.ins.is_empty() && m.dt(l.ins[0]) == Dt::I32;
        for t in &l.outs { if m.dt(*t) == Dt::I32 { self.facts[t.0] = self.fact(l) } }
        let fact = |s: &Self, k: usize| s.facts[l.ins[k].0];
        let single = |s: &Self, k: usize| fact(s, k).known();
        let attr = |name: &str| l.attrs.iter().find(|a| a.0 == name).map(|a| a.1.as_str()).unwrap_or_default();
        let float = !l.ins.is_empty() && matches!(m.dt(l.ins[0]), Dt::F16 | Dt::F32);
        let out = match l.kind {
            "Result" => return,
            "Parameter" => { let n = format!("in{}", m.params.iter().position(|p| *p == l.outs[0]).unwrap()); let v = self.info(&n, l.outs[0]); bytes(&mut self.graph, 11, &v); n }
            "Const" => {
                let (dt, b) = (m.dt(l.outs[0]), &m.weights[l.data.0..l.data.0 + l.data.1]);
                if self.dt(dt) == dt { self.tensor(dt, m.shape(l.outs[0]), b) } else {
                    let wide: Vec<u8> = b.chunks_exact(2).flat_map(|b| crate::format::half_to_f32(u16::from_le_bytes([b[0], b[1]])).to_le_bytes()).collect();
                    self.tensor(Dt::F32, m.shape(l.outs[0]), &wide)
                }
            }
            "Convert" => { let (a, b) = (self.dt(m.dt(l.ins[0])), self.dt(m.dt(l.outs[0]))); 
                // Hexagon cannot go from fp16 to bytes at once.
                if a == Dt::F16 && b == Dt::U8 { let x = self.cast(&ins[0], Dt::I32.onnx()); self.cast(&x, b.onnx()) } else if a == b { ins[0].clone() } else { self.cast(&ins[0], b.onnx()) }
            }
            "NotEqual" => { let e = self.op("Equal", &args); self.op("Not", &[&e]) }
            "Asin" | "Acos" => {
                // asin x = 2 atan(x / (1 + sqrt(1 - x²)))
                let dt = m.dt(l.ins[0]);
                let (one, two) = (self.f(1.0, &[1], dt), self.f(2.0, &[1], dt));
                let s = self.op("Mul", &[&ins[0], &ins[0]]);
                let s = self.op("Sub", &[&one, &s]);
                let s = self.op("Sqrt", &[&s]);
                let s = self.op("Add", &[&s, &one]);
                let s = self.op("Div", &[&ins[0], &s]);
                let s = self.op("Atan", &[&s]);
                let s = self.op("Mul", &[&s, &two]);
                if l.kind == "Asin" { s } else { let q = self.f(std::f32::consts::FRAC_PI_2, &[1], dt); self.op("Sub", &[&q, &s]) }
            }
            "Sinh" | "Cosh" => {
                let half = self.f(0.5, &[1], m.dt(l.ins[0]));
                let n = self.op("Neg", &args);
                let (a, b) = (self.op("Exp", &args), self.op("Exp", &[&n]));
                let s = self.op(if l.kind == "Sinh" { "Sub" } else { "Add" }, &[&a, &b]);
                self.op("Mul", &[&s, &half])
            }
            "Add" | "Subtract" if whole => { let (a, b) = (fact(self, 0), fact(self, 1)); self.sum(if l.kind == "Add" { "Add" } else { "Sub" }, &ins[0], &ins[1], a, b) }
            "Multiply" if whole => { let (a, b) = (fact(self, 0), fact(self, 1)); self.product(&ins[0], &ins[1], a, b) }
            "Negative" if whole => { let zero = self.i(0); self.op("Sub", &[&zero, &ins[0]]) }
            "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" if !self.caps.bitwise => { let (a, b) = (fact(self, 0), fact(self, 1)); self.bitwise(l.kind, &ins[0], &ins[1], a, b) }
            "BitwiseLeftShift" => { let (a, b) = (fact(self, 0), fact(self, 1)); self.left(&ins[0], &ins[1], a, b) }
            "BitwiseRightShift" => { let (by, positive) = (single(self, 1), fact(self, 0).lo >= 0); self.right(&ins[0], &ins[1], by, positive) }
            "FloorMod" => { let q = self.op("Div", &args); let q = if float { self.op("Floor", &[&q]) } else { q }; let p = self.op("Mul", &[&q, &ins[1]]); self.op("Sub", &[&ins[0], &p]) } // integers: only positive ones
            "Clamp" => { let v = ["min", "max"].map(|k| attr(k).parse::<f32>().unwrap()); let (lo, hi) = (self.f(v[0], &[], m.dt(l.ins[0])), self.f(v[1], &[], m.dt(l.ins[0]))); self.op("Clip", &[&ins[0], &lo, &hi]) }
            "Gather" => self.node("Gather", &args[..2], &[("axis", Attr::Int(known(2)[0]))]),
            "ScatterUpdate" if !self.caps.elements => {
                let (n, i) = (m.shape(l.ins[1])[0], self.cast(&ins[1], 7));
                let to = self.i64s(&[n as i64, 1]);
                let i = self.op("Reshape", &[&i, &to]);
                self.op("ScatterND", &[&ins[0], &i, &ins[2]])
            }
            "ScatterUpdate" => self.node("ScatterElements", &args[..3], &[("axis", Attr::Int(known(3)[0]))]),
            "Concat" => self.node("Concat", &args, &[("axis", Attr::Int(attr("axis").parse().unwrap()))]),
            "Broadcast" => { let s = self.i64s(&known(1)); self.op("Expand", &[&ins[0], &s]) }
            "Reshape" => { let s = self.i64s(&known(1)); self.op("Reshape", &[&ins[0], &s]) }
            "ReduceSum" => { let s = self.i64s(&known(1)); self.node("ReduceSum", &[&ins[0], &s], &[("keepdims", Attr::Int(1))]) }
            "Transpose" => self.node("Transpose", &args[..1], &[("perm", Attr::Ints(&known(1)))]),
            "Slice" => { let s = [1, 2, 4, 3].map(|k| self.i64s(&known(k))); self.op("Slice", &[&ins[0], &s[0], &s[1], &s[2], &s[3]]) }
            "Split" => {
                let outs: Vec<N> = l.outs.iter().map(|_| self.fresh()).collect();
                self.node_to("Split", &args[..1], &outs, &[("axis", Attr::Int(known(1)[0])), ("num_outputs", Attr::Int(outs.len() as i64))]);
                for (t, n) in l.outs.iter().zip(outs) { self.names[t.0] = n }
                return;
            }
            "CumSum" if self.caps.cumsum => { let axis = self.tensor(Dt::I64, &[], &0i64.to_le_bytes()); self.node("CumSum", &[&ins[0], &axis], &[("exclusive", Attr::Int(1))]) }
            "CumSum" => { // in log n steps, each of which doubles how far a sum reaches
                let (n, mut x, mut d) = (m.shape(l.ins[0])[0], ins[0].clone(), 1);
                let (zero, one) = (self.i64s(&[0]), self.i64s(&[1]));
                while d < n {
                    let (z, end) = (self.i32s(&vec![0; d]), self.i64s(&[(n - d) as i64]));
                    let y = self.op("Slice", &[&x, &zero, &end, &zero, &one]);
                    let y = self.node("Concat", &[&z, &y], &[("axis", Attr::Int(0))]);
                    x = self.op("Add", &[&x, &y]);
                    d *= 2;
                }
                self.op("Sub", &[&x, &ins[0]])
            }
            k => {
                let name = match k {
                    "Subtract" => "Sub", "Multiply" => "Mul", "Divide" => "Div", "Minimum" => "Min", "Maximum" => "Max", "Power" => "Pow", "LessEqual" => "LessOrEqual", "GreaterEqual" => "GreaterOrEqual",
                    "LogicalAnd" => "And", "LogicalOr" => "Or", "LogicalNot" => "Not", "Select" => "Where", "Ceiling" => "Ceil", "Negative" => "Neg", "ReLU" => "Relu", "Convolution" => "Conv", k => k,
                };
                self.op(name, &args)
            }
        };
        self.names[l.outs[0].0] = out;
    }
    fn info(&self, name: &str, t: T) -> Vec<u8> {
        let (mut shape, mut ty, mut wrap, mut v) = (vec![], vec![], vec![], vec![]);
        for d in self.m.shape(t) { let mut b = vec![]; int(&mut b, 1, *d as i64); bytes(&mut shape, 1, &b) }
        int(&mut ty, 1, self.dt(self.m.dt(t)).onnx() as i64);
        bytes(&mut ty, 2, &shape);
        bytes(&mut wrap, 1, &ty);
        bytes(&mut v, 1, name.as_bytes());
        bytes(&mut v, 2, &wrap);
        v
    }
    fn finish(mut self) -> Vec<u8> {
        bytes(&mut self.graph, 2, b"vulkan_npu");
        let m = self.m;
        for l in &m.layers { self.layer(l) }
        for (k, t) in m.results.iter().enumerate() {
            let name = format!("out{k}");
            self.node_to("Identity", &[&self.names[t.0].clone()], std::slice::from_ref(&name), &[]);
            let v = self.info(&name, *t);
            bytes(&mut self.graph, 12, &v);
        }
        let (mut opset, mut out) = (vec![], vec![]);
        bytes(&mut opset, 1, b"");
        int(&mut opset, 2, 18);
        int(&mut out, 1, 8);
        bytes(&mut out, 7, &self.graph);
        bytes(&mut out, 8, &opset);
        out
    }
}
