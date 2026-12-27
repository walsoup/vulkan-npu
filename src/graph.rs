//! Graph of shader values with constant folding and hash-consing, lowered to tensor operations.
//! Every node is a vector: per-lane values have length `lanes`, uniform ones length 1, and memory
//! (buffers, shared memory, textures) its own length.
use crate::ir::{Dt, Model, T};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ty { I, F, B }
impl Ty { fn dt(self) -> Dt { match self { Ty::I => Dt::I32, Ty::F => Dt::F32, Ty::B => Dt::Bool } } }

/// A scalar shader value: a known constant or a graph node.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Val { I(i32), F(u32), B(bool), N(u32, Ty) }

impl Val {
    pub fn f(v: f32) -> Val { Val::F(v.to_bits()) }
    pub fn ty(self) -> Ty {
        match self { Val::I(_) => Ty::I, Val::F(_) => Ty::F, Val::B(_) => Ty::B, Val::N(_, t) => t }
    }
}

/// Values the host supplies for each lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LaneInput {
    Global(u8), Local(u8), Group(u8), LocalIndex,
    /// Workgroup number within this batch of lanes.
    BatchGroup,
    Vertex, Instance, FragCoord(u8), FrontFacing,
    /// Interpolated or fetched input at (location, component), and its screen-space derivative.
    Attr { loc: u8, comp: u8, ty: Ty },
    /// The derivative is divided by the location's `AttrScale`, a power of two that keeps it near 1.
    AttrDeriv { loc: u8, comp: u8, axis: u8 },
    AttrScale { loc: u8 },
    /// Lane index of the neighbour at the (axis, high side) of this lane's 2x2 quad.
    Quad { axis: u8, high: bool },
    /// Contiguous per-lane slice of a 1D compute buffer (`buf[global_id.x]`).
    BufSlice { id: BufId, ty: Ty },
    /// Per-draw uniform word broadcast to each lane of its draw in a batched pass.
    Uniform { id: BufId, off: u32, ty: Ty },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum BufId { Push, Desc { set: u32, binding: u32, index: u32 } }

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Input {
    Lane(LaneInput),
    /// Buffer contents, followed by one scratch word that absorbs masked-off writes.
    Buf { id: BufId, ty: Ty, words: u32 },
    /// Zeroed workgroup memory for every group in the batch, plus the scratch word.
    Shared { ty: Ty, words: u32 },
    /// 0, 1, 2, ... one per workgroup in the batch.
    GroupSeq { groups: u32 },
    /// One channel of every texel, decoded to linear floats (F) or raw integers (I).
    Image { id: BufId, comp: u8, ty: Ty, words: u32 },
}
impl Input {
    pub fn ty(&self) -> Ty {
        match self {
            Input::Lane(LaneInput::Attr { ty, .. } | LaneInput::BufSlice { ty, .. } | LaneInput::Uniform { ty, .. }) => *ty,
            Input::Lane(LaneInput::FragCoord(_) | LaneInput::AttrDeriv { .. } | LaneInput::AttrScale { .. }) => Ty::F,
            Input::Lane(_) | Input::GroupSeq { .. } => Ty::I,
            Input::Buf { ty, .. } | Input::Shared { ty, .. } | Input::Image { ty, .. } => *ty,
        }
    }
    /// Whether the host hands this over as fp16. The NPU computes floats as fp16 anyway, and
    /// converting on the host is far cheaper. Buffers stay bit-exact.
    pub fn half(&self) -> bool {
        self.ty() == Ty::F && match self {
            Input::Image { .. } => true,
            Input::Lane(LaneInput::BufSlice { .. }) => false,
            Input::Lane(_) => true,
            _ => false,
        }
    }
    pub fn len(&self, lanes: u32) -> u32 {
        match self {
            Input::Lane(_) => lanes, Input::GroupSeq { groups } => *groups,
            Input::Buf { words, .. } | Input::Shared { words, .. } => words + 1, Input::Image { words, .. } => *words,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Op { Input(Input), Layer(&'static str), Convert, Gather, Scatter, Broadcast, Concat, CumSum, Sum, MatVec { rows: u32, cols: u32 }, Extract(u32) }

struct Node { op: Op, args: Vec<Val>, ty: Ty, len: u32 }

pub struct Graph { nodes: Vec<Node>, memo: HashMap<(Op, Vec<Val>, Ty), u32>, pub limit: usize, pub lanes: u32 }

const MIN: Val = Val::I(i32::MIN);
const ONE: u32 = 0x3f80_0000;

impl Graph {
    pub fn new(lanes: u32) -> Self { Graph { nodes: vec![], memo: HashMap::new(), limit: 60_000, lanes } }
    pub fn over_budget(&self) -> bool { self.nodes.len() > self.limit }

    fn node(&mut self, op: Op, args: Vec<Val>, ty: Ty) -> Val {
        let key = (op, args, ty);
        if let Some(&n) = self.memo.get(&key) { return Val::N(n, ty) }
        let lens: Vec<u32> = key.1.iter().map(|a| self.len(*a)).collect();
        let len = match &key.0 {
            Op::Input(i) => i.len(self.lanes),
            Op::Gather => lens[1], Op::Scatter => lens[0], Op::Broadcast | Op::MatVec { .. } | Op::Extract(_) => self.lanes, Op::Sum => 1,
            Op::Concat => lens.iter().sum(),
            _ => lens.into_iter().max().unwrap_or(1),
        };
        let id = self.nodes.len() as u32;
        self.nodes.push(Node { op: key.0.clone(), args: key.1.clone(), ty, len });
        self.memo.insert(key, id);
        Val::N(id, ty)
    }
    pub fn len(&self, v: Val) -> u32 { if let Val::N(n, _) = v { self.nodes[n as usize].len } else { 1 } }

    pub fn input(&mut self, i: Input) -> Val {
        let ty = i.ty();
        self.node(Op::Input(i), vec![], ty)
    }
    pub fn as_input(&self, v: Val) -> Option<&Input> {
        match v { Val::N(n, _) => match &self.nodes[n as usize].op { Op::Input(i) => Some(i), _ => None }, _ => None }
    }
    /// Name and operands of a float-valued arithmetic node.
    pub fn float_op(&self, v: Val) -> Option<(&'static str, Vec<Val>)> {
        match v { Val::N(n, Ty::F) => { let n = &self.nodes[n as usize]; if let Op::Layer(name) = n.op { Some((name, n.args.clone())) } else { None } } _ => None }
    }
    /// Reads `mem[idx]`, clamping to the first `words` entries.
    pub fn gather(&mut self, mem: Val, idx: Val, words: u32) -> Val {
        let i = self.imax(idx, Val::I(0));
        let i = self.imin(i, Val::I(words as i32 - 1));
        self.take(mem, i)
    }
    pub fn take(&mut self, mem: Val, idx: Val) -> Val { if self.len(mem) == 1 { mem } else { self.node(Op::Gather, vec![mem, idx], mem.ty()) } }
    pub fn broadcast(&mut self, v: Val) -> Val { if self.len(v) == self.lanes { v } else { self.node(Op::Broadcast, vec![v], v.ty()) } }
    /// New version of `mem` with `val` written at `idx`.
    pub fn scatter(&mut self, mem: Val, mut idx: Val, mut val: Val) -> Val {
        if self.len(idx) != self.len(val) { idx = self.broadcast(idx); val = self.broadcast(val); }
        self.node(Op::Scatter, vec![mem, idx, val], mem.ty())
    }
    /// Like `scatter`, but lanes that are masked off or out of bounds write to the scratch word.
    pub fn write(&mut self, mem: Val, idx: Val, val: Val, mask: Val) -> Val {
        let words = Val::I(self.len(mem) as i32 - 1);
        let ok = self.ult(idx, words);
        let ok = self.band(ok, mask);
        let i = self.select(ok, idx, words);
        self.scatter(mem, i, val)
    }
    pub fn concat(&mut self, parts: Vec<Val>) -> Val { let t = parts[0].ty(); self.node(Op::Concat, parts, t) }
    /// Sum of `v` over all earlier lanes.
    pub fn prefix_sum(&mut self, v: Val) -> Val { let v = self.broadcast(v); self.node(Op::CumSum, vec![v], Ty::I) }
    pub fn total(&mut self, v: Val) -> Val { let v = self.broadcast(v); self.node(Op::Sum, vec![v], Ty::I) }

    /// Unfolded unary/binary layer; result type equals `ty`.
    pub fn layer(&mut self, name: &'static str, args: &[Val], ty: Ty) -> Val { self.node(Op::Layer(name), args.to_vec(), ty) }

    // ---- integers ----
    pub fn add(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.wrapping_add(y)),
            (x, Val::I(0)) | (Val::I(0), x) => x,
            (Val::I(_), x) => self.add(x, a),
            (Val::N(n, _), Val::I(y)) => {
                // (x + c) + y => x + (c + y)
                let nd = &self.nodes[n as usize];
                if nd.op == Op::Layer("Add") { if let Val::I(c) = nd.args[1] { let x = nd.args[0]; return self.add(x, Val::I(c.wrapping_add(y))) } }
                self.layer("Add", &[a, b], Ty::I)
            }
            _ => self.layer("Add", &[a, b], Ty::I),
        }
    }
    pub fn sub(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (_, Val::I(y)) => self.add(a, Val::I(y.wrapping_neg())),
            _ if a == b => Val::I(0),
            _ => self.layer("Subtract", &[a, b], Ty::I),
        }
    }
    pub fn mul(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x.wrapping_mul(y)),
            (_, Val::I(0)) | (Val::I(0), _) => Val::I(0),
            (x, Val::I(1)) | (Val::I(1), x) => x,
            (Val::I(_), _) => self.mul(b, a),
            _ => self.layer("Multiply", &[a, b], Ty::I),
        }
    }
    pub fn neg(&mut self, a: Val) -> Val { self.sub(Val::I(0), a) }
    pub fn imin(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::I(x.min(y)), _ => self.layer("Minimum", &[a, b], Ty::I) }
    }
    pub fn imax(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::I(x.max(y)), _ => self.layer("Maximum", &[a, b], Ty::I) }
    }
    pub fn and(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x & y),
            (_, Val::I(0)) | (Val::I(0), _) => Val::I(0),
            (x, Val::I(-1)) | (Val::I(-1), x) => x,
            _ if a == b => a,
            _ => self.layer("BitwiseAnd", &[a, b], Ty::I),
        }
    }
    pub fn or(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x | y),
            (x, Val::I(0)) | (Val::I(0), x) => x,
            _ if a == b => a,
            _ => self.layer("BitwiseOr", &[a, b], Ty::I),
        }
    }
    pub fn xor(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::I(x), Val::I(y)) => Val::I(x ^ y),
            (x, Val::I(0)) | (Val::I(0), x) => x,
            _ if a == b => Val::I(0),
            _ => self.layer("BitwiseXor", &[a, b], Ty::I),
        }
    }
    pub fn not(&mut self, a: Val) -> Val { self.xor(a, Val::I(-1)) }
    fn shamt(&mut self, s: Val) -> Val { self.and(s, Val::I(31)) }
    pub fn shl(&mut self, a: Val, s: Val) -> Val {
        match (a, self.shamt(s)) {
            (Val::I(x), Val::I(s)) => Val::I(x << s),
            (_, Val::I(0)) => a,
            (_, s) => self.layer("BitwiseLeftShift", &[a, s], Ty::I),
        }
    }
    pub fn ashr(&mut self, a: Val, s: Val) -> Val {
        match (a, self.shamt(s)) {
            (Val::I(x), Val::I(s)) => Val::I(x >> s),
            (_, Val::I(0)) => a,
            (_, s) => self.layer("BitwiseRightShift", &[a, s], Ty::I),
        }
    }
    /// The NPU gets u32 shifts wrong, so: arithmetic shift, then clear the sign copies.
    pub fn lshr(&mut self, a: Val, s: Val) -> Val {
        if let (Val::I(x), Val::I(s)) = (a, s) { return Val::I(((x as u32) >> (s & 31)) as i32) }
        let v = self.ashr(a, s);
        let signs = self.ashr(MIN, s);
        let signs = self.shl(signs, Val::I(1));
        let keep = self.not(signs);
        self.and(v, keep)
    }
    /// High 32 bits of an unsigned product, from 16-bit halves.
    pub fn umulhi(&mut self, a: Val, b: Val) -> Val {
        let (s, m) = (Val::I(16), Val::I(0xffff));
        let (al, ah) = (self.and(a, m), self.lshr(a, s));
        let (bl, bh) = (self.and(b, m), self.lshr(b, s));
        let (ll, lh, hl, hh) = (self.mul(al, bl), self.mul(al, bh), self.mul(ah, bl), self.mul(ah, bh));
        let t = self.lshr(ll, s);
        let t = self.add(hl, t);
        let (t_lo, t_hi) = (self.and(t, m), self.lshr(t, s));
        let u = self.add(lh, t_lo);
        let u = self.lshr(u, s);
        let r = self.add(hh, t_hi);
        self.add(r, u)
    }
    pub fn smulhi(&mut self, a: Val, b: Val) -> Val {
        let h = self.umulhi(a, b);
        let (sa, sb) = (self.ashr(a, Val::I(31)), self.ashr(b, Val::I(31)));
        let (ca, cb) = (self.and(sa, b), self.and(sb, a));
        let h = self.sub(h, ca);
        self.sub(h, cb)
    }
    /// Exact u32 division. The NPU's own integer divide goes through fp16 and is wrong.
    pub fn udiv(&mut self, n: Val, d: Val) -> Val {
        match (n, d) {
            (Val::I(x), Val::I(y)) => return Val::I((x as u32).checked_div(y as u32).unwrap_or(0) as i32),
            (_, Val::I(0)) => return Val::I(0),
            (_, Val::I(1)) => return n,
            (_, Val::I(y)) => {
                let y = y as u32;
                if y.is_power_of_two() { return self.lshr(n, Val::I(y.trailing_zeros() as i32)) }
                // Granlund-Montgomery multiply by the reciprocal.
                let l = 32 - (y - 1).leading_zeros();
                let m = ((((1u64 << l) - y as u64) << 32) / y as u64 + 1) as u32;
                let t = self.umulhi(Val::I(m as i32), n);
                let r = self.sub(n, t);
                let r = self.lshr(r, Val::I(1));
                let r = self.add(r, t);
                return self.lshr(r, Val::I(l as i32 - 1));
            }
            _ => {}
        }
        // Restoring long division.
        let (mut q, mut r) = (Val::I(0), Val::I(0));
        for i in (0..32).rev() {
            let bit = self.ashr(n, Val::I(i));
            let bit = self.and(bit, Val::I(1));
            let carry = self.ilt(r, Val::I(0));
            let r2 = self.shl(r, Val::I(1));
            let r2 = self.or(r2, bit);
            let ge = self.uge(r2, d);
            let ge = self.bor(carry, ge);
            let diff = self.sub(r2, d);
            r = self.select(ge, diff, r2);
            let qb = self.select(ge, Val::I(1i32 << i), Val::I(0));
            q = self.or(q, qb);
        }
        q
    }
    pub fn umod(&mut self, n: Val, d: Val) -> Val {
        if let Val::I(y) = d { if (y as u32).is_power_of_two() { return self.and(n, Val::I(y - 1)) } }
        let q = self.udiv(n, d);
        let p = self.mul(q, d);
        self.sub(n, p)
    }
    pub fn iabs(&mut self, a: Val) -> Val {
        let s = self.ashr(a, Val::I(31));
        let x = self.xor(a, s);
        self.sub(x, s)
    }
    pub fn sdiv(&mut self, a: Val, b: Val) -> Val {
        if let (Val::I(x), Val::I(y)) = (a, b) { return Val::I(if y == 0 { 0 } else { x.wrapping_div(y) }) }
        let (ua, ub) = (self.iabs(a), self.iabs(b));
        let q = self.udiv(ua, ub);
        let s = self.xor(a, b);
        let s = self.ashr(s, Val::I(31));
        let q = self.xor(q, s);
        self.sub(q, s)
    }
    pub fn srem(&mut self, a: Val, b: Val) -> Val {
        let q = self.sdiv(a, b);
        let p = self.mul(q, b);
        self.sub(a, p)
    }
    pub fn smod(&mut self, a: Val, b: Val) -> Val {
        let r = self.srem(a, b);
        let nz = self.ieq(r, Val::I(0));
        let nz = self.bnot(nz);
        let x = self.xor(r, b);
        let diff = self.ilt(x, Val::I(0));
        let fix = self.band(nz, diff);
        let r2 = self.add(r, b);
        self.select(fix, r2, r)
    }
    pub fn ilt(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::B(x < y), _ if a == b => Val::B(false), _ => self.layer("Less", &[a, b], Ty::B) }
    }
    pub fn ile(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::B(x <= y), _ if a == b => Val::B(true), _ => self.layer("LessEqual", &[a, b], Ty::B) }
    }
    pub fn ige(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::B(x >= y), _ if a == b => Val::B(true), _ => self.layer("GreaterEqual", &[a, b], Ty::B) }
    }
    pub fn ult(&mut self, a: Val, b: Val) -> Val { let (a, b) = (self.xor(a, MIN), self.xor(b, MIN)); self.ilt(a, b) }
    pub fn ule(&mut self, a: Val, b: Val) -> Val { let (a, b) = (self.xor(a, MIN), self.xor(b, MIN)); self.ile(a, b) }
    pub fn uge(&mut self, a: Val, b: Val) -> Val { let (a, b) = (self.xor(a, MIN), self.xor(b, MIN)); self.ige(a, b) }
    pub fn ieq(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::B(x == y), _ if a == b => Val::B(true), _ => self.layer("Equal", &[a, b], Ty::B) }
    }
    pub fn ine(&mut self, a: Val, b: Val) -> Val {
        match (a, b) { (Val::I(x), Val::I(y)) => Val::B(x != y), _ if a == b => Val::B(false), _ => self.layer("NotEqual", &[a, b], Ty::B) }
    }

    // ---- booleans ----
    pub fn bnot(&mut self, a: Val) -> Val {
        match a {
            Val::B(x) => Val::B(!x),
            Val::N(n, _) if self.nodes[n as usize].op == Op::Layer("LogicalNot") => self.nodes[n as usize].args[0],
            _ => self.layer("LogicalNot", &[a], Ty::B),
        }
    }
    pub fn band(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::B(false), _) | (_, Val::B(false)) => Val::B(false),
            (Val::B(true), x) | (x, Val::B(true)) => x,
            _ if a == b => a,
            _ => self.layer("LogicalAnd", &[a, b], Ty::B),
        }
    }
    pub fn bor(&mut self, a: Val, b: Val) -> Val {
        match (a, b) {
            (Val::B(true), _) | (_, Val::B(true)) => return Val::B(true),
            (Val::B(false), x) | (x, Val::B(false)) => return x,
            _ if a == b => return a,
            _ => {}
        }
        if self.bnot_of(a) == Some(b) || self.bnot_of(b) == Some(a) { return Val::B(true) }
        // (m & c) | (m & !c) => m : what re-joining the two arms of a branch produces.
        if let (Some((m, c)), Some((m2, d))) = (self.and_args(a), self.and_args(b)) {
            if m == m2 && (self.bnot_of(c) == Some(d) || self.bnot_of(d) == Some(c)) { return m }
        }
        self.layer("LogicalOr", &[a, b], Ty::B)
    }
    fn bnot_of(&self, a: Val) -> Option<Val> {
        match a { Val::N(n, _) if self.nodes[n as usize].op == Op::Layer("LogicalNot") => Some(self.nodes[n as usize].args[0]), _ => None }
    }
    fn and_args(&self, a: Val) -> Option<(Val, Val)> {
        match a { Val::N(n, _) if self.nodes[n as usize].op == Op::Layer("LogicalAnd") => { let x = &self.nodes[n as usize].args; Some((x[0], x[1])) } _ => None }
    }
    pub fn beq(&mut self, a: Val, b: Val) -> Val { let nb = self.bnot(b); self.select(a, b, nb) }

    pub fn select(&mut self, c: Val, a: Val, b: Val) -> Val {
        match (c, a, b) {
            (Val::B(true), ..) => a,
            (Val::B(false), ..) => b,
            _ if a == b => a,
            (_, Val::B(true), _) => self.bor(c, b),
            (_, Val::B(false), _) => { let n = self.bnot(c); self.band(n, b) }
            (_, _, Val::B(false)) => self.band(c, a),
            (_, _, Val::B(true)) => { let n = self.bnot(c); self.bor(n, a) }
            _ if a.ty() == Ty::B => {
                let x = self.band(c, a);
                let n = self.bnot(c);
                let y = self.band(n, b);
                self.bor(x, y)
            }
            _ => self.layer("Select", &[c, a, b], a.ty()),
        }
    }

    // ---- floats (fp16 precision on the NPU) ----
    pub fn fbin(&mut self, name: &'static str, a: Val, b: Val) -> Val {
        if let (Val::F(x), Val::F(y)) = (a, b) {
            let (x, y) = (f32::from_bits(x), f32::from_bits(y));
            match name {
                "Add" => return Val::f(x + y), "Subtract" => return Val::f(x - y),
                "Multiply" => return Val::f(x * y), "Divide" => return Val::f(x / y),
                "Minimum" => return Val::f(x.min(y)), "Maximum" => return Val::f(x.max(y)),
                "Power" => return Val::f(x.powf(y)),
                _ => {}
            }
        }
        match (name, a, b) {
            ("Add", x, Val::F(0)) | ("Add", Val::F(0), x) | ("Subtract", x, Val::F(0)) => return x,
            ("Multiply", x, Val::F(ONE)) | ("Multiply", Val::F(ONE), x) | ("Divide", x, Val::F(ONE)) => return x,
            // Ignores 0 * inf, as fast-math GPU compilers do.
            ("Multiply", _, Val::F(0)) | ("Multiply", Val::F(0), _) => return Val::F(0),
            _ => {}
        }
        // Products of derivatives fall below the fp16 range, so their scales are kept apart as the
        // outermost factor, where a later division or normalisation cancels them.
        let ((x, sx), (y, sy)) = (self.unscale(a), self.unscale(b));
        match (name, sx, sy) {
            ("Multiply", None, None) => {}
            ("Multiply", ..) => {
                let s = match (sx, sy) { (Some(s), Some(t)) => self.layer("Multiply", &[s, t], Ty::F), (s, t) => s.or(t).unwrap() };
                let p = self.fbin("Multiply", x, y);
                return if p == Val::F(0) { p } else { self.layer("Multiply", &[p, s], Ty::F) };
            }
            ("Divide", Some(s), Some(t)) if s == t => return self.fbin("Divide", x, y),
            ("Add" | "Subtract", Some(s), Some(t)) if s == t => { let r = self.fbin(name, x, y); return self.fbin("Multiply", r, s) }
            _ => {}
        }
        self.layer(name, &[a, b], Ty::F)
    }
    /// Whether `v` is a derivative scale or a product of them; always positive.
    pub fn is_scale(&self, v: Val) -> bool {
        matches!(self.as_input(v), Some(Input::Lane(LaneInput::AttrScale { .. }))) || self.float_op(v).is_some_and(|(n, a)| n == "Multiply" && a.iter().all(|a| self.is_scale(*a)))
    }
    /// Splits `x * scale`.
    pub fn unscale(&self, v: Val) -> (Val, Option<Val>) {
        if self.is_scale(v) { return (Val::F(ONE), Some(v)) }
        match self.float_op(v) { Some(("Multiply", a)) if self.is_scale(a[1]) => (a[0], Some(a[1])), _ => (v, None) }
    }
    pub fn fcmp(&mut self, name: &'static str, a: Val, b: Val) -> Val {
        if let (Val::F(x), Val::F(y)) = (a, b) {
            let (x, y) = (f32::from_bits(x), f32::from_bits(y));
            return Val::B(match name {
                "Less" => x < y, "LessEqual" => x <= y, "Greater" => x > y,
                "GreaterEqual" => x >= y, "Equal" => x == y, _ => x != y,
            });
        }
        self.layer(name, &[a, b], Ty::B)
    }
    pub fn to_f(&mut self, a: Val) -> Val { match a { Val::I(x) => Val::f(x as f32), _ => self.node(Op::Convert, vec![a], Ty::F) } }
    pub fn to_i(&mut self, a: Val) -> Val { match a { Val::F(x) => Val::I(f32::from_bits(x) as i32), _ => self.node(Op::Convert, vec![a], Ty::I) } }

    /// Matrix-vector product `m * v` (`m` is column-major). Uses a hardware NCE MatMul when `m` is
    /// uniform and `v` has at least two per-lane components.
    pub fn mat_vec(&mut self, m: &[Vec<Val>], v: &[Val]) -> Vec<Val> {
        let rows = m[0].len();
        let uniform_m = m.iter().all(|c| c.iter().all(|x| self.len(*x) == 1 && self.unscale(*x).1.is_none()));
        let active: Vec<usize> = (0..m.len()).filter(|&c| self.len(v[c]) == self.lanes && self.unscale(v[c]).1.is_none()).collect();
        if self.lanes >= 32 && rows >= 2 && uniform_m && active.len() >= 2 {
            let mut args: Vec<Val> = active.iter().map(|&c| v[c]).collect();
            for &c in &active { args.extend(&m[c]); }
            let mv = self.node(Op::MatVec { rows: rows as u32, cols: active.len() as u32 }, args, Ty::F);
            return (0..rows).map(|r| {
                let mut acc = self.node(Op::Extract(r as u32), vec![mv], Ty::F);
                for c in 0..m.len() {
                    if active.contains(&c) { continue }
                    let p = self.fbin("Multiply", m[c][r], v[c]);
                    acc = self.fbin("Add", acc, p);
                }
                acc
            }).collect();
        }
        (0..rows).map(|r| {
            let mut acc = self.fbin("Multiply", m[0][r], v[0]);
            for c in 1..m.len() { let p = self.fbin("Multiply", m[c][r], v[c]); acc = self.fbin("Add", acc, p) }
            acc
        }).collect()
    }

    // ---- output ----
    /// Lowers the graph to tensor operations. Returns them with the inputs in parameter order.
    /// `half` makes float outputs fp16.
    pub fn lower(&self, outs: &[Val], half: bool) -> (Model, Vec<Input>) {
        // Matrix entries that are all constant-index gathers from one buffer become a single Gather
        // of shape [1, cols, rows].
        let mat_gather = |args: &[Val]| -> Option<(u32, Vec<i32>)> {
            let mut buf = None;
            let mut idxs = Vec::with_capacity(args.len());
            for &a in args {
                let Val::N(gid, Ty::F) = a else { return None };
                let g = &self.nodes[gid as usize];
                if g.op != Op::Gather { return None }
                let (Val::N(b, Ty::F), Val::I(idx)) = (g.args[0], g.args[1]) else { return None };
                if let Some(prev) = buf { if prev != b { return None } } else { buf = Some(b) }
                idxs.push(idx);
            }
            buf.map(|b| (b, idxs))
        };
        let node = |v: &Val| if let Val::N(n, _) = v { Some(*n) } else { None };
        let mut live = vec![false; self.nodes.len()];
        let mut stack: Vec<u32> = outs.iter().filter_map(node).collect();
        while let Some(n) = stack.pop() {
            if std::mem::replace(&mut live[n as usize], true) { continue }
            let nd = &self.nodes[n as usize];
            if let Op::MatVec { cols, .. } = nd.op {
                if let Some((buf, _)) = mat_gather(&nd.args[cols as usize..]) {
                    stack.extend(nd.args[..cols as usize].iter().filter_map(node));
                    stack.push(buf);
                    continue;
                }
            }
            stack.extend(nd.args.iter().filter_map(node));
        }
        // The NPU is much faster on image-like 4D tensors than on long vectors, so that is what
        // per-lane values become unless something needs them as vectors. Arithmetic is fastest on
        // 128-wide rows, but gathers and small lane counts want a single column.
        let used = || self.nodes.iter().enumerate().filter(|(i, _)| live[*i]);
        let vector = self.lanes < 64 || self.lanes % 64 != 0 || used().any(|(_, n)| matches!(n.op, Op::Scatter | Op::Concat | Op::CumSum | Op::Sum | Op::Input(Input::GroupSeq { .. })));
        let mut grid = vec![false; self.nodes.len()];
        if !vector { for (i, n) in used() {
            let arg = |v: &Val| matches!(v, Val::N(m, _) if grid[*m as usize]);
            if n.op == Op::Gather && arg(&n.args[0]) { grid.fill(false); break } // reads other lanes
            grid[i] = match &n.op { Op::Input(i) => matches!(i, Input::Lane(_)), Op::Broadcast | Op::MatVec { .. } | Op::Extract(_) => true, Op::Gather => arg(&n.args[1]), _ => n.args.iter().any(arg) };
        } }
        let column = self.lanes < 256 || self.lanes % 128 != 0 || used().any(|(i, n)| n.op == Op::Gather && grid[i]);
        let lanes = self.lanes as usize;
        let dims = |i: usize| if grid[i] { if column { vec![1, 1, lanes, 1] } else { vec![1, 1, lanes / 128, 128] } } else { vec![self.nodes[i].len as usize] };

        let mut o = Lower { m: Model::default(), consts: HashMap::new(), shapes: HashMap::new(), ids: HashMap::new() };
        let (mut inputs, mut splits) = (vec![], HashMap::new());
        for (i, n) in used() {
            let (dt, shape) = (n.ty.dt(), dims(i));
            let t = match &n.op {
                Op::MatVec { rows, cols } => {
                    let (rows, cols) = (*rows as usize, *cols as usize);
                    // Join the per-lane inputs to [1, lanes, cols].
                    let v: Vec<T> = n.args[..cols].iter().map(|a| { let a = o.val(*a); o.reshape(a, &[1, lanes, 1]) }).collect();
                    let v = o.m.add("Concat", 1, &[("axis", &2)], &v, Dt::F32, &[1, lanes, cols]);
                    let m = if let Some((buf, idxs)) = mat_gather(&n.args[cols..]) {
                        let (at, axis) = (o.m.ints(&[1, cols, rows], &idxs), o.scalar(0));
                        o.m.add("Gather", 8, &[("batch_dims", &0)], &[o.ids[&buf], at, axis], Dt::F32, &[1, cols, rows])
                    } else {
                        let m: Vec<T> = n.args[cols..].iter().map(|a| o.val(*a)).collect();
                        let m = o.m.add("Concat", 1, &[("axis", &0)], &m, Dt::F32, &[cols * rows]);
                        o.reshape(m, &[1, cols, rows])
                    };
                    let p = o.m.add("MatMul", 1, &[("transpose_a", &false), ("transpose_b", &false)], &[v, m], Dt::F32, &[1, lanes, rows]);
                    let axis = o.scalar(2);
                    splits.insert(i as u32, o.m.split("Split", 1, &[("num_splits", &rows)], &[p, axis], rows, Dt::F32, &[1, lanes, 1]));
                    continue;
                }
                Op::Extract(r) => { let t = splits[&node(&n.args[0]).unwrap()][*r as usize]; o.reshape(t, &shape) }
                // Half-precision inputs widen back to f32 in the graph, which the compiler folds away.
                Op::Input(inp) => { inputs.push(inp.clone()); if inp.half() { let t = o.m.param(Dt::F16, &shape); o.m.convert(t, Dt::F32) } else {
                    let t = o.m.param(dt, &shape);
                    match inp {
                        Input::Lane(LaneInput::Global(_) | LaneInput::Group(_)) => o.m.limit(t, i32::MAX),
                        Input::Lane(LaneInput::Local(_) | LaneInput::LocalIndex | LaneInput::BatchGroup | LaneInput::Quad { .. }) | Input::GroupSeq { .. } => o.m.limit(t, self.lanes as i32),
                        _ => {}
                    }
                    t
                } }
                op => {
                    let mut args: Vec<T> = n.args.iter().map(|a| o.val(*a)).collect();
                    match op { // axis or target shape operands
                        Op::Gather | Op::Scatter | Op::CumSum => args.push(o.scalar(0)),
                        Op::Sum => args.push(o.val(Val::I(0))),
                        Op::Broadcast => args.push(o.shape(&shape)),
                        _ => {}
                    }
                    let numpy: &[(&'static str, &dyn std::fmt::Display)] = &[("auto_broadcast", &"numpy")];
                    let (kind, ver, attrs): (_, _, &[(&'static str, &dyn std::fmt::Display)]) = match op {
                        Op::Convert => { let t = o.m.convert(args[0], dt); o.ids.insert(i as u32, t); continue }
                        Op::Gather => ("Gather", 8, &[("batch_dims", &0)]),
                        Op::Scatter => ("ScatterUpdate", 3, &[]),
                        Op::Broadcast => ("Broadcast", 3, &[("mode", &"numpy")]),
                        Op::Concat => ("Concat", 1, &[("axis", &0)]),
                        Op::CumSum => ("CumSum", 3, &[("exclusive", &true), ("reverse", &false)]),
                        Op::Sum => ("ReduceSum", 1, &[("keep_dims", &true)]),
                        Op::Layer(name) => match *name {
                            "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => (*name, 13, numpy),
                            "BitwiseLeftShift" | "BitwiseRightShift" => (*name, 15, numpy),
                            "Divide" => (*name, 1, &[("auto_broadcast", &"numpy"), ("m_pythondiv", &false)]),
                            "RoundEven" => ("Round", 5, &[("mode", &"half_to_even")]),
                            _ if n.args.len() > 1 => (*name, 1, numpy),
                            _ => (*name, 1, &[]),
                        },
                        _ => unreachable!(),
                    };
                    o.m.add(kind, ver, attrs, &args, dt, &shape)
                }
            };
            o.ids.insert(i as u32, t);
        }
        for v in outs {
            let mut t = o.ids[&node(v).expect("constant outputs are handled by the host")];
            if half && v.ty() == Ty::F { t = o.m.convert(t, Dt::F16) }
            o.m.result(t);
        }
        (o.m, inputs)
    }
}

/// A model under construction, with what its constants and graph nodes became.
struct Lower { m: Model, consts: HashMap<(Val, bool), T>, shapes: HashMap<Vec<usize>, T>, ids: HashMap<u32, T> }
impl Lower {
    fn constant(&mut self, v: Val, scalar: bool) -> T {
        *self.consts.entry((v, scalar)).or_insert_with(|| {
            let b = match v { Val::I(x) => x.to_le_bytes().to_vec(), Val::F(x) => x.to_le_bytes().to_vec(), Val::B(b) => vec![b as u8], Val::N(..) => unreachable!() };
            self.m.constant(v.ty().dt(), if scalar { &[] } else { &[1] }, &b)
        })
    }
    fn val(&mut self, v: Val) -> T { if let Val::N(n, _) = v { self.ids[&n] } else { self.constant(v, false) } }
    fn scalar(&mut self, v: i32) -> T { self.constant(Val::I(v), true) }
    fn shape(&mut self, s: &[usize]) -> T { *self.shapes.entry(s.to_vec()).or_insert_with(|| self.m.ints(&[s.len()], &s.iter().map(|d| *d as i32).collect::<Vec<_>>())) }
    fn reshape(&mut self, t: T, s: &[usize]) -> T { let (to, dt) = (self.shape(s), self.m.dt(t)); self.m.add("Reshape", 1, &[("special_zero", &false)], &[t, to], dt, s) }
}
