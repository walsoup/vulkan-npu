//! Tensor graph with constant folding and hash-consing, serialised to OpenVINO IR.
//! Every node is a vector: per-lane values have length `lanes`, uniform ones length 1, and memory
//! (buffers, shared memory, textures) its own length.
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ty { I, F, B }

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

    // ---- serialisation ----
    /// Emits OpenVINO IR for `outs`. Returns (xml, weights, inputs in parameter order, layer count).
    /// `half` makes float outputs fp16.
    pub fn to_ir(&self, outs: &[Val], half: bool) -> (String, Vec<u8>, Vec<Input>, usize) {
        // Helper: if all matrix entries of a MatVec are constant-index gathers from one buffer,
        // fold them into a single Gather of shape [1, cols, rows] instead of cols*rows scalar gathers.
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
        let mut live = vec![false; self.nodes.len()];
        let mut stack: Vec<u32> = outs.iter().filter_map(|v| if let Val::N(n, _) = v { Some(*n) } else { None }).collect();
        while let Some(n) = stack.pop() {
            if std::mem::replace(&mut live[n as usize], true) { continue }
            let nd = &self.nodes[n as usize];
            if let Op::MatVec { cols, .. } = nd.op {
                if let Some((buf, _)) = mat_gather(&nd.args[cols as usize..]) {
                    stack.extend(nd.args[..cols as usize].iter().filter_map(|v| if let Val::N(m, _) = v { Some(*m) } else { None }));
                    stack.push(buf);
                    continue;
                }
            }
            stack.extend(nd.args.iter().filter_map(|v| if let Val::N(n, _) = v { Some(*n) } else { None }));
        }
        let (mut layers, mut edges, mut bin, mut inputs) = (String::new(), String::new(), vec![], vec![]);
        let mut consts: HashMap<(Val, bool), usize> = HashMap::new();
        let mut ids: HashMap<u32, usize> = HashMap::new();
        // Output port number per layer: outputs are numbered after the inputs.
        let mut ports: HashMap<usize, usize> = HashMap::new();
        let mut next = 0usize;
        let prec = |t: Ty| match t { Ty::I => ("I32", "i32"), Ty::F => ("FP32", "f32"), Ty::B => ("BOOL", "boolean") };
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
        let dims = |i: usize| if grid[i] { if column { vec![1, 1, self.lanes, 1] } else { vec![1, 1, self.lanes / 128, 128] } } else { vec![self.nodes[i].len] };
        let list = |d: &[u32]| d.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let tags = |d: &[u32]| d.iter().map(|d| format!("<dim>{d}</dim>")).collect::<String>();
        let mut shape_consts: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut shape_const = |d: &[u32], layers: &mut String, bin: &mut Vec<u8>, next: &mut usize| -> usize {
            *shape_consts.entry(d.to_vec()).or_insert_with(|| {
                while bin.len() % 4 != 0 { bin.push(0) }
                let id = *next;
                let _ = write!(layers, r#"<layer id="{id}" name="s{id}" type="Const" version="opset1"><data element_type="i32" shape="{0}" offset="{1}" size="{2}"/><output><port id="0" precision="I32"><dim>{0}</dim></port></output></layer>"#, d.len(), bin.len(), d.len() * 4);
                for x in d { bin.extend((*x as i32).to_le_bytes()) }
                *next += 1;
                id
            })
        };
        for (i, n) in self.nodes.iter().enumerate().filter(|(i, _)| live[*i]) {
            if let Op::MatVec { rows, cols } = n.op {
                let (rows, cols) = (rows as usize, cols as usize);
                let mut val_id = |a: Val, layers: &mut String, bin: &mut Vec<u8>, next: &mut usize| -> (usize, Vec<u32>) {
                    match a {
                        Val::N(m, _) => (ids[&m], dims(m as usize)),
                        c => {
                            let id = *consts.entry((c, false)).or_insert_with(|| {
                                let bytes: Vec<u8> = match c { Val::I(x) => x.to_le_bytes().to_vec(), Val::F(x) => x.to_le_bytes().to_vec(), Val::B(b) => vec![b as u8], _ => unreachable!() };
                                while bin.len() % 4 != 0 { bin.push(0) }
                                let (p, e) = prec(c.ty());
                                let id = *next;
                                let _ = write!(layers, r#"<layer id="{id}" name="c{id}" type="Const" version="opset1"><data element_type="{e}" shape="1" offset="{}" size="{}"/><output><port id="0" precision="{p}"><dim>1</dim></port></output></layer>"#, bin.len(), bytes.len());
                                bin.extend(bytes);
                                *next += 1;
                                id
                            });
                            (id, vec![1])
                        }
                    }
                };
                // Reshape each per-lane input to [1, lanes, 1] and Concat -> [1, lanes, cols].
                let sh_v1 = shape_const(&[1, self.lanes, 1], &mut layers, &mut bin, &mut next);
                let d_v1 = tags(&[1, self.lanes, 1]);
                let mut v_parts = Vec::with_capacity(cols);
                for &a in &n.args[..cols] {
                    let (src, sd) = val_id(a, &mut layers, &mut bin, &mut next);
                    let r = next; next += 1;
                    let _ = write!(layers, r#"<layer id="{r}" name="mvv{r}" type="Reshape" version="opset1"><data special_zero="false"/><input><port id="0" precision="FP32">{}</port><port id="1" precision="I32"><dim>3</dim></port></input><output><port id="2" precision="FP32">{d_v1}</port></output></layer>"#, tags(&sd));
                    let _ = write!(edges, r#"<edge from-layer="{src}" from-port="{}" to-layer="{r}" to-port="0"/><edge from-layer="{sh_v1}" from-port="0" to-layer="{r}" to-port="1"/>"#, ports.get(&src).copied().unwrap_or(0));
                    ports.insert(r, 2);
                    v_parts.push(r);
                }
                let v_cat = next; next += 1;
                let d_vc = tags(&[1, self.lanes, cols as u32]);
                let _ = write!(layers, r#"<layer id="{v_cat}" name="mvc{v_cat}" type="Concat" version="opset1"><data axis="2"/><input>"#);
                for (k, &vp) in v_parts.iter().enumerate() {
                    let _ = write!(layers, r#"<port id="{k}" precision="FP32">{d_v1}</port>"#);
                    let _ = write!(edges, r#"<edge from-layer="{vp}" from-port="2" to-layer="{v_cat}" to-port="{k}"/>"#);
                }
                let _ = write!(layers, r#"</input><output><port id="{cols}" precision="FP32">{d_vc}</port></output></layer>"#);
                ports.insert(v_cat, cols);
                // Build [1, cols, rows] matrix tensor: either one Gather from a uniform buffer, or Concat+Reshape.
                let d_m = tags(&[1, cols as u32, rows as u32]);
                let m_res = if let Some((buf, idxs)) = mat_gather(&n.args[cols..]) {
                    while bin.len() % 4 != 0 { bin.push(0) }
                    let idx_c = next; next += 1;
                    let _ = write!(layers, r#"<layer id="{idx_c}" name="mi{idx_c}" type="Const" version="opset1"><data element_type="i32" shape="1,{cols},{rows}" offset="{}" size="{}"/><output><port id="0" precision="I32">{d_m}</port></output></layer>"#, bin.len(), idxs.len() * 4);
                    for x in &idxs { bin.extend(x.to_le_bytes()) }
                    let ax0 = *consts.entry((Val::I(0), true)).or_insert_with(|| {
                        while bin.len() % 4 != 0 { bin.push(0) }
                        let id = next; next += 1;
                        let _ = write!(layers, r#"<layer id="{id}" name="c{id}" type="Const" version="opset1"><data element_type="i32" shape="" offset="{}" size="4"/><output><port id="0" precision="I32"></port></output></layer>"#, bin.len());
                        bin.extend(0i32.to_le_bytes());
                        id
                    });
                    let bsrc = ids[&buf];
                    let bd = tags(&dims(buf as usize));
                    let g = next; next += 1;
                    let _ = write!(layers, r#"<layer id="{g}" name="mg{g}" type="Gather" version="opset8"><data batch_dims="0"/><input><port id="0" precision="FP32">{bd}</port><port id="1" precision="I32">{d_m}</port><port id="2" precision="I32"></port></input><output><port id="3" precision="FP32">{d_m}</port></output></layer>"#);
                    let _ = write!(edges, r#"<edge from-layer="{bsrc}" from-port="{}" to-layer="{g}" to-port="0"/><edge from-layer="{idx_c}" from-port="0" to-layer="{g}" to-port="1"/><edge from-layer="{ax0}" from-port="0" to-layer="{g}" to-port="2"/>"#, ports.get(&bsrc).copied().unwrap_or(0));
                    ports.insert(g, 3);
                    g
                } else {
                    let m_cat = next; next += 1;
                    let m_len = cols * rows;
                    let _ = write!(layers, r#"<layer id="{m_cat}" name="mvm{m_cat}" type="Concat" version="opset1"><data axis="0"/><input>"#);
                    for (k, &a) in n.args[cols..].iter().enumerate() {
                        let (src, _) = val_id(a, &mut layers, &mut bin, &mut next);
                        let _ = write!(layers, r#"<port id="{k}" precision="FP32"><dim>1</dim></port>"#);
                        let _ = write!(edges, r#"<edge from-layer="{src}" from-port="{}" to-layer="{m_cat}" to-port="{k}"/>"#, ports.get(&src).copied().unwrap_or(0));
                    }
                    let _ = write!(layers, r#"</input><output><port id="{m_len}" precision="FP32"><dim>{m_len}</dim></port></output></layer>"#);
                    ports.insert(m_cat, m_len);
                    let sh_m = shape_const(&[1, cols as u32, rows as u32], &mut layers, &mut bin, &mut next);
                    let r = next; next += 1;
                    let _ = write!(layers, r#"<layer id="{r}" name="mvr{r}" type="Reshape" version="opset1"><data special_zero="false"/><input><port id="0" precision="FP32"><dim>{m_len}</dim></port><port id="1" precision="I32"><dim>3</dim></port></input><output><port id="2" precision="FP32">{d_m}</port></output></layer>"#);
                    let _ = write!(edges, r#"<edge from-layer="{m_cat}" from-port="{m_len}" to-layer="{r}" to-port="0"/><edge from-layer="{sh_m}" from-port="0" to-layer="{r}" to-port="1"/>"#);
                    ports.insert(r, 2);
                    r
                };
                // MatMul: [1, lanes, cols] x [1, cols, rows] -> [1, lanes, rows].
                let mm = next; next += 1;
                let d_o = tags(&[1, self.lanes, rows as u32]);
                let _ = write!(layers, r#"<layer id="{mm}" name="mm{mm}" type="MatMul" version="opset1"><data transpose_a="false" transpose_b="false"/><input><port id="0" precision="FP32">{d_vc}</port><port id="1" precision="FP32">{d_m}</port></input><output><port id="2" precision="FP32">{d_o}</port></output></layer>"#);
                let _ = write!(edges, r#"<edge from-layer="{v_cat}" from-port="{cols}" to-layer="{mm}" to-port="0"/><edge from-layer="{m_res}" from-port="{}" to-layer="{mm}" to-port="1"/>"#, ports[&m_res]);
                ports.insert(mm, 2);
                // Split along axis 2 into `rows` outputs of [1, lanes, 1].
                let ax2 = *consts.entry((Val::I(2), true)).or_insert_with(|| {
                    while bin.len() % 4 != 0 { bin.push(0) }
                    let id = next; next += 1;
                    let _ = write!(layers, r#"<layer id="{id}" name="c{id}" type="Const" version="opset1"><data element_type="i32" shape="" offset="{}" size="4"/><output><port id="0" precision="I32"></port></output></layer>"#, bin.len());
                    bin.extend(2i32.to_le_bytes());
                    id
                });
                let sp = next; next += 1;
                let _ = write!(layers, r#"<layer id="{sp}" name="sp{sp}" type="Split" version="opset1"><data num_splits="{rows}"/><input><port id="0" precision="FP32">{d_o}</port><port id="1" precision="I32"></port></input><output>"#);
                for r in 0..rows { let _ = write!(layers, r#"<port id="{}" precision="FP32">{d_v1}</port>"#, 2 + r); }
                let _ = write!(layers, "</output></layer>");
                let _ = write!(edges, r#"<edge from-layer="{mm}" from-port="2" to-layer="{sp}" to-port="0"/><edge from-layer="{ax2}" from-port="0" to-layer="{sp}" to-port="1"/>"#);
                ids.insert(i as u32, sp);
                continue;
            }
            if let Op::Extract(r) = n.op {
                let Val::N(m, _) = n.args[0] else { unreachable!() };
                let sp = ids[&m];
                let d_out = dims(i);
                let sh_o = shape_const(&d_out, &mut layers, &mut bin, &mut next);
                let id = next; next += 1;
                let _ = write!(layers, r#"<layer id="{id}" name="ex{i}" type="Reshape" version="opset1"><data special_zero="false"/><input><port id="0" precision="FP32">{}</port><port id="1" precision="I32"><dim>{}</dim></port></input><output><port id="2" precision="FP32">{}</port></output></layer>"#, tags(&[1, self.lanes, 1]), d_out.len(), tags(&d_out));
                let _ = write!(edges, r#"<edge from-layer="{sp}" from-port="{}" to-layer="{id}" to-port="0"/><edge from-layer="{sh_o}" from-port="0" to-layer="{id}" to-port="1"/>"#, 2 + r as usize);
                ports.insert(id, 2);
                ids.insert(i as u32, id);
                continue;
            }
            let mut args: Vec<(usize, Ty, Vec<u32>)> = vec![];
            let mut operands: Vec<(Val, bool)> = n.args.iter().map(|a| (*a, false)).collect();
            match n.op { // axis or target shape operands
                Op::Gather | Op::Scatter | Op::CumSum => operands.push((Val::I(0), true)),
                Op::Sum => operands.push((Val::I(0), false)),
                _ => {}
            }
            for (a, scalar) in operands {
                args.push(match a {
                    Val::N(m, t) => (ids[&m], t, dims(m as usize)),
                    c => {
                        let id = *consts.entry((c, scalar)).or_insert_with(|| {
                            let bytes: Vec<u8> = match c { Val::I(x) => x.to_le_bytes().to_vec(), Val::F(x) => x.to_le_bytes().to_vec(), Val::B(b) => vec![b as u8], _ => unreachable!() };
                            while bin.len() % 4 != 0 { bin.push(0) }
                            let (p, e) = prec(c.ty());
                            let (shape, dim) = if scalar { ("", "") } else { ("1", "<dim>1</dim>") };
                            let _ = write!(layers, r#"<layer id="{next}" name="c{next}" type="Const" version="opset1"><data element_type="{e}" shape="{shape}" offset="{}" size="{}"/><output><port id="0" precision="{p}">{dim}</port></output></layer>"#, bin.len(), bytes.len());
                            bin.extend(bytes);
                            next += 1;
                            next - 1
                        });
                        (id, c.ty(), if scalar { vec![] } else { vec![1] })
                    }
                });
            }
            if n.op == Op::Broadcast { // target shape
                let d = dims(i);
                while bin.len() % 4 != 0 { bin.push(0) }
                let _ = write!(layers, r#"<layer id="{next}" name="s{next}" type="Const" version="opset1"><data element_type="i32" shape="{0}" offset="{1}" size="{2}"/><output><port id="0" precision="I32"><dim>{0}</dim></port></output></layer>"#, d.len(), bin.len(), d.len() * 4);
                for x in &d { bin.extend((*x as i32).to_le_bytes()) }
                args.push((next, Ty::I, vec![d.len() as u32]));
                next += 1;
            }
            let (p, e) = prec(n.ty);
            // Half-precision inputs widen back to f32 in the graph, which the compiler folds away.
            if let Op::Input(inp) = &n.op { if inp.half() {
                let (s, d) = (list(&dims(i)), tags(&dims(i)));
                let _ = write!(layers, r#"<layer id="{next}" name="n{i}h" type="Parameter" version="opset1"><data shape="{s}" element_type="f16"/><output><port id="0" precision="FP16">{d}</port></output></layer>"#);
                let _ = write!(layers, r#"<layer id="{0}" name="n{i}" type="Convert" version="opset1"><data destination_type="f32"/><input><port id="0" precision="FP16">{d}</port></input><output><port id="1" precision="FP32">{d}</port></output></layer>"#, next + 1);
                let _ = write!(edges, r#"<edge from-layer="{next}" from-port="0" to-layer="{}" to-port="0"/>"#, next + 1);
                inputs.push(inp.clone());
                ports.insert(next + 1, 1);
                ids.insert(i as u32, next + 1);
                next += 2;
                continue;
            } }
            let (kind, ver, data) = match &n.op {
                Op::Input(inp) => { inputs.push(inp.clone()); ("Parameter", 1, format!(r#"<data shape="{}" element_type="{e}"/>"#, list(&dims(i)))) }
                Op::Convert => ("Convert", 1, format!(r#"<data destination_type="{e}"/>"#)),
                Op::Gather => ("Gather", 8, r#"<data batch_dims="0"/>"#.into()),
                Op::Scatter => ("ScatterUpdate", 3, String::new()),
                Op::Broadcast => ("Broadcast", 3, r#"<data mode="numpy"/>"#.into()),
                Op::Concat => ("Concat", 1, r#"<data axis="0"/>"#.into()),
                Op::CumSum => ("CumSum", 3, r#"<data exclusive="true" reverse="false"/>"#.into()),
                Op::Sum => ("ReduceSum", 1, r#"<data keep_dims="true"/>"#.into()),
                Op::MatVec { .. } | Op::Extract(_) => unreachable!(),
                Op::Layer(name) => match *name {
                    "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" => (*name, 13, r#"<data auto_broadcast="numpy"/>"#.into()),
                    "BitwiseLeftShift" | "BitwiseRightShift" => (*name, 15, r#"<data auto_broadcast="numpy"/>"#.into()),
                    "Divide" => (*name, 1, r#"<data auto_broadcast="numpy" m_pythondiv="false"/>"#.into()),
                    "RoundEven" => ("Round", 5, r#"<data mode="half_to_even"/>"#.into()),
                    _ if n.args.len() > 1 => (*name, 1, r#"<data auto_broadcast="numpy"/>"#.into()),
                    _ => (*name, 1, String::new()),
                },
            };
            let _ = write!(layers, r#"<layer id="{next}" name="n{i}" type="{kind}" version="opset{ver}">{data}"#);
            if !args.is_empty() {
                layers.push_str("<input>");
                for (k, (src, t, d)) in args.iter().enumerate() {
                    let d = tags(d);
                    let _ = write!(layers, r#"<port id="{k}" precision="{}">{d}</port>"#, prec(*t).0);
                    let _ = write!(edges, r#"<edge from-layer="{src}" from-port="{}" to-layer="{next}" to-port="{k}"/>"#, ports.get(src).copied().unwrap_or(0));
                }
                layers.push_str("</input>");
            }
            let _ = write!(layers, r#"<output><port id="{}" precision="{p}">{}</port></output></layer>"#, args.len(), tags(&dims(i)));
            ports.insert(next, args.len());
            ids.insert(i as u32, next);
            next += 1;
        }
        for (k, o) in outs.iter().enumerate() {
            let Val::N(n, t) = o else { unreachable!("constant outputs are handled by the host") };
            let (mut src, d, mut p) = (ids[n], tags(&dims(*n as usize)), prec(*t).0);
            if half && *t == Ty::F {
                let _ = write!(layers, r#"<layer id="{next}" name="h{k}" type="Convert" version="opset1"><data destination_type="f16"/><input><port id="0" precision="FP32">{d}</port></input><output><port id="1" precision="FP16">{d}</port></output></layer>"#);
                let _ = write!(edges, r#"<edge from-layer="{src}" from-port="{}" to-layer="{next}" to-port="0"/>"#, ports.get(&src).copied().unwrap_or(0));
                ports.insert(next, 1);
                (src, p) = (next, "FP16");
                next += 1;
            }
            let _ = write!(layers, r#"<layer id="{next}" name="r{k}" type="Result" version="opset1"><input><port id="0" precision="{p}">{d}</port></input></layer>"#);
            let _ = write!(edges, r#"<edge from-layer="{src}" from-port="{}" to-layer="{next}" to-port="0"/>"#, ports.get(&src).copied().unwrap_or(0));
            next += 1;
        }
        (format!(r#"<?xml version="1.0"?><net name="shader" version="11"><layers>{layers}</layers><edges>{}</edges></net>"#, edges), bin, inputs, next)
    }
}
