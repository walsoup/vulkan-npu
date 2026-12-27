//! What the world is made of: convex solids given as planes, and pixel text. These become constants
//! in the graph.
pub type V3 = [f32; 3];
#[derive(Clone, Copy)]
pub struct Face { pub n: V3, pub d: f32, pub rgb: V3 }
/// A convex solid: the inside of `FACES` planes. `obj` is the slot of the object it belongs to.
pub struct Solid { pub obj: usize, pub spin: bool, pub faces: [Face; FACES] }
pub const FACES: usize = 6;

pub const FOG: V3 = [0.98, 0.76, 0.62];
pub fn fog(z: f32) -> f32 { ((z - FOG_NEAR) / (FOG_FAR - FOG_NEAR)).clamp(0.0, 1.0) }
pub const FOG_NEAR: f32 = 18.0;
pub const FOG_FAR: f32 = 88.0;

fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn unit(a: V3) -> V3 { let l = dot(a, a).sqrt(); a.map(|x| x / l) }
fn face(n: V3, d: f32, base: V3) -> Face {
    let l = dot(n, n).sqrt();
    let n = unit(n);
    // Warm key light from behind the left shoulder, cool fill from above.
    let (key, fill) = (dot(n, unit([-0.65, 0.6, -0.5])).max(0.0), n[1] * 0.5 + 0.5);
    let light = [0.38 + 0.72 * key + 0.10 * fill, 0.38 + 0.62 * key + 0.14 * fill, 0.46 + 0.46 * key + 0.22 * fill];
    Face { n, d: d / l, rgb: std::array::from_fn(|i| (base[i] * light[i]).min(1.0)) }
}
/// A box with freely placed corners: `p[i]` has bit 0 = +x, bit 1 = +y, bit 2 = +z.
fn hexa(p: [V3; 8], rgb: V3) -> [Face; FACES] {
    let mid: V3 = std::array::from_fn(|i| p.iter().map(|p| p[i]).sum::<f32>() / 8.0);
    [[0, 2, 4, 6], [1, 3, 5, 7], [0, 1, 4, 5], [2, 3, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]].map(|q| {
        let (a, b) = (sub(p[q[3]], p[q[0]]), sub(p[q[2]], p[q[1]])); // the diagonals
        let mut n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let c: V3 = std::array::from_fn(|i| q.iter().map(|j| p[*j][i]).sum::<f32>() / 4.0);
        if dot(n, sub(c, mid)) < 0.0 { n = n.map(|x| -x) }
        face(n, dot(n, c), rgb)
    })
}
fn block(lo: V3, hi: V3, rgb: V3) -> [Face; FACES] { hexa(std::array::from_fn(|i| std::array::from_fn(|a| if i >> a & 1 == 1 { hi[a] } else { lo[a] })), rgb) }
/// A five-sided cone standing at height `y0`.
fn cone(r: f32, y0: f32, y1: f32, turn: f32, rgb: V3) -> [Face; FACES] {
    std::array::from_fn(|i| {
        if i == 5 { return face([0.0, -1.0, 0.0], -y0, rgb) }
        let a = turn + i as f32 * std::f32::consts::TAU / 5.0;
        let (h, r) = (y1 - y0, r * 0.809);
        face([a.cos() * h, r, a.sin() * h], r * y1, rgb)
    })
}

/// Objects in a row of the world: two trees beside the track, then two trees, a rock and a crystal
/// on it. The number is the radius of the object's shadow.
pub const SHADOWS: [f32; 6] = [1.3, 1.3, 1.2, 1.2, 1.3, 0.6];
/// Later solids of an object are drawn over earlier ones.
pub fn row_solids() -> Vec<Solid> {
    let mut v = vec![];
    let mut add = |obj, spin, faces| v.push(Solid { obj, spin, faces });
    for (obj, turn, low, high) in [(0, 0.3, [0.20, 0.50, 0.42], [0.26, 0.60, 0.46]), (1, 1.0, [0.17, 0.46, 0.44], [0.22, 0.55, 0.50])] {
        add(obj, false, cone(1.45, 0.0, 2.5, turn, low));
        add(obj, false, cone(1.05, 1.5, 3.7, turn + 0.5, high));
    }
    for (obj, turn, low, high) in [(2, 0.1, [0.86, 0.42, 0.24], [0.96, 0.56, 0.26]), (3, 0.8, [0.24, 0.62, 0.42], [0.36, 0.72, 0.44])] {
        add(obj, false, block([-0.2, 0.0, -0.2], [0.2, 1.0, 0.2], [0.50, 0.34, 0.28]));
        add(obj, false, cone(1.4, 0.75, 2.7, turn, low));
        add(obj, false, cone(1.0, 1.75, 3.8, turn + 0.6, high));
    }
    add(4, false, hexa([[-1.2, 0.0, -0.9], [1.3, 0.0, -1.0], [-0.7, 1.0, -0.4], [0.5, 1.35, -0.5], [-1.1, 0.0, 0.9], [1.1, 0.0, 0.9], [-0.6, 1.1, 0.5], [0.4, 1.2, 0.4]], [0.62, 0.58, 0.66]));
    // Two three-sided pyramids, base to base.
    add(5, true, std::array::from_fn(|i| {
        let a = (i % 3) as f32 * std::f32::consts::TAU / 3.0;
        let y = if i < 3 { 0.45 } else { -0.45 };
        let c = [0.55, 1.0, 1.15, 0.45, 0.8, 1.0][i];
        let f = face([a.cos() * 0.9, y, a.sin() * 0.9], 0.36 + y * 1.3, [0.3, 0.9, 1.0]);
        Face { rgb: [0.30 * c, 0.86 * c, 1.0 * c].map(|x: f32| x.min(1.0)), ..f }
    }));
    v
}
/// The ship, around its own centre, nose towards +z.
pub fn ship_solids() -> Vec<Solid> {
    let (white, red, glass) = ([0.98, 0.95, 0.92], [0.93, 0.28, 0.27], [0.20, 0.28, 0.46]);
    let wing = |s: f32| {
        let p = |x: f32, y: f32, z: f32| [x * s, y, z];
        hexa([p(0.2, -0.13, -0.85), p(1.45, 0.06, -1.05), p(0.2, 0.05, -0.85), p(1.45, 0.12, -1.05), p(0.2, -0.13, 0.55), p(1.45, 0.06, -0.55), p(0.2, 0.05, 0.55), p(1.45, 0.12, -0.55)], red)
    };
    let glow = |x: f32| {
        let mut f = block([x - 0.11, -0.10, -1.22], [x + 0.11, 0.12, -0.9], [1.0; 3]);
        for f in &mut f { f.rgb = [1.0, 0.86, 0.42] }
        f
    };
    [
        wing(-1.0), wing(1.0),
        hexa([[-0.34, -0.22, -1.0], [0.34, -0.22, -1.0], [-0.26, 0.26, -1.0], [0.26, 0.26, -1.0], [-0.07, -0.14, 1.6], [0.07, -0.14, 1.6], [-0.05, -0.02, 1.6], [0.05, -0.02, 1.6]], white),
        glow(-0.17), glow(0.17),
        hexa([[-0.17, 0.12, -0.3], [0.17, 0.12, -0.3], [-0.11, 0.42, -0.2], [0.11, 0.42, -0.2], [-0.12, 0.05, 0.75], [0.12, 0.05, 0.75], [-0.08, 0.16, 0.65], [0.08, 0.16, 0.65]], glass),
        hexa([[-0.06, 0.2, -1.1], [0.06, 0.2, -1.1], [-0.03, 0.85, -1.25], [0.03, 0.85, -1.25], [-0.06, 0.2, -0.3], [0.06, 0.2, -0.3], [-0.03, 0.85, -0.85], [0.03, 0.85, -0.85]], red),
    ].into_iter().map(|faces| Solid { obj: 0, spin: false, faces }).collect()
}

/// Rays, in the units of the camera: x right, v up, depth 1.
pub fn sky(u: f32, v: f32) -> V3 {
    let mix = |a: V3, b: V3, t: f32| -> V3 { std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0)) };
    let mut c = mix(FOG, [0.95, 0.52, 0.52], v / 0.14);
    c = mix(c, [0.40, 0.34, 0.62], (v - 0.10) / 0.26);
    // An eight-sided sun.
    let (x, y) = ((u - 0.22).abs(), (v - 0.13).abs());
    if x.max(y).max((x + y) * 0.7071) < 0.085 { c = [1.0, 0.95, 0.78] }
    // Two ranges of mountains, each peak with a lit and a shaded side.
    for (far, peaks) in [(0.55, &[(-0.75, 0.13, 0.30), (-0.33, 0.17, 0.36), (0.02, 0.10, 0.26), (0.40, 0.14, 0.30), (0.78, 0.19, 0.38)][..]), (0.2, &[(-0.95, 0.12, 0.34), (-0.52, 0.09, 0.22), (-0.16, 0.06, 0.20), (0.60, 0.08, 0.24), (1.0, 0.12, 0.30)])] {
        for &(cu, h, w) in peaks {
            let d = u - cu;
            if v < h * (1.0 - d.abs() / w) {
                let ridge = d + 0.25 * (h - v) * if (v * 60.0).rem_euclid(2.0) < 1.0 { 1.0 } else { 0.4 };
                let base = if ridge < 0.0 { [0.66, 0.46, 0.60] } else { [0.44, 0.33, 0.54] };
                c = mix(mix(base, FOG, far), FOG, 1.0 - v / 0.10);
            }
        }
    }
    c
}

const FONT: &[(char, [u8; 7])] = &[
    ('0', [14, 17, 19, 21, 25, 17, 14]), ('1', [4, 12, 4, 4, 4, 4, 14]), ('2', [14, 17, 1, 6, 8, 16, 31]), ('3', [14, 17, 1, 6, 1, 17, 14]), ('4', [2, 6, 10, 18, 31, 2, 2]),
    ('5', [31, 16, 30, 1, 1, 17, 14]), ('6', [6, 8, 16, 30, 17, 17, 14]), ('7', [31, 1, 2, 4, 8, 8, 8]), ('8', [14, 17, 17, 14, 17, 17, 14]), ('9', [14, 17, 17, 15, 1, 2, 12]),
    ('A', [14, 17, 17, 31, 17, 17, 17]), ('B', [30, 17, 17, 30, 17, 17, 30]), ('C', [14, 17, 16, 16, 16, 17, 14]), ('D', [30, 17, 17, 17, 17, 17, 30]), ('E', [31, 16, 16, 30, 16, 16, 31]),
    ('G', [14, 17, 16, 23, 17, 17, 15]), ('H', [17, 17, 17, 31, 17, 17, 17]), ('I', [14, 4, 4, 4, 4, 4, 14]), ('L', [16, 16, 16, 16, 16, 16, 31]), ('M', [17, 27, 21, 21, 17, 17, 17]),
    ('N', [17, 25, 21, 19, 17, 17, 17]), ('O', [14, 17, 17, 17, 17, 17, 14]), ('P', [30, 17, 17, 30, 16, 16, 16]), ('R', [30, 17, 17, 30, 20, 18, 17]), ('S', [15, 16, 16, 14, 1, 1, 30]),
    ('T', [31, 4, 4, 4, 4, 4, 4]), ('U', [17, 17, 17, 17, 17, 17, 14]), ('V', [17, 17, 17, 17, 17, 10, 4]), ('W', [17, 17, 17, 21, 21, 27, 17]), ('Y', [17, 17, 10, 4, 4, 4, 4]),
];
/// A strip of the screen that text is stamped into: +1 on the letters, negative around them.
pub struct Strip { pub w: usize, pub h: usize, pub px: Vec<f32> }
impl Strip {
    pub fn new(w: usize, h: usize) -> Strip { Strip { w, h, px: vec![0.0; w * h] } }
    pub fn width(s: &str, scale: usize) -> usize { s.len() * 6 * scale - scale }
    pub fn text(mut self, x: usize, y: usize, scale: usize, s: &str) -> Strip {
        let mut ink = vec![];
        for (i, c) in s.chars().enumerate() {
            let Some((_, rows)) = FONT.iter().find(|f| f.0 == c) else { continue };
            for a in 0..7 * scale { for b in 0..5 * scale { if rows[a / scale] >> (4 - b / scale) & 1 == 1 { ink.push((x + i * 6 * scale + b, y + a)) } } }
        }
        let o = scale.div_ceil(2) as isize;
        for &(x, y) in &ink { for dy in -o..=o { for dx in -o..=o {
            let (x, y) = (x as isize + dx, y as isize + dy);
            if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h { self.px[y as usize * self.w + x as usize] = -0.55 }
        } } }
        for (x, y) in ink { if x < self.w && y < self.h { self.px[y * self.w + x] = 1.0 } }
        self
    }
    pub fn centred(self, y: usize, scale: usize, s: &str) -> Strip { let x = (self.w - Strip::width(s, scale)) / 2; self.text(x, y, scale, s) }
}
