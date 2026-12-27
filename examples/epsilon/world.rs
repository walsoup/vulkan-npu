//! What the world looks like: the shapes of its people and things, where they stand, the ground and
//! the skies. All of it becomes constant weights.
use crate::story::{entities, Entity, Kind, KINDS};

pub type V3 = [f32; 3];
#[derive(Clone, Copy)]
pub struct Face { pub n: V3, pub d: f32, pub rgb: V3, pub base: V3, pub glows: bool }
pub const FACES: usize = 6;
/// A convex solid as six planes: left, right, bottom, top, front (towards the camera), back.
pub type Solid = [Face; FACES];

pub const PARTS: usize = 4;
pub const ROWS: usize = 62;
pub const COLS: usize = 5;
/// Size of a row, and of a triangle pair of the ground.
pub const GAP: f32 = 4.0;
pub const CELL: f32 = 2.0;
pub const CELLS_X: usize = 24;
pub const MOODS: usize = 5;
pub const FOG: [V3; MOODS] = [[0.98, 0.76, 0.62], [0.44, 0.68, 0.66], [0.55, 0.60, 0.88], [0.46, 0.28, 0.42], [1.0, 0.82, 0.74]];
/// How much of red, green and blue is left in the light of each region.
pub const TINT: [V3; MOODS] = [[1.0, 0.97, 0.95], [0.80, 1.0, 0.95], [0.82, 0.88, 1.12], [0.98, 0.80, 0.94], [1.06, 1.0, 0.98]];

fn dot(a: V3, b: V3) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn mix(a: V3, b: V3, t: f32) -> V3 { std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t.clamp(0.0, 1.0)) }
/// Warm key light from the upper left, cool fill from above.
pub const LIGHT: V3 = [-0.64, 0.59, -0.49];
fn lit(n: V3, base: V3) -> V3 {
    let (key, fill) = (dot(n, LIGHT).max(0.0), n[1] * 0.5 + 0.5);
    std::array::from_fn(|i| (base[i] * [0.42 + 0.68 * key + 0.10 * fill, 0.42 + 0.58 * key + 0.14 * fill, 0.50 + 0.42 * key + 0.20 * fill][i]).min(1.0))
}
/// A box with freely placed corners: `p[i]` has bit 0 = +x, bit 1 = +y, bit 2 = +z.
fn hexa(p: [V3; 8], rgb: V3) -> Solid {
    let mid: V3 = std::array::from_fn(|i| p.iter().map(|p| p[i]).sum::<f32>() / 8.0);
    [[0, 2, 4, 6], [1, 3, 5, 7], [0, 1, 4, 5], [2, 3, 6, 7], [0, 1, 2, 3], [4, 5, 6, 7]].map(|q| {
        let (a, b) = (sub(p[q[3]], p[q[0]]), sub(p[q[2]], p[q[1]]));
        let mut n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let l = dot(n, n).sqrt();
        n = n.map(|x| x / l);
        let c: V3 = std::array::from_fn(|i| q.iter().map(|j| p[*j][i]).sum::<f32>() / 4.0);
        if dot(n, sub(c, mid)) < 0.0 { n = n.map(|x| -x) }
        Face { n, d: dot(n, c), rgb: lit(n, rgb), base: rgb, glows: false }
    })
}
/// A box around (x, z) that goes from half-sizes `a` at height `y0` to `b` at `y1`, turned by `turn`,
/// its top moved by `lean`.
fn taper([x, z]: [f32; 2], [y0, y1]: [f32; 2], a: [f32; 2], b: [f32; 2], turn: f32, lean: [f32; 2], rgb: V3) -> Solid {
    hexa(std::array::from_fn(|i| {
        let sign = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
        let (half, y, lean) = if i & 2 == 0 { (a, y0, [0.0; 2]) } else { (b, y1, lean) };
        let (dx, dz) = (half[0] * sign(0), half[1] * sign(2));
        [x + lean[0] + dx * turn.cos() + dz * turn.sin(), y, z + lean[1] - dx * turn.sin() + dz * turn.cos()]
    }), rgb)
}
fn boxy(c: [f32; 2], y: [f32; 2], half: [f32; 2], rgb: V3) -> Solid { taper(c, y, half, half, 0.0, [0.0; 2], rgb) }
fn glow(mut s: Solid, rgb: V3) -> Solid { for (i, f) in s.iter_mut().enumerate() { f.rgb = rgb.map(|c| (c * [0.86, 0.92, 0.8, 1.0, 1.0, 0.9][i]).min(1.0)); (f.base, f.glows) = (f.rgb, true) } s }

const DARK: V3 = [0.13, 0.12, 0.20];
const WOOD: V3 = [0.50, 0.34, 0.28];
/// The parts of a thing. Later ones are drawn over earlier ones.
fn shape(kind: Kind) -> Vec<Solid> {
    let o = [0.0, 0.0];
    let eyes = |y: f32, z: f32, half: f32| glow(boxy([0.0, z], [y, y + 0.16], [half, 0.05], DARK), DARK);
    let tree = |r: f32, h: f32, turn: f32, c: [V3; 3]| vec![
        taper(o, [0.0, h * 0.42], [r, r], [r * 0.42, r * 0.42], turn, o, c[0]), taper(o, [h * 0.30, h * 0.72], [r * 0.80, r * 0.80], [r * 0.30, r * 0.30], turn + 0.35, o, c[1]),
        taper(o, [h * 0.60, h], [r * 0.58, r * 0.58], [0.04, 0.04], turn, o, c[2]),
    ];
    let ball = |c: [V3; 2]| vec![
        boxy(o, [0.0, 1.2], [0.17, 0.17], WOOD), taper([0.55, 0.1], [1.5, 2.3], [0.55, 0.5], [0.3, 0.3], 0.3, o, c[1]),
        taper(o, [0.95, 1.75], [0.65, 0.65], [1.25, 1.2], 0.25, o, c[0]), taper(o, [1.75, 3.1], [1.25, 1.2], [0.5, 0.5], 0.25, o, c[1]),
    ];
    let house = |wall: V3, roof: V3| vec![
        boxy([0.9, 0.5], [2.4, 3.9], [0.22, 0.22], [0.62, 0.50, 0.50]), boxy(o, [0.0, 2.0], [1.5, 1.2], wall),
        taper(o, [2.0, 3.5], [1.8, 1.5], [1.55, 0.05], 0.0, o, roof), glow(boxy([0.0, -1.2], [0.0, 1.15], [0.36, 0.06], WOOD), [1.0, 0.80, 0.42]),
    ];
    match kind {
        Kind::Pine => tree(1.15, 3.2, 0.3, [[0.17, 0.44, 0.42], [0.21, 0.52, 0.45], [0.27, 0.61, 0.48]]),
        Kind::PineTall => tree(1.25, 4.4, -0.25, [[0.15, 0.38, 0.42], [0.18, 0.46, 0.47], [0.23, 0.55, 0.52]]),
        Kind::Maple => ball([[0.80, 0.36, 0.24], [0.95, 0.54, 0.27]]),
        Kind::Blossom => ball([[0.90, 0.52, 0.64], [1.0, 0.72, 0.80]]),
        Kind::Poplar => vec![boxy(o, [0.0, 0.8], [0.14, 0.14], WOOD), taper(o, [0.5, 1.5], [0.4, 0.4], [0.72, 0.72], 0.2, o, [0.34, 0.56, 0.34]), taper(o, [1.5, 4.1], [0.72, 0.72], [0.1, 0.1], 0.2, o, [0.46, 0.68, 0.38])],
        Kind::Rock => vec![taper(o, [0.0, 1.1], [1.1, 0.8], [0.5, 0.4], 0.2, [0.15, 0.1], [0.60, 0.56, 0.66]), taper([-0.95, -0.4], [0.0, 0.55], [0.5, 0.45], [0.25, 0.2], -0.3, o, [0.66, 0.60, 0.68])],
        Kind::Crystal => vec![taper([0.5, 0.2], [0.0, 1.6], [0.32, 0.3], [0.04, 0.04], 0.2, [0.35, 0.0], [0.42, 0.62, 0.98]), taper([-0.45, 0.1], [0.0, 1.3], [0.28, 0.28], [0.04, 0.04], -0.2, [-0.3, 0.0], [0.62, 0.52, 0.98]), taper(o, [0.0, 2.5], [0.42, 0.4], [0.05, 0.05], 0.3, o, [0.50, 0.80, 1.0])],
        Kind::HouseRed => house([0.94, 0.84, 0.74], [0.84, 0.34, 0.30]),
        Kind::HouseBlue => house([0.90, 0.86, 0.82], [0.30, 0.42, 0.66]),
        Kind::Lamp => vec![boxy(o, [0.0, 2.3], [0.08, 0.08], DARK), glow(taper(o, [2.3, 2.8], [0.2, 0.2], [0.28, 0.28], 0.0, o, DARK), [1.0, 0.88, 0.48]), taper(o, [2.8, 3.1], [0.36, 0.36], [0.05, 0.05], 0.0, o, DARK)],
        Kind::Stump => vec![taper(o, [0.0, 0.7], [0.62, 0.6], [0.5, 0.5], 0.25, o, [0.44, 0.32, 0.34]), glow(taper(o, [0.7, 0.74], [0.42, 0.42], [0.4, 0.4], 0.25, o, WOOD), [0.86, 0.66, 0.52])],
        Kind::DeadTree => vec![taper([-0.1, 0.0], [1.0, 2.2], [0.1, 0.1], [0.03, 0.03], 0.0, [-0.9, 0.0], [0.34, 0.27, 0.34]), taper([0.1, 0.0], [1.5, 2.9], [0.1, 0.1], [0.03, 0.03], 0.0, [0.8, 0.0], [0.34, 0.27, 0.34]), taper(o, [0.0, 3.2], [0.24, 0.22], [0.06, 0.06], 0.2, [0.1, 0.0], [0.38, 0.30, 0.36])],
        Kind::Pillar => vec![boxy(o, [0.0, 0.4], [0.8, 0.8], [0.52, 0.46, 0.58]), taper(o, [0.4, 3.4], [0.5, 0.5], [0.42, 0.42], 0.0, o, [0.62, 0.56, 0.68]), taper(o, [3.4, 3.8], [0.5, 0.5], [0.75, 0.75], 0.0, o, [0.58, 0.52, 0.64]), glow(boxy([0.0, -0.45], [1.2, 2.4], [0.1, 0.06], DARK), [1.0, 0.45, 0.42])],
        Kind::Mushroom => vec![taper([0.7, -0.2], [0.0, 0.5], [0.1, 0.1], [0.08, 0.08], 0.0, o, [0.94, 0.90, 0.84]), taper([0.7, -0.2], [0.45, 0.8], [0.4, 0.4], [0.12, 0.12], 0.3, o, [0.36, 0.76, 0.80]), taper(o, [0.0, 0.95], [0.2, 0.2], [0.15, 0.15], 0.0, o, [0.94, 0.90, 0.84]), taper(o, [0.85, 1.5], [0.8, 0.8], [0.25, 0.25], 0.2, o, [0.36, 0.76, 0.80])],
        Kind::Sign => vec![boxy([0.0, 0.05], [0.0, 1.0], [0.09, 0.09], WOOD), boxy([0.0, -0.05], [0.75, 1.55], [0.8, 0.07], [0.74, 0.54, 0.38]), boxy([0.0, -0.13], [1.22, 1.32], [0.55, 0.02], DARK), boxy([-0.1, -0.13], [0.98, 1.08], [0.45, 0.02], DARK)],
        Kind::Grave => vec![boxy(o, [0.0, 0.2], [0.75, 0.45], [0.50, 0.46, 0.54]), taper(o, [0.2, 1.4], [0.5, 0.16], [0.42, 0.14], 0.0, o, [0.68, 0.64, 0.72]), boxy([0.0, -0.17], [0.85, 0.95], [0.25, 0.03], DARK), glow(taper([0.55, -0.45], [0.2, 0.55], [0.06, 0.06], [0.16, 0.16], 0.4, o, DARK), [1.0, 0.72, 0.80])],
        Kind::Bias => vec![taper(o, [0.0, 1.3], [0.72, 0.6], [0.36, 0.32], 0.0, [0.12, -0.08], [0.56, 0.36, 0.66]), taper([0.17, 0.12], [1.25, 2.05], [0.46, 0.4], [0.3, 0.3], 0.12, o, [0.96, 0.95, 0.97]), taper([0.15, -0.14], [1.18, 1.72], [0.34, 0.26], [0.33, 0.25], 0.1, o, [0.98, 0.80, 0.68]), eyes(1.42, -0.42, 0.22)],
        Kind::Siggy => vec![taper(o, [0.0, 1.3], [0.74, 0.6], [0.32, 0.3], 0.0, o, [0.98, 0.80, 0.24]), boxy([0.0, -0.05], [1.15, 1.8], [0.36, 0.33], [0.98, 0.82, 0.70]), eyes(1.42, -0.4, 0.24), taper(o, [1.72, 2.5], [0.46, 0.42], [0.05, 0.05], 0.0, [0.28, 0.1], [0.98, 0.72, 0.18])],
        Kind::Relu => vec![taper(o, [0.0, 1.9], [0.62, 0.45], [0.85, 0.5], 0.0, o, [0.26, 0.44, 0.76]), boxy(o, [1.9, 2.5], [0.42, 0.38], [0.74, 0.80, 0.88]),
            // The hat is his function: flat, then rising.
            hexa([[-0.55, 2.5, -0.45], [0.55, 2.5, -0.45], [-0.55, 2.62, -0.45], [0.55, 3.35, -0.45], [-0.55, 2.5, 0.45], [0.55, 2.5, 0.45], [-0.55, 2.62, 0.45], [0.55, 3.35, 0.45]], [0.98, 0.74, 0.28]), eyes(2.12, -0.4, 0.32)],
        Kind::Dropout => vec![taper(o, [0.35, 1.5], [0.2, 0.18], [0.5, 0.4], 0.2, [0.1, 0.0], [0.66, 0.90, 0.90]), taper([0.1, 0.0], [1.4, 2.3], [0.46, 0.4], [0.32, 0.3], 0.0, o, [0.86, 0.98, 0.97]), eyes(1.78, -0.4, 0.09).map(|f| Face { d: f.d - f.n[0] * 0.08, ..f }), eyes(1.78, -0.4, 0.09).map(|f| Face { d: f.d + f.n[0] * 0.28, ..f })],
        Kind::Adam => vec![taper(o, [0.0, 1.5], [0.7, 0.6], [0.4, 0.36], 0.0, o, [0.52, 0.44, 0.32]), boxy([0.0, -0.05], [1.4, 2.0], [0.34, 0.32], [0.93, 0.74, 0.60]), taper([0.0, -0.42], [0.7, 1.68], [0.08, 0.06], [0.32, 0.1], 0.0, [0.0, 0.05], [0.95, 0.94, 0.92]), taper(o, [1.92, 2.5], [0.85, 0.7], [0.12, 0.12], 0.1, o, [0.74, 0.62, 0.36])],
        Kind::Mina => vec![taper(o, [0.0, 0.9], [0.95, 0.75], [0.6, 0.5], 0.0, o, [0.36, 0.62, 0.56]), taper(o, [0.85, 1.5], [0.52, 0.46], [0.44, 0.4], 0.0, o, [0.92, 0.78, 0.68]), glow(boxy([0.0, -0.46], [1.12, 1.19], [0.32, 0.04], DARK), DARK), taper(o, [1.45, 1.85], [0.7, 0.6], [0.3, 0.25], 0.15, [0.15, 0.0], [0.94, 0.90, 0.98])],
        Kind::Max => vec![taper(o, [0.0, 2.1], [0.6, 0.5], [1.15, 0.6], 0.0, o, [0.80, 0.24, 0.26]), boxy([0.0, -0.1], [2.0, 2.75], [0.45, 0.42], [0.95, 0.76, 0.62]), eyes(2.32, -0.54, 0.34), taper([0.0, -0.1], [2.7, 3.25], [0.46, 0.43], [0.62, 0.56], 0.0, o, [1.0, 0.80, 0.26])],
        Kind::Pruner => vec![taper(o, [0.0, 2.1], [0.72, 0.55], [0.42, 0.34], 0.0, o, [0.17, 0.15, 0.24]), taper([0.0, -0.08], [2.0, 2.8], [0.26, 0.24], [0.36, 0.3], 0.0, o, [0.94, 0.92, 0.94]),
            taper([-0.95, -0.35], [0.5, 2.7], [0.06, 0.05], [0.17, 0.06], 0.0, [-0.3, 0.0], [0.76, 0.80, 0.90]), taper([-0.95, -0.42], [0.5, 2.7], [0.06, 0.05], [0.17, 0.06], 0.0, [0.35, 0.0], [0.88, 0.90, 0.97])],
        Kind::Noise => vec![taper(o, [0.2, 1.5], [0.35, 0.35], [0.95, 0.75], 0.5, [0.1, 0.0], [0.46, 0.46, 0.52]), taper(o, [0.6, 1.9], [0.95, 0.75], [0.3, 0.35], -0.35, [-0.1, 0.0], [0.64, 0.64, 0.70]), glow(boxy([-0.28, -0.72], [1.05, 1.32], [0.11, 0.06], DARK), [1.0, 0.95, 0.9]), glow(boxy([0.24, -0.72], [1.12, 1.32], [0.13, 0.06], DARK), [1.0, 0.95, 0.9])],
        Kind::Nan => vec![taper([0.35, 0.1], [0.3, 2.5], [0.4, 0.3], [0.05, 0.05], 0.2, [0.45, 0.0], [0.80, 0.18, 0.34]), taper([-0.35, 0.1], [0.3, 2.2], [0.4, 0.3], [0.05, 0.05], -0.2, [-0.5, 0.0], [0.72, 0.16, 0.36]), taper(o, [0.0, 1.7], [0.12, 0.12], [0.62, 0.5], 0.15, o, [0.94, 0.28, 0.36]), glow(boxy([0.0, -0.5], [1.0, 1.36], [0.26, 0.08], DARK), [1.0, 0.92, 0.5])],
        Kind::Overfit => vec![taper(o, [0.0, 1.3], [0.85, 0.7], [0.5, 0.45], 0.0, o, [0.62, 0.22, 0.60]), boxy([0.0, -0.05], [1.2, 2.5], [0.75, 0.6], [0.80, 0.38, 0.74]), glow(boxy([0.0, -0.66], [2.0, 2.2], [0.55, 0.05], DARK), [1.0, 0.95, 0.6]), glow(boxy([0.0, -0.66], [1.55, 1.75], [0.4, 0.05], DARK), [1.0, 0.95, 0.6])],
        Kind::Patch => vec![glow(boxy(o, [0.75, 1.0], [0.42, 0.13], DARK), [0.55, 1.0, 0.72]), glow(boxy(o, [0.46, 1.29], [0.13, 0.13], DARK), [0.62, 1.0, 0.78])],
    }
}
pub fn shapes() -> Vec<Vec<Solid>> { ALL.iter().map(|k| { let s = shape(*k); assert!(s.len() <= PARTS); s }).collect() }
/// The tallest anything gets, including a hop.
pub const TALLEST: f32 = 4.9;
use Kind::*;
const ALL: [Kind; KINDS] = [Pine, PineTall, Maple, Poplar, Rock, Crystal, HouseRed, HouseBlue, Lamp, Stump, DeadTree, Blossom, Pillar, Mushroom, Sign, Grave, Bias, Siggy, Relu, Dropout, Adam, Mina, Max, Pruner, Noise, Nan, Overfit, Patch];

/// Eps: a small bright cube on legs, around the point between the feet, facing +z. `.1` is what
/// moves: 0 the body, 1 and 2 the legs, 3 the scarf's end.
pub fn eps() -> Vec<(Solid, usize)> {
    let (skin, scarf) = ([0.36, 0.78, 0.92], [0.97, 0.44, 0.30]);
    vec![
        (boxy([-0.24, 0.0], [0.0, 0.5], [0.15, 0.17], [0.20, 0.30, 0.50]), 1), (boxy([0.24, 0.0], [0.0, 0.5], [0.15, 0.17], [0.20, 0.30, 0.50]), 2),
        (taper(MID, [0.4, 1.1], [0.46, 0.34], [0.34, 0.28], 0.0, MID, [0.30, 0.58, 0.82]), 0),
        (taper([0.12, -0.32], [0.45, 1.08], [0.13, 0.05], [0.16, 0.06], 0.0, [0.0, 0.08], scarf), 3),
        (boxy(MID, [0.98, 1.2], [0.42, 0.36], scarf), 0),
        (boxy(MID, [1.15, 1.98], [0.52, 0.44], skin), 0),
        (glow(boxy([0.0, 0.43], [1.42, 1.72], [0.34, 0.05], DARK), DARK), 0),
        (glow(taper([0.0, 0.0], [1.98, 2.5], [0.05, 0.05], [0.16, 0.16], 0.4, [0.0, -0.1], DARK), [1.0, 0.92, 0.55]), 0),
    ]
}
const MID: [f32; 2] = [0.0; 2];

// ---- The map ----

fn random(a: i32, b: i32) -> f32 { let mut h = (a as u32).wrapping_mul(0x9E37_79B1) ^ (b as u32).wrapping_mul(0x85EB_CA77); h ^= h >> 15; h = h.wrapping_mul(0x2C1B_3C6D); h ^= h >> 12; h = h.wrapping_mul(0x297A_2D39); (h ^ h >> 15) as f32 / u32::MAX as f32 }
const BRIDGES: [f32; 3] = [58.0, 118.0, 174.0];
fn bridge(z: f32) -> f32 { BRIDGES.iter().map(|b| (1.0 - ((z - b).abs() - 3.5).max(0.0) / 6.0).clamp(0.0, 1.0)).fold(0.0, f32::max) }
/// Middle and half width of the land at z.
pub fn middle(z: f32) -> f32 { (3.2 * (z * 0.085).sin() + 1.0 * (z * 0.21).sin()) * (1.0 - bridge(z)) * ((226.0 - z) / 20.0).clamp(0.0, 1.0) }
pub fn half_width(z: f32) -> f32 { let w = 7.6 + 0.8 * (z * 0.33).sin(); w + (1.6 - w) * bridge(z) }
/// Something in the world. `entity` is its number if it is part of the story.
#[derive(Clone, Copy)]
pub struct Slot { pub kind: Kind, pub x: f32, pub z: f32, pub size: f32, pub entity: Option<usize>, pub solid: [f32; 2] }

/// Five places in every row, from left to right.
pub fn map() -> Vec<[Option<Slot>; COLS]> {
    let people = entities();
    let mut used = vec![false; people.len()];
    let m = (0..ROWS).map(|row| {
        let mut slots = [None; COLS];
        let z = row as f32 * GAP;
        let r = |i: i32| random(row as i32, i);
        for (i, e) in people.iter().enumerate().filter(|(_, e)| e.row == row) {
            let x = e.x + middle(z + 2.0);
            let want = ((x / 5.0).round() + 2.0).clamp(1.0, 3.0) as usize;
            let c = [want, 2, 1, 3].into_iter().find(|c| slots[*c].is_none()).unwrap();
            slots[c] = Some(Slot { kind: e.kind, x, z: 2.0, size: e.size, entity: Some(i), solid: [0.0; 2] });
            used[i] = true;
        }
        if row >= 60 { return slots }
        let free: &[Kind] = match row { 0..15 => &[Maple, Poplar, Rock, Maple, Pine], 15..30 => &[Pine, PineTall, Pine, PineTall, Mushroom], 30..45 => &[Poplar, Crystal, Blossom, Rock, Poplar], _ => &[Stump, DeadTree, Stump, Pillar, Stump] };
        for c in 0..COLS {
            if slots[c].is_some() { continue }
            let z = z + 0.6 + 2.8 * r(c as i32);
            let (mid, half) = (middle(z), half_width(z));
            let edge = half + 0.9 - 1.8 * r(c as i32 + 10);
            let on_bridge = bridge(z) > 0.05;
            let x = match c { 0 => mid - half - 1.6 - 2.2 * r(1), 4 => mid + half + 1.6 + 2.2 * r(2), 1 => mid - edge + 1.0, 3 => mid + edge - 1.0, _ => mid + if r(3) < 0.5 { -4.4 } else { 4.4 } };
            // Things by the water are rarer, and the middle stays open enough to walk and to fight.
            if on_bridge && c != 0 && c != 4 || r(c as i32 + 20) > [0.75, 0.85, 0.35, 0.85, 0.75][c] { continue }
            if c == 2 && (slots[1].is_some_and(|s: Slot| (s.x - x).abs() < 2.6) || people.iter().any(|e| e.row.abs_diff(row) < 2)) { continue }
            let mut kind = free[(r(c as i32 + 30) * free.len() as f32) as usize % free.len()];
            if on_bridge { kind = Rock }
            if row > 52 && c != 0 && c != 4 { kind = Stump }
            let mut size = 0.8 + 0.3 * r(c as i32 + 40);
            let mut x = x;
            match (row, c) { // the village
                (4, 3) | (9, 3) => { kind = HouseRed; size = 1.0; x = mid + 6.0 }
                (6, 1) | (11, 1) => { kind = HouseBlue; size = 1.0; x = mid - 5.6 }
                (4 | 7 | 10 | 12, 1) => { kind = Lamp; size = 1.0; x = mid - 3.4 }
                _ => {}
            }
            let solid = match kind { HouseRed | HouseBlue => [1.7, 1.4], Mushroom | Stump | Crystal => [0.6, 0.6], Rock | Pillar => [0.9, 0.7], Lamp => [0.2, 0.2], _ => [0.35, 0.35] };
            slots[c] = Some(Slot { kind, x, z: ((z - row as f32 * GAP) * 8.0).round() / 8.0, size, entity: None, solid: solid.map(|s| s * size) });
        }
        slots
    }).collect::<Vec<_>>();
    assert!(used.iter().all(|u| *u));
    m
}
pub fn world_z(e: &Entity) -> f32 { e.row as f32 * GAP + 2.0 }
fn region(z: f32) -> usize { if z < 58.0 { 0 } else if z < 118.0 { 1 } else if z < 176.0 { 2 } else { 3 } }

/// Colour of a triangle of the ground, and how much it glitters in each of three rhythms. The
/// triangles of a cell are left (0) and right (1) of its diagonal.
pub fn ground(cell_z: usize, cell_x: usize, side: usize, things: &[[Option<Slot>; COLS]]) -> [f32; 6] {
    let z = (cell_z as f32 + if side == 0 { 0.67 } else { 0.33 }) * CELL;
    let x = (cell_x as f32 - CELLS_X as f32 / 2.0 + if side == 0 { 0.33 } else { 0.67 }) * CELL;
    let r = |i: i32| random(cell_z as i32 * 97 + cell_x as i32, side as i32 * 31 + i);
    let (mid, half, which) = (middle(z), half_width(z), region(z));
    let d = (x - mid).abs();
    let path = (x - mid - 0.9 * (z * 0.3).sin() * (1.0 - bridge(z))).abs();
    let grass = [[0.44, 0.66, 0.38], [0.25, 0.50, 0.38], [0.40, 0.62, 0.56], [0.42, 0.37, 0.42]][which];
    let sand = [[0.92, 0.76, 0.56], [0.46, 0.50, 0.40], [0.78, 0.76, 0.80], [0.32, 0.28, 0.34]][which];
    let way = [[0.90, 0.72, 0.52], [0.62, 0.54, 0.40], [0.84, 0.78, 0.74], [0.60, 0.52, 0.56]][which];
    let sea = [[0.34, 0.56, 0.72], [0.18, 0.42, 0.48], [0.34, 0.50, 0.82], [0.22, 0.16, 0.30]][which];
    let start = z < 14.0;
    let (mut c, mut wave) = if bridge(z) > 0.45 { if d < 1.9 { ([0.66, 0.46, 0.34], false) } else { (sea, true) } }
        else if d > half + 2.6 || z < 7.0 { (sea, true) } else if d > half + 0.9 || start { (sand, false) } else if path < 1.3 { (way, false) } else { (grass, false) };
    if z > 236.0 { (c, wave) = (sand, false) }
    let mut shade = if wave { 0.95 + 0.08 * r(1) } else { 0.93 + 0.13 * r(1) };
    if bridge(z) > 0.45 && !wave { shade = if cell_z % 2 == 0 { 1.0 } else { 0.86 } + 0.05 * r(2) }
    // Soft shade under trees and houses.
    if !wave { for (j, row) in things.iter().enumerate() { for s in row.iter().flatten().filter(|s| s.entity.is_none()) {
        let (dx, dz) = (x - s.x - 0.7 * s.size, z - s.z - j as f32 * GAP - 0.4);
        let big = match s.kind { HouseRed | HouseBlue => 2.4, Lamp | Sign => 0.6, Stump | Mushroom | Crystal | Rock => 1.2, _ => 1.7 };
        shade *= 1.0 - 0.30 * (1.3 - (dx * dx + dz * dz).sqrt() / big).clamp(0.0, 1.0);
    } } }
    let mut out = [0.0; 6];
    for i in 0..3 { out[i] = (c[i] * shade).min(1.0) }
    if wave { out[3 + (r(3) * 2.99) as usize] = 0.10 + 0.08 * r(4) }
    out
}

/// The sky of a region along a ray (u, v, 1). The tower of the Last Layer grows as Eps gets closer.
pub fn sky(mood: usize, u: f32, v: f32) -> V3 {
    let fog = FOG[mood];
    let (low, high) = [([0.95, 0.54, 0.50], [0.42, 0.34, 0.62]), ([0.30, 0.56, 0.62], [0.12, 0.24, 0.40]), ([0.42, 0.44, 0.80], [0.13, 0.14, 0.38]), ([0.42, 0.18, 0.34], [0.10, 0.06, 0.18]), ([1.0, 0.66, 0.62], [0.48, 0.62, 0.90])][mood];
    let mut c = mix(mix(fog, low, v / 0.06), high, (v - 0.04) / 0.12);
    let octagon = |cu: f32, cv: f32| { let (x, y) = ((u - cu).abs(), (v - cv).abs()); x.max(y).max((x + y) * 0.7071) };
    let (stars, moon) = [(0.0, Some((0.20, 0.075, 0.042, [1.0, 0.94, 0.76]))), (0.0, None), (1.0, Some((0.14, 0.085, 0.026, [0.96, 0.96, 1.0]))), (0.6, None), (0.0, Some((0.20, 0.07, 0.05, [1.0, 0.97, 0.84])))][mood];
    if let Some((cu, cv, r, rgb)) = moon { if octagon(cu, cv) < r { c = rgb } }
    let cell = [(u * 48.0).floor(), (v * 48.0).floor()];
    let at = |i| random(cell[0] as i32 + 1000, cell[1] as i32 * 7 + i);
    if stars > 0.0 && v > 0.04 && at(1) < 0.16 * stars && octagon((cell[0] + 0.2 + 0.6 * at(2)) / 48.0, (cell[1] + 0.2 + 0.6 * at(3)) / 48.0) < 0.0022 { c = [0.95, 0.94, 1.0] }
    let peaks: &[(f32, f32, f32)] = &[(-0.62, 0.07, 0.20), (-0.36, 0.045, 0.15), (0.02, 0.04, 0.16), (0.34, 0.06, 0.18), (0.60, 0.085, 0.2)];
    let (light, shade) = (mix(low, [1.0; 3], 0.12), mix(low, high, 0.45));
    for &(cu, h, w) in peaks {
        let d = u - cu;
        if v < h * (1.0 - d.abs() / w) { let ridge = d + 0.4 * (h - v) * if (v * 160.0).rem_euclid(2.0) < 1.0 { 1.0 } else { 0.4 }; c = mix(if ridge < 0.0 { light } else { shade }, fog, 0.9 - v / 0.06) }
    }
    let scale = [0.35, 0.55, 0.8, 1.35, 1.35][mood];
    let (x, y) = ((u - 0.03) / scale, v / scale);
    let width = if y < 0.085 { 0.022 - y * 0.12 } else if y < 0.10 { 0.022 } else { 0.0 };
    if x.abs() < width { c = mix(if x < -0.004 { mix(high, low, 0.35) } else { mix(high, [0.0; 3], 0.25) }, fog, 0.5 - v / (0.05 * scale)); if (y - 0.075).abs() < 0.006 && x.abs() < 0.007 { c = if mood == 4 { [1.0, 0.95, 0.7] } else { [1.0, 0.36, 0.34] } } }
    c
}
