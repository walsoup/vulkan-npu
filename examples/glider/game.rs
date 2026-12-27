//! The whole game as one graph: last frame's state and the keys go in, the new state and a finished
//! picture come out.
use crate::net::{half, k, sum, Graph, Ty, BLOCK, S, T};
use crate::scene::*;

const ROWS: usize = 8;
/// Rows drawn by the same network, from far to near. Far rows cover little of the screen, and one wide
/// layer is quicker than several narrow ones. Row 0 is drawn with the ship.
const GROUPS: [std::ops::Range<usize>; 3] = [4..8, 2..4, 1..2];
/// Distance between rows of the world, and between rows 0 and the eye when row 0 leaves.
const GAP: f32 = 12.0;
const NEAR: f32 = 1.0;
const EYE: f32 = 3.2;
const SHIP_Z: f32 = 6.0;
const HOVER: f32 = 0.9;
/// The horizon, from the top of the screen.
const HORIZON: f32 = 0.38;
const HALF_U: f32 = 0.8;
/// The height of an object is 0, or this if it is hidden.
const HIDDEN: f32 = -100.0;
/// An upper bound for the inverse depths that matter, relative to an object's own.
const TOP: f32 = 3.0;
/// How steeply solids go from outside to inside, and from one face to the next. Layers cannot blend at
/// half-covered pixels, so outlines have to be steep.
const OUTLINE: f32 = 2000.0;
const SHARP: f32 = 200.0;

// State channels, then ROWS x ATTRS for the world.
const X: usize = 0; const VX: usize = 1; const Y: usize = 2; const VY: usize = 3; const PHASE: usize = 4; const SPEED: usize = 5;
const PLAYING: usize = 6; const DEAD: usize = 7; const TIMER: usize = 8; const CLOCK: usize = 9; const HELD: usize = 10;
const SCORE: usize = 11; const BEST: usize = 16; const WORLD: usize = 21;
const DIGITS: usize = 5;
/// Per row: x, y and size of the six objects, then the x of the free lane.
const ATTRS: usize = 19;
const TREES: [usize; 2] = [2, 3];
const ROCK: usize = 4;
const CRYSTAL: usize = 5;

/// What the logic hands to the renderer.
struct Frame { state: Vec<S>, rows: Vec<S>, ship: Vec<S>, far: Vec<Vec<S>>, hide: Vec<S>, blend: Vec<S>, ground: Vec<S>, shadow: Vec<S>, top: Vec<S>, mid: Vec<S> }

fn block(n: usize) -> usize { n.next_multiple_of(BLOCK) }
fn both(a: S, b: S) -> S { (a + b - 1.0).relu() }
fn clamp(x: S, r: f32) -> S { x - (x - r).relu() + (-x - r).relu() }

fn logic(i: &[S]) -> Frame {
    let (host, rest) = i.split_at(4);
    let (s, rnd) = rest.split_at(WORLD + ROWS * ATTRS);
    let (dt, steer, jump, demo) = (host[0], host[1], host[2], host[3]);
    let row = |r: usize, a: usize| s[WORLD + r * ATTRS + a];
    let (x, y, phase, speed, playing, dead) = (s[X], s[Y], s[PHASE], s[SPEED], s[PLAYING], s[DEAD]);
    let title = -(playing + dead) + 1.0;
    let press = (jump - s[HELD]).relu();
    let start = both(press, title + both(dead, (s[TIMER] - 0.7).pos()));

    // On the title screen the ship flies itself, to the crystal or the free lane of the next row.
    let z0 = -phase + (NEAR + GAP);
    let goal = |r: usize| { let (a, b) = (row(r, CRYSTAL), row(r, 18)); ((b - x).abs() - (a - x).abs()).pos().pick(a, b) };
    let ahead = (z0 - (SHIP_Z - 0.5)).pos().pick(goal(0), goal(1));
    let steer = (title + demo).sat().pick(clamp((ahead - x) * 1.2, 1.0), steer);

    // Steering, hopping and falling.
    let vx = s[VX] + (steer * (-dead + 1.0) * 13.0 - s[VX]) * (dt * 9.0 - (dt * 9.0 - 1.0).relu());
    let new_x = clamp(x + vx * dt, 7.0);
    let hop = (jump + playing + (-y + HOVER + 0.05).pos() - 2.0).relu();
    let vy = hop.pick(k(9.5), s[VY] - dt * 22.0);
    let floor = dead * -0.5 + HOVER;
    let fall = y + vy * dt;
    let new_y = floor + (fall - floor).relu();
    let vy = vy * (-(floor - fall).pos() + 1.0);

    // Touching things in row 0.
    let near = (-(z0 - SHIP_Z).abs() + 1.1).pos();
    let touch = |o: usize, r: f32| (near + (row(0, 6 + o) + 1.0).sat() + (-(row(0, o) - x).abs() + r).pos() - 2.0).relu();
    let crash = (touch(TREES[0], 1.35) + touch(TREES[1], 1.35) + both(touch(ROCK, 1.5), (-y + 1.55).pos())).sat();
    let crash = both(crash, playing);
    let got = touch(CRYSTAL, 1.7);

    // The world moves by one row when the phase wraps.
    let moved = phase + speed * dt;
    let wrap = (moved - GAP).pos();
    let new_phase = moved - wrap * GAP;
    let run = playing * (speed + wrap * 0.25) + dead * (speed - speed * dt * 2.5) + title * 16.0;
    let new_speed = start.pick(k(20.0), run - (run - 42.0).relu());

    // A new row: five lanes shared out between two trees, a rock, a crystal and a gap.
    let (turn, stride) = ((rnd[0] * 5.0).floor(), (rnd[1] * 4.0).floor() + 1.0);
    let lane = |i: usize| { let q = (stride * i as f32 + turn) * 0.2; ((q - (q + 0.02).floor()) * 5.0 - 2.0) * 2.9 };
    let shown = |yes: S| (-yes + 1.0) * HIDDEN;
    let fresh = [
        -(rnd[4] * 5.0 + 10.5), rnd[5] * 5.0 + 10.5, lane(0), lane(1), lane(2), lane(3),
        k(0.0), k(0.0), shown((-rnd[6] + 0.92).pos()), shown(((speed - 20.0) * 0.03 + 0.3 - rnd[5]).pos()), shown((rnd[7] - 0.35).pos()), shown((rnd[4] - 0.3).pos()),
        rnd[2] * 0.9 + 1.3, rnd[3] * 0.9 + 1.3, rnd[7] * 0.3 + 0.95, rnd[2] * 0.3 + 0.95, rnd[3] * 0.3 + 0.9, k(0.95),
        lane(4),
    ];
    let mut world = vec![];
    for r in 0..ROWS { for a in 0..ATTRS {
        let old = |r: usize| {
            let mut v = row(r, a);
            if r < 4 && (6 + TREES[0]..=6 + CRYSTAL).contains(&a) {
                // Clear the runway at the start, and take the crystal that was touched.
                v = v + start * HIDDEN;
                if r == 0 && a == 6 + CRYSTAL { v = v + got * HIDDEN }
                v = (v - HIDDEN).relu() + HIDDEN;
            }
            v
        };
        let next = if r + 1 < ROWS { old(r + 1) } else { fresh[a] };
        world.push(wrap.pick(next, old(r)));
    } }
    let obj = |r: usize, a: usize| world[r * ATTRS + a];

    // Ten points for a row, fifty for a crystal, one decimal digit per channel. Carries move up one
    // digit per frame, so nothing ever needs a number too big for fp16.
    let carry: Vec<S> = (0..DIGITS).map(|i| (s[SCORE + i] - 9.5).pos()).collect();
    let score: Vec<S> = (0..DIGITS).map(|i| {
        let add = if i == 0 { both(wrap, playing) + both(got, playing) * 5.0 } else { carry[i - 1] };
        (s[SCORE + i] - carry[i] * 10.0 + add - start * 40.0).relu()
    }).collect();
    let ahead = sum((0..DIGITS).map(|i| clamp(score[i] - s[BEST + i], 1.0) * (1 << i) as f32));
    let record = (ahead - 0.5).pos();
    let best: Vec<S> = (0..DIGITS).map(|i| record.pick(score[i], s[BEST + i])).collect();

    let new_dead = dead - both(dead, start) + crash;
    let timer = (s[TIMER] + dt) * (-crash + 1.0);
    let timer = timer - (timer - 5.0).relu();
    let clock = s[CLOCK] + dt;
    let clock = clock - (clock - std::f32::consts::TAU).pos() * std::f32::consts::TAU;
    let mut state = vec![new_x, vx, new_y, vy, new_phase, new_speed, playing - crash + start, new_dead, timer, clock, jump];
    state.extend(&score);
    state.extend(&best);
    state.extend(&world);

    // ---- Set-up for drawing ----
    let cam = new_x * 0.8;
    let z: Vec<S> = (0..ROWS).map(|r| -new_phase + (NEAR + GAP * (r + 1) as f32)).collect();
    let (spin_s, spin_c) = ((clock * 2.0).sin(), (clock * 2.0).cos());
    let mut rows = vec![];
    for a in 0..18 { for r in 0..ROWS {
        // Drop objects just before the eye would enter them.
        rows.push(if r == 0 && (6..12).contains(&a) { obj(r, a) + (-z[0] + 2.2).pos() * HIDDEN } else { obj(r, a) })
    } }
    rows.extend(&z);
    for v in [cam, spin_s, spin_c] { rows.extend([v; ROWS]) }

    let bank = vx * -0.055 + new_dead * timer * 1.5;
    let bob = (clock * 3.0).sin() * 0.07;
    let ship = vec![new_x - cam, new_y + bob - EYE, bank.sin(), bank.cos()];
    let shadow = hexagon(new_x - cam + new_y * 0.35, k(SHIP_Z + 0.2), k(1.0));

    // Painter's algorithm. A layer is [r, g, b, coverage]: it takes its coverage away from the layers
    // behind it and is then added, faded into the haze by its distance.
    let haze: Vec<S> = z.iter().map(|z| ((*z - FOG_NEAR) * (1.0 / (FOG_FAR - FOG_NEAR))).sat()).collect();
    let bit = |b: bool| k(b as u32 as f32);
    let faded = |c: usize, d: usize, f: S| if d == c { -f + 1.0 } else if d == 3 { f * FOG[c] } else { k(0.0) };
    // Every tensor here is padded to whole blocks: the background is one, each picture one or two.
    let far = GROUPS.iter().map(|rows| {
        // Inputs: background, then the rows from far to near. Outputs: what is left of the background,
        // then the sum of the rows.
        (0..BLOCK).flat_map(|o| (0..BLOCK + block(4 * rows.len() + 1)).map(|i| {
            let row = i.wrapping_sub(BLOCK);
            match o {
                0..3 if i < BLOCK => bit(i == o),
                0..3 if row < 4 * rows.len() => bit(row % 4 == 3) * -1.0,
                3..6 if row < 4 * rows.len() => faded(o - 3, row % 4, haze[rows.end - 1 - row / 4]),
                _ => k(0.0),
            }
        }).collect::<Vec<_>>()).collect()
    }).collect();
    // The last two layers are row 0 and the ship. Row 0 is behind the ship until it has reached it.
    let passed = (-z[0] + SHIP_Z).pos();
    let (mut hide, mut blend) = (vec![], vec![]);
    for o in 0..BLOCK { for i in 0..3 * BLOCK {
        const ROW: usize = BLOCK + 3;
        const SHIP: usize = 2 * BLOCK + 3;
        hide.push(match (o, i) {
            (0..3, ROW | SHIP) => k(-1.0), (3..7, SHIP) => passed - 1.0, (7..11, ROW) => -passed,
            (0..3, _) => bit(i == o), (3..7, _) => bit(i == BLOCK + o - 3), (7..11, _) => bit(i == 2 * BLOCK + o - 7), _ => k(0.0),
        });
    } }
    for c in 0..BLOCK { for i in 0..BLOCK { blend.push(match i { _ if c >= 3 => k(0.0), 0..3 => bit(i == c), 3..7 => faded(c, i - 3, haze[0]), 7..10 => bit(i - 7 == c), _ => k(0.0) }) } }
    let ground = vec![k(1.0), k(0.0), cam * (1.0 / GAP), k(0.0), k(1.0), new_phase * (1.0 / GAP)];

    let mut top = vec![k(1.0)];
    for d in score.iter().chain(&best) { for n in 0..10 { let e = *d - n as f32; top.push(-(e.relu() + (-e).relu()) + 1.0) } }
    let top: Vec<S> = top.into_iter().map(|t| t.relu()).collect();
    let blink = (clock * 4.0).sin().pos();
    let over = both(new_dead, (timer - 0.4).pos());
    let mid = vec![title - both(title, start), over, both(blink, (title + over).sat())];
    Frame { state, rows, ship, far, hide, blend, ground, shadow, top: [top.clone(), top.clone(), top].concat(), mid: [mid.clone(), mid.iter().map(|m| *m * 0.93).collect(), mid.iter().map(|m| *m * 0.8).collect()].concat() }
}

/// A shadow on the ground as six edges, each a function of the ray that is positive outside.
fn hexagon(x: S, z: S, r: S) -> Vec<S> {
    (0..FACES).flat_map(|i| {
        let a = i as f32 * std::f32::consts::TAU / 6.0;
        let (nx, nz) = (a.cos(), a.sin());
        [k(EYE * nx), x * nx + z * nz + r * 0.87, k(EYE * nz)]
    }).collect()
}

/// A plane as two functions of the ray (u, v, 1). With 1/t the inverse depth where the ray meets it,
/// relative to the object's own: TOP - 1/t if it faces the eye, 1/t if it faces away, else 0.
fn plane(n: [S; 3], h: S, depth: S) -> ([S; 3], [S; 3]) {
    let size = h.abs();
    let g = (((size - 0.05).relu() + 0.05).recip()) * depth;
    let front = (-h).pos();
    let f = g * front;
    let near = [n[0] * f, n[1] * f, n[2] * f + front * TOP];
    let b = g - f;
    (near, [n[0] * b, n[1] * b, n[2] * b])
}

/// Geometry of one row of the world: the filter that turns rays into its planes and shadow edges.
fn row_planes(i: &[S], solids: &[Solid]) -> Vec<S> {
    let (z, cam, sn, cs) = (i[18], i[19], i[20], i[21]);
    let depth = z.max(k(2.0));
    let (mut near, mut far) = (vec![], vec![]);
    for s in solids { for f in &s.faces {
        let (x, size) = (i[s.obj] - cam, i[12 + s.obj]);
        let n = if s.spin { [cs * f.n[0] + sn * f.n[2], k(f.n[1]), cs * f.n[2] - sn * f.n[0]] } else { f.n.map(k) };
        let (a, b) = plane(n, size * f.d + n[0] * x + n[1] * -EYE + n[2] * z, depth);
        near.extend(a);
        // A hidden object is one that every ray has left before it starts.
        far.extend([b[0], b[1], b[2] + i[6 + s.obj] * (10.0 / HIDDEN)]);
    } }
    near.extend(far);
    for o in 0..6 { near.extend(hexagon(i[o] - cam + i[12 + o] * 0.6, z + 0.3, i[12 + o] * SHADOWS[o] + i[6 + o])) }
    near
}

fn ship_planes(i: &[S], solids: &[Solid]) -> Vec<S> {
    let (x, y, sn, cs) = (i[0], i[1], i[2], i[3]);
    let (along, up) = (cs * x + sn * y, cs * y - sn * x);
    let (mut near, mut far) = (vec![], vec![]);
    for f in solids.iter().flat_map(|s| &s.faces) {
        let n = [cs * f.n[0] - sn * f.n[1], sn * f.n[0] + cs * f.n[1], k(f.n[2])];
        let (a, b) = plane(n, along * f.n[0] + up * f.n[1] + (f.n[2] * SHIP_Z + f.d), k(SHIP_Z));
        near.extend(a);
        far.extend(b);
    }
    near.extend(far);
    near
}

/// Which way a face can point, seen from the eye: at it, away from it, or either.
#[derive(Clone, Copy)]
struct Side { near: bool, far: bool }
/// Tries every place an object of row `r` can be while it is on the screen.
fn sides(solids: &[Solid], r: usize) -> Vec<Side> {
    let steps = |lo: f32, hi: f32, n: usize| (0..=n).map(move |i| lo + (hi - lo) * i as f32 / n as f32);
    let z0 = NEAR + GAP * r as f32;
    solids.iter().flat_map(|s| {
        let (lo, hi, small, big) = match s.obj { 0 => (-21.2, -4.8, 1.3, 2.2), 1 => (4.8, 21.2, 1.3, 2.2), _ => (-11.7, 11.7, 0.9, 1.25) };
        s.faces.iter().map(move |f| {
            let mut side = Side { near: s.spin, far: s.spin };
            for z in steps(z0.max(2.2), z0 + GAP, 8) { for x in steps(lo, hi, 24) { for size in [small, big] {
                if x.abs() > HALF_U * z + 1.6 * size { continue }
                let h = size * f.d + f.n[0] * x - f.n[1] * EYE + f.n[2] * z;
                side.near |= h < 0.1;
                side.far |= h > -0.1;
            } } }
            side
        })
    }).collect()
}

/// Per pixel: which solid is hit, and which of its faces. `layers` go from far to near; each gives
/// [r, g, b, coverage] where nothing nearer hides it. If there are shadow edges, the last output is how
/// much shadow falls on the ground. The inputs are, per layer, the planes that `sides` allows.
fn draw(i: &[S], solids: &[Solid], layers: &[(Vec<Side>, usize)]) -> Vec<S> {
    let most = |x: &[(usize, S)]| {
        let mut x: Vec<S> = x.iter().map(|x| x.1).collect();
        while x.len() > 1 { x = x.chunks(2).map(|p| if p.len() == 2 { p[0].maxp(p[1]) } else { p[0] }).collect() }
        x.first().copied().unwrap_or(k(0.0))
    };
    struct Hit { near: Vec<(usize, S)>, enter: S, on: S }
    let (mut at, mut hits, mut shade) = (0, vec![], vec![]);
    for (sides, edges) in layers {
        let mut take = |yes: &dyn Fn(&Side) -> bool| -> Vec<Vec<(usize, S)>> {
            sides.chunks(FACES).map(|c| c.iter().enumerate().filter(|(_, s)| yes(s)).map(|(f, _)| { at += 1; (f, i[at - 1]) }).collect()).collect()
        };
        let (near, far) = (take(&|s| s.near), take(&|s| s.far));
        for (near, far) in near.into_iter().zip(far) {
            // A ray hits a convex solid if it enters through every front face before it leaves by a
            // back face. `on` is above 1 if so and 0 if not. (It is scaled up only after it has been
            // rounded: at 2000 times the size, fp16 would lose the difference between 0 and 1.)
            let enter = most(&near);
            let on = (-(enter + most(&far)) + TOP).relu() * OUTLINE;
            hits.push(Hit { near, enter, on });
        }
        shade.extend(i[at..at + edges].chunks(FACES).map(|e| (sum(e.iter().copied()) * -40.0 + 1.0).relu()));
        at += edges;
    }
    let mut out = vec![];
    for layer in 0..layers.len() {
        let mut rgb = [k(0.0); 3];
        // The coverage is 1 minus what `clear` leaves.
        let (from, to) = (layer * solids.len(), (layer + 1) * solids.len());
        let nearer = sum(hits[to..].iter().map(|h| h.on));
        let covered = sum(hits[from..to].iter().map(|h| h.on)) + nearer;
        let cover = (-nearer + 1.0).relu() - (-covered + 1.0).relu();
        for (s, h) in hits[from..to].iter().enumerate() {
            // The front face entered last is the one we see, unless a later solid covers it.
            let hidden = sum(hits[from + s + 1..].iter().map(|h| h.on));
            let mut before = (-h.on + 1.0).relu();
            for &(f, n) in &h.near {
                // (Rounding may put the winner itself a little below `enter`.)
                let w = (-(hidden + ((h.enter - n) * SHARP - 1.0).relu()) + 1.0).relu();
                let once = (w - before).relu();
                before = before + w;
                for c in 0..3 { rgb[c] = rgb[c] + once * solids[s].faces[f].rgb[c] }
            }
        }
        out.extend(rgb);
        out.push(cover);
    }
    if !shade.is_empty() { out.push(sum(shade).relu()) }
    out
}

/// Ground colour from (x / GAP, z / GAP): a pattern of 4 x 4 cells of two triangles, and a track.
fn terrain(i: &[S]) -> Vec<S> {
    // 0..1 out of relu alone.
    let sat = |x: S| -(-x.relu() + 1.0).relu() + 1.0;
    // Position within the pattern. Counting the steps below it is quicker than a real floor.
    let within = |x: S, later: S, from: i32, to: i32| ((later - from as f32 - sum((from + 1..=to).map(|n| sat((x - n as f32) * 3000.0)))) * 4.0).relu();
    // x can be negative, so its two halves are what later levels get to see.
    let (right, left) = (i[0].relu(), (-i[0]).relu());
    let (x, z) = (within(i[0], right - left, -8, 7), within(i[1], i[1], 0, 10));
    let steps = |x: S| [1.0, 2.0, 3.0].map(|n| sat((x - n) * 100.0));
    let (a, b) = (steps(x), steps(z));
    let hot = |s: [S; 3]| [-s[0] + 1.0, s[0] - s[1], s[1] - s[2], s[2]];
    let diagonal = sat((x + z - sum(a) - sum(b) - 1.0) * 100.0);
    let wave = ((z - b[1] * 2.0) - 1.0).abs();
    let track = sat((-(right + left) * GAP + wave * 0.9 + 7.7) * 20.0);
    let (a, b) = (hot(a), hot(b));
    const GRASS: [f32; 3] = [0.40, 0.62, 0.42];
    const SAND: [f32; 3] = [0.85, 0.66, 0.50];
    // Corners of cells can fall between all of them, so start from the plain colours and only add
    // each triangle's difference.
    let (mut grass, mut sand) = (GRASS.map(k), SAND.map(k));
    for t in 0..32 {
        let cell = both(a[t / 2 % 4], b[t / 8]);
        let w = if t % 2 == 0 { (cell - diagonal).relu() } else { both(cell, diagonal) };
        let shade = [0.93, 1.02, 1.0, 0.9, 1.05, 0.95, 0.97, 1.08][(t * 5 + t / 7) % 8] + if t % 2 == 0 { 0.03 } else { -0.03 };
        for c in 0..3 {
            grass[c] = grass[c] + w * (GRASS[c] * (shade - 1.0));
            sand[c] = sand[c] + w * (SAND[c] * 0.4 * (shade - 1.0));
        }
    }
    (0..3).map(|c| (grass[c] - track * [0.46, 0.71, 0.48][c]).relu() + (sand[c] - (-track + 1.0) * [0.90, 0.70, 0.53][c]).relu()).collect()
}

pub struct Game { pub graph: Graph, pub states: usize }

pub fn build(w: usize, h: usize) -> Game {
    let mut g = Graph::default();
    let view = 2.0 * HALF_U * h as f32 / w as f32; // height of the screen in v
    let u_at = |x: usize| ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * HALF_U;
    let v_at = |y: usize| (HORIZON - (y as f32 + 0.5) / h as f32) * view;
    let line = |v: f32| ((HORIZON - v / view) * h as f32).clamp(0.0, h as f32);
    let rays = |g: &mut Graph, y0: usize, y1: usize, x0: usize, x1: usize| g.image(3, y1 - y0, x1 - x0, |c, y, x| [u_at(x0 + x), v_at(y0 + y), 1.0][c]);
    // Puts a piece of an image `h` high in its place, with zeros around it.
    let place = |g: &mut Graph, t: T, y0: usize, x0: usize, h: usize| {
        let mut t = t;
        for (axis, from, full) in [(3, x0, w), (2, y0, h)] {
            let s = g.shape(t).to_vec();
            let mut parts = vec![t];
            for (n, front) in [(from, true), (full - from - s[axis], false)] {
                if n == 0 { continue }
                let mut z = s.clone();
                z[axis] = n;
                let z = g.f16(&z, &vec![0.0; z.iter().product()]);
                if front { parts.insert(0, z) } else { parts.push(z) }
            }
            t = g.concat(axis, &parts);
        }
        t
    };

    let states = WORLD + ROWS * ATTRS;
    let host = g.param(Ty::F16, &[1, 4, 1, 1]);
    let state = g.param(Ty::F16, &[1, states, 1, 1]);
    let seed = g.param(Ty::I32, &[1, 8, 1, 1]);
    g.model.limit(seed, 30268);
    // Eight small random number generators in exact integers. They turn every frame, so the world
    // depends on when the player pressed start.
    let mul = g.i32(&[1, 8, 1, 1], &[171, 172, 170, 157, 146, 142, 163, 151]);
    let inc = g.i32(&[1, 8, 1, 1], &[11, 1013, 4001, 7919, 12007, 17011, 21001, 28001]);
    let modulus = g.i32(&[1, 1, 1, 1], &[30269]);
    let t = g.bin("Multiply", seed, mul);
    let t = g.bin("Add", t, inc);
    let new_seed = g.bin("FloorMod", t, modulus);
    let rnd = g.convert(new_seed, Ty::F16);
    let scale = g.f16(&[1, 1, 1, 1], &[0.998 / 30269.0]);
    let rnd = g.bin("Multiply", rnd, scale);

    let all = g.concat(1, &[host, state, rnd]);
    let mut sizes = vec![];
    let parts = g.net_parts(all, |i| {
        let f = logic(i);
        let mut parts = vec![f.state, f.rows, f.ship, f.hide, f.blend, f.ground, f.shadow, f.top, f.mid];
        parts.extend(f.far);
        sizes = parts.iter().map(|p| p.len()).collect();
        parts
    });
    let part = |g: &mut Graph, i: usize, s: &[usize]| g.reshape(parts[i], s);
    let new_state = part(&mut g, 0, &[1, states, 1, 1]);
    let row_args = part(&mut g, 1, &[1, sizes[1] / ROWS, ROWS, 1]);
    let ship_args = part(&mut g, 2, &[1, 4, 1, 1]);
    let hide = part(&mut g, 3, &[BLOCK, 3 * BLOCK, 1, 1]);
    let blend = part(&mut g, 4, &[BLOCK, BLOCK, 1, 1]);
    let ground_view = part(&mut g, 5, &[2, 3, 1, 1]);
    let ship_shadow = part(&mut g, 6, &[FACES, 3, 1, 1]);
    let top_filter = part(&mut g, 7, &[3, sizes[7] / 3, 1, 1]);
    let mid_filter = part(&mut g, 8, &[3, sizes[8] / 3, 1, 1]);

    let far_filters: Vec<T> = GROUPS.iter().enumerate().map(|(i, r)| part(&mut g, 9 + i, &[BLOCK, BLOCK + block(4 * r.len() + 1), 1, 1])).collect();
    let split = (HORIZON * h as f32) as usize + 1; // where the ground starts

    // The world, each group of rows only in the part of the screen it can reach.
    let solids = row_solids();
    let mut n = 0;
    let planes = g.net(row_args, |i| { let p = row_planes(i, &solids); n = p.len(); p });
    let planes = g.slice(planes, 1, 0, n);
    let (mut bands, mut shadows) = (vec![], vec![]);
    for rows in GROUPS.into_iter().chain([0..1]) {
        let (mut filters, mut layers) = (vec![], vec![]);
        for r in rows.clone().rev() {
            let f = g.slice(planes, 2, r, 1);
            let f = g.reshape(f, &[n / 3, 3, 1, 1]);
            let sides = sides(&solids, r);
            let all = solids.len() * FACES;
            let which: Vec<usize> = (0..all).filter(|i| sides[*i].near).chain((0..all).filter(|i| sides[*i].far).map(|i| all + i)).chain(2 * all..n / 3).collect();
            filters.push(g.pick(f, &which));
            layers.push((sides, n / 3 - 2 * all));
        }
        if rows.start == 0 { filters.push(ship_shadow); layers[0].1 += FACES }
        let f = g.concat(0, &filters);
        let f = g.pad(f);
        let z = if rows.start == 0 { 2.0 } else { NEAR + GAP * rows.start as f32 };
        let (y0, y1) = (line((2.2 * 3.8 - EYE) / z) as usize, line(-EYE / (z - 1.5).max(1.0)).ceil() as usize);
        let view = rays(&mut g, y0, y1, 0, w);
        let x = g.conv(view, f);
        let x = g.relu(x);
        let x = g.chain(x, |i| draw(i, &solids, &layers));
        bands.push((x, y0, y1, 4 * layers.len()));
        let s = g.slice(x, 2, split - y0, y1 - split);
        shadows.push(place(&mut g, s, 0, 0, h - split));
    }

    // Ground and sky.
    let reach = |y: usize| (EYE / -v_at(split + y)).min(110.0);
    let map = g.image(3, h - split, w, |c, y, x| [u_at(x) * reach(y) / GAP, reach(y) / GAP, 1.0][c]);
    let f = g.pad(ground_view);
    let x = g.conv(map, f);
    let x = g.chain(x, terrain);
    let clear = g.image(BLOCK, h - split, w, |_, y, _| 1.0 - fog(reach(y)));
    let haze = g.image(BLOCK, h - split, w, |c, y, _| if c < 3 { fog(reach(y)) * FOG[c] } else { 0.0 });
    let x = g.bin("Multiply", x, clear);
    let s = g.concat(1, &shadows);
    let mut at = 0;
    let which: Vec<usize> = bands.iter().map(|b| { let i = at + b.3; at += block(b.3 + 1); i }).collect();
    let s = g.chain(s, |i| { let light = (-sum(which.iter().map(|w| i[*w])) + 1.0).relu(); [0.38, 0.34, 0.24].map(|d| light * d + (1.0 - d)).to_vec() });
    let x = g.bin("Multiply", x, s);
    let x = g.bin("Add", x, haze);
    let above = g.image(BLOCK, split, w, |c, y, x| if c < 3 { sky(u_at(x), v_at(y))[c] } else { 0.0 });
    let mut x = g.concat(2, &[above, x]);

    // The rows of the world over it, then row 0 and the ship.
    let add = g.f16(&[BLOCK, BLOCK, 1, 1], &(0..BLOCK * BLOCK).map(|i| (i / BLOCK < 3 && [0, 3].contains(&(i % BLOCK).wrapping_sub(i / BLOCK))) as u32 as f32).collect::<Vec<_>>());
    for (&(band, y0, y1, _), filter) in bands.iter().zip(far_filters) {
        let back = g.slice(x, 2, y0, y1 - y0);
        let t = g.concat(1, &[back, band]);
        let t = g.conv(t, filter);
        let t = g.relu(t);
        let mut parts = vec![g.conv(t, add)];
        if y0 > 0 { parts.insert(0, g.slice(x, 2, 0, y0)) }
        if y1 < h { parts.push(g.slice(x, 2, y1, h - y1)) }
        x = g.concat(2, &parts);
    }
    let solids = ship_solids();
    let f = g.net(ship_args, |i| ship_planes(i, &solids));
    let n = solids.len() * FACES * 2;
    let f = g.slice(f, 1, 0, n * 3);
    let f = g.reshape(f, &[n, 3, 1, 1]);
    let f = g.pad(f);
    let (x0, x1, y0) = (w * 2 / 10, w * 8 / 10, h / 4);
    let view = rays(&mut g, y0, h, x0, x1);
    let ship = g.conv(view, f);
    let ship = g.relu(ship);
    let ship = g.chain(ship, |i| draw(i, &solids, &[(vec![Side { near: true, far: true }; solids.len() * FACES], 0)]));
    let ship = place(&mut g, ship, y0, x0, h);
    let t = g.concat(1, &[x, bands[3].0, ship]);
    let t = g.conv(t, hide);
    let t = g.relu(t);
    let mut x = g.conv(t, blend);

    // Text on top, then BGRA8.
    let unit = (h / 180).max(1);
    let strip = 20 * unit;
    let best_x = w - 6 * unit - Strip::width("000000", 2 * unit);
    let score_x = 44 * unit;
    let mut art = vec![Strip::new(w, strip)
        .text(6 * unit, 4 * unit, unit, "SCORE").text(score_x + DIGITS * 12 * unit, 4 * unit, 2 * unit, "0")
        .text(best_x - 30 * unit, 4 * unit, unit, "BEST").text(best_x + DIGITS * 12 * unit, 4 * unit, 2 * unit, "0")];
    for at in [score_x, best_x] { for d in 0..DIGITS { for n in 0..10 { art.push(Strip::new(w, strip).text(at + (DIGITS - 1 - d) * 12 * unit, 4 * unit, 2 * unit, &n.to_string())) } } }
    let banner = 78 * unit;
    let mid = [
        Strip::new(w, banner).centred(4 * unit, 4 * unit, "NPU GLIDER").centred(38 * unit, unit, "ARROWS STEER   SPACE HOPS   GRAB CRYSTALS"),
        Strip::new(w, banner).centred(4 * unit, 4 * unit, "GAME OVER"),
        Strip::new(w, banner).centred(56 * unit, 2 * unit, "PRESS SPACE"),
    ];
    for (art, filter, y) in [(&art[..], top_filter, 0), (&mid[..], mid_filter, 26 * unit)] {
        let t = g.image(art.len(), art[0].h, w, |c, y, x| art[c].px[y * w + x]);
        let filter = g.pad(filter);
        let t = g.conv(t, filter);
        let t = place(&mut g, t, y, 0, h);
        x = g.bin("Add", x, t);
    }
    let pack = g.f16(&[4, BLOCK, 1, 1], &(0..4 * BLOCK).map(|i| if i % BLOCK + i / BLOCK == 2 { 255.0 } else { 0.0 }).collect::<Vec<_>>());
    let x = g.conv(x, pack);
    let alpha = g.f16(&[1, 4, 1, 1], &[0.5, 0.5, 0.5, 255.0]);
    let x = g.bin("Add", x, alpha);
    let x = g.clamp(x, 0.0, 255.0);
    let x = g.transpose(x, &[0, 2, 3, 1]);
    let x = g.convert(x, Ty::U8);
    for t in [x, new_state, new_seed] { g.result(t) }
    Game { graph: g, states: 2 }
}

pub fn host_input(dt: f32, steer: f32, jump: bool, demo: bool) -> [u16; 4] { [half(dt), half(steer), half(jump as u32 as f32), half(demo as u32 as f32)] }
/// (playing, speed, score) read back from the state, only for the test output.
pub fn peek(state: &[u8]) -> (bool, u16, u32) {
    let at = |i: usize| { let h = u16::from_le_bytes([state[2 * i], state[2 * i + 1]]); let e = (h >> 10 & 31) as i32; (1.0 + (h & 1023) as f32 / 1024.0) * 2f32.powi(e - 15) * (e > 0) as u32 as f32 };
    (at(PLAYING) > 0.5, at(SPEED) as u16, (0..DIGITS).map(|d| at(SCORE + d) as u32 * 10u32.pow(d as u32 + 1)).sum())
}
