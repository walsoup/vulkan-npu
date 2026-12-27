//! The whole game as one graph: last frame's state and the keys go in, the new state and a finished
//! picture come out.
use crate::art::{self, Image};
use crate::logic::*;
use crate::net::{half, k, sum, Graph, Ty, BLOCK, S, T};
use crate::world::*;
use std::ops::Range;

/// Rows of the world drawn by the same network, from far to near.
const GROUPS: [Range<usize>; 6] = [5..6, 4..5, 3..4, 2..3, 1..2, 0..1];
/// Rows below this can be in front of Eps, and rows below that have people close enough for a shadow.
const FRONT: usize = 3;
const SHADED: usize = 4;
/// The horizon, from the top of the screen, and half the width of the view at depth 1.
const HORIZON: f32 = 0.22;
const HALF_U: f32 = 0.62;
/// An upper bound for the inverse depths that matter, relative to a thing's own.
const NEAREST: f32 = 3.0;
/// How steeply solids go from outside to inside, and from one face to the next.
const OUTLINE: f32 = 2000.0;
const SHARP: f32 = 200.0;
/// The distance between two fp16 numbers near `NEAREST`.
const STEP: f32 = 1.0 / 512.0;
const CELLS_Z: usize = 15;
/// Things this far outside the view cannot be seen.
const REACH: f32 = 2.0;
/// Columns of the map with people in them; only these cast real shadows.
const PEOPLE: Range<usize> = 1..4;
const SHADOW_EDGES: usize = 4;
const EPS_EDGES: usize = 6;

/// A plane as two functions of the ray (u, v, 1). With 1/t the inverse depth where the ray meets it,
/// relative to the thing's own: NEAREST - 1/t if it faces the eye, 1/t if it faces away, else 0.
fn plane(n: [S; 3], h: S, depth: S) -> ([S; 3], [S; 3]) {
    let g = (((h.abs() - 0.05).relu() + 0.05).recip()) * depth;
    let front = (-h).pos();
    let f = g * front;
    let b = g - f;
    ([n[0] * f, n[1] * f, n[2] * f + front * NEAREST], [n[0] * b, n[1] * b, n[2] * b])
}
/// A shadow on the ground as edges, each a function of the ray that is positive outside.
fn shadow(x: S, z: S, r: S, edges: usize) -> Vec<S> {
    (0..edges).flat_map(|i| {
        let a = (i as f32 + 0.5) * std::f32::consts::TAU / edges as f32 + 0.25;
        let (nx, nz) = (a.cos(), a.sin());
        [k(EYE * nx), x * nx + z * nz + r, k(EYE * nz)]
    }).collect()
}

/// One place in the world: planes of its parts for rays, shadow edges, then for each face red, green,
/// blue, coverage and coverage in front of Eps.
fn place(i: &[S], shapes: &[Vec<Solid>]) -> Vec<S> {
    let kinds = &i[..shapes.len()];
    let pos = [i[AX], i[AY] - EYE, i[AZ]];
    let per_kind = |f: &dyn Fn(usize) -> f32| sum((0..shapes.len()).filter(|t| f(*t) != 0.0).map(|t| kinds[t] * f(t)));
    let depth = i[AZ].max(k(4.0));
    let (mut near, mut far, mut paint) = (vec![], vec![], vec![]);
    // Things of no size or beside the view: `sides` has not looked at those, so they must not be drawn.
    let unseen = (-i[ASIZE] * 40.0 + 1.0).relu() + (pos[0].abs() - i[AZ] * HALF_U - REACH).relu() * 20.0;
    for p in 0..PARTS {
        let absent = unseen - per_kind(&|t| (p < shapes[t].len()) as u32 as f32) + 1.0;
        for f in 0..FACES {
            let of = |g: &dyn Fn(&Face) -> f32| per_kind(&|t| shapes[t].get(p).map_or(0.0, |s| g(&s[f])));
            let n = [0, 1, 2].map(|a| of(&|f| f.n[a]));
            let (a, b) = plane(n, i[ASIZE] * of(&|f| f.d) + n[0] * pos[0] + n[1] * pos[1] + n[2] * pos[2], depth);
            near.extend(a);
            // What is not there is something that every ray has left before it starts.
            far.extend([b[0], b[1], b[2] + absent * 10.0]);
            for c in 0..3 { paint.push(of(&|f| f.rgb[c]) * (-i[AFOG] + 1.0) + i[AFOG + 1 + c] * i[AFOG] + i[AFLASH]) }
            paint.extend([k(1.0), i[AFRONT], k(0.0)]);
        }
    }
    let r = per_kind(&|t| if t < Kind::Bias as usize { 0.0 } else if t == Kind::Patch as usize { 0.4 } else { 0.75 });
    near.extend(far);
    near.extend(shadow(i[AX] + 0.25, i[AZ] + 0.05, r * i[ASIZE] - (-r * 20.0 + 1.0).relu() * 9.0, SHADOW_EDGES));
    near.resize(near.len().next_multiple_of(BLOCK), k(0.0));
    near.extend(paint);
    near
}
use crate::story::Kind;

/// The same for Eps, who can turn: x, y, z, sin, cos, swing of the legs, hop, height, flash.
fn eps_planes(i: &[S], parts: &[(Solid, usize)]) -> Vec<S> {
    let (x, y, z, sn, cs, swing, hop, tall, flash) = (i[0], i[1], i[2], i[3], i[4], i[5], i[6], i[7], i[8]);
    let (side, along) = (cs * x - sn * z, sn * x + cs * z);
    let (mut near, mut far, mut paint) = (vec![], vec![], vec![]);
    for (s, moves) in parts { for f in s {
        let n = [cs * f.n[0] + sn * f.n[2], k(f.n[1]), cs * f.n[2] - sn * f.n[0]];
        let shift = match moves { 1 => swing * f.n[2], 2 => swing * -f.n[2], 3 => hop * f.n[1] + swing * (0.8 * f.n[0]) - swing.abs() * f.n[2], _ => hop * f.n[1] };
        let h = tall * f.d + shift + side * f.n[0] + (y - EYE) * f.n[1] + along * f.n[2];
        let (a, b) = plane(n, h, z);
        near.extend(a);
        far.extend(b);
        let key = (n[0] * LIGHT[0] + n[2] * LIGHT[2] + f.n[1] * LIGHT[1]).relu();
        let fill = f.n[1] * 0.5 + 0.5;
        for c in 0..3 { paint.push(if f.glows { k(f.base[c]) } else { (key * [0.68, 0.58, 0.42][c] + 0.46 + 0.14 * fill) * f.base[c] } + flash) }
        paint.extend([k(1.0), k(0.0), k(0.0)]);
    } }
    near.extend(far);
    near.extend(shadow(x + 0.25, z + 0.05, tall * 0.62, EPS_EDGES));
    near.resize(near.len().next_multiple_of(BLOCK), k(0.0));
    near.extend(paint);
    near
}

/// Which way a face can point, seen from the eye: at it, away from it, or either.
#[derive(Clone, Copy, Default)]
struct Side { near: bool, far: bool }
/// Tries everything that can stand in column `c`, everywhere it can be while in row `r` of the view.
fn sides(map: &[[Option<Slot>; COLS]], shapes: &[Vec<Solid>], r: usize, c: usize) -> Vec<Side> {
    let steps = |lo: f32, hi: f32, n: usize| (0..=n).map(move |i| lo + (hi - lo) * i as f32 / n as f32);
    let mut out = vec![Side::default(); PARTS * FACES];
    let (z0, z1) = ((Z0 + GAP * (r as f32 - 1.0)).max(Z0 - 0.5), (Z0 + GAP * (r as f32 + 1.0)).min(Z1 + 0.5));
    for (row, s) in map.iter().enumerate().filter_map(|(j, m)| m[c].as_ref().map(|s| (j, s))) {
        // The camera follows Eps, who is one or two rows behind row 0 of the view.
        let at: Vec<f32> = (0..=4).map(|i| (row as f32 - r as f32 + 0.5 + i as f32 * 0.75) * GAP).collect();
        let lo = at.iter().map(|z| middle(*z) - half_width(*z)).fold(f32::MAX, f32::min) * FOLLOW - 1.2;
        let hi = at.iter().map(|z| middle(*z) + half_width(*z)).fold(f32::MIN, f32::max) * FOLLOW + 1.2;
        let moves: &[f32] = if s.entity.is_some() { &[-3.2, 0.0, 3.6] } else { &[0.0] };
        let kinds = [s.kind, match s.kind { Kind::Stump => Kind::Blossom, Kind::DeadTree => Kind::Maple, k => k }];
        for z in steps(z0, z1, 6) { for cam in steps(lo.max(-CAM_MAX), hi.min(CAM_MAX), 8) { for dx in moves {
            let x = s.x + dx - cam;
            if x.abs() > HALF_U * z + REACH + 0.2 { continue }
            for kind in kinds { for (i, f) in shapes[kind as usize].iter().flatten().enumerate() { for size in [0.1, s.size] {
                let h = size * f.d + f.n[0] * x + f.n[1] * -EYE + f.n[2] * z;
                out[i].near |= h < 0.03;
                out[i].far |= h > -0.03;
            } } }
        } } }
    }
    out
}

/// Per pixel: which solid is hit, and which of its faces. `layers` go from far to near and list, for
/// each solid, the faces that can matter. The outputs are how much of the pixel belongs to each near
/// face, and how much shadow falls on the ground. The colours come later.
fn draw(i: &[S], layers: &[(Vec<Side>, Vec<usize>)]) -> Vec<S> {
    let most = |mut x: Vec<S>| {
        while x.len() > 1 { x = x.chunks(2).map(|p| if p.len() == 2 { p[0].maxp(p[1]) } else { p[0] }).collect() }
        x.first().copied().unwrap_or(k(0.0))
    };
    // The largest, and for each what tells against it: channels that are 0 only for the winner.
    let contest = |x: Vec<S>| {
        let mut x: Vec<(S, Vec<Vec<S>>)> = x.into_iter().map(|x| (x, vec![vec![]])).collect();
        while x.len() > 1 {
            x = x.chunks(2).map(|p| {
                let [(a, of_a), (b, of_b)] = p else { return p[0].clone() };
                let more = (*b - *a).relu();
                let first = (more * -SHARP + 1.0).relu(); // 1 if a wins, 0 if b wins
                let against = |list: &Vec<Vec<S>>, s: S| list.iter().map(|l| { let mut l = l.clone(); l.push(s); l }).collect::<Vec<_>>();
                let mut both = against(of_a, -first + 1.0);
                both.extend(against(of_b, first));
                (a.relu() + more, both)
            }).collect();
        }
        x.pop().unwrap()
    };
    struct Hit { on: S, off: S, faces: Vec<Vec<S>> }
    let (mut at, mut hits, mut shade) = (0, vec![], vec![]);
    for (sides, edges) in layers {
        let mut take = |yes: &dyn Fn(&Side) -> bool| -> Vec<Vec<S>> { sides.chunks(FACES).map(|c| c.iter().filter(|s| yes(s)).map(|_| { at += 1; i[at - 1] }).collect()).collect() };
        let (near, far) = (take(&|s| s.near), take(&|s| s.far));
        for (near, far) in near.into_iter().zip(far) {
            if near.is_empty() { continue }
            // A ray hits a convex solid if it enters through every front face before it leaves by a
            // back face. (The difference is scaled up only after it has been rounded: at 2000 times
            // the size, fp16 would lose the difference between 0 and 1.) A tie counts as a hit.
            let (enter, faces) = contest(near);
            let late = enter + most(far) - NEAREST;
            hits.push(Hit { on: (-late + STEP).relu() * OUTLINE, off: late.relu() * OUTLINE, faces });
        }
        for e in edges { shade.push((sum(i[at..at + e].iter().copied()) * -40.0 + 1.0).relu()); at += e }
    }
    let mut out = vec![];
    for (s, h) in hits.iter().enumerate() {
        // The front face entered last is the one we see, unless a later solid covers it.
        let hidden = h.off + sum(hits[s + 1..].iter().map(|h| h.on));
        for against in &h.faces { out.push((-(hidden + sum(against.iter().copied())) + 1.0).relu()) }
    }
    out.push(sum(shade).relu());
    out
}

/// Which triangle of the ground is at (x, z), both in cells: numbered along x, then z.
fn triangle(i: &[S]) -> Vec<S> {
    let step = |x: S| -(-(x * 2000.0).relu() + 1.0).relu() + 1.0;
    let (x, z) = (i[0].relu(), i[1].relu());
    let row = sum((1..CELLS_Z).map(|n| step(z - n as f32)));
    let within = (z - row).relu();
    vec![(row * (2 * CELLS_X) as f32 + sum((1..CELLS_X).map(|n| step(x - n as f32))) + sum((0..CELLS_X).map(|n| step(x - within - n as f32)))).relu()]
}

/// Bars, typed text and outlines out of the layers of flat pictures: darkness, then colour to add.
fn overlay(i: &[S]) -> Vec<S> {
    // (`chain` takes a plain input for positive already; these are not.)
    let above = |c: usize| (i[c] * 0.5).relu() * 2.0;
    let ink = (i[INK] - above(ORDER)).relu();
    let name = (ink + i[NAME] - 1.0).relu();
    let bar = |a: usize, cut: usize| (i[a] - above(cut)).relu();
    let (life, foe) = (bar(LIFE_BAR, LIFE_CUT), bar(FOE_BAR, FOE_CUT));
    let dark = (i[SHADE] * 0.80 + (-i[INK]).relu()).relu();
    let rgb = |c: usize| (i[RED + c] + ink - name * [0.0, 0.26, 0.62][c] + life * [0.36, 0.86, 0.52][c] + foe * [0.98, 0.42, 0.36][c]).relu();
    vec![dark, rgb(0), rgb(1), rgb(2)]
}

pub struct Game { pub graph: Graph, pub states: usize }

pub fn build(w: usize, h: usize) -> Game {
    let mut g = Graph::default();
    let (script, map, shapes) = (Script::new(), map(), shapes());
    let view = 2.0 * HALF_U * h as f32 / w as f32; // height of the screen in v
    let u_at = |x: usize| ((x as f32 + 0.5) / w as f32 * 2.0 - 1.0) * HALF_U;
    let v_at = |y: usize| (HORIZON - (y as f32 + 0.5) / h as f32) * view;
    let line = |v: f32| ((HORIZON - v / view) * h as f32).clamp(0.0, h as f32);
    let rays = |g: &mut Graph, y0: usize, y1: usize, x0: usize, x1: usize| g.image(3, y1 - y0, x1 - x0, |c, y, x| [u_at(x0 + x), v_at(y0 + y), 1.0][c]);
    // Puts a piece of an image in its place in one of `h` x `w`, with zeros around it.
    let fit = |g: &mut Graph, t: T, y0: usize, x0: usize, h: usize| {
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

    // ---- The rules ----
    let states = script.states();
    let host = g.param(Ty::F16, &[1, HOST, 1, 1]);
    let state = g.param(Ty::F16, &[1, states, 1, 1]);
    let seed = g.param(Ty::I32, &[1, RANDOM, 1, 1]);
    g.model.limit(seed, 30268);
    // Small random number generators in exact integers. They turn every frame.
    let mul = g.i32(&[1, RANDOM, 1, 1], &[171, 172, 170, 157].repeat(4));
    let inc = g.i32(&[1, RANDOM, 1, 1], &(0..RANDOM as i32).map(|i| 11 + 1013 * i).collect::<Vec<_>>());
    let modulus = g.i32(&[1, 1, 1, 1], &[30269]);
    let t = g.bin("Multiply", seed, mul);
    let t = g.bin("Add", t, inc);
    let new_seed = g.bin("FloorMod", t, modulus);
    let rnd = g.convert(new_seed, Ty::F16);
    let scale = g.f16(&[1, 1, 1, 1], &[0.998 / 30269.0]);
    let rnd = g.bin("Multiply", rnd, scale);
    let all = g.concat(1, &[host, state, rnd]);
    let mut art = vec![];
    let parts = g.net_parts(all, |i| {
        let f = logic(i, &script, &map);
        // Filters `[out, in]` for the flat pictures.
        let flat = f.flat.map(|f| { let w = (0..BLOCK).flat_map(|o| f.weights.iter().map(move |w| if o < LAYERS { w[o] } else { k(0.0) }).collect::<Vec<_>>()).collect::<Vec<_>>(); art.push(f.art); w });
        let sky = (0..BLOCK * BLOCK).map(|i| { let (o, i) = (i / BLOCK, i % BLOCK); if o < 3 && i < 3 * MOODS && i % 3 == o { f.sky[i / 3] } else { k(0.0) } }).collect();
        // Ground: its colour, and glitter in three rhythms.
        let shine = (0..BLOCK * 8).map(|i| { let (o, i) = (i / 8, i % 8); if o < 3 && i == o { k(1.0) } else if o < 3 && (3..6).contains(&i) { f.shine[i - 3] } else { k(0.0) } }).collect();
        let haze = (0..BLOCK).map(|o| if o < 3 { f.haze[o] } else { k(0.0) }).collect();
        // The finish: the light of the region, then the darkness of the flat pictures.
        let finish = (0..BLOCK * 2 * BLOCK).map(|i| { let (o, i) = (i / (2 * BLOCK), i % (2 * BLOCK)); match o { 0..3 if i == o => f.tint[o], 0..3 if i == BLOCK => k(-1.0), 3..6 if i == BLOCK + o - 2 => k(1.0), _ => k(0.0) } }).collect();
        let view = vec![k(1.0), k(0.0), f.ground[0], k(0.0), k(1.0), f.ground[1]];
        let [top, mid, bot] = flat;
        let mut eps = f.eps;
        eps.resize(BLOCK, k(0.0));
        vec![f.state, f.base, f.places, eps, sky, shine, haze, finish, view, top, mid, bot]
    });
    let part = |g: &mut Graph, i: usize, s: &[usize]| g.reshape(parts[i], s);
    let new_state = part(&mut g, 0, &[1, states, 1, 1]);
    let base = part(&mut g, 1, &[1, ROWS, 1, 1]);
    let places = part(&mut g, 2, &[1, ATTRS, 1, VIEW * COLS]);
    let eps_args = part(&mut g, 3, &[1, BLOCK, 1, 1]);
    let sky_filter = part(&mut g, 4, &[BLOCK, BLOCK, 1, 1]);
    let shine = part(&mut g, 5, &[BLOCK, 8, 1, 1]);
    let haze_filter = part(&mut g, 6, &[BLOCK, 1, 1, 1]);
    let finish = part(&mut g, 7, &[BLOCK, 2 * BLOCK, 1, 1]);
    let ground_view = part(&mut g, 8, &[2, 3, 1, 1]);
    let flat_filters: Vec<T> = (0..3).map(|i| part(&mut g, 9 + i, &[BLOCK, art[i].len(), 1, 1])).collect();

    // ---- The world ----
    let out = g.net(places, |i| place(i, &shapes));
    let all_faces = PARTS * FACES;
    let planes = 2 * all_faces + SHADOW_EDGES;
    let t = g.slice(out, 1, 0, planes * 3);
    let t = g.reshape(t, &[planes, 3, VIEW * COLS]);
    let t = g.transpose(t, &[2, 0, 1]);
    let planes_of = g.reshape(t, &[VIEW * COLS * planes, 3, 1, 1]);
    const PAINT: usize = 6;
    let t = g.slice(out, 1, (planes * 3).next_multiple_of(BLOCK), all_faces * PAINT);
    let t = g.reshape(t, &[all_faces, PAINT, VIEW * COLS]);
    let t = g.transpose(t, &[2, 0, 1]);
    let paint_of = g.reshape(t, &[VIEW * COLS * all_faces, PAINT]);

    let out = g.net(eps_args, |i| eps_planes(i, &eps()));
    let parts = eps().len();
    let eps_faces = parts * FACES;
    let t = g.slice(out, 1, 0, (2 * eps_faces + EPS_EDGES) * 3);
    let eps_planes_of = g.reshape(t, &[2 * eps_faces + EPS_EDGES, 3, 1, 1]);
    let t = g.slice(out, 1, ((2 * eps_faces + EPS_EDGES) * 3).next_multiple_of(BLOCK), eps_faces * PAINT);
    let eps_paint = g.reshape(t, &[eps_faces, PAINT]);
    // Left and right, front and back can be seen; the bottom cannot, and the top is never behind.
    let eps_sides: Vec<Side> = (0..eps_faces).map(|i| Side { near: i % FACES != 2, far: i % FACES != 3 }).collect();
    let wanted = |sides: &[Side], n: usize| -> Vec<usize> { (0..n).filter(|i| sides[*i].near).chain((0..n).filter(|i| sides[*i].far).map(|i| n + i)).collect() };
    // Turns "how much of each face" into red, green, blue, coverage, coverage in front of Eps, shadow.
    let colour = |g: &mut Graph, x: T, paints: T, faces: &[usize]| {
        let p = g.pick(paints, faces);
        let mut last = vec![0.0; (g.shape(x)[1] - faces.len()) * PAINT];
        last[PAINT - 1] = 1.0;
        let last = g.f16(&[last.len() / PAINT, PAINT], &last);
        let p = g.concat(0, &[p, last]);
        let p = g.transpose(p, &[1, 0]);
        let n = g.shape(p)[1];
        let p = g.reshape(p, &[PAINT, n, 1, 1]);
        let p = g.pad(p);
        g.conv(x, p)
    };

    let split = (HORIZON * h as f32) as usize + 1; // where the ground starts
    let (mut bands, mut shadows) = (vec![], vec![]);
    for rows in GROUPS {
        let (z0, z1) = ((Z0 + GAP * (rows.start as f32 - 1.0)).max(Z0), (Z0 + GAP * rows.end as f32).min(Z1));
        let (y0, y1) = (line((TALLEST - EYE) / (z1 + 1.0)) as usize, line(-EYE / (z0 - 1.6)).ceil() as usize);
        let (mut which, mut layers, mut faces) = (vec![], vec![], vec![]);
        for r in rows.clone().rev() {
            let mut row_sides = vec![];
            let (mut near, mut far, mut shades) = (vec![], vec![], vec![]);
            for c in 0..COLS {
                let s = sides(&map, &shapes, r, c);
                let at = r * COLS + c;
                for i in 0..all_faces {
                    if s[i].near { near.push(at * planes + i); faces.push(at * all_faces + i) }
                    if s[i].far { far.push(at * planes + all_faces + i) }
                }
                if r < SHADED && PEOPLE.contains(&c) && s.iter().any(|s| s.near) { shades.push((0..SHADOW_EDGES).map(move |e| at * planes + 2 * all_faces + e)) }
                row_sides.extend(s);
            }
            which.extend(near);
            which.extend(far);
            layers.push((row_sides, vec![SHADOW_EDGES; shades.len()]));
            which.extend(shades.into_iter().flatten());
        }
        let mut f = g.pick(planes_of, &which);
        if rows.start == 0 { let e: Vec<usize> = (0..EPS_EDGES).map(|e| 2 * eps_faces + e).collect(); let e = g.pick(eps_planes_of, &e); f = g.concat(0, &[f, e]); layers.last_mut().unwrap().1.push(EPS_EDGES) }
        let f = g.pad(f);
        let view = rays(&mut g, y0, y1, 0, w);
        let x = g.conv(view, f);
        let x = g.relu(x);
        let x = g.chain(x, |i| draw(i, &layers));
        let x = colour(&mut g, x, paint_of, &faces);
        bands.push((x, y0, y1));
        if rows.start < SHADED {
            let from = split.max(y0);
            let s = g.slice(x, 2, from - y0, y1 - from);
            shadows.push(fit(&mut g, s, from - split, 0, h - split));
        }
    }

    // ---- Ground and sky ----
    let reach = |y: usize| (EYE / -v_at(split + y)).min(40.0);
    let fog = |y: usize| ((reach(y) - 17.0) / (Z1 - 17.0)).clamp(0.0, 1.0);
    let x = g.image(3, h - split, w, |c, y, x| [u_at(x) * reach(y) / CELL, (reach(y) - Z0) / CELL, 1.0][c]);
    let f = g.pad(ground_view);
    let x = g.conv(x, f);
    let x = g.chain(x, triangle);
    let x = g.slice(x, 1, 0, 1);
    // The part of the map around Eps, then one triangle of it per pixel.
    let n = CELLS_Z * CELLS_X * 2;
    let mut table = vec![0.0; n * 8 * ROWS];
    for b in 0..ROWS { for i in 0..n { let c = ground(b * 2 + i / (2 * CELLS_X), i % (2 * CELLS_X) / 2, i % 2, &map); for j in 0..6 { table[(i * 8 + j) * ROWS + b] = c[j] } } }
    // (In small portions: the NPU gets a layer with thousands of outputs wrong.)
    let portions: Vec<T> = table.chunks(960 * ROWS).map(|t| { let t = g.f16(&[t.len() / ROWS, ROWS, 1, 1], t); g.conv(base, t) }).collect();
    let near = g.concat(1, &portions);
    let near = g.reshape(near, &[n, 8]);
    let x = g.lookup(near, x);
    let x = g.conv(x, shine);
    let clear = g.image(BLOCK, h - split, w, |_, y, _| 1.0 - fog(y));
    let x = g.bin("Multiply", x, clear);
    let s = g.concat(1, &shadows);
    let s = g.chain(s, |i| { let light = (-sum(i[5..].iter().step_by(BLOCK).copied()) + 1.0).relu(); (0..3).map(|c| light * [0.36, 0.32, 0.24][c] + [0.64, 0.68, 0.76][c]).collect() });
    let x = g.bin("Multiply", x, s);
    let haze = g.image(1, h - split, w, |_, y, _| fog(y));
    let haze = g.conv(haze, haze_filter);
    let x = g.bin("Add", x, haze);
    let above = g.image(BLOCK, split, w, |c, y, x| if c < 3 * MOODS { sky(c / 3, u_at(x), v_at(y).max(0.0))[c % 3] } else { 0.0 });
    let above = g.conv(above, sky_filter);
    let x = g.concat(2, &[above, x]);

    // ---- Eps, minus what is in front ----
    let which: Vec<usize> = wanted(&eps_sides, eps_faces);
    let f = g.pick(eps_planes_of, &which);
    let f = g.pad(f);
    let (x0, x1, y0) = (w * 3 / 20, w * 17 / 20, h * 9 / 25);
    let view = rays(&mut g, y0, h, x0, x1);
    let t = g.conv(view, f);
    let t = g.relu(t);
    let t = g.chain(t, |i| draw(i, &[(eps_sides.clone(), vec![])]));
    let faces: Vec<usize> = (0..eps_faces).filter(|i| eps_sides[*i].near).collect();
    let me = colour(&mut g, t, eps_paint, &faces);
    let me = fit(&mut g, me, 0, x0, h - y0);
    let mut parts = vec![me];
    for &(band, b0, b1) in &bands[GROUPS.len() - FRONT..] { let from = b0.max(y0); let t = g.slice(band, 2, from - b0, b1 - from); parts.push(fit(&mut g, t, from - y0, 0, h - y0)) }
    let t = g.concat(1, &parts);
    let t = g.chain(t, |i| { let front = sum(i[BLOCK + 4..].iter().step_by(BLOCK).copied()); (0..4).map(|c| (i[c] - front * if c == 3 { 1.0 } else { 2.0 }).relu()).collect() });
    let me = fit(&mut g, t, y0, 0, h);

    // ---- One over the other ----
    // Whatever covers a pixel takes away all the colour behind it; then everything is added up.
    let mut parts = vec![x];
    for &(band, y0, _) in &bands { parts.push(fit(&mut g, band, y0, 0, h)) }
    parts.push(me);
    let n = parts.len();
    let x = g.concat(1, &parts);
    let x = g.chain(x, |i| {
        let seen: Vec<[S; 3]> = (0..n).map(|l| { let cover = sum((l + 1..n).map(|m| i[m * BLOCK + 3])); [0, 1, 2].map(|c| (i[l * BLOCK + c] - cover * 2.0).relu()) }).collect();
        (0..3).map(|c| sum(seen.iter().map(|s| s[c]))).collect()
    });

    // ---- Flat pictures, the light, and BGRA8 ----
    let mut parts = vec![];
    for ((list, filter), rows) in art.iter().zip(flat_filters).zip(art::split(h)) {
        let images: Vec<Image> = list.iter().map(|a| art::draw(*a, w, rows, h / 180)).collect();
        let t = g.image(images.len(), rows, w, |c, y, x| images[c].px[y * w + x]);
        parts.push(g.conv(t, filter));
    }
    let t = g.concat(2, &parts);
    let t = g.chain(t, overlay);
    let t = g.concat(1, &[x, t]);
    let t = g.conv(t, finish);
    let t = g.relu(t);
    let pack = g.f16(&[4, BLOCK, 1, 1], &(0..4 * BLOCK).map(|i| { let (o, i) = (i / BLOCK, i % BLOCK); if o < 3 && (i == 2 - o || i == 5 - o) { 255.0 } else { 0.0 } }).collect::<Vec<_>>());
    let x = g.conv(t, pack);
    let alpha = g.f16(&[1, 4, 1, 1], &[0.5, 0.5, 0.5, 255.0]);
    let x = g.bin("Add", x, alpha);
    let x = g.clamp(x, 0.0, 255.0);
    let x = g.transpose(x, &[0, 2, 3, 1]);
    let x = g.convert(x, Ty::U8);
    for t in [x, new_state, new_seed] { g.result(t) }
    Game { graph: g, states: 2 }
}

/// What the host tells the network each frame.
#[derive(Default, Clone, Copy)]
pub struct Input { pub dt: f32, pub x: f32, pub z: f32, pub space: bool, pub again: bool, pub title: bool }
impl Input { pub fn pack(self) -> [u16; HOST] { let b = |b| half(b as u32 as f32); let mut v = [0; HOST]; v[..6].copy_from_slice(&[half(self.dt), half(self.x), half(self.z), b(self.space), b(self.again), b(self.title)]); v } }
