//! The rules, as scalar code that is compiled into network layers: walking, talking, fighting,
//! growing, and the numbers the renderer needs. There are no branches and no pointers. Whatever is
//! "current" (the row Eps stands in, the line being spoken, the opponent) is a one-hot vector in the
//! state, and changing it is a matrix product and a ReLU.
use crate::art::{typed, Art};
use crate::net::{k, sum, BLOCK, S};
use crate::story::*;
use crate::world::*;

/// (All of these are whole blocks of 16 channels, see `net.rs`.)
pub const HOST: usize = 16;
pub const RANDOM: usize = 16;
/// Rows of the world that are drawn, and the depth range in which things have their full size.
pub const VIEW: usize = 6;
pub const Z0: f32 = 9.5;
pub const Z1: f32 = Z0 + GAP * (VIEW - 1) as f32;
pub const EYE: f32 = 5.5;
/// How far Eps is from the camera when walking, and when talking or fighting.
pub const FAR: f32 = 16.0;
pub const CLOSE: f32 = 13.7;
pub const CAM_MAX: f32 = 6.5;
/// How much of Eps's way to the side the camera goes along.
pub const FOLLOW: f32 = 0.72;
/// Per place in the world: its kind (one-hot), then these.
pub const AX: usize = KINDS; pub const AY: usize = KINDS + 1; pub const AZ: usize = KINDS + 2; pub const ASIZE: usize = KINDS + 3; pub const AFLASH: usize = KINDS + 4; pub const AFRONT: usize = KINDS + 5; pub const AFOG: usize = KINDS + 6;
pub const ATTRS: usize = (KINDS + 10).next_multiple_of(BLOCK);
/// How far apart two opponents stand.
const APART: f32 = 4.4;
const STARTS: usize = 3;
const LAST_ROW: usize = 58;

macro_rules! state { ($($n:ident)*) => { names!(@ 0usize; $($n)*); const SCALARS: usize = [$(stringify!($n)),*].len(); }; }
macro_rules! names { (@ $i:expr; $n:ident $($r:ident)*) => { pub const $n: usize = $i; names!(@ $i + 1; $($r)*); }; (@ $i:expr;) => {}; }
state!(PX PZ VX VZ FS FC WALK MOVE CLOCK DIST CAM HELD HELDX STARTED REVEAL CHOICE LIFE SPARK LEVEL XP PATCHES FOELIFE TIMER PERFECT MISSED CHARGE TURNS CARD UP HURT_FOE HURT_EPS HARM_FOE HARM_EPS);
pub const AT_ROW: usize = SCALARS;
const MOOD: usize = AT_ROW + ROWS;
const REGION: usize = MOOD + MOODS;
pub const PHASE: usize = REGION + 4;
pub const PICK: usize = PHASE + 3;
const DID: usize = PICK + 4;
const BEFORE: usize = DID + 4;
pub const FLAG: usize = BEFORE + 4;
pub const FOE: usize = FLAG + FLAGS;
pub const LINE: usize = FOE + ACTORS;

/// The scenes as numbered lines.
pub struct Script { pub entities: Vec<Entity>, pub scenes: Vec<Scene>, pub first: Vec<usize>, pub lines: Vec<(&'static str, &'static str)> }
impl Script {
    pub fn new() -> Script {
        let scenes = scenes();
        let (mut first, mut lines) = (vec![], vec![]);
        for s in &scenes { first.push(lines.len()); lines.extend(&s.lines) }
        Script { entities: entities(), scenes, first, lines }
    }
    fn at(&self, name: &str) -> usize { self.first[self.scenes.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("no scene {name}"))] }
    pub fn states(&self) -> usize { (LINE + self.lines.len()).next_multiple_of(BLOCK) }
}

/// Channels of the flat pictures.
pub const INK: usize = 0; pub const ORDER: usize = 1; pub const SHADE: usize = 2; pub const RED: usize = 3; pub const GREEN: usize = 4; pub const BLUE: usize = 5; pub const NAME: usize = 6; pub const LIFE_BAR: usize = 7; pub const LIFE_CUT: usize = 8; pub const FOE_BAR: usize = 9; pub const FOE_CUT: usize = 10;
pub const LAYERS: usize = 11;
pub struct Flat { pub art: Vec<Art>, pub weights: Vec<[S; LAYERS]> }
impl Flat {
    fn new() -> Flat { Flat { art: vec![], weights: vec![] } }
    fn put(&mut self, a: Art, w: &[(usize, S)]) { let mut v = [k(0.0); LAYERS]; for (i, s) in w { v[*i] = *s } self.art.push(a); self.weights.push(v) }
}

/// What the logic hands to the renderer.
pub struct Frame { pub state: Vec<S>, pub base: Vec<S>, pub places: Vec<S>, pub eps: Vec<S>, pub ground: Vec<S>, pub shine: Vec<S>, pub sky: Vec<S>, pub haze: Vec<S>, pub tint: Vec<S>, pub flat: [Flat; 3] }

fn both(a: S, b: S) -> S { (a + b - 1.0).relu() }
fn all(x: &[S]) -> S { (sum(x.iter().copied()) - (x.len() - 1) as f32).relu() }
fn not(a: S) -> S { -a + 1.0 }
fn clamp(x: S, r: f32) -> S { x - (x - r).relu() + (-x - r).relu() }
/// Exactly 0 or 1: is x above 0? `pos` can land in between, which would ruin a one-hot vector.
fn yes(x: S) -> S { (x.pos() - 0.5).pos() }
/// Is a whole number, which is never negative, 0?
fn none(x: S) -> S { (-x + 1.0).relu() }
fn table(x: &[S], f: impl Fn(usize) -> f32) -> S { sum((0..x.len()).filter(|i| f(*i) != 0.0).map(|i| x[i] * f(i))) }

pub fn logic(i: &[S], script: &Script, map: &[[Option<Slot>; COLS]]) -> Frame {
    let (host, rest) = i.split_at(HOST);
    let (s, rnd) = rest.split_at(script.states());
    let (dt, ax, az, space, again, title) = (host[0], host[1], host[2], host[3], host[4], host[5]);
    let at = &s[AT_ROW..AT_ROW + ROWS];
    let flag = &s[FLAG..FLAG + FLAGS];
    let foe = &s[FOE..FOE + ACTORS];
    let line = &s[LINE..LINE + script.lines.len()];
    let people = &script.entities;
    let n = script.lines.len();

    // ---- What is going on ----
    let boot = not(sum(at.iter().copied())); // a state of all zeros: a new story
    let started = s[STARTED];
    let press = (space - s[HELD]).relu();
    let go_on = both(press, started);
    let talking = sum(line.iter().copied());
    let (menu, mine, theirs) = (s[PHASE], s[PHASE + 1], s[PHASE + 2]);
    let fighting = menu + mine + theirs;
    let walking = (started - talking - fighting).relu();
    let is = |kind: Kind| table(foe, |e| (people[e].kind == kind) as u32 as f32);
    let of_foe = |f: &dyn Fn(&Foe) -> f32| table(foe, |e| people[e].foe.as_ref().map_or(0.0, f));

    // ---- Talking ----
    let (px, pz) = (s[PX], s[PZ]);
    let row = table(at, |j| j as f32);
    let full = yes((s[REVEAL] - table(line, |l| typed(script.lines[l].1)) + 0.5).sat() - 0.1);
    let done = all(&[go_on, full, talking]);
    let choice = (s[CHOICE] + ax * 2.0 - not(table(line, |l| (script.lines[l].1 == crate::story::CHOICE) as u32 as f32)) * 9.0).sat();
    // Where people are, seen from Eps.
    let spot = |e: usize| {
        let p = &people[e];
        let x = p.x + middle(world_z(p));
        let x = match p.aside { Some((f, dx)) => flag[f] * dx + x, None => k(x) };
        (x, table(at, |j| ((p.row as f32 - j as f32) * GAP).clamp(-12.0, 12.0)) + 2.0 - pz)
    };
    let blink = ((s[CLOCK] * 2.0).sin() + 0.45).pos();
    let mut starts: Vec<Vec<S>> = vec![vec![]; n];
    let mut offers = vec![];
    let mut met: Vec<Vec<S>> = vec![vec![]; ACTORS];
    for (i, scene) in script.scenes.iter().enumerate() { if let Some(e) = scene.who {
        let (x, z) = spot(e);
        let p = &people[e];
        // Some people cannot be walked past.
        let wide = scene.touch && [DROPOUT, OVER, MAX, PRUNER].contains(&e);
        let (rx, rz) = if wide { (30.0, 2.4) } else if scene.touch { (1.7, 1.5) } else { (2.5, 2.3) };
        let mut need = vec![yes(-(x - px).abs() + rx), yes(-z.abs() + rz), walking];
        need.extend(scene.yes.iter().map(|f| flag[*f]));
        need.extend(scene.no.iter().map(|f| not(flag[*f])));
        if let Some(f) = p.gone { need.push(not(flag[f])) }
        let start = if scene.touch { all(&need) } else { offers.push(all(&need)); need.push(press); all(&need) };
        starts[script.first[i]].push(start);
        met[e].push(start);
    } }
    starts[script.at("intro")].push(all(&[press, not(started), not(flag[INTRO]), not(title)]));

    // ---- Fighting ----
    let (life, spark, level) = (s[LIFE], s[SPARK], s[LEVEL]);
    let full_life = level * 6.0 + 16.0;
    let pick = &s[PICK..PICK + 4];
    let did = &s[DID..DID + 4];
    let old = &s[BEFORE..BEFORE + 4];
    let (right, left) = ((ax.relu() - s[HELDX].relu()).relu(), ((-ax).relu() - (-s[HELDX]).relu()).relu());
    let (right, left) = (both(yes(right - 0.5), menu), both(yes(left - 0.5), menu));
    let new_pick: Vec<S> = (0..4).map(|i| (pick[i] - right - left).relu() + both(pick[(i + 3) % 4], right) + both(pick[(i + 1) % 4], left)).collect();
    let can_surge = both(flag[SURGE], yes(spark - 2.5));
    let has_patch = yes(s[PATCHES] - 0.5);
    let barred = both(pick[2], not(can_surge)) + both(pick[3], not(has_patch));
    let act = (go_on + menu - 1.0 - barred).relu();
    let t = s[TIMER];
    let after = (t + dt).relu(); // rounded here, so that every use sees the same number
    let reached = |x: f32| yes(after - x);
    let (t30, t50, t95) = (yes(t - 0.26), yes(t - 0.5), yes(t - 0.95));
    let strike_now = both(reached(0.5), not(t50));
    let window = t30 - t50;
    let turn = mine + theirs;
    // Pressing at the right moment helps; pressing too early spoils it.
    let perfect = (s[PERFECT] + (go_on + turn + window - s[MISSED] - 2.0).relu()).sat();
    let missed = (s[MISSED] + all(&[go_on, turn, yes(t - 0.06) - t30])).sat();

    let power = level * 2.0 + 3.0;
    let blow = power + (rnd[0] * 3.0).floor() - 1.0;
    let blow = blow + perfect * 2.0 + s[PERFECT] * level;
    let friends = both(is(Kind::Pruner), flag[SUMMED]);
    let blow = blow + friends * 6.0;
    let blow = (blow + did[2] * blow * 1.1).floor();
    let learned = both(is(Kind::Overfit), sum((0..4).map(|i| both(did[i], old[i]))));
    let rounds = (is(Kind::Pruner) - flag[SUMMED]).relu();
    let nothing = learned + rounds;
    let attack = did[0] + did[2];
    let my_hit = both(strike_now, mine);
    let harm_foe = (blow - (nothing - attack - my_hit + 2.0) * 200.0).relu();
    let foe_life = (s[FOELIFE] - harm_foe).relu();
    let beaten = none(s[FOELIFE]);
    let mine_over = both(mine, t95);
    let won = both(mine_over, beaten);
    let answer = (mine_over - won).relu();

    let bully = is(Kind::Max) + both(is(Kind::Pruner), flag[SUMMED]);
    let gather = (bully - s[CHARGE]).relu(); // this turn only gathers strength
    let hit = of_foe(&|f| f.hit);
    let wild = both(is(Kind::Nan), yes(rnd[1] - 0.5));
    let hurt = hit * 0.85 + hit * rnd[2] * 0.3 + (s[CHARGE] * hit) * 1.2 + wild * 5.0 - both(is(Kind::Nan), not(wild)) * 3.0;
    let soften = did[1] * -0.75 - perfect * 0.5 + both(did[1], perfect) * 0.35 + 1.0;
    let hurt = (hurt.relu() * soften).floor() + 1.0;
    let their_hit = both(strike_now, theirs);
    let harm_eps = (hurt - (gather - their_hit + 1.0) * 200.0).relu();
    let theirs_over = both(theirs, t95);
    let lost = both(theirs_over, none(life));
    let sum_up = all(&[theirs_over, rounds, yes(s[TURNS] - 1.5), not(lost)]);
    let back = (theirs_over - lost - sum_up).relu();
    let charge = (s[CHARGE] + both(theirs_over, gather) - (theirs_over - gather).relu()).relu();

    // ---- The story moves on ----
    let next: Vec<S> = line.iter().map(|l| both(*l, done)).collect();
    let mut set: Vec<Vec<S>> = (0..FLAGS).map(|f| vec![flag[f]]).collect();
    let (mut fight, mut respawn) = (vec![], vec![]);
    for (i, scene) in script.scenes.iter().enumerate() {
        let end = script.first[i] + scene.lines.len() - 1;
        for l in script.first[i]..end { starts[l + 1].push(next[l]) }
        for f in scene.set { set[*f].push(next[end]) }
        match scene.then {
            Then::End => {}
            Then::Fight => fight.push(next[end]),
            Then::Respawn => respawn.push(next[end]),
            Then::Choose(a, b) => { starts[script.at(a)].push((next[end] - s[CHOICE]).relu()); starts[script.at(b)].push(both(next[end], s[CHOICE])) }
        }
    }
    for (e, p) in people.iter().enumerate() { if let Some(f) = &p.foe { let w = both(won, foe[e]); starts[script.at(f.after)].push(w); set[f.flag].push(w) } }
    starts[script.at("lost")].push(lost);
    starts[script.at("sum")].push(sum_up);
    let (fight, respawn) = (sum(fight), sum(respawn));
    let begun: Vec<S> = starts.into_iter().map(sum).collect();
    let any_new = sum(begun.iter().copied());
    let new_line: Vec<S> = (0..n).map(|l| (line[l] - done).relu() + begun[l]).collect();
    let reveal = (s[REVEAL] + dt * 330.0 + go_on * 1000.0 - (any_new + done) * 5000.0).relu();
    let reveal = reveal - (reveal - 1000.0).relu();
    let new_flag: Vec<S> = set.into_iter().map(|x| if x.len() == 1 { x[0] } else { sum(x).sat() }).collect();
    let new_foe: Vec<S> = (0..ACTORS).map(|e| (foe[e] - walking).relu() + sum(met[e].iter().copied())).collect();

    let phase = [(menu - act).relu() + fight + back, (mine - mine_over).relu() + act, (theirs - theirs_over).relu() + answer];
    let turned = fight + back + act + mine_over + theirs_over;
    let timer = (after - turned * 9.0).relu();
    let timer = timer - (timer - 3.0).relu();
    let new_did: Vec<S> = (0..4).map(|i| (did[i] - act - fight).relu() + both(pick[i], act)).collect();
    let new_old: Vec<S> = (0..4).map(|i| (old[i] - act - fight).relu() + both(did[i], act)).collect();

    // Growing.
    let need = level * 4.0 + 4.0;
    let grown = both(yes(s[XP] - need + 0.5), not(yes(level - 8.5)));
    let xp = (s[XP] + (of_foe(&|f| f.xp) - not(won) * 200.0).relu() - (need - not(grown) * 200.0).relu()).relu();
    let new_level = level + grown + boot;
    let mend = both(my_hit, did[3]);
    let filled = new_flag[SUMMED] - flag[SUMMED]; // friends help in every way
    let new_life = life - harm_eps + mend * 30.0 + won * 6.0 + (grown + respawn + boot + filled) * 200.0;
    let new_life = new_life.relu();
    let new_life = new_life - (new_life - full_life - (grown + boot) * 6.0).relu();
    let good = all(&[my_hit, perfect, attack.sat()]);
    let new_spark = (spark + both(my_hit, did[1]) * 2.0 + good + both(their_hit, perfect) - both(my_hit, did[2]) * 3.0 + (respawn + boot + filled) * 3.0).relu();
    let new_spark = new_spark - (new_spark - 9.0).relu();
    let patches = s[PATCHES] - mend + sum((P1_GOT..=P6_GOT).map(|f| new_flag[f] - flag[f])) + boot;

    // ---- Walking ----
    let rate = clamp(dt * 11.0, 1.0);
    let speed = 6.2;
    let diagonal = both(ax.abs(), az.abs()) * -0.28 + 1.0;
    let (wx, wz) = (ax * diagonal, az * diagonal);
    let vx = s[VX] + ((wx - not(walking) * 9.0).relu() * speed - (-wx - not(walking) * 9.0).relu() * speed - s[VX]) * rate;
    let vz = s[VZ] + ((wz - not(walking) * 9.0).relu() * speed - (-wz - not(walking) * 9.0).relu() * speed - s[VZ]) * rate;
    let (dx, dz) = (vx * dt, vz * dt);
    // Things in the way: not into them from outside, but always out of them.
    let mut things = vec![];
    for r in -1i32..=1 { for c in 0..COLS {
        let get = |f: &dyn Fn(&Slot) -> f32, none: f32| table(at, |j| map.get((j as i32 + r) as usize).and_then(|m| m[c].as_ref()).filter(|s| s.solid[0] > 0.0).map_or(none, f));
        if (0..ROWS).all(|j| map[j][c].is_none_or(|s| s.solid[0] == 0.0)) { continue }
        things.push((get(&|s| s.x, 0.0) - px, get(&|s| s.z, 0.0) + r as f32 * GAP - pz, get(&|s| s.solid[0] + 0.42, -9.0), get(&|s| s.solid[1] + 0.36, -9.0)));
    } }
    for (e, p) in people.iter().enumerate() {
        if p.kind == Kind::Patch || p.kind == Kind::Dropout { continue }
        let (x, z) = spot(e);
        let r = p.gone.map_or(k(0.95), |f| flag[f] * -20.0 + 0.95);
        things.push((x - px, z, r, r * 0.85));
    }
    let mut stop = [vec![], vec![]];
    for (x, z, rx, rz) in things {
        let (ix, iz) = ((rx - x.abs()).pos(), (rz - z.abs()).pos());
        let inside = both(ix, iz);
        stop[0].push((both((rx - (x - dx).abs()).pos(), iz) - inside).relu());
        stop[1].push((both(ix, (rz - (z - dz).abs()).pos()) - inside).relu());
    }
    let free = |x: &[S]| (-sum(x.iter().copied()) + 1.0).relu();
    let (dx, dz) = (dx * free(&stop[0]), dz * free(&stop[1]));
    // In a fight Eps takes a place to the left of the opponent, in the same row.
    let foe_x = table(foe, |e| people[e].x + middle(world_z(&people[e])));
    let foe_z = table(foe, |e| people[e].row as f32 * GAP + 2.0) - row * GAP - pz;
    let foe_now = foe_x + sum((0..ACTORS).filter_map(|e| people[e].aside.map(|(f, dx)| both(foe[e], flag[f]) * dx)));
    let opposed = sum((0..ACTORS).filter_map(|e| people[e].foe.as_ref().map(|f| (foe[e] - flag[f.flag]).relu())));
    let busy = (talking + fighting).sat();
    let arena = both(opposed, busy);
    let pull = clamp(dt * 6.0, 1.0);
    let dx = dx * walking + clamp((foe_x - APART - px) * pull, 0.35) * arena;
    let dz = dz * walking + clamp(foe_z * pull, 0.35) * arena;
    let lo = table(at, |j| middle(j as f32 * GAP + 2.0) - half_width(j as f32 * GAP + 2.0)) + 0.2;
    let hi = table(at, |j| middle(j as f32 * GAP + 2.0) + half_width(j as f32 * GAP + 2.0)) - 0.2;
    let slope = |f: &dyn Fn(f32) -> f32| { let a = table(at, |j| (f(j as f32 * GAP + 4.0) - f(j as f32 * GAP)) / GAP); a * (pz - 2.0) };
    let (lo, hi) = (lo + slope(&|z| middle(z) - half_width(z)), hi + slope(&|z| middle(z) + half_width(z)));
    let nx = px + dx;
    let nx = nx + ((lo - nx).relu() - (nx - hi).relu()) * walking * 0.35;
    // The row is one-hot, so that places far away are as exact as near ones.
    let nz = pz + dz + boot * 2.0;
    let nz = nz + (-nz + 0.3 - not(at[STARTS]) * 50.0).relu() - (nz - 3.5 - not(at[LAST_ROW]) * 50.0).relu();
    let (up, down) = (yes(nz - GAP), yes(-nz));
    let new_z = nz - up * GAP + down * GAP;
    let stay = not(up + down) - respawn;
    let home = |j: usize| [STARTS + 1, 16, 31, 46].iter().position(|h| *h == j);
    let new_at: Vec<S> = (0..ROWS).map(|j| {
        let mut x = both(at[j], stay) + if j > 0 { both(at[j - 1], up) } else { k(0.0) } + if j + 1 < ROWS { both(at[j + 1], down) } else { k(0.0) };
        if let Some(r) = home(j) { x = x + both(s[REGION + r], respawn) + boot * (r == 0) as u32 as f32 }
        x
    }).collect();
    let nx = (respawn + boot).pick(table(&s[REGION..REGION + 4], |r| middle([STARTS + 1, 16, 31, 46][r] as f32 * GAP + 2.0)), nx);

    // Which way Eps looks: turn towards the keys, or towards whoever is there.
    let (fs, fc) = (s[FS], s[FC]);
    let facing = sum(foe.iter().copied());
    let looks = both(facing, not(walking));
    let tx = wx * walking + looks * clamp(foe_now - px, 1.0);
    let tz = wz * walking + looks * clamp(foe_z, 1.0);
    let turn_by = clamp((fc * tx - fs * tz + (-(fs * tx + fc * tz)).relu()) * clamp(dt * 13.0, 0.6), 0.6);
    let (fs2, fc2) = (fs + turn_by * fc, fc - turn_by * fs + boot);
    let fix = (fs2 * fs2 + fc2 * fc2) * -0.5 + 1.5;
    let (fs2, fc2) = (fs2 * fix, fc2 * fix);

    let wrap = |x: S| x - yes(x - std::f32::consts::TAU) * std::f32::consts::TAU;
    let moving = (vx.abs() + vz.abs()) * walking * 0.22 + (dx.abs() + dz.abs()) * arena * 6.0;
    let moving = s[MOVE] + (moving.sat() - s[MOVE]) * rate;
    let walk = wrap(s[WALK] + dt * 12.0 * moving);
    let clock = wrap(s[CLOCK] + dt);
    let ease = (dt * 4.0 + respawn + boot).sat();
    let dist = s[DIST] + (busy * (CLOSE - FAR) + FAR - s[DIST]) * ease;
    let cam = s[CAM] + (arena.pick(foe_x - APART * 0.5, nx * FOLLOW) - s[CAM]) * ease;
    let cam = clamp(cam, CAM_MAX);

    // Regions: a card with the name when one is entered, and the light that slowly changes.
    let region: Vec<S> = (0..4).map(|r| table(&new_at, |j| (REGIONS.iter().rposition(|x| x.0 <= j) == Some(r)) as u32 as f32)).collect();
    let entered = (sum((0..4).map(|r| (region[r] - s[REGION + r]).relu())) * started + both(press, not(started))).sat();
    let limited = |x: S| x - (x - 6.0).relu();
    let card = limited((s[CARD] + dt - entered * 9.0).relu() + boot * 6.0);
    let grown_card = limited((s[UP] + dt - grown * 9.0).relu() + boot * 6.0);
    let mood: Vec<S> = (0..MOODS).map(|m| {
        let want = if m == 4 { new_flag[ADDED] } else { (region[m] - new_flag[ADDED]).relu() };
        s[MOOD + m] + (want - s[MOOD + m]) * clamp(dt * 0.9, 1.0) + boot * (m == 0) as u32 as f32
    }).collect();

    let fade = |old: S, new: S| (old - dt * 1.3).relu() + new.pos() * 2.0;
    let cap = |x: S| x - (x - 1.0).relu();
    let (hurt_foe, hurt_eps) = (cap(fade(s[HURT_FOE], my_hit)), cap(fade(s[HURT_EPS], (their_hit - gather).relu() + mend)));
    let keep = |old: S, hit: S, new: S| (old - hit * 200.0).relu() + new;
    let new_started = (started - title).relu() + both(press, both(not(started), not(title)));

    let mut state = vec![k(0.0); script.states()];
    for (i, v) in [(PX, nx), (PZ, new_z), (VX, vx), (VZ, vz), (FS, fs2), (FC, fc2), (WALK, walk), (MOVE, moving), (CLOCK, clock), (DIST, dist), (CAM, cam), (HELD, space), (HELDX, ax), (STARTED, new_started), (REVEAL, reveal), (CHOICE, choice),
        (LIFE, new_life), (SPARK, new_spark), (LEVEL, new_level), (XP, xp), (PATCHES, patches), (FOELIFE, foe_life * not(fight) + both(fight, k(1.0)) * of_foe(&|f| f.life)), (TIMER, timer),
        (PERFECT, (perfect - turned).relu()), (MISSED, (missed - turned).relu()), (CHARGE, (charge - fight).relu()), (TURNS, (s[TURNS] + answer - fight * 200.0).relu()), (CARD, card), (UP, grown_card),
        (HURT_FOE, hurt_foe), (HURT_EPS, hurt_eps), (HARM_FOE, keep(s[HARM_FOE], my_hit, harm_foe)), (HARM_EPS, keep(s[HARM_EPS], their_hit, harm_eps))] { state[i] = v }
    for (from, v) in [(AT_ROW, &new_at), (MOOD, &mood), (REGION, &region), (PHASE, &phase.to_vec()), (DID, &new_did), (BEFORE, &new_old), (FLAG, &new_flag), (FOE, &new_foe), (LINE, &new_line)] { for (i, v) in v.iter().enumerate() { state[from + i] = *v } }
    for i in 0..4 { state[PICK + i] = (new_pick[i] - fight).relu() + if i == 0 { fight + boot } else { k(0.0) } }
    // A new story wipes everything; the next frame then starts from zeros.
    let keep_all = not(both(again, not(started)));
    let state: Vec<S> = state.into_iter().map(|v| v * keep_all).collect();

    // ---- For the renderer ----
    // Rows seen from the camera: row 0 is one or two rows in front of Eps.
    let two = yes(dist - new_z - (Z0 + GAP));
    let base: Vec<S> = (0..ROWS).map(|b| both(if b + 1 < ROWS { new_at[b + 1] } else { k(0.0) }, not(two)) + both(if b + 2 < ROWS { new_at[b + 2] } else { k(0.0) }, two)).collect();
    let scroll = new_z - dist + (Z0 + GAP) + two * GAP;
    let lunge = |t: S| (t * 2.4).sat() - ((t - 0.55) * 2.9).sat();
    let (my_way, their_way) = (lunge(timer - not(both(phase[1], (new_did[0] + new_did[2]).sat())) * 9.0), lunge(timer - not(both(phase[2], not(gather))) * 9.0));
    let arc = |w: S| (w * std::f32::consts::PI).sin();
    let my_arc = arc(my_way);
    let their_arc = arc(their_way);
    let shake = (clock * 60.0).sin() * 0.16;
    let dying = both(phase[1], none(foe_life));
    let dying = both(dying, ((timer - 0.5) * 3.0).sat());
    let foe_dx = their_way * -(APART - 1.4) + shake * (hurt_foe * 2.0 - 1.0).relu();
    let hover = (clock * 3.0).sin() * 0.14 + 0.2;
    let fog: Vec<S> = (0..3).map(|c| table(&mood, |m| FOG[m][c])).collect();
    let mut places = vec![vec![k(0.0); VIEW * COLS]; ATTRS];
    for r in 0..VIEW { for c in 0..COLS {
        let i = r * COLS + c;
        let get = |f: &dyn Fn(&Slot) -> f32| table(&base, |b| map.get(b + r).and_then(|m| m[c].as_ref()).map_or(0.0, f));
        let mut kind: Vec<S> = (0..KINDS).map(|t| get(&|s| (s.kind as usize == t) as u32 as f32)).collect();
        let (mut x, z) = (get(&|s| s.x), get(&|s| s.z) - scroll + (Z0 + GAP * r as f32));
        let mut active = vec![];
        for b in r..ROWS { if let Some(e) = map[b][c].as_ref().and_then(|s| s.entity) {
            let (here, p) = (base[b - r], &people[e]);
            if p.foe.is_some() { active.push(both(here, new_foe[e])) }
            let gone = if p.kind == Kind::Dropout { Some((-blink + 1.0 - new_foe[e]).relu()) } else { p.gone.map(|f| new_flag[f]) };
            if let Some(g) = gone { kind[p.kind as usize] = kind[p.kind as usize] - both(here, g) }
            if let Some((f, dx)) = p.aside { x = x + both(here, new_flag[f]) * dx }
        } }
        let active = sum(active);
        // Stumps grow back in the better ending.
        for (from, to) in [(Kind::Stump, Kind::Blossom), (Kind::DeadTree, Kind::Maple)] { let g = both(kind[from as usize], new_flag[ADDED]); kind[from as usize] = kind[from as usize] - g; kind[to as usize] = kind[to as usize] + g }
        let floats = sum([Kind::Noise, Kind::Nan, Kind::Dropout, Kind::Patch].map(|k| kind[k as usize]));
        let grow = (-(z * 0.5 - (Z1 / 2.0 - 1.0)).relu() - (-z * 0.55 + (Z0 * 0.55 + 1.0)).relu() + 1.0).relu();
        let size = get(&|s| s.size) * grow * not(both(active, dying));
        for (t, v) in kind.into_iter().enumerate() { places[t][i] = v }
        places[AX][i] = x - cam + active * foe_dx;
        places[AY][i] = floats * hover + active * their_arc * 1.1;
        places[AZ][i] = z;
        places[ASIZE][i] = size;
        places[AFLASH][i] = both(active, (hurt_foe * 3.0 - 2.0).relu()) * 0.8;
        places[AFRONT][i] = (dist - z).pos();
        places[AFOG][i] = ((z - 17.0) * (1.0 / (Z1 - 17.0))).sat();
        for f in 0..3 { places[AFOG + 1 + f][i] = fog[f] }
    } }

    let swing = walk.sin() * moving * 0.3;
    let hop = (walk * 2.0).sin().abs() * moving * 0.10 + (clock * 2.0).sin() * 0.02;
    let down_ = both(none(new_life), arena);
    let eps = vec![nx - cam + my_way * (APART - 1.5) + shake * (hurt_eps * 2.0 - 1.0).relu() * not(mend), my_arc * 1.4, dist, fs2, fc2, swing, hop, down_ * -0.55 + 1.0, (hurt_eps * 3.0 - 2.0).relu() * 0.7];
    let ground = vec![cam * (1.0 / CELL) + CELLS_X as f32 / 2.0, scroll * (1.0 / CELL)];
    let shine = (0..3).map(|i| (clock * [2.0, 3.0, 4.0][i] + i as f32 * 2.1).sin()).collect();

    // ---- Flat pictures ----
    let (mut top, mut mid, mut bot) = (Flat::new(), Flat::new(), Flat::new());
    let one = |v: S, n: usize| not((v - n as f32).abs()).relu();
    let tens = |v: S| -> S { sum((1..10).map(|t| (v - (10 * t) as f32 + 1.0).sat())) };
    let speaking = sum(new_line.iter().copied());
    let in_fight = sum(phase);
    let playing = new_started;
    let plain = (playing - in_fight).relu();
    top.put(Art::Hud, &[(INK, playing)]);
    for n in 1..10 { top.put(Art::Level(n), &[(INK, both(one(new_level, n), playing))]) }
    for (v, art) in [(new_life, Art::Life as fn(usize, usize) -> Art), (new_level * 6.0 + 16.0, Art::LifeMax)] {
        let t = tens(v);
        let o = v - t * 10.0;
        for n in 0..10 { if n > 0 { top.put(art(0, n), &[(INK, both(one(t, n), playing))]) } top.put(art(1, n), &[(INK, both(one(o, n), playing))]) }
    }
    top.put(Art::BarBack, &[(SHADE, playing)]);
    top.put(Art::BarFill, &[(LIFE_BAR, playing), (LIFE_CUT, (new_life * per_life(new_level)) * -40.0)]);
    top.put(Art::BarRamp, &[(LIFE_CUT, k(40.0))]);
    for i in 0..9 { let on = both((new_spark - i as f32 - 0.5).pos(), playing); top.put(Art::Spark(i), &[(SHADE, playing), (RED, on), (GREEN, on * 0.85), (BLUE, on * 0.35), (INK, playing * 0.15)]) }
    for (i, (from, to, _)) in GOALS.iter().enumerate() { top.put(Art::Goal(i), &[(INK, all(&[new_flag[*from], if *to < FLAGS { not(new_flag[*to]) } else { k(1.0) }, plain]))]) }
    let mut names: Vec<&'static str> = vec![];
    for f in people.iter().filter_map(|p| p.foe.as_ref()) { if !names.contains(&f.name) { names.push(f.name) } }
    let named = |name: &str| table(&new_foe, |e| people[e].foe.as_ref().is_some_and(|f| f.name == name) as u32 as f32);
    for name in &names { top.put(Art::FoeName(name), &[(INK, both(named(name), in_fight))]) }
    let share = table(&new_foe, |e| people[e].foe.as_ref().map_or(0.0, |f| 1.0 / f.life));
    top.put(Art::FoeBack, &[(SHADE, in_fight)]);
    top.put(Art::FoeFill, &[(FOE_BAR, in_fight), (FOE_CUT, foe_life * share * -40.0)]);
    top.put(Art::FoeRamp, &[(FOE_CUT, k(40.0))]);

    let blinking = (clock * 4.0).sin().pos() * 0.5 + 0.5;
    let front = not(new_started);
    mid.put(Art::Title, &[(INK, front)]);
    mid.put(Art::Subtitle, &[(INK, front)]);
    mid.put(Art::Start, &[(INK, (front - new_flag[INTRO]).relu() * blinking)]);
    mid.put(Art::Resume, &[(INK, both(front, new_flag[INTRO]) * blinking)]);
    let shown = |t: S, len: f32| ((t - 0.3) * 3.0).sat() - ((t - len) * 3.0).sat();
    for r in 0..4 { mid.put(Art::Region(r), &[(INK, all(&[region[r], shown(card, 3.6), plain, not(speaking)]))]) }
    mid.put(Art::LevelUp, &[(INK, both(shown(grown_card, 2.6), new_started))]);
    for (art, harm, show) in [(Art::HitFoe as fn(usize, usize) -> Art, state[HARM_FOE], hurt_foe * (new_did[0] + new_did[2]).sat()), (Art::HitEps, state[HARM_EPS], hurt_eps)] {
        let t = tens(harm);
        let o = harm - t * 10.0;
        let show = both((show * 6.0).sat(), in_fight.sat());
        for n in 0..10 { if n > 0 { mid.put(art(0, n), &[(INK, both(one(t, n), show))]) } mid.put(art(1, n), &[(INK, both(one(o, n), show))]) }
    }
    mid.put(Art::Talk, &[(INK, (sum(offers).sat() - speaking).relu())]);
    let now = (yes(timer - 0.26) - yes(timer - 0.5)).relu();
    mid.put(Art::Now(1), &[(INK, all(&[now, phase[1], (new_did[0] + new_did[2]).sat()]))]);
    mid.put(Art::Now(0), &[(INK, (now + phase[2] - gather - 1.0).relu())]);
    let well = both(s[PERFECT], yes(timer - 0.5));
    mid.put(Art::Great(0), &[(INK, all(&[well, phase[1], attack.sat(), not(nothing.sat())]))]);
    mid.put(Art::Great(1), &[(INK, (well + phase[2] - gather - 1.0).relu())]);

    let panel = (speaking + in_fight).sat();
    bot.put(Art::Panel, &[(SHADE, panel), (ORDER, -(in_fight * 2000.0 + reveal)), (BLUE, panel * 0.06)]);
    bot.put(Art::Border, &[(RED, panel * 0.55), (GREEN, panel * 0.42), (BLUE, panel * 0.42)]);
    let spoken_by = table(&new_line, |l| !script.lines[l].0.is_empty() as u32 as f32);
    bot.put(Art::OrderNamed, &[(ORDER, spoken_by)]);
    bot.put(Art::Order, &[(ORDER, speaking - spoken_by)]);
    bot.put(Art::Name, &[(NAME, spoken_by)]);
    bot.put(Art::More, &[(INK, both(speaking, full) * blinking)]);
    let choosing = table(&new_line, |l| (script.lines[l].1 == crate::story::CHOICE) as u32 as f32);
    for i in 0..2 { bot.put(Art::Answer(i), &[(INK, both(choosing, if i == 0 { not(choice) } else { choice }))]) }
    for i in 0..4 {
        let ok = match i { 2 => both(flag[SURGE], yes(new_spark - 2.5)), 3 => yes(patches - 0.5), _ => k(1.0) };
        bot.put(Art::MoveName(i), &[(INK, both(phase[0], ok * 0.7 + 0.3))]);
        bot.put(Art::MoveMark(i), &[(INK, both(phase[0], new_pick[i]))]);
        bot.put(Art::MoveHint(i), &[(INK, both(phase[0], new_pick[i]) * 0.8)]);
        bot.put(Art::Says(MOVES[i].2), &[(INK, all(&[phase[1], new_did[i], if i == 0 || i == 2 { not(nothing.sat()) } else { k(1.0) }]))]);
    }
    for n in 0..8 { bot.put(Art::Patches(n), &[(INK, both(phase[0], one(patches, n)) * 0.7)]) }
    let hits = both(phase[1], attack.sat());
    bot.put(Art::Says("OVERFIT has seen that move before. No effect! Try another."), &[(INK, both(hits, learned))]);
    bot.put(Art::Says("The Pruner looks at your strike. He rounds it down to zero."), &[(INK, both(hits, rounds))]);
    let gathers = both(phase[2], gather);
    let swings = (phase[2] - gather).relu();
    for (name, says) in [("NOISE", "The Noise crackles! Press SPACE at the ! to block."), ("NaN", "The NaN divides by zero! Nobody knows how much this hurts."), ("OVERFIT", "OVERFIT does exactly what you did before."), ("MAX", "MAX swings with everything he has!"), ("THE PRUNER", "The Pruner closes his scissors.")] { bot.put(Art::Says(says), &[(INK, both(swings, named(name)))]) }
    bot.put(Art::Says("MAX gathers all his strength... The next one will hurt. GUARD!"), &[(INK, both(gathers, named("MAX")))]);
    bot.put(Art::Says("The Pruner opens his scissors very, very wide... GUARD!"), &[(INK, both(gathers, named("THE PRUNER")))]);
    for (l, (who, what)) in script.lines.iter().enumerate() { bot.put(Art::Line(who, what), &[(INK, new_line[l])]) }

    // Tinted by the region, and dark when Eps falls.
    let night = not(both(speaking, table(&new_line, |l| (l == script.at("lost")) as u32 as f32)) * 0.7);
    let tint = (0..3).map(|c| table(&mood, |m| TINT[m][c]) * night).collect();
    Frame { state, base, places: places.concat(), eps, ground, shine, sky: mood, haze: fog, tint, flat: [top, mid, bot] }
}
/// 1 / (16 + 6 level), as a sum of steps.
fn per_life(level: S) -> S { let f = |l: usize| 1.0 / (16.0 + 6.0 * l as f32); sum((2..10).map(|l| (level - l as f32 + 0.5).pos() * (f(l) - f(l - 1)))) + f(1) }
/// Whether nobody is talking or fighting: a good moment to save.
pub fn quiet(state: &[u8]) -> bool {
    let on = |i: usize| state[2 * i..2 * i + 2] != [0, 0];
    on(STARTED) && !(PHASE..PHASE + 3).chain(LINE..state.len() / 2).any(on)
}
