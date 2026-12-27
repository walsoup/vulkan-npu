//! A robot that plays the game through the same inputs as a person, to test and to measure it.
use crate::logic::{Script, AT_ROW, CHARGE, FLAG, FOE, FOELIFE, LEVEL, LIFE, LINE, MISSED, PATCHES, PERFECT, PHASE, PICK, PX, PZ, REVEAL, SPARK, STARTED, TIMER};
use crate::npu::Npu;
use crate::render::Input;
use crate::story::*;
use crate::window;
use crate::world::{half_width, map, middle, world_z, COLS, GAP, ROWS};
use std::time::Instant;

pub fn float(state: &[u8], i: usize) -> f32 {
    let h = u16::from_le_bytes([state[2 * i], state[2 * i + 1]]);
    let (e, m, sign) = ((h >> 10 & 31) as i32, (h & 1023) as f32, if h >> 15 == 1 { -1.0 } else { 1.0 });
    sign * if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
}
fn on(state: &[u8], from: usize, n: usize) -> Vec<usize> { (0..n).filter(|i| float(state, from + i) > 0.5).collect() }

/// What to do next, as (who to walk to, whether it is over).
const TOUR: [(usize, usize); 25] = [(BIAS, BIAS_MET), (P1, P1_GOT), (SIGGY, SIGGY_MET), (N1, PLUS), (SIGGY, PLUS_KEPT), (RELU, OPEN), (N2, N2_GONE), (P2, P2_GOT), (DROPOUT, REMEMBER), (N3, N3_GONE), (ADAM, SURGE), (P3, P3_GOT), (A1, A1_GONE), (OVER, OVER_GONE), (MINA, MINA_MET), (MINA, CLIMB), (P4, P4_GOT), (N4, N4_GONE), (A2, A2_GONE), (P5, P5_GOT), (MAX, MAX_BEATEN), (N5, N5_GONE), (A3, A3_GONE), (P6, P6_GOT), (PRUNER, ENDED)];

/// `clumsy`: no sense of timing, hardly any thinking, and the other end of the story.
pub fn play(npu: &mut Npu, frames: usize, shots: Option<&String>, clumsy: bool, w: usize, h: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (script, map) = (Script::new(), map());
    let mut times = vec![];
    let (mut input, mut said, mut shot, mut space) = (Input { dt: 1.0 / 60.0, title: true, ..Input::default() }, usize::MAX, 0, false);
    let (mut stuck, mut before, mut detour) = ((0.0, 0.0), 0, 0);
    let mut was = vec![];
    for i in 0..frames {
        let t = Instant::now();
        npu.start(&input.pack())?;
        let (px, state) = npu.finish()?;
        times.push(t.elapsed().as_secs_f32() * 1e3);
        let at = |i: usize| float(state, i);
        let (rows, flags, foes, lines, phase) = (on(state, AT_ROW, ROWS), on(state, FLAG, FLAGS), on(state, FOE, ACTORS), on(state, LINE, script.lines.len()), on(state, PHASE, 3));
        // Everything that is one-hot has to stay so.
        let odd = (AT_ROW..LINE + script.lines.len()).filter(|i| *i < AT_ROW + ROWS || *i >= PHASE).any(|i| at(i) != 0.0 && at(i) != 1.0);
        if odd || rows.len() != 1 || lines.len() > 1 || phase.len() > 1 || foes.len() > 1 { println!("frame {i}: broken state! rows {rows:?} lines {lines:?} phase {phase:?} foes {foes:?} odd {odd}"); return Ok(()) }
        let z = rows[0] as f32 * GAP + at(PZ);
        // The state can be used as a saved game, to look at a place in the window.
        if i % 600 == 0 && crate::logic::quiet(state) && let Some(d) = shots { std::fs::write(format!("{d}/{i}.save"), state)? }
        let mut take = |name: String| -> std::io::Result<()> { if let Some(d) = shots { shot += 1; window::save(&format!("{d}/{shot:03}-{name}.bmp"), px, w, h)? } Ok(()) };
        if flags != was { println!("frame {i} ({:.0} s): z {z:.0} level {} life {} spark {} patches {} flags {:?}", i as f32 / 60.0, at(LEVEL), at(LIFE), at(SPARK), at(PATCHES), flags.iter().filter(|f| !was.contains(*f)).collect::<Vec<_>>()); was = flags.clone() }
        input = Input { dt: 1.0 / 60.0, ..Input::default() };
        let mut press = false;
        if at(STARTED) < 0.5 { if i == 70 { take("title".into())? } press = i > 80 }
        else if let Some(l) = lines.first() {
            let long = at(REVEAL) > crate::art::typed(script.lines[*l].1);
            if long && said != *l { said = *l; println!("  {}: {}", script.lines[*l].0, script.lines[*l].1); take(format!("line{l}"))? }
            if script.lines[*l].1 == CHOICE { input.x = if clumsy { 0.0 } else { 1.0 } }
            press = long;
        } else if let Some(p) = phase.first() {
            said = usize::MAX;
            let t = at(TIMER);
            if (t - 0.3).abs() < 0.009 || (t - 0.55).abs() < 0.009 { take(format!("fight{p}"))? }
            match p {
                0 if t > 0.3 => {
                    if t < 0.32 { println!("    level {} life {} spark {} foe {} last {:?}", at(LEVEL), at(LIFE), at(SPARK), at(FOELIFE), (at(PERFECT), at(MISSED))) }
                    let turn = before; // choices so far
                    let want = if clumsy && foes == [OVER] { turn % 2 } else if clumsy && (turn % 3 != 0 || flags.contains(&SURGE) && !flags.contains(&MAX_BEATEN)) { 0 } else if at(LIFE) < 22.0 && at(PATCHES) > 0.5 { 3 } else if at(CHARGE) > 0.5 { 1 } else if at(SPARK) > 2.5 && flags.contains(&SURGE) && turn % 2 == 0 { 2 } else if foes == [OVER] && turn % 2 == 1 { 1 } else { 0 };
                    if on(state, PICK, 4) == [want] { press = true; if !space { before += 1 } } else { input.x = if i % 8 < 4 { 1.0 } else { 0.0 } }
                }
                1 | 2 => press = !clumsy && t > 0.34 && t < 0.42,
                _ => {}
            }
        } else {
            said = usize::MAX;
            let Some(&(who, _)) = TOUR.iter().find(|t| !flags.contains(&t.1)) else { if i % 60 == 0 { take("end".into())? } if i % 240 > 200 { println!("done at frame {i}, {:.0} s", i as f32 / 60.0); break } continue };
            let e = &script.entities[who];
            // Walk along the middle of the land, then up to them.
            let (tz, tx) = (world_z(e), e.x + middle(world_z(e)));
            let mut near = (tz - z).abs() < 5.0;
            if detour > 0 { detour -= 1; near = false }
            let gx = if near { tx } else { middle(z + 3.0) + if detour > 0 { half_width(z) * if detour / 90 % 2 == 0 { 0.5 } else { -0.5 } } else { 0.0 } };
            let (dx, dz) = (gx - at(PX), tz - z);
            let talk = e.foe.is_none() && e.kind != Kind::Patch;
            if talk && dx.abs() < 2.2 && dz.abs() < 2.0 { press = true }
            else { input.x = if dx.abs() < 0.15 { 0.0 } else { dx.signum() }; input.z = if dz.abs() < 0.3 { 0.0 } else { dz.signum() } }
            if i % 30 == 0 { if (at(PX) - stuck.0).abs() + (z - stuck.1).abs() < 0.2 && !press { println!("  stuck at x {:.1} z {z:.1} on the way to {who}; near: {:?}", at(PX), (0..COLS).filter_map(|c| map[rows[0]][c].map(|s| (s.kind, s.x, s.z))).collect::<Vec<_>>()); detour = 45 + 90 * (i / 30 % 2) } stuck = (at(PX), z) }
            if i % 150 == 0 { take("walk".into())? }
        }
        space = press && !space;
        input.space = space;
    }
    times.sort_by(f32::total_cmp);
    let n = times.len();
    println!("NPU frame time: median {:.2} ms, 99% {:.2} ms", times[n / 2], times[n * 99 / 100]);
    Ok(())
}
