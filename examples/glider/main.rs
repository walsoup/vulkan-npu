//! A low-poly game that runs on the NPU. Steering, physics, the endless world, collisions, scoring,
//! geometry, shading and text are all one neural network graph. The CPU reads the keys, tells it how
//! much time has passed, and copies the finished picture into a window.
//!
//!   cargo run --release --example glider [-- --size 480x270] [--demo] [--frames N [--every N] [--shot file.bmp]] [--dump prefix]
//!
//! `--demo` lets the NPU play. `--frames` measures without a window, `--dump` writes the graph.
mod game;
mod net;
mod npu;
mod scene;
mod window;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let (w, h) = value("--size").and_then(|s| s.split_once('x')).map_or(Ok((320, 180)), |(w, h)| Ok::<_, std::num::ParseIntError>((w.parse()?, h.parse()?)))?;
    let demo = args.iter().any(|a| a == "--demo");
    // Test mode: a fixed time step, no window, no waiting for the screen.
    if w < 240 || h < 135 { return Err("The smallest picture is 240x135".into()) }
    let frames: Option<usize> = value("--frames").map(|n| n.parse()).transpose()?;

    println!("Building the network...");
    let t = Instant::now();
    let game = game::build(w, h);
    if let Some(p) = value("--dump") { std::fs::write(format!("{p}.xml"), game.graph.model.xml())?; std::fs::write(format!("{p}.bin"), &game.graph.model.weights)?; std::fs::write(format!("{p}.onnx"), game.graph.model.onnx(vulkan_npu::ir::Caps::ALL))?; }
    let mut npu = npu::Npu::new(&game.graph, game.states)?;
    println!("Compiled for the NPU in {:.1} s. {w}x{h}, {} MB of weights.", t.elapsed().as_secs_f32(), game.graph.model.weights.len() >> 20);
    // Let the world fill up before showing it.
    for _ in 0..40 { npu.start(&game::host_input(0.25, 0.0, false, false))?; npu.finish()?; }

    if let Some(n) = frames {
        let mut times = vec![];
        for i in 0..n {
            let t = Instant::now();
            npu.start(&game::host_input(1.0 / 60.0, 0.0, demo && i % 90 == 45, demo))?;
            let (px, state) = npu.finish()?;
            times.push(t.elapsed().as_secs_f32() * 1e3);
            let every: usize = value("--every").map_or(Ok(n), |s| s.parse())?;
            if (i + 1) % every == 0 {
                println!("frame {}: {:?}", i + 1, game::peek(state));
                if let Some(p) = value("--shot") { window::save(&p.replace("%", &(i + 1).to_string()), px, w, h)? }
            }
        }
        times.sort_by(f32::total_cmp);
        println!("NPU frame time: median {:.2} ms, 99% {:.2} ms", times[n / 2], times[n * 99 / 100]);
        return Ok(());
    }

    let window = window::Window::open("NPU Glider", w, h);
    let (mut last, mut shown, mut count, mut busy) = (Instant::now(), Instant::now(), 0, 0.0);
    let mut picture: Option<&[u8]> = None;
    while window.alive() && !window.key(&[0x1B]) {
        let steer = window.key(&[0x27, 0x44]) as i32 - window.key(&[0x25, 0x41]) as i32;
        let dt = last.elapsed().as_secs_f32().min(0.04);
        last = Instant::now();
        npu.start(&game::host_input(dt, steer as f32, window.key(&[0x20, 0x26, 0x57]), demo))?;
        // Show the last picture while the NPU works on this one.
        if let Some(px) = picture { window.show(px) }
        let flushed = Instant::now();
        picture = Some(npu.finish()?.0);
        // Time beyond the screen's own pace; 0 means the NPU was ready before the screen.
        busy += flushed.elapsed().as_secs_f32();
        count += 1;
        if shown.elapsed().as_secs_f32() > 0.5 {
            window.title(&format!("NPU Glider - {:.0} fps, waited {:.1} ms for the NPU", count as f32 / shown.elapsed().as_secs_f32(), busy * 1e3 / count as f32));
            (shown, count, busy) = (Instant::now(), 0, 0.0);
        }
    }
    Ok(())
}
