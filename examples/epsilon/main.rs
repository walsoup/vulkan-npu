//! EPSILON: a small role-playing game that runs on the NPU. The story, the fights, the world and the
//! pictures are all one neural network graph. The CPU reads the keys, tells it how much time has
//! passed, copies the finished picture into a window, and keeps the state in a file between runs.
//!
//!   cargo run --release --example epsilon [-- --new] [--size 640x360] [--play N [--shots folder] [--clumsy]] [--from save] [--dump prefix]
//!
//! `--play` lets a simple robot play N frames without a window, `--dump` writes the graph.
mod art;
mod logic;
#[path = "../glider/net.rs"]
mod net;
#[path = "../glider/npu.rs"]
mod npu;
mod render;
mod robot;
mod story;
#[path = "../glider/window.rs"]
mod window;
mod world;
use render::Input;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let has = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let (w, h) = match value("--size").map(|s| s.as_str()) { None | Some("320x180") => (320, 180), Some("640x360") => (640, 360), _ => return Err("the size is 320x180 or 640x360".into()) };

    println!("Building the network...");
    let t = Instant::now();
    let game = render::build(w, h);
    if let Some(p) = value("--dump") { std::fs::write(format!("{p}.xml"), game.graph.model.xml())?; std::fs::write(format!("{p}.bin"), &game.graph.model.weights)?; std::fs::write(format!("{p}.onnx"), game.graph.model.onnx(vulkan_npu::ir::Caps::ALL))?; }
    let mut npu = npu::Npu::new(&game.graph, game.states)?;
    println!("Compiled for the NPU in {:.1} s. {w}x{h}, {} MB of weights.", t.elapsed().as_secs_f32(), game.graph.model.weights.len() >> 20);
    if let Some(p) = value("--from") { npu.restore(&std::fs::read(p)?)? }
    if let Some(n) = value("--play") { return robot::play(&mut npu, n.parse()?, value("--shots"), has("--clumsy"), w, h) }

    // The story so far is the network's state, byte for byte.
    let save = std::env::current_exe()?.with_file_name("epsilon.save");
    if !has("--new") && value("--from").is_none() && let Ok(s) = std::fs::read(&save) { npu.restore(&s)? }
    npu.start(&Input { title: true, ..Input::default() }.pack())?;
    npu.finish()?;
    let window = window::Window::open("EPSILON", w, h);
    let (mut last, mut shown, mut saved, mut count) = (Instant::now(), Instant::now(), Instant::now(), 0);
    let mut picture: Option<&[u8]> = None;
    while window.alive() && !window.key(&[0x1B]) {
        let axis = |plus: &[i32], minus: &[i32]| window.key(plus) as i32 as f32 - window.key(minus) as i32 as f32;
        let input = Input { dt: last.elapsed().as_secs_f32().min(0.04), x: axis(&[0x27, 0x44], &[0x25, 0x41, 0x51]), z: axis(&[0x26, 0x57, 0x5A], &[0x28, 0x53]), space: window.key(&[0x20, 0x0D, 0x45]), again: window.key(&[0x4E]), title: false };
        last = Instant::now();
        npu.start(&input.pack())?;
        // Show the last picture while the NPU works on this one.
        if let Some(px) = picture { window.show(px) }
        let (px, state) = npu.finish()?;
        picture = Some(px);
        // Only between scenes, so that a new start is never in the middle of a fight.
        if saved.elapsed().as_secs_f32() > 2.0 && logic::quiet(state) { std::fs::write(&save, state)?; saved = Instant::now() }
        count += 1;
        if shown.elapsed().as_secs_f32() > 0.5 {
            window.title(&format!("EPSILON - {:.0} fps on the NPU", count as f32 / shown.elapsed().as_secs_f32()));
            (shown, count) = (Instant::now(), 0);
        }
    }
    Ok(())
}
