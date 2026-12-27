//! Runs one graph on the NPU again and again, with its state kept in NPU buffers.
use crate::net::Graph;
use vulkan_npu::npu::{self, Compiled, Options, Run};

type R<T> = Result<T, Box<dyn std::error::Error>>;
/// The compiled game. It is released after its requests: some runtimes crash if it outlives the program.
pub struct Npu { reqs: [Box<dyn Run>; 2], turn: usize, _game: Box<dyn Compiled> }

impl Npu {
    /// Input 0 is what the host writes each frame. Inputs 1.. are state and take the outputs of the
    /// same index from the previous frame; output 0 is the image.
    pub fn new(g: &Graph, states: usize) -> R<Npu> {
        // The compiled network is kept next to the program, so only the first start is slow.
        let exe = std::env::current_exe()?;
        let cache = exe.with_file_name(format!("{}-cache", exe.file_stem().unwrap_or_default().to_string_lossy()));
        let game = npu::npu()?.load(&g.model, &Options { cache: Some(cache), ..Options::default() })?;
        let mut reqs = [game.request()?, game.request()?];
        // Two requests take turns, and each reads its state straight from the other's output buffers.
        for i in 0..2 { for s in 1..=states { let from = reqs[i].outputs()[s].clone(); unsafe { reqs[1 - i].link(s, &from)? } } }
        Ok(Npu { reqs, turn: 0, _game: game })
    }
    /// Puts an earlier state back; one of the wrong size is ignored.
    #[allow(dead_code)]
    pub fn restore(&mut self, state: &[u8]) -> R<()> {
        let p = &self.reqs[self.turn].inputs()[1];
        if p.len * 2 == state.len() { p.put(&state.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>()) }
        Ok(())
    }
    /// Starts the next frame.
    pub fn start(&mut self, host: &[u16]) -> R<()> {
        self.reqs[self.turn].inputs()[0].put(host);
        Ok(self.reqs[self.turn].start()?)
    }
    /// Waits for it and returns its outputs. They stay valid until the next `finish`.
    pub fn finish(&mut self) -> R<(&'static [u8], &'static [u8])> {
        let r = &self.reqs[self.turn];
        r.wait()?;
        let get = |i: usize| -> &'static [u8] { let p = &r.outputs()[i]; unsafe { std::slice::from_raw_parts(p.data as *const u8, p.bytes().len()) } };
        self.turn ^= 1;
        Ok((get(0), get(1)))
    }
}
