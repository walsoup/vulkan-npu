//! Graphics: images, and draws whose vertex and fragment shaders run on the NPU. What a GPU does in
//! fixed-function hardware (vertex fetch, clipping, rasterisation, depth/stencil, blending) is
//! done here on the host.
use crate::dispatch::{timer, Compiled, Resources, Src, Stage, BUCKETS};
use crate::format::{self, f32_to_half, half_to_f32, Fmt};
use crate::graph::{BufId, Input, LaneInput, Ty};
use crate::spirv::{ImageInfo, Out, Texels};
use crate::ov::{InBuf, OutBuf, Request};
use crate::queue::{self, Region, Shared, OUTPUT};
use ash::vk;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

pub fn from_srgb(c: f32) -> f32 { if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) } }
fn to_srgb(c: f32) -> f32 { if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 } }

pub struct Image { pub fmt: Fmt, pub w: u32, pub h: u32, pub d: u32, pub levels: u32, pub layers: u32, pub mem: *mut u8 }
impl Image {
    pub fn extent(&self, l: u32) -> (u32, u32, u32) { ((self.w >> l).max(1), (self.h >> l).max(1), (self.d >> l).max(1)) }
    pub fn pitch(&self, l: u32) -> usize { self.extent(l).0 as usize * self.fmt.size }
    /// Bytes in one 2D slice of a level.
    pub fn slice(&self, l: u32) -> usize { self.pitch(l) * self.extent(l).1 as usize }
    pub fn level_offset(&self, l: u32) -> usize { (0..l).map(|k| self.slice(k) * (self.extent(k).2 * self.layers) as usize).sum() }
    pub fn size(&self) -> u64 { self.level_offset(self.levels) as u64 }
    /// `z` is the array layer or depth slice.
    #[inline]
    pub fn at(&self, l: u32, z: u32, x: u32, y: u32) -> *mut u8 { unsafe { self.mem.add(self.level_offset(l) + self.slice(l) * z as usize + self.pitch(l) * y as usize + x as usize * self.fmt.size) } }
}

/// Format, size, first level, first layer, layer count, swizzle.
pub type ViewKey = (Fmt, u32, u32, u32, u32, u32, [u8; 4]);

#[derive(Clone, Copy)]
pub struct View { pub image: *mut Image, pub fmt: Fmt, pub level: u32, pub levels: u32, pub layer: u32, pub layers: u32, pub swizzle: [u8; 4] }
impl View {
    /// `scan` looks at the texels for constant channels.
    pub fn info(&self, scan: bool) -> ImageInfo {
        let img = unsafe { &*self.image };
        let mut at = 0;
        let levels = (self.level..self.level + self.levels).map(|l| { let (w, h, _) = img.extent(l); let o = at; at += w * h * self.layers; (o, w, h) }).collect();
        ImageInfo { layers: self.layers, levels, texels: if self.fmt.is_int() || self.fmt.kind == format::Kind::S8 { Texels::Int } else { Texels::Float }, constant: if scan { unsafe { self.constant() } } else { [None; 4] } }
    }
    /// Channels that shaders need not read: missing ones, and an alpha of one everywhere.
    unsafe fn constant(&self) -> [Option<u32>; 4] {
        let one = if self.fmt.is_int() { 1 } else { 1f32.to_bits() };
        let opaque = || self.fmt.is_rgba8() && self.fmt.n == 4 && unsafe { self.raw() }.1.chunks(4096).all(|c| c.as_chunks::<4>().0.iter().fold(255, |a, p| a & p[3]) == 255);
        self.swizzle.map(|from| match from { 4 => Some(0), 5.. => Some(one), 3 => (self.fmt.n < 4 || opaque()).then_some(one), c => (c >= self.fmt.n).then_some(0) })
    }
    /// The host memory this view covers.
    pub fn region(&self) -> Region { let r = unsafe { self.raw() }.1; (r.as_ptr() as usize, r.as_ptr() as usize + r.len()) }
    /// The raw bytes of all viewed levels, and everything that decides how they decode.
    pub unsafe fn raw(&self) -> (ViewKey, &[u8]) { unsafe {
        let img = &*self.image;
        let (a, b) = (img.level_offset(self.level), img.level_offset(self.level + self.levels));
        ((self.fmt, img.w, img.h, self.level, self.layer, self.layers, self.swizzle), std::slice::from_raw_parts(img.mem.add(a), b - a))
    } }
    /// Decodes one channel of all texels, in the layout `ImageInfo` describes.
    pub unsafe fn plane(&self, info: &ImageInfo, comp: u8, out: &mut [u32]) { unsafe {
        let img = &*self.image;
        let one = if self.fmt.is_int() { 1 } else { 1f32.to_bits() };
        let from = self.swizzle[comp as usize];
        if from > 3 { return out.fill(if from == 4 { 0 } else { one }) }
        let linear = |v: u32| if self.fmt.srgb && from < 3 { from_srgb(f32::from_bits(v)).to_bits() } else { v };
        let bytes = self.fmt.is_rgba8() && from < self.fmt.n;
        let table: Vec<u32> = if bytes { (0..256).map(|b| linear((b as f32 / 255.0).to_bits())).collect() } else { vec![] };
        let offset = if self.fmt.bgra && from < 3 { 2 - from } else { from } as usize;
        for (k, (off, w, h)) in info.levels.iter().enumerate() { for z in 0..self.layers { for y in 0..*h {
            let o = (off + w * h * z + y * w) as usize;
            let mut p = img.at(self.level + k as u32, self.layer + z, 0, y) as *const u8;
            for o in &mut out[o..o + *w as usize] {
                *o = if bytes { table[*p.add(offset) as usize] } else { linear(self.fmt.read(p)[from as usize]) };
                p = p.add(self.fmt.size);
            }
        } } }
    } }
    fn extent(&self) -> (u32, u32) { let e = unsafe { (*self.image).extent(self.level) }; (e.0, e.1) }
    #[inline]
    fn pixel(&self, z: u32, x: u32, y: u32) -> *mut u8 { unsafe { (*self.image).at(self.level, self.layer + z, x, y) } }
}

/// Clears a rectangle of a view: colour, depth and/or stencil as `aspect` says.
pub unsafe fn clear(v: &View, aspect: vk::ImageAspectFlags, c: &vk::ClearValue, area: vk::Rect2D) { unsafe {
    OUTPUT.touch(&[v.region()]);
    let _tm = timer("clear");
    let (w, h) = v.extent();
    let (x0, y0) = (area.offset.x.max(0) as u32, area.offset.y.max(0) as u32);
    let (x1, y1) = ((x0 + area.extent.width).min(w), (y0 + area.extent.height).min(h));
    let mut color = c.color.uint32;
    if v.fmt.srgb { for k in 0..3 { color[k] = to_srgb(f32::from_bits(color[k])).to_bits() } }
    if x0 >= x1 || y0 >= y1 { return }
    // Whole pixels can be copied; one aspect of a combined depth/stencil format cannot.
    let whole = if v.fmt.is_depth() && v.fmt.has_stencil() { aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) } else { true };
    if whole {
        let (size, mut px) = (v.fmt.size, [0u8; 16]);
        if v.fmt.is_ds() { v.fmt.set_depth(px.as_mut_ptr(), c.depth_stencil.depth); v.fmt.set_stencil(px.as_mut_ptr(), c.depth_stencil.stencil as u8) } else { v.fmt.write(px.as_mut_ptr(), color) }
        let count = (x1 - x0) as usize;
        let full_row = x0 == 0 && x1 == w;
        if size == 4 {
            use std::arch::x86_64::*;
            let word = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            let vec = _mm256_set1_epi32(word as i32);
            let fill4 = |mut p: *mut u32, mut n: usize| {
                while n >= 8 { _mm256_storeu_si256(p as *mut __m256i, vec); p = p.add(8); n -= 8; }
                while n > 0 { p.write_unaligned(word); p = p.add(1); n -= 1; }
            };
            if full_row {
                let total = count * (y1 - y0) as usize;
                for z in 0..v.layers { fill4(v.pixel(z, 0, y0) as *mut u32, total); }
            } else {
                for z in 0..v.layers { for y in y0..y1 { fill4(v.pixel(z, x0, y) as *mut u32, count); } }
            }
            return;
        }
        if size == 2 {
            use std::arch::x86_64::*;
            let half = u16::from_le_bytes([px[0], px[1]]);
            let vec = _mm256_set1_epi16(half as i16);
            let fill2 = |mut p: *mut u16, mut n: usize| {
                while n >= 16 { _mm256_storeu_si256(p as *mut __m256i, vec); p = p.add(16); n -= 16; }
                while n > 0 { p.write_unaligned(half); p = p.add(1); n -= 1; }
            };
            if full_row {
                let total = count * (y1 - y0) as usize;
                for z in 0..v.layers { fill2(v.pixel(z, 0, y0) as *mut u16, total); }
            } else {
                for z in 0..v.layers { for y in y0..y1 { fill2(v.pixel(z, x0, y) as *mut u16, count); } }
            }
            return;
        }
        let mut block = [0u8; 256];
        let mut n = size;
        block[..size].copy_from_slice(&px[..size]);
        while n * 2 <= 256 { block.copy_within(0..n, n); n *= 2 }
        let bytes = count * size;
        for z in 0..v.layers { for y in y0..y1 {
            let mut dst = v.pixel(z, x0, y);
            let mut rem = bytes;
            while rem > 0 { let k = rem.min(n); std::ptr::copy_nonoverlapping(block.as_ptr(), dst, k); dst = dst.add(k); rem -= k; }
        } }
        return
    }
    for z in 0..v.layers { for y in y0..y1 { for x in x0..x1 {
        let p = v.pixel(z, x, y);
        if aspect.contains(vk::ImageAspectFlags::COLOR) { v.fmt.write(p, color) }
        if aspect.contains(vk::ImageAspectFlags::DEPTH) { v.fmt.set_depth(p, c.depth_stencil.depth) }
        if aspect.contains(vk::ImageAspectFlags::STENCIL) { v.fmt.set_stencil(p, c.depth_stencil.stencil as u8) }
    } } }
} }

pub unsafe fn blit(s: &View, d: &View, sb: [vk::Offset3D; 2], db: [vk::Offset3D; 2], linear: bool) { unsafe {
    let (sw, sh) = s.extent(); let (dw, dh) = d.extent();
    let map = |x: i32, a: i32, b: i32, c: i32, d: i32| (x as f32 + 0.5 - a as f32) / (b - a) as f32 * (d - c) as f32 + c as f32;
    for z in 0..s.layers.min(d.layers) { for y in db[0].y.min(db[1].y).max(0)..db[0].y.max(db[1].y).min(dh as i32) { for x in db[0].x.min(db[1].x).max(0)..db[0].x.max(db[1].x).min(dw as i32) {
        let (u, v) = (map(x, db[0].x, db[1].x, sb[0].x, sb[1].x), map(y, db[0].y, db[1].y, sb[0].y, sb[1].y));
        let get = |x: f32, y: f32| { let mut c = s.fmt.read(s.pixel(z, x.floor().clamp(0.0, sw as f32 - 1.0) as u32, y.floor().clamp(0.0, sh as f32 - 1.0) as u32)); if s.fmt.srgb && !d.fmt.srgb { for k in 0..3 { c[k] = from_srgb(f32::from_bits(c[k])).to_bits() } } c };
        let mut c = if linear && !s.fmt.is_int() {
            let (fx, fy) = ((u - 0.5).rem_euclid(1.0), (v - 0.5).rem_euclid(1.0));
            let t = [get(u - 0.5, v - 0.5), get(u + 0.5, v - 0.5), get(u - 0.5, v + 0.5), get(u + 0.5, v + 0.5)];
            std::array::from_fn(|k| { let f = |i: usize| f32::from_bits(t[i][k]); ((f(0) * (1.0 - fx) + f(1) * fx) * (1.0 - fy) + (f(2) * (1.0 - fx) + f(3) * fx) * fy).to_bits() })
        } else { get(u, v) };
        if d.fmt.srgb && !s.fmt.srgb { for k in 0..3 { c[k] = to_srgb(f32::from_bits(c[k])).to_bits() } }
        d.fmt.write(d.pixel(z, x as u32, y as u32), c);
    } } }
} }

// ---- draws ----

pub struct GfxPipeline {
    pub vs: Mutex<Stage>, pub fs: Mutex<Option<Stage>>, pub vs_images: bool, pub fs_late: bool, pub has_fs: bool,
    pub flat: Vec<u8>, pub linear: Vec<u8>, pub early: bool,
    pub bindings: Vec<vk::VertexInputBindingDescription>, pub attributes: Vec<vk::VertexInputAttributeDescription>,
    pub topology: vk::PrimitiveTopology, pub restart: bool, pub fixed: Dynamic, pub dynamic: Vec<vk::DynamicState>,
    pub cull: vk::CullModeFlags, pub front: vk::FrontFace, pub discard: bool, pub depth_clamp: bool,
    pub depth_test: bool, pub depth_write: bool, pub depth_op: vk::CompareOp, pub stencil_test: bool, pub stencil: [vk::StencilOpState; 2],
    pub blend: Vec<vk::PipelineColorBlendAttachmentState>,
    /// Which triangle owns each pixel; scratch space for dropping hidden fragments.
    pub owner: Mutex<Vec<u32>>,
}
/// State that may come from the pipeline or from the command buffer.
#[derive(Clone, Copy, Default)]
pub struct Dynamic { pub viewport: vk::Viewport, pub scissor: vk::Rect2D, pub blend: [f32; 4], pub bias: [f32; 3], pub line_width: f32, pub compare: [u32; 2], pub write: [u32; 2], pub reference: [u32; 2] }
impl Dynamic {
    pub fn same(&self, o: &Self) -> bool {
        let vp = |a: &vk::Viewport, b: &vk::Viewport| a.x.to_bits() == b.x.to_bits() && a.y.to_bits() == b.y.to_bits() && a.width.to_bits() == b.width.to_bits() && a.height.to_bits() == b.height.to_bits() && a.min_depth.to_bits() == b.min_depth.to_bits() && a.max_depth.to_bits() == b.max_depth.to_bits();
        vp(&self.viewport, &o.viewport) && self.scissor == o.scissor
            && self.blend.map(f32::to_bits) == o.blend.map(f32::to_bits)
            && self.bias.map(f32::to_bits) == o.bias.map(f32::to_bits)
            && self.line_width.to_bits() == o.line_width.to_bits()
            && self.compare == o.compare && self.write == o.write && self.reference == o.reference
    }
}

/// Host pointer and remaining length of a bound vertex or index buffer.
pub type Span = Option<(*const u8, u64)>;
pub struct Draw<'a> { pub vbs: &'a [Span; 32], pub ib: (Span, vk::IndexType), pub indexed: bool, pub count: u32, pub instances: u32, pub first: u32, pub offset: i32, pub first_instance: u32, pub state: Dynamic }
/// The vertex half of a draw: which vertices to shade, and the shader run if it already started.
pub struct Vertices {
    /// Vertex numbers in draw order. `None` is a primitive restart.
    idx: Vec<Option<i32>>,
    /// Position in `uniq` of each vertex from `lo` on; empty if `uniq` is sorted instead.
    order: Vec<u32>, lo: i32, uniq: Vec<i32>, ids: Vec<(i32, u32)>,
    run: Option<(Arc<Compiled>, Option<Request>)>,
}
pub struct Targets<'a> { pub color: Vec<Option<&'a View>>, pub ds: Option<&'a View>, pub w: u32, pub h: u32 }

/// Shaded vertices: clip positions, and `stride` words of varyings for each.
struct Verts { pos: Vec<[f32; 4]>, vary: Vec<u32>, stride: usize }
impl Verts {
    fn get(&self, v: usize, slot: usize) -> u32 { self.vary[v * self.stride + slot] }
    /// Adds a vertex at `pos` whose varyings are `a`'s, moved towards `b`'s by `t`.
    fn add(&mut self, pos: [f32; 4], a: usize, b: usize, t: f32) -> usize {
        self.pos.push(pos);
        for k in 0..self.stride {
            let (x, y) = (self.get(a, k), self.get(b, k));
            self.vary.push(if a == b { x } else { let x = f32::from_bits(x); (x + (f32::from_bits(y) - x) * t).to_bits() });
        }
        self.pos.len() - 1
    }
}

fn bucket(n: usize) -> u32 { BUCKETS.into_iter().find(|b| n <= *b as usize).unwrap_or(BUCKETS[BUCKETS.len() - 1]) }

fn plane(v: [f32; 3], bary: &[[f64; 3]; 3]) -> [f64; 3] { std::array::from_fn(|k| v[0] as f64 * bary[0][k] + v[1] as f64 * bary[1][k] + v[2] as f64 * bary[2][k]) }
#[inline]
fn eval(p: &[f64; 3], x: f64, y: f64) -> f64 { p[0] * x + p[1] * y + p[2] }

/// A set-up triangle. `bary[i]` is the plane of vertex i's screen-space barycentric weight.
struct Tri {
    v: [usize; 3], p: [[f64; 2]; 3], bary: [[f64; 3]; 3], one_over_w: [f64; 3], z: [f64; 3],
    edges: [(i64, i64, i64); 3], x0: i64, x1: i64, y0: i64, y1: i64,
    front: bool, provoking: usize, draw: u16,
}
/// Pixels `x..x+n` of row `y`, covered by one triangle.
#[derive(Clone, Copy)]
struct Run { tri: u32, x: u32, y: u32, n: u32 }

/// Marks a pixel no triangle covers yet.
const FREE: u32 = u32::MAX;
const BANDS: i64 = 8;

/// A stored depth value.
trait Key: PartialOrd + Copy + Default { fn of(z: f32) -> Self; fn and(self, mask: Self) -> Self; fn keep(self, mask: Self, new: Self) -> Self; }
impl Key for u16 {
    #[inline(always)] fn of(z: f32) -> u16 { unsafe { (z.max(0.0).min(1.0) * 65535.0 + 0.5).to_int_unchecked::<i32>() as u16 } }
    #[inline(always)] fn and(self, _: u16) -> u16 { self }
    #[inline(always)] fn keep(self, _: u16, new: u16) -> u16 { new }
}
impl Key for u32 {
    #[inline(always)] fn of(z: f32) -> u32 { unsafe { (z.max(0.0).min(1.0) as f64 * 16_777_215.0 + 0.5).to_int_unchecked::<i32>() as u32 } }
    #[inline(always)] fn and(self, mask: u32) -> u32 { self & mask }
    #[inline(always)] fn keep(self, mask: u32, new: u32) -> u32 { self & !mask | new }
}
impl Key for f32 {
    #[inline(always)] fn of(z: f32) -> f32 { z }
    #[inline(always)] fn and(self, _: f32) -> f32 { self }
    #[inline(always)] fn keep(self, _: f32, new: f32) -> f32 { new }
}

fn compare(op: vk::CompareOp, a: f32, b: f32) -> bool {
    match op { vk::CompareOp::NEVER => false, vk::CompareOp::LESS => a < b, vk::CompareOp::EQUAL => a == b, vk::CompareOp::LESS_OR_EQUAL => a <= b, vk::CompareOp::GREATER => a > b, vk::CompareOp::NOT_EQUAL => a != b, vk::CompareOp::GREATER_OR_EQUAL => a >= b, _ => true }
}

impl GfxPipeline {
    fn state(&self, d: &Dynamic) -> Dynamic {
        let mut s = self.fixed;
        for k in &self.dynamic { match *k {
            vk::DynamicState::VIEWPORT => s.viewport = d.viewport, vk::DynamicState::SCISSOR => s.scissor = d.scissor,
            vk::DynamicState::BLEND_CONSTANTS => s.blend = d.blend, vk::DynamicState::DEPTH_BIAS => s.bias = d.bias, vk::DynamicState::LINE_WIDTH => s.line_width = d.line_width,
            vk::DynamicState::STENCIL_COMPARE_MASK => s.compare = d.compare, vk::DynamicState::STENCIL_WRITE_MASK => s.write = d.write, vk::DynamicState::STENCIL_REFERENCE => s.reference = d.reference,
            _ => {}
        } }
        s
    }

    /// Starts shading `chunk`, a list of (vertex, instance).
    unsafe fn start_vertices(&self, c: &Compiled, chunk: &[(i32, u32)], d: &Draw, res: &Resources) -> Result<Option<Request>, String> { unsafe {
            let lane = |_, k: LaneInput, buf: InBuf| {
                match (k, buf) {
                    (LaneInput::Vertex, InBuf::U32(out)) => {
                        for (o, c) in out.iter_mut().zip(chunk) { *o = c.0 as u32 }
                        if chunk.len() < out.len() { out[chunk.len()..].fill(0) }
                    }
                    (LaneInput::Instance, InBuf::U32(out)) => {
                        for (o, c) in out.iter_mut().zip(chunk) { *o = c.1 }
                        if chunk.len() < out.len() { out[chunk.len()..].fill(0) }
                    }
                    (LaneInput::Attr { loc, comp, .. }, InBuf::F16(out)) => {
                        let src = self.attributes.iter().find(|a| a.location == loc as u32).and_then(|a| {
                            let b = self.bindings.iter().find(|b| b.binding == a.binding)?;
                            Some((format::info(a.format)?, a.offset as u64, b, d.vbs.get(a.binding as usize).copied().flatten()?))
                        });
                        let def = if comp == 3 { f32_to_half(1.0) } else { 0 };
                        let Some((fmt, off, b, (p, len))) = src else { out[..chunk.len()].fill(def); return true };
                        let plain = fmt.kind == format::Kind::Float && fmt.bits == 32;
                        if plain && comp >= fmt.n { out[..chunk.len()].fill(def); return true }
                        let inst_rate = b.input_rate == vk::VertexInputRate::INSTANCE;
                        let stride = b.stride as i64;
                        let off = off as i64;
                        if plain {
                            let mut tmp = [0f32; 8];
                            let mut i = 0;
                            while i + 8 <= chunk.len() {
                                for k in 0..8 {
                                    let (v, inst) = chunk[i + k];
                                    let n = if inst_rate { inst as i64 } else { v as i64 };
                                    let at = n * stride + off;
                                    tmp[k] = if at >= 0 && at as u64 + fmt.size as u64 <= len { (p.add(at as usize) as *const f32).add(comp as usize).read_unaligned() } else { 0.0 };
                                }
                                use std::arch::x86_64::*;
                                _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(tmp.as_ptr())));
                                i += 8;
                            }
                            for k in i..chunk.len() {
                                let (v, inst) = chunk[k];
                                let n = if inst_rate { inst as i64 } else { v as i64 };
                                let at = n * stride + off;
                                let val = if at >= 0 && at as u64 + fmt.size as u64 <= len { (p.add(at as usize) as *const f32).add(comp as usize).read_unaligned() } else { 0.0 };
                                out[k] = f32_to_half(val);
                            }
                        } else {
                            for (o, &(v, inst)) in out.iter_mut().zip(chunk) {
                                let n = if inst_rate { inst as i64 } else { v as i64 };
                                let at = n * stride + off;
                                let bits = if at >= 0 && at as u64 + fmt.size as u64 <= len { fmt.read(p.add(at as usize))[comp as usize] } else { 0 };
                                *o = f32_to_half(f32::from_bits(bits));
                            }
                        }
                    }
                    (LaneInput::Attr { loc, comp, .. }, InBuf::U32(out)) => {
                        let src = self.attributes.iter().find(|a| a.location == loc as u32).and_then(|a| {
                            let b = self.bindings.iter().find(|b| b.binding == a.binding)?;
                            Some((format::info(a.format)?, a.offset as u64, b, d.vbs.get(a.binding as usize).copied().flatten()?))
                        });
                        let Some((fmt, off, b, (p, len))) = src else { out[..chunk.len()].fill(if comp == 3 { 1f32.to_bits() } else { 0 }); return true };
                        let plain = fmt.kind == format::Kind::Float && fmt.bits == 32;
                        if plain && comp >= fmt.n { out[..chunk.len()].fill(if comp == 3 { 1f32.to_bits() } else { 0 }); return true }
                        for (o, &(v, inst)) in out.iter_mut().zip(chunk) {
                            let n = if b.input_rate == vk::VertexInputRate::INSTANCE { inst as i64 } else { v as i64 };
                            let at = n * b.stride as i64 + off as i64;
                            *o = if at >= 0 && at as u64 + fmt.size as u64 <= len { if plain { (p.add(at as usize) as *const u32).add(comp as usize).read_unaligned() } else { fmt.read(p.add(at as usize))[comp as usize] } } else { 0 };
                        }
                    }
                    (_, InBuf::F16(out)) => out[..chunk.len()].fill(0),
                    (_, InBuf::U32(out)) => out[..chunk.len()].fill(0),
                }
                true
            };
            c.start_raw(res, lane)
    } }
    /// Shades all vertices of a draw. Returns them, their varying slots and point sizes.
    unsafe fn vertices(&self, v: &mut Vertices, d: &Draw, res: &Resources) -> Result<(Verts, Vec<(u8, u8)>, Vec<f32>), String> { unsafe {
        let ids = &v.ids;
        let (c, mut run) = match v.run.take() { Some((c, r)) => (c, Some(r)), None => (self.vs.lock().unwrap_or_else(|e| e.into_inner()).sized(bucket(ids.len()), res)?, None) };
        let slots: Vec<(u8, u8)> = c.outputs.iter().filter_map(|(o, _)| if let Out::Loc { loc, comp } = o { Some((*loc, *comp)) } else { None }).collect();
        let (mut verts, mut sizes) = (Verts { pos: Vec::with_capacity(ids.len()), vary: Vec::with_capacity(ids.len() * slots.len()), stride: slots.len() }, vec![]);
        for chunk in ids.chunks(c.lanes) {
            let run = match run.take() { Some(r) => r, None => self.start_vertices(&c, chunk, d, res)? };
            c.finish_raw(run, |outs| for i in 0..chunk.len() {
                let mut pos = [0.0, 0.0, 0.0, 1.0];
                for (o, s) in &c.outputs { let v = s.get_raw(outs, i); match o { Out::Position(k) => pos[*k as usize] = f32::from_bits(v), Out::PointSize => sizes.push(f32::from_bits(v)), Out::Loc { .. } => verts.vary.push(v), _ => {} } }
                verts.pos.push(pos);
            })?;
        }
        Ok((verts, slots, sizes))
    } }

    /// Reads a draw's indices and, with `start`, sets its vertex shader going.
    pub unsafe fn prepare(&self, d: &Draw, res: &Resources, start: bool) -> Result<Option<Vertices>, String> { unsafe {
        if d.count == 0 || d.instances == 0 || self.discard { return Ok(None) }
        // Everything a draw reads is read when it is submitted to the NPU, so only that has to be
        // up to date.
        let span = |s: &Span| s.map(|(p, n)| (p as usize, p as usize + n as usize));
        let reads: Vec<Region> = res.images.values().map(|i| (*i.1).region()).chain(res.bufs.values().map(|b| (b.ptr as usize, b.ptr as usize + b.words as usize * 4))).chain(d.vbs.iter().filter_map(span)).chain(span(&d.ib.0)).collect();
        OUTPUT.touch(&reads);
        // Index fetch. `None` is a primitive restart.
        let idx: Vec<Option<i32>> = if d.indexed {
            let (Some((p, len)), ty) = d.ib else { return Err("no index buffer bound".into()) };
            let size = match ty { vk::IndexType::UINT16 => 2, vk::IndexType::UINT32 => 4, _ => 1 };
            (d.first as u64..d.first as u64 + d.count as u64).map(|i| {
                if (i + 1) * size > len { return Some(0) }
                let q = p.add((i * size) as usize);
                let (v, end) = match size { 2 => ((q as *const u16).read_unaligned() as u32, 0xffff), 4 => ((q as *const u32).read_unaligned(), u32::MAX), _ => (*q as u32, 0xff) };
                if self.restart && v == end { None } else { Some(v as i32 + d.offset) }
            }).collect()
        } else { (0..d.count).map(|i| Some((d.first + i) as i32)).collect() };
        // Shade every referenced vertex once.
        let (lo, hi) = idx.iter().flatten().fold((i32::MAX, i32::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
        if lo > hi { return Ok(None) }
        let (mut uniq, mut order): (Vec<i32>, Vec<u32>) = (vec![], vec![]);
        let dense = hi as i64 - (lo as i64) < idx.len() as i64 * 4 + 1024;
        if dense {
            order.resize((hi - lo) as usize + 1, u32::MAX);
            for v in idx.iter().flatten() { let o = &mut order[(*v - lo) as usize]; if *o == u32::MAX { *o = uniq.len() as u32; uniq.push(*v) } }
        } else { uniq.extend(idx.iter().flatten()); uniq.sort_unstable(); uniq.dedup() }
        let ids: Vec<(i32, u32)> = (0..d.instances).flat_map(|i| uniq.iter().map(move |v| (*v, d.first_instance + i))).collect();
        let mut v = Vertices { idx, order, lo, uniq, ids, run: None };
        if start && v.ids.len() <= BUCKETS[BUCKETS.len() - 1] as usize {
            let c = self.vs.lock().unwrap_or_else(|e| e.into_inner()).sized(bucket(v.ids.len()), res)?;
            let r = self.start_vertices(&c, &v.ids, d, res)?;
            v.run = Some((c, r));
        }
        Ok(Some(v))
    } }
    /// `prepare` may have run long ago, so `res` must have been refreshed with `Resources::update`.
    pub unsafe fn draw(&self, mut v: Vertices, d: &Draw, res: &Resources, t: &Targets) -> Result<(), String> { unsafe {
        let s = self.state(&d.state);
        if let Some(v) = t.ds { OUTPUT.touch(&[v.region()]) }
        let (mut verts, slots, sizes) = self.vertices(&mut v, d, res)?;
        let mut tris: Vec<Tri> = vec![];
        let tm = timer("setup");
        self.assemble(v, d.instances as usize, 0, &mut verts, &sizes, &s, t, &mut tris)?;
        drop(tm);
        self.shade(&[res], t, &s, &verts, &slots, &tris)
    } }

    /// Draws several consecutive calls of the same pipeline and dynamic state in one fragment pass.
    pub unsafe fn draw_batch(&self, mut items: Vec<(Vertices, Draw<'_>, &Resources)>, t: &Targets) -> Result<(), String> { unsafe {
        if items.len() <= 1 {
            if let Some((v, d, r)) = items.pop() { return self.draw(v, &d, r, t) }
            return Ok(());
        }
        let late = !self.early && self.fs_late;
        let same_img = items.windows(2).all(|w| {
            let (a, b) = (w[0].2, w[1].2);
            a.images.len() == b.images.len() && a.samplers == b.samplers
                && a.images.iter().all(|(k, v)| b.images.get(k).is_some_and(|o| o.1 == v.1 && o.0 == v.0))
        });
        if late || !self.has_fs || !same_img || self.blend.iter().any(|b| b.blend_enable != 0) {
            for (v, d, r) in items { self.draw(v, &d, r, t)?; }
            return Ok(());
        }
        let s = self.state(&items[0].1.state);
        if let Some(v) = t.ds { OUTPUT.touch(&[v.region()]) }
        let mut combined_verts: Option<(Verts, Vec<(u8, u8)>)> = None;
        let mut tris: Vec<Tri> = vec![];
        let mut ress: Vec<&Resources> = Vec::with_capacity(items.len());
        for (di, (mut v, d, res)) in items.into_iter().enumerate() {
            let (mut verts, slots, sizes) = self.vertices(&mut v, &d, res)?;
            let tm = timer("setup");
            match &mut combined_verts {
                None => {
                    self.assemble(v, d.instances as usize, di as u16, &mut verts, &sizes, &s, t, &mut tris)?;
                    combined_verts = Some((verts, slots));
                }
                Some((cv, cslots)) => {
                    if *cslots == slots {
                        let base = cv.pos.len();
                        cv.pos.extend_from_slice(&verts.pos);
                        cv.vary.extend_from_slice(&verts.vary);
                        let mut sub_sizes = vec![];
                        if !sizes.is_empty() { sub_sizes.resize(base, 1.0); sub_sizes.extend_from_slice(&sizes); }
                        self.assemble_offset(v, d.instances as usize, di as u16, base, cv, &sub_sizes, &s, t, &mut tris)?;
                    } else {
                        drop(tm);
                        self.assemble(v, d.instances as usize, 0, &mut verts, &sizes, &s, t, &mut tris)?;
                        self.shade(&[res], t, &s, &verts, &slots, &tris)?;
                        return Ok(());
                    }
                }
            }
            drop(tm);
            ress.push(res);
        }
        if let Some((verts, slots)) = combined_verts {
            self.shade(&ress, t, &s, &verts, &slots, &tris)?;
        }
        Ok(())
    } }

    fn assemble(&self, v: Vertices, instances: usize, draw: u16, verts: &mut Verts, sizes: &[f32], s: &Dynamic, t: &Targets, tris: &mut Vec<Tri>) -> Result<(), String> {
        self.assemble_offset(v, instances, draw, 0, verts, sizes, s, t, tris)
    }
    fn assemble_offset(&self, v: Vertices, instances: usize, draw: u16, base: usize, verts: &mut Verts, sizes: &[f32], s: &Dynamic, t: &Targets, tris: &mut Vec<Tri>) -> Result<(), String> {
        let Vertices { idx, order, lo, uniq, .. } = v;
        let vp = s.viewport;
        for inst in 0..instances {
            let at = |v: i32| base + (if !order.is_empty() { order[(v - lo) as usize] as usize } else { uniq.binary_search(&v).unwrap() }) + inst * uniq.len();
            let mut run: Vec<usize> = Vec::with_capacity(idx.len());
            for i in idx.iter().chain([&None]) {
                if let Some(v) = i { run.push(at(*v)); continue }
                use vk::PrimitiveTopology as T;
                let n = run.len();
                let mut go = |p: &[usize]| self.setup(p, draw, verts, sizes, s, vp, t, tris);
                match self.topology {
                    T::TRIANGLE_LIST => run.chunks_exact(3).for_each(go),
                    T::TRIANGLE_STRIP => for k in 2..n { if k % 2 == 0 { go(&run[k - 2..=k]) } else { go(&[run[k - 2], run[k], run[k - 1]]) } },
                    T::TRIANGLE_FAN => for k in 2..n { go(&[run[k - 1], run[k], run[0]]) },
                    T::LINE_LIST => run.chunks_exact(2).for_each(go),
                    T::LINE_STRIP => run.windows(2).for_each(go),
                    T::POINT_LIST => run.chunks_exact(1).for_each(go),
                    _ => return Err("unsupported primitive topology".into()),
                }
                run.clear();
            }
        }
        Ok(())
    }

    fn setup(&self, p: &[usize], draw: u16, verts: &mut Verts, sizes: &[f32], s: &Dynamic, vp: vk::Viewport, t: &Targets, tris: &mut Vec<Tri>) {
        let provoking = p[0];
        // Lines and points become screen-aligned quads.
        let mut clipped: Vec<usize>;
        let mut poly: &[usize] = p;
        if p.len() < 3 {
            let (a, b) = (p[0], p[p.len() - 1]);
            if verts.pos[a][3] <= 0.0 || verts.pos[b][3] <= 0.0 { return }
            let px = |v: usize| { let v = verts.pos[v]; [v[0] / v[3] * vp.width / 2.0, v[1] / v[3] * vp.height / 2.0] };
            let (pa, pb) = (px(a), px(b));
            let mut off = |v: usize, x: f32, y: f32| { let mut n = verts.pos[v]; n[0] += x * 2.0 / vp.width * n[3]; n[1] += y * 2.0 / vp.height * n[3]; verts.add(n, v, v, 0.0) };
            clipped = if p.len() == 1 { let r = sizes.get(p[0]).copied().unwrap_or(1.0).max(1.0) / 2.0; vec![off(a, -r, -r), off(a, r, -r), off(a, r, r), off(a, -r, r)] } else {
                let (dx, dy) = (pb[0] - pa[0], pb[1] - pa[1]);
                let r = s.line_width.max(1.0) / 2.0 / (dx * dx + dy * dy).sqrt().max(1e-6);
                let (nx, ny) = (-dy * r, dx * r);
                vec![off(a, nx, ny), off(b, nx, ny), off(b, -nx, -ny), off(a, -nx, -ny)]
            };
            poly = &clipped;
        }
        // Clip against w > 0 and the near and far planes; x and y are handled by the scissor.
        let planes: [fn(&[f32; 4]) -> f32; 3] = [|p| p[3] - 1e-5, |p| p[2], |p| p[3] - p[2]];
        for f in &planes[..if self.depth_clamp { 1 } else { 3 }] {
            if poly.iter().all(|v| f(&verts.pos[*v]) >= 0.0) { continue }
            let mut out = vec![];
            for k in 0..poly.len() {
                let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
                let (da, db) = (f(&verts.pos[a]), f(&verts.pos[b]));
                if da >= 0.0 { out.push(a) }
                if (da >= 0.0) != (db >= 0.0) {
                    let r = da / (da - db);
                    let (x, y) = (verts.pos[a], verts.pos[b]);
                    out.push(verts.add(std::array::from_fn(|k| x[k] + (y[k] - x[k]) * r), a, b, r));
                }
            }
            clipped = out;
            poly = &clipped;
            if poly.len() < 3 { return }
        }
        let screen = |v: usize| { let p = verts.pos[v]; let w = p[3] as f64; [
            ((p[0] as f64 / w * 0.5 + 0.5) * vp.width as f64 + vp.x as f64) , ((p[1] as f64 / w * 0.5 + 0.5) * vp.height as f64 + vp.y as f64),
            p[2] as f64 / w * (vp.max_depth - vp.min_depth) as f64 + vp.min_depth as f64, 1.0 / w] };
        let unit = if t.ds.is_some_and(|d| d.fmt.kind == format::Kind::D16) { 2f64.powi(-16) } else { 2f64.powi(-24) };
        for k in 1..poly.len() - 1 {
            let v = [poly[0], poly[k], poly[k + 1]];
            // Snap to 1/256 pixel so shared edges are watertight.
            let q = v.map(|v| { let mut s = screen(v); for c in &mut s[..2] { *c = (*c * 256.0).round() / 256.0 } s });
            let area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            if area == 0.0 || !area.is_finite() { continue }
            // Vulkan's framebuffer y points down, so positive area here is clockwise.
            let front = p.len() < 3 || (area > 0.0) == (self.front == vk::FrontFace::CLOCKWISE);
            if p.len() == 3 && self.cull.contains(if front { vk::CullModeFlags::FRONT } else { vk::CullModeFlags::BACK }) { continue }
            let bary: [[f64; 3]; 3] = std::array::from_fn(|i| {
                let (a, b) = (q[(i + 1) % 3], q[(i + 2) % 3]);
                let (nx, ny) = (a[1] - b[1], b[0] - a[0]);
                [nx / area, ny / area, -(nx * a[0] + ny * a[1]) / area]
            });
            let pl = |k: usize| -> [f64; 3] { std::array::from_fn(|c| (0..3).map(|i| q[i][k] * bary[i][c]).sum()) };
            let mut z = pl(2);
            let slope = z[0].abs().max(z[1].abs());
            z[2] += slope * s.bias[2] as f64 + s.bias[0] as f64 * unit;
            // Precompute exact 1/256-pixel edge functions and pixel bounds once per triangle.
            let fp: [[i64; 2]; 3] = q.map(|q| [(q[0].clamp(-1e6, 1e6) * 256.0) as i64, (q[1].clamp(-1e6, 1e6) * 256.0) as i64]);
            let iarea = (fp[1][0] - fp[0][0]) * (fp[2][1] - fp[0][1]) - (fp[2][0] - fp[0][0]) * (fp[1][1] - fp[0][1]);
            if iarea == 0 { continue }
            let sign = if iarea > 0 { 1 } else { -1 };
            let edges: [(i64, i64, i64); 3] = std::array::from_fn(|k| {
                let (a, b) = (fp[k], fp[(k + 1) % 3]);
                let (dx, dy) = ((b[0] - a[0]) * sign, (b[1] - a[1]) * sign);
                (-dy, dx, dy * a[0] - dx * a[1] - if dy < 0 || (dy == 0 && dx > 0) { 0 } else { 1 })
            });
            let (fx0, fx1) = (fp[0][0].min(fp[1][0]).min(fp[2][0]), fp[0][0].max(fp[1][0]).max(fp[2][0]));
            let (fy0, fy1) = (fp[0][1].min(fp[1][1]).min(fp[2][1]), fp[0][1].max(fp[1][1]).max(fp[2][1]));
            tris.push(Tri {
                v, p: q.map(|q| [q[0], q[1]]), bary, one_over_w: pl(3), z, edges,
                x0: (fx0 - 128).div_euclid(256), x1: (fx1 + 128).div_euclid(256) + 1,
                y0: (fy0 - 128).div_euclid(256), y1: (fy1 + 128).div_euclid(256) + 1,
                front, provoking, draw,
            });
        }
    }

    unsafe fn depth_stencil(&self, s: &Dynamic, ds: &View, p: *mut u8, z: f32, front: bool) -> bool { unsafe {
        let depth = !self.depth_test || !ds.fmt.is_depth() || compare(self.depth_op, z, ds.fmt.depth(p));
        if self.stencil_test && ds.fmt.has_stencil() {
            let f = !front as usize;
            let (st, old, r) = (&self.stencil[f], ds.fmt.stencil(p), s.reference[f] as u8);
            let ok = compare(st.compare_op, (r & s.compare[f] as u8) as f32, (old & s.compare[f] as u8) as f32);
            let op = if !ok { st.fail_op } else if !depth { st.depth_fail_op } else { st.pass_op };
            let new = match op { vk::StencilOp::ZERO => 0, vk::StencilOp::REPLACE => r, vk::StencilOp::INCREMENT_AND_CLAMP => old.saturating_add(1), vk::StencilOp::DECREMENT_AND_CLAMP => old.saturating_sub(1), vk::StencilOp::INVERT => !old, vk::StencilOp::INCREMENT_AND_WRAP => old.wrapping_add(1), vk::StencilOp::DECREMENT_AND_WRAP => old.wrapping_sub(1), _ => old };
            let m = s.write[f] as u8;
            ds.fmt.set_stencil(p, old & !m | new & m);
            if !ok { return false }
        }
        if depth && self.depth_test && self.depth_write { ds.fmt.set_depth(p, z) }
        depth
    } }

    /// Splits a run by the depth test, writing depth. Keys order like depths for every format;
    /// `mask` selects the depth bits of a stored word.
    unsafe fn depth_run<K: Key>(&self, z: &[f64; 3], lim: (f32, f32), base: *mut K, r: Run, mask: K, out: &mut Vec<Run>) { unsafe {
        let (z0, dz) = (eval(z, r.x as f64 + 0.5, r.y as f64 + 0.5), z[0]);
        const N: usize = 64;
        let (mut keys, mut pass) = ([K::default(); N], [false; N]);
        let mut open: Option<u32> = None;
        let mut i = 0;
        while i < r.n {
            let n = N.min((r.n - i) as usize);
            for (k, key) in keys[..n].iter_mut().enumerate() { *key = K::of(((z0 + dz * (i as i32 + k as i32) as f64) as f32).max(lim.0).min(lim.1)) }
            let row = std::slice::from_raw_parts_mut(base.add(i as usize), n);
            let test = |f: fn(&K, &K) -> bool, pass: &mut [bool; N]| for ((p, k), old) in pass.iter_mut().zip(&keys).zip(&*row) { *p = f(k, &old.and(mask)) };
            match self.depth_op {
                vk::CompareOp::LESS => for ((p, k), old) in pass.iter_mut().zip(&keys).zip(&*row) { *p = *k < old.and(mask) },
                vk::CompareOp::LESS_OR_EQUAL => for ((p, k), old) in pass.iter_mut().zip(&keys).zip(&*row) { *p = *k <= old.and(mask) },
                vk::CompareOp::GREATER => test(|k, o| k > o, &mut pass), vk::CompareOp::GREATER_OR_EQUAL => test(|k, o| k >= o, &mut pass),
                vk::CompareOp::EQUAL => test(|k, o| k == o, &mut pass), vk::CompareOp::NOT_EQUAL => test(|k, o| k != o, &mut pass),
                vk::CompareOp::NEVER => pass = [false; N], _ => pass = [true; N],
            }
            let hits = pass[..n].iter().map(|p| *p as u32).sum::<u32>();
            if hits > 0 && self.depth_write { for ((p, k), old) in pass.iter().zip(&keys).zip(row) { *old = if *p { old.keep(mask, *k) } else { *old } } }
            if hits == n as u32 { open.get_or_insert(i); }
            else if hits == 0 { if let Some(a) = open.take() { out.push(Run { x: r.x + a, n: i - a, ..r }) } }
            else { for (k, p) in pass[..n].iter().enumerate() {
                let i = i + k as u32;
                match (*p, open) { (true, None) => open = Some(i), (false, Some(a)) => { out.push(Run { x: r.x + a, n: i - a, ..r }); open = None } _ => {} }
            } }
            i += n as u32;
        }
        if let Some(a) = open { out.push(Run { x: r.x + a, n: r.n - a, ..r }) }
    } }

    /// AVX2 fast path for D16 LESS / LESS_OR_EQUAL depth runs.
    unsafe fn depth_run_d16_fast(&self, z: &[f64; 3], lim: (f32, f32), base: *mut u16, r: Run, le: bool, out: &mut Vec<Run>) { unsafe {
        use std::arch::x86_64::*;
        let (z0, dz) = (eval(z, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, z[0] as f32);
        let (vlo, vhi, vscale, vhalf) = (_mm256_set1_ps(lim.0.max(0.0)), _mm256_set1_ps(lim.1.min(1.0)), _mm256_set1_ps(65535.0), _mm256_set1_ps(0.5));
        let vstep = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let vdz = _mm256_set1_ps(dz);
        let vdz8 = _mm256_set1_ps(dz * 8.0);
        let mut vz = _mm256_fmadd_ps(vdz, vstep, _mm256_set1_ps(z0));
        let flip = _mm_set1_epi16(i16::MIN);
        let all1 = _mm_set1_epi16(-1);
        let write = self.depth_write;
        let mut open: Option<u32> = None;
        let mut i = 0u32;
        while i + 8 <= r.n {
            let vzc = _mm256_min_ps(_mm256_max_ps(vz, vlo), vhi);
            let k32 = _mm256_cvttps_epi32(_mm256_fmadd_ps(vzc, vscale, vhalf));
            let k16 = _mm_packus_epi32(_mm256_castsi256_si128(k32), _mm256_extracti128_si256::<1>(k32));
            let p = base.add(i as usize);
            let old = _mm_loadu_si128(p as *const __m128i);
            let (ks, os) = (_mm_xor_si128(k16, flip), _mm_xor_si128(old, flip));
            let cmp = if le { _mm_xor_si128(_mm_cmpgt_epi16(ks, os), all1) } else { _mm_cmpgt_epi16(os, ks) };
            let m = _mm_movemask_epi8(cmp) as u32;
            if m == 0xffff {
                if write { _mm_storeu_si128(p as *mut __m128i, k16); }
                open.get_or_insert(i);
            } else if m == 0 {
                if let Some(a) = open.take() { out.push(Run { x: r.x + a, n: i - a, ..r }); }
            } else {
                if write { _mm_storeu_si128(p as *mut __m128i, _mm_blendv_epi8(old, k16, cmp)); }
                for k in 0..8u32 {
                    match ((m >> (k * 2)) & 1 != 0, open) {
                        (true, None) => open = Some(i + k),
                        (false, Some(a)) => { out.push(Run { x: r.x + a, n: i + k - a, ..r }); open = None }
                        _ => {}
                    }
                }
            }
            vz = _mm256_add_ps(vz, vdz8);
            i += 8;
        }
        while i < r.n {
            let key = u16::of((z0 + dz * i as f32).max(lim.0).min(lim.1));
            let p = base.add(i as usize);
            let old = *p;
            let pass = if le { key <= old } else { key < old };
            if pass && write { *p = key; }
            match (pass, open) { (true, None) => open = Some(i), (false, Some(a)) => { out.push(Run { x: r.x + a, n: i - a, ..r }); open = None } _ => {} }
            i += 1;
        }
        if let Some(a) = open { out.push(Run { x: r.x + a, n: r.n - a, ..r }) }
    } }

    /// AVX2 fast path for D24 / D24S8 LESS / LESS_OR_EQUAL depth runs.
    unsafe fn depth_run_d24_fast(&self, z: &[f64; 3], lim: (f32, f32), base: *mut u32, r: Run, mask: u32, le: bool, out: &mut Vec<Run>) { unsafe {
        use std::arch::x86_64::*;
        let (z0, dz) = (eval(z, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, z[0] as f32);
        let (vlo, vhi, vscale, vhalf) = (_mm256_set1_ps(lim.0.max(0.0)), _mm256_set1_ps(lim.1.min(1.0)), _mm256_set1_ps(16_777_215.0), _mm256_set1_ps(0.5));
        let vstep = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let vdz = _mm256_set1_ps(dz);
        let vdz8 = _mm256_set1_ps(dz * 8.0);
        let mut vz = _mm256_fmadd_ps(vdz, vstep, _mm256_set1_ps(z0));
        let vmask = _mm256_set1_epi32(mask as i32);
        let all1 = _mm256_set1_epi32(-1);
        let write = self.depth_write;
        let mut open: Option<u32> = None;
        let mut i = 0u32;
        while i + 8 <= r.n {
            let vzc = _mm256_min_ps(_mm256_max_ps(vz, vlo), vhi);
            let keys = _mm256_cvttps_epi32(_mm256_fmadd_ps(vzc, vscale, vhalf));
            let p = base.add(i as usize);
            let old = _mm256_loadu_si256(p as *const __m256i);
            let old_d = _mm256_and_si256(old, vmask);
            let cmp = if le { _mm256_xor_si256(_mm256_cmpgt_epi32(keys, old_d), all1) } else { _mm256_cmpgt_epi32(old_d, keys) };
            let m = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
            if m == 0xff {
                if write { _mm256_storeu_si256(p as *mut __m256i, _mm256_or_si256(_mm256_andnot_si256(vmask, old), keys)); }
                open.get_or_insert(i);
            } else if m == 0 {
                if let Some(a) = open.take() { out.push(Run { x: r.x + a, n: i - a, ..r }); }
            } else {
                if write {
                    let nv = _mm256_or_si256(_mm256_andnot_si256(vmask, old), keys);
                    _mm256_storeu_si256(p as *mut __m256i, _mm256_blendv_epi8(old, nv, cmp));
                }
                for k in 0..8u32 {
                    match ((m >> k) & 1 != 0, open) {
                        (true, None) => open = Some(i + k),
                        (false, Some(a)) => { out.push(Run { x: r.x + a, n: i + k - a, ..r }); open = None }
                        _ => {}
                    }
                }
            }
            vz = _mm256_add_ps(vz, vdz8);
            i += 8;
        }
        while i < r.n {
            let key = u32::of((z0 + dz * i as f32).max(lim.0).min(lim.1));
            let p = base.add(i as usize);
            let old = *p;
            let pass = if le { key <= (old & mask) } else { key < (old & mask) };
            if pass && write { *p = old & !mask | key; }
            match (pass, open) { (true, None) => open = Some(i), (false, Some(a)) => { out.push(Run { x: r.x + a, n: i - a, ..r }); open = None } _ => {} }
            i += 1;
        }
        if let Some(a) = open { out.push(Run { x: r.x + a, n: r.n - a, ..r }) }
    } }

    /// AVX2 fast path for D32 LESS / LESS_OR_EQUAL depth runs.
    unsafe fn depth_run_d32_fast(&self, z: &[f64; 3], lim: (f32, f32), base: *mut f32, r: Run, le: bool, out: &mut Vec<Run>) { unsafe {
        use std::arch::x86_64::*;
        let (z0, dz) = (eval(z, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, z[0] as f32);
        let (vlo, vhi) = (_mm256_set1_ps(lim.0), _mm256_set1_ps(lim.1));
        let vstep = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let vdz = _mm256_set1_ps(dz);
        let vdz8 = _mm256_set1_ps(dz * 8.0);
        let mut vz = _mm256_fmadd_ps(vdz, vstep, _mm256_set1_ps(z0));
        let write = self.depth_write;
        let mut open: Option<u32> = None;
        let mut i = 0u32;
        while i + 8 <= r.n {
            let vzc = _mm256_min_ps(_mm256_max_ps(vz, vlo), vhi);
            let p = base.add(i as usize);
            let old = _mm256_loadu_ps(p);
            let cmp = if le { _mm256_cmp_ps::<_CMP_LE_OQ>(vzc, old) } else { _mm256_cmp_ps::<_CMP_LT_OQ>(vzc, old) };
            let m = _mm256_movemask_ps(cmp) as u32;
            if m == 0xff {
                if write { _mm256_storeu_ps(p, vzc); }
                open.get_or_insert(i);
            } else if m == 0 {
                if let Some(a) = open.take() { out.push(Run { x: r.x + a, n: i - a, ..r }); }
            } else {
                if write { _mm256_storeu_ps(p, _mm256_blendv_ps(old, vzc, cmp)); }
                for k in 0..8u32 {
                    match ((m >> k) & 1 != 0, open) {
                        (true, None) => open = Some(i + k),
                        (false, Some(a)) => { out.push(Run { x: r.x + a, n: i + k - a, ..r }); open = None }
                        _ => {}
                    }
                }
            }
            vz = _mm256_add_ps(vz, vdz8);
            i += 8;
        }
        while i < r.n {
            let key = (z0 + dz * i as f32).max(lim.0).min(lim.1);
            let p = base.add(i as usize);
            let old = *p;
            let pass = if le { key <= old } else { key < old };
            if pass && write { *p = key; }
            match (pass, open) { (true, None) => open = Some(i), (false, Some(a)) => { out.push(Run { x: r.x + a, n: i - a, ..r }); open = None } _ => {} }
            i += 1;
        }
        if let Some(a) = open { out.push(Run { x: r.x + a, n: r.n - a, ..r }) }
    } }

    /// Visible pixels of all triangles in primitive order. Unless `late`, depth and stencil are done here.
    unsafe fn raster(&self, tris: &[Tri], clip: [i64; 4], s: &Dynamic, ds: Option<&View>, late: bool) -> Vec<Run> { unsafe {
        #[inline(always)]
        fn div_euclid_fast(e: i64, d: i64, inv: f64) -> i64 {
            let mut q = (e as f64 * inv).floor() as i64;
            let mut r = e - q * d;
            while r < 0 { q -= 1; r += d; }
            while r >= d { q += 1; r -= d; }
            q
        }
        let mut runs = vec![];
        let lim = (s.viewport.min_depth.min(s.viewport.max_depth), s.viewport.max_depth.max(s.viewport.min_depth));
        let ds_active = ds.filter(|v| !late && (self.stencil_test && v.fmt.has_stencil() || self.depth_test && v.fmt.is_depth()));
        let fast_op = matches!(self.depth_op, vk::CompareOp::LESS | vk::CompareOp::LESS_OR_EQUAL);
        let le = self.depth_op == vk::CompareOp::LESS_OR_EQUAL;
        for (ti, tri) in tris.iter().enumerate() {
            let ry0 = tri.y0.max(clip[1]);
            let ry1 = tri.y1.min(clip[3]);
            if ry0 >= ry1 || tri.x1 <= clip[0] || tri.x0 >= clip[2] { continue }
            let mut e = [
                tri.edges[0].0 * 128 + tri.edges[0].1 * (ry0 * 256 + 128) + tri.edges[0].2,
                tri.edges[1].0 * 128 + tri.edges[1].1 * (ry0 * 256 + 128) + tri.edges[1].2,
                tri.edges[2].0 * 128 + tri.edges[2].1 * (ry0 * 256 + 128) + tri.edges[2].2,
            ];
            let db = [tri.edges[0].1 * 256, tri.edges[1].1 * 256, tri.edges[2].1 * 256];
            let d = [tri.edges[0].0.abs() * 256, tri.edges[1].0.abs() * 256, tri.edges[2].0.abs() * 256];
            let inv = [if d[0] != 0 { 1.0 / d[0] as f64 } else { 0.0 }, if d[1] != 0 { 1.0 / d[1] as f64 } else { 0.0 }, if d[2] != 0 { 1.0 / d[2] as f64 } else { 0.0 }];
            let a = [tri.edges[0].0, tri.edges[1].0, tri.edges[2].0];
            for y in ry0..ry1 {
                let (mut lo, mut hi) = (clip[0], clip[2] - 1);
                for k in 0..3 {
                    if a[k] > 0 { lo = lo.max(-div_euclid_fast(e[k], d[k], inv[k])) }
                    else if a[k] < 0 { hi = hi.min(div_euclid_fast(e[k], d[k], inv[k])) }
                    else if e[k] < 0 { hi = lo - 1 }
                    e[k] += db[k];
                }
                if lo > hi { continue }
                let r = Run { tri: ti as u32, x: lo as u32, y: y as u32, n: (hi - lo + 1) as u32 };
                let Some(v) = ds_active else { runs.push(r); continue };
                let at = v.pixel(0, r.x, r.y);
                if self.stencil_test && v.fmt.has_stencil() || v.fmt.size == 8 {
                    for i in 0..r.n {
                        let z = (eval(&tri.z, (r.x + i) as f64 + 0.5, r.y as f64 + 0.5) as f32).clamp(lim.0, lim.1);
                        if self.depth_stencil(s, v, at.add(i as usize * v.fmt.size), z, tri.front) { runs.push(Run { x: r.x + i, n: 1, ..r }) }
                    }
                    continue;
                }
                match v.fmt.kind {
                    format::Kind::D16 if fast_op => self.depth_run_d16_fast(&tri.z, lim, at as *mut u16, r, le, &mut runs),
                    format::Kind::D24 if fast_op => self.depth_run_d24_fast(&tri.z, lim, at as *mut u32, r, u32::MAX, le, &mut runs),
                    format::Kind::D24S8 if fast_op => self.depth_run_d24_fast(&tri.z, lim, at as *mut u32, r, 0xff_ffff, le, &mut runs),
                    format::Kind::D32 if fast_op => self.depth_run_d32_fast(&tri.z, lim, at as *mut f32, r, le, &mut runs),
                    format::Kind::D16 => self.depth_run(&tri.z, lim, at as *mut u16, r, 0, &mut runs),
                    format::Kind::D24 => self.depth_run(&tri.z, lim, at as *mut u32, r, u32::MAX, &mut runs),
                    format::Kind::D24S8 => self.depth_run(&tri.z, lim, at as *mut u32, r, 0xff_ffff, &mut runs),
                    _ => self.depth_run(&tri.z, lim, at as *mut f32, r, 0.0, &mut runs),
                }
            }
        }
        runs
    } }

    /// Keeps only the topmost triangle of every pixel. For opaque draws nothing else is visible.
    /// `owner` covers rows from `top` and holds FREE between calls.
    fn resolve(owner: &mut [u32], runs: &mut Vec<Run>, w: u32, top: u32) {
        use std::arch::x86_64::*;
        let (mut x0, mut x1, mut y0, mut y1, mut hidden) = (u32::MAX, 0, u32::MAX, 0, false);
        for r in runs.iter() {
            (x0, x1, y0, y1) = (x0.min(r.x), x1.max(r.x + r.n), y0.min(r.y), y1.max(r.y + 1));
            let at = ((r.y - top) * w + r.x) as usize;
            let n = r.n as usize;
            unsafe {
                let p = owner.as_mut_ptr().add(at);
                let vfree = _mm256_set1_epi32(FREE as i32);
                let vtri = _mm256_set1_epi32(r.tri as i32);
                let mut i = 0;
                let mut any_diff = _mm256_setzero_si256();
                while i + 8 <= n {
                    let cur = _mm256_loadu_si256(p.add(i) as *const __m256i);
                    any_diff = _mm256_or_si256(any_diff, _mm256_xor_si256(cur, vfree));
                    _mm256_storeu_si256(p.add(i) as *mut __m256i, vtri);
                    i += 8;
                }
                if _mm256_testz_si256(any_diff, any_diff) == 0 { hidden = true; }
                while i < n { let o = p.add(i); hidden |= *o != FREE; *o = r.tri; i += 1; }
            }
        }
        if hidden { runs.clear() }
        if y0 >= y1 || x0 >= x1 { return }
        let span = (x1 - x0) as usize;
        for y in y0..y1 {
            let row = &mut owner[((y - top) * w + x0) as usize..((y - top) * w + x1) as usize];
            if hidden {
                let mut a = 0;
                unsafe {
                    let ptr = row.as_ptr();
                    while a < span {
                        let t = *ptr.add(a);
                        let vt = _mm256_set1_epi32(t as i32);
                        let mut b = a + 1;
                        while b + 8 <= span {
                            let v = _mm256_loadu_si256(ptr.add(b) as *const __m256i);
                            let m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, vt))) as u32;
                            if m != 0xff { b += (!m).trailing_zeros() as usize; break }
                            b += 8;
                        }
                        if b + 8 > span { while b < span && *ptr.add(b) == t { b += 1 } }
                        if t != FREE { runs.push(Run { tri: t, x: x0 + a as u32, y, n: (b - a) as u32 }) }
                        a = b;
                    }
                }
            }
            unsafe {
                let vfree = _mm256_set1_epi32(FREE as i32);
                let p = row.as_mut_ptr();
                let mut i = 0;
                while i + 8 <= span { _mm256_storeu_si256(p.add(i) as *mut __m256i, vfree); i += 8; }
                while i < span { *p.add(i) = FREE; i += 1; }
            }
        }
    }

    unsafe fn shade(&self, ress: &[&Resources], t: &Targets, s: &Dynamic, verts: &Verts, slots: &[(u8, u8)], tris: &[Tri]) -> Result<(), String> { unsafe {
        let sc = s.scissor;
        // The viewport edge is the x/y clip plane; its height may be negative.
        let vp = s.viewport;
        let edge = |a: f32, len: f32| ((a.min(a + len) - 0.5).ceil() as i64, (a.max(a + len) - 0.5).ceil() as i64);
        let ((vx0, vx1), (vy0, vy1)) = (edge(vp.x, vp.width), edge(vp.y, vp.height));
        let clip = [
            (sc.offset.x as i64).max(vx0).max(0), (sc.offset.y as i64).max(vy0).max(0),
            (sc.offset.x as i64 + sc.extent.width as i64).min(vx1).min(t.w as i64), (sc.offset.y as i64 + sc.extent.height as i64).min(vy1).min(t.h as i64),
        ];
        if clip[0] >= clip[2] || clip[1] >= clip[3] { return Ok(()) }
        let late = !self.early && self.fs_late;
        if late { OUTPUT.sync() }
        let hide = self.has_fs && !late && tris.len() > 1 && self.blend.iter().all(|b| b.blend_enable == 0);
        let runs = {
            let _t = timer("raster");
            // Bands of rows are independent of each other, so big draws use several threads.
            let area: f64 = tris.iter().map(|t| ((t.p[1][0] - t.p[0][0]) * (t.p[2][1] - t.p[0][1]) - (t.p[2][0] - t.p[0][0]) * (t.p[1][1] - t.p[0][1])).abs() + 64.0).sum();
            let (top, rows) = tris.iter().fold((i64::MAX, i64::MIN), |(a, b), t| (a.min(t.y0), b.max(t.y1)));
            let (top, bottom) = (top.clamp(clip[1], clip[3]), rows.clamp(clip[1], clip[3]));
            if top >= bottom { return Ok(()) }
            let step = if area < 30_000.0 { bottom - top } else { ((bottom - top + BANDS - 1) / BANDS).max(8) };
            let me = Shared((self, t));
            let band = |(k, own): (usize, &mut [u32])| {
                let (me, t) = me.get();
                let y = top + k as i64 * step;
                let mut runs = me.raster(tris, [clip[0], y, clip[2], (y + step).min(bottom)], s, t.ds, late);
                if hide { Self::resolve(own, &mut runs, t.w, y as u32) }
                runs
            };
            let bands: Vec<Vec<Run>> = if !self.has_fs { (0..((bottom - top + step - 1) / step) as usize).into_par_iter().map(|k| band((k, &mut []))).collect() } else {
                let mut owner = self.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.resize((t.w * t.h) as usize, FREE);
                let own = &mut owner[top as usize * t.w as usize..bottom as usize * t.w as usize];
                own.par_chunks_mut(step as usize * t.w as usize).enumerate().map(band).collect()
            };
            let total_runs: usize = bands.iter().map(Vec::len).sum();
            let mut all = Vec::with_capacity(total_runs);
            for b in bands { all.extend(b) }
            all
        };
        if !self.has_fs || t.color.iter().all(|c| c.is_none()) && !late { return Ok(()) }
        let count = runs.iter().map(|r| r.n as usize).sum::<usize>();
        if count == 0 { return Ok(()) }

        self.fragments(runs, count, late, hide || tris.len() == 1, ress, t, s, verts, slots, tris)
    } }

    /// Shades covered pixels on the NPU and writes the results.
    #[allow(clippy::too_many_arguments)]
    unsafe fn fragments(&self, mut runs: Vec<Run>, mut count: usize, late: bool, distinct: bool, ress: &[&Resources], t: &Targets, s: &Dynamic, verts: &Verts, slots: &[(u8, u8)], tris: &[Tri]) -> Result<(), String> { unsafe {
        let lift = ress.len() > 1;
        let get_fs = |lanes: u32, r: &Resources, l: bool| -> Result<Arc<Compiled>, String> {
            self.fs.lock().unwrap_or_else(|e| e.into_inner()).as_mut().unwrap().sized_lifted(lanes, r, l)
        };
        let mut c = get_fs(bucket(count), ress[0], lift)?;
        if lift {
            // Verify no unlifted uniform/storage buffer input differs between draws in the batch.
            let conflict = c.inputs.iter().any(|i| if let Input::Buf { id, words, .. } = i {
                let r0 = ress[0].bufs.get(id);
                ress[1..].iter().any(|r| match (r0, r.bufs.get(id)) {
                    (Some(a), Some(b)) => a.words != b.words || (a.ptr != b.ptr && std::slice::from_raw_parts(a.ptr, *words as usize) != std::slice::from_raw_parts(b.ptr, *words as usize)),
                    _ => true,
                })
            } else { false });
            if conflict {
                for (di, res) in ress.iter().enumerate() {
                    let sub: Vec<Run> = runs.iter().copied().filter(|r| tris[r.tri as usize].draw as usize == di).collect();
                    let sub_n: usize = sub.iter().map(|r| r.n as usize).sum();
                    if sub_n > 0 { self.fragments(sub, sub_n, late, distinct, &[*res], t, s, verts, slots, tris)?; }
                }
                return Ok(());
            }
        }
        let res = ress[0];
        // Shaders that look at their neighbours run whole 2x2 quads, so runs become pairs of rows.
        let mut covered: Vec<bool> = vec![];
        if c.inputs.iter().any(|i| matches!(i, Input::Lane(LaneInput::Quad { .. }))) {
            let mut quads: Vec<Run> = vec![];
            let mut index = std::collections::HashMap::new();
            for r in &runs { for x in r.x..r.x + r.n {
                let q = *index.entry((r.tri, x / 2, r.y / 2)).or_insert_with(|| { for y in 0..2 { quads.push(Run { tri: r.tri, x: x & !1, y: (r.y & !1) + y, n: 2 }) } covered.extend([false; 4]); covered.len() - 4 });
                covered[q + (x & 1) as usize + 2 * (r.y & 1) as usize] = true;
            } }
            runs = quads;
            count = covered.len();
            c = get_fs(bucket(count), res, lift)?;
        }

        let covered = Arc::new(covered);
        let (mut next, mut start) = (0, 0); // first unfinished run and lane
        let mut recip: Vec<f32> = vec![];
        while start < count {
            // Full batches first, then the smallest program that holds the rest.
            if count - start < c.lanes { c = get_fs(bucket(count - start), res, lift)? }
            let mut batch: Vec<(usize, Run)> = vec![];
            let mut used = 0;
            while used < c.lanes && next < runs.len() {
                let r = &mut runs[next];
                let n = r.n.min((c.lanes - used) as u32);
                batch.push((used, Run { n, ..*r }));
                used += n as usize;
                if n == r.n { next += 1 } else { r.x += n; r.n -= n }
            }
            // Perspective: w at every lane, shared by all varyings (AVX2 8-wide).
            if recip.len() < used { recip.resize(used, 0.0) }
            let curved = |i: &Input| matches!(i, Input::Lane(LaneInput::Attr { loc, ty: Ty::F, .. } | LaneInput::AttrDeriv { loc, .. }) if !self.flat.contains(loc) && !self.linear.contains(loc));
            if c.inputs.iter().any(curved) {
                use std::arch::x86_64::*;
                let vone = _mm256_set1_ps(1.0);
                let vstep = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
                let recip_ptr = recip.as_mut_ptr();
                for (o, r) in &batch {
                    let p = &tris[r.tri as usize].one_over_w;
                    let (a, d) = (eval(p, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, p[0] as f32);
                    let n = r.n as usize;
                    let dst = recip_ptr.add(*o);
                    let mut i = 0;
                    if n >= 8 {
                        let vd = _mm256_set1_ps(d);
                        let vd8 = _mm256_set1_ps(d * 8.0);
                        let mut v = _mm256_fmadd_ps(vd, vstep, _mm256_set1_ps(a));
                        while i + 8 <= n {
                            _mm256_storeu_ps(dst.add(i), _mm256_div_ps(vone, v));
                            v = _mm256_add_ps(v, vd8);
                            i += 8;
                        }
                    }
                    while i < n { *dst.add(i) = 1.0 / (a + d * i as f32); i += 1; }
                }
            }
            let recip = &recip;
            // The power of two just above the derivatives of each location, per run.
            let mut scales: Vec<(u8, Vec<f32>)> = vec![];
            for i in &c.inputs { if let Input::Lane(LaneInput::AttrDeriv { loc, .. } | LaneInput::AttrScale { loc }) = i {
                if self.flat.contains(loc) || scales.iter().any(|s| s.0 == *loc) { continue }
                let linear = self.linear.contains(loc);
                scales.push((*loc, batch.iter().map(|(_, r)| {
                    let tri = &tris[r.tri as usize];
                    let (x, y) = (r.x as f64 + 0.5, r.y as f64 + 0.5);
                    let w = if linear { 1.0 } else { 1.0 / eval(&tri.one_over_w, x, y) };
                    let mut big = 0f64;
                    for (slot, _) in slots.iter().enumerate().filter(|(_, s)| s.0 == *loc) {
                        let n = plane(tri.v.map(|v| { let x = f32::from_bits(verts.get(v, slot)); if linear { x } else { x / verts.pos[v][3] } }), &tri.bary);
                        for a in 0..2 { big = big.max(if linear { n[a] } else { (n[a] - eval(&n, x, y) * w * tri.one_over_w[a]) * w }.abs()) }
                    }
                    if big > 0.0 && big.is_finite() { (big.log2().ceil() as i32).clamp(-14, 15) } else { 0 }
                }).map(|e| 2f32.powi(e)).collect()));
            } }
            let scale = |loc: u8| scales.iter().find(|s| s.0 == loc).map(|s| &s.1[..]);
            let read_uniform = |id: BufId, off: u32, di: usize| -> u32 {
                ress[di].bufs.get(&id).filter(|b| off < b.words).map_or(0, |b| b.ptr.add(off as usize).read_unaligned())
            };
            let lane = |_, k: LaneInput, buf: InBuf| {
                use std::arch::x86_64::*;
                match (k, buf) {
                    (LaneInput::Uniform { id, off, .. }, InBuf::F16(out)) => {
                        let vals: Vec<u16> = (0..ress.len()).map(|di| f32_to_half(f32::from_bits(read_uniform(id, off, di)))).collect();
                        for (o, r) in &batch { out[*o..o + r.n as usize].fill(vals[tris[r.tri as usize].draw as usize]) }
                    }
                    (LaneInput::Uniform { id, off, .. }, InBuf::U32(out)) => {
                        let vals: Vec<u32> = (0..ress.len()).map(|di| read_uniform(id, off, di)).collect();
                        for (o, r) in &batch { out[*o..o + r.n as usize].fill(vals[tris[r.tri as usize].draw as usize]) }
                    }
                    (LaneInput::Attr { loc, comp, .. } | LaneInput::AttrDeriv { loc, comp, .. }, InBuf::F16(out)) => {
                        let Some(slot) = slots.iter().position(|s| *s == (loc, comp)) else { out[..used].fill(0); return true };
                        let (flat, linear) = (self.flat.contains(&loc) || matches!(k, LaneInput::Attr { ty: Ty::I, .. }), self.linear.contains(&loc));
                        let deriv = if let LaneInput::AttrDeriv { axis, .. } = k { Some(axis as usize) } else { None };
                        if flat {
                            for (o, r) in &batch { out[*o..o + r.n as usize].fill(if deriv.is_some() { 0 } else { f32_to_half(f32::from_bits(verts.get(tris[r.tri as usize].provoking, slot))) }) }
                            return true;
                        }
                        let gradient = |tri: &Tri| plane(tri.v.map(|v| { let x = f32::from_bits(verts.get(v, slot)); if linear { x } else { x / verts.pos[v][3] } }), &tri.bary);
                        let table: Vec<[f64; 3]> = if tris.len() < batch.len() { tris.iter().map(gradient).collect() } else { vec![] };
                        let scale = if deriv.is_some() { scale(loc) } else { None };
                        let vstep = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
                        for (k, (o, r)) in batch.iter().enumerate() {
                            let tri = &tris[r.tri as usize];
                            let s = scale.map_or(1.0, |s| 1.0 / s[k]);
                            let pl = table.get(r.tri as usize).copied().unwrap_or_else(|| gradient(tri));
                            let (a, d) = (eval(&pl, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, pl[0] as f32);
                            let n = r.n as usize;
                            let dst = out.as_mut_ptr().add(*o);
                            let wp = recip.as_ptr().add(*o);
                            match (deriv, linear) {
                                (None, false) => {
                                    let mut i = 0;
                                    if n >= 8 {
                                        let vd = _mm256_set1_ps(d);
                                        let vd8 = _mm256_set1_ps(d * 8.0);
                                        let mut v = _mm256_fmadd_ps(vd, vstep, _mm256_set1_ps(a));
                                        while i + 8 <= n {
                                            let res = _mm256_mul_ps(v, _mm256_loadu_ps(wp.add(i)));
                                            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(res));
                                            v = _mm256_add_ps(v, vd8);
                                            i += 8;
                                        }
                                    }
                                    while i < n { *dst.add(i) = f32_to_half((a + d * i as f32) * *wp.add(i)); i += 1; }
                                }
                                (None, true) => {
                                    let mut i = 0;
                                    if n >= 8 {
                                        let vd = _mm256_set1_ps(d);
                                        let vd8 = _mm256_set1_ps(d * 8.0);
                                        let mut v = _mm256_fmadd_ps(vd, vstep, _mm256_set1_ps(a));
                                        while i + 8 <= n {
                                            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(v));
                                            v = _mm256_add_ps(v, vd8);
                                            i += 8;
                                        }
                                    }
                                    while i < n { *dst.add(i) = f32_to_half(a + d * i as f32); i += 1; }
                                }
                                (Some(x), false) => {
                                    let (dn, dw) = (pl[x] as f32 * s, tri.one_over_w[x] as f32 * s);
                                    let mut i = 0;
                                    if n >= 8 {
                                        let vd = _mm256_set1_ps(d);
                                        let vd8 = _mm256_set1_ps(d * 8.0);
                                        let vdn = _mm256_set1_ps(dn);
                                        let vdw = _mm256_set1_ps(dw);
                                        let mut v = _mm256_fmadd_ps(vd, vstep, _mm256_set1_ps(a));
                                        while i + 8 <= n {
                                            let vw = _mm256_loadu_ps(wp.add(i));
                                            let res = _mm256_mul_ps(_mm256_fnmadd_ps(_mm256_mul_ps(v, vw), vdw, vdn), vw);
                                            _mm_storeu_si128(dst.add(i) as *mut __m128i, _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(res));
                                            v = _mm256_add_ps(v, vd8);
                                            i += 8;
                                        }
                                    }
                                    while i < n { let w = *wp.add(i); *dst.add(i) = f32_to_half((dn - (a + d * i as f32) * w * dw) * w); i += 1; }
                                }
                                (Some(x), true) => out[*o..o + n].fill(f32_to_half(pl[x] as f32 * s)),
                            }
                        }
                    }
                    (LaneInput::Attr { loc, comp, .. }, InBuf::U32(out)) => {
                        let Some(slot) = slots.iter().position(|s| *s == (loc, comp)) else { out[..used].fill(0); return true };
                        for (o, r) in &batch { out[*o..o + r.n as usize].fill(verts.get(tris[r.tri as usize].provoking, slot)) }
                    }
                    (LaneInput::AttrScale { loc }, InBuf::F16(out)) => {
                        let s = scale(loc);
                        for (k, (o, r)) in batch.iter().enumerate() { out[*o..o + r.n as usize].fill(f32_to_half(s.map_or(1.0, |s| s[k]))) }
                    }
                    (LaneInput::FragCoord(c), InBuf::F16(out)) => for (o, r) in &batch {
                        let tri = &tris[r.tri as usize];
                        let n = r.n as usize;
                        match c {
                            0 => for i in 0..n { out[*o + i] = f32_to_half((r.x + i as u32) as f32 + 0.5) },
                            1 => out[*o..o + n].fill(f32_to_half(r.y as f32 + 0.5)),
                            2 => { let (a, d) = (eval(&tri.z, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, tri.z[0] as f32); for i in 0..n { out[*o + i] = f32_to_half(a + d * i as f32) } }
                            _ => { let (a, d) = (eval(&tri.one_over_w, r.x as f64 + 0.5, r.y as f64 + 0.5) as f32, tri.one_over_w[0] as f32); for i in 0..n { out[*o + i] = f32_to_half(a + d * i as f32) } }
                        }
                    },
                    (LaneInput::FrontFacing, InBuf::U32(out)) => for (o, r) in &batch { out[*o..o + r.n as usize].fill(tris[r.tri as usize].front as u32) },
                    (LaneInput::Quad { axis, high }, InBuf::U32(out)) => for (i, o) in out.iter_mut().enumerate() { let b = 1usize << axis; *o = if high { i | b } else { i & !b } as u32 },
                    (_, InBuf::F16(out)) => out[..used].fill(0),
                    (_, InBuf::U32(out)) => out[..used].fill(0),
                }
                true
            };
            // Start the next frame's vertex shader(s) ahead of this fragment shader so their NPU
            // work completes first and SUBMIT can immediately overlap the next frame's CPU raster.
            if !late && start + used >= count { let _ = crate::icd::prefetch_ahead(); }
            let run = c.start_raw(res, lane)?;
            let job = Job { c: c.clone(), batch, covered: covered.clone(), start, late, distinct, color: t.color.iter().zip(&self.blend).enumerate().filter_map(|(k, (v, b))| v.map(|v| (k as u8, *v, *b))).collect(), blend: s.blend };
            if late {
                let test = |r: &Run, i: u32, z: Option<f32>| self.test_late(s, t, &tris[r.tri as usize], r.x + i, r.y, z);
                c.finish_raw(run, |outs| job.write(outs, test))??;
            } else {
                OUTPUT.push(job.color.iter().map(|c| c.1.region()).collect(), move || {
                    if let Err(e) = job.c.finish_raw(run, |outs| job.write(outs, |_, _, _| true)).and_then(|r| r) { queue::fail(&e) }
                });
            }
            start += used;
        }
        Ok(())
    } }
    unsafe fn test_late(&self, s: &Dynamic, t: &Targets, tri: &Tri, x: u32, y: u32, z: Option<f32>) -> bool { unsafe {
        let Some(ds) = t.ds else { return true };
        let z = z.unwrap_or_else(|| eval(&tri.z, x as f64 + 0.5, y as f64 + 0.5) as f32).clamp(s.viewport.min_depth.min(s.viewport.max_depth), s.viewport.max_depth.max(s.viewport.min_depth));
        self.depth_stencil(s, ds, ds.pixel(0, x, y), z, tri.front)
    } }
}

/// A shaded batch waiting to be written to the framebuffer.
struct Job {
    c: Arc<Compiled>, batch: Vec<(usize, Run)>,
    /// Lanes of the whole draw that are real pixels rather than quad helpers (empty: all), and
    /// the first lane of this batch.
    covered: Arc<Vec<bool>>, start: usize, late: bool, /// No pixel appears twice.
    distinct: bool,
    color: Vec<(u8, View, vk::PipelineColorBlendAttachmentState)>, blend: [f32; 4],
}
unsafe impl Send for Job {}
impl Job {
    /// Blends and writes in primitive order. `test(run, pixel, depth)` is the late depth test.
    unsafe fn write(&self, outs: &[OutBuf], test: impl Fn(&Run, u32, Option<f32>) -> bool) -> Result<(), String> { unsafe {
        let _t = timer("output");
        let (c, batch, covered, late) = (&self.c, &self.batch, &self.covered, self.late);
        let find = |o: Out| c.outputs.iter().find(|x| x.0 == o).map(|x| &x.1);
        let depth = find(Out::FragDepth);
        let live = !matches!(c.live, Src::Const(x) if x != 0);
        let shaded = |l: usize| !(live && c.live.get_raw(outs, l) == 0 || !covered.is_empty() && !covered[self.start + l]);
        if late && self.color.len() > 1 { return Err("shaders that discard or write depth can only have one colour target".into()) }
        for (k, v, b) in &self.color {
            let src: [Option<&Src>; 4] = std::array::from_fn(|comp| find(Out::Loc { loc: *k, comp: comp as u8 }));
            if src[0].is_none() { continue }
            if !late && !live && covered.is_empty() && b.blend_enable == 0 && v.fmt.is_rgba8() && v.fmt.n == 4 && !v.fmt.srgb {
                // Common case: opaque 8-bit colour, converted directly from fp16 outputs with AVX2+F16C.
                #[derive(Clone, Copy)]
                enum Ch<'a> { F16(&'a [u16]), U32(&'a [u32]), Const(u32) }
                let shift: [u32; 4] = if v.fmt.bgra { [16, 8, 0, 24] } else { [0, 8, 16, 24] };
                let chs: [Ch; 4] = std::array::from_fn(|c| match src[c] {
                    Some(Src::Out(o)) if outs[*o].len() > 1 => match outs[*o] { OutBuf::F16(s) => Ch::F16(s), OutBuf::U32(s) => Ch::U32(s) },
                    Some(s) => {
                        let f = f32::from_bits(s.get_raw(outs, 0)).max(0.0).min(1.0);
                        Ch::Const(((f * 255.0 + 0.5).to_int_unchecked::<i32>() as u32) << shift[c])
                    }
                    None => Ch::Const(if c == 3 { 255u32 << shift[c] } else { 0 }),
                });
                let keep = (0..4).filter(|c| b.color_write_mask.as_raw() >> c & 1 == 0).fold(0u32, |k, c| k | 0xff << shift[c]);
                let view = Shared(*v);
                let row = |(o, r): &(usize, Run)| {
                    use std::arch::x86_64::*;
                    let n = r.n as usize;
                    let dst = view.get().pixel(0, r.x, r.y) as *mut u32;
                    let vzero = _mm256_setzero_ps();
                    let vone = _mm256_set1_ps(1.0);
                    let v255 = _mm256_set1_ps(255.0);
                    let vhalf = _mm256_set1_ps(0.5);
                    let vkeep = _mm256_set1_epi32(keep as i32);
                    let vnkeep = _mm256_set1_epi32(!keep as i32);
                    let mut i = 0;
                    while i + 8 <= n {
                        let mut acc = _mm256_setzero_si256();
                        for c in 0..4 {
                            let q = match chs[c] {
                                Ch::Const(k) => _mm256_set1_epi32(k as i32),
                                Ch::F16(s) => {
                                    let f = _mm256_cvtph_ps(_mm_loadu_si128(s.as_ptr().add(*o + i) as *const __m128i));
                                    let clamped = _mm256_min_ps(_mm256_max_ps(f, vzero), vone);
                                    let q = _mm256_cvttps_epi32(_mm256_fmadd_ps(clamped, v255, vhalf));
                                    match shift[c] { 0 => q, 8 => _mm256_slli_epi32::<8>(q), 16 => _mm256_slli_epi32::<16>(q), _ => _mm256_slli_epi32::<24>(q) }
                                }
                                Ch::U32(s) => {
                                    let f = _mm256_loadu_ps(s.as_ptr().add(*o + i) as *const f32);
                                    let clamped = _mm256_min_ps(_mm256_max_ps(f, vzero), vone);
                                    let q = _mm256_cvttps_epi32(_mm256_fmadd_ps(clamped, v255, vhalf));
                                    match shift[c] { 0 => q, 8 => _mm256_slli_epi32::<8>(q), 16 => _mm256_slli_epi32::<16>(q), _ => _mm256_slli_epi32::<24>(q) }
                                }
                            };
                            acc = _mm256_or_si256(acc, q);
                        }
                        if keep != 0 {
                            let old = _mm256_loadu_si256(dst.add(i) as *const __m256i);
                            acc = _mm256_or_si256(_mm256_and_si256(old, vkeep), _mm256_and_si256(acc, vnkeep));
                        }
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, acc);
                        i += 8;
                    }
                    while i < n {
                        let mut new = 0u32;
                        for c in 0..4 {
                            new |= match chs[c] {
                                Ch::Const(k) => k,
                                Ch::F16(s) => ((half_to_f32(s[*o + i]).max(0.0).min(1.0) * 255.0 + 0.5).to_int_unchecked::<i32>() as u32) << shift[c],
                                Ch::U32(s) => ((f32::from_bits(s[*o + i]).max(0.0).min(1.0) * 255.0 + 0.5).to_int_unchecked::<i32>() as u32) << shift[c],
                            };
                        }
                        let p = dst.add(i);
                        p.write_unaligned(if keep == 0 { new } else { p.read_unaligned() & keep | new & !keep });
                        i += 1;
                    }
                };
                if self.distinct && batch.len() > 256 { batch.par_chunks(batch.len().div_ceil(8)).for_each(|b| b.iter().for_each(row)) } else { batch.iter().for_each(row) }
                continue;
            }
            for (o, r) in batch { for i in 0..r.n {
                let l = *o + i as usize;
                if !shaded(l) || late && !test(r, i, depth.map(|d| f32::from_bits(d.get_raw(outs, l)))) { continue }
                let src: [u32; 4] = std::array::from_fn(|c| src[c].map_or(if c == 3 { 1f32.to_bits() } else { 0 }, |s| s.get_raw(outs, l)));
                output(v, v.pixel(0, r.x + i, r.y), src, b, &self.blend);
            } }
        }
        if late && self.color.is_empty() { for (o, r) in batch { for i in 0..r.n {
            let l = *o + i as usize;
            if shaded(l) { test(r, i, depth.map(|d| f32::from_bits(d.get_raw(outs, l)))); }
        } } }
        Ok(())
    } }
}

unsafe fn output(v: &View, p: *mut u8, src: [u32; 4], b: &vk::PipelineColorBlendAttachmentState, k: &[f32; 4]) { unsafe {
    let full = b.color_write_mask.as_raw() & 15 == 15;
    if v.fmt.is_int() || (full && b.blend_enable == 0 && !v.fmt.srgb) {
        let mut c = src;
        if !full { let old = v.fmt.read(p); for i in 0..4 { if b.color_write_mask.as_raw() >> i & 1 == 0 { c[i] = old[i] } } }
        return v.fmt.write(p, c);
    }
    let raw = v.fmt.read(p).map(f32::from_bits);
    let mut out = src.map(f32::from_bits);
    if b.blend_enable != 0 {
        let (s, mut d) = (out, raw);
        if v.fmt.srgb { for c in &mut d[..3] { *c = from_srgb(*c) } }
        use vk::BlendFactor as F;
        let f = |f: F, i: usize| match f {
            F::ZERO => 0.0, F::ONE => 1.0, F::SRC_COLOR => s[i], F::ONE_MINUS_SRC_COLOR => 1.0 - s[i], F::DST_COLOR => d[i], F::ONE_MINUS_DST_COLOR => 1.0 - d[i],
            F::SRC_ALPHA => s[3], F::ONE_MINUS_SRC_ALPHA => 1.0 - s[3], F::DST_ALPHA => d[3], F::ONE_MINUS_DST_ALPHA => 1.0 - d[3],
            F::CONSTANT_COLOR => k[i], F::ONE_MINUS_CONSTANT_COLOR => 1.0 - k[i], F::CONSTANT_ALPHA => k[3], F::ONE_MINUS_CONSTANT_ALPHA => 1.0 - k[3],
            F::SRC_ALPHA_SATURATE => if i == 3 { 1.0 } else { s[3].min(1.0 - d[3]) }, _ => 1.0,
        };
        for i in 0..4 {
            let (sf, df, op) = if i < 3 { (b.src_color_blend_factor, b.dst_color_blend_factor, b.color_blend_op) } else { (b.src_alpha_blend_factor, b.dst_alpha_blend_factor, b.alpha_blend_op) };
            let (x, y) = (s[i] * f(sf, i), d[i] * f(df, i));
            out[i] = match op { vk::BlendOp::SUBTRACT => x - y, vk::BlendOp::REVERSE_SUBTRACT => y - x, vk::BlendOp::MIN => s[i].min(d[i]), vk::BlendOp::MAX => s[i].max(d[i]), _ => x + y };
        }
    }
    if v.fmt.srgb { for c in &mut out[..3] { *c = to_srgb(c.clamp(0.0, 1.0)) } }
    for i in 0..4 { if b.color_write_mask.as_raw() >> i & 1 == 0 { out[i] = raw[i] } }
    v.fmt.write(p, out.map(f32::to_bits));
} }
