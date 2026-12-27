//! Pixel and vertex formats: conversion to and from four 32-bit channels.
use ash::vk::Format as F;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Unorm, Snorm, Uint, Sint, Float, R5G6B5, B5G6R5, R4G4B4A4, B4G4R4A4, R5G5B5A1, B5G5R5A1, A1R5G5B5, A2B10G10R10, D16, D24, D24S8, D32, D32S8, S8 }
/// `bits` per channel and `n` channels apply to the array-like kinds only.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Fmt { pub kind: Kind, pub bits: u8, pub n: u8, pub bgra: bool, pub srgb: bool, pub size: usize }

pub fn info(f: F) -> Option<Fmt> {
    use Kind::*;
    let a = |kind, bits: u8, n: u8| Fmt { kind, bits, n, bgra: false, srgb: false, size: bits as usize / 8 * n as usize };
    let p = |kind, size| Fmt { kind, bits: 0, n: 4, bgra: false, srgb: false, size };
    Some(match f {
        F::R8_UNORM => a(Unorm, 8, 1), F::R8G8_UNORM => a(Unorm, 8, 2), F::R8G8B8_UNORM => a(Unorm, 8, 3),
        F::R8G8B8A8_UNORM | F::A8B8G8R8_UNORM_PACK32 => a(Unorm, 8, 4),
        F::R8G8B8A8_SRGB | F::A8B8G8R8_SRGB_PACK32 => Fmt { srgb: true, ..a(Unorm, 8, 4) },
        F::B8G8R8A8_UNORM => Fmt { bgra: true, ..a(Unorm, 8, 4) },
        F::B8G8R8A8_SRGB => Fmt { bgra: true, srgb: true, ..a(Unorm, 8, 4) },
        F::R8_SNORM => a(Snorm, 8, 1), F::R8G8_SNORM => a(Snorm, 8, 2), F::R8G8B8_SNORM => a(Snorm, 8, 3), F::R8G8B8A8_SNORM | F::A8B8G8R8_SNORM_PACK32 => a(Snorm, 8, 4),
        F::R8_UINT => a(Uint, 8, 1), F::R8G8_UINT => a(Uint, 8, 2), F::R8G8B8_UINT => a(Uint, 8, 3), F::R8G8B8A8_UINT | F::A8B8G8R8_UINT_PACK32 => a(Uint, 8, 4),
        F::R8_SINT => a(Sint, 8, 1), F::R8G8_SINT => a(Sint, 8, 2), F::R8G8B8_SINT => a(Sint, 8, 3), F::R8G8B8A8_SINT | F::A8B8G8R8_SINT_PACK32 => a(Sint, 8, 4),
        F::R16_UNORM => a(Unorm, 16, 1), F::R16G16_UNORM => a(Unorm, 16, 2), F::R16G16B16_UNORM => a(Unorm, 16, 3), F::R16G16B16A16_UNORM => a(Unorm, 16, 4),
        F::R16_SNORM => a(Snorm, 16, 1), F::R16G16_SNORM => a(Snorm, 16, 2), F::R16G16B16_SNORM => a(Snorm, 16, 3), F::R16G16B16A16_SNORM => a(Snorm, 16, 4),
        F::R16_UINT => a(Uint, 16, 1), F::R16G16_UINT => a(Uint, 16, 2), F::R16G16B16_UINT => a(Uint, 16, 3), F::R16G16B16A16_UINT => a(Uint, 16, 4),
        F::R16_SINT => a(Sint, 16, 1), F::R16G16_SINT => a(Sint, 16, 2), F::R16G16B16_SINT => a(Sint, 16, 3), F::R16G16B16A16_SINT => a(Sint, 16, 4),
        F::R16_SFLOAT => a(Float, 16, 1), F::R16G16_SFLOAT => a(Float, 16, 2), F::R16G16B16_SFLOAT => a(Float, 16, 3), F::R16G16B16A16_SFLOAT => a(Float, 16, 4),
        F::R32_UINT => a(Uint, 32, 1), F::R32G32_UINT => a(Uint, 32, 2), F::R32G32B32_UINT => a(Uint, 32, 3), F::R32G32B32A32_UINT => a(Uint, 32, 4),
        F::R32_SINT => a(Sint, 32, 1), F::R32G32_SINT => a(Sint, 32, 2), F::R32G32B32_SINT => a(Sint, 32, 3), F::R32G32B32A32_SINT => a(Sint, 32, 4),
        F::R32_SFLOAT => a(Float, 32, 1), F::R32G32_SFLOAT => a(Float, 32, 2), F::R32G32B32_SFLOAT => a(Float, 32, 3), F::R32G32B32A32_SFLOAT => a(Float, 32, 4),
        F::R5G6B5_UNORM_PACK16 => p(R5G6B5, 2), F::B5G6R5_UNORM_PACK16 => p(B5G6R5, 2),
        F::R4G4B4A4_UNORM_PACK16 => p(R4G4B4A4, 2), F::B4G4R4A4_UNORM_PACK16 => p(B4G4R4A4, 2),
        F::R5G5B5A1_UNORM_PACK16 => p(R5G5B5A1, 2), F::B5G5R5A1_UNORM_PACK16 => p(B5G5R5A1, 2), F::A1R5G5B5_UNORM_PACK16 => p(A1R5G5B5, 2),
        F::A2B10G10R10_UNORM_PACK32 => p(A2B10G10R10, 4),
        F::D16_UNORM => p(D16, 2), F::X8_D24_UNORM_PACK32 => p(D24, 4), F::D24_UNORM_S8_UINT => p(D24S8, 4), F::D32_SFLOAT => p(D32, 4), F::D32_SFLOAT_S8_UINT => p(D32S8, 8), F::S8_UINT => p(S8, 1),
        _ => return None,
    })
}

#[inline(always)]
pub fn half_to_f32(h: u16) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe { use std::arch::x86_64::*; _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
    #[cfg(not(target_arch = "x86_64"))]
    crate::simd::wide(h)
}
#[inline(always)]
pub fn f32_to_half(f: f32) -> u16 {
    #[cfg(not(target_arch = "x86_64"))]
    return crate::simd::narrow(f);
    #[cfg(target_arch = "x86_64")]
    unsafe { use std::arch::x86_64::*; _mm_cvtsi128_si32(_mm_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm_set_ss(f))) as u16 }
}

impl Fmt {
    pub fn is_int(&self) -> bool { matches!(self.kind, Kind::Uint | Kind::Sint) }
    pub fn is_depth(&self) -> bool { matches!(self.kind, Kind::D16 | Kind::D24 | Kind::D24S8 | Kind::D32 | Kind::D32S8) }
    pub fn has_stencil(&self) -> bool { matches!(self.kind, Kind::S8 | Kind::D24S8 | Kind::D32S8) }
    pub fn is_ds(&self) -> bool { self.is_depth() || self.has_stencil() }
    /// Eight-bit normalised colour, which shaders read as packed words.
    pub fn is_rgba8(&self) -> bool { self.kind == Kind::Unorm && self.bits == 8 }

    /// Float bits for normalised and float formats, raw integers otherwise. sRGB is not decoded.
    pub unsafe fn read(&self, p: *const u8) -> [u32; 4] { unsafe {
        let one = if self.is_int() { 1 } else { 1f32.to_bits() };
        let mut c = [0, 0, 0, one];
        let u16v = || (p as *const u16).read_unaligned() as u32;
        let u32v = || (p as *const u32).read_unaligned();
        let un = |v: u32, bits: u32| (v as f32 / ((1u32 << bits) - 1) as f32).to_bits();
        let at = |v: u32, s: u32, b: u32| un(v >> s & ((1 << b) - 1), b);
        match self.kind {
            Kind::R5G6B5 => { let v = u16v(); c = [at(v, 11, 5), at(v, 5, 6), at(v, 0, 5), one] }
            Kind::B5G6R5 => { let v = u16v(); c = [at(v, 0, 5), at(v, 5, 6), at(v, 11, 5), one] }
            Kind::R4G4B4A4 => { let v = u16v(); c = [at(v, 12, 4), at(v, 8, 4), at(v, 4, 4), at(v, 0, 4)] }
            Kind::B4G4R4A4 => { let v = u16v(); c = [at(v, 4, 4), at(v, 8, 4), at(v, 12, 4), at(v, 0, 4)] }
            Kind::R5G5B5A1 => { let v = u16v(); c = [at(v, 11, 5), at(v, 6, 5), at(v, 1, 5), at(v, 0, 1)] }
            Kind::B5G5R5A1 => { let v = u16v(); c = [at(v, 1, 5), at(v, 6, 5), at(v, 11, 5), at(v, 0, 1)] }
            Kind::A1R5G5B5 => { let v = u16v(); c = [at(v, 10, 5), at(v, 5, 5), at(v, 0, 5), at(v, 15, 1)] }
            Kind::A2B10G10R10 => { let v = u32v(); c = [at(v, 0, 10), at(v, 10, 10), at(v, 20, 10), at(v, 30, 2)] }
            Kind::S8 => c = [*p as u32, 0, 0, 1],
            _ if self.is_ds() => c[0] = self.depth(p).to_bits(),
            _ => for k in 0..self.n as usize {
                let q = p.add(k * self.bits as usize / 8);
                let v = match self.bits { 8 => *q as u32, 16 => (q as *const u16).read_unaligned() as u32, _ => (q as *const u32).read_unaligned() };
                let signed = match self.bits { 8 => v as i8 as i32, 16 => v as i16 as i32, _ => v as i32 };
                c[k] = match self.kind {
                    Kind::Unorm => un(v, self.bits as u32),
                    Kind::Snorm => (signed as f32 / ((1u32 << (self.bits - 1)) - 1) as f32).max(-1.0).to_bits(),
                    Kind::Sint => signed as u32,
                    Kind::Float if self.bits == 16 => half_to_f32(v as u16).to_bits(),
                    _ => v,
                };
            },
        }
        if self.bgra { c.swap(0, 2) }
        c
    } }
    pub unsafe fn write(&self, p: *mut u8, mut c: [u32; 4]) { unsafe {
        if self.bgra { c.swap(0, 2) }
        let un = |v: u32, bits: u32| (f32::from_bits(v).clamp(0.0, 1.0) * ((1u32 << bits) - 1) as f32 + 0.5) as u32;
        let w16 = |v: u32| (p as *mut u16).write_unaligned(v as u16);
        match self.kind {
            Kind::R5G6B5 => w16(un(c[0], 5) << 11 | un(c[1], 6) << 5 | un(c[2], 5)),
            Kind::B5G6R5 => w16(un(c[2], 5) << 11 | un(c[1], 6) << 5 | un(c[0], 5)),
            Kind::R4G4B4A4 => w16(un(c[0], 4) << 12 | un(c[1], 4) << 8 | un(c[2], 4) << 4 | un(c[3], 4)),
            Kind::B4G4R4A4 => w16(un(c[2], 4) << 12 | un(c[1], 4) << 8 | un(c[0], 4) << 4 | un(c[3], 4)),
            Kind::R5G5B5A1 => w16(un(c[0], 5) << 11 | un(c[1], 5) << 6 | un(c[2], 5) << 1 | un(c[3], 1)),
            Kind::B5G5R5A1 => w16(un(c[2], 5) << 11 | un(c[1], 5) << 6 | un(c[0], 5) << 1 | un(c[3], 1)),
            Kind::A1R5G5B5 => w16(un(c[0], 5) << 10 | un(c[1], 5) << 5 | un(c[2], 5) | un(c[3], 1) << 15),
            Kind::A2B10G10R10 => (p as *mut u32).write_unaligned(un(c[0], 10) | un(c[1], 10) << 10 | un(c[2], 10) << 20 | un(c[3], 2) << 30),
            _ if self.is_ds() => self.set_depth(p, f32::from_bits(c[0])),
            _ => for k in 0..self.n as usize {
                let q = p.add(k * self.bits as usize / 8);
                let v = match self.kind {
                    Kind::Unorm => un(c[k], self.bits as u32),
                    Kind::Snorm => (f32::from_bits(c[k]).clamp(-1.0, 1.0) * ((1u32 << (self.bits - 1)) - 1) as f32).round() as i32 as u32,
                    Kind::Float if self.bits == 16 => f32_to_half(f32::from_bits(c[k])) as u32,
                    _ => c[k],
                };
                match self.bits { 8 => *q = v as u8, 16 => (q as *mut u16).write_unaligned(v as u16), _ => (q as *mut u32).write_unaligned(v) }
            },
        }
    } }
    pub unsafe fn depth(&self, p: *const u8) -> f32 { unsafe {
        match self.kind {
            Kind::D16 => (p as *const u16).read_unaligned() as f32 / 65535.0,
            Kind::D24 | Kind::D24S8 => ((p as *const u32).read_unaligned() & 0xff_ffff) as f32 / 16_777_215.0,
            Kind::D32 | Kind::D32S8 => (p as *const f32).read_unaligned(),
            _ => 0.0,
        }
    } }
    pub unsafe fn set_depth(&self, p: *mut u8, d: f32) { unsafe {
        match self.kind {
            Kind::D16 => (p as *mut u16).write_unaligned((d.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16),
            Kind::D24 | Kind::D24S8 => { let q = p as *mut u32; q.write_unaligned(q.read_unaligned() & 0xff00_0000 | (d.clamp(0.0, 1.0) as f64 * 16_777_215.0 + 0.5) as u32) }
            Kind::D32 | Kind::D32S8 => (p as *mut f32).write_unaligned(d),
            _ => {}
        }
    } }
    fn stencil_at(&self) -> usize { match self.kind { Kind::D24S8 => 3, Kind::D32S8 => 4, _ => 0 } }
    pub unsafe fn stencil(&self, p: *const u8) -> u8 { if self.has_stencil() { unsafe { *p.add(self.stencil_at()) } } else { 0 } }
    pub unsafe fn set_stencil(&self, p: *mut u8, s: u8) { if self.has_stencil() { unsafe { *p.add(self.stencil_at()) = s } } }
}
