//! The x86 vector operations the CPU side is written with. Elsewhere (Arm) they are plain loops
//! under the same names, which the compiler turns into that machine's own vector instructions.
#[cfg(target_arch = "x86_64")]
pub use std::arch::x86_64::*;
#[cfg(not(target_arch = "x86_64"))]
pub use portable::*;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
compile_error!("build with -Ctarget-cpu=x86-64-v3, as .cargo/config.toml does");

/// fp16 to float. (On x86 the tests compare these two with the hardware.)
#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
pub fn wide(h: u16) -> f32 {
    let (sign, x) = ((h as u32 & 0x8000) << 16, (h as u32 & 0x7fff) << 13);
    // Rebias the exponent; subnormals are normalised by the subtraction, infinity and NaN get the rest.
    let v = if x >= 0x0f80_0000 { x + 0x7000_0000 } else if x >= 0x0080_0000 { x + 0x3800_0000 } else { (f32::from_bits(x + 0x3880_0000) - f32::from_bits(0x3880_0000)).to_bits() };
    f32::from_bits(v | sign)
}
/// Float to fp16, rounding to nearest even.
#[inline(always)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
pub fn narrow(f: f32) -> u16 {
    let (sign, x) = ((f.to_bits() >> 16 & 0x8000) as u16, f.to_bits() & 0x7fff_ffff);
    let v = if x > 0x7f80_0000 { 0x7e00 | (x >> 13 & 0x3ff) } else if x >= 0x4780_0000 { 0x7c00 }
        // Adding 0.5 lines the bits of a subnormal up, and rounds them.
        else if x < 0x3880_0000 { (f32::from_bits(x) + 0.5).to_bits() - 0x3f00_0000 }
        else { let r = x - 0x3800_0000; (r + 0xfff + (r >> 13 & 1)) >> 13 };
    v as u16 | sign
}

#[allow(dead_code, non_camel_case_types, non_upper_case_globals, clippy::missing_safety_doc)]
#[cfg_attr(target_arch = "x86_64", cfg(test))]
mod portable {
    use std::array::from_fn;
    #[derive(Clone, Copy)] #[repr(transparent)] pub struct __m128i([u16; 8]);
    #[derive(Clone, Copy)] #[repr(transparent)] pub struct __m256i([u32; 8]);
    #[derive(Clone, Copy)] #[repr(transparent)] pub struct __m256([f32; 8]);
    pub const _MM_FROUND_TO_NEAREST_INT: i32 = 0;
    pub const _CMP_LT_OQ: i32 = 17;
    pub const _CMP_LE_OQ: i32 = 18;
    const fn ones(b: bool) -> u32 { if b { !0 } else { 0 } }
    macro_rules! ops { ($($name:ident($($a:ident: $t:ty),*) -> $r:ty { $e:expr })*) => { $(#[inline(always)] pub unsafe fn $name($($a: $t),*) -> $r { #[allow(unused_unsafe)] unsafe { $e } })* } }
    ops! {
        _mm256_loadu_ps(p: *const f32) -> __m256 { __m256((p as *const [f32; 8]).read_unaligned()) }
        _mm256_loadu_si256(p: *const __m256i) -> __m256i { p.read_unaligned() }
        _mm_loadu_si128(p: *const __m128i) -> __m128i { p.read_unaligned() }
        _mm256_storeu_ps(p: *mut f32, v: __m256) -> () { (p as *mut [f32; 8]).write_unaligned(v.0) }
        _mm256_storeu_si256(p: *mut __m256i, v: __m256i) -> () { p.write_unaligned(v) }
        _mm_storeu_si128(p: *mut __m128i, v: __m128i) -> () { p.write_unaligned(v) }
        _mm256_set1_ps(x: f32) -> __m256 { __m256([x; 8]) }
        _mm256_set1_epi32(x: i32) -> __m256i { __m256i([x as u32; 8]) }
        _mm256_set1_epi16(x: i16) -> __m256i { __m256i([x as u16 as u32 * 0x1_0001; 8]) }
        _mm_set1_epi16(x: i16) -> __m128i { __m128i([x as u16; 8]) }
        _mm256_setzero_ps() -> __m256 { __m256([0.0; 8]) }
        _mm256_setzero_si256() -> __m256i { __m256i([0; 8]) }
        _mm256_setr_ps(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, g: f32, h: f32) -> __m256 { __m256([a, b, c, d, e, f, g, h]) }
        _mm256_add_ps(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| a.0[i] + b.0[i])) }
        _mm256_mul_ps(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| a.0[i] * b.0[i])) }
        _mm256_div_ps(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| a.0[i] / b.0[i])) }
        _mm256_fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 { __m256(from_fn(|i| a.0[i].mul_add(b.0[i], c.0[i]))) }
        _mm256_fnmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 { __m256(from_fn(|i| (-a.0[i]).mul_add(b.0[i], c.0[i]))) }
        _mm256_min_ps(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| if a.0[i] < b.0[i] { a.0[i] } else { b.0[i] })) }
        _mm256_max_ps(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| if a.0[i] > b.0[i] { a.0[i] } else { b.0[i] })) }
        _mm256_cvttps_epi32(a: __m256) -> __m256i { __m256i(from_fn(|i| a.0[i] as i32 as u32)) }
        _mm256_castsi256_ps(a: __m256i) -> __m256 { __m256(from_fn(|i| f32::from_bits(a.0[i]))) }
        _mm256_and_si256(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| a.0[i] & b.0[i])) }
        _mm256_andnot_si256(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| !a.0[i] & b.0[i])) }
        _mm256_or_si256(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| a.0[i] | b.0[i])) }
        _mm256_xor_si256(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| a.0[i] ^ b.0[i])) }
        _mm256_cmpeq_epi32(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| ones(a.0[i] == b.0[i]))) }
        _mm256_cmpgt_epi32(a: __m256i, b: __m256i) -> __m256i { __m256i(from_fn(|i| ones(a.0[i] as i32 > b.0[i] as i32))) }
        _mm256_testz_si256(a: __m256i, b: __m256i) -> i32 { (0..8).all(|i| a.0[i] & b.0[i] == 0) as i32 }
        _mm256_movemask_ps(a: __m256) -> i32 { (0..8).fold(0, |m, i| m | (a.0[i].to_bits() >> 31 << i) as i32) }
        _mm_xor_si128(a: __m128i, b: __m128i) -> __m128i { __m128i(from_fn(|i| a.0[i] ^ b.0[i])) }
        _mm_cmpgt_epi16(a: __m128i, b: __m128i) -> __m128i { __m128i(from_fn(|i| ones(a.0[i] as i16 > b.0[i] as i16) as u16)) }
        _mm_movemask_epi8(a: __m128i) -> i32 { (0..8).fold(0, |m, i| m | ((a.0[i] as i32 >> 7 & 1) | (a.0[i] as i32 >> 15 & 1) << 1) << (2 * i)) }
        // The masks given to the blends are whole elements.
        _mm_blendv_epi8(a: __m128i, b: __m128i, m: __m128i) -> __m128i { __m128i(from_fn(|i| a.0[i] & !m.0[i] | b.0[i] & m.0[i])) }
        _mm256_blendv_epi8(a: __m256i, b: __m256i, m: __m256i) -> __m256i { __m256i(from_fn(|i| a.0[i] & !m.0[i] | b.0[i] & m.0[i])) }
        _mm256_blendv_ps(a: __m256, b: __m256, m: __m256) -> __m256 { __m256(from_fn(|i| if m.0[i].to_bits() >> 31 != 0 { b.0[i] } else { a.0[i] })) }
        _mm256_castsi256_si128(a: __m256i) -> __m128i { __m128i(from_fn(|i| (a.0[i / 2] >> (i % 2 * 16)) as u16)) }
        _mm_packus_epi32(a: __m128i, b: __m128i) -> __m128i { __m128i(from_fn(|i| { let (v, i) = if i < 4 { (a, i) } else { (b, i - 4) }; ((v.0[2 * i] as u32 | (v.0[2 * i + 1] as u32) << 16) as i32).clamp(0, 65535) as u16 })) }
        _mm256_cvtph_ps(a: __m128i) -> __m256 { __m256(from_fn(|i| super::wide(a.0[i]))) }
    }
    #[inline(always)] pub unsafe fn _mm256_cvtps_ph<const R: i32>(a: __m256) -> __m128i { __m128i(from_fn(|i| super::narrow(a.0[i]))) }
    #[inline(always)] pub unsafe fn _mm256_extracti128_si256<const H: i32>(a: __m256i) -> __m128i { __m128i(from_fn(|i| (a.0[H as usize * 4 + i / 2] >> (i % 2 * 16)) as u16)) }
    #[inline(always)] pub unsafe fn _mm256_slli_epi32<const S: u32>(a: __m256i) -> __m256i { __m256i(from_fn(|i| a.0[i] << S)) }
    #[inline(always)] pub unsafe fn _mm256_cmp_ps<const C: i32>(a: __m256, b: __m256) -> __m256 { __m256(from_fn(|i| f32::from_bits(ones(if C == _CMP_LT_OQ { a.0[i] < b.0[i] } else { a.0[i] <= b.0[i] })))) }

    /// Every operation against the real one.
    #[cfg(all(test, target_arch = "x86_64"))]
    mod tests {
        use std::arch::x86_64 as x;
        use std::mem::transmute;
        const A: [f32; 8] = [0.0, -1.5, 3.25, 1e-7, 70000.0, 0.333_333_34, -0.0, 255.49];
        const B: [f32; 8] = [1.0, -1.5, 2.0, 6.0e-5, -3.0, 0.5, 0.0, 1e9];
        const I: [u32; 8] = [0, 1, !0, 0x8000_0000, 0x7fff_ffff, 65535, 65536, 0x1234_8765];
        const J: [u32; 8] = [0, 2, !0, 0, 0x7fff_fffe, 65535, 7, 0x8234_8765];
        macro_rules! same { ($t:ty, $($name:ident $(<$c:literal>)? ($($a:expr),*);)*) => { $(unsafe {
            let (a, b): ($t, $t) = (transmute(x::$name$(::<$c>)?($(transmute($a)),*)), transmute(super::$name$(::<$c>)?($(transmute($a)),*)));
            assert_eq!(a, b, stringify!($name));
        })* } }
        #[test]
        fn match_the_hardware() {
            same!([u32; 8], _mm256_add_ps(A, B); _mm256_mul_ps(A, B); _mm256_div_ps(B, A); _mm256_fmadd_ps(A, B, A); _mm256_fnmadd_ps(A, B, A); _mm256_min_ps(A, B); _mm256_max_ps(A, B);
                _mm256_cvttps_epi32(A); _mm256_and_si256(I, J); _mm256_andnot_si256(I, J); _mm256_or_si256(I, J); _mm256_xor_si256(I, J); _mm256_cmpeq_epi32(I, J); _mm256_cmpgt_epi32(I, J);
                _mm256_set1_epi16(-2i16); _mm256_slli_epi32<8>(I); _mm256_cmp_ps<17>(A, B); _mm256_cmp_ps<18>(A, B););
            same!(i32, _mm256_testz_si256(I, J); _mm256_testz_si256(I, [0u32; 8]); _mm256_movemask_ps(A); _mm_movemask_epi8([0xffffu16, 0, 0, 0xffff, 0xffff, 0, 0x8000, 0x0080]););
            let (p, q) = ([0u16, 1, 0xffff, 0x8000, 0x7fff, 300, 0, 0], [1u16, 1, 0, 0x7fff, 0x8000, 300, 9, 0xffff]);
            let m = [0xffffu16, 0, 0xffff, 0, 0, 0, 0xffff, 0xffff];
            same!([u16; 8], _mm_xor_si128(p, q); _mm_cmpgt_epi16(p, q); _mm_blendv_epi8(p, q, m); _mm_packus_epi32(p, q); _mm256_castsi256_si128(I); _mm256_extracti128_si256<1>(I););
            same!([u32; 8], _mm256_blendv_epi8(I, J, [!0u32, 0, 0, !0, 0, !0, !0, 0]); _mm256_blendv_ps(A, B, [!0u32, 0, 0, !0, 0, !0, !0, 0]););
        }
        #[test]
        fn halves() { unsafe {
            for h in 0..=u16::MAX { let (a, b) = (x::_mm_cvtss_f32(x::_mm_cvtph_ps(x::_mm_cvtsi32_si128(h as i32))), super::super::wide(h)); assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{h:#x}") }
            for k in (0..u32::MAX).step_by(977) { let f = f32::from_bits(k); let a = x::_mm_cvtsi128_si32(x::_mm_cvtps_ph::<0>(x::_mm_set_ss(f))) as u16; assert!(a == super::super::narrow(f) || f.is_nan(), "{f:e}") }
        } }
    }
}
