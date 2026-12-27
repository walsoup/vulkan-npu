//! Window output: finished images are copied to the window with GDI. Other systems have no windows yet.
#![cfg_attr(not(windows), allow(unused))]
use crate::gfx::Image;
use std::ffi::c_void;

#[repr(C)]
struct BitmapInfo { size: u32, w: i32, h: i32, planes: u16, bits: u16, rest: [u32; 6], colors: [u32; 4] }
#[cfg(windows)]
#[link(name = "user32")]
unsafe extern "system" { fn GetClientRect(w: isize, r: *mut [i32; 4]) -> i32; fn GetDC(w: isize) -> isize; fn ReleaseDC(w: isize, dc: isize) -> i32; }
#[cfg(windows)]
#[link(name = "gdi32")]
unsafe extern "system" { fn SetDIBitsToDevice(dc: isize, x: i32, y: i32, w: u32, h: u32, sx: i32, sy: i32, first: u32, lines: u32, bits: *const c_void, info: *const BitmapInfo, usage: u32) -> i32; }

#[cfg(not(windows))]
pub fn size(_: isize) -> Option<(u32, u32)> { None }
#[cfg(not(windows))]
pub unsafe fn present(_: isize, _: &Image) {}

#[cfg(windows)]
pub fn size(w: isize) -> Option<(u32, u32)> {
    let mut r = [0; 4];
    (unsafe { GetClientRect(w, &mut r) } != 0).then_some((r[2] as u32, r[3] as u32))
}
#[cfg(windows)]
pub unsafe fn present(w: isize, i: &Image) { unsafe {
    let t = crate::dispatch::timer("present");
    let n = (i.w * i.h) as usize;
    let info = BitmapInfo { size: 40, w: i.w as i32, h: -(i.h as i32), planes: 1, bits: 32, rest: [0; 6], colors: [0; 4] };
    thread_local! { static SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) } }
    let src = std::slice::from_raw_parts(i.mem as *const u32, n);
    let shot = std::env::var_os("VKNPU_SHOT");
    let dc = GetDC(w);
    if i.fmt.bgra && shot.is_none() {
        // Zero-copy direct GDI present when already in BGRA layout.
        SetDIBitsToDevice(dc, 0, 0, i.w, i.h, 0, 0, 0, i.h, i.mem as *const c_void, &info, 0);
    } else {
        SCRATCH.with_borrow_mut(|px| {
            if px.len() != n { px.resize(n, 0) }
            if i.fmt.bgra {
                px.copy_from_slice(src);
            } else {
                for (d, &s) in px.iter_mut().zip(src) { *d = s & 0xff00_ff00 | (s & 0xff) << 16 | s >> 16 & 0xff }
            }
            SetDIBitsToDevice(dc, 0, 0, i.w, i.h, 0, 0, 0, i.h, px.as_ptr() as *const c_void, &info, 0);
            if let Some(p) = shot {
                for p in px.iter_mut() { *p |= 0xff00_0000 }
                let mut f = b"BM".to_vec();
                for v in [54 + n as u32 * 4, 0, 54, 40, i.w, (i.h as i32).wrapping_neg() as u32, 1 | 32 << 16, 0, 0, 0, 0, 0, 0] { f.extend(v.to_le_bytes()) }
                for p in px.iter() { f.extend(p.to_le_bytes()) }
                let _ = std::fs::write(p, f);
            }
        });
    }
    ReleaseDC(w, dc);
    drop(t);
    if crate::dispatch::verbose() {
        use std::sync::Mutex;
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now = std::time::Instant::now();
        if let Some(t) = LAST.lock().unwrap().replace(now) { let parts: Vec<String> = crate::dispatch::TIMES.lock().unwrap().drain(..).map(|(n, t)| format!("{n} {t:.1}")).collect();
            eprintln!("[vulkan-npu] frame in {:.1?} ({} ms)", now - t, parts.join(", ")) }
    }
} }
