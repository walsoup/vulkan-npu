//! A window that shows pictures from memory, and the keyboard.
pub use os::Window;

/// Writes a BGRA picture to a .bmp file.
pub fn save(path: &str, px: &[u8], w: usize, h: usize) -> std::io::Result<()> {
    let mut f = b"BM".to_vec();
    for x in [54 + px.len() as u32, 0, 54, 40, w as u32, (h as i32).wrapping_neg() as u32, 1 | 32 << 16, 0, px.len() as u32, 0, 0, 0, 0] { f.extend(x.to_le_bytes()) }
    f.extend(px);
    std::fs::write(path, f)
}

#[cfg(not(windows))]
mod os {
    /// There are no windows here yet: use `--demo` or `--play` with screenshots.
    pub struct Window;
    impl Window {
        pub fn open(_: &str, _: usize, _: usize) -> Window { eprintln!("Windows are only supported on Windows; see --demo and --play"); std::process::exit(1) }
        pub fn alive(&self) -> bool { false }
        pub fn key(&self, _: &[i32]) -> bool { false }
        pub fn show(&self, _: &[u8]) {}
        pub fn title(&self, _: &str) {}
    }
}
#[cfg(windows)]
mod os {
    use std::ffi::c_void;
    use std::ptr::null;

    #[repr(C)]
    struct WndClass { style: u32, wndproc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize, a: i32, b: i32, inst: isize, icon: isize, cursor: isize, brush: isize, menu: *const u16, name: *const u16 }
    #[repr(C)]
    struct Msg { hwnd: isize, message: u32, w: usize, l: isize, time: u32, pt: [i32; 2], private: u32 }
    #[repr(C)]
    struct BitmapInfo { size: u32, w: i32, h: i32, planes: u16, bits: u16, compression: u32, bytes: u32, ppm: [i32; 2], colours: [u32; 2] }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassW(c: *const WndClass) -> u16;
        fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: isize, menu: isize, inst: isize, p: *const c_void) -> isize;
        fn DefWindowProcW(h: isize, m: u32, w: usize, l: isize) -> isize;
        fn PeekMessageW(m: *mut Msg, h: isize, a: u32, b: u32, remove: u32) -> i32;
        fn DispatchMessageW(m: *const Msg) -> isize;
        fn PostQuitMessage(c: i32);
        fn SetWindowTextW(h: isize, t: *const u16) -> i32;
        fn GetClientRect(h: isize, r: *mut [i32; 4]) -> i32;
        fn GetForegroundWindow() -> isize;
        fn GetAsyncKeyState(k: i32) -> i16;
        fn GetDC(h: isize) -> isize;
        fn LoadCursorW(inst: isize, name: usize) -> isize;
        fn SetProcessDPIAware() -> i32;
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn StretchDIBits(dc: isize, x: i32, y: i32, w: i32, h: i32, sx: i32, sy: i32, sw: i32, sh: i32, px: *const u8, info: *const BitmapInfo, usage: u32, rop: u32) -> i32;
        fn SetStretchBltMode(dc: isize, mode: i32) -> i32;
    }
    #[link(name = "dwmapi")]
    unsafe extern "system" { fn DwmFlush() -> i32; }
    unsafe extern "system" fn wndproc(h: isize, m: u32, w: usize, l: isize) -> isize { unsafe { if m == 2 { PostQuitMessage(0); return 0 } DefWindowProcW(h, m, w, l) } }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain([0]).collect() }

    pub struct Window { hwnd: isize, dc: isize, info: BitmapInfo }
    impl Window {
        /// `w` x `h` is the size of the pictures; the window is bigger and stretches them.
        pub fn open(title: &str, w: usize, h: usize) -> Window { unsafe {
            SetProcessDPIAware();
            let class = wide("npu-game");
            RegisterClassW(&WndClass { style: 0x20, wndproc, a: 0, b: 0, inst: 0, icon: 0, cursor: LoadCursorW(0, 32512), brush: 0, menu: null(), name: class.as_ptr() });
            let hwnd = CreateWindowExW(0, class.as_ptr(), wide(title).as_ptr(), 0x10CF_0000, 80, 60, 1296, 759, 0, 0, 0, null());
            let dc = GetDC(hwnd);
            SetStretchBltMode(dc, 3);
            Window { hwnd, dc, info: BitmapInfo { size: 40, w: w as i32, h: -(h as i32), planes: 1, bits: 32, compression: 0, bytes: 0, ppm: [0; 2], colours: [0; 2] } }
        } }
        /// Handles messages; false once the window is closed.
        pub fn alive(&self) -> bool { unsafe {
            let mut m = std::mem::zeroed::<Msg>();
            while PeekMessageW(&mut m, 0, 0, 0, 1) != 0 { if m.message == 0x12 { return false } DispatchMessageW(&m); }
            true
        } }
        /// Whether any of these keys is down while the window has the focus.
        pub fn key(&self, k: &[i32]) -> bool { unsafe { GetForegroundWindow() == self.hwnd && k.iter().any(|k| GetAsyncKeyState(*k) < 0) } }
        /// Shows a BGRA picture and waits for the screen.
        pub fn show(&self, px: &[u8]) { unsafe {
            let mut r = [0; 4];
            GetClientRect(self.hwnd, &mut r);
            StretchDIBits(self.dc, 0, 0, r[2], r[3], 0, 0, self.info.w, -self.info.h, px.as_ptr(), &self.info, 0, 0x00CC_0020);
            DwmFlush();
        } }
        pub fn title(&self, s: &str) { unsafe { SetWindowTextW(self.hwnd, wide(s).as_ptr()); } }
    }
}
