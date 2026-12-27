//! The classic gears, drawn with OpenGL ES 2 through ANGLE's Vulkan backend.
//! Usage: gears [frames]. ANGLE_DIR is a directory holding libEGL.dll and libGLESv2.dll; without
//! it, the copy inside an installed VS Code is used.
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
use std::ptr::null;

#[repr(C)]
struct WndClass { style: u32, wndproc: unsafe extern "system" fn(isize, u32, usize, isize) -> isize, a: i32, b: i32, inst: isize, icon: isize, cursor: isize, brush: isize, menu: *const u16, name: *const u16 }
#[repr(C)]
struct Msg { hwnd: isize, message: u32, w: usize, l: isize, time: u32, pt: [i32; 2], private: u32 }
#[link(name = "user32")]
unsafe extern "system" {
    fn RegisterClassW(c: *const WndClass) -> u16;
    fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: isize, menu: isize, inst: isize, p: *const c_void) -> isize;
    fn DefWindowProcW(h: isize, m: u32, w: usize, l: isize) -> isize;
    fn PeekMessageW(m: *mut Msg, h: isize, a: u32, b: u32, remove: u32) -> i32;
    fn TranslateMessage(m: *const Msg) -> i32;
    fn DispatchMessageW(m: *const Msg) -> isize;
    fn PostQuitMessage(c: i32);
    fn SetWindowTextW(h: isize, t: *const u16) -> i32;
    fn GetClientRect(h: isize, r: *mut [i32; 4]) -> i32;
}
unsafe extern "system" fn wndproc(h: isize, m: u32, w: usize, l: isize) -> isize { unsafe { if m == 2 { PostQuitMessage(0); return 0 } DefWindowProcW(h, m, w, l) } }
fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain([0]).collect() }

macro_rules! load { ($lib:expr, $($name:ident($($t:ty),*) $(-> $r:ty)?;)*) => { $(#[allow(non_snake_case)] let $name: unsafe extern "system" fn($($t),*) $(-> $r)? = *$lib.get(stringify!($name).as_bytes())?;)* } }

fn angle_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("ANGLE_DIR") { return Some(d.into()) }
    let base = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("Programs/Microsoft VS Code");
    std::fs::read_dir(&base).ok()?.flatten().map(|e| e.path()).chain([base.clone()]).find(|d| d.join("libEGL.dll").exists())
}

/// Triangles as position + normal, z facing the viewer.
fn gear(inner: f32, outer: f32, width: f32, teeth: usize, depth: f32) -> Vec<[f32; 6]> {
    let (r1, r2, w) = (outer - depth / 2.0, outer + depth / 2.0, width / 2.0);
    let step = std::f32::consts::TAU / teeth as f32 / 4.0;
    let pt = |k: usize| { let r = if k % 4 == 1 || k % 4 == 2 { r2 } else { r1 }; let a = k as f32 * step; ([r * a.cos(), r * a.sin()], [inner * a.cos(), inner * a.sin()]) };
    let mut v = vec![];
    let mut quad = |p: [[f32; 3]; 4], n: [[f32; 3]; 4]| for i in [0, 1, 2, 0, 2, 3] { v.push([p[i][0], p[i][1], p[i][2], n[i][0], n[i][1], n[i][2]]) };
    for k in 0..teeth * 4 {
        let ((a, c), (b, d)) = (pt(k), pt(k + 1));
        let at = |p: [f32; 2], z: f32| [p[0], p[1], z];
        quad([at(c, w), at(a, w), at(b, w), at(d, w)], [[0.0, 0.0, 1.0]; 4]);
        quad([at(d, -w), at(b, -w), at(a, -w), at(c, -w)], [[0.0, 0.0, -1.0]; 4]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = (dx * dx + dy * dy).sqrt();
        quad([at(a, w), at(a, -w), at(b, -w), at(b, w)], [[dy / l, -dx / l, 0.0]; 4]);
        let n = |p: [f32; 2]| [-p[0] / inner, -p[1] / inner, 0.0];
        quad([at(d, w), at(d, -w), at(c, -w), at(c, w)], [n(d), n(d), n(c), n(c)]);
    }
    v
}

type M = [f32; 16];
fn mul(a: &M, b: &M) -> M { std::array::from_fn(|i| (0..4).map(|k| a[k * 4 + i % 4] * b[i / 4 * 4 + k]).sum()) }
fn rotate(axis: usize, deg: f32) -> M {
    let (s, c) = deg.to_radians().sin_cos();
    let mut m = translate(0.0, 0.0, 0.0);
    let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
    (m[i * 4 + i], m[i * 4 + j], m[j * 4 + i], m[j * 4 + j]) = (c, s, -s, c);
    m
}
fn translate(x: f32, y: f32, z: f32) -> M { [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0] }

const VS: &str = "attribute vec3 pos; attribute vec3 nrm; uniform mat4 mvp; uniform mat4 model; varying mediump vec3 n;
void main() { n = (model * vec4(nrm, 0.0)).xyz; gl_Position = mvp * vec4(pos, 1.0); }";
// mediump: 16-bit floats, which is what the NPU computes with anyway.
const FS: &str = "precision mediump float; varying vec3 n; uniform vec4 color;
void main() { float d = max(dot(normalize(n), normalize(vec3(0.4, 0.4, 0.8))), 0.0); float s = pow(d, 24.0) * 0.35; gl_FragColor = vec4(color.rgb * (0.2 + 0.8 * d) + s, 1.0); }";

pub fn main() -> Result<(), Box<dyn std::error::Error>> { unsafe {
    let frames: Option<u32> = std::env::args().nth(1).and_then(|s| s.parse().ok());
    let dir = angle_dir().ok_or("no ANGLE found; set ANGLE_DIR")?;
    // Loaded by full path so that libEGL finds this libGLESv2.
    let gl = Library::new(dir.join("libGLESv2.dll"))?;
    let egl = Library::new(dir.join("libEGL.dll"))?;
    load!(egl,
        eglGetProcAddress(*const c_char) -> *const c_void; eglGetError() -> i32;
        eglInitialize(isize, *mut i32, *mut i32) -> u32; eglChooseConfig(isize, *const i32, *mut isize, i32, *mut i32) -> u32;
        eglCreateContext(isize, isize, isize, *const i32) -> isize; eglCreateWindowSurface(isize, isize, isize, *const i32) -> isize;
        eglMakeCurrent(isize, isize, isize, isize) -> u32; eglSwapBuffers(isize, isize) -> u32; eglTerminate(isize) -> u32;
        eglQueryString(isize, i32) -> *const c_char;
    );
    load!(gl,
        glGetString(u32) -> *const c_char; glGetError() -> u32; glViewport(i32, i32, i32, i32); glClearColor(f32, f32, f32, f32); glClear(u32); glEnable(u32);
        glCreateShader(u32) -> u32; glShaderSource(u32, i32, *const *const c_char, *const i32); glCompileShader(u32); glGetShaderInfoLog(u32, i32, *mut i32, *mut c_char);
        glCreateProgram() -> u32; glAttachShader(u32, u32); glBindAttribLocation(u32, u32, *const c_char); glLinkProgram(u32); glUseProgram(u32); glGetProgramiv(u32, u32, *mut i32);
        glGetUniformLocation(u32, *const c_char) -> i32; glUniformMatrix4fv(i32, i32, u8, *const f32); glUniform4f(i32, f32, f32, f32, f32);
        glGenBuffers(i32, *mut u32); glBindBuffer(u32, u32); glBufferData(u32, isize, *const c_void, u32);
        glVertexAttribPointer(u32, i32, u32, u8, i32, *const c_void); glEnableVertexAttribArray(u32); glDrawArrays(u32, i32, i32);
    );
    unsafe extern "system" fn debug(_: u32, cmd: *const c_char, _: i32, _: *const c_void, _: *const c_void, msg: *const c_char) { unsafe { if !msg.is_null() { eprintln!("ANGLE: {:?}: {}", CStr::from_ptr(cmd), CStr::from_ptr(msg).to_string_lossy()) } } }
    let p = eglGetProcAddress(c"eglDebugMessageControlKHR".as_ptr());
    if !p.is_null() { std::mem::transmute::<_, unsafe extern "system" fn(unsafe extern "system" fn(u32, *const c_char, i32, *const c_void, *const c_void, *const c_char), *const isize) -> i32>(p)(debug, null()); }

    let class = wide("npu-gears");
    RegisterClassW(&WndClass { style: 0, wndproc, a: 0, b: 0, inst: 0, icon: 0, cursor: 0, brush: 0, menu: null(), name: class.as_ptr() });
    let hwnd = CreateWindowExW(0, class.as_ptr(), wide("OpenGL ES gears").as_ptr(), 0x10CF_0000, 120, 120, 516, 539, 0, 0, 0, null());

    let p = eglGetProcAddress(c"eglGetPlatformDisplayEXT".as_ptr());
    if p.is_null() { return Err("no eglGetPlatformDisplayEXT".into()) }
    let get: unsafe extern "system" fn(u32, isize, *const i32) -> isize = std::mem::transmute(p);
    let dpy = get(0x3202, 0, [0x3203, 0x3450, 0x3038].as_ptr()); // ANGLE platform, type Vulkan
    let fail = |what: &str| format!("{what} failed: EGL error {:#x}", eglGetError());
    if eglInitialize(dpy, &mut 0, &mut 0) == 0 { return Err(fail("eglInitialize").into()) }
    println!("EGL: {}", CStr::from_ptr(eglQueryString(dpy, 0x3054)).to_string_lossy());
    let (mut cfg, mut n) = (0, 0);
    eglChooseConfig(dpy, [0x3024, 8, 0x3023, 8, 0x3022, 8, 0x3025, 16, 0x3033, 4, 0x3040, 4, 0x3038].as_ptr(), &mut cfg, 1, &mut n);
    if n == 0 { return Err(fail("eglChooseConfig").into()) }
    let ctx = eglCreateContext(dpy, cfg, 0, [0x3098, 2, 0x3038].as_ptr());
    if ctx == 0 { return Err(fail("eglCreateContext").into()) }
    let surf = eglCreateWindowSurface(dpy, cfg, hwnd, null());
    if surf == 0 || eglMakeCurrent(dpy, surf, surf, ctx) == 0 { return Err(fail("window surface").into()) }
    for (n, k) in [("vendor", 0x1F00), ("renderer", 0x1F01), ("version", 0x1F02), ("GLSL", 0x8B8C)] { println!("GL {n}: {}", CStr::from_ptr(glGetString(k)).to_string_lossy()) }
    let renderer = CStr::from_ptr(glGetString(0x1F01)).to_string_lossy().into_owned();

    let prog = glCreateProgram();
    for (kind, src) in [(0x8B31, VS), (0x8B30, FS)] {
        let (s, c) = (glCreateShader(kind), CString::new(src)?);
        glShaderSource(s, 1, &c.as_ptr(), null());
        glCompileShader(s);
        let mut log = [0; 2048];
        glGetShaderInfoLog(s, 2048, std::ptr::null_mut(), log.as_mut_ptr());
        let log = CStr::from_ptr(log.as_ptr()).to_string_lossy();
        if !log.is_empty() { eprintln!("shader: {log}") }
        glAttachShader(prog, s);
    }
    glBindAttribLocation(prog, 0, c"pos".as_ptr());
    glBindAttribLocation(prog, 1, c"nrm".as_ptr());
    glLinkProgram(prog);
    let mut ok = 0;
    glGetProgramiv(prog, 0x8B82, &mut ok);
    if ok == 0 { return Err("link failed".into()) }
    glUseProgram(prog);
    let (mvp, model, color) = (glGetUniformLocation(prog, c"mvp".as_ptr()), glGetUniformLocation(prog, c"model".as_ptr()), glGetUniformLocation(prog, c"color".as_ptr()));

    let gears = [(gear(1.0, 4.0, 1.0, 20, 0.7), [0.8, 0.1, 0.0], [-3.0, -2.0], 1.0, 0.0), (gear(0.5, 2.0, 2.0, 10, 0.7), [0.0, 0.8, 0.2], [3.1, -2.0], -2.0, -9.0), (gear(1.3, 2.0, 0.5, 10, 0.7), [0.2, 0.2, 1.0], [-3.1, 4.2], -2.0, -25.0)];
    let mut verts: Vec<[f32; 6]> = vec![];
    let ranges: Vec<(i32, i32)> = gears.iter().map(|g| { let a = verts.len(); verts.extend(&g.0); (a as i32, g.0.len() as i32) }).collect();
    let mut vbo = 0;
    glGenBuffers(1, &mut vbo);
    glBindBuffer(0x8892, vbo);
    glBufferData(0x8892, verts.len() as isize * 24, verts.as_ptr() as *const c_void, 0x88E4);
    for (i, off) in [(0, 0), (1, 12)] { glVertexAttribPointer(i, 3, 0x1406, 0, 24, off as *const c_void); glEnableVertexAttribArray(i) }
    glEnable(0x0B71); // depth test
    glEnable(0x0B44); // cull face
    glClearColor(0.05, 0.05, 0.08, 1.0);

    let (start, mut frame, mut tick) = (std::time::Instant::now(), 0u32, (std::time::Instant::now(), 0u32));
    loop {
        let mut m = std::mem::zeroed();
        while PeekMessageW(&mut m, 0, 0, 0, 1) != 0 { if m.message == 0x12 { eglTerminate(dpy); return Ok(()) } TranslateMessage(&m); DispatchMessageW(&m); }
        let mut r = [0; 4];
        GetClientRect(hwnd, &mut r);
        let (w, h) = (r[2].max(1), r[3].max(1));
        glViewport(0, 0, w, h);
        glClear(0x4100);
        // Fixed-step animation when a frame count is given, so output is reproducible.
        let angle = if frames.is_some() { frame as f32 * 3.0 } else { start.elapsed().as_secs_f32() * 70.0 };
        let (near, far, a) = (5.0, 60.0, h as f32 / w as f32);
        let mut proj = [0.0; 16];
        (proj[0], proj[5], proj[10], proj[11], proj[14]) = (near * a.min(1.0), near / a.max(1.0), -(far + near) / (far - near), -1.0, -2.0 * far * near / (far - near));
        let view = mul(&translate(0.0, -0.5, -40.0), &mul(&rotate(0, 20.0), &rotate(1, 30.0)));
        for (g, (first, count)) in gears.iter().zip(&ranges) {
            let mv = mul(&view, &mul(&translate(g.2[0], g.2[1], 0.0), &rotate(2, angle * g.3 + g.4)));
            glUniformMatrix4fv(mvp, 1, 0, mul(&proj, &mv).as_ptr());
            glUniformMatrix4fv(model, 1, 0, mv.as_ptr());
            glUniform4f(color, g.1[0], g.1[1], g.1[2], 1.0);
            glDrawArrays(4, *first, *count);
        }
        let e = glGetError();
        if e != 0 { return Err(format!("GL error {e:#x}").into()) }
        if eglSwapBuffers(dpy, surf) == 0 { return Err(fail("eglSwapBuffers").into()) }
        frame += 1;
        let t = tick.0.elapsed().as_secs_f32();
        if t > 1.0 { SetWindowTextW(hwnd, wide(&format!("OpenGL ES gears - {:.1} fps - {renderer}", (frame - tick.1) as f32 / t)).as_ptr()); tick = (std::time::Instant::now(), frame) }
        if Some(frame) == frames { println!("{frame} frames in {:.1?}", start.elapsed()); eglTerminate(dpy); return Ok(()) }
    }
} }
