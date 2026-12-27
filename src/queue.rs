//! The queue's two worker threads. `SUBMIT` executes command buffers up to the point where fragment
//! work is on the NPU; `OUTPUT` waits for that work, writes framebuffers, presents and signals
//! fences. So one frame's geometry can be prepared while the previous one is being shaded.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, Once};
use std::time::{Duration, Instant};

/// Start and end address of host memory a task will write.
pub type Region = (usize, usize);
type Task = Box<dyn FnOnce() + Send>;
struct State { tasks: VecDeque<Task>, regions: VecDeque<Vec<Region>> }
pub struct Worker { state: Mutex<State>, changed: Condvar, start: Once }

pub static SUBMIT: Worker = Worker::new();
pub static OUTPUT: Worker = Worker::new();
pub static PRESENT: Worker = Worker::new();
/// Set once anything on the queue fails; Vulkan calls this a lost device.
pub static LOST: AtomicBool = AtomicBool::new(false);

impl Worker {
    const fn new() -> Worker { Worker { state: Mutex::new(State { tasks: VecDeque::new(), regions: VecDeque::new() }), changed: Condvar::new(), start: Once::new() } }
    fn lock(&self) -> std::sync::MutexGuard<'_, State> { self.state.lock().unwrap_or_else(|e| e.into_inner()) }
    /// Runs `f` after everything pushed before it. `writes` is the memory it touches.
    pub fn push(&'static self, writes: Vec<Region>, f: impl FnOnce() + Send + 'static) {
        self.start.call_once(|| { std::thread::spawn(move || { full_speed(); self.work() }); });
        let mut s = self.lock();
        s.tasks.push_back(Box::new(f));
        s.regions.push_back(writes);
        self.changed.notify_all();
    }
    fn work(&self) {
        let mut s = self.lock();
        loop {
            let Some(f) = s.tasks.pop_front() else { s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner()); continue };
            drop(s);
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() { fail("internal error") }
            s = self.lock();
            s.regions.pop_front(); // a task counts as pending until it has finished
            self.changed.notify_all();
        }
    }
    /// Waits until everything pushed so far is done.
    pub fn sync(&self) { let mut s = self.lock(); while !s.regions.is_empty() { s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner()) } }
    /// Waits for pending tasks that write to any of `r`.
    pub fn touch(&self, r: &[Region]) {
        let mut s = self.lock();
        while s.regions.iter().flatten().any(|a| r.iter().any(|b| a.0 < b.1 && b.0 < a.1)) { s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner()) }
    }
}
/// Swapchain images: memory that the application has no way to look at.
pub static PRIVATE: Mutex<Vec<Region>> = Mutex::new(vec![]);
/// Runs `f`, which tells the application that the queue got this far. If all that is missing is
/// writes to swapchain images, it cannot tell the difference and need not wait for them.
pub fn reached(f: impl FnOnce() + Send + 'static) {
    let hidden = { let (s, p) = (OUTPUT.lock(), PRIVATE.lock().unwrap_or_else(|e| e.into_inner())); s.regions.iter().all(|r| !r.is_empty() && r.iter().all(|r| p.contains(r))) };
    if hidden { f() } else { OUTPUT.push(vec![], f) }
}
/// Waits for all submitted work.
pub fn idle() { SUBMIT.sync(); OUTPUT.sync(); PRESENT.sync() }
pub fn fail(e: &str) { eprintln!("[vulkan-npu] submission failed: {e}"); LOST.store(true, SeqCst); signal() }

static SIGNAL: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Wakes `wait` callers after a flag they may be watching changed.
pub fn signal() { let _g = SIGNAL.0.lock().unwrap_or_else(|e| e.into_inner()); SIGNAL.1.notify_all() }
/// Waits for `f` for at most `ns` nanoseconds. Returns false on timeout.
pub fn wait(ns: u64, f: impl Fn() -> bool) -> bool {
    let t = Instant::now();
    let mut g = SIGNAL.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if f() { return true }
        let Some(left) = Duration::from_nanos(ns).checked_sub(t.elapsed()).filter(|d| !d.is_zero()) else { return false };
        g = SIGNAL.1.wait_timeout(g, left.min(Duration::from_secs(1))).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Lets a value that holds raw pointers be read from pool threads. Whoever makes one must make sure
/// that the threads do not touch the same memory in conflicting ways.
pub struct Shared<T>(pub T);
unsafe impl<T> Sync for Shared<T> {}
impl<T> Shared<T> { pub fn get(&self) -> &T { &self.0 } }

/// Stops Windows from parking the calling thread on slow cores when the window loses focus.
#[cfg(not(windows))]
fn full_speed() {}
#[cfg(windows)]
fn full_speed() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(t: isize, p: i32) -> i32;
        fn SetThreadInformation(t: isize, class: i32, info: *const [u32; 3], size: u32) -> i32;
    }
    // THREAD_POWER_THROTTLING_STATE: version 1, controls execution speed, off.
    unsafe { SetThreadPriority(GetCurrentThread(), 1); SetThreadInformation(GetCurrentThread(), 3, &[1, 1, 0], 12); }
}
/// Sets up the pool for splitting raster and upload work. It is kept small: on hybrid CPUs a job
/// that is spread over every core waits for the slowest one, and heat costs the NPU speed too.
pub fn pool() {
    let n = std::env::var("VKNPU_THREADS").ok().and_then(|n| n.parse().ok()).unwrap_or_else(|| (std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).clamp(1, 4));
    // Fails harmlessly if it is already set up.
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).start_handler(|_| full_speed()).build_global();
}
