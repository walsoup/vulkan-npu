//! See gears.rs, which needs Windows for its window.
#[cfg(windows)]
mod gears;
#[cfg(windows)]
fn main() -> Result<(), Box<dyn std::error::Error>> { gears::main() }
#[cfg(not(windows))]
fn main() { eprintln!("The gears only run on Windows") }
