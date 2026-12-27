//! A Vulkan driver (ICD) that runs compute, vertex and fragment shaders on NPUs. The parts that build
//! and run tensor models are public, and the games use them directly.
mod dispatch;
mod format;
mod gfx;
mod graph;
mod icd;
pub mod ir;
pub mod npu;
mod ort;
mod ov;
mod queue;
mod simd;
mod spirv;
mod wsi;
