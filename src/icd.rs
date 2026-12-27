//! The Vulkan API surface. Memory is host memory; submissions run on the threads in queue.rs.
use crate::dispatch::{self, Range, Resources, Stage};
use crate::format;
use crate::gfx::{self, Draw, Dynamic, GfxPipeline, Image, Span, Targets, View};
use crate::graph::BufId;
use crate::spirv::{Module, SamplerInfo, Wrap, COMPUTE, FRAGMENT, VERTEX};
use crate::queue::{self, LOST, OUTPUT, PRESENT, SUBMIT};
use crate::wsi;
use ash::vk::{self, Handle};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

const API: u32 = vk::make_api_version(0, 1, 1, 0);
const LOADER_MAGIC: usize = 0x01CD_C0DE;
const OK: vk::Result = vk::Result::SUCCESS;
type Alloc = *const vk::AllocationCallbacks<'static>;
type Pfn = Option<unsafe extern "system" fn()>;

/// The loader overwrites the first word of dispatchable objects with its own table.
#[repr(C)]
struct Obj<T> { loader: usize, data: T }
fn obj<T>(data: T) -> *mut Obj<T> { Box::into_raw(Box::new(Obj { loader: LOADER_MAGIC, data })) }

struct Instance { phys: Option<*mut Obj<()>> }
struct Device { queue: *mut Obj<()> }
struct Memory { ptr: *mut u8, layout: std::alloc::Layout }
struct Buffer { size: u64, mem: *mut u8 }
#[derive(Clone)]
struct SetLayout { bindings: BTreeMap<u32, (vk::DescriptorType, u32)>, samplers: HashMap<(u32, u32), vk::Sampler> }
struct Set { layout: SetLayout, bufs: HashMap<(u32, u32), vk::DescriptorBufferInfo>, imgs: HashMap<(u32, u32), vk::DescriptorImageInfo> }
type Sets = BTreeMap<u32, (*mut Set, Vec<u32>)>;
enum Pipe { Compute(Mutex<Stage>), Gfx(GfxPipeline) }
struct Subpass { color: Vec<u32>, ds: u32 }
struct RenderPass { attachments: Vec<vk::AttachmentDescription>, subpasses: Vec<Subpass> }
struct Framebuffer { views: Vec<*mut View>, w: u32, h: u32 }
struct Swapchain { images: Vec<vk::Image>, mems: Vec<vk::DeviceMemory>, hwnd: isize, next: u32, /// Images whose present is still queued.
    busy: Arc<Vec<AtomicBool>> }
struct Pool { sets: Vec<*mut Set> }
struct CmdPool { bufs: Vec<vk::CommandBuffer> }

/// The render pass being executed.
struct Pass { views: Vec<*mut View>, w: u32, h: u32, rp: *mut RenderPass, sub: usize }
impl Pass {
    unsafe fn view(&self, a: u32) -> Option<&View> { unsafe { self.views.get(a as usize).map(|v| &**v) } }
    unsafe fn subpass(&self) -> Result<&Subpass, String> { unsafe { self.rp.as_ref().and_then(|r| r.subpasses.get(self.sub)).ok_or("draw outside a render pass".into()) } }
}
enum Args { Direct([u32; 5]), Indirect { buf: *mut Buffer, off: u64, n: u32, stride: u32 } }

/// Everything bound to a draw, and its vertices if they are already being shaded.
struct Early { vbs: [Span; 32], ib: (Span, vk::IndexType), res: Resources, vertices: Option<gfx::Vertices> }

enum Cmd {
    Host(Box<dyn Fn(&mut Pass) -> Result<(), String>>),
    /// A host command that waits for pending framebuffer writes itself, where it must.
    Pipelined(Box<dyn Fn(&mut Pass) -> Result<(), String>>),
    /// A draw in two halves: the first gets its vertices going and may run ahead of other draws.
    Draw {
        pipe: *mut Pipe, indexed: bool, direct: Option<[u32; 5]>, state: Dynamic, images: bool,
        start: Box<dyn Fn() -> Result<Option<Early>, String>>,
        finish: Box<dyn Fn(&mut Pass, Option<Early>) -> Result<(), String>>,
    },
    Wait(*mut AtomicBool),
    Dispatch { pipe: *mut Pipe, sets: Sets, push: Vec<u32>, base: [u32; 3], groups: [u32; 3], indirect: Option<(*mut Buffer, u64)> },
    Copy(*mut Buffer, *mut Buffer, vk::BufferCopy),
    Update(*mut Buffer, u64, Vec<u8>),
    Fill(*mut Buffer, u64, u64, u32),
    Event(*mut AtomicBool, bool),
    ResetQueries(*mut Vec<bool>, u32, u32),
    Query(*mut Vec<bool>, u32),
    CopyQueries(*mut Vec<bool>, u32, u32, *mut Buffer, u64, u64, vk::QueryResultFlags),
    Execute(vk::CommandBuffer),
}
#[derive(Default)]
struct Recording { cmds: Vec<Cmd>, pipe: Option<*mut Pipe>, sets: Sets, push: Vec<u32>, gfx: Option<*mut Pipe>, gsets: Sets, vbs: Vec<(u32, *mut Buffer, u64)>, ib: Option<(*mut Buffer, u64, vk::IndexType)>, dynamic: Dynamic }

// Non-dispatchable handles are plain Box pointers.
fn new<T, H: Handle>(v: T) -> H { H::from_raw(Box::into_raw(Box::new(v)) as u64) }
unsafe fn at<'a, T>(h: impl Handle) -> &'a mut T { unsafe { &mut *(h.as_raw() as *mut T) } }
fn raw<T>(h: impl Handle) -> *mut T { h.as_raw() as *mut T }
unsafe fn free<T>(h: impl Handle) { let p = h.as_raw() as *mut T; if !p.is_null() { drop(unsafe { Box::from_raw(p) }) } }
unsafe fn list<'a, T>(p: *const T, n: u32) -> &'a [T] { if n == 0 || p.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(p, n as usize) } } }
unsafe fn cmd<'a>(c: vk::CommandBuffer) -> &'a mut Recording { unsafe { &mut (*(c.as_raw() as *mut Obj<Recording>)).data } }

unsafe fn fill<T: Copy>(src: &[T], n: *mut u32, out: *mut T) -> vk::Result { unsafe {
    if out.is_null() { *n = src.len() as u32; return OK }
    let k = (*n as usize).min(src.len());
    std::ptr::copy_nonoverlapping(src.as_ptr(), out, k);
    *n = k as u32;
    if k < src.len() { vk::Result::INCOMPLETE } else { OK }
} }
fn text<const N: usize>(s: &str) -> [c_char; N] { let mut a = [0; N]; for (d, c) in a.iter_mut().zip(s.bytes().take(N - 1)) { *d = c as c_char } a }
fn ext(name: &CStr, v: u32) -> vk::ExtensionProperties { vk::ExtensionProperties { extension_name: text(name.to_str().unwrap()), spec_version: v } }

macro_rules! entry_points {
    ($($vis:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block)*) => {
        $(#[allow(non_snake_case, unused_variables, unsafe_op_in_unsafe_fn)] unsafe extern "system" fn $name($($a: $t),*) $(-> $r)? $body)*
        fn lookup(n: &str) -> Pfn {
            match n { $(stringify!($name) => { let f: unsafe extern "system" fn($($t),*) $(-> $r)? = $name; Some(unsafe { std::mem::transmute::<_, unsafe extern "system" fn()>(f) }) })* _ => None }
        }
    };
}
fn proc_addr(n: *const c_char) -> Pfn {
    let n = unsafe { CStr::from_ptr(n) }.to_str().ok()?;
    lookup(n).or_else(|| lookup(n.strip_suffix("KHR")?))
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(v: *mut u32) -> vk::Result { unsafe { *v = (*v).min(5) } OK }
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(_: vk::Instance, n: *const c_char) -> Pfn { proc_addr(n) }
#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetPhysicalDeviceProcAddr(_: vk::Instance, n: *const c_char) -> Pfn {
    let s = unsafe { CStr::from_ptr(n) }.to_str().ok()?;
    if s.contains("PhysicalDevice") && !s.starts_with("vkEnumerate") || s == "vkCreateDevice" { proc_addr(n) } else { None }
}

fn properties() -> vk::PhysicalDeviceProperties {
    let mut l = vk::PhysicalDeviceLimits::default();
    l.max_storage_buffer_range = dispatch::MAX_WORDS * 4;
    l.max_uniform_buffer_range = 65536;
    l.max_push_constants_size = 256;
    l.max_memory_allocation_count = 4096;
    l.max_sampler_allocation_count = 4000;
    l.buffer_image_granularity = 1;
    l.max_bound_descriptor_sets = 8;
    l.max_per_stage_descriptor_uniform_buffers = 64;
    l.max_per_stage_descriptor_storage_buffers = 64;
    l.max_per_stage_resources = 128;
    l.max_descriptor_set_uniform_buffers = 64;
    l.max_descriptor_set_uniform_buffers_dynamic = 16;
    l.max_descriptor_set_storage_buffers = 64;
    l.max_descriptor_set_storage_buffers_dynamic = 16;
    l.max_compute_work_group_count = [65535; 3];
    l.max_compute_work_group_invocations = 1024;
    l.max_compute_work_group_size = [1024; 3];
    l.min_memory_map_alignment = 4096;
    l.min_texel_buffer_offset_alignment = 16;
    l.min_uniform_buffer_offset_alignment = 16;
    l.min_storage_buffer_offset_alignment = 16;
    l.optimal_buffer_copy_offset_alignment = 1;
    l.optimal_buffer_copy_row_pitch_alignment = 1;
    l.non_coherent_atom_size = 64;
    l.timestamp_period = 1.0;
    l.max_image_dimension1_d = 4096;
    l.max_image_dimension2_d = 4096;
    l.max_image_dimension3_d = 256;
    l.max_image_dimension_cube = 4096;
    l.max_image_array_layers = 256;
    l.max_per_stage_descriptor_samplers = 16;
    l.max_per_stage_descriptor_sampled_images = 16;
    l.max_descriptor_set_samplers = 96;
    l.max_descriptor_set_sampled_images = 96;
    l.max_vertex_input_attributes = 32;
    l.max_vertex_input_bindings = 32;
    l.max_vertex_input_attribute_offset = 2047;
    l.max_vertex_input_binding_stride = 2048;
    l.max_vertex_output_components = 128;
    l.max_fragment_input_components = 128;
    l.max_fragment_output_attachments = 8;
    l.max_fragment_combined_output_resources = 128;
    l.max_draw_indexed_index_value = u32::MAX;
    l.max_draw_indirect_count = 1 << 16;
    l.sub_pixel_precision_bits = 8;
    l.sub_texel_precision_bits = 8;
    l.mipmap_precision_bits = 8;
    l.max_sampler_lod_bias = 15.0;
    l.max_sampler_anisotropy = 1.0;
    l.max_viewports = 1;
    l.max_viewport_dimensions = [4096; 2];
    l.viewport_bounds_range = [-8192.0, 8191.0];
    l.min_memory_map_alignment = 4096;
    l.max_texel_offset = 7;
    l.min_texel_offset = -8;
    l.max_framebuffer_width = 4096;
    l.max_framebuffer_height = 4096;
    l.max_framebuffer_layers = 1;
    let one = vk::SampleCountFlags::TYPE_1;
    (l.framebuffer_color_sample_counts, l.framebuffer_depth_sample_counts, l.framebuffer_stencil_sample_counts, l.framebuffer_no_attachments_sample_counts) = (one, one, one, one);
    (l.sampled_image_color_sample_counts, l.sampled_image_integer_sample_counts, l.sampled_image_depth_sample_counts, l.sampled_image_stencil_sample_counts, l.storage_image_sample_counts) = (one, one, one, one, one);
    l.max_sample_mask_words = 1;
    l.max_color_attachments = 8;
    l.discrete_queue_priorities = 2;
    l.point_size_range = [1.0, 256.0];
    l.line_width_range = [1.0, 64.0];
    l.point_size_granularity = 0.125;
    l.line_width_granularity = 0.125;
    l.standard_sample_locations = 1;
    let (name, [vendor_id, device_id]) = (crate::npu::npu().map(|n| n.name.clone()).unwrap_or_default(), ids());
    vk::PhysicalDeviceProperties {
        api_version: API, driver_version: vk::make_api_version(0, 0, 1, 0), vendor_id, device_id,
        device_type: vk::PhysicalDeviceType::OTHER, device_name: text(&format!("{name} (NPU via vulkan-npu)")),
        pipeline_cache_uuid: *b"vulkan-npu-00001", limits: l, sparse_properties: Default::default(), ..Default::default()
    }
}
fn ids() -> [u32; 2] { crate::npu::npu().map(|n| [n.vendor, n.device]).unwrap_or_default() }
const QUEUE: vk::QueueFamilyProperties = vk::QueueFamilyProperties {
    queue_flags: vk::QueueFlags::from_raw(vk::QueueFlags::GRAPHICS.as_raw() | vk::QueueFlags::COMPUTE.as_raw() | vk::QueueFlags::TRANSFER.as_raw()),
    queue_count: 1, timestamp_valid_bits: 0, min_image_transfer_granularity: vk::Extent3D { width: 1, height: 1, depth: 1 },
};
fn features() -> vk::PhysicalDeviceFeatures {
    vk::PhysicalDeviceFeatures { robust_buffer_access: 1, full_draw_index_uint32: 1, independent_blend: 1, depth_clamp: 1, depth_bias_clamp: 0, wide_lines: 1, large_points: 1, multi_draw_indirect: 1, draw_indirect_first_instance: 1, ..Default::default() }
}
const ALL_DEVICE_EXTENSIONS: [(&CStr, u32); 3] = [(vk::KHR_DRIVER_PROPERTIES_NAME, 1), (vk::KHR_STORAGE_BUFFER_STORAGE_CLASS_NAME, 1), (vk::KHR_SWAPCHAIN_NAME, 70)];
/// Windows can only be drawn to on Windows.
const DEVICE_EXTENSIONS: &[(&CStr, u32)] = if cfg!(windows) { &ALL_DEVICE_EXTENSIONS } else { ALL_DEVICE_EXTENSIONS.split_at(2).0 };
fn format_properties(f: vk::Format) -> vk::FormatProperties {
    use vk::FormatFeatureFlags as F;
    let Some(i) = format::info(f) else { return Default::default() };
    let mut t = F::SAMPLED_IMAGE | F::TRANSFER_SRC | F::TRANSFER_DST | F::BLIT_SRC | F::BLIT_DST;
    if i.is_ds() { t |= F::DEPTH_STENCIL_ATTACHMENT } else {
        t |= F::COLOR_ATTACHMENT;
        if !i.is_int() { t |= F::COLOR_ATTACHMENT_BLEND | F::SAMPLED_IMAGE_FILTER_LINEAR }
        if i.n == 3 { t = F::empty() }
    }
    vk::FormatProperties { linear_tiling_features: t, optimal_tiling_features: t, buffer_features: if i.is_ds() { F::empty() } else { F::VERTEX_BUFFER } }
}
fn image_properties(f: vk::Format, t: vk::ImageType, u: vk::ImageUsageFlags) -> Option<vk::ImageFormatProperties> {
    use vk::{FormatFeatureFlags as F, ImageUsageFlags as U};
    let have = format_properties(f).optimal_tiling_features;
    if have.is_empty() || u.intersects(U::STORAGE | U::INPUT_ATTACHMENT) { return None }
    if u.contains(U::COLOR_ATTACHMENT) && !have.contains(F::COLOR_ATTACHMENT) || u.contains(U::DEPTH_STENCIL_ATTACHMENT) && !have.contains(F::DEPTH_STENCIL_ATTACHMENT) { return None }
    let (max_extent, max_mip_levels, max_array_layers) = match t { vk::ImageType::TYPE_3D => (vk::Extent3D { width: 256, height: 256, depth: 256 }, 9, 1), vk::ImageType::TYPE_1D => (vk::Extent3D { width: 4096, height: 1, depth: 1 }, 13, 256), _ => (vk::Extent3D { width: 4096, height: 4096, depth: 1 }, 13, 256) };
    Some(vk::ImageFormatProperties { max_extent, max_mip_levels, max_array_layers, sample_counts: vk::SampleCountFlags::TYPE_1, max_resource_size: 1 << 31 })
}
fn memory_properties() -> vk::PhysicalDeviceMemoryProperties {
    let mut m = vk::PhysicalDeviceMemoryProperties { memory_type_count: 1, memory_heap_count: 1, ..Default::default() };
    use vk::MemoryPropertyFlags as F;
    m.memory_types[0] = vk::MemoryType { property_flags: F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, heap_index: 0 };
    m.memory_heaps[0] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    m
}
fn requirements(size: u64) -> vk::MemoryRequirements { vk::MemoryRequirements { size: size.next_multiple_of(64), alignment: 64, memory_type_bits: 1 } }

unsafe fn span(b: *mut Buffer, off: u64, range: u64) -> Option<(*mut u8, u64)> { unsafe {
    let b = &*b;
    if b.mem.is_null() || off > b.size { return None }
    let n = if range == vk::WHOLE_SIZE { b.size - off } else { range.min(b.size - off) };
    Some((b.mem.add(off as usize), n))
} }

/// Looks up everything the bound descriptor sets point at. Images still need `Resources::update`.
unsafe fn resources(sets: &Sets, push: &[u32]) -> Resources { unsafe {
    let mut r = Resources::default();
    if !push.is_empty() { r.bufs.insert(BufId::Push, Range { ptr: push.as_ptr() as *mut u32, words: push.len() as u32 }); }
    for (s, (set, dynamic)) in sets {
        let set = &**set;
        let mut dynamic = dynamic.iter();
        for (b, (ty, count)) in &set.layout.bindings { for i in 0..*count {
            let id = BufId::Desc { set: *s, binding: *b, index: i };
            let is_dyn = matches!(*ty, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC);
            let extra = if is_dyn { dynamic.next().copied().unwrap_or(0) as u64 } else { 0 };
            if let Some(d) = set.imgs.get(&(*b, i)) {
                if !d.sampler.is_null() { r.samplers.insert(id, at::<SamplerInfo>(d.sampler).clone()); }
                if !d.image_view.is_null() { let v: *mut View = raw(d.image_view); if !(*(*v).image).mem.is_null() { r.images.insert(id, ((*v).info(false), v)); } }
            }
            let Some(d) = set.bufs.get(&(*b, i)) else { continue };
            if d.buffer.is_null() { continue }
            let Some((p, n)) = span(raw(d.buffer), d.offset + extra, d.range) else { continue };
            r.bufs.insert(id, Range { ptr: p as *mut u32, words: (n / 4).min(u32::MAX as u64) as u32 });
        } }
    }
    r
} }
/// Command buffers that were submitted but not started yet.
static AHEAD: Mutex<VecDeque<vk::CommandBuffer>> = Mutex::new(VecDeque::new());
thread_local! {
    /// Draws whose vertices are already being shaded, in the order they will execute.
    static EARLY: RefCell<VecDeque<Option<Early>>> = const { RefCell::new(VecDeque::new()) };
    /// Remaining commands in the active command buffer, for pre-starting the next frame's VS ahead of FS.
    static NEXT_CMDS: std::cell::Cell<(*const Cmd, usize, bool)> = const { std::cell::Cell::new((std::ptr::null(), 0, true)) };
}
/// Starts the next queued draws' vertex shaders ahead of an upcoming fragment dispatch so the NPU
/// finishes them first and `SUBMIT` can overlap the next frame's rasterisation with this frame's FS.
pub unsafe fn prefetch_ahead() -> Result<(), String> { unsafe {
    let (ptr, len, nested) = NEXT_CMDS.get();
    if nested { return Ok(()) }
    let rest = if ptr.is_null() || len == 0 { &[] } else { std::slice::from_raw_parts(ptr, len) };
    look_ahead(rest, false, false)
} }
/// Starts the vertices of the first draw in `cmds` and of the next few, across command buffers.
/// This lets the NPU work on them while the draws before them are rasterised.
unsafe fn look_ahead(cmds: &[Cmd], nested: bool, allow_first_images: bool) -> Result<(), String> { unsafe {
    let ahead: Vec<vk::CommandBuffer> = if nested { vec![] } else { AHEAD.lock().unwrap_or_else(|e| e.into_inner()).iter().take(4).copied().collect() };
    EARLY.with_borrow_mut(|early| {
        let mut n = 0;
        for c in cmds.iter().chain(ahead.iter().flat_map(|c| cmd(*c).cmds.iter())) { match c {
            // Never more than a program has requests for.
            Cmd::Draw { .. } if n == 4 => break,
            Cmd::Draw { start, images, .. } => {
                // Images may still change before a later draw; buffers cannot without a command below.
                if (n > 0 || !allow_first_images) && *images { break }
                if n == early.len() { early.push_back(start()?) }
                n += 1;
            }
            Cmd::Pipelined(_) | Cmd::Query(..) | Cmd::ResetQueries(..) => {}
            _ => break,
        } }
        Ok(())
    })
} }
unsafe fn execute(cmds: &[Cmd], pass: &mut Pass, nested: bool) -> Result<(), String> { unsafe {
    let prev = NEXT_CMDS.get();
    let mut k = 0;
    let res = (|| -> Result<(), String> {
    while k < cmds.len() {
        let c = &cmds[k];
        if !matches!(c, Cmd::Pipelined(_) | Cmd::Draw { .. } | Cmd::Query(..) | Cmd::ResetQueries(..) | Cmd::Wait(_) | Cmd::Execute(_)) { OUTPUT.sync() }
        match c {
            Cmd::Host(f) | Cmd::Pipelined(f) => f(pass)?,
            Cmd::Draw { pipe, direct: Some(_), state, images: false, finish, .. } => {
                // Batch consecutive direct draws of the same pipeline and dynamic state.
                let mut end = k + 1;
                while end < cmds.len() && end - k < 4 {
                    if let Cmd::Draw { pipe: p2, direct: Some(_), state: s2, images: false, .. } = &cmds[end] {
                        if *p2 == *pipe && state.same(s2) { end += 1; continue }
                    }
                    break;
                }
                look_ahead(&cmds[k..], nested, true)?;
                if !nested { let rest = &cmds[end..]; NEXT_CMDS.set((rest.as_ptr(), rest.len(), false)); }
                if end - k > 1 {
                    let mut earlies: Vec<(Early, bool, [u32; 5], Dynamic)> = Vec::with_capacity(end - k);
                    for j in k..end {
                        let e = EARLY.with_borrow_mut(|e| e.pop_front()).flatten();
                        if let (Some(mut e), Cmd::Draw { indexed, direct: Some(a), state, .. }) = (e, &cmds[j]) {
                            e.res.update();
                            earlies.push((e, *indexed, *a, *state));
                        }
                    }
                    let sp = pass.subpass()?;
                    let targets = Targets { color: sp.color.iter().map(|a| pass.view(*a)).collect(), ds: pass.view(sp.ds), w: pass.w, h: pass.h };
                    let Pipe::Gfx(p) = &**pipe else { return Err("not a graphics pipeline".into()) };
                    let mut verts: Vec<Option<gfx::Vertices>> = earlies.iter_mut().map(|(e, ..)| e.vertices.take()).collect();
                    let items: Vec<(gfx::Vertices, Draw, &Resources)> = earlies.iter().zip(verts.iter_mut()).filter_map(|((e, indexed, a, st), v)| {
                        v.take().map(|v| (v, Draw { vbs: &e.vbs, ib: e.ib, indexed: *indexed, count: a[0], instances: a[1], first: a[2], offset: a[3] as i32, first_instance: a[4], state: *st }, &e.res))
                    }).collect();
                    p.draw_batch(items, &targets)?;
                    k = end;
                    continue;
                }
                let e = EARLY.with_borrow_mut(|e| e.pop_front()).flatten();
                finish(pass, e)?;
            }
            Cmd::Draw { finish, .. } => {
                look_ahead(&cmds[k..], nested, true)?;
                if !nested { let rest = &cmds[k + 1..]; NEXT_CMDS.set((rest.as_ptr(), rest.len(), false)); }
                let e = EARLY.with_borrow_mut(|e| e.pop_front()).flatten();
                finish(pass, e)?
            }
            Cmd::Wait(e) => if !queue::wait(10_000_000_000, || (**e).load(SeqCst)) { return Err("waited 10 s for an event that nobody set".into()) },
            Cmd::Dispatch { pipe, sets, push, base, groups, indirect } => {
                let groups = match indirect {
                    Some((b, o)) => { let (p, n) = span(*b, *o, 12).ok_or("bad indirect buffer")?; if n < 12 { return Err("bad indirect buffer".into()) } (p as *const [u32; 3]).read_unaligned() }
                    None => *groups,
                };
                let Pipe::Compute(stage) = &**pipe else { return Err("not a compute pipeline".into()) };
                stage.lock().unwrap_or_else(|e| e.into_inner()).dispatch(*base, groups, &{ let mut r = resources(sets, push); r.update(); r })?;
            }
            Cmd::Copy(s, d, r) => { if let (Some((s, n)), Some((d, m))) = (span(*s, r.src_offset, r.size), span(*d, r.dst_offset, r.size)) { std::ptr::copy(s, d, n.min(m) as usize) } }
            Cmd::Update(d, o, data) => { if let Some((d, n)) = span(*d, *o, data.len() as u64) { std::ptr::copy_nonoverlapping(data.as_ptr(), d, n as usize) } }
            Cmd::Fill(d, o, size, v) => { if let Some((d, n)) = span(*d, *o, *size) { for i in 0..n as usize / 4 { (d as *mut u32).add(i).write_unaligned(*v) } } }
            Cmd::Event(e, v) => { (**e).store(*v, SeqCst); queue::signal() }
            Cmd::ResetQueries(p, a, n) => for i in *a..a + n { (&mut **p)[i as usize] = false },
            Cmd::Query(p, i) => (&mut **p)[*i as usize] = true,
            Cmd::CopyQueries(p, a, n, d, o, stride, f) => if let Some((d, len)) = span(*d, *o, vk::WHOLE_SIZE) { write_queries(&**p, *a, *n, d, len as usize, *stride, *f); },
            Cmd::Execute(c) => execute(&cmd(*c).cmds, pass, true)?,
        }
        k += 1;
    }
    Ok(())
    })();
    NEXT_CMDS.set(prev);
    res
} }
/// Queries only record availability: no counters are supported, so every value is zero.
unsafe fn write_queries(q: &[bool], first: u32, n: u32, out: *mut u8, len: usize, stride: u64, f: vk::QueryResultFlags) -> bool { unsafe {
    let wide = f.contains(vk::QueryResultFlags::TYPE_64);
    let sz = if wide { 8 } else { 4 };
    let avail = f.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
    let mut all = true;
    for i in 0..n as usize {
        let done = q[first as usize + i];
        all &= done;
        for (k, v) in [Some(0u64), avail.then_some(done as u64)].into_iter().flatten().enumerate() {
            let at = i * stride as usize + k * sz;
            if at + sz <= len { std::ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), out.add(at), sz) }
        }
    }
    all
} }

unsafe fn stage(i: &vk::PipelineShaderStageCreateInfo, model: u32) -> Result<Stage, String> { unsafe {
    let module: &Result<Arc<Module>, String> = at(i.module);
    let mut spec = HashMap::new();
    if let Some(s) = i.p_specialization_info.as_ref() {
        for e in list(s.p_map_entries, s.map_entry_count) {
            let mut b = [0u8; 4];
            std::ptr::copy_nonoverlapping((s.p_data as *const u8).add(e.offset as usize), b.as_mut_ptr(), e.size.min(4));
            spec.insert(e.constant_id, u32::from_le_bytes(b));
        }
    }
    Stage::new(module.clone()?, CStr::from_ptr(i.p_name).to_string_lossy().into_owned(), model, spec)
} }
unsafe fn graphics_pipeline(i: &vk::GraphicsPipelineCreateInfo) -> Result<vk::Pipeline, String> { unsafe {
    let (mut vs, mut fs, mut early, mut flat, mut linear) = (None, None, false, vec![], vec![]);
    for s in list(i.p_stages, i.stage_count) { match s.stage {
        vk::ShaderStageFlags::VERTEX => vs = Some(stage(s, VERTEX)?),
        vk::ShaderStageFlags::FRAGMENT => { let f = stage(s, FRAGMENT)?; early = f.module.early_tests; (flat, linear) = f.module.interpolation(); fs = Some(f) }
        _ => return Err("only vertex and fragment stages are supported".into()),
    } }
    let mut dynamic: Vec<vk::DynamicState> = i.p_dynamic_state.as_ref().map(|d| list(d.p_dynamic_states, d.dynamic_state_count).to_vec()).unwrap_or_default();
    if let Some(d) = dynamic.iter().find(|d| d.as_raw() > vk::DynamicState::STENCIL_REFERENCE.as_raw()) { return Err(format!("unsupported dynamic state {}", d.as_raw())) }
    let vi = i.p_vertex_input_state.as_ref();
    let ia = i.p_input_assembly_state.as_ref().ok_or("no input assembly state")?;
    let rs = i.p_rasterization_state.as_ref().ok_or("no rasterization state")?;
    if rs.polygon_mode != vk::PolygonMode::FILL { return Err("only filled polygons are supported".into()) }
    let mut f = Dynamic { line_width: rs.line_width, ..Default::default() };
    if rs.depth_bias_enable != 0 { f.bias = [rs.depth_bias_constant_factor, rs.depth_bias_clamp, rs.depth_bias_slope_factor] } else { dynamic.retain(|d| *d != vk::DynamicState::DEPTH_BIAS) }
    let discard = rs.rasterizer_discard_enable != 0;
    if !discard {
        if i.p_multisample_state.as_ref().is_some_and(|m| m.rasterization_samples != vk::SampleCountFlags::TYPE_1) { return Err("multisampling is not supported".into()) }
        if let Some(v) = i.p_viewport_state.as_ref() {
            if let Some(v) = v.p_viewports.as_ref() { f.viewport = *v }
            if let Some(v) = v.p_scissors.as_ref() { f.scissor = *v }
        }
    }
    let vs = vs.ok_or("no vertex shader")?;
    let vs_images = vs.module.has_images();
    let has_fs = fs.is_some();
    let fs_late = fs.as_ref().is_some_and(|f| f.late);
    let mut p = GfxPipeline {
        vs: Mutex::new(vs), fs: Mutex::new(fs), vs_images, fs_late, has_fs, flat, linear, early,
        bindings: vi.map(|v| list(v.p_vertex_binding_descriptions, v.vertex_binding_description_count).to_vec()).unwrap_or_default(),
        attributes: vi.map(|v| list(v.p_vertex_attribute_descriptions, v.vertex_attribute_description_count).to_vec()).unwrap_or_default(),
        topology: ia.topology, restart: ia.primitive_restart_enable != 0, fixed: f, dynamic, cull: rs.cull_mode, front: rs.front_face, discard, depth_clamp: rs.depth_clamp_enable != 0,
        depth_test: false, depth_write: false, depth_op: vk::CompareOp::ALWAYS, stencil_test: false, stencil: Default::default(), blend: vec![], owner: Mutex::new(vec![]),
    };
    if discard { return Ok(new(Pipe::Gfx(p))) }
    if let Some(d) = i.p_depth_stencil_state.as_ref() {
        (p.depth_test, p.depth_write, p.depth_op, p.stencil_test, p.stencil) = (d.depth_test_enable != 0, d.depth_write_enable != 0, d.depth_compare_op, d.stencil_test_enable != 0, [d.front, d.back]);
        (p.fixed.compare, p.fixed.write, p.fixed.reference) = ([d.front.compare_mask, d.back.compare_mask], [d.front.write_mask, d.back.write_mask], [d.front.reference, d.back.reference]);
    }
    if let Some(b) = i.p_color_blend_state.as_ref() {
        if b.logic_op_enable != 0 { return Err("logic ops are not supported".into()) }
        p.blend = list(b.p_attachments, b.attachment_count).to_vec();
        p.fixed.blend = b.blend_constants;
    }
    Ok(new(Pipe::Gfx(p)))
} }

/// Records a host-executed command.
unsafe fn host(c: vk::CommandBuffer, f: impl Fn(&mut Pass) -> Result<(), String> + 'static) { unsafe { cmd(c).cmds.push(Cmd::Host(Box::new(f))) } }
unsafe fn pipelined(c: vk::CommandBuffer, f: impl Fn(&mut Pass) -> Result<(), String> + 'static) { unsafe { cmd(c).cmds.push(Cmd::Pipelined(Box::new(f))) } }
unsafe fn draw(c: vk::CommandBuffer, indexed: bool, args: Args) { unsafe {
    let r = cmd(c);
    let Some(pipe) = r.gfx else { return };
    let (sets, push, vbs, ib, state) = (r.gsets.clone(), r.push.clone(), r.vbs.clone(), r.ib, r.dynamic);
    let args = Rc::new(args);
    let images = matches!(&*pipe, Pipe::Gfx(p) if p.vs_images);
    let gfx = move || { let Pipe::Gfx(p) = &*pipe else { return Err("not a graphics pipeline".to_string()) }; Ok(p) };
    let call = move |e: &Early, a: [u32; 5], f: &mut dyn FnMut(&Draw) -> Result<(), String>| f(&Draw { vbs: &e.vbs, ib: e.ib, indexed, count: a[0], instances: a[1], first: a[2], offset: a[3] as i32, first_instance: a[4], state });
    let bound = move || {
        let get = |b: *mut Buffer, o: u64| -> Span { if b.is_null() { None } else { span(b, o, vk::WHOLE_SIZE).map(|(p, n)| (p as *const u8, n)) } };
        let mut bound: [Span; 32] = [None; 32];
        for (k, b, o) in &vbs { bound[*k as usize & 31] = get(*b, *o) }
        Early { vbs: bound, ib: ib.map_or((None, vk::IndexType::UINT16), |(b, o, t)| (get(b, o), t)), res: resources(&sets, &push), vertices: None }
    };
    let direct = args.clone();
    let start = move || {
        let mut e = bound();
        if let Args::Direct(a) = &*direct {
            let mut v = None;
            call(&e, *a, &mut |d| { v = gfx()?.prepare(d, &e.res, true)?; Ok(()) })?;
            if v.is_none() { return Ok(None) } // draws nothing
            e.vertices = v;
        }
        Ok(Some(e))
    };
    let direct_args = match &*args { Args::Direct(a) => Some(*a), _ => None };
    let finish = move |pass: &mut Pass, e: Option<Early>| {
        let Some(mut e) = e else { return Ok(()) };
        e.res.update();
        let sp = pass.subpass()?;
        let targets = Targets { color: sp.color.iter().map(|a| pass.view(*a)).collect(), ds: pass.view(sp.ds), w: pass.w, h: pass.h };
        let p = gfx()?;
        match &*args {
            Args::Direct(a) => { let mut v = e.vertices.take(); call(&e, *a, &mut |d| match v.take() { Some(v) => p.draw(v, d, &e.res, &targets), None => Ok(()) }) }
            Args::Indirect { buf, off, n, stride } => {
                for i in 0..*n as u64 {
                    let len = if indexed { 20 } else { 16 };
                    let (q, m) = span(*buf, off + i * *stride as u64, len).ok_or("bad indirect buffer")?;
                    if m < len { return Err("bad indirect buffer".into()) }
                    let q = q as *const u32;
                    let w = |k| q.add(k).read_unaligned();
                    let a = if indexed { [w(0), w(1), w(2), w(3), w(4)] } else { [w(0), w(1), w(2), 0, w(3)] };
                    call(&e, a, &mut |d| match p.prepare(d, &e.res, false)? { Some(v) => p.draw(v, d, &e.res, &targets), None => Ok(()) })?;
                }
                Ok(())
            }
        }
    };
    r.cmds.push(Cmd::Draw { pipe, indexed, direct: direct_args, state, images, start: Box::new(start), finish: Box::new(finish) });
} }
unsafe fn begin(c: vk::CommandBuffer, i: &vk::RenderPassBeginInfo) { unsafe {
    let (rp, fb, area): (*mut RenderPass, *mut Framebuffer, _) = (raw(i.render_pass), raw(i.framebuffer), i.render_area);
    let clears = list(i.p_clear_values, i.clear_value_count).to_vec();
    pipelined(c, move |pass| {
        let fb = &*fb;
        *pass = Pass { views: fb.views.clone(), w: fb.w, h: fb.h, rp, sub: 0 };
        for (k, a) in (*rp).attachments.iter().enumerate() {
            let (Some(v), Some(c)) = (pass.view(k as u32), clears.get(k)) else { continue };
            let (main, stencil) = (a.load_op == vk::AttachmentLoadOp::CLEAR, a.stencil_load_op == vk::AttachmentLoadOp::CLEAR);
            let mut aspect = vk::ImageAspectFlags::empty();
            if main { aspect |= if v.fmt.is_ds() { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR } }
            if stencil && v.fmt.has_stencil() { aspect |= vk::ImageAspectFlags::STENCIL }
            if !aspect.is_empty() { gfx::clear(v, aspect, c, area) }
        }
        Ok(())
    })
} }

/// A view of some layers (or depth slices) of one mip level.
unsafe fn level(image: *mut Image, level: u32, layer: u32, layers: u32) -> View { unsafe {
    let i = &*image;
    let all = if i.d > 1 { i.extent(level).2 } else { i.layers };
    View { image, fmt: i.fmt, level, levels: 1, layer, layers: layers.min(all.saturating_sub(layer)), swizzle: [0, 1, 2, 3] }
} }
unsafe fn copy_buffer_image(b: *mut Buffer, i: *mut Image, r: &vk::BufferImageCopy, to_image: bool) -> Result<(), String> { unsafe {
    let (img, s, o, e) = (&*i, r.image_subresource, r.image_offset, r.image_extent);
    let stencil = s.aspect_mask == vk::ImageAspectFlags::STENCIL;
    // Combined depth/stencil images are copied one aspect at a time.
    let split = img.fmt.is_depth() && img.fmt.has_stencil();
    let size = if stencil { 1 } else if split { 4 } else { img.fmt.size };
    let row = if r.buffer_row_length == 0 { e.width } else { r.buffer_row_length } as usize * size;
    let slice = row * if r.buffer_image_height == 0 { e.height } else { r.buffer_image_height } as usize;
    let (p, n) = span(b, r.buffer_offset, vk::WHOLE_SIZE).ok_or("bad copy buffer")?;
    let (lw, lh, ld) = img.extent(s.mip_level);
    for z in 0..e.depth.max(s.layer_count) { for y in 0..e.height {
        let (iz, iy) = (o.z as u32 + s.base_array_layer + z, o.y as u32 + y);
        let at = slice * z as usize + row * y as usize;
        if at + e.width as usize * size > n as usize || iy >= lh || iz >= img.layers.max(ld) || o.x as u32 + e.width > lw { continue }
        let (q, t) = (p.add(at), img.at(s.mip_level, iz, o.x as u32, iy));
        if !split { if to_image { std::ptr::copy(q, t, e.width as usize * size) } else { std::ptr::copy(t, q, e.width as usize * size) } continue }
        for x in 0..e.width as usize {
            let (q, t) = (q.add(x * size), t.add(x * img.fmt.size));
            let depth = if img.fmt.kind == format::Kind::D32S8 { format::info(vk::Format::D32_SFLOAT) } else { format::info(vk::Format::X8_D24_UNORM_PACK32) }.unwrap();
            match (stencil, to_image) { (true, true) => img.fmt.set_stencil(t, *q), (true, false) => *q = img.fmt.stencil(t), (false, true) => img.fmt.set_depth(t, depth.depth(q)), _ => depth.set_depth(q, img.fmt.depth(t)) }
        }
    } }
    Ok(())
} }
unsafe fn copy_image(si: *mut Image, di: *mut Image, r: &vk::ImageCopy) { unsafe {
    let (s, d, e) = (&*si, &*di, r.extent);
    for z in 0..e.depth.max(r.src_subresource.layer_count) { for y in 0..e.height {
        let a = s.at(r.src_subresource.mip_level, r.src_offset.z as u32 + r.src_subresource.base_array_layer + z, r.src_offset.x as u32, r.src_offset.y as u32 + y);
        let b = d.at(r.dst_subresource.mip_level, r.dst_offset.z as u32 + r.dst_subresource.base_array_layer + z, r.dst_offset.x as u32, r.dst_offset.y as u32 + y);
        std::ptr::copy(a, b, e.width as usize * s.fmt.size);
    } }
} }
unsafe fn clear_image(c: vk::CommandBuffer, i: vk::Image, v: vk::ClearValue, r: &[vk::ImageSubresourceRange]) { unsafe {
    let (i, r): (*mut Image, _) = (raw(i), r.to_vec());
    pipelined(c, move |_| {
        for r in &r { for l in r.base_mip_level..r.base_mip_level.saturating_add(r.level_count).min((*i).levels) {
            let (w, h, _) = (*i).extent(l);
            gfx::clear(&level(i, l, r.base_array_layer, if (*i).d > 1 { u32::MAX } else { r.layer_count }), r.aspect_mask, &v, vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width: w, height: h } });
        } }
        Ok(())
    })
} }
fn image_requirements(i: &Image) -> vk::MemoryRequirements { requirements(i.size()) }

/// Array elements past the end of a binding roll over into the next one.
fn slot(s: &Set, mut b: u32, mut e: u32) -> (u32, u32) {
    while let Some((_, n)) = s.layout.bindings.get(&b) { if e < *n { break } e -= n; b += 1 }
    (b, e)
}
/// Writes one descriptor from its `VkDescriptorBufferInfo` or `VkDescriptorImageInfo`.
unsafe fn describe(s: &mut Set, to: (u32, u32), ty: vk::DescriptorType, p: *const c_void) { unsafe {
    use vk::DescriptorType as T;
    match ty {
        T::UNIFORM_BUFFER | T::STORAGE_BUFFER | T::UNIFORM_BUFFER_DYNAMIC | T::STORAGE_BUFFER_DYNAMIC => { s.bufs.insert(to, *(p as *const vk::DescriptorBufferInfo)); }
        T::SAMPLER | T::COMBINED_IMAGE_SAMPLER | T::SAMPLED_IMAGE => {
            let mut i = *(p as *const vk::DescriptorImageInfo);
            if ty == T::SAMPLER { i.image_view = vk::ImageView::null() }
            if ty == T::SAMPLED_IMAGE { i.sampler = vk::Sampler::null() }
            if let Some(f) = s.layout.samplers.get(&to) { i.sampler = *f }
            s.imgs.insert(to, i);
        }
        _ => {}
    }
} }

/// Turns internal errors and panics into a logged failure instead of unwinding into the app.
fn guard<T>(what: &str, f: impl FnOnce() -> Result<T, String>) -> Option<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(v)) => Some(v),
        Ok(Err(e)) => { eprintln!("[vulkan-npu] {what} failed: {e}"); None }
        Err(_) => { eprintln!("[vulkan-npu] {what} failed: internal error"); None }
    }
}

#[repr(C)]
struct Chain { s_type: vk::StructureType, next: *mut Chain }
/// Overwrites the payload after the sType/pNext header of a chained output struct.
unsafe fn put<T>(c: *mut Chain, v: T) { unsafe {
    let h = std::mem::size_of::<Chain>();
    std::ptr::copy_nonoverlapping((&v as *const T as *const u8).add(h), (c as *mut u8).add(h), std::mem::size_of::<T>() - h);
} }

entry_points! {
    fn vkEnumerateInstanceVersion(v: *mut u32) -> vk::Result { *v = API; OK }
    fn vkEnumerateInstanceExtensionProperties(l: *const c_char, n: *mut u32, p: *mut vk::ExtensionProperties) -> vk::Result {
        let all = [ext(vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME, 2), ext(vk::KHR_SURFACE_NAME, 25), ext(vk::KHR_WIN32_SURFACE_NAME, 6)];
        fill(&all[..if cfg!(windows) { 3 } else { 1 }], n, p) // windows only on Windows
    }
    fn vkEnumerateInstanceLayerProperties(n: *mut u32, p: *mut vk::LayerProperties) -> vk::Result { *n = 0; OK }
    fn vkCreateInstance(i: *const vk::InstanceCreateInfo<'static>, a: Alloc, o: *mut vk::Instance) -> vk::Result {
        *o = vk::Instance::from_raw(obj(Instance { phys: None }) as u64); OK
    }
    fn vkDestroyInstance(i: vk::Instance, a: Alloc) {
        if i.is_null() { return }
        let b = Box::from_raw(i.as_raw() as *mut Obj<Instance>);
        if let Some(p) = b.data.phys { drop(Box::from_raw(p)) }
    }
    fn vkGetInstanceProcAddr(i: vk::Instance, n: *const c_char) -> Pfn { proc_addr(n) }
    fn vkGetDeviceProcAddr(d: vk::Device, n: *const c_char) -> Pfn { proc_addr(n) }
    fn vkEnumeratePhysicalDevices(i: vk::Instance, n: *mut u32, o: *mut vk::PhysicalDevice) -> vk::Result {
        if let Err(e) = crate::npu::npu() { eprintln!("[vulkan-npu] no device: {e}"); *n = 0; return OK }
        let inst = &mut (*(i.as_raw() as *mut Obj<Instance>)).data;
        let p = *inst.phys.get_or_insert_with(|| obj(()));
        fill(&[vk::PhysicalDevice::from_raw(p as u64)], n, o)
    }
    fn vkEnumeratePhysicalDeviceGroups(i: vk::Instance, n: *mut u32, o: *mut vk::PhysicalDeviceGroupProperties<'static>) -> vk::Result {
        let mut p = vk::PhysicalDevice::null();
        let mut k = 1;
        let _ = vkEnumeratePhysicalDevices(i, &mut k, &mut p);
        if o.is_null() { *n = k; return OK }
        if *n < k { return vk::Result::INCOMPLETE }
        *n = k;
        if k == 1 { (*o).physical_device_count = 1; (*o).physical_devices[0] = p; (*o).subset_allocation = 0; }
        OK
    }
    fn vkGetPhysicalDeviceFeatures(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceFeatures) { *o = features() }
    fn vkGetPhysicalDeviceFeatures2(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceFeatures2<'static>) {
        (*o).features = features();
        let mut c = (*o).p_next as *mut Chain;
        while !c.is_null() {
            use vk::StructureType as S;
            match (*c).s_type {
                S::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES => put(c, vk::PhysicalDevice16BitStorageFeatures::default()),
                S::PHYSICAL_DEVICE_MULTIVIEW_FEATURES => put(c, vk::PhysicalDeviceMultiviewFeatures::default()),
                S::PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES => put(c, vk::PhysicalDeviceVariablePointersFeatures::default()),
                S::PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES => put(c, vk::PhysicalDeviceProtectedMemoryFeatures::default()),
                S::PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES => put(c, vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default()),
                S::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES => put(c, vk::PhysicalDeviceShaderDrawParametersFeatures::default()),
                _ => {}
            }
            c = (*c).next;
        }
    }
    fn vkGetPhysicalDeviceProperties(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceProperties) { *o = properties() }
    fn vkGetPhysicalDeviceProperties2(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceProperties2<'static>) {
        (*o).properties = properties();
        let mut c = (*o).p_next as *mut Chain;
        while !c.is_null() {
            use vk::StructureType as S;
            match (*c).s_type {
                S::PHYSICAL_DEVICE_DRIVER_PROPERTIES => put(c, vk::PhysicalDeviceDriverProperties { driver_name: text("vulkan-npu"), driver_info: text("experimental, non-conformant, fp16 floats, host rasterizer"), ..Default::default() }),
                S::PHYSICAL_DEVICE_ID_PROPERTIES => put(c, vk::PhysicalDeviceIDProperties { device_uuid: *b"vulkan-npu-dev-0", driver_uuid: *b"vulkan-npu-drv-0", ..Default::default() }),
                S::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => put(c, vk::PhysicalDeviceSubgroupProperties { subgroup_size: 1, ..Default::default() }),
                S::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => put(c, vk::PhysicalDeviceMaintenance3Properties { max_per_set_descriptors: 1024, max_memory_allocation_size: 2 << 30, ..Default::default() }),
                S::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES => put(c, vk::PhysicalDevicePointClippingProperties::default()),
                S::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES => put(c, vk::PhysicalDeviceMultiviewProperties::default()),
                S::PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES => put(c, vk::PhysicalDeviceProtectedMemoryProperties::default()),
                _ => {}
            }
            c = (*c).next;
        }
    }
    fn vkGetPhysicalDeviceQueueFamilyProperties(p: vk::PhysicalDevice, n: *mut u32, o: *mut vk::QueueFamilyProperties) { let _ = fill(&[QUEUE], n, o); }
    fn vkGetPhysicalDeviceQueueFamilyProperties2(p: vk::PhysicalDevice, n: *mut u32, o: *mut vk::QueueFamilyProperties2<'static>) {
        if o.is_null() { *n = 1 } else if *n > 0 { *n = 1; (*o).queue_family_properties = QUEUE }
    }
    fn vkGetPhysicalDeviceMemoryProperties(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceMemoryProperties) { *o = memory_properties() }
    fn vkGetPhysicalDeviceMemoryProperties2(p: vk::PhysicalDevice, o: *mut vk::PhysicalDeviceMemoryProperties2<'static>) { (*o).memory_properties = memory_properties() }
    fn vkGetPhysicalDeviceFormatProperties(p: vk::PhysicalDevice, f: vk::Format, o: *mut vk::FormatProperties) { *o = format_properties(f) }
    fn vkGetPhysicalDeviceFormatProperties2(p: vk::PhysicalDevice, f: vk::Format, o: *mut vk::FormatProperties2<'static>) { (*o).format_properties = format_properties(f) }
    fn vkGetPhysicalDeviceImageFormatProperties(p: vk::PhysicalDevice, f: vk::Format, t: vk::ImageType, l: vk::ImageTiling, u: vk::ImageUsageFlags, c: vk::ImageCreateFlags, o: *mut vk::ImageFormatProperties) -> vk::Result { let r = image_properties(f, t, u); *o = r.unwrap_or_default(); if r.is_some() { OK } else { vk::Result::ERROR_FORMAT_NOT_SUPPORTED } }
    fn vkGetPhysicalDeviceImageFormatProperties2(p: vk::PhysicalDevice, i: *const vk::PhysicalDeviceImageFormatInfo2<'static>, o: *mut vk::ImageFormatProperties2<'static>) -> vk::Result { vkGetPhysicalDeviceImageFormatProperties(p, (*i).format, (*i).ty, (*i).tiling, (*i).usage, (*i).flags, &mut (*o).image_format_properties) }
    fn vkGetPhysicalDeviceSparseImageFormatProperties(p: vk::PhysicalDevice, f: vk::Format, t: vk::ImageType, s: vk::SampleCountFlags, u: vk::ImageUsageFlags, l: vk::ImageTiling, n: *mut u32, o: *mut c_void) { *n = 0 }
    fn vkGetPhysicalDeviceSparseImageFormatProperties2(p: vk::PhysicalDevice, i: *const c_void, n: *mut u32, o: *mut c_void) { *n = 0 }
    fn vkGetPhysicalDeviceExternalBufferProperties(p: vk::PhysicalDevice, i: *const c_void, o: *mut vk::ExternalBufferProperties<'static>) { (*o).external_memory_properties = Default::default() }
    fn vkGetPhysicalDeviceExternalFenceProperties(p: vk::PhysicalDevice, i: *const c_void, o: *mut vk::ExternalFenceProperties<'static>) { put(o as *mut Chain, vk::ExternalFenceProperties::default()) }
    fn vkGetPhysicalDeviceExternalSemaphoreProperties(p: vk::PhysicalDevice, i: *const c_void, o: *mut vk::ExternalSemaphoreProperties<'static>) { put(o as *mut Chain, vk::ExternalSemaphoreProperties::default()) }
    fn vkEnumerateDeviceExtensionProperties(p: vk::PhysicalDevice, l: *const c_char, n: *mut u32, o: *mut vk::ExtensionProperties) -> vk::Result {
        if !l.is_null() { *n = 0; return OK }
        fill(&DEVICE_EXTENSIONS.iter().map(|(e, v)| ext(e, *v)).collect::<Vec<_>>(), n, o)
    }
    fn vkEnumerateDeviceLayerProperties(p: vk::PhysicalDevice, n: *mut u32, o: *mut vk::LayerProperties) -> vk::Result { *n = 0; OK }

    fn vkCreateDevice(p: vk::PhysicalDevice, i: *const vk::DeviceCreateInfo<'static>, a: Alloc, o: *mut vk::Device) -> vk::Result {
        let i = &*i;
        for e in list(i.pp_enabled_extension_names, i.enabled_extension_count) {
            let e = CStr::from_ptr(*e);
            if !DEVICE_EXTENSIONS.iter().any(|(n, _)| *n == e) { return vk::Result::ERROR_EXTENSION_NOT_PRESENT }
        }
        let n = (std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4) as u32;
        let have = features();
        if list(i.p_enabled_features as *const u32, n).iter().zip(list(&have as *const _ as *const u32, n)).any(|(want, have)| want > have) { return vk::Result::ERROR_FEATURE_NOT_PRESENT }
        LOST.store(false, SeqCst);
        queue::pool();
        *o = vk::Device::from_raw(obj(Device { queue: obj(()) }) as u64); OK
    }
    fn vkDestroyDevice(d: vk::Device, a: Alloc) {
        if d.is_null() { return }
        queue::idle();
        let b = Box::from_raw(d.as_raw() as *mut Obj<Device>);
        drop(Box::from_raw(b.data.queue));
    }
    fn vkGetDeviceQueue(d: vk::Device, f: u32, i: u32, o: *mut vk::Queue) { *o = vk::Queue::from_raw((*(d.as_raw() as *mut Obj<Device>)).data.queue as u64) }
    fn vkGetDeviceQueue2(d: vk::Device, i: *const c_void, o: *mut vk::Queue) { vkGetDeviceQueue(d, 0, 0, o) }
    fn vkQueueSubmit(q: vk::Queue, n: u32, s: *const vk::SubmitInfo<'static>, f: vk::Fence) -> vk::Result {
        if LOST.load(SeqCst) { return vk::Result::ERROR_DEVICE_LOST }
        // One queue that runs in order, so semaphores need no work.
        let bufs: Vec<vk::CommandBuffer> = list(s, n).iter().flat_map(|s| list(s.p_command_buffers, s.command_buffer_count)).copied().collect();
        AHEAD.lock().unwrap_or_else(|e| e.into_inner()).extend(&bufs);
        SUBMIT.push(vec![], move || {
            let mut pass = Pass { views: vec![], w: 0, h: 0, rp: std::ptr::null_mut(), sub: 0 };
            for c in bufs {
                AHEAD.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                if LOST.load(SeqCst) { continue }
                if let Err(e) = execute(&cmd(c).cmds, &mut pass, false) { queue::fail(&e); EARLY.take(); }
            }
            if !f.is_null() { queue::reached(move || { at::<AtomicBool>(f).store(true, SeqCst); queue::signal() }) }
        });
        OK
    }
    fn vkQueueBindSparse(q: vk::Queue, n: u32, i: *const c_void, f: vk::Fence) -> vk::Result { vk::Result::ERROR_FEATURE_NOT_PRESENT }
    fn vkQueueWaitIdle(q: vk::Queue) -> vk::Result { queue::idle(); if LOST.load(SeqCst) { vk::Result::ERROR_DEVICE_LOST } else { OK } }
    fn vkDeviceWaitIdle(d: vk::Device) -> vk::Result { vkQueueWaitIdle(vk::Queue::null()) }

    fn vkAllocateMemory(d: vk::Device, i: *const vk::MemoryAllocateInfo<'static>, a: Alloc, o: *mut vk::DeviceMemory) -> vk::Result {
        let Ok(layout) = std::alloc::Layout::from_size_align((*i).allocation_size.max(1).next_multiple_of(64) as usize, 4096) else { return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY };
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() { return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY }
        *o = new(Memory { ptr, layout }); OK
    }
    fn vkFreeMemory(d: vk::Device, m: vk::DeviceMemory, a: Alloc) { if !m.is_null() { let b: &mut Memory = at(m); std::alloc::dealloc(b.ptr, b.layout); free::<Memory>(m) } }
    fn vkMapMemory(d: vk::Device, m: vk::DeviceMemory, off: u64, n: u64, f: vk::MemoryMapFlags, o: *mut *mut c_void) -> vk::Result { *o = at::<Memory>(m).ptr.add(off as usize) as *mut c_void; OK }
    fn vkUnmapMemory(d: vk::Device, m: vk::DeviceMemory) {}
    fn vkFlushMappedMemoryRanges(d: vk::Device, n: u32, r: *const c_void) -> vk::Result { OK }
    fn vkInvalidateMappedMemoryRanges(d: vk::Device, n: u32, r: *const c_void) -> vk::Result { OK }
    fn vkGetDeviceMemoryCommitment(d: vk::Device, m: vk::DeviceMemory, o: *mut u64) { *o = at::<Memory>(m).layout.size() as u64 }
    fn vkGetDeviceGroupPeerMemoryFeatures(d: vk::Device, h: u32, l: u32, r: u32, o: *mut u32) { *o = 0 }

    fn vkCreateBuffer(d: vk::Device, i: *const vk::BufferCreateInfo<'static>, a: Alloc, o: *mut vk::Buffer) -> vk::Result { *o = new(Buffer { size: (*i).size, mem: std::ptr::null_mut() }); OK }
    fn vkDestroyBuffer(d: vk::Device, b: vk::Buffer, a: Alloc) { free::<Buffer>(b) }
    fn vkGetBufferMemoryRequirements(d: vk::Device, b: vk::Buffer, o: *mut vk::MemoryRequirements) { *o = requirements(at::<Buffer>(b).size) }
    fn vkGetBufferMemoryRequirements2(d: vk::Device, i: *const vk::BufferMemoryRequirementsInfo2<'static>, o: *mut vk::MemoryRequirements2<'static>) {
        (*o).memory_requirements = requirements(at::<Buffer>((*i).buffer).size);
        let mut c = (*o).p_next as *mut Chain;
        while !c.is_null() { if (*c).s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS { put(c, vk::MemoryDedicatedRequirements::default()) } c = (*c).next }
    }
    fn vkBindBufferMemory(d: vk::Device, b: vk::Buffer, m: vk::DeviceMemory, off: u64) -> vk::Result { at::<Buffer>(b).mem = at::<Memory>(m).ptr.add(off as usize); OK }
    fn vkBindBufferMemory2(d: vk::Device, n: u32, i: *const vk::BindBufferMemoryInfo<'static>) -> vk::Result { for b in list(i, n) { let _ = vkBindBufferMemory(d, b.buffer, b.memory, b.memory_offset); } OK }
    fn vkCreateBufferView(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::BufferView) -> vk::Result { vk::Result::ERROR_FEATURE_NOT_PRESENT }
    fn vkDestroyBufferView(d: vk::Device, b: vk::BufferView, a: Alloc) {}
    fn vkCreateImage(d: vk::Device, i: *const vk::ImageCreateInfo<'static>, a: Alloc, o: *mut vk::Image) -> vk::Result {
        let i = &*i;
        let Some(fmt) = format::info(i.format) else { return vk::Result::ERROR_FORMAT_NOT_SUPPORTED };
        if i.samples != vk::SampleCountFlags::TYPE_1 { return vk::Result::ERROR_FEATURE_NOT_PRESENT }
        *o = new(Image { fmt, w: i.extent.width, h: i.extent.height, d: i.extent.depth, levels: i.mip_levels, layers: i.array_layers, mem: std::ptr::null_mut() }); OK
    }
    fn vkDestroyImage(d: vk::Device, i: vk::Image, a: Alloc) { free::<Image>(i) }
    fn vkGetImageMemoryRequirements(d: vk::Device, i: vk::Image, o: *mut vk::MemoryRequirements) { *o = image_requirements(at(i)) }
    fn vkGetImageMemoryRequirements2(d: vk::Device, i: *const vk::ImageMemoryRequirementsInfo2<'static>, o: *mut vk::MemoryRequirements2<'static>) {
        (*o).memory_requirements = image_requirements(at((*i).image));
        let mut c = (*o).p_next as *mut Chain;
        while !c.is_null() { if (*c).s_type == vk::StructureType::MEMORY_DEDICATED_REQUIREMENTS { put(c, vk::MemoryDedicatedRequirements::default()) } c = (*c).next }
    }
    fn vkGetImageSparseMemoryRequirements(d: vk::Device, i: vk::Image, n: *mut u32, o: *mut c_void) { *n = 0 }
    fn vkGetImageSparseMemoryRequirements2(d: vk::Device, i: *const c_void, n: *mut u32, o: *mut c_void) { *n = 0 }
    fn vkBindImageMemory(d: vk::Device, i: vk::Image, m: vk::DeviceMemory, off: u64) -> vk::Result { at::<Image>(i).mem = at::<Memory>(m).ptr.add(off as usize); OK }
    fn vkBindImageMemory2(d: vk::Device, n: u32, i: *const vk::BindImageMemoryInfo<'static>) -> vk::Result { for b in list(i, n) { let _ = vkBindImageMemory(d, b.image, b.memory, b.memory_offset); } OK }
    fn vkGetImageSubresourceLayout(d: vk::Device, i: vk::Image, s: *const vk::ImageSubresource, o: *mut vk::SubresourceLayout) {
        let (i, s): (&mut Image, _) = (at(i), *s);
        let slice = i.slice(s.mip_level) as u64;
        *o = vk::SubresourceLayout { offset: i.level_offset(s.mip_level) as u64 + slice * s.array_layer as u64, size: slice * i.extent(s.mip_level).2 as u64, row_pitch: i.pitch(s.mip_level) as u64, array_pitch: slice, depth_pitch: slice }
    }
    fn vkCreateImageView(d: vk::Device, i: *const vk::ImageViewCreateInfo<'static>, a: Alloc, o: *mut vk::ImageView) -> vk::Result {
        let i = &*i;
        let (image, r): (*mut Image, _) = (raw(i.image), i.subresource_range);
        let Some(fmt) = format::info(i.format) else { return vk::Result::ERROR_FORMAT_NOT_SUPPORTED };
        let all = if (*image).d > 1 { (*image).d } else { (*image).layers };
        let c = [i.components.r, i.components.g, i.components.b, i.components.a];
        let swizzle = std::array::from_fn(|k| match c[k] { vk::ComponentSwizzle::IDENTITY => k as u8, vk::ComponentSwizzle::ZERO => 4, vk::ComponentSwizzle::ONE => 5, c => (c.as_raw() - vk::ComponentSwizzle::R.as_raw()) as u8 });
        *o = new(View { image, fmt, level: r.base_mip_level, levels: r.level_count.min((*image).levels - r.base_mip_level), layer: r.base_array_layer, layers: if (*image).d > 1 { all } else { r.layer_count.min(all - r.base_array_layer) }, swizzle });
        OK
    }
    fn vkDestroyImageView(d: vk::Device, v: vk::ImageView, a: Alloc) { free::<View>(v) }
    fn vkCreateSampler(d: vk::Device, i: *const vk::SamplerCreateInfo<'static>, a: Alloc, o: *mut vk::Sampler) -> vk::Result {
        let i = &*i;
        if i.unnormalized_coordinates != 0 { return vk::Result::ERROR_FEATURE_NOT_PRESENT }
        let one = 1f32.to_bits();
        let wrap = |m| match m { vk::SamplerAddressMode::REPEAT => Wrap::Repeat, vk::SamplerAddressMode::MIRRORED_REPEAT => Wrap::Mirror, vk::SamplerAddressMode::CLAMP_TO_BORDER => Wrap::Border, _ => Wrap::Clamp };
        *o = new(SamplerInfo {
            mag_linear: i.mag_filter == vk::Filter::LINEAR, min_linear: i.min_filter == vk::Filter::LINEAR, mip_linear: i.mipmap_mode == vk::SamplerMipmapMode::LINEAR, wrap: [wrap(i.address_mode_u), wrap(i.address_mode_v)],
            border: match i.border_color { vk::BorderColor::FLOAT_OPAQUE_BLACK => [0, 0, 0, one], vk::BorderColor::FLOAT_OPAQUE_WHITE => [one; 4], vk::BorderColor::INT_OPAQUE_BLACK => [0, 0, 0, 1], vk::BorderColor::INT_OPAQUE_WHITE => [1; 4], _ => [0; 4] },
            bias: i.mip_lod_bias.to_bits(), min_lod: i.min_lod.to_bits(), max_lod: i.max_lod.to_bits(),
        });
        OK
    }
    fn vkDestroySampler(d: vk::Device, s: vk::Sampler, a: Alloc) { free::<SamplerInfo>(s) }
    fn vkCreateSamplerYcbcrConversion(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::SamplerYcbcrConversion) -> vk::Result { vk::Result::ERROR_FEATURE_NOT_PRESENT }
    fn vkDestroySamplerYcbcrConversion(d: vk::Device, s: vk::SamplerYcbcrConversion, a: Alloc) {}

    fn vkCreateRenderPass(d: vk::Device, i: *const vk::RenderPassCreateInfo<'static>, a: Alloc, o: *mut vk::RenderPass) -> vk::Result {
        let i = &*i;
        *o = new(RenderPass { attachments: list(i.p_attachments, i.attachment_count).to_vec(), subpasses: list(i.p_subpasses, i.subpass_count).iter().map(|s| Subpass {
            color: list(s.p_color_attachments, s.color_attachment_count).iter().map(|r| r.attachment).collect(), ds: s.p_depth_stencil_attachment.as_ref().map_or(vk::ATTACHMENT_UNUSED, |r| r.attachment),
        }).collect() });
        OK
    }
    fn vkDestroyRenderPass(d: vk::Device, r: vk::RenderPass, a: Alloc) { free::<RenderPass>(r) }
    fn vkGetRenderAreaGranularity(d: vk::Device, r: vk::RenderPass, o: *mut vk::Extent2D) { *o = vk::Extent2D { width: 1, height: 1 } }
    fn vkCreateFramebuffer(d: vk::Device, i: *const vk::FramebufferCreateInfo<'static>, a: Alloc, o: *mut vk::Framebuffer) -> vk::Result {
        let i = &*i;
        *o = new(Framebuffer { views: list(i.p_attachments, i.attachment_count).iter().map(|v| raw(*v)).collect(), w: i.width, h: i.height }); OK
    }
    fn vkDestroyFramebuffer(d: vk::Device, f: vk::Framebuffer, a: Alloc) { free::<Framebuffer>(f) }

    fn vkCreateWin32SurfaceKHR(i: vk::Instance, c: *const vk::Win32SurfaceCreateInfoKHR<'static>, a: Alloc, o: *mut vk::SurfaceKHR) -> vk::Result { *o = new::<isize, _>((*c).hwnd); OK }
    fn vkDestroySurfaceKHR(i: vk::Instance, s: vk::SurfaceKHR, a: Alloc) { free::<isize>(s) }
    fn vkGetPhysicalDeviceWin32PresentationSupportKHR(p: vk::PhysicalDevice, q: u32) -> vk::Bool32 { 1 }
    fn vkGetPhysicalDeviceSurfaceSupportKHR(p: vk::PhysicalDevice, q: u32, s: vk::SurfaceKHR, o: *mut vk::Bool32) -> vk::Result { *o = 1; OK }
    fn vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p: vk::PhysicalDevice, s: vk::SurfaceKHR, o: *mut vk::SurfaceCapabilitiesKHR) -> vk::Result {
        let Some((width, height)) = wsi::size(*at::<isize>(s)) else { return vk::Result::ERROR_SURFACE_LOST_KHR };
        let e = vk::Extent2D { width, height };
        *o = vk::SurfaceCapabilitiesKHR {
            min_image_count: 2, max_image_count: 8, current_extent: e, min_image_extent: e, max_image_extent: e, max_image_array_layers: 1,
            supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY, current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY, supported_composite_alpha: vk::CompositeAlphaFlagsKHR::OPAQUE,
            supported_usage_flags: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED,
        };
        OK
    }
    fn vkGetPhysicalDeviceSurfaceFormatsKHR(p: vk::PhysicalDevice, s: vk::SurfaceKHR, n: *mut u32, o: *mut vk::SurfaceFormatKHR) -> vk::Result {
        fill(&[vk::Format::B8G8R8A8_UNORM, vk::Format::R8G8B8A8_UNORM].map(|format| vk::SurfaceFormatKHR { format, color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR }), n, o)
    }
    fn vkGetPhysicalDeviceSurfacePresentModesKHR(p: vk::PhysicalDevice, s: vk::SurfaceKHR, n: *mut u32, o: *mut vk::PresentModeKHR) -> vk::Result { fill(&[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX], n, o) }
    fn vkGetPhysicalDevicePresentRectanglesKHR(p: vk::PhysicalDevice, s: vk::SurfaceKHR, n: *mut u32, o: *mut vk::Rect2D) -> vk::Result {
        let (width, height) = wsi::size(*at::<isize>(s)).unwrap_or((0, 0));
        fill(&[vk::Rect2D { offset: Default::default(), extent: vk::Extent2D { width, height } }], n, o)
    }
    fn vkGetDeviceGroupPresentCapabilitiesKHR(d: vk::Device, o: *mut vk::DeviceGroupPresentCapabilitiesKHR<'static>) -> vk::Result { (*o).present_mask = [0; 32]; (*o).present_mask[0] = 1; (*o).modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL; OK }
    fn vkGetDeviceGroupSurfacePresentModesKHR(d: vk::Device, s: vk::SurfaceKHR, o: *mut vk::DeviceGroupPresentModeFlagsKHR) -> vk::Result { *o = vk::DeviceGroupPresentModeFlagsKHR::LOCAL; OK }
    fn vkCreateSwapchainKHR(d: vk::Device, i: *const vk::SwapchainCreateInfoKHR<'static>, a: Alloc, o: *mut vk::SwapchainKHR) -> vk::Result {
        let i = &*i;
        let Some(fmt) = format::info(i.image_format) else { return vk::Result::ERROR_FORMAT_NOT_SUPPORTED };
        let mut s = Swapchain { images: vec![], mems: vec![], hwnd: *at::<isize>(i.surface), next: 0, busy: Arc::new((0..i.min_image_count.max(2)).map(|_| AtomicBool::new(false)).collect()) };
        for _ in 0..i.min_image_count.max(2) {
            let mut img = Image { fmt, w: i.image_extent.width, h: i.image_extent.height, d: 1, levels: 1, layers: 1, mem: std::ptr::null_mut() };
            let mut m = vk::DeviceMemory::null();
            let r = vkAllocateMemory(d, &vk::MemoryAllocateInfo { allocation_size: img.size(), ..Default::default() }, a, &mut m);
            if r != OK { return r }
            img.mem = at::<Memory>(m).ptr;
            queue::PRIVATE.lock().unwrap_or_else(|e| e.into_inner()).push((img.mem as usize, img.mem as usize + img.size() as usize));
            s.images.push(new(img)); s.mems.push(m);
        }
        *o = new(s); OK
    }
    fn vkDestroySwapchainKHR(d: vk::Device, s: vk::SwapchainKHR, a: Alloc) {
        if s.is_null() { return }
        queue::idle();
        let w: &mut Swapchain = at(s);
        for i in &w.images { let m = at::<Image>(*i).mem as usize; queue::PRIVATE.lock().unwrap_or_else(|e| e.into_inner()).retain(|r| r.0 != m); free::<Image>(*i) }
        for m in &w.mems { vkFreeMemory(d, *m, a) }
        free::<Swapchain>(s)
    }
    fn vkGetSwapchainImagesKHR(d: vk::Device, s: vk::SwapchainKHR, n: *mut u32, o: *mut vk::Image) -> vk::Result { fill(&at::<Swapchain>(s).images, n, o) }
    fn vkAcquireNextImageKHR(d: vk::Device, s: vk::SwapchainKHR, t: u64, sem: vk::Semaphore, f: vk::Fence, o: *mut u32) -> vk::Result {
        let s: &mut Swapchain = at(s);
        if !queue::wait(t, || !s.busy[s.next as usize].load(SeqCst)) { return if t == 0 { vk::Result::NOT_READY } else { vk::Result::TIMEOUT } }
        *o = s.next; s.next = (s.next + 1) % s.images.len() as u32;
        if !f.is_null() { at::<AtomicBool>(f).store(true, SeqCst) }
        OK
    }
    fn vkAcquireNextImage2KHR(d: vk::Device, i: *const vk::AcquireNextImageInfoKHR<'static>, o: *mut u32) -> vk::Result { vkAcquireNextImageKHR(d, (*i).swapchain, (*i).timeout, (*i).semaphore, (*i).fence, o) }
    fn vkQueuePresentKHR(q: vk::Queue, i: *const vk::PresentInfoKHR<'static>) -> vk::Result {
        let i = &*i;
        let mut all = OK;
        for k in 0..i.swapchain_count as usize {
            let s: &mut Swapchain = at(*i.p_swapchains.add(k));
            let n = *i.p_image_indices.add(k) as usize;
            let (img, handle, hwnd, busy): (&Image, _, _, _) = (at(s.images[n]), s.images[n], s.hwnd, s.busy.clone());
            busy[n].store(true, SeqCst);
            SUBMIT.push(vec![], move || {
                let img: &Image = at(handle);
                OUTPUT.push(vec![(img.mem as usize, img.mem as usize + img.size() as usize)], move || {
                    PRESENT.push(vec![], move || { wsi::present(hwnd, at(handle)); busy[n].store(false, SeqCst); queue::signal() })
                })
            });
            let r = match wsi::size(s.hwnd) { Some(e) if e == (img.w, img.h) => OK, Some(_) => vk::Result::ERROR_OUT_OF_DATE_KHR, None => vk::Result::ERROR_SURFACE_LOST_KHR };
            if !i.p_results.is_null() { *i.p_results.add(k) = r }
            if r != OK { all = r }
        }
        all
    }

    fn vkCreateFence(d: vk::Device, i: *const vk::FenceCreateInfo<'static>, a: Alloc, o: *mut vk::Fence) -> vk::Result { *o = new(AtomicBool::new((*i).flags.contains(vk::FenceCreateFlags::SIGNALED))); OK }
    fn vkDestroyFence(d: vk::Device, f: vk::Fence, a: Alloc) { free::<AtomicBool>(f) }
    fn vkResetFences(d: vk::Device, n: u32, f: *const vk::Fence) -> vk::Result { for f in list(f, n) { at::<AtomicBool>(*f).store(false, SeqCst) } OK }
    fn vkGetFenceStatus(d: vk::Device, f: vk::Fence) -> vk::Result { if at::<AtomicBool>(f).load(SeqCst) { OK } else { vk::Result::NOT_READY } }
    fn vkWaitForFences(d: vk::Device, n: u32, f: *const vk::Fence, all: vk::Bool32, timeout: u64) -> vk::Result {
        let set = |f: &vk::Fence| at::<AtomicBool>(*f).load(SeqCst);
        let done = queue::wait(timeout, || LOST.load(SeqCst) || if all != 0 { list(f, n).iter().all(set) } else { list(f, n).iter().any(set) });
        if LOST.load(SeqCst) { vk::Result::ERROR_DEVICE_LOST } else if done { OK } else { vk::Result::TIMEOUT }
    }
    fn vkCreateSemaphore(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::Semaphore) -> vk::Result { *o = new(0u64); OK }
    fn vkDestroySemaphore(d: vk::Device, s: vk::Semaphore, a: Alloc) { free::<u64>(s) }
    fn vkCreateEvent(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::Event) -> vk::Result { *o = new(AtomicBool::new(false)); OK }
    fn vkDestroyEvent(d: vk::Device, e: vk::Event, a: Alloc) { free::<AtomicBool>(e) }
    fn vkGetEventStatus(d: vk::Device, e: vk::Event) -> vk::Result { if at::<AtomicBool>(e).load(SeqCst) { vk::Result::EVENT_SET } else { vk::Result::EVENT_RESET } }
    fn vkSetEvent(d: vk::Device, e: vk::Event) -> vk::Result { at::<AtomicBool>(e).store(true, SeqCst); queue::signal(); OK }
    fn vkResetEvent(d: vk::Device, e: vk::Event) -> vk::Result { at::<AtomicBool>(e).store(false, SeqCst); OK }
    fn vkCreateQueryPool(d: vk::Device, i: *const vk::QueryPoolCreateInfo<'static>, a: Alloc, o: *mut vk::QueryPool) -> vk::Result { *o = new(vec![false; (*i).query_count as usize]); OK }
    fn vkDestroyQueryPool(d: vk::Device, q: vk::QueryPool, a: Alloc) { free::<Vec<bool>>(q) }
    fn vkGetQueryPoolResults(d: vk::Device, q: vk::QueryPool, a: u32, n: u32, len: usize, p: *mut u8, stride: u64, f: vk::QueryResultFlags) -> vk::Result {
        if f.contains(vk::QueryResultFlags::WAIT) { queue::idle() }
        if write_queries(at::<Vec<bool>>(q), a, n, p, len, stride, f) { OK } else { vk::Result::NOT_READY }
    }

    fn vkCreateShaderModule(d: vk::Device, i: *const vk::ShaderModuleCreateInfo<'static>, a: Alloc, o: *mut vk::ShaderModule) -> vk::Result {
        let code = list((*i).p_code, ((*i).code_size / 4) as u32);
        // Parse failures surface at pipeline creation, where Vulkan has a way to report them.
        let m = guard("shader module", || Module::parse(code).map(Arc::new).map_err(|e| format!("{e:?}"))).ok_or_else(|| "invalid shader module".to_string());
        *o = new::<Result<Arc<Module>, String>, _>(m); OK
    }
    fn vkDestroyShaderModule(d: vk::Device, m: vk::ShaderModule, a: Alloc) { free::<Result<Arc<Module>, String>>(m) }
    fn vkCreatePipelineCache(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::PipelineCache) -> vk::Result { *o = new(0u64); OK }
    fn vkDestroyPipelineCache(d: vk::Device, c: vk::PipelineCache, a: Alloc) { free::<u64>(c) }
    fn vkGetPipelineCacheData(d: vk::Device, c: vk::PipelineCache, n: *mut usize, p: *mut c_void) -> vk::Result {
        let mut h = [0u8; 32];
        let [vendor, device] = ids();
        for (k, v) in [32u32, 1, vendor, device].iter().enumerate() { h[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes()) }
        h[16..].copy_from_slice(b"vulkan-npu-00001");
        if p.is_null() { *n = 32; return OK }
        if *n < 32 { *n = 0; return vk::Result::INCOMPLETE }
        std::ptr::copy_nonoverlapping(h.as_ptr(), p as *mut u8, 32); *n = 32; OK
    }
    fn vkMergePipelineCaches(d: vk::Device, c: vk::PipelineCache, n: u32, s: *const vk::PipelineCache) -> vk::Result { OK }
    fn vkCreateGraphicsPipelines(d: vk::Device, c: vk::PipelineCache, n: u32, i: *const vk::GraphicsPipelineCreateInfo<'static>, a: Alloc, o: *mut vk::Pipeline) -> vk::Result {
        let mut r = OK;
        for (k, i) in list(i, n).iter().enumerate() {
            let p = guard("pipeline creation", || graphics_pipeline(i));
            if p.is_none() { r = vk::Result::ERROR_UNKNOWN }
            *o.add(k) = p.unwrap_or(vk::Pipeline::null());
        }
        r
    }
    fn vkCreateComputePipelines(d: vk::Device, c: vk::PipelineCache, n: u32, i: *const vk::ComputePipelineCreateInfo<'static>, a: Alloc, o: *mut vk::Pipeline) -> vk::Result {
        let mut r = OK;
        for (k, i) in list(i, n).iter().enumerate() {
            let p = guard("pipeline creation", || Ok(new(Pipe::Compute(Mutex::new(stage(&i.stage, COMPUTE)?)))));
            if p.is_none() { r = vk::Result::ERROR_UNKNOWN }
            *o.add(k) = p.unwrap_or(vk::Pipeline::null());
        }
        r
    }
    fn vkDestroyPipeline(d: vk::Device, p: vk::Pipeline, a: Alloc) { free::<Pipe>(p) }
    fn vkCreatePipelineLayout(d: vk::Device, i: *const vk::PipelineLayoutCreateInfo<'static>, a: Alloc, o: *mut vk::PipelineLayout) -> vk::Result { *o = new(0u64); OK }
    fn vkDestroyPipelineLayout(d: vk::Device, l: vk::PipelineLayout, a: Alloc) { free::<u64>(l) }

    fn vkCreateDescriptorSetLayout(d: vk::Device, i: *const vk::DescriptorSetLayoutCreateInfo<'static>, a: Alloc, o: *mut vk::DescriptorSetLayout) -> vk::Result {
        let all = list((*i).p_bindings, (*i).binding_count);
        let fixed = |t| matches!(t, vk::DescriptorType::SAMPLER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER);
        *o = new(SetLayout {
            bindings: all.iter().map(|b| (b.binding, (b.descriptor_type, b.descriptor_count))).collect(),
            samplers: all.iter().filter(|b| fixed(b.descriptor_type) && !b.p_immutable_samplers.is_null()).flat_map(|b| (0..b.descriptor_count).map(|k| ((b.binding, k), *b.p_immutable_samplers.add(k as usize)))).collect(),
        }); OK
    }
    fn vkDestroyDescriptorSetLayout(d: vk::Device, l: vk::DescriptorSetLayout, a: Alloc) { free::<SetLayout>(l) }
    fn vkGetDescriptorSetLayoutSupport(d: vk::Device, i: *const c_void, o: *mut vk::DescriptorSetLayoutSupport<'static>) { (*o).supported = 1 }
    fn vkCreateDescriptorPool(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::DescriptorPool) -> vk::Result { *o = new(Pool { sets: vec![] }); OK }
    fn vkResetDescriptorPool(d: vk::Device, p: vk::DescriptorPool, f: u32) -> vk::Result { for s in at::<Pool>(p).sets.drain(..) { drop(Box::from_raw(s)) } OK }
    fn vkDestroyDescriptorPool(d: vk::Device, p: vk::DescriptorPool, a: Alloc) { if !p.is_null() { let _ = vkResetDescriptorPool(d, p, 0); free::<Pool>(p) } }
    fn vkAllocateDescriptorSets(d: vk::Device, i: *const vk::DescriptorSetAllocateInfo<'static>, o: *mut vk::DescriptorSet) -> vk::Result {
        for (k, l) in list((*i).p_set_layouts, (*i).descriptor_set_count).iter().enumerate() {
            let layout = at::<SetLayout>(*l).clone();
            let imgs = layout.samplers.iter().map(|(k, s)| (*k, vk::DescriptorImageInfo { sampler: *s, ..Default::default() })).collect();
            let h: vk::DescriptorSet = new(Set { layout, bufs: HashMap::new(), imgs });
            at::<Pool>((*i).descriptor_pool).sets.push(raw(h));
            *o.add(k) = h;
        }
        OK
    }
    fn vkFreeDescriptorSets(d: vk::Device, p: vk::DescriptorPool, n: u32, s: *const vk::DescriptorSet) -> vk::Result {
        for s in list(s, n) { at::<Pool>(p).sets.retain(|x| *x != raw(*s)); free::<Set>(*s) } OK
    }
    fn vkUpdateDescriptorSets(d: vk::Device, n: u32, w: *const vk::WriteDescriptorSet<'static>, m: u32, c: *const vk::CopyDescriptorSet<'static>) {
        for w in list(w, n) {
            let s: &mut Set = at(w.dst_set);
            for k in 0..w.descriptor_count {
                let p = if !matches!(w.descriptor_type, vk::DescriptorType::SAMPLER | vk::DescriptorType::COMBINED_IMAGE_SAMPLER | vk::DescriptorType::SAMPLED_IMAGE) { w.p_buffer_info.wrapping_add(k as usize) as *const c_void } else { w.p_image_info.wrapping_add(k as usize) as *const c_void };
                describe(s, slot(s, w.dst_binding, w.dst_array_element + k), w.descriptor_type, p);
            }
        }
        for c in list(c, m) {
            for k in 0..c.descriptor_count {
                let s: &Set = at(c.src_set);
                let from = slot(s, c.src_binding, c.src_array_element + k);
                let (b, i) = (s.bufs.get(&from).copied(), s.imgs.get(&from).copied());
                let t: &mut Set = at(c.dst_set);
                let to = slot(t, c.dst_binding, c.dst_array_element + k);
                if let Some(b) = b { t.bufs.insert(to, b); }
                if let Some(i) = i { t.imgs.insert(to, i); }
            }
        }
    }
    fn vkCreateDescriptorUpdateTemplate(d: vk::Device, i: *const vk::DescriptorUpdateTemplateCreateInfo<'static>, a: Alloc, o: *mut vk::DescriptorUpdateTemplate) -> vk::Result { *o = new(list((*i).p_descriptor_update_entries, (*i).descriptor_update_entry_count).to_vec()); OK }
    fn vkDestroyDescriptorUpdateTemplate(d: vk::Device, t: vk::DescriptorUpdateTemplate, a: Alloc) { free::<Vec<vk::DescriptorUpdateTemplateEntry>>(t) }
    fn vkUpdateDescriptorSetWithTemplate(d: vk::Device, s: vk::DescriptorSet, t: vk::DescriptorUpdateTemplate, p: *const u8) {
        let s: &mut Set = at(s);
        for e in at::<Vec<vk::DescriptorUpdateTemplateEntry>>(t).iter() { for k in 0..e.descriptor_count {
            describe(s, slot(s, e.dst_binding, e.dst_array_element + k), e.descriptor_type, p.add(e.offset + k as usize * e.stride) as *const c_void)
        } }
    }

    fn vkCreateCommandPool(d: vk::Device, i: *const c_void, a: Alloc, o: *mut vk::CommandPool) -> vk::Result { *o = new(CmdPool { bufs: vec![] }); OK }
    fn vkDestroyCommandPool(d: vk::Device, p: vk::CommandPool, a: Alloc) { if !p.is_null() { for c in at::<CmdPool>(p).bufs.drain(..) { drop(Box::from_raw(c.as_raw() as *mut Obj<Recording>)) } free::<CmdPool>(p) } }
    fn vkResetCommandPool(d: vk::Device, p: vk::CommandPool, f: u32) -> vk::Result { for c in &at::<CmdPool>(p).bufs { *cmd(*c) = Default::default() } OK }
    fn vkTrimCommandPool(d: vk::Device, p: vk::CommandPool, f: u32) {}
    fn vkAllocateCommandBuffers(d: vk::Device, i: *const vk::CommandBufferAllocateInfo<'static>, o: *mut vk::CommandBuffer) -> vk::Result {
        for k in 0..(*i).command_buffer_count { let c = vk::CommandBuffer::from_raw(obj(Recording::default()) as u64); at::<CmdPool>((*i).command_pool).bufs.push(c); *o.add(k as usize) = c }
        OK
    }
    fn vkFreeCommandBuffers(d: vk::Device, p: vk::CommandPool, n: u32, c: *const vk::CommandBuffer) {
        for c in list(c, n) { if c.is_null() { continue } at::<CmdPool>(p).bufs.retain(|x| x != c); drop(Box::from_raw(c.as_raw() as *mut Obj<Recording>)) }
    }
    fn vkBeginCommandBuffer(c: vk::CommandBuffer, i: *const c_void) -> vk::Result { *cmd(c) = Default::default(); OK }
    fn vkEndCommandBuffer(c: vk::CommandBuffer) -> vk::Result { OK }
    fn vkResetCommandBuffer(c: vk::CommandBuffer, f: u32) -> vk::Result { *cmd(c) = Default::default(); OK }
    fn vkCmdBindPipeline(c: vk::CommandBuffer, b: vk::PipelineBindPoint, p: vk::Pipeline) { if b == vk::PipelineBindPoint::COMPUTE { cmd(c).pipe = Some(raw(p)) } else { cmd(c).gfx = Some(raw(p)) } }
    fn vkCmdBindDescriptorSets(c: vk::CommandBuffer, b: vk::PipelineBindPoint, l: vk::PipelineLayout, first: u32, n: u32, s: *const vk::DescriptorSet, dn: u32, dy: *const u32) {
        let mut dy = list(dy, dn).iter().copied();
        for (k, s) in list(s, n).iter().enumerate() {
            let count: u32 = at::<Set>(*s).layout.bindings.values().filter(|b| matches!(b.0, vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)).map(|b| b.1).sum();
            let offs = dy.by_ref().take(count as usize).collect();
            let r = cmd(c);
            if b == vk::PipelineBindPoint::COMPUTE { &mut r.sets } else { &mut r.gsets }.insert(first + k as u32, (raw(*s), offs));
        }
    }
    fn vkCmdPushConstants(c: vk::CommandBuffer, l: vk::PipelineLayout, f: vk::ShaderStageFlags, off: u32, n: u32, p: *const u8) {
        let v = &mut cmd(c).push;
        let end = (off + n).div_ceil(4) as usize;
        if v.len() < end { v.resize(end, 0) }
        std::ptr::copy_nonoverlapping(p, (v.as_mut_ptr() as *mut u8).add(off as usize), n as usize);
    }
    fn vkCmdDispatch(c: vk::CommandBuffer, x: u32, y: u32, z: u32) { vkCmdDispatchBase(c, 0, 0, 0, x, y, z) }
    fn vkCmdDispatchBase(c: vk::CommandBuffer, bx: u32, by: u32, bz: u32, x: u32, y: u32, z: u32) {
        let r = cmd(c);
        if let Some(pipe) = r.pipe { r.cmds.push(Cmd::Dispatch { pipe, sets: r.sets.clone(), push: r.push.clone(), base: [bx, by, bz], groups: [x, y, z], indirect: None }) }
    }
    fn vkCmdDispatchIndirect(c: vk::CommandBuffer, b: vk::Buffer, off: u64) {
        let r = cmd(c);
        if let Some(pipe) = r.pipe { r.cmds.push(Cmd::Dispatch { pipe, sets: r.sets.clone(), push: r.push.clone(), base: [0; 3], groups: [0; 3], indirect: Some((raw(b), off)) }) }
    }
    fn vkCmdCopyBuffer(c: vk::CommandBuffer, s: vk::Buffer, d: vk::Buffer, n: u32, r: *const vk::BufferCopy) { for r in list(r, n) { cmd(c).cmds.push(Cmd::Copy(raw(s), raw(d), *r)) } }
    fn vkCmdUpdateBuffer(c: vk::CommandBuffer, d: vk::Buffer, off: u64, n: u64, p: *const u8) { cmd(c).cmds.push(Cmd::Update(raw(d), off, list(p, n as u32).to_vec())) }
    fn vkCmdFillBuffer(c: vk::CommandBuffer, d: vk::Buffer, off: u64, n: u64, v: u32) { cmd(c).cmds.push(Cmd::Fill(raw(d), off, n, v)) }
    // Commands run strictly in order, so barriers have nothing to do.
    fn vkCmdPipelineBarrier(c: vk::CommandBuffer, a: u32, b: u32, f: u32, n1: u32, p1: *const c_void, n2: u32, p2: *const c_void, n3: u32, p3: *const c_void) {}
    fn vkCmdWaitEvents(c: vk::CommandBuffer, n: u32, e: *const vk::Event, a: u32, b: u32, n1: u32, p1: *const c_void, n2: u32, p2: *const c_void, n3: u32, p3: *const c_void) { for e in list(e, n) { cmd(c).cmds.push(Cmd::Wait(raw(*e))) } }
    fn vkCmdSetEvent(c: vk::CommandBuffer, e: vk::Event, s: u32) { cmd(c).cmds.push(Cmd::Event(raw(e), true)) }
    fn vkCmdResetEvent(c: vk::CommandBuffer, e: vk::Event, s: u32) { cmd(c).cmds.push(Cmd::Event(raw(e), false)) }
    fn vkCmdResetQueryPool(c: vk::CommandBuffer, q: vk::QueryPool, a: u32, n: u32) { cmd(c).cmds.push(Cmd::ResetQueries(raw(q), a, n)) }
    fn vkCmdBeginQuery(c: vk::CommandBuffer, q: vk::QueryPool, i: u32, f: u32) {}
    fn vkCmdEndQuery(c: vk::CommandBuffer, q: vk::QueryPool, i: u32) { cmd(c).cmds.push(Cmd::Query(raw(q), i)) }
    fn vkCmdWriteTimestamp(c: vk::CommandBuffer, s: u32, q: vk::QueryPool, i: u32) { cmd(c).cmds.push(Cmd::Query(raw(q), i)) }
    fn vkCmdCopyQueryPoolResults(c: vk::CommandBuffer, q: vk::QueryPool, a: u32, n: u32, d: vk::Buffer, off: u64, stride: u64, f: vk::QueryResultFlags) { cmd(c).cmds.push(Cmd::CopyQueries(raw(q), a, n, raw(d), off, stride, f)) }
    fn vkCmdSetDeviceMask(c: vk::CommandBuffer, m: u32) {}
    fn vkCmdExecuteCommands(c: vk::CommandBuffer, n: u32, s: *const vk::CommandBuffer) { for s in list(s, n) { cmd(c).cmds.push(Cmd::Execute(*s)) } }

    fn vkCmdBeginRenderPass(c: vk::CommandBuffer, i: *const vk::RenderPassBeginInfo<'static>, s: vk::SubpassContents) { begin(c, &*i) }
    fn vkCmdNextSubpass(c: vk::CommandBuffer, s: vk::SubpassContents) { pipelined(c, |p| { p.sub += 1; Ok(()) }) }
    fn vkCmdEndRenderPass(c: vk::CommandBuffer) { pipelined(c, |p| { p.rp = std::ptr::null_mut(); Ok(()) }) }
    fn vkCmdBindVertexBuffers(c: vk::CommandBuffer, first: u32, n: u32, b: *const vk::Buffer, o: *const u64) {
        for (k, (b, o)) in list(b, n).iter().zip(list(o, n)).enumerate() { let v = &mut cmd(c).vbs; let k = first + k as u32; v.retain(|x| x.0 != k); v.push((k, raw(*b), *o)) }
    }
    fn vkCmdBindIndexBuffer(c: vk::CommandBuffer, b: vk::Buffer, o: u64, t: vk::IndexType) { cmd(c).ib = Some((raw(b), o, t)) }
    fn vkCmdSetViewport(c: vk::CommandBuffer, f: u32, n: u32, v: *const vk::Viewport) { if f == 0 && n > 0 { cmd(c).dynamic.viewport = *v } }
    fn vkCmdSetScissor(c: vk::CommandBuffer, f: u32, n: u32, v: *const vk::Rect2D) { if f == 0 && n > 0 { cmd(c).dynamic.scissor = *v } }
    fn vkCmdSetLineWidth(c: vk::CommandBuffer, w: f32) { cmd(c).dynamic.line_width = w }
    fn vkCmdSetDepthBias(c: vk::CommandBuffer, k: f32, l: f32, s: f32) { cmd(c).dynamic.bias = [k, l, s] }
    fn vkCmdSetBlendConstants(c: vk::CommandBuffer, k: *const [f32; 4]) { cmd(c).dynamic.blend = *k }
    fn vkCmdSetDepthBounds(c: vk::CommandBuffer, a: f32, b: f32) {}
    fn vkCmdSetStencilCompareMask(c: vk::CommandBuffer, f: u32, v: u32) { for k in 0..2 { if f >> k & 1 == 1 { cmd(c).dynamic.compare[k] = v } } }
    fn vkCmdSetStencilWriteMask(c: vk::CommandBuffer, f: u32, v: u32) { for k in 0..2 { if f >> k & 1 == 1 { cmd(c).dynamic.write[k] = v } } }
    fn vkCmdSetStencilReference(c: vk::CommandBuffer, f: u32, v: u32) { for k in 0..2 { if f >> k & 1 == 1 { cmd(c).dynamic.reference[k] = v } } }
    fn vkCmdDraw(c: vk::CommandBuffer, n: u32, i: u32, f: u32, fi: u32) { draw(c, false, Args::Direct([n, i, f, 0, fi])) }
    fn vkCmdDrawIndexed(c: vk::CommandBuffer, n: u32, i: u32, f: u32, o: i32, fi: u32) { draw(c, true, Args::Direct([n, i, f, o as u32, fi])) }
    fn vkCmdDrawIndirect(c: vk::CommandBuffer, b: vk::Buffer, off: u64, n: u32, stride: u32) { draw(c, false, Args::Indirect { buf: raw(b), off, n, stride }) }
    fn vkCmdDrawIndexedIndirect(c: vk::CommandBuffer, b: vk::Buffer, off: u64, n: u32, stride: u32) { draw(c, true, Args::Indirect { buf: raw(b), off, n, stride }) }
    fn vkCmdCopyBufferToImage(c: vk::CommandBuffer, b: vk::Buffer, i: vk::Image, l: vk::ImageLayout, n: u32, r: *const vk::BufferImageCopy) { for r in list(r, n) { let (b, i, r) = (raw(b), raw(i), *r); host(c, move |_| copy_buffer_image(b, i, &r, true)) } }
    fn vkCmdCopyImageToBuffer(c: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, b: vk::Buffer, n: u32, r: *const vk::BufferImageCopy) { for r in list(r, n) { let (b, i, r) = (raw(b), raw(i), *r); host(c, move |_| copy_buffer_image(b, i, &r, false)) } }
    fn vkCmdCopyImage(c: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, d: vk::Image, dl: vk::ImageLayout, n: u32, r: *const vk::ImageCopy) { for r in list(r, n) { let (s, d, r) = (raw(s), raw(d), *r); host(c, move |_| { copy_image(s, d, &r); Ok(()) }) } }
    fn vkCmdBlitImage(c: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, d: vk::Image, dl: vk::ImageLayout, n: u32, r: *const vk::ImageBlit, f: vk::Filter) {
        for r in list(r, n) {
            let (s, d, r) = (raw(s), raw(d), *r);
            host(c, move |_| {
                let v = |i, l: vk::ImageSubresourceLayers, o: [vk::Offset3D; 2]| level(i, l.mip_level, l.base_array_layer + o[0].z.min(o[1].z) as u32, l.layer_count.max(o[0].z.abs_diff(o[1].z)));
                gfx::blit(&v(s, r.src_subresource, r.src_offsets), &v(d, r.dst_subresource, r.dst_offsets), r.src_offsets, r.dst_offsets, f == vk::Filter::LINEAR);
                Ok(())
            })
        }
    }
    fn vkCmdResolveImage(c: vk::CommandBuffer, s: vk::Image, sl: vk::ImageLayout, d: vk::Image, dl: vk::ImageLayout, n: u32, r: *const vk::ImageResolve) {}
    fn vkCmdClearColorImage(c: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, v: *const vk::ClearColorValue, n: u32, r: *const vk::ImageSubresourceRange) { clear_image(c, i, vk::ClearValue { color: *v }, list(r, n)) }
    fn vkCmdClearDepthStencilImage(c: vk::CommandBuffer, i: vk::Image, l: vk::ImageLayout, v: *const vk::ClearDepthStencilValue, n: u32, r: *const vk::ImageSubresourceRange) { clear_image(c, i, vk::ClearValue { depth_stencil: *v }, list(r, n)) }
    fn vkCmdClearAttachments(c: vk::CommandBuffer, n: u32, a: *const vk::ClearAttachment, m: u32, r: *const vk::ClearRect) {
        let (a, r) = (list(a, n).to_vec(), list(r, m).to_vec());
        pipelined(c, move |p| {
            let s = p.subpass()?;
            for a in &a {
                let k = if a.aspect_mask.contains(vk::ImageAspectFlags::COLOR) { s.color.get(a.color_attachment as usize).copied().unwrap_or(u32::MAX) } else { s.ds };
                if let Some(v) = p.view(k) { for r in &r { gfx::clear(v, a.aspect_mask, &a.clear_value, r.rect) } }
            }
            Ok(())
        })
    }
}
