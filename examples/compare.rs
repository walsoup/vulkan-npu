//! Runs the same compute shaders through the ordinary Vulkan loader on the NPU and on a reference
//! GPU, and compares the results. Usage: compare [filter]
use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

type Dev = (ash::Device, vk::Queue, vk::PhysicalDeviceMemoryProperties);

struct Case { name: &'static str, spv: Vec<u32>, bufs: Vec<Vec<u32>>, uniform: Option<Vec<u32>>, push: Vec<u32>, groups: [u32; 3], out: usize, tol: Option<f32>, sort: bool }

fn wgsl(src: &str) -> Vec<u32> {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
    naga::back::spv::write_vec(&m, &info, &Default::default(), None).unwrap()
}

unsafe fn run(d: &Dev, c: &Case) -> Result<(Vec<u32>, f64, f64), vk::Result> { unsafe {
    let (dev, queue, mp) = d;
    let mk = |data: &[u32], usage| -> Result<(vk::Buffer, vk::DeviceMemory, *mut u32), vk::Result> {
        let size = data.len() as u64 * 4;
        let b = dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
        let r = dev.get_buffer_memory_requirements(b);
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..mp.memory_type_count).find(|i| r.memory_type_bits >> i & 1 == 1 && mp.memory_types[*i as usize].property_flags.contains(want)).unwrap();
        let m = dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(ty), None)?;
        dev.bind_buffer_memory(b, m, 0)?;
        let p = dev.map_memory(m, 0, vk::WHOLE_SIZE, Default::default())? as *mut u32;
        p.copy_from_nonoverlapping(data.as_ptr(), data.len());
        Ok((b, m, p))
    };
    let mut bufs = vec![];
    for b in &c.bufs { bufs.push((mk(b, vk::BufferUsageFlags::STORAGE_BUFFER)?, vk::DescriptorType::STORAGE_BUFFER)) }
    if let Some(u) = &c.uniform { bufs.push((mk(u, vk::BufferUsageFlags::UNIFORM_BUFFER)?, vk::DescriptorType::UNIFORM_BUFFER)) }
    let binds: Vec<_> = bufs.iter().enumerate().map(|(i, b)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_count(1).descriptor_type(b.1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
    let sl = [dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)?];
    let pr = [vk::PushConstantRange::default().size(c.push.len() as u32 * 4).stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let mut li = vk::PipelineLayoutCreateInfo::default().set_layouts(&sl);
    if !c.push.is_empty() { li = li.push_constant_ranges(&pr) }
    let layout = dev.create_pipeline_layout(&li, None)?;
    let sm = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&c.spv), None)?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(c"main");
    let pipe = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|e| e.1)?[0];
    let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 8 }, vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 8 }];
    let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)?;
    let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&sl))?;
    let infos: Vec<_> = bufs.iter().map(|b| [vk::DescriptorBufferInfo { buffer: b.0 .0, offset: 0, range: vk::WHOLE_SIZE }]).collect();
    let writes: Vec<_> = bufs.iter().enumerate().map(|(i, b)| vk::WriteDescriptorSet::default().dst_set(set[0]).dst_binding(i as u32).descriptor_type(b.1).buffer_info(&infos[i])).collect();
    dev.update_descriptor_sets(&writes, &[]);
    let cp = dev.create_command_pool(&vk::CommandPoolCreateInfo::default(), None)?;
    let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cp).command_buffer_count(1))?;
    dev.begin_command_buffer(cb[0], &Default::default())?;
    dev.cmd_bind_pipeline(cb[0], vk::PipelineBindPoint::COMPUTE, pipe);
    dev.cmd_bind_descriptor_sets(cb[0], vk::PipelineBindPoint::COMPUTE, layout, 0, &set, &[]);
    if !c.push.is_empty() { let b: Vec<u8> = c.push.iter().flat_map(|x| x.to_le_bytes()).collect(); dev.cmd_push_constants(cb[0], layout, vk::ShaderStageFlags::COMPUTE, 0, &b) }
    dev.cmd_dispatch(cb[0], c.groups[0], c.groups[1], c.groups[2]);
    dev.end_command_buffer(cb[0])?;
    let fence = dev.create_fence(&Default::default(), None)?;
    let mut time = [0.0; 2];
    let mut result = vec![];
    for t in &mut time { // the second submit starts from the original data but hits the driver's cache
        for (b, d) in bufs.iter().zip(&c.bufs) { b.0 .2.copy_from_nonoverlapping(d.as_ptr(), d.len()) }
        let s = Instant::now();
        dev.reset_fences(&[fence])?;
        dev.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(&cb)], fence)?;
        dev.wait_for_fences(&[fence], true, u64::MAX)?;
        *t = s.elapsed().as_secs_f64() * 1e3;
        result = std::slice::from_raw_parts(bufs[c.out].0 .2, c.bufs[c.out].len()).to_vec();
    }
    dev.destroy_fence(fence, None); dev.destroy_command_pool(cp, None); dev.destroy_descriptor_pool(pool, None);
    dev.destroy_pipeline(pipe, None); dev.destroy_shader_module(sm, None); dev.destroy_pipeline_layout(layout, None); dev.destroy_descriptor_set_layout(sl[0], None);
    for b in bufs { dev.destroy_buffer(b.0 .0, None); dev.free_memory(b.0 .1, None) }
    if c.sort { result.sort() }
    Ok((result, time[0], time[1]))
} }

fn cases() -> Vec<Case> {
    let mut x = 12345u32;
    let mut rng = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
    let n = 16384;
    let ints: Vec<u32> = (0..n).map(|_| rng()).collect();
    let mixed: Vec<u32> = ints.iter().map(|x| (x >> (x % 32)).max(1)).collect();
    let fl: Vec<u32> = ints.iter().map(|x| (*x as f32 / 4e9 * 4.0 - 2.0).to_bits()).collect();
    let fl2: Vec<u32> = mixed.iter().map(|x| ((x % 1000) as f32 / 250.0 + 0.1).to_bits()).collect();
    let zero = vec![0u32; n];
    let g = [n as u32 / 64, 1, 1];
    let two = "@group(0) @binding(0) var<storage,read_write> a: array<T>; @group(0) @binding(1) var<storage,read_write> b: array<T>; @group(0) @binding(2) var<storage,read_write> o: array<T>;";
    let sh = |t: &str, body: &str| wgsl(&format!("{}\n{body}", two.replace('T', t)));
    let c = |name, spv, bufs: Vec<Vec<u32>>, tol| Case { name, spv, bufs, uniform: None, push: vec![], groups: g, out: 2, tol, sort: false };
    let mut v = vec![
        c("int hash", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            var h = a[g.x] ^ (g.x * 0x9E3779B9u);
            for (var i = 0u; i < 8u; i++) { h ^= h >> 16u; h *= 0x85ebca6bu; h ^= h >> 13u; h += (h << 5u) ^ b[g.x]; }
            o[g.x] = h; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None),
        c("uint div/mod", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            let x = a[g.x]; let y = b[g.x]; o[g.x] = (x / y) ^ ((x % y) << 1u) ^ (x / 7u) ^ (x % 1000u); }"), vec![ints.clone(), mixed.clone(), zero.clone()], None),
        c("signed div/mod", sh("i32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            let x = a[g.x]; let y = b[g.x]; o[g.x] = (x / y) + 3 * (x % y) + x / -13 + (x >> 3u) + min(x, y) + abs(x); }"), vec![ints.clone(), mixed.clone(), zero.clone()], None),
        c("collatz (break)", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            var n = a[g.x] % 1000u + 1u; var s = 0u;
            for (var i = 0u; i < 40u; i++) { if (n == 1u) { break; } if (n % 2u == 0u) { n = n / 2u; } else { n = 3u * n + 1u; } s++; }
            o[g.x] = s * 65536u + n; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None),
        c("switch/call/return", sh("i32", "fn f(x: i32, k: i32) -> i32 { if (k == 3) { return -x; } var t = array<i32,4>(5, 6, 7, 8); t[k & 3] += x; if (x > 0) { return t[(k + 1) & 3] * 2; } return t[k & 3]; }
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
            let k = a[g.x] & 7; var r = 0;
            switch k { case 0: { r = f(b[g.x], 1); } case 1, 2: { r = f(b[g.x], 3) + i32(l); } case 5: { return; } default: { r = f(-b[g.x], k); } }
            o[g.x] = r; }"), vec![ints.clone(), mixed.clone(), ints.clone()], None),
        c("in-place + 2 writes", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            o[g.x] += a[g.x]; if ((g.x & 1u) == 0u) { o[g.x] *= 3u; } o[g.x] = o[g.x] + 1u; }"), vec![ints.clone(), mixed.clone(), mixed.clone()], None),
        c("atomic histogram", wgsl("@group(0) @binding(0) var<storage,read_write> a: array<u32>; @group(0) @binding(1) var<storage,read_write> b: array<u32>; @group(0) @binding(2) var<storage,read_write> o: array<atomic<u32>>;
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { atomicAdd(&o[a[g.x] >> 24u], b[g.x] & 0xffu); }"), vec![ints.clone(), mixed.clone(), vec![0; 256]], None),
        c("float math", sh("f32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            let x = a[g.x]; let y = b[g.x]; let v = normalize(vec3<f32>(x, y, 1.0));
            o[g.x] = sin(x) * sqrt(y) + clamp(x / y, -2.0, 2.0) + dot(v, vec3<f32>(0.5, 0.25, 1.0)) + exp(-x * x) ; }"), vec![fl.clone(), fl2.clone(), zero.clone()], Some(0.005)),
        // Rounding inputs to fp16 can move a value across a step, so a few lanes may legitimately differ.
        c("float steps", sh("f32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
            let x = a[g.x]; let y = b[g.x]; o[g.x] = select(0.0, 1.0, x < y) + 2.0 * trunc(x) + 8.0 * floor(y); }"), vec![fl.clone(), fl2.clone(), zero.clone()], Some(-1.0)),
    ];
    let mut big = c("200k invocations", sh("u32", "@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) { let i = g.y * n.x * 8u + g.x; o[i] = i * i + a[i % 16384u] + g.y; }"), vec![ints.clone(), mixed.clone(), vec![0; 512 * 400]], None);
    big.groups = [64, 50, 1];
    v.push(big);
    let mut mm = c("matmul 64x64 f32", wgsl("struct P { n: u32, k: f32 } @group(0) @binding(0) var<storage,read_write> a: array<f32>; @group(0) @binding(1) var<storage,read_write> b: array<f32>; @group(0) @binding(2) var<storage,read_write> o: array<f32>; @group(0) @binding(3) var<uniform> p: P;
        @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) { var s = 0.0; for (var i = 0u; i < p.n; i++) { s += a[g.y * p.n + i] * b[i * p.n + g.x]; } o[g.y * p.n + g.x] = s * p.k; }"),
        vec![fl[..4096].to_vec(), fl2[..4096].to_vec(), vec![0; 4096]], Some(0.005));
    mm.groups = [8, 8, 1];
    mm.uniform = Some(vec![64, 0.5f32.to_bits(), 0, 0]);
    v.push(mm);
    let mut md = c("mandelbrot 256x256", sh("u32", "@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
        let c = vec2<f32>(f32(g.x), f32(g.y)) / 256.0 * vec2<f32>(3.0, 2.5) - vec2<f32>(2.25, 1.25); var z = vec2<f32>(0.0); var i = 0u;
        for (; i < 32u; i++) { if (dot(z, z) > 4.0) { break; } z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c; } o[g.y * 256u + g.x] = i; }"), vec![vec![0; 4], vec![0; 4], vec![0; 65536]], Some(-1.0));
    md.groups = [32, 32, 1];
    v.push(md);
    v.push(c("shared mem reverse", sh("u32", "var<workgroup> w: array<u32, 64>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) l: u32, @builtin(global_invocation_id) g: vec3<u32>) {
        w[l] = a[g.x]; workgroupBarrier(); o[g.x] = w[63u - l] + b[g.x]; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    v.push(c("group prefix sum", sh("u32", "var<workgroup> w: array<u32, 64>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) l: u32, @builtin(global_invocation_id) g: vec3<u32>) {
        w[l] = a[g.x]; workgroupBarrier();
        for (var d = 1u; d < 64u; d *= 2u) { var x = w[l]; if ((l & d) != 0u) { x += w[(l & ~(d * 2u - 1u)) + d - 1u]; } workgroupBarrier(); w[l] = x; workgroupBarrier(); }
        o[g.x] = w[l]; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    v.push(c("bitonic sort", sh("u32", "var<workgroup> w: array<u32, 64>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) l: u32, @builtin(global_invocation_id) g: vec3<u32>) {
        w[l] = a[g.x]; workgroupBarrier();
        for (var k = 2u; k <= 64u; k *= 2u) { for (var j = k / 2u; j > 0u; j /= 2u) {
            let p = l ^ j; let up = (l & k) == 0u; let x = w[l]; let y = w[p]; workgroupBarrier();
            if (((l < p) == up) == (x > y)) { w[l] = y; } workgroupBarrier(); } }
        o[g.x] = w[l]; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    v.push(c("shared atomics", sh("u32", "var<workgroup> n: atomic<u32>; var<workgroup> m: atomic<u32>; var<workgroup> h: array<atomic<u32>, 8>; var<workgroup> slot: array<u32, 64>;
        @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) l: u32, @builtin(global_invocation_id) g: vec3<u32>) {
        let v = a[g.x]; atomicAdd(&h[v & 7u], 1u); atomicMax(&m, v);
        if ((v & 1u) == 0u) { slot[atomicAdd(&n, 1u)] = v; } workgroupBarrier();
        // The order of slots is up to the device, so reduce them to an order-independent value.
        var s = 0u; for (var i = 0u; i < 64u; i++) { if (i < atomicLoad(&n)) { s += slot[i] * 2654435761u; } }
        o[g.x] = s ^ atomicLoad(&m) ^ (atomicLoad(&h[l & 7u]) << 8u) ^ atomicLoad(&n); }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    let mut ap = c("append counter", wgsl("@group(0) @binding(0) var<storage,read_write> a: array<u32>; @group(0) @binding(1) var<storage,read_write> n: array<atomic<u32>>; @group(0) @binding(2) var<storage,read_write> o: array<u32>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { if (a[g.x] % 3u == 0u) { o[atomicAdd(&n[1], 1u)] = a[g.x]; } }"), vec![ints.clone(), vec![0; 4], zero.clone()], None);
    ap.sort = true;
    v.push(ap);
    v.push(c("storage barrier", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
        b[g.x] = a[g.x] * 3u; storageBarrier(); workgroupBarrier(); o[g.x] = b[g.x ^ 63u] + l; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    // Must be refused at pipeline creation, not run incorrectly.
    v.push(c("REFUSE bitcast", sh("u32", "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { o[g.x] = bitcast<u32>(sqrt(f32(a[g.x]))) + b[g.x]; }"), vec![ints.clone(), mixed.clone(), zero.clone()], None));
    // Extra SPIR-V built elsewhere (glslang): needs [a, b, out] buffers and 2 words of push constants.
    if let Ok(p) = std::env::var("COMPARE_SPV") {
        let b = std::fs::read(p).unwrap();
        let mut e = c("external SPIR-V", b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(), vec![ints.clone(), mixed.clone(), zero.clone()], None);
        e.push = vec![5, 77];
        v.push(e);
    }
    v
}

fn main() { unsafe {
    let entry = ash::Entry::load().unwrap();
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    let inst = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
    let (mut npu, mut gpu) = (None, None);
    for p in inst.enumerate_physical_devices().unwrap() {
        let pr = inst.get_physical_device_properties(p);
        let name = CStr::from_ptr(pr.device_name.as_ptr()).to_string_lossy().into_owned();
        println!("device: {name}");
        let qi = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let open = || { let d = inst.create_device(p, &vk::DeviceCreateInfo::default().queue_create_infos(&qi), None).unwrap(); let q = d.get_device_queue(0, 0); (d, q, inst.get_physical_device_memory_properties(p)) };
        if name.contains("NPU") { npu = Some(open()) } else if gpu.is_none() { gpu = Some(open()) }
    }
    let npu = npu.expect("the NPU Vulkan device was not enumerated; is VK_ADD_DRIVER_FILES set?");
    let filter = std::env::args().nth(1).unwrap_or_default();
    println!("\n{:<22}{:>12}{:>10}{:>10}   result vs GPU", "shader", "NPU first", "NPU again", "GPU");
    let mut bad = 0;
    for c in cases().iter().filter(|c| c.name.contains(&filter)) {
        let (o, t1, t2) = match run(&npu, c) { Ok(r) => r, Err(e) if c.name.starts_with("REFUSE") => { println!("{:<22}refused as expected ({e:?})", c.name); continue } Err(e) => { println!("{:<22}FAILED {e:?}", c.name); bad += 1; continue } };
        let Some(gpu) = &gpu else { println!("{:<22}{t1:>10.0}ms{t2:>8.1}ms   (no reference GPU)", c.name); continue };
        let (r, _, tg) = run(gpu, c).unwrap();
        // The last bits of a float are nobody's business where fp16 is good enough.
        let same = |a: u32, b: u32| a == b || c.tol.is_some() && { let (a, b) = (f32::from_bits(a), f32::from_bits(b)); a.is_normal() && b.is_normal() && (a - b).abs() <= a.abs() * 1e-5 };
        let wrong = o.iter().zip(&r).filter(|(a, b)| !same(**a, **b)).count();
        let (ok, msg) = match c.tol {
            None => (wrong == 0, if wrong == 0 { "bit-exact".into() } else { format!("{wrong}/{} WRONG", o.len()) }),
            Some(t) if t < 0.0 => (wrong * 50 < o.len(), format!("{:.2}% of lanes differ (fp16)", wrong as f64 * 100.0 / o.len() as f64)),
            // Relative to the largest reference value: fp16 has about 3 significant digits.
            Some(t) => {
                let f = |x: &u32| f32::from_bits(*x);
                let big = r.iter().map(|x| f(x).abs()).fold(0.0, f32::max);
                let e = o.iter().zip(&r).map(|(a, b)| (f(a) - f(b)).abs()).fold(0.0, |m: f32, e| if e.is_nan() { f32::INFINITY } else { m.max(e) });
                (e <= t * big, format!("max error {e:.4} on values up to {big:.1}{}", if e <= t * big { "" } else { " TOO LARGE" }))
            }
        };
        if !ok { bad += 1; println!("   first diffs: {:?}", o.iter().zip(&r).enumerate().filter(|(_, (a, b))| a != b).take(4).collect::<Vec<_>>()) }
        println!("{:<22}{t1:>10.0}ms{t2:>8.1}ms{tg:>8.1}ms   {msg}", c.name);
    }
    npu.0.destroy_device(None);
    if let Some(g) = gpu { g.0.destroy_device(None) }
    inst.destroy_instance(None);
    println!("\n{}", if bad == 0 { "all passed".into() } else { format!("{bad} FAILED") });
    std::process::exit(bad.min(1));
} }
