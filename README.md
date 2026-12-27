<img src="assets/icon.svg" width="64" height="64" alt="">

# vulkan-npu

An experimental Vulkan driver that runs shaders on an Intel NPU: compute, vertex and fragment.

Intel's NPU has no Vulkan driver and no public way to run shader code; it only accepts neural-network
graphs. This driver plugs into the standard Vulkan loader, symbolically executes a shader's SPIR-V
into a tensor graph (one element per invocation, branches as masks, loops unrolled), and compiles
that graph for the NPU with OpenVINO. Shaders never fall back to the CPU or GPU.

It is enough for Khronos' `vkcube`, and for OpenGL ES 2 through ANGLE.

## Use

Needs Windows, an Intel NPU with its driver, a CPU with AVX2, Rust, and Python with pip (only to
download OpenVINO).

```powershell
.\setup.ps1
cargo build --release --examples
.\demo.ps1 cube                                      # vkcube, from demos\ or the Vulkan SDK
.\demo.ps1 gears                                     # OpenGL ES gears; borrows ANGLE from VS Code, or set ANGLE_DIR
.\demo.ps1 glider                                    # a game that runs on the NPU itself, see below
.\demo.ps1 epsilon                                   # a role-playing game that does the same

$env:VK_ADD_DRIVER_FILES = "$PWD\vulkan_npu.json"   # this shell only
vulkaninfo --summary                                 # lists "Intel(R) AI Boost (NPU via vulkan-npu)"
cargo run --release --example compare                # same compute shaders on NPU and GPU, results compared
```

`.\setup.ps1 -Register` exposes the NPU to all of your Vulkan apps; `-Unregister` undoes it.

| Variable | Effect |
| --- | --- |
| `VKNPU_LOG=1` | Log compiles, dispatches and frame times to stderr |
| `VKNPU_DUMP=prefix` | Write the generated OpenVINO graphs to `prefix<n>-<lanes>.xml` and `.bin` |
| `VKNPU_SHOT=file.bmp` | Write every presented frame to a file |
| `VKNPU_THREADS=n` | Host threads for rasterising (default: half the CPUs, at most 4) |
| `VKNPU_OPENVINO_DIR` | Use OpenVINO DLLs from another directory |

## What runs where

- **NPU:** vertex, fragment and compute shaders, including texture filtering and derivatives.
- **CPU:** what a GPU does in fixed-function hardware (vertex fetch, clipping, rasterising, depth and
  stencil, blending), plus copies, atomics' memory updates and presenting.

Submissions run on their own thread and overlap: while the NPU shades one frame, the CPU sets up the
next and writes out the previous one. There is no vsync, so demos run flat out and heat the machine.

On a Core Ultra 5 125H at 500x500, `vkcube` runs at about 280-330 fps and the gears at about 440.

## NPU Glider

A small low-poly game (`examples/glider`) that skips Vulkan: the whole game is one neural network.
Steering, physics, the endless world, collisions, score, geometry, shading and text are all in the
graph, and its state goes from one frame to the next in the graph's own output buffers. The CPU reads
the keys, passes in the elapsed time, and copies the finished picture to the window (GDI scales it up).

←/→ or A/D steer, Space or ↑ hops over rocks and starts a run, Esc quits. On the title screen the NPU
plays by itself. A frame at 320x180 takes about 14 ms on a Core Ultra 5 125H, or 56 fps in the window;
`--size 480x270` after the program name is sharper but slower. The first start compiles for about 10 s.

`net.rs` turns scalar code into layers of constant 1x1 convolutions and ReLUs, which is what an NPU is
fast at. Objects are convex solids: each face is a plane, the planes become the weights of a first
convolution over the screen's rays, and the layers after it find the nearest hit and its colour.

## EPSILON

A short low-poly role-playing game (`examples/epsilon`) built the same way. You are Eps, a weight of
0.0001 inside a neural network, and the Pruner is coming for everyone who is too small to matter. Four
regions, eight characters, fights with timed hits, levels, and two endings.

Arrows or WASD walk and pick a move, Space (or Enter, E) talks and acts, N on the title screen starts
over, Esc quits. In a fight, press Space when the **!** shows to hit harder or to block.

The story is in the weights too. Every line of dialogue is one channel, "the line being spoken" is a
one-hot vector in the state, and going on to the next line is a matrix product and a ReLU. The same goes
for the row of the world Eps stands in, the opponent, and everything that has happened so far. The CPU
does what it does for the glider, and also writes the state to `epsilon.save` next to the program every
two seconds, so the story goes on where you left it. Saves only fit the script they were made with.

`-- --play 60000 --shots folder` lets a robot play the whole story, with checks and screenshots.

A frame (320x180, shown enlarged) takes about 24 ms on battery, and 37 ms with Windows' energy saver on.
The first start compiles the graph, which takes 15 to 35 seconds; after that it comes from a cache.

## Limits

- **`float` is computed in fp16**: about 3 significant digits, maximum 65504. The hardware has no fp32.
  32-bit integers are exact. Texture coordinates well above 1 lose sub-texel accuracy.
- No multisampling, geometry or tessellation shaders, or subgroups. Only 2D textures can be sampled.
- Float/int bitcasts of runtime values and 8/16/64-bit types are refused at pipeline creation.
- Loops must have a bound known from constants, push constants or uniforms. Long loops compile slowly.
- A buffer the shader reads can be at most 4 MiB, a texture 1M texels.
- The first use of each shader and size compiles a graph (tens of milliseconds to several seconds).
  Later ones reuse it.
- Not conformant, and reports itself as such.

## Layout

`src/icd.rs` Vulkan API · `src/spirv.rs` shader translation · `src/graph.rs` graph and integer
emulation · `src/ov.rs` OpenVINO binding · `src/dispatch.rs` compile cache and execution ·
`src/gfx.rs` images, rasteriser and draws · `src/queue.rs` worker threads · `src/wsi.rs` windows ·
`src/format.rs` pixel formats
