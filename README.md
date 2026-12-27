<img src="assets/icon.png" width="96" height="96" alt="The plane from NPU Glider">

# vulkan-npu

An experimental Vulkan driver that runs shaders on the NPU in your laptop: compute, vertex and fragment.

| | |
| --- | --- |
| ![vkcube](assets/cube.png) | ![OpenGL ES gears](assets/gears.png) |
| Khronos' `vkcube`, shaded by an NPU | OpenGL ES 2 gears, through ANGLE |
| ![NPU Glider](assets/glider.png) | ![A fight in EPSILON](assets/epsilon-fight.png) |
| [NPU Glider](#npu-glider), a game that is one neural network | [EPSILON](#epsilon), a role-playing game that is another |

NPUs have no Vulkan drivers and no public way to run shader code; they only accept neural-network
graphs. This driver plugs into the standard Vulkan loader, symbolically executes a shader's SPIR-V
into a tensor graph (one element per invocation, branches as masks, loops unrolled), and has the NPU
maker's own compiler turn that graph into a program. Shaders never fall back to the CPU or GPU unless
you ask for that.

## Which NPUs

The graph goes to OpenVINO for Intel, and to ONNX Runtime for everything else, where each maker
supplies a plugin (an "execution provider"). Anything with such a plugin can be tried.

| NPU | Through | Status |
| --- | --- | --- |
| Intel Core Ultra | OpenVINO | **Works.** Developed on a Core Ultra 5 125H; later generations are untested |
| Intel Core Ultra | ONNX Runtime + OpenVINO plugin | **Works**, also with the plugin that Windows Update installs |
| Qualcomm Snapdragon X | ONNX Runtime + QNN plugin | **Works on Qualcomm's emulator** of the X Elite's NPU: all shader tests and the glider. Not tried on a real one |
| AMD Ryzen AI | ONNX Runtime + Vitis AI plugin | **Untested.** Found and loaded the same way, but its compiler may refuse some operations |
| Others | ONNX Runtime + `VKNPU_EP_PATH` | **Untested** |

NPUs disagree about more than speed: Hexagon has no bitwise operations and its integers stop at the
maximum instead of wrapping around. So the driver asks. The first time it needs an operation it runs a
small sum with a known answer, and if the device refuses or gets it wrong, builds the operation from
simpler ones. `VKNPU_BASIC=1` does that for all of them.

![The same frame from both NPUs](assets/snapdragon-emulator.png)

*The glider's title screen: emulated Snapdragon on the left, Intel NPU on the right. 0.15% of the pixels
differ noticeably.*

Linux and Windows on ARM64 have only been tested in CI, on machines without an NPU: Linux with all shader
tests on CPUs and on the emulated Snapdragon, ARM64 with the glider on the CPU.

If you try it on something that is not in bold, please open an issue with the output of
`cargo run --release --example compare` and `VKNPU_LOG=1`.

## Use

Needs Rust, Python 3 (only to download the runtime), the NPU's driver, and on x64 a CPU with AVX2.
Windows on x64 or ARM64; on Linux only without windows, so for compute and offscreen rendering.

```powershell
.\setup.ps1                                          # recognises the NPU; or name it: -Vendor qualcomm
cargo build --release --examples
.\demo.ps1 cube                                      # vkcube, from demos\ or the Vulkan SDK
.\demo.ps1 gears                                     # OpenGL ES gears; borrows ANGLE from VS Code, or set ANGLE_DIR
.\demo.ps1 glider                                    # a game that runs on the NPU itself, see below
.\demo.ps1 epsilon                                   # a role-playing game that does the same

$env:VK_ADD_DRIVER_FILES = "$PWD\vulkan_npu.json"   # this shell only
vulkaninfo --summary                                 # lists "Intel(R) AI Boost (NPU via vulkan-npu)"
cargo run --release --example compare                # same compute shaders on NPU and GPU, results compared
```

On Linux: `./setup.sh`, then `export VK_ADD_DRIVER_FILES=$PWD/vulkan_npu.linux.json`.

`.\setup.ps1 -Register` exposes the NPU to all of your Vulkan apps; `-Unregister` undoes it.

| Variable | Effect |
| --- | --- |
| `VKNPU_LOG=1` | Log compiles, dispatches and frame times to stderr |
| `VKNPU_DUMP=prefix` | Write the generated graphs to `prefix<n>-<lanes>` as `.xml` and `.bin` (OpenVINO) and `.onnx` |
| `VKNPU_SHOT=file.bmp` | Write every presented frame to a file |
| `VKNPU_THREADS=n` | Host threads for rasterising (default: half the CPUs, at most 4) |
| `VKNPU_BACKEND` | `openvino` or `onnxruntime` (default: the first that finds an NPU) |
| `VKNPU_DEVICE` | `NPU` (default), `GPU` or `CPU` |
| `VKNPU_EP=name` | Only use the ONNX Runtime execution provider with this in its name |
| `VKNPU_EP_PATH` | Library or folder of an execution provider plugin |
| `VKNPU_EP_OPTIONS="k=v;k=v"` | Settings for the execution provider |
| `VKNPU_ALLOW_CPU=1` | Let ONNX Runtime run what the NPU refuses on the CPU |
| `VKNPU_BASIC=1` | Use only the most basic operations |
| `VKNPU_OPENVINO_DIR`, `VKNPU_ONNXRUNTIME_DIR` | Use a runtime from another directory than `runtime` |

### Without the hardware

`python fetch.py --emulator` gets Qualcomm's emulator, which runs on any x64 PC, slowly:

```powershell
$env:VKNPU_BACKEND = 'onnxruntime'; $env:VKNPU_DEVICE = 'CPU'; $env:VKNPU_EP = 'QNN'
$env:VKNPU_EP_OPTIONS = 'htp_arch=73;soc_model=60'   # Snapdragon X Elite
cargo run --release --example compare
```

With only the first two variables, everything runs on ONNX Runtime's CPU provider.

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

| | |
| --- | --- |
| ![Title](assets/epsilon.png) | ![Dropout in the Hidden Woods](assets/epsilon-talk.png) |
| ![Local Minimum](assets/epsilon-region.png) | ![The Pruner](assets/epsilon-fight.png) |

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

- **`float` is computed in fp16**: about 3 significant digits, maximum 65504. NPUs are built for it.
  32-bit integers are exact. Texture coordinates well above 1 lose sub-texel accuracy.
- No multisampling, geometry or tessellation shaders, or subgroups. Only 2D textures can be sampled.
- Float/int bitcasts of runtime values and 8/16/64-bit types are refused at pipeline creation.
- Loops must have a bound known from constants, push constants or uniforms. Long loops compile slowly.
- A buffer the shader reads can be at most 4 MiB, a texture 1M texels.
- The first use of each shader and size compiles a graph (tens of milliseconds to several seconds).
  Later ones reuse it.
- ONNX Runtime needs a version that fits the plugin: Intel's from Windows Update works with 1.24 to 1.30,
  not with 1.31. `fetch.py` pins one that was tested.
- Not conformant, and reports itself as such.

## Layout

`src/icd.rs` Vulkan API · `src/spirv.rs` shader translation · `src/graph.rs` graph and integer
emulation · `src/ir.rs` tensor graphs as OpenVINO IR and ONNX, and replacements for missing operations ·
`src/npu.rs` what a backend has to do, and finding one · `src/ov.rs` OpenVINO · `src/ort.rs` ONNX Runtime ·
`src/dispatch.rs` compile cache and execution · `src/gfx.rs` images, rasteriser and draws ·
`src/queue.rs` worker threads · `src/wsi.rs` windows · `src/format.rs` pixel formats · `src/simd.rs`
vector instructions for CPUs other than x64
