# nx gfx

A C++20 graphics library over Vulkan (Metal on Apple platforms) and the Slang
shader library that goes with it: bindless resources, buffer device
addresses, dynamic rendering, asynchronous pipeline compilation,
presentation, uploads and readbacks, acceleration structures for inline ray
queries and a software BVH built on fiber jobs where there are none, GPU
crash capture, timestamps and memory statistics, behind free functions in
`nx::gfx` over two opaque types, `device` and `command_list`.

It builds on [nx-foundation](https://github.com/AdamFull/nx-foundation), whose
types (`nx::string_view`, `nx::result`, `nx::future`, `nx::thread_pool`,
handles) are part of its interface.

## Using it in a project

Add nx-foundation first, then nx-gfx, and link `nx::gfx`:

```text
git submodule add https://github.com/AdamFull/nx-foundation external/nx-foundation
git submodule add https://github.com/AdamFull/nx-gfx external/nx-gfx
git submodule update --init --recursive
```

```cmake
add_subdirectory(external/nx-foundation)
add_subdirectory(external/nx-gfx)
target_link_libraries(my_game PRIVATE nx::gfx)
```

Built on its own (`PROJECT_IS_TOP_LEVEL`), nx-gfx fetches nx-foundation itself
at the commit it was tested with; point `FETCHCONTENT_SOURCE_DIR_NX_FOUNDATION`
at a checkout to use that instead. Vulkan-Headers, volk and the Vulkan Memory
Allocator are submodules under `third_party/`; a consumer that already defines
`nx::vulkan_headers`, `nx::volk` and `nx::vma` keeps its own.

`nx::gfx_formats` is the backend-free part: the format enum and its helpers,
texel layouts, `texture_data`, shader reflection, the software BVH builder and
SPIR-V normalization. Asset tools link it without linking a GPU backend.

```cpp
#include "nx/gfx/gfx.h"
namespace gfx = nx::gfx;

auto made = gfx::create_device({.application_name = "sample",
                                .engine_name = "sample"});
if (!made)
  return fail(made.error().message);
gfx::device &dev = *made.value();

if (gfx::command_list *cmd = gfx::begin_headless_frame(dev)) {
  // record into *cmd ...
  if (!gfx::end_headless_frame(dev))
    log_error("the frame was not submitted");
}
gfx::destroy_device(&dev);
```

`nx/gfx/vulkan.h` gives a library built on the Vulkan backend (an upscaler, a
video decoder) the device's Vulkan objects and queue submission; nothing else
in the public headers names a backend type.

## Layout

| Path | What |
| --- | --- |
| `include/nx/gfx/` | the public API, one header per area; `gfx.h` has them all |
| `include/nx/gfx/shaders/` | headers shared by C++ and Slang (`interop.h`, `ptr.hpp`, `texture.hpp`, layouts) |
| `shaders/` | the Slang modules `nxg_core`, `nxg_ptr`, `nxg_texture`, `nxg_ray`, `nxg_bvh` |
| `src/` | the implementation; `src/vulkan/`, `src/metal/` hold the backends |
| `cmake/NxGfxShaders.cmake` | `nx_gfx_compile_slang`, to build shaders against the library |
| `tests/` | `nx_gfx_tests`, on nx-foundation's nxtest |
| `docs/guide.md` | the contracts behind the API: design, routes, states, bindless ABI, shared types, pipelines, frames, timing and memory, ray tracing, native interop, crash reports |

## Shaders

Shaders import `nxg_core` (the bindless tables, the null page, `nx_readable`),
`nxg_ptr` (`NxPtr<T>`, word-wise loads and stores, atomics), `nxg_texture`
(`NxSampler`, `NxTexture2D<T>` and the other handles), `nxg_ray` (`NxScene`,
`NxRay`, `IRayShade` and `nx_trace`, inline ray queries, and `NxSoftwareScene`,
the same trace walking a software BVH) and `nxg_bvh` (refitting a software
bottom level whose vertices moved, a software top level built on the GPU). A
struct both languages see is declared once in a header that starts from
`nx/gfx/shaders/interop.h`; the guide gives the rules and
`NX_GFX_INTEROP_MATH_TYPES`.

`nx_gfx_compile_slang(<target> <out_dir> <include_dirs> <sources>...)`
writes `<out_dir>/<name>.spv` (`.metallib` on Apple) and its reflection,
`<name>.refl.json`, per source, with the flags the library is validated with:
`-target spirv -emit-spirv-directly -fvk-use-entrypoint-name -profile
spirv_1_3`, or `-target metallib -DNX_TARGET_METAL=1` on Apple, then runs
each SPIR-V module through `nx::gfx::normalize_spirv` with the host tool
`nx_gfx_spirv normalize <in> <out>`, built unless cross-compiling; a cross
build names a host build in `NX_GFX_SPIRV_TOOL`. slangc and the tool are two
build steps: slangc reruns only when a source its depfile names changes, and
relinking `nx_gfx_spirv` reruns just the normalization.
`NX_GFX_SHADER_INCLUDE_DIRS` and `NX_GFX_SHADER_DEFINES` are the include path
and the platform's defines for a consumer's own pipeline, which calls
`normalize_spirv` itself; the guide says why.

## Platforms

Vulkan 1.1 with buffer device addresses and descriptor indexing on Windows,
Linux and Android; Metal on macOS and iOS. The backend is chosen at link time.
A Vulkan device without dynamic rendering records through render passes, and
descriptor heaps are an opt-in route; the guide's "Vulkan routes" lists the
required features and how to force each route.

## Tests

`NX_GFX_TESTS` (on when built on its own) builds `nx_gfx_tests`, registered
with ctest under the label `gfx`, and again per Vulkan route under `routes`;
on Apple it runs once, under Metal API validation (`MTL_DEBUG_LAYER`).
Tests that need a device skip where none can be made. Tests that need a
shader slangc builds fail when it is missing, unless
`NX_GFX_TESTS_WITHOUT_SHADERS` says the build goes without. The Metal backend is
maintained with the Vulkan one but is not exercised by these tests off Apple
hardware.
