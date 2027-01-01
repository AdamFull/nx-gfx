# nx gfx guide

The contracts behind the API in `include/nx/gfx/`: what a caller may rely on,
and what it must do. The headers carry the per-function details; this file is
what spans them.

## Design

- The backend is chosen at link time: Vulkan and Metal never share a
  platform, so an indirect call per command would buy nothing.
- The API is C++ over nx-foundation's types rather than a C ABI: foundation
  is the family's standard library, so a C boundary buys nothing.
- The library holds no engine policy. Logging and `nx::crash` are the host's
  hooks; the pipeline cache is a path the host chooses (Metal's binary
  archive loads from and saves to a file); `engine_name` and
  `engine_version` are the host's, for driver application profiles.
- The device is frame-oriented (frames in flight, one submit, presentation,
  retirement); the render graph is the caller's.

## Devices and handles

`create_device` makes a `device` owned by the calling thread and returns
`nx::result<device *, device_init_error>`: `report.failure` is `Unsupported`
when the graphics stack lacks the capability floor, `Failed` when a
compatible stack did not initialize, and `message` says what. `destroy_device`
waits for the GPU, then frees everything. A `driver_warmup` made at the top of
the process loads the driver on its own thread meanwhile, which is most of
what `create_device` waits for. A device has no reference count:
the thread dropping the last reference would destroy swapchains the owner
thread owns.

`device_desc::enable_validation`, on in debug builds, loads the Vulkan
validation layer where it is installed (never in Shipping, which has no
code to request it); its errors are logged, and
`validation_errors(dev)` counts them. Metal's API validation stops the
process at its first error instead, so there the count stays zero.

A device hands out `texture_handle`, `buffer_handle`,
`acceleration_structure_handle` (32 index bits, as they churn: a streaming
atlas would wrap 8 version bits in a long session), and `sampler_handle`,
`shader_handle`, `pipeline_handle`, `heap_handle`, `query_pool_handle`,
`swapchain_handle` (24 index bits). A destroyed handle never comes back as
another object, and every destruction is deferred past submitted work.

Code above the library chooses from capabilities (`caps(dev)`), never from the
backend. MSAA is a set, not a maximum: `device_caps::msaa_sample_counts`
holds the counts every attachment format takes, and a device may lack one
below its largest (Mali has 4 but not 2). Pick a count with
`samples_at_most`.

Threading is stated per function in the headers. In short: the owner thread
makes and frees the device and swapchains, begins and ends frames and
publishes pipelines; any thread creates and destroys resources and shaders,
asks for bindless indices, maps, uploads and compiles pipelines; a
`command_list` has one recorder at a time.

## Vulkan routes

The Vulkan backend needs Vulkan 1.1, `VK_KHR_swapchain`, buffer device
addresses, timeline semaphores, descriptor indexing, scalar block layout,
shader draw parameters, synchronization2, extended dynamic state, dynamic
rendering or imageless framebuffers, and the features `samplerAnisotropy`,
`multiDrawIndirect`, `drawIndirectFirstInstance`, `shaderInt16`,
`shaderInt64` (an `NxPtr` is a `uint64_t`), `independentBlend` and formatless
storage-image reads and writes. The floor is 1.1
because buffer device addresses and timeline semaphores build on it and no
1.0 driver has the set; SPIR-V 1.3 matches it; what needs more stays behind
caps. Core command routes follow the lower of the loader's and the device's API
versions; a feature promoted past it stays on its extension. Required
commands are checked after the dispatch table loads, so initialization fails
with a diagnostic rather than a null command pointer reaching a frame.

A device records passes through dynamic rendering where it has it, and
otherwise through render passes over imageless framebuffers;
`device_caps::dynamic_rendering` says which. A caller sees no difference:
every attachment begins and ends a pass in the state its barriers left it in,
so a render pass transitions nothing, and a pipeline is made against a
compatible pass from the formats and sample counts it declares. Framebuffers
are imageless so no cache keyed on views needs evicting when `replace_texture`
or mip streaming swaps a view.

Bindless slots live in one update-after-bind descriptor set, or, on the
descriptor-heap route, in a resource heap and a sampler heap: host-visible
buffers the slots are written into and bound by address at the start of every
command buffer. Pipelines there have no layout; each stage maps the set's four
bindings onto constant heap offsets, so the same SPIR-V runs on both, and push
constants become push data, with the bound constants' address after them. The
route needs `VK_EXT_descriptor_heap`, `VK_KHR_maintenance5` and dynamic
rendering in effect;
`device_caps::descriptor_heap` says whether it was taken. It is opt-in: on an
NVIDIA driver a sampled read returns zeros when the same shader also reads
that image without a sampler and its heap index is not constant.

| Switch | Effect |
| --- | --- |
| `device_desc::disable_routes`, `NX_GFX_DISABLE_ROUTES` | `dynamic_rendering`, `descriptor_heap`, `ray_queries`: take the fallback, so it is tested on any machine |
| `device_desc::enable_routes`, `NX_GFX_ENABLE_ROUTES` | `descriptor_heap`: take the opt-in route where the device has it |
| `device_desc::mesh_shaders` | `false` makes the device without mesh shaders (`device_caps::mesh_shaders` is false), in every build, for a driver that cannot compile them |
| `NX_GFX_PIPELINE_STATISTICS` (any value) | each compile logs the driver's executable statistics (`pipeline '<name>' <executable>, <statistic> <value>, ...`), such as registers a thread takes; may slow compiles |
| `NX_GFX_PIPELINE_REPRESENTATIONS=<folder>` | also writes each executable's representations (`<pipeline>.<executable>.<representation>.txt` or `.bin`); Mesa offers them, NVIDIA none |

Shipping builds ignore the environment variables and `disable_routes`;
`enable_routes` is honoured. The statistics need
`VK_KHR_pipeline_executable_properties`; Metal reports none.
`route::RayQueries` turns off ray queries and the acceleration structures they
trace, so a caller's own fallback is tested on a device that has them.

## Resource states and barriers

The caller places barriers (normally its render graph): `barrier` takes
`texture_barrier`s (mips and layers) and `buffer_barrier`s (a range), each
`from` one `resource_state` `to` another. `Undefined` is valid only as a
source; `discard` drops a texture's contents. A barrier from a written state
to itself orders the accesses on either side. The device tracks each
texture's state (`texture_state`), one for all its mips and layers, which a
barrier advances unless it passes `state_tracking::Skip`, for a caller that
owns the timeline across threads and sets it with `set_texture_state`. Only a
barrier over the whole texture may advance it; one over part of it passes
`Skip`, names its `from`, and the caller sets the state once every part
agrees again. The three `AccelerationStructure*`
states are under Acceleration structures.

On Qualcomm's own Vulkan driver, a buffer barrier from a shader's state to
`IndirectBuffer` also copies the range out and back: that driver can lose the
device on commands a shader wrote last. Place it outside a pass, over only the
range the commands take.

## Bindless resources

Every texture, storage view and sampler gets a slot in one bindless table,
asked for with `texture_index`, `rw_texture_index` (one per mip) and
`sampler_index`; `BINDLESS_INVALID_INDEX` is none, also what a part the texture
lacks gets (`part_counts` says what it has). The ABI (`bindless.h`,
`shaders/core_layout.h`):

| | |
| --- | --- |
| set, bindings | set 0: samplers 0, textures 1, storage textures 2, globals 3 |
| capacities | 1024 samplers, 65535 textures, 8192 storage textures; a device fills min(capacity, its limit); Metal lays arrays out at these sizes |
| push block | `PUSH_CONSTANT_SIZE`, 128 bytes |
| constants | set 1, binding 0 (Metal: buffer 2): up to `CONSTANTS_BYTES`, 4 KiB, from an address `bind_constants` takes |
| globals | the null page's address, then, on Vulkan, a zero for `nx_absent_address` |
| null page | `NX_NULL_PAGE_BYTES`, 128 KiB of zeros, its address in the globals |

Beside the index buffer the constants are the only buffer binding. Use them for
a struct that a long shader keeps taking fields of, such as a view's record:
loaded through an `NxPtr` it stays in registers for as long as any field is
wanted, and spills; bound, its fields are read where they are used. Intel's
Windows compiler does the reverse in a large shader
(`device_caps::constants_spill`): there a specialised one (`nx_features`) can
load the struct through its pointer instead. Everything else is an address in
the push block. `bind_constants` takes the address of a
struct in a buffer of `Uniform` and `DeviceAddress` usage, at a multiple of
`CONSTANTS_ALIGNMENT` (256) into it, and holds until the pass ends or the next
call. A pipeline whose shaders read constants has them bound before it draws or
dispatches; outside Shipping the Vulkan backend logs an error where its pass
bound none. The shader's half:

```slang
[[vk::binding(NX_CONSTANTS_BINDING, NX_CONSTANTS_SET)]]
ConstantBuffer<View, ScalarDataLayout> g_view : register(NX_CONSTANTS_REGISTER);
```

A texture's sampled slot is its handle index, so the texture capacity bounds
the textures alive at once. A slot holds a view of the texture's own type, so
a cube's sampled slot is a cube; its storage slots are 2D arrays of its
faces, as Vulkan has no cube storage view. Passing a `texture_part` asks for
a slot that shows one mip, one layer, or one mip of one layer, as a 2D texture
when it names a layer; what it shows is mip 0 in the shader, so
one mip can be sampled while the next is written. Such a slot is made when
first asked for and goes with the texture's image, so ask each time it is used
rather than keep it. Part slots share the texture capacity. A render pass draws
into a part by `render_attachment::mip_level` and `base_layer`. Sampler slot 0
(`DEFAULT_SAMPLER`) is the device's own bilinear, clamp-to-edge sampler,
made before any other, so a handle made with sampler 0 samples through a real
one rather than an unwritten descriptor. Metal has no cube, array, 3D or
multisampled textures and reports them absent.

`buffer_address` gives a buffer's device address for `NxPtr<T>`.
`replace_texture` gives a handle a new image under the same bindless index
(hot reload). For mip streaming (`supports_mip_streaming`, false on Metal) a
texture is made with `texture_desc::sampled_base_mip` showing only its
uploaded tail, and `set_texture_view_base_mip` moves the first mip shown.

A heap (`create_heap`) is memory the caller sub-allocates, for transient
aliasing: query `texture_requirements`, then `create_texture_in_heap` at an
offset that meets its alignment. Textures at non-overlapping offsets are
independent; overlapping ones alias and must not be in use together.

## Shaders and the shared types

The Slang library is five modules, under `shaders/`:

| Module | Holds |
| --- | --- |
| `nxg_core` | the bindless tables and their accessors, the null page, `nx_readable` |
| `nxg_ptr` | `NxPtr<T>` |
| `nxg_texture` | `NxSampler`, `NxTexture2D<T>`, `NxRWTexture2D<T>`; on Vulkan `NxTextureCube<T>`, `NxTexture2DArray<T>`, `NxTexture3D<T>`, `NxTexture2DMS<T>`, `NxRWTexture2DArray<T>`, `NxRWTexture3D<T>` |
| `nxg_ray` | inline ray tracing and the software trace |
| `nxg_bvh` | refitting a software bottom level, building a software top level on the GPU |

`nxg_ray_layout` and `nxg_texture_layout` are internal, re-exported by
`nxg_ray` and `nxg_texture`. Shaders reach textures through the handles,
never raw indices; each is one word with a C++ half
(`nx/gfx/shaders/texture.hpp`) and the same makers and readers:
`from_indices(texture, sampler, flags)`, `from_packed`, `none()`,
`from_index` for storage, `texture_index()`, `is_valid()`.
`NxTexture2D<float>::gather` (and `<uint>`) reads the four texels bilinear
filtering blends, unfiltered, in Gather's order.
`NxTexture2DArray<T>::sample_grad(uv, layer, dx, dy)` samples a layer with
explicit gradients, as a compute shader must.

A struct C++ and Slang share is declared once, in a header that starts from
`nx/gfx/shaders/interop.h`, whose comment states the rules. It lays out alike
in C++, in Slang's natural layout (what `NxPtr` reads) and in std430 (push
constants). `NX_SHARED_SIZE` holds a struct to its size; `gfx interop:` in
`nx_gfx_tests` compares the library's own types field by field with the
shaders' reflection, and a consumer tests its own structs the same way.
C++'s `float4` and the rest are plain structs unless
`NX_GFX_INTEROP_MATH_TYPES` names a header supplying the consumer's own (with
`NX_GFX_INTEROP_MATH_LIBRARIES` for what it needs); the build defines it for
every target linking `nx::gfx_formats`, so every translation unit agrees.

`NxPtr<T>` is a device address, read and written with `load` and `store`.
Mark a struct they move with `NX_PLAIN` after its name (`struct GpuMesh
NX_PLAIN {`; in Slang alone, `: NxPlain`). slangc then builds it straight from
its words, where an unmarked one goes through `reinterpret`, a copy that can be
half of a small program's code and a quarter of its compile time. A marked
struct must hold no Slang matrix at any depth, since slangc's `bit_cast`
transposes one: its matrices are `NxFloat4x4`, `float4x4` in C++, which a
shader multiplies, indexes and converts as it would a `float4x4`. `gfx
interop:` checks the layout, and "a matrix loads and stores as C++ wrote it"
the values; run it after a slangc update.
Atomics: `atomic_add` on `NxPtr<uint>` and `NxPtr<int>`; `atomic_min`,
`atomic_max` and `atomic_compare_exchange` on `NxPtr<uint>`; `atomic_max` on
`NxPtr<uint64_t>` where `device_caps::buffer_int64_atomics`. A load through a
null `NxPtr` reads zeros: Mali compilers move a load above the check that
guards it, so loads read a zeroed null page in place of address zero.
`is_valid()` still means absent, and a store or atomic through null still
faults. Test a pointer with `is_valid()`, never `p.value != 0`: past a test
against a constant zero the compiler knows the address is not zero and drops
the null page from the loads, and Mali may still hoist them, read address zero
and lose the device. Android shaders are compiled with `NX_HOISTED_LOADS`
(in `NX_GFX_SHADER_DEFINES`), where `is_valid()` compares with a zero from the
globals, which no compiler can fold; elsewhere it is the constant, which costs
a guarded load no second check. A shader that reads a raw address offsets it
with `nx_readable`, tests it against `nx_absent_address()` and loads through
`nx_load_word`.

The null page does not cover a guarded index out of range. A program that has
one, as a large lit fragment shader does, exports `nx_guards_loads` as true:
its loads are then volatile under `NX_HOISTED_LOADS`, which Mali does not
move. Leave it out elsewhere: the driver no longer merges such loads, which
costs a frame several percent when every shader does it.

A vertex shader that reads its index from a buffer clamps `SV_VertexID` to the
draw's own count. Mali shades a few vertices past a draw's last: their
triangles are never drawn, but the index they read is whatever follows the
draw's, and loading the vertex it names can lose the device.

A large fragment shader calls `nx_reserve_stack` and discards where it is
false, which never happens. Mali's driver gives a shader that runs out of
registers less stack than it spills: threads overwrite each other's values,
and an address or index made from one can lose the device. The call makes the
driver count a kilobyte more, on Android only (`NX_SPILLED_STACK`). Make it at
the top of the entry point: further down, it lost the device again. Leave it
out of a small shader: drawn in the same pass as a large one with the same
reserve, it loses the device too.

Compile with `nx_gfx_compile_slang` (`cmake/NxGfxShaders.cmake`) or its
flags. A shader needing more than SPIR-V 1.3 (mesh shaders and ray queries
need 1.4) is loaded only where the device has it.

Every SPIR-V module then goes through `normalize_spirv` (`nx/gfx/spirv.h`, in
`nx::gfx_formats`) before a device loads it (`nx_gfx_compile_slang` through
the `nx_gfx_spirv` host tool; a consumer's own pipeline calls it). It leaves
the module byte for byte unchanged except for one fix: slangc 2026.8 declares
`SPV_KHR_ray_tracing` for an acceleration structure made from an address
(`OpConvertUToAccelerationStructureKHR`, which `SPV_KHR_ray_query` provides
too), and every device this library makes lacks `VK_KHR_ray_tracing_pipeline`
and refuses it (`VUID-VkShaderModuleCreateInfo-pCode-08742`). A module with no
`RayTracingKHR` capability loses that declaration.
`spirv-opt --trim-capabilities` is no substitute: it drops
`SPV_KHR_physical_storage_buffer` instead.

### Reflection

A shader's interface (push block, buffers, textures, samplers with set,
binding, size and members; each compute entry's local size) is a
`shader_reflection` (`nx/gfx/reflection.h`, in `nx::gfx_formats`).
`shader_desc::reflection` hands it to `create_shader` already parsed, which
copies it; `reflection(dev, shader)` returns it, queried with `block`,
`push_block` and `local_size`. `reflect_from_json` parses slangc's
`-reflection-json` output, the `<name>.refl.json` `nx_gfx_compile_slang`
writes; a consumer may cook it to a binary form so its runtime parses no JSON.

## Pipelines

A shader can test the 32 bits of `nx_features` (`nx_has_feature`, in
`nxg_core`), a specialization constant that a pipeline sets by each stage's
`shader_entry::features`. The driver knows it when it compiles, so a pipeline
with a bit clear has none of the code, registers or spills behind that test,
from the same cooked shader; all ones, the default, is the shader as written.
What the bits mean is the shader's own. Specialise what a whole draw or
dispatch goes without, and only where a run-time test costs: each value used
is another pipeline to compile.

A pipeline is made in three steps, so a host without `nx::thread_pool` can
still compile off-thread. `prepare_pipeline` copies a description, on the
owner thread, into a `pipeline_job` (invalid when refused).
`pipeline_job::compile` runs the driver compilation once, on any thread,
touching no device table; `compile_pipeline_async` does that on an
`nx::thread_pool`. `publish_pipeline` inserts it into the device's table on
the owner thread (an invalid handle if it did not compile). A job dropped
before it compiles is cancelled and counted as rejected in
`pipeline_compile_statistics`. There is no synchronous create. Debug names are
not part of a pipeline's identity.

### Pipeline cache

`device_desc::pipeline_cache_path` is where the driver's cache (Vulkan) or
binary archive (Metal) lives between runs; `save_pipeline_cache` writes it,
from any thread, as destroying the device does, through a temporary beside it
and one rename. Vulkan reads the file on a thread of its own while it makes the
instance and the device. A cache only grows, so one whose size has not changed
since it was loaded or saved is not written again. Compiles wait while a save
queries the size and copies the data, because NVIDIA's and Intel Arc's drivers
misbehave if the cache grows meanwhile. They resume before the file is
written.

A cache never keeps a device from being made: an unreadable file, a Vulkan
header that does not fit the device (size, version, vendor, device, cache
UUID, or longer than the file), refused data or an archive Metal will not open
leaves an empty cache and one warning; the next save replaces the file. Only
the header is checked: a body damaged behind a valid header reaches the
driver, which no backend can tell apart without a checksum of its own.

`device_desc::max_pipeline_cache_size` bounds the file: 256 MiB by default
(`DEFAULT_MAX_PIPELINE_CACHE_SIZE`), and below 2 GiB whatever it says, as a
precaution rather than a measured threshold. A file over the limit is not
loaded; a save that would write more removes the file, with a warning, and
the device saves no more. The next run keeps only what it compiles again,
which drops pipelines no shader names. Loading takes about twice the file's
size in memory. Before it loads, a device removes temporaries a crashed save
left, ten minutes old or more.

## Frames and swapchains

A device has one swapchain per window (`create_swapchain`), or with no surface
(`create_offscreen_swapchain`). `begin_frame` starts GPU frame N (its slot
wait, garbage and uploads) without touching any swapchain;
`acquire(swapchain)` then takes that swapchain's image, once per frame, and
`current_backbuffer` names it. A swapchain out of date, minimised or not asked
for is not acquired; the frame still submits and the others present.
`end_frame` submits once, waiting on every acquired image, and presents all of
them in one call, so FIFO waits once per frame however many windows there are.
A present that finds a surface changed marks the swapchain `swapchain_stale`
for its owner to resize. Every swapchain shares `swapchain_format`, chosen by
the first one made and kept after it goes, so pipelines built for it stay
valid. A frame with only offscreen swapchains is waited for in `end_frame`.
`begin_headless_frame` and `end_headless_frame` record and submit with no
swapchain at all.

`split_frame` divides a frame into lists recorded on several threads
(`device_caps::parallel_recording`) and submitted in order; a pass never
spans two lists.

`swapchain_desc::alpha` asks for an opaque or a premultiplied surface, and
`swapchain_alpha` says which `surface_alpha` the surface granted. For a
transparent request Vulkan takes a premultiplied composite mode, otherwise
opaque; never post-multiplied (it would multiply premultiplied colour twice)
or `INHERIT` (which Intel's Win32 driver offers and then ignores). When a
Win32 surface offers no premultiplied mode, frames reach the screen through
DirectComposition: D3D11 on the same adapter allocates the images, Vulkan
imports them as the backbuffers, and two shared fences hand each frame over.
Callers see an ordinary swapchain. That needs the Win32 external memory and
semaphore extensions and an 8-bit UNORM swapchain format; without them the
swapchain is opaque. Metal sets the layer's `opaque` flag.

## GPU timing and memory

### GPU markers

`set_gpu_markers(dev, true)` times debug groups (`push_debug_group`) from
the next `begin_frame`; `read_gpu_markers` hands them over (name, depth,
`frame`, times on `nx::os::ticks_ns`) once a frame's slot comes round, a
frame or two later. Unread, the oldest go past `GPU_MARKERS_HELD`. Off, a
group costs one test.

Per frame: 1024 groups, 32 lists (split lists in submit order),
`GPU_MARKER_MOST_DEPTH` deep; `gpu_markers_stats` counts what was left out.
Copy-queue copies are timed too, up to 256 waiting, where that queue has
timestamp bits and the device has host query reset (a copy queue cannot reset
a query). A tiler (`memoryless_attachments`) does not time groups inside a
render pass. Both ends of a group sit at the bottom of the pipe, so groups in
a row never overlap. Calibrated timestamps place them on the host clock;
without them a frame is placed by its submit, up to a frame early
(`gpu_marker_stats::calibrated`). Shipping enables neither calibrated
timestamps nor host query reset, so it times no copies, but durations hold.
Metal returns no markers.

### Timestamp pools

`create_timestamp_pool` makes `count` slots;
`write_timestamp` records one, after `reset_queries` cleared it outside a
render pass. `read_timestamps` never waits: a pool the GPU has not finished
answers false. Values are ticks of `device_caps::timestamp_period_ns`, where
`device_caps::timestamps`. Metal makes no pools.

### Memory and resource events

`memory_stats(dev)` (`nx/gfx/memory.h`), from any thread and cheap per frame,
gives each memory heap's used, budget and size (up to `GPU_MOST_HEAPS`) and
totals for buffers, textures and placed-resource heaps; a texture in a heap
counts under the heap. On Vulkan, where the device has
`VK_EXT_memory_budget`, used and budget are the driver's figures for the
whole process (its swapchain and the driver's own allocations too, as the
OS counts them), fetched again each frame; without it, the allocator's own
blocks. `taken` is what the allocator holds of a heap and `filled` how much of
that resources fill: far apart, a few small resources keep whole blocks.
`largest_resources(dev, out)` names what holds the most: the live
resources of one kind and name count together, largest first. It walks them
all, so it is for diagnosis. `set_resource_events(dev, true)` (off by default)
keeps an event per creation and destruction: kind, bytes, an id shared by
both, a name cut to 46 bytes, and a time on `ticks_ns`; a destruction is
stamped when the GPU has finished with the resource. `read_resource_events`
moves the oldest out without waiting; past 4096 held, events are counted in
`resource_events_dropped`. Metal returns nothing.

## Retirement holds

A resource can also be named by work not yet recorded, such as a frame
packet a render thread has not reached. `hold_retirements(serial)` and
`release_retirements(serial)` cover that: what is destroyed while a hold is
active outlives it. `replace_texture` honours the same holds, so the swap
waits until no held work can still record against the old image, and the new
image starts undrawn. Without holds a replacement swaps at once. Either way
the swap waits only for frames already submitted, which may still sample the
slot, and a base-mip change queued for either texture stays with its image.

A frame frees what is due oldest first and, on Vulkan, for at most two
milliseconds; what is left waits for the next frames, so a scene's worth of
textures let go at once does not stall one. `wait_idle` and destroying the
device free the rest.

## Uploads

`upload_texture`, `upload_buffer` and `clear_buffer` go through the device's
copy queue (or the graphics queue where there is none) and return an
`upload_ticket`; `upload_complete`, `wait_upload` and `wait_uploads` observe
them, and `upload_stats` counts the work. An upload that finds the staging
ring full waits for the GPU to give some back; `upload_ready` says whether one
of a size would, for a caller that can leave it to a later frame. Where the copy queue is a family of
its own, an upload into a texture or buffer it has already handed to the
frames is recorded into the next frame instead, behind the frames that use
it, and its ticket is complete at once. `flush_uploads` pushes queued
uploads for a device that runs no frames. `read_buffer` and `read_texture`
read back after the frames submitted before them, so a readback sees what
those frames and the client queues they wait on wrote; where the copy queue
is a family of its own, a source the frames own is read on the graphics queue,
since the copy queue cannot read it without taking it over. A readback's bytes
stay put while any copy of its `readback_result` lives; staging past the ring
that then sits unused for a few hundred frames is freed. A texture upload may
take a `texture_data`: a byte span and its subresource table, validated
(`validate_image_upload`) before anything is copied.

## Optional features

`device_caps` reports what a device may use beyond the floor, each enabled at
device creation where present and reported only then: mesh shaders, 64-bit
buffer and image atomics, `shader_float16`, fragment barycentrics,
`sample_shading`, `fragment_stores`, `draw_indirect_count`, acceleration
structures and ray queries with their limits, the subgroup operations, size
and range a compute pipeline may ask for, `async_compute`,
`dedicated_transfer`, and the bindless and push-constant limits. Metal reports
none of the shader features, nor `async_compute`, `dedicated_transfer` or
`draw_indirect_count`: it records on one queue and draws no GPU-counted
indirect batches. Where `mesh_shaders` is reported a
`graphics_pipeline_desc` may name a `mesh` entry instead of a `vertex` one;
such a pipeline draws only through `draw_mesh_tasks_indirect`. A module with a
mesh entry holds no fragment entry a pipeline uses: Intel's compiler crashes
building a fragment stage whose module holds a mesh entry too.

## Acceleration structures

Where `acceleration_structures` is reported, `nx/gfx/ray.h` builds them, and
where `ray_queries` is, a shader traces them inline (`RayQuery`) from any
stage; there are no ray-tracing pipelines. A shader reaches a top level by its
address (`acceleration_structure_address`), passed as a 64-bit word like any
device address, and traces it through `nxg_ray`: `NxScene::from_address`, an
`NxRay`, and `nx_trace<Flags>(scene, ray, mask, shade)`, which calls the
caller's `IRayShade` back, `any_hit` for each triangle of a geometry not made
opaque (a cut-out texel answers false), then `closest_hit` with the nearest
that counted, or `miss`. Consumers write those callbacks rather than a query
loop, so another implementation behind `nx_trace` changes no consumer.
`NxRayInstance` (`nx/gfx/shaders/ray_layout.h`, which `gfx::ray_instance`
names, made with `make_ray_instance`) is the 64-byte instance record both C++
and shaders write, laid out as Vulkan's, and the `NX_RAY_` constants are a
trace's flags. Metal reports neither feature, its functions answer invalid,
zero or false, and every `nx_trace` misses.

A build takes a `bottom_level_desc` (`ray_triangles` geometries: three `f32`
a position) or a `top_level_desc` (instances). A structure owns the buffer it
lives in (`acceleration_structure_buffer`). Barriers and render-graph imports
name that buffer, in three states: `AccelerationStructureInput` for what a
build reads (buffers made `AccelerationStructureInput | DeviceAddress`),
`AccelerationStructureBuild` for the structure and the scratch a build
writes, and `AccelerationStructureRead` for one a shader traces or a top
level reads. A scratch reused by the next build needs a barrier from
`AccelerationStructureBuild` to itself.

`sizes` answers a description's structure, build scratch and update scratch
bytes; the scratch address is a multiple of
`device_caps::acceleration_structure_scratch_alignment`. A structure is made
with the flags every build, update and copy into it names; a build of other
flags is refused, as is one into the other kind, one too small, a misaligned
scratch, top-level instances not 16 aligned, and anything inside a render
pass. A refused build records nothing and logs why.

`update_acceleration_structure` refits a structure made `AllowUpdate` in
place, for the same counts and flags; a top level over an updated bottom one
is built or updated after it. Compaction takes a structure made
`AllowCompaction`: its size is written into a pool
(`create_compacted_size_pool`, reset before each write) once built, read back
without waiting (`read_compacted_sizes`) frames later, and the structure
copied compacted (`copy_acceleration_structure`) into one made that size.
Destruction is deferred past submitted work, the frame being recorded, and
retirement holds.

## The software BVH

Where a device has no ray queries, a caller's fallback traces levels the
library builds on the CPU (`nx/gfx/bvh.h`, in `nx::gfx_formats`, so asset
tools build them too): 4-wide BVHs in one block each, whose layout C++ and
shaders share (`nx/gfx/shaders/bvh_layout.h`). A block is a header, nodes in
level order, its primitives in leaf order, the level table, and, with
`bvh_options::keep_bounds`, each node's exact box for refitting. A bottom
level's primitives are triangles with their corners inline; a top level's
(`build_bvh_top`, `NX_BVH_TOP`) are instances carrying their inverse
transform, so a ray enters each instance's space unnormalized and a distance
means the same in both levels. Child boxes are quantized to a byte an axis on
a power-of-two grid; a decoded box always holds its child, checked with the
shader's arithmetic.

`build_bvh_here` builds on the calling thread; `build_bvh` on an
`nx::thread_pool`, as a cancellable future. Both give the same bytes for the
same input whatever the workers: binned SAH, collapsed to four children. Past
a depth limit a node splits at its median, which bounds the CPU walk's stack;
a shader keeps `NX_BVH_STACK` entries for both levels and drops what does not
fit, so a tree near the limit can lose hits on the GPU that the CPU finds.
Input with no triangles, counts not multiples of three, an index past the
positions, a position not finite or options out of range is refused, never
built.

Shaders trace a software top level through `nxg_ray` as they trace a hardware
one: `nx_trace` over an `NxSoftwareScene` (the top block's address), with the
same `IRayShade`, flags, masks and facing, so one consumer source serves both.
The consumer picks the scene type (`typealias Scene = ...` under its own define,
as a macro does not reach into an imported module); the software variant needs
no ray-query capability and compiles for Metal. The triangle test is watertight
in float alone: each edge function starts from the edge's lesser corner
(`nx_bvh_edge`), so two triangles sharing an edge get exact negations even where
a compiler fuses the products into a multiply-add, which Slang's `precise` does
not stop in SPIR-V.

`nxg_bvh` refits a bottom level whose vertices move and whose triangles do
not (skinning, morphing) on the GPU: `nx_bvh_refit_triangle` rewrites one
triangle's corners from `NxBvhRefitGeometry`, and `nx_bvh_refit_node`
re-boxes one node from its children. The consumer writes the entry points:
one thread a triangle, then one dispatch a level, deepest first, a barrier on
the block between each. It needs `keep_bounds`, as a quantized box cannot be
refitted from quantized children. Refitting unmoved vertices gives back the
CPU's bytes. Every record lies on 16 bytes, as `NxPtr` moves 16 at a time;
that is why `NxBvhBounds` is padded to 32.

A top level can also be built on the GPU with `nxg_bvh`'s `nx_bvh_top_` passes
over an `NxBvhTopBuild`: a linear BVH (Karras) over the instances' Morton
codes, with instances whose box is half the centres' extent or more ordered
first, so a floor splits off at the top rather than spreading its box over
small instances. The consumer writes one entry point a pass, a barrier between
each, and sorts the keys between the Morton and leaves passes;
`bvh_top_gpu_layout_of` gives the inputs' and block's bytes and where the rest
lies in one scratch buffer. The inputs are the CPU builder's `bvh_instance`s.
Such a block is for tracing alone: it names no levels and records no parents,
so it is neither refitted nor validated, and its float boxes are rounded
outward by a few ulps. A struct holding a `uint64_t` is moved as `uint4`
words, as Slang cannot store one word by word.

`validate_bvh` checks a block from anywhere before it is trusted: every byte
accounted for, nodes after their parents, each named once, leaves covering
every triangle exactly once, finite corners.
`NX_BVH_PROCEDURAL` is reserved for leaves of procedural boxes; a block
carrying it is refused as `bvh_error::Unsupported`. `trace_bvh` and
`trace_bvh_scene` (through a top level, with a ray mask) are the CPU
reference a shader traversal is tested against: nearest hit, every triangle
opaque, watertight (Woop, Benthin and Wald), a box's far distance widened by
a few ulps.

## Native interop

A library that works on the backend's own objects (an upscaler SDK, a video
decoder) reaches them through `nx/gfx/native.h` and, on Vulkan,
`nx/gfx/vulkan.h`, never the backend's types. `native(dev)` hands out the
instance, adapter, device, graphics queue and the loader's proc-address
functions as opaque pointers tagged with their API; `native(dev, texture)` a
texture's image, sampled view and format; `native_layout` the image layout a
resource state stands for. A texture in a copy state may take any transfer
command in that layout, a clear, blit or resolve as well as a copy. Between
render passes `begin_native` hands out the command buffer and `end_native`
takes it back, binding again what the library may have bound over the
device's own. `wait_submitted` waits for the frames submitted so far for a
library that frees what they used; unlike `wait_idle` it frees nothing and
needs no other thread to stop.

`device_desc::native_driver` is a `native_driver_view`: a non-owning resolver
of symbols from a process-local driver library instead of the system's. Its
provider outlives the device and releases the library only after every
native object is destroyed.

Each Vulkan device calls through its own entry points, loaded through its own
instance's layers and driver, so devices with different layers or drivers in
one process stay apart. volk's process-wide entry points follow the device
made last: through the system loader they are its trampolines, which find
each handle's own device, and through a custom driver that driver's own.
Native code that may share a process with devices on other drivers loads
what it calls through the proc-address functions `native(dev)` hands out.

What such a library must enable it asks before the device exists, through
a `native_device_client` in `device_desc::native_clients`: instance and
device extensions, then a patch of the device's features (Vulkan: the
`VkPhysicalDeviceFeatures2` heading the pNext chain). The device enables the
extensions it has; if the clients' features fail, it is made with none of
their requests. `native_extension` says what was enabled. A client
may ask for a queue of its own (`queue_family`), which the device makes only
in a family none of its own queues use; `native(dev, client)` hands it back.
Vulkan makes the host synchronize each queue, so every submit and present
holds the queue's lock around the call alone; native code submits to a device
queue through `vk::submit_graphics`, which takes it. Present, which may wait
on the display, uses a second queue of the graphics family where the family
has one, so that wait holds up no submit; with one graphics queue it holds the
graphics queue's lock while it waits. A client's own queue is the client's to
synchronize.

`vk::wrap` adopts a 2D, single-mip Vulkan image shared (concurrent) with
every family `vk::queue_families` lists, giving it a handle, a bindless slot
and the device's own views. It retires as any texture does, then the device
drops its views and calls the image's `release`. A wrapped image is sampled
and copied from, never uploaded into: uploads hand images between the copy
and graphics families.

A client whose queue writes what frames read makes frames wait on the GPU,
not the CPU: `vk::acquire_frame_wait` hands it a device-owned timeline
semaphore (at most eight per device); the client signals it on its own queue
and, after submitting, names the value with `vk::wait_before_frame`. Every
later frame waits for the newest value named. `vk::release_frame_wait`
stops the waits, and the device destroys the semaphore once the first frame
submitted without it has completed, or with the device.

## GPU crash reporting

`device_desc::gpu_crash_mode` selects the crash service. `Disabled` collects
nothing; `Basic` records the device, the failed native operation, its result
and the last submitted frame; `Detailed` adds diagnostics that may cost
driver time; `Serialized` also runs the debug groups one after another, for
finding a loss. Reports go to nx-foundation's crash directory as the
`gpu-crash` kind: a versioned `gpu-report.json` naming the GPU objects
involved (late address-binding events resolved against a bounded inventory),
with vendor data as bounded attachments listed in its `attachments`.

Device loss is terminal: submission, presentation, uploads, swapchain
recreation and idle waits stop, `device_status` says so, and the caller shuts
down in order; teardown does not wait on the lost device. Vulkan prefers
`VK_KHR_device_fault`, falls back to `VK_EXT_device_fault`, and otherwise
still writes the basic report; Detailed mode adds vendor binary data and a
bounded history from `VK_EXT_device_address_binding_report`. Metal observes
every command buffer through its completion handler, and Detailed mode adds
encoder labels, states and debug signposts. A device publishes at most one
report.

On Vulkan, Detailed mode picks GPU breadcrumbs by the chosen GPU's vendor and
logs which it took:

| GPU | Breadcrumbs |
| --- | --- |
| NVIDIA | Nsight Aftermath, where the build found its SDK and its library loads, plus buffer markers |
| any GPU whose driver has `VK_AMD_buffer_marker` (AMD's and NVIDIA's do) | buffer markers |
| any other | none; the report has the device fault only |
| any, in `Serialized` mode | buffer fills |

Buffer markers have the GPU write when each debug group starts and ends, to
memory a lost device leaves readable, so the report lists the last groups and
which were running. `Serialized` mode gives the same list on every GPU, phones'
too, by filling the word between two full barriers. That keeps groups from
overlapping, so it is slow, and a loss it makes go away points at a missing
barrier. A group inside a render pass is not marked.

Nsight Aftermath (`NX_GFX_AFTERMATH_SDK`, found under an installed Nsight
Graphics by default) starts once an NVIDIA GPU is chosen, before the device is
made, which then enables `VK_NV_device_diagnostics_config` checkpoints, one per
debug group; on any other GPU its library is never loaded. Every module's
SPIR-V is kept and shader debug information collected, so on device loss the
report adds the decoded `gpu-aftermath.json` (faulting warps resolved to a
shader, instruction and, with source debug information, file and line), the raw
`gpu-aftermath.nv-gpudmp` and the `.nvdbg` files Nsight Graphics opens it with.
The wait for the dump is bounded.

## Testing

`nx_gfx_tests` (ctest label `gfx`) skips a case that needs a device where
none can be made, and fails one where validation reported an error on its
device. ctest runs it again (label `routes`) on the render-pass
route (`render passes: `) and the descriptor-heap route
(`descriptor heaps: `); the `ray_queries` route is checked with a device of
its own. Metal is maintained with the Vulkan backend but runs in none of
these tests off Apple hardware.

## References

- Karras: linear BVH construction (GPU top-level build).
- Woop, Benthin and Wald: watertight ray/triangle intersection.
