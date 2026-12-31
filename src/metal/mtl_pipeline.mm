
#include "src/metal/mtl_internal.h"

#include "core/foundation/platform/filesystem.h"
#include "nx/gfx/shaders/core_layout.h"
#include "src/pipeline_cache.h"

namespace nx::gfx::detail {
namespace {

NSURL *archive_url(const nx::string_view path) noexcept {
  if (path.empty())
    return nil;
  return [NSURL fileURLWithPath:to_ns_string(path)];
}

MTLPrimitiveType to_mtl_topology(const gfx::primitive_topology topology) noexcept {
  switch (topology) {
  case gfx::primitive_topology::TriangleStrip:
    return MTLPrimitiveTypeTriangleStrip;
  case gfx::primitive_topology::LineList:
    return MTLPrimitiveTypeLine;
  case gfx::primitive_topology::LineStrip:
    return MTLPrimitiveTypeLineStrip;
  case gfx::primitive_topology::PointList:
    return MTLPrimitiveTypePoint;
  case gfx::primitive_topology::TriangleList:
  default:
    return MTLPrimitiveTypeTriangle;
  }
}

MTLPrimitiveTopologyClass
to_mtl_topology_class(const gfx::primitive_topology topology) noexcept {
  switch (topology) {
  case gfx::primitive_topology::PointList:
    return MTLPrimitiveTopologyClassPoint;
  case gfx::primitive_topology::LineList:
  case gfx::primitive_topology::LineStrip:
    return MTLPrimitiveTopologyClassLine;
  default:
    return MTLPrimitiveTopologyClassTriangle;
  }
}

MTLCullMode to_mtl_cull(const gfx::cull_mode cull) noexcept {
  switch (cull) {
  case gfx::cull_mode::Front:
    return MTLCullModeFront;
  case gfx::cull_mode::Back:
    return MTLCullModeBack;
  case gfx::cull_mode::None:
  default:
    return MTLCullModeNone;
  }
}

MTLWinding to_mtl_winding(const gfx::front_face face) noexcept {
  return face == gfx::front_face::Clockwise ? MTLWindingClockwise
                                      : MTLWindingCounterClockwise;
}

/// Translates a gfx::blend_mode preset into Metal's factor/op pairs. The RHI names
/// intent rather than factors, so this is the one place the presets are
/// spelled out.
void apply_blend(MTLRenderPipelineColorAttachmentDescriptor *attachment,
                 const gfx::blend_state &blend) noexcept {
  attachment.writeMask =
      (blend.write_mask & 0x1 ? MTLColorWriteMaskRed : MTLColorWriteMaskNone) |
      (blend.write_mask & 0x2 ? MTLColorWriteMaskGreen : MTLColorWriteMaskNone) |
      (blend.write_mask & 0x4 ? MTLColorWriteMaskBlue : MTLColorWriteMaskNone) |
      (blend.write_mask & 0x8 ? MTLColorWriteMaskAlpha : MTLColorWriteMaskNone);

  if (!blend.enabled || blend.mode == gfx::blend_mode::Opaque) {
    attachment.blendingEnabled = NO;
    return;
  }

  attachment.blendingEnabled = YES;
  attachment.rgbBlendOperation = MTLBlendOperationAdd;
  attachment.alphaBlendOperation = MTLBlendOperationAdd;

  switch (blend.mode) {
  case gfx::blend_mode::AlphaBlend:
    attachment.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    break;
  case gfx::blend_mode::Premultiplied:
    attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    break;
  case gfx::blend_mode::Additive:
    attachment.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOne;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorZero;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOne;
    break;
  case gfx::blend_mode::PremultipliedAdditive:
    attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOne;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOne;
    break;
  case gfx::blend_mode::Screen:
    attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    break;
  case gfx::blend_mode::Multiply:
    attachment.sourceRGBBlendFactor = MTLBlendFactorDestinationColor;
    attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
    attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    break;
  case gfx::blend_mode::Opaque:
  default:
    attachment.blendingEnabled = NO;
    break;
  }
}

/// An entry point as a pipeline's worker finishes it (specialize).
struct MetalStage {
  id<MTLFunction> function = nil;
  id<MTLLibrary> library = nil;
  u32 features = ~0u;
};

MetalStage lookup_function(const MetalDeviceState &state,
                           const gfx::shader_entry &entry,
                           const nx::string_view pipeline_name,
                           const char *stage) noexcept {
  const MetalShader *shader = state.shaders.try_get(entry.shader);
  if (shader == nullptr || shader->library == nil) {
    nx::loge(log_rhi, "pipeline('{}'): {} shader handle is not live",
             pipeline_name, stage);
    return {};
  }

  NSString *name = to_ns_string(entry.entry_point);
  id<MTLFunction> function = [shader->library newFunctionWithName:name];
  if (function == nil) {
    nx::loge(log_rhi, "pipeline('{}'): no {} entry point '{}' in the library",
             pipeline_name, stage, entry.entry_point);
  }
  return {.function = function,
          .library = shader->library,
          .features = entry.features};
}

/// @p stage's function with its features constant set. Metal builds no
/// pipeline from a function whose constants are not, defaults or not.
id<MTLFunction> specialize(const MetalStage &stage,
                           const nx::string_view pipeline_name) {
  if (stage.function == nil ||
      stage.function.functionConstantsDictionary.count == 0)
    return stage.function;
  MTLFunctionConstantValues *values = [[MTLFunctionConstantValues alloc] init];
  [values setConstantValue:&stage.features
                      type:MTLDataTypeUInt
                   atIndex:NX_FEATURES_CONSTANT];
  NSError *error = nil;
  id<MTLFunction> function =
      [stage.library newFunctionWithName:stage.function.name
                          constantValues:values
                                   error:&error];
  if (function == nil)
    nx::loge(log_rhi, "pipeline('{}'): '{}' does not take its features: {}",
             pipeline_name, stage.function.name.UTF8String,
             error != nil ? error.localizedDescription.UTF8String
                          : "unknown error");
  return function;
}

struct MetalGraphicsPipelineJob {
  nx::string name;
  id<MTLDevice> device = nil;
  MetalStage vertex;
  MetalStage fragment;
  id<MTLBinaryArchive> archive = nil;
  nx::rw_lock *compile_lock = nullptr;
  MTLPixelFormat color_formats[MAX_COLOR_ATTACHMENTS] = {};
  gfx::blend_state blend[MAX_COLOR_ATTACHMENTS] = {};
  u32 color_count = 0;
  MTLPixelFormat depth_format = MTLPixelFormatInvalid;
  bool depth_has_stencil = false;
  gfx::primitive_topology topology = gfx::primitive_topology::TriangleList;
  gfx::cull_mode cull = gfx::cull_mode::None;
  gfx::front_face front_face = gfx::front_face::CounterClockwise;
  bool depth_test = false;
  bool depth_write = false;
  gfx::compare_op depth_compare = gfx::compare_op::LessOrEqual;
  u32 sample_count = 1;
};

struct MetalComputePipelineJob {
  nx::string name;
  id<MTLDevice> device = nil;
  MetalStage compute;
  id<MTLBinaryArchive> archive = nil;
  nx::rw_lock *compile_lock = nullptr;
  u32 group_size[3] = {1, 1, 1};
};

[[nodiscard]] bool prepare_graphics_pipeline(
    MetalDeviceState &state, const gfx::graphics_pipeline_desc &desc,
    MetalGraphicsPipelineJob &out) {
  MetalGraphicsPipelineJob job;
  job.name = nx::string(desc.name);
  job.device = state.device;
  job.vertex = lookup_function(state, desc.vertex, desc.name, "vertex");
  if (job.vertex.function == nil)
    return false;
  if (desc.fragment.shader.valid()) {
    job.fragment =
        lookup_function(state, desc.fragment, desc.name, "fragment");
    if (job.fragment.function == nil)
      return false;
  }
  job.archive = state.pipeline_archive;
  job.compile_lock = &state.pipeline_archive_lock;
  job.color_count = nx::min(desc.color_count, MAX_COLOR_ATTACHMENTS);
  for (u32 i = 0; i < job.color_count; ++i) {
    job.color_formats[i] = to_mtl_format(desc.color_formats[i]);
    if (job.color_formats[i] == MTLPixelFormatInvalid) {
      nx::loge(log_rhi,
               "create_graphics_pipeline('{}'): colour format {} is not "
               "supported by Metal",
               desc.name, to_string(desc.color_formats[i]));
      return false;
    }
    job.blend[i] = desc.blend[i];
  }
  if (desc.depth_format != gfx::format::Unknown) {
    job.depth_format = to_mtl_format(desc.depth_format);
    if (job.depth_format == MTLPixelFormatInvalid) {
      nx::loge(log_rhi,
               "create_graphics_pipeline('{}'): depth format {} is not "
               "supported by Metal",
               desc.name, to_string(desc.depth_format));
      return false;
    }
    job.depth_has_stencil = format_is_stencil(desc.depth_format);
  }
  job.topology = desc.topology;
  job.cull = desc.cull;
  job.front_face = desc.front_face;
  job.depth_test = desc.depth_test;
  job.depth_write = desc.depth_write;
  job.depth_compare = desc.depth_compare;
  job.sample_count = nx::max(desc.sample_count, 1u);
  out = std::move(job);
  return true;
}

[[nodiscard]] bool prepare_compute_pipeline(
    MetalDeviceState &state, const gfx::compute_pipeline_desc &desc,
    MetalComputePipelineJob &out) {
  MetalComputePipelineJob job;
  job.name = nx::string(desc.name);
  job.device = state.device;
  job.compute = lookup_function(state, desc.compute, desc.name, "compute");
  if (job.compute.function == nil)
    return false;
  job.archive = state.pipeline_archive;
  job.compile_lock = &state.pipeline_archive_lock;
  for (u32 i = 0; i < 3; ++i)
    job.group_size[i] = desc.group_size[i];
  if (job.group_size[0] == 0 || job.group_size[1] == 0 ||
      job.group_size[2] == 0) {
    const MetalShader *const shader =
        state.shaders.try_get(desc.compute.shader);
    if (shader == nullptr ||
        !shader->reflection.local_size(nx::id_string(desc.compute.entry_point),
                                       job.group_size)) {
      nx::loge(log_rhi,
               "create_compute_pipeline('{}'): no group_size given and the "
               "reflection sidecar does not state one for '{}'",
               desc.name, desc.compute.entry_point);
      return false;
    }
  }
  out = std::move(job);
  return true;
}

[[nodiscard]] MetalPipeline
compile_graphics_pipeline(const MetalGraphicsPipelineJob &job) {
  MetalPipeline pipeline;
  if (job.device == nil || job.vertex.function == nil || job.compile_lock == nullptr)
    return pipeline;

  @autoreleasepool {
    MTLRenderPipelineDescriptor *info =
        [[MTLRenderPipelineDescriptor alloc] init];
    info.label = to_ns_string(job.name.view());
    info.vertexFunction = specialize(job.vertex, job.name.view());
    info.fragmentFunction = specialize(job.fragment, job.name.view());
    if (info.vertexFunction == nil ||
        (job.fragment.function != nil && info.fragmentFunction == nil))
      return pipeline;
    info.rasterSampleCount = job.sample_count;
    info.inputPrimitiveTopology = to_mtl_topology_class(job.topology);
    for (u32 i = 0; i < job.color_count; ++i) {
      info.colorAttachments[i].pixelFormat = job.color_formats[i];
      apply_blend(info.colorAttachments[i], job.blend[i]);
    }
    if (job.depth_format != MTLPixelFormatInvalid) {
      info.depthAttachmentPixelFormat = job.depth_format;
      if (job.depth_has_stencil)
        info.stencilAttachmentPixelFormat = job.depth_format;
    }
    if (job.archive != nil)
      info.binaryArchives = @[ job.archive ];

    NSError *error = nil;
    {
      // Compiles look the archive up together; only adding to it is alone.
      const nx::scoped_shared_lock<nx::rw_lock> reading(*job.compile_lock);
      pipeline.render =
          [job.device newRenderPipelineStateWithDescriptor:info error:&error];
    }
    if (pipeline.render == nil) {
      nx::loge(log_rhi, "create_graphics_pipeline('{}'): {}", job.name,
               error != nil ? [[error localizedDescription] UTF8String]
                            : "newRenderPipelineState failed");
      return {};
    }
    if (job.archive != nil) {
      const nx::scoped_lock<nx::rw_lock> adding(*job.compile_lock);
      NSError *add_error = nil;
      if (![job.archive addRenderPipelineFunctionsWithDescriptor:info
                                                           error:&add_error])
        nx::logd(log_rhi, "pipeline archive: '{}' not cached: {}", job.name,
                 add_error != nil
                     ? [[add_error localizedDescription] UTF8String]
                     : "unknown error");
    }
    // Made even with depth off: an encoder keeps the last state set, so a
    // pipeline that set none would test and write as the one before it.
    MTLDepthStencilDescriptor *depth = [[MTLDepthStencilDescriptor alloc] init];
    depth.label = to_ns_string(job.name.view());
    depth.depthCompareFunction = job.depth_test
                                     ? to_mtl_compare(job.depth_compare)
                                     : MTLCompareFunctionAlways;
    depth.depthWriteEnabled = job.depth_write ? YES : NO;
    pipeline.depth_stencil =
        [job.device newDepthStencilStateWithDescriptor:depth];
  }
  pipeline.topology = to_mtl_topology(job.topology);
  pipeline.cull = to_mtl_cull(job.cull);
  pipeline.winding = to_mtl_winding(job.front_face);
  pipeline.is_compute = false;
  return pipeline;
}

[[nodiscard]] MetalPipeline
compile_compute_pipeline(const MetalComputePipelineJob &job) {
  MetalPipeline pipeline;
  if (job.device == nil || job.compute.function == nil || job.compile_lock == nullptr)
    return pipeline;

  @autoreleasepool {
    MTLComputePipelineDescriptor *info =
        [[MTLComputePipelineDescriptor alloc] init];
    info.label = to_ns_string(job.name.view());
    info.computeFunction = specialize(job.compute, job.name.view());
    if (info.computeFunction == nil)
      return pipeline;
    if (job.archive != nil)
      info.binaryArchives = @[ job.archive ];

    NSError *error = nil;
    {
      const nx::scoped_shared_lock<nx::rw_lock> reading(*job.compile_lock);
      pipeline.compute = [job.device
          newComputePipelineStateWithDescriptor:info
                                        options:MTLPipelineOptionNone
                                     reflection:nullptr
                                          error:&error];
    }
    if (pipeline.compute == nil) {
      nx::loge(log_rhi, "create_compute_pipeline('{}'): {}", job.name,
               error != nil ? [[error localizedDescription] UTF8String]
                            : "newComputePipelineState failed");
      return {};
    }
    if (job.archive != nil) {
      const nx::scoped_lock<nx::rw_lock> adding(*job.compile_lock);
      NSError *add_error = nil;
      if (![job.archive addComputePipelineFunctionsWithDescriptor:info
                                                            error:&add_error])
        nx::logd(log_rhi, "pipeline archive: '{}' not cached: {}", job.name,
                 add_error != nil
                     ? [[add_error localizedDescription] UTF8String]
                     : "unknown error");
    }
    pipeline.threads_per_group =
        MTLSizeMake(job.group_size[0], job.group_size[1], job.group_size[2]);
    const NSUInteger declared = nx::cast<NSUInteger>(job.group_size[0]) *
                                job.group_size[1] * job.group_size[2];
    if (declared > pipeline.compute.maxTotalThreadsPerThreadgroup) {
      nx::loge(log_rhi,
               "create_compute_pipeline('{}'): {} threads per group exceeds "
               "this device's limit of {}",
               job.name, declared,
               pipeline.compute.maxTotalThreadsPerThreadgroup);
      return {};
    }
  }
  pipeline.is_compute = true;
  return pipeline;
}

}

void create_pipeline_archive(MetalDeviceState &state,
                             const nx::string_view path, const u64 max_size) {
  state.pipeline_archive_path = nx::string(path);
  state.pipeline_archive_limit = pipeline_cache_limit(max_size);
  if (path.empty())
    return;

  @autoreleasepool {
    MTLBinaryArchiveDescriptor *info =
        [[MTLBinaryArchiveDescriptor alloc] init];

    // Metal reads the file itself, so only its size is looked at here.
    const u64 size =
        pipeline_cache_file_size(path, state.pipeline_archive_limit);
    if (size > 0)
      info.url = archive_url(path);

    NSError *error = nil;
    state.pipeline_archive =
        [state.device newBinaryArchiveWithDescriptor:info error:&error];

    if (state.pipeline_archive == nil && info.url != nil) {
      refuse_pipeline_cache(path, size,
                            error != nil
                                ? [[error localizedDescription] UTF8String]
                                : "Metal would not open it");
      info.url = nil;
      error = nil;
      state.pipeline_archive =
          [state.device newBinaryArchiveWithDescriptor:info error:&error];
    }

    if (state.pipeline_archive == nil) {
      nx::logw(log_rhi, "pipeline archive unavailable: {}",
               error != nil ? [[error localizedDescription] UTF8String]
                            : "unknown error");
      return;
    }
    state.pipeline_archive.label = @"pipelines";

    if (info.url != nil) {
      state.pipeline_archive_loaded_size = size;
      nx::logd(log_rhi, "pipeline archive: loaded {} bytes", size);
    }
  }
}

bool save_pipeline_archive(MetalDeviceState &state) noexcept {
  if (state.pipeline_archive == nil)
    return false;

  const nx::scoped_lock<nx::rw_lock> held(state.pipeline_archive_lock);
  if (state.pipeline_archive_path.empty())
    return false;

  const nx::string_view parent =
      nx::fs::path::parent_path(state.pipeline_archive_path.view());
  if (!parent.empty() && !nx::fs::exists(parent))
    (void)nx::fs::create_directories(parent);

  // Staged, as the archive's size is known only once it is written.
  nx::fs::staged_file staged(state.pipeline_archive_path.view());
  @autoreleasepool {
    NSError *error = nil;
    if (![state.pipeline_archive
            serializeToURL:archive_url(staged.temporary_path().native())
                     error:&error]) {
      nx::logd(log_rhi, "pipeline archive not written: {}",
               error != nil ? [[error localizedDescription] UTF8String]
                            : "unknown error");
      return false;
    }
  }
  const u64 size = nx::fs::stat_file(staged.temporary_path()).size;
  if (!pipeline_cache_fits(state.pipeline_archive_path.view(), size,
                           state.pipeline_archive_limit,
                           state.pipeline_archive_loaded_size)) {
    state.pipeline_archive_path.clear();
    return false;
  }
  if (!staged.commit()) {
    nx::logw(log_rhi, "pipeline archive: could not write {}",
             state.pipeline_archive_path);
    return false;
  }
  nx::logd(log_rhi, "pipeline archive: saved {} bytes", size);
  return true;
}

gfx::shader_handle MetalDevice::create_shader(const gfx::shader_desc &desc) {
  if (m_state == nullptr)
    return {};

  if (desc.code == nullptr || desc.code_size == 0) {
    nx::loge(log_rhi, "create_shader('{}'): empty blob", desc.name);
    return {};
  }

  MetalShader shader;
  @autoreleasepool {
    // The blob is the caller's and may go away as soon as this returns, so the
    // dispatch_data must own a copy. DISPATCH_DATA_DESTRUCTOR_DEFAULT is
    // exactly that: it copies the bytes.
    dispatch_data_t data =
        dispatch_data_create(desc.code, nx::cast<size_t>(desc.code_size),
                             nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);

    NSError *error = nil;
    shader.library = [m_state->device newLibraryWithData:data error:&error];
    if (shader.library == nil) {
      nx::loge(log_rhi, "create_shader('{}'): {}", desc.name,
               error != nil ? [[error localizedDescription] UTF8String]
                            : "newLibraryWithData failed");
      return {};
    }
    shader.library.label = to_ns_string(desc.name);
  }

  if (desc.reflection != nullptr)
    shader.reflection = *desc.reflection;

  return m_state->shaders.insert(std::move(shader));
}

const gfx::shader_reflection &
MetalDevice::reflection(const gfx::shader_handle handle) const noexcept {
  static const gfx::shader_reflection empty;
  if (m_state == nullptr)
    return empty;
  const MetalShader *shader = m_state->shaders.try_get(handle);
  return shader != nullptr ? shader->reflection : empty;
}

void MetalDevice::destroy_shader(const gfx::shader_handle handle) noexcept {
  if (m_state == nullptr || !handle.valid())
    return;
  retire(*m_state, {.shader = handle});
}

namespace {

/// A gfx::pipeline_job's payload: the snapshot to compile and, once compiled, the
/// pipeline it made.
struct MetalPipelineJob {
  const MetalDeviceState *state = nullptr;
  bool compute = false;
  MetalGraphicsPipelineJob graphics;
  MetalComputePipelineJob compute_work;
  MetalPipeline compiled;
};

bool compile_job(void *const payload) {
  MetalPipelineJob &job = *static_cast<MetalPipelineJob *>(payload);
  job.compiled = job.compute ? compile_compute_pipeline(job.compute_work)
                             : compile_graphics_pipeline(job.graphics);
  return job.compute ? job.compiled.compute != nil
                     : job.compiled.render != nil;
}

} // namespace

gfx::pipeline_job MetalDevice::prepare_pipeline(const gfx::graphics_pipeline_desc &desc) {
  if (m_state == nullptr)
    return {};
  MetalPipelineJob job{.state = m_state};
  if (!prepare_graphics_pipeline(*m_state, desc, job.graphics))
    return {};
  return detail::pipeline_job_access::adopt(std::move(job), &compile_job,
                                          &m_pipeline_compile_workload);
}

gfx::pipeline_job MetalDevice::prepare_pipeline(const gfx::compute_pipeline_desc &desc) {
  if (m_state == nullptr)
    return {};
  MetalPipelineJob job{.state = m_state, .compute = true};
  if (!prepare_compute_pipeline(*m_state, desc, job.compute_work))
    return {};
  return detail::pipeline_job_access::adopt(std::move(job), &compile_job,
                                          &m_pipeline_compile_workload);
}

gfx::pipeline_handle MetalDevice::publish_pipeline(gfx::pipeline_job &&opaque) {
  if (m_state == nullptr)
    return {};
  MetalPipelineJob job =
      detail::pipeline_job_access::take<MetalPipelineJob>(opaque);
  MetalPipeline &native = job.compiled;
  if (job.state != m_state || (!native.is_compute && native.render == nil) ||
      (native.is_compute && native.compute == nil))
    return {};
  return m_state->pipelines.insert(std::move(native));
}

void MetalDevice::destroy_pipeline(const gfx::pipeline_handle handle) noexcept {
  if (m_state == nullptr || !handle.valid())
    return;
  retire(*m_state, {.pipeline = handle});
}

void MetalCommandContext::bind_pipeline(const gfx::pipeline_handle handle) {
  if (m_state == nullptr)
    return;

  const MetalPipeline *pipeline = m_state->pipelines.try_get(handle);
  if (pipeline == nullptr) {
    nx::loge(log_rhi, "bind_pipeline: handle is not live");
    return;
  }

  if (pipeline->is_compute) {
    if (ctx_slot().compute_encoder == nil) {
      nx::loge(log_rhi, "bind_pipeline: a compute pipeline needs a compute "
                        "pass (begin_compute_pass)");
      return;
    }
    [ctx_slot().compute_encoder setComputePipelineState:pipeline->compute];
    ctx_slot().bound_threads_per_group = pipeline->threads_per_group;
    ctx_slot().has_bound_pipeline = true;
    return;
  }

  id<MTLRenderCommandEncoder> encoder = ctx_slot().encoder;
  if (encoder == nil) {
    nx::loge(log_rhi, "bind_pipeline outside a render pass");
    return;
  }

  [encoder setRenderPipelineState:pipeline->render];
  [encoder setCullMode:pipeline->cull];
  [encoder setFrontFacingWinding:pipeline->winding];
  if (pipeline->depth_stencil != nil)
    [encoder setDepthStencilState:pipeline->depth_stencil];

  ctx_slot().bound_topology = pipeline->topology;
  ctx_slot().has_bound_pipeline = true;
}

void MetalCommandContext::set_cull_mode(const gfx::cull_mode cull) {
  if (m_state != nullptr && ctx_slot().encoder != nil)
    [ctx_slot().encoder setCullMode:to_mtl_cull(cull)];
}

void MetalCommandContext::set_front_face(const gfx::front_face face) {
  if (m_state != nullptr && ctx_slot().encoder != nil)
    [ctx_slot().encoder setFrontFacingWinding:to_mtl_winding(face)];
}

void MetalCommandContext::push_constants(const void *data, const u32 size,
                                         const u32 offset) {
  if (m_state == nullptr || data == nullptr || size == 0)
    return;
  if (ctx_slot().encoder == nil && ctx_slot().compute_encoder == nil) {
    nx::loge(log_rhi, "push_constants outside a pass");
    return;
  }

  if (offset + size > PUSH_CONSTANT_SIZE) {
    nx::loge(log_rhi, "push_constants: {} bytes at offset {} exceeds the {} "
                      "byte push block",
             size, offset, PUSH_CONSTANT_SIZE);
    return;
  }

  std::memcpy(ctx_slot().push_constants + offset, data, size);

  if (ctx_slot().compute_encoder != nil) {
    [ctx_slot().compute_encoder setBytes:ctx_slot().push_constants
                                length:PUSH_CONSTANT_SIZE
                               atIndex:PUSH_CONSTANT_BUFFER_INDEX];
    return;
  }

  [ctx_slot().encoder setVertexBytes:ctx_slot().push_constants
                            length:PUSH_CONSTANT_SIZE
                           atIndex:PUSH_CONSTANT_BUFFER_INDEX];
  [ctx_slot().encoder setFragmentBytes:ctx_slot().push_constants
                              length:PUSH_CONSTANT_SIZE
                             atIndex:PUSH_CONSTANT_BUFFER_INDEX];
}

void MetalCommandContext::bind_constants(const u64 address) {
  if (m_state == nullptr)
    return;
  if (ctx_slot().encoder == nil && ctx_slot().compute_encoder == nil) {
    nx::loge(log_rhi, "bind_constants outside a pass");
    return;
  }
  const ConstantBuffers::Place place = m_state->constant_buffers.find(address);
  const MetalBuffer *const buffer = m_state->buffers.try_get(place.buffer);
  if (buffer == nullptr || place.offset % CONSTANTS_ALIGNMENT != 0) {
    nx::loge(log_rhi,
             "bind_constants: {:#x} is not an aligned address in a live "
             "uniform buffer",
             address);
    return;
  }

  if (ctx_slot().compute_encoder != nil) {
    [ctx_slot().compute_encoder setBuffer:buffer->buffer
                                   offset:place.offset
                                  atIndex:CONSTANTS_BUFFER_INDEX];
    return;
  }

  [ctx_slot().encoder setVertexBuffer:buffer->buffer
                               offset:place.offset
                              atIndex:CONSTANTS_BUFFER_INDEX];
  [ctx_slot().encoder setFragmentBuffer:buffer->buffer
                                 offset:place.offset
                                atIndex:CONSTANTS_BUFFER_INDEX];
}

void MetalCommandContext::draw(const u32 vertex_count, const u32 instance_count,
                               const u32 first_vertex,
                               const u32 first_instance) {
  if (m_state == nullptr || ctx_slot().encoder == nil || vertex_count == 0)
    return;
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "draw without a bound pipeline");
    return;
  }

  [ctx_slot().encoder drawPrimitives:ctx_slot().bound_topology
                       vertexStart:first_vertex
                       vertexCount:vertex_count
                     instanceCount:instance_count
                      baseInstance:first_instance];
}

void MetalCommandContext::bind_index_buffer(const gfx::buffer_handle handle,
                                            const gfx::index_type type,
                                            const u64 offset) {
  if (m_state == nullptr)
    return;

  const MetalBuffer *buffer = m_state->buffers.try_get(handle);
  if (buffer == nullptr || buffer->buffer == nil) {
    nx::loge(log_rhi, "bind_index_buffer: handle is not live");
    return;
  }

  ctx_slot().index_buffer = buffer->buffer;
  ctx_slot().index_type =
      type == gfx::index_type::U32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
  ctx_slot().index_stride = type == gfx::index_type::U32 ? 4u : 2u;
  ctx_slot().index_buffer_offset = offset;
}

void MetalCommandContext::draw_indexed(const u32 index_count,
                                       const u32 instance_count,
                                       const u32 first_index,
                                       const i32 vertex_offset,
                                       const u32 first_instance) {
  if (m_state == nullptr || ctx_slot().encoder == nil || index_count == 0)
    return;
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "draw_indexed without a bound pipeline");
    return;
  }
  if (ctx_slot().index_buffer == nil) {
    nx::loge(log_rhi, "draw_indexed without a bound index buffer");
    return;
  }

  // Vulkan takes first_index as an element count; Metal wants a byte offset
  // into the buffer, so it folds into the base offset here.
  const u64 offset = ctx_slot().index_buffer_offset +
                     nx::cast<u64>(first_index) * ctx_slot().index_stride;

  [ctx_slot().encoder drawIndexedPrimitives:ctx_slot().bound_topology
                               indexCount:index_count
                                indexType:ctx_slot().index_type
                              indexBuffer:ctx_slot().index_buffer
                        indexBufferOffset:offset
                            instanceCount:instance_count
                               baseVertex:vertex_offset
                             baseInstance:first_instance];
}

void MetalCommandContext::dispatch(const u32 groups_x, const u32 groups_y,
                                   const u32 groups_z) {
  if (m_state == nullptr || groups_x == 0 || groups_y == 0 || groups_z == 0)
    return;

  id<MTLComputeCommandEncoder> encoder = ctx_slot().compute_encoder;
  if (encoder == nil) {
    nx::loge(log_rhi, "dispatch outside a compute pass");
    return;
  }
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "dispatch without a bound pipeline");
    return;
  }

  [encoder dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, groups_z)
          threadsPerThreadgroup:ctx_slot().bound_threads_per_group];
}

void MetalCommandContext::draw_indirect(const gfx::buffer_handle handle,
                                        const u64 offset, const u32 draw_count,
                                        const u32 stride) {
  if (m_state == nullptr || ctx_slot().encoder == nil || draw_count == 0)
    return;
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "draw_indirect without a bound pipeline");
    return;
  }
  const MetalBuffer *buffer = m_state->buffers.try_get(handle);
  if (buffer == nullptr || buffer->buffer == nil)
    return;

  const u64 step =
      stride != 0 ? stride : nx::cast<u64>(sizeof(gfx::draw_indirect_command));
  for (u32 i = 0; i < draw_count; ++i) {
    [ctx_slot().encoder drawPrimitives:ctx_slot().bound_topology
                       indirectBuffer:buffer->buffer
                 indirectBufferOffset:offset + nx::cast<u64>(i) * step];
  }
}

void MetalCommandContext::draw_mesh_tasks_indirect(gfx::buffer_handle, u64, u32,
                                                   u32) {
  nx::loge(log_rhi, "draw_mesh_tasks_indirect: Metal has no mesh pipelines");
}

void MetalCommandContext::draw_indexed_indirect(const gfx::buffer_handle handle,
                                                const u64 offset,
                                                const u32 draw_count,
                                                const u32 stride) {
  if (m_state == nullptr || ctx_slot().encoder == nil || draw_count == 0)
    return;
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "draw_indexed_indirect without a bound pipeline");
    return;
  }
  if (ctx_slot().index_buffer == nil) {
    nx::loge(log_rhi, "draw_indexed_indirect without an index buffer");
    return;
  }
  const MetalBuffer *buffer = m_state->buffers.try_get(handle);
  if (buffer == nullptr || buffer->buffer == nil)
    return;

  const u64 step =
      stride != 0 ? stride : nx::cast<u64>(sizeof(gfx::draw_indexed_indirect_command));
  for (u32 i = 0; i < draw_count; ++i) {
    [ctx_slot().encoder drawIndexedPrimitives:ctx_slot().bound_topology
                                    indexType:ctx_slot().index_type
                                  indexBuffer:ctx_slot().index_buffer
                            indexBufferOffset:ctx_slot().index_buffer_offset
                               indirectBuffer:buffer->buffer
                         indirectBufferOffset:offset +
                                              nx::cast<u64>(i) * step];
  }
}

void MetalCommandContext::dispatch_indirect(const gfx::buffer_handle handle,
                                            const u64 offset) {
  if (m_state == nullptr)
    return;
  id<MTLComputeCommandEncoder> encoder = ctx_slot().compute_encoder;
  if (encoder == nil) {
    nx::loge(log_rhi, "dispatch_indirect outside a compute pass");
    return;
  }
  if (!ctx_slot().has_bound_pipeline) {
    nx::loge(log_rhi, "dispatch_indirect without a bound pipeline");
    return;
  }
  const MetalBuffer *buffer = m_state->buffers.try_get(handle);
  if (buffer == nullptr || buffer->buffer == nil)
    return;

  [encoder dispatchThreadgroupsWithIndirectBuffer:buffer->buffer
                             indirectBufferOffset:offset
                            threadsPerThreadgroup:ctx_slot()
                                                      .bound_threads_per_group];
}

}
