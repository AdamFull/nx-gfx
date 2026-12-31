
#include "src/vulkan/vk_device.h"

#include "nx/gfx/shaders/core_layout.h"

#include "core/foundation/diagnostics/log.h"
#include "core/foundation/platform/filesystem.h"
#include "src/pipeline_cache.h"

#include <cstring>
#include <iterator>
#include <span>

namespace nx::gfx::detail {

/// Owner-thread snapshot of everything vkCreateGraphicsPipelines needs. Shader
/// modules are immutable Vulkan objects; their gfx::shader_handle owners remain
/// live until the worker finishes. No engine handle table is touched by the
/// worker.
struct VulkanGraphicsPipelineCompileJob {
  nx::string name;
  /// The vertex or mesh stage.
  VkShaderStageFlagBits primitive_stage = VK_SHADER_STAGE_VERTEX_BIT;
  nx::string primitive_entry;
  nx::string fragment_entry;
  u32 primitive_features = ~0u;
  u32 fragment_features = ~0u;
  VkShaderModule primitive = VK_NULL_HANDLE;
  VkShaderModule fragment = VK_NULL_HANDLE;
  gfx::format color_formats[MAX_COLOR_ATTACHMENTS] = {};
  u32 color_count = 0;
  gfx::format depth_format = gfx::format::Unknown;
  gfx::blend_state blend[MAX_COLOR_ATTACHMENTS] = {};
  gfx::primitive_topology topology = gfx::primitive_topology::TriangleList;
  gfx::cull_mode cull = gfx::cull_mode::None;
  gfx::front_face front_face = gfx::front_face::CounterClockwise;
  bool depth_test = false;
  bool depth_write = false;
  gfx::compare_op depth_compare = gfx::compare_op::LessOrEqual;
  u32 sample_count = 1;
  bool sample_shading = false;
  bool reads_constants = false;
};

struct VulkanComputePipelineCompileJob {
  nx::string name;
  nx::string entry;
  u32 features = ~0u;
  VkShaderModule shader = VK_NULL_HANDLE;
  bool reads_constants = false;
};

/// RAII owner for an unpublished native pipeline. Cancellation and failed
/// publication therefore cannot leak the driver object.
class VulkanCompiledPipeline {
public:
  VulkanCompiledPipeline() = default;
  ~VulkanCompiledPipeline() { reset(); }

  VulkanCompiledPipeline(const VulkanCompiledPipeline &) = delete;
  VulkanCompiledPipeline &operator=(const VulkanCompiledPipeline &) = delete;

  VulkanCompiledPipeline(VulkanCompiledPipeline &&other) noexcept
      : m_owner(other.m_owner), m_pipeline(other.m_pipeline),
        m_bind_point(other.m_bind_point), m_cull(other.m_cull),
        m_front_face(other.m_front_face),
        m_reads_constants(other.m_reads_constants),
        m_name(std::move(other.m_name)) {
    other.m_owner = nullptr;
    other.m_pipeline = VK_NULL_HANDLE;
  }

  VulkanCompiledPipeline &operator=(VulkanCompiledPipeline &&other) noexcept {
    if (this != &other) {
      reset();
      m_owner = other.m_owner;
      m_pipeline = other.m_pipeline;
      m_bind_point = other.m_bind_point;
      m_cull = other.m_cull;
      m_front_face = other.m_front_face;
      m_reads_constants = other.m_reads_constants;
      m_name = std::move(other.m_name);
      other.m_owner = nullptr;
      other.m_pipeline = VK_NULL_HANDLE;
    }
    return *this;
  }

  [[nodiscard]] bool valid() const noexcept {
    return m_pipeline != VK_NULL_HANDLE;
  }

private:
  friend class VulkanDevice;

  void reset() noexcept {
    if (m_owner != nullptr && m_pipeline != VK_NULL_HANDLE)
      m_owner->vk().vkDestroyPipeline(m_owner->vk_device(), m_pipeline,
                                      nullptr);
    m_owner = nullptr;
    m_pipeline = VK_NULL_HANDLE;
    m_name.clear();
  }

  const VulkanDevice *m_owner = nullptr;
  VkPipeline m_pipeline = VK_NULL_HANDLE;
  VkPipelineBindPoint m_bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
  VkCullModeFlags m_cull = VK_CULL_MODE_NONE;
  VkFrontFace m_front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  bool m_reads_constants = false;
  nx::string m_name;
};

/// A gfx::pipeline_job's payload: the snapshot to compile and, once compiled,
/// the native pipeline it made.
struct VulkanPipelineJob {
  const VulkanDevice *device = nullptr;
  bool compute = false;
  VulkanGraphicsPipelineCompileJob graphics;
  VulkanComputePipelineCompileJob compute_work;
  VulkanCompiledPipeline compiled;
};

namespace {

VkPrimitiveTopology
to_vk_topology(const gfx::primitive_topology topology) noexcept {
  switch (topology) {
  case gfx::primitive_topology::TriangleList:
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  case gfx::primitive_topology::TriangleStrip:
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  case gfx::primitive_topology::LineList:
    return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
  case gfx::primitive_topology::LineStrip:
    return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
  default:
    return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
  }
}

VkCullModeFlags to_vk_cull(const gfx::cull_mode cull) noexcept {
  switch (cull) {
  case gfx::cull_mode::Front:
    return VK_CULL_MODE_FRONT_BIT;
  case gfx::cull_mode::Back:
    return VK_CULL_MODE_BACK_BIT;
  default:
    return VK_CULL_MODE_NONE;
  }
}

VkFrontFace to_vk_front_face(const gfx::front_face face) noexcept {
  return face == gfx::front_face::Clockwise ? VK_FRONT_FACE_CLOCKWISE
                                            : VK_FRONT_FACE_COUNTER_CLOCKWISE;
}

VkPipelineColorBlendAttachmentState
to_vk_blend(const gfx::blend_state &state) noexcept {
  VkPipelineColorBlendAttachmentState out{};
  out.colorWriteMask = 0;
  if (state.write_mask & 0x1)
    out.colorWriteMask |= VK_COLOR_COMPONENT_R_BIT;
  if (state.write_mask & 0x2)
    out.colorWriteMask |= VK_COLOR_COMPONENT_G_BIT;
  if (state.write_mask & 0x4)
    out.colorWriteMask |= VK_COLOR_COMPONENT_B_BIT;
  if (state.write_mask & 0x8)
    out.colorWriteMask |= VK_COLOR_COMPONENT_A_BIT;

  out.blendEnable = state.enabled ? VK_TRUE : VK_FALSE;
  out.colorBlendOp = VK_BLEND_OP_ADD;
  out.alphaBlendOp = VK_BLEND_OP_ADD;
  out.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  out.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;

  switch (state.mode) {
  case gfx::blend_mode::AlphaBlend:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    break;
  case gfx::blend_mode::Premultiplied:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    break;
  case gfx::blend_mode::Additive:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    break;
  case gfx::blend_mode::PremultipliedAdditive:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    break;
  case gfx::blend_mode::Multiply:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    break;
  case gfx::blend_mode::Screen:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    break;
  case gfx::blend_mode::Opaque:
  case gfx::blend_mode::Count:
    out.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    out.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
    break;
  }
  return out;
}

VkShaderModule create_module(const VulkanDevice &owner, VkDevice device,
                             const void *code, const usize size) noexcept {
  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = size;
  info.pCode = static_cast<const u32 *>(code);
  VkShaderModule module = VK_NULL_HANDLE;
  NX_VK_DEVICE_CHECK(
      owner, owner.vk().vkCreateShaderModule(device, &info, nullptr, &module));
  return module;
}

/// Why @p data cannot be a cache for @p props, from its
/// VkPipelineCacheHeaderVersionOne; empty where its header fits it.
[[nodiscard]] nx::string_view
cache_header_problem(const std::span<const u8> data,
                     const VkPhysicalDeviceProperties &props) noexcept {
  constexpr usize HEADER_SIZE = 16 + VK_UUID_SIZE;
  if (data.size() < HEADER_SIZE)
    return "it is shorter than a cache header";
  const auto field = [&data](const usize at) {
    u32 value = 0;
    std::memcpy(&value, data.data() + at, sizeof(value));
    return value;
  };
  const u32 header_size = field(0);
  if (header_size < HEADER_SIZE || header_size > data.size())
    return "its header size does not fit the file";
  if (field(4) != VK_PIPELINE_CACHE_HEADER_VERSION_ONE)
    return "its header version is not one";
  if (field(8) != props.vendorID || field(12) != props.deviceID)
    return "it is for another device";
  if (std::memcmp(data.data() + 16, props.pipelineCacheUUID, VK_UUID_SIZE) != 0)
    return "it is for another driver";
  return {};
}

} // namespace

bool VulkanDevice::create_pipeline_cache(const nx::string_view path,
                                         pipeline_cache_reader &file) {
  m_pipeline_cache_path = path;

  VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  {
    const pipeline_cache_bytes initial = file.take();
    VkPhysicalDeviceProperties props{};
    m_vki.vkGetPhysicalDeviceProperties(m_physical_device, &props);
    const nx::string_view problem =
        initial.empty()
            ? nx::string_view{}
            : cache_header_problem({initial.data(), initial.size()}, props);
    if (!problem.empty()) {
      refuse_pipeline_cache(path, initial.size(), problem);
    } else if (!initial.empty()) {
      info.initialDataSize = initial.size();
      info.pInitialData = initial.data();
      // Not a device failure: a driver refuses data with any error it likes.
      const VkResult made = m_vk.vkCreatePipelineCache(m_device, &info, nullptr,
                                                       &m_pipeline_cache);
      if (made == VK_SUCCESS) {
        m_pipeline_cache_saved_size = initial.size();
        m_pipeline_cache_loaded_size = initial.size();
        nx::logd(nx::log::rhi, "pipeline cache: loaded {} bytes",
                 initial.size());
      } else {
        m_pipeline_cache = VK_NULL_HANDLE;
        refuse_pipeline_cache(path, initial.size(), vk_result_string(made));
      }
    }
  }

  if (m_pipeline_cache == VK_NULL_HANDLE) {
    info.initialDataSize = 0;
    info.pInitialData = nullptr;
    NX_VK_DEVICE_TRY(*this, m_vk.vkCreatePipelineCache(m_device, &info, nullptr,
                                                       &m_pipeline_cache));
  }
  set_object_name(vk_handle_value(m_pipeline_cache),
                  VK_OBJECT_TYPE_PIPELINE_CACHE, "pipeline cache");
  return true;
}

bool VulkanDevice::save_pipeline_cache() noexcept {
  if (device_status() == gfx::gpu_device_status::Lost ||
      m_pipeline_cache == VK_NULL_HANDLE)
    return false;

  const nx::scoped_lock<nx::mutex> held(m_pipeline_cache_lock);
  if (m_pipeline_cache_path.empty())
    return false;

  usize size = 0;
  pipeline_cache_bytes data;
  {
    // Compiles wait from the size query through the copy. One that adds to
    // the cache between them makes NVIDIA's driver write past the size asked
    // for, where the spec cuts the copy (VK_INCOMPLETE); Intel Arc's faults
    // reading a cache while one compiles.
    const nx::scoped_lock<nx::rw_lock> alone(m_pipeline_cache_use);
    if (NX_VK_DEVICE_CHECK(
            *this, m_vk.vkGetPipelineCacheData(m_device, m_pipeline_cache,
                                               &size, nullptr)) != VK_SUCCESS ||
        size == 0)
      return false;
    // A cache only grows, so one the size of what the file holds has nothing
    // the file lacks; rewriting a large cache on every device's exit is slow.
    if (size == m_pipeline_cache_saved_size)
      return true;
    if (!pipeline_cache_fits(m_pipeline_cache_path, size,
                             m_pipeline_cache_limit,
                             m_pipeline_cache_loaded_size)) {
      m_pipeline_cache_path.clear();
      return false;
    }
    data = pipeline_cache_bytes(size);
    if (data.empty()) {
      nx::logw(nx::log::rhi, "pipeline cache: no memory to save {} bytes",
               size);
      return false;
    }
    if (NX_VK_DEVICE_CHECK(*this, m_vk.vkGetPipelineCacheData(
                                      m_device, m_pipeline_cache, &size,
                                      data.data())) != VK_SUCCESS ||
        size == 0)
      return false;
  }

  if (!nx::fs::file_write_atomic(m_pipeline_cache_path, {data.data(), size})) {
    nx::logw(nx::log::rhi, "pipeline cache: could not write {}",
             m_pipeline_cache_path);
    return false;
  }
  m_pipeline_cache_saved_size = size;
  nx::logd(nx::log::rhi, "pipeline cache: saved {} bytes", size);
  return true;
}

namespace {

/// Names every OpEntryPoint in @p code. Leaves @p out empty if the blob is not
/// SPIR-V this can walk, which the callers read as "do not check".
[[nodiscard]] const SpirvEntry *
find_entry(const VulkanShader &shader, const nx::string_view name) noexcept {
  for (const SpirvEntry &entry : shader.entry_points)
    if (entry.name.view() == name)
      return &entry;
  return nullptr;
}

[[nodiscard]] bool declares_entry(const VulkanShader &shader,
                                  const nx::string_view entry) noexcept {
  return shader.entry_points.empty() || find_entry(shader, entry) != nullptr;
}

[[nodiscard]] bool reads_constants(const VulkanShader *const shader,
                                   const nx::string_view name) noexcept {
  if (shader == nullptr)
    return false;
  const SpirvEntry *const entry = find_entry(*shader, name);
  return entry != nullptr && entry->reads_constants;
}

/// Sets @p stage's features constant to @p features, which must outlive the
/// compile; a shader keeps its default for all ones.
class FeaturesConstant {
public:
  FeaturesConstant(const u32 &features,
                   VkPipelineShaderStageCreateInfo &stage) noexcept
      : m_info{.mapEntryCount = 1,
               .pMapEntries = &m_entry,
               .dataSize = sizeof(features),
               .pData = &features} {
    if (features != ~0u)
      stage.pSpecializationInfo = &m_info;
  }
  FeaturesConstant(const FeaturesConstant &) = delete;
  FeaturesConstant &operator=(const FeaturesConstant &) = delete;

private:
  VkSpecializationMapEntry m_entry{
      .constantID = NX_FEATURES_CONSTANT, .offset = 0, .size = sizeof(u32)};
  VkSpecializationInfo m_info;
};

} // namespace

gfx::shader_handle VulkanDevice::create_shader(const gfx::shader_desc &desc) {
  if (desc.code == nullptr || desc.code_size == 0 || desc.code_size % 4 != 0) {
    nx::loge(nx::log::rhi, "create_shader('{}'): invalid SPIR-V blob",
             desc.name);
    return {};
  }

  VulkanShader shader;
  shader.module = create_module(*this, m_device, desc.code, desc.code_size);
  if (shader.module == VK_NULL_HANDLE)
    return {};

  shader.entry_points = spirv_entries(
      {static_cast<const u32 *>(desc.code), desc.code_size / sizeof(u32)});
  aftermath().shader(desc.code, desc.code_size, desc.name);

  if (desc.reflection != nullptr)
    shader.reflection = *desc.reflection;

  for (const gfx::reflect_compute_entry &e :
       shader.reflection.compute_entries) {
    VulkanShader::ComputeEntry entry;
    entry.name = nx::string(e.name.view());
    entry.local_size[0] = e.local_size[0];
    entry.local_size[1] = e.local_size[1];
    entry.local_size[2] = e.local_size[2];
    shader.compute_entries.push_back(std::move(entry));
  }

  set_object_name(vk_handle_value(shader.module), VK_OBJECT_TYPE_SHADER_MODULE,
                  desc.name);
  return m_shaders.insert(std::move(shader));
}

const gfx::shader_reflection &
VulkanDevice::reflection(const gfx::shader_handle handle) const noexcept {
  static const gfx::shader_reflection empty;
  const VulkanShader *shader = m_shaders.try_get(handle);
  return shader != nullptr ? shader->reflection : empty;
}

void VulkanDevice::destroy_shader(const gfx::shader_handle handle) noexcept {
  if (VulkanShader *shader = m_shaders.try_get(handle)) {
    m_vk.vkDestroyShaderModule(m_device, shader->module, nullptr);
    m_shaders.erase(handle);
  }
}

gfx::pipeline_job
VulkanDevice::prepare_pipeline(const gfx::graphics_pipeline_desc &desc) {
  VulkanPipelineJob job{.device = this};
  if (!prepare_graphics_pipeline(desc, job.graphics))
    return {};
  return detail::pipeline_job_access::adopt(
      std::move(job), &VulkanDevice::compile_job, &m_pipeline_compile_workload);
}

gfx::pipeline_job
VulkanDevice::prepare_pipeline(const gfx::compute_pipeline_desc &desc) {
  VulkanPipelineJob job{.device = this, .compute = true};
  if (!prepare_compute_pipeline(desc, job.compute_work))
    return {};
  return detail::pipeline_job_access::adopt(
      std::move(job), &VulkanDevice::compile_job, &m_pipeline_compile_workload);
}

bool VulkanDevice::compile_job(void *const payload) {
  VulkanPipelineJob &job = *static_cast<VulkanPipelineJob *>(payload);
  job.compiled = job.compute
                     ? job.device->compile_compute_pipeline(job.compute_work)
                     : job.device->compile_graphics_pipeline(job.graphics);
  return job.compiled.valid();
}

bool VulkanDevice::prepare_graphics_pipeline(
    const gfx::graphics_pipeline_desc &desc,
    VulkanGraphicsPipelineCompileJob &out) const {
  const bool mesh = desc.mesh.shader.valid();
  if (mesh && desc.vertex.shader.valid()) {
    nx::loge(nx::log::rhi,
             "create_graphics_pipeline('{}'): both a vertex and a mesh shader",
             desc.name);
    return false;
  }
  if (mesh && !m_caps.mesh_shaders) {
    nx::loge(nx::log::rhi,
             "create_graphics_pipeline('{}'): the device has no mesh shaders",
             desc.name);
    return false;
  }
  const gfx::shader_entry &primitive = mesh ? desc.mesh : desc.vertex;
  const nx::string_view stage_name = mesh ? "mesh" : "vertex";
  const VulkanShader *ps = m_shaders.try_get(primitive.shader);
  if (ps == nullptr) {
    nx::loge(nx::log::rhi, "create_graphics_pipeline('{}'): missing {} shader",
             desc.name, stage_name);
    return false;
  }

  const VulkanShader *fs = m_shaders.try_get(desc.fragment.shader);

  if (!declares_entry(*ps, primitive.entry_point)) {
    nx::loge(nx::log::rhi,
             "create_graphics_pipeline('{}'): the {} shader declares no "
             "entry point '{}'",
             desc.name, stage_name, primitive.entry_point);
    return false;
  }
  if (fs != nullptr && !desc.fragment.entry_point.empty() &&
      !declares_entry(*fs, desc.fragment.entry_point)) {
    nx::loge(nx::log::rhi,
             "create_graphics_pipeline('{}'): the fragment shader declares no "
             "entry point '{}'",
             desc.name, desc.fragment.entry_point);
    return false;
  }

  VulkanGraphicsPipelineCompileJob job;
  job.name = nx::string(desc.name);
  job.primitive_stage =
      mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT;
  job.primitive_entry = nx::string(primitive.entry_point);
  job.fragment_entry = nx::string(desc.fragment.entry_point);
  job.primitive_features = primitive.features;
  job.fragment_features = desc.fragment.features;
  job.primitive = ps->module;
  job.fragment = fs != nullptr ? fs->module : VK_NULL_HANDLE;
  job.reads_constants = reads_constants(ps, primitive.entry_point) ||
                        reads_constants(fs, desc.fragment.entry_point);
  job.color_count = nx::min(desc.color_count, MAX_COLOR_ATTACHMENTS);
  for (u32 i = 0; i < job.color_count; ++i) {
    job.color_formats[i] = desc.color_formats[i];
    job.blend[i] = desc.blend[i];
  }
  job.depth_format = desc.depth_format;
  job.topology = desc.topology;
  job.cull = desc.cull;
  job.front_face = desc.front_face;
  job.depth_test = desc.depth_test;
  job.depth_write = desc.depth_write;
  job.depth_compare = desc.depth_compare;
  job.sample_count = nx::max(desc.sample_count, 1u);
  job.sample_shading =
      desc.sample_shading && m_caps.sample_shading && job.sample_count > 1;
  out = std::move(job);
  return true;
}

VulkanCompiledPipeline VulkanDevice::compile_graphics_pipeline(
    const VulkanGraphicsPipelineCompileJob &job) const {
  if (job.primitive == VK_NULL_HANDLE)
    return {};

  VkPipelineShaderStageCreateInfo stages[2] = {};
  stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stages[0].stage = job.primitive_stage;
  stages[0].module = job.primitive;
  stages[0].pName = job.primitive_entry.c_str();
  u32 stage_count = 1;
  if (job.fragment != VK_NULL_HANDLE) {
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = job.fragment;
    stages[1].pName = job.fragment_entry.c_str();
    stage_count = 2;
  }
  const FeaturesConstant primitive_features(job.primitive_features, stages[0]);
  const FeaturesConstant fragment_features(job.fragment_features, stages[1]);

  VkPipelineVertexInputStateCreateInfo vertex_input{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};

  VkPipelineInputAssemblyStateCreateInfo input_assembly{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  input_assembly.topology = to_vk_topology(job.topology);

  VkPipelineViewportStateCreateInfo viewport{
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;

  VkPipelineRasterizationStateCreateInfo raster{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.cullMode = to_vk_cull(job.cull);
  raster.frontFace = to_vk_front_face(job.front_face);
  raster.lineWidth = 1.f;

  VkPipelineMultisampleStateCreateInfo multisample{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples =
      nx::cast<VkSampleCountFlagBits>(job.sample_count);
  multisample.sampleShadingEnable = job.sample_shading ? VK_TRUE : VK_FALSE;
  multisample.minSampleShading = job.sample_shading ? 1.f : 0.f;

  VkPipelineDepthStencilStateCreateInfo depth_stencil{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  depth_stencil.depthTestEnable = job.depth_test ? VK_TRUE : VK_FALSE;
  depth_stencil.depthWriteEnable = job.depth_write ? VK_TRUE : VK_FALSE;
  depth_stencil.depthCompareOp = to_vk_compare_op(job.depth_compare);
  depth_stencil.maxDepthBounds = 1.f;

  VkPipelineColorBlendAttachmentState blend_states[MAX_COLOR_ATTACHMENTS] = {};
  for (u32 i = 0; i < job.color_count; ++i)
    blend_states[i] = to_vk_blend(job.blend[i]);

  VkPipelineColorBlendStateCreateInfo color_blend{
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  color_blend.attachmentCount = job.color_count;
  color_blend.pAttachments = blend_states;

  // Culling is dynamic so that draws differing only in it, such as mirrored
  // and two-sided instances, share one pipeline.
  const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE};
  VkPipelineDynamicStateCreateInfo dynamic{
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = nx::cast<u32>(std::size(dynamic_states));
  dynamic.pDynamicStates = dynamic_states;

  VkFormat color_formats[MAX_COLOR_ATTACHMENTS] = {};
  for (u32 i = 0; i < job.color_count; ++i)
    color_formats[i] = to_vk_format(job.color_formats[i]);

  VkPipelineRenderingCreateInfo rendering{
      VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rendering.colorAttachmentCount = job.color_count;
  rendering.pColorAttachmentFormats = color_formats;
  if (job.depth_format != gfx::format::Unknown) {
    rendering.depthAttachmentFormat = to_vk_format(job.depth_format);
    if (format_is_stencil(job.depth_format))
      rendering.stencilAttachmentFormat = to_vk_format(job.depth_format);
  }

  VkGraphicsPipelineCreateInfo info{
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  if (m_routes.dynamic_rendering) {
    info.pNext = &rendering;
  } else {
    // Any pass with these formats and sample counts is compatible: a single
    // subpass ignores resolves, and compatibility ignores load and store ops.
    RenderPassKey compatible;
    compatible.color_count = job.color_count;
    const auto samples = nx::cast<VkSampleCountFlagBits>(job.sample_count);
    for (u32 i = 0; i < job.color_count; ++i)
      compatible.colors[i] = {.format = color_formats[i], .samples = samples};
    if (job.depth_format != gfx::format::Unknown) {
      compatible.has_depth = true;
      compatible.depth = {.format = to_vk_format(job.depth_format),
                          .samples = samples};
    }
    info.renderPass = m_render_passes.pass(compatible);
    if (info.renderPass == VK_NULL_HANDLE) {
      nx::loge(nx::log::rhi, "create_graphics_pipeline('{}'): no render pass",
               job.name);
      return {};
    }
  }
  info.stageCount = stage_count;
  info.pStages = stages;
  info.pVertexInputState = &vertex_input;
  info.pInputAssemblyState = &input_assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &raster;
  info.pMultisampleState = &multisample;
  info.pDepthStencilState = &depth_stencil;
  info.pColorBlendState = job.color_count > 0 ? &color_blend : nullptr;
  info.pDynamicState = &dynamic;
  info.layout = m_pipeline_layout;
  // A heap pipeline has no layout: each stage maps the set's bindings onto
  // the heaps.
  const VkShaderDescriptorSetAndBindingMappingInfoEXT mappings =
      heap_mappings();
  VkPipelineCreateFlags2CreateInfo heap_flags{
      VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
  if (m_routes.descriptor_heap) {
    heap_flags.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    heap_flags.pNext = info.pNext;
    info.pNext = &heap_flags;
    info.layout = VK_NULL_HANDLE;
    for (u32 i = 0; i < stage_count; ++i)
      stages[i].pNext = &mappings;
  }

  if (m_pipeline_statistics) {
    info.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    heap_flags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR;
  }
  if (!m_pipeline_representations.empty()) {
    info.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    heap_flags.flags |=
        VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  }

  VulkanCompiledPipeline compiled;
  compiled.m_owner = this;
  compiled.m_bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
  compiled.m_cull = raster.cullMode;
  compiled.m_front_face = raster.frontFace;
  compiled.m_reads_constants = job.reads_constants;
  compiled.m_name = job.name;
  // The cache is created without EXTERNALLY_SYNCHRONIZED, so the driver
  // guards it from other compiles: held shared, they still run together.
  const nx::shared_lock<nx::rw_lock> using_cache(m_pipeline_cache_use);
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateGraphicsPipelines(
                                    m_device, m_pipeline_cache, 1, &info,
                                    nullptr, &compiled.m_pipeline)) !=
      VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_graphics_pipeline('{}') failed", job.name);
    return {};
  }
  if (m_pipeline_statistics)
    log_pipeline_statistics(compiled.m_pipeline, job.name);
  return compiled;
}

bool VulkanDevice::prepare_compute_pipeline(
    const gfx::compute_pipeline_desc &desc,
    VulkanComputePipelineCompileJob &out) const {
  const VulkanShader *cs = m_shaders.try_get(desc.compute.shader);
  if (cs == nullptr) {
    nx::loge(nx::log::rhi, "create_compute_pipeline('{}'): missing shader",
             desc.name);
    return false;
  }

  if (!declares_entry(*cs, desc.compute.entry_point)) {
    nx::loge(nx::log::rhi,
             "create_compute_pipeline('{}'): the shader declares no entry "
             "point '{}'",
             desc.name, desc.compute.entry_point);
    return false;
  }

  for (const VulkanShader::ComputeEntry &declared : cs->compute_entries) {
    if (declared.name.view() != desc.compute.entry_point)
      continue;
    // A zero means the shader states its size through a specialisation
    // constant, so there is nothing to compare against.
    if (declared.local_size[0] == 0)
      break;
    if (desc.group_size[0] != 0 &&
        (desc.group_size[0] != declared.local_size[0] ||
         desc.group_size[1] != declared.local_size[1] ||
         desc.group_size[2] != declared.local_size[2])) {
      nx::logw(nx::log::rhi,
               "create_compute_pipeline('{}'): group_size {}x{}x{} does not "
               "match the shader's [numthreads({}, {}, {})]. Vulkan ignores "
               "the field, but Metal dispatches with it and will be wrong",
               desc.name, desc.group_size[0], desc.group_size[1],
               desc.group_size[2], declared.local_size[0],
               declared.local_size[1], declared.local_size[2]);
    }
    break;
  }

  VulkanComputePipelineCompileJob job;
  job.name = nx::string(desc.name);
  job.entry = nx::string(desc.compute.entry_point);
  job.features = desc.compute.features;
  job.shader = cs->module;
  job.reads_constants = reads_constants(cs, desc.compute.entry_point);
  out = std::move(job);
  return true;
}

VulkanCompiledPipeline VulkanDevice::compile_compute_pipeline(
    const VulkanComputePipelineCompileJob &job) const {
  if (job.shader == VK_NULL_HANDLE)
    return {};

  VkComputePipelineCreateInfo info{
      VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  info.stage.module = job.shader;
  info.stage.pName = job.entry.c_str();
  const FeaturesConstant features(job.features, info.stage);
  info.layout = m_pipeline_layout;
  const VkShaderDescriptorSetAndBindingMappingInfoEXT mappings =
      heap_mappings();
  VkPipelineCreateFlags2CreateInfo heap_flags{
      VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO};
  if (m_routes.descriptor_heap) {
    heap_flags.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    info.pNext = &heap_flags;
    info.layout = VK_NULL_HANDLE;
    info.stage.pNext = &mappings;
  }

  if (m_pipeline_statistics) {
    info.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    heap_flags.flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR;
  }
  if (!m_pipeline_representations.empty()) {
    info.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    heap_flags.flags |=
        VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
  }

  VulkanCompiledPipeline compiled;
  compiled.m_owner = this;
  compiled.m_bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
  compiled.m_reads_constants = job.reads_constants;
  compiled.m_name = job.name;
  const nx::shared_lock<nx::rw_lock> using_cache(m_pipeline_cache_use);
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateComputePipelines(
                                    m_device, m_pipeline_cache, 1, &info,
                                    nullptr, &compiled.m_pipeline)) !=
      VK_SUCCESS) {
    nx::loge(nx::log::rhi, "create_compute_pipeline('{}') failed", job.name);
    return {};
  }
  if (m_pipeline_statistics)
    log_pipeline_statistics(compiled.m_pipeline, job.name);
  return compiled;
}

void VulkanDevice::log_pipeline_statistics(const VkPipeline pipeline,
                                           const nx::string_view name) const {
  VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
  info.pipeline = pipeline;
  u32 count = 0;
  if (m_vk.vkGetPipelineExecutablePropertiesKHR(m_device, &info, &count,
                                                nullptr) != VK_SUCCESS)
    return;
  nx::small_vector<VkPipelineExecutablePropertiesKHR, 4> executables(count);
  for (VkPipelineExecutablePropertiesKHR &executable : executables)
    executable = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
  if (m_vk.vkGetPipelineExecutablePropertiesKHR(
          m_device, &info, &count, executables.data()) != VK_SUCCESS)
    return;
  for (u32 e = 0; e < count; ++e) {
    VkPipelineExecutableInfoKHR executable{
        VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
    executable.pipeline = pipeline;
    executable.executableIndex = e;
    u32 stat_count = 0;
    if (m_vk.vkGetPipelineExecutableStatisticsKHR(
            m_device, &executable, &stat_count, nullptr) != VK_SUCCESS)
      continue;
    nx::small_vector<VkPipelineExecutableStatisticKHR, 16> stats(stat_count);
    for (VkPipelineExecutableStatisticKHR &stat : stats)
      stat = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
    if (m_vk.vkGetPipelineExecutableStatisticsKHR(
            m_device, &executable, &stat_count, stats.data()) != VK_SUCCESS)
      continue;
    nx::string line;
    for (const VkPipelineExecutableStatisticKHR &stat : stats) {
      switch (stat.format) {
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        line = nx::format("{}, {} {}", line, stat.name, stat.value.b32 != 0);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        line = nx::format("{}, {} {}", line, stat.name, stat.value.i64);
        break;
      case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        line = nx::format("{}, {} {}", line, stat.name, stat.value.u64);
        break;
      default:
        line = nx::format("{}, {} {}", line, stat.name, stat.value.f64);
        break;
      }
    }
    nx::logi(nx::log::rhi, "pipeline '{}' {}{}", name, executables[e].name,
             line);
    if (!m_pipeline_representations.empty())
      write_pipeline_representations(executable, name, executables[e].name);
  }
}

void VulkanDevice::write_pipeline_representations(
    const VkPipelineExecutableInfoKHR &executable, const nx::string_view name,
    const nx::string_view stage) const {
  u32 count = 0;
  if (m_vk.vkGetPipelineExecutableInternalRepresentationsKHR(
          m_device, &executable, &count, nullptr) != VK_SUCCESS ||
      count == 0)
    return;
  nx::small_vector<VkPipelineExecutableInternalRepresentationKHR, 4> found(
      count);
  for (VkPipelineExecutableInternalRepresentationKHR &one : found)
    one = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR};
  if (m_vk.vkGetPipelineExecutableInternalRepresentationsKHR(
          m_device, &executable, &count, found.data()) != VK_SUCCESS)
    return;
  nx::small_vector<nx::blob<u8>, 4> data;
  for (VkPipelineExecutableInternalRepresentationKHR &one : found) {
    data.emplace_back(one.dataSize);
    one.pData = data.back().data();
  }
  const VkResult filled =
      m_vk.vkGetPipelineExecutableInternalRepresentationsKHR(
          m_device, &executable, &count, found.data());
  if (filled != VK_SUCCESS && filled != VK_INCOMPLETE)
    return;
  // A file name from the pipeline's, its stage's and the representation's.
  const auto file_name = [](const nx::string_view text) {
    nx::string out(text);
    for (char &c : out)
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-'))
        c = '_';
    return out;
  };
  for (u32 i = 0; i < count; ++i) {
    const nx::string path =
        nx::format("{}/{}.{}.{}.{}", m_pipeline_representations,
                   file_name(name), file_name(stage), file_name(found[i].name),
                   found[i].isText != VK_FALSE ? "txt" : "bin");
    // Text arrives with its terminating zero.
    usize size = found[i].dataSize;
    if (found[i].isText != VK_FALSE && size > 0 && data[i][size - 1] == 0)
      --size;
    if (!nx::fs::file_write_atomic(path, {data[i].data(), size}))
      nx::logw(nx::log::rhi, "pipeline '{}': could not write {}", name, path);
  }
}

gfx::pipeline_handle
VulkanDevice::publish_pipeline(gfx::pipeline_job &&opaque) {
  VulkanPipelineJob job =
      detail::pipeline_job_access::take<VulkanPipelineJob>(opaque);
  VulkanCompiledPipeline &compiled = job.compiled;
  if (job.device != this || !compiled.valid())
    return {};
  VulkanPipeline pipeline;
  pipeline.pipeline = compiled.m_pipeline;
  pipeline.bind_point = compiled.m_bind_point;
  pipeline.cull = compiled.m_cull;
  pipeline.front_face = compiled.m_front_face;
  pipeline.reads_constants = compiled.m_reads_constants;
  pipeline.name = nx::id_string(compiled.m_name.view());
  const nx::string name = std::move(compiled.m_name);
  compiled.m_owner = nullptr;
  compiled.m_pipeline = VK_NULL_HANDLE;
  gfx::pipeline_handle handle;
  {
    const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
    handle = m_pipelines.insert(VulkanPipeline(pipeline));
  }
  if (!handle.valid()) {
    m_vk.vkDestroyPipeline(m_device, pipeline.pipeline, nullptr);
    return {};
  }
  set_object_name(vk_handle_value(pipeline.pipeline), VK_OBJECT_TYPE_PIPELINE,
                  name.view());
  return handle;
}

void VulkanDevice::destroy_pipeline(
    const gfx::pipeline_handle handle) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  if (!m_pipelines.contains(handle))
    return;
  retire({.pipeline = handle});
}

const VulkanPipeline *
VulkanDevice::pipeline(const gfx::pipeline_handle handle) const noexcept {
  return m_pipelines.try_get(handle);
}

void VulkanCommandContext::bind_pipeline(const gfx::pipeline_handle handle) {
  if (m_device == nullptr)
    return;
  const VulkanPipeline *pipeline = m_device->pipeline(handle);
  if (pipeline == nullptr)
    return;
  m_device->vk().vkCmdBindPipeline(m_cmd, pipeline->bind_point,
                                   pipeline->pipeline);
  m_reads_constants = pipeline->reads_constants;
  m_pipeline_name = pipeline->name;
  if (pipeline->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
    m_device->vk().vkCmdSetCullModeEXT(m_cmd, pipeline->cull);
    m_device->vk().vkCmdSetFrontFaceEXT(m_cmd, pipeline->front_face);
  }
}

void VulkanCommandContext::set_cull_mode(const gfx::cull_mode cull) {
  if (m_cmd != VK_NULL_HANDLE)
    m_device->vk().vkCmdSetCullModeEXT(m_cmd, to_vk_cull(cull));
}

void VulkanCommandContext::set_front_face(const gfx::front_face face) {
  if (m_cmd != VK_NULL_HANDLE)
    m_device->vk().vkCmdSetFrontFaceEXT(m_cmd, to_vk_front_face(face));
}

void VulkanCommandContext::push_constants(const void *data, const u32 size,
                                          const u32 offset) {
  if (m_device == nullptr)
    return;
  if (m_device->descriptor_heap()) {
    VkPushDataInfoEXT push{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    push.offset = offset;
    push.data = {data, size};
    m_device->vk().vkCmdPushDataEXT(m_cmd, &push);
    return;
  }
  m_device->vk().vkCmdPushConstants(m_cmd, m_device->pipeline_layout(),
                                    VK_SHADER_STAGE_ALL, offset, size, data);
}

void VulkanCommandContext::bind_constants(const u64 address) {
  if (m_device == nullptr)
    return;
  const ConstantBuffers::Place place =
      m_device->constant_buffers().find(address);
  const VulkanBuffer *const buffer = m_device->buffer(place.buffer);
  if (buffer == nullptr || place.offset % CONSTANTS_ALIGNMENT != 0) {
    nx::loge(nx::log::rhi,
             "bind_constants: {:#x} is not an aligned address in a live "
             "uniform buffer",
             address);
    return;
  }
  m_constants_bound = true;
  if (m_device->descriptor_heap()) {
    VkPushDataInfoEXT push{VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT};
    push.offset = PUSH_CONSTANT_SIZE;
    push.data = {&address, sizeof(address)};
    m_device->vk().vkCmdPushDataEXT(m_cmd, &push);
    return;
  }
  const u32 offset = nx::cast<u32>(place.offset);
  for (const VkPipelineBindPoint point :
       {VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE})
    m_device->vk().vkCmdBindDescriptorSets(
        m_cmd, point, m_device->pipeline_layout(), CONSTANTS_SET, 1,
        &buffer->constants, 1, &offset);
}

void VulkanCommandContext::bind_index_buffer(const gfx::buffer_handle handle,
                                             const gfx::index_type type,
                                             const u64 offset) {
  if (m_device == nullptr)
    return;
  const VulkanBuffer *buffer = m_device->buffer(handle);
  if (buffer == nullptr || buffer->buffer == VK_NULL_HANDLE) {
    nx::loge(nx::log::rhi, "bind_index_buffer: handle is not live");
    return;
  }
  m_device->vk().vkCmdBindIndexBuffer(m_cmd, buffer->buffer, offset,
                                      type == gfx::index_type::U32
                                          ? VK_INDEX_TYPE_UINT32
                                          : VK_INDEX_TYPE_UINT16);
}

void VulkanCommandContext::expect_constants() const {
#if !NX_BUILD_SHIPPING
  if (m_reads_constants && !m_constants_bound)
    nx::loge(nx::log::rhi,
             "pipeline '{}' reads the constants, and its pass has bound none",
             m_pipeline_name);
#endif
}

void VulkanCommandContext::draw(const u32 vertex_count,
                                const u32 instance_count,
                                const u32 first_vertex,
                                const u32 first_instance) {
  if (m_device == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDraw(m_cmd, vertex_count, instance_count, first_vertex,
                           first_instance);
}

void VulkanCommandContext::draw_indexed(const u32 index_count,
                                        const u32 instance_count,
                                        const u32 first_index,
                                        const i32 vertex_offset,
                                        const u32 first_instance) {
  if (m_device == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDrawIndexed(m_cmd, index_count, instance_count,
                                  first_index, vertex_offset, first_instance);
}

void VulkanCommandContext::dispatch(const u32 groups_x, const u32 groups_y,
                                    const u32 groups_z) {
  if (m_device == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDispatch(m_cmd, groups_x, groups_y, groups_z);
}

void VulkanCommandContext::draw_indirect(const gfx::buffer_handle buffer,
                                         const u64 offset, const u32 draw_count,
                                         const u32 stride) {
  if (m_device == nullptr)
    return;
  const VulkanBuffer *buf = m_device->buffer(buffer);
  if (buf == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDrawIndirect(
      m_cmd, buf->buffer, offset, draw_count,
      stride != 0 ? stride : nx::cast<u32>(sizeof(gfx::draw_indirect_command)));
}

void VulkanCommandContext::draw_mesh_tasks_indirect(
    const gfx::buffer_handle buffer, const u64 offset, const u32 draw_count,
    const u32 stride) {
  if (m_device == nullptr || !m_device->caps().mesh_shaders)
    return;
  const VulkanBuffer *buf = m_device->buffer(buffer);
  if (buf == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDrawMeshTasksIndirectEXT(
      m_cmd, buf->buffer, offset, draw_count,
      stride != 0
          ? stride
          : nx::cast<u32>(sizeof(gfx::draw_mesh_tasks_indirect_command)));
}

void VulkanCommandContext::draw_indexed_indirect(
    const gfx::buffer_handle buffer, const u64 offset, const u32 draw_count,
    const u32 stride) {
  if (m_device == nullptr)
    return;
  const VulkanBuffer *buf = m_device->buffer(buffer);
  if (buf == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDrawIndexedIndirect(
      m_cmd, buf->buffer, offset, draw_count,
      stride != 0 ? stride
                  : nx::cast<u32>(sizeof(gfx::draw_indexed_indirect_command)));
}

void VulkanCommandContext::dispatch_indirect(const gfx::buffer_handle buffer,
                                             const u64 offset) {
  if (m_device == nullptr)
    return;
  const VulkanBuffer *buf = m_device->buffer(buffer);
  if (buf == nullptr)
    return;
  expect_constants();
  m_device->vk().vkCmdDispatchIndirect(m_cmd, buf->buffer, offset);
}

void VulkanCommandContext::begin_compute_pass(const nx::string_view name) {
  if (m_in_render_pass) {
    nx::loge(nx::log::rhi, "begin_compute_pass('{}') inside a render pass",
             name);
    return;
  }
  push_debug_group(name);
  m_constants_bound = false;
}

void VulkanCommandContext::end_compute_pass() { pop_debug_group(); }

} // namespace nx::gfx::detail
