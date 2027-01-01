#include "src/vulkan/vk_device.h"
#include "src/vulkan/vk_loader.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "core/foundation/core/scope_guard.h"
#include "core/foundation/diagnostics/diagnostic.h"
#include "core/foundation/diagnostics/log.h"
#include "core/foundation/platform/os.h"

namespace nx::gfx::detail {
namespace {

constexpr u32 REQUIRED_API_VERSION = VK_API_VERSION_1_1;

template <typename Entry>
[[nodiscard]] Entry loader_entry(const PFN_vkGetInstanceProcAddr resolve,
                                 const char *const name) noexcept {
  return reinterpret_cast<Entry>(resolve(VK_NULL_HANDLE, name));
}

/// Links a pNext feature-struct chain one block at a time. Holds `tail` by
/// reference, so the caller's own `tail` always names the chain's end.
struct PNextChainer {
  void **&tail;
  template <typename T> void operator()(T &block) const noexcept {
    *tail = &block;
    tail = const_cast<void **>(&block.pNext);
  }
};

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT types,
    const VkDebugUtilsMessengerCallbackDataEXT *data, void *user_data) {
  return user_data != nullptr
             ? nx::cast<VulkanGpuCrashReporter *>(user_data)->debug_message(
                   severity, types, data)
             : VK_FALSE;
}

VkDebugUtilsMessengerCreateInfoEXT
debug_messenger_info(VulkanGpuCrashReporter &reporter, const bool detailed,
                     const bool address_bindings) noexcept {
  VkDebugUtilsMessengerCreateInfoEXT info{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
  if (detailed)
    info.messageSeverity |= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
  info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  if (address_bindings)
    info.messageType |=
        VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT;
  info.pfnUserCallback = debug_callback;
  info.pUserData = &reporter;
  return info;
}

bool has_extension(const nx::small_vector<VkExtensionProperties, 64> &available,
                   const char *name) noexcept {
  for (const auto &ext : available)
    if (std::strcmp(ext.extensionName, name) == 0)
      return true;
  return false;
}

constexpr const char *platform_surface_extension() noexcept {
#if defined(VK_USE_PLATFORM_WIN32_KHR)
  return VK_KHR_WIN32_SURFACE_EXTENSION_NAME;
#elif defined(VK_USE_PLATFORM_ANDROID_KHR)
  return VK_KHR_ANDROID_SURFACE_EXTENSION_NAME;
#elif defined(VK_USE_PLATFORM_METAL_EXT)
  return VK_EXT_METAL_SURFACE_EXTENSION_NAME;
#elif defined(VK_USE_PLATFORM_XLIB_KHR)
  return VK_KHR_XLIB_SURFACE_EXTENSION_NAME;
#else
  return nullptr;
#endif
}

[[nodiscard]] bool
listed(const nx::small_vector<VkExtensionProperties, 128> &all,
       const char *name) {
  for (const VkExtensionProperties &one : all)
    if (std::strcmp(one.extensionName, name) == 0)
      return true;
  return false;
}

template <usize N>
[[nodiscard]] bool named(const nx::small_vector<const char *, N> &names,
                         const char *name) noexcept {
  for (const char *const one : names)
    if (std::strcmp(one, name) == 0)
      return true;
  return false;
}

/// The routes the environment variable @p variable names
/// ("dynamic_rendering", "descriptor_heap", "ray_queries", comma-separated);
/// none in Shipping.
[[nodiscard]] gfx::route_flags routes_from_environment(const char *variable) {
  gfx::route_flags out = gfx::route::None;
#if !NX_BUILD_SHIPPING
  const std::optional<nx::string> env = nx::os::environment_variable(variable);
  if (!env)
    return out;
  nx::string_view rest = env->view();
  while (!rest.empty()) {
    const usize comma = rest.find(',');
    const nx::string_view name = rest.substr(0, comma);
    rest = comma == nx::string_view::npos ? nx::string_view{}
                                          : rest.substr(comma + 1);
    if (name == "dynamic_rendering")
      out |= gfx::route::DynamicRendering;
    else if (name == "descriptor_heap")
      out |= gfx::route::DescriptorHeap;
    else if (name == "ray_queries")
      out |= gfx::route::RayQueries;
    else if (!name.empty())
      nx::logw(nx::log::rhi, "{}: no route '{}'", variable, name);
  }
#else
  (void)variable;
#endif
  return out;
}

/// The last link of a pNext chain a client may have added to.
[[nodiscard]] void **chain_end(void **link) noexcept {
  while (*link != nullptr)
    link = reinterpret_cast<void **>(
        &static_cast<VkBaseOutStructure *>(*link)->pNext);
  return link;
}

} // namespace

DeviceRoutes VulkanDevice::probe_routes(const gfx::route_flags disabled,
                                        const gfx::route_flags enabled,
                                        VkPhysicalDevice candidate,
                                        const VkPhysicalDeviceProperties &props,
                                        const u32 instance_api_version) const {
  DeviceRoutes out;
  const u32 core_version = props.apiVersion < instance_api_version
                               ? props.apiVersion
                               : instance_api_version;
  out.core_12 = core_version >= VK_API_VERSION_1_2;
  out.core_13 = core_version >= VK_API_VERSION_1_3;

  u32 count = 0;
  m_vki.vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count,
                                             nullptr);
  nx::small_vector<VkExtensionProperties, 128> available(count);
  m_vki.vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count,
                                             available.data());

  const bool has_swapchain = listed(available, VK_KHR_SWAPCHAIN_EXTENSION_NAME);

  const bool ext_buffer_device_address =
      listed(available, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
  const bool ext_timeline_semaphore =
      listed(available, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  const bool ext_synchronization2 =
      listed(available, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
  const bool ext_dynamic_rendering =
      listed(available, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
  const bool ext_descriptor_indexing =
      listed(available, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
  const bool ext_scalar_block_layout =
      listed(available, VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
  const bool ext_draw_indirect_count =
      listed(available, VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
  const bool ext_render_pass2 =
      listed(available, VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
  const bool ext_depth_stencil_resolve =
      listed(available, VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
  const bool ext_imageless_framebuffer =
      listed(available, VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME) &&
      listed(available, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
  const bool ext_descriptor_heap =
      listed(available, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) &&
      listed(available, VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
  const char *const store_op_none_extension =
      listed(available, VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME)
          ? VK_KHR_LOAD_STORE_OP_NONE_EXTENSION_NAME
      : listed(available, VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME)
          ? VK_EXT_LOAD_STORE_OP_NONE_EXTENSION_NAME
          : nullptr;
  const bool ext_extended_dynamic_state =
      listed(available, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
  const bool ext_device_fault_khr =
      listed(available, VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
  const bool ext_device_fault_ext =
      listed(available, VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
  const bool ext_address_binding =
      listed(available, VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
  const bool ext_non_semantic_info =
      listed(available, VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME);
  const bool ext_diagnostics =
      listed(available, VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME) &&
      listed(available, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
  const bool ext_buffer_marker =
      listed(available, VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
  const bool ext_memory_budget =
      listed(available, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  const bool ext_calibrated_khr =
      listed(available, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
  const bool ext_calibrated_ext =
      listed(available, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
  // Each needs SPIR-V 1.4, core from 1.2.
  const bool ext_mesh_shader =
      out.core_12 && listed(available, VK_EXT_MESH_SHADER_EXTENSION_NAME);
  const bool ext_image_atomic_int64 =
      listed(available, VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
  const bool ext_barycentric =
      listed(available, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
  const bool ext_acceleration_structure =
      out.core_12 &&
      listed(available, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
      listed(available, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  const bool ext_ray_query = ext_acceleration_structure &&
                             listed(available, VK_KHR_RAY_QUERY_EXTENSION_NAME);
  const bool ext_executables =
      listed(available, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);

  // A feature struct may only be chained when the version or the extension that
  // defines it is there, so the chain is built from what this device has.
  VkPhysicalDeviceFeatures2 features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  void **tail = &features.pNext;
  const PNextChainer chain{tail};

  VkPhysicalDeviceVulkan12Features features12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features features13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceDescriptorIndexingFeatures indexing{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
  VkPhysicalDeviceBufferDeviceAddressFeatures address{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  VkPhysicalDeviceDynamicRenderingFeatures dynamic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
  VkPhysicalDeviceImagelessFramebufferFeatures imageless{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES};
  VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
  VkPhysicalDeviceMaintenance5Features maintenance5{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES};
  VkPhysicalDeviceSynchronization2Features sync2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
  VkPhysicalDeviceExtendedDynamicStateFeaturesEXT extended_dynamic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
  VkPhysicalDeviceScalarBlockLayoutFeatures scalar{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
  VkPhysicalDeviceShaderDrawParametersFeatures draw_params{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES};
  VkPhysicalDeviceFaultFeaturesKHR fault_khr{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR};
  VkPhysicalDeviceFaultFeaturesEXT fault_ext{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
  VkPhysicalDeviceAddressBindingReportFeaturesEXT address_binding{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT};
  VkPhysicalDeviceDiagnosticsConfigFeaturesNV diagnostics{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV};
  VkPhysicalDeviceMeshShaderFeaturesEXT mesh{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
  VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR ray_query{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executables{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};

  chain(draw_params);

  if (out.core_12) {
    chain(features12);
  } else {
    if (ext_descriptor_indexing)
      chain(indexing);
    if (ext_buffer_device_address)
      chain(address);
    if (ext_timeline_semaphore)
      chain(timeline);
    if (ext_scalar_block_layout)
      chain(scalar);
    if (ext_imageless_framebuffer)
      chain(imageless);
  }

  if (out.core_13) {
    chain(features13);
  } else {
    if (ext_dynamic_rendering)
      chain(dynamic);
    if (ext_synchronization2)
      chain(sync2);
    if (ext_extended_dynamic_state)
      chain(extended_dynamic);
  }

  if (ext_descriptor_heap) {
    chain(descriptor_heap);
    chain(maintenance5);
  }
  if (ext_device_fault_khr)
    chain(fault_khr);
  else if (ext_device_fault_ext)
    chain(fault_ext);
  if (ext_address_binding)
    chain(address_binding);
  if (ext_diagnostics)
    chain(diagnostics);
  if (ext_mesh_shader)
    chain(mesh);
  if (ext_image_atomic_int64)
    chain(image_atomic_int64);
  if (ext_barycentric)
    chain(barycentric);
  if (ext_acceleration_structure)
    chain(acceleration);
  if (ext_ray_query)
    chain(ray_query);
  if (ext_executables)
    chain(executables);

  m_vki.vkGetPhysicalDeviceFeatures2(candidate, &features);

  const bool has_indexing =
      out.core_12
          ? features12.descriptorIndexing &&
                features12.runtimeDescriptorArray &&
                features12.descriptorBindingPartiallyBound &&
                features12.descriptorBindingVariableDescriptorCount &&
                features12.descriptorBindingSampledImageUpdateAfterBind &&
                features12.descriptorBindingStorageImageUpdateAfterBind &&
                features12.descriptorBindingStorageBufferUpdateAfterBind &&
                features12.shaderSampledImageArrayNonUniformIndexing &&
                features12.shaderStorageImageArrayNonUniformIndexing &&
                features12.shaderStorageBufferArrayNonUniformIndexing
          : ext_descriptor_indexing && indexing.runtimeDescriptorArray &&
                indexing.descriptorBindingPartiallyBound &&
                indexing.descriptorBindingVariableDescriptorCount &&
                indexing.descriptorBindingSampledImageUpdateAfterBind &&
                indexing.descriptorBindingStorageImageUpdateAfterBind &&
                indexing.descriptorBindingStorageBufferUpdateAfterBind &&
                indexing.shaderSampledImageArrayNonUniformIndexing &&
                indexing.shaderStorageImageArrayNonUniformIndexing &&
                indexing.shaderStorageBufferArrayNonUniformIndexing;
  const bool has_scalar_layout =
      out.core_12 ? features12.scalarBlockLayout != 0
                  : ext_scalar_block_layout && scalar.scalarBlockLayout != 0;
  const bool has_address = out.core_12 ? features12.bufferDeviceAddress != 0
                                       : ext_buffer_device_address &&
                                             address.bufferDeviceAddress != 0;
  const bool has_timeline =
      out.core_12 ? features12.timelineSemaphore != 0
                  : ext_timeline_semaphore && timeline.timelineSemaphore != 0;
  const bool has_dynamic =
      out.core_13 ? features13.dynamicRendering != 0
                  : ext_dynamic_rendering &&
                        (out.core_12 ||
                         (ext_render_pass2 && ext_depth_stencil_resolve)) &&
                        dynamic.dynamicRendering != 0;
  const bool has_imageless =
      out.core_12
          ? features12.imagelessFramebuffer != 0
          : ext_imageless_framebuffer && imageless.imagelessFramebuffer != 0;
  const bool has_sync2 =
      out.core_13 ? features13.synchronization2 != 0
                  : ext_synchronization2 && sync2.synchronization2 != 0;
  const bool has_extended_dynamic =
      out.core_13 || (ext_extended_dynamic_state &&
                      extended_dynamic.extendedDynamicState != 0);

  const auto require = [&out](const bool have, const nx::string_view what) {
    if (!have)
      out.missing.push_back(what);
  };
  require(has_swapchain, "VK_KHR_swapchain");
  require(has_indexing, "descriptor indexing");
  require(has_address, "buffer device address");
  require(has_timeline, "timeline semaphores");
  require(has_scalar_layout, "scalar block layout");
  out.dynamic_rendering =
      has_dynamic && !disabled.has_any(gfx::route::DynamicRendering);
  out.imageless_framebuffer = has_imageless;
  require(out.dynamic_rendering || has_imageless,
          has_dynamic ? "imageless framebuffers (dynamic rendering is disabled)"
                      : "dynamic rendering or imageless framebuffers");
  out.descriptor_heap = ext_descriptor_heap && out.dynamic_rendering &&
                        descriptor_heap.descriptorHeap &&
                        maintenance5.maintenance5 &&
                        enabled.has_any(gfx::route::DescriptorHeap) &&
                        !disabled.has_any(gfx::route::DescriptorHeap);
  out.store_op_none = out.core_13 || store_op_none_extension != nullptr;
  out.store_op_none_extension = out.core_13 ? nullptr : store_op_none_extension;
  require(has_sync2, "synchronization2");
  require(has_extended_dynamic, "extended dynamic state");
  require(draw_params.shaderDrawParameters != 0, "shader draw parameters");
  require(features.features.samplerAnisotropy != 0, "sampler anisotropy");
  require(features.features.multiDrawIndirect != 0, "multi-draw indirect");
  require(features.features.drawIndirectFirstInstance != 0,
          "indirect draws with a first instance");
  require(features.features.shaderInt16 != 0, "shaderInt16");
  // Device-address-backed NxPtr values are represented as uint64_t in Slang.
  // Buffer device address alone does not enable the SPIR-V Int64 capability.
  require(features.features.shaderInt64 != 0, "shaderInt64");
  require(features.features.independentBlend != 0, "independent blending");
  require(features.features.shaderStorageImageReadWithoutFormat != 0,
          "formatless storage-image reads");
  require(features.features.shaderStorageImageWriteWithoutFormat != 0,
          "formatless storage-image writes");

  out.draw_indirect_count =
      out.core_12 ? features12.drawIndirectCount != 0 : ext_draw_indirect_count;
  out.mesh_shaders = ext_mesh_shader && mesh.meshShader && mesh.taskShader;
  out.buffer_int64_atomics = out.core_12 && features12.shaderBufferInt64Atomics;
  out.shader_float16 = out.core_12 && features12.shaderFloat16;
  out.image_int64_atomics =
      ext_image_atomic_int64 && image_atomic_int64.shaderImageInt64Atomics;
  out.fragment_barycentrics =
      ext_barycentric && barycentric.fragmentShaderBarycentric;
  out.subgroup_size_control = out.core_13 && features13.subgroupSizeControl &&
                              features13.computeFullSubgroups;
  out.acceleration_structures = ext_acceleration_structure &&
                                acceleration.accelerationStructure &&
                                !disabled.has_any(gfx::route::RayQueries);
  out.ray_queries =
      ext_ray_query && out.acceleration_structures && ray_query.rayQuery;
  out.pipeline_statistics =
      ext_executables && executables.pipelineExecutableInfo;
  out.storage_image_extended_formats =
      features.features.shaderStorageImageExtendedFormats != 0;
  out.sample_rate_shading = features.features.sampleRateShading != 0;
  out.fragment_stores = features.features.fragmentStoresAndAtomics != 0;
  if (ext_device_fault_khr && fault_khr.deviceFault) {
    out.device_fault = VulkanFaultRoute::Khr;
    out.device_fault_vendor_binary = fault_khr.deviceFaultVendorBinary != 0;
  } else if (ext_device_fault_ext && fault_ext.deviceFault) {
    out.device_fault = VulkanFaultRoute::Ext;
    out.device_fault_vendor_binary = fault_ext.deviceFaultVendorBinary != 0;
  }
  out.address_binding_report =
      ext_address_binding && address_binding.reportAddressBinding;
  out.diagnostics_config = ext_diagnostics && diagnostics.diagnosticsConfig;
  out.buffer_marker = ext_buffer_marker;
  out.non_semantic_info = out.core_13 || ext_non_semantic_info;
  out.host_query_reset = out.core_12 && features12.hostQueryReset;
  out.memory_budget = ext_memory_budget;
  out.calibrated_timestamps = ext_calibrated_khr ? VulkanCalibrationRoute::Khr
                              : ext_calibrated_ext
                                  ? VulkanCalibrationRoute::Ext
                                  : VulkanCalibrationRoute::None;
#if defined(VK_USE_PLATFORM_WIN32_KHR)
  out.win32_interop =
      listed(available, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) &&
      listed(available, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#endif
  return out;
}

bool VulkanDevice::supports(const gfx::format format,
                            const gfx::texture_usage_flags usage) const {
  if (m_physical_device == VK_NULL_HANDLE || format == gfx::format::Unknown)
    return false;

  VkFormatProperties props{};
  m_vki.vkGetPhysicalDeviceFormatProperties(m_physical_device,
                                            to_vk_format(format), &props);
  const VkFormatFeatureFlags have = props.optimalTilingFeatures;

  VkFormatFeatureFlags want = 0;
  if (usage.has_any(gfx::texture_usage::Sampled))
    want |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
  if (usage.has_any(gfx::texture_usage::Storage))
    want |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
  if (usage.has_any(gfx::texture_usage::RenderTarget))
    want |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
  if (usage.has_any(gfx::texture_usage::DepthStencil))
    want |= VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
  return (have & want) == want;
}

VulkanDevice::~VulkanDevice() { shutdown(); }

bool VulkanDevice::create_instance(const gfx::device_desc &desc) {
  const auto vkEnumerateInstanceVersion =
      loader_entry<PFN_vkEnumerateInstanceVersion>(
          m_get_instance_proc_addr, "vkEnumerateInstanceVersion");
  const auto vkEnumerateInstanceExtensionProperties =
      loader_entry<PFN_vkEnumerateInstanceExtensionProperties>(
          m_get_instance_proc_addr, "vkEnumerateInstanceExtensionProperties");
  const auto vkCreateInstance = loader_entry<PFN_vkCreateInstance>(
      m_get_instance_proc_addr, "vkCreateInstance");

  u32 available_version = 0;
  NX_VK_TRY(vkEnumerateInstanceVersion(&available_version));
  if (available_version < REQUIRED_API_VERSION) {
    m_init_report.failure = gfx::device_init_failure::Unsupported;
    m_init_error =
        nx::format("Vulkan {}.{} is available, but Vulkan {}.{} is required.",
                   VK_API_VERSION_MAJOR(available_version),
                   VK_API_VERSION_MINOR(available_version),
                   VK_API_VERSION_MAJOR(REQUIRED_API_VERSION),
                   VK_API_VERSION_MINOR(REQUIRED_API_VERSION));
    nx::logc(nx::log::rhi, "Vulkan {}.{} found, but {}.{} is required",
             VK_API_VERSION_MAJOR(available_version),
             VK_API_VERSION_MINOR(available_version),
             VK_API_VERSION_MAJOR(REQUIRED_API_VERSION),
             VK_API_VERSION_MINOR(REQUIRED_API_VERSION));
    return false;
  }
  m_instance_api_version = available_version;

  const nx::string app_name(desc.application_name);
  const nx::string engine_name(desc.engine_name);

  VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app_info.pApplicationName = app_name.c_str();
  app_info.applicationVersion = desc.application_version;
  app_info.pEngineName = engine_name.c_str();
  app_info.engineVersion = desc.engine_version;
  app_info.apiVersion = available_version;

  u32 ext_count = 0;
  NX_VK_TRY(
      vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr));
  nx::small_vector<VkExtensionProperties, 64> available(ext_count);
  NX_VK_TRY(vkEnumerateInstanceExtensionProperties(nullptr, &ext_count,
                                                   available.data()));

  nx::small_vector<const char *, 8> extensions;
  extensions.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
  if (const char *platform_ext = platform_surface_extension())
    extensions.push_back(platform_ext);

#if NX_BUILD_SHIPPING
  constexpr bool validation = false;
#else
  const bool validation = desc.enable_validation;
#endif
  m_debug_utils =
      (validation || desc.gpu_crash_mode != gfx::gpu_crash_mode::Disabled) &&
      has_extension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  if (m_debug_utils)
    extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

  nx::small_vector<const char *, 4> layers;
#if !NX_BUILD_SHIPPING
  // The names point at this constant, not into the enumerated properties,
  // which end with the block that reads them.
  static constexpr const char *VALIDATION_LAYER = "VK_LAYER_KHRONOS_validation";
  if (validation) {
    const auto vkEnumerateInstanceLayerProperties =
        loader_entry<PFN_vkEnumerateInstanceLayerProperties>(
            m_get_instance_proc_addr, "vkEnumerateInstanceLayerProperties");
    u32 layer_count = 0;
    NX_VK_TRY(vkEnumerateInstanceLayerProperties(&layer_count, nullptr));
    nx::small_vector<VkLayerProperties, 32> available_layers(layer_count);
    NX_VK_TRY(vkEnumerateInstanceLayerProperties(&layer_count,
                                                 available_layers.data()));

    bool found = false;
    for (const auto &layer : available_layers) {
      if (std::strcmp(layer.layerName, VALIDATION_LAYER) == 0) {
        layers.push_back(VALIDATION_LAYER);
        nx::logi(nx::log::rhi, "validation layer enabled: {}",
                 VALIDATION_LAYER);
        found = true;
        break;
      }
    }
    if (!found) {
      nx::logw(nx::log::rhi,
               "validation requested but VK_LAYER_KHRONOS_validation is not "
               "installed; continuing without it");
    }

    if (found && desc.enable_sync_validation) {
      u32 count = 0;
      NX_VK_TRY(vkEnumerateInstanceExtensionProperties(
          "VK_LAYER_KHRONOS_validation", &count, nullptr));
      nx::small_vector<VkExtensionProperties, 32> layer_extensions(count);
      NX_VK_TRY(vkEnumerateInstanceExtensionProperties(
          "VK_LAYER_KHRONOS_validation", &count, layer_extensions.data()));
      for (const auto &extension : layer_extensions) {
        if (std::strcmp(extension.extensionName,
                        VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) == 0) {
          extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
          m_sync_validation = true;
          break;
        }
      }
    }
  }
#endif

  gfx::native_names requested;
  for (gfx::native_device_client *const client : desc.native_clients)
    client->instance_extensions(gfx::native_api::Vulkan, requested);
  for (const nx::string &name : requested) {
    if (named(extensions, name.c_str()))
      continue;
    if (has_extension(available, name.c_str()))
      extensions.push_back(name.c_str());
    else
      nx::logd(nx::log::rhi, "instance extension {} is not available", name);
  }

  VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  info.pApplicationInfo = &app_info;
  info.enabledExtensionCount = nx::cast<u32>(extensions.size());
  info.ppEnabledExtensionNames = extensions.data();
  info.enabledLayerCount = nx::cast<u32>(layers.size());
  info.ppEnabledLayerNames = layers.data();

  VkDebugUtilsMessengerCreateInfoEXT messenger_info = debug_messenger_info(
      m_gpu_crash, desc.gpu_crash_mode >= gfx::gpu_crash_mode::Detailed, false);
  if (m_debug_utils)
    info.pNext = &messenger_info;

  constexpr VkValidationFeatureEnableEXT SYNC_FEATURES[] = {
      VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
  VkValidationFeaturesEXT validation_features{
      VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
  validation_features.enabledValidationFeatureCount = 1;
  validation_features.pEnabledValidationFeatures = SYNC_FEATURES;
  if (m_sync_validation) {
    validation_features.pNext = info.pNext;
    info.pNext = &validation_features;
    nx::logi(nx::log::rhi, "synchronization validation enabled");
  }

  NX_VK_TRY(vkCreateInstance(&info, nullptr, &m_instance));
  m_native_extensions.clear();
  for (const char *const name : extensions)
    m_native_extensions.emplace_back(name);

  load_instance_table(m_get_instance_proc_addr, m_instance, m_vki);

  if (m_debug_utils)
    (void)rebuild_debug_messenger(false);
  return true;
}

bool VulkanDevice::rebuild_debug_messenger(
    const bool address_bindings) noexcept {
  if (!m_debug_utils || m_instance == VK_NULL_HANDLE)
    return !address_bindings;

  if (m_messenger != VK_NULL_HANDLE) {
    m_vki.vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
    m_messenger = VK_NULL_HANDLE;
  }

  VkDebugUtilsMessengerCreateInfoEXT info = debug_messenger_info(
      m_gpu_crash, m_gpu_crash.detailed(), address_bindings);
  const VkResult result = m_vki.vkCreateDebugUtilsMessengerEXT(
      m_instance, &info, nullptr, &m_messenger);
  if (result == VK_SUCCESS)
    return true;

  nx::logw(nx::log::rhi, "could not create the {} debug messenger: {}",
           address_bindings ? "address-binding" : "Vulkan",
           vk_result_string(result));
  if (!address_bindings)
    return false;

  info = debug_messenger_info(m_gpu_crash, m_gpu_crash.detailed(), false);
  if (m_vki.vkCreateDebugUtilsMessengerEXT(m_instance, &info, nullptr,
                                           &m_messenger) != VK_SUCCESS)
    m_messenger = VK_NULL_HANDLE;
  return false;
}

bool VulkanDevice::select_physical_device() {
  u32 count = 0;
  NX_VK_TRY(m_vki.vkEnumeratePhysicalDevices(m_instance, &count, nullptr));
  if (count == 0) {
    m_init_report.failure = gfx::device_init_failure::Unsupported;
    m_init_error = "No Vulkan graphics device was found.";
    nx::logc(nx::log::rhi, "no Vulkan physical devices found");
    return false;
  }

  nx::small_vector<VkPhysicalDevice, 8> devices(count);
  NX_VK_TRY(
      m_vki.vkEnumeratePhysicalDevices(m_instance, &count, devices.data()));

  VkPhysicalDevice best = VK_NULL_HANDLE;
  u64 best_score = 0;
  nx::vector<nx::string> rejected;

  for (VkPhysicalDevice candidate : devices) {
    VkPhysicalDeviceProperties2 props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    m_vki.vkGetPhysicalDeviceProperties2(candidate, &props);
    if (m_init_report.vendor_id == 0) {
      m_init_report.vendor_id = props.properties.vendorID;
      m_init_report.device_id = props.properties.deviceID;
    }

    const u32 version = props.properties.apiVersion;
    if (version < REQUIRED_API_VERSION) {
      rejected.push_back(nx::format(
          "{}: Vulkan {}.{}, below the {}.{} floor",
          nx::string_view(props.properties.deviceName),
          VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version),
          VK_API_VERSION_MAJOR(REQUIRED_API_VERSION),
          VK_API_VERSION_MINOR(REQUIRED_API_VERSION)));
      nx::logd(nx::log::rhi, "skipping {}", rejected.back());
      continue;
    }

    DeviceRoutes routes =
        probe_routes(m_disabled_routes, m_enabled_routes, candidate,
                     props.properties, m_instance_api_version);
    routes.mesh_shaders = routes.mesh_shaders && m_mesh_shaders_allowed;
    if (!routes.missing.empty()) {
      nx::string missing;
      for (const nx::string_view feature : routes.missing) {
        if (!missing.empty())
          missing.append(", ");
        missing.append(feature);
      }
      rejected.push_back(
          nx::format("{} (Vulkan {}.{}): missing {}",
                     nx::string_view(props.properties.deviceName),
                     VK_API_VERSION_MAJOR(version),
                     VK_API_VERSION_MINOR(version), missing));
      nx::logd(nx::log::rhi, "skipping {}", rejected.back());
      continue;
    }

    u64 score = 0;
    if (props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
      score += 1ull << 40;
    else if (props.properties.deviceType ==
             VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
      score += 1ull << 39;

    VkPhysicalDeviceMemoryProperties mem{};
    m_vki.vkGetPhysicalDeviceMemoryProperties(candidate, &mem);
    for (u32 i = 0; i < mem.memoryHeapCount; ++i)
      if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        score += mem.memoryHeaps[i].size;

    if (score > best_score) {
      best_score = score;
      best = candidate;
      m_routes = routes;
    }
  }

  if (best == VK_NULL_HANDLE) {
    m_init_report.failure = gfx::device_init_failure::Unsupported;
    m_init_error =
        "No compatible Vulkan graphics device was found. Update the operating "
        "system or graphics driver.\n\n";
    for (const nx::string &why : rejected) {
      m_init_error.append("- ");
      m_init_error.append(why);
      m_init_error.append("\n");
    }
    nx::logc(nx::log::rhi,
             "no usable Vulkan device. The floor is {}.{} with dynamic "
             "rendering, synchronization2, extended dynamic state, timeline "
             "semaphores, buffer device address, descriptor indexing and "
             "scalar block layout - by core feature or by extension, "
             "whichever the device offers",
             VK_API_VERSION_MAJOR(REQUIRED_API_VERSION),
             VK_API_VERSION_MINOR(REQUIRED_API_VERSION));
    for (const nx::string &why : rejected)
      nx::loge(nx::log::rhi, "  {}", why);
    return false;
  }

  m_physical_device = best;

  VkPhysicalDeviceProperties selected_properties{};
  m_vki.vkGetPhysicalDeviceProperties(m_physical_device, &selected_properties);
  m_init_report.vendor_id = selected_properties.vendorID;
  m_init_report.device_id = selected_properties.deviceID;
  m_gpu_crash.choose_tools(selected_properties.vendorID);

  VkPhysicalDeviceDescriptorIndexingProperties indexing{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
  VkPhysicalDeviceMaintenance3Properties maintenance{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
  VkPhysicalDeviceSubgroupProperties subgroup{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceSubgroupSizeControlProperties subgroup_sizes{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  indexing.pNext = &maintenance;
  maintenance.pNext = &subgroup;
  if (m_routes.core_13)
    subgroup.pNext = &subgroup_sizes;
  VkPhysicalDeviceDriverProperties driver{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 props{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  props.pNext = &indexing;
  VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  if (m_routes.acceleration_structures) {
    acceleration.pNext = props.pNext;
    props.pNext = &acceleration;
  }
  if (selected_properties.apiVersion >= VK_API_VERSION_1_2 &&
      m_instance_api_version >= VK_API_VERSION_1_2) {
    driver.pNext = props.pNext;
    props.pNext = &driver;
  }
  m_vki.vkGetPhysicalDeviceProperties2(m_physical_device, &props);

  m_driver_id = driver.driverID;
  m_device_name = props.properties.deviceName;
  m_caps.device_name = m_device_name;
  m_caps.api_version = props.properties.apiVersion < m_instance_api_version
                           ? props.properties.apiVersion
                           : m_instance_api_version;
  m_caps.driver_version = props.properties.driverVersion;
  m_caps.vendor_id = props.properties.vendorID;
  m_caps.discrete =
      props.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  m_caps.descriptor_indexing = true;
  m_caps.descriptor_heap = m_routes.descriptor_heap;
  m_caps.buffer_device_address = true;
  m_caps.dynamic_rendering = m_routes.dynamic_rendering;
  m_caps.synchronization2 = true;
  m_caps.timeline_semaphores = true;
  m_caps.max_texture_2d = props.properties.limits.maxImageDimension2D;
  m_caps.max_buffer_size = maintenance.maxMemoryAllocationSize;
  m_caps.max_compute_work_groups = {
      props.properties.limits.maxComputeWorkGroupCount[0],
      props.properties.limits.maxComputeWorkGroupCount[1],
      props.properties.limits.maxComputeWorkGroupCount[2],
  };
  const VkPhysicalDeviceLimits &limits = props.properties.limits;
  // VkSampleCountFlagBits are the counts themselves, bit N for N samples.
  m_caps.msaa_sample_counts = (limits.framebufferColorSampleCounts &
                               limits.framebufferDepthSampleCounts &
                               limits.framebufferStencilSampleCounts &
                               limits.sampledImageColorSampleCounts &
                               limits.sampledImageIntegerSampleCounts &
                               limits.sampledImageDepthSampleCounts) |
                              VK_SAMPLE_COUNT_1_BIT;
  m_caps.max_push_constant_size = props.properties.limits.maxPushConstantsSize;
  m_caps.timestamp_period_ns = props.properties.limits.timestampPeriod;
  m_caps.timestamps = m_caps.timestamp_period_ns > 0.f &&
                      props.properties.limits.timestampComputeAndGraphics;
  m_caps.parallel_recording = true;
  m_caps.constants_spill =
      m_driver_id == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS;
  m_caps.max_bindless_sampled_images =
      indexing.maxDescriptorSetUpdateAfterBindSampledImages;
  m_caps.max_bindless_storage_images =
      indexing.maxDescriptorSetUpdateAfterBindStorageImages;
  m_caps.max_bindless_samplers =
      indexing.maxDescriptorSetUpdateAfterBindSamplers;

  if (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) {
    constexpr std::pair<VkSubgroupFeatureFlagBits, gfx::subgroup_op> ops[] = {
        {VK_SUBGROUP_FEATURE_BASIC_BIT, gfx::subgroup_op::Basic},
        {VK_SUBGROUP_FEATURE_VOTE_BIT, gfx::subgroup_op::Vote},
        {VK_SUBGROUP_FEATURE_ARITHMETIC_BIT, gfx::subgroup_op::Arithmetic},
        {VK_SUBGROUP_FEATURE_BALLOT_BIT, gfx::subgroup_op::Ballot},
        {VK_SUBGROUP_FEATURE_SHUFFLE_BIT, gfx::subgroup_op::Shuffle},
        {VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
         gfx::subgroup_op::ShuffleRelative},
        {VK_SUBGROUP_FEATURE_CLUSTERED_BIT, gfx::subgroup_op::Clustered},
        {VK_SUBGROUP_FEATURE_QUAD_BIT, gfx::subgroup_op::Quad},
    };
    for (const auto &[bit, op] : ops)
      if (subgroup.supportedOperations & bit)
        m_caps.subgroup_ops |= op;
  }
  m_caps.subgroup_size = subgroup.subgroupSize;
  m_caps.min_subgroup_size =
      m_routes.core_13 ? subgroup_sizes.minSubgroupSize : subgroup.subgroupSize;
  m_caps.max_subgroup_size =
      m_routes.core_13 ? subgroup_sizes.maxSubgroupSize : subgroup.subgroupSize;
  m_caps.subgroup_size_control = m_routes.subgroup_size_control;
  m_caps.mesh_shaders = m_routes.mesh_shaders;
  m_caps.buffer_int64_atomics = m_routes.buffer_int64_atomics;
  m_caps.image_int64_atomics = m_routes.image_int64_atomics;
  m_caps.shader_float16 = m_routes.shader_float16;
  m_caps.fragment_barycentrics = m_routes.fragment_barycentrics;
  m_caps.sample_shading = m_routes.sample_rate_shading;
  m_caps.fragment_stores = m_routes.fragment_stores;
  m_caps.acceleration_structures = m_routes.acceleration_structures;
  m_caps.ray_queries = m_routes.ray_queries;
  if (m_caps.acceleration_structures) {
    m_caps.acceleration_structure_scratch_alignment =
        acceleration.minAccelerationStructureScratchOffsetAlignment;
    m_caps.max_ray_instances = acceleration.maxInstanceCount;
    m_caps.max_ray_geometries = acceleration.maxGeometryCount;
    m_caps.max_ray_primitives = acceleration.maxPrimitiveCount;
  }
  nx::logd(nx::log::rhi,
           "3D features: mesh shaders={} int64 atomics buffer={} image={} "
           "barycentrics={} sample shading={} acceleration structures={} "
           "ray queries={} subgroups {} in [{}, {}] control={}",
           m_caps.mesh_shaders, m_caps.buffer_int64_atomics,
           m_caps.image_int64_atomics, m_caps.fragment_barycentrics,
           m_caps.sample_shading, m_caps.acceleration_structures,
           m_caps.ray_queries, m_caps.subgroup_size, m_caps.min_subgroup_size,
           m_caps.max_subgroup_size, m_caps.subgroup_size_control);

  VkPhysicalDeviceMemoryProperties mem{};
  m_vki.vkGetPhysicalDeviceMemoryProperties(m_physical_device, &mem);
  for (u32 i = 0; i < mem.memoryHeapCount; ++i) {
    if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      m_caps.device_local_memory += mem.memoryHeaps[i].size;
  }
  for (u32 i = 0; i < mem.memoryTypeCount; ++i) {
    if (mem.memoryTypes[i].propertyFlags &
        VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) {
      m_caps.memoryless_attachments = true;
      break;
    }
  }

  nx::logi(nx::log::rhi, "device: {} ({}, Vulkan {}.{}.{}, {} MiB local)",
           m_caps.device_name, m_caps.discrete ? "discrete" : "integrated",
           VK_API_VERSION_MAJOR(m_caps.api_version),
           VK_API_VERSION_MINOR(m_caps.api_version),
           VK_API_VERSION_PATCH(m_caps.api_version),
           m_caps.device_local_memory / (1024 * 1024));
  nx::logd(nx::log::rhi, "features: {}",
           m_routes.core_13   ? "core 1.3"
           : m_routes.core_12 ? "core 1.2, dynamic rendering, "
                                "synchronization2 and extended dynamic state "
                                "by extension"
                              : "1.1, everything above it by extension");
  return true;
}

bool VulkanDevice::create_logical_device(
    const std::span<gfx::native_device_client *const> clients) {
  u32 family_count = 0;
  m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device,
                                                 &family_count, nullptr);
  nx::small_vector<VkQueueFamilyProperties, 8> families(family_count);
  m_vki.vkGetPhysicalDeviceQueueFamilyProperties(
      m_physical_device, &family_count, families.data());

  constexpr u32 INVALID_FAMILY = ~0u;
  u32 graphics = INVALID_FAMILY, compute = INVALID_FAMILY,
      copy = INVALID_FAMILY;

  for (u32 i = 0; i < family_count; ++i) {
    const VkQueueFlags flags = families[i].queueFlags;
    if (graphics == INVALID_FAMILY && (flags & VK_QUEUE_GRAPHICS_BIT))
      graphics = i;
    if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT))
      compute = i;
    if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) &&
        !(flags & VK_QUEUE_COMPUTE_BIT))
      copy = i;
  }

  if (graphics == INVALID_FAMILY) {
    nx::logc(nx::log::rhi, "no graphics queue family");
    return false;
  }

  m_caps.async_compute = compute != INVALID_FAMILY;
  m_caps.dedicated_transfer = copy != INVALID_FAMILY;
  if (compute == INVALID_FAMILY)
    compute = graphics;
  if (copy == INVALID_FAMILY)
    copy = graphics;

  m_queue_families[nx::cast<usize>(gfx::queue_type::Graphics)] = graphics;
  m_queue_families[nx::cast<usize>(gfx::queue_type::Compute)] = compute;
  m_queue_families[nx::cast<usize>(gfx::queue_type::Copy)] = copy;
  m_distinct_families.clear();
  for (const u32 family : m_queue_families)
    if (std::find(m_distinct_families.begin(), m_distinct_families.end(),
                  family) == m_distinct_families.end())
      m_distinct_families.push_back(family);

  constexpr f32 priority = 1.f;
  constexpr f32 graphics_priorities[2] = {1.f, 1.f};
  const bool own_present_queue = families[graphics].queueCount >= 2;
  nx::small_vector<VkDeviceQueueCreateInfo, 3> queue_infos;
  for (const u32 family : {graphics, compute, copy}) {
    bool duplicate = false;
    for (const auto &existing : queue_infos)
      if (existing.queueFamilyIndex == family)
        duplicate = true;
    if (duplicate)
      continue;

    VkDeviceQueueCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    info.queueFamilyIndex = family;
    info.queueCount = family == graphics && own_present_queue ? 2 : 1;
    info.pQueuePriorities = graphics_priorities;
    queue_infos.push_back(info);
  }

  VkPhysicalDeviceFeatures2 features{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  void **tail = &features.pNext;
  const PNextChainer chain{tail};

  // Core at the floor, so it needs no road of its own. Slang emits the
  // DrawParameters capability for SV_VertexID / SV_InstanceID.
  VkPhysicalDeviceShaderDrawParametersFeatures draw_params{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES};
  draw_params.shaderDrawParameters = VK_TRUE;
  chain(draw_params);

  VkPhysicalDeviceVulkan12Features features12{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan13Features features13{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceDescriptorIndexingFeatures indexing{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
  VkPhysicalDeviceBufferDeviceAddressFeatures address{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
  VkPhysicalDeviceScalarBlockLayoutFeatures scalar{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
  VkPhysicalDeviceDynamicRenderingFeatures dynamic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
  VkPhysicalDeviceImagelessFramebufferFeatures imageless{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES};
  VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
  VkPhysicalDeviceMaintenance5Features maintenance5{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES};
  VkPhysicalDeviceSynchronization2Features sync2{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
  VkPhysicalDeviceExtendedDynamicStateFeaturesEXT extended_dynamic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
  VkPhysicalDeviceFaultFeaturesKHR fault_khr{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_KHR};
  VkPhysicalDeviceFaultFeaturesEXT fault_ext{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
  VkPhysicalDeviceAddressBindingReportFeaturesEXT address_binding{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT};
  VkPhysicalDeviceDiagnosticsConfigFeaturesNV diagnostics{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV};
  VkPhysicalDeviceMeshShaderFeaturesEXT mesh{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
  VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
  VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
  VkPhysicalDeviceRayQueryFeaturesKHR ray_query{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
  VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executables{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};

  VkDeviceDiagnosticsConfigCreateInfoNV diagnostics_config{
      VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV};

  nx::small_vector<const char *, 24> device_extensions;
  device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

  if (m_routes.core_12) {
    features12.timelineSemaphore = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;
    features12.descriptorIndexing = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.descriptorBindingPartiallyBound = VK_TRUE;
    features12.descriptorBindingVariableDescriptorCount = VK_TRUE;
    features12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    features12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    features12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features12.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    features12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    features12.drawIndirectCount =
        m_routes.draw_indirect_count ? VK_TRUE : VK_FALSE;
    features12.scalarBlockLayout = VK_TRUE;
    features12.shaderBufferInt64Atomics =
        m_routes.buffer_int64_atomics ? VK_TRUE : VK_FALSE;
    features12.shaderFloat16 = m_routes.shader_float16 ? VK_TRUE : VK_FALSE;
    chain(features12);
  } else {
    indexing.runtimeDescriptorArray = VK_TRUE;
    indexing.descriptorBindingPartiallyBound = VK_TRUE;
    indexing.descriptorBindingVariableDescriptorCount = VK_TRUE;
    indexing.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    indexing.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    indexing.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    indexing.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    indexing.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
    indexing.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    address.bufferDeviceAddress = VK_TRUE;
    timeline.timelineSemaphore = VK_TRUE;
    scalar.scalarBlockLayout = VK_TRUE;
    chain(indexing);
    chain(address);
    chain(timeline);
    chain(scalar);
    device_extensions.push_back(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
    device_extensions.push_back(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
    if (m_routes.draw_indirect_count)
      device_extensions.push_back(VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
    if (m_routes.dynamic_rendering) {
      device_extensions.push_back(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME);
      device_extensions.push_back(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);
    } else {
      imageless.imagelessFramebuffer = VK_TRUE;
      chain(imageless);
      device_extensions.push_back(VK_KHR_IMAGELESS_FRAMEBUFFER_EXTENSION_NAME);
      device_extensions.push_back(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
    }
  }
  if (m_routes.core_12 && !m_routes.dynamic_rendering)
    features12.imagelessFramebuffer = VK_TRUE;
  if (!m_routes.dynamic_rendering && m_routes.store_op_none_extension)
    device_extensions.push_back(m_routes.store_op_none_extension);

  if (m_routes.core_13) {
    features13.dynamicRendering =
        m_routes.dynamic_rendering ? VK_TRUE : VK_FALSE;
    features13.synchronization2 = VK_TRUE;
    features13.subgroupSizeControl =
        m_routes.subgroup_size_control ? VK_TRUE : VK_FALSE;
    features13.computeFullSubgroups =
        m_routes.subgroup_size_control ? VK_TRUE : VK_FALSE;
    chain(features13);
  } else {
    sync2.synchronization2 = VK_TRUE;
    extended_dynamic.extendedDynamicState = VK_TRUE;
    chain(sync2);
    chain(extended_dynamic);
    if (m_routes.dynamic_rendering) {
      dynamic.dynamicRendering = VK_TRUE;
      chain(dynamic);
      device_extensions.push_back(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    }
    device_extensions.push_back(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME);
    device_extensions.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME);
  }

  if (m_routes.descriptor_heap) {
    descriptor_heap.descriptorHeap = VK_TRUE;
    maintenance5.maintenance5 = VK_TRUE;
    chain(descriptor_heap);
    chain(maintenance5);
    device_extensions.push_back(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
  }

  if (!m_routes.core_13 && m_routes.non_semantic_info)
    device_extensions.push_back(VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME);

  if (m_gpu_crash.enabled()) {
    if (m_routes.device_fault == VulkanFaultRoute::Khr) {
      fault_khr.deviceFault = VK_TRUE;
      fault_khr.deviceFaultVendorBinary =
          m_gpu_crash.detailed() && m_routes.device_fault_vendor_binary
              ? VK_TRUE
              : VK_FALSE;
      chain(fault_khr);
      device_extensions.push_back(VK_KHR_DEVICE_FAULT_EXTENSION_NAME);
    } else if (m_routes.device_fault == VulkanFaultRoute::Ext) {
      fault_ext.deviceFault = VK_TRUE;
      fault_ext.deviceFaultVendorBinary =
          m_gpu_crash.detailed() && m_routes.device_fault_vendor_binary
              ? VK_TRUE
              : VK_FALSE;
      chain(fault_ext);
      device_extensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    }
    if (m_gpu_crash.aftermath().active() && m_routes.diagnostics_config) {
      diagnostics.diagnosticsConfig = VK_TRUE;
      chain(diagnostics);
      diagnostics_config.flags = VulkanAftermath::diagnostics_flags();
      chain(diagnostics_config);
      device_extensions.push_back(
          VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME);
      device_extensions.push_back(
          VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    }
    if (m_gpu_crash.detailed() && m_routes.buffer_marker)
      device_extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (m_gpu_crash.detailed() && m_debug_utils &&
        m_routes.address_binding_report) {
      address_binding.reportAddressBinding = VK_TRUE;
      chain(address_binding);
      device_extensions.push_back(
          VK_EXT_DEVICE_ADDRESS_BINDING_REPORT_EXTENSION_NAME);
    }
  }

  if (m_routes.mesh_shaders) {
    mesh.meshShader = VK_TRUE;
    mesh.taskShader = VK_TRUE;
    chain(mesh);
    device_extensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
  }
  if (m_routes.image_int64_atomics) {
    image_atomic_int64.shaderImageInt64Atomics = VK_TRUE;
    chain(image_atomic_int64);
    device_extensions.push_back(
        VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
  }
  if (m_routes.fragment_barycentrics) {
    barycentric.fragmentShaderBarycentric = VK_TRUE;
    chain(barycentric);
    device_extensions.push_back(
        VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
  }
  if (m_routes.acceleration_structures) {
    acceleration.accelerationStructure = VK_TRUE;
    chain(acceleration);
    device_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
  }
  if (m_routes.ray_queries) {
    ray_query.rayQuery = VK_TRUE;
    chain(ray_query);
    device_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
  }
  m_pipeline_statistics = m_pipeline_statistics && m_routes.pipeline_statistics;
  if (m_pipeline_statistics) {
    executables.pipelineExecutableInfo = VK_TRUE;
    chain(executables);
    device_extensions.push_back(
        VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
  }

  if (m_routes.memory_budget)
    device_extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#if !NX_BUILD_SHIPPING
  if (m_routes.host_query_reset)
    features12.hostQueryReset = VK_TRUE;
  if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Khr)
    device_extensions.push_back(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
  else if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Ext)
    device_extensions.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
#endif
#if defined(VK_USE_PLATFORM_WIN32_KHR)
  if (m_routes.win32_interop) {
    device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    device_extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
  }
#endif

  features.features.samplerAnisotropy = VK_TRUE;
  features.features.multiDrawIndirect = VK_TRUE;
  features.features.drawIndirectFirstInstance = VK_TRUE;
  features.features.shaderInt16 = VK_TRUE;
  features.features.shaderInt64 = VK_TRUE;
  features.features.independentBlend = VK_TRUE;
  features.features.shaderStorageImageExtendedFormats =
      m_routes.storage_image_extended_formats ? VK_TRUE : VK_FALSE;
  features.features.sampleRateShading =
      m_routes.sample_rate_shading ? VK_TRUE : VK_FALSE;
  features.features.fragmentStoresAndAtomics =
      m_routes.fragment_stores ? VK_TRUE : VK_FALSE;

  features.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
  features.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;

  gfx::native_names requested;
  nx::small_vector<ClientQueue, 2> client_queues;
  if (!clients.empty()) {
    u32 count = 0;
    m_vki.vkEnumerateDeviceExtensionProperties(m_physical_device, nullptr,
                                               &count, nullptr);
    nx::small_vector<VkExtensionProperties, 128> available(count);
    m_vki.vkEnumerateDeviceExtensionProperties(m_physical_device, nullptr,
                                               &count, available.data());
    const gfx::native_device adapter = native();
    for (gfx::native_device_client *const client : clients)
      client->device_extensions(adapter, requested);
    for (const nx::string &name : requested) {
      if (named(device_extensions, name.c_str()))
        continue;
      if (listed(available, name.c_str()))
        device_extensions.push_back(name.c_str());
      else
        nx::logd(nx::log::rhi, "device extension {} is not available", name);
    }
    for (gfx::native_device_client *const client : clients)
      client->device_features(adapter, &features);
    tail = chain_end(&features.pNext);

    for (gfx::native_device_client *const client : clients) {
      const u32 family = client->queue_family(adapter);
      if (family == INVALID_FAMILY)
        continue;
      bool taken = family >= family_count;
      for (const VkDeviceQueueCreateInfo &existing : queue_infos)
        taken = taken || existing.queueFamilyIndex == family;
      if (taken) {
        nx::logw(nx::log::rhi,
                 "a native client asked for a queue in family {}, which the "
                 "device's own queues use or which does not exist",
                 family);
        continue;
      }
      VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
      queue.queueFamilyIndex = family;
      queue.queueCount = 1;
      queue.pQueuePriorities = &priority;
      queue_infos.push_back(queue);
      client_queues.push_back({.client = client, .queue = {.family = family}});
    }
  }

  VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  info.pNext = &features;
  info.queueCreateInfoCount = nx::cast<u32>(queue_infos.size());
  info.pQueueCreateInfos = queue_infos.data();
  info.enabledExtensionCount = nx::cast<u32>(device_extensions.size());
  info.ppEnabledExtensionNames = device_extensions.data();

  const VkResult created =
      m_vki.vkCreateDevice(m_physical_device, &info, nullptr, &m_device);
  if (created != VK_SUCCESS && !clients.empty()) {
    nx::logw(nx::log::rhi,
             "the device cannot be made with what its native clients ask for "
             "({}); it is made without",
             vk_result_string(created));
    return create_logical_device({});
  }
  if (created != VK_SUCCESS) {
    nx::logc(nx::log::rhi, "vkCreateDevice failed: {}", nx::cast<i32>(created));
    return false;
  }
  for (const char *const name : device_extensions)
    m_native_extensions.emplace_back(name);

  load_device_table(m_vki, m_device, m_routes.core_12, m_routes.core_13, m_vk);
  if (!route_promoted_entry_points())
    return false;

  bool address_tracking = m_gpu_crash.enabled() && m_gpu_crash.detailed() &&
                          m_debug_utils && m_routes.address_binding_report;
  if (address_tracking)
    address_tracking = rebuild_debug_messenger(true);
  m_gpu_crash.aftermath().enable_checkpoints(m_gpu_crash.aftermath().active() &&
                                                 m_routes.diagnostics_config,
                                             m_vk, m_gpu_crash.labels());
  m_gpu_crash.attach(m_vk, m_device, m_device_name, m_routes.device_fault,
                     m_gpu_crash.detailed() &&
                         m_routes.device_fault_vendor_binary,
                     address_tracking);
  m_gpu_crash.set_context(
      [this](gfx::gpu_crash_report &out) { describe_loss(out); });
  nx::logd(nx::log::rhi, "GPU crash diagnostics: fault={} address-bindings={}",
           m_routes.device_fault == VulkanFaultRoute::Khr   ? "KHR"
           : m_routes.device_fault == VulkanFaultRoute::Ext ? "EXT"
                                                            : "basic",
           address_tracking ? "on" : "off");

  for (usize i = 0; i < nx::cast<usize>(gfx::queue_type::Count); ++i) {
    m_vk.vkGetDeviceQueue(m_device, m_queue_families[i], 0, &m_queues[i]);
    m_queue_lock_of[i] = nx::cast<u8>(i);
    for (usize j = 0; j < i; ++j)
      if (m_queues[j] == m_queues[i]) {
        m_queue_lock_of[i] = m_queue_lock_of[j];
        break;
      }
  }

  if (own_present_queue) {
    m_vk.vkGetDeviceQueue(m_device, graphics, 1, &m_present_queue);
    m_present_lock = nx::cast<u8>(gfx::queue_type::Count);
  } else {
    m_present_queue = m_queues[nx::cast<usize>(gfx::queue_type::Graphics)];
    m_present_lock =
        m_queue_lock_of[nx::cast<usize>(gfx::queue_type::Graphics)];
  }
  nx::logd(nx::log::rhi, "present: {}",
           own_present_queue ? "its own queue" : "the graphics queue");

  for (ClientQueue &made : client_queues) {
    VkQueue queue = VK_NULL_HANDLE;
    m_vk.vkGetDeviceQueue(m_device, made.queue.family, 0, &queue);
    made.queue.queue = queue;
    nx::logd(nx::log::rhi, "a native client's queue: family {}",
             made.queue.family);
  }
  m_client_queues = std::move(client_queues);

  m_caps.draw_indirect_count = m_routes.draw_indirect_count;

  nx::logd(nx::log::rhi, "queues: graphics={} compute={}{} copy={}{}", graphics,
           compute, m_caps.async_compute ? " (async)" : " (aliased)", copy,
           m_caps.dedicated_transfer ? " (dedicated)" : " (aliased)");
  return true;
}

bool VulkanDevice::route_promoted_entry_points() noexcept {
  if (m_routes.core_12) {
    m_vk.vkGetBufferDeviceAddressKHR =
        reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
            m_vk.vkGetBufferDeviceAddress);
    m_vk.vkGetSemaphoreCounterValueKHR =
        reinterpret_cast<PFN_vkGetSemaphoreCounterValueKHR>(
            m_vk.vkGetSemaphoreCounterValue);
    m_vk.vkWaitSemaphoresKHR =
        reinterpret_cast<PFN_vkWaitSemaphoresKHR>(m_vk.vkWaitSemaphores);
  }
  if (m_routes.core_13) {
    m_vk.vkCmdBeginRenderingKHR =
        reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(m_vk.vkCmdBeginRendering);
    m_vk.vkCmdEndRenderingKHR =
        reinterpret_cast<PFN_vkCmdEndRenderingKHR>(m_vk.vkCmdEndRendering);
    m_vk.vkCmdPipelineBarrier2KHR =
        reinterpret_cast<PFN_vkCmdPipelineBarrier2KHR>(
            m_vk.vkCmdPipelineBarrier2);
    m_vk.vkCmdWriteTimestamp2KHR =
        reinterpret_cast<PFN_vkCmdWriteTimestamp2KHR>(
            m_vk.vkCmdWriteTimestamp2);
    m_vk.vkQueueSubmit2KHR =
        reinterpret_cast<PFN_vkQueueSubmit2KHR>(m_vk.vkQueueSubmit2);
    m_vk.vkCmdSetCullModeEXT =
        reinterpret_cast<PFN_vkCmdSetCullModeEXT>(m_vk.vkCmdSetCullMode);
    m_vk.vkCmdSetFrontFaceEXT =
        reinterpret_cast<PFN_vkCmdSetFrontFaceEXT>(m_vk.vkCmdSetFrontFace);
  }

  nx::small_vector<nx::string_view, 8> missing;
  const auto require = [&missing](const auto entry,
                                  const nx::string_view name) {
    if (entry == nullptr)
      missing.push_back(name);
  };
  require(m_vk.vkGetBufferDeviceAddressKHR, "vkGetBufferDeviceAddressKHR");
  require(m_vk.vkGetSemaphoreCounterValueKHR, "vkGetSemaphoreCounterValueKHR");
  require(m_vk.vkWaitSemaphoresKHR, "vkWaitSemaphoresKHR");
  if (m_routes.dynamic_rendering) {
    require(m_vk.vkCmdBeginRenderingKHR, "vkCmdBeginRenderingKHR");
    require(m_vk.vkCmdEndRenderingKHR, "vkCmdEndRenderingKHR");
  }
  require(m_vk.vkCmdPipelineBarrier2KHR, "vkCmdPipelineBarrier2KHR");
  require(m_vk.vkCmdWriteTimestamp2KHR, "vkCmdWriteTimestamp2KHR");
  require(m_vk.vkQueueSubmit2KHR, "vkQueueSubmit2KHR");
  require(m_vk.vkCmdSetCullModeEXT, "vkCmdSetCullModeEXT");
  require(m_vk.vkCmdSetFrontFaceEXT, "vkCmdSetFrontFaceEXT");

  // Optional: a driver that enabled the extension but lacks a command loses
  // the feature, not the device.
  if (m_caps.acceleration_structures &&
      (m_vk.vkCreateAccelerationStructureKHR == nullptr ||
       m_vk.vkDestroyAccelerationStructureKHR == nullptr ||
       m_vk.vkGetAccelerationStructureBuildSizesKHR == nullptr ||
       m_vk.vkGetAccelerationStructureDeviceAddressKHR == nullptr ||
       m_vk.vkCmdBuildAccelerationStructuresKHR == nullptr ||
       m_vk.vkCmdWriteAccelerationStructuresPropertiesKHR == nullptr ||
       m_vk.vkCmdCopyAccelerationStructureKHR == nullptr)) {
    nx::logw(nx::log::rhi, "the driver enabled acceleration structures "
                           "without their commands; ray tracing is off");
    m_caps.acceleration_structures = false;
    m_caps.ray_queries = false;
    m_caps.acceleration_structure_scratch_alignment = 0;
    m_caps.max_ray_instances = 0;
    m_caps.max_ray_geometries = 0;
    m_caps.max_ray_primitives = 0;
  }
  if (missing.empty())
    return true;

  m_init_error = "The Vulkan driver is missing required device commands: ";
  for (usize i = 0; i < missing.size(); ++i) {
    if (i != 0)
      m_init_error.append(", ");
    m_init_error.append(missing[i]);
  }
  m_init_error.push_back('.');
  nx::logc(nx::log::rhi, "{}", m_init_error);
  return false;
}

bool VulkanDevice::create_allocator() {
  // VMA resolves the rest itself (VMA_DYNAMIC_VULKAN_FUNCTIONS), through
  // this device's own resolvers rather than volk's globals.
  VmaVulkanFunctions functions{};
  functions.vkGetInstanceProcAddr = m_get_instance_proc_addr;
  functions.vkGetDeviceProcAddr = m_vki.vkGetDeviceProcAddr;

  VmaAllocatorCreateInfo info{};
  info.physicalDevice = m_physical_device;
  info.device = m_device;
  info.instance = m_instance;
  info.vulkanApiVersion = m_caps.api_version;
  info.pVulkanFunctions = &functions;
  // Buffers can expose GPU addresses, so the allocator must allocate memory
  // with the matching flag.
  info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  if (m_routes.memory_budget)
    info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;

  // One small buffer keeps its whole block: VMA's default is 256 MiB.
  info.preferredLargeHeapBlockSize = 32ull << 20;

  NX_VK_DEVICE_TRY(*this, vmaCreateAllocator(&info, &m_allocator));

  // Adreno 830 (0800.72) loses the device on indirect commands a shader
  // wrote, whatever barrier follows the write, unless a copy wrote them last.
  if (m_driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
    VkBufferCreateInfo bounce{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bounce.size = INDIRECT_BOUNCE_SIZE;
    bounce.usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bounce.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    NX_VK_DEVICE_TRY(*this,
                     vmaCreateBuffer(m_allocator, &bounce, &memory,
                                     &m_indirect_bounce,
                                     &m_indirect_bounce_allocation, nullptr));
    vmaSetAllocationName(m_allocator, m_indirect_bounce_allocation,
                         "indirect bounce");
  }
  return true;
}

bool VulkanDevice::create_frame_contexts(const u32 frames_in_flight) {
  if (!m_frames.empty())
    return true;

  m_frames_in_flight =
      frames_in_flight < 1 ? 1 : (frames_in_flight > 3 ? 3 : frames_in_flight);

  m_frames.clear();
  m_frames.reserve(m_frames_in_flight);
  for (u32 i = 0; i < m_frames_in_flight; ++i)
    m_frames.emplace_back();
  return true;
}

bool VulkanDevice::init(const gfx::device_desc &desc) {
  m_init_error.clear();
  m_init_report = {.failure = gfx::device_init_failure::Failed};
  m_gpu_crash.configure(desc.gpu_crash_mode, desc.break_on_validation_error,
                        desc.application_name);
  m_report_frame.store(0, std::memory_order_relaxed);

  if (desc.native_driver.custom()) {
    m_get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        desc.native_driver.find("vkGetInstanceProcAddr"));
    if (m_get_instance_proc_addr == nullptr) {
      m_init_error = nx::format(
          "Graphics driver '{}' does not export vkGetInstanceProcAddr.",
          desc.native_driver.identity);
      nx::logc(nx::log::rhi,
               "graphics driver '{}' has no vkGetInstanceProcAddr",
               desc.native_driver.identity);
      return false;
    }
    if (loader_entry<PFN_vkCreateInstance>(m_get_instance_proc_addr,
                                           "vkCreateInstance") == nullptr ||
        loader_entry<PFN_vkEnumerateInstanceVersion>(
            m_get_instance_proc_addr, "vkEnumerateInstanceVersion") ==
            nullptr) {
      m_init_error = nx::format(
          "Graphics driver '{}' does not expose the required Vulkan loader "
          "entry points.",
          desc.native_driver.identity);
      nx::logc(nx::log::rhi,
               "graphics driver '{}' has an incomplete Vulkan loader",
               desc.native_driver.identity);
      return false;
    }
    nx::logi(nx::log::rhi, "using graphics driver '{}'",
             desc.native_driver.identity);
  } else {
    if (const VkResult result = system_loader(m_get_instance_proc_addr);
        result != VK_SUCCESS) {
      m_init_report.failure = gfx::device_init_failure::Unsupported;
      m_init_error = nx::format(
          "No Vulkan loader was found ({}). Install a graphics driver with "
          "Vulkan support.",
          vk_result_string(result));
      nx::logc(nx::log::rhi,
               "no Vulkan loader found ({}). Install a GPU driver with Vulkan "
               "support.",
               vk_result_string(result));
      return false;
    }
  }

#if NX_BUILD_SHIPPING
  m_disabled_routes = gfx::route::None;
#else
  m_disabled_routes =
      desc.disable_routes | routes_from_environment("NX_GFX_DISABLE_ROUTES");
#endif
  m_enabled_routes =
      desc.enable_routes | routes_from_environment("NX_GFX_ENABLE_ROUTES");
  m_mesh_shaders_allowed = desc.mesh_shaders;
  if (!m_mesh_shaders_allowed)
    nx::logi(nx::log::rhi, "mesh shaders are turned off");
#if !NX_BUILD_SHIPPING
  m_pipeline_representations =
      nx::os::environment_variable("NX_GFX_PIPELINE_REPRESENTATIONS")
          .value_or(nx::string{});
  m_pipeline_statistics =
      nx::os::environment_variable("NX_GFX_PIPELINE_STATISTICS").has_value() ||
      !m_pipeline_representations.empty();
#endif
  m_pipeline_cache_limit = pipeline_cache_limit(desc.max_pipeline_cache_size);
  pipeline_cache_reader cache_file(desc.pipeline_cache_path,
                                   m_pipeline_cache_limit);
  if (!create_instance(desc) || !select_physical_device() ||
      !create_logical_device(desc.native_clients) || !create_allocator() ||
      !create_bindless_heap() || !create_default_sampler() ||
      !create_pipeline_cache(desc.pipeline_cache_path, cache_file)) {
    if (m_init_error.empty())
      m_init_error =
          "The Vulkan graphics device could not be initialized. See the log "
          "for technical details.";
    return false;
  }

  VkSemaphoreTypeCreateInfo type_info{
      VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  type_info.initialValue = 0;
  VkSemaphoreCreateInfo semaphore_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  semaphore_info.pNext = &type_info;
  NX_VK_DEVICE_TRY(*this, m_vk.vkCreateSemaphore(m_device, &semaphore_info,
                                                 nullptr, &m_timeline));
  set_object_name(vk_handle_value(m_timeline), VK_OBJECT_TYPE_SEMAPHORE,
                  "frame timeline");

  m_render_passes.init(m_vk, m_device, m_routes.store_op_none);
  nx::logi(nx::log::rhi, "passes record through {}, bindless slots in {}",
           m_routes.dynamic_rendering ? "dynamic rendering" : "render passes",
           m_routes.descriptor_heap ? "descriptor heaps" : "a descriptor set");

  if (!m_uploader.init(this)) {
    m_init_error = "The Vulkan upload service could not be initialized.";
    return false;
  }

  if (!create_frame_contexts(desc.frames_in_flight)) {
    m_init_error = "Vulkan frame resources could not be initialized.";
    return false;
  }

  if (m_caps.timestamps) {
    u32 families = 0;
    m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &families,
                                                   nullptr);
    nx::vector<VkQueueFamilyProperties> properties(families);
    m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device, &families,
                                                   properties.data());
    u32 copy_bits = 0;
    PFN_vkGetCalibratedTimestampsEXT calibrated = nullptr;
#if !NX_BUILD_SHIPPING
    const u32 copy_family =
        m_queue_families[nx::cast<usize>(gfx::queue_type::Copy)];
    if (m_routes.host_query_reset && copy_family < families)
      copy_bits = properties[copy_family].timestampValidBits;
    if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Khr)
      calibrated = m_vk.vkGetCalibratedTimestampsKHR;
    else if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Ext)
      calibrated = m_vk.vkGetCalibratedTimestampsEXT;
#endif
    m_gpu_markers.init(m_vk, m_device, nx::cast<u32>(m_frames.size()),
                       m_caps.timestamp_period_ns,
                       properties[graphics_family()].timestampValidBits,
                       copy_bits, calibrated, !m_caps.memoryless_attachments);
  }
  if (m_gpu_crash.serialized() ||
      (m_gpu_crash.detailed() && m_routes.buffer_marker))
    (void)m_breadcrumbs.init(m_vk, m_allocator, m_gpu_crash.serialized());
  if (m_gpu_crash.detailed())
    nx::logi(nx::log::rhi, "GPU breadcrumbs: {}",
             m_gpu_crash.aftermath().active() ? "Nsight Aftermath"
             : m_breadcrumbs.serialized()     ? "serialized buffer fills"
             : m_breadcrumbs.active()         ? "VK_AMD_buffer_marker"
                                              : "none, the device fault only");
#if NX_PROFILE_ENABLED
  if (m_caps.timestamps) {
    PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT domains = nullptr;
    if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Khr)
      domains = m_vki.vkGetPhysicalDeviceCalibrateableTimeDomainsKHR;
    else if (m_routes.calibrated_timestamps == VulkanCalibrationRoute::Ext)
      domains = m_vki.vkGetPhysicalDeviceCalibrateableTimeDomainsEXT;
    m_gpu_profiler.init(m_physical_device, m_device, graphics_queue(),
                        graphics_family(),
                        nx::format("{} graphics", m_device_name), domains,
                        m_routes.calibrated_timestamps);

    u32 family_count = 0;
    m_vki.vkGetPhysicalDeviceQueueFamilyProperties(m_physical_device,
                                                   &family_count, nullptr);
    nx::small_vector<VkQueueFamilyProperties, 8> families(family_count);
    m_vki.vkGetPhysicalDeviceQueueFamilyProperties(
        m_physical_device, &family_count, families.data());
    const u32 copy = m_queue_families[nx::cast<usize>(gfx::queue_type::Copy)];
    if (m_routes.host_query_reset && copy < family_count &&
        families[copy].timestampValidBits > 0)
      m_copy_profiler.init_host_reset(m_physical_device, m_device,
                                      nx::format("{} copy", m_device_name),
                                      domains, m_routes.calibrated_timestamps);
  }
#endif

  m_init_report.failure = gfx::device_init_failure::None;
  return true;
}

void VulkanDevice::shutdown() noexcept {
  if (m_device != VK_NULL_HANDLE)
    wait_idle();

  m_uploader.shutdown();
  m_breadcrumbs.shutdown();
  m_gpu_markers.shutdown();
  m_gpu_profiler.shutdown();
  m_copy_profiler.shutdown();

  for (VulkanSwapchain &sc : m_swapchains)
    release_swapchain(sc);
  m_swapchains.clear();
  m_acquired.clear();

  release_retirements(~0ull);
  collect_garbage(~0ull);
  // A replacement still waiting goes with the rest of the table.
  m_pending_replaces.clear();

  m_textures.for_each(
      [this](VulkanTexture &texture) { destroy_texture_now(texture); });
  m_textures.clear();
  // Before the buffers they live in.
  m_acceleration_structures.for_each(
      [this](VulkanAccelerationStructure &structure) {
        m_vk.vkDestroyAccelerationStructureKHR(m_device, structure.structure,
                                               nullptr);
      });
  m_acceleration_structures.clear();
  m_buffers.for_each([this](VulkanBuffer &buf) {
    destroy_constants_set(buf);
    if (buf.buffer != VK_NULL_HANDLE)
      vmaDestroyBuffer(m_allocator, buf.buffer, buf.allocation);
  });
  m_buffers.clear();
  // After the textures and buffers placed in them.
  m_heaps.for_each([&](VulkanHeap &heap) {
    if (heap.allocation != VK_NULL_HANDLE)
      vmaFreeMemory(m_allocator, heap.allocation);
  });
  m_heaps.clear();
  m_samplers.for_each([&](VulkanSampler &sampler) {
    if (sampler.sampler != VK_NULL_HANDLE)
      m_vk.vkDestroySampler(m_device, sampler.sampler, nullptr);
  });
  m_samplers.clear();
  m_query_pools.for_each([&](VulkanQueryPool &queries) {
    if (queries.pool != VK_NULL_HANDLE)
      m_vk.vkDestroyQueryPool(m_device, queries.pool, nullptr);
  });
  m_query_pools.clear();
  m_shaders.for_each([this](VulkanShader &shader) {
    if (shader.module != VK_NULL_HANDLE)
      m_vk.vkDestroyShaderModule(m_device, shader.module, nullptr);
  });
  m_shaders.clear();
  m_pipelines.for_each([this](VulkanPipeline &pipeline) {
    if (pipeline.pipeline != VK_NULL_HANDLE)
      m_vk.vkDestroyPipeline(m_device, pipeline.pipeline, nullptr);
  });
  m_pipelines.clear();
  m_render_passes.shutdown();

  save_pipeline_cache();
  if (m_pipeline_cache != VK_NULL_HANDLE) {
    m_vk.vkDestroyPipelineCache(m_device, m_pipeline_cache, nullptr);
    m_pipeline_cache = VK_NULL_HANDLE;
  }

  destroy_bindless();

  for (auto &frame : m_frames) {
    if (frame.slot.pool != VK_NULL_HANDLE)
      m_vk.vkDestroyCommandPool(m_device, frame.slot.pool, nullptr);
    for (const nx::unique_ptr<CommandSlot> &recorder : frame.recorders)
      if (recorder->pool != VK_NULL_HANDLE)
        m_vk.vkDestroyCommandPool(m_device, recorder->pool, nullptr);
  }
  m_frames.clear();

  for (const FrameWait &wait : m_frame_waits)
    m_vk.vkDestroySemaphore(m_device, wait.semaphore, nullptr);
  m_frame_waits.clear();

  if (m_timeline != VK_NULL_HANDLE) {
    m_vk.vkDestroySemaphore(m_device, m_timeline, nullptr);
    m_timeline = VK_NULL_HANDLE;
  }

  if (m_indirect_bounce != VK_NULL_HANDLE) {
    vmaDestroyBuffer(m_allocator, m_indirect_bounce,
                     m_indirect_bounce_allocation);
    m_indirect_bounce = VK_NULL_HANDLE;
    m_indirect_bounce_allocation = nullptr;
  }
  if (m_allocator != VK_NULL_HANDLE) {
    vmaDestroyAllocator(m_allocator);
    m_allocator = VK_NULL_HANDLE;
  }
  if (m_device != VK_NULL_HANDLE) {
    m_vk.vkDestroyDevice(m_device, nullptr);
    m_device = VK_NULL_HANDLE;
  }
  m_gpu_crash.reset();
  m_report_frame.store(0, std::memory_order_relaxed);
  if (m_messenger != VK_NULL_HANDLE) {
    m_vki.vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
    m_messenger = VK_NULL_HANDLE;
  }
  if (m_instance != VK_NULL_HANDLE) {
    m_vki.vkDestroyInstance(m_instance, nullptr);
    m_instance = VK_NULL_HANDLE;
  }
}

void VulkanDevice::wait_idle() noexcept {
  if (m_device == VK_NULL_HANDLE ||
      device_status() == gfx::gpu_device_status::Lost)
    return;

  // vkDeviceWaitIdle uses every queue.
  for (nx::mutex &lock : m_queue_locks)
    lock.lock();
  const VkResult result = m_vk.vkDeviceWaitIdle(m_device);
  for (nx::mutex &lock : m_queue_locks)
    lock.unlock();
  if (NX_VK_DEVICE_CHECK(*this, result) == VK_SUCCESS) {
    collect_garbage(~0ull);
    m_uploader.reclaim();
  }
}

void VulkanDevice::wait_submitted() noexcept {
  if (m_device == VK_NULL_HANDLE ||
      device_status() == gfx::gpu_device_status::Lost)
    return;
  (void)NX_VK_DEVICE_CHECK(*this, wait_timeline(m_timeline_value));
}

VkResult VulkanDevice::check_result(const VkResult result,
                                    const char *const call,
                                    const char *const file,
                                    const i32 line) const noexcept {
  return m_gpu_crash.check(result, call, file, line,
                           m_report_frame.load(std::memory_order_acquire));
}

void VulkanDevice::flush_uploads() noexcept {
  if (m_device == VK_NULL_HANDLE || m_frame_active ||
      device_status() == gfx::gpu_device_status::Lost)
    return;

  m_uploader.flush_batch();

  VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  pool_info.queueFamilyIndex =
      m_queue_families[nx::cast<usize>(gfx::queue_type::Graphics)];
  VkCommandPool pool = VK_NULL_HANDLE;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateCommandPool(m_device, &pool_info,
                                                         nullptr, &pool)) !=
      VK_SUCCESS)
    return;

  VkCommandBufferAllocateInfo alloc{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  alloc.commandPool = pool;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkAllocateCommandBuffers(
                                    m_device, &alloc, &cmd)) != VK_SUCCESS) {
    m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
    return;
  }

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkBeginCommandBuffer(cmd, &begin)) !=
      VK_SUCCESS) {
    m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
    return;
  }
  const u64 upload_wait = m_uploader.record_acquires(cmd);
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkEndCommandBuffer(cmd)) != VK_SUCCESS) {
    m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
    return;
  }

  ++m_timeline_value;
  m_report_frame.store(m_timeline_value, std::memory_order_release);
  const u64 value = m_timeline_value;

  VkSemaphoreSubmitInfo wait_info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  wait_info.semaphore = m_uploader.timeline();
  wait_info.value = upload_wait;
  wait_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  signal.semaphore = m_timeline;
  signal.value = value;
  signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkCommandBufferSubmitInfo cmd_info{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cmd_info.commandBuffer = cmd;

  VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  submit.waitSemaphoreInfoCount = upload_wait > 0 ? 1u : 0u;
  submit.pWaitSemaphoreInfos = &wait_info;
  submit.commandBufferInfoCount = 1;
  submit.pCommandBufferInfos = &cmd_info;
  submit.signalSemaphoreInfoCount = 1;
  submit.pSignalSemaphoreInfos = &signal;
  VkResult submitted = VK_SUCCESS;
  {
    const nx::scoped_lock<nx::mutex> held(
        queue_lock(gfx::queue_type::Graphics));
    submitted = NX_VK_DEVICE_CHECK(
        *this, m_vk.vkQueueSubmit2KHR(
                   m_queues[nx::cast<usize>(gfx::queue_type::Graphics)], 1,
                   &submit, VK_NULL_HANDLE));
  }
  if (submitted != VK_SUCCESS) {
    unwind_timeline(value);
    m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
    return;
  }

  if (NX_VK_DEVICE_CHECK(*this, wait_timeline(value)) != VK_SUCCESS) {
    m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
    return;
  }

  m_vk.vkDestroyCommandPool(m_device, pool, nullptr);
  m_uploader.reclaim();
}

void VulkanDevice::set_object_name(const u64 object, const VkObjectType type,
                                   const nx::string_view name) {
  if (!m_debug_utils || m_device == VK_NULL_HANDLE || object == 0 ||
      name.empty())
    return;

  const nx::string terminated(name);
  VkDebugUtilsObjectNameInfoEXT info{
      VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
  info.objectType = type;
  info.objectHandle = object;
  info.pObjectName = terminated.c_str();
  NX_VK_DEVICE_CHECK(*this,
                     m_vki.vkSetDebugUtilsObjectNameEXT(m_device, &info));
  m_gpu_crash.name_object(object, type, name);
}

gfx::gpu_memory_stats VulkanDevice::memory_stats() const noexcept {
  gfx::gpu_memory_stats out;
  if (m_allocator == VK_NULL_HANDLE)
    return out;
  VkPhysicalDeviceMemoryProperties properties{};
  m_vki.vkGetPhysicalDeviceMemoryProperties(m_physical_device, &properties);
  VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
  vmaGetHeapBudgets(m_allocator, budgets);
  out.heap_count = nx::min(properties.memoryHeapCount, gfx::GPU_MOST_HEAPS);
  for (u32 i = 0; i < out.heap_count; ++i)
    out.heaps[i] = {.used = budgets[i].usage,
                    .budget = budgets[i].budget,
                    .size = properties.memoryHeaps[i].size,
                    .taken = budgets[i].statistics.blockBytes,
                    .filled = budgets[i].statistics.allocationBytes,
                    .device_local = (properties.memoryHeaps[i].flags &
                                     VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0};
  m_ledger.totals(out);
  return out;
}

void VulkanDevice::destroy_texture_now(VulkanTexture &texture) noexcept {
  for (const u32 slot : texture.uav_indices)
    free_rw_slot(slot);
  for (const VkImageView uav : texture.uavs)
    m_vk.vkDestroyImageView(m_device, uav, nullptr);
  for (const VulkanPartView &part : texture.parts) {
    if (part.kind == ViewKind::Sampled)
      free_part_slot(part.slot);
    else if (part.kind == ViewKind::Storage)
      free_rw_slot(part.slot);
    m_vk.vkDestroyImageView(m_device, part.view, nullptr);
  }
  if (texture.srv != VK_NULL_HANDLE)
    m_vk.vkDestroyImageView(m_device, texture.srv, nullptr);
  if (texture.rtv != VK_NULL_HANDLE)
    m_vk.vkDestroyImageView(m_device, texture.rtv, nullptr);
  if (texture.owns_image && texture.image != VK_NULL_HANDLE)
    vmaDestroyImage(m_allocator, texture.image, texture.allocation);
  if (texture.release != nullptr)
    texture.release(texture.release_user, texture.image);
}

// The next value, not the last: a frame being recorded may already name it.
void VulkanDevice::retire(PendingDelete pending) noexcept {
  pending.timeline_value = m_timeline_value + 1u;
  if (m_retire_hold > m_retire_released)
    pending.hold = m_retire_hold;
  m_pending_deletes.push_back(pending);
}

void VulkanDevice::hold_retirements(const u64 serial) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  m_retire_hold = nx::max(m_retire_hold, serial);
}

// Called once the frame work is submitted, so the timeline value taken here
// covers it.
void VulkanDevice::release_retirements(const u64 serial) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  m_retire_released = nx::max(m_retire_released, serial);
  for (PendingDelete &pending : m_pending_deletes)
    if (pending.hold != 0 && pending.hold <= m_retire_released) {
      pending.hold = 0;
      pending.timeline_value = m_timeline_value;
    }
}

VkSemaphore VulkanDevice::acquire_frame_wait() noexcept {
  VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  info.pNext = &type;
  const nx::scoped_lock<nx::mutex> held(m_frame_wait_lock);
  if (m_frame_waits.full()) {
    nx::logw(nx::log::rhi, "acquire_frame_wait: the device has {} already",
             MAX_FRAME_WAITS);
    return VK_NULL_HANDLE;
  }
  VkSemaphore semaphore = VK_NULL_HANDLE;
  if (NX_VK_DEVICE_CHECK(*this, m_vk.vkCreateSemaphore(m_device, &info, nullptr,
                                                       &semaphore)) !=
      VK_SUCCESS)
    return VK_NULL_HANDLE;
  set_object_name(vk_handle_value(semaphore), VK_OBJECT_TYPE_SEMAPHORE,
                  "frame wait");
  m_frame_waits.push_back({.semaphore = semaphore});
  return semaphore;
}

void VulkanDevice::wait_before_frame(
    const gfx::vk::timeline_point &point) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_frame_wait_lock);
  for (FrameWait &wait : m_frame_waits)
    if (wait.semaphore == point.semaphore && !wait.released)
      wait.value = nx::max(wait.value, point.value);
}

void VulkanDevice::release_frame_wait(const VkSemaphore semaphore) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_frame_wait_lock);
  for (FrameWait &wait : m_frame_waits)
    if (wait.semaphore == semaphore)
      wait.released = true;
}

void VulkanDevice::add_frame_waits(
    nx::small_vector<VkSemaphoreSubmitInfo, 8> &waits,
    const u64 frame_value) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_frame_wait_lock);
  for (FrameWait &wait : m_frame_waits) {
    if (wait.released) {
      if (wait.retire_after == 0)
        wait.retire_after = frame_value;
      continue;
    }
    if (wait.value == 0)
      continue;
    VkSemaphoreSubmitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    info.semaphore = wait.semaphore;
    info.value = wait.value;
    info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    waits.push_back(info);
  }
}

void VulkanDevice::collect_frame_waits(
    const u64 completed_timeline_value) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_frame_wait_lock);
  for (usize i = m_frame_waits.size(); i > 0; --i) {
    const FrameWait &wait = m_frame_waits[i - 1];
    if (!wait.released || wait.retire_after == 0 ||
        wait.retire_after > completed_timeline_value)
      continue;
    m_vk.vkDestroySemaphore(m_device, wait.semaphore, nullptr);
    m_frame_waits.erase(m_frame_waits.begin() + nx::cast<isize>(i - 1));
  }
}

void VulkanDevice::collect_garbage(
    const u64 completed_timeline_value,
    const std::chrono::nanoseconds budget) noexcept {
  const nx::scoped_lock<nx::mutex> held(m_garbage_lock);
  collect_frame_waits(completed_timeline_value);
  for (usize i = 0; i < m_pending_texture_views.size();) {
    const PendingTextureView pending = m_pending_texture_views[i];
    if (pending.publish_after > completed_timeline_value) {
      ++i;
      continue;
    }

    VulkanTexture *const texture = m_textures.try_get(pending.texture);
    if (texture == nullptr) {
      m_vk.vkDestroyImageView(m_device, pending.view, nullptr);
    } else {
      if (texture->srv != VK_NULL_HANDLE)
        retire({.view = texture->srv});
      texture->srv = pending.view;
      texture->sampled_base_mip = pending.base_mip;
      write_texture_descriptor(nx::cast<u32>(pending.texture.index()),
                               *texture);
    }
    m_pending_texture_views.erase(m_pending_texture_views.begin() +
                                  nx::cast<isize>(i));
  }

  const auto started = std::chrono::steady_clock::now();
  usize kept = 0;
  bool spent = false;
  for (usize i = 0; i < m_pending_deletes.size(); ++i) {
    const PendingDelete pending = m_pending_deletes[i];
    if (spent || pending.hold != 0 ||
        pending.timeline_value > completed_timeline_value) {
      m_pending_deletes[kept++] = pending;
      continue;
    }

    if (VulkanTexture *texture = m_textures.try_get(pending.texture)) {
      VmaAllocationInfo info{};
      if (texture->allocation != VK_NULL_HANDLE)
        vmaGetAllocationInfo(m_allocator, texture->allocation, &info);
      m_ledger.destroyed(gfx::gpu_resource_kind::Texture, pending.texture.raw(),
                         info.size, texture->name.view());
      m_uploader.forget(texture->image);
      destroy_texture_now(*texture);
      m_textures.erase(pending.texture);
    }
    if (VulkanAccelerationStructure *structure =
            m_acceleration_structures.try_get(pending.acceleration_structure)) {
      m_vk.vkDestroyAccelerationStructureKHR(m_device, structure->structure,
                                             nullptr);
      m_acceleration_structures.erase(pending.acceleration_structure);
    }
    if (VulkanBuffer *buffer = m_buffers.try_get(pending.buffer)) {
      VmaAllocationInfo info{};
      vmaGetAllocationInfo(m_allocator, buffer->allocation, &info);
      m_ledger.destroyed(gfx::gpu_resource_kind::Buffer, pending.buffer.raw(),
                         info.size,
                         info.pName != nullptr ? nx::string_view(info.pName)
                                               : nx::string_view{});
      m_uploader.forget(buffer->buffer);
      m_constant_buffers.remove(pending.buffer);
      destroy_constants_set(*buffer);
      vmaDestroyBuffer(m_allocator, buffer->buffer, buffer->allocation);
      m_buffers.erase(pending.buffer);
    }
    if (VulkanSampler *sampler = m_samplers.try_get(pending.sampler)) {
      m_vk.vkDestroySampler(m_device, sampler->sampler, nullptr);
      m_samplers.erase(pending.sampler);
    }
    if (VulkanPipeline *pipeline = m_pipelines.try_get(pending.pipeline)) {
      m_vk.vkDestroyPipeline(m_device, pipeline->pipeline, nullptr);
      m_pipelines.erase(pending.pipeline);
    }
    if (pending.view != VK_NULL_HANDLE)
      m_vk.vkDestroyImageView(m_device, pending.view, nullptr);
    if (VulkanQueryPool *queries = m_query_pools.try_get(pending.query_pool)) {
      if (queries->pool != VK_NULL_HANDLE)
        m_vk.vkDestroyQueryPool(m_device, queries->pool, nullptr);
      m_query_pools.erase(pending.query_pool);
    }
    if (VulkanHeap *heap = m_heaps.try_get(pending.heap)) {
      m_ledger.destroyed(gfx::gpu_resource_kind::MemoryHeap, pending.heap.raw(),
                         heap->size, {});
      if (heap->allocation != VK_NULL_HANDLE)
        vmaFreeMemory(m_allocator, heap->allocation);
      m_heaps.erase(pending.heap);
    }
    spent = std::chrono::steady_clock::now() - started > budget;
  }
  m_pending_deletes.resize(kept);
}

gfx::native_device VulkanDevice::native() const noexcept {
  return {
      .api = gfx::native_api::Vulkan,
      .instance = m_instance,
      .adapter = m_physical_device,
      .device = m_device,
      .queue = m_queues[nx::cast<usize>(gfx::queue_type::Graphics)],
      .queue_family =
          m_queue_families[nx::cast<usize>(gfx::queue_type::Graphics)],
      .api_version = m_caps.api_version,
      .get_instance_proc_addr =
          reinterpret_cast<void *>(m_get_instance_proc_addr),
      .get_device_proc_addr =
          reinterpret_cast<void *>(m_vki.vkGetDeviceProcAddr),
  };
}

gfx::native_texture
VulkanDevice::native_texture(const gfx::texture_handle handle) const noexcept {
  const VulkanTexture *const texture = this->texture(handle);
  if (texture == nullptr || texture->image == VK_NULL_HANDLE)
    return {};
  return {
      .image = texture->image,
      .view = texture->srv,
      .format = nx::cast<u32>(to_vk_format(texture->format)),
      .width = texture->width,
      .height = texture->height,
      .mip_levels = texture->mip_levels,
      .layers = texture->layers,
  };
}

u32 VulkanDevice::native_layout(
    const gfx::resource_state state) const noexcept {
  return nx::cast<u32>(state_info(state).layout);
}

bool VulkanDevice::native_extension(const nx::string_view name) const noexcept {
  for (const nx::string &one : m_native_extensions)
    if (one == name)
      return true;
  return false;
}

gfx::native_queue VulkanDevice::native_queue(
    const gfx::native_device_client &client) const noexcept {
  for (const ClientQueue &made : m_client_queues)
    if (made.client == &client)
      return made.queue;
  return {};
}

void *VulkanCommandContext::begin_native() noexcept {
  if (m_in_render_pass) {
    nx::loge(nx::log::rhi, "begin_native: inside a render pass");
    return nullptr;
  }
  return m_cmd;
}

void VulkanCommandContext::end_native() noexcept {
  if (m_device == nullptr || m_cmd == VK_NULL_HANDLE)
    return;
  m_device->bind_bindless(m_cmd);
  m_constants_bound = false;
}

void VulkanDevice::describe_loss(gfx::gpu_crash_report &out) {
  // Whether frames and uploads wait on each other, or a queue is stuck in a
  // pass; queues and timelines stay readable after the loss.
  u64 frames = 0;
  u64 uploads = 0;
  const VkResult read_frames =
      m_vk.vkGetSemaphoreCounterValueKHR(m_device, m_timeline, &frames);
  const VkResult read_uploads = m_vk.vkGetSemaphoreCounterValueKHR(
      m_device, m_uploader.timeline(), &uploads);
  out.description.append(nx::format(
      "; frames {} submitted, {} done{}; this frame waits uploads to {}; "
      "uploads {} submitted, {} done{}",
      m_timeline_value.load(), frames,
      read_frames == VK_SUCCESS && frames != ~u64{0} ? "" : " (unread)",
      m_frame_upload_wait, m_uploader.submitted_value(), uploads,
      read_uploads == VK_SUCCESS && uploads != ~u64{0} ? "" : " (unread)"));
  // Groups nest, so the newest running is the innermost: where the GPU stuck.
  nx::string running;
  for (const VulkanBreadcrumbs::Entry &entry : m_breadcrumbs.recent(48)) {
    const nx::string label = m_gpu_crash.labels().name(entry.label);
    const bool is_running = entry.state == VulkanBreadcrumbs::State::Running;
    if (is_running)
      running.append(nx::format("{}{}", running.empty() ? "" : ", ", label));
    out.vendor_faults.push_back(
        {.description =
             nx::format("breadcrumb: {}: {}",
                        entry.state == VulkanBreadcrumbs::State::NotStarted
                            ? nx::string("(recorded)")
                            : label,
                        entry.state == VulkanBreadcrumbs::State::Done ? "done"
                        : is_running ? "RUNNING"
                                     : "not started"),
         .code = entry.label,
         .data = static_cast<u64>(entry.state)});
  }
  if (!running.empty())
    out.description.append(nx::format("; running when lost: {}", running));
  if (m_vk.vkGetQueueCheckpointDataNV == nullptr)
    return;
  const gfx::queue_type types[] = {gfx::queue_type::Graphics,
                                   gfx::queue_type::Copy};
  for (const gfx::queue_type type : types) {
    const VkQueue queue = m_queues[nx::cast<usize>(type)];
    if (queue == VK_NULL_HANDLE)
      continue;
    u32 count = 0;
    m_vk.vkGetQueueCheckpointDataNV(queue, &count, nullptr);
    nx::vector<VkCheckpointDataNV> data(
        count, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
    m_vk.vkGetQueueCheckpointDataNV(queue, &count, data.data());
    for (u32 i = 0; i < count; ++i)
      out.vendor_faults.push_back(
          {.description = nx::format(
               "queue {} checkpoint: {} at stage {:#x}", nx::cast<u32>(type),
               m_gpu_crash.labels().name(static_cast<u64>(
                   reinterpret_cast<uintptr_t>(data[i].pCheckpointMarker))),
               static_cast<u32>(data[i].stage)),
           .code = static_cast<u64>(data[i].stage)});
  }
}

} // namespace nx::gfx::detail
