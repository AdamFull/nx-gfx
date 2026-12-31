cmake_minimum_required(VERSION 3.21)
project(nx_gfx LANGUAGES C CXX)

# nx-gfx: the nx::gfx graphics library over Vulkan (Metal on Apple) and its
# Slang shader library. Its public headers are include/nx/gfx/; src/ is
# private and includes itself from this directory ("src/vulkan/...").
option(NX_GFX_TESTS "Build nx_gfx_tests (on nx-foundation's nxtest)" ${PROJECT_IS_TOP_LEVEL})
option(NX_GFX_TESTS_WITHOUT_SHADERS
        "Skip, rather than fail, the nx_gfx_tests cases whose shaders need slangc" OFF)

if (PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set_property(GLOBAL PROPERTY USE_FOLDERS ON)
endif ()
if (APPLE)
    enable_language(OBJC OBJCXX)
endif ()

set(NX_GFX_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

# nx-foundation is the consumer's when it has one; built on its own, nx-gfx
# fetches the commit it was tested with (FETCHCONTENT_SOURCE_DIR_NX_FOUNDATION
# points that at a local checkout).
if (NOT TARGET nx::foundation)
    include(FetchContent)
    if (NOT DEFINED NX_FOUNDATION_TESTS)
        set(NX_FOUNDATION_TESTS ${NX_GFX_TESTS})
    endif ()
    FetchContent_Declare(nx_foundation
            GIT_REPOSITORY https://github.com/AdamFull/nx-foundation.git
            GIT_TAG ae90369b5ff1c583ce89a38588e961db43790d46)
    FetchContent_MakeAvailable(nx_foundation)
endif ()

add_subdirectory(third_party)

set(NX_GFX_PUBLIC_HEADERS
        include/nx/gfx/bindless.h
        include/nx/gfx/bvh.h
        include/nx/gfx/commands.h
        include/nx/gfx/crash.h
        include/nx/gfx/device.h
        include/nx/gfx/frame.h
        include/nx/gfx/gfx.h
        include/nx/gfx/native.h
        include/nx/gfx/pipeline_job.h
        include/nx/gfx/pipelines.h
        include/nx/gfx/ray.h
        include/nx/gfx/reflection.h
        include/nx/gfx/resources.h
        include/nx/gfx/shaders/bvh_layout.h
        include/nx/gfx/shaders/core_layout.h
        include/nx/gfx/shaders/interop.h
        include/nx/gfx/shaders/ptr.hpp
        include/nx/gfx/shaders/ray_layout.h
        include/nx/gfx/shaders/shared.h
        include/nx/gfx/shaders/texture.hpp
        include/nx/gfx/shaders/texture_layout.h
        include/nx/gfx/spirv.h
        include/nx/gfx/types.h
        include/nx/gfx/upload.h)

# Formats, texel layouts and shader reflection: what the library and asset
# tools share, with no backend behind it.
add_library(nx_gfx_formats STATIC
        ${NX_GFX_PUBLIC_HEADERS}
        src/bvh.cpp
        src/types.cpp
        src/texture_data.cpp
        src/shader_reflect.cpp
        src/shader_reflect_json.cpp
        src/spirv.cpp)
add_library(nx::gfx_formats ALIAS nx_gfx_formats)
target_include_directories(nx_gfx_formats
        PUBLIC "${NX_GFX_ROOT}/include"
        PRIVATE "${NX_GFX_ROOT}")
target_link_libraries(nx_gfx_formats
        PUBLIC nx::foundation
        PRIVATE nx::foundation_options)
# Shared structs' float4 and the rest (nx/gfx/shaders/interop.h) are the
# consumer's own when it names a header supplying them, in every translation
# unit alike, with the targets that header needs.
if (NX_GFX_INTEROP_MATH_TYPES)
    target_compile_definitions(nx_gfx_formats PUBLIC
            "NX_GFX_INTEROP_MATH_TYPES=\"${NX_GFX_INTEROP_MATH_TYPES}\"")
    target_link_libraries(nx_gfx_formats PUBLIC ${NX_GFX_INTEROP_MATH_LIBRARIES})
endif ()
set_target_properties(nx_gfx_formats PROPERTIES FOLDER "nx-gfx")

# What nx_gfx_compile_slang runs on each module slangc compiles. A build
# that cannot run its own executables names a host build of it instead.
if (NOT CMAKE_CROSSCOMPILING)
    add_executable(nx_gfx_spirv tools/nx_gfx_spirv.cpp)
    target_link_libraries(nx_gfx_spirv
            PRIVATE nx::gfx_formats nx::foundation_options)
    set_target_properties(nx_gfx_spirv PROPERTIES FOLDER "nx-gfx")
endif ()

set(NX_GFX_HEADERS src/barrier_range.h src/constant_buffers.h src/device.h
        src/pipeline_cache.h src/texture_part.h)
set(NX_GFX_SOURCES
        src/gfx.cpp
        src/gpu_crash.cpp
        src/pipeline_cache.cpp)

if (APPLE)
    set(NX_GFX_BACKEND "Metal")
    list(APPEND NX_GFX_HEADERS
            src/metal/mtl_device.h
            src/metal/mtl_gpu_crash.h
            src/metal/mtl_internal.h)
    list(APPEND NX_GFX_SOURCES
            src/metal/mtl_bindless.mm
            src/metal/mtl_common.mm
            src/metal/mtl_device.mm
            src/metal/mtl_gpu_crash.mm
            src/metal/mtl_pipeline.mm
            src/metal/mtl_swapchain.mm
            src/metal/mtl_upload.mm)
else ()
    set(NX_GFX_BACKEND "Vulkan")
    list(APPEND NX_GFX_HEADERS
            include/nx/gfx/vulkan.h
            src/vulkan/vk_aftermath.h
            src/vulkan/vk_common.h
            src/vulkan/vk_gpu_crash.h
            src/vulkan/vk_breadcrumbs.cpp
            src/vulkan/vk_breadcrumbs.h
            src/vulkan/vk_gpu_markers.h
            src/vulkan/vk_gpu_profiler.h
            src/vulkan/vk_loader.h
            src/vulkan/vk_resource_ledger.h
            src/vulkan/vk_spirv.h
            src/vulkan/vk_device.h
            src/vulkan/vk_mem_alloc_include.h
            src/vulkan/vk_render_pass.h
            src/vulkan/vk_upload.h)
    list(APPEND NX_GFX_SOURCES
            src/vulkan/vk_aftermath.cpp
            src/vulkan/vk_bindless.cpp
            src/vulkan/vk_common.cpp
            src/vulkan/vk_gpu_crash.cpp
            src/vulkan/vk_gpu_markers.cpp
            src/vulkan/vk_gpu_profiler.cpp
            src/vulkan/vk_resource_ledger.cpp
            src/vulkan/vk_device.cpp
            src/vulkan/vk_gfx.cpp
            src/vulkan/vk_pipeline.cpp
            src/vulkan/vk_ray.cpp
            src/vulkan/vk_render_pass.cpp
            src/vulkan/vk_resources.cpp
            src/vulkan/vk_spirv.cpp
            src/vulkan/vk_swapchain.cpp
            src/vulkan/vk_loader.cpp
            src/vulkan/vk_upload.cpp
            src/vulkan/vk_vma.cpp)
    if (WIN32)
        list(APPEND NX_GFX_HEADERS src/vulkan/vk_composition_win32.h)
        list(APPEND NX_GFX_SOURCES src/vulkan/vk_composition_win32.cpp)
    endif ()
endif ()

set(NX_GFX_SHADER_INCLUDE_DIRS
        "${NX_GFX_ROOT}/shaders"
        "${NX_GFX_ROOT}/include"
        CACHE INTERNAL "The shader library's Slang modules and shared headers")

# Mali compilers hoist a load above the check that guards it, and Mali's
# driver gives a large shader less stack than it spills.
set(_nx_gfx_shader_defines "")
if (ANDROID)
    list(APPEND _nx_gfx_shader_defines
            -DNX_HOISTED_LOADS=1 -DNX_SPILLED_STACK=1)
endif ()
set(NX_GFX_SHADER_DEFINES ${_nx_gfx_shader_defines}
        CACHE INTERNAL "What the platform's shaders and their modules are compiled with")

message(STATUS "nx_gfx backend: ${NX_GFX_BACKEND}")

add_library(nx_gfx STATIC ${NX_GFX_SOURCES} ${NX_GFX_HEADERS})
add_library(nx::gfx ALIAS nx_gfx)
target_include_directories(nx_gfx PRIVATE "${NX_GFX_ROOT}")
target_link_libraries(nx_gfx
        PUBLIC nx::foundation nx::gfx_formats
        PRIVATE nx::foundation_options)

if (APPLE)
    target_compile_definitions(nx_gfx PUBLIC NX_RHI_METAL=1)

    # ARC is required: the backend holds Objective-C objects (MTLDevice,
    # CAMetalLayer, drawables) in C++ structs and relies on the compiler to
    # retain/release them. Same arrangement as the iOS platform backend.
    set_source_files_properties(
            src/metal/mtl_bindless.mm
            src/metal/mtl_common.mm
            src/metal/mtl_device.mm
            src/metal/mtl_gpu_crash.mm
            src/metal/mtl_pipeline.mm
            src/metal/mtl_swapchain.mm
            src/metal/mtl_upload.mm
            PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

    target_link_libraries(nx_gfx PUBLIC
            "-framework Metal"
            "-framework QuartzCore"
            "-framework Foundation")

    if (IOS)
        target_link_libraries(nx_gfx PUBLIC "-framework UIKit")
    else ()
        target_link_libraries(nx_gfx PUBLIC "-framework AppKit")
    endif ()
else ()
    target_compile_definitions(nx_gfx PUBLIC NX_RHI_VULKAN=1)

    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set_source_files_properties(
                src/vulkan/vk_aftermath.cpp
                src/vulkan/vk_bindless.cpp
                src/vulkan/vk_common.cpp
                src/vulkan/vk_gpu_crash.cpp
                src/vulkan/vk_gpu_profiler.cpp
                src/vulkan/vk_device.cpp
                src/vulkan/vk_pipeline.cpp
                src/vulkan/vk_ray.cpp
                src/vulkan/vk_resources.cpp
                src/vulkan/vk_swapchain.cpp
                src/vulkan/vk_upload.cpp
                PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
    endif ()

    target_compile_definitions(nx_gfx PUBLIC
            VMA_STATIC_VULKAN_FUNCTIONS=0
            VMA_DYNAMIC_VULKAN_FUNCTIONS=1)

    target_link_libraries(nx_gfx PUBLIC nx::volk nx::vma nx::vulkan_headers)
    # Every device-level call goes through the device's own table; volk's
    # globals are declared only where src/vulkan/vk_loader.h says.
    target_compile_definitions(nx_gfx PRIVATE VOLK_NO_DEVICE_PROTOTYPES)

    # Nsight Aftermath: GPU crash dumps on NVIDIA, where its SDK is found (an
    # installed Nsight Graphics carries one). Its library is loaded at run
    # time, from beside the executable or else from the SDK, so a machine
    # without it runs without dumps.
    if (WIN32 OR (UNIX AND NOT ANDROID AND NOT APPLE))
        set(_nx_gfx_aftermath_guess "")
        if (WIN32)
            file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _nx_gfx_program_files)
            file(GLOB _nx_gfx_aftermath_found LIST_DIRECTORIES true
                    "${_nx_gfx_program_files}/NVIDIA Corporation/Nsight Graphics */SDKs/NsightAftermathSDK/*")
            if (_nx_gfx_aftermath_found)
                list(SORT _nx_gfx_aftermath_found COMPARE NATURAL ORDER DESCENDING)
                list(GET _nx_gfx_aftermath_found 0 _nx_gfx_aftermath_guess)
            endif ()
        endif ()
        set(NX_GFX_AFTERMATH_SDK "${_nx_gfx_aftermath_guess}" CACHE PATH
                "Nsight Aftermath SDK for GPU crash dumps on NVIDIA; empty for none")
        if (NX_GFX_AFTERMATH_SDK AND EXISTS "${NX_GFX_AFTERMATH_SDK}/include/GFSDK_Aftermath.h")
            if (WIN32)
                set(_nx_gfx_aftermath_library "${NX_GFX_AFTERMATH_SDK}/lib/x64/GFSDK_Aftermath_Lib.x64.dll")
            else ()
                set(_nx_gfx_aftermath_library "${NX_GFX_AFTERMATH_SDK}/lib/x64/libGFSDK_Aftermath_Lib.x64.so")
            endif ()
            target_include_directories(nx_gfx SYSTEM PRIVATE "${NX_GFX_AFTERMATH_SDK}/include")
            target_compile_definitions(nx_gfx PRIVATE
                    NX_GFX_AFTERMATH=1
                    "NX_GFX_AFTERMATH_LIBRARY=\"${_nx_gfx_aftermath_library}\"")
            message(STATUS "nx_gfx: Nsight Aftermath from ${NX_GFX_AFTERMATH_SDK}")
        endif ()
    endif ()
    if (WIN32)
        target_link_libraries(nx_gfx PRIVATE d3d11 dxgi dcomp)
    endif ()

    if (NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        set_source_files_properties(src/vulkan/vk_vma.cpp PROPERTIES
                COMPILE_OPTIONS "-w")
    endif ()
endif ()

set_target_properties(nx_gfx PROPERTIES FOLDER "nx-gfx")
source_group(TREE "${NX_GFX_ROOT}"
        FILES ${NX_GFX_PUBLIC_HEADERS} ${NX_GFX_SOURCES} ${NX_GFX_HEADERS})

if (NX_GFX_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif ()
