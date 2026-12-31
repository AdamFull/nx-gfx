# nx_gfx_tests: the library's own suite, on nxtest from nx-foundation.
include("${NX_GFX_ROOT}/cmake/NxGfxShaders.cmake")

add_executable(nx_gfx_tests
        gfx_interop_probe.h
        owned_device.h
        pipeline_test_utils.h
        bvh_scenes.h
        test_bvh.cpp
        test_constants.cpp
        test_depth_stencil.cpp
        test_driver_shim.cpp
        test_features.cpp
        test_frame_wait.cpp
        test_gfx_api.cpp
        test_gfx_interop_layout.cpp
        test_gpu_crash.cpp
        test_gpu_markers.cpp
        test_gpu_memory.cpp
        test_guarded_load.cpp
        test_native.cpp
        test_pipeline_compiler.cpp
        test_plain_load.cpp
        test_ray.cpp
        test_spirv.cpp
        test_texture_parts.cpp
        test_two_devices.cpp
        test_wrap.cpp
        validation_errors.h)
target_include_directories(nx_gfx_tests PRIVATE "${NX_GFX_ROOT}")
target_link_libraries(nx_gfx_tests
        PRIVATE nx::test nx::gfx nx::foundation_options)

set(NX_GFX_TEST_SHADERS "${CMAKE_CURRENT_BINARY_DIR}/shaders")
target_compile_definitions(nx_gfx_tests PRIVATE
        NX_GFX_TEST_SHADER_DIR="${NX_GFX_TEST_SHADERS}")
nx_gfx_compile_slang(nx_gfx_test_shaders "${NX_GFX_TEST_SHADERS}" ""
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/bvh_refit.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/bvh_top.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/constants.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/features.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/gfx_interop_layout.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/native_read.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/plain_load.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ray_scene.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ray_scene_software.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ray_trace.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/texture_parts.slang")
# As a platform that needs a shader workaround builds them.
set(NX_GFX_SHADER_DEFINES -DNX_HOISTED_LOADS=1 -DNX_SPILLED_STACK=1)
nx_gfx_compile_slang(nx_gfx_hoisted_test_shaders "${NX_GFX_TEST_SHADERS}" ""
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/guarded_load.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/stack_reserve.slang")
unset(NX_GFX_SHADER_DEFINES)
foreach (_target nx_gfx_test_shaders nx_gfx_hoisted_test_shaders)
    if (TARGET ${_target})
        add_dependencies(nx_gfx_tests ${_target})
        set_target_properties(${_target} PROPERTIES FOLDER "nx-gfx")
    endif ()
endforeach ()
# A shader case that finds its shader missing fails (SKIP_UNBUILT), slangc or
# not, unless the configuration says it goes without.
if (NOT NX_GFX_TESTS_WITHOUT_SHADERS)
    target_compile_definitions(nx_gfx_tests PRIVATE NXTEST_INPUTS_BUILT=1)
elseif (NOT TARGET nx_gfx_test_shaders)
    message(WARNING "nx_gfx_tests skips its shader cases: slangc not found")
endif ()
set_target_properties(nx_gfx_tests PROPERTIES FOLDER "nx-gfx")

if (APPLE)
    # ValidationErrors hears only Vulkan's layers; Metal's validation aborts
    # the case on misuse instead.
    nxtest_discover_tests(nx_gfx_tests LABELS gfx TIMEOUT 180
            ENVIRONMENT MTL_DEBUG_LAYER=1)
    return()
endif ()

nxtest_discover_tests(nx_gfx_tests LABELS gfx TIMEOUT 180)
# Again on the render-pass route, which a device with dynamic rendering takes
# only when told to.
nxtest_discover_tests(nx_gfx_tests PREFIX "render passes: "
        LABELS gfx routes TIMEOUT 180
        ENVIRONMENT NX_GFX_DISABLE_ROUTES=dynamic_rendering)
# And on the descriptor-heap route, where the device has it; elsewhere this
# runs the default route again.
nxtest_discover_tests(nx_gfx_tests PREFIX "descriptor heaps: "
        LABELS gfx routes TIMEOUT 180
        ENVIRONMENT NX_GFX_ENABLE_ROUTES=descriptor_heap)
