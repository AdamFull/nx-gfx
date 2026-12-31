#pragma once

// Shared descriptor-space ABI. Keep these values in the C++/Slang layout
// header so pipeline layouts and shader declarations cannot drift apart.
#define NX_BINDLESS_SET 0u
#define NX_BINDLESS_BINDING_SAMPLERS 0u
#define NX_BINDLESS_BINDING_TEXTURES 1u
#define NX_BINDLESS_BINDING_RW_TEXTURES 2u
#define NX_BINDLESS_BINDING_GLOBALS 3u

// The constants a pass binds (bind_constants), which a shader declares as
//   [[vk::binding(NX_CONSTANTS_BINDING, NX_CONSTANTS_SET)]]
//   ConstantBuffer<T, ScalarDataLayout> name : register(NX_CONSTANTS_REGISTER);
#define NX_CONSTANTS_SET 1u
#define NX_CONSTANTS_BINDING 0u
#define NX_CONSTANTS_REGISTER b2
#define NX_CONSTANTS_BYTES 4096u
#define NX_CONSTANTS_ALIGNMENT 256u

// The specialization constant a pipeline sets (shader_entry::features).
#define NX_FEATURES_CONSTANT 0

// Zeroed bytes a read through a null device address lands on instead. Large
// enough for the biggest single read: one geometry page.
#define NX_NULL_PAGE_BYTES (128u * 1024u)

// These are ABI capacities, not per-device advertised limits. Metal lays the
// argument-buffer arrays out at these exact sizes; Vulkan clamps the number of
// descriptors populated at run time.
#define NX_BINDLESS_MAX_SAMPLERS 1024u
#define NX_BINDLESS_MAX_TEXTURES 65535u
#define NX_BINDLESS_MAX_RW_TEXTURES 8192u
