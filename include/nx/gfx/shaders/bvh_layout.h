#pragma once

// The software ray-tracing route's bottom level (nx/gfx/bvh.h), as C++ writes
// it and shaders read it: one block starting at its address, a header, then
// 4-wide nodes in level order, the triangles in leaf order, the level table
// and, where kept, each node's exact bounds. Slang reads it through the
// nxg_ray_layout module.

#include "nx/gfx/shaders/interop.h"
#include "nx/gfx/shaders/ray_layout.h"

NX_CONST(uint, NX_BVH_MAGIC, 0x4842584Eu);
// 2: bounds 32 bytes each from a 16-aligned offset, as shaders read every
// record with 16-byte loads. No version 1 block was ever stored.
NX_CONST(uint, NX_BVH_VERSION, 2u);
NX_CONST(uint, NX_BVH_WIDTH, 4u);
// What a leaf names at most, and in which bits of a child word.
NX_CONST(uint, NX_BVH_MAX_LEAF, 8u);
NX_CONST(uint, NX_BVH_LEAF, 0x80000000u);
NX_CONST(uint, NX_BVH_LEAF_FIRST_MASK, 0x0FFFFFFFu);
NX_CONST(uint, NX_BVH_LEAF_COUNT_SHIFT, 28u);
// A node index where none is: the root's parent. Never a valid leaf word
// either, so a traversal's stack marks its return to the top level with it.
NX_CONST(uint, NX_BVH_NONE, 0xFFFFFFFFu);
// The entries a shader traversal's stack holds, both levels together.
NX_CONST(uint, NX_BVH_STACK, 64u);
// NxBvhHeader::flags: the block ends with every node's exact bounds; its
// leaves name instances (a top level) rather than triangles.
NX_CONST(uint, NX_BVH_HAS_BOUNDS, 0x1u);
NX_CONST(uint, NX_BVH_TOP, 0x2u);
// Reserved for procedural geometry, designed and not built: leaves naming
// boxes whose hits a shader's own intersection decides. Nothing writes it,
// and validate_bvh refuses a block carrying it as bvh_error::Unsupported.
NX_CONST(uint, NX_BVH_PROCEDURAL, 0x4u);
// NxBvhInstance::flags' low bits: the instance's place in its top level's
// input.
NX_CONST(uint, NX_BVH_INSTANCE_INDEX_MASK, 0x00FFFFFFu);
// NxBvhTriangle flags (v2.w): no candidate is reported for it.
NX_CONST(uint, NX_BVH_TRIANGLE_OPAQUE, 0x1u);

// Byte offsets from the block's start, each a multiple of 16; nodes follow the
// header directly, and the bounds start at the first such past the levels. The
// primitives are triangles (NxBvhTriangle) or, in a top level, instances
// (NxBvhInstance). The bounds are those of the whole level, the root's.
struct NxBvhHeader NX_PLAIN {
  uint magic;
  uint version;
  uint node_count;
  uint primitive_count;
  uint level_count;
  uint flags;
  uint nodes_offset;
  uint primitives_offset;
  uint levels_offset;
  uint bounds_offset;
  float lo_x;
  float lo_y;
  float lo_z;
  float hi_x;
  float hi_y;
  float hi_z;
};
NX_SHARED_SIZE(NxBvhHeader, 64);

// Up to four children, each a box quantized to 8 bits an axis on a grid from
// `origin` in steps of a power of two an axis. `meta` holds each axis's step
// as a float's biased exponent in bytes 0 to 2 and the child count in byte 3;
// lo_* and hi_* a byte of each child's box per axis, child 0 lowest. A child
// word is a node index, always past this node's, or NX_BVH_LEAF with the
// first triangle and the count less one. `parent` is NX_BVH_NONE at the root.
struct NxBvhNode NX_PLAIN {
  float origin_x;
  float origin_y;
  float origin_z;
  uint meta;
  uint lo_x;
  uint lo_y;
  uint lo_z;
  uint hi_x;
  uint hi_y;
  uint hi_z;
  uint parent;
  uint reserved;
  uint4 children;
};
NX_SHARED_SIZE(NxBvhNode, 64);

// A triangle's corners. v0.w is its index within its geometry, v1.w its
// geometry, v2.w its NX_BVH_TRIANGLE_ flags, each a uint's bits.
struct NxBvhTriangle NX_PLAIN {
  float4 v0;
  float4 v1;
  float4 v2;
};
NX_SHARED_SIZE(NxBvhTriangle, 48);

// An instance of a top level: the rows of its transform from the top level's
// space into its bottom level's (the inverse of NxRayInstance's), its bottom
// level (a block's address on the GPU, whatever its caller names it by on the
// CPU), its custom index and mask as NxRayInstance holds them, and its
// NX_RAY_INSTANCE_ flags in the top byte over its place in the input.
struct NxBvhInstance NX_PLAIN {
  float4 row0;
  float4 row1;
  float4 row2;
  uint64_t bottom_level;
  uint custom_index_and_mask;
  uint flags;
};
NX_SHARED_SIZE(NxBvhInstance, 64);

// Where a refit reads one geometry's moved corners (nxg_bvh): its positions,
// three floats a vertex, and the indices it was built with, three a triangle.
struct NxBvhRefitGeometry NX_PLAIN {
  uint64_t positions;
  uint64_t indices;
};
NX_SHARED_SIZE(NxBvhRefitGeometry, 16);

// Padded to 32 bytes, so each lies on 16 as the loads that read it need.
struct NxBvhBounds NX_PLAIN {
  float lo_x;
  float lo_y;
  float lo_z;
  float hi_x;
  float hi_y;
  float hi_z;
  float pad0;
  float pad1;
};
NX_SHARED_SIZE(NxBvhBounds, 32);

// One instance of a top level as its builders take it (nx/gfx/bvh.h's
// bvh_instance): its record as hardware takes it, the bottom level named as
// the top level will name it, and that bottom level's bounds in its own space
// (its NxBvhHeader's).
struct NxBvhTopInput NX_PLAIN {
  NxRayInstance instance;
  NxBvhBounds bounds;
};
NX_SHARED_SIZE(NxBvhTopInput, 96);

// A top level built on the GPU (nxg_bvh's nx_bvh_top_ functions), over
// `count` inputs, each region an address the consumer made, at least as
// large as nx::gfx::bvh_top_gpu_layout says: the inputs; the records in
// their order; the Morton keys (uint2: code, input place), `keys_count` of
// them, which the consumer sorts between the morton and leaves passes; the
// boxes (two uint4 a box, lo then hi, order-preserving words), the internal
// nodes', then the leaves' in key order, then the leaves' in input order;
// each node's parent; each internal node's children and the 4-wide node it
// is, NX_BVH_NONE for none (uint4); a few words of state (the centres'
// bounds, the 4-wide nodes made); and the block, `capacity` nodes.
struct NxBvhTopBuild NX_PLAIN {
  uint64_t inputs;
  uint64_t records;
  uint64_t keys;
  uint64_t boxes;
  uint64_t parents;
  uint64_t links;
  uint64_t state;
  uint64_t block;
  uint count;
  uint keys_count;
  uint capacity;
  uint reserved;
};
NX_SHARED_SIZE(NxBvhTopBuild, 80);
// NxBvhTopBuild::state's words: the centres' low corner then high corner,
// order-preserving, and the 4-wide nodes made.
NX_CONST(uint, NX_BVH_TOP_STATE_WORDS, 8u);
NX_CONST(uint, NX_BVH_TOP_STATE_NODES, 6u);

NX_SHARED_FN uint nx_bvh_child_count(uint meta) { return meta >> 24u; }
// The step of @p axis's grid: 2 to the power its exponent byte less 127.
NX_SHARED_FN float nx_bvh_step(uint meta, uint axis) {
  return NX_ASFLOAT(((meta >> (axis * 8u)) & 0xFFu) << 23u);
}
// Child @p child's byte of a packed lo_* or hi_* word.
NX_SHARED_FN uint nx_bvh_byte(uint packed, uint child) {
  return (packed >> (child * 8u)) & 0xFFu;
}
NX_SHARED_FN bool nx_bvh_is_leaf(uint child) {
  return (child & NX_BVH_LEAF) != 0u;
}
NX_SHARED_FN uint nx_bvh_leaf_first(uint child) {
  return child & NX_BVH_LEAF_FIRST_MASK;
}
NX_SHARED_FN uint nx_bvh_leaf_count(uint child) {
  return ((child >> NX_BVH_LEAF_COUNT_SHIFT) & 0x7u) + 1u;
}
