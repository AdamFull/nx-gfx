// Reads a struct through the constants a pass binds and through its address.
import nxg_ptr;

#include "nx/gfx/shaders/core_layout.h"
#include "nx/gfx/shaders/interop.h"

struct Constants NX_PLAIN {
  float3 before;
  uint count;
  NxFloat4x4 matrix;
  NxPtr<uint> words;
  float2 after;
};

struct Push {
  NxPtr<Constants> addressed;
  NxPtr<float4> results;
};

[[vk::push_constant]] Push pc;
[[vk::binding(NX_CONSTANTS_BINDING, NX_CONSTANTS_SET)]]
ConstantBuffer<Constants, ScalarDataLayout> g_constants
    : register(NX_CONSTANTS_REGISTER);

void write(uint first, Constants c) {
  pc.results.store(first, float4(c.before, float(c.count)));
  pc.results.store(first + 1u, mul(c.matrix, float4(1.0, 10.0, 100.0, 1000.0)));
  pc.results.store(first + 2u, float4(c.after, float(c.words.load(1u)), 0.0));
}

[shader("compute")][numthreads(1, 1, 1)] void constants_main() {
  write(0u, g_constants);
  write(3u, pc.addressed.load(0u));
}

[noinline] float2 bound_after() { return g_constants.after; }

[shader("compute")][numthreads(1, 1, 1)] void constants_called() {
  pc.results.store(0u, float4(bound_after(), 0.0, 0.0));
}

[shader("compute")][numthreads(1, 1, 1)] void constants_unread() {
  pc.results.store(0u, float4(pc.addressed.load(0u).after, 0.0, 0.0));
}
