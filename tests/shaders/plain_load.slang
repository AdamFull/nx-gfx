// Copies a struct with a matrix in it through NxPtr and multiplies by the
// matrix, once marked NX_PLAIN and once not.
import nxg_ptr;

#include "nx/gfx/shaders/interop.h"

struct Plain NX_PLAIN {
  uint4 before;
  NxFloat4x4 matrix;
  uint4 after;
};

struct Unmarked {
  uint4 before;
  float4x4 matrix;
  uint4 after;
};

struct Push {
  uint64_t from;
  NxPtr<Plain> plain;
  NxPtr<Unmarked> unmarked;
  NxPtr<float4> results;
};

[[vk::push_constant]] Push pc;

[shader("compute")][numthreads(1, 1, 1)] void plain_main() {
  const float4 v = float4(1.0, 10.0, 100.0, 1000.0);
  NxPtr<Plain> plain_from;
  plain_from.value = pc.from;
  const Plain plain = plain_from.load(0u);
  pc.plain.store(0u, plain);
  pc.results.store(0u, mul(plain.matrix, v));
  pc.results.store(1u, plain.matrix[1]);

  NxPtr<Unmarked> unmarked_from;
  unmarked_from.value = pc.from;
  const Unmarked unmarked = unmarked_from.load(0u);
  pc.unmarked.store(0u, unmarked);
  pc.results.store(2u, mul(unmarked.matrix, v));
  pc.results.store(3u, unmarked.matrix[1]);
}
