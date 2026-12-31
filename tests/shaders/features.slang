// Writes the features its pipeline was made with, and what each test of them
// lets through.
import nxg_core;
import nxg_ptr;

struct Push {
  NxPtr<uint> results;
};

[[vk::push_constant]] Push pc;

[shader("compute")][numthreads(1, 1, 1)] void features_main() {
  pc.results.store(0u, nx_features);
  uint passed = 0u;
  if (nx_has_feature(1u))
    passed += 1u;
  if (nx_has_feature(2u))
    passed += 10u;
  if (nx_has_feature(4u))
    passed += 100u;
  pc.results.store(1u, passed);
}
