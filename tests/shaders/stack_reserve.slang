// Writes for each thread whether its stack was reserved, as a word.
import nxg_core;
import nxg_ptr;

struct Push {
  NxPtr<uint> to;
};

[[vk::push_constant]] Push pc;

[shader("compute")][numthreads(64, 1, 1)] void reserve_main(
    uint3 id: SV_DispatchThreadID) {
  pc.to.store(id.x, nx_reserve_stack(id.x * 97u) ? 1u : 2u);
}
