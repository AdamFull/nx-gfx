// Reads a word only where its pointer says it is there, for a test to look at
// what the compiler makes of the check.
import nxg_ptr;
import nxg_core;

export public static const bool nx_guards_loads = true;

struct Push {
  NxPtr<uint> from;
  NxPtr<uint> to;
};

[[vk::push_constant]] Push pc;

[shader("compute")][numthreads(1, 1, 1)] void guarded_main() {
  uint word = 7u;
  if (pc.from.is_valid())
    word = pc.from.load(0u);
  pc.to.store(0u, word);
}
