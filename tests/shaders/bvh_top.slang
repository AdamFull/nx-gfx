// A top level built on the GPU (nxg_bvh's nx_bvh_top_ passes), as a
// consumer writes the entry points, with a sort of its own between morton
// and leaves: one workgroup's bitonic sort, enough for a test's keys.
import nxg_bvh;
import nxg_ptr;

struct Push {
    NxBvhTopBuild build;
};

[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void top_clear(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < max(pc.build.count, 2u) - 1u)
        nx_bvh_top_clear(pc.build, tid.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_place(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < pc.build.count)
        nx_bvh_top_place(pc.build, tid.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_morton(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < pc.build.keys_count)
        nx_bvh_top_morton(pc.build, tid.x);
}

static const uint SORT_MOST = 1024u;
groupshared uint2 sorted[SORT_MOST];

bool after(uint2 a, uint2 b) {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void top_sort(uint3 tid: SV_GroupThreadID) {
    NxPtr<uint2> keys;
    keys.value = pc.build.keys;
    const uint n = pc.build.keys_count;
    for (uint i = tid.x; i < n; i += 256u)
        sorted[i] = keys.load(i);
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 2u; k <= n; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid.x; i < n; i += 256u) {
                const uint l = i ^ j;
                if (l <= i)
                    continue;
                const uint2 a = sorted[i];
                const uint2 b = sorted[l];
                const bool up = (i & k) == 0u;
                if (up ? after(a, b) : after(b, a)) {
                    sorted[i] = b;
                    sorted[l] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for (uint i = tid.x; i < n; i += 256u)
        keys.store(i, sorted[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_leaves(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < pc.build.count)
        nx_bvh_top_leaves(pc.build, tid.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_split(uint3 tid: SV_DispatchThreadID) {
    if (tid.x + 1u < pc.build.count)
        nx_bvh_top_split(pc.build, tid.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_grow(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < pc.build.count)
        nx_bvh_top_grow(pc.build, tid.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void top_nodes(uint3 tid: SV_DispatchThreadID) {
    if (tid.x < max(pc.build.count, 2u) - 1u)
        nx_bvh_top_nodes(pc.build, tid.x);
}
