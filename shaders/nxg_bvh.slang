// The software BVH's GPU half beyond tracing (nx/gfx/bvh.h): refitting a
// bottom level whose vertices moved and whose triangles did not. A consumer
// writes the entry points, one thread a triangle for
// nx_bvh_refit_triangle, then one dispatch a level, deepest first, one thread
// a node for nx_bvh_refit_node, a barrier on the block between each. The
// block must have been built with bvh_options::keep_bounds, as a quantized
// box cannot be refitted from quantized children, so each node's exact box
// is read and rewritten; one without, or a top level, is left alone.
module nxg_bvh;

__exported import nxg_ray_layout;
import nxg_ptr;

/// The parts of a block a refit reads and writes; `refittable` false for a
/// top level or a block without each node's exact bounds, which a refit
/// leaves alone.
struct NxBvhParts {
    uint64_t header;
    NxPtr<NxBvhNode> nodes;
    NxPtr<NxBvhTriangle> triangles;
    NxPtr<NxBvhBounds> bounds;
    bool refittable;
};

NxBvhParts nx_bvh_parts(uint64_t block) {
    NxPtr<NxBvhHeader> header;
    header.value = block;
    const NxBvhHeader read = header.load(0u);
    NxBvhParts parts;
    parts.header = block;
    parts.nodes.value = block + uint64_t(read.nodes_offset);
    parts.triangles.value = block + uint64_t(read.primitives_offset);
    parts.bounds.value = block + uint64_t(read.bounds_offset);
    parts.refittable = (read.flags & (NX_BVH_HAS_BOUNDS | NX_BVH_TOP)) ==
                       NX_BVH_HAS_BOUNDS;
    return parts;
}

/// Rewrites triangle record @p record's corners from where its geometry's
/// vertices are now (@p geometries, by the geometry the record names),
/// keeping what else the record holds.
public void nx_bvh_refit_triangle(uint64_t block,
                                  NxPtr<NxBvhRefitGeometry> geometries,
                                  uint record) {
    const NxBvhParts parts = nx_bvh_parts(block);
    if (!parts.refittable)
        return;
    NxBvhTriangle triangle = parts.triangles.load(record);
    const NxBvhRefitGeometry geometry =
        geometries.load(asuint(triangle.v1.w));
    NxPtr<uint> indices;
    indices.value = geometry.indices;
    NxPtr<float> positions;
    positions.value = geometry.positions;
    const uint first = asuint(triangle.v0.w) * 3u;
    float3 corners[3];
    for (uint c = 0u; c < 3u; ++c) {
        const uint vertex = indices.load(first + c) * 3u;
        corners[c] = float3(positions.load(vertex), positions.load(vertex + 1u),
                            positions.load(vertex + 2u));
    }
    triangle.v0.xyz = corners[0];
    triangle.v1.xyz = corners[1];
    triangle.v2.xyz = corners[2];
    parts.triangles.store(record, triangle);
}

/// What a shader decodes a grid point to: exact whether or not it is fused,
/// as q * step is exact, so the check below is the decode itself.
float nx_bvh_decode(float origin, uint q, float step) {
    return origin + float(q) * step;
}

/// Quantizes @p count children's boxes on a grid from @p lo, @p hi the high
/// corner of their union, into @p node: each axis's step the smallest power
/// of two that holds them all, every decoded box holding its child's.
void nx_bvh_quantize(float3 child_lo[4], float3 child_hi[4], uint count,
                     float3 lo, float3 hi, inout NxBvhNode node) {
    uint meta = count << 24u;
    uint lo_words[3] = {0u, 0u, 0u};
    uint hi_words[3] = {0u, 0u, 0u};
    for (uint axis = 0u; axis < 3u; ++axis) {
        const float origin = lo[axis];
        const float extent = hi[axis] - origin;
        // Two below the estimate, which float rounding can put one above the
        // true step; a step holds every child where its last grid point
        // reaches the high side, and the bytes are the one answer each: as
        // the CPU builds.
        int biased = 1;
        if (extent > 0.0)
            biased = clamp(int(ceil(log2(extent / 255.0))) + 127 - 2, 1, 254);
        while (biased < 254 &&
               nx_bvh_decode(origin, 255u, asfloat(uint(biased) << 23u)) <
                   hi[axis])
            ++biased;
        const float step = asfloat(uint(biased) << 23u);
        uint lo_word = 0u;
        uint hi_word = 0u;
        for (uint c = 0u; c < count; ++c) {
            const float clo = child_lo[c][axis];
            const float chi = child_hi[c][axis];
            uint qlo = uint(clamp(floor((clo - origin) / step), 0.0, 255.0));
            while (qlo < 255u && nx_bvh_decode(origin, qlo + 1u, step) <= clo)
                ++qlo;
            while (qlo > 0u && nx_bvh_decode(origin, qlo, step) > clo)
                --qlo;
            const float guess = ceil((chi - origin) / step);
            uint qhi = uint(clamp(guess, float(qlo), 255.0));
            while (qhi > qlo && nx_bvh_decode(origin, qhi - 1u, step) >= chi)
                --qhi;
            while (qhi < 255u && nx_bvh_decode(origin, qhi, step) < chi)
                ++qhi;
            lo_word |= qlo << (c * 8u);
            hi_word |= qhi << (c * 8u);
        }
        meta |= uint(biased) << (axis * 8u);
        lo_words[axis] = lo_word;
        hi_words[axis] = hi_word;
    }
    node.origin_x = lo.x;
    node.origin_y = lo.y;
    node.origin_z = lo.z;
    node.meta = meta;
    node.lo_x = lo_words[0];
    node.lo_y = lo_words[1];
    node.lo_z = lo_words[2];
    node.hi_x = hi_words[0];
    node.hi_y = hi_words[1];
    node.hi_z = hi_words[2];
}

/// Re-boxes node @p node from its children as they are now: a leaf's from
/// its triangles' corners, a node's from the exact box its own refit wrote.
/// Its children's boxes are quantized again on the grid of its new box, the
/// smallest power-of-two step an axis that holds them all, each decoded box
/// checked to hold its child; its exact box is written, and the root's goes
/// into the header too.
public void nx_bvh_refit_node(uint64_t block, uint node_index) {
    const NxBvhParts parts = nx_bvh_parts(block);
    if (!parts.refittable)
        return;
    NxBvhNode node = parts.nodes.load(node_index);
    const uint count = nx_bvh_child_count(node.meta);
    const uint words[4] = {node.children.x, node.children.y, node.children.z,
                           node.children.w};
    float3 child_lo[4];
    float3 child_hi[4];
    float3 lo = float3(3.4e38);
    float3 hi = float3(-3.4e38);
    for (uint c = 0u; c < count; ++c) {
        float3 clo = float3(3.4e38);
        float3 chi = float3(-3.4e38);
        const uint word = words[c];
        if (nx_bvh_is_leaf(word)) {
            const uint first = nx_bvh_leaf_first(word);
            const uint end = first + nx_bvh_leaf_count(word);
            for (uint t = first; t < end; ++t) {
                const NxBvhTriangle triangle = parts.triangles.load(t);
                clo = min(clo, min(triangle.v0.xyz,
                                   min(triangle.v1.xyz, triangle.v2.xyz)));
                chi = max(chi, max(triangle.v0.xyz,
                                   max(triangle.v1.xyz, triangle.v2.xyz)));
            }
        } else {
            const NxBvhBounds box = parts.bounds.load(word);
            clo = float3(box.lo_x, box.lo_y, box.lo_z);
            chi = float3(box.hi_x, box.hi_y, box.hi_z);
        }
        child_lo[c] = clo;
        child_hi[c] = chi;
        lo = min(lo, clo);
        hi = max(hi, chi);
    }

    nx_bvh_quantize(child_lo, child_hi, count, lo, hi, node);
    parts.nodes.store(node_index, node);

    NxBvhBounds box;
    box.lo_x = lo.x;
    box.lo_y = lo.y;
    box.lo_z = lo.z;
    box.hi_x = hi.x;
    box.hi_y = hi.y;
    box.hi_z = hi.z;
    box.pad0 = 0.0;
    box.pad1 = 0.0;
    parts.bounds.store(node_index, box);
    if (node_index == 0u) {
        // NxBvhHeader's lo_x to hi_z, from its eleventh word: one float at a
        // time, as the eleventh word lies on 8, not on 16.
        NxPtr<float> header_bounds;
        header_bounds.value = parts.header + 40u;
        header_bounds.store(0u, lo.x);
        header_bounds.store(1u, lo.y);
        header_bounds.store(2u, lo.z);
        header_bounds.store(3u, hi.x);
        header_bounds.store(4u, hi.y);
        header_bounds.store(5u, hi.z);
    }
}

// A top level built on the GPU, a pass a function, each behind a barrier on
// what the one before wrote: nx_bvh_top_clear over max(count - 1, 1)
// threads, nx_bvh_top_place over count, nx_bvh_top_morton over keys_count,
// then the consumer sorts the keys, nx_bvh_top_leaves over count,
// nx_bvh_top_split over count - 1 (none for one instance),
// nx_bvh_top_grow over count, nx_bvh_top_nodes over max(count - 1, 1). A
// linear BVH (Karras): the instances ordered by the Morton code of their
// boxes' centres, the large ones first, the binary tree over that order
// split where the codes first differ, each internal node's box the union its
// leaves grow into it, and a 4-wide node for each binary node at an even
// depth, its children its grandchildren. Node 0 is the root; the others are
// in the order they were made, which a trace does not need.

/// An order-preserving word of @p f: one float is less than another exactly
/// where its word is, so atomics keep a box's extremes.
uint nx_bvh_order_bits(float f) {
    const uint u = asuint(f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
float nx_bvh_order_float(uint u) {
    return asfloat((u & 0x80000000u) != 0u ? (u & 0x7FFFFFFFu) : ~u);
}

// Records are moved as four uint4 each: a struct holding a uint64_t cannot
// be stored word by word.
struct NxBvhTopParts {
    NxPtr<NxBvhTopInput> inputs;
    NxPtr<uint4> records;
    NxPtr<uint2> keys;
    NxPtr<uint> boxes;
    NxPtr<uint> parents;
    NxPtr<uint4> links;
    NxPtr<uint> state;
    NxPtr<NxBvhNode> nodes;
    NxPtr<uint4> leaves;
};

NxBvhTopParts nx_bvh_top_parts(NxBvhTopBuild b) {
    NxBvhTopParts p;
    p.inputs.value = b.inputs;
    p.records.value = b.records;
    p.keys.value = b.keys;
    p.boxes.value = b.boxes;
    p.parents.value = b.parents;
    p.links.value = b.links;
    p.state.value = b.state;
    p.nodes.value = b.block + uint64_t(64);
    p.leaves.value = b.block + uint64_t(64) + uint64_t(b.capacity) * uint64_t(64);
    return p;
}

/// The box of node @p node: an internal node's below count - 1, a leaf's
/// in key order from there, a leaf's in input order past both.
void nx_bvh_top_box(NxBvhTopParts p, uint node, out float3 lo, out float3 hi) {
    const uint at = node * 8u;
    lo = float3(nx_bvh_order_float(p.boxes.load(at)),
                nx_bvh_order_float(p.boxes.load(at + 1u)),
                nx_bvh_order_float(p.boxes.load(at + 2u)));
    hi = float3(nx_bvh_order_float(p.boxes.load(at + 4u)),
                nx_bvh_order_float(p.boxes.load(at + 5u)),
                nx_bvh_order_float(p.boxes.load(at + 6u)));
}
void nx_bvh_top_set_box(NxBvhTopParts p, uint node, float3 lo, float3 hi) {
    const uint at = node * 8u;
    for (uint a = 0u; a < 3u; ++a) {
        p.boxes.store(at + a, nx_bvh_order_bits(lo[a]));
        p.boxes.store(at + 4u + a, nx_bvh_order_bits(hi[a]));
    }
}

/// Empties the internal nodes' boxes and the state, and makes the root
/// parentless.
public void nx_bvh_top_clear(NxBvhTopBuild b, uint i) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    if (i + 1u < b.count) {
        const uint at = i * 8u;
        for (uint a = 0u; a < 3u; ++a) {
            p.boxes.store(at + a, 0xFFFFFFFFu);
            p.boxes.store(at + 4u + a, 0u);
        }
    }
    if (i == 0u) {
        for (uint a = 0u; a < 3u; ++a) {
            p.state.store(a, 0xFFFFFFFFu);
            p.state.store(3u + a, 0u);
        }
        // The root is 4-wide node 0; the rest are counted from 1.
        p.state.store(NX_BVH_TOP_STATE_NODES, 1u);
        p.parents.store(0u, NX_BVH_NONE);
    }
}

/// Input @p i placed: its box in the top level's space, rounded outward
/// (a box's centre and reach, so a rotated box is held), its record with
/// the rows back into its bottom level's space, and its centre's bounds.
public void nx_bvh_top_place(NxBvhTopBuild b, uint i) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    const NxBvhTopInput input = p.inputs.load(i);
    const float4 rows[3] = {input.instance.row0, input.instance.row1,
                            input.instance.row2};
    const float3 blo = float3(input.bounds.lo_x, input.bounds.lo_y,
                              input.bounds.lo_z);
    const float3 bhi = float3(input.bounds.hi_x, input.bounds.hi_y,
                              input.bounds.hi_z);
    const float3 centre = 0.5 * (blo + bhi);
    const float3 half = 0.5 * (bhi - blo);
    float3 lo;
    float3 hi;
    for (uint r = 0u; r < 3u; ++r) {
        const float c = dot(rows[r].xyz, centre) + rows[r].w;
        const float e = dot(abs(rows[r].xyz), half);
        // A few ulps of what was summed, as float rounding can lose that.
        const float margin = (abs(c) + e) * 4.8e-7 + 1e-30;
        lo[r] = c - e - margin;
        hi[r] = c + e + margin;
    }
    nx_bvh_top_set_box(p, 2u * b.count - 1u + i, lo, hi);

    const float3 a0 = rows[0].xyz;
    const float3 a1 = rows[1].xyz;
    const float3 a2 = rows[2].xyz;
    const float3 c0 = cross(a1, a2);
    const float3 c1 = cross(a2, a0);
    const float3 c2 = cross(a0, a1);
    const float inverse_det = 1.0 / dot(a0, c0);
    const float3 i0 = float3(c0.x, c1.x, c2.x) * inverse_det;
    const float3 i1 = float3(c0.y, c1.y, c2.y) * inverse_det;
    const float3 i2 = float3(c0.z, c1.z, c2.z) * inverse_det;
    const float3 t = float3(rows[0].w, rows[1].w, rows[2].w);
    // An NxBvhInstance: the rows back, then the bottom level's address, the
    // custom index and mask, and the flags over the input place.
    const uint64_t bottom = input.instance.bottom_level;
    p.records.store(i * 4u, asuint(float4(i0, -dot(i0, t))));
    p.records.store(i * 4u + 1u, asuint(float4(i1, -dot(i1, t))));
    p.records.store(i * 4u + 2u, asuint(float4(i2, -dot(i2, t))));
    p.records.store(i * 4u + 3u,
                    uint4(uint(bottom), uint(bottom >> 32u),
                          input.instance.custom_index_and_mask,
                          input.instance.flags | i));

    const float3 middle = 0.5 * (lo + hi);
    for (uint a = 0u; a < 3u; ++a) {
        const uint bits = nx_bvh_order_bits(middle[a]);
        p.state.atomic_min(a, bits);
        p.state.atomic_max(3u + a, bits);
    }
}

/// Ten bits spread three apart.
uint nx_bvh_spread(uint v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u)) & 0x0300F00Fu;
    v = (v | (v << 4u)) & 0x030C30C3u;
    v = (v | (v << 2u)) & 0x09249249u;
    return v;
}

/// Key @p i: input @p i's centre's Morton code within the centres' bounds,
/// under a bit set for all but the large, and its place; past the inputs all
/// ones, which sort last.
public void nx_bvh_top_morton(NxBvhTopBuild b, uint i) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    if (i >= b.count) {
        p.keys.store(i, uint2(0xFFFFFFFFu, i));
        return;
    }
    float3 lo;
    float3 hi;
    nx_bvh_top_box(p, 2u * b.count - 1u + i, lo, hi);
    const float3 middle = 0.5 * (lo + hi);
    float3 low;
    float3 high;
    for (uint a = 0u; a < 3u; ++a) {
        low[a] = nx_bvh_order_float(p.state.load(a));
        high[a] = nx_bvh_order_float(p.state.load(3u + a));
    }
    // One scale for all three axes, the bounds' longest: a flat scene's
    // thin axis spread over all its bits splits the tree along it first.
    const float3 extent = high - low;
    const float longest = max(max(extent.x, extent.y), extent.z);
    const float3 unit = saturate((middle - low) / max(longest, 1e-30));
    const uint3 q = min(uint3(unit * 1024.0), uint3(1023u));
    // An instance half the scene's size or more is ordered before the rest
    // (bit 30 clear), so the tree splits it off at the top rather than
    // spreading its box over the small ones its centre falls among.
    const float3 size = hi - lo;
    const bool large = max(max(size.x, size.y), size.z) >= 0.5 * longest;
    const uint code = (large ? 0u : 0x40000000u) |
                      (nx_bvh_spread(q.x) << 2u) | (nx_bvh_spread(q.y) << 1u) |
                      nx_bvh_spread(q.z);
    p.keys.store(i, uint2(code, i));
}

/// Leaf @p j, the @p j th in key order: its input's record and box moved to
/// that place; with one instance, the root over it and the header too.
public void nx_bvh_top_leaves(NxBvhTopBuild b, uint j) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    const uint i = p.keys.load(j).y;
    for (uint w = 0u; w < 4u; ++w)
        p.leaves.store(j * 4u + w, p.records.load(i * 4u + w));
    float3 lo;
    float3 hi;
    nx_bvh_top_box(p, 2u * b.count - 1u + i, lo, hi);
    nx_bvh_top_set_box(p, b.count - 1u + j, lo, hi);
}

/// How far the keys at places @p i and @p j agree, from the top bit, their
/// places breaking a tie; -1 for a place past the keys.
int nx_bvh_agree(NxPtr<uint2> keys, uint count, int i, int j) {
    if (j < 0 || j >= int(count))
        return -1;
    const uint a = keys.load(uint(i)).x;
    const uint c = keys.load(uint(j)).x;
    if (a != c)
        return 31 - int(firstbithigh(a ^ c));
    return 63 - int(firstbithigh(uint(i) ^ uint(j)));
}

/// Internal node @p k: the run of leaves it covers and where it splits, its
/// children named, each told its parent. A child below count - 1 is an
/// internal node, from there a leaf (count - 1 + its place).
public void nx_bvh_top_split(NxBvhTopBuild b, uint k) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    const int i = int(k);
    const int d =
        nx_bvh_agree(p.keys, b.count, i, i + 1) -
                    nx_bvh_agree(p.keys, b.count, i, i - 1) >= 0
            ? 1
            : -1;
    const int floor_agree = nx_bvh_agree(p.keys, b.count, i, i - d);
    int reach = 2;
    while (nx_bvh_agree(p.keys, b.count, i, i + reach * d) > floor_agree)
        reach *= 2;
    int length = 0;
    for (int t = reach / 2; t >= 1; t /= 2)
        if (nx_bvh_agree(p.keys, b.count, i, i + (length + t) * d) > floor_agree)
            length += t;
    const int j = i + length * d;
    const int node_agree = nx_bvh_agree(p.keys, b.count, i, j);
    int s = 0;
    for (int div = 2;; div *= 2) {
        const int t = (length + div - 1) / div;
        if (nx_bvh_agree(p.keys, b.count, i, i + (s + t) * d) > node_agree)
            s += t;
        if (t <= 1)
            break;
    }
    const int split = i + s * d + min(d, 0);
    const uint leaves = b.count - 1u;
    const uint left = min(i, j) == split ? leaves + uint(split) : uint(split);
    const uint right =
        max(i, j) == split + 1 ? leaves + uint(split) + 1u : uint(split) + 1u;
    p.links.store(k, uint4(left, right, NX_BVH_NONE, 0u));
    p.parents.store(left, k);
    p.parents.store(right, k);
}

/// Leaf @p j's box grown into every node above it, and, for internal node
/// @p j, the 4-wide node it is: one for each at an even depth.
public void nx_bvh_top_grow(NxBvhTopBuild b, uint j) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    if (b.count < 2u)
        return;
    float3 lo;
    float3 hi;
    nx_bvh_top_box(p, b.count - 1u + j, lo, hi);
    uint lo_bits[3];
    uint hi_bits[3];
    for (uint a = 0u; a < 3u; ++a) {
        lo_bits[a] = nx_bvh_order_bits(lo[a]);
        hi_bits[a] = nx_bvh_order_bits(hi[a]);
    }
    for (uint up = p.parents.load(b.count - 1u + j); up != NX_BVH_NONE;
         up = p.parents.load(up)) {
        for (uint a = 0u; a < 3u; ++a) {
            p.boxes.atomic_min(up * 8u + a, lo_bits[a]);
            p.boxes.atomic_max(up * 8u + 4u + a, hi_bits[a]);
        }
    }
    if (j + 1u >= b.count)
        return;
    uint depth = 0u;
    for (uint up = p.parents.load(j); up != NX_BVH_NONE;
         up = p.parents.load(up))
        ++depth;
    if ((depth & 1u) != 0u)
        return;
    const uint wide = j == 0u ? 0u : p.state.atomic_add(NX_BVH_TOP_STATE_NODES, 1u);
    // The link's third word.
    NxPtr<uint> words;
    words.value = p.links.value;
    words.store(j * 4u + 2u, wide);
}

/// A 4-wide node's child: a leaf's word, or the 4-wide node an internal one
/// is; and its box.
void nx_bvh_top_child(NxBvhTopParts p, uint count, uint node, inout uint at,
                      inout uint words[4], inout float3 child_lo[4],
                      inout float3 child_hi[4]) {
    words[at] = node >= count - 1u ? NX_BVH_LEAF | (node - (count - 1u))
                                   : p.links.load(node).z;
    nx_bvh_top_box(p, node, child_lo[at], child_hi[at]);
    ++at;
}

/// The 4-wide node internal node @p k is, if it is one: its grandchildren
/// (its children where they are leaves) quantized on its box's grid; and
/// from thread 0, the header.
public void nx_bvh_top_nodes(NxBvhTopBuild b, uint k) {
    const NxBvhTopParts p = nx_bvh_top_parts(b);
    uint words[4] = {NX_BVH_NONE, NX_BVH_NONE, NX_BVH_NONE, NX_BVH_NONE};
    float3 child_lo[4];
    float3 child_hi[4];
    uint count = 0u;
    uint wide = 0u;
    if (b.count == 1u) {
        if (k != 0u)
            return;
        nx_bvh_top_child(p, 1u, 0u, count, words, child_lo, child_hi);
    } else {
        const uint4 link = p.links.load(k);
        wide = link.z;
        if (wide == NX_BVH_NONE)
            return;
        for (uint side = 0u; side < 2u; ++side) {
            const uint child = side == 0u ? link.x : link.y;
            if (child >= b.count - 1u) {
                nx_bvh_top_child(p, b.count, child, count, words, child_lo,
                                 child_hi);
                continue;
            }
            const uint4 below = p.links.load(child);
            nx_bvh_top_child(p, b.count, below.x, count, words, child_lo,
                             child_hi);
            nx_bvh_top_child(p, b.count, below.y, count, words, child_lo,
                             child_hi);
        }
    }
    float3 lo = child_lo[0];
    float3 hi = child_hi[0];
    for (uint c = 1u; c < count; ++c) {
        lo = min(lo, child_lo[c]);
        hi = max(hi, child_hi[c]);
    }
    NxBvhNode node;
    node.parent = NX_BVH_NONE;
    node.reserved = 0u;
    node.children = uint4(words[0], words[1], words[2], words[3]);
    nx_bvh_quantize(child_lo, child_hi, count, lo, hi, node);
    p.nodes.store(wide, node);
    if (k != 0u)
        return;
    NxPtr<NxBvhHeader> header;
    header.value = b.block;
    NxBvhHeader h;
    h.magic = NX_BVH_MAGIC;
    h.version = NX_BVH_VERSION;
    h.node_count = b.count == 1u ? 1u : p.state.load(NX_BVH_TOP_STATE_NODES);
    h.primitive_count = b.count;
    h.level_count = 0u;
    h.flags = NX_BVH_TOP;
    h.nodes_offset = 64u;
    h.primitives_offset = 64u + b.capacity * 64u;
    h.levels_offset = 0u;
    h.bounds_offset = 0u;
    h.lo_x = lo.x;
    h.lo_y = lo.y;
    h.lo_z = lo.z;
    h.hi_x = hi.x;
    h.hi_y = hi.y;
    h.hi_z = hi.z;
    header.store(0u, h);
}
