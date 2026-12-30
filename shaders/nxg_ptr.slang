// NxPtr<T>: a device address shaders read and write T through, the Slang
// half of the pair whose C++ half is nx/gfx/shaders/ptr.hpp.
module nxg_ptr;

import nxg_core;

#include "nx/gfx/shaders/core_layout.h"

public uint64_t stride_of<T>()
{
    uint64_t size = uint64_t(sizeof(T));
    uint64_t align = uint64_t(alignof(T));
    return (size + align - 1) & ~(align - 1);
}

/// A type with no matrix in it, at any depth: bit_cast then reads it as stored.
/// slangc's bit_cast transposes a matrix (2026.8), and reinterpret, which does
/// not, goes through a copy that is much of a program's code.
public interface NxPlain {}
public extension uint : NxPlain {}
public extension int : NxPlain {}
public extension float : NxPlain {}
public extension uint2 : NxPlain {}
public extension uint4 : NxPlain {}
public extension int4 : NxPlain {}
public extension float2 : NxPlain {}
public extension float4 : NxPlain {}

/// A float4x4 in memory, for an NxPlain struct; C++'s float4x4.
public struct NxFloat4x4 : NxPlain
{
    public float4 columns[4];

    public float4x4 matrix() { return transpose(float4x4(columns[0], columns[1], columns[2], columns[3])); }

    /// Row @p row, as a float4x4's subscript gives.
    public __subscript(int row) -> float4
    {
        get { return float4(columns[0][row], columns[1][row], columns[2][row], columns[3][row]); }
    }
}

public extension float4x4
{
    __implicit_conversion(100)
    public __init(NxFloat4x4 stored) { this = stored.matrix(); }
}

public float4 mul(NxFloat4x4 a, float4 b) { return mul(a.matrix(), b); }
public float4 mul(float4 a, NxFloat4x4 b) { return mul(a, b.matrix()); }
public float4x4 mul(NxFloat4x4 a, float4x4 b) { return mul(a.matrix(), b); }
public float4x4 mul(float4x4 a, NxFloat4x4 b) { return mul(a, b.matrix()); }

F load_raw<F>(uint64_t address) where optional F : NxPlain
{
    // Mali/Intel Vulkan crash pipeline compilation on an access chain that
    // yields a physical pointer-to-struct; copying as uint words never forms
    // one. Do not "simplify" back to *(F*).
    static_assert(sizeof(F) % sizeof(uint) == 0, "type must be 32-bit-addressable");
    static_assert(sizeof(F) <= NX_NULL_PAGE_BYTES, "a null read must stay inside the null page");
    static const uint word_count = sizeof(F) / sizeof(uint);
    static const uint vector_count = word_count / 4u;
    static const uint vector_words = vector_count * 4u;
    uint words[word_count];
    uint4* vectors = (uint4*)address;
    [ForceUnroll] for (uint v = 0; v < vector_count; ++v) {
        const uint4 word = nx_load_word(vectors + v);
        words[v * 4u + 0u] = word.x;
        words[v * 4u + 1u] = word.y;
        words[v * 4u + 2u] = word.z;
        words[v * 4u + 3u] = word.w;
    }
    uint* scalars = (uint*)address;
    [ForceUnroll] for (uint w = vector_words; w < word_count; ++w)
        words[w] = nx_load_word(scalars + w);
    if (F is NxPlain)
        return bit_cast<F>(words);
    return reinterpret<F>(words);
}

void store_raw<F>(uint64_t address, in F value) where optional F : NxPlain
{
    static_assert(sizeof(F) % sizeof(uint) == 0, "type must be 32-bit-addressable");
    static const uint word_count = sizeof(F) / sizeof(uint);
    static const uint vector_count = word_count / 4u;
    static const uint vector_words = vector_count * 4u;
    uint words[word_count];
    if (F is NxPlain)
        words = bit_cast<uint[word_count]>(value);
    else
        words = reinterpret<uint[word_count]>(value);
    uint4* vectors = (uint4*)address;
    [ForceUnroll] for (uint v = 0; v < vector_count; ++v) {
        const uint w = v * 4u;
        vectors[v] = uint4(words[w], words[w + 1u], words[w + 2u],
                           words[w + 3u]);
    }
    uint* scalars = (uint*)address;
    [ForceUnroll] for (uint w = vector_words; w < word_count; ++w)
        scalars[w] = words[w];
    return;
}

public struct NxPtr<T> where optional T : NxPlain
{
    public uint64_t value;

    public bool is_valid() { return value != nx_absent_address(); }

    uint64_t element_address(uint index) { return value + uint64_t(index) * stride_of<T>(); }
    uint64_t field_address(uint index, uint field_offset) { return element_address(index) + uint64_t(field_offset); }

    public T load(uint index) { return load_raw<T>(nx_readable(value, uint64_t(index) * stride_of<T>())); }
    public void store(uint index, in T newValue) { store_raw<T>(element_address(index), newValue); }

    public __subscript(uint index) -> T
    {
        get { return load(index); }
        // A store mutates external memory, not the address; nonmutating lets
        // addr[i] = x work on a read-only (push-constant) address.
        [nonmutating] set { store(index, newValue); }
    }

    public F get_field<F>(uint index, uint field_offset) where optional F : NxPlain
    {
        return load_raw<F>(nx_readable(value, uint64_t(index) * stride_of<T>() + uint64_t(field_offset)));
    }
    public void set_field<F>(uint index, uint field_offset, in F fieldValue) where optional F : NxPlain { store_raw<F>(field_address(index, field_offset), fieldValue); }
}

public NxPtr<T> operator+<T>(NxPtr<T> a, uint n)
{
    NxPtr<T> r = a;
    r.value = a.value + uint64_t(n) * stride_of<T>();
    return r;
}
public NxPtr<T> operator+<T>(uint n, NxPtr<T> a) { return a + n; }
public NxPtr<T> operator-<T>(NxPtr<T> a, uint n)
{
    NxPtr<T> r = a;
    r.value = a.value - uint64_t(n) * stride_of<T>();
    return r;
}
public bool operator==<T>(NxPtr<T> a, NxPtr<T> b) { return a.value == b.value; }
public bool operator!=<T>(NxPtr<T> a, NxPtr<T> b) { return a.value != b.value; }

// Atomics on 32-bit words, for counters and cursors the GPU claims from.
public extension NxPtr<uint>
{
    /// Adds @p value to word @p index and returns what it held before.
    public uint atomic_add(uint index, uint value)
    {
        uint* word = (uint*)element_address(index);
        uint before;
        InterlockedAdd(*word, value, before);
        return before;
    }

    /// Keeps the greater of word @p index and @p value in it, and returns
    /// what it held before.
    public uint atomic_max(uint index, uint value)
    {
        uint* word = (uint*)element_address(index);
        uint before;
        InterlockedMax(*word, value, before);
        return before;
    }

    /// Keeps the lesser of word @p index and @p value in it, and returns
    /// what it held before.
    public uint atomic_min(uint index, uint value)
    {
        uint* word = (uint*)element_address(index);
        uint before;
        InterlockedMin(*word, value, before);
        return before;
    }

    /// Stores @p value in word @p index if it holds @p compare, and returns
    /// what it held before.
    public uint atomic_compare_exchange(uint index, uint compare, uint value)
    {
        uint* word = (uint*)element_address(index);
        uint before;
        InterlockedCompareExchange(*word, compare, value, before);
        return before;
    }
}

public extension NxPtr<uint64_t>
{
    /// Keeps the greater of word @p index and @p value in it, and returns
    /// what it held before.
    public uint64_t atomic_max(uint index, uint64_t value)
    {
        uint64_t* word = (uint64_t*)element_address(index);
        uint64_t before;
        InterlockedMax(*word, value, before);
        return before;
    }
}

public extension NxPtr<int>
{
    /// Adds @p value to word @p index and returns what it held before.
    public int atomic_add(uint index, int value)
    {
        int* word = (int*)element_address(index);
        int before;
        InterlockedAdd(*word, value, before);
        return before;
    }
}
