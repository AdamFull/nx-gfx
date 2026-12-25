// Fills, reduces and reads a texture by slots that each show one part of it.
import nxg_texture;

struct Push {
    float4 *out;
    NxRWTexture2D<float> output;
    NxTexture2D<float> source;
    float value;
    uint at;
};

[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void fill_main(uint3 id: SV_DispatchThreadID) {
    pc.output.store(id.xy, pc.value);
}

// Writes the source's texel plus the value.
[shader("compute")]
[numthreads(1, 1, 1)]
void reduce_main(uint3 id: SV_DispatchThreadID) {
    pc.output.store(id.xy, pc.source.load(int3(id.xy * 2, 0)) + pc.value);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void read_main() {
    uint2 size = pc.source.dimensions();
    pc.out[pc.at] =
        float4(pc.source.load(int3(size - 1, 0)), size.x, size.y, 1.0);
}
