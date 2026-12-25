
struct PC {
    uint N;
    uint K;
};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> X;
[[vk::binding(1, 0)]] StructuredBuffer<uint4> QS;
[[vk::binding(2, 0)]] StructuredBuffer<float> SC;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> Y;

float dot_q4_block(uint4 qv, uint xb) {
    float s = 0.0;
    uint words[4] = { qv.x, qv.y, qv.z, qv.w };
    [ForceUnroll]
    for (uint w = 0u; w < 4u; ++w) {
        uint word = words[w];
        float4 x0 = X[xb + w * 2u];
        float4 x1 = X[xb + w * 2u + 1u];
        float4 w0 = float4(
            float((word >>  0u) & 0xFu) - 8.0,
            float((word >>  4u) & 0xFu) - 8.0,
            float((word >>  8u) & 0xFu) - 8.0,
            float((word >> 12u) & 0xFu) - 8.0
        );
        float4 w1 = float4(
            float((word >> 16u) & 0xFu) - 8.0,
            float((word >> 20u) & 0xFu) - 8.0,
            float((word >> 24u) & 0xFu) - 8.0,
            float((word >> 28u) & 0xFu) - 8.0
        );
        s += dot(w0, x0) + dot(w1, x1);
    }
    return s;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint nb = pc.K >> 5;
    uint sg_size = WaveGetLaneCount();
    uint lane = WaveGetLaneIndex();
    uint sgs_per_wg = 256u / sg_size;
    uint sg_id = gtid.x / sg_size;
    uint row = gid.x * sgs_per_wg + sg_id;
    if (row >= pc.N) return;

    float acc = 0.0;
    for (uint b = lane; b < nb; b += sg_size) {
        uint idx = row * nb + b;
        acc = fma(SC[idx], dot_q4_block(QS[idx], b * 8u), acc);
    }
    float res = WaveActiveSum(acc);
    if (lane == 0u) Y[row] = res;
}
