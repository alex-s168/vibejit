
struct PC {
    uint R;
    uint D;
    float eps;
    float pad;
};
[[vk::push_constant]] ConstantBuffer<PC> pc;
[[vk::binding(0, 0)]] StructuredBuffer<float4> X;
[[vk::binding(1, 0)]] StructuredBuffer<float4> W;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> Y;

groupshared float s_red[16];

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    uint row = gid.x;
    uint tid = gtid.x;
    if (row >= pc.R) return;
    uint D4 = pc.D >> 2;
    uint base = row * D4;

    float acc = 0.0;
    for (uint j = tid; j < D4; j += 256u) {
        float4 v = X[base + j];
        acc += dot(v, v);
    }
    float sg_sum = WaveActiveSum(acc);
    uint lane = WaveGetLaneIndex();
    uint sg_size = WaveGetLaneCount();
    uint sg_id = tid / sg_size;
    if (lane == 0u) s_red[sg_id] = sg_sum;
    GroupMemoryBarrierWithGroupSync();

    float total = 0.0;
    uint n_sg = 256u / sg_size;
    for (uint i = 0u; i < n_sg; ++i) total += s_red[i];
    float inv_rms = rsqrt(total / float(pc.D) + pc.eps);

    for (uint j = tid; j < D4; j += 256u) {
        Y[base + j] = X[base + j] * inv_rms * W[j];
    }
}
