import common;

static const uint BLOCK_SIZE = 256u;
static const uint RADIX_BINS = 16u;

[[vk::binding(0, 0)]] ConstantBuffer<SortParams> u_sort;
[[vk::binding(1, 0)]] StructuredBuffer<uint> b_keys_in;
[[vk::binding(2, 0)]] StructuredBuffer<uint> b_vals_in;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> b_keys_out;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> b_vals_out;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> b_histograms;
[[vk::binding(6, 0)]] RWStructuredBuffer<Atomic<uint>> b_counters;
[[vk::binding(7, 0)]] RWStructuredBuffer<DrawIndirectCommand> b_indirect;

groupshared Atomic<uint> s_hist[RADIX_BINS];
groupshared uint s_digit_totals[RADIX_BINS];
groupshared uint s_digit_offsets[RADIX_BINS];
groupshared uint s_digits[BLOCK_SIZE];

[shader("compute")]
[numthreads(256, 1, 1)]
void radix_histogram(uint3 wg_id : SV_GroupID, uint3 local_id : SV_GroupThreadID) {
    uint tid = local_id.x;
    uint wg = wg_id.x;
    if (wg >= u_sort.num_blocks) {
        return;
    }

    if (tid < RADIX_BINS) {
        s_hist[tid].store(0u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = b_counters[0].load();
    uint global_idx = wg * BLOCK_SIZE + tid;
    if (global_idx < count) {
        uint digit = (b_keys_in[global_idx] >> u_sort.bit_shift) & 0xFu;
        s_hist[digit].add(1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid < RADIX_BINS) {
        b_histograms[tid * u_sort.num_blocks + wg] = s_hist[tid].load();
    }
}

[shader("compute")]
[numthreads(16, 1, 1)]
void radix_prefix_sum(uint3 local_id : SV_GroupThreadID) {
    uint digit = local_id.x;
    uint num_blocks = u_sort.num_blocks;
    uint base = digit * num_blocks;

    uint running = 0u;
    for (uint b = 0u; b < num_blocks; ++b) {
        uint c = b_histograms[base + b];
        b_histograms[base + b] = running;
        running += c;
    }
    s_digit_totals[digit] = running;
    GroupMemoryBarrierWithGroupSync();

    if (digit == 0u) {
        uint global_offset = 0u;
        for (uint d = 0u; d < RADIX_BINS; ++d) {
            s_digit_offsets[d] = global_offset;
            global_offset += s_digit_totals[d];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint digit_offset = s_digit_offsets[digit];
    for (uint b = 0u; b < num_blocks; ++b) {
        b_histograms[base + b] += digit_offset;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void radix_scatter(uint3 wg_id : SV_GroupID, uint3 local_id : SV_GroupThreadID) {
    uint tid = local_id.x;
    uint wg = wg_id.x;
    if (wg >= u_sort.num_blocks) {
        return;
    }

    uint count = b_counters[0].load();
    uint global_idx = wg * BLOCK_SIZE + tid;
    bool valid = global_idx < count;

    uint key = 0u;
    uint val = 0u;
    uint digit = RADIX_BINS;
    if (valid) {
        key = b_keys_in[global_idx];
        val = b_vals_in[global_idx];
        digit = (key >> u_sort.bit_shift) & 0xFu;
    }

    s_digits[tid] = digit;
    GroupMemoryBarrierWithGroupSync();

    if (valid) {
        uint local_rank = 0u;
        for (uint j = 0u; j < tid; ++j) {
            local_rank += (s_digits[j] == digit) ? 1u : 0u;
        }
        uint dst = b_histograms[digit * u_sort.num_blocks + wg] + local_rank;
        b_keys_out[dst] = key;
        b_vals_out[dst] = val;
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void write_indirect() {
    DrawIndirectCommand cmd;
    cmd.vertex_count = 6u;
    cmd.instance_count = b_counters[0].load();
    cmd.first_vertex = 0u;
    cmd.first_instance = 0u;
    b_indirect[0] = cmd;
}
