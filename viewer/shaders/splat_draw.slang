import common;

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u_frame;
[[vk::binding(1, 0)]] StructuredBuffer<ProjectedSplat> b_projected;
[[vk::binding(2, 0)]] StructuredBuffer<uint> b_sorted_indices;

struct VertexOutput {
    float4 position : SV_Position;
    float2 offset_px : TEXCOORD0;
    float4 conic_opacity : TEXCOORD1;
    float3 color : TEXCOORD2;
};

static const float2 kQuadCorners[6] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2( 1.0,  1.0),
    float2(-1.0, -1.0),
    float2( 1.0,  1.0),
    float2(-1.0,  1.0),
};

[shader("vertex")]
VertexOutput vs_main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID) {
    uint splat_idx = b_sorted_indices[instance_id];
    ProjectedSplat proj = b_projected[splat_idx];

    float2 corner = kQuadCorners[vertex_id];
    float radius_px = proj.ndc_center_radius.z;
    float2 offset_px = corner * radius_px;
    float2 ndc_offset = float2(
        offset_px.x * 2.0 / u_frame.viewport_focal.x,
        offset_px.y * 2.0 / u_frame.viewport_focal.y);

    VertexOutput out_v;
    out_v.position = float4(proj.ndc_center_radius.xy + ndc_offset, 0.0, 1.0);
    out_v.offset_px = offset_px;
    out_v.conic_opacity = proj.conic_opacity;
    out_v.color = proj.color_pad.xyz;
    return out_v;
}

[shader("fragment")]
float4 fs_main(VertexOutput input) : SV_Target {
    float2 d = input.offset_px;
    float3 conic = input.conic_opacity.xyz;
    float opacity = input.conic_opacity.w;

    float power = -0.5 * (conic.x * d.x * d.x + conic.z * d.y * d.y) - conic.y * d.x * d.y;
    if (power > 0.0) {
        discard;
    }

    float alpha = min(0.99, opacity * exp(power));
    if (alpha < (1.0 / 255.0)) {
        discard;
    }

    return float4(input.color, alpha);
}
