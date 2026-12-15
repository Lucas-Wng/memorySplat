import common;

[[vk::binding(0, 0)]] ConstantBuffer<FrameUniforms> u_frame;
[[vk::binding(1, 0)]] StructuredBuffer<SplatGpu> b_splats;
[[vk::binding(2, 0)]] RWStructuredBuffer<ProjectedSplat> b_projected;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> b_sort_keys;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> b_sort_values;
[[vk::binding(5, 0)]] RWStructuredBuffer<Atomic<uint>> b_counters;

static const float SH_C0 = 0.28209479177387814;
static const float SH_C1 = 0.4886025119029199;
static const float SH_C2_0 = 1.0925484305920792;
static const float SH_C2_1 = -1.0925484305920792;
static const float SH_C2_2 = 0.31539156525252005;
static const float SH_C2_3 = -1.0925484305920792;
static const float SH_C2_4 = 0.5462742152960396;
static const float SH_C3_0 = -0.5900435899266435;
static const float SH_C3_1 = 2.890611442640554;
static const float SH_C3_2 = -0.4570457994644658;
static const float SH_C3_3 = 0.3731763325901154;
static const float SH_C3_4 = -0.4570457994644658;
static const float SH_C3_5 = 1.445305721320277;
static const float SH_C3_6 = -0.5900435899266435;

float3 eval_sh(SplatGpu splat, float3 dir, uint max_degree) {
    float3 result = SH_C0 * splat.sh[0].xyz;

    if (max_degree >= 1) {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result
            - SH_C1 * y * splat.sh[1].xyz
            + SH_C1 * z * splat.sh[2].xyz
            - SH_C1 * x * splat.sh[3].xyz;

        if (max_degree >= 2) {
            float xx = x * x;
            float yy = y * y;
            float zz = z * z;
            float xy = x * y;
            float yz = y * z;
            float xz = x * z;
            result = result
                + SH_C2_0 * xy * splat.sh[4].xyz
                + SH_C2_1 * yz * splat.sh[5].xyz
                + SH_C2_2 * (2.0 * zz - xx - yy) * splat.sh[6].xyz
                + SH_C2_3 * xz * splat.sh[7].xyz
                + SH_C2_4 * (xx - yy) * splat.sh[8].xyz;

            if (max_degree >= 3) {
                result = result
                    + SH_C3_0 * y * (3.0 * xx - yy) * splat.sh[9].xyz
                    + SH_C3_1 * xy * z * splat.sh[10].xyz
                    + SH_C3_2 * y * (4.0 * zz - xx - yy) * splat.sh[11].xyz
                    + SH_C3_3 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * splat.sh[12].xyz
                    + SH_C3_4 * x * (4.0 * zz - xx - yy) * splat.sh[13].xyz
                    + SH_C3_5 * z * (xx - yy) * splat.sh[14].xyz
                    + SH_C3_6 * x * (xx - 3.0 * yy) * splat.sh[15].xyz;
            }
        }
    }

    return max(result + 0.5, float3(0.0, 0.0, 0.0));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void preprocess_main(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= u_frame.counts_pad.x) {
        return;
    }

    SplatGpu splat = b_splats[idx];
    float opacity = saturate(splat.position_opacity.w * u_frame.tan_fov_opacity_sh.z);
    if (opacity < (1.0 / 255.0)) {
        return;
    }

    float3 pos_world = splat.position_opacity.xyz;
    float4 pos_view = mul_col_major(u_frame.view_cols, float4(pos_world, 1.0));
    float tz = -pos_view.z;
    if (tz <= 0.1) {
        return;
    }

    float4 pos_clip = mul_col_major(u_frame.proj_cols, pos_view);
    if (pos_clip.w <= 0.0) {
        return;
    }
    float3 ndc = pos_clip.xyz / pos_clip.w;
    if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35 || ndc.z < 0.0 || ndc.z > 1.0) {
        return;
    }

    float4 q = splat.rotation_xyzw;
    float x = q.x;
    float y = q.y;
    float z = q.z;
    float w = q.w;

    float3 r0 = float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y));
    float3 r1 = float3(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x));
    float3 r2 = float3(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y));

    float3 s = splat.scale_pad.xyz * u_frame.camera_pos_splat_scale.w;
    float3 m0 = r0 * s.x;
    float3 m1 = r1 * s.y;
    float3 m2 = r2 * s.z;

    float3 v0 = mul_col_major_3x3(u_frame.view_cols, m0);
    float3 v1 = mul_col_major_3x3(u_frame.view_cols, m1);
    float3 v2 = mul_col_major_3x3(u_frame.view_cols, m2);

    float fx = u_frame.viewport_focal.z;
    float fy = u_frame.viewport_focal.w;
    float lim_x = 1.3 * u_frame.tan_fov_opacity_sh.x;
    float lim_y = 1.3 * u_frame.tan_fov_opacity_sh.y;
    float tx = clamp(pos_view.x / tz, -lim_x, lim_x) * tz;
    float ty = clamp(pos_view.y / tz, -lim_y, lim_y) * tz;

    float inv_tz = 1.0 / tz;
    float inv_tz2 = inv_tz * inv_tz;
    float3 j_row0 = float3(fx * inv_tz, 0.0, fx * tx * inv_tz2);
    float3 j_row1 = float3(0.0, fy * inv_tz, fy * ty * inv_tz2);

    float3 t0 = float3(dot(j_row0, v0), dot(j_row0, v1), dot(j_row0, v2));
    float3 t1 = float3(dot(j_row1, v0), dot(j_row1, v1), dot(j_row1, v2));

    float cov_xx = dot(t0, t0) + 0.3;
    float cov_xy = dot(t0, t1);
    float cov_yy = dot(t1, t1) + 0.3;

    float det = cov_xx * cov_yy - cov_xy * cov_xy;
    if (det <= 1e-6) {
        return;
    }

    float inv_det = 1.0 / det;
    float3 conic = float3(cov_yy * inv_det, -cov_xy * inv_det, cov_xx * inv_det);

    float mid = 0.5 * (cov_xx + cov_yy);
    float disc = sqrt(max(0.1, mid * mid - det));
    float lambda_max = mid + disc;
    float radius_px = ceil(3.0 * sqrt(lambda_max));
    if (radius_px <= 0.0 || radius_px > 4096.0) {
        return;
    }

    float3 view_dir = normalize(pos_world - u_frame.camera_pos_splat_scale.xyz);
    uint sh_degree = uint(u_frame.tan_fov_opacity_sh.w);
    float3 color = eval_sh(splat, view_dir, sh_degree);

    ProjectedSplat proj;
    proj.ndc_center_radius = float4(ndc.xy, radius_px, tz);
    proj.conic_opacity = float4(conic, opacity);
    proj.color_pad = float4(color, 0.0);
    b_projected[idx] = proj;

    uint slot = b_counters[0].add(1u);

    b_sort_keys[slot] = ~asuint(tz);
    b_sort_values[slot] = idx;
}
