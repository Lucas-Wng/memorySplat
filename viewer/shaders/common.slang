struct SplatGpu {
    float4 position_opacity;
    float4 scale_pad;
    float4 rotation_xyzw;
    float4 sh[16];
};

struct ProjectedSplat {
    float4 ndc_center_radius;
    float4 conic_opacity;
    float4 color_pad;
};

struct FrameUniforms {
    float4 view_cols[4];
    float4 proj_cols[4];
    float4 camera_pos_splat_scale;
    float4 viewport_focal;
    float4 tan_fov_opacity_sh;
    uint4 counts_pad;
};

struct SortParams {
    uint bit_shift;
    uint num_blocks;
    uint max_splats;
    uint pad;
};

struct DrawIndirectCommand {
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

float4 mul_col_major(float4 cols[4], float4 v) {
    return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z + cols[3] * v.w;
}

float3 mul_col_major_3x3(float4 cols[4], float3 v) {
    return cols[0].xyz * v.x + cols[1].xyz * v.y + cols[2].xyz * v.z;
}
