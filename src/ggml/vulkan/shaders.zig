//! `ggml_vk_load_shaders`: the walk over every pipeline the device can
//! use. Each call records a pipeline's name, layout and dispatch shape the
//! first time; only the pipeline asked for is compiled, by whichever
//! caller claims it first, with the lock dropped.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` and
//! `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan-types.h` at v1.1.1
//! (`1579b0254`). The C++ spells each family of pipelines as a macro pasting the
//! shader's variable name together (`NAMELC ## F16ACC ## _cm2_data`); the
//! port pastes the same name at comptime and looks it up in the generated
//! shader table with `@field`, so a misspelt name is a compile error rather
//! than a wrong shader.
//!
//! **The order of the calls is part of the behaviour.** A pipeline slot
//! that two calls name is claimed by the first, with that call's arguments,
//! so the walk keeps the C++'s order -- including where a table loop stands
//! in for a run of macro invocations.

const std = @import("std");
const ggml = @import("../module.zig");
const vulkan_shaders = @import("vulkan_shaders");

fn oom() noreturn {
    ggml.impl.abort("ggml_vulkan: out of memory");
}

/// A warptile: the C++'s `std::vector<uint32_t>` of spec constants.
pub const Tile = struct {
    v: [24]u32 = undefined,
    n: usize = 0,

    pub fn of(vals: anytype) Tile {
        var t: Tile = .{};
        inline for (vals) |x| {
            t.v[t.n] = x;
            t.n += 1;
        }
        return t;
    }

    pub fn slice(self: *const Tile) []const u32 {
        return self.v[0..self.n];
    }

    pub fn at(self: Tile, i: usize) u32 {
        return self.v[i];
    }

    fn push_(self: *Tile, x: u32) void {
        self.v[self.n] = x;
        self.n += 1;
    }

    fn insert(self: *Tile, at_: usize, x: u32) void {
        var i = self.n;
        while (i > at_) : (i -= 1) self.v[i] = self.v[i - 1];
        self.v[at_] = x;
        self.n += 1;
    }
};

/// Ports `ggml_vk_mul_mat_vec_max_cols` (ggml-vulkan.cpp:1740 @1579b0254):
/// the widest N the matrix-vector path takes. CM2 uses narrow tiles for
/// 5 <= N <= 32; CM1 uses them for 9 <= N <= 32.
pub fn mulMatVecMaxCols(device: *const ggml.vulkan.device.Device) u32 {
    return if (device.coopmat2 and !device.disable_narrow_mul_mat) 4 else ggml.vulkan.device.mul_mat_vec_max_cols;
}

/// Ports `ggml_vk_gated_delta_net_shmem_size` (ggml-vulkan.cpp:1744 @1579b0254):
/// the shared memory the chunked gated-delta-net shaders declare for value
/// width `v`. The C++ defaults `replay` to false.
pub fn gatedDeltaNetShmemSize(v: u32, coopmat2: bool, replay: bool) u32 {
    const C: u32 = 16;
    const LDP: u32 = ggml.vulkan.device.gdn_cm_ldp;
    const bf16_size: u32 = @sizeOf(ggml.impl.ggml_c.ggml_bf16_t);
    const gmem_mirror = !coopmat2 and v == 128;

    const qk = 4 * C * LDP * bf16_size;
    const state: u32 = if (gmem_mirror) 0 else 2 * v * LDP * bf16_size;
    const p_inv = 4 * C * C * bf16_size;
    const delta_solved: u32 = if (coopmat2) 2 * C * (v + ggml.vulkan.device.gdn_cm_pad) * bf16_size else 4 * C * v * bf16_size;
    const lower_elements: u32 = if (coopmat2) C * (C - 1) / 2 else C * C;
    const replay_partials: u32 = if (replay and !coopmat2) (128 / 16) * v else 0;
    const lower = @max(lower_elements, replay_partials) * @sizeOf(f32);
    const scan = 4 * C * @sizeOf(f32);

    return qk + state + p_inv + delta_solved + lower + scan;
}

/// Ports `GGML_VK_SSM_CM2_T`, `GGML_VK_SSM_CM2_ROWS`,
/// `GGML_VK_SSM_PREFILL_WG_SIZE`, `GGML_VK_SSM_PREFILL_LPR` and
/// `GGML_VK_SSM_PREFILL_R` (ggml-vulkan.cpp:1763, 1764, 1765, 1766, 1767 @1579b0254):
/// specialization constants of ssm_scan_cm2.comp and ssm_scan_prefill.comp.
pub const ssm_cm2_t: u32 = 32;
pub const ssm_cm2_rows: u32 = 32;
pub const ssm_prefill_wg_size: u32 = 128;
pub const ssm_prefill_lpr: u32 = 16;
pub const ssm_prefill_r: u32 = 2;

/// Ports `GGML_VK_SSM_CM2_WG_SIZE` and `GGML_VK_SSM_CM2_PAD` (ggml-vulkan.cpp:1770, 1771 @1579b0254).
/// The C++ defines them only with coopmat2 compiled in; they are plain
/// numbers, so the port always does.
pub const ssm_cm2_wg_size: u32 = 128;
pub const ssm_cm2_pad: u32 = 8;

/// Ports `ggml_vk_ssm_scan_cm2_shmem_size` (ggml-vulkan.cpp:1773 @1579b0254):
/// the shared memory ssm_scan_cm2.comp declares for `d_state`.
pub fn ssmScanCm2ShmemSize(d_state: u32) u32 {
    const T = ssm_cm2_t;
    const rows = ssm_cm2_rows;
    const pad = ssm_cm2_pad;
    const f16_size: u32 = @sizeOf(ggml.impl.ggml_c.ggml_fp16_t);

    const c_b = 2 * T * (d_state + pad) * f16_size;
    const s_ = rows * (d_state + pad) * f16_size;
    const x = 3 * T * (rows + pad) * f16_size;
    const m = T * (T + pad) * f16_size;
    const scan = 2 * T * @sizeOf(f32);

    return c_b + s_ + x + m + scan;
}

/// Ports `ggml_vk_ssm_scan_prefill_lpr` (ggml-vulkan.cpp:1790 @1579b0254):
/// lanes per row. `d_state` must be a multiple of 4 * LPR.
pub fn ssmScanPrefillLpr(d_state: u32) u32 {
    return if (d_state % (4 * ssm_prefill_lpr) == 0) ssm_prefill_lpr else ssm_prefill_lpr / 2;
}

/// Ports `ggml_vk_ssm_scan_prefill_rows` (ggml-vulkan.cpp:1794 @1579b0254).
pub fn ssmScanPrefillRows(d_state: u32) u32 {
    return ssm_prefill_wg_size / ssmScanPrefillLpr(d_state) * ssm_prefill_r;
}

/// Ports `ggml_vk_ssm_scan_prefill_tokens` (ggml-vulkan.cpp:1799 @1579b0254):
/// tokens per chunk. 16 at d_state 128 uses enough shared memory to lower
/// the occupancy on AMD.
pub fn ssmScanPrefillTokens(d_state: u32) u32 {
    return if (d_state == 96) 16 else 8;
}

/// Ports `ggml_vk_ssm_scan_prefill_shmem_size` (ggml-vulkan.cpp:1804 @1579b0254),
/// with its `static_assert`s as comptime checks.
pub fn ssmScanPrefillShmemSize(comptime d_state: u32) u32 {
    const T = comptime ssmScanPrefillTokens(d_state);
    const rows = comptime ssmScanPrefillRows(d_state);
    const wg = ssm_prefill_wg_size;
    const lpr = comptime ssmScanPrefillLpr(d_state);
    comptime {
        std.debug.assert((lpr & (lpr - 1)) == 0 and wg % lpr == 0);
        std.debug.assert(d_state % (4 * lpr) == 0);
        std.debug.assert((T * d_state / 4) % wg == 0 and rows % 4 == 0 and T * rows / 4 <= wg);
        std.debug.assert((T * ssm_prefill_r) % lpr == 0);
    }

    return 2 * T * (2 * d_state + rows + 1) * @sizeOf(f32);
}

/// Ports `ggml_vk_matmul_shmem_support` (ggml-vulkan.cpp:1817 @1579b0254):
/// whether a float matmul tile fits in shared memory.
pub fn matmulShmemSupport(device: *const ggml.vulkan.device.Device, warptile: Tile, mul_mat_id: bool, src0_type: ggml.impl.ggml_c.ggml_type) bool {
    const lut_size: u32 = switch (src0_type) {
        // Regular matmul uses the compact uint16_t IQ1 grid.
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S, ggml.impl.ggml_c.GGML_TYPE_IQ1_M => 2 * 2048,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS => 8 * 256,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XS => 8 * 512,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_S => 8 * 1024,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS => 4 * 256,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S => 4 * 512,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, ggml.impl.ggml_c.GGML_TYPE_MXFP4 => 4 * 16,
        // Same kvalues budget as MXFP4 plus ue4m3_fp32_lut[256] (types.glsl, DATA_A_NVFP4).
        ggml.impl.ggml_c.GGML_TYPE_NVFP4 => 4 * 16 + 256 * @sizeOf(f32),
        else => 0,
    };

    // Needs to be kept up to date on shader changes
    const intel_shmem_stride_pad_zero = device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.coopmat_support and
        device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS;
    const bank_conflict_offset: u32 = if (intel_shmem_stride_pad_zero) 0 else if (device.coopmat_support) 8 else 1;
    const type_size: u32 = if (device.fp16) @sizeOf(ggml.impl.ggml_c.ggml_fp16_t) else @sizeOf(f32);
    const warps = warptile.at(0) / warptile.at(10);

    const load_bufs = (warptile.at(1) + warptile.at(2)) * (warptile.at(3) + bank_conflict_offset) * type_size;
    const mmid_row_ids: u32 = if (mul_mat_id) warptile.at(2) * 2 * @sizeOf(u16) else 0;
    const coopmat_stage: u32 = if (device.coopmat_support) warptile.at(7) * warptile.at(8) * warps * @sizeOf(f32) else 0;

    const total_size = load_bufs + mmid_row_ids + coopmat_stage + lut_size;
    return total_size <= device.properties.limits.maxComputeSharedMemorySize;
}

/// Ports `ggml_vk_mmq_use_sudot` (ggml-vulkan.cpp:1877 @1579b0254): MMQ uses
/// the mixed signedness dot product (MMQ_SUDOT) when the signed one is not
/// accelerated.
pub fn mmqUseSudot(device: *const ggml.vulkan.device.Device) bool {
    return device.integer_dot_mixed and !device.integer_dot_signed;
}

/// Ports `ggml_vk_matmul_int_shmem_support` (ggml-vulkan.cpp:1881 @1579b0254):
/// the same question for the q8_1 integer-dot matmul's layout.
pub fn matmulIntShmemSupport(device: *const ggml.vulkan.device.Device, warptile: Tile, mul_mat_id: bool, src0_type: ggml.impl.ggml_c.ggml_type) bool {
    // FLOAT_TYPE in the shader is float16_t with fp16 support, otherwise float.
    const fp_size: u32 = if (device.fp16) 2 else 4;
    const fp_align = fp_size;
    const fp2_size = 2 * fp_size;
    const fp2_align: u32 = if (device.fp16) 4 else 8;

    const Member = struct { size: u32, @"align": u32 };
    const std430Size = struct {
        fn f(members: []const Member) u32 {
            var off: u32 = 0;
            var struct_align: u32 = 1;
            for (members) |mem| {
                off = (off + mem.@"align" - 1) & ~(mem.@"align" - 1);
                off += mem.size;
                struct_align = @max(struct_align, mem.@"align");
            }
            return (off + struct_align - 1) & ~(struct_align - 1);
        }
    }.f;

    const block_a_size: u32 = switch (src0_type) {
        ggml.impl.ggml_c.GGML_TYPE_Q2_0 => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q4_0 => std430Size(&.{ .{ .size = 16, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q4_1 => std430Size(&.{ .{ .size = 16, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q5_0 => std430Size(&.{ .{ .size = 16, .@"align" = 4 }, .{ .size = 4, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q5_1 => std430Size(&.{ .{ .size = 16, .@"align" = 4 }, .{ .size = 4, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q8_0 => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_MXFP4 => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        ggml.impl.ggml_c.GGML_TYPE_NVFP4 => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q2_K => std430Size(&.{ .{ .size = 8, .@"align" = 4 }, .{ .size = 2, .@"align" = 2 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q3_K, ggml.impl.ggml_c.GGML_TYPE_Q4_K => std430Size(&.{ .{ .size = 16, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_Q6_K => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } }),
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S => std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp_size, .@"align" = fp_align } }),
        else => return false,
    };

    // IQ3_S also copies its 512-entry grid into shared memory (types.glsl,
    // init_iq_shmem).
    const lut_size: u32 = if (src0_type == ggml.impl.ggml_c.GGML_TYPE_IQ3_S) 4 * 512 else 0;

    // block_b_cache: { int32_t qs[8]; FLOAT_TYPEV2 ds; }
    const block_b_size = std430Size(&.{ .{ .size = 32, .@"align" = 4 }, .{ .size = fp2_size, .@"align" = fp2_align } });

    const BM = warptile.at(1);
    const BN = warptile.at(2);
    // mul_mmq.comp: BK_STEP=1 for MUL_MAT_ID, 4 otherwise.
    const BK_STEP: u32 = if (mul_mat_id) 1 else 4;

    const buf_a_size = BM * BK_STEP * block_a_size;
    const buf_b_size = BN * BK_STEP * block_b_size;
    const mmid_row_ids: u32 = if (mul_mat_id) BN * 2 * @sizeOf(u16) else 0;

    // Signed quants declare buf_b_qsum: 2 int32_t per B block with MMQ_SUDOT, a single int32_t without
    const b_sums = src0_type == ggml.impl.ggml_c.GGML_TYPE_Q8_0 or src0_type == ggml.impl.ggml_c.GGML_TYPE_MXFP4 or src0_type == ggml.impl.ggml_c.GGML_TYPE_IQ4_XS or
        src0_type == ggml.impl.ggml_c.GGML_TYPE_IQ3_S or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q3_K or src0_type == ggml.impl.ggml_c.GGML_TYPE_Q6_K;
    const qsum_size: u32 = if (!b_sums) 0 else if (mmqUseSudot(device)) BN * BK_STEP * 2 * 4 else 4;

    const total_size = buf_a_size + buf_b_size + mmid_row_ids + lut_size + qsum_size;
    return total_size <= device.properties.limits.maxComputeSharedMemorySize;
}

/// Ports `ggml_vk_matmul_cm1_int_shmem_support` (ggml-vulkan.cpp:1951 @1579b0254):
/// the same question for the coopmat1 integer-dot matmul (`mul_mmq_cm1.comp`),
/// whose tiles stage packed q8 quants and per-block scales.
pub fn matmulCm1IntShmemSupport(device: *const ggml.vulkan.device.Device, warptile: Tile, mul_mat_id: bool, src0_type: ggml.impl.ggml_c.ggml_type) bool {
    var kscales2 = false; // two scale sets per block
    var has_dm = false; // d+m as vec2 + b-side sum
    var has_kvalues = false;
    switch (src0_type) {
        ggml.impl.ggml_c.GGML_TYPE_Q4_0, ggml.impl.ggml_c.GGML_TYPE_Q5_0, ggml.impl.ggml_c.GGML_TYPE_Q8_0 => {},
        ggml.impl.ggml_c.GGML_TYPE_Q4_1, ggml.impl.ggml_c.GGML_TYPE_Q5_1, ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_Q5_K => has_dm = true,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, ggml.impl.ggml_c.GGML_TYPE_MXFP4 => has_kvalues = true,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K, ggml.impl.ggml_c.GGML_TYPE_Q6_K => kscales2 = true,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4 => {
            kscales2 = true;
            has_kvalues = true;
        },
        else => return false,
    }

    const BM = warptile.at(1);
    const BN = warptile.at(2);

    const BK: u32 = 32;
    const BK_STEP: u32 = if (mul_mat_id) 2 else 4;
    const QPITCH = BK_STEP * (BK / 4) + 4;
    const KSCALES: u32 = if (kscales2) 2 else 1;

    var total: u32 = 0;
    total +%= BM *% QPITCH *% @sizeOf(u32); // buf_a_qs
    total +%= BN *% QPITCH *% @sizeOf(u32); // buf_b_qs
    total +%= if (has_dm)
        BM *% BK_STEP *% 2 *% @sizeOf(f32) // buf_a_dm (vec2)
    else
        BM *% BK_STEP *% KSCALES *% @sizeOf(f32); // buf_a_d
    total +%= BN *% BK_STEP *% @sizeOf(f32); // buf_b_d
    if (has_dm) {
        total +%= BN *% BK_STEP *% @sizeOf(f32); // buf_b_s
    }
    if (has_kvalues) {
        total +%= 16 * @sizeOf(i8); // cm1_kvalues[16]
    }
    if (src0_type == ggml.impl.ggml_c.GGML_TYPE_NVFP4 and !device.ocp_fp4) {
        total +%= 256 * @sizeOf(f32); // ue4m3_fp32_lut[256]
    }
    if (mul_mat_id) {
        total +%= BN *% 2 *% @sizeOf(u16); // row_ids[BN] (u16vec2)
    }

    return total <= device.properties.limits.maxComputeSharedMemorySize;
}

/// Ports `fa_block_bytes` (ggml-vulkan.cpp:1529 @1579b0254): bytes per
/// buffer block for the FaBlockBytesK/V spec constants. F32 is fed as a
/// vec4 "block" of 4 floats, everything else uses its ggml block size.
fn faBlockBytes(t: ggml.impl.ggml_c.ggml_type) u32 {
    if (t == ggml.impl.ggml_c.GGML_TYPE_F32) return 16;
    return @intCast(ggml.types.ggml_type_size(t));
}

/// Ports `get_fa_spec_constants` (ggml-vulkan.cpp:1536 @1579b0254).
pub fn faSpecConstants(state: ggml.vulkan.device.FaPipelineState) Tile {
    return Tile.of(.{
        state.workgroup_size, // 0 WorkGroupSize
        state.Br, // 1 Br
        state.Bc, // 2 Bc
        state.HSK, // 3 HSK
        state.HSV, // 4 HSV
        @as(u32, @intFromBool(!state.aligned)), // 5 Clamp
        state.D_split, // 6 D_split
        state.row_split, // 7 row_split
        state.subgroup_size, // 8 SubGroupSize
        @as(u32, @intFromBool(state.shmem_staging)), // 9 SHMEM_STAGING
        state.flags, // 10 Flags
        state.limit_occupancy_shmem, // 11 LIMIT_OCCUPANCY_SHMEM
        @as(u32, @intCast(state.k_type)), // 12 FaTypeK
        @as(u32, @intCast(state.v_type)), // 13 FaTypeV
        faBlockBytes(state.k_type), // 14 FaBlockBytesK
        faBlockBytes(state.v_type), // 15 FaBlockBytesV
        state.bias_bins, // 16 BiasBins
        state.gqa_tok, // 17 GQA_TOK
    });
}

/// Ports `ggml_vk_fa_type_needs_shmem` (ggml-vulkan.cpp:2055 @1579b0254).
fn faTypeNeedsShmem(t: ggml.impl.ggml_c.ggml_type) bool {
    return t == ggml.impl.ggml_c.GGML_TYPE_IQ4_NL;
}

/// Ports `ggml_vk_fa_scalar_uses_mmq` (ggml-vulkan.cpp:2064 @1579b0254):
/// whether scalar flash attention takes the integer-dot path.
pub fn faScalarUsesMmq(device: *const ggml.vulkan.device.Device, k_type: ggml.impl.ggml_c.ggml_type, v_type: ggml.impl.ggml_c.ggml_type) bool {
    if (comptime !ggml.vulkan.instance.glslc.integer_dot) return false;
    return device.integer_dot_product and device.integer_dot_signed and device.subgroup_clustered and
        !faTypeNeedsShmem(v_type) and
        (k_type == ggml.impl.ggml_c.GGML_TYPE_Q4_0 or k_type == ggml.impl.ggml_c.GGML_TYPE_Q4_1 or
            k_type == ggml.impl.ggml_c.GGML_TYPE_Q5_0 or k_type == ggml.impl.ggml_c.GGML_TYPE_Q5_1 or
            k_type == ggml.impl.ggml_c.GGML_TYPE_Q8_0);
}

/// One `ggml_vk_create_pipeline` call's arguments, after the name.
const Args = struct {
    spv: []const u8,
    entrypoint: [:0]const u8 = "main",
    parameter_count: u32,
    push_constant_size: u32,
    wg_denoms: [3]u32,
    spec: []const u32,
    @"align": u32 = 1,
    disable_robustness: bool = false,
    require_full_subgroups: bool = false,
    required_subgroup_size: u32 = 0,
};

/// The state of one walk: what `ggml_vk_load_shaders` keeps in locals.
const Walk = struct {
    device: *ggml.vulkan.device.Device,
    requested: ?*ggml.vulkan.pipeline.Pipeline,
    wait_pipeline: ?*ggml.vulkan.pipeline.Pipeline = null,
    claimed: ?struct { pipeline: *ggml.vulkan.pipeline.Pipeline, args: ggml.vulkan.pipeline.CompileArgs } = null,

    /// The `ggml_vk_create_pipeline` lambda (ggml-vulkan.cpp:2415 @1579b0254):
    /// records the pipeline's description on first sight, and claims it for
    /// compilation if it is the one requested and nobody has yet.
    fn create(w: *Walk, base: *?*ggml.vulkan.pipeline.Pipeline, name: []const u8, a: Args) void {
        const device = w.device;
        var required_subgroup_size = a.required_subgroup_size;
        if (!a.require_full_subgroups and required_subgroup_size == 0) {
            required_subgroup_size = ggml.vulkan.instance.getSubgroupSize(name, device.architecture);
        }

        const num_pipelines: usize = if (comptime @hasDecl(ggml.vulkan.common.vulkan_c, "VK_EXT_shader_64bit_indexing")) (if (device.shader_64b_indexing) 2 else 1) else 1;
        var ptr = base;
        for (0..num_pipelines) |i| {
            if (ptr.* == null) ptr.* = ggml.vulkan.pipeline.Pipeline.create();
            const pipeline = ptr.*.?;
            defer ptr = &pipeline.next;
            if (!pipeline.initialized) {
                pipeline.name = std.heap.c_allocator.dupeSentinel(u8, name, 0) catch oom();
                pipeline.parameter_count = a.parameter_count;
                pipeline.push_constant_size = a.push_constant_size;
                pipeline.wg_denoms = a.wg_denoms;
                pipeline.@"align" = a.@"align";
                pipeline.initialized = true;
                pipeline.is_64b_indexing = i == 1;
            }

            // We only care about the pipeline this call asked for; the rest
            // are handled by their own request_descriptor_sets calls.
            if (pipeline != w.requested) continue;
            if (pipeline.compiled.load(.seq_cst)) continue;

            w.wait_pipeline = pipeline;
            if (!pipeline.compile_pending) {
                pipeline.compile_pending = true;
                w.claimed = .{ .pipeline = pipeline, .args = .{
                    .spv = a.spv,
                    .entrypoint = a.entrypoint,
                    .parameter_count = a.parameter_count,
                    .wg_denoms = a.wg_denoms,
                    .specialization_constants = std.heap.c_allocator.dupe(u32, a.spec) catch oom(),
                    .disable_robustness = a.disable_robustness,
                    .require_full_subgroups = a.require_full_subgroups,
                    .required_subgroup_size = required_subgroup_size,
                } };
            }
        }
    }

    /// The `ggml_vk_create_pipeline2` lambda, for names built at run time.
    fn createFmt(w: *Walk, base: *?*ggml.vulkan.pipeline.Pipeline, comptime fmt: []const u8, fargs: anytype, a: Args) void {
        var buf: [128]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, fmt, fargs) catch unreachable;
        w.create(base, name, a);
    }
};

/// The per-walk tile tables: the `l_`/`m_`/`s_` warptiles, workgroup
/// denominators and alignments the matmul macros paste names from.
const Tiles = struct {
    l_warptile: Tile = .{},
    m_warptile: Tile = .{},
    s_warptile: Tile = .{},
    l_warptile_id: Tile = .{},
    m_warptile_id: Tile = .{},
    s_warptile_id: Tile = .{},
    l_warptile_mmq: Tile = .{},
    m_warptile_mmq: Tile = .{},
    s_warptile_mmq: Tile = .{},
    l_warptile_mmq_int: Tile = .{},
    m_warptile_mmq_int: Tile = .{},
    s_warptile_mmq_int: Tile = .{},
    l_warptile_mmq_cm1_int: Tile = .{},
    m_warptile_mmq_cm1_int: Tile = .{},
    s_warptile_mmq_cm1_int: Tile = .{},
    l_warptile_mmq_cm1_int_k: Tile = .{},
    m_warptile_mmq_cm1_int_k: Tile = .{},
    s_warptile_mmq_cm1_int_k: Tile = .{},
    l_warptile_mmq_int_k: Tile = .{},
    m_warptile_mmq_int_k: Tile = .{},
    s_warptile_mmq_int_k: Tile = .{},
    l_warptile_mmq_k: Tile = .{},
    m_warptile_mmq_k: Tile = .{},
    s_warptile_mmq_k: Tile = .{},
    l_warptile_mmqid: Tile = .{},
    m_warptile_mmqid: Tile = .{},
    s_warptile_mmqid: Tile = .{},
    l_warptile_mmqid_int: Tile = .{},
    m_warptile_mmqid_int: Tile = .{},
    s_warptile_mmqid_int: Tile = .{},
    l_warptile_mmqid_int_k: Tile = .{},
    m_warptile_mmqid_int_k: Tile = .{},
    s_warptile_mmqid_int_k: Tile = .{},
    l_wg_denoms: [3]u32 = undefined,
    m_wg_denoms: [3]u32 = undefined,
    s_wg_denoms: [3]u32 = undefined,
    l_mmq_wg_denoms: [3]u32 = undefined,
    m_mmq_wg_denoms: [3]u32 = undefined,
    s_mmq_wg_denoms: [3]u32 = undefined,
    l_mmq_wg_denoms_k: [3]u32 = undefined,
    m_mmq_wg_denoms_k: [3]u32 = undefined,
    s_mmq_wg_denoms_k: [3]u32 = undefined,
    l_mmq_cm1_wg_denoms_k: [3]u32 = undefined,
    m_mmq_cm1_wg_denoms_k: [3]u32 = undefined,
    s_mmq_cm1_wg_denoms_k: [3]u32 = undefined,
    l_mmqid_wg_denoms: [3]u32 = undefined,
    m_mmqid_wg_denoms: [3]u32 = undefined,
    s_mmqid_wg_denoms: [3]u32 = undefined,
    l_align: u32 = 0,
    m_align: u32 = 0,
    s_align: u32 = 0,
};

/// Ports `WARP_SIZE_IDX` (ggml-vulkan.cpp:2162 @1579b0254): where a
/// warptile holds WARP, the required subgroup size.
const warp_size_idx = 10;

/// `ggml_vk_mul_mm_spec` (ggml-vulkan.cpp:2633 @1579b0254): the matmul spec
/// constants with ALIGNED, and the Intel Windows shared-memory switches.
fn mulMmSpec(device: *const ggml.vulkan.device.Device, spec_in: Tile, aligned: bool) Tile {
    var spec = spec_in;
    spec.push_(@intFromBool(aligned)); // constantID=11: ALIGNED
    if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.coopmat_support and
        device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS)
    {
        spec.push_(0); // constantID=12: SHMEM_STRIDE_PAD = 0
        spec.push_(1); // constantID=13: APPLY_SLM_A_RESHAPE = true
    }
    return spec;
}

/// `ggml_vk_mul_mm_spec_quant` (ggml-vulkan.cpp:2643 @1579b0254): as
/// `mulMmSpec`, with the A type the unified quant shader decodes.
fn mulMmSpecQuant(device: *const ggml.vulkan.device.Device, spec_in: Tile, aligned: bool, ty: ggml.impl.ggml_c.ggml_type) Tile {
    var spec = spec_in;
    spec.push_(@intFromBool(aligned)); // constantID=11: ALIGNED
    spec.push_(@intCast(ty)); // constantID=12: MmTypeA
    if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.coopmat_support and
        device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS)
    {
        spec.push_(0); // constantID=13: SHMEM_STRIDE_PAD = 0
        spec.push_(1); // constantID=14: APPLY_SLM_A_RESHAPE = true
    }
    return spec;
}

/// `ggml_vk_mul_mm_cm2_spec` (ggml-vulkan.cpp:2821 @1579b0254): ALIGNED and
/// the subgroup size, then for the unified quant shader the A type and its
/// block size.
fn mulMmCm2Spec(device: *const ggml.vulkan.device.Device, spec_in: Tile, aligned: bool, ty: ?ggml.impl.ggml_c.ggml_type) Tile {
    var spec = spec_in;
    spec.push_(@intFromBool(aligned)); // ALIGNED
    spec.push_(device.subgroup_size); // subgroup_size
    if (ty) |t| {
        spec.push_(@intCast(t)); // MmTypeA
        spec.push_(@intCast(ggml.types.ggml_type_size(t))); // MmABlockBytes
    }
    return spec;
}

/// The C++'s `spec_fn_t`: which of the spec-constant lambdas a family uses.
const SpecFn = union(enum) {
    mm,
    mm_quant: ggml.impl.ggml_c.ggml_type,
    cm2,
    cm2_quant: ggml.impl.ggml_c.ggml_type,
    identity,
    /// `sg_create_mmq`'s: the warptile, then constant_id 11, MMQ_SUDOT.
    mmq,

    fn apply(self: SpecFn, device: *const ggml.vulkan.device.Device, wt: Tile, aligned: bool) Tile {
        return switch (self) {
            .mm => mulMmSpec(device, wt, aligned),
            .mm_quant => |t| mulMmSpecQuant(device, wt, aligned, t),
            .cm2 => mulMmCm2Spec(device, wt, aligned, null),
            .cm2_quant => |t| mulMmCm2Spec(device, wt, aligned, t),
            .identity => wt,
            .mmq => blk: {
                var spec = wt;
                spec.push_(@intFromBool(mmqUseSudot(device)));
                break :blk spec;
            },
        };
    }
};

/// Ports `vk_tile_config` (ggml-vulkan-types.h:305 @1579b0254).
const TileConfig = struct {
    warptile: Tile,
    wg_denoms: [3]u32,
    @"align": u32,
    narrow_n_max: u32 = 0,
};

/// A `std::vector<vk_tile_config>`: the three sizes, smallest first, then at
/// most two narrow-N tiles.
const TileConfigs = struct {
    v: [5]TileConfig = undefined,
    n: usize = 0,

    fn slice(self: *const TileConfigs) []const TileConfig {
        return self.v[0..self.n];
    }

    fn push(self: *TileConfigs, tc: TileConfig) void {
        self.v[self.n] = tc;
        self.n += 1;
    }
};

/// `{{s_WARPTILE, s_WG, s_align}, {m_...}, {l_...}}`.
fn tcOf(t: *const Tiles, comptime warptile: []const u8, comptime wg: []const u8) TileConfigs {
    return .{ .n = 3, .v = .{
        .{ .warptile = @field(t, "s_" ++ warptile), .wg_denoms = @field(t, "s_" ++ wg), .@"align" = t.s_align },
        .{ .warptile = @field(t, "m_" ++ warptile), .wg_denoms = @field(t, "m_" ++ wg), .@"align" = t.m_align },
        .{ .warptile = @field(t, "l_" ++ warptile), .wg_denoms = @field(t, "l_" ++ wg), .@"align" = t.l_align },
        undefined,
        undefined,
    } };
}

/// The `filter_tc` lambda (ggml-vulkan.cpp:2750 @1579b0254): the configs
/// whose size the device enables for `ty`, and every narrow-N tile.
fn filterTc(device: *const ggml.vulkan.device.Device, configs: TileConfigs, ty: ggml.impl.ggml_c.ggml_type, is_id: bool, is_int: bool) TileConfigs {
    const i: usize = @intCast(ty);
    var enabled: [3]bool = undefined;
    if (is_int) {
        enabled[0] = if (is_id) device.mul_mat_id_s_int[i] else device.mul_mat_s_int[i];
        enabled[1] = if (is_id) device.mul_mat_id_m_int[i] else device.mul_mat_m_int[i];
        enabled[2] = if (is_id) device.mul_mat_id_l_int[i] else device.mul_mat_l_int[i];
    } else {
        enabled[0] = if (is_id) device.mul_mat_id_s[i] else device.mul_mat_s[i];
        enabled[1] = if (is_id) device.mul_mat_id_m[i] else device.mul_mat_m[i];
        enabled[2] = if (is_id) device.mul_mat_id_l[i] else device.mul_mat_l[i];
    }
    var result: TileConfigs = .{};
    for (configs.slice(), 0..) |cfg, k| {
        if (cfg.narrow_n_max != 0 or (k < 3 and enabled[k])) result.push(cfg);
    }
    return result;
}

const mul_mat_id_param_count = 5;
const stream_k_spec_id = 15;

/// `create_mm_pipelines`'s trailing defaulted arguments.
const MmOpts = struct {
    disable_robustness: bool = false,
    require_full_subgroups: bool = false,
    required_subgroup_size: u32 = 0,
    create_aligned: bool = true,
    pin_subgroup_to_warp: bool = false,
};

/// The `create_mm_pipelines` lambda (ggml-vulkan.cpp:2680 @1579b0254): one
/// pair per tile config under `key`, created on the first walk and walked
/// again on every later one. Pipelines are named `<shader>_<i>` and
/// `<shader>_aligned_<i>`; a Stream-K key has only the aligned pipeline,
/// named `<shader>_stream_k_<i>`, which its unaligned slot aliases.
fn createMmPipelines(w: *Walk, mm_key: ggml.vulkan.pipeline.MatmulPipelineKey, tile_configs: TileConfigs, shader_name: []const u8, spv: []const u8, push_constant_size: u32, param_count_in: u32, spec_fn: SpecFn, o: MmOpts) void {
    const device = w.device;
    ggml.impl.assert(!mm_key.stream_k or (!mm_key.mul_mat_id and param_count_in == 3 and push_constant_size == @sizeOf(ggml.vulkan.push.MatMat) and o.create_aligned), "!key.stream_k || (!key.mul_mat_id && param_count == 3 && push_constant_size == sizeof(vk_mat_mat_push_constants) && create_aligned)");
    var param_count = param_count_in;
    // Non-ID matmul shaders declare the Stream-K scratch binding in all specializations.
    if (!mm_key.mul_mat_id) param_count += 1;
    const vec = ggml.vulkan.device.matmulPipelines(device, mm_key);
    const first_call = vec.items.len == 0;
    for (tile_configs.slice(), 0..) |tc, i| {
        if (tc.narrow_n_max != 0 and (mm_key.mul_mat_id or device.disable_narrow_mul_mat)) continue;

        // Intel coopmat1 pins the required subgroup size to each warptile's WARP element.
        const pin_sg = o.pin_subgroup_to_warp or (!device.coopmat2 and tc.narrow_n_max != 0);
        const rsgs = if (pin_sg) tc.warptile.at(warp_size_idx) else o.required_subgroup_size;
        const rfs = o.require_full_subgroups or pin_sg;

        if (first_call) {
            var pair: ggml.vulkan.pipeline.MatmulPipelinePair = .{ .@"align" = tc.@"align", .narrow_n_max = tc.narrow_n_max };
            if (!mm_key.stream_k) pair.unaligned = ggml.vulkan.pipeline.Pipeline.create();
            if (o.create_aligned) pair.aligned = ggml.vulkan.pipeline.Pipeline.create();
            // Tile selection reads unaligned even when selecting an aligned pipeline.
            if (mm_key.stream_k) pair.unaligned = pair.aligned;
            vec.append(std.heap.c_allocator, pair) catch oom();
        }

        const pair = &vec.items[i];
        if (!mm_key.stream_k) {
            const spec = spec_fn.apply(device, tc.warptile, false);
            w.createFmt(&pair.unaligned, "{s}_{d}", .{ shader_name, i }, .{
                .spv = spv,
                .parameter_count = param_count,
                .push_constant_size = push_constant_size,
                .wg_denoms = tc.wg_denoms,
                .spec = spec.slice(),
                .@"align" = 1,
                .disable_robustness = o.disable_robustness,
                .require_full_subgroups = rfs,
                .required_subgroup_size = rsgs,
            });
        }

        if (pair.aligned != null) {
            var spec_a = spec_fn.apply(device, tc.warptile, true);
            if (mm_key.stream_k) {
                while (spec_a.n <= stream_k_spec_id) spec_a.push_(0);
                spec_a.v[stream_k_spec_id] = 1;
            }
            w.createFmt(&pair.aligned, "{s}{s}{d}", .{ shader_name, if (mm_key.stream_k) "_stream_k_" else "_aligned_", i }, .{
                .spv = spv,
                .parameter_count = param_count,
                .push_constant_size = push_constant_size,
                .wg_denoms = tc.wg_denoms,
                .spec = spec_a.slice(),
                .@"align" = tc.@"align",
                .disable_robustness = o.disable_robustness,
                .require_full_subgroups = rfs,
                .required_subgroup_size = rsgs,
            });
        }
    }
}

/// Ports `non_lut_quant_types` (ggml-vulkan.cpp:2654 @1579b0254): the types
/// the unified quant matmul shader decodes, selected by `MmTypeA`.
const non_lut_quant_types = [_]ggml.impl.ggml_c.ggml_type{
    ggml.impl.ggml_c.GGML_TYPE_Q1_0, ggml.impl.ggml_c.GGML_TYPE_Q2_0, ggml.impl.ggml_c.GGML_TYPE_Q4_0, ggml.impl.ggml_c.GGML_TYPE_Q4_1, ggml.impl.ggml_c.GGML_TYPE_Q5_0, ggml.impl.ggml_c.GGML_TYPE_Q5_1,  ggml.impl.ggml_c.GGML_TYPE_Q8_0,
    ggml.impl.ggml_c.GGML_TYPE_Q2_K, ggml.impl.ggml_c.GGML_TYPE_Q3_K, ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_Q6_K, ggml.impl.ggml_c.GGML_TYPE_TQ1_0, ggml.impl.ggml_c.GGML_TYPE_TQ2_0,
};

/// A type and its shader-name fragment.
const MmRow = struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8 };

/// Ports `FOR_EACH_LUT_TYPE_NONFP4` (ggml-vulkan.cpp:2659 @1579b0254): the
/// lookup-table types, each with its own shader.
const lut_nonfp4_rows = [_]MmRow{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_S, .frag = "iq1_s" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_M, .frag = "iq1_m" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS, .frag = "iq2_xxs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XS, .frag = "iq2_xs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_S, .frag = "iq2_s" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS, .frag = "iq3_xxs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_S, .frag = "iq3_s" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, .frag = "iq4_nl" },
};

/// Ports `FOR_EACH_LUT_FP4_TYPE` (ggml-vulkan.cpp:2669 @1579b0254): the fp4
/// lookup-table types, which have an `_ocp` variant on coopmat paths.
const lut_fp4_rows = [_]MmRow{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_NVFP4, .frag = "nvfp4" },
};

/// The F8_E4M3 matmuls, spelled out after the LUT rows in each walk with
/// the same shape as one of them.
const f8_e4m3_rows = [_]MmRow{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, .frag = "f8_e4m3" },
};

/// `FOR_EACH_LUT_TYPE`: both lists.
const lut_rows = lut_nonfp4_rows ++ lut_fp4_rows;

/// The integer-dot (q8_1) matmul rows, and whether each takes the K-quant
/// tiles.
const mmq_rows = [_]struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8, k: bool = false }{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_0, .frag = "q2_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_K, .frag = "q2_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q3_K, .frag = "q3_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_K, .frag = "q4_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_K, .frag = "q5_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q6_K, .frag = "q6_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_S, .frag = "iq3_s", .k = true },
};

fn ocp(device: *const ggml.vulkan.device.Device) bool {
    return ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3 and device.ocp_fp4;
}

/// Ports `ggml_vk_amd_large_tile_supported` (ggml-vulkan.cpp:2080 @1579b0254):
/// AMD proprietary drivers before 2.0.416 (Adrenalin 26.10.1) run the large
/// coopmat matmul tile much slower than the medium one.
pub fn amdLargeTileSupported(device: *const ggml.vulkan.device.Device) bool {
    if (device.driver_id != ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_AMD_PROPRIETARY) return true;
    // AMD encodes driverVersion as major [31:22], build [21:0], not VK_MAKE_API_VERSION.
    const major = device.properties.driverVersion >> 22;
    const build = device.properties.driverVersion & 0x3fffff;
    return major > 2 or (major == 2 and build >= 416);
}

/// Ports `ggml_vk_conv_halo_cm1` (ggml-vulkan.cpp:2091 @1579b0254): the halo
/// convolution uses KHR cooperative matrices, on coopmat2 devices too (the
/// coopmat2 shader measured slower overall).
pub fn convHaloCm1(device: *const ggml.vulkan.device.Device) bool {
    if (!ggml.vulkan.instance.glslc.coopmat) return false;
    return device.coopmat_support and device.coopmat_support_16x16x16_f16acc and
        device.subgroup_size_control and (device.subgroup_size == 32 or device.subgroup_size == 64);
}

/// Ports `ggml_vk_conv_halo_cm1_tile` (ggml-vulkan.cpp:2107 @1579b0254):
/// splits the coopmat1 halo accumulator (`bs_k` channels x `nt` columns)
/// between the subgroups as a grid, giving each a `wm` x `wn` tile of whole
/// 16 x `fn` fragments. Keeps as many subgroups busy as possible; among such
/// grids it picks the one with the least data loaded per subgroup and tap
/// (wm / 16 fragments from the filter plus wn / fn from the box), which is
/// the squarest tile. Leaves `wm`/`wn` untouched when no grid divides.
pub fn convHaloCm1Tile(bs_k: u32, nt: u32, fn_: u32, subgroups: u32, wm: *u32, wn: *u32) void {
    const frag_rows = bs_k / 16;
    const frag_cols = nt / fn_;
    var best_busy: u32 = 0;
    var best_loads: u32 = 0;
    var row_splits: u32 = 1;
    while (row_splits <= frag_rows) : (row_splits += 1) {
        if (frag_rows % row_splits != 0 or row_splits > subgroups) continue;
        var col_splits = @min(subgroups / row_splits, frag_cols);
        while (frag_cols % col_splits != 0) col_splits -= 1;
        const busy = row_splits * col_splits;
        // in units of 8 x 16 halves
        const loads = 2 * frag_rows / row_splits + (frag_cols / col_splits) * fn_ / 8;
        if (busy > best_busy or (busy == best_busy and loads < best_loads)) {
            best_busy = busy;
            best_loads = loads;
            wm.* = bs_k / row_splits;
            wn.* = nt / col_splits;
        }
    }
}

/// Ports `ggml_vk_load_shaders` (ggml-vulkan.cpp:2131 @1579b0254).
///
/// Parameters:
/// - `device`: the device whose pipeline slots are walked.
/// - `requested`: the pipeline to compile, or null to only describe them.
pub fn loadShaders(device: *ggml.vulkan.device.Device, requested: ?*ggml.vulkan.pipeline.Pipeline) void {
    // some shaders have a minimum subgroup size
    const subgroup_size_8 = @max(device.subgroup_size, 8);
    const subgroup_size_16 = @max(device.subgroup_size, 16);
    const subgroup_size_32 = @max(device.subgroup_size, 32);

    // clamp WARP for l_/m_ warptiles so WM <= BM (breaks on subgroupSize > 64)
    const mm_warp_8 = @min(subgroup_size_8, 64);
    const mm_warp_16 = @min(subgroup_size_16, 64);

    const mul_mat_subgroup_size = if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control) device.subgroup_min_size else device.subgroup_size;
    const mul_mat_subgroup_size_8 = @max(mul_mat_subgroup_size, 8);
    const mul_mat_subgroup_size_16 = @max(mul_mat_subgroup_size, 16);
    const mul_mat_subgroup_size_32 = @max(mul_mat_subgroup_size, 32);
    const mul_mat_mm_warp_8 = @min(mul_mat_subgroup_size_8, 64);
    const mul_mat_mm_warp_16 = @min(mul_mat_subgroup_size_16, 64);

    // small warptiles split BM=32 between BLOCK_SIZE/WARP subgroups, so each subgroup needs its own warp tile
    const s_warptile_wm_8 = 32 * subgroup_size_8 / subgroup_size_32;
    const mul_mat_s_warptile_wm_8 = 32 * mul_mat_subgroup_size_8 / mul_mat_subgroup_size_32;
    const mul_mat_s_warptile_wm_16 = 32 * mul_mat_subgroup_size_16 / mul_mat_subgroup_size_32;

    const subgroup_min_size_16 = (!device.subgroup_size_control and device.subgroup_size >= 16) or
        (device.subgroup_size_control and device.subgroup_max_size >= 16);

    // RDNA3.5 preferred wave32 here
    const cm1_use_wave32 = device.vendor_id == ggml.vulkan.common.vendor_id.amd and
        device.subgroup_size_control and
        device.subgroup_min_size <= 32 and device.subgroup_max_size >= 32;
    const cm1_sg: u32 = if (cm1_use_wave32) 32 else device.subgroup_size;

    var t: Tiles = .{};
    var w: Walk = .{ .device = device, .requested = requested };

    // The rest of the walk reads and writes shared device state, so hold
    // the lock until we're done deciding what to compile.
    device.compile_mutex.lock();

    if (device.coopmat2) {
        // spec constants and tile sizes for non-quant matmul/matmul_id
        t.l_warptile = .of(.{ 256, 128, 256, 64, 1 });
        t.m_warptile = .of(.{ 256, 128, 128, 64, 0 });
        t.s_warptile = .of(.{ 128, 64, 64, 64, 0 });
        t.l_wg_denoms = .{ 128, 256, 1 };
        t.m_wg_denoms = .{ 128, 128, 1 };
        t.s_wg_denoms = .{ 64, 64, 1 };

        // spec constants and tile sizes for quant matmul (non-Qi_K)
        t.l_warptile_mmq = .of(.{ 256, 128, 256, 64, 1 });
        t.m_warptile_mmq = .of(.{ 256, 128, 128, 64, 1 });
        t.s_warptile_mmq = .of(.{ 256, 32, 64, 128, 0 });
        t.l_mmq_wg_denoms = .{ 128, 256, 1 };
        t.m_mmq_wg_denoms = .{ 128, 128, 1 };
        t.s_mmq_wg_denoms = .{ 32, 64, 1 };

        // spec constants and tile sizes for quant matmul (Qi_K)
        t.l_warptile_mmq_k = .of(.{ 256, 128, 256, 64, 1 });
        t.m_warptile_mmq_k = .of(.{ 256, 128, 128, 64, 1 });
        t.s_warptile_mmq_k = .of(.{ 256, 32, 64, 128, 0 });
        t.l_mmq_wg_denoms_k = .{ 128, 256, 1 };
        t.m_mmq_wg_denoms_k = .{ 128, 128, 1 };
        t.s_mmq_wg_denoms_k = .{ 32, 64, 1 };

        // spec constants and tile sizes for quant matmul_id
        const mmqid_bk: u32 = if (device.coopmat2_decode_vector) 64 else 32;
        t.l_warptile_mmqid = .of(.{ 256, 128, 128, mmqid_bk, 1 });
        t.m_warptile_mmqid = .of(.{ 256, 128, 64, mmqid_bk, 0 });
        t.s_warptile_mmqid = .of(.{ 256, 128, 64, mmqid_bk, 0 });
        t.l_mmqid_wg_denoms = .{ 128, 128, 1 };
        t.m_mmqid_wg_denoms = .{ 128, 64, 1 };
        t.s_mmqid_wg_denoms = .{ 128, 64, 1 };

        t.l_align = 128;
        t.m_align = 64;
        t.s_align = 32;
    } else {
        // Matrix cores require different warp group sizes
        const cm = device.coopmat_support;
        const tm_l: u32 = if (cm) device.coopmat_m else 4;
        const tm_m: u32 = if (cm) device.coopmat_m else 4;
        const tm_s: u32 = if (cm) device.coopmat_m else 2;
        const tn_l: u32 = if (cm) device.coopmat_n else 4;
        const tn_m: u32 = if (cm) device.coopmat_n else 2;
        const tn_s: u32 = if (cm) device.coopmat_n else 2;
        const tk_l: u32 = if (cm) device.coopmat_k else 1;
        const tk_m: u32 = if (cm) device.coopmat_k else 1;
        const tk_s: u32 = if (cm) device.coopmat_k else 1;

        const itm = device.coopmat_int_m;
        const itn = device.coopmat_int_n;
        const itk = device.coopmat_int_k;

        t.l_warptile = .of(.{ 128, 128, 128, 16, mm_warp_8 * 2, 64, 2, tm_l, tn_l, tk_l, mm_warp_8 });
        t.m_warptile = .of(.{ 128, 64, 64, 16, mm_warp_8, 32, 2, tm_m, tn_m, tk_m, mm_warp_8 });
        t.s_warptile = .of(.{ subgroup_size_32, 32, 32, 16, s_warptile_wm_8, 32, 2, tm_s, tn_s, tk_s, subgroup_size_8 });

        t.l_warptile_mmq = .of(.{ 128, 128, 128, 32, mm_warp_8 * 2, 64, 2, tm_l, tn_l, tk_l, mm_warp_8 });
        t.m_warptile_mmq = .of(.{ 128, 64, 64, 32, mm_warp_8, 32, 2, tm_m, tn_m, tk_m, mm_warp_8 });
        t.s_warptile_mmq = .of(.{ subgroup_size_32, 32, 32, 32, s_warptile_wm_8, 32, 2, tm_s, tn_s, tk_s, subgroup_size_8 });

        // Integer MMQ has a smaller shared memory profile, but heavier register use
        t.l_warptile_mmq_int = .of(.{ 128, 128, 128, 32, mm_warp_8 * 2, 64, 2, 4, 4, 1, mm_warp_8 });
        t.m_warptile_mmq_int = .of(.{ 128, 64, 64, 32, mm_warp_8, 32, 2, 2, 2, 1, mm_warp_8 });
        t.s_warptile_mmq_int = .of(.{ subgroup_size_32, 32, 32, 32, s_warptile_wm_8, 32, 2, 2, 1, 1, subgroup_size_8 });

        const cm1_bs = struct {
            fn f(sg: u32, bm: u32, bn: u32) u32 {
                return sg * (bm / @min(sg, bm)) * (bn / 32);
            }
        }.f;
        // The architecture rides in the warptile's last slot, the cm1 shader's
        // DEVICE_ARCH (constant_id 11).
        const arch: u32 = @backingInt(device.architecture);

        t.l_warptile_mmq_cm1_int = .of(.{ cm1_bs(cm1_sg, 128, 128), 128, 128, 32, @min(cm1_sg, 128), 32, 2, itm, itn, itk, cm1_sg, arch });
        t.m_warptile_mmq_cm1_int = .of(.{ cm1_bs(cm1_sg, 64, 64), 64, 64, 32, @min(cm1_sg, 64), 32, 2, itm, itn, itk, cm1_sg, arch });
        t.s_warptile_mmq_cm1_int = .of(.{ cm1_bs(cm1_sg, 32, 32), 32, 32, 32, @min(cm1_sg, 32), 32, 2, itm, itn, itk, cm1_sg, arch });

        t.l_warptile_mmq_cm1_int_k = .of(.{ cm1_bs(cm1_sg, 64, 128), 64, 128, 32, @min(cm1_sg, 64), 32, 2, itm, itn, itk, cm1_sg, arch });
        t.m_warptile_mmq_cm1_int_k = .of(.{ cm1_bs(cm1_sg, 64, 64), 64, 64, 32, @min(cm1_sg, 64), 32, 2, itm, itn, itk, cm1_sg, arch });
        t.s_warptile_mmq_cm1_int_k = .of(.{ cm1_bs(cm1_sg, 32, 32), 32, 32, 32, @min(cm1_sg, 32), 32, 2, itm, itn, itk, cm1_sg, arch });

        t.l_mmq_cm1_wg_denoms_k = .{ t.l_warptile_mmq_cm1_int_k.at(1), t.l_warptile_mmq_cm1_int_k.at(2), 1 };
        t.m_mmq_cm1_wg_denoms_k = .{ t.m_warptile_mmq_cm1_int_k.at(1), t.m_warptile_mmq_cm1_int_k.at(2), 1 };
        t.s_mmq_cm1_wg_denoms_k = .{ t.s_warptile_mmq_cm1_int_k.at(1), t.s_warptile_mmq_cm1_int_k.at(2), 1 };

        // K-quants use even more registers, mitigate by setting WMITER to 1
        t.l_warptile_mmq_int_k = .of(.{ 128, 128, 128, 32, mm_warp_8 * 2, 64, 1, 4, 4, 1, mm_warp_8 });
        t.m_warptile_mmq_int_k = .of(.{ 128, 64, 64, 32, mm_warp_8, 32, 1, 2, 2, 1, mm_warp_8 });
        t.s_warptile_mmq_int_k = .of(.{ subgroup_size_32, 32, 32, 32, s_warptile_wm_8, 32, 1, 2, 1, 1, subgroup_size_8 });

        t.l_warptile_id = .of(.{ 128, 128, 128, 16, mul_mat_mm_warp_16 * 2, 64, 2, tm_l, tn_l, tk_l, mul_mat_mm_warp_16 });
        t.m_warptile_id = .of(.{ 128, 64, 64, 16, mul_mat_mm_warp_16, 32, 2, tm_m, tn_m, tk_m, mul_mat_mm_warp_16 });
        t.s_warptile_id = .of(.{ mul_mat_subgroup_size_16, 32, 32, 16, 32, 32, 2, tm_s, tn_s, tk_s, mul_mat_subgroup_size_16 });

        t.l_warptile_mmqid = .of(.{ 128, 128, 128, 32, mul_mat_mm_warp_8 * 2, 64, 2, tm_l, tn_l, tk_l, mul_mat_mm_warp_8 });
        t.m_warptile_mmqid = .of(.{ 128, 64, 64, 32, mul_mat_mm_warp_8, 32, 2, tm_m, tn_m, tk_m, mul_mat_mm_warp_8 });
        t.s_warptile_mmqid = .of(.{ mul_mat_subgroup_size_32, 32, 32, 32, mul_mat_s_warptile_wm_8, 32, 2, tm_s, tn_s, tk_s, mul_mat_subgroup_size_8 });

        t.l_warptile_mmqid_int = .of(.{ 128, 128, 128, 32, mul_mat_mm_warp_8 * 2, 64, 2, 4, 4, 1, mul_mat_mm_warp_8 });
        t.m_warptile_mmqid_int = .of(.{ 128, 64, 64, 32, mul_mat_mm_warp_8, 32, 2, 2, 2, 1, mul_mat_mm_warp_8 });
        t.s_warptile_mmqid_int = .of(.{ mul_mat_subgroup_size_32, 32, 32, 32, mul_mat_s_warptile_wm_8, 32, 2, 2, 1, 1, mul_mat_subgroup_size_8 });

        t.l_warptile_mmqid_int_k = .of(.{ 128, 128, 128, 32, mul_mat_mm_warp_16 * 2, 64, 1, 4, 4, 1, mul_mat_mm_warp_16 });
        t.m_warptile_mmqid_int_k = .of(.{ 128, 64, 64, 32, mul_mat_mm_warp_16, 32, 1, 2, 2, 1, mul_mat_mm_warp_16 });
        t.s_warptile_mmqid_int_k = .of(.{ mul_mat_subgroup_size_32, 32, 32, 32, mul_mat_s_warptile_wm_16, 32, 1, 2, 1, 1, mul_mat_subgroup_size_16 });

        // chip specific tuning
        if (device.architecture == .amd_gcn and device.driver_id != ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_AMD_PROPRIETARY) {
            t.m_warptile_mmq = .of(.{ 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 });
            t.m_warptile_mmq_int = t.m_warptile_mmq;
            t.m_warptile_mmqid = .of(.{ 256, 64, 64, 32, 16, 16, 2, 2, 2, 1, 16 });
            t.m_warptile_mmqid_int = t.m_warptile_mmqid;
        } else if (device.vendor_id == ggml.vulkan.common.vendor_id.amd and device.coopmat_support and amdLargeTileSupported(device)) {
            // This is intentionally using tx_m values, slight performance increase
            t.l_warptile = .of(.{ 256, 128, 128, 16, mm_warp_8, 64, 2, tm_m, tn_m, tk_m, mm_warp_8 });
            t.l_warptile_mmq = .of(.{ 256, 128, 128, 32, mm_warp_8, 64, 2, tm_m, tn_m, tk_m, mm_warp_8 });
            t.l_warptile_mmq_int = t.l_warptile_mmq;
            t.l_warptile_mmq_int_k = .of(.{ 256, 128, 128, 32, mm_warp_16, 64, 1, 4, 2, 1, mm_warp_16 });
        } else if (device.vendor_id == ggml.vulkan.common.vendor_id.qualcomm and device.coopmat_support) {
            t.m_warptile = .of(.{ 64, 64, 64, 16, 64, 64, 1, tm_l, tn_l, tk_l, 64 });
            t.m_warptile_mmq = .of(.{ 64, 64, 64, 32, 64, 64, 1, tm_m, tn_m, tk_m, 64 });
        }

        t.l_wg_denoms = .{ 128, 128, 1 };
        t.l_mmq_wg_denoms = t.l_wg_denoms;
        t.m_wg_denoms = .{ 64, 64, 1 };
        t.m_mmq_wg_denoms = t.m_wg_denoms;
        t.s_wg_denoms = .{ 32, 32, 1 };
        t.s_mmq_wg_denoms = t.s_wg_denoms;
        t.l_align = 128;
        t.m_align = 64;
        t.s_align = 32;

        if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.coopmat_support) {
            // Xe1/Xe2/Xe3 with coopmat enabled - warptile performance tuning
            t.l_warptile = .of(.{ 512, 128, 128, 16, mm_warp_8, 32, 2, tm_l, tn_l, tk_l, mm_warp_8 });
            if (device.architecture == .intel_xe1) {
                t.l_warptile_mmq = .of(.{ 512, 256, 128, 32, 32, 32, 2, tm_l, tn_l, tk_l, 16 });
                t.l_mmq_wg_denoms = .{ 256, 128, 1 };
                t.l_align = 32; //set as BK
            } else {
                t.l_warptile_mmq = .of(.{ 512, 128, 256, 32, 32, 32, 2, tm_l, tn_l, tk_l, 16 });
                t.l_mmq_wg_denoms = .{ 128, 256, 1 };
                t.l_align = 32; //set as BK
            }
        }

        const use_cm1_int = device.coopmat_int_support and
            (device.architecture == .amd_rdna3 or device.architecture == .amd_rdna4);

        for (0..ggml.impl.ggml_c.GGML_TYPE_COUNT) |i| {
            const ty: ggml.impl.ggml_c.ggml_type = @intCast(i);
            // Disable medium and large matrix multiplication if not enough
            // shared memory is available; throw if not enough for any.
            if (!matmulShmemSupport(device, t.s_warptile_mmq, false, ty)) {
                ggml.impl.fprintfStderr("ggml_vulkan: Error: Shared memory size too small for matrix multiplication.\n", .{});
                ggml.impl.abort("Shared memory size too small for matrix multiplication.");
            } else if (!matmulShmemSupport(device, t.m_warptile_mmq, false, ty)) {
                device.mul_mat_m[i] = false;
                device.mul_mat_l[i] = false;
            } else if (!matmulShmemSupport(device, t.l_warptile_mmq, false, ty)) {
                device.mul_mat_l[i] = false;
            }

            // Disable mul_mat_id if not enough shared memory is available
            if (!matmulShmemSupport(device, t.s_warptile_mmqid, true, ty)) {
                device.mul_mat_id_s[i] = false;
                device.mul_mat_id_m[i] = false;
                device.mul_mat_id_l[i] = false;
            } else if (!matmulShmemSupport(device, t.m_warptile_mmqid, true, ty)) {
                device.mul_mat_id_m[i] = false;
                device.mul_mat_id_l[i] = false;
            } else if (!matmulShmemSupport(device, t.l_warptile_mmqid, true, ty)) {
                device.mul_mat_id_l[i] = false;
            }

            // The q8_1 mmq path has its own (larger) shmem layout. K-quants
            // and IQ3_S use the _int_k warptiles, others use _int. cm1
            // splits k-tiles on the KSCALES==2 types and shares tiles
            // between dense/id.
            const is_k_quant = ty == ggml.impl.ggml_c.GGML_TYPE_Q2_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q3_K or
                ty == ggml.impl.ggml_c.GGML_TYPE_Q4_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q6_K or
                ty == ggml.impl.ggml_c.GGML_TYPE_IQ3_S;
            const cm1_k_tile = ty == ggml.impl.ggml_c.GGML_TYPE_Q3_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q6_K or ty == ggml.impl.ggml_c.GGML_TYPE_NVFP4;

            const cm1_s = if (cm1_k_tile) t.s_warptile_mmq_cm1_int_k else t.s_warptile_mmq_cm1_int;
            const cm1_m = if (cm1_k_tile) t.m_warptile_mmq_cm1_int_k else t.m_warptile_mmq_cm1_int;
            const cm1_l = if (cm1_k_tile) t.l_warptile_mmq_cm1_int_k else t.l_warptile_mmq_cm1_int;
            const s_int = if (use_cm1_int) cm1_s else if (is_k_quant) t.s_warptile_mmq_int_k else t.s_warptile_mmq_int;
            const m_int = if (use_cm1_int) cm1_m else if (is_k_quant) t.m_warptile_mmq_int_k else t.m_warptile_mmq_int;
            const l_int = if (use_cm1_int) cm1_l else if (is_k_quant) t.l_warptile_mmq_int_k else t.l_warptile_mmq_int;
            const s_intid = if (use_cm1_int) cm1_s else if (is_k_quant) t.s_warptile_mmqid_int_k else t.s_warptile_mmqid_int;
            const m_intid = if (use_cm1_int) cm1_m else if (is_k_quant) t.m_warptile_mmqid_int_k else t.m_warptile_mmqid_int;
            const l_intid = if (use_cm1_int) cm1_l else if (is_k_quant) t.l_warptile_mmqid_int_k else t.l_warptile_mmqid_int;

            const intShmemSupport = struct {
                fn f(dev: *const ggml.vulkan.device.Device, cm1: bool, wt: Tile, id: bool, tt: ggml.impl.ggml_c.ggml_type) bool {
                    return if (cm1) matmulCm1IntShmemSupport(dev, wt, id, tt) else matmulIntShmemSupport(dev, wt, id, tt);
                }
            }.f;

            if (!intShmemSupport(device, use_cm1_int, s_int, false, ty)) {
                device.mul_mat_s_int[i] = false;
                device.mul_mat_m_int[i] = false;
                device.mul_mat_l_int[i] = false;
            } else if (!intShmemSupport(device, use_cm1_int, m_int, false, ty)) {
                device.mul_mat_m_int[i] = false;
                device.mul_mat_l_int[i] = false;
            } else if (!intShmemSupport(device, use_cm1_int, l_int, false, ty)) {
                device.mul_mat_l_int[i] = false;
            }

            if (!intShmemSupport(device, use_cm1_int, s_intid, true, ty)) {
                device.mul_mat_id_s_int[i] = false;
                device.mul_mat_id_m_int[i] = false;
                device.mul_mat_id_l_int[i] = false;
            } else if (!intShmemSupport(device, use_cm1_int, m_intid, true, ty)) {
                device.mul_mat_id_m_int[i] = false;
                device.mul_mat_id_l_int[i] = false;
            } else if (!intShmemSupport(device, use_cm1_int, l_intid, true, ty)) {
                device.mul_mat_id_l_int[i] = false;
            }
        }
    }

    walkFlashAttention(&w);
    walkMatmul(&w, &t, subgroup_min_size_16, mul_mat_subgroup_size, mul_mat_subgroup_size_16, subgroup_size_8, subgroup_size_32, mm_warp_8, s_warptile_wm_8);
    walkMulMatVec(&w, subgroup_min_size_16);
    walkRest(&w, subgroup_min_size_16, subgroup_size_16, subgroup_size_32);

    // Compile the claimed pipeline with the lock dropped, or wait for
    // whoever claimed it.
    finish(&w);
}

/// The three flash-attention loops over the pipelines the device's FA
/// cache has asked for: scalar, coopmat1, coopmat2.
fn walkFlashAttention(w: *Walk) void {
    const device = w.device;
    const pc_size: u32 = @sizeOf(ggml.vulkan.push.FlashAttn);

    var it = device.pipeline_flash_attn_f32_f16.iterator();
    while (it.next()) |fa| {
        const st = fa.key_ptr.*;
        if (st.path != .scalar) continue;
        const fa_sgs = st.subgroup_size;
        const fa_ds = st.subgroup_size == 0;
        const bf16_kv = st.k_type == ggml.impl.ggml_c.GGML_TYPE_BF16;
        const use_mmq = faScalarUsesMmq(device, st.k_type, st.v_type);
        var spv: []const u8 = &.{};
        var name: []const u8 = undefined;
        if (bf16_kv) {
            spv = vulkan_shaders.flash_attn_f32_f16_fp32_data;
            name = if (st.aligned) "flash_attn_f32_bf16_aligned" else "flash_attn_f32_bf16";
        } else if (use_mmq) {
            if (comptime ggml.vulkan.instance.glslc.integer_dot) {
                spv = if (device.fp16) (if (st.f32acc) vulkan_shaders.flash_attn_f32_f16_int8_data else vulkan_shaders.flash_attn_f32_f16_f16acc_int8_data) else vulkan_shaders.flash_attn_f32_f16_fp32_int8_data;
            }
            name = if (st.aligned) "flash_attn_f32_f16_aligned" else "flash_attn_f32_f16";
        } else {
            if (device.fp16) {
                if (device.dot2_f16) {
                    spv = if (st.f32acc) vulkan_shaders.flash_attn_f32_f16_dot2_data else vulkan_shaders.flash_attn_f32_f16_dot2_f16acc_data;
                } else {
                    spv = if (st.f32acc) vulkan_shaders.flash_attn_f32_f16_data else vulkan_shaders.flash_attn_f32_f16_f16acc_data;
                }
            } else {
                spv = vulkan_shaders.flash_attn_f32_f16_fp32_data;
            }
            name = if (st.aligned) "flash_attn_f32_f16_aligned" else "flash_attn_f32_f16";
        }
        const spec = faSpecConstants(st);
        w.create(fa.value_ptr, name, .{ .spv = spv, .parameter_count = 10, .push_constant_size = pc_size, .wg_denoms = .{ st.Br, 1, 1 }, .spec = spec.slice(), .@"align" = if (st.aligned) st.Bc else 1, .disable_robustness = true, .require_full_subgroups = !fa_ds, .required_subgroup_size = if (!fa_ds) fa_sgs else 0 });
    }

    if (comptime ggml.vulkan.instance.glslc.coopmat) {
        if (device.coopmat1_fa_support) {
            it = device.pipeline_flash_attn_f32_f16.iterator();
            while (it.next()) |fa| {
                const st = fa.key_ptr.*;
                if (st.path != .coopmat1) continue;
                const fa_sgs = st.subgroup_size;
                const fa_ds = st.subgroup_size == 0;
                const flip = (st.flags & 64) != 0;
                var spv: []const u8 = undefined;
                var name: []const u8 = undefined;
                if (st.k_type == ggml.impl.ggml_c.GGML_TYPE_BF16) {
                    if (comptime !ggml.vulkan.instance.glslc.bfloat16) continue;
                    if (!device.coopmat_bf16_support) continue;
                    if (flip) {
                        spv = vulkan_shaders.flash_attn_f32_f16_bf16_flip_cm1_data;
                        name = if (st.aligned) "flash_attn_f32_bf16_aligned_flip_cm1" else "flash_attn_f32_bf16_flip_cm1";
                    } else {
                        spv = vulkan_shaders.flash_attn_f32_f16_bf16_cm1_data;
                        name = if (st.aligned) "flash_attn_f32_bf16_aligned_cm1" else "flash_attn_f32_bf16_cm1";
                    }
                } else if (flip) {
                    spv = if (st.f32acc) vulkan_shaders.flash_attn_f32_f16_flip_cm1_data else vulkan_shaders.flash_attn_f32_f16_flip_f16acc_cm1_data;
                    name = if (st.aligned) "flash_attn_f32_f16_aligned_flip_cm1" else "flash_attn_f32_f16_flip_cm1";
                } else {
                    spv = if (st.f32acc) vulkan_shaders.flash_attn_f32_f16_cm1_data else vulkan_shaders.flash_attn_f32_f16_f16acc_cm1_data;
                    name = if (st.aligned) "flash_attn_f32_f16_aligned_cm1" else "flash_attn_f32_f16_cm1";
                }
                const spec = faSpecConstants(st);
                w.create(fa.value_ptr, name, .{ .spv = spv, .parameter_count = 10, .push_constant_size = pc_size, .wg_denoms = .{ st.Br, 1, 1 }, .spec = spec.slice(), .@"align" = if (st.aligned) st.Bc else 1, .disable_robustness = true, .require_full_subgroups = !fa_ds, .required_subgroup_size = if (!fa_ds) fa_sgs else 0 });
            }
        }
    }

    if (comptime ggml.vulkan.instance.glslc.coopmat2) {
        if (device.coopmat2) {
            it = device.pipeline_flash_attn_f32_f16.iterator();
            while (it.next()) |fa| {
                const st = fa.key_ptr.*;
                if (st.path != .coopmat2) continue;
                const bias_stage = (st.flags & ggml.vulkan.ops_flash_attn.fa_flag_bias_stage) != 0;
                // the barriers in fa_kv_rows_load slow down dense pipelines on NVIDIA, even when skipped
                const kv_rows = (st.flags & 512) != 0;
                var spv: []const u8 = undefined;
                var name: []const u8 = undefined;
                if (st.k_type == ggml.impl.ggml_c.GGML_TYPE_BF16) {
                    if (comptime !ggml.vulkan.instance.glslc.bfloat16) continue;
                    if (!device.coopmat2_bf16_support) continue;
                    spv = if (bias_stage) vulkan_shaders.flash_attn_f32_f16_bf16_cm2_bias_data else if (kv_rows) vulkan_shaders.flash_attn_f32_f16_bf16_cm2_rows_data else vulkan_shaders.flash_attn_f32_f16_bf16_cm2_data;
                    name = if (bias_stage) (if (st.aligned) "flash_attn_f32_bf16_aligned_cm2_bias" else "flash_attn_f32_bf16_cm2_bias") else (if (st.aligned) "flash_attn_f32_bf16_aligned_cm2" else "flash_attn_f32_bf16_cm2");
                } else if (bias_stage) {
                    if (st.f32acc) {
                        spv = vulkan_shaders.flash_attn_f32_f16_cm2_bias_data;
                        name = if (st.aligned) "flash_attn_f32_f16_aligned_f32acc_cm2_bias" else "flash_attn_f32_f16_f32acc_cm2_bias";
                    } else {
                        spv = vulkan_shaders.flash_attn_f32_f16_f16acc_cm2_bias_data;
                        name = if (st.aligned) "flash_attn_f32_f16_aligned_f16acc_cm2_bias" else "flash_attn_f32_f16_f16acc_cm2_bias";
                    }
                } else if (st.f32acc) {
                    spv = if (kv_rows) vulkan_shaders.flash_attn_f32_f16_cm2_rows_data else vulkan_shaders.flash_attn_f32_f16_cm2_data;
                    name = if (st.aligned) "flash_attn_f32_f16_aligned_f32acc_cm2" else "flash_attn_f32_f16_f32acc_cm2";
                } else {
                    spv = if (kv_rows) vulkan_shaders.flash_attn_f32_f16_f16acc_cm2_rows_data else vulkan_shaders.flash_attn_f32_f16_f16acc_cm2_data;
                    name = if (st.aligned) "flash_attn_f32_f16_aligned_f16acc_cm2" else "flash_attn_f32_f16_f16acc_cm2";
                }
                const spec = faSpecConstants(st);
                w.create(fa.value_ptr, name, .{ .spv = spv, .parameter_count = 10, .push_constant_size = pc_size, .wg_denoms = .{ st.Br, 1, 1 }, .spec = spec.slice(), .@"align" = if (st.aligned) st.Bc else 1, .disable_robustness = true });
            }
        }
    }
}

/// `SPV_DOT2(NAME)`: the dot2 variant when the device has it.
fn spvDot2(device: *const ggml.vulkan.device.Device, comptime name: []const u8) []const u8 {
    return if (device.dot2_f16) @field(vulkan_shaders, name ++ "_dot2_data") else @field(vulkan_shaders, name ++ "_data");
}

/// `SPV_DOT2_F16ACC(NAME)`.
fn spvDot2F16acc(device: *const ggml.vulkan.device.Device, comptime name: []const u8) []const u8 {
    return if (device.dot2_f16) @field(vulkan_shaders, name ++ "_dot2_f16acc_data") else @field(vulkan_shaders, name ++ "_f16acc_data");
}

fn key(type_a: ggml.impl.ggml_c.ggml_type, type_b: ggml.impl.ggml_c.ggml_type, mul_mat_id: bool, f16acc: bool) ggml.vulkan.pipeline.MatmulPipelineKey {
    return .{ .type_a = type_a, .type_b = type_b, .mul_mat_id = mul_mat_id, .f16acc = f16acc };
}

/// The coopmat2 LUT rows (`X_CM2`, `X_CM2_OCP`, and their `_ID` forms):
/// both accumulators of each row's f16-B shader, over the sizes the device
/// enables for it.
fn cm2LutRows(w: *Walk, comptime rows: []const MmRow, tc_base: TileConfigs, is_id: bool, comptime prefix: []const u8, comptime ocp_sfx: []const u8, push_size: u32, param_count: u32) void {
    inline for (rows) |row| {
        const tc = filterTc(w.device, tc_base, row.ty, is_id, false);
        if (tc.n != 0) {
            const base = prefix ++ row.frag ++ "_f16" ++ ocp_sfx;
            // The matmul rows go through `create_cm2_pipelines`, the matmul_id
            // rows through `create_mm_pipelines`.
            const create = if (is_id) &createMmCm2Id else &createCm2Pipelines;
            create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, true), tc, base ++ "_f16acc", @field(vulkan_shaders, base ++ "_f16acc_cm2_data"), push_size, param_count, .cm2);
            create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, false), tc, base, @field(vulkan_shaders, base ++ "_cm2_data"), push_size, param_count, .cm2);
        }
    }
}

/// `create_mm_pipelines(key, ..., spec, true)`: a coopmat2 family without a
/// Stream-K variant.
fn createMmCm2Id(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32, spec: SpecFn) void {
    createMmPipelines(w, k, tc, name, spv, pc_size, pc, spec, .{ .disable_robustness = true });
}

/// The `create_cm2_pipelines` lambda (ggml-vulkan.cpp:2842 @1579b0254): a
/// coopmat2 matmul family, then its Stream-K variant under the same key.
fn createCm2Pipelines(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32, spec: SpecFn) void {
    var sk = k;
    createMmPipelines(w, sk, tc, name, spv, pc_size, pc, spec, .{ .disable_robustness = true });
    sk.stream_k = true;
    createMmPipelines(w, sk, tc, name, spv, pc_size, pc, spec, .{ .disable_robustness = true });
}

/// The coopmat2 matmul and matmul_id pipelines.
fn walkMatmulCm2(w: *Walk, t: *const Tiles) void {
    const device = w.device;
    const pc: u32 = @sizeOf(ggml.vulkan.push.MatMat);
    const pcid: u32 = @sizeOf(ggml.vulkan.push.MatMatId);
    const dr: MmOpts = .{ .disable_robustness = true };

    var tc_mm = tcOf(t, "warptile", "wg_denoms");
    var tc_mmq = tcOf(t, "warptile_mmq", "mmq_wg_denoms");
    var tc_mmq_k = tcOf(t, "warptile_mmq_k", "mmq_wg_denoms_k");
    const tc_mmqid = tcOf(t, "warptile_mmqid", "mmqid_wg_denoms");

    const narrow_n16: TileConfig = .{ .warptile = Tile.of(.{ 128, 32, 16, 64, 0 }), .wg_denoms = .{ 32, 16, 1 }, .@"align" = 64, .narrow_n_max = 16 };
    const narrow_n32: TileConfig = .{ .warptile = Tile.of(.{ 128, 32, 32, 128, 0 }), .wg_denoms = .{ 32, 32, 1 }, .@"align" = 128, .narrow_n_max = 32 };
    for ([_]*TileConfigs{ &tc_mm, &tc_mmq, &tc_mmq_k }) |tc| {
        tc.push(narrow_n16);
        tc.push(narrow_n32);
    }

    // F16 x F16
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc_mm, "matmul_f16_f16acc", vulkan_shaders.matmul_f16_f16acc_cm2_data, pc, 3, .cm2);
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mm, "matmul_f16", vulkan_shaders.matmul_f16_cm2_data, pc, 3, .cm2);
    if (comptime ggml.vulkan.instance.glslc.bfloat16) {
        if (device.coopmat_bf16_support) {
            createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, false, false), tc_mm, "matmul_bf16", vulkan_shaders.matmul_bf16_cm2_data, pc, 3, .cm2);
        }
    }
    for (non_lut_quant_types) |ty| {
        // regression in unified shader on Ampere
        if (ty == ggml.impl.ggml_c.GGML_TYPE_Q4_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K) continue;
        const tc = if ((ty >= ggml.impl.ggml_c.GGML_TYPE_Q2_K and ty <= ggml.impl.ggml_c.GGML_TYPE_Q6_K) or ty == ggml.impl.ggml_c.GGML_TYPE_TQ1_0 or ty == ggml.impl.ggml_c.GGML_TYPE_TQ2_0) tc_mmq_k else tc_mmq;
        createCm2Pipelines(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc, "matmul_quant_f16_f16acc", vulkan_shaders.matmul_quant_f16_f16acc_cm2_data, pc, 3, .{ .cm2_quant = ty });
        createCm2Pipelines(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc, "matmul_quant_f16", vulkan_shaders.matmul_quant_f16_cm2_data, pc, 3, .{ .cm2_quant = ty });
    }
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc_mmq_k, "matmul_q4_k_f16_f16acc", vulkan_shaders.matmul_q4_k_f16_f16acc_cm2_data, pc, 3, .cm2);
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mmq_k, "matmul_q4_k_f16", vulkan_shaders.matmul_q4_k_f16_cm2_data, pc, 3, .cm2);
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc_mmq_k, "matmul_q5_k_f16_f16acc", vulkan_shaders.matmul_q5_k_f16_f16acc_cm2_data, pc, 3, .cm2);
    createCm2Pipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mmq_k, "matmul_q5_k_f16", vulkan_shaders.matmul_q5_k_f16_cm2_data, pc, 3, .cm2);
    cm2LutRows(w, &lut_nonfp4_rows, tc_mmq, false, "matmul_", "", pc, 3);
    if (ocp(device)) {
        if (comptime ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3) cm2LutRows(w, &lut_fp4_rows, tc_mmq, false, "matmul_", "_ocp", pc, 3);
    } else {
        cm2LutRows(w, &lut_fp4_rows, tc_mmq, false, "matmul_", "", pc, 3);
    }

    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc_mmq, "matmul_f8_e4m3_f16_f16acc", vulkan_shaders.matmul_f8_e4m3_f16_f16acc_cm2_data, pc, 3, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mmq, "matmul_f8_e4m3_f16", vulkan_shaders.matmul_f8_e4m3_f16_cm2_data, pc, 3, .cm2, dr);

    ggml.impl.assert(device.subgroup_ballot, "device->subgroup_ballot");

    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mm, "matmul_id_subgroup_f16_f16acc", vulkan_shaders.matmul_id_subgroup_f16_f16acc_cm2_data, pcid, 5, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mm, "matmul_id_subgroup_f16", vulkan_shaders.matmul_id_subgroup_f16_cm2_data, pcid, 5, .cm2, dr);
    if (comptime ggml.vulkan.instance.glslc.bfloat16) {
        if (device.coopmat_bf16_support) {
            createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, true, false), tc_mm, "matmul_id_subgroup_bf16", vulkan_shaders.matmul_id_subgroup_bf16_cm2_data, pcid, 5, .cm2, dr);
        }
    }
    for (non_lut_quant_types) |ty| {
        if (ty == ggml.impl.ggml_c.GGML_TYPE_Q4_K or ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K) continue;
        createMmPipelines(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mmqid, "matmul_id_subgroup_quant_f16_f16acc", vulkan_shaders.matmul_id_subgroup_quant_f16_f16acc_cm2_data, pcid, 5, .{ .cm2_quant = ty }, dr);
        createMmPipelines(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mmqid, "matmul_id_subgroup_quant_f16", vulkan_shaders.matmul_id_subgroup_quant_f16_cm2_data, pcid, 5, .{ .cm2_quant = ty }, dr);
    }
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mmqid, "matmul_id_subgroup_q4_k_f16_f16acc", vulkan_shaders.matmul_id_subgroup_q4_k_f16_f16acc_cm2_data, pcid, 5, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q4_K, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mmqid, "matmul_id_subgroup_q4_k_f16", vulkan_shaders.matmul_id_subgroup_q4_k_f16_cm2_data, pcid, 5, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mmqid, "matmul_id_subgroup_q5_k_f16_f16acc", vulkan_shaders.matmul_id_subgroup_q5_k_f16_f16acc_cm2_data, pcid, 5, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_Q5_K, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mmqid, "matmul_id_subgroup_q5_k_f16", vulkan_shaders.matmul_id_subgroup_q5_k_f16_cm2_data, pcid, 5, .cm2, dr);
    cm2LutRows(w, &lut_nonfp4_rows, tc_mmqid, true, "matmul_id_subgroup_", "", pcid, 5);
    if (ocp(device)) {
        if (comptime ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3) cm2LutRows(w, &lut_fp4_rows, tc_mmqid, true, "matmul_id_subgroup_", "_ocp", pcid, 5);
    } else {
        cm2LutRows(w, &lut_fp4_rows, tc_mmqid, true, "matmul_id_subgroup_", "", pcid, 5);
    }
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mmqid, "matmul_id_subgroup_f8_e4m3_f16_f16acc", vulkan_shaders.matmul_id_subgroup_f8_e4m3_f16_f16acc_cm2_data, pcid, 5, .cm2, dr);
    createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mmqid, "matmul_id_subgroup_f8_e4m3_f16", vulkan_shaders.matmul_id_subgroup_f8_e4m3_f16_cm2_data, pcid, 5, .cm2, dr);
}

/// The `add_narrow_n_cm1_tile` lambda (ggml-vulkan.cpp:2768 @1579b0254): a
/// 32 x `bn` coopmat1 tile for narrow N, when the device's native matrix
/// shape and subgroup size can tile it and it fits in shared memory.
fn addNarrowNCm1Tile(device: *const ggml.vulkan.device.Device, configs: *TileConfigs, ty: ggml.impl.ggml_c.ggml_type, bn: u32) void {
    const bm: u32 = 32;
    const bk: u32 = 32;
    const tm = device.coopmat_m;
    const tn = device.coopmat_n;
    const tk = device.coopmat_k;
    // `mul_mat_subgroup_size`, as `loadShaders` computes it.
    const mul_mat_subgroup_size = if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control) device.subgroup_min_size else device.subgroup_size;

    const rdna = device.architecture == .amd_rdna3 or device.architecture == .amd_rdna4;
    const base_subgroup_size = if (rdna and device.subgroup_size_control) device.subgroup_min_size else mul_mat_subgroup_size;
    const subgroup_size = @max(base_subgroup_size, tm);

    const wm: u32 = if (subgroup_size > 32) 32 else 16;
    const wn = @min(bn, @as(u32, if (subgroup_size > 64) 32 else 16));
    const subgroup_count = (bm / wm) * (bn / wn);
    const workgroup_size = subgroup_count * subgroup_size;

    // Two-element loads need at least BK/2 invocations; eight-element loads must fit both tiles.
    if (workgroup_size < bk / 2 or workgroup_size > @min(bm, bn) * bk / 8) return;

    // Native matrices must tile each subgroup's output region and the K tile.
    if (tm == 0 or tn == 0 or tk == 0 or wm % tm != 0 or wn % tn != 0 or bk % tk != 0) return;
    const subgroup_size_supported = if (device.subgroup_size_control)
        subgroup_size >= device.subgroup_min_size and subgroup_size <= device.subgroup_max_size
    else
        subgroup_size == device.subgroup_size;

    // Tail stores use lane%TM for rows and lane/TM for columns of one native matrix.
    if (!subgroup_size_supported or subgroup_size % tm != 0 or subgroup_size > tm * tn) return;
    if (subgroup_size > device.properties.limits.maxComputeWorkGroupInvocations / subgroup_count or
        subgroup_size > device.properties.limits.maxComputeWorkGroupSize[0] / subgroup_count) return;

    const wt = Tile.of(.{ workgroup_size, bm, bn, bk, wm, wn, 2, tm, tn, tk, subgroup_size });
    if (matmulShmemSupport(device, wt, false, ty)) {
        configs.push(.{ .warptile = wt, .wg_denoms = .{ bm, bn, 1 }, .@"align" = bk, .narrow_n_max = bn });
    }
}

/// The `add_narrow_n_cm1` lambda (ggml-vulkan.cpp:2808 @1579b0254): the
/// 16- and 32-wide narrow tiles, for non-ID matmuls that kept a tile.
fn addNarrowNCm1(device: *const ggml.vulkan.device.Device, configs: *TileConfigs, ty: ggml.impl.ggml_c.ggml_type, is_id: bool) void {
    if (is_id or configs.n == 0) return;
    addNarrowNCm1Tile(device, configs, ty, 16);
    addNarrowNCm1Tile(device, configs, ty, 32);
}

/// The coopmat1 `cm1_create` and `cm1_create_quant` lambdas (ggml-vulkan.cpp:2959, 2965 @1579b0254):
/// filtered by the key's A type plus the narrow-N tiles, full subgroups,
/// pinned to WARP on Intel.
fn cm1Create(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc_base: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32, spec_fn: SpecFn, cm1_pin: bool) void {
    var tc = filterTc(w.device, tc_base, k.type_a, k.mul_mat_id, false);
    addNarrowNCm1(w.device, &tc, k.type_a, k.mul_mat_id);
    if (tc.n != 0) createMmPipelines(w, k, tc, name, spv, pc_size, pc, spec_fn, .{ .require_full_subgroups = true, .create_aligned = true, .pin_subgroup_to_warp = cm1_pin });
}

/// The coopmat1 LUT rows (`X_CM1`, `X_CM1_OCP` and their `_ID` forms): the
/// f32-B and f16-B shaders under each accumulator the device supports.
fn cm1LutRows(w: *Walk, comptime rows: []const MmRow, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, comptime ocp_sfx: []const u8, pc_size: u32, pc: u32, cm1_pin: bool) void {
    const device = w.device;
    inline for (rows) |row| {
        const b32 = prefix ++ row.frag ++ "_f32" ++ ocp_sfx;
        const b16 = prefix ++ row.frag ++ "_f16" ++ ocp_sfx;
        if (device.coopmat_acc_f16_support) {
            cm1Create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, true), tc, b32 ++ "_f16acc", @field(vulkan_shaders, b32 ++ "_f16acc_cm1_data"), pc_size, pc, .mm, cm1_pin);
            cm1Create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, true), tc, b16 ++ "_f16acc", @field(vulkan_shaders, b16 ++ "_f16acc_cm1_data"), pc_size, pc, .mm, cm1_pin);
        }
        if (device.coopmat_acc_f32_support) {
            cm1Create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, b32, @field(vulkan_shaders, b32 ++ "_cm1_data"), pc_size, pc, .mm, cm1_pin);
            cm1Create(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, false), tc, b16, @field(vulkan_shaders, b16 ++ "_cm1_data"), pc_size, pc, .mm, cm1_pin);
        }
    }
}

/// The coopmat1 unified quant rows: both B types under each accumulator.
fn cm1QuantRows(w: *Walk, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, pc_size: u32, pc: u32, cm1_pin: bool) void {
    const device = w.device;
    for (non_lut_quant_types) |ty| {
        if (device.coopmat_acc_f16_support) {
            cm1Create(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, true), tc, prefix ++ "quant_f32_f16acc", @field(vulkan_shaders, prefix ++ "quant_f32_f16acc_cm1_data"), pc_size, pc, .{ .mm_quant = ty }, cm1_pin);
            cm1Create(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, true), tc, prefix ++ "quant_f16_f16acc", @field(vulkan_shaders, prefix ++ "quant_f16_f16acc_cm1_data"), pc_size, pc, .{ .mm_quant = ty }, cm1_pin);
        }
        if (device.coopmat_acc_f32_support) {
            cm1Create(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, prefix ++ "quant_f32", @field(vulkan_shaders, prefix ++ "quant_f32_cm1_data"), pc_size, pc, .{ .mm_quant = ty }, cm1_pin);
            cm1Create(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, false), tc, prefix ++ "quant_f16", @field(vulkan_shaders, prefix ++ "quant_f16_cm1_data"), pc_size, pc, .{ .mm_quant = ty }, cm1_pin);
        }
    }
}

/// The coopmat1 matmul and matmul_id pipelines.
fn walkMatmulCm1(w: *Walk, t: *const Tiles) void {
    const device = w.device;
    const pc: u32 = @sizeOf(ggml.vulkan.push.MatMat);
    const pcid: u32 = @sizeOf(ggml.vulkan.push.MatMatId);
    const midpc = mul_mat_id_param_count;

    const tc_mm = tcOf(t, "warptile", "wg_denoms");
    const tc_mmq = tcOf(t, "warptile_mmq", "mmq_wg_denoms");

    // Intel coopmat1 pins each pipeline's required subgroup size to its warptile WARP element.
    const cm1_pin = device.vendor_id == ggml.vulkan.common.vendor_id.intel;

    // Intel coopmat1 uses a dedicated large-tile config for quant matmul_id.
    var tc_mmq_id = tc_mmq;
    if (cm1_pin) {
        tc_mmq_id.v[2] = .{ .warptile = .of(.{ 512, 128, 128, 32, 32, 32, 2, device.coopmat_m, device.coopmat_n, device.coopmat_k, 32 }), .wg_denoms = .{ 128, 128, 1 }, .@"align" = 32 };
    }

    cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F32, false, false), tc_mm, "matmul_f32_f32", vulkan_shaders.matmul_f32_f32_cm1_data, pc, 3, .mm, cm1_pin);
    cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mm, "matmul_f32_f16", vulkan_shaders.matmul_f32_f16_cm1_data, pc, 3, .mm, cm1_pin);
    if (device.coopmat_acc_f16_support) {
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, false, true), tc_mm, "matmul_f16_f16acc", vulkan_shaders.matmul_f16_f16acc_cm1_data, pc, 3, .mm, cm1_pin);
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, false, true), tc_mm, "matmul_f16_f32_f16acc", vulkan_shaders.matmul_f16_f32_f16acc_cm1_data, pc, 3, .mm, cm1_pin);
    }
    if (device.coopmat_acc_f32_support) {
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc_mm, "matmul_f16", vulkan_shaders.matmul_f16_cm1_data, pc, 3, .mm, cm1_pin);
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, false, false), tc_mm, "matmul_f16_f32", vulkan_shaders.matmul_f16_f32_cm1_data, pc, 3, .mm, cm1_pin);
    }
    if (comptime ggml.vulkan.instance.glslc.bfloat16) {
        if (device.coopmat_bf16_support) {
            cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, false, false), tc_mm, "matmul_bf16", vulkan_shaders.matmul_bf16_cm1_data, pc, 3, .mm, cm1_pin);
        }
    }
    cm1QuantRows(w, tc_mmq, false, "matmul_", pc, 3, cm1_pin);
    // The _f16 variants provide the f16 B-type pipeline used when y_non_contig converts f32->f16.
    cm1LutRows(w, &lut_nonfp4_rows, tc_mmq, false, "matmul_", "", pc, 3, cm1_pin);
    if (ocp(device)) {
        if (comptime ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3) cm1LutRows(w, &lut_fp4_rows, tc_mmq, false, "matmul_", "_ocp", pc, 3, cm1_pin);
    } else {
        cm1LutRows(w, &lut_fp4_rows, tc_mmq, false, "matmul_", "", pc, 3, cm1_pin);
    }

    const tc_mmq_cm1_int = tcOf(t, "warptile_mmq_cm1_int", "mmq_wg_denoms");
    const tc_mmq_cm1_int_k = tcOf(t, "warptile_mmq_cm1_int_k", "mmq_cm1_wg_denoms_k");

    // Some quants are not performant on RDNA4, those fall back to FP16 matmul
    const rdna3 = device.architecture == .amd_rdna3;
    const rdna4 = device.architecture == .amd_rdna4;

    if (device.coopmat_int_support and (rdna3 or rdna4)) {
        cm1MmqRows(w, false, rdna4, tc_mmq_cm1_int, tc_mmq_cm1_int_k, "matmul_", pc, 3);
    }
    cm1LutRows(w, &f8_e4m3_rows, tc_mmq, false, "matmul_", "", pc, 3, cm1_pin);

    ggml.impl.assert(device.subgroup_ballot, "device->subgroup_ballot");

    cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F32, true, false), tc_mm, "matmul_id_subgroup_f32_f32", vulkan_shaders.matmul_id_subgroup_f32_f32_cm1_data, pcid, midpc, .mm, cm1_pin);
    if (device.coopmat_acc_f16_support) {
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, true, true), tc_mm, "matmul_id_subgroup_f16_f16acc", vulkan_shaders.matmul_id_subgroup_f16_f16acc_cm1_data, pcid, midpc, .mm, cm1_pin);
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, true, true), tc_mm, "matmul_id_subgroup_f16_f32_f16acc", vulkan_shaders.matmul_id_subgroup_f16_f32_f16acc_cm1_data, pcid, midpc, .mm, cm1_pin);
    }
    if (device.coopmat_acc_f32_support) {
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, true, false), tc_mm, "matmul_id_subgroup_f16", vulkan_shaders.matmul_id_subgroup_f16_cm1_data, pcid, midpc, .mm, cm1_pin);
        cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, true, false), tc_mm, "matmul_id_subgroup_f16_f32", vulkan_shaders.matmul_id_subgroup_f16_f32_cm1_data, pcid, midpc, .mm, cm1_pin);
    }
    if (comptime ggml.vulkan.instance.glslc.bfloat16) {
        if (device.coopmat_bf16_support) {
            cm1Create(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, true, false), tc_mm, "matmul_id_subgroup_bf16", vulkan_shaders.matmul_id_subgroup_bf16_cm1_data, pcid, midpc, .mm, cm1_pin);
        }
    }
    cm1QuantRows(w, tc_mmq_id, true, "matmul_id_subgroup_", pcid, midpc, cm1_pin);
    // The _f16 variants provide the f16 B-type pipeline used when y_non_contig converts f32->f16.
    cm1LutRows(w, &lut_nonfp4_rows, tc_mmq_id, true, "matmul_id_subgroup_", "", pcid, midpc, cm1_pin);
    if (ocp(device)) {
        if (comptime ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3) cm1LutRows(w, &lut_fp4_rows, tc_mmq_id, true, "matmul_id_subgroup_", "_ocp", pcid, midpc, cm1_pin);
    } else {
        cm1LutRows(w, &lut_fp4_rows, tc_mmq_id, true, "matmul_id_subgroup_", "", pcid, midpc, cm1_pin);
    }
    cm1LutRows(w, &f8_e4m3_rows, tc_mmq_id, true, "matmul_id_subgroup_", "", pcid, midpc, cm1_pin);

    if (device.coopmat_int_support and (rdna3 or rdna4)) {
        cm1MmqRows(w, true, rdna4, tc_mmq_cm1_int, tc_mmq_cm1_int_k, "matmul_id_subgroup_", pcid, midpc);
    }
}

/// The `cm1_create_mmq` lambda (ggml-vulkan.cpp:2974 @1579b0254): the
/// coopmat1 integer-dot (q8_1) matmul, one shader per type, the warptile
/// passed as the spec constants unchanged -- it carries `DEVICE_ARCH` past
/// WARP -- the required subgroup size pinned to WARP, and no aligned
/// variant.
fn cm1CreateMmq(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc_base: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32) void {
    const tc = filterTc(w.device, tc_base, k.type_a, k.mul_mat_id, true);
    if (tc.n != 0) createMmPipelines(w, k, tc, name, spv, pc_size, pc, .identity, .{ .require_full_subgroups = false, .create_aligned = false, .pin_subgroup_to_warp = true });
}

/// The coopmat1 integer-dot rows, in the C++'s order, and the K-tile
/// types: `q3_k`, `q6_k` and `nvfp4`, whose two scale sets per block take
/// the narrower `_k` tiles.
const cm1_mmq_rows = [_]struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8, k: bool = false, skip_rdna4: bool = false, skip_rdna4_id: bool = false }{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1", .skip_rdna4 = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1", .skip_rdna4 = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, .frag = "iq4_nl" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q3_K, .frag = "q3_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_K, .frag = "q4_k", .skip_rdna4 = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_K, .frag = "q5_k", .skip_rdna4 = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q6_K, .frag = "q6_k", .k = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_NVFP4, .frag = "nvfp4", .k = true, .skip_rdna4 = true, .skip_rdna4_id = true },
};

/// The two `cm1_create_mmq` blocks of the coopmat1 walk, each under
/// `coopmat_int_support` and `coopmat_int_support`
/// (ggml-vulkan.cpp:3052, 3141 @1579b0254). RDNA4 skips the types that are
/// not performant there, which then fall back to the f16 matmul: q4_1,
/// q5_1, q4_k, q5_k and nvfp4 for matmul, nvfp4 alone for matmul_id.
fn cm1MmqRows(w: *Walk, comptime is_id: bool, rdna4: bool, tc_int: TileConfigs, tc_int_k: TileConfigs, comptime prefix: []const u8, pc_size: u32, pc: u32) void {
    inline for (cm1_mmq_rows) |row| {
        const skip = rdna4 and (if (is_id) row.skip_rdna4_id else row.skip_rdna4);
        if (!skip) {
            const name = prefix ++ row.frag ++ "_q8_1";
            cm1CreateMmq(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_Q8_1, is_id, false), if (row.k) tc_int_k else tc_int, name, @field(vulkan_shaders, name ++ "_cm1_data"), pc_size, pc);
        }
    }
}

/// The `sg_create` and `sg_create_quant` lambdas (ggml-vulkan.cpp:3160,
/// 3168 @1579b0254): filtered by the key's A type; a required subgroup
/// size forces full subgroups.
fn sgCreate(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc_base: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32, spec_fn: SpecFn, rsgs: u32) void {
    const tc = filterTc(w.device, tc_base, k.type_a, k.mul_mat_id, false);
    if (tc.n != 0) createMmPipelines(w, k, tc, name, spv, pc_size, pc, spec_fn, .{ .require_full_subgroups = rsgs > 0, .required_subgroup_size = rsgs });
}

/// The `sg_create_mmq` lambda (ggml-vulkan.cpp:3178 @1579b0254): the
/// integer-dot switches, the warptile plus MMQ_SUDOT, no aligned variant.
fn sgCreateMmq(w: *Walk, k: ggml.vulkan.pipeline.MatmulPipelineKey, tc_base: TileConfigs, name: []const u8, spv: []const u8, pc_size: u32, pc: u32, rsgs: u32) void {
    const tc = filterTc(w.device, tc_base, k.type_a, k.mul_mat_id, true);
    if (tc.n != 0) createMmPipelines(w, k, tc, name, spv, pc_size, pc, .mmq, .{ .require_full_subgroups = rsgs > 0, .required_subgroup_size = rsgs, .create_aligned = false });
}

/// One family of integer-dot matmul rows: `prefix<t>_q8_1<sfx>`, the K
/// quants on the `_k` tiles with `rsgs_k`, the rest with `rsgs`.
fn sgMmqRows(w: *Walk, comptime with_mxfp4: bool, tc_int: TileConfigs, tc_int_k: TileConfigs, is_id: bool, comptime prefix: []const u8, comptime sfx: []const u8, pc_size: u32, pc: u32, rsgs: u32, rsgs_k: u32) void {
    inline for (mmq_rows) |row| {
        if (with_mxfp4 or row.ty != ggml.impl.ggml_c.GGML_TYPE_MXFP4) {
            const name = prefix ++ row.frag ++ "_q8_1";
            sgCreateMmq(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_Q8_1, is_id, false), if (row.k) tc_int_k else tc_int, name, @field(vulkan_shaders, name ++ sfx ++ "_data"), pc_size, pc, if (row.k) rsgs_k else rsgs);
        }
    }
}

/// The scalar paths' LUT rows (`X_SG*`): the f32-B shader, under both
/// accumulators on the fp16 path and f32 alone on the fp32 one.
fn sgLutRows(w: *Walk, comptime rows: []const MmRow, comptime fp16: bool, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, pc_size: u32, pc: u32, rsgs: u32) void {
    const device = w.device;
    inline for (rows) |row| {
        const base = prefix ++ row.frag ++ "_f32";
        if (fp16) {
            sgCreate(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, true), tc, base ++ "_f16acc", spvDot2F16acc(device, base), pc_size, pc, .mm, rsgs);
            sgCreate(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, base, spvDot2(device, base), pc_size, pc, .mm, rsgs);
        } else {
            sgCreate(w, key(row.ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, base, @field(vulkan_shaders, base ++ "_fp32_data"), pc_size, pc, .mm, rsgs);
        }
    }
}

/// The scalar paths' unified quant rows.
fn sgQuantRows(w: *Walk, comptime fp16: bool, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, pc_size: u32, pc: u32, rsgs: u32) void {
    const device = w.device;
    const base = prefix ++ "quant_f32";
    for (non_lut_quant_types) |ty| {
        if (fp16) {
            sgCreate(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, true), tc, base ++ "_f16acc", spvDot2F16acc(device, base), pc_size, pc, .{ .mm_quant = ty }, rsgs);
            sgCreate(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, base, spvDot2(device, base), pc_size, pc, .{ .mm_quant = ty }, rsgs);
        } else {
            sgCreate(w, key(ty, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, base, @field(vulkan_shaders, base ++ "_fp32_data"), pc_size, pc, .{ .mm_quant = ty }, rsgs);
        }
    }
}

/// The fp16 scalar path's float matmuls: `prefix` names f32_f32 and the
/// f16 pair, with or without f32_f16 (which matmul_id lacks).
fn sgFloatFp16(w: *Walk, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, pc_size: u32, pc: u32, rsgs: u32) void {
    const device = w.device;
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, prefix ++ "f32_f32", spvDot2(device, prefix ++ "f32_f32"), pc_size, pc, .mm, rsgs);
    if (!is_id) sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc, prefix ++ "f32_f16", spvDot2(device, prefix ++ "f32_f16"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, true), tc, prefix ++ "f16_f16acc", spvDot2F16acc(device, prefix ++ "f16"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, false), tc, prefix ++ "f16", spvDot2(device, prefix ++ "f16"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, true), tc, prefix ++ "f16_f32_f16acc", spvDot2F16acc(device, prefix ++ "f16_f32"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, prefix ++ "f16_f32", spvDot2(device, prefix ++ "f16_f32"), pc_size, pc, .mm, rsgs);
    // BF16 - no dot2
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, is_id, false), tc, prefix ++ "bf16", @field(vulkan_shaders, prefix ++ "bf16_data"), pc_size, pc, .mm, rsgs);
}

/// The fp32 scalar path's float matmuls.
fn sgFloatFp32(w: *Walk, tc: TileConfigs, is_id: bool, comptime prefix: []const u8, pc_size: u32, pc: u32, rsgs: u32) void {
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, prefix ++ "f32_f32", @field(vulkan_shaders, prefix ++ "f32_f32_fp32_data"), pc_size, pc, .mm, rsgs);
    if (!is_id) sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F16, false, false), tc, prefix ++ "f32_f16", @field(vulkan_shaders, prefix ++ "f32_f16_fp32_data"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, is_id, false), tc, prefix ++ "f16", @field(vulkan_shaders, prefix ++ "f16_fp32_data"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F32, is_id, false), tc, prefix ++ "f16_f32", @field(vulkan_shaders, prefix ++ "f16_f32_fp32_data"), pc_size, pc, .mm, rsgs);
    sgCreate(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, is_id, false), tc, prefix ++ "bf16", @field(vulkan_shaders, prefix ++ "bf16_fp32_data"), pc_size, pc, .mm, rsgs);
}

/// The scalar (subgroup) matmul and matmul_id pipelines, fp16 or fp32.
fn walkMatmulScalar(w: *Walk, t: *const Tiles, subgroup_min_size_16: bool, mul_mat_subgroup_size: u32, mul_mat_subgroup_size_16: u32) void {
    const device = w.device;
    const pc: u32 = @sizeOf(ggml.vulkan.push.MatMat);
    const pcid: u32 = @sizeOf(ggml.vulkan.push.MatMatId);
    const midpc = mul_mat_id_param_count;

    const tc_mm = tcOf(t, "warptile", "wg_denoms");
    const tc_mmq = tcOf(t, "warptile_mmq", "mmq_wg_denoms");
    const tc_id = tcOf(t, "warptile_id", "wg_denoms");
    const tc_mmqid = tcOf(t, "warptile_mmqid", "mmq_wg_denoms");
    const tc_mmq_int = tcOf(t, "warptile_mmq_int", "mmq_wg_denoms");
    const tc_mmq_int_k = tcOf(t, "warptile_mmq_int_k", "mmq_wg_denoms");
    const tc_mmqid_int = tcOf(t, "warptile_mmqid_int", "mmq_wg_denoms");
    const tc_mmqid_int_k = tcOf(t, "warptile_mmqid_int_k", "mmq_wg_denoms");
    const id_subgroup = device.subgroup_ballot and device.subgroup_require_full_support and subgroup_min_size_16;

    if (device.fp16) {
        // FP16 subgroup path - with dot2 runtime selection
        sgFloatFp16(w, tc_mm, false, "matmul_", pc, 3, 0);
        sgQuantRows(w, true, tc_mmq, false, "matmul_", pc, 3, 0);
        sgLutRows(w, &lut_rows, true, tc_mmq, false, "matmul_", pc, 3, 0);
        sgLutRows(w, &f8_e4m3_rows, true, tc_mmq, false, "matmul_", pc, 3, 0);
        if (comptime ggml.vulkan.instance.glslc.integer_dot) {
            if (device.integer_dot_product) sgMmqRows(w, true, tc_mmq_int, tc_mmq_int_k, false, "matmul_", "", pc, 3, 0, 0);
        }

        if (id_subgroup) {
            sgFloatFp16(w, tc_id, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size_16);
            sgQuantRows(w, true, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
            sgLutRows(w, &lut_rows, true, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
            sgLutRows(w, &f8_e4m3_rows, true, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
            if (comptime ggml.vulkan.instance.glslc.integer_dot) {
                if (device.integer_dot_product) sgMmqRows(w, true, tc_mmqid_int, tc_mmqid_int_k, true, "matmul_id_subgroup_", "", pcid, midpc, mul_mat_subgroup_size, mul_mat_subgroup_size_16);
            }
        } else {
            sgFloatFp16(w, tc_mm, true, "matmul_id_", pcid, midpc, 0);
            sgQuantRows(w, true, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
            sgLutRows(w, &lut_rows, true, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
            sgLutRows(w, &f8_e4m3_rows, true, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
            if (comptime ggml.vulkan.instance.glslc.integer_dot) {
                if (device.integer_dot_product) sgMmqRows(w, true, tc_mmqid_int, tc_mmqid_int_k, true, "matmul_id_", "", pcid, midpc, 0, 0);
            }
        }
    } else {
        // FP32-only fallback path
        sgFloatFp32(w, tc_mm, false, "matmul_", pc, 3, 0);
        sgQuantRows(w, false, tc_mmq, false, "matmul_", pc, 3, 0);
        sgLutRows(w, &lut_rows, false, tc_mmq, false, "matmul_", pc, 3, 0);
        sgLutRows(w, &f8_e4m3_rows, false, tc_mmq, false, "matmul_", pc, 3, 0);
        if (comptime ggml.vulkan.instance.glslc.integer_dot) {
            if (device.integer_dot_product) sgMmqRows(w, false, tc_mmq_int, tc_mmq_int_k, false, "matmul_", "_fp32", pc, 3, 0, 0);
        }

        if (id_subgroup) {
            sgFloatFp32(w, tc_id, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size_16);
            sgQuantRows(w, false, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
            sgLutRows(w, &lut_rows, false, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
            sgLutRows(w, &f8_e4m3_rows, false, tc_mmqid, true, "matmul_id_subgroup_", pcid, midpc, mul_mat_subgroup_size);
        } else {
            sgFloatFp32(w, tc_mm, true, "matmul_id_", pcid, midpc, 0);
            sgQuantRows(w, false, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
            sgLutRows(w, &lut_rows, false, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
            sgLutRows(w, &f8_e4m3_rows, false, tc_mmqid, true, "matmul_id_", pcid, midpc, 0);
        }
    }
}

/// The matmul and matmul_id pipelines of whichever path the device takes:
/// coopmat2, coopmat1, or the scalar paths; then the bf16 fallback and the
/// tile selectors.
fn walkMatmul(w: *Walk, t: *const Tiles, subgroup_min_size_16: bool, mul_mat_subgroup_size: u32, mul_mat_subgroup_size_16: u32, subgroup_size_8: u32, subgroup_size_32: u32, mm_warp_8: u32, s_warptile_wm_8: u32) void {
    const device = w.device;
    if (ggml.vulkan.instance.glslc.coopmat2 and device.coopmat2) {
        if (comptime ggml.vulkan.instance.glslc.coopmat2) walkMatmulCm2(w, t);
    } else if (ggml.vulkan.instance.glslc.coopmat and device.coopmat_support) {
        if (comptime ggml.vulkan.instance.glslc.coopmat) walkMatmulCm1(w, t);
    } else {
        walkMatmulScalar(w, t, subgroup_min_size_16, mul_mat_subgroup_size, mul_mat_subgroup_size_16);
    }

    // BF16 fallback for coopmat devices without bf16 coopmat support
    if ((device.coopmat2 or device.coopmat_support) and !(ggml.vulkan.instance.glslc.bfloat16 and device.coopmat_bf16_support)) {
        const tc_bf16_fb: TileConfigs = .{ .n = 3, .v = .{
            .{ .warptile = .of(.{ subgroup_size_32, 32, 32, 16, s_warptile_wm_8, 32, 2, 2, 2, 1, subgroup_size_8 }), .wg_denoms = .{ 32, 32, 1 }, .@"align" = t.s_align },
            .{ .warptile = .of(.{ 128, 64, 64, 16, mm_warp_8, 32, 2, 4, 2, 1, mm_warp_8 }), .wg_denoms = .{ 64, 64, 1 }, .@"align" = t.m_align },
            .{ .warptile = .of(.{ 128, 128, 128, 16, mm_warp_8 * 2, 64, 2, 4, 4, 1, mm_warp_8 }), .wg_denoms = .{ 128, 128, 1 }, .@"align" = t.l_align },
            undefined,
            undefined,
        } };
        const tc_bf16_filtered = filterTc(device, tc_bf16_fb, ggml.impl.ggml_c.GGML_TYPE_BF16, false, false);
        const tc_bf16_id_filtered = filterTc(device, tc_bf16_fb, ggml.impl.ggml_c.GGML_TYPE_BF16, true, false);
        if (tc_bf16_filtered.n != 0) {
            createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, false, false), tc_bf16_filtered, "matmul_bf16", vulkan_shaders.matmul_bf16_fp32_data, @sizeOf(ggml.vulkan.push.MatMat), 3, .mm, .{});
        }
        if (tc_bf16_id_filtered.n != 0) {
            createMmPipelines(w, key(ggml.impl.ggml_c.GGML_TYPE_BF16, ggml.impl.ggml_c.GGML_TYPE_BF16, true, false), tc_bf16_id_filtered, "matmul_id_bf16", vulkan_shaders.matmul_id_bf16_fp32_data, @sizeOf(ggml.vulkan.push.MatMatId), mul_mat_id_param_count, .mm, .{});
        }
    }

    // Set up tile selector functions
    if (device.coopmat2) {
        device.matmul_tile_selector = &cm2TileSelector;
        device.matmul_id_tile_selector = &cm2IdTileSelector;
    } else {
        device.matmul_tile_selector = &defaultTileSelector;
        device.matmul_id_tile_selector = &defaultTileSelector;
    }
}

/// `CEIL_DIV` over C's unsigned arithmetic.
fn ceilDiv(a: u32, b: u32) u32 {
    return (a +% b -% 1) / b;
}

/// The coopmat2 `matmul_tile_selector` lambda (ggml-vulkan.cpp:3418 @1579b0254).
fn cm2TileSelector(mm: u32, n: u32, k: u32, shader_core_count: u32, configs: []const ggml.vulkan.pipeline.MatmulPipelinePair) u32 {
    _ = k;
    if (configs.len <= 1) return 0;
    for (configs, 0..) |cfg, i| {
        if (cfg.narrow_n_max != 0 and n <= cfg.narrow_n_max) return @intCast(i);
    }
    var last: u32 = @intCast(configs.len - 1);
    while (last > 0 and configs[last].narrow_n_max != 0) last -= 1;
    if (last == 0) return 0;
    if (last == 1) {
        const crossover = configs[0].unaligned.?.wg_denoms[1];
        return if (n > crossover) 1 else 0;
    }
    // 3+ configs: s=0, m=1, l=2
    const tiles_l = ceilDiv(mm, configs[last].unaligned.?.wg_denoms[0]) *% ceilDiv(n, configs[last].unaligned.?.wg_denoms[1]);
    const tiles_m = ceilDiv(mm, configs[1].unaligned.?.wg_denoms[0]) *% ceilDiv(n, configs[1].unaligned.?.wg_denoms[1]);
    const crossover_large = configs[1].unaligned.?.wg_denoms[1];
    const prefer_large = tiles_m > shader_core_count or tiles_l > shader_core_count or
        (tiles_l <= shader_core_count / 3 and tiles_m > shader_core_count / 2);
    if (n > crossover_large and prefer_large) return last;
    const crossover_medium_m = configs[0].unaligned.?.wg_denoms[0];
    const crossover_medium_n = configs[0].unaligned.?.wg_denoms[1];
    if (mm > crossover_medium_m and n > crossover_medium_n) return 1;
    return 0;
}

/// The coopmat2 `matmul_id_tile_selector` lambda (ggml-vulkan.cpp:3443 @1579b0254).
fn cm2IdTileSelector(mm: u32, n: u32, k: u32, shader_core_count: u32, configs: []const ggml.vulkan.pipeline.MatmulPipelinePair) u32 {
    _ = mm;
    _ = k;
    _ = shader_core_count;
    if (configs.len <= 1) return 0;
    const last: u32 = @intCast(configs.len - 1);
    if (configs.len == 2) {
        const crossover = configs[0].unaligned.?.wg_denoms[1];
        return if (n > crossover) 1 else 0;
    }
    const crossover_large = configs[1].unaligned.?.wg_denoms[1];
    if (n > crossover_large) return last;
    const crossover_medium = configs[0].unaligned.?.wg_denoms[1];
    if (n > crossover_medium) return 1;
    return 0;
}

/// The other paths' `matmul_tile_selector` lambda (ggml-vulkan.cpp:3458 @1579b0254),
/// shared by matmul_id.
fn defaultTileSelector(mm: u32, n: u32, k: u32, shader_core_count: u32, configs: []const ggml.vulkan.pipeline.MatmulPipelinePair) u32 {
    _ = k;
    _ = shader_core_count;
    if (configs.len <= 1) return 0;
    for (configs, 0..) |cfg, i| {
        if (cfg.narrow_n_max != 0 and n <= cfg.narrow_n_max) return @intCast(i);
    }
    var last: u32 = @intCast(configs.len - 1);
    while (last > 0 and configs[last].narrow_n_max != 0) last -= 1;
    if (last == 0 or mm <= 32 or n <= 32) return 0;
    if (last == 1) return 1;
    if (mm <= 64 or n <= 64) return 1;
    return last;
}

/// Ports `shader_reduction_mode` (ggml-vulkan-types.h:531 @1579b0254), the
/// index into a dmmv shader's three variants.
const ReductionMode = enum(usize) { shmem, hybrid, subgroup };

/// How many rows a dmmv shader computes: the C++'s `rm_*` choices.
const Rm = enum { one, two, stdq2, stdq1, kq, iq };

/// One row of the dequant mul_mat_vec tables.
const DmmvRow = struct {
    ty: ggml.impl.ggml_c.ggml_type,
    frag: []const u8,
    rm: Rm,
    /// Takes the `16` subgroup variables (K- and I-quants).
    sixteen: bool = false,
    /// Robustness off: every quantized row.
    robust_off: bool = true,
    /// Has an `_ocp` variant.
    ocp: bool = false,
};

const dmmv_rows = [_]DmmvRow{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F32, .frag = "f32", .rm = .one, .robust_off = false },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F16, .frag = "f16", .rm = .two, .robust_off = false },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_BF16, .frag = "bf16", .rm = .two, .robust_off = false },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q1_0, .frag = "q1_0", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_0, .frag = "q2_0", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_K, .frag = "q2_k", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q3_K, .frag = "q3_k", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_K, .frag = "q4_k", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_K, .frag = "q5_k", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q6_K, .frag = "q6_k", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_TQ1_0, .frag = "tq1_0", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_TQ2_0, .frag = "tq2_0", .rm = .kq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_S, .frag = "iq1_s", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_M, .frag = "iq1_m", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS, .frag = "iq2_xxs", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XS, .frag = "iq2_xs", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_S, .frag = "iq2_s", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS, .frag = "iq3_xxs", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_S, .frag = "iq3_s", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, .frag = "iq4_nl", .rm = .iq, .sixteen = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4", .rm = .iq, .sixteen = true, .ocp = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_NVFP4, .frag = "nvfp4", .rm = .iq, .sixteen = true, .ocp = true },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F8_E4M3, .frag = "f8_e4m3", .rm = .iq, .sixteen = true },
};

/// How many rows an integer-dot dmmv shader computes.
const RmInt = enum { kq2, stdq1, stdq2, kq1, iq };

const dmmv_int_rows = [_]struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8, rm: RmInt }{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_0, .frag = "q2_0", .rm = .kq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0", .rm = .stdq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4", .rm = .stdq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_K, .frag = "q2_k", .rm = .kq2 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q3_K, .frag = "q3_k", .rm = .kq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_K, .frag = "q4_k", .rm = .kq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_K, .frag = "q5_k", .rm = .kq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q6_K, .frag = "q6_k", .rm = .kq1 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_S, .frag = "iq1_s", .rm = .iq },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_M, .frag = "iq1_m", .rm = .iq },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs", .rm = .stdq1 },
};

/// A dmmv shader's variant for a reduction mode, with the OCP choice of
/// `OCP_DMMV_DATA`.
fn dmmvData(comptime base: []const u8, comptime has_ocp: bool, device: *const ggml.vulkan.device.Device, reduc: ReductionMode) []const u8 {
    if (has_ocp and ggml.vulkan.instance.glslc.float_e2m1 and ggml.vulkan.instance.glslc.float_e4m3) {
        if (device.ocp_fp4) return @field(vulkan_shaders, base ++ "_ocp_data")[@backingInt(reduc)];
    }
    return @field(vulkan_shaders, base ++ "_data")[@backingInt(reduc)];
}

/// The mul_mat_vec pipelines: for each workgroup size, every column count
/// of the f32 and f16 B paths and the integer-dot path, then the id
/// variants.
fn walkMulMatVec(w: *Walk, subgroup_min_size_16: bool) void {
    const device = w.device;
    // the number of rows computed per shader depends on GPU model and quant
    var rm_stdq: u32 = 1;
    var rm_kq: u32 = 2;
    var rm_stdq_int: u32 = 1;
    const rm_kq_int: u32 = 1;
    const rmIqInt = struct {
        fn f(i: u32) u32 {
            return if (i == 0) 8 else 4;
        }
    }.f;
    if (device.vendor_id == ggml.vulkan.common.vendor_id.amd) {
        if (device.architecture == .amd_gcn) {
            rm_stdq = 2;
            rm_kq = 4;
            rm_stdq_int = 4;
        }
    } else if (device.vendor_id == ggml.vulkan.common.vendor_id.intel) {
        rm_stdq = 2;
        rm_stdq_int = 2;
    }
    const is_rdna3_or_4 = device.vendor_id == ggml.vulkan.common.vendor_id.amd and (device.architecture == .amd_rdna3 or device.architecture == .amd_rdna4);
    // RDNA3/4 and NVIDIA except pre-Turing: use 4 rows for MUL_MAT_ID MMVQ.
    const nvidia_turing_up = device.vendor_id == ggml.vulkan.common.vendor_id.nvidia and device.architecture != .nvidia_pre_turing;
    const rm_id = struct {
        fn f(rdna3_or_4_or_nvidia: bool, rows: u32) u32 {
            return if (rdna3_or_4_or_nvidia) 4 else rows;
        }
    }.f;
    const rm_iq = 2 * rm_kq;

    const use_subgroups = device.subgroup_arithmetic;
    // The Imagination proprietary compiler rejects the subgroup-only dequant mul_mat_vec
    // shaders that require a subgroup size >= 16; fall back to shared-memory reduction.
    const is_imagination_proprietary = device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_IMAGINATION_PROPRIETARY;
    // Ensure a subgroup size >= 16 is available
    const use_subgroups16 = use_subgroups and subgroup_min_size_16 and !is_imagination_proprietary;

    const subgroup_size: u32 = if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control and device.subgroup_min_size <= 16 and device.subgroup_max_size >= 16) 16 else device.subgroup_size;
    const subgroup_size16 = @max(subgroup_size, 16);

    const force_subgroup_size: u32 = if (use_subgroups) subgroup_size else 0;
    const force_subgroup_size16: u32 = if (use_subgroups16) subgroup_size16 else 0;
    const mul_mat_vec_num_bindings = 5;
    const mul_mat_vec_id_num_bindings = 6;
    const pcv: u32 = @sizeOf(ggml.vulkan.push.MatVec);
    const pcvid: u32 = @sizeOf(ggml.vulkan.push.MatVecId);

    const rowsOf = struct {
        fn f(rm: Rm, stdq: u32, kq: u32, iq: u32) u32 {
            return switch (rm) {
                .one => 1,
                .two => 2,
                .stdq2 => 2 * stdq,
                .stdq1 => 1 * stdq,
                .kq => kq,
                .iq => iq,
            };
        }
    }.f;

    for (0..ggml.vulkan.device.dmmv_wg_size_count) |wi| {
        const is_sub = wi == @backingInt(ggml.vulkan.device.DmmvWgSize.subgroup);
        const wg_size_subgroup = if (is_sub) subgroup_size else subgroup_size * 4;
        const wg_size_subgroup16 = if (is_sub) subgroup_size16 else subgroup_size16 * 4;

        const reduc: ReductionMode = if (use_subgroups and is_sub) .subgroup else if (use_subgroups and !is_sub) .hybrid else .shmem;
        const reduc16: ReductionMode = if (use_subgroups16 and is_sub) .subgroup else if (use_subgroups16 and !is_sub) .hybrid else .shmem;

        for (0..ggml.vulkan.device.mul_mat_vec_max_cols) |i| {
            const cols: u32 = @intCast(i + 1);
            inline for (.{ "f32_f32", "f16_f32" }) |b| {
                const table = if (comptime std.mem.eql(u8, b, "f32_f32")) &device.pipeline_dequant_mul_mat_vec_f32_f32 else &device.pipeline_dequant_mul_mat_vec_f16_f32;
                inline for (dmmv_rows) |row| {
                    const rows = rowsOf(row.rm, rm_stdq, rm_kq, rm_iq);
                    const wgs = if (row.sixteen) wg_size_subgroup16 else wg_size_subgroup;
                    const spec = [_]u32{ wgs, rows, cols };
                    w.create(&table[wi][@intCast(row.ty)][i], "mul_mat_vec_" ++ row.frag ++ "_" ++ b, .{
                        .spv = dmmvData("arr_dmmv_" ++ row.frag ++ "_" ++ b, row.ocp, device, if (row.sixteen) reduc16 else reduc),
                        .parameter_count = mul_mat_vec_num_bindings,
                        .push_constant_size = pcv,
                        .wg_denoms = .{ rows, 1, 1 },
                        .spec = &spec,
                        .disable_robustness = row.robust_off,
                        .require_full_subgroups = if (row.sixteen) use_subgroups16 else use_subgroups,
                        .required_subgroup_size = if (row.sixteen) force_subgroup_size16 else force_subgroup_size,
                    });
                }
            }

            if (comptime ggml.vulkan.instance.glslc.integer_dot) {
                if (device.integer_dot_product) {
                    const subgroup_size_int = if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control) device.subgroup_min_size else device.subgroup_size;
                    const wg_size_subgroup_int = if (is_sub) subgroup_size_int else subgroup_size_int * 4;
                    const use_four_rows = is_rdna3_or_4 and i >= 4;
                    const rdna4_amd_prop = device.architecture == .amd_rdna4 and device.driver_id == ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_AMD_PROPRIETARY;
                    inline for (dmmv_int_rows) |row| {
                        const default_rows: u32 = switch (row.rm) {
                            .kq2 => 2 * rm_kq_int,
                            .stdq1 => rm_stdq_int,
                            .stdq2 => 2 * rm_stdq_int,
                            .kq1 => rm_kq_int,
                            .iq => rmIqInt(@intCast(i)),
                        };
                        // Four rows can be slower for these quants on the AMD proprietary driver.
                        const use_default_rows = rdna4_amd_prop and
                            (row.ty == ggml.impl.ggml_c.GGML_TYPE_Q3_K or row.ty == ggml.impl.ggml_c.GGML_TYPE_Q5_K or row.ty == ggml.impl.ggml_c.GGML_TYPE_IQ4_XS);
                        const rows: u32 = if (use_four_rows and !use_default_rows) 4 else default_rows;
                        const spec = [_]u32{ wg_size_subgroup_int, rows, cols };
                        w.create(&device.pipeline_dequant_mul_mat_vec_q8_1_f32[wi][@intCast(row.ty)][i], "mul_mat_vec_" ++ row.frag ++ "_q8_1_f32", .{
                            .spv = @field(vulkan_shaders, "arr_dmmv_" ++ row.frag ++ "_q8_1_f32_data")[@backingInt(reduc)],
                            .parameter_count = mul_mat_vec_num_bindings,
                            .push_constant_size = pcv,
                            .wg_denoms = .{ rows, 1, 1 },
                            .spec = &spec,
                            .disable_robustness = true,
                            .require_full_subgroups = use_subgroups,
                            .required_subgroup_size = subgroup_size_int,
                        });
                    }
                }
            }
        }

        inline for (dmmv_rows) |row| {
            const rows = rowsOf(row.rm, rm_stdq, rm_kq, rm_iq);
            const wgs = if (row.sixteen) wg_size_subgroup16 else wg_size_subgroup;
            const spec = [_]u32{ wgs, rows };
            w.create(&device.pipeline_dequant_mul_mat_vec_id_f32[wi][@intCast(row.ty)], "mul_mat_vec_id_" ++ row.frag ++ "_f32", .{
                .spv = dmmvData("arr_dmmv_id_" ++ row.frag ++ "_f32_f32", row.ocp, device, if (row.sixteen) reduc16 else reduc),
                .parameter_count = mul_mat_vec_id_num_bindings,
                .push_constant_size = pcvid,
                .wg_denoms = .{ rows, 1, 1 },
                .spec = &spec,
                .disable_robustness = row.robust_off,
                .require_full_subgroups = if (row.sixteen) use_subgroups16 else use_subgroups,
                .required_subgroup_size = if (row.sixteen) force_subgroup_size16 else force_subgroup_size,
            });
        }

        if (comptime ggml.vulkan.instance.glslc.integer_dot) {
            if (device.integer_dot_product) {
                const subgroup_size_int = if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control) device.subgroup_min_size else device.subgroup_size;
                const wg_size_subgroup_int = if (is_sub) subgroup_size_int else subgroup_size_int * 4;
                inline for (dmmv_int_rows) |row| {
                    const rows: u32 = switch (row.rm) {
                        .kq2 => rm_id(is_rdna3_or_4 or nvidia_turing_up, 2 * rm_kq_int),
                        .stdq1 => rm_id(is_rdna3_or_4 or nvidia_turing_up, 1 * rm_stdq_int),
                        .stdq2 => rm_id(is_rdna3_or_4 or nvidia_turing_up, 2 * rm_stdq_int),
                        .kq1 => rm_id(is_rdna3_or_4 or nvidia_turing_up, 1 * rm_kq_int),
                        .iq => 1 * rmIqInt(0),
                    };
                    const spec = [_]u32{ wg_size_subgroup_int, rows };
                    w.create(&device.pipeline_dequant_mul_mat_vec_id_q8_1_f32[wi][@intCast(row.ty)], "mul_mat_vec_id_" ++ row.frag ++ "_q8_1_f32", .{
                        .spv = @field(vulkan_shaders, "arr_dmmv_id_" ++ row.frag ++ "_q8_1_f32_data")[@backingInt(reduc)],
                        .parameter_count = mul_mat_vec_id_num_bindings,
                        .push_constant_size = pcvid,
                        .wg_denoms = .{ rows, 1, 1 },
                        .spec = &spec,
                        .disable_robustness = true,
                        .require_full_subgroups = use_subgroups,
                        .required_subgroup_size = subgroup_size_int,
                    });
                }
            }
        }
    }
}

/// A plain `ggml_vk_create_pipeline` call with the macros' defaults.
fn cp(w: *Walk, base: *?*ggml.vulkan.pipeline.Pipeline, name: []const u8, spv: []const u8, param_count: u32, push_size: usize, wg_denoms: [3]u32, spec: []const u32, al: u32, disable_robustness: bool) void {
    w.create(base, name, .{ .spv = spv, .parameter_count = param_count, .push_constant_size = @intCast(push_size), .wg_denoms = wg_denoms, .spec = spec, .@"align" = al, .disable_robustness = disable_robustness });
}

/// The type rows of `dequant`, `get_rows` and their kin: type, name
/// fragment, and the dequant workgroup denominator.
const dequant_rows = [_]struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8, denom: u32 }{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q1_0, .frag = "q1_0", .denom = 256 * 8 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_0, .frag = "q2_0", .denom = 256 * 4 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_K, .frag = "q2_k", .denom = 256 * 64 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q3_K, .frag = "q3_k", .denom = 256 * 64 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_K, .frag = "q4_k", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_K, .frag = "q5_k", .denom = 256 * 64 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q6_K, .frag = "q6_k", .denom = 256 * 64 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_TQ1_0, .frag = "tq1_0", .denom = 256 * 4 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_TQ2_0, .frag = "tq2_0", .denom = 256 * 64 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_S, .frag = "iq1_s", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ1_M, .frag = "iq1_m", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS, .frag = "iq2_xxs", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_XS, .frag = "iq2_xs", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ2_S, .frag = "iq2_s", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS, .frag = "iq3_xxs", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ3_S, .frag = "iq3_s", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_XS, .frag = "iq4_xs", .denom = 256 * 32 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, .frag = "iq4_nl", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_MXFP4, .frag = "mxfp4", .denom = 256 * 16 },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_NVFP4, .frag = "nvfp4", .denom = 256 * 16 },
};

/// The rows `SET_ROWS` creates, in its order.
const set_rows_rows = [_]struct { ty: ggml.impl.ggml_c.ggml_type, frag: []const u8 }{
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F32, .frag = "f32" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_F16, .frag = "f16" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_BF16, .frag = "bf16" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q1_0, .frag = "q1_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q2_0, .frag = "q2_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_0, .frag = "q4_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q4_1, .frag = "q4_1" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_0, .frag = "q5_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q5_1, .frag = "q5_1" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_Q8_0, .frag = "q8_0" },
    .{ .ty = ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, .frag = "iq4_nl" },
};

/// `SET_ROWS(src_idx, src, itype)`.
fn setRows(w: *Walk, comptime src_idx: usize, comptime src: []const u8, comptime itype: []const u8) void {
    const table = &@field(w.device, "pipeline_set_rows" ++ itype)[src_idx];
    inline for (set_rows_rows) |row| {
        const name = "set_rows_" ++ src ++ "_" ++ row.frag ++ itype;
        cp(w, &table[@intCast(row.ty)], name, @field(vulkan_shaders, name ++ "_data"), 3, @sizeOf(ggml.vulkan.push.Binary), .{ 1, 1, 1 }, &.{1}, 1, true);
    }
}

/// Everything after mul_mat_vec: dequant, get_rows, the reductions, the
/// copies, then one or a few pipelines per remaining op.
fn walkRest(w: *Walk, subgroup_min_size_16: bool, subgroup_size_16: u32, subgroup_size_32: u32) void {
    const device = w.device;
    const pcb = @sizeOf(ggml.vulkan.push.Binary);
    const pcu = @sizeOf(ggml.vulkan.push.Unary);
    const pco = @sizeOf(ggml.vulkan.push.Op);
    const mul_mat_vec_num_bindings = 5;

    // dequant shaders
    cp(w, &device.pipeline_dequant[ggml.impl.ggml_c.GGML_TYPE_F32], "f32_to_f16", vulkan_shaders.dequant_f32_data, 2, 5 * @sizeOf(u32), .{ 256 * 16, 1, 1 }, &.{}, 1, false);
    inline for (dequant_rows) |row| {
        cp(w, &device.pipeline_dequant[@intCast(row.ty)], "dequant_" ++ row.frag, @field(vulkan_shaders, "dequant_" ++ row.frag ++ "_data"), 2, 5 * @sizeOf(u32), .{ row.denom, 1, 1 }, &.{}, 1, false);
        if (row.ty == ggml.impl.ggml_c.GGML_TYPE_Q8_0) {
            cp(w, &device.pipeline_dequant_transpose[ggml.impl.ggml_c.GGML_TYPE_Q8_0], "dequant_q8_0_transpose", vulkan_shaders.dequant_q8_0_transpose_data, 3, 5 * @sizeOf(u32), .{ 256 * 16, 1, 1 }, &.{}, 1, false);
        }
    }
    cp(w, &device.pipeline_dequant[ggml.impl.ggml_c.GGML_TYPE_F8_E4M3], "dequant_f8_e4m3", vulkan_shaders.dequant_f8_e4m3_data, 2, 5 * @sizeOf(u32), .{ 256, 1, 1 }, &.{}, 1, false);

    // get_rows
    inline for (.{ .{ "", &device.pipeline_get_rows }, .{ "_f32", &device.pipeline_get_rows_f32 } }) |v| {
        const sfx = v[0];
        const table = v[1];
        inline for (.{ .{ ggml.impl.ggml_c.GGML_TYPE_F32, "f32" }, .{ ggml.impl.ggml_c.GGML_TYPE_F16, "f16" }, .{ ggml.impl.ggml_c.GGML_TYPE_BF16, "bf16" } }) |f| {
            const name = "get_rows_" ++ f[1] ++ sfx;
            cp(w, &table[f[0]], name, @field(vulkan_shaders, name ++ "_data"), 3, pcb, .{ 512, 1, 1 }, &.{}, 1, false);
        }
        inline for (dequant_rows) |row| {
            const name = "get_rows_" ++ row.frag ++ sfx;
            cp(w, &table[@intCast(row.ty)], name, @field(vulkan_shaders, name ++ "_data"), 3, pcb, .{ 1024, 1, 1 }, &.{}, 1, false);
        }
        {
            const name = "get_rows_f8_e4m3" ++ sfx;
            cp(w, &table[ggml.impl.ggml_c.GGML_TYPE_F8_E4M3], name, @field(vulkan_shaders, name ++ "_data"), 3, pcb, .{ 512, 1, 1 }, &.{}, 1, false);
        }
        if (sfx.len == 0) {
            cp(w, &table[ggml.impl.ggml_c.GGML_TYPE_I32], "get_rows_i32", vulkan_shaders.get_rows_i32_data, 3, pcb, .{ 1024, 1, 1 }, &.{}, 1, false);
        }
    }
    cp(w, &device.pipeline_get_rows_back_f32, "get_rows_back_f32", vulkan_shaders.get_rows_back_f32_data, 3, pcb, .{ 256, 1, 1 }, &.{}, 1, true);

    cp(w, &device.pipeline_matmul_split_k_reduce, "split_k_reduce", vulkan_shaders.split_k_reduce_data, 2, 2 * @sizeOf(u32), .{ 256 * 4, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_matmul_stream_k_fixup, "stream_k_fixup", vulkan_shaders.stream_k_fixup_data, 2, @sizeOf(ggml.vulkan.push.MatMatStreamKFixup), .{ 1, 32, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_flash_attn_split_k_reduce, "fa_split_k_reduce", vulkan_shaders.fa_split_k_reduce_data, 3, @sizeOf(ggml.vulkan.push.FlashAttnSplitKReduce), .{ 1, device.subgroup_size, 1 }, &.{device.subgroup_size}, 1, true);

    // `fa_decode_ph1`/`ph2` and `fa_prefill` are generated only where glslc
    // took coopmat.
    if (comptime ggml.vulkan.instance.glslc.coopmat) if (device.xe_fa_support) {
        const shmem_sz: u32 = device.properties.limits.maxComputeSharedMemorySize;
        const pcx = @sizeOf(ggml.vulkan.push.XeFa);

        var xit = device.pipeline_xe_fa_decode_dual_phases.iterator();
        while (xit.next()) |it| {
            const ps = it.key_ptr.*;
            const xp = ggml.vulkan.ops_flash_attn.xeFaTuningParams(device, ps, false);
            const dp = xp.decode_params;
            const sc_ph1 = [_]u32{ xp.workgroup_size[0], ps.qk_ratio, ps.HSK, xp.subgroup_size[0], dp.p_chunk_ph1, dp.out_per_wg_ph1, dp.p_chunk_ph1 / xp.tm, xp.tm, xp.tn, shmem_sz, ps.bias_bins };
            const sc_ph2 = [_]u32{ xp.workgroup_size[1], ps.pv_ratio, ps.HSV, dp.out_row_per_wg_ph2, xp.subgroup_size[1], dp.split_p_per_iter_ph2, dp.p_chunk_ph1, dp.out_col_per_wg_ph2, xp.tm, xp.tn, dp.pipeline_flag_ph2 };
            if (ps.kv_rows) {
                w.create(&it.value_ptr.first, "xe_fa_decode_ph1_rows", .{ .spv = vulkan_shaders.fa_decode_ph1_cm1_rows_data, .parameter_count = 8, .push_constant_size = pcx, .wg_denoms = .{ 1, dp.p_chunk_ph1, 1 }, .spec = &sc_ph1, .disable_robustness = false, .require_full_subgroups = true, .required_subgroup_size = xp.subgroup_size[0] });
                w.create(&it.value_ptr.second, "xe_fa_decode_ph2_rows", .{ .spv = vulkan_shaders.fa_decode_ph2_cm1_rows_data, .parameter_count = 6, .push_constant_size = pcx, .wg_denoms = .{ 1, 1, 1 }, .spec = &sc_ph2, .disable_robustness = false, .require_full_subgroups = true, .required_subgroup_size = xp.subgroup_size[0] });
            } else {
                w.create(&it.value_ptr.first, "xe_fa_decode_ph1", .{ .spv = vulkan_shaders.fa_decode_ph1_cm1_data, .parameter_count = 7, .push_constant_size = pcx, .wg_denoms = .{ 1, dp.p_chunk_ph1, 1 }, .spec = &sc_ph1, .disable_robustness = false, .require_full_subgroups = true, .required_subgroup_size = xp.subgroup_size[0] });
                w.create(&it.value_ptr.second, "xe_fa_decode_ph2", .{ .spv = vulkan_shaders.fa_decode_ph2_cm1_data, .parameter_count = 5, .push_constant_size = pcx, .wg_denoms = .{ 1, 1, 1 }, .spec = &sc_ph2, .disable_robustness = false, .require_full_subgroups = true, .required_subgroup_size = xp.subgroup_size[0] });
            }
        }

        var pit = device.pipeline_xe_fa_prefill.iterator();
        while (pit.next()) |it| {
            const ps = it.key_ptr.*;
            const xp = ggml.vulkan.ops_flash_attn.xeFaTuningParams(device, ps, true);
            const pp = xp.prefill_params;
            const sc = [_]u32{ xp.workgroup_size[0], pp.wg_row, pp.sg_col, ps.HSK, ps.HSV, ps.qk_ratio, pp.p_per_iter, xp.tm, xp.tn, pp.q_in_reg, shmem_sz, pp.acc_count, pp.pipeline_flag, xp.subgroup_size[0], pp.gqa_fold, ps.bias_bins };
            w.create(it.value_ptr, "xe_fa_prefill", .{ .spv = vulkan_shaders.fa_prefill_cm1_data, .parameter_count = 8, .push_constant_size = pcx, .wg_denoms = .{ pp.gqa_fold, pp.wg_row / pp.gqa_fold, 1 }, .spec = &sc, .disable_robustness = false, .require_full_subgroups = true, .required_subgroup_size = xp.subgroup_size[0] });
        }
    };

    var mit = device.pipeline_fa_mask_opt.iterator();
    while (mit.next()) |it| {
        const br_bc = it.key_ptr.*;
        const spec = [_]u32{ 128, 128 / device.subgroup_size, br_bc[0], br_bc[1] };
        w.create(it.value_ptr, "fa_mask_opt", .{ .spv = vulkan_shaders.fa_mask_opt_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.FlashAttnMaskOpt), .wg_denoms = .{ 1, 1, 1 }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
    }

    {
        // Large workgroup so the per-row KV scan parallelizes; capped to
        // device limits.
        const lim = &device.properties.limits;
        const compact_max = @min(@min(@as(u32, 1024), lim.maxComputeWorkGroupInvocations), lim.maxComputeWorkGroupSize[0]);

        // Fast ballot prefix-sum path when the device supports full
        // subgroups; otherwise a shared-memory prefix-sum fallback. Both emit
        // a deterministic ascending list.
        device.fa_sparse_compact_use_subgroups = device.subgroup_ballot and device.subgroup_require_full_support;
        if (device.fa_sparse_compact_use_subgroups) {
            const compact_wg = @max(device.subgroup_size, (compact_max / device.subgroup_size) * device.subgroup_size);
            const compact_num_sg = compact_wg / device.subgroup_size;
            w.create(&device.pipeline_fa_sparse_compact_subgroup, "fa_sparse_compact_subgroup", .{ .spv = vulkan_shaders.fa_sparse_compact_subgroup_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.FlashAttnSparseCompact), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ compact_wg, compact_num_sg }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
        } else {
            cp(w, &device.pipeline_fa_sparse_compact, "fa_sparse_compact", vulkan_shaders.fa_sparse_compact_data, 2, @sizeOf(ggml.vulkan.push.FlashAttnSparseCompact), .{ 1, 1, 1 }, &.{compact_max}, 1, true);
        }
    }
    cp(w, &device.pipeline_fa_kv_rows_copy, "fa_kv_rows_copy", vulkan_shaders.fa_kv_rows_copy_data, 3, 5 * @sizeOf(u32), .{ 256 * 8, 1, 1 }, &.{}, 1, false);

    if (device.subgroup_clustered and device.subgroup_require_full_support) {
        w.create(&device.pipeline_quantize_q8_1_x4, "quantize_q8_1_x4", .{ .spv = vulkan_shaders.quantize_q8_1_x4_subgroup_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.QuantizeQ81), .wg_denoms = .{ 32 * device.subgroup_size / 8, 1, 1 }, .spec = &.{device.subgroup_size}, .disable_robustness = true, .require_full_subgroups = true });
    } else {
        cp(w, &device.pipeline_quantize_q8_1_x4, "quantize_q8_1_x4", vulkan_shaders.quantize_q8_1_x4_data, 2, @sizeOf(ggml.vulkan.push.QuantizeQ81), .{ 32 * device.subgroup_size / 8, 1, 1 }, &.{device.subgroup_size}, 1, false);
    }

    for (0..ggml.vulkan.device.p021_max_gqa_ratio) |i| {
        const spec = [_]u32{ device.subgroup_size, @intCast(i + 1) };
        if (device.subgroup_arithmetic and device.subgroup_require_full_support) {
            var buf: [64]u8 = undefined;
            const name = std.fmt.bufPrint(&buf, "mul_mat_vec_p021_f16_f32{d}", .{i + 1}) catch unreachable;
            w.create(&device.pipeline_mul_mat_vec_p021_f16_f32[i], name, .{ .spv = vulkan_shaders.mul_mat_vec_p021_f16_f32_subgroup_add_data, .parameter_count = mul_mat_vec_num_bindings, .push_constant_size = @sizeOf(ggml.vulkan.push.MatVecP021), .wg_denoms = .{ 1, 1, 1 }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = true });
        } else {
            w.createFmt(&device.pipeline_mul_mat_vec_p021_f16_f32[i], "mul_mat_vec_p021_f16_f32{d}", .{i + 1}, .{ .spv = vulkan_shaders.mul_mat_vec_p021_f16_f32_data, .parameter_count = mul_mat_vec_num_bindings, .push_constant_size = @sizeOf(ggml.vulkan.push.MatVecP021), .wg_denoms = .{ 1, 1, 1 }, .spec = &spec, .disable_robustness = true });
        }
    }
    cp(w, &device.pipeline_mul_mat_vec_nc_f16_f32, "mul_mat_vec_nc_f16_f32", vulkan_shaders.mul_mat_vec_nc_f16_f32_data, mul_mat_vec_num_bindings, @sizeOf(ggml.vulkan.push.MatVecNc), .{ 1, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_norm_f32, "norm_f32", vulkan_shaders.norm_f32_data, 2, pcu, .{ 1, 1, 1 }, &.{}, 1, true);
    cp(w, &device.pipeline_group_norm_f32, "group_norm_f32", vulkan_shaders.group_norm_f32_data, 2, pco, .{ 1, 1, 1 }, &.{}, 1, false);

    const rms_subgroups = (device.vendor_id == ggml.vulkan.common.vendor_id.intel or device.vendor_id == ggml.vulkan.common.vendor_id.nvidia or device.vendor_id == ggml.vulkan.common.vendor_id.amd) and
        device.subgroup_arithmetic and device.subgroup_require_full_support;
    const rms_set_rows_block_size: u32 = 128;
    // RMS_SHADER(name)
    const rmsShader = struct {
        fn f(comptime name: []const u8, subgroups: bool) []const u8 {
            return if (subgroups) @field(vulkan_shaders, name ++ "_subgroup_data") else @field(vulkan_shaders, name ++ "_data");
        }
    }.f;
    // the unrolled fixed-count loop variants miscompile on Qualcomm's driver
    const rms_unroll: u32 = @intFromBool(device.driver_id != ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_QUALCOMM_PROPRIETARY);
    // 128/256/512 block sizes, picked by row length
    for (0..3) |i| {
        const block_size = @as(u32, 128) << @intCast(i);
        w.createFmt(&device.pipeline_rms_norm[0][0][i], "rms_norm_f32_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_f32", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 0, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        w.createFmt(&device.pipeline_rms_norm[0][1][i], "rms_norm_mul_f32_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_f32", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        w.createFmt(&device.pipeline_rms_norm[1][0][i], "rms_norm_bf16_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_bf16", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 0, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        w.createFmt(&device.pipeline_rms_norm[1][1][i], "rms_norm_mul_bf16_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_bf16", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        for ([_]u32{ 0, 1 }) |pm| {
            const name = if (pm != 0) "rms_norm_mul_add_mul" else "rms_norm_mul_add";
            w.createFmt(&device.pipeline_rms_norm_mul_add[0][0][pm][i], "{s}_f32_{d}", .{ name, block_size }, .{ .spv = rmsShader("rms_norm_mul_add_f32", rms_subgroups), .parameter_count = 5, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, pm, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
            w.createFmt(&device.pipeline_rms_norm_mul_add[1][0][pm][i], "{s}_bf16_f32_{d}", .{ name, block_size }, .{ .spv = rmsShader("rms_norm_mul_add_bf16_f32", rms_subgroups), .parameter_count = 5, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, pm, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
            w.createFmt(&device.pipeline_rms_norm_mul_add[1][1][pm][i], "{s}_bf16_bf16_{d}", .{ name, block_size }, .{ .spv = rmsShader("rms_norm_mul_add_bf16_bf16", rms_subgroups), .parameter_count = 5, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, pm, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        }
    }
    cp(w, &device.pipeline_rms_norm_mul_add_partials_f32, "rms_norm_mul_add_partials_f32", vulkan_shaders.rms_norm_mul_add_partials_f32_data, 6, pcb, .{ 1, 1, 1 }, &.{ 0, 1, 0 }, 1, true);
    cp(w, &device.pipeline_rms_norm_mul_add_mul_partials_f32, "rms_norm_mul_add_mul_partials_f32", vulkan_shaders.rms_norm_mul_add_partials_f32_data, 6, pcb, .{ 1, 1, 1 }, &.{ 0, 1, 1 }, 1, true);
    w.create(&device.pipeline_rms_norm_set_rows_f32_f32, "rms_norm_set_rows_f32_f32", .{ .spv = rmsShader("rms_norm_set_rows_f32_f32", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 0, 0, rms_set_rows_block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
    w.create(&device.pipeline_rms_norm_set_rows_f32_f16, "rms_norm_set_rows_f32_f16", .{ .spv = rmsShader("rms_norm_set_rows_f32_f16", rms_subgroups), .parameter_count = 4, .push_constant_size = pcb, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 0, 0, rms_set_rows_block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
    cp(w, &device.pipeline_rms_norm_partials_f32, "rms_norm_partials_f32", vulkan_shaders.rms_norm_partials_f32_data, 4, pcb, .{ 1, 1, 1 }, &.{ 0, 0 }, 1, true);
    cp(w, &device.pipeline_rms_norm_mul_partials_f32, "rms_norm_mul_partials_f32", vulkan_shaders.rms_norm_partials_f32_data, 4, pcb, .{ 1, 1, 1 }, &.{ 0, 1 }, 1, true);

    if (@sizeOf(ggml.vulkan.push.RmsNormMulRope) <= device.properties.limits.maxPushConstantsSize) {
        for (0..3) |i| {
            const block_size = @as(u32, 128) << @intCast(i);
            w.createFmt(&device.pipeline_rms_norm_mul_rope_f32_f32[i], "rms_norm_mul_rope_f32_f32_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_mul_rope_f32_f32", rms_subgroups), .parameter_count = 7, .push_constant_size = @sizeOf(ggml.vulkan.push.RmsNormMulRope), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
            w.createFmt(&device.pipeline_rms_norm_mul_rope_f32_f16[i], "rms_norm_mul_rope_f32_f16_{d}", .{block_size}, .{ .spv = rmsShader("rms_norm_mul_rope_f32_f16", rms_subgroups), .parameter_count = 7, .push_constant_size = @sizeOf(ggml.vulkan.push.RmsNormMulRope), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 0, 1, 0, block_size, rms_unroll }, .disable_robustness = true, .require_full_subgroups = rms_subgroups });
        }
    }

    cp(w, &device.pipeline_rms_norm_back_f32, "rms_norm_back_f32", vulkan_shaders.rms_norm_back_f32_data, 3, pco, .{ 1, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_l2_norm_f32, "l2_norm_f32", vulkan_shaders.l2_norm_f32_data, 2, pcu, .{ 1, 1, 1 }, &.{}, 1, true);

    inline for (.{ "", "contig_" }) |pre| {
        inline for (.{ "32", "f32_f16", "16", "f16_f32", "f32_bf16", "bf16_f32", "bf16_f16", "8", "f8_e4m3_f16", "i32_f32", "f32_i32" }) |pair| {
            const name = pre ++ "cpy_" ++ pair;
            cp(w, &@field(device, "pipeline_" ++ pre ++ "cpy_" ++ pair), name, @field(vulkan_shaders, name ++ "_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        }
    }

    inline for (.{ "32", "16", "f32_f16", "02_32", "02_16" }) |sfx| {
        const name = "cpy_transpose_" ++ sfx;
        cp(w, &@field(device, "pipeline_" ++ name), name, @field(vulkan_shaders, name ++ "_data"), 2, pcu, .{ 1, 1, 1 }, &.{}, 1, false);
    }

    inline for (.{ .{ ggml.impl.ggml_c.GGML_TYPE_Q1_0, "q1_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q2_0, "q2_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q4_0, "q4_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q4_1, "q4_1" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q5_0, "q5_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q5_1, "q5_1" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q8_0, "q8_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, "iq4_nl" } }) |q| {
        const name = "cpy_f32_" ++ q[1];
        cp(w, &device.pipeline_cpy_f32_quant[q[0]], name, @field(vulkan_shaders, name ++ "_data"), 2, pcu, .{ 32, 1, 1 }, &.{}, 1, false);
    }

    setRows(w, 0, "f32", "_i32");
    setRows(w, 0, "f32", "_i64");
    setRows(w, 1, "f16", "_i32");
    setRows(w, 1, "f16", "_i64");

    inline for (.{ .{ ggml.impl.ggml_c.GGML_TYPE_Q1_0, "q1_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q2_0, "q2_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q4_0, "q4_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q4_1, "q4_1" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q5_0, "q5_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q5_1, "q5_1" }, .{ ggml.impl.ggml_c.GGML_TYPE_Q8_0, "q8_0" }, .{ ggml.impl.ggml_c.GGML_TYPE_IQ4_NL, "iq4_nl" } }) |q| {
        const name = "cpy_" ++ q[1] ++ "_f32";
        cp(w, &device.pipeline_cpy_quant_f32[q[0]], name, @field(vulkan_shaders, name ++ "_data"), 2, pcu, .{ @intCast(ggml.types.ggml_blck_size(q[0])), 1, 1 }, &.{}, 1, false);
    }

    // CREATE_BINARY(name, namemod, spec, bindings)
    inline for (.{
        .{ "add", "", 0, 4 },     .{ "add", "_norepeat", 1, 4 },
        .{ "sub", "", 0, 3 },     .{ "sub", "_norepeat", 1, 3 },
        .{ "mul", "", 0, 3 },     .{ "mul", "_norepeat", 1, 3 },
        .{ "div", "", 0, 3 },     .{ "div", "_norepeat", 1, 3 },
        .{ "add_rms", "", 0, 4 }, .{ "add_rms", "_norepeat", 1, 4 },
    }) |b| {
        const table = &@field(device, "pipeline_" ++ b[0] ++ b[1]);
        const data = @field(vulkan_shaders, b[0] ++ "_data");
        for (0..2) |s0| for (0..2) |s1| for (0..2) |dd| {
            const sfx = [2][]const u8{ "_f32", "_f16" };
            w.createFmt(&table[s0][s1][dd], "{s}{s}{s}{s}{s}", .{ b[0], sfx[s0], sfx[s1], sfx[dd], b[1] }, .{ .spv = data[s0][s1][dd], .parameter_count = b[3], .push_constant_size = pcb, .wg_denoms = .{ 512, 1, 1 }, .spec = &.{b[2]} });
        };
    }

    // CREATE_BINARY_BF16(name, namemod, spec, bindings)
    inline for (.{
        .{ "add", "", 0, 4 }, .{ "add", "_norepeat", 1, 4 },
        .{ "sub", "", 0, 3 }, .{ "sub", "_norepeat", 1, 3 },
        .{ "mul", "", 0, 3 }, .{ "mul", "_norepeat", 1, 3 },
        .{ "div", "", 0, 3 }, .{ "div", "_norepeat", 1, 3 },
    }) |b| {
        const table = &@field(device, "pipeline_" ++ b[0] ++ b[1]);
        w.create(&table[2][0][2], b[0] ++ "_bf16_f32_bf16" ++ b[1], .{ .spv = @field(vulkan_shaders, b[0] ++ "_bf16_f32_bf16_data"), .parameter_count = b[3], .push_constant_size = pcb, .wg_denoms = .{ 512, 1, 1 }, .spec = &.{b[2]} });
        w.create(&table[2][2][2], b[0] ++ "_bf16_bf16_bf16" ++ b[1], .{ .spv = @field(vulkan_shaders, b[0] ++ "_bf16_bf16_bf16_data"), .parameter_count = b[3], .push_constant_size = pcb, .wg_denoms = .{ 512, 1, 1 }, .spec = &.{b[2]} });
    }

    if (device.multi_add) {
        for (0..ggml.vulkan.pipeline.max_fused_adds) |i| {
            const spec = [_]u32{@intCast(i + 2)};
            w.createFmt(&device.pipeline_multi_add[i], "multi_add_f32_{d}", .{i + 1}, .{ .spv = vulkan_shaders.multi_add_f32_data, .parameter_count = ggml.vulkan.pipeline.max_parameter_count, .push_constant_size = @sizeOf(ggml.vulkan.push.MultiAdd), .wg_denoms = .{ 512, 1, 1 }, .spec = &spec });
            w.createFmt(&device.pipeline_multi_add_rms[i], "multi_add_rms_f32_{d}", .{i + 1}, .{ .spv = vulkan_shaders.multi_add_rms_f32_data, .parameter_count = ggml.vulkan.pipeline.max_parameter_count, .push_constant_size = @sizeOf(ggml.vulkan.push.MultiAdd), .wg_denoms = .{ 512, 1, 1 }, .spec = &spec });
        }
    }

    cp(w, &device.pipeline_add_id_f32, "add_id_f32", vulkan_shaders.add_id_f32_data, 4, @sizeOf(ggml.vulkan.push.AddId), .{ 1, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_acc_f32, "acc_f32", vulkan_shaders.acc_f32_data, 3, pcb, .{ 512, 1, 1 }, &.{ 0, 1 }, 1, false);
    cp(w, &device.pipeline_set_f32, "set_f32", vulkan_shaders.acc_f32_data, 3, pcb, .{ 512, 1, 1 }, &.{ 0, 0 }, 1, false);

    inline for (.{ "i8", "i16", "i32" }) |ty| {
        cp(w, &@field(device, "pipeline_concat_" ++ ty), "concat_" ++ ty, @field(vulkan_shaders, "concat_" ++ ty ++ "_data"), 3, pcb, .{ 512, 1, 1 }, &.{}, 1, false);
    }
    inline for (.{ "i8", "i16", "i32" }) |ty| {
        cp(w, &@field(device, "pipeline_concat_transpose_" ++ ty), "concat_transpose_" ++ ty, @field(vulkan_shaders, "concat_transpose_" ++ ty ++ "_data"), 3, pcb, .{ 32, 32, 1 }, &.{}, 1, false);
    }
    cp(w, &device.pipeline_concat_i64, "concat_i64", vulkan_shaders.concat_i64_data, 3, pcb, .{ 512, 1, 1 }, &.{}, 1, false);

    const pcup = @sizeOf(ggml.vulkan.push.Upscale);
    cp(w, &device.pipeline_upscale_nearest_f32, "upscale_f32", vulkan_shaders.upscale_f32_data, 2, pcup, .{ 512, 1, 1 }, &.{ggml.impl.ggml_c.GGML_SCALE_MODE_NEAREST}, 1, false);
    cp(w, &device.pipeline_upscale_bilinear_f32, "upscale_f32", vulkan_shaders.upscale_f32_data, 2, pcup, .{ 512, 1, 1 }, &.{ggml.impl.ggml_c.GGML_SCALE_MODE_BILINEAR}, 1, false);
    cp(w, &device.pipeline_upscale_bicubic_f32, "upscale_f32", vulkan_shaders.upscale_f32_data, 2, pcup, .{ 512, 1, 1 }, &.{ggml.impl.ggml_c.GGML_SCALE_MODE_BICUBIC}, 1, false);
    cp(w, &device.pipeline_upscale_bilinear_antialias_f32, "upscale_f32", vulkan_shaders.upscale_f32_data, 2, pcup, .{ 512, 1, 1 }, &.{ggml.impl.ggml_c.GGML_SCALE_MODE_BILINEAR | ggml.impl.ggml_c.GGML_SCALE_FLAG_ANTIALIAS}, 1, false);

    cp(w, &device.pipeline_mul_mat_scale_f32, "mul_mat_scale_f32", vulkan_shaders.mul_mat_scale_f32_data, 3, @sizeOf(ggml.vulkan.push.MulMatScale), .{ 256, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_pad_f32, "pad_f32", vulkan_shaders.pad_f32_data, 2, @sizeOf(ggml.vulkan.push.Pad), .{ 512, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_pad_reflect_1d_f32, "pad_reflect_1d_f32", vulkan_shaders.pad_reflect_1d_f32_data, 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_roll_f32, "roll_f32", vulkan_shaders.roll_f32_data, 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_repeat_i32, "repeat_i32", vulkan_shaders.repeat_i32_data, 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_repeat_back_f32, "repeat_back_f32", vulkan_shaders.repeat_back_f32_data, 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_repeat_i16, "repeat_i16", vulkan_shaders.repeat_i16_data, 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);

    // CREATE_UNARY(name)
    inline for (.{ "scale", "log", "sqr", "sqrt", "sin", "cos", "clamp", "leaky_relu" }) |op| {
        cp(w, &@field(device, "pipeline_" ++ op)[0], op ++ "_f32", @field(vulkan_shaders, op ++ "_f32_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        cp(w, &@field(device, "pipeline_" ++ op)[1], op ++ "_f16", @field(vulkan_shaders, op ++ "_f16_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        cp(w, &@field(device, "pipeline_" ++ op)[2], op ++ "_bf16", @field(vulkan_shaders, op ++ "_bf16_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
    }

    // CREATE_COPY_OP(name): the op only moves bits, so bf16 takes the 16-bit pipeline.
    inline for (.{ "tri", "diag" }) |op| {
        cp(w, &@field(device, "pipeline_" ++ op)[0], op ++ "_32", @field(vulkan_shaders, op ++ "_32_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        cp(w, &@field(device, "pipeline_" ++ op)[1], op ++ "_16", @field(vulkan_shaders, op ++ "_16_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        @field(device, "pipeline_" ++ op)[2] = @field(device, "pipeline_" ++ op)[1];
    }

    // CREATE_UNARY_OP(name, op)
    inline for (.{
        .{ "elu", ggml.impl.ggml_c.GGML_UNARY_OP_ELU },                 .{ "gelu", ggml.impl.ggml_c.GGML_UNARY_OP_GELU },
        .{ "gelu_erf", ggml.impl.ggml_c.GGML_UNARY_OP_GELU_ERF },       .{ "gelu_quick", ggml.impl.ggml_c.GGML_UNARY_OP_GELU_QUICK },
        .{ "silu", ggml.impl.ggml_c.GGML_UNARY_OP_SILU },               .{ "relu", ggml.impl.ggml_c.GGML_UNARY_OP_RELU },
        .{ "xielu", ggml.impl.ggml_c.GGML_UNARY_OP_XIELU },             .{ "neg", ggml.impl.ggml_c.GGML_UNARY_OP_NEG },
        .{ "tanh", ggml.impl.ggml_c.GGML_UNARY_OP_TANH },               .{ "sigmoid", ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID },
        .{ "hardsigmoid", ggml.impl.ggml_c.GGML_UNARY_OP_HARDSIGMOID }, .{ "hardswish", ggml.impl.ggml_c.GGML_UNARY_OP_HARDSWISH },
        .{ "abs", ggml.impl.ggml_c.GGML_UNARY_OP_ABS },                 .{ "softplus", ggml.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS },
        .{ "step", ggml.impl.ggml_c.GGML_UNARY_OP_STEP },               .{ "round", ggml.impl.ggml_c.GGML_UNARY_OP_ROUND },
        .{ "ceil", ggml.impl.ggml_c.GGML_UNARY_OP_CEIL },               .{ "floor", ggml.impl.ggml_c.GGML_UNARY_OP_FLOOR },
        .{ "trunc", ggml.impl.ggml_c.GGML_UNARY_OP_TRUNC },             .{ "sgn", ggml.impl.ggml_c.GGML_UNARY_OP_SGN },
        .{ "exp", ggml.impl.ggml_c.GGML_UNARY_OP_EXP },                 .{ "expm1", ggml.impl.ggml_c.GGML_UNARY_OP_EXPM1 },
    }) |u| {
        const name = u[0];
        const slot = &device.pipeline_unary[@intCast(u[1])];
        cp(w, &slot[0], name ++ "_f32", @field(vulkan_shaders, name ++ "_f32_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        cp(w, &slot[1], name ++ "_f16", @field(vulkan_shaders, name ++ "_f16_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
        cp(w, &slot[2], name ++ "_bf16", @field(vulkan_shaders, name ++ "_bf16_data"), 2, pcu, .{ 512, 1, 1 }, &.{}, 1, false);
    }

    // CREATE_UNARY_MUL(name, idx); spec constants: {norepeat, op_on_b}
    inline for (.{ "gelu", "sigmoid", "silu", "softplus" }, 0..) |op, idx| {
        for (0..3) |dt| {
            const data = if (dt == 2) @field(vulkan_shaders, op ++ "_mul_bf16_data") else if (dt != 0) @field(vulkan_shaders, op ++ "_mul_f16_data") else @field(vulkan_shaders, op ++ "_mul_f32_data");
            const dts: []const u8 = if (dt == 2) "bf16" else if (dt != 0) "f16" else "f32";
            for (0..2) |ob| for (0..2) |nr| {
                const spec = [_]u32{ @intCast(nr), @intCast(ob) };
                w.createFmt(&device.pipeline_unary_mul[idx][dt][nr][ob], "{s}_mul{s}_{s}{s}", .{ op, if (ob != 0) "_b" else "", dts, if (nr != 0) "_norepeat" else "" }, .{ .spv = data, .parameter_count = 3, .push_constant_size = pcb, .wg_denoms = .{ 512, 1, 1 }, .spec = &spec });
            };
        }
    }

    cp(w, &device.pipeline_arange_f32, "arange_f32", vulkan_shaders.arange_f32_data, 1, pco, .{ 512, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_fill_f32, "fill_f32", vulkan_shaders.fill_f32_data, 1, pco, .{ 512, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_fill_f16, "fill_f16", vulkan_shaders.fill_f16_data, 1, pco, .{ 512, 1, 1 }, &.{}, 1, false);

    if (device.shader_clock) {
        cp(w, &device.pipeline_sleep, "sleep", vulkan_shaders.sleep_data, 1, @sizeOf(ggml.vulkan.push.Sleep), .{ 1, 1, 1 }, &.{}, 1, false);
    }

    // CREATE_GLU(name, op)
    inline for (.{
        .{ "geglu", ggml.impl.ggml_c.GGML_GLU_OP_GEGLU },               .{ "reglu", ggml.impl.ggml_c.GGML_GLU_OP_REGLU },
        .{ "swiglu", ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU },             .{ "swiglu_oai", ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI },
        .{ "swiglu_clamp", ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_CLAMP }, .{ "geglu_erf", ggml.impl.ggml_c.GGML_GLU_OP_GEGLU_ERF },
        .{ "geglu_quick", ggml.impl.ggml_c.GGML_GLU_OP_GEGLU_QUICK },
    }) |g| {
        const op = g[0];
        const slot = &device.pipeline_glu[@intCast(g[1])];
        cp(w, &slot[0], op ++ "_f32", @field(vulkan_shaders, op ++ "_f32_data"), 3, @sizeOf(ggml.vulkan.push.Glu), .{ 512, 1, 1 }, &.{}, 1, true);
        cp(w, &slot[1], op ++ "_f16", @field(vulkan_shaders, op ++ "_f16_data"), 3, @sizeOf(ggml.vulkan.push.Glu), .{ 512, 1, 1 }, &.{}, 1, true);
        cp(w, &slot[2], op ++ "_bf16", @field(vulkan_shaders, op ++ "_bf16_data"), 3, @sizeOf(ggml.vulkan.push.Glu), .{ 512, 1, 1 }, &.{}, 1, true);
    }

    cp(w, &device.pipeline_silu_back_f32, "silu_back_f32", vulkan_shaders.silu_back_f32_data, 3, pco, .{ 512, 1, 1 }, &.{}, 1, false);

    const pcsm = @sizeOf(ggml.vulkan.push.SoftMax);
    const sg = device.subgroup_size;
    cp(w, &device.pipeline_soft_max_f32, "soft_max_f32", vulkan_shaders.soft_max_f32_data, 4, pcsm, .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_soft_max_f32_wg512, "soft_max_f32_wg512", vulkan_shaders.soft_max_f32_data, 4, pcsm, .{ 1, 1, 1 }, &.{512}, 1, false);
    cp(w, &device.pipeline_soft_max_f32_f16, "soft_max_f32_f16", vulkan_shaders.soft_max_f32_f16_data, 4, pcsm, .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_soft_max_f32_f16_wg512, "soft_max_f32_f16_wg512", vulkan_shaders.soft_max_f32_f16_data, 4, pcsm, .{ 1, 1, 1 }, &.{512}, 1, false);
    cp(w, &device.pipeline_soft_max_short_f32, "soft_max_short_f32", vulkan_shaders.soft_max_short_f32_data, 4, pcsm, .{ 256, 1, 1 }, &.{256}, 1, false);
    cp(w, &device.pipeline_soft_max_short_f32_f16, "soft_max_short_f32_f16", vulkan_shaders.soft_max_short_f32_f16_data, 4, pcsm, .{ 256, 1, 1 }, &.{256}, 1, false);
    cp(w, &device.pipeline_soft_max_back_f32, "soft_max_back_f32", vulkan_shaders.soft_max_back_f32_data, 3, pco, .{ 1, 1, 1 }, &.{sg}, 1, true);

    inline for (.{ "", "_f16" }) |sfx| {
        inline for (.{ "1", "2", "3" }) |n| {
            const name = "soft_max_large" ++ n ++ "_f32" ++ sfx;
            cp(w, &@field(device, "pipeline_" ++ name), name, @field(vulkan_shaders, name ++ "_data"), 6, pcsm, .{ 1, 1, 1 }, &.{ 128, 4 }, 1, true);
        }
    }

    const pcr = @sizeOf(ggml.vulkan.push.Rope);
    inline for (.{ "rope_norm_f32", "rope_neox_f32", "rope_multi_f32", "rope_vision_f32", "rope_norm_f16", "rope_neox_f16", "rope_multi_f16", "rope_vision_f16", "rope_norm_f32_f16", "rope_neox_f32_f16", "rope_multi_f32_f16" }) |name| {
        cp(w, &@field(device, "pipeline_" ++ name), name, @field(vulkan_shaders, name ++ "_data"), 5, pcr, .{ 1, 512, 1 }, &.{}, 1, false);
    }

    const pcas = @sizeOf(ggml.vulkan.push.Argsort);
    const shmem = device.properties.limits.maxComputeSharedMemorySize;
    for (0..ggml.vulkan.device.num_argsort_pipelines) |iu| {
        const i: u32 = @intCast(iu);
        var block_size: u32 = @as(u32, 1) << @intCast(@min(i, device.max_workgroup_size_log2));
        if (i <= device.max_workgroup_size_log2 and 2 * @sizeOf(c_int) * block_size <= shmem) {
            const ncols_padded_log2 = i;
            const spec = [_]u32{ block_size, ncols_padded_log2 };
            w.createFmt(&device.pipeline_argsort_f32[iu], "argsort_f32_{d}", .{i}, .{ .spv = vulkan_shaders.argsort_f32_data, .parameter_count = 3, .push_constant_size = pcas, .wg_denoms = .{ block_size, 1, 1 }, .spec = &spec, .disable_robustness = true });
        }
        const wg_unroll_factor: u32 = if (block_size > 1) 2 else 1;
        block_size /= wg_unroll_factor;
        const spec = [_]u32{ block_size, wg_unroll_factor };
        w.createFmt(&device.pipeline_argsort_large_f32[iu], "argsort_large_f32_{d}", .{i}, .{ .spv = vulkan_shaders.argsort_large_f32_data, .parameter_count = 3, .push_constant_size = pcas, .wg_denoms = .{ block_size * wg_unroll_factor, 1, 1 }, .spec = &spec, .disable_robustness = true });
    }

    for (0..ggml.vulkan.device.num_topk_pipelines) |iu| {
        const i: u32 = @intCast(iu);
        const block_size: u32 = @as(u32, 1) << @intCast(i);
        const ncols_padded_log2 = i;
        if (i <= device.max_workgroup_size_log2) {
            const nary_shmem = 2 * @sizeOf(c_int) * block_size +
                @sizeOf(c_int) * sg +
                2 * @sizeOf(c_int) +
                2 * (block_size / sg) * @sizeOf(c_int);
            if (device.subgroup_arithmetic and device.subgroup_require_full_support and device.subgroup_shuffle and device.subgroup_ballot and nary_shmem <= shmem) {
                const spec = [_]u32{ block_size, sg, device.subgroup_size_log2 };
                w.createFmt(&device.pipeline_topk_f32[iu], "topk_f32_{d}", .{i}, .{ .spv = vulkan_shaders.topk_nary_search_f32_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.Topk), .wg_denoms = .{ block_size, 1, 1 }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
            } else if (2 * @sizeOf(c_int) * block_size <= shmem) {
                const spec = [_]u32{ block_size, ncols_padded_log2 };
                w.createFmt(&device.pipeline_topk_f32[iu], "topk_f32_{d}", .{i}, .{ .spv = vulkan_shaders.topk_argsort_f32_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.Topk), .wg_denoms = .{ block_size, 1, 1 }, .spec = &spec, .disable_robustness = true });
            }
        }
    }

    // large-k fallback: one workgroup per row, radix-select instead of a full sort. The QSA
    // variant (spec constant 1) additionally gathers the qwen4 indexer input on the fly.
    {
        const radix_block_size: u32 = @as(u32, 1) << @intCast(@min(10, device.max_workgroup_size_log2));
        const pctr = @sizeOf(ggml.vulkan.push.TopkRadix);
        // the bucket scan needs one invocation per radix bucket
        if (radix_block_size >= 256) {
            if (device.subgroup_arithmetic and device.subgroup_require_full_support) {
                w.create(&device.pipeline_topk_radix_f32, "topk_radix_f32", .{ .spv = vulkan_shaders.topk_radix_select_f32_subgroup_data, .parameter_count = 5, .push_constant_size = pctr, .wg_denoms = .{ radix_block_size, 1, 1 }, .spec = &.{ radix_block_size, 0, device.subgroup_size }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
                w.create(&device.pipeline_topk_radix_qsa, "topk_radix_qsa", .{ .spv = vulkan_shaders.topk_radix_select_f32_subgroup_data, .parameter_count = 5, .push_constant_size = pctr, .wg_denoms = .{ radix_block_size, 1, 1 }, .spec = &.{ radix_block_size, 1, device.subgroup_size }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
            } else {
                cp(w, &device.pipeline_topk_radix_f32, "topk_radix_f32", vulkan_shaders.topk_radix_select_f32_data, 5, pctr, .{ radix_block_size, 1, 1 }, &.{ radix_block_size, 0 }, 1, true);
                cp(w, &device.pipeline_topk_radix_qsa, "topk_radix_qsa", vulkan_shaders.topk_radix_select_f32_data, 5, pctr, .{ radix_block_size, 1, 1 }, &.{ radix_block_size, 1 }, 1, true);
            }
        }
    }

    cp(w, &device.pipeline_argmax_f32, "argmax_f32", vulkan_shaders.argmax_f32_data, 2, pco, .{ 1, 1, 1 }, &.{sg}, 1, false);

    cp(w, &device.pipeline_sum_rows_f32, "sum_rows_f32", vulkan_shaders.sum_rows_f32_data, 2, @sizeOf(ggml.vulkan.push.SumRows), .{ 1, 1, 1 }, &.{sg}, 1, true);
    cp(w, &device.pipeline_sum_rows_short_f32, "sum_rows_short_f32", vulkan_shaders.sum_rows_short_f32_data, 2, @sizeOf(ggml.vulkan.push.SumRows), .{ 256, 1, 1 }, &.{256}, 1, true);
    cp(w, &device.pipeline_cross_entropy_loss_f32, "cross_entropy_loss_f32", vulkan_shaders.cross_entropy_loss_f32_data, 3, pco, .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_cross_entropy_loss_f32_wg512, "cross_entropy_loss_f32_wg512", vulkan_shaders.cross_entropy_loss_f32_data, 3, pco, .{ 1, 1, 1 }, &.{512}, 1, false);
    cp(w, &device.pipeline_cross_entropy_loss_back_f32, "cross_entropy_loss_back_f32", vulkan_shaders.cross_entropy_loss_back_f32_data, 4, pco, .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_cross_entropy_loss_back_f32_wg512, "cross_entropy_loss_back_f32_wg512", vulkan_shaders.cross_entropy_loss_back_f32_data, 4, pco, .{ 1, 1, 1 }, &.{512}, 1, false);
    // Intel Windows driver in range [32.0.101.8509, 32.0.101.8860) will
    // crash when using fwht kernels so we gate that here
    const can_use_fwht = device.driver_id != ggml.vulkan.common.vulkan_c.VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS or
        !intelWindowsDriverInRange(device.properties.driverVersion, 101, 8509, 101, 8860);
    if (can_use_fwht) {
        const D = ggml.vulkan.device;
        const use_subgroup = device.subgroup_basic and device.subgroup_shuffle;
        const sg1 = @max(device.subgroup_size, 1);
        const fwht_ns = [_]u32{ 64, 128, 256, 512, 1024, 2048, 4096, 8192 };
        const pcf = @sizeOf(ggml.vulkan.push.Fwht);
        for (fwht_ns, 0..) |n, idx| {
            const wide = n > D.fwht_max_subgroup_n or n / sg1 > D.fwht_max_subgroup_el_w;
            if (use_subgroup and !wide) {
                if (sg <= n) {
                    w.create(&device.pipeline_fwht_f32[idx], "fwht_f32", .{ .spv = vulkan_shaders.fwht_f32_data, .parameter_count = 2, .push_constant_size = pcf, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ sg, n, D.fwht_rows }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
                    w.create(&device.pipeline_fwht_f16[idx], "fwht_f16", .{ .spv = vulkan_shaders.fwht_f16_data, .parameter_count = 2, .push_constant_size = pcf, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ sg, n, D.fwht_rows }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
                    device.fwht_rows_per_wg[idx] = D.fwht_rows;
                }
            } else {
                // wide blocks trade rows per workgroup for a smaller register block
                const block_size: u32 = if (wide) @min(n, 256) else @min(sg1, n);
                const rows: u32 = if (wide) 1 else D.fwht_rows;
                if (@as(u64, rows) * n * @sizeOf(f32) <= device.properties.limits.maxComputeSharedMemorySize and
                    block_size * rows <= device.properties.limits.maxComputeWorkGroupInvocations)
                {
                    cp(w, &device.pipeline_fwht_f32[idx], "fwht_shmem_f32", vulkan_shaders.fwht_shmem_f32_data, 2, pcf, .{ 1, 1, 1 }, &.{ block_size, n, rows }, 1, false);
                    cp(w, &device.pipeline_fwht_f16[idx], "fwht_shmem_f16", vulkan_shaders.fwht_shmem_f16_data, 2, pcf, .{ 1, 1, 1 }, &.{ block_size, n, rows }, 1, false);
                    device.fwht_rows_per_wg[idx] = rows;
                }
            }
        }
    }

    const cumsum_elem_per_thread: u32 = if (device.vendor_id == ggml.vulkan.common.vendor_id.amd or device.vendor_id == ggml.vulkan.common.vendor_id.intel) 2 else 4;
    const pcsr = @sizeOf(ggml.vulkan.push.SumRows);
    w.create(&device.pipeline_cumsum_f32, "cumsum_f32", .{ .spv = vulkan_shaders.cumsum_f32_data, .parameter_count = 2, .push_constant_size = pcsr, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 256, sg, cumsum_elem_per_thread }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
    w.create(&device.pipeline_cumsum_small_f32, "cumsum_f32", .{ .spv = vulkan_shaders.cumsum_f32_data, .parameter_count = 2, .push_constant_size = pcsr, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 128, sg, 1 }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
    w.create(&device.pipeline_cumsum_multipass1_f32, "cumsum_multipass1_f32", .{ .spv = vulkan_shaders.cumsum_multipass1_f32_data, .parameter_count = 3, .push_constant_size = pcsr, .wg_denoms = .{ 256, 1, 1 }, .spec = &.{ 256, sg }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
    w.create(&device.pipeline_cumsum_multipass2_f32, "cumsum_multipass2_f32", .{ .spv = vulkan_shaders.cumsum_multipass2_f32_data, .parameter_count = 3, .push_constant_size = pcsr, .wg_denoms = .{ 256, 1, 1 }, .spec = &.{ 256, sg }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });

    cp(w, &device.pipeline_count_equal_i32, "count_equal_i32", vulkan_shaders.count_equal_i32_data, 3, pco, .{ 512, 1, 1 }, &.{sg}, 1, false);

    if (device.subgroup_arithmetic and device.subgroup_vote and device.subgroup_require_full_support) {
        w.create(&device.pipeline_count_experts, "count_experts", .{ .spv = vulkan_shaders.count_experts_subgroup_data, .parameter_count = 3, .push_constant_size = @sizeOf(ggml.vulkan.push.CountExperts), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{}, .disable_robustness = true, .require_full_subgroups = true });
    } else {
        cp(w, &device.pipeline_count_experts, "count_experts", vulkan_shaders.count_experts_data, 3, @sizeOf(ggml.vulkan.push.CountExperts), .{ 1, 1, 1 }, &.{}, 1, true);
    }

    // comb holds a token's 4x4 matrix in one 16-lane slice of a subgroup, so it
    // needs at least 16 lanes, pinned to a known size.
    if (device.subgroup_basic and device.subgroup_shuffle and device.subgroup_require_full_support and device.subgroup_size >= 16) {
        const tokens_per_workgroup = 4 * (device.subgroup_size / 16);
        w.create(&device.pipeline_dsv4_hc_comb_f32, "dsv4_hc_comb_f32", .{ .spv = vulkan_shaders.dsv4_hc_comb_f32_data, .parameter_count = 4, .push_constant_size = @sizeOf(ggml.vulkan.push.Dsv4HcComb), .wg_denoms = .{ tokens_per_workgroup, 1, 1 }, .spec = &.{device.subgroup_size}, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
    }

    cp(w, &device.pipeline_dsv4_hc_pre_f32, "dsv4_hc_pre_f32", vulkan_shaders.dsv4_hc_pre_f32_data, 3, @sizeOf(ggml.vulkan.push.Dsv4HcPre), .{ 256, 1, 1 }, &.{ 256, 0 }, 1, false);
    cp(w, &device.pipeline_dsv4_hc_pre_gated_f32, "dsv4_hc_pre_gated_f32", vulkan_shaders.dsv4_hc_pre_f32_data, 3, @sizeOf(ggml.vulkan.push.Dsv4HcPre), .{ 256, 1, 1 }, &.{ 256, 1 }, 1, false);
    cp(w, &device.pipeline_dsv4_hc_post_f32, "dsv4_hc_post_f32", vulkan_shaders.dsv4_hc_post_f32_data, 5, @sizeOf(ggml.vulkan.push.Dsv4HcPost), .{ 256, 1, 1 }, &.{ 256, 1 }, 1, false);
    cp(w, &device.pipeline_dsv4_hc_post_nocomb_f32, "dsv4_hc_post_nocomb_f32", vulkan_shaders.dsv4_hc_post_f32_data, 5, @sizeOf(ggml.vulkan.push.Dsv4HcPost), .{ 256, 1, 1 }, &.{ 256, 0 }, 1, false);

    const top_k_mask_wg = @min(@min(@as(u32, 256), device.properties.limits.maxComputeWorkGroupInvocations), device.properties.limits.maxComputeWorkGroupSize[0]);
    cp(w, &device.pipeline_top_k_mask_f16, "top_k_mask_f16", vulkan_shaders.top_k_mask_f16_data, 6, @sizeOf(ggml.vulkan.push.TopKMask), .{ 1, 1, 1 }, &.{top_k_mask_wg}, 1, false);
    cp(w, &device.pipeline_top_k_mask_f32, "top_k_mask_f32", vulkan_shaders.top_k_mask_f32_data, 6, @sizeOf(ggml.vulkan.push.TopKMask), .{ 1, 1, 1 }, &.{top_k_mask_wg}, 1, false);

    var sit = device.pipeline_solve_tri_f32.iterator();
    while (sit.next()) |s| {
        const state = s.key_ptr.*;
        // Max number of rows to load at a time, limited by shared memory
        const batch_N: u32 = @intCast(shmem / ((state.N + state.K) * @sizeOf(f32)));
        // Need at least K invocations, and prefer a minimum of 128
        const block_size = @max(128, @as(u32, 1) << @intFromFloat(@ceil(@log2(@as(f32, @floatFromInt(state.K))))));
        cp(w, s.value_ptr, "solve_tri_f32", vulkan_shaders.solve_tri_f32_data, 3, pcb, .{ 1, 1, 1 }, &.{ 0, state.N, state.K, batch_N, block_size }, 1, true);
    }

    const bda = device.shader_int64 and device.buffer_device_address;
    const pcim = @sizeOf(ggml.vulkan.push.Im2col);
    const pcim3 = @sizeOf(ggml.vulkan.push.Im2col3d);
    cp(w, &device.pipeline_im2col_f32, "im2col_f32", if (bda) vulkan_shaders.im2col_f32_bda_data else vulkan_shaders.im2col_f32_data, 2, pcim, .{ 512, 1, 1 }, &.{sg}, 1, true);
    cp(w, &device.pipeline_im2col_3d_f32, "im2col_3d_f32", if (bda) vulkan_shaders.im2col_3d_f32_bda_data else vulkan_shaders.im2col_3d_f32_data, 2, pcim3, .{ 512, 1, 1 }, &.{512}, 1, true);
    cp(w, &device.pipeline_im2col_f32_f16, "im2col_f32_f16", if (bda) vulkan_shaders.im2col_f32_f16_bda_data else vulkan_shaders.im2col_f32_f16_data, 2, pcim, .{ 512, 1, 1 }, &.{sg}, 1, true);
    cp(w, &device.pipeline_im2col_3d_f32_f16, "im2col_3d_f32_f16", if (bda) vulkan_shaders.im2col_3d_f32_f16_bda_data else vulkan_shaders.im2col_3d_f32_f16_data, 2, pcim3, .{ 512, 1, 1 }, &.{512}, 1, true);

    cp(w, &device.pipeline_timestep_embedding_f32, "timestep_embedding_f32", vulkan_shaders.timestep_embedding_f32_data, 2, @sizeOf(ggml.vulkan.push.TimestepEmbedding), .{ 256, 1, 1 }, &.{}, 1, false);

    cp(w, &device.pipeline_conv_transpose_1d_f32, "conv_transpose_1d_f32", vulkan_shaders.conv_transpose_1d_f32_data, 3, @sizeOf(ggml.vulkan.push.ConvTranspose1d), .{ 1, 1, 1 }, &.{}, 1, false);
    inline for (.{ "f32", "f16", "bf16" }) |ty| {
        cp(w, &@field(device, "pipeline_col2im_1d_" ++ ty), "col2im_1d_" ++ ty, @field(vulkan_shaders, "col2im_1d_" ++ ty ++ "_data"), 2, @sizeOf(ggml.vulkan.push.Col2im1d), .{ 256, 1, 1 }, &.{}, 1, true);
    }

    cp(w, &device.pipeline_out_prod_f32, "out_prod_f32", vulkan_shaders.out_prod_f32_data, 3, pcb, .{ 256, 1, 1 }, &.{}, 1, false);

    inline for (.{ "f32", "f16", "bf16" }) |ty| {
        cp(w, &@field(device, "pipeline_snake_" ++ ty), "snake_" ++ ty, @field(vulkan_shaders, "snake_" ++ ty ++ "_data"), 4, @sizeOf(ggml.vulkan.push.Snake), .{ 256, 1, 1 }, &.{}, 1, false);
    }

    cp(w, &device.pipeline_pool1d_f32, "pool1d_f32", vulkan_shaders.pool1d_f32_data, 2, @sizeOf(ggml.vulkan.push.Pool1d), .{ 1, 1, 1 }, &.{512}, 1, false);
    if (device.subgroup_arithmetic and device.subgroup_require_full_support) {
        w.create(&device.pipeline_pool1d_subgroup_f32, "pool1d_subgroup_f32", .{ .spv = vulkan_shaders.pool1d_subgroup_f32_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.Pool1d), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{128}, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
    }
    cp(w, &device.pipeline_pool2d_f32, "pool2d_f32", vulkan_shaders.pool2d_f32_data, 2, @sizeOf(ggml.vulkan.push.Pool2d), .{ 1, 1, 1 }, &.{512}, 1, false);
    if (device.subgroup_arithmetic and device.subgroup_require_full_support) {
        w.create(&device.pipeline_pool2d_subgroup_f32, "pool2d_subgroup_f32", .{ .spv = vulkan_shaders.pool2d_subgroup_f32_data, .parameter_count = 2, .push_constant_size = @sizeOf(ggml.vulkan.push.Pool2d), .wg_denoms = .{ 1, 1, 1 }, .spec = &.{128}, .require_full_subgroups = true, .required_subgroup_size = device.subgroup_size });
    }

    cp(w, &device.pipeline_rwkv_wkv6_f32, "rwkv_wkv6_f32", vulkan_shaders.rwkv_wkv6_f32_data, 7, @sizeOf(ggml.vulkan.push.RwkvWkv6), .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_rwkv_wkv7_f32, "rwkv_wkv7_f32", vulkan_shaders.rwkv_wkv7_f32_data, 8, @sizeOf(ggml.vulkan.push.RwkvWkv7), .{ 1, 1, 1 }, &.{sg}, 1, false);
    cp(w, &device.pipeline_gated_linear_attn_f32, "gated_linear_attn_f32", vulkan_shaders.gated_linear_attn_f32_data, 6, @sizeOf(ggml.vulkan.push.GatedLinearAttn), .{ 1, 1, 1 }, &.{}, 1, false);

    for (ggml.vulkan.device.lightning_indexer_k_types) |k_type| {
        const spec = [_]u32{ @intCast(k_type), faBlockBytes(k_type) };
        w.createFmt(&device.pipeline_lightning_indexer_f32[@intCast(k_type)], "lightning_indexer_{s}_k_f32", .{std.mem.span(ggml.types.ggml_type_name(k_type))}, .{ .spv = vulkan_shaders.lightning_indexer_f32_data, .parameter_count = 5, .push_constant_size = @sizeOf(ggml.vulkan.push.LightningIndexer), .wg_denoms = .{ 1, 1, 1 }, .spec = &spec, .disable_robustness = true });
    }

    walkGatedDeltaNet(w);

    const pcss = @sizeOf(ggml.vulkan.push.SsmScan);
    // Pad 96 states to a 128-thread workgroup for 32- and 64-lane subgroups.
    const ssm_spv = if (device.subgroup_arithmetic and device.subgroup_require_full_support) vulkan_shaders.ssm_scan_subgroup_f32_data else vulkan_shaders.ssm_scan_f32_data;
    w.create(&device.pipeline_ssm_scan_f32_d96, "ssm_scan_96_f32", .{ .spv = ssm_spv, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 128, sg, 96 }, .disable_robustness = true, .require_full_subgroups = true });
    w.create(&device.pipeline_ssm_scan_f32_d128, "ssm_scan_128_f32", .{ .spv = ssm_spv, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 128, sg, 128 }, .disable_robustness = true, .require_full_subgroups = true });
    w.create(&device.pipeline_ssm_scan_f32_d256, "ssm_scan_256_f32", .{ .spv = ssm_spv, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ 256, sg, 256 }, .disable_robustness = true, .require_full_subgroups = true });

    // The prefill shader spills and is slower than the per-token shader on Intel.
    if (device.vendor_id != ggml.vulkan.common.vendor_id.intel and
        device.subgroup_shuffle and device.subgroup_require_full_support and
        device.subgroup_size >= ssm_prefill_lpr and
        device.properties.limits.maxComputeWorkGroupInvocations >= ssm_prefill_wg_size and
        device.properties.limits.maxComputeWorkGroupSize[0] >= ssm_prefill_wg_size)
    {
        const max_shmem = device.properties.limits.maxComputeSharedMemorySize;
        inline for (.{ .{ 96, &device.pipeline_ssm_scan_prefill_f32_d96, "ssm_scan_prefill_d96_f32" }, .{ 128, &device.pipeline_ssm_scan_prefill_f32_d128, "ssm_scan_prefill_d128_f32" }, .{ 256, &device.pipeline_ssm_scan_prefill_f32_d256, "ssm_scan_prefill_d256_f32" } }) |v| {
            if (ssmScanPrefillShmemSize(v[0]) <= max_shmem) {
                w.create(v[1], v[2], .{ .spv = vulkan_shaders.ssm_scan_prefill_f32_data, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ ssm_prefill_wg_size, v[0], ssmScanPrefillTokens(v[0]), ssmScanPrefillLpr(v[0]), ssm_prefill_r }, .disable_robustness = true, .require_full_subgroups = true });
            }
        }
    }
    if (comptime ggml.vulkan.instance.glslc.coopmat2) {
        if (device.coopmat2 and device.coopmat2_ssm_support) {
            w.create(&device.pipeline_ssm_scan_cm2_f32_d96, "ssm_scan_cm2_d96_f32", .{ .spv = vulkan_shaders.ssm_scan_f32_cm2_data, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ ssm_cm2_wg_size, 96, ssm_cm2_t, ssm_cm2_rows, ssm_cm2_pad }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = ssm_cm2_t });
            w.create(&device.pipeline_ssm_scan_cm2_f32_d128, "ssm_scan_cm2_d128_f32", .{ .spv = vulkan_shaders.ssm_scan_f32_cm2_data, .parameter_count = 8, .push_constant_size = pcss, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{ ssm_cm2_wg_size, 128, ssm_cm2_t, ssm_cm2_rows, ssm_cm2_pad }, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = ssm_cm2_t });
        }
    }

    const pcsc = @sizeOf(ggml.vulkan.push.SsmConv);
    cp(w, &device.pipeline_ssm_conv_f32, "ssm_conv_f32", vulkan_shaders.ssm_conv_f32_data, 4, pcsc, .{ 32, 16, 1 }, &.{ 32, 16, 0, 0 }, 1, false);
    cp(w, &device.pipeline_ssm_conv_silu_f32, "ssm_conv_silu_f32", vulkan_shaders.ssm_conv_f32_data, 4, pcsc, .{ 32, 16, 1 }, &.{ 32, 16, 0, 1 }, 1, false);
    cp(w, &device.pipeline_ssm_conv_bias_silu_f32, "ssm_conv_bias_silu_f32", vulkan_shaders.ssm_conv_f32_data, 4, pcsc, .{ 32, 16, 1 }, &.{ 32, 16, 1, 1 }, 1, false);

    cp(w, &device.pipeline_opt_step_adamw_f32, "opt_step_adamw_f32", vulkan_shaders.opt_step_adamw_f32_data, 5, pco, .{ 512, 1, 1 }, &.{}, 1, false);
    cp(w, &device.pipeline_opt_step_sgd_f32, "opt_step_sgd_f32", vulkan_shaders.opt_step_sgd_f32_data, 3, pco, .{ 512, 1, 1 }, &.{}, 1, false);

    walkConv(w, subgroup_min_size_16, subgroup_size_16, subgroup_size_32);
}

/// The gated delta net pipelines: per head size, the largest lane count
/// that divides both the size and the subgroup, and the reduction the
/// device can do across those lanes. Intel Xe runs it at a 16-wide
/// subgroup where it can, with a full-width reduction.
fn walkGatedDeltaNet(w: *Walk) void {
    const device = w.device;
    const gdn_sizes = [_]u32{ 16, 32, 64, 128 };
    const gdn_names = [_][2][]const u8{
        .{ "gated_delta_net_f32_d16", "gated_delta_net_f32_d16_kda" },
        .{ "gated_delta_net_f32_d32", "gated_delta_net_f32_d32_kda" },
        .{ "gated_delta_net_f32_d64", "gated_delta_net_f32_d64_kda" },
        .{ "gated_delta_net_f32_d128", "gated_delta_net_f32_d128_kda" },
    };
    for (gdn_sizes, 0..) |S_V, si| {
        ggml.impl.assert(S_V > 1 and S_V & (S_V - 1) == 0, "is_pow2(S_V)");

        // Intel Xe regresses at SIMD32 for this scan; prefer a narrower subgroup.
        var sg = device.subgroup_size;
        if (device.vendor_id == ggml.vulkan.common.vendor_id.intel and device.subgroup_size_control and
            device.subgroup_min_size <= 16 and device.subgroup_max_size >= 16)
        {
            sg = 16;
        }
        const gdn_packed_rows = S_V == 128 and device.vendor_id == ggml.vulkan.common.vendor_id.nvidia and
            sg == 32 and device.subgroup_arithmetic and device.subgroup_clustered;
        var lanes_per_column: u32 = undefined;
        if (device.vendor_id == ggml.vulkan.common.vendor_id.intel) {
            // Intel Xe: full-width reduction (min rows/lane) ~10x over the COLS_PER_WG=8 rule.
            lanes_per_column = @min(sg, S_V);
        } else if (S_V >= 128 and device.subgroup_clustered) {
            lanes_per_column = if (gdn_packed_rows) 8 else @max(1, sg / 8);
        } else {
            // Use largest power-of-two that divides both S_V and subgroup_size so that
            // (1) S_V % lanes_per_column == 0 and (2) S_V % (subgroup_size / lanes_per_column) == 0.
            lanes_per_column = @min(S_V, sg);
        }

        // gated_delta_net.comp relies on S_V % COLS_PER_WG == 0 and
        // S_V % LANES_PER_COLUMN == 0 to avoid bounds checks.
        while (lanes_per_column > 1) {
            const valid_lanes = sg % lanes_per_column == 0 and S_V % lanes_per_column == 0;
            const cols_per_wg: u32 = if (valid_lanes) sg / lanes_per_column else 0;
            if (valid_lanes and cols_per_wg > 0 and S_V % cols_per_wg == 0) break;
            lanes_per_column >>= 1;
        }

        ggml.impl.assert(sg % lanes_per_column == 0, "(gdn_subgroup_size % lanes_per_column) == 0");
        ggml.impl.assert(S_V % lanes_per_column == 0, "(S_V % lanes_per_column) == 0");
        ggml.impl.assert(S_V % (sg / lanes_per_column) == 0, "(S_V % (gdn_subgroup_size / lanes_per_column)) == 0");

        const need_partial_subgroup_reduce = lanes_per_column != 1 and lanes_per_column < sg;
        const use_clustered_reduce = device.subgroup_arithmetic and device.subgroup_clustered and need_partial_subgroup_reduce;
        const use_subgroup_reduce = device.subgroup_arithmetic and !need_partial_subgroup_reduce;
        const use_subgroup_ops = use_clustered_reduce or use_subgroup_reduce;
        const gdn_data: []const u8 = if (use_clustered_reduce) vulkan_shaders.gated_delta_net_f32_data else if (use_subgroup_reduce) vulkan_shaders.gated_delta_net_f32_nocluster_data else vulkan_shaders.gated_delta_net_f32_shmem_data;

        const cols_per_wg = sg / lanes_per_column;
        for (0..2) |kda| {
            for (0..2) |rep| {
                const spec = [_]u32{ S_V, @intCast(kda), sg, lanes_per_column, @intFromBool(gdn_packed_rows), @intCast(rep) };
                w.createFmt(&device.pipeline_gated_delta_net[si][kda][rep], "{s}{s}", .{ gdn_names[si][kda], if (rep != 0) "_rep" else "" }, .{ .spv = gdn_data, .parameter_count = 11, .push_constant_size = @sizeOf(ggml.vulkan.push.GatedDeltaNet), .wg_denoms = .{ 1, 1, cols_per_wg }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = use_subgroup_ops, .required_subgroup_size = sg });
            }
        }
    }

    // Chunked GDN prefill uses workgroup matrices on CM2 and subgroup matrices on CM1.
    const gdn_chunked = !ggml.vulkan.common.envSet("GGML_VK_DISABLE_GDN_CHUNKED");
    const gdn_shmem = device.properties.limits.maxComputeSharedMemorySize;
    const pcg: u32 = @sizeOf(ggml.vulkan.push.GatedDeltaNet);
    if (comptime ggml.vulkan.instance.glslc.coopmat2 and ggml.vulkan.instance.glslc.bfloat16) {
        if (gdn_chunked and device.coopmat2 and device.coopmat2_gdn_support) {
            w.create(&device.pipeline_gated_delta_net_cm[0], "gated_delta_net_f32_cm2", .{ .spv = vulkan_shaders.gated_delta_net_f32_cm2_data, .parameter_count = 7, .push_constant_size = pcg, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{}, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = 32 });
            w.create(&device.pipeline_gated_delta_net_cm[1], "gated_delta_net_f32_cm2_rep", .{ .spv = vulkan_shaders.gated_delta_net_f32_cm2_rep_data, .parameter_count = 11, .push_constant_size = pcg, .wg_denoms = .{ 1, 1, 1 }, .spec = &.{}, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = 32 });
        }
    }
    if (comptime ggml.vulkan.instance.glslc.coopmat and ggml.vulkan.instance.glslc.coopmat_maintenance1 and ggml.vulkan.instance.glslc.bfloat16) {
        // shader needs >= 16 lanes and 16 subgroups per WG; prefer wave64
        const gdnSgOk = struct {
            fn f(dev: *const ggml.vulkan.device.Device, sgs: u32) bool {
                const reachable = if (dev.subgroup_size_control) dev.subgroup_min_size <= sgs and sgs <= dev.subgroup_max_size else dev.subgroup_size == sgs;
                return reachable and 16 * sgs <= dev.properties.limits.maxComputeWorkGroupInvocations and
                    16 * sgs <= dev.properties.limits.maxComputeWorkGroupSize[0];
            }
        }.f;
        const gdn_sg: u32 = if (gdnSgOk(device, 64)) 64 else device.subgroup_size;
        if (gdn_chunked and !device.coopmat2 and device.coopmat_support and device.coopmat_bf16_support and device.coopmat_m1_per_element_ops and
            gdn_sg >= 16 and gdnSgOk(device, gdn_sg))
        {
            const bf16acc = device.coopmat_bf16_acc_support;
            const gdn_spec = [_]u32{16 * gdn_sg};
            const Cm1 = struct {
                // GDN_CM1_SHADER(suffix): the bf16-accumulator variant when the device has it.
                fn create(ww: *Walk, pipeline: *?*ggml.vulkan.pipeline.Pipeline, params: u32, comptime suffix: []const u8, acc: bool, spec: []const u32, sgs: u32) void {
                    const name = if (acc) "gated_delta_net_f32_cm1_bf16acc" ++ suffix else "gated_delta_net_f32_cm1" ++ suffix;
                    const spv = if (acc) @field(vulkan_shaders, "gated_delta_net_f32_cm1_bf16acc" ++ suffix ++ "_data") else @field(vulkan_shaders, "gated_delta_net_f32_cm1" ++ suffix ++ "_data");
                    ww.create(pipeline, name, .{ .spv = spv, .parameter_count = params, .push_constant_size = @sizeOf(ggml.vulkan.push.GatedDeltaNet), .wg_denoms = .{ 1, 1, 1 }, .spec = spec, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sgs });
                }
            };
            if (gdn_shmem >= gatedDeltaNetShmemSize(ggml.vulkan.device.gdn_cm_v, false, false)) {
                Cm1.create(w, &device.pipeline_gated_delta_net_cm[0], 7, "", bf16acc, &gdn_spec, gdn_sg);
            }
            if (gdn_shmem >= gatedDeltaNetShmemSize(32, false, false)) {
                Cm1.create(w, &device.pipeline_gated_delta_net_cm_v32[0], 7, "_v32", bf16acc, &gdn_spec, gdn_sg);
            }
            if (gdn_shmem >= gatedDeltaNetShmemSize(128, false, false)) {
                Cm1.create(w, &device.pipeline_gated_delta_net_cm_v128[0], 8, "_v128", bf16acc, &gdn_spec, gdn_sg);
            }
            if (device.coopmat_m1_reductions) {
                if (gdn_shmem >= gatedDeltaNetShmemSize(ggml.vulkan.device.gdn_cm_v, false, true)) {
                    Cm1.create(w, &device.pipeline_gated_delta_net_cm[1], 11, "_rep", bf16acc, &gdn_spec, gdn_sg);
                }
                if (gdn_shmem >= gatedDeltaNetShmemSize(32, false, true)) {
                    Cm1.create(w, &device.pipeline_gated_delta_net_cm_v32[1], 11, "_v32_rep", bf16acc, &gdn_spec, gdn_sg);
                }
                if (gdn_shmem >= gatedDeltaNetShmemSize(128, false, true)) {
                    Cm1.create(w, &device.pipeline_gated_delta_net_cm_v128[1], 12, "_v128_rep", bf16acc, &gdn_spec, gdn_sg);
                }
            }
        }
    }
}

/// Ports `ggml_vk_intel_windows_driver_in_range` (ggml-vulkan.cpp:18664 @1579b0254):
/// whether `lower <= driver_version < upper`, each bound `xxx.yyyy`;
/// always true off Windows.
pub fn intelWindowsDriverInRange(driver_version: u32, lower_major: u32, lower_minor: u32, upper_major: u32, upper_minor: u32) bool {
    if (comptime @import("builtin").os.tag != .windows) return true;
    // Intel Windows encodes xxx.yyyy as [31:14].[13:0].
    const major = driver_version >> 14;
    const minor = driver_version & 0x3fff;
    const ge_lower = major > lower_major or (major == lower_major and minor >= lower_minor);
    const lt_upper = major < upper_major or (major == upper_major and minor < upper_minor);
    return ge_lower and lt_upper;
}

/// The conv2d, conv_transpose_2d and conv3d pipelines per tile shape, then
/// depthwise conv and topk_moe.
fn walkConv(w: *Walk, subgroup_min_size_16: bool, subgroup_size_16: u32, subgroup_size_32: u32) void {
    _ = subgroup_min_size_16;
    _ = subgroup_size_16;
    _ = subgroup_size_32;
    const device = w.device;
    const sg = device.subgroup_size;
    const shmem = device.properties.limits.maxComputeSharedMemorySize;

    for (0..ggml.vulkan.device.conv_shape_count) |s| {
        const shape: ggml.vulkan.backend.ConvShape = @fromBackingInt(@intCast(s));
        // smaller WG for the small-tile fallback gives more concurrent WGs per SM
        var conv2d_WG_SIZE: u32 = if (shape == .@"64x32") 128 else 256;
        var use_collectives: u32 = 0; // Enables subgroup ops for preventing the re-calculation of indices.
        const conv2d_TS_K: u32 = if (shape == .@"64x32") 4 else 8;
        var conv2d_SHMEM_PAD: u32 = 4;
        var bs = ggml.vulkan.backend.conv_block_sizes[s];
        var conv2d_UNROLL = true;

        if (ggml.vulkan.instance.glslc.coopmat2 and device.coopmat2) conv2d_SHMEM_PAD = 8; // 8 float16_t

        if (device.vendor_id == ggml.vulkan.common.vendor_id.intel) {
            conv2d_SHMEM_PAD = 0;
            conv2d_UNROLL = false;
        } else if (device.vendor_id == ggml.vulkan.common.vendor_id.amd) {
            conv2d_SHMEM_PAD = if (device.architecture == .amd_gcn) 1 else 4;
            if (shape == .@"128x128" and device.architecture != .amd_gcn) conv2d_UNROLL = false;
        }

        // Use collectives on pre-Turing NVIDIA GPUs and GCN AMD cards, which had slower integer math.
        const allow_collectives_nv = device.vendor_id != ggml.vulkan.common.vendor_id.nvidia or device.architecture == .nvidia_pre_turing;
        const allow_collectives_amd = device.vendor_id != ggml.vulkan.common.vendor_id.amd or device.architecture == .amd_gcn;
        if (device.subgroup_shuffle and device.vendor_id != ggml.vulkan.common.vendor_id.intel and allow_collectives_nv and allow_collectives_amd) {
            use_collectives = 1;
            // CRS block size should be capped at subgroup size when shuffle is used.
            bs.CRS = @min(sg, bs.CRS);
        }

        // cm1 is used only when cm2 is unavailable; capped at 64x128.
        var conv2d_use_cm1 = ggml.vulkan.instance.glslc.coopmat and !device.coopmat2 and
            device.coopmat_support and device.coopmat_support_16x16x16_f16acc and
            device.subgroup_size_control and (sg == 32 or sg == 64) and shape != .@"128x128";

        const conv2d_cm1_shmem_pad: u32 = 8;
        const shmemReq = struct {
            fn f(b: ggml.vulkan.backend.ConvBlockSize, pad: u32, csh_store: bool, fp16_shmem: bool) u32 {
                const elem_size: u32 = if (fp16_shmem) @sizeOf(u16) else @sizeOf(f32);
                const csh_elems: u32 = if (csh_store) b.K * b.NPQ else if (fp16_shmem) 8 else 0;
                return (b.K * (b.CRS + pad) + b.CRS * (b.NPQ + pad) + csh_elems) * elem_size;
            }
        }.f;

        // cm1 needs Csh for output, so check before applying cm1 params.
        if (conv2d_use_cm1 and shmem < shmemReq(bs, conv2d_cm1_shmem_pad, true, true)) conv2d_use_cm1 = false;

        var conv2d_WM: u32 = 16; // cm1 subgroup tile, ignored otherwise
        var conv2d_WN: u32 = 16;
        if (conv2d_use_cm1) {
            conv2d_SHMEM_PAD = conv2d_cm1_shmem_pad;
            // 16x16x16 fragments; pick WM/WN to keep WG_SIZE at 256
            const sg64 = sg == 64;
            switch (shape) {
                .@"64x32" => {
                    conv2d_WM = if (sg64) 32 else 16;
                    conv2d_WN = 16;
                },
                .@"64x128" => {
                    conv2d_WM = 32;
                    conv2d_WN = if (sg64) 64 else 32;
                },
                .@"32x256" => {
                    conv2d_WM = if (sg64) 16 else 32;
                    conv2d_WN = if (sg64) 128 else 32;
                },
                else => {},
            }
            const warps_M = bs.K / conv2d_WM;
            const warps_N = bs.NPQ / conv2d_WN;
            conv2d_WG_SIZE = warps_M * warps_N * sg;
        }

        // stage the cm2 accumulator through shmem, except on large tiles,
        // where the extra Csh footprint hurts occupancy; cm1 always uses the
        // staged path.
        var conv2d_csh_store: u32 = if (device.coopmat2 and shape != .@"128x128" and shape != .@"256x128") 1 else 0;
        if (conv2d_use_cm1) conv2d_csh_store = 1;

        // shmem is fp16 on cm2/cm1 (matches Csh), fp32 on scalar
        const conv2d_use_fp16_shmem = device.coopmat2 or conv2d_use_cm1;

        // shrink CRS if the non-cm1 config still doesn't fit
        if (shmem < shmemReq(bs, conv2d_SHMEM_PAD, conv2d_csh_store != 0, conv2d_use_fp16_shmem)) {
            ggml.impl.assert(!conv2d_use_cm1, "!conv2d_use_cm1");
            bs.CRS = 8;
            if (use_collectives != 0) bs.CRS = @min(sg, bs.CRS);
            conv2d_csh_store = 0;
        }

        const wg_denoms = [3]u32{ bs.K, 1, 1 };
        // cm1 needs a fixed subgroup width to match the WG_SIZE we computed
        const conv2d_required_subgroup_size: u32 = if (conv2d_use_cm1) sg else 0;

        const variant: enum { cm2, cm1, unroll, plain } = if (ggml.vulkan.instance.glslc.coopmat2 and device.coopmat2) .cm2 else if (ggml.vulkan.instance.glslc.coopmat and conv2d_use_cm1) .cm1 else if (conv2d_UNROLL) .unroll else .plain;

        const Conv2dCfg = struct { wg: u32, k: u32, crs: u32, npq: u32, tsk: u32, coll: u32, pad: u32, csh: u32, wm: u32, wn: u32, req: u32, denoms: [3]u32 };
        const cfg: Conv2dCfg = .{ .wg = conv2d_WG_SIZE, .k = bs.K, .crs = bs.CRS, .npq = bs.NPQ, .tsk = conv2d_TS_K, .coll = use_collectives, .pad = conv2d_SHMEM_PAD, .csh = conv2d_csh_store, .wm = conv2d_WM, .wn = conv2d_WN, .req = conv2d_required_subgroup_size, .denoms = wg_denoms };

        // CREATE_CONVS(spv_suffix)
        const createConvs = struct {
            fn f(ww: *Walk, si: usize, k: Conv2dCfg, comptime spv_suffix: []const u8) void {
                const d_ = ww.device;
                inline for (.{ .{ "conv2d", "_f32" }, .{ "conv2d", "_f16_f32" }, .{ "conv_transpose_2d", "_f32" }, .{ "conv_transpose_2d", "_f16_f32" } }) |cv| {
                    var it = @field(d_, "pipeline_" ++ cv[0] ++ cv[1])[si].iterator();
                    while (it.next()) |e| {
                        const st = e.key_ptr.*;
                        const spec = [_]u32{ k.wg, k.k, k.crs, k.npq, k.tsk, k.coll, k.pad, st.s0, st.s1, st.p0, st.p1, st.d0, st.d1, st.KW, st.KH, st.aligned, k.csh, k.wm, k.wn, st.split_k };
                        ww.create(e.value_ptr, cv[0] ++ cv[1], .{ .spv = @field(vulkan_shaders, cv[0] ++ cv[1] ++ spv_suffix ++ "_data"), .parameter_count = 3, .push_constant_size = @sizeOf(ggml.vulkan.push.Conv2d), .wg_denoms = k.denoms, .spec = &spec, .disable_robustness = true, .require_full_subgroups = k.coll != 0 or k.req != 0, .required_subgroup_size = k.req });
                    }
                }
            }
        }.f;
        switch (variant) {
            .cm2 => if (comptime ggml.vulkan.instance.glslc.coopmat2) createConvs(w, s, cfg, "_cm2"),
            .cm1 => if (comptime ggml.vulkan.instance.glslc.coopmat) createConvs(w, s, cfg, "_cm1"),
            .unroll => createConvs(w, s, cfg, "_unroll"),
            .plain => createConvs(w, s, cfg, ""),
        }

        // CREATE_CONV3D(type_suffix, spv_suffix)
        const createConv3d = struct {
            fn f(ww: *Walk, si: usize, k: Conv2dCfg, comptime type_suffix: []const u8, comptime spv_suffix: []const u8) void {
                var it = @field(ww.device, "pipeline_conv3d" ++ type_suffix)[si].iterator();
                while (it.next()) |e| {
                    const st = e.key_ptr.*;
                    const spec = [_]u32{ k.wg, k.k, k.crs, k.npq, k.tsk, k.pad, st.s0, st.s1, st.s2, st.p0, st.p1, st.p2, st.d0, st.d1, st.d2, st.KW, st.KH, st.KD, st.aligned, k.csh, k.wm, k.wn, st.split_k };
                    ww.create(e.value_ptr, "conv3d" ++ type_suffix, .{ .spv = @field(vulkan_shaders, "conv3d" ++ type_suffix ++ spv_suffix ++ "_data"), .parameter_count = 3, .push_constant_size = @sizeOf(ggml.vulkan.push.Conv3d), .wg_denoms = k.denoms, .spec = &spec, .disable_robustness = true, .require_full_subgroups = k.req != 0, .required_subgroup_size = k.req });
                }
            }
        }.f;
        switch (variant) {
            .cm2 => if (comptime ggml.vulkan.instance.glslc.coopmat2) {
                createConv3d(w, s, cfg, "_f32", "_cm2");
                createConv3d(w, s, cfg, "_f16_f32", "_cm2");
            },
            .cm1 => if (comptime ggml.vulkan.instance.glslc.coopmat) {
                createConv3d(w, s, cfg, "_f32", "_cm1");
                createConv3d(w, s, cfg, "_f16_f32", "_cm1");
            },
            .unroll => {
                createConv3d(w, s, cfg, "_f32", "_unroll");
                createConv3d(w, s, cfg, "_f16_f32", "_unroll");
            },
            .plain => {
                createConv3d(w, s, cfg, "_f32", "");
                createConv3d(w, s, cfg, "_f16_f32", "");
            },
        }
    }

    if (comptime ggml.vulkan.instance.glslc.coopmat) {
        if (convHaloCm1(device)) {
            // spv: { 16-pixel fragments, 8-pixel fragments }
            const createHalo = struct {
                fn f(ww: *Walk, pipelines: *ggml.vulkan.device.PipelineMap(ggml.vulkan.device.ConvHaloKey), name: []const u8, spvs: [2][]const u8, pc_size: u32) void {
                    const d_ = ww.device;
                    var it = pipelines.iterator();
                    while (it.next()) |c| {
                        const k = c.key_ptr.*;
                        const fn_ = k[11];
                        const variant: usize = if (fn_ == 8) 1 else 0;
                        var wm: u32 = 0;
                        var wn: u32 = 0;
                        convHaloCm1Tile(k[0], k[1] *% k[2], fn_, 256 / d_.subgroup_size, &wm, &wn);
                        const spec = [_]u32{ 256, k[0], 16, k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], wm, wn };
                        ww.create(c.value_ptr, name, .{ .spv = spvs[variant], .parameter_count = 3, .push_constant_size = pc_size, .wg_denoms = .{ k[0], 1, 1 }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = d_.subgroup_size });
                    }
                }
            }.f;
            createHalo(w, &device.pipeline_conv2d_halo_f16_f32, "conv2d_halo_f16_f32", .{ vulkan_shaders.conv2d_halo_f16_f32_cm1_data, vulkan_shaders.conv2d_halo_n8_f16_f32_cm1_data }, @sizeOf(ggml.vulkan.push.Conv2d));
            createHalo(w, &device.pipeline_conv3d_halo_f16_f32, "conv3d_halo_f16_f32", .{ vulkan_shaders.conv3d_halo_f16_f32_cm1_data, vulkan_shaders.conv3d_halo_n8_f16_f32_cm1_data }, @sizeOf(ggml.vulkan.push.Conv3d));
        }
    }
    const pcdw = @sizeOf(ggml.vulkan.push.Conv2dDw);
    inline for (.{ "conv2d_dw_whcn_f32", "conv2d_dw_cwhn_f32", "conv2d_dw_whcn_f16_f32", "conv2d_dw_cwhn_f16_f32" }) |name| {
        cp(w, &@field(device, "pipeline_" ++ name), name, @field(vulkan_shaders, name ++ "_data"), 3, pcdw, .{ 512, 1, 1 }, &.{}, 1, false);
    }

    for (0..2) |use_push| {
        for (0..ggml.vulkan.device.num_topk_moe_pipelines) |i| {
            const spec = [_]u32{ sg, @as(u32, 1) << @intCast(i), @intCast(use_push) };
            w.createFmt(&device.pipeline_topk_moe[i][use_push], "topk_moe_f32_{d}", .{i}, .{ .spv = vulkan_shaders.topk_moe_f32_data, .parameter_count = 4, .push_constant_size = @sizeOf(ggml.vulkan.push.TopkMoe), .wg_denoms = .{ 1, 1, 1 }, .spec = &spec, .disable_robustness = true, .require_full_subgroups = true, .required_subgroup_size = sg });
        }
    }
}

/// The end of `ggml_vk_load_shaders`: drop the lock, compile what this
/// walk claimed, and wait for whoever claimed the pipeline we need.
fn finish(w: *Walk) void {
    const device = w.device;
    // Drop compile_mutex so other threads can walk while we compile.
    device.compile_mutex.unlock();

    if (w.claimed) |task| {
        ggml.vulkan.pipeline.createPipelineFunc(device, task.pipeline, task.args);
        std.heap.c_allocator.free(task.args.specialization_constants);
    }

    // Another thread may be compiling the pipeline we need; block on it here.
    if (w.wait_pipeline) |p| {
        device.compile_mutex.lock();
        while (!p.compiled.load(.seq_cst)) device.compile_cv.wait(&device.compile_mutex);
        device.compile_mutex.unlock();
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "mulMmCm2Spec appends ALIGNED and the subgroup size, then the A type and its block size" {
    // Only `subgroup_size` is read.
    var device: ggml.vulkan.device.Device = undefined;
    device.subgroup_size = 32;
    const a = mulMmCm2Spec(&device, Tile.of(.{ 256, 128, 128, 32, 1 }), true, null);
    try std.testing.expectEqualSlices(u32, &.{ 256, 128, 128, 32, 1, 1, 32 }, a.slice());
    const b = mulMmCm2Spec(&device, Tile.of(.{ 256, 128, 256, 64, 1 }), false, ggml.impl.ggml_c.GGML_TYPE_Q4_0);
    try std.testing.expectEqualSlices(u32, &.{ 256, 128, 256, 64, 1, 0, 32, ggml.impl.ggml_c.GGML_TYPE_Q4_0, 18 }, b.slice());
}

test "matmulCm1IntShmemSupport sums the cm1 tile layout as the C++ does" {
    // Only `ocp_fp4` and `maxComputeSharedMemorySize` are read.
    var device: ggml.vulkan.device.Device = undefined;
    device.ocp_fp4 = false;

    // q4_0, the small dense tile at a 32-wide subgroup: buf_a_qs and buf_b_qs
    // at 32 rows of QPITCH 36 words, buf_a_d and buf_b_d at 32 * BK_STEP 4.
    const s_tile = Tile.of(.{ 32, 32, 32, 32, 32, 32, 2, 16, 16, 16, 32, 4 });
    device.properties.limits.maxComputeSharedMemorySize = 10240;
    try std.testing.expect(matmulCm1IntShmemSupport(&device, s_tile, false, ggml.impl.ggml_c.GGML_TYPE_Q4_0));
    device.properties.limits.maxComputeSharedMemorySize = 10239;
    try std.testing.expect(!matmulCm1IntShmemSupport(&device, s_tile, false, ggml.impl.ggml_c.GGML_TYPE_Q4_0));

    // q4_1 adds the vec2 dm and the B-side sums.
    device.properties.limits.maxComputeSharedMemorySize = 11264;
    try std.testing.expect(matmulCm1IntShmemSupport(&device, s_tile, false, ggml.impl.ggml_c.GGML_TYPE_Q4_1));
    device.properties.limits.maxComputeSharedMemorySize = 11263;
    try std.testing.expect(!matmulCm1IntShmemSupport(&device, s_tile, false, ggml.impl.ggml_c.GGML_TYPE_Q4_1));

    // nvfp4 matmul_id on the large K tile at 64 lanes: two scale sets, the
    // kvalues, the ue4m3 table without OCP fp4, and the row ids (no ballots):
    // 5120 + 10240 + 1024 + 1024 + 16 + 1024 + 512 bytes.
    const l_k_tile = Tile.of(.{ 256, 64, 128, 32, 64, 32, 2, 16, 16, 16, 64, 5 });
    device.properties.limits.maxComputeSharedMemorySize = 18960;
    try std.testing.expect(matmulCm1IntShmemSupport(&device, l_k_tile, true, ggml.impl.ggml_c.GGML_TYPE_NVFP4));
    device.properties.limits.maxComputeSharedMemorySize = 18959;
    try std.testing.expect(!matmulCm1IntShmemSupport(&device, l_k_tile, true, ggml.impl.ggml_c.GGML_TYPE_NVFP4));
    device.ocp_fp4 = true;
    try std.testing.expect(matmulCm1IntShmemSupport(&device, l_k_tile, true, ggml.impl.ggml_c.GGML_TYPE_NVFP4));

    // No cm1 shader for q2_k.
    device.properties.limits.maxComputeSharedMemorySize = 1 << 30;
    try std.testing.expect(!matmulCm1IntShmemSupport(&device, s_tile, false, ggml.impl.ggml_c.GGML_TYPE_Q2_K));
}
