//! The flash-attention launcher every kernel family shares: the scratch
//! space for F16 copies of K and V, the occupancy-driven grid choice, the
//! KV-mask scan, and the stream-k fixup or parallel-block combine that
//! follows the main kernel.
//!
//! # Provenance
//!
//! Ported from the host half of
//! `llama.cpp/ggml/src/ggml-cuda/fattn-common.cuh` at v1.1.1 (`1579b0254`),
//! plus `amd_mfma_available` and `amd_wmma_available` from
//! `llama.cpp/ggml/src/ggml-cuda/common.cuh`. The kernels --
//! `flash_attn_mask_to_KV_max`, `flash_attn_stream_k_fixup_uniform`,
//! `flash_attn_stream_k_fixup_general` and `flash_attn_combine_results` --
//! stay CUDA. The sparse K/V path (`use_sparse`) reuses the
//! `KV_max` buffer for the indices `fattn.compactMask` writes, which is
//! `fattn.cu`'s and launches from that translation unit. There
//! is one index list per query tile of `ncols1` queries, not per query, and
//! each list's live count follows the lists in the same buffer.
//!
//! # Which translation unit
//!
//! `launch_fattn` is a template, instantiated in whichever translation unit
//! instantiates the case that calls it, and the helper kernels it launches
//! are `static`: every `template-instances/fattn-*.cu` carries its own copy.
//! `launchFattn` therefore takes the caller's translation unit and launches
//! the helpers from it, as the C++ does.

const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `FATTN_KQ_STRIDE` (fattn-common.cuh:11 @1579b0254).
pub const kq_stride = 256;

/// `sizeof(half)`.
const sizeof_half = 2;
/// `sizeof(half2)`.
const sizeof_half2 = 4;
/// `sizeof(float2)`.
const sizeof_float2 = 8;

/// `float2`, as the kernels' `dst_meta` element.
const Float2 = extern struct { x: f32, y: f32 };

/// Ports `fattn_bias_indexed` (fattn-common.cuh:23 @1579b0254): the
/// indexed bias every kernel takes by value as its last argument,
/// `bias[query*query_stride + bias_idxs[query*n_keys + key]]` added to the
/// mask where the bin is in range. Its member functions are device code.
/// Zero for a node without an indexed bias.
pub const FattnBiasIndexed = extern struct {
    bias: ?[*]const f32,
    bias_idxs: ?[*]const i32,
    n_bins: i64,
    n_keys: i64,
    query_stride: i64,
};

// -----------------------------------------------------------------------------
// AMD predicates

/// `GGML_CUDA_CC_GFX909` (common.cuh:73 @1579b0254), a GCN APU.
const cc_gfx909 = ggml.cuda.common.cc.offset_amd + 0x909;
/// `GGML_CUDA_CC_GFX90C` (common.cuh:74 @1579b0254), a GCN APU.
const cc_gfx90c = ggml.cuda.common.cc.offset_amd + 0x90c;
/// `GGML_CUDA_CC_CDNA1` (common.cuh:75 @1579b0254).
const cc_cdna1 = ggml.cuda.common.cc.offset_amd + 0x908;
/// `GGML_CUDA_CC_RDNA1` (common.cuh:81 @1579b0254).
const cc_rdna1 = ggml.cuda.common.cc.offset_amd + 0x1010;
/// `GGML_CUDA_CC_RDNA3` (common.cuh:83 @1579b0254).
const cc_rdna3 = ggml.cuda.common.cc.offset_amd + 0x1100;
/// `GGML_CUDA_CC_RDNA3_5` (common.cuh:84 @1579b0254).
const cc_rdna3_5 = ggml.cuda.common.cc.offset_amd + 0x1150;
/// `GGML_CUDA_CC_RDNA4_M` (common.cuh:85 @1579b0254), gfx117X.
const cc_rdna4_m = ggml.cuda.common.cc.offset_amd + 0x1170;
/// `GGML_CUDA_CC_RDNA4` (common.cuh:86 @1579b0254).
const cc_rdna4 = ggml.cuda.common.cc.offset_amd + 0x1200;

/// Ports `GGML_CUDA_CC_IS_GCN_APU` (common.cuh:97 @1579b0254): the two GCN
/// APUs whose compute capabilities fall inside the CDNA range.
fn isGcnApu(x: c_int) bool {
    return x == cc_gfx909 or x == cc_gfx90c;
}

/// Ports `amd_mfma_available` (common.cuh:376 @1579b0254), the
/// `!GGML_HIP_NO_MMQ_MFMA` arm, which is the CDNA test: ports
/// `GGML_CUDA_CC_IS_CDNA` (common.cuh:99 @1579b0254). False for every CUDA
/// compute capability.
pub fn amdMfmaAvailable(x: c_int) bool {
    return !isGcnApu(x) and x >= cc_cdna1 and x < cc_rdna1;
}

/// Ports `amd_wmma_available` (common.cuh:384 @1579b0254):
/// `GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) ||
/// GGML_CUDA_CC_IS_RDNA4(cc)`. False for every CUDA compute capability.
pub fn amdWmmaAvailable(x: c_int) bool {
    const rdna3_0 = x >= cc_rdna3 and x < cc_rdna3_5;
    const rdna3_5 = x >= cc_rdna3_5 and x < cc_rdna4_m;
    const rdna4_m = x >= cc_rdna4_m and x < cc_rdna4;
    return (rdna3_0 or rdna3_5) or rdna4_m or x >= cc_rdna4;
}

// -----------------------------------------------------------------------------
// C conversions

/// A C++ implicit conversion of an integer to `int32_t`: modular.
fn i32Of(x: anytype) i32 {
    return switch (@TypeOf(x)) {
        usize, u64 => @bitCast(@as(u32, @truncate(x))),
        i64 => @truncate(x),
        i32, c_int => x,
        else => @compileError("i32Of: " ++ @typeName(@TypeOf(x))),
    };
}

/// A C++ implicit conversion of `size_t` to `int64_t`.
fn i64Of(x: usize) i64 {
    return @bitCast(@as(u64, x));
}

/// A C++ implicit conversion of an integer to `unsigned int`: modular.
fn u32Of(x: anytype) u32 {
    return switch (@TypeOf(x)) {
        usize, u64 => @truncate(x),
        i64 => @truncate(@as(u64, @bitCast(x))),
        i32, c_int => @bitCast(x),
        else => @compileError("u32Of: " ++ @typeName(@TypeOf(x))),
    };
}

// -----------------------------------------------------------------------------
// F16 scratch

/// Ports `ggml_cuda_flash_attn_ext_f16_extra_data` (fattn-common.cuh:78 @1579b0254).
pub const F16ExtraData = struct {
    K: usize = 0,
    V: usize = 0,
    end: usize = 0,
};

/// Ports `ggml_cuda_flash_attn_ext_get_f16_extra_data` (fattn-common.cuh:84 @1579b0254):
/// where in `dst`'s allocation, past `dst`'s own bytes, the F16 copies of K
/// and V go. Computed from `dst->data`, so the buffer type's size (asked
/// with whatever `data` the tensor has then) and the launch agree only
/// because both pad the end to 128 bytes.
///
/// Parameters:
/// - `dst`: a `GGML_OP_FLASH_ATTN_EXT` node.
/// - `need_f16_K`, `need_f16_V`: whether the kernel reads K and V as F16.
///
/// Return: the addresses of the two copies (0 when not needed) and the end
/// of the region.
pub fn getF16ExtraData(dst: *const ggml.impl.ggml_c.ggml_tensor, need_f16_K: bool, need_f16_V: bool) F16ExtraData {
    ggml.impl.assert(dst.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "dst->op == GGML_OP_FLASH_ATTN_EXT");

    const K_opt: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const V_opt: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[2];

    ggml.impl.assert(K_opt != null, "K != nullptr");
    ggml.impl.assert(V_opt != null, "V != nullptr");
    const K = K_opt.?;
    const V = V_opt.?;

    const V_is_K_view = vIsKView(K, V);

    var data: F16ExtraData = .{};
    data.end = @intFromPtr(dst.data) +% ggml.types.ggml_nbytes(dst);

    if (need_f16_K and K.type != ggml.impl.ggml_c.GGML_TYPE_F16) {
        data.end = stdlib.num.pad(usize, data.end, 128);
        data.K = data.end;
        data.end +%= @as(usize, @bitCast(ggml.types.ggml_nelements(K))) *% ggml.types.ggml_type_size(ggml.impl.ggml_c.GGML_TYPE_F16);
    }

    if (need_f16_V and V.type != ggml.impl.ggml_c.GGML_TYPE_F16) {
        if (V_is_K_view) {
            data.V = data.K;
        } else {
            data.end = stdlib.num.pad(usize, data.end, 128);
            data.V = data.end;
            data.end +%= @as(usize, @bitCast(ggml.types.ggml_nelements(V))) *% ggml.types.ggml_type_size(ggml.impl.ggml_c.GGML_TYPE_F16);
        }
    }

    return data;
}

/// `V->view_src && (V->view_src == K || (V->view_src == K->view_src &&
/// V->view_offs == K->view_offs))`, as both `get_f16_extra_data` and
/// `launch_fattn` spell it.
fn vIsKView(K: *const ggml.impl.ggml_c.ggml_tensor, V: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const V_src: ?*const ggml.impl.ggml_c.ggml_tensor = V.view_src;
    const K_src: ?*const ggml.impl.ggml_c.ggml_tensor = K.view_src;
    return V_src != null and (V_src.? == K or (V_src == K_src and V.view_offs == K.view_offs));
}

// -----------------------------------------------------------------------------
// K/V element types

/// Ports `ggml_cuda_fattn_kv_dtype` (fattn-common.cuh:941 @1579b0254): the
/// C++ type a kernel offsets K or V pointers by for a K/V `ggml_type`,
/// `half2` for F16 and a compile error for every other type, as the C's
/// `static_assert`. `launchFattn` divides the K/V strides by its size.
///
/// Parameters:
/// - `t`: the K or V type a kernel was instantiated for.
///
/// Return: the element type.
pub fn kvDtype(comptime t: ggml.impl.ggml_c.enum_ggml_type) type {
    if (t == ggml.impl.ggml_c.GGML_TYPE_F16) {
        return ggml.cuda.kernels.half2;
    } else {
        @compileError("bad type");
    }
}

// -----------------------------------------------------------------------------
// The launcher

/// `CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel,
/// block_size, nbytes_shared))`, on the current device. The runtime call
/// forwards to the driver's, which takes the kernel's function in the
/// current context.
fn occupancyMaxActiveBlocksPerMultiprocessor(k: ggml.cuda.kernels.Kernel, block_size: c_int, nbytes_shared: usize) c_int {
    var f: ggml.cuda.common.cuda_c.CUfunction = null;
    ggml.cuda.common.cuCheck(ggml.cuda.common.cuda_c.cuKernelGetFunction(&f, ggml.cuda.kernels.handle(k)), "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared)", @src());
    var n: c_int = 0;
    ggml.cuda.common.cuCheck(ggml.cuda.common.cuda_c.cuOccupancyMaxActiveBlocksPerMultiprocessor(&n, f, block_size, nbytes_shared), "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, fattn_kernel, block_dim.x * block_dim.y * block_dim.z, nbytes_shared)", @src());
    return n;
}

/// The arguments of `launch_fattn` that are not template parameters.
pub const LaunchArgs = struct {
    /// The main kernel, `fattn_kernel_t`.
    kernel: ggml.cuda.kernels.Kernel,
    nwarps: c_int,
    nbytes_shared: usize,
    nbatch_fa: c_int,
    need_f16_K: bool,
    need_f16_V: bool,
    stream_k: bool,
    /// Gather K/V through the sparse indices `fattn.compactMask` writes
    /// from the mask's finite entries: per query tile, up to `ncols1` times
    /// `ggml_flash_attn_ext_set_n_kv_max`'s op_params slot 4, at most the K
    /// length; no default, as the C has none.
    use_sparse: bool,
    warp_size: c_int = ggml.cuda.common.warp_size,
    /// The kernel preloads K/V asynchronously (two pipeline
    /// stages, no sparse gather), which on a GB10 makes whole tiles
    /// preferable to stream-k after a mask scan.
    async_kv_preload: bool = false,
};

/// Ports `should_use_stream_k` (fattn-common.cuh:1518 @1579b0254), the
/// lambda in `launch_fattn`: whether a stream-k kernel takes the stream-k
/// decomposition or whole tiles, which for short contexts can be faster
/// because it skips the fixup. `prefer_whole_tiles` is the lambda's capture.
fn shouldUseStreamK(prefer_whole_tiles: bool, cc: c_int, ntiles_dst: c_int, max_blocks: c_int, DKQ: c_int) bool {
    const tiles_nwaves = @divTrunc(ntiles_dst + max_blocks - 1, max_blocks);
    const tiles_efficiency_percent = @divTrunc(100 * ntiles_dst, max_blocks * tiles_nwaves);

    if (prefer_whole_tiles and tiles_efficiency_percent >= 75) {
        return false;
    }
    if (ggml.cuda.common.cc.isNvidia(cc) and cc >= ggml.cuda.common.cc.ada_lovelace) {
        return true;
    }
    if (amdWmmaAvailable(cc) and DKQ == 64) {
        return true; // TODO better configuration
    }
    return tiles_efficiency_percent < 75;
}

/// Ports `launch_fattn` (fattn-common.cuh:1309 @1579b0254). The kernels
/// take Q, K, V and the mask strides in elements, not bytes: Q's in
/// `float2`, K's and V's in `T_K_stride` and `T_V_stride`, the mask's in
/// `half`.
///
/// Parameters:
/// - `library`: the translation unit the calling case is instantiated in;
///   the helper kernels come from it.
/// - `DV`, `ncols1`, `ncols2`, `T_K_stride`, `T_V_stride`: the C's
///   template parameters (`u8` for the C's `char`).
/// - `ctx`, `dst`: the backend context and the `FLASH_ATTN_EXT` node.
/// - `a`: the C's remaining arguments.
pub fn launchFattn(
    comptime library: []const u8,
    comptime DV: comptime_int,
    comptime ncols1: comptime_int,
    comptime ncols2: comptime_int,
    comptime T_K_stride: type,
    comptime T_V_stride: type,
    ctx: *ggml.cuda.common.Context,
    dst: *ggml.impl.ggml_c.ggml_tensor,
    a: LaunchArgs,
) void {
    const ncols = ncols1 * ncols2;

    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);

    const V_is_K_view = vIsKView(K, V);

    const mask: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];
    const sinks: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[4];
    const kv_rows: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[5];

    const bias_indexed = ggml.impl.flashAttnExtBiasIsIndexed(dst);
    const bias: ?*const ggml.impl.ggml_c.ggml_tensor = if (bias_indexed) dst.src[6] else null;
    const bias_idxs: ?*const ggml.impl.ggml_c.ggml_tensor = if (bias_indexed) dst.src[7] else null;

    // with kv_rows the kernel iterates over the mask columns and reads K/V rows through kv_rows
    const n_kv_cols: i64 = if (kv_rows) |r| r.ne[0] else K.ne[1];
    ggml.impl.assert(kv_rows == null or !a.use_sparse, "!kv_rows || !use_sparse");

    const KQV = dst;

    ggml.impl.assert(Q.type == ggml.impl.ggml_c.GGML_TYPE_F32, "Q->type == GGML_TYPE_F32");
    ggml.impl.assert(KQV.type == ggml.impl.ggml_c.GGML_TYPE_F32, "KQV->type == GGML_TYPE_F32");

    ggml.impl.assert(Q.nb[0] == ggml.types.ggml_element_size(Q), "Q->nb[0] == ggml_element_size(Q)");
    ggml.impl.assert(K.nb[0] == ggml.types.ggml_element_size(K), "K->nb[0] == ggml_element_size(K)");
    ggml.impl.assert(V.nb[0] == ggml.types.ggml_element_size(V), "V->nb[0] == ggml_element_size(V)");

    ggml.impl.assert(mask == null or mask.?.type == ggml.impl.ggml_c.GGML_TYPE_F16, "!mask || mask->type == GGML_TYPE_F16");

    const pool = ctx.pool();
    const main_stream = ctx.stream();
    const id = ggml.cuda.common.getDevice();
    const cc = ggml.cuda.common.info().devices[@intCast(id)].cc;
    const nsm = ggml.cuda.common.info().devices[@intCast(id)].nsm;

    const f16_extra = getF16ExtraData(KQV, a.need_f16_K, a.need_f16_V);

    var KV_max = ggml.cuda.common.PoolAlloc(c_int).init(pool);
    defer KV_max.deinit();
    var dst_tmp = ggml.cuda.common.PoolAlloc(f32).init(pool);
    defer dst_tmp.deinit();
    var dst_tmp_meta = ggml.cuda.common.PoolAlloc(Float2).init(pool);
    defer dst_tmp_meta.deinit();

    var K_data: [*c]const u8 = @ptrCast(K.data);
    var nb11: usize = K.nb[1];
    var nb12: usize = K.nb[2];
    var nb13: usize = K.nb[3];

    var V_data: [*c]const u8 = @ptrCast(V.data);
    var nb21: usize = V.nb[1];
    var nb22: usize = V.nb[2];
    var nb23: usize = V.nb[3];

    if (a.need_f16_K and K.type != ggml.impl.ggml_c.GGML_TYPE_F16) {
        const bs: usize = @intCast(ggml.types.ggml_blck_size(K.type));
        const ts: usize = ggml.types.ggml_type_size(K.type);

        ggml.impl.assert(f16_extra.K != 0, "f16_extra.K != 0");
        const K_f16: ?*anyopaque = @ptrFromInt(f16_extra.K);
        if (ggml.types.ggml_is_contiguously_allocated(K)) {
            // with kv_rows the kernel reads only the listed rows and row 0 (for padding), so convert only those
            const to_fp16_rows: ?ggml.cuda.convert.ToFp16RowsFn = if (kv_rows != null and nb12 *% bs == @as(usize, @bitCast(K.ne[0])) *% ts and nb11 == @as(usize, @bitCast(K.ne[2])) *% nb12)
                ggml.cuda.convert.getToFp16Rows(K.type)
            else
                null;
            if (to_fp16_rows) |f| {
                f(K_data, K_f16, K.ne[0] *% K.ne[2], K.ne[1], @ptrCast(@alignCast(kv_rows.?.data)), ggml.types.ggml_nelements(kv_rows.?), main_stream);
            } else {
                const to_fp16 = ggml.cuda.convert.getToFp16(K.type).?;
                to_fp16(K_data, K_f16, ggml.types.ggml_nelements(K), main_stream);
            }

            nb11 = nb11 * bs * sizeof_half / ts;
            nb12 = nb12 * bs * sizeof_half / ts;
            nb13 = nb13 * bs * sizeof_half / ts;
        } else {
            ggml.impl.assert(K.nb[0] == ts, "K->nb[0] == ts");
            const to_fp16 = ggml.cuda.convert.getToFp16Nc(K.type).?;
            const s01 = i64Of(nb11 / ts);
            const s02 = i64Of(nb12 / ts);
            const s03 = i64Of(nb13 / ts);
            to_fp16(K_data, K_f16, K.ne[0], K.ne[1], K.ne[2], K.ne[3], s01, s02, s03, main_stream);

            nb11 = @as(usize, @bitCast(K.ne[0])) *% sizeof_half;
            nb12 = @as(usize, @bitCast(K.ne[1])) *% nb11;
            nb13 = @as(usize, @bitCast(K.ne[2])) *% nb12;
        }
        K_data = @ptrCast(K_f16);
    }

    if (a.need_f16_V and V.type != ggml.impl.ggml_c.GGML_TYPE_F16) {
        if (V_is_K_view) {
            V_data = K_data;
            nb21 = nb11;
            nb22 = nb12;
            nb23 = nb13;
        } else {
            const bs: usize = @intCast(ggml.types.ggml_blck_size(V.type));
            const ts: usize = ggml.types.ggml_type_size(V.type);

            ggml.impl.assert(f16_extra.V != 0, "f16_extra.V != 0");
            const V_f16: ?*anyopaque = @ptrFromInt(f16_extra.V);
            if (ggml.types.ggml_is_contiguously_allocated(V)) {
                const to_fp16_rows: ?ggml.cuda.convert.ToFp16RowsFn = if (kv_rows != null and nb22 *% bs == @as(usize, @bitCast(V.ne[0])) *% ts and nb21 == @as(usize, @bitCast(V.ne[2])) *% nb22)
                    ggml.cuda.convert.getToFp16Rows(V.type)
                else
                    null;
                if (to_fp16_rows) |f| {
                    f(V_data, V_f16, V.ne[0] *% V.ne[2], V.ne[1], @ptrCast(@alignCast(kv_rows.?.data)), ggml.types.ggml_nelements(kv_rows.?), main_stream);
                } else {
                    const to_fp16 = ggml.cuda.convert.getToFp16(V.type).?;
                    to_fp16(V_data, V_f16, ggml.types.ggml_nelements(V), main_stream);
                }
                V_data = @ptrCast(V_f16);

                nb21 = nb21 * bs * sizeof_half / ts;
                nb22 = nb22 * bs * sizeof_half / ts;
                nb23 = nb23 * bs * sizeof_half / ts;
            } else {
                ggml.impl.assert(V.nb[0] == ts, "V->nb[0] == ts");
                const to_fp16 = ggml.cuda.convert.getToFp16Nc(V.type).?;
                const s01 = i64Of(nb21 / ts);
                const s02 = i64Of(nb22 / ts);
                const s03 = i64Of(nb23 / ts);
                to_fp16(V_data, V_f16, V.ne[0], V.ne[1], V.ne[2], V.ne[3], s01, s02, s03, main_stream);

                nb21 = @as(usize, @bitCast(V.ne[0])) *% sizeof_half;
                nb22 = @as(usize, @bitCast(V.ne[1])) *% nb21;
                nb23 = @as(usize, @bitCast(V.ne[2])) *% nb22;
            }
            V_data = @ptrCast(V_f16);
        }
    }

    ggml.impl.assert(nb11 % @sizeOf(T_K_stride) == 0, "nb11 % sizeof(T_K_stride) == 0");
    ggml.impl.assert(nb12 % @sizeOf(T_K_stride) == 0, "nb12 % sizeof(T_K_stride) == 0");
    ggml.impl.assert(nb13 % @sizeOf(T_K_stride) == 0, "nb13 % sizeof(T_K_stride) == 0");

    ggml.impl.assert(nb21 % @sizeOf(T_V_stride) == 0, "nb21 % sizeof(T_V_stride) == 0");
    ggml.impl.assert(nb22 % @sizeOf(T_V_stride) == 0, "nb22 % sizeof(T_V_stride) == 0");
    ggml.impl.assert(nb23 % @sizeOf(T_V_stride) == 0, "nb23 % sizeof(T_V_stride) == 0");

    const ntiles_x: c_int = i32Of(@divTrunc(Q.ne[1] + ncols1 - 1, ncols1));
    const gqa_ratio: c_int = i32Of(@divTrunc(Q.ne[2], K.ne[2]));
    const ntiles_z_gqa: c_int = @divTrunc(gqa_ratio + ncols2 - 1, ncols2);
    const ntiles_dst: c_int = i32Of(@as(i64, ntiles_x * ntiles_z_gqa) * K.ne[2] * Q.ne[3]);

    // sparse: a query tile of ncols1 queries shares one index list, the union of the queries' visible columns
    var n_kv_max: i32 = 0;
    if (a.use_sparse) {
        ggml.impl.assert(mask != null, "mask != nullptr");
        const m = mask.?;
        const n_kv_max_query = ggml.impl.getOpParamsI32(KQV, 4);
        ggml.impl.assert(n_kv_max_query > 0, "n_kv_max_query > 0");
        n_kv_max = @truncate(@min(K.ne[1], @as(i64, ncols1) * n_kv_max_query));

        const n_lists: usize = @as(usize, @as(u32, @bitCast(ntiles_x))) *% @as(usize, @bitCast(m.ne[3]));

        _ = KV_max.alloc(@as(usize, @bitCast(@as(isize, n_kv_max))) *% n_lists +% n_lists);
        ggml.cuda.fattn.compactMask(m, KV_max.ptr, KV_max.ptr.? + @as(usize, @bitCast(@as(isize, n_kv_max))) *% n_lists, @truncate(Q.ne[1]), ncols1, n_kv_max, main_stream);
    }

    // Optional optimization where the mask is scanned to determine whether part of the calculation can be skipped.
    // Only worth the overhead if there is at lease one FATTN_KQ_STRIDE x FATTN_KQ_STRIDE square to be skipped or
    //     multiple sequences of possibly different lengths, or kv_rows lists that end with padding.
    // The scan reads ncols1 mask rows per tile, including the last tile.
    const scan_mask = !bias_indexed and !a.use_sparse and mask != null and mask.?.ne[2] == 1 and @divTrunc(mask.?.ne[1], ncols1) >= ntiles_x and
        @rem(n_kv_cols, kq_stride) == 0 and (Q.ne[1] >= 1024 or Q.ne[3] > 1 or kv_rows != null);
    if (scan_mask) {
        const m = mask.?;
        const s31 = i64Of(m.nb[1] / sizeof_half2);
        const s33 = i64Of(m.nb[3] / sizeof_half2);

        const blocks_num_KV_max: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(ntiles_x), .y = u32Of(Q.ne[3]), .z = 1 };
        const block_dim_KV_max: ggml.cuda.kernels.Dim3 = .{ .x = kq_stride / 2, .y = 1, .z = 1 };

        const ne_KV_max: c_int = @bitCast(blocks_num_KV_max.x *% blocks_num_KV_max.y);
        const iter_k: c_int = i32Of(@divTrunc(n_kv_cols, kq_stride));

        _ = KV_max.alloc(@intCast(ne_KV_max));
        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_mask_to_KV_max", &.{ggml.cuda.kernels.int(ncols1)})), .{
            .grid = blocks_num_KV_max,
            .block = block_dim_KV_max,
            .shmem = 0,
            .stream = main_stream,
        }, .{ @as(?*const anyopaque, m.data), @as(?[*]c_int, KV_max.ptr), iter_k, s31, s33 });
    }

    // K/V are shared by all slices when read through kv_rows
    if (kv_rows != null) {
        nb13 = 0;
        nb23 = 0;
    }

    const block_dim: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(a.warp_size), .y = u32Of(a.nwarps), .z = 1 };
    var max_blocks_per_sm: c_int = 1; // Max. number of active blocks limited by occupancy.
    max_blocks_per_sm = occupancyMaxActiveBlocksPerMultiprocessor(a.kernel, @bitCast(block_dim.x *% block_dim.y *% block_dim.z), a.nbytes_shared);
    ggml.impl.assert(max_blocks_per_sm > 0, "max_blocks_per_sm > 0");
    var parallel_blocks: c_int = max_blocks_per_sm;

    const n_kv: i64 = if (a.use_sparse) n_kv_max else n_kv_cols;
    const ntiles_KV: c_int = i32Of(@divTrunc(n_kv + a.nbatch_fa - 1, a.nbatch_fa)); // Max. number of parallel blocks limited by KV cache length.

    var blocks_num: ggml.cuda.kernels.Dim3 = .{};
    if (a.stream_k) {
        // Stream-K splits the work before the mask scan is applied, so skipped KV tiles make the blocks uneven.
        const prefer_whole_tiles = ggml.cuda.common.cc.isNvidia(cc) and cc == ggml.cuda.common.cc.gb10 and a.async_kv_preload and scan_mask;

        const max_blocks = max_blocks_per_sm * nsm;
        const use_stream_k = shouldUseStreamK(prefer_whole_tiles, cc, ntiles_dst, max_blocks, i32Of(Q.ne[0]));

        blocks_num.x = u32Of(ntiles_dst);
        blocks_num.y = 1;
        blocks_num.z = 1;

        if (use_stream_k) {
            const nblocks_stream_k_raw = @min(max_blocks, ntiles_KV * ntiles_dst);
            // Round down to a multiple of ntiles_dst so that each output tile gets the same number of blocks (avoids fixup).
            // Only do this if the occupancy loss from rounding is acceptable.
            const nblocks_stream_k_rounded = @divTrunc(nblocks_stream_k_raw, ntiles_dst) * ntiles_dst;
            const max_efficiency_loss_percent = 5;
            const efficiency_loss_percent: c_int = if (nblocks_stream_k_rounded > 0)
                @divTrunc(100 * (nblocks_stream_k_raw - nblocks_stream_k_rounded), nblocks_stream_k_raw)
            else
                100;
            const nblocks_stream_k = if (efficiency_loss_percent <= max_efficiency_loss_percent)
                nblocks_stream_k_rounded
            else
                nblocks_stream_k_raw;

            blocks_num.x = u32Of(nblocks_stream_k);
        }

        if (u32Of(ntiles_dst) % blocks_num.x != 0) { // Fixup is only needed if the SMs work on fractional tiles.
            _ = dst_tmp_meta.alloc(@as(usize, blocks_num.x) * ncols * (2 + DV / 2));
        }
    } else {
        // parallel_blocks must not be larger than what the tensor size allows:
        parallel_blocks = @min(parallel_blocks, ntiles_KV);

        // If ntiles_total % blocks_per_wave != 0 then some efficiency is lost due to tail effects.
        // Test whether parallel_blocks can be set to a higher value for better efficiency.
        const blocks_per_wave = nsm * max_blocks_per_sm;
        var nwaves_best: c_int = 0;
        var efficiency_percent_best: c_int = 0;
        var parallel_blocks_test = parallel_blocks;
        while (parallel_blocks_test <= ntiles_KV) : (parallel_blocks_test += 1) {
            const nblocks_total = ntiles_dst * parallel_blocks_test;
            const nwaves = @divTrunc(nblocks_total + blocks_per_wave - 1, blocks_per_wave);
            const efficiency_percent = @divTrunc(100 * nblocks_total, nwaves * blocks_per_wave);

            // Stop trying configurations with more waves if we already have good efficiency to avoid excessive overhead.
            if (efficiency_percent_best >= 95 and nwaves > nwaves_best) {
                break;
            }

            if (efficiency_percent > efficiency_percent_best) {
                nwaves_best = nwaves;
                efficiency_percent_best = efficiency_percent;
                parallel_blocks = parallel_blocks_test;
            }
        }

        blocks_num.x = u32Of(ntiles_x);
        blocks_num.y = u32Of(parallel_blocks);
        blocks_num.z = u32Of(@as(i64, ntiles_z_gqa) * K.ne[2] * Q.ne[3]);

        if (parallel_blocks > 1) {
            _ = dst_tmp.alloc(@bitCast(@as(i64, parallel_blocks) * ggml.types.ggml_nelements(KQV)));
            _ = dst_tmp_meta.alloc(@bitCast(@as(i64, parallel_blocks) * ggml.types.ggml_nrows(KQV)));
        }
    }

    var scale = ggml.impl.getOpParamsF32(KQV, 0);
    const max_bias = ggml.impl.getOpParamsF32(KQV, 1);
    const logit_softcap = ggml.impl.getOpParamsF32(KQV, 2);

    if (logit_softcap != 0.0) {
        scale /= logit_softcap;
    }

    const n_head: u32 = u32Of(Q.ne[2]);
    const n_head_log2: u32 = @as(u32, 1) << @intFromFloat(@floor(@as(f32, stdlib.libm.log2fInt(n_head))));

    const m0 = stdlib.libm.powf(2.0, -(max_bias) / @as(f32, @floatFromInt(n_head_log2)));
    const m1 = stdlib.libm.powf(2.0, -(max_bias / 2.0) / @as(f32, @floatFromInt(n_head_log2)));

    // TODO other tensor dimensions after removal of WMMA kernel:
    const ne01 = ggml.cuda.common.initFastdivValues(@bitCast(Q.ne[1]));

    ggml.impl.assert(@rem(@as(c_int, @bitCast(block_dim.x)), a.warp_size) == 0, "block_dim.x % warp_size == 0");

    const dst_main: ?[*]f32 = if (!a.stream_k and parallel_blocks > 1) dst_tmp.ptr else @ptrCast(@alignCast(KQV.data));
    ggml.cuda.kernels.launchPdl(a.kernel, .{
        .grid = blocks_num,
        .block = block_dim,
        .shmem = a.nbytes_shared,
        .stream = main_stream,
    }, .{
        @as(?[*]const Float2, @ptrCast(@alignCast(Q.data))),
        K_data,
        V_data,
        if (mask) |m| @as(?[*]const ggml.cuda.kernels.half, @ptrCast(@alignCast(m.data))) else @as(?[*]const ggml.cuda.kernels.half, null),
        if (sinks) |s| @as(?[*]const f32, @ptrCast(@alignCast(s.data))) else @as(?[*]const f32, null),
        @as(?[*]c_int, KV_max.ptr),
        if (kv_rows) |r| @as(?[*]const c_int, @ptrCast(@alignCast(r.data))) else @as(?[*]const c_int, null),
        dst_main,
        @as(?[*]Float2, dst_tmp_meta.ptr),
        scale,
        max_bias,
        m0,
        m1,
        n_head_log2,
        logit_softcap,
        i32Of(Q.ne[0]),
        ne01,
        i32Of(Q.ne[2]),
        i32Of(Q.ne[3]),
        i32Of(Q.nb[1] / sizeof_float2),
        i32Of(Q.nb[2] / sizeof_float2),
        i32Of(Q.nb[3] / sizeof_float2),
        i32Of(K.ne[0]),
        i32Of(n_kv),
        i32Of(K.ne[2]),
        i32Of(K.ne[3]),
        i32Of(nb11 / @sizeOf(T_K_stride)),
        i32Of(nb12 / @sizeOf(T_K_stride)),
        i64Of(nb13 / @sizeOf(T_K_stride)),
        i32Of(nb21 / @sizeOf(T_V_stride)),
        i32Of(nb22 / @sizeOf(T_V_stride)),
        i64Of(nb23 / @sizeOf(T_V_stride)),
        if (mask) |m| i32Of(m.ne[1]) else @as(i32, 0),
        if (mask) |m| i32Of(m.ne[2]) else @as(i32, 0),
        if (mask) |m| i32Of(m.ne[3]) else @as(i32, 0),
        if (mask) |m| i32Of(m.nb[1] / sizeof_half) else @as(i32, 0),
        if (mask) |m| i64Of(m.nb[2] / sizeof_half) else @as(i64, 0),
        if (mask) |m| i64Of(m.nb[3] / sizeof_half) else @as(i64, 0),
        FattnBiasIndexed{
            .bias = if (bias_indexed) @ptrCast(@alignCast(bias.?.data)) else null,
            .bias_idxs = if (bias_indexed) @ptrCast(@alignCast(bias_idxs.?.data)) else null,
            .n_bins = if (bias_indexed) bias.?.ne[0] else 0,
            .n_keys = if (bias_indexed) bias_idxs.?.ne[0] else 0,
            .query_stride = if (bias_indexed) bias.?.ne[0] *% bias.?.ne[1] else 0,
        },
    });

    const KQV_data: ?[*]f32 = @ptrCast(@alignCast(KQV.data));
    if (a.stream_k) {
        if (@rem(@as(c_int, @bitCast(blocks_num.x)), ntiles_dst) == 0 and @as(c_int, @bitCast(blocks_num.x)) > ntiles_dst) {
            // Optimized fixup: nblocks_stream_k is a multiple of ntiles_dst, launch one block per tile.
            const nblocks_sk: c_int = @bitCast(blocks_num.x);
            const bpt = @divTrunc(nblocks_sk, ntiles_dst);

            const fd0 = ggml.cuda.common.initFastdivValues(@bitCast(@as(i64, ntiles_x * ntiles_z_gqa) * K.ne[2]));
            const fd1 = ggml.cuda.common.initFastdivValues(@intCast(ntiles_x * ntiles_z_gqa));
            const fd2 = ggml.cuda.common.initFastdivValues(@intCast(ntiles_x));

            const block_dim_combine: ggml.cuda.kernels.Dim3 = .{ .x = DV, .y = 1, .z = 1 };
            const blocks_num_combine: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(ntiles_dst), .y = ncols1, .z = ncols2 };

            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_stream_k_fixup_uniform", &.{ ggml.cuda.kernels.int(DV), ggml.cuda.kernels.int(ncols1), ggml.cuda.kernels.int(ncols2) })), .{
                .grid = blocks_num_combine,
                .block = block_dim_combine,
                .shmem = 0,
                .stream = main_stream,
            }, .{ KQV_data, @as(?[*]const Float2, dst_tmp_meta.ptr), i32Of(Q.ne[1]), i32Of(Q.ne[2]), i32Of(K.ne[2]), nblocks_sk, gqa_ratio, bpt, fd0, fd1, fd2 });
        } else if (u32Of(ntiles_dst) % blocks_num.x != 0) {
            // General fixup for the cases where nblocks_stream_k < ntiles_dst.
            const total_work = ntiles_KV * ntiles_dst;

            const fd_k_j_z_ne12 = ggml.cuda.common.initFastdivValues(@bitCast(@as(i64, ntiles_KV * ntiles_x * ntiles_z_gqa) * K.ne[2]));
            const fd_k_j_z = ggml.cuda.common.initFastdivValues(@intCast(ntiles_KV * ntiles_x * ntiles_z_gqa));
            const fd_k_j = ggml.cuda.common.initFastdivValues(@intCast(ntiles_KV * ntiles_x));
            const fd_k = ggml.cuda.common.initFastdivValues(@intCast(ntiles_KV));

            const block_dim_combine: ggml.cuda.kernels.Dim3 = .{ .x = DV, .y = 1, .z = 1 };
            const blocks_num_combine: ggml.cuda.kernels.Dim3 = .{ .x = blocks_num.x, .y = ncols1, .z = ncols2 };

            ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_stream_k_fixup_general", &.{ ggml.cuda.kernels.int(DV), ggml.cuda.kernels.int(ncols1), ggml.cuda.kernels.int(ncols2) })), .{
                .grid = blocks_num_combine,
                .block = block_dim_combine,
                .shmem = 0,
                .stream = main_stream,
            }, .{ KQV_data, @as(?[*]const Float2, dst_tmp_meta.ptr), i32Of(Q.ne[1]), i32Of(Q.ne[2]), gqa_ratio, total_work, fd_k_j_z_ne12, fd_k_j_z, fd_k_j, fd_k });
        }
    } else if (parallel_blocks > 1) {
        const block_dim_combine: ggml.cuda.kernels.Dim3 = .{ .x = DV, .y = 1, .z = 1 };
        const blocks_num_combine: ggml.cuda.kernels.Dim3 = .{ .x = u32Of(Q.ne[1]), .y = u32Of(Q.ne[2]), .z = u32Of(Q.ne[3]) };
        const nbytes_shared_combine: usize = @as(usize, @intCast(parallel_blocks)) * sizeof_float2;

        ggml.cuda.kernels.launchPdl(ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_combine_results", &.{ggml.cuda.kernels.int(DV)})), .{
            .grid = blocks_num_combine,
            .block = block_dim_combine,
            .shmem = nbytes_shared_combine,
            .stream = main_stream,
        }, .{ @as(?[*]const f32, dst_tmp.ptr), @as(?[*]const Float2, dst_tmp_meta.ptr), KQV_data, parallel_blocks });
    }
}
