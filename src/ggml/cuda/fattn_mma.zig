//! The tensor-core flash-attention kernel, `flash_attn_ext_f16`: its
//! configuration lookup and its launch.
//!
//! # Provenance
//!
//! Ported from the host half of
//! `llama.cpp/ggml/src/ggml-cuda/fattn-mma-f16.cuh` at v1.1.1 (`1579b0254`).
//! The K/V tile stride is `ggml_cuda_fattn_mma_get_swizzled` and one
//! inline line in `ggml_cuda_flash_attn_ext_mma_f16_case`.
//! The configuration tables are generated into `fattn_config_table.zig` by
//! `testing/scripts/gen-fattn-config`. The kernel stays CUDA, one instantiation set
//! per K/V type pair and `(ncols1, ncols2)` in
//! `template-instances/fattn-mma-f16-instance-<K>-<V>-ncols1_<n1>-ncols2_<n2>.cu`;
//! upstream instantiates only `f16-f16`.
//!
//! # Which translation unit
//!
//! `fattn-mma-f16.cuh` declares most `ggml_cuda_flash_attn_ext_mma_f16_case`
//! instantiations `extern`, so `fattn.cu` calls the instance file's copy.
//! The ones it does not declare -- every `DKQ = 192` case and `<576, 512, 2,
//! 4>` -- `fattn.cu` instantiates implicitly, and its own copy (with its own
//! `static` kernels) is the one its calls reach. `library` encodes that.

const std = @import("std");
const ggml = @import("../module.zig");

/// `sizeof(half2)`.
const sizeof_half2 = 4;

/// Ports `fattn_mma_config` (fattn-mma-f16.cuh:10 @1579b0254).
pub const Config = struct {
    /// Number of threads per CUDA block.
    nthreads: c_int,
    /// Targeted occupancy for the MMA kernel.
    occupancy: c_int,
    /// Number of KV rows per softmax rescaling of KQ rowsums and VKQ accumulators.
    nbatch_fa: c_int,
    /// Number of K half2 values in direction of DKQ to load in parallel.
    nbatch_K2: c_int,
    /// Number of V half2 values in direction of DV to load in parallel.
    nbatch_V2: c_int,
    /// Number of VKQ half2 values in direction of DV to combine in parallel.
    nbatch_combine: c_int,
    /// Number of pipeline stages to use ideally, 1 == always load data synchronously, 2 == preload data if there is hardware support.
    nstages_target: c_int,
    /// Whether the Q values should be kept permanently in registers.
    Q_in_reg: bool,
};

/// A family's table: the first case matching `(DKQ, DV, ncols)`, else its
/// default or the table it falls through to.
fn lookup(t: *const ggml.cuda.fattn_config_table.MmaTable, DKQ: c_int, DV: c_int, ncols: c_int) Config {
    for (t.cases) |e| {
        if (DKQ == e.DKQ and DV == e.DV and ncols == e.ncols) return e.config;
    }
    if (t.default) |d| return d;
    return lookup(t.fallthrough.?, DKQ, DV, ncols);
}

/// Ports the host `ggml_cuda_fattn_mma_get_config` (fattn-mma-f16.cuh:267 @1579b0254).
/// The `amd_mfma_available` and `amd_wmma_available` arms, which pick the
/// CDNA and RDNA tables, are false for every CUDA compute capability; those
/// tables are not generated.
fn getConfig(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) Config {
    if (ggml.cuda.common.ampereMmaAvailable(cc)) {
        return lookup(&ggml.cuda.fattn_config_table.mma_ampere, DKQ, DV, ncols);
    }
    if (ggml.cuda.common.turingMmaAvailable(cc)) {
        return lookup(&ggml.cuda.fattn_config_table.mma_turing, DKQ, DV, ncols);
    }
    ggml.impl.assert(ggml.cuda.common.voltaMmaAvailable(cc), "volta_mma_available(cc)");
    return lookup(&ggml.cuda.fattn_config_table.mma_volta, DKQ, DV, ncols);
}

/// Ports `get_cols_per_warp` (fattn-mma-f16.cuh:373 @1579b0254).
fn getColsPerWarp(cc: c_int) c_int {
    if (ggml.cuda.common.turingMmaAvailable(cc) or ggml.cuda.fattn_common.amdWmmaAvailable(cc) or ggml.cuda.fattn_common.amdMfmaAvailable(cc)) {
        return 16;
    } else {
        // Volta
        return 32;
    }
}

/// Ports the host `ggml_cuda_fattn_mma_get_nstages` (fattn-mma-f16.cuh:398 @1579b0254),
/// with `ggml_cuda_fattn_mma_get_nstages_target` (fattn-mma-f16.cuh:349 @1579b0254)
/// inlined.
fn getNstages(DKQ: c_int, DV: c_int, ncols1: c_int, ncols2: c_int, cc: c_int) c_int {
    return if (ggml.cuda.common.cpAsyncAvailable(cc) and ncols2 >= 2) getConfig(DKQ, DV, ncols1 * ncols2, cc).nstages_target else 0;
}

/// The translation unit that holds `ggml_cuda_flash_attn_ext_mma_f16_case
/// <DKQ, DV, ncols1, ncols2, type_K, type_V>` as `fattn.cu` reaches it: the
/// instance file for every case `fattn-mma-f16.cuh` declares `extern` -- its
/// `DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2` lines and the `extern` list after
/// them, all `f16-f16` -- and `fattn` itself for the rest.
fn library(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols1: comptime_int, comptime ncols2: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type) []const u8 {
    const all_ncols2_dkq = [_]comptime_int{ 40, 64, 72, 80, 96, 112, 128, 256 };
    const extern_list = [_][4]comptime_int{
        .{ 512, 512, 4, 2 },  .{ 512, 512, 8, 2 },  .{ 512, 512, 16, 2 }, .{ 512, 512, 32, 2 },
        .{ 512, 512, 2, 4 },  .{ 512, 512, 4, 4 },  .{ 512, 512, 8, 4 },  .{ 512, 512, 16, 4 },
        .{ 512, 512, 1, 8 },  .{ 512, 512, 2, 8 },  .{ 512, 512, 4, 8 },  .{ 512, 512, 8, 8 },
        .{ 576, 512, 1, 16 }, .{ 576, 512, 2, 16 }, .{ 576, 512, 4, 16 }, .{ 320, 256, 1, 32 },
        .{ 320, 256, 2, 32 }, .{ 576, 512, 4, 4 },  .{ 576, 512, 8, 4 },  .{ 576, 512, 16, 4 },
        .{ 576, 512, 1, 32 }, .{ 576, 512, 2, 32 },
    };
    const declared = blk: {
        if (type_K != ggml.impl.ggml_c.GGML_TYPE_F16 or type_V != ggml.impl.ggml_c.GGML_TYPE_F16) break :blk false;
        // `DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(DKQ, DV, ncols)` for ncols in
        // {8, 16, 32, 64}: every `ncols2` in {1, 2, 4, 8, 16} with
        // `ncols1 = ncols / ncols2`.
        for (all_ncols2_dkq) |d| {
            if (DKQ == d and DV == d) {
                for ([_]comptime_int{ 8, 16, 32, 64 }) |ncols| {
                    for ([_]comptime_int{ 1, 2, 4, 8, 16 }) |n2| {
                        if (ncols1 == ncols / n2 and ncols2 == n2) break :blk true;
                    }
                }
            }
        }
        for (extern_list) |e| {
            if (DKQ == e[0] and DV == e[1] and ncols1 == e[2] and ncols2 == e[3]) break :blk true;
        }
        break :blk false;
    };
    return if (declared)
        std.fmt.comptimePrint("fattn-mma-f16-instance-f16-f16-ncols1_{d}-ncols2_{d}", .{ ncols1, ncols2 })
    else
        "fattn";
}

/// Ports the host `ggml_cuda_fattn_mma_get_swizzled` (fattn-mma-f16.cuh:382 @1579b0254):
/// a K/V shared-memory tile is XOR-swizzled instead of padded by four
/// `half2` when there is ldmatrix (Turing and later) and both the K and the
/// V batch are a multiple of 32 `half2`. The kernels compute the same at
/// compile time; the host needs it to size the dynamic shared memory.
/// There is no `ggml_cuda_fattn_mma_bank_aligned` and no
/// `ggml_cuda_fattn_mma_get_stride_tile`: `mmaF16Case` writes the one line
/// inline as the C does.
fn getSwizzled(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) bool {
    const cfg = getConfig(DKQ, DV, ncols, cc);
    return ggml.cuda.common.turingMmaAvailable(cc) and
        @rem(cfg.nbatch_K2, 32) == 0 and @rem(cfg.nbatch_V2, 32) == 0;
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse` (fattn-mma-f16.cuh:1836 @1579b0254):
/// the `(DKQ, DV, ncols1, ncols2)` instantiations that have a sparse-gather
/// kernel, `use_sparse = true`. `fattn.zig`'s `ncols1` switch asks it too,
/// at compile time, and `getBestKernel` at run time.
pub fn mayUseSparse(DKQ: c_int, DV: c_int, ncols1: c_int, ncols2: c_int) bool {
    return (DKQ == 512 and DV == 512 and ncols1 == 1 and ncols2 == 8) or
        (DKQ == 576 and DV == 512 and ncols1 == 1 and ncols2 == 16) or
        (DKQ == 256 and DV == 256 and ncols1 == 1 and ncols2 == 8) or
        (DKQ == 256 and DV == 256 and ncols1 == 8 and ncols2 == 8);
}

/// `flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse, type_K, type_V>`.
fn kernel(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols1: comptime_int, comptime ncols2: comptime_int, comptime use_logit_softcap: bool, comptime V_is_K_view: bool, comptime use_sparse: bool, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type) ggml.cuda.kernels.Kernel {
    return ggml.cuda.kernels.get(library(DKQ, DV, ncols1, ncols2, type_K, type_V), ggml.cuda.kernels.tmpl("flash_attn_ext_f16", &.{
        ggml.cuda.kernels.int(DKQ),
        ggml.cuda.kernels.int(DV),
        ggml.cuda.kernels.int(ncols1),
        ggml.cuda.kernels.int(ncols2),
        ggml.cuda.kernels.boolean(use_logit_softcap),
        ggml.cuda.kernels.boolean(V_is_K_view),
        ggml.cuda.kernels.boolean(use_sparse),
        ggml.cuda.kernels.ggmlType(type_K),
        ggml.cuda.kernels.ggmlType(type_V),
    }));
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_case` (fattn-mma-f16.cuh:2077 @1579b0254).
/// The shared Q tile is sized by `DKQ` padded to 16, for the
/// head sizes 40 and 72.
///
/// The C raises each kernel's dynamic shared-memory limit once per device
/// behind a function-local `static bool[GGML_CUDA_MAX_DEVICES]`, one per
/// instantiation, softcap and sparse branch; `kernels.setSharedMemoryLimit`
/// keeps the same once-per-(device, kernel) flag. The C's sparse arm
/// raises the limit under `!GGML_USE_MUSA` implicitly, being inside the
/// `!GGML_USE_MUSA` block (HIP compiles it too); MUSA is not
/// defined here.
pub fn mmaF16Case(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols1: comptime_int, comptime ncols2: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const T_K = ggml.cuda.fattn_common.kvDtype(type_K);
    const T_V = ggml.cuda.fattn_common.kvDtype(type_V);

    const KQV = dst;
    const id = ggml.cuda.common.getDevice();
    const cc = ggml.cuda.common.info().devices[@intCast(id)].cc;

    const ncols = ncols1 * ncols2;

    const config = getConfig(DKQ, DV, ncols, cc);
    const nthreads = config.nthreads;
    const nbatch_fa = config.nbatch_fa;
    const nbatch_K2 = config.nbatch_K2;
    const nbatch_V2 = config.nbatch_V2;
    const nbatch_combine = config.nbatch_combine;
    const Q_in_reg = config.Q_in_reg;
    const nstages = getNstages(DKQ, DV, ncols1, ncols2, cc);

    const cols_per_warp = @min(ncols, getColsPerWarp(cc));
    const warp_size_host = ggml.cuda.common.info().devices[@intCast(ctx.device)].warp_size;
    const nwarps = @divTrunc(nthreads, warp_size_host);

    const V_is_K_view = DKQ == 576; // Guaranteed by the kernel selection logic in fattn.cu
    const DKQp = (DKQ + 15) / 16 * 16;

    // KV tile strides must match flash_attn_ext_f16_iter / _process_tile.
    const swz = getSwizzled(DKQ, DV, ncols, cc);
    const stride_tile_K = if (swz) nbatch_K2 else nbatch_K2 + 4;
    const stride_tile_V = if (V_is_K_view) stride_tile_K else (if (swz) nbatch_V2 else nbatch_V2 + 4);
    const nbytes_shared_KV_1stage: usize = @as(usize, @intCast(nbatch_fa * @max(stride_tile_K, stride_tile_V))) * sizeof_half2;
    const nbytes_shared_KV_2stage: usize = @as(usize, @intCast(nbatch_fa * (stride_tile_K + stride_tile_V))) * sizeof_half2;
    const nbytes_shared_Q: usize = @as(usize, ncols * (DKQp / 2 + 4)) * sizeof_half2;
    const nbytes_shared_mask: usize = @as(usize, @intCast(ncols1 * (@divTrunc(nbatch_fa, 2) + 4))) * sizeof_half2;
    const nbytes_shared_combine: usize = @as(usize, @intCast(nwarps * cols_per_warp * (nbatch_combine + 4))) * sizeof_half2;

    const nbytes_shared_KV = if (nstages <= 1) nbytes_shared_KV_1stage else nbytes_shared_KV_2stage;

    const nbytes_shared_total = @max(nbytes_shared_combine, if (Q_in_reg)
        @max(nbytes_shared_Q, nbytes_shared_KV + nbytes_shared_mask)
    else
        nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask);

    const logit_softcap = ggml.impl.getOpParamsF32(KQV, 2);

    var fattn_kernel: ggml.cuda.kernels.Kernel = undefined;
    var use_sparse = false;
    if (logit_softcap == 0.0) {
        const use_logit_softcap = false;
        if (comptime mayUseSparse(DKQ, DV, ncols1, ncols2)) {
            if (ggml.cuda.fattn.mmaF16ShallUseSparse(cc, dst, ncols1, ncols2)) {
                const use_sparse_kernel = true;
                fattn_kernel = comptime kernel(DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V);
                use_sparse = true;
                ggml.cuda.kernels.setSharedMemoryLimit(fattn_kernel, nbytes_shared_total);
            } else {
                const use_sparse_kernel = false;
                fattn_kernel = comptime kernel(DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V);
                ggml.cuda.kernels.setSharedMemoryLimit(fattn_kernel, nbytes_shared_total);
            }
        } else {
            const use_sparse_kernel = false;
            fattn_kernel = comptime kernel(DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V);
            ggml.cuda.kernels.setSharedMemoryLimit(fattn_kernel, nbytes_shared_total);
        }
    } else {
        const use_logit_softcap = true;
        const use_sparse_kernel = false;
        fattn_kernel = comptime kernel(DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V);
        ggml.cuda.kernels.setSharedMemoryLimit(fattn_kernel, nbytes_shared_total);
    }

    const async_kv_preload = nstages == 2 and !use_sparse;
    ggml.cuda.fattn_common.launchFattn(comptime library(DKQ, DV, ncols1, ncols2, type_K, type_V), DV, ncols1, ncols2, T_K, T_V, ctx, dst, .{
        .kernel = fattn_kernel,
        .nwarps = nwarps,
        .nbytes_shared = nbytes_shared_total,
        .nbatch_fa = nbatch_fa,
        .need_f16_K = true,
        .need_f16_V = true,
        .stream_k = true,
        .use_sparse = use_sparse,
        .warp_size = warp_size_host,
        .async_kv_preload = async_kv_preload,
    });
}
