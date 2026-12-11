//! The generic flash-attention kernel, `flash_attn_tile`, for GPUs and head
//! sizes the tensor-core kernel does not serve.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/fattn-tile.cu` and the host
//! half of `llama.cpp/ggml/src/ggml-cuda/fattn-tile.cuh` at v1.1.1
//! (`1579b0254`), the non-HIP arms (the sparse gather of
//! `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` is HIP's alone). The configuration tables are generated
//! into `fattn_config_table.zig` by `testing/scripts/gen-fattn-config`. The kernel
//! stays CUDA, one instantiation set per K/V type pair and head size in
//! `template-instances/fattn-tile-instance-<K>-<V>-dkq<DKQ>-dv<DV>.cu`, which
//! every `ggml_cuda_flash_attn_ext_tile_case` is declared `extern` against;
//! upstream instantiates only `f16-f16`.

const std = @import("std");
const ggml = @import("../module.zig");

/// The packed configuration of one table entry, as
/// `GGML_CUDA_FATTN_TILE_CONFIG_CASE` (fattn-tile.cuh:12 @1579b0254) returns it.
fn pack(e: ggml.cuda.fattn_config_table.TileCase) u32 {
    return (e.nthreads << 0) | (e.occupancy << 10) | (e.nbatch_fa << 14) | (e.nbatch_K << 23);
}

/// A family's table: the first case matching `(DKQ, DV, ncols)`, else 0.
fn lookup(cases: []const ggml.cuda.fattn_config_table.TileCase, DKQ: c_int, DV: c_int, ncols: c_int) u32 {
    for (cases) |e| {
        if (DKQ == e.DKQ and DV == e.DV and ncols == e.ncols) return pack(e);
    }
    return 0;
}

/// Ports the host `ggml_cuda_fattn_tile_get_config` (fattn-tile.cuh:315 @1579b0254).
/// The AMD arm picks the `amd` or `amd_rdna` table for an AMD compute
/// capability, which a CUDA device never has; those tables are not
/// generated, and that arm aborts instead.
fn getConfig(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) u32 {
    if (ggml.cuda.common.cc.isAmd(cc)) {
        ggml.impl.abort("ggml_cuda_fattn_tile_get_config: the AMD tables are not ported");
    }
    if (ggml.cuda.common.fastFp16Available(cc)) {
        return lookup(&ggml.cuda.fattn_config_table.tile_nvidia_fp16, DKQ, DV, ncols);
    }
    return lookup(&ggml.cuda.fattn_config_table.tile_nvidia_fp32, DKQ, DV, ncols);
}

/// Ports the host `ggml_cuda_fattn_tile_get_nthreads` (fattn-tile.cuh:344 @1579b0254).
fn getNthreads(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) c_int {
    return @intCast((getConfig(DKQ, DV, ncols, cc) >> 0) & ((1 << 10) - 1));
}

/// Ports the host `ggml_cuda_fattn_tile_get_occupancy` (fattn-tile.cuh:352 @1579b0254).
/// The kernel reads its own copy; the host has no caller, as in the C.
fn getOccupancy(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) c_int {
    return @intCast((getConfig(DKQ, DV, ncols, cc) >> 10) & ((1 << 4) - 1));
}

/// Ports the host `ggml_cuda_fattn_tile_get_nbatch_fa` (fattn-tile.cuh:360 @1579b0254).
fn getNbatchFa(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) c_int {
    return @intCast((getConfig(DKQ, DV, ncols, cc) >> 14) & ((1 << 9) - 1));
}

/// Ports the host `ggml_cuda_fattn_tile_get_nbatch_K` (fattn-tile.cuh:368 @1579b0254).
/// The kernel reads its own copy; the host has no caller, as in the C.
fn getNbatchK(DKQ: c_int, DV: c_int, ncols: c_int, cc: c_int) c_int {
    return @intCast((getConfig(DKQ, DV, ncols, cc) >> 23) & ((1 << 9) - 1));
}

/// One arm of `launch_fattn_tile_switch_ncols1`: the kernel for
/// `cols_per_block` columns, launched through `launch_fattn`. The kernel's
/// last template parameter, `use_sparse`, defaults to false, which the
/// demangled key spells out.
fn launchCols(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols2: comptime_int, comptime use_logit_softcap: bool, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, comptime bias_indexed: bool, comptime use_kv_rows: bool, comptime cols_per_block: comptime_int, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor, cc: c_int, warp_size: c_int) void {
    const T_K = ggml.cuda.fattn_common.kvDtype(type_K);
    const T_V = ggml.cuda.fattn_common.kvDtype(type_V);
    const library = comptime std.fmt.comptimePrint("fattn-tile-instance-{s}-{s}-dkq{d}-dv{d}", .{ ggml.cuda.fattn.faTypeName(type_K), ggml.cuda.fattn.faTypeName(type_V), DKQ, DV });
    const nbytes_shared: usize = 0;
    const nwarps = @divTrunc(getNthreads(DKQ, DV, cols_per_block, cc), warp_size);
    const nbatch_fa = getNbatchFa(DKQ, DV, cols_per_block, cc);
    const fattn_kernel = comptime ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_tile", &.{
        ggml.cuda.kernels.int(DKQ),
        ggml.cuda.kernels.int(DV),
        ggml.cuda.kernels.int(cols_per_block / ncols2),
        ggml.cuda.kernels.int(ncols2),
        ggml.cuda.kernels.boolean(use_logit_softcap),
        ggml.cuda.kernels.boolean(bias_indexed),
        ggml.cuda.kernels.ggmlType(type_K),
        ggml.cuda.kernels.ggmlType(type_V),
        ggml.cuda.kernels.boolean(use_kv_rows),
        ggml.cuda.kernels.boolean(false),
    }));
    ggml.cuda.fattn_common.launchFattn(library, DV, cols_per_block / ncols2, ncols2, T_K, T_V, ctx, dst, .{
        .kernel = fattn_kernel,
        .nwarps = nwarps,
        .nbytes_shared = nbytes_shared,
        .nbatch_fa = nbatch_fa,
        .need_f16_K = true,
        .need_f16_V = true,
        .stream_k = false,
        .use_sparse = false,
        .warp_size = warp_size,
    });
}

/// Ports `launch_fattn_tile_switch_ncols1` (fattn-tile.cuh:1092 @1579b0254),
/// the non-HIP arm: no sparse or 64-column variant, and `max_cols` is 32 up
/// to DKQ 256, else 16, with or without an indexed bias.
fn switchNcols1(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols2: comptime_int, comptime use_logit_softcap: bool, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, comptime bias_indexed: bool, comptime use_kv_rows: bool, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    const id = ggml.cuda.common.getDevice();
    const cc = ggml.cuda.common.info().devices[@intCast(id)].cc;
    const warp_size: c_int = 32;

    const max_cols = if (DKQ <= 256) 32 else 16;

    if (max_cols >= 32) {
        if (Q.ne[1] > 16 / ncols2) {
            launchCols(DKQ, DV, ncols2, use_logit_softcap, type_K, type_V, bias_indexed, use_kv_rows, 32, ctx, dst, cc, warp_size);
            return;
        }
    }

    if (ncols2 <= 16 and max_cols >= 16) {
        if (Q.ne[1] > 8 / ncols2) {
            launchCols(DKQ, DV, ncols2, use_logit_softcap, type_K, type_V, bias_indexed, use_kv_rows, 16, ctx, dst, cc, warp_size);
            return;
        }
    }

    if (ncols2 <= 8) {
        if (Q.ne[1] > 4 / ncols2) {
            launchCols(DKQ, DV, ncols2, use_logit_softcap, type_K, type_V, bias_indexed, use_kv_rows, 8, ctx, dst, cc, warp_size);
            return;
        }
    }

    if (ncols2 <= 4) {
        if (Q.ne[1] > 2 / ncols2) {
            launchCols(DKQ, DV, ncols2, use_logit_softcap, type_K, type_V, bias_indexed, use_kv_rows, 4, ctx, dst, cc, warp_size);
            return;
        }
    }

    if (ncols2 <= 2) {
        launchCols(DKQ, DV, ncols2, use_logit_softcap, type_K, type_V, bias_indexed, use_kv_rows, 2, ctx, dst, cc, warp_size);
        return;
    }

    ggml.impl.abort("fatal error");
}

/// Ports `launch_fattn_tile_switch_ncols2` (fattn-tile.cuh:1196 @1579b0254),
/// the non-HIP arm. An indexed bias (head sizes 64 and 128) takes
/// `ncols2` 1, with or without `kv_rows`.
fn switchNcols2(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime use_logit_softcap: bool, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const KQV = dst;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const mask: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];

    const max_bias = ggml.impl.getOpParamsF32(KQV, 1);

    ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");
    const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));

    // On NVIDIA (Pascal and older) the GQA optimizations seem to be detrimental in some cases.
    // However, for DKQ == 576, DV == 512 only the kernel variant with GQA optimizations is implemented.
    const nvidia = ggml.cuda.common.cc.isNvidia(ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc);
    const gqa_limit: c_int = if (nvidia and gqa_ratio <= 4 and DV <= 256) 16 else std.math.maxInt(c_int);
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    const use_gqa_opt = mask != null and mask.?.ne[2] == 1 and max_bias == 0.0 and Q.ne[1] <= gqa_limit and @rem(K.ne[1], ggml.cuda.fattn_common.kq_stride) == 0;

    if (DKQ == 64 or DKQ == 128) {
        if (ggml.impl.flashAttnExtBiasIsIndexed(dst)) {
            if (dst.src[5] != null) {
                switchNcols1(DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, true, ctx, dst);
            } else {
                switchNcols1(DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, false, ctx, dst);
            }
            return;
        }
    }

    if (DKQ == 320) {
        // This branch is only used for Mistral Small 4 which has a GQA ratio of 32.
        // On AMD, simply use that GQA ratio with 32 columns / block since we always have enough SRAM.
        // On NVIDIA however, the tile kernel is only used for GPUs that can't use the mma kernel (Pascal and older).
        // Therefore, use a GQA ratio of 16 with 16 columns / block to stay below 48 kiB of SRAM / block.
        if (use_gqa_opt and @rem(gqa_ratio, 16) == 0) {
            switchNcols1(DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
        ggml.impl.abort("flash-attn tile (320/256): expected GQA ratio multiple of 32");
    }

    if (DKQ == 576) {
        if (use_gqa_opt and @rem(gqa_ratio, 16) == 0) {
            switchNcols1(DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
        if (use_gqa_opt and @rem(gqa_ratio, 4) == 0) {
            switchNcols1(DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
    }

    if (DKQ == 192) {
        // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
        if (use_gqa_opt and @rem(gqa_ratio, 16) == 0) {
            switchNcols1(DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
        if (use_gqa_opt and @rem(gqa_ratio, 8) == 0) {
            switchNcols1(DKQ, DV, 8, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
        ggml.impl.abort("flash-attn tile (192/128): expected GQA ratio multiple of 8");
    }

    if (DKQ <= 512 and DKQ != 320 and DKQ != 192) {
        if (use_gqa_opt and @rem(gqa_ratio, 8) == 0) {
            switchNcols1(DKQ, DV, 8, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }

        if (use_gqa_opt and @rem(gqa_ratio, 4) == 0) {
            switchNcols1(DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }

        if (use_gqa_opt and @rem(gqa_ratio, 2) == 0) {
            switchNcols1(DKQ, DV, 2, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }

        if (DV <= 256) {
            switchNcols1(DKQ, DV, 1, use_logit_softcap, type_K, type_V, false, false, ctx, dst);
            return;
        }
    }
    ggml.impl.abort("fatal error");
}

/// Ports `ggml_cuda_flash_attn_ext_tile_case` (fattn-tile.cuh:1294 @1579b0254).
fn tileCase(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const KQV = dst;

    const logit_softcap = ggml.impl.getOpParamsF32(KQV, 2);

    if (logit_softcap == 0.0) {
        const use_logit_softcap = false;
        switchNcols2(DKQ, DV, use_logit_softcap, type_K, type_V, ctx, dst);
    } else {
        const use_logit_softcap = true;
        switchNcols2(DKQ, DV, use_logit_softcap, type_K, type_V, ctx, dst);
    }
}

/// Ports `ggml_cuda_flash_attn_ext_tile_switch_head_size` (fattn-tile.cu:5 @1579b0254).
fn switchHeadSize(comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    switch (K.ne[0]) {
        40 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(40, 40, type_K, type_V, ctx, dst);
        },
        64 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(64, 64, type_K, type_V, ctx, dst);
        },
        72 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(72, 72, type_K, type_V, ctx, dst);
        },
        80 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(80, 80, type_K, type_V, ctx, dst);
        },
        96 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(96, 96, type_K, type_V, ctx, dst);
        },
        112 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(112, 112, type_K, type_V, ctx, dst);
        },
        128 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(128, 128, type_K, type_V, ctx, dst);
        },
        192 => {
            ggml.impl.assert(V.ne[0] == 128, "V->ne[0] == 128");
            tileCase(192, 128, type_K, type_V, ctx, dst);
        },
        256 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(256, 256, type_K, type_V, ctx, dst);
        },
        320 => {
            ggml.impl.assert(V.ne[0] == 256, "V->ne[0] == 256");
            tileCase(320, 256, type_K, type_V, ctx, dst);
        },
        512 => {
            ggml.impl.assert(V.ne[0] == K.ne[0], "V->ne[0] == K->ne[0]");
            tileCase(512, 512, type_K, type_V, ctx, dst);
        },
        576 => {
            ggml.impl.assert(V.ne[0] == 512, "V->ne[0] == 512");
            tileCase(576, 512, type_K, type_V, ctx, dst);
        },
        else => {
            ggml.impl.abort("Unsupported head size");
        },
    }
}

/// Ports `ggml_cuda_flash_attn_ext_tile` (fattn-tile.cu:62 @1579b0254): the
/// F16-F16 kernels when they were compiled (`GGML_CUDA_FA_F16_F16`, always:
/// the build adds `f16-f16` to every `GGML_CUDA_FA_QUANTS`), else the same
/// kernels with K and V converted to F16. Both arms take one instantiation.
///
/// Parameters:
/// - `ctx`: the backend context.
/// - `dst`: the `GGML_OP_FLASH_ATTN_EXT` node.
pub fn flashAttnExtTile(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);

    if (comptime ggml.cuda.fattn.faCompiled(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16)) {
        if (K.type == ggml.impl.ggml_c.GGML_TYPE_F16 and V.type == ggml.impl.ggml_c.GGML_TYPE_F16) {
            switchHeadSize(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    switchHeadSize(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, ctx, dst);
}
