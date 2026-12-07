//! `GGML_OP_FLASH_ATTN_EXT`: which of the three kernel families a node
//! takes, and the dispatch into each.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/fattn.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/fattn.cuh` at v1.1.0 (`171527522`); the
//! sparse K/V path (`compactMask`, `mmaF16ShallUseSparse`) gives a query
//! tile of `ncols1` queries one index list, the union of what its queries see. The
//! families are in `fattn_mma.zig` (tensor cores), `fattn_tile.zig`
//! (generic) and `fattn_vec.zig` (one or two query columns); the launcher
//! they share is `fattn_common.zig`.
//!
//! # Configuration
//!
//! Which K/V type pairs have a vector instance is the build's
//! `GGML_CUDA_FA_QUANTS` (`-Dcuda-fa-quants`, default `all`; `Cuda.fa_quants`
//! in `build/llamacpp.zig`), reaching this file as
//! `config.cuda_fa_combinations` -- the list upstream's
//! `ggml_cuda_fattn_vec_instances` in `ggml/cmake/common.cmake` derives
//! from it, and the `fattn-vec` instance files the build compiles. A pair
//! with no instance takes the f16-f16 instance, K and V converted.
//! `FLASH_ATTN_AVAILABLE` is defined: neither `GGML_CUDA_NO_FA` nor MUSA.
//!
//! # The scratch space
//!
//! A K or V that is not F16 is converted into the destination tensor's own
//! allocation, past its bytes: `getAllocSize` is what the buffer type
//! reserves, and it must be exactly the C's, because the launch writes up
//! to that end.

const std = @import("std");
const ggml = @import("../module.zig");
const config = @import("config");

/// `sizeof(half)`.
const sizeof_half = 2;

/// Ports `ggml_cuda_flash_attn_ext_compact_mask` (fattn.cu:108 @171527522),
/// the non-MUSA arm (HIP compiles it too, the kernel sized to
/// the physical warp): for every group of `ncols1` queries, the
/// indices of the mask columns any of them can see, at most `n_kv_max` of
/// them, padded with -1, and in `counts` how many there are. The kernel,
/// `flash_attn_mask_to_sparse_indices` (fattn.cu:13 @171527522), stays
/// CUDA, a template over `ncols1` and `oob`, which is set when the last
/// group is partial.
/// It is in this translation unit whichever instance file's `launch_fattn`
/// asks for it, since the C's function is not a template.
pub fn compactMask(mask: *const ggml.impl.ggml_c.ggml_tensor, indices: ?[*]i32, counts: ?[*]i32, n_queries: i32, ncols1: i32, n_kv_max: i32, stream: ggml.cuda.common.cuda_c.cudaStream_t) void {
    const s31: i64 = @bitCast(mask.nb[1] / sizeof_half);
    const s33: i64 = @bitCast(mask.nb[3] / sizeof_half);
    // `dim3`'s members are `unsigned int`.
    const blocks_num: ggml.cuda.kernels.Dim3 = .{
        .x = @bitCast(@divTrunc(n_queries + ncols1 - 1, ncols1)),
        .y = @truncate(@as(u64, @bitCast(mask.ne[3]))),
        .z = 1,
    };
    const block_dim: ggml.cuda.kernels.Dim3 = .{ .x = 256, .y = 1, .z = 1 };
    const launch_params: ggml.cuda.kernels.LaunchParams = .{
        .grid = blocks_num,
        .block = block_dim,
        .shmem = 0,
        .stream = stream,
    };
    // the last group of queries is partial only if ncols1 does not divide n_queries
    ggml.impl.assert(ncols1 == 1 or ncols1 == 8, "ncols1 == 1 || ncols1 == 8");
    const kernel = if (ncols1 == 1)
        comptime ggml.cuda.kernels.get("fattn", "flash_attn_mask_to_sparse_indices<(int)1, (bool)0>")
    else if (@rem(n_queries, 8) != 0)
        comptime ggml.cuda.kernels.get("fattn", "flash_attn_mask_to_sparse_indices<(int)8, (bool)1>")
    else
        comptime ggml.cuda.kernels.get("fattn", "flash_attn_mask_to_sparse_indices<(int)8, (bool)0>");
    ggml.cuda.kernels.launchPdl(kernel, launch_params, .{ @as(?*const anyopaque, mask.data), indices, counts, @as(c_int, @truncate(mask.ne[0])), n_queries, n_kv_max, s31, s33 });
    ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaGetLastError(), "cudaGetLastError()", @src());
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse` (fattn.cu:130 @171527522),
/// the non-MUSA arm: whether a node takes the sparse-gather
/// kernel at `ncols1` x `ncols2`, given an instantiation that has one
/// (`fattn_mma.mayUseSparse`). The gather must beat the dense kernel, which
/// handles up to `64/ncols2` queries per K/V pass. Never with
/// `kv_rows` (`src[5]`), and CDNA takes it for DKQ 576; the CDNA arms are
/// false on a CUDA device.
pub fn mmaF16ShallUseSparse(cc: c_int, dst: *const ggml.impl.ggml_c.ggml_tensor, ncols1: c_int, ncols2: c_int) bool {
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const mask_opt: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];

    const max_bias = ggml.impl.getOpParamsF32(dst, 1);
    const logit_softcap = ggml.impl.getOpParamsF32(dst, 2);

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (ggml.cuda.fattn_common.amdMfmaAvailable(cc) and !ggml.cuda.fattn_mma.mayUseSparse(@truncate(Q.ne[0]), @truncate(V.ne[0]), 1, 16)) {
        return false;
    }

    const n_kv_max = ggml.impl.getOpParamsI32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const n_gather: i64 = (if (ncols1 == 1) @min(Q.ne[1], @as(i64, @divTrunc(64, ncols2))) else @as(i64, ncols1)) * @as(i64, n_kv_max);

    if (!((ggml.cuda.common.cc.isNvidia(cc) and ggml.cuda.common.turingMmaAvailable(cc)) or ggml.cuda.fattn_common.amdMfmaAvailable(cc)) or dst.src[5] != null) {
        return false;
    }
    const mask = mask_opt orelse return false;
    return n_kv_max > 0 and max_bias == 0.0 and logit_softcap == 0.0 and
        mask.ne[0] == K.ne[1] and mask.ne[1] >= Q.ne[1] and mask.ne[2] == 1 and
        K.ne[1] >= @max(@as(i64, 4096), if (ggml.cuda.common.cc.isNvidia(cc)) 2 * n_gather else 2 * @as(i64, n_kv_max));
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1` (fattn.cu:163 @171527522).
/// The sparse arm is under `!GGML_USE_MUSA` (HIP too).
fn mmaF16SwitchNcols1(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime ncols2: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const cc = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    if (comptime ggml.cuda.fattn_mma.mayUseSparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        const has_wide_sparse = comptime ggml.cuda.fattn_mma.mayUseSparse(DKQ, DV, 64 / ncols2, ncols2);
        if (!(has_wide_sparse and Q.ne[1] > 32 / ncols2) and mmaF16ShallUseSparse(cc, dst, 1, ncols2)) {
            ggml.cuda.fattn_mma.mmaF16Case(DKQ, DV, 1, ncols2, type_K, type_V, ctx, dst);
            return;
        }
    }

    if (ncols2 <= 8) {
        if (ggml.cuda.common.turingMmaAvailable(cc) and Q.ne[1] <= 8 / ncols2) {
            ggml.cuda.fattn_mma.mmaF16Case(DKQ, DV, 8 / ncols2, ncols2, type_K, type_V, ctx, dst);
            return;
        }
    }

    if (ncols2 <= 16) {
        if (Q.ne[1] <= 16 / ncols2) {
            ggml.cuda.fattn_mma.mmaF16Case(DKQ, DV, 16 / ncols2, ncols2, type_K, type_V, ctx, dst);
            return;
        }
    }

    if (Q.ne[1] <= 32 / ncols2 or (ggml.cuda.common.cc.isNvidia(cc) and ggml.cuda.common.highestCompiledArch(cc) == ggml.cuda.common.cc.turing) or
        (ggml.cuda.common.cc.isAmd(cc) and DKQ > 256))
    {
        ggml.cuda.fattn_mma.mmaF16Case(DKQ, DV, 32 / ncols2, ncols2, type_K, type_V, ctx, dst);
        return;
    }

    ggml.cuda.fattn_mma.mmaF16Case(DKQ, DV, 64 / ncols2, ncols2, type_K, type_V, ctx, dst);
}

/// `use_gqa_opt` as `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2` and
/// `ggml_cuda_get_best_fattn_kernel` both compute it: no GQA optimization
/// for a node with no mask, a mask with a head dimension, ALiBi, an
/// unpadded K/V, or a non-quantized
/// operand with a row stride not a multiple of 16 bytes.
fn gqaOpt(base: bool, Q: *const ggml.impl.ggml_c.ggml_tensor, K: *const ggml.impl.ggml_c.ggml_tensor, V: *const ggml.impl.ggml_c.ggml_tensor, mask: ?*const ggml.impl.ggml_c.ggml_tensor) bool {
    var use_gqa_opt = base;
    for ([_]?*const ggml.impl.ggml_c.ggml_tensor{ Q, K, V, mask }) |t_opt| {
        const t = t_opt orelse continue;
        if (ggml.types.ggml_is_quantized(t.type)) {
            continue;
        }
        for (1..ggml.impl.ggml_c.GGML_MAX_DIMS) |i| {
            if (t.nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    return use_gqa_opt;
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2` (fattn.cu:202 @171527522).
/// Under `kv_rows` the K/V length is the mask's column count.
fn mmaF16SwitchNcols2(comptime DKQ: comptime_int, comptime DV: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const cc = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    const KQV = dst;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const mask: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];

    // with kv_rows the kernel iterates over the mask columns
    const kv_rows: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[5];
    const n_kv: i64 = if (kv_rows) |r| r.ne[0] else K.ne[1];

    const max_bias = ggml.impl.getOpParamsF32(KQV, 1);

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    const use_gqa_opt = gqaOpt(mask != null and mask.?.ne[2] == 1 and max_bias == 0.0 and @rem(n_kv, ggml.cuda.fattn_common.kq_stride) == 0, Q, K, V, mask);

    ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");
    const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == ggml.cuda.common.cc.volta) {
        if (use_gqa_opt and @rem(gqa_ratio, 8) == 0) {
            mmaF16SwitchNcols1(DKQ, DV, 8, type_K, type_V, ctx, dst);
            return;
        }

        if (use_gqa_opt and @rem(gqa_ratio, 4) == 0) {
            mmaF16SwitchNcols1(DKQ, DV, 4, type_K, type_V, ctx, dst);
            return;
        }

        if (DKQ <= 256) {
            if (use_gqa_opt and @rem(gqa_ratio, 2) == 0) {
                mmaF16SwitchNcols1(DKQ, DV, 2, type_K, type_V, ctx, dst);
                return;
            }

            mmaF16SwitchNcols1(DKQ, DV, 1, type_K, type_V, ctx, dst);
            return;
        } else {
            ggml.impl.abort("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (ggml.cuda.fattn_common.amdWmmaAvailable(cc)) {
        if (use_gqa_opt and @rem(gqa_ratio, 8) == 0) {
            mmaF16SwitchNcols1(DKQ, DV, 8, type_K, type_V, ctx, dst);
            return;
        }

        if (use_gqa_opt and @rem(gqa_ratio, 4) == 0) {
            mmaF16SwitchNcols1(DKQ, DV, 4, type_K, type_V, ctx, dst);
            return;
        }

        if (use_gqa_opt and @rem(gqa_ratio, 2) == 0) {
            mmaF16SwitchNcols1(DKQ, DV, 2, type_K, type_V, ctx, dst);
            return;
        }
    }

    if (use_gqa_opt and gqa_ratio > 4) {
        mmaF16SwitchNcols1(DKQ, DV, 8, type_K, type_V, ctx, dst);
        return;
    }

    if (use_gqa_opt and gqa_ratio > 2) {
        mmaF16SwitchNcols1(DKQ, DV, 4, type_K, type_V, ctx, dst);
        return;
    }

    if (use_gqa_opt and gqa_ratio > 1) {
        mmaF16SwitchNcols1(DKQ, DV, 2, type_K, type_V, ctx, dst);
        return;
    }

    if (DKQ <= 256) {
        mmaF16SwitchNcols1(DKQ, DV, 1, type_K, type_V, ctx, dst);
    } else {
        ggml.impl.abort("fatal error");
    }
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16_switch_head_size` (fattn.cu:302 @171527522).
/// Head sizes 40 and 72 are taken (#30285).
fn mmaF16SwitchHeadSize(comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const cc = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;
    const KQV = dst;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const mask: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];

    switch (Q.ne[0]) {
        40 => {
            ggml.impl.assert(V.ne[0] == 40, "V->ne[0] == 40");
            mmaF16SwitchNcols2(40, 40, type_K, type_V, ctx, dst);
        },
        64 => {
            ggml.impl.assert(V.ne[0] == 64, "V->ne[0] == 64");
            mmaF16SwitchNcols2(64, 64, type_K, type_V, ctx, dst);
        },
        72 => {
            ggml.impl.assert(V.ne[0] == 72, "V->ne[0] == 72");
            mmaF16SwitchNcols2(72, 72, type_K, type_V, ctx, dst);
        },
        80 => {
            ggml.impl.assert(V.ne[0] == 80, "V->ne[0] == 80");
            mmaF16SwitchNcols2(80, 80, type_K, type_V, ctx, dst);
        },
        96 => {
            ggml.impl.assert(V.ne[0] == 96, "V->ne[0] == 96");
            mmaF16SwitchNcols2(96, 96, type_K, type_V, ctx, dst);
        },
        112 => {
            ggml.impl.assert(V.ne[0] == 112, "V->ne[0] == 112");
            mmaF16SwitchNcols2(112, 112, type_K, type_V, ctx, dst);
        },
        128 => {
            ggml.impl.assert(V.ne[0] == 128, "V->ne[0] == 128");
            mmaF16SwitchNcols2(128, 128, type_K, type_V, ctx, dst);
        },
        192 => {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            ggml.impl.assert(V.ne[0] == 128, "V->ne[0] == 128");
            const max_bias = ggml.impl.getOpParamsF32(KQV, 1);
            const use_gqa_opt = mask != null and max_bias == 0.0;
            ggml.impl.assert(use_gqa_opt, "use_gqa_opt");
            ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");
            const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));
            if (@rem(gqa_ratio, 16) == 0) {
                mmaF16SwitchNcols1(192, 128, 16, type_K, type_V, ctx, dst);
            } else {
                ggml.impl.assert(@rem(gqa_ratio, 8) == 0, "gqa_ratio % 8 == 0");
                mmaF16SwitchNcols1(192, 128, 8, type_K, type_V, ctx, dst);
            }
        },
        256 => {
            ggml.impl.assert(V.ne[0] == 256, "V->ne[0] == 256");
            mmaF16SwitchNcols2(256, 256, type_K, type_V, ctx, dst);
        },
        320 => {
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            ggml.impl.assert(V.ne[0] == 256, "V->ne[0] == 256");
            const max_bias = ggml.impl.getOpParamsF32(KQV, 1);

            const use_gqa_opt = mask != null and max_bias == 0.0;
            ggml.impl.assert(use_gqa_opt, "use_gqa_opt");
            ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");
            const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));
            ggml.impl.assert(@rem(gqa_ratio, 32) == 0, "gqa_ratio % 32 == 0");

            mmaF16SwitchNcols1(320, 256, 32, type_K, type_V, ctx, dst);
        },
        512 => {
            ggml.impl.assert(V.ne[0] == 512, "V->ne[0] == 512");
            mmaF16SwitchNcols2(512, 512, type_K, type_V, ctx, dst);
        },
        576 => {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            ggml.impl.assert(V.ne[0] == 512, "V->ne[0] == 512");
            const max_bias = ggml.impl.getOpParamsF32(KQV, 1);

            const use_gqa_opt = mask != null and max_bias == 0.0;
            ggml.impl.assert(use_gqa_opt, "use_gqa_opt");

            ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");
            const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));
            if (ggml.cuda.fattn_common.amdMfmaAvailable(cc) and mmaF16ShallUseSparse(cc, dst, 1, 16)) {
                mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
            } else if (gqa_ratio == 20 and ggml.cuda.common.cc.isNvidia(cc)) { // GLM 4.7 Flash
                if (cc >= ggml.cuda.common.cc.gb10) {
                    if (Q.ne[1] <= 8) {
                        mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
                        return;
                    }
                    mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
                    return;
                }
                if (cc >= ggml.cuda.common.cc.blackwell) {
                    if (Q.ne[1] <= 4 and K.ne[1] >= 65536) {
                        mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
                        return;
                    }
                    mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
                    return;
                }
                if (cc >= ggml.cuda.common.cc.ada_lovelace) {
                    if (Q.ne[1] <= 4) {
                        mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
                        return;
                    }
                    mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
                    return;
                }
                if (cc >= ggml.cuda.common.cc.turing) {
                    if (Q.ne[1] <= 4) {
                        if (K.ne[1] <= 16384) {
                            mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
                            return;
                        }
                        mmaF16SwitchNcols1(576, 512, 32, type_K, type_V, ctx, dst);
                        return;
                    }
                    mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
                    return;
                }
                // Volta:
                mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
            } else if (@rem(gqa_ratio, 16) == 0) {
                mmaF16SwitchNcols1(576, 512, 16, type_K, type_V, ctx, dst);
            } else {
                mmaF16SwitchNcols1(576, 512, 4, type_K, type_V, ctx, dst);
            }
        },
        else => {
            ggml.impl.abort("fatal error");
        },
    }
}

/// Ports `ggml_cuda_flash_attn_ext_mma_f16` (fattn.cu:442 @171527522): the
/// F16-F16 kernels when they were compiled (`GGML_CUDA_FA_F16_F16`, always:
/// the build adds `f16-f16` to every `GGML_CUDA_FA_QUANTS`), else the same
/// kernels with K and V converted to F16. Both arms take one instantiation.
fn mmaF16(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);

    if (comptime faCompiled(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16)) {
        if (K.type == ggml.impl.ggml_c.GGML_TYPE_F16 and V.type == ggml.impl.ggml_c.GGML_TYPE_F16) {
            mmaF16SwitchHeadSize(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    mmaF16SwitchHeadSize(ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16, ctx, dst);
}

/// The K/V types `ggml_cuda_get_fattn_vec_case` tries, in its order:
/// every V type outermost, every K type within.
const vec_types = [_]ggml.impl.ggml_c.enum_ggml_type{
    ggml.impl.ggml_c.GGML_TYPE_F16,
    ggml.impl.ggml_c.GGML_TYPE_Q4_0,
    ggml.impl.ggml_c.GGML_TYPE_Q4_1,
    ggml.impl.ggml_c.GGML_TYPE_Q5_0,
    ggml.impl.ggml_c.GGML_TYPE_Q5_1,
    ggml.impl.ggml_c.GGML_TYPE_Q8_0,
    ggml.impl.ggml_c.GGML_TYPE_BF16,
    ggml.impl.ggml_c.GGML_TYPE_F8_E4M3,
};

/// The spelling `GGML_CUDA_FA_QUANTS` and the instance files give a K or V
/// type: `ggml_type_name`'s.
///
/// Parameters:
/// - `t`: a K or V type with a FlashAttention instance.
///
/// Return: the name, static.
pub fn faTypeName(comptime t: ggml.impl.ggml_c.enum_ggml_type) []const u8 {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_F16 => "f16",
        ggml.impl.ggml_c.GGML_TYPE_Q4_0 => "q4_0",
        ggml.impl.ggml_c.GGML_TYPE_Q4_1 => "q4_1",
        ggml.impl.ggml_c.GGML_TYPE_Q5_0 => "q5_0",
        ggml.impl.ggml_c.GGML_TYPE_Q5_1 => "q5_1",
        ggml.impl.ggml_c.GGML_TYPE_Q8_0 => "q8_0",
        ggml.impl.ggml_c.GGML_TYPE_BF16 => "bf16",
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 => "f8_e4m3",
        else => @compileError("not a FlashAttention vector-kernel type"),
    };
}

/// The `GGML_CUDA_FA_<K>_<V>` define `ggml_cuda_fattn_vec_instances` (in
/// `ggml/cmake/common.cmake`) gives every translation unit: whether the
/// vector kernel's template instance for K type `type_K` and V type
/// `type_V` was compiled. Its instantiations are only referenced when it
/// was, as the C's `if constexpr` arranges, because the kernel table has
/// no entry for one that was not.
///
/// Parameters:
/// - `type_K`, `type_V`: the K and V types.
///
/// Return: whether the pair's instances were compiled.
pub fn faCompiled(comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type) bool {
    @setEvalBranchQuota(100_000);
    const name = faTypeName(type_K) ++ "-" ++ faTypeName(type_V);
    for (config.cuda_fa_combinations) |combination| {
        if (std.mem.eql(u8, combination, name)) return true;
    }
    return false;
}

/// Ports `fattn_vec_case_t` (fattn.cu:469 @171527522).
const VecCase = *const fn (ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void;

/// `ggml_cuda_flash_attn_ext_vec_case<D, type_K, type_V>` as a function
/// pointer, which the C takes by naming the template.
fn vecCaseFn(comptime D: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type) VecCase {
    return &struct {
        fn f(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
            ggml.cuda.fattn_vec.vecCase(D, type_K, type_V, ctx, dst);
        }
    }.f;
}

/// Ports `ggml_cuda_get_fattn_vec_case` (fattn.cu:472 @171527522), with
/// `FATTN_VEC_CASE` (fattn.cu:457 @171527522) unrolled over every K/V pair
/// and `FATTN_VEC_CASES_ALL_D`'s head sizes: the vector kernel for the given
/// head size and K/V types, null if its template instance was not compiled.
/// F32 K or V takes the F16 kernel; that is said once, here.
/// The `F8_E4M3` pairs are included; the C lists the pairs in a different
/// order, and at most one matches.
fn getFattnVecCase(head_size: i64, type_K_in: ggml.impl.ggml_c.enum_ggml_type, type_V_in: ggml.impl.ggml_c.enum_ggml_type) ?VecCase {
    const type_K: ggml.impl.ggml_c.enum_ggml_type = if (type_K_in == ggml.impl.ggml_c.GGML_TYPE_F32) ggml.impl.ggml_c.GGML_TYPE_F16 else type_K_in;
    const type_V: ggml.impl.ggml_c.enum_ggml_type = if (type_V_in == ggml.impl.ggml_c.GGML_TYPE_F32) ggml.impl.ggml_c.GGML_TYPE_F16 else type_V_in;
    inline for (vec_types) |type_V_case| {
        inline for (vec_types) |type_K_case| {
            if (comptime faCompiled(type_K_case, type_V_case)) {
                inline for (.{ 64, 128, 256 }) |D| {
                    if (head_size == D and type_K == type_K_case and type_V == type_V_case) {
                        return vecCaseFn(D, type_K_case, type_V_case);
                    }
                }
            }
        }
    }

    return null;
}

/// `ggml_cuda_flash_attn_ext_vec`'s function-local `static bool warned`.
var vec_warned = false;

/// Ports `ggml_cuda_flash_attn_ext_vec` (fattn.cu:550 @171527522).
fn vec(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);

    var vec_case = getFattnVecCase(Q.ne[0], K.type, V.type);
    if (vec_case == null) {
        if (!vec_warned) {
            ggml.impl.logWarn("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). " ++
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n", .{ "ggml_cuda_flash_attn_ext_vec", ggml.types.ggml_type_name(K.type), ggml.types.ggml_type_name(V.type), ggml.types.ggml_type_name(K.type), ggml.types.ggml_type_name(V.type) });
            vec_warned = true;
        }
        vec_case = getFattnVecCase(Q.ne[0], ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_F16);
    }
    ggml.impl.assert(vec_case != null, "vec_case != nullptr");
    vec_case.?(ctx, dst);
}

/// Ports `best_fattn_kernel` (fattn.cu:571 @171527522): the best
/// FlashAttention kernel for a specific GPU.
const BestKernel = enum(c_int) {
    none = 0,
    tile = 200,
    vec = 100,
    mma_f16 = 400,
};

/// Ports `ggml_cuda_fattn_kv_type_supported` (fattn.cu:579 @171527522):
/// the K/V types for which there is a vector kernel template instance;
/// other kernels convert these to f16.
fn kvTypeSupported(t: ggml.impl.ggml_c.enum_ggml_type) bool {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_F32,
        ggml.impl.ggml_c.GGML_TYPE_F16,
        ggml.impl.ggml_c.GGML_TYPE_BF16,
        ggml.impl.ggml_c.GGML_TYPE_Q4_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_1,
        ggml.impl.ggml_c.GGML_TYPE_Q5_0,
        ggml.impl.ggml_c.GGML_TYPE_Q5_1,
        ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3,
        => true,
        else => false,
    };
}

/// Ports `ggml_cuda_get_best_fattn_kernel` (fattn.cu:596 @171527522). A node
/// with `kv_rows` (`src[5]`, `ggml_flash_attn_ext_rows`) takes
/// the MMA kernel or none; one with an indexed bias takes none.
fn getBestKernel(device: c_int, dst: *const ggml.impl.ggml_c.ggml_tensor) BestKernel {
    if (ggml.ops.ggml_flash_attn_ext_has_indexed_bias(dst)) {
        return .none;
    }

    const KQV = dst;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);
    const K = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[1]);
    const V = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[2]);
    const mask: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[3];
    const kv_rows: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[5];

    // with kv_rows the kernel iterates over the mask columns
    const n_kv: i64 = if (kv_rows) |r| r.ne[0] else K.ne[1];

    const gqa_ratio: c_int = @truncate(@divTrunc(Q.ne[2], K.ne[2]));
    ggml.impl.assert(@rem(Q.ne[2], K.ne[2]) == 0, "Q->ne[2] % K->ne[2] == 0");

    const max_bias = ggml.impl.getOpParamsF32(KQV, 1);

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    const gqa_opt_applies = gqaOpt(gqa_ratio >= 2 and mask != null and mask.?.ne[2] == 1 and max_bias == 0.0 and @rem(n_kv, ggml.cuda.fattn_common.kq_stride) == 0, Q, K, V, mask);

    const cc = ggml.cuda.common.info().devices[@intCast(device)].cc;

    switch (K.ne[0]) {
        40, 64, 72, 80, 96, 128, 112, 256 => {
            if (V.ne[0] != K.ne[0]) {
                return .none;
            }
        },
        192 => {
            if (V.ne[0] != 128 or !gqa_opt_applies) {
                return .none;
            }
            if (@rem(gqa_ratio, 8) != 0) {
                return .none;
            }
        },
        320 => {
            if (V.ne[0] != 256 or !gqa_opt_applies) {
                return .none;
            }
            if (@rem(gqa_ratio, 32) != 0) {
                return .none;
            }
        },
        512 => {
            if (V.ne[0] != K.ne[0]) {
                return .none;
            }
            if (!gqa_opt_applies) {
                return .none;
            }
        },
        576 => {
            if (V.ne[0] != 512) {
                return .none;
            }
            if (!gqa_opt_applies) {
                return .none;
            }
        },
        else => return .none,
    }

    if (!kvTypeSupported(K.type) or !kvTypeSupported(V.type)) {
        return .none;
    }

    if (mask != null and mask.?.ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows != null) {
            return .none;
        }
        // the logit softcap kernels are compiled for these head sizes only
        const logit_softcap = ggml.impl.getOpParamsF32(KQV, 2);
        if (logit_softcap != 0.0 and Q.ne[0] != 128 and Q.ne[0] != 256) {
            return .none;
        }
    }

    // only the MMA kernel reads K/V through kv_rows
    if (kv_rows != null) {
        return if (ggml.cuda.common.cc.isNvidia(cc) and ggml.cuda.common.turingMmaAvailable(cc) and mask != null and Q.ne[0] != 40 and Q.ne[0] != 72)
            .mma_f16
        else
            .none;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const can_use_vector_kernel = Q.ne[0] <= 256 and @rem(Q.ne[0], 64) == 0 and Q.ne[0] != 192 and @rem(K.ne[1], ggml.cuda.fattn_common.kq_stride) == 0;

    // If Turing tensor cores are available, use them (for head sizes 40 and 72 too):
    if (ggml.cuda.common.turingMmaAvailable(cc)) {
        if (can_use_vector_kernel) {
            if (!ggml.types.ggml_is_quantized(K.type) and !ggml.types.ggml_is_quantized(V.type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const sparse_decode = gqa_opt_applies and gqa_ratio > 4 and
                    ggml.cuda.fattn_mma.mayUseSparse(@truncate(K.ne[0]), @truncate(V.ne[0]), 1, 8) and
                    mmaF16ShallUseSparse(cc, dst, 1, 8);
                if (!sparse_decode and cc >= ggml.cuda.common.cc.ada_lovelace and Q.ne[1] == 1 and Q.ne[3] == 1 and
                    !(gqa_ratio > 4 and (Q.ne[0] >= 256 or K.ne[1] >= 8192)))
                {
                    return .vec;
                }
            } else {
                if (cc >= ggml.cuda.common.cc.ada_lovelace) {
                    if (Q.ne[1] <= 2) {
                        return .vec;
                    }
                } else {
                    if (Q.ne[1] == 1) {
                        return .vec;
                    }
                }
            }
            if (!gqa_opt_applies and Q.ne[1] == 1) {
                return .vec;
            }
        }
        return .mma_f16;
    }

    const ncols2_max: c_int = if (Q.ne[0] == 320) 32 else if (Q.ne[0] == 576 or Q.ne[0] == 192) 16 else 8;
    var gqa_ratio_eff: c_int = 1;
    while (max_bias == 0.0 and (mask == null or mask.?.ne[2] == 1) and @rem(gqa_ratio, 2 * gqa_ratio_eff) == 0 and gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (ggml.cuda.common.voltaMmaAvailable(cc) and Q.ne[0] != 40 and Q.ne[0] != 72) {
        if (can_use_vector_kernel and Q.ne[1] * gqa_ratio_eff <= 2) {
            return .vec;
        }
        if (Q.ne[1] * gqa_ratio_eff <= 16) {
            return .tile; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return .mma_f16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (ggml.cuda.fattn_common.amdMfmaAvailable(cc) and mmaF16ShallUseSparse(cc, dst, 1, 16)) {
        return .mma_f16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (ggml.cuda.fattn_common.amdMfmaAvailable(cc) and Q.ne[0] != 40 and Q.ne[0] != 72) {
        if ((Q.ne[0] <= 64 and Q.ne[1] * gqa_ratio_eff > 8)) {
            return .mma_f16;
        }
        if ((Q.ne[0] <= 128 and Q.ne[1] * gqa_ratio_eff > 16)) {
            return .mma_f16;
        }
        if ((Q.ne[0] <= 256 and Q.ne[1] * gqa_ratio_eff > 64)) {
            return .mma_f16;
        }
        if (Q.ne[0] > 256 and gqa_opt_applies and Q.ne[1] * gqa_ratio_eff > 128) {
            return .mma_f16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((ggml.cuda.fattn_common.amdWmmaAvailable(cc) and gqa_opt_applies and Q.ne[0] <= 256) and Q.ne[0] != 40 and Q.ne[0] != 72 and
        Q.ne[1] * gqa_ratio_eff > @as(i64, if (Q.ne[0] <= 128) 8 else 16))
    {
        return .mma_f16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml.types.ggml_is_quantized(K.type) and !ggml.types.ggml_is_quantized(V.type)) {
            if (Q.ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return .vec;
                }
            }
        } else {
            if (Q.ne[1] <= 2) {
                return .vec;
            }
        }
    }
    return .tile;
}

/// Ports `ggml_cuda_flash_attn_ext_get_alloc_size` (fattn.cu:806 @171527522):
/// `dst`'s bytes plus room for the F16 copies of K and V the chosen kernel
/// needs.
///
/// Parameters:
/// - `device`: the buffer type's device.
/// - `dst`: a `GGML_OP_FLASH_ATTN_EXT` node.
///
/// Return: the allocation size in bytes.
pub fn getAllocSize(device: c_int, dst: *const ggml.impl.ggml_c.ggml_tensor) usize {
    ggml.impl.assert(dst.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "dst->op == GGML_OP_FLASH_ATTN_EXT");

    const Q: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[0];
    const K: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[1];
    const V: ?*const ggml.impl.ggml_c.ggml_tensor = dst.src[2];

    ggml.impl.assert(K != null, "K != nullptr");
    ggml.impl.assert(V != null, "V != nullptr");

    const kernel = getBestKernel(device, dst);

    var need_f16_K = false;
    var need_f16_V = false;

    switch (kernel) {
        .tile, .mma_f16 => {
            need_f16_K = true;
            need_f16_V = true;
        },
        .vec => {
            const f16_fallback = getFattnVecCase(Q.?.ne[0], K.?.type, V.?.type) == null;
            need_f16_K = K.?.type == ggml.impl.ggml_c.GGML_TYPE_F32 or f16_fallback;
            need_f16_V = V.?.type == ggml.impl.ggml_c.GGML_TYPE_F32 or f16_fallback;
        },
        .none => {},
    }

    const f16_extra = ggml.cuda.fattn_common.getF16ExtraData(dst, need_f16_K, need_f16_V);

    return f16_extra.end -% @intFromPtr(dst.data);
}

/// Ports `ggml_cuda_flash_attn_ext` (fattn.cu:842 @171527522).
pub fn flashAttnExt(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    ggml.cuda.common.setDevice(ctx.device);
    switch (getBestKernel(ggml.cuda.common.getDevice(), dst)) {
        .none => ggml.impl.abort("fatal error"),
        .tile => ggml.cuda.fattn_tile.flashAttnExtTile(ctx, dst),
        .vec => vec(ctx, dst),
        .mma_f16 => mmaF16(ctx, dst),
    }
}

/// Ports `ggml_cuda_flash_attn_ext_supported` (fattn.cu:859 @171527522).
pub fn supported(device: c_int, dst: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return getBestKernel(device, dst) != .none;
}
