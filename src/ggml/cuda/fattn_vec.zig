//! The vector flash-attention kernel, `flash_attn_ext_vec`, for one or two
//! query columns: decoding.
//!
//! # Provenance
//!
//! Ported from the host half of
//! `llama.cpp/ggml/src/ggml-cuda/fattn-vec.cuh` at v1.1.0 (`171527522`).
//! The kernel stays CUDA, one instantiation set per (K type, V type) in
//! `template-instances/fattn-vec-instance-<K>-<V>.cu`, which every
//! `ggml_cuda_flash_attn_ext_vec_case` is declared `extern` against.

const std = @import("std");
const ggml = @import("../module.zig");

/// Ports `ggml_cuda_fattn_vec_get_nthreads_host` (fattn-vec.cuh:4 @171527522).
fn getNthreadsHost(cc: c_int) c_int {
    _ = cc;
    return 128;
}

/// The instance file's spelling of a K or V type.
fn typeStem(comptime t: ggml.impl.ggml_c.enum_ggml_type) []const u8 {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_F16 => "f16",
        ggml.impl.ggml_c.GGML_TYPE_Q4_0 => "q4_0",
        ggml.impl.ggml_c.GGML_TYPE_Q4_1 => "q4_1",
        ggml.impl.ggml_c.GGML_TYPE_Q5_0 => "q5_0",
        ggml.impl.ggml_c.GGML_TYPE_Q5_1 => "q5_1",
        ggml.impl.ggml_c.GGML_TYPE_Q8_0 => "q8_0",
        ggml.impl.ggml_c.GGML_TYPE_BF16 => "bf16",
        ggml.impl.ggml_c.GGML_TYPE_F8_E4M3 => "f8_e4m3",
        else => @compileError("no fattn-vec instance for this type"),
    };
}

/// Ports `ggml_cuda_flash_attn_ext_vec_case_impl` (fattn-vec.cuh:557 @171527522).
/// The C's `launch_fattn<D, cols_per_block, 1, char, char>`: K and V strides
/// in bytes.
fn vecCaseImpl(comptime D: comptime_int, comptime cols_per_block: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, comptime use_logit_softcap: bool, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const library = comptime std.fmt.comptimePrint("fattn-vec-instance-{s}-{s}", .{ typeStem(type_K), typeStem(type_V) });
    const cc = ggml.cuda.common.info().devices[@intCast(ggml.cuda.common.getDevice())].cc;

    const nthreads = getNthreadsHost(cc);
    const nwarps = @divTrunc(nthreads, ggml.cuda.common.warp_size);
    const fattn_kernel = comptime ggml.cuda.kernels.get(library, ggml.cuda.kernels.tmpl("flash_attn_ext_vec", &.{
        ggml.cuda.kernels.int(D),
        ggml.cuda.kernels.int(cols_per_block),
        ggml.cuda.kernels.ggmlType(type_K),
        ggml.cuda.kernels.ggmlType(type_V),
        ggml.cuda.kernels.boolean(use_logit_softcap),
    }));
    const need_f16_K = type_K == ggml.impl.ggml_c.GGML_TYPE_F16;
    const need_f16_V = type_V == ggml.impl.ggml_c.GGML_TYPE_F16;
    const nbytes_shared: usize = 0;
    ggml.cuda.fattn_common.launchFattn(library, D, cols_per_block, 1, u8, u8, ctx, dst, .{
        .kernel = fattn_kernel,
        .nwarps = nwarps,
        .nbytes_shared = nbytes_shared,
        .nbatch_fa = D,
        .need_f16_K = need_f16_K,
        .need_f16_V = need_f16_V,
        .stream_k = false,
        .use_sparse = false,
    });
}

/// Ports `ggml_cuda_flash_attn_ext_vec_case` (fattn-vec.cuh:570 @171527522).
pub fn vecCase(comptime D: comptime_int, comptime type_K: ggml.impl.ggml_c.enum_ggml_type, comptime type_V: ggml.impl.ggml_c.enum_ggml_type, ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    const KQV = dst;
    const Q = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, dst.src[0]);

    const logit_softcap = ggml.impl.getOpParamsF32(KQV, 2);

    if (Q.ne[1] == 1) {
        const cols_per_block = 1;
        if (logit_softcap == 0.0) {
            const use_logit_softcap = false;
            vecCaseImpl(D, cols_per_block, type_K, type_V, use_logit_softcap, ctx, dst);
        } else {
            const use_logit_softcap = true;
            vecCaseImpl(D, cols_per_block, type_K, type_V, use_logit_softcap, ctx, dst);
        }
        return;
    }

    const cols_per_block = 2;
    if (logit_softcap == 0.0) {
        const use_logit_softcap = false;
        vecCaseImpl(D, cols_per_block, type_K, type_V, use_logit_softcap, ctx, dst);
    } else {
        const use_logit_softcap = true;
        vecCaseImpl(D, cols_per_block, type_K, type_V, use_logit_softcap, ctx, dst);
    }
}
