//! The expert-routing helper `MUL_MAT_ID`'s matrix kernels share: for each
//! expert, the tokens routed to it and where their results go.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/mmid.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/mmid.cuh` at v1.1.0 (`171527522`). The
//! kernel, `mm_ids_helper`, stays CUDA. It writes one
//! `ggml_cuda_mm_id_tile_spec` per column tile of `tile_width` instead of each expert's bounds.

const ggml = @import("../module.zig");
/// Ports `ggml_cuda_mm_id_tile_spec` (mmid.cuh:3 @171527522): the expert and
/// the column range of one tile. The host only allocates them.
pub const TileSpec = extern struct {
    expert: i32,
    col_low: i32,
    col_high: i32,
    padding: i32,

    comptime {
        if (@sizeOf(TileSpec) != 16) @compileError("bad ggml_cuda_mm_id_tile_spec size");
    }
};

/// Ports `n_unroll` (mmid.cu:69 @171527522): loop iterations the kernel
/// unrolls by hand, which the shared-memory store is padded for.
const n_unroll = 4;

/// Ports `launch_mm_ids_helper` (mmid.cu:240 @171527522). The store is at
/// most what `smpbo` holds; the kernel dumps it whenever it fills.
fn launchMmIdsHelper(
    comptime n_expert_used_template: comptime_int,
    ids: ?*const i32,
    ids_src1: ?*i32,
    ids_dst: ?*i32,
    tile_spec: ?*TileSpec,
    n_experts: c_int,
    n_tokens: c_int,
    n_expert_used_var: c_int,
    nchannels_y: c_int,
    tile_width: c_int,
    si1: c_int,
    sis1: c_int,
    write_inverse: bool,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    ggml.impl.assert(n_tokens < (1 << 22), "n_tokens          < (1 << 22) && \"too few bits in mm_ids_helper_store\"");
    ggml.impl.assert(n_expert_used_var < (1 << 10), "n_expert_used_var < (1 << 10) && \"too few bits in mm_ids_helper_store\"");

    const id = ggml.cuda.common.getDevice();
    const warp_size = ggml.cuda.common.info().devices[@intCast(id)].warp_size;
    const smpbo = ggml.cuda.common.info().devices[@intCast(id)].smpbo;
    const k = comptime ggml.cuda.kernels.get("mmid", ggml.cuda.kernels.tmpl("mm_ids_helper", &.{ggml.cuda.kernels.int(n_expert_used_template)}));
    ggml.cuda.kernels.setSharedMemoryLimit(k, smpbo);

    const tile_width_fd = ggml.cuda.common.initFastdivValues(@bitCast(@as(i64, tile_width)));

    // `sizeof(mm_ids_helper_store)` is 4: a 4-byte struct.
    const ne_shared_pad: usize = if (n_expert_used_template == 0) @intCast(@max(n_expert_used_var, warp_size)) else @intCast(n_unroll * warp_size);
    const nbytes_store_core = @min(smpbo -% ne_shared_pad * 4, @as(usize, @intCast(n_tokens)) * 4);
    const nbytes_shared = nbytes_store_core + ne_shared_pad * 4;
    const ne_store = nbytes_shared / 4;
    ggml.cuda.kernels.launch(k, .{
        .grid = .{ .x = @intCast(n_experts) },
        .block = .{ .x = @intCast(warp_size) },
        .shmem = nbytes_shared,
        .stream = stream,
    }, .{ ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, @as(c_int, @intCast(ne_store)) });
}

/// Ports `ggml_cuda_launch_mm_ids_helper` (mmid.cu:265 @171527522).
pub fn launchMmIdsHelperDispatch(
    ids: ?*const i32,
    ids_src1: ?*i32,
    ids_dst: ?*i32,
    tile_spec: ?*TileSpec,
    n_experts: c_int,
    n_tokens: c_int,
    n_expert_used: c_int,
    nchannels_y: c_int,
    tile_width: c_int,
    si1: c_int,
    sis1: c_int,
    write_inverse: bool,
    stream: ggml.cuda.common.cuda_c.cudaStream_t,
) void {
    switch (n_expert_used) {
        inline 2, 4, 6, 8, 10, 16, 32 => |n| launchMmIdsHelper(n, ids, ids_src1, ids_dst, tile_spec, n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream),
        else => launchMmIdsHelper(0, ids, ids_src1, ids_dst, tile_spec, n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream),
    }
}
