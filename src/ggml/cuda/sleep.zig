//! `GGML_OP_SLEEP`: the stream busy-waits for a number of microseconds.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/sleep.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/sleep.cuh` at v1.1.0 (`171527522`), the
//! `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` arm. The kernel,
//! `sleep_ns`, stays CUDA: it spins on `%globaltimer`.

const ggml = @import("../module.zig");

/// Ports `ggml_cuda_op_sleep` (sleep.cu:19 @171527522), which launches
/// one thread with `<<<>>>`: the next kernel on the stream cannot start
/// before it retires.
///
/// Parameters:
/// - `ctx`: the backend context whose stream runs the kernel.
/// - `dst`: the `GGML_OP_SLEEP` node; `op_params[0]` is the duration in
///   microseconds.
///
/// Return: nothing.
pub fn opSleep(ctx: *ggml.cuda.common.Context, dst: *ggml.impl.ggml_c.ggml_tensor) void {
    // `1000*(uint64_t) ggml_get_op_params_i32(dst, 0)`: the int32 widens
    // with its sign, then the product wraps.
    const us: i32 = ggml.impl.getOpParamsI32(dst, 0);
    const ns: u64 = 1000 *% @as(u64, @bitCast(@as(i64, us)));
    ggml.cuda.kernels.launch(ggml.cuda.kernels.get("sleep", "sleep_ns"), .{
        .grid = .{ .x = 1 },
        .block = .{ .x = 1 },
        .shmem = 0,
        .stream = ctx.stream(),
    }, .{ns});
    ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaGetLastError(), "cudaGetLastError()", @src());
}
