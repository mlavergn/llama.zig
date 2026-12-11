//! Memory-range tracking and the graph reordering built on it.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-metal/ggml-metal-common.cpp` at
//! v1.1.1 (`1579b0254`). Each declaration below names the C++ it replaces
//! and the line it began at.
//!
//! # Nothing here touches Metal
//!
//! Its own header opens "helper functions for ggml-metal that are too
//! difficult to implement in Objective-C", and the body is exactly that:
//! interval arithmetic over buffer addresses, and a reordering pass the C
//! itself notes "is generic and not specific to metal". That makes it the
//! right first unit of the Metal group — it proves the swap mechanism for
//! `ggml-metal/` without any of the Metal API.
//!
//! # Why reordering is worth doing at all
//!
//! Two ops can run concurrently when neither writes memory the other
//! touches. `MemRanges` is the set of intervals the current concurrent
//! group already reads and writes; `ggml_graph_optimize` walks the graph
//! pulling later nodes forward into that group whenever they fit, and
//! starts a new group when one does not.
//!
//! # Its gate is `make node-diff ARGS=--gpu`
//!
//! A reorder is observable: `node-diff` hashes every node's output **in
//! graph order**, so a different permutation from the reference's shows up
//! as a mismatch even when every value is individually right. Measured
//! before porting — Metal node hashes are reproducible run to run and
//! across builds, 2750 nodes at one and four threads.

const std = @import("std");
const ggml = @import("../module.zig");

/// The C `new`s and `delete`s this, and nothing hands it an allocator.
/// libc's is what a C entry point can reach — the same reasoning as
/// `backend_reg.zig`, `backend.zig` and `cpu_backend.zig`.
/// Ports `enum ggml_mem_range_type` (ggml-metal-common.h:17 @1579b0254).
pub const RangeType = enum(c_int) {
    src = 0,
    dst = 1,
};

/// Ports `struct ggml_mem_range` (ggml-metal-common.cpp:164 @1579b0254): an
/// interval `[p0, p1)` within the buffer `pb`.
const MemRange = struct {
    /// Buffer id.
    pb: u64,
    /// Begin.
    p0: u64,
    /// End.
    p1: u64,
    pt: RangeType,
};

/// Ports `ggml_metal_fwht_supported_size` (ggml-metal-common.cpp:13
/// @1579b0254): the FWHT sizes there are kernels for. Must stay in sync
/// with the `kernel_fwht_<type>_<N>` templates in `misc.metal`. Widths up
/// to 512 run on the simdgroup kernel; the wider ones allocate `float[N]`
/// of threadgroup memory, so they exist only where that fits.
fn fwhtSupportedSize(n: i64, max_tg_mem: usize) bool {
    if (n == 64 or n == 128 or n == 256 or n == 512) {
        return true;
    }

    if (n == 1024 or n == 2048 or n == 4096 or n == 8192) {
        return @as(usize, @intCast(n)) * @sizeOf(f32) <= max_tg_mem;
    }

    return false;
}

/// Ports `ggml_metal_op_mul_mat_use_fwht` (ggml-metal-common.cpp:28
/// @1579b0254).
///
/// Whether a Hadamard-hinted `MUL_MAT` goes to the FWHT kernels. The
/// encoder and the Objective-C `supports_op` must ask the same question:
/// an F16 `src[1]` that `supports_op` admits and the dispatch then lets
/// fall through reaches the generic path, which has no F32-by-F16 kernel.
/// It takes the device's threadgroup memory, which decides
/// the widths above 512.
pub fn ggml_metal_op_mul_mat_use_fwht(op: *const ggml.impl.ggml_c.ggml_tensor, max_tg_mem: usize) callconv(.c) bool {
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[1]);
    return ggml.impl.getOpParamsI32(op, 1) == ggml.impl.ggml_c.GGML_HINT_SRC0_IS_HADAMARD and
        op.type == ggml.impl.ggml_c.GGML_TYPE_F32 and
        (src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src1.type == ggml.impl.ggml_c.GGML_TYPE_F16) and
        ggml.types.ggml_is_contiguous(src1) and
        ggml.types.ggml_is_contiguous(op) and
        ggml.types.ggml_are_same_shape(src1, op) and
        fwhtSupportedSize(src1.ne[0], max_tg_mem);
}

/// Ports `ggml_metal_op_mul_mat_use_mm` (ggml-metal-common.cpp:35 @1579b0254).
///
/// Whether `MUL_MAT` takes the matrix-matrix kernel rather than a
/// matrix-vector one: the break-even the encoder and the Objective-C
/// `supports_op` must agree on, which is why it lives here and not in the
/// encoder. The matrix-matrix kernel needs simdgroup matrices (A14/M1 and
/// later). It takes `K` from 32 (#30982).
pub fn ggml_metal_op_mul_mat_use_mm(op: *const ggml.impl.ggml_c.ggml_tensor, has_simdgroup_mm: bool) callconv(.c) bool {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[1]);
    const ne00 = src0.ne[0];
    const ne11 = src1.ne[1];

    return !ggml.types.ggml_is_transposed(src0) and
        !ggml.types.ggml_is_transposed(src1) and
        has_simdgroup_mm and ne11 > 8 and ne00 >= 32;
}

/// Ports `ggml_metal_op_mul_mat_id_use_mm` (ggml-metal-common.cpp:44 @1579b0254).
///
/// `MUL_MAT_ID`'s counterpart: the matrix-matrix kernel once the batch
/// (`ne21`, rows of the expert ids) reaches 32 -- and only
/// for at most 1024 experts, the most the id-map kernel's one threadgroup
/// (a thread per expert) and its function constant take.
pub fn ggml_metal_op_mul_mat_id_use_mm(op: *const ggml.impl.ggml_c.ggml_tensor, has_simdgroup_mm: bool) callconv(.c) bool {
    const ne00 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]).ne[0];
    const ne02 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]).ne[2];
    const ne21 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[2]).ne[1];

    return has_simdgroup_mm and ne00 >= 64 and ne02 <= 1024 and ne21 >= 32;
}

/// Ports `GGML_METAL_MMA_ROWS_MAX` (ggml-metal-common.cpp:53 @1579b0254):
/// the most `src1` rows of the few-row MMA kernels.
const mma_rows_max: i64 = 16;

/// Ports `GGML_METAL_MMA_TILE_ROWS` (ggml-metal-common.cpp:56 @1579b0254):
/// `src1` rows per 8x8 simdgroup matrix tile of the few-row MMA kernels.
const mma_tile_rows: i64 = 8;

/// Ports `GGML_METAL_MMA_K_CHUNK` (ggml-metal-common.cpp:59 @1579b0254):
/// weights per K step of the q5_K and generic few-row MMA kernels.
const mma_k_chunk: i64 = 64;

/// Ports `enum ggml_metal_mma_kind` (ggml-metal-common.h:62 @1579b0254):
/// the few-row MMA kernel family for a `src0` type -- per 32-weight block
/// (q4_0, and q8_0 with one tile), q5_K, or the generic 64-weight chunk.
pub const MmaKind = enum(c_int) {
    blk = 0,
    q5_k = 1,
    gen = 2,
};

/// Ports `ggml_metal_mul_mv_mma_kind` (ggml-metal-common.cpp:61 @1579b0254).
pub fn ggml_metal_mul_mv_mma_kind(@"type": ggml.impl.ggml_c.enum_ggml_type, rt: c_int) callconv(.c) MmaKind {
    if (@"type" == ggml.impl.ggml_c.GGML_TYPE_Q4_0 or (@"type" == ggml.impl.ggml_c.GGML_TYPE_Q8_0 and rt == 1)) {
        return .blk;
    }
    return if (@"type" == ggml.impl.ggml_c.GGML_TYPE_Q5_K) .q5_k else .gen;
}

/// Ports `ggml_metal_mul_mv_mma_rt` (ggml-metal-common.cpp:68 @1579b0254):
/// the `src1` tiles of the few-row MMA kernels -- one 8-row tile, or two
/// above 8 rows.
pub fn ggml_metal_mul_mv_mma_rt(op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) c_int {
    return if (ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[1]).ne[1] > mma_tile_rows) 2 else 1;
}

/// Ports `ggml_metal_mul_mv_mma_type_supported` (ggml-metal-common.cpp:72
/// @1579b0254). Every `src0` type `mul_mv_mma.metal`
/// instantiates: BF16, the 1- and 2-bit types, MXFP4, NVFP4, the remaining
/// k-quants, the i-quants and TQ2_0 join the first ten.
fn mulMvMmaTypeSupported(@"type": ggml.impl.ggml_c.enum_ggml_type) bool {
    return switch (@"type") {
        ggml.impl.ggml_c.GGML_TYPE_F32,
        ggml.impl.ggml_c.GGML_TYPE_F16,
        ggml.impl.ggml_c.GGML_TYPE_Q4_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_1,
        ggml.impl.ggml_c.GGML_TYPE_Q5_0,
        ggml.impl.ggml_c.GGML_TYPE_Q5_1,
        ggml.impl.ggml_c.GGML_TYPE_Q8_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_K,
        ggml.impl.ggml_c.GGML_TYPE_Q6_K,
        ggml.impl.ggml_c.GGML_TYPE_BF16,
        ggml.impl.ggml_c.GGML_TYPE_Q1_0,
        ggml.impl.ggml_c.GGML_TYPE_Q2_0,
        ggml.impl.ggml_c.GGML_TYPE_MXFP4,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4,
        ggml.impl.ggml_c.GGML_TYPE_Q2_K,
        ggml.impl.ggml_c.GGML_TYPE_Q3_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XS,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_M,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS,
        ggml.impl.ggml_c.GGML_TYPE_TQ2_0,
        => true,
        else => false,
    };
}

/// Ports `ggml_metal_mul_mv_mma_k_step` (ggml-metal-common.cpp:107
/// @1579b0254): the weights of K per simdgroup step of the few-row MMA
/// kernel for a `src0` type and `rt` `src1` tiles, 0 if none takes the
/// type.
pub fn ggml_metal_mul_mv_mma_k_step(@"type": ggml.impl.ggml_c.enum_ggml_type, rt: c_int) callconv(.c) i64 {
    if (!mulMvMmaTypeSupported(@"type")) {
        return 0;
    }
    return if (ggml_metal_mul_mv_mma_kind(@"type", rt) == .blk) ggml.types.ggml_blck_size(@"type") else mma_k_chunk;
}

/// Ports `ggml_metal_mul_mat_mma_type_ok` (ggml-metal-common.cpp:114
/// @1579b0254).
fn mulMatMmaTypeOk(op: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]);
    const step = ggml_metal_mul_mv_mma_k_step(src0.type, ggml_metal_mul_mv_mma_rt(op));

    return step > 0 and @rem(src0.ne[0], step) == 0 and src0.nb[0] == ggml.types.ggml_type_size(src0.type);
}

/// Ports `ggml_metal_mul_mv_mma_rows_min` (ggml-metal-common.cpp:122
/// @1579b0254): the fewest `src1` rows at which the few-row MMA kernels
/// beat the mat-vec kernels (measured upstream, on an M3 Ultra).
fn mulMvMmaRowsMin(@"type": ggml.impl.ggml_c.enum_ggml_type) i64 {
    return switch (@"type") {
        ggml.impl.ggml_c.GGML_TYPE_F32 => 6,
        ggml.impl.ggml_c.GGML_TYPE_TQ2_0 => 5,
        ggml.impl.ggml_c.GGML_TYPE_BF16 => 4,
        ggml.impl.ggml_c.GGML_TYPE_F16,
        ggml.impl.ggml_c.GGML_TYPE_Q2_0,
        ggml.impl.ggml_c.GGML_TYPE_Q4_K,
        ggml.impl.ggml_c.GGML_TYPE_Q5_0,
        ggml.impl.ggml_c.GGML_TYPE_Q5_1,
        ggml.impl.ggml_c.GGML_TYPE_Q2_K,
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL,
        ggml.impl.ggml_c.GGML_TYPE_MXFP4,
        ggml.impl.ggml_c.GGML_TYPE_NVFP4,
        => 3,
        else => 2,
    };
}

/// Ports `ggml_metal_op_mul_mat_use_mma` (ggml-metal-common.cpp:145
/// @1579b0254).
///
/// Whether `MUL_MAT` takes the few-row MMA kernels (`mul_mv_mma.metal`):
/// 2 to 16 F32 `src1` rows, depending on the type, over a `src0` whose row
/// is a whole number of K steps. Asked by the encoder and by the fusion
/// table's `MUL_MAT + ADD` check, so the two agree on when the residual
/// can be added in the kernel's store.
pub fn ggml_metal_op_mul_mat_use_mma(op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    const src0 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]);
    const src1 = ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[1]);

    const int16_max = std.math.maxInt(i16);

    // the batch shape goes into int16 function constants
    const batch_ok = src1.ne[2] <= int16_max and @divTrunc(src1.ne[2], src0.ne[2]) <= int16_max and
        @divTrunc(src1.ne[3], src0.ne[3]) <= int16_max;

    return mulMatMmaTypeOk(op) and batch_ok and
        src1.type == ggml.impl.ggml_c.GGML_TYPE_F32 and src1.ne[1] >= mulMvMmaRowsMin(src0.type) and src1.ne[1] <= mma_rows_max and
        !ggml.types.ggml_is_transposed(src0) and !ggml.types.ggml_is_transposed(src1) and
        src1.nb[0] == @sizeOf(f32) and src1.nb[1] % 16 == 0 and src1.nb[2] % 16 == 0 and src1.nb[3] % 16 == 0;
}

/// Ports `ggml_metal_op_mul_mat_may_use_mma` (ggml-metal-common.cpp:158
/// @1579b0254): the graph-structure half of `use_mma`, which the graph
/// optimizer can ask before the batch size is known.
pub fn ggml_metal_op_mul_mat_may_use_mma(op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    return mulMvMmaTypeSupported(ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[0]).type) and
        ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[1]).type == ggml.impl.ggml_c.GGML_TYPE_F32;
}

/// Ports `struct ggml_mem_ranges` (ggml-metal-common.cpp:173 @1579b0254).
///
/// Opaque to every caller — the C's `ggml_mem_ranges_t` is a pointer to an
/// incomplete type — so the layout is ours to choose.
pub const MemRanges = struct {
    ranges: std.ArrayList(MemRange),
    debug: c_int = 0,
};

/// Ports `ggml_mem_ranges_init` (ggml-metal-common.cpp:179 @1579b0254).
///
/// Parameters:
/// - `debug`: the C's debug level; above 2, every range is logged.
///
/// Return: a new range set, owned by the caller and released with
/// `ggml_mem_ranges_free`.
pub fn ggml_mem_ranges_init(debug: c_int) callconv(.c) ?*MemRanges {
    // `new` in the C, so a failure terminates rather than returning null.
    const res = std.heap.c_allocator.create(MemRanges) catch ggml.impl.abort("out of memory allocating a memory-range set");
    res.* = .{ .ranges = .empty, .debug = debug };
    // The C's `reserve(256)`. A failure here alone is not fatal -- the
    // list grows on demand -- so unlike the rest of this file it is
    // allowed to pass.
    res.ranges.ensureTotalCapacity(std.heap.c_allocator, 256) catch {};
    return res;
}

/// Ports `ggml_mem_ranges_free` (ggml-metal-common.cpp:188 @1579b0254).
pub fn ggml_mem_ranges_free(mrs: ?*MemRanges) callconv(.c) void {
    const m = mrs orelse return;
    m.ranges.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(m);
}

/// Ports `ggml_mem_ranges_reset` (ggml-metal-common.cpp:192 @1579b0254).
pub fn ggml_mem_ranges_reset(mrs: *MemRanges) callconv(.c) void {
    mrs.ranges.clearRetainingCapacity();
}

/// Ports the `ggml_mem_range` overload of `ggml_mem_ranges_add`
/// (ggml-metal-common.cpp:196 @1579b0254).
///
/// The C has two functions of this name, separated by their parameter
/// type; Zig has no overloading, so the private one is spelled out.
///
/// **Allocation failure aborts.** The C's `push_back` throws `bad_alloc`
/// with nothing to catch it, so it reaches `std::terminate`. Returning
/// false instead would be worse than dying: every caller treats it as "no
/// conflict found", which silently yields a *different graph order* and a
/// gate that reports a porting bug.
fn addRange(mrs: *MemRanges, mr: MemRange) bool {
    mrs.ranges.append(std.heap.c_allocator, mr) catch ggml.impl.abort("out of memory tracking a memory range");
    return true;
}

/// Ports `ggml_mem_range_from_tensor` (ggml-metal-common.cpp:202
/// @1579b0254).
fn rangeFromTensor(tensor_in: *const ggml.impl.ggml_c.ggml_tensor, pt: RangeType) MemRange {
    // always use the base tensor
    const tensor = if (tensor_in.view_src != null)
        ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, tensor_in.view_src)
    else
        tensor_in;

    ggml.impl.assert(tensor.view_src == null, "!tensor->view_src");

    if (tensor.buffer != null) {
        // When the tensor is allocated, use the actual memory address
        // range in the buffer. The allocated size can exceed the tensor's
        // own when the buffer type pads, so it is asked for rather than
        // computed — upstream PR 15966.
        const base = @intFromPtr(tensor.data);
        return .{
            .pb = @intFromPtr(tensor.buffer),
            .p0 = base,
            .p1 = base + ggml.backend.ggml_backend_buft_get_alloc_size(tensor.buffer.*.buft, tensor),
            .pt = pt,
        };
    }

    // Otherwise the tensor's own address is a unique id for whatever
    // ranges it will use once allocated, and `[0, 1024)` is a dummy.
    return .{
        .pb = @intFromPtr(tensor),
        .p0 = 0,
        .p1 = 1024,
        .pt = pt,
    };
}

/// Ports `ggml_mem_range_from_tensor_src` (ggml-metal-common.cpp:236
/// @1579b0254).
fn rangeFromTensorSrc(tensor: *const ggml.impl.ggml_c.ggml_tensor) MemRange {
    return rangeFromTensor(tensor, .src);
}

/// Ports `ggml_mem_range_from_tensor_dst` (ggml-metal-common.cpp:240
/// @1579b0254).
fn rangeFromTensorDst(tensor: *const ggml.impl.ggml_c.ggml_tensor) MemRange {
    return rangeFromTensor(tensor, .dst);
}

/// Ports `ggml_mem_ranges_add_src` (ggml-metal-common.cpp:244 @1579b0254).
fn addSrc(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const mr = rangeFromTensorSrc(tensor);
    if (mrs.debug > 2) {
        ggml.impl.logDebug("%s: add src range buf=%lld, [%lld, %lld)\n", .{
            "ggml_mem_ranges_add_src", mr.pb, mr.p0, mr.p1,
        });
    }
    return addRange(mrs, mr);
}

/// Ports `ggml_mem_ranges_add_dst` (ggml-metal-common.cpp:256 @1579b0254).
fn addDst(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) bool {
    const mr = rangeFromTensorDst(tensor);
    if (mrs.debug > 2) {
        ggml.impl.logDebug("%s: add dst range buf=%lld, [%lld, %lld)\n", .{
            "ggml_mem_ranges_add_dst", mr.pb, mr.p0, mr.p1,
        });
    }
    return addRange(mrs, mr);
}

/// Ports the tensor overload of `ggml_mem_ranges_add`
/// (ggml-metal-common.cpp:268 @1579b0254): every source, then the
/// destination.
///
/// Parameters:
/// - `mrs`: the range set to extend.
/// - `tensor`: the node whose sources and destination are tracked.
///
/// Return: whether the destination range was added. The C ignores the
/// sources' results here, and so does this.
pub fn ggml_mem_ranges_add(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
        if (tensor.src[i]) |src| _ = addSrc(mrs, src);
    }
    return addDst(mrs, tensor);
}

/// Ports the `ggml_mem_range` overload of `ggml_mem_ranges_check`
/// (ggml-metal-common.cpp:278 @1579b0254).
fn checkRange(mrs: *MemRanges, mr: MemRange) bool {
    for (mrs.ranges.items) |cmp| {
        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) continue;

        // intersecting source ranges are allowed
        if (mr.pt == .src and cmp.pt == .src) continue;

        // The C's test, asymmetric `<` and `>=`, verbatim.
        if (mr.p0 < cmp.p1 and mr.p1 >= cmp.p0) {
            if (mrs.debug > 2) {
                ggml.impl.logDebug(
                    "%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                    .{
                        "ggml_mem_ranges_check",
                        if (mr.pt == .src) "src" else "dst",
                        mr.pb,
                        mr.p0,
                        mr.p1,
                        if (cmp.pt == .src) "src" else "dst",
                        cmp.pb,
                        cmp.p0,
                        cmp.p1,
                    },
                );
            }
            return false;
        }
    }
    return true;
}

/// Ports `ggml_mem_ranges_check_src` (ggml-metal-common.cpp:309
/// @1579b0254).
fn checkSrc(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return checkRange(mrs, rangeFromTensorSrc(tensor));
}

/// Ports `ggml_mem_ranges_check_dst` (ggml-metal-common.cpp:319
/// @1579b0254).
fn checkDst(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) bool {
    return checkRange(mrs, rangeFromTensorDst(tensor));
}

/// Ports the tensor overload of `ggml_mem_ranges_check`
/// (ggml-metal-common.cpp:329 @1579b0254).
///
/// Parameters:
/// - `mrs`: the ranges already in the concurrent set.
/// - `tensor`: the node being considered for it.
///
/// Return: false when a new source range overlaps an existing destination
/// range, or a new destination range overlaps any existing range.
pub fn ggml_mem_ranges_check(mrs: *MemRanges, tensor: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) bool {
    for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
        if (tensor.src[i]) |src| {
            if (!checkSrc(mrs, src)) return false;
        }
    }
    return checkDst(mrs, tensor);
}

// -----------------------------------------------------------------------------
// The reordering pass

/// Ports `struct node_info` (ggml-metal-common.cpp:341 @1579b0254): one
/// graph node plus the nodes fused onto it.
const NodeInfo = struct {
    node: *ggml.impl.ggml_c.ggml_tensor,
    fused: std.ArrayList(*ggml.impl.ggml_c.ggml_tensor) = .empty,

    fn op(self: NodeInfo) ggml.impl.ggml_c.enum_ggml_op {
        return self.node.op;
    }

    /// The last fused tensor becomes the destination, because that is
    /// where a fused run actually writes.
    fn dst(self: NodeInfo) *const ggml.impl.ggml_c.ggml_tensor {
        return if (self.fused.items.len == 0) self.node else self.fused.items[self.fused.items.len - 1];
    }

    fn isEmpty(self: NodeInfo) bool {
        return ggml.impl.opIsEmpty(self.node.op);
    }

    /// Whether `t` is produced by this fused group: the node itself or
    /// any tensor fused onto it.
    fn isOutput(self: NodeInfo, t: *const ggml.impl.ggml_c.ggml_tensor) bool {
        if (t == self.node) return true;
        for (self.fused.items) |f| {
            if (t == f) return true;
        }
        return false;
    }
};

/// Ports the `h_add` lambda (ggml-metal-common.cpp:377 @1579b0254): every
/// external source of the node and of everything fused onto it, then every
/// tensor the fused kernel writes. Sources produced inside the group are
/// internal and are not ranges the group reads.
fn hAdd(mrs: *MemRanges, node: NodeInfo) bool {
    // only external sources matter: sources produced by the fused group are internal
    for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
        if (node.node.src[i]) |src| {
            if (!node.isOutput(src)) {
                if (!addSrc(mrs, src)) return false;
            }
        }
    }
    for (node.fused.items) |fused| {
        for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
            if (fused.src[i]) |src| {
                if (!node.isOutput(src)) {
                    if (!addSrc(mrs, src)) return false;
                }
            }
        }
    }
    // all fused tensors are produced by the fused kernel
    if (!addDst(mrs, node.node)) return false;
    for (node.fused.items) |fused| {
        if (!addDst(mrs, fused)) return false;
    }
    return true;
}

/// Ports the `h_check` lambda (ggml-metal-common.cpp:413 @1579b0254).
fn hCheck(mrs: *MemRanges, node: NodeInfo) bool {
    for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
        if (node.node.src[i]) |src| {
            if (!node.isOutput(src)) {
                if (!checkSrc(mrs, src)) return false;
            }
        }
    }
    for (node.fused.items) |fused| {
        for (0..ggml.impl.ggml_c.GGML_MAX_SRC) |i| {
            if (fused.src[i]) |src| {
                if (!node.isOutput(src)) {
                    if (!checkSrc(mrs, src)) return false;
                }
            }
        }
    }
    if (!checkDst(mrs, node.node)) return false;
    for (node.fused.items) |fused| {
        if (!checkDst(mrs, fused)) return false;
    }
    return true;
}

/// Ports the `h_safe` lambda (ggml-metal-common.cpp:448 @1579b0254): the
/// ops a reorder may cross. The C's comment says it "can be expanded when
/// needed", so this list is a policy and not a property.
fn hSafe(op: ggml.impl.ggml_c.enum_ggml_op) bool {
    return switch (op) {
        ggml.impl.ggml_c.GGML_OP_MUL_MAT,
        ggml.impl.ggml_c.GGML_OP_MUL_MAT_ID,
        ggml.impl.ggml_c.GGML_OP_ROPE,
        ggml.impl.ggml_c.GGML_OP_NORM,
        ggml.impl.ggml_c.GGML_OP_RMS_NORM,
        ggml.impl.ggml_c.GGML_OP_GROUP_NORM,
        ggml.impl.ggml_c.GGML_OP_L2_NORM,
        ggml.impl.ggml_c.GGML_OP_SUM_ROWS,
        ggml.impl.ggml_c.GGML_OP_SSM_CONV,
        ggml.impl.ggml_c.GGML_OP_SSM_SCAN,
        ggml.impl.ggml_c.GGML_OP_CLAMP,
        ggml.impl.ggml_c.GGML_OP_TRI,
        ggml.impl.ggml_c.GGML_OP_DIAG,
        ggml.impl.ggml_c.GGML_OP_MUL,
        ggml.impl.ggml_c.GGML_OP_ADD,
        ggml.impl.ggml_c.GGML_OP_SUB,
        ggml.impl.ggml_c.GGML_OP_DIV,
        ggml.impl.ggml_c.GGML_OP_GLU,
        ggml.impl.ggml_c.GGML_OP_SCALE,
        ggml.impl.ggml_c.GGML_OP_UNARY,
        ggml.impl.ggml_c.GGML_OP_GET_ROWS,
        ggml.impl.ggml_c.GGML_OP_SET_ROWS,
        ggml.impl.ggml_c.GGML_OP_SET,
        ggml.impl.ggml_c.GGML_OP_CPY,
        ggml.impl.ggml_c.GGML_OP_CONT,
        ggml.impl.ggml_c.GGML_OP_REPEAT,
        => true,
        else => ggml.impl.opIsEmpty(op),
    };
}

/// Ports `ggml_metal_graph_optimize_reorder` (ggml-metal-common.cpp:375
/// @1579b0254).
///
/// Parameters:
/// - `arena`: owns the returned permutation and the scratch `used` set.
/// - `nodes`: the fused nodes, in graph order.
///
/// Return: the order to visit them in, as indices into `nodes`. Borrowed
/// from `arena`.
fn reorder(arena: std.mem.Allocator, nodes: []const NodeInfo) []const c_int {
    const n: c_int = @intCast(nodes.len);

    var res: std.ArrayList(c_int) = .empty;
    res.ensureTotalCapacity(arena, nodes.len) catch ggml.impl.abort("out of memory reordering the graph");

    const used = arena.alloc(bool, nodes.len) catch ggml.impl.abort("out of memory reordering the graph");
    @memset(used, false);

    // the memory ranges for the set of currently concurrent nodes
    const mrs0 = ggml_mem_ranges_init(0).?;
    defer ggml_mem_ranges_free(mrs0);

    // the memory ranges for the set of nodes that haven't been processed
    // yet, when looking forward for a node to reorder
    const mrs1 = ggml_mem_ranges_init(0).?;
    defer ggml_mem_ranges_free(mrs1);

    var j0: c_int = 0;
    while (j0 < n) : (j0 += 1) {
        if (used[@intCast(j0)]) continue;

        const node0 = nodes[@intCast(j0)];

        // The node is not concurrent with the existing set, so a barrier
        // has to go in — but first, look forward for nodes that can join
        // the set instead. Empty nodes always can: they read and write
        // nothing.
        if (!node0.isEmpty() and !hCheck(mrs0, node0)) {
            // the ranges of the nodes not yet processed; a node that is
            // not concurrent with these cannot be moved across them
            ggml_mem_ranges_reset(mrs1);
            _ = hAdd(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            const n_forward: c_int = 64;

            var j1: c_int = j0 + 1;
            while (j1 < j0 + n_forward and j1 < n) : (j1 += 1) {
                if (used[@intCast(j1)]) continue;

                const node1 = nodes[@intCast(j1)];

                // disallow reordering of certain ops
                if (!hSafe(node1.op())) break;

                const is_empty = node1.isEmpty();

                // To join the concurrent set a node has to be empty or
                // concurrent with everything in it, *and* concurrent with
                // everything before it that is still unprocessed.
                if ((is_empty or hCheck(mrs0, node1)) and hCheck(mrs1, node1)) {
                    _ = hAdd(mrs0, node1);
                    res.appendAssumeCapacity(j1);
                    used[@intCast(j1)] = true;
                } else {
                    _ = hAdd(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        _ = hAdd(mrs0, node0);
        res.appendAssumeCapacity(j0);
    }

    return res.items;
}

/// Ports `ggml_graph_optimize` (ggml-metal-common.cpp:564 @1579b0254).
///
/// Fuses what can be fused, reorders the fused nodes for concurrency, then
/// writes the nodes back out unfused. Fusing first is what keeps a reorder
/// from splitting a run the backend wants to issue as one kernel. Which
/// runs are packed is the fusion table's answer (`fusion.zig`), the same
/// table the op encoders consult.
///
/// Parameters:
/// - `gf`: the graph, reordered in place. `n_nodes` does not change.
pub fn ggml_graph_optimize(gf: *ggml.impl.CGraph) callconv(.c) void {
    const n = gf.n_nodes;

    // The C's `std::vector<node_info>` and its nested `fused` vectors, and
    // the permutation. All of it dies at the end of this call, so one
    // arena replaces four vectors' worth of individual frees.
    var arena_state = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var nodes: std.ArrayList(NodeInfo) = .empty;
    nodes.ensureTotalCapacity(arena, @intCast(n)) catch ggml.impl.abort("out of memory optimizing the graph");

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    //
    // the fusable sequences are declared in the fusion table, so the packing here is driven
    // by the same patterns that the op encoders will later use
    var i: c_int = 0;
    while (i < n) : (i += 1) {
        var node: NodeInfo = .{ .node = gf.nodes[@intCast(i)].? };

        const f = ggml.metal.fusion.ggml_metal_fusion_max(gf, i);

        // add the fused tensors into the node info so we can unfuse them later
        var k: c_int = 1;
        while (k < f) : (k += 1) {
            i += 1;

            // the .dst() becomes the last fused tensor
            node.fused.append(arena, gf.nodes[@intCast(i)].?) catch ggml.impl.abort("out of memory fusing nodes");
        }

        nodes.appendAssumeCapacity(node);
    }

    // reorder to improve concurrency
    const order = reorder(arena, nodes.items);

    // unfuse
    var j: usize = 0;
    for (order) |idx| {
        const node = nodes.items[@intCast(idx)];
        gf.nodes[j] = node.node;
        j += 1;
        for (node.fused.items) |fused| {
            gf.nodes[j] = fused;
            j += 1;
        }
    }
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a range set starts empty and admits anything" {
    const mrs = ggml_mem_ranges_init(0).?;
    defer ggml_mem_ranges_free(mrs);
    try std.testing.expectEqual(@as(usize, 0), mrs.ranges.items.len);

    // Two unallocated tensors get distinct ids, so they never conflict.
    var a = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    var b = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    try std.testing.expect(ggml_mem_ranges_check(mrs, &a));
    try std.testing.expect(ggml_mem_ranges_add(mrs, &a));
    try std.testing.expect(ggml_mem_ranges_check(mrs, &b));
}

test "a destination conflicts with itself, two sources do not" {
    const mrs = ggml_mem_ranges_init(0).?;
    defer ggml_mem_ranges_free(mrs);

    var t = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    var user = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    user.src[0] = &t;

    // `t` as a destination, then `t` as a source: dst-vs-src overlaps.
    try std.testing.expect(addDst(mrs, &t));
    try std.testing.expect(!checkSrc(mrs, &t));

    // The same two source ranges are allowed to intersect.
    ggml_mem_ranges_reset(mrs);
    try std.testing.expect(addSrc(mrs, &t));
    try std.testing.expect(checkSrc(mrs, &t));
}

test "reset keeps the capacity the C reserved" {
    const mrs = ggml_mem_ranges_init(0).?;
    defer ggml_mem_ranges_free(mrs);
    const cap = mrs.ranges.capacity;
    try std.testing.expect(cap >= 256);

    var t = std.mem.zeroes(ggml.impl.ggml_c.ggml_tensor);
    _ = addDst(mrs, &t);
    ggml_mem_ranges_reset(mrs);
    try std.testing.expectEqual(@as(usize, 0), mrs.ranges.items.len);
    try std.testing.expectEqual(cap, mrs.ranges.capacity);
}
