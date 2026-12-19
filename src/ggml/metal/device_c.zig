//! The Metal host layer's internal C surface: the handles and structs of
//! its headers, and their functions, which `device.zig` and `context.zig`
//! define.
//!
//! # Provenance
//!
//! Mirrors the declarations `ggml-metal.cpp` uses from, in the reference
//! checkout:
//!
//! - `llama.cpp/ggml/src/ggml-metal/ggml-metal-device.h`
//! - `llama.cpp/ggml/src/ggml-metal/ggml-metal-context.h`
//! - `llama.cpp/ggml/src/ggml-metal/ggml-metal-ops.h`
//!
//! all at v1.1.1 (`1579b0254`).
//!
//! # Why these are hand-written rather than imported
//!
//! All three headers **do** import cleanly — measured, not assumed; they
//! are `extern "C"` and include only `ggml.h`. Putting them in
//! `impl.zig`'s `cImport` was tried and works.
//!
//! It was reverted deliberately. That `cImport` is shared by every ported
//! file, so adding the Metal headers to it widens the `c` namespace the
//! whole library sees and obliges six build and script sites to carry a
//! new include path. A second `cImport` inside `metal/` is not an option:
//! two of them produce two incompatible `*ggml_tensor`, and the error says
//! only that `*cimport.struct_ggml_tensor` will not coerce to
//! `*cimport.struct_ggml_tensor` — the trap `cli/c.zig` records for
//! `llama.h`. So the surface this one directory needs is declared here,
//! and nothing else changes.
//!
//! # The struct layout is checked, not trusted
//!
//! Hand-transcription is the largest source of silent error here, and `DeviceProps` below is 18 fields of which this port
//! reads a few — the rest exist only to place those at the right
//! offsets. Getting one wrong reads an adjacent field and reports
//! nothing.
//!
//! **`make struct-layout` is the gate.** It compiles the real header and
//! compares `sizeof` and every `offsetof` against the values this file
//! exports. Negative-tested by perturbing a field.

const std = @import("std");
const ggml = @import("../module.zig");

/// Mirrors `enum ggml_metal_device_id` (ggml-metal-device.h:271 @1579b0254).
///
/// Written by `testing/scripts/gen-tuning-table`, in the enum's own order: the props
/// field below has its width, and the port only carries it through to
/// `ggml_metal_device_id_token`. Do not edit the members; rerun the script.
pub const DeviceId = enum(c_uint) {
    generic = 0,
    m1,
    m1_pro,
    m1_max,
    m1_ultra,
    m2,
    m2_pro,
    m2_max,
    m2_ultra,
    m3,
    m3_pro,
    m3_max,
    m3_ultra,
    m4,
    m4_pro,
    m4_max,
    m5,
    m5_pro,
    m5_max,
    m5_ultra,
    a18_pro,
};

/// Mirrors `ggml_metal_device_t` (ggml-metal-device.h:14 @1579b0254): an
/// opaque handle; `device.zig` defines the struct behind it, as the
/// handles below.
pub const Device = opaque {};
/// Mirrors `ggml_metal_buffer_t` (ggml-metal-device.h:361 @1579b0254).
pub const Buffer = opaque {};
/// Mirrors `ggml_metal_event_t` (ggml-metal-device.h:323 @1579b0254).
pub const Event = opaque {};
/// Mirrors `ggml_metal_t` (ggml-metal-context.h:13 @1579b0254).
pub const Context = opaque {};

/// Mirrors `ggml_metal_library_t` (ggml-metal-device.h:98 @1579b0254).
pub const Library = opaque {};
/// Mirrors `ggml_metal_pipeline_t` (ggml-metal-device.h:33 @1579b0254).
pub const Pipeline = opaque {};
/// Mirrors `ggml_metal_cv_t` (ggml-metal-device.h:20 @1579b0254): a
/// wrapper over `MTLFunctionConstantValues`.
pub const Cv = opaque {};
/// Mirrors `ggml_metal_pipelines_t` (ggml-metal-device.h:39 @1579b0254).
/// The struct behind it is ours — `library.zig` defines it, since
/// `ggml-metal-device.cpp` did.
pub const Pipelines = opaque {};

/// Mirrors `struct ggml_metal_pipeline_with_params` (ggml-metal-device.h:47
/// @1579b0254).
///
/// **Returned by value by all 76 `get_pipeline_*` functions**, which makes
/// its ABI load-bearing: it is 40 bytes with interior padding, and Zig
/// 0.16 is known to mishandle small `extern struct`s *received* by value.
/// `make struct-layout` checks the layout and the
/// return path, because a silent mismatch here would corrupt every
/// pipeline lookup at once.
pub const PipelineWithParams = extern struct {
    pipeline: ?*Pipeline,

    nsg: c_int,

    nr0: c_int,
    nr1: c_int,

    smem: usize,

    c4: bool,
    cnt: bool,
};

/// Mirrors `struct ggml_metal_device_props` (ggml-metal-device.h:298
/// @1579b0254). The run of `bool`s ends at `use_shared_buffers`;
/// the byte after it is padding before `device_id`.
///
/// Every field is present because the offsets have to match, not because
/// this port reads them. `make struct-layout` checks that they do.
pub const DeviceProps = extern struct {
    device: c_int,
    device_phys: c_int,
    device_virt: c_int,
    name: [128]u8,
    desc: [128]u8,

    max_buffer_size: usize,
    max_working_set_size: usize,
    max_theadgroup_memory_size: usize,

    has_simdgroup_reduction: bool,
    has_simdgroup_mm: bool,
    has_unified_memory: bool,
    has_bfloat: bool,
    has_tensor: bool,
    use_residency_sets: bool,
    use_shared_buffers: bool,

    device_id: DeviceId,
    gpu_family: c_int,

    op_offload_min_batch_size: c_int,
};

// -----------------------------------------------------------------------------
// ggml-metal-device.h

pub const ggml_metal_device_id_token = ggml.metal.device.ggml_metal_device_id_token;
pub const ggml_metal_device_get_props = ggml.metal.device.ggml_metal_device_get_props;
/// `ggml_metal_device_get_fusion_info` (ggml-metal-device.h:355
/// @1579b0254): the device-owned fusion info, defined in `fusion.zig` and
/// created by `ggml_metal_device_init`.
pub const ggml_metal_device_get_fusion_info = ggml.metal.device.ggml_metal_device_get_fusion_info;
pub const ggml_metal_device_event_init = ggml.metal.device.ggml_metal_device_event_init;
pub const ggml_metal_device_event_free = ggml.metal.device.ggml_metal_device_event_free;
pub const ggml_metal_device_event_synchronize = ggml.metal.device.ggml_metal_device_event_synchronize;
pub const ggml_metal_device_get_memory = ggml.metal.device.ggml_metal_device_get_memory;
pub const ggml_metal_device_supports_op = ggml.metal.device.ggml_metal_device_supports_op;

pub const ggml_metal_device_init = ggml.metal.device.ggml_metal_device_init;
pub const ggml_metal_device_free = ggml.metal.device.ggml_metal_device_free;

pub const ggml_metal_cv_init = ggml.metal.device.ggml_metal_cv_init;
pub const ggml_metal_cv_free = ggml.metal.device.ggml_metal_cv_free;
pub const ggml_metal_cv_set_int16 = ggml.metal.device.ggml_metal_cv_set_int16;
pub const ggml_metal_cv_set_int32 = ggml.metal.device.ggml_metal_cv_set_int32;
pub const ggml_metal_cv_set_bool = ggml.metal.device.ggml_metal_cv_set_bool;

/// `struct ggml_metal_buffer_id` (ggml-metal-device.h:9 @1579b0254).
///
/// A Metal buffer handle and a byte offset into it. 16 bytes, which is one
/// of the shapes the Zig 0.16 by-value-struct ABI bug does **not** affect
/// — but it is both returned by value from `ggml_metal_buffer_get_id` and
/// passed by value to `ggml_metal_encoder_set_buffer`, so
/// `make struct-layout` checks its layout and round-trips one rather than
/// relying on that measurement holding.
pub const BufferId = extern struct {
    /// `id<MTLBuffer>`.
    metal: ?*anyopaque,
    offs: usize,
};

/// `ggml_metal_cmd_buf_t` (ggml-metal-device.h:67 @1579b0254) — an opaque
/// `id<MTLCommandBuffer>`, which the C spells as `void *`.
pub const CmdBuf = ?*anyopaque;

/// `ggml_metal_encoder_t` (ggml-metal-device.h:73 @1579b0254).
pub const Encoder = opaque {};

// The encoder surface `ggml-metal-ops.cpp` drives, ported in `device.zig`.

pub const ggml_metal_encoder_init = ggml.metal.device.ggml_metal_encoder_init;
pub const ggml_metal_encoder_free = ggml.metal.device.ggml_metal_encoder_free;
pub const ggml_metal_encoder_debug_group_push = ggml.metal.device.ggml_metal_encoder_debug_group_push;
pub const ggml_metal_encoder_debug_group_pop = ggml.metal.device.ggml_metal_encoder_debug_group_pop;
pub const ggml_metal_encoder_set_pipeline = ggml.metal.device.ggml_metal_encoder_set_pipeline;
pub const ggml_metal_encoder_set_bytes = ggml.metal.device.ggml_metal_encoder_set_bytes;
pub const ggml_metal_encoder_set_buffer = ggml.metal.device.ggml_metal_encoder_set_buffer;
pub const ggml_metal_encoder_set_threadgroup_memory_size = ggml.metal.device.ggml_metal_encoder_set_threadgroup_memory_size;
pub const ggml_metal_encoder_dispatch_threadgroups = ggml.metal.device.ggml_metal_encoder_dispatch_threadgroups;
pub const ggml_metal_encoder_memory_barrier = ggml.metal.device.ggml_metal_encoder_memory_barrier;
pub const ggml_metal_encoder_end_encoding = ggml.metal.device.ggml_metal_encoder_end_encoding;

/// `ggml_metal_pipeline_max_theads_per_threadgroup`
/// (ggml-metal-device.h:61 @1579b0254). The misspelling is upstream's.
pub const ggml_metal_pipeline_max_theads_per_threadgroup = ggml.metal.device.ggml_metal_pipeline_max_theads_per_threadgroup;

/// `ggml_metal_device_get_library` (ggml-metal-device.h:336 @1579b0254).
pub const ggml_metal_device_get_library = ggml.metal.device.ggml_metal_device_get_library;

/// `ggml_metal_buffer_get_id` (ggml-metal-device.h:383 @1579b0254).
pub const ggml_metal_buffer_get_id = ggml.metal.device.ggml_metal_buffer_get_id;

pub const ggml_metal_pipeline_init = ggml.metal.device.ggml_metal_pipeline_init;
pub const ggml_metal_pipeline_free = ggml.metal.device.ggml_metal_pipeline_free;

pub const ggml_metal_library_get_pipeline = ggml.metal.device.ggml_metal_library_get_pipeline;
pub const ggml_metal_library_compile_pipeline = ggml.metal.device.ggml_metal_library_compile_pipeline;
pub const ggml_metal_library_get_device = ggml.metal.device.ggml_metal_library_get_device;

pub const ggml_metal_buffer_init = ggml.metal.device.ggml_metal_buffer_init;
pub const ggml_metal_buffer_map = ggml.metal.device.ggml_metal_buffer_map;
pub const ggml_metal_buffer_free = ggml.metal.device.ggml_metal_buffer_free;
pub const ggml_metal_buffer_get_base = ggml.metal.device.ggml_metal_buffer_get_base;
pub const ggml_metal_buffer_is_shared = ggml.metal.device.ggml_metal_buffer_is_shared;
pub const ggml_metal_buffer_memset_tensor = ggml.metal.device.ggml_metal_buffer_memset_tensor;
pub const ggml_metal_buffer_set_tensor = ggml.metal.device.ggml_metal_buffer_set_tensor;
pub const ggml_metal_buffer_get_tensor = ggml.metal.device.ggml_metal_buffer_get_tensor;
pub const ggml_metal_buffer_set_tensor_n = ggml.metal.device.ggml_metal_buffer_set_tensor_n;
pub const ggml_metal_buffer_get_tensor_n = ggml.metal.device.ggml_metal_buffer_get_tensor_n;
pub const ggml_metal_buffer_cpy_tensor = ggml.metal.device.ggml_metal_buffer_cpy_tensor;
pub const ggml_metal_buffer_cpy_tensor_n = ggml.metal.device.ggml_metal_buffer_cpy_tensor_n;
pub const ggml_metal_buffer_clear = ggml.metal.device.ggml_metal_buffer_clear;

// -----------------------------------------------------------------------------
// ggml-metal-context.h

pub const ggml_metal_init = ggml.metal.context.ggml_metal_init;
pub const ggml_metal_free = ggml.metal.context.ggml_metal_free;
pub const ggml_metal_get_name = ggml.metal.context.ggml_metal_get_name;
pub const ggml_metal_synchronize = ggml.metal.context.ggml_metal_synchronize;
pub const ggml_metal_set_tensor_async = ggml.metal.context.ggml_metal_set_tensor_async;
pub const ggml_metal_get_tensor_async = ggml.metal.context.ggml_metal_get_tensor_async;
pub const ggml_metal_cpy_tensor_async = ggml.metal.context.ggml_metal_cpy_tensor_async;
pub const ggml_metal_graph_compute = ggml.metal.context.ggml_metal_graph_compute;
pub const ggml_metal_graph_optimize = ggml.metal.context.ggml_metal_graph_optimize;
pub const ggml_metal_event_record = ggml.metal.context.ggml_metal_event_record;
pub const ggml_metal_event_wait = ggml.metal.context.ggml_metal_event_wait;
pub const ggml_metal_set_n_cb = ggml.metal.context.ggml_metal_set_n_cb;
pub const ggml_metal_set_abort_callback = ggml.metal.context.ggml_metal_set_abort_callback;
pub const ggml_metal_supports_family = ggml.metal.context.ggml_metal_supports_family;
pub const ggml_metal_capture_next_compute = ggml.metal.context.ggml_metal_capture_next_compute;

// -----------------------------------------------------------------------------
// ggml-metal-ops.h
//
// The scratch-size queries are the port's (`ops.zig`), as is
// `ggml_metal_device_get` (`library.zig`): callers reach them through the
// barrel; they stay exported for upstream's `ggml-metal.cpp` in `metal-diff`.

// -----------------------------------------------------------------------------
// The layout gate's view of `DeviceProps`
//
// `testing/harness/struct_layout.cpp` includes the real header and compares these
// against its own `sizeof` and `offsetof`. Exported rather than asserted
// at comptime because only the C compiler knows the answer.

pub fn zz_props_sizeof() callconv(.c) usize {
    return @sizeOf(DeviceProps);
}

/// The same facts for `PipelineWithParams`, plus a value the C side reads
/// back to prove the **return** ABI — 40 bytes with interior padding,
/// returned by value 76 times over.
pub fn zz_pwp_sizeof() callconv(.c) usize {
    return @sizeOf(PipelineWithParams);
}
pub fn zz_pwp_nfields() callconv(.c) usize {
    return @typeInfo(PipelineWithParams).@"struct".field_names.len;
}
pub fn zz_pwp_offset(i: usize) callconv(.c) usize {
    inline for (@typeInfo(PipelineWithParams).@"struct".field_names, 0..) |name, k| {
        if (k == i) return @offsetOf(PipelineWithParams, name);
    }
    return std.math.maxInt(usize);
}
pub fn zz_pwp_field_size(i: usize) callconv(.c) usize {
    inline for (@typeInfo(PipelineWithParams).@"struct".field_types, 0..) |F, k| {
        if (k == i) return @sizeOf(F);
    }
    return std.math.maxInt(usize);
}

/// Returns a struct with every field set to a distinct marker, so the C
/// side can confirm each one survives the return.
pub fn zz_pwp_roundtrip() callconv(.c) PipelineWithParams {
    return .{
        .pipeline = @ptrFromInt(0xdead0000),
        .nsg = 11,
        .nr0 = 22,
        .nr1 = 33,
        .smem = 44444,
        .c4 = true,
        .cnt = false,
    };
}
pub fn zz_props_alignof() callconv(.c) usize {
    return @alignOf(DeviceProps);
}
pub fn zz_props_nfields() callconv(.c) usize {
    return @typeInfo(DeviceProps).@"struct".field_names.len;
}

/// The offset of field `i`, in declaration order, or `maxInt` past the end.
///
/// One function over an index rather than 22 named exports, so adding a
/// field upstream cannot leave a new one unchecked: the harness compares
/// `zz_props_nfields` too.
pub fn zz_props_offset(i: usize) callconv(.c) usize {
    inline for (@typeInfo(DeviceProps).@"struct".field_names, 0..) |name, k| {
        if (k == i) return @offsetOf(DeviceProps, name);
    }
    return std.math.maxInt(usize);
}

/// The size of field `i`, which catches a field of the right offset and
/// the wrong width — `c_int` where the C has `size_t`, say.
pub fn zz_props_field_size(i: usize) callconv(.c) usize {
    inline for (@typeInfo(DeviceProps).@"struct".field_types, 0..) |F, k| {
        if (k == i) return @sizeOf(F);
    }
    return std.math.maxInt(usize);
}

// `BufferId`'s layout and round-trip, for `testing/harness/struct_layout.cpp`.

pub fn zz_bid_sizeof() callconv(.c) usize {
    return @sizeOf(BufferId);
}

pub fn zz_bid_alignof() callconv(.c) usize {
    return @alignOf(BufferId);
}

pub fn zz_bid_nfields() callconv(.c) usize {
    return @typeInfo(BufferId).@"struct".field_names.len;
}

pub fn zz_bid_offset(i: usize) callconv(.c) usize {
    inline for (@typeInfo(BufferId).@"struct".field_names, 0..) |name, k| {
        if (k == i) return @offsetOf(BufferId, name);
    }
    return std.math.maxInt(usize);
}

pub fn zz_bid_field_size(i: usize) callconv(.c) usize {
    inline for (@typeInfo(BufferId).@"struct".field_types, 0..) |F, k| {
        if (k == i) return @sizeOf(F);
    }
    return std.math.maxInt(usize);
}

/// Takes a `BufferId` **by value** from C and hands the two fields back,
/// so the gate can see whether the receive path carries them. This is the
/// direction Zig 0.16 gets wrong for some shapes.
pub fn zz_bid_roundtrip(in: BufferId, out_metal: *?*anyopaque, out_offs: *usize) callconv(.c) void {
    out_metal.* = in.metal;
    out_offs.* = in.offs;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the props struct has the field count the gate expects" {
    // `make struct-layout` compares this against the C's; asserting it here
    // too means `zig build test` notices a field added on our side alone.
    try std.testing.expectEqual(@as(usize, 18), zz_props_nfields());
}

test "the device id enum has the C's width and order" {
    // `DeviceProps.device_id` is typed as this enum, so its width places
    // every later field, and `ggml_metal_device_id_token` reads its value.
    try std.testing.expectEqual(@as(c_uint, 15), @backingInt(DeviceId.m4_max));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(DeviceId));
}
