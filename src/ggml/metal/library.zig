//! The Metal pipeline cache and the 81 kernel-selection functions over it.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-metal/ggml-metal-device.cpp` at
//! v1.1.1 (`1579b0254`). Each declaration below names the C++ it replaces
//! and the line it began at.
//!
//! # What this file is
//!
//! `ggml-metal-device.cpp` shares a header with `ggml-metal-device.m` and
//! the split between them is clean — measured, no symbol defined twice.
//! The Objective-C owns the Metal objects and `ggml_metal_device_supports_op`;
//! this file owns the *names*. Every function here builds the name of an
//! MSL kernel from an op's types and shape, looks it up in the library's
//! cache, and compiles it on a miss.
//!
//! So the whole file is string formatting plus a cache, and its failure
//! mode is a mistyped kernel name. That is loud when the name does not
//! exist — `compile_pipeline` returns null and the caller aborts — and
//! quiet when it names a *different* real kernel, which is what
//! `backend-ops` and `node-diff --gpu` are for.
//!
//! # Two shapes, repeated
//!
//! Most functions are `base` = the MSL function name, `name` = the cache
//! key, then `getOrCompile`. Where a kernel takes
//! `MTLFunctionConstantValues` the key carries the constants too, because
//! two specialisations of one function are two pipelines.
//!
//! `base` and `name` are `char[256]` in the C and fixed buffers here. The
//! C truncates silently on overflow; `Name` aborts instead, since a
//! truncated kernel name would be a wrong lookup rather than a short one.

const std = @import("std");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// The C `new`s the cache and `delete`s it, and nothing hands it an
/// allocator. libc's is what a C entry point can reach — the same
/// reasoning as the rest of the port.
/// The C's `char base[256]` / `char name[256]`.
///
/// `snprintf` truncates; this aborts. A truncated kernel name is not a
/// shorter lookup, it is a *different* one, and the C's own 256 is chosen
/// to be far larger than any name it builds — so hitting the limit means
/// a bug upstream of here, not a long name.
const Name = struct {
    buf: [256]u8 = undefined,
    len: usize = 0,

    fn set(self: *Name, comptime fmt: []const u8, args: anytype) void {
        const out = std.mem.print(&self.buf, fmt, args) catch
            ggml.impl.abort("metal: kernel name does not fit in 256 bytes");
        self.len = out.len;
        self.buf[self.len] = 0;
    }

    fn z(self: *const Name) [*:0]const u8 {
        return @ptrCast(&self.buf);
    }

    fn str(self: *const Name) []const u8 {
        return self.buf[0..self.len];
    }
};

/// The tail every one of the 81 functions ends with: look the name up,
/// compile it on a miss.
///
/// Parameters:
/// - `lib`: the Metal library holding the cache.
/// - `base`: the MSL function name.
/// - `name`: the cache key, which differs from `base` when the kernel is
///   specialised by constant values.
/// - `cv`: the constant values, or null.
///
/// Return: the pipeline and the parameters the library recorded with it.
fn getOrCompile(lib: *ggml.metal.device_c.Library, base: *const Name, name: *const Name, cv: ?*ggml.metal.device_c.Cv) ggml.metal.device_c.PipelineWithParams {
    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }
    return res;
}

/// `ggml_type_name`, as a Zig slice.
fn typeName(t: ggml.impl.ggml_c.enum_ggml_type) []const u8 {
    return std.mem.span(ggml.types.ggml_type_name(t));
}

/// `op->src[i]`, **narrowed**.
///
/// `op.src[i]` is a `[*c]ggml_tensor`, and Zig 0.16 types `p.*.ne[0]` on a
/// C pointer as the whole `[4]i64`, a miscompile.
/// Every one of the 81 functions below reads `ne`, `nb` or `type` off a
/// source, so narrowing happens here once rather than being remembered 79
/// times. `.?` does **not** narrow a `[*c]`; `impl.one` does.
inline fn src(op: *const ggml.impl.ggml_c.ggml_tensor, i: usize) *const ggml.impl.ggml_c.ggml_tensor {
    return ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[i]);
}

/// `op->src[i]` when it may be absent.
inline fn srcOpt(op: *const ggml.impl.ggml_c.ggml_tensor, i: usize) ?*const ggml.impl.ggml_c.ggml_tensor {
    return if (op.src[i] == null) null else ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, op.src[i]);
}

// -----------------------------------------------------------------------------
// The device singleton

/// Ports `ggml_metal_device_get` (ggml-metal-device.cpp:22 @1579b0254).
///
/// **The C leaks deliberately and so does this.** Its `static
/// std::vector<ggml_metal_device_ptr> devs` is appended to on *every*
/// call and the last entry returned, so repeated calls build up devices
/// that are freed only at exit. Reproduced rather than tidied: the
/// unique_ptr vector is what gives the returned pointer a lifetime longer
/// than the caller, and `ggml-metal.cpp` relies on that.
pub fn ggml_metal_device_get(device: c_int, n_devices: c_int) callconv(.c) ?*ggml.metal.device_c.Device {
    const S = struct {
        var devs: [16]?*ggml.metal.device_c.Device = @splat(null);
        var n: usize = 0;
        var mutex: stdlib.sync.Mutex = .{};
    };
    S.mutex.lock();
    defer S.mutex.unlock();

    const dev = ggml.metal.device_c.ggml_metal_device_init(device, n_devices);
    if (S.n < S.devs.len) {
        S.devs[S.n] = dev;
        S.n += 1;
    }
    return dev;
}

// -----------------------------------------------------------------------------
// The pipeline cache

/// Ports `struct ggml_metal_pipelines` (ggml-metal-device.cpp:30
/// @1579b0254).
///
/// The C's `std::unordered_map<std::string, ggml_metal_pipeline_t>`. The
/// keys are kernel names the caller owns only transiently, so each is
/// copied in; `free` releases both the keys and the pipelines.
const Pipelines = struct {
    data: std.StringHashMapUnmanaged(*ggml.metal.device_c.Pipeline) = .empty,
};

/// Ports `ggml_metal_pipelines_init` (ggml-metal-device.cpp:34
/// @1579b0254).
pub fn ggml_metal_pipelines_init() callconv(.c) ?*ggml.metal.device_c.Pipelines {
    const res = std.heap.c_allocator.create(Pipelines) catch ggml.impl.abort("metal: out of memory allocating the pipeline cache");
    res.* = .{};
    return @ptrCast(res);
}

/// Ports `ggml_metal_pipelines_free` (ggml-metal-device.cpp:40
/// @1579b0254).
pub fn ggml_metal_pipelines_free(ppls: ?*ggml.metal.device_c.Pipelines) callconv(.c) void {
    const p = ppls orelse return;
    const self: *Pipelines = @ptrCast(@alignCast(p));
    var it = self.data.iterator();
    while (it.next()) |entry| {
        ggml.metal.device_c.ggml_metal_pipeline_free(entry.value_ptr.*);
        std.heap.c_allocator.free(entry.key_ptr.*);
    }
    self.data.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(self);
}

/// Ports `ggml_metal_pipelines_add` (ggml-metal-device.cpp:52
/// @1579b0254).
///
/// The C's `data[name] = pipeline` replaces silently; so does this, and
/// the replaced pipeline is **not** freed — matching the C, where
/// `operator[]` overwrites the handle and leaks the old one. The only
/// caller inserts each name once.
pub fn ggml_metal_pipelines_add(ppls: *ggml.metal.device_c.Pipelines, name: [*:0]const u8, pipeline: *ggml.metal.device_c.Pipeline) callconv(.c) void {
    const self: *Pipelines = @ptrCast(@alignCast(ppls));
    const key = std.mem.span(name);
    if (self.data.getPtr(key)) |slot| {
        slot.* = pipeline;
        return;
    }
    const owned = std.heap.c_allocator.dupe(u8, key) catch ggml.impl.abort("metal: out of memory adding a pipeline");
    self.data.put(std.heap.c_allocator, owned, pipeline) catch ggml.impl.abort("metal: out of memory adding a pipeline");
}

/// Ports `ggml_metal_pipelines_get` (ggml-metal-device.cpp:56
/// @1579b0254).
///
/// Return: the cached pipeline, or null when the name is absent.
/// Borrowed; the cache owns it.
pub fn ggml_metal_pipelines_get(ppls: *ggml.metal.device_c.Pipelines, name: [*:0]const u8) callconv(.c) ?*ggml.metal.device_c.Pipeline {
    const self: *Pipelines = @ptrCast(@alignCast(ppls));
    return self.data.get(std.mem.span(name));
}

// -----------------------------------------------------------------------------
// Kernel selection
//
// One function per op family, in the C's order. Each builds `base`, the
// MSL function name, and `name`, the cache key -- the same string unless
// the kernel is specialised by function constants, in which case the key
// carries them.

/// Ports `ggml_metal_library_get_pipeline_base` (ggml-metal-device.cpp:65
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline_base(lib: *ggml.metal.device_c.Library, op: ggml.impl.ggml_c.enum_ggml_op) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const op_str = switch (op) {
        ggml.impl.ggml_c.GGML_OP_ADD_ID => "add_id",
        else => ggml.impl.abort("metal: no base pipeline for this op"),
    };

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}", .{op_str});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_cpy` (ggml-metal-device.cpp:86
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline_cpy(lib: *ggml.metal.device_c.Library, tsrc: ggml.impl.ggml_c.enum_ggml_type, tdst: ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_cpy_{s}_{s}", .{ typeName(tsrc), typeName(tdst) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_mul_mat_scale`
/// (ggml-metal-device.cpp:101 @1579b0254).
///
/// Return: the pipeline of the pass that multiplies a matmul's result by
/// its weight scale. Borrowed; the library's cache owns it.
pub fn ggml_metal_library_get_pipeline_mul_mat_scale(lib: *ggml.metal.device_c.Library) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mat_scale", .{});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// The body `ggml_metal_library_get_pipeline_pool_1d` and
/// `ggml_metal_library_get_pipeline_pool_2d` share
/// (ggml-metal-device.cpp:112, 137 @1579b0254) -- the C writes it out
/// twice, differing only in the `1d` or `2d` in the kernel name.
fn poolPipeline(comptime dim: []const u8, lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, op_pool: ggml.impl.ggml_c.enum_ggml_op_pool) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 and src0.type == op.type, "src0 and dst are f32");

    const pool_str = switch (op_pool) {
        ggml.impl.ggml_c.GGML_OP_POOL_AVG => "avg",
        ggml.impl.ggml_c.GGML_OP_POOL_MAX => "max",
        else => ggml.impl.abort("metal: pool op not implemented"),
    };

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_pool_{s}_{s}_{s}", .{ dim, pool_str, typeName(src0.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_pool_1d` (ggml-metal-device.cpp:112
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline_pool_1d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, op_pool: ggml.impl.ggml_c.enum_ggml_op_pool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    return poolPipeline("1d", lib, op, op_pool);
}

/// Ports `ggml_metal_library_get_pipeline_pool_2d` (ggml-metal-device.cpp:137
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline_pool_2d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, op_pool: ggml.impl.ggml_c.enum_ggml_op_pool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    return poolPipeline("2d", lib, op, op_pool);
}

/// Ports `ggml_metal_library_get_pipeline_get_rows`
/// (ggml-metal-device.cpp:162 @1579b0254).
pub fn ggml_metal_library_get_pipeline_get_rows(lib: *ggml.metal.device_c.Library, tsrc: ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_get_rows_{s}", .{typeName(tsrc)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_set_rows`
/// (ggml-metal-device.cpp:177 @1579b0254).
pub fn ggml_metal_library_get_pipeline_set_rows(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const tsrc = src(op, 0).type;
    const tidx = src(op, 1).type;
    const tdst = op.type;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_set_rows_{s}_{s}_{s}", .{ typeName(tsrc), typeName(tidx), typeName(tdst) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_diag` (ggml-metal-device.cpp:196
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline_diag(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const n: c_int = @intCast(src0.ne[0]);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_diag_{s}", .{typeName(src0.type)});
    name.set("{s}_n={d}", .{ base.str(), n });

    var res = getOrCompile(lib, &base, &name, null);

    res.nsg = 1;
    res.smem = 0;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_repeat`
/// (ggml-metal-device.cpp:216 @1579b0254).
pub fn ggml_metal_library_get_pipeline_repeat(lib: *ggml.metal.device_c.Library, tsrc: ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_repeat_{s}", .{typeName(tsrc)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_concat`
/// (ggml-metal-device.cpp:231 @1579b0254).
pub fn ggml_metal_library_get_pipeline_concat(lib: *ggml.metal.device_c.Library, tsrc: ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_concat_{s}", .{typeName(tsrc)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_unary`
/// (ggml-metal-device.cpp:246 @1579b0254).
///
/// The widest op switch in the file: nine ops plus twenty-two
/// `GGML_UNARY_OP_*`, all onto one kernel specialised by an `op` constant.
pub fn ggml_metal_library_get_pipeline_unary(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const op_num: c_int = switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_SCALE => ggml.metal.impl_c.OP_UNARY_NUM_SCALE,
        ggml.impl.ggml_c.GGML_OP_FILL => ggml.metal.impl_c.OP_UNARY_NUM_FILL,
        ggml.impl.ggml_c.GGML_OP_CLAMP => ggml.metal.impl_c.OP_UNARY_NUM_CLAMP,
        ggml.impl.ggml_c.GGML_OP_SQR => ggml.metal.impl_c.OP_UNARY_NUM_SQR,
        ggml.impl.ggml_c.GGML_OP_SQRT => ggml.metal.impl_c.OP_UNARY_NUM_SQRT,
        ggml.impl.ggml_c.GGML_OP_SIN => ggml.metal.impl_c.OP_UNARY_NUM_SIN,
        ggml.impl.ggml_c.GGML_OP_COS => ggml.metal.impl_c.OP_UNARY_NUM_COS,
        ggml.impl.ggml_c.GGML_OP_LOG => ggml.metal.impl_c.OP_UNARY_NUM_LOG,
        ggml.impl.ggml_c.GGML_OP_LEAKY_RELU => ggml.metal.impl_c.OP_UNARY_NUM_LEAKY_RELU,
        ggml.impl.ggml_c.GGML_OP_UNARY => switch (ggml.types.ggml_get_unary_op(op)) {
            ggml.impl.ggml_c.GGML_UNARY_OP_TANH => ggml.metal.impl_c.OP_UNARY_NUM_TANH,
            ggml.impl.ggml_c.GGML_UNARY_OP_RELU => ggml.metal.impl_c.OP_UNARY_NUM_RELU,
            ggml.impl.ggml_c.GGML_UNARY_OP_SIGMOID => ggml.metal.impl_c.OP_UNARY_NUM_SIGMOID,
            ggml.impl.ggml_c.GGML_UNARY_OP_GELU => ggml.metal.impl_c.OP_UNARY_NUM_GELU,
            ggml.impl.ggml_c.GGML_UNARY_OP_GELU_ERF => ggml.metal.impl_c.OP_UNARY_NUM_GELU_ERF,
            ggml.impl.ggml_c.GGML_UNARY_OP_GELU_QUICK => ggml.metal.impl_c.OP_UNARY_NUM_GELU_QUICK,
            ggml.impl.ggml_c.GGML_UNARY_OP_SILU => ggml.metal.impl_c.OP_UNARY_NUM_SILU,
            ggml.impl.ggml_c.GGML_UNARY_OP_ELU => ggml.metal.impl_c.OP_UNARY_NUM_ELU,
            ggml.impl.ggml_c.GGML_UNARY_OP_NEG => ggml.metal.impl_c.OP_UNARY_NUM_NEG,
            ggml.impl.ggml_c.GGML_UNARY_OP_ABS => ggml.metal.impl_c.OP_UNARY_NUM_ABS,
            ggml.impl.ggml_c.GGML_UNARY_OP_SGN => ggml.metal.impl_c.OP_UNARY_NUM_SGN,
            ggml.impl.ggml_c.GGML_UNARY_OP_STEP => ggml.metal.impl_c.OP_UNARY_NUM_STEP,
            ggml.impl.ggml_c.GGML_UNARY_OP_HARDSWISH => ggml.metal.impl_c.OP_UNARY_NUM_HARDSWISH,
            ggml.impl.ggml_c.GGML_UNARY_OP_HARDSIGMOID => ggml.metal.impl_c.OP_UNARY_NUM_HARDSIGMOID,
            ggml.impl.ggml_c.GGML_UNARY_OP_EXP => ggml.metal.impl_c.OP_UNARY_NUM_EXP,
            ggml.impl.ggml_c.GGML_UNARY_OP_SOFTPLUS => ggml.metal.impl_c.OP_UNARY_NUM_SOFTPLUS,
            ggml.impl.ggml_c.GGML_UNARY_OP_EXPM1 => ggml.metal.impl_c.OP_UNARY_NUM_EXPM1,
            ggml.impl.ggml_c.GGML_UNARY_OP_FLOOR => ggml.metal.impl_c.OP_UNARY_NUM_FLOOR,
            ggml.impl.ggml_c.GGML_UNARY_OP_CEIL => ggml.metal.impl_c.OP_UNARY_NUM_CEIL,
            ggml.impl.ggml_c.GGML_UNARY_OP_ROUND => ggml.metal.impl_c.OP_UNARY_NUM_ROUND,
            ggml.impl.ggml_c.GGML_UNARY_OP_TRUNC => ggml.metal.impl_c.OP_UNARY_NUM_TRUNC,
            ggml.impl.ggml_c.GGML_UNARY_OP_XIELU => ggml.metal.impl_c.OP_UNARY_NUM_XIELU,
            else => ggml.impl.abort("metal: no unary pipeline for this unary op"),
        },
        else => ggml.impl.abort("metal: no unary pipeline for this op"),
    };

    const src0 = src(op, 0);
    const t0_str = typeName(src0.type);
    const t_str = typeName(op.type);

    const is_c4 = @rem(src0.ne[0], 4) == 0;
    const is_cnt = ggml.types.ggml_is_contiguous(src0) and ggml.types.ggml_nelements(op) < 32768;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_unary_{s}_{s}{s}", .{ t0_str, t_str, if (is_c4) "_4" else "" });
    name.set("{s}_op={d}_cnt={d}", .{ base.str(), op_num, @as(c_int, if (is_cnt) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(op_num), ggml.metal.impl_c.FC_UNARY + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, is_cnt, ggml.metal.impl_c.FC_UNARY + 1);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.c4 = is_c4;
    res.cnt = is_cnt;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_glu`
/// (ggml-metal-device.cpp:318 @1579b0254).
pub fn ggml_metal_library_get_pipeline_glu(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    ggml.impl.assert(ggml.types.ggml_is_contiguous_1(src0), "ggml_is_contiguous_1(op->src[0])");

    const op_str = switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_GLU => switch (ggml.types.ggml_get_glu_op(op)) {
            ggml.impl.ggml_c.GGML_GLU_OP_REGLU => "reglu",
            ggml.impl.ggml_c.GGML_GLU_OP_GEGLU => "geglu",
            ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU => "swiglu",
            ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_OAI => "swiglu_oai",
            ggml.impl.ggml_c.GGML_GLU_OP_GEGLU_ERF => "geglu_erf",
            ggml.impl.ggml_c.GGML_GLU_OP_GEGLU_QUICK => "geglu_quick",
            ggml.impl.ggml_c.GGML_GLU_OP_SWIGLU_CLAMP => "swiglu_clamp",
            else => ggml.impl.abort("metal: no glu pipeline for this glu op"),
        },
        else => ggml.impl.abort("metal: no glu pipeline for this op"),
    };

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}_{s}", .{ op_str, typeName(src0.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_sum`
/// (ggml-metal-device.cpp:351 @1579b0254).
pub fn ggml_metal_library_get_pipeline_sum(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_SUM, "op->op == GGML_OP_SUM");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_op_sum_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_sum_rows`
/// (ggml-metal-device.cpp:368 @1579b0254).
pub fn ggml_metal_library_get_pipeline_sum_rows(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src0), "ggml_is_contiguous_rows(op->src[0])");

    const op_num: c_int = switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_SUM_ROWS => ggml.metal.impl_c.OP_SUM_ROWS_NUM_SUM_ROWS,
        ggml.impl.ggml_c.GGML_OP_MEAN => ggml.metal.impl_c.OP_SUM_ROWS_NUM_MEAN,
        else => ggml.impl.abort("metal: no sum_rows pipeline for this op"),
    };

    const t0_str = typeName(src0.type);
    const t_str = typeName(op.type);

    const is_short = src0.ne[0] <= ggml.metal.impl_c.N_SHORT_ROW_NCOLS;
    const is_c4 = @rem(src0.ne[0], 4) == 0 and !is_short;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_sum_rows_{s}{s}_{s}{s}", .{ if (is_short) "short_" else "", t0_str, t_str, if (is_c4) "_4" else "" });
    name.set("{s}_op={d}", .{ base.str(), op_num });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(op_num), ggml.metal.impl_c.FC_SUM_ROWS + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = if (is_short) 0 else 32 * @sizeOf(f32);

    if (is_c4) {
        res.smem *= 4;
    }

    res.c4 = is_c4;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_cumsum_blk`
/// (ggml-metal-device.cpp:413 @1579b0254).
pub fn ggml_metal_library_get_pipeline_cumsum_blk(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CUMSUM, "op->op == GGML_OP_CUMSUM");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_cumsum_blk_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_cumsum_add`
/// (ggml-metal-device.cpp:430 @1579b0254).
pub fn ggml_metal_library_get_pipeline_cumsum_add(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CUMSUM, "op->op == GGML_OP_CUMSUM");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_cumsum_add_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_tri`
/// (ggml-metal-device.cpp:447 @1579b0254).
pub fn ggml_metal_library_get_pipeline_tri(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TRI, "op->op == GGML_OP_TRI");
    ggml.impl.assert(src0.nb[0] == ggml.types.ggml_type_size(src0.type), "src0 is contiguous in its rows");

    const op_str = "tri";
    const ttype = op.op_params[0];

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}_{s}_{d}", .{ op_str, typeName(src0.type), @as(c_int, @bitCast(ttype)) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_soft_max`
/// (ggml-metal-device.cpp:469 @1579b0254).
pub fn ggml_metal_library_get_pipeline_soft_max(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src1 = srcOpt(op, 1);
    ggml.impl.assert(
        src1 == null or src1.?.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src1.?.type == ggml.impl.ggml_c.GGML_TYPE_F32,
        "the mask is f16 or f32",
    );

    const is_short = src(op, 0).ne[0] <= ggml.metal.impl_c.N_SHORT_ROW_NCOLS;

    const suffix: []const u8 = if (@rem(src(op, 0).ne[0], 4) == 0 and !is_short) "_4" else "";
    const tsrc1 = if (src1) |s1| s1.type else ggml.impl.ggml_c.GGML_TYPE_F32;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_soft_max_{s}{s}{s}", .{ if (is_short) "short_" else "", typeName(tsrc1), suffix });
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.smem = if (is_short) 0 else 32 * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_lightning_indexer`
/// (ggml-metal-device.cpp:498 @1579b0254).
///
/// The head count is a function constant, not a fixed
/// `OP_LIGHTNING_INDEXER_NH`, and the cache key carries it. The C's `int16_t nh = ne[1]` narrows implicitly;
/// so does the `@truncate`.
pub fn ggml_metal_library_get_pipeline_lightning_indexer(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_LIGHTNING_INDEXER, "op->op == GGML_OP_LIGHTNING_INDEXER");

    const nh: i16 = @truncate(src(op, 0).ne[1]);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_lightning_indexer_{s}", .{typeName(src(op, 1).type)});
    name.set("{s}_nh={d}", .{ base.str(), nh });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, nh, ggml.metal.impl_c.FC_LIGHTNING_INDEXER + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_top_k_mask`
/// (ggml-metal-device.cpp:525 @1579b0254).
///
/// One name for the two kernels of `GGML_OP_TOP_K_MASK`: the fill, which
/// specialises on the vector store alone, and the scatter, on which
/// optional sources it has. The C builds the constants first and asks the
/// cache afterwards, and frees them in either case.
pub fn ggml_metal_library_get_pipeline_top_k_mask(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    fill: bool,
    has_score: bool,
    has_blocks: bool,
    has_extra: bool,
    vec: bool,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TOP_K_MASK, "op->op == GGML_OP_TOP_K_MASK");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_top_k_mask{s}_{s}", .{ @as([]const u8, if (fill) "_fill" else ""), typeName(op.type) });

    const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
    defer ggml.metal.device_c.ggml_metal_cv_free(cv);

    if (fill) {
        name.set("{s}_vec={d}", .{ base.str(), @as(c_int, if (vec) 1 else 0) });

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, vec, ggml.metal.impl_c.FC_TOP_K_MASK + 3);
    } else {
        name.set("{s}_sc={d}_bl={d}_ex={d}", .{
            base.str(),
            @as(c_int, if (has_score) 1 else 0),
            @as(c_int, if (has_blocks) 1 else 0),
            @as(c_int, if (has_extra) 1 else 0),
        });

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_score, ggml.metal.impl_c.FC_TOP_K_MASK + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_blocks, ggml.metal.impl_c.FC_TOP_K_MASK + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_extra, ggml.metal.impl_c.FC_TOP_K_MASK + 2);
    }

    return getOrCompile(lib, &base, &name, cv);
}

/// Ports `ggml_metal_library_get_pipeline_dsv4_hc`
/// (ggml-metal-device.cpp:566 @1579b0254).
///
/// It takes the tensor, not the op: `HC_PRE` picks the gated
/// kernel from op_params slot 1 and specialises on the number of
/// hyper-connections (`src[0]->ne[1]`, a function constant and part of
/// the cache key), and `HC_POST` takes the `_nocomb` kernel when `src[3]`
/// is absent.
pub fn ggml_metal_library_get_pipeline_dsv4_hc(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};

    switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_DSV4_HC_COMB => {
            base.set("kernel_dsv4_hc_comb_f32", .{});
            name.set("{s}", .{base.str()});
        },
        ggml.impl.ggml_c.GGML_OP_DSV4_HC_PRE => {
            base.set("{s}", .{@as([]const u8, if (ggml.impl.getOpParamsI32(op, 1) != 0) "kernel_dsv4_hc_pre_gated_f32" else "kernel_dsv4_hc_pre_f32")});
            name.set("{s}_n_hc={d}", .{ base.str(), @as(c_int, @truncate(src(op, 0).ne[1])) });
        },
        ggml.impl.ggml_c.GGML_OP_DSV4_HC_POST => {
            base.set("{s}", .{@as([]const u8, if (op.src[3] != null) "kernel_dsv4_hc_post_f32" else "kernel_dsv4_hc_post_nocomb_f32")});
            name.set("{s}", .{base.str()});
        },
        else => ggml.impl.abort("metal: no dsv4_hc pipeline for this op"),
    }

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        var cv: ?*ggml.metal.device_c.Cv = null;

        if (op.op == ggml.impl.ggml_c.GGML_OP_DSV4_HC_PRE) {
            cv = ggml.metal.device_c.ggml_metal_cv_init().?;
            ggml.metal.device_c.ggml_metal_cv_set_int32(cv.?, @truncate(src(op, 0).ne[1]), ggml.metal.impl_c.FC_DSV4_HC + 0);
        }

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);

        if (cv) |v| {
            ggml.metal.device_c.ggml_metal_cv_free(v);
        }
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_ssm_conv`
/// (ggml-metal-device.cpp:606 @1579b0254).
///
/// The kernel width `nc` and whether a fused SILU follows are function
/// constants, and both are in the cache key.
pub fn ggml_metal_library_get_pipeline_ssm_conv(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, nc: i32, use_silu: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type == GGML_TYPE_F32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src1), "ggml_is_contiguous(op->src[1])");

    const suffix: []const u8 = if (@rem(src1.ne[0], 4) == 0) "_4" else "";

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_ssm_conv_{s}_{s}{s}", .{ typeName(src0.type), typeName(src1.type), suffix });
    name.set("{s}_nc={d}_silu={d}", .{ base.str(), nc, @as(c_int, if (use_silu) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, use_silu, ggml.metal.impl_c.FC_SSM_CONV + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nc, ggml.metal.impl_c.FC_SSM_CONV + 2);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_ssm_conv_batched`
/// (ggml-metal-device.cpp:640 @1579b0254).
pub fn ggml_metal_library_get_pipeline_ssm_conv_batched(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, ssm_conv_bs: c_int, nc: i32, use_silu: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type == GGML_TYPE_F32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src1), "ggml_is_contiguous(op->src[1])");

    const suffix: []const u8 = if (@rem(src1.ne[0], 4) == 0) "_4" else "";

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_ssm_conv_{s}_{s}_batched{s}", .{ typeName(src0.type), typeName(src1.type), suffix });
    name.set("{s}_ssm_conv_bs={d}_nc={d}_silu={d}", .{ base.str(), ssm_conv_bs, nc, @as(c_int, if (use_silu) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(ssm_conv_bs), ggml.metal.impl_c.FC_SSM_CONV + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, use_silu, ggml.metal.impl_c.FC_SSM_CONV + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nc, ggml.metal.impl_c.FC_SSM_CONV + 2);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_ssm_scan`
/// (ggml-metal-device.cpp:675 @1579b0254).
///
/// `tail` picks the `_tail` variant, which scans the tokens left after the
/// SSD kernel's whole chunks.
pub fn ggml_metal_library_get_pipeline_ssm_scan(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, tail: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    // The C's `GGML_TENSOR_LOCALS(int32_t, ne0, op->src[0], ne)`, of which
    // only ne00 is used.
    const ne00: i32 = @intCast(src0.ne[0]);

    const nsg = @divTrunc(ne00 + 31, 32);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_ssm_scan_{s}{s}", .{ typeName(src0.type), if (tail) "_tail" else "" });
    name.set("{s}_nsg={d}", .{ base.str(), nsg });

    var res = getOrCompile(lib, &base, &name, null);

    // Shared memory layout:
    // - sgptg * NW floats for partial sums (nsg * 32)
    // - sgptg floats for shared_x_dt (nsg)
    // - sgptg floats for shared_dA (nsg)
    // Total: nsg * (32 + 2) floats
    res.smem = stdlib.num.pad(usize, (32 + 2) * @sizeOf(f32) * @as(usize, @intCast(nsg)), 16);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_ssm_scan_ssd_mma`
/// (ggml-metal-device.cpp:701 @1579b0254).
///
/// The chunked SSD scan for Mamba-2 heads of `OP_SSM_SCAN_SSD_HD`, on
/// simdgroup matrix tiles.
pub fn ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_ssm_scan_ssd_mma_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    const cs: usize = @intCast(ggml.metal.impl_c.OP_SSM_SCAN_SSD_CS);
    const hd: usize = @intCast(ggml.metal.impl_c.OP_SSM_SCAN_SSD_HD);
    const nsg: usize = @intCast(ggml.metal.impl_c.OP_SSM_SCAN_SSD_NSG);
    // acs/exp(acs)/state-decay vectors + dtX + SAM rows + two 8x8 tiles per simdgroup
    res.smem = (3 * cs + cs * hd + nsg * 8 * cs + nsg * 2 * 8 * 8) * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_rwkv`
/// (ggml-metal-device.cpp:722 @1579b0254).
pub fn ggml_metal_library_get_pipeline_rwkv(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);

    const C = op.ne[0];
    const H = src0.ne[1];

    var base: Name = .{};
    switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_RWKV_WKV6 => {
            ggml.impl.assert(src(op, 5).type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[5]->type == GGML_TYPE_F32");
            ggml.impl.assert(@rem(C, H) == 0, "C % H == 0");
            ggml.impl.assert(@divTrunc(C, H) == 64, "C / H == 64");

            base.set("kernel_rwkv_wkv6_{s}", .{typeName(src0.type)});
        },
        ggml.impl.ggml_c.GGML_OP_RWKV_WKV7 => {
            ggml.impl.assert(src(op, 6).type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[6]->type == GGML_TYPE_F32");
            ggml.impl.assert(@rem(C, H) == 0, "C % H == 0");
            ggml.impl.assert(@divTrunc(C, H) == 64, "C / H == 64");

            base.set("kernel_rwkv_wkv7_{s}", .{typeName(src0.type)});
        },
        else => ggml.impl.abort("metal: no rwkv pipeline for this op"),
    }

    var name: Name = .{};
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_gated_delta_net`
/// (ggml-metal-device.cpp:760 @1579b0254).
pub fn ggml_metal_library_get_pipeline_gated_delta_net(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src2 = src(op, 2);
    const src3 = src(op, 3);

    // v is src[2], dimensions: S_v = ne[0], H = ne[1]
    const ne20: c_int = @intCast(src2.ne[0]); // S_v
    const ne21: c_int = @intCast(src2.ne[1]); // H
    const ne30: c_int = @intCast(src3.ne[0]); // G
    // state is src[5], 4D [S_v, S_v, H_v, n_seqs] (s0 only); K is op param 0.
    const K = ggml.impl.getOpParamsI32(op, 0);
    // replay of pending tokens, see ggml_gated_delta_net_ext
    const replay = op.src[6] != null;

    const nsg: c_int = @intCast(@divTrunc(src2.ne[0], 32));

    ggml.impl.assert(src(op, 5).type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[5]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.ne[0] == @as(i64, ne20) * @as(i64, ne21), "op->ne[0] == ne20 * ne21");
    ggml.impl.assert(@rem(ne20, 32) == 0, "ne20 % 32 == 0");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_gated_delta_net_{s}_{d}", .{ typeName(src0.type), nsg });
    name.set("{s}_ne20={d}_ne30={d}_K={d}_rep={d}", .{ base.str(), ne20, ne30, K, @as(c_int, if (replay) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(ne20), ggml.metal.impl_c.FC_GATED_DELTA_NET + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(ne30), ggml.metal.impl_c.FC_GATED_DELTA_NET + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(K), ggml.metal.impl_c.FC_GATED_DELTA_NET + 2);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, replay, ggml.metal.impl_c.FC_GATED_DELTA_NET + 3);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.nsg = nsg;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_solve_tri`
/// (ggml-metal-device.cpp:801 @1579b0254).
pub fn ggml_metal_library_get_pipeline_solve_tri(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const nsg: c_int = 8;
    const n: c_int = @intCast(src1.ne[1]);
    const k: c_int = @intCast(src1.ne[0]);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_solve_tri_{s}", .{typeName(src0.type)});
    name.set("{s}_nsg={d}_n={d}_k={d}", .{ base.str(), nsg, n, k });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nsg), ggml.metal.impl_c.FC_SOLVE_TRI + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(n), ggml.metal.impl_c.FC_SOLVE_TRI + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(k), ggml.metal.impl_c.FC_SOLVE_TRI + 2);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.nsg = nsg;
    res.smem = stdlib.num.pad(usize, stdlib.num.pad(usize, @intCast(n), 32) * @as(usize, @intCast(nsg)) * @sizeOf(f32), 16);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mv_ext`
/// (ggml-metal-device.cpp:831 @1579b0254).
pub fn ggml_metal_library_get_pipeline_mul_mv_ext(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    nsg: c_int,
    nxpsg: c_int,
    r1ptg: c_int,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;
    const ne12: c_int = @intCast(src1.ne[2]);
    const r2: c_int = @intCast(@divTrunc(src1.ne[2], src0.ne[2]));
    const r3: c_int = @intCast(@divTrunc(src1.ne[3], src0.ne[3]));

    ggml.impl.assert(
        ne12 <= std.math.maxInt(i16) and r2 <= std.math.maxInt(i16) and r3 <= std.math.maxInt(i16),
        "ne12, r2 and r3 fit in int16",
    );

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mv_ext_{s}_{s}_r1_{d}", .{ typeName(tsrc0), typeName(tsrc1), r1ptg });
    name.set("{s}_nsg={d}_nxpsg={d}_ne12={d}_r2={d}_r3={d}", .{ base.str(), nsg, nxpsg, ne12, r2, r3 });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nsg), ggml.metal.impl_c.FC_MUL_MV + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nxpsg), ggml.metal.impl_c.FC_MUL_MV + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(ne12), ggml.metal.impl_c.FC_MUL_MV + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(r2), ggml.metal.impl_c.FC_MUL_MV + 3);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(r3), ggml.metal.impl_c.FC_MUL_MV + 4);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `GGML_METAL_MIN_THREADGROUPS` (ggml-metal-device.cpp:866
/// @1579b0254): threadgroups needed to fill the GPU. The C defines it
/// twice, here and in `ggml-metal-ops.cpp` (both marked `TODO: dedup`);
/// `ops.zig`'s `min_threadgroups` is the other.
const min_threadgroups: i64 = 128;

/// Ports `GGML_METAL_MMA_TILE` (ggml-metal-device.cpp:869 @1579b0254):
/// the few-row MMA kernels' 8x8 simdgroup matrices.
const mma_tile: c_int = 8;
/// Ports `GGML_METAL_MMA_NT_MAX` (ggml-metal-device.cpp:870 @1579b0254).
const mma_nt_max: c_int = 4;
/// Ports `GGML_METAL_MMA_SMEM_MAX` (ggml-metal-device.cpp:871 @1579b0254).
const mma_smem_max: c_int = 16384;

/// Ports `GGML_METAL_MMA_FEW_ROWS`, `GGML_METAL_MMA_MANY_ROWS`,
/// `GGML_METAL_MMA_NSG_FEW_ROWS`, `GGML_METAL_MMA_NSG_MID_ROWS` and
/// `GGML_METAL_MMA_NSG_MANY_ROWS` (ggml-metal-device.cpp:874, 875, 876,
/// 877, 878 @1579b0254): simdgroups per threadgroup for at most 64, at
/// most 6144, and more `src0` rows.
const mma_few_rows: i64 = 64;
const mma_many_rows: i64 = 6144;
const mma_nsg_few_rows: c_int = 32;
const mma_nsg_mid_rows: c_int = 16;
const mma_nsg_many_rows: c_int = 8;

/// Ports `struct ggml_metal_mma_tiling` (ggml-metal-device.cpp:880
/// @1579b0254).
const MmaTiling = struct {
    /// Simdgroups per threadgroup, each over a slice of K.
    nsg: c_int,
    /// 8-row `src0` tiles per threadgroup.
    nt: c_int,
    /// 8-row `src1` tiles per threadgroup.
    rt: c_int,
};

/// Ports `ggml_metal_halve_to_limit` (ggml-metal-device.cpp:887
/// @1579b0254): halves `n` while it is above `limit`.
fn halveToLimit(n_in: c_int, limit: i64) c_int {
    var n = n_in;
    while (n > 1 and n > limit) {
        n = @divTrunc(n, 2);
    }
    return n;
}

/// Ports `ggml_metal_mul_mv_mma_smem` (ggml-metal-device.cpp:894
/// @1579b0254): one 8x8 float simdgroup matrix per output tile.
fn mulMvMmaSmem(nsg: c_int, nt: c_int, rt: c_int) usize {
    const tile_bytes: usize = 8 * 8 * @sizeOf(f32);
    return @as(usize, @intCast(nsg * nt * rt)) * tile_bytes;
}

/// Ports `ggml_metal_op_mul_mat_mma_tiling` (ggml-metal-device.cpp:902
/// @1579b0254).
///
/// Fewer `src0` rows take more simdgroups per threadgroup (a finer K
/// split) to fill the GPU; the tiles narrow when the K-slice reduction
/// buffer would be too large or too few threadgroups would fill the GPU.
fn mulMatMmaTiling(op: *const ggml.impl.ggml_c.ggml_tensor) MmaTiling {
    const @"type" = src(op, 0).type;
    const ne00 = src(op, 0).ne[0];
    const ne01 = src(op, 0).ne[1];

    var res: MmaTiling = undefined;
    res.rt = ggml.metal.common.ggml_metal_mul_mv_mma_rt(op);

    const n_steps = @divTrunc(ne00, ggml.metal.common.ggml_metal_mul_mv_mma_k_step(@"type", res.rt));

    var nsg = mma_nsg_many_rows;
    if (ne01 <= mma_few_rows) {
        nsg = mma_nsg_few_rows;
    } else if (ne01 <= mma_many_rows) {
        nsg = mma_nsg_mid_rows;
    }
    res.nsg = halveToLimit(nsg, n_steps);

    const nt_smem = @divTrunc(@as(i64, mma_smem_max), @as(i64, @intCast(mulMvMmaSmem(res.nsg, 1, res.rt))));
    const nt_rows = @divTrunc(ne01, min_threadgroups * mma_tile);
    res.nt = halveToLimit(mma_nt_max, @min(nt_smem, nt_rows));

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mv_mma_auto`
/// (ggml-metal-device.cpp:928 @1579b0254): the pipeline for the tiling,
/// with fewer simdgroups when the device cannot run that many threads.
pub fn ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, add: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var tiling = mulMatMmaTiling(op);

    var pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    while (tiling.nsg > 1 and ggml.metal.device_c.ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg * 32) {
        tiling.nsg = @divTrunc(tiling.nsg, 2);
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    }

    return pipeline;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mv_mma`
/// (ggml-metal-device.cpp:940 @1579b0254).
///
/// The few-row MMA mat-mul of `mul_mv_mma.metal`: `nt` 8-row `src0` tiles
/// by `rt` 8-row `src1` tiles per threadgroup, and, when `add`, the
/// residual of a fused `MUL_MAT + ADD` added in the store. The
/// specialised (non-generic) kernels unroll over a compile-time row
/// length, so `ne00` is a constant for them and 0 for the generic one.
pub fn ggml_metal_library_get_pipeline_mul_mv_mma(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    nsg: c_int,
    nt: c_int,
    rt: c_int,
    add: bool,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;
    const ne12: c_int = @truncate(src1.ne[2]);
    const r2: c_int = @truncate(@divTrunc(@as(i64, ne12), src0.ne[2]));
    const r3: c_int = @truncate(@divTrunc(src1.ne[3], src0.ne[3]));

    ggml.impl.assert(
        ne12 <= std.math.maxInt(i16) and r2 <= std.math.maxInt(i16) and r3 <= std.math.maxInt(i16),
        "ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX",
    );

    // the specialized kernels unroll over a compile-time row length
    const ne00: c_int = if (ggml.metal.common.ggml_metal_mul_mv_mma_kind(tsrc0, rt) != .gen) @truncate(src0.ne[0]) else 0;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mv_mma_{s}_{s}_nt{d}_rt{d}", .{ typeName(tsrc0), typeName(tsrc1), nt, rt });
    name.set("{s}_nsg={d}_ne12={d}_r2={d}_r3={d}_ne00={d}_add={d}", .{ base.str(), nsg, ne12, r2, r3, ne00, @intFromBool(add) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ne00, ggml.metal.impl_c.FC_MUL_MV_MMA + 4);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @truncate(nsg), ggml.metal.impl_c.FC_MUL_MV_MMA + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @truncate(ne12), ggml.metal.impl_c.FC_MUL_MV_MMA + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @truncate(r2), ggml.metal.impl_c.FC_MUL_MV_MMA + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @truncate(r3), ggml.metal.impl_c.FC_MUL_MV_MMA + 3);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, add, ggml.metal.impl_c.FC_MUL_MV_MMA + 5);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.nsg = nsg;
    res.smem = mulMvMmaSmem(nsg, nt, rt);

    res.nr0 = mma_tile * nt;
    res.nr1 = mma_tile * rt;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mm`
/// (ggml-metal-device.cpp:983 @1579b0254).
///
/// The kernel, tile shape and shared-memory budget depend on whether the
/// device has the tensor instructions and bfloat, which is why this one
/// asks the device for its props rather than deciding from the tensor
/// alone. An F32-precision `src1` takes the simdgroup kernels even where
/// the tensor ones exist.
pub fn ggml_metal_library_get_pipeline_mul_mm(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;

    const bc_inp = @rem(src0.ne[0], 32) != 0;

    const NRA: c_int = ggml.metal.impl_c.SZ_SIMDGROUP * ggml.metal.impl_c.N_MM_BLOCK_Y * ggml.metal.impl_c.N_MM_SIMD_GROUP_Y;
    const NRB: c_int = ggml.metal.impl_c.SZ_SIMDGROUP * ggml.metal.impl_c.N_MM_BLOCK_X * ggml.metal.impl_c.N_MM_SIMD_GROUP_X;

    const props_dev = ggml.metal.device_c.ggml_metal_device_get_props(ggml.metal.device_c.ggml_metal_library_get_device(lib));

    const has_tensor = props_dev.has_tensor;

    const prec_bf16 = props_dev.has_bfloat and
        ggml.ops.ggml_prec_get_src(op, 1) == ggml.impl.ggml_c.GGML_PREC_BF16 and tsrc1 == ggml.impl.ggml_c.GGML_TYPE_F32 and
        (if (has_tensor) tsrc0 == ggml.impl.ggml_c.GGML_TYPE_F32 else tsrc0 != ggml.impl.ggml_c.GGML_TYPE_BF16);

    const prec_f32 = ggml.ops.ggml_prec_get_src(op, 1) == ggml.impl.ggml_c.GGML_PREC_F32 and tsrc1 == ggml.impl.ggml_c.GGML_TYPE_F32;

    const bc_out = if (has_tensor)
        (@rem(op.ne[0], NRA) != 0 or @rem(op.ne[1], NRB) != 0)
    else
        (@rem(op.ne[0], 64) != 0 or @rem(op.ne[1], 32) != 0);

    ggml.impl.assert(
        src1.ne[2] <= std.math.maxInt(i16) and src1.ne[3] <= std.math.maxInt(i16),
        "op->src[1]->ne[2] and ne[3] fit in int16",
    );
    const ne12: i16 = @intCast(src1.ne[2]);
    const ne13: i16 = @intCast(src1.ne[3]);
    const r2: i16 = @intCast(@divTrunc(src1.ne[2], src0.ne[2]));
    const r3: i16 = @intCast(@divTrunc(src1.ne[3], src0.ne[3]));

    const use_tensor = has_tensor and !prec_f32;

    const infix: []const u8 = if (use_tensor) "_tensor" else "";
    const suffix: []const u8 = if (prec_f32) "_prec_f32" else (if (prec_bf16) "_prec_bf16" else "");
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mm{s}_{s}_{s}{s}", .{ infix, typeName(tsrc0), typeName(tsrc1), suffix });
    name.set("{s}_bci={d}_bco={d}_ne12={d}_ne13={d}_r2={d}_r3={d}", .{
        base.str(),
        @as(c_int, if (bc_inp) 1 else 0),
        @as(c_int, if (bc_out) 1 else 0),
        ne12,
        ne13,
        r2,
        r3,
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, bc_inp, ggml.metal.impl_c.FC_MUL_MM + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, bc_out, ggml.metal.impl_c.FC_MUL_MM + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, ne12, ggml.metal.impl_c.FC_MUL_MM + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, ne13, ggml.metal.impl_c.FC_MUL_MM + 3);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, r2, ggml.metal.impl_c.FC_MUL_MM + 4);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, r3, ggml.metal.impl_c.FC_MUL_MM + 5);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    if (use_tensor) {
        res.nr0 = NRA;
        res.nr1 = NRB;

        const smem_a: usize = @as(usize, @intCast(NRA)) * @as(usize, @intCast(ggml.metal.impl_c.N_MM_NK_TOTAL)) * @sizeOf(ggml.impl.ggml_c.ggml_fp16_t);
        res.smem = smem_a;
    } else {
        res.nr0 = 64;
        res.nr1 = 32;

        res.smem = if (prec_f32) 12288 else (if (bc_out) 8192 else (4096 + 2048));
    }

    res.nsg = ggml.metal.impl_c.N_MM_SIMD_GROUP_X * ggml.metal.impl_c.N_MM_SIMD_GROUP_Y;

    return res;
}

/// The `(nsg, nr0, smem, split)` a quantized `mul_mv` kernel wants, by
/// weight type -- the quantized arms of
/// `ggml_metal_library_get_pipeline_mul_mv` (ggml-metal-device.cpp:1057
/// @1579b0254), whose switch is at its line 1063, and of
/// `ggml_metal_library_get_pipeline_mul_mv_id`, which repeats them.
///
/// The C writes 24 `case` blocks assigning two or three locals each; this
/// is the same table. The float types are not here because their arm also
/// chooses a kernel-name suffix from `ne00`, which the caller does.
const MvShape = struct { nsg: c_int, nr0: c_int, smem: usize = 0, split: bool = false };

/// Parameters:
/// - `t`: the weight type to look up.
/// - `log_type`: the type the abort message names. `mul_mv` passes `tsrc0`
///   and `mul_mv_id` passes `op->src[2]->type`; the C really does differ
///   here, and since it only reaches a log line it is reproduced rather
///   than tidied.
/// - `ne00`: the row length, which picks the seven IQ types' split shape.
fn mvShapeQuant(t: ggml.impl.ggml_c.enum_ggml_type, log_type: ggml.impl.ggml_c.enum_ggml_type, ne00: i32) MvShape {
    var shape = mvShapeQuantBase(t, log_type);

    // The seven IQ arms split the rows across threads when there are fewer
    // than 32 chunks of 32 per row: `nr0` becomes its `_SPLIT` value. The C
    // writes the same four lines in each arm.
    const split_nr0: ?c_int = switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS => ggml.metal.impl_c.N_R0_IQ2_XXS_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XS => ggml.metal.impl_c.N_R0_IQ2_XS_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS => ggml.metal.impl_c.N_R0_IQ3_XXS_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S => ggml.metal.impl_c.N_R0_IQ3_S_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ2_S => ggml.metal.impl_c.N_R0_IQ2_S_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S => ggml.metal.impl_c.N_R0_IQ1_S_SPLIT,
        ggml.impl.ggml_c.GGML_TYPE_IQ1_M => ggml.metal.impl_c.N_R0_IQ1_M_SPLIT,
        else => null,
    };
    if (split_nr0) |nr0| {
        const nb32: c_int = @divTrunc(ne00, 32);
        if (nb32 < 32 and @rem(32, nb32) == 0) {
            shape.nr0 = nr0;
            shape.split = true;
        }
    }

    return shape;
}

fn mvShapeQuantBase(t: ggml.impl.ggml_c.enum_ggml_type, log_type: ggml.impl.ggml_c.enum_ggml_type) MvShape {
    return switch (t) {
        ggml.impl.ggml_c.GGML_TYPE_Q1_0 => .{ .nsg = ggml.metal.impl_c.N_SG_Q1_0, .nr0 = ggml.metal.impl_c.N_R0_Q1_0 },
        ggml.impl.ggml_c.GGML_TYPE_Q2_0 => .{ .nsg = ggml.metal.impl_c.N_SG_Q2_0, .nr0 = ggml.metal.impl_c.N_R0_Q2_0 },
        ggml.impl.ggml_c.GGML_TYPE_Q4_0 => .{ .nsg = ggml.metal.impl_c.N_SG_Q4_0, .nr0 = ggml.metal.impl_c.N_R0_Q4_0 },
        ggml.impl.ggml_c.GGML_TYPE_Q4_1 => .{ .nsg = ggml.metal.impl_c.N_SG_Q4_1, .nr0 = ggml.metal.impl_c.N_R0_Q4_1 },
        ggml.impl.ggml_c.GGML_TYPE_Q5_0 => .{ .nsg = ggml.metal.impl_c.N_SG_Q5_0, .nr0 = ggml.metal.impl_c.N_R0_Q5_0 },
        ggml.impl.ggml_c.GGML_TYPE_Q5_1 => .{ .nsg = ggml.metal.impl_c.N_SG_Q5_1, .nr0 = ggml.metal.impl_c.N_R0_Q5_1 },
        ggml.impl.ggml_c.GGML_TYPE_Q8_0 => .{ .nsg = ggml.metal.impl_c.N_SG_Q8_0, .nr0 = ggml.metal.impl_c.N_R0_Q8_0, .smem = 32 * @sizeOf(f32) * ggml.metal.impl_c.N_R0_Q8_0 },
        // MXFP4 takes no shared memory: its table is in the kernel's
        // constant space.
        ggml.impl.ggml_c.GGML_TYPE_MXFP4 => .{ .nsg = ggml.metal.impl_c.N_SG_MXFP4, .nr0 = ggml.metal.impl_c.N_R0_MXFP4 },
        ggml.impl.ggml_c.GGML_TYPE_NVFP4 => .{ .nsg = ggml.metal.impl_c.N_SG_NVFP4, .nr0 = ggml.metal.impl_c.N_R0_NVFP4 },
        ggml.impl.ggml_c.GGML_TYPE_Q2_K => .{ .nsg = ggml.metal.impl_c.N_SG_Q2_K, .nr0 = ggml.metal.impl_c.N_R0_Q2_K },
        ggml.impl.ggml_c.GGML_TYPE_Q3_K => .{ .nsg = ggml.metal.impl_c.N_SG_Q3_K, .nr0 = ggml.metal.impl_c.N_R0_Q3_K },
        ggml.impl.ggml_c.GGML_TYPE_Q4_K => .{ .nsg = ggml.metal.impl_c.N_SG_Q4_K, .nr0 = ggml.metal.impl_c.N_R0_Q4_K },
        ggml.impl.ggml_c.GGML_TYPE_Q5_K => .{ .nsg = ggml.metal.impl_c.N_SG_Q5_K, .nr0 = ggml.metal.impl_c.N_R0_Q5_K },
        ggml.impl.ggml_c.GGML_TYPE_Q6_K => .{ .nsg = ggml.metal.impl_c.N_SG_Q6_K, .nr0 = ggml.metal.impl_c.N_R0_Q6_K },
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XXS => .{ .nsg = ggml.metal.impl_c.N_SG_IQ2_XXS, .nr0 = ggml.metal.impl_c.N_R0_IQ2_XXS, .smem = 256 * 8 + 128 },
        ggml.impl.ggml_c.GGML_TYPE_IQ2_XS => .{ .nsg = ggml.metal.impl_c.N_SG_IQ2_XS, .nr0 = ggml.metal.impl_c.N_R0_IQ2_XS, .smem = 512 * 8 + 128 },
        ggml.impl.ggml_c.GGML_TYPE_IQ3_XXS => .{ .nsg = ggml.metal.impl_c.N_SG_IQ3_XXS, .nr0 = ggml.metal.impl_c.N_R0_IQ3_XXS, .smem = 256 * 4 + 128 },
        ggml.impl.ggml_c.GGML_TYPE_IQ3_S => .{ .nsg = ggml.metal.impl_c.N_SG_IQ3_S, .nr0 = ggml.metal.impl_c.N_R0_IQ3_S, .smem = 512 * 4 },
        ggml.impl.ggml_c.GGML_TYPE_IQ2_S => .{ .nsg = ggml.metal.impl_c.N_SG_IQ2_S, .nr0 = ggml.metal.impl_c.N_R0_IQ2_S },
        ggml.impl.ggml_c.GGML_TYPE_IQ1_S => .{ .nsg = ggml.metal.impl_c.N_SG_IQ1_S, .nr0 = ggml.metal.impl_c.N_R0_IQ1_S },
        ggml.impl.ggml_c.GGML_TYPE_IQ1_M => .{ .nsg = ggml.metal.impl_c.N_SG_IQ1_M, .nr0 = ggml.metal.impl_c.N_R0_IQ1_M },
        ggml.impl.ggml_c.GGML_TYPE_IQ4_NL => .{ .nsg = ggml.metal.impl_c.N_SG_IQ4_NL, .nr0 = ggml.metal.impl_c.N_R0_IQ4_NL, .smem = 32 * @sizeOf(f32) },
        ggml.impl.ggml_c.GGML_TYPE_IQ4_XS => .{ .nsg = ggml.metal.impl_c.N_SG_IQ4_XS, .nr0 = ggml.metal.impl_c.N_R0_IQ4_XS, .smem = 32 * @sizeOf(f32) },
        ggml.impl.ggml_c.GGML_TYPE_TQ2_0 => .{ .nsg = ggml.metal.impl_c.N_SG_TQ2_0, .nr0 = ggml.metal.impl_c.N_R0_TQ2_0 },
        else => {
            ggml.impl.logError("Asserting on type %d\n", .{@as(c_int, @intCast(log_type))});
            ggml.impl.abort("metal: mul_mv not implemented for this type");
        },
    };
}

/// Ports `ggml_metal_library_get_pipeline_mul_mv`
/// (ggml-metal-device.cpp:1057 @1579b0254).
pub fn ggml_metal_library_get_pipeline_mul_mv(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    // The C's two `GGML_TENSOR_LOCALS` blocks, of which these are used.
    const ne00: i32 = @intCast(src0.ne[0]);
    const ne01: i32 = @intCast(src0.ne[1]);
    const ne02: i32 = @intCast(src0.ne[2]);
    const ne03: i32 = @intCast(src0.ne[3]);
    const ne12: i32 = @intCast(src1.ne[2]);
    const ne13: i32 = @intCast(src1.ne[3]);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;

    var nsg: c_int = 0; // number of simdgroups
    var nr0: c_int = 0; // number of src0 rows per simdgroup
    var nr1: c_int = 1; // number of src1 rows per threadgroup
    var smem: usize = 0; // shared memory
    var suffix: []const u8 = "";

    var split = false;

    // use custom matrix x vector kernel
    switch (tsrc0) {
        ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_BF16 => {
            if (ne00 < 32) {
                nsg = 1;
                nr0 = @min(ne01, 32);
                nr1 = @divTrunc(32, nr0);
                suffix = "_short";
            } else {
                nsg = @min(4, @divTrunc(ne00 + 127, 128));
                nr0 = 2;
                nr1 = 1;
                smem = 32 * @sizeOf(f32) * @as(usize, @intCast(nr0));
                suffix = if (@rem(ne00, 4) == 0) "_4" else "";
            }
        },
        else => {
            const shape = mvShapeQuant(tsrc0, tsrc0, ne00);
            nsg = shape.nsg;
            nr0 = shape.nr0;
            smem = shape.smem;
            split = shape.split;
        },
    }

    ggml.impl.assert(ne12 <= std.math.maxInt(i16) and ne13 <= std.math.maxInt(i16), "ne12 and ne13 fit in int16");
    const r2: i16 = @intCast(@divTrunc(ne12, ne02));
    const r3: i16 = @intCast(@divTrunc(ne13, ne03));

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mv_{s}_{s}{s}", .{ typeName(tsrc0), typeName(tsrc1), suffix });
    name.set("{s}_nsg={d}_ne12={d}_r2={d}_r3={d}_split={d}", .{ base.str(), nsg, ne12, r2, r3, @intFromBool(split) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        // Note the C skips `FC_MUL_MV + 1` here, which `mul_mv_ext` uses
        // for `nxpsg`.
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nsg), ggml.metal.impl_c.FC_MUL_MV + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(ne12), ggml.metal.impl_c.FC_MUL_MV + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, r2, ggml.metal.impl_c.FC_MUL_MV + 3);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, r3, ggml.metal.impl_c.FC_MUL_MV + 4);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, split, ggml.metal.impl_c.FC_MUL_MV + 5);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = nsg;
    res.smem = smem;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mm_id_map0`
/// (ggml-metal-device.cpp:1303 @1579b0254).
///
/// The expert count reaches the kernel as a function constant
/// (`FC_MUL_MM + 7`) rather than through the arguments, and the
/// threadgroup memory holds, per expert, an entry count and a base offset
/// before the staging of the ids.
pub fn ggml_metal_library_get_pipeline_mul_mm_id_map0(lib: *ggml.metal.device_c.Library, ne02: c_int, ne20: c_int) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mm_id_map0_ne20_{d}", .{ne20});
    name.set("{s}_ne02={d}", .{ base.str(), ne02 });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ne02, ggml.metal.impl_c.FC_MUL_MM + 7);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    // per expert: entry count + base offset, followed by the staging of the ids of ntg tokens
    const n02: usize = @intCast(ne02);
    const n20: usize = @intCast(ne20);
    res.smem = 2 * n02 * @sizeOf(u32) + n02 * n20 * @sizeOf(u16);
    res.smem = stdlib.num.pad(usize, res.smem, 16);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mm_id_zero`
/// (ggml-metal-device.cpp:1327 @1579b0254): the kernel that
/// zeroes the `dst` rows of `-1` ids, which no expert owns.
pub fn ggml_metal_library_get_pipeline_mul_mm_id_zero(lib: *ggml.metal.device_c.Library) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mm_id_zero", .{});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_mul_mm_id`
/// (ggml-metal-device.cpp:1336 @1579b0254).
pub fn ggml_metal_library_get_pipeline_mul_mm_id(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;

    const props_dev = ggml.metal.device_c.ggml_metal_device_get_props(ggml.metal.device_c.ggml_metal_library_get_device(lib));

    const prec_bf16 = props_dev.has_bfloat and
        ggml.ops.ggml_prec_get_src(op, 1) == ggml.impl.ggml_c.GGML_PREC_BF16 and tsrc1 == ggml.impl.ggml_c.GGML_TYPE_F32 and
        tsrc0 != ggml.impl.ggml_c.GGML_TYPE_BF16 and tsrc0 != ggml.impl.ggml_c.GGML_TYPE_MXFP4 and tsrc0 != ggml.impl.ggml_c.GGML_TYPE_NVFP4;

    const prec_f32 = ggml.ops.ggml_prec_get_src(op, 1) == ggml.impl.ggml_c.GGML_PREC_F32 and tsrc1 == ggml.impl.ggml_c.GGML_TYPE_F32;

    const bc_inp = @rem(src0.ne[0], 32) != 0;

    const use_tensor = props_dev.has_tensor and !prec_f32;

    const infix: []const u8 = if (use_tensor) "_tensor" else "";
    const suffix: []const u8 = if (prec_f32) "_prec_f32" else (if (prec_bf16) "_prec_bf16" else "");
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mm_id{s}_{s}_{s}{s}", .{ infix, typeName(tsrc0), typeName(tsrc1), suffix });
    name.set("{s}_bci={d}", .{ base.str(), @as(c_int, if (bc_inp) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, bc_inp, ggml.metal.impl_c.FC_MUL_MM + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = if (prec_f32) 12288 else 8192;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_mul_mv_id`
/// (ggml-metal-device.cpp:1376 @1579b0254).
///
/// The quantized arms are `mul_mv`'s, to the value; the float arm differs
/// in having no `_short` path, so `ne00 < 32` is not special-cased.
pub fn ggml_metal_library_get_pipeline_mul_mv_id(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    // The C's two `GGML_TENSOR_LOCALS` blocks, of which only ne00 is used.
    const ne00: i32 = @intCast(src0.ne[0]);

    const tsrc0 = src0.type;
    const tsrc1 = src1.type;

    var nsg: c_int = 0; // number of simdgroups
    var nr0: c_int = 0; // number of src0 rows per simdgroup
    var nr1: c_int = 1; // number of src1 rows per threadgroup
    var smem: usize = 0; // shared memory
    var suffix: []const u8 = "";

    var split = false;

    // use custom matrix x vector kernel
    switch (tsrc0) {
        ggml.impl.ggml_c.GGML_TYPE_F32, ggml.impl.ggml_c.GGML_TYPE_F16, ggml.impl.ggml_c.GGML_TYPE_BF16 => {
            nsg = @min(4, @divTrunc(ne00 + 127, 128));
            nr0 = 2;
            nr1 = 1;
            smem = 32 * @sizeOf(f32) * @as(usize, @intCast(nr0));
            suffix = if (@rem(ne00, 4) == 0) "_4" else "";
        },
        else => {
            const shape = mvShapeQuant(tsrc0, src(op, 2).type, ne00);
            nsg = shape.nsg;
            nr0 = shape.nr0;
            smem = shape.smem;
            split = shape.split;
        },
    }

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_mul_mv_id_{s}_{s}{s}", .{ typeName(tsrc0), typeName(tsrc1), suffix });
    name.set("{s}_nsg={d}_split={d}", .{ base.str(), nsg, @intFromBool(split) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nsg), ggml.metal.impl_c.FC_MUL_MV + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, 1, ggml.metal.impl_c.FC_MUL_MV + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, 1, ggml.metal.impl_c.FC_MUL_MV + 3);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, 1, ggml.metal.impl_c.FC_MUL_MV + 4);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, split, ggml.metal.impl_c.FC_MUL_MV + 5);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = nsg;
    res.smem = smem;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_argmax`
/// (ggml-metal-device.cpp:1611 @1579b0254).
pub fn ggml_metal_library_get_pipeline_argmax(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type == GGML_TYPE_F32");
    ggml.impl.assert(ggml.types.ggml_is_contiguous_1(src0), "ggml_is_contiguous_1(op->src[0])");
    ggml.impl.assert(src0.nb[0] == ggml.types.ggml_type_size(src0.type), "src0 is contiguous in its rows");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argmax_{s}", .{typeName(src0.type)});
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.smem = 32 * (@sizeOf(f32) + @sizeOf(i32));

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_argmax_part`
/// (ggml-metal-device.cpp:1632 @1579b0254): stage one of a long row's
/// argmax, a max and its index per part.
pub fn ggml_metal_library_get_pipeline_argmax_part(lib: *ggml.metal.device_c.Library) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argmax_part_f32", .{});
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.smem = 32 * (@sizeOf(f32) + @sizeOf(i32));

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_argmax_final`
/// (ggml-metal-device.cpp:1643 @1579b0254): stage two, the reduction of a
/// row's parts.
pub fn ggml_metal_library_get_pipeline_argmax_final(lib: *ggml.metal.device_c.Library) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argmax_final_f32", .{});
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.smem = 32 * (@sizeOf(f32) + @sizeOf(i32));

    return res;
}

/// The `ggml_sort_order` spelling the four argsort kernel names carry --
/// the switch inside `ggml_metal_library_get_pipeline_argsort`
/// (ggml-metal-device.cpp:1654 @1579b0254) and its three twins.
///
/// The C repeats this switch four times, `"undefined"` initialiser and
/// all. The initialiser is dead in every copy -- the `default` aborts --
/// so it is not reproduced.
fn sortOrderName(order: ggml.impl.ggml_c.enum_ggml_sort_order) []const u8 {
    return switch (order) {
        ggml.impl.ggml_c.GGML_SORT_ORDER_ASC => "asc",
        ggml.impl.ggml_c.GGML_SORT_ORDER_DESC => "desc",
        else => ggml.impl.abort("metal: unknown sort order"),
    };
}

/// Ports `ggml_metal_library_get_pipeline_argsort`
/// (ggml-metal-device.cpp:1654 @1579b0254).
pub fn ggml_metal_library_get_pipeline_argsort(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_ARGSORT, "op->op == GGML_OP_ARGSORT");

    const order: ggml.impl.ggml_c.enum_ggml_sort_order = @intCast(op.op_params[0]);
    const order_str = sortOrderName(order);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argsort_{s}_{s}_{s}", .{ typeName(src(op, 0).type), typeName(op.type), order_str });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_argsort_merge`
/// (ggml-metal-device.cpp:1680 @1579b0254).
pub fn ggml_metal_library_get_pipeline_argsort_merge(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_ARGSORT, "op->op == GGML_OP_ARGSORT");

    const order: ggml.impl.ggml_c.enum_ggml_sort_order = @intCast(op.op_params[0]);
    const order_str = sortOrderName(order);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argsort_merge_{s}_{s}_{s}", .{ typeName(src(op, 0).type), typeName(op.type), order_str });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_fwht`
/// (ggml-metal-device.cpp:1706 @1579b0254). The kernel is named for the
/// `src[1]` type, which reads an F16 source directly.
pub fn ggml_metal_library_get_pipeline_fwht(lib: *ggml.metal.device_c.Library, n: c_int, tsrc: ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_fwht_{s}_{d}", .{ typeName(tsrc), n });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_top_k`
/// (ggml-metal-device.cpp:1722 @1579b0254).
///
/// note: reuse the argsort kernel for the bitonic top_k fallback
pub fn ggml_metal_library_get_pipeline_top_k(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TOP_K, "op->op == GGML_OP_TOP_K");

    // note: the top_k kernel is always descending order
    const order_str = sortOrderName(ggml.impl.ggml_c.GGML_SORT_ORDER_DESC);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argsort_{s}_{s}_{s}", .{ typeName(src(op, 0).type), typeName(op.type), order_str });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_top_k_radix`
/// (ggml-metal-device.cpp:1749 @1579b0254).
///
/// The radix-select top_k, `kernel_top_k_<src>_<dst>`, with no function
/// constants.
pub fn ggml_metal_library_get_pipeline_top_k_radix(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TOP_K, "op->op == GGML_OP_TOP_K");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_top_k_{s}_{s}", .{ typeName(src(op, 0).type), typeName(op.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_top_k_merge`
/// (ggml-metal-device.cpp:1766 @1579b0254).
pub fn ggml_metal_library_get_pipeline_top_k_merge(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TOP_K, "op->op == GGML_OP_TOP_K");

    const order_str = sortOrderName(ggml.impl.ggml_c.GGML_SORT_ORDER_DESC);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_argsort_merge_{s}_{s}_{s}", .{ typeName(src(op, 0).type), typeName(op.type), order_str });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_topk_moe`
/// (ggml-metal-device.cpp:1792 @1579b0254): the fused MoE routing kernel,
/// specialised on the expert count, `k`, the renormalisation and (#31615) the gating function and whether a selection bias is
/// added (DeepSeek-V4 and GLM routing).
pub fn ggml_metal_library_get_pipeline_topk_moe(lib: *ggml.metal.device_c.Library, n_expert: i32, top_k: i32, with_norm: bool, gating: i32, pbias: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_topk_moe_f32", .{});
    name.set("{s}_n_expert={d}_top_k={d}_with_norm={d}_gating={d}_pbias={d}", .{ base.str(), n_expert, top_k, @as(c_int, if (with_norm) 1 else 0), gating, @as(c_int, if (pbias) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, with_norm, ggml.metal.impl_c.FC_TOPK_MOE + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, n_expert, ggml.metal.impl_c.FC_TOPK_MOE + 1);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, top_k, ggml.metal.impl_c.FC_TOPK_MOE + 2);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, gating, ggml.metal.impl_c.FC_TOPK_MOE + 3);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, pbias, ggml.metal.impl_c.FC_TOPK_MOE + 4);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_moe_reduce`
/// (ggml-metal-device.cpp:1818 @1579b0254): the fused MoE output
/// reduction, specialised on the number of experts used.
pub fn ggml_metal_library_get_pipeline_moe_reduce(lib: *ggml.metal.device_c.Library, n_expert_used: i32) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_moe_reduce_f32", .{});
    name.set("{s}_n_expert_used={d}", .{ base.str(), n_expert_used });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, n_expert_used, ggml.metal.impl_c.FC_MOE_REDUCE + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_pad`
/// (ggml-metal-device.cpp:1838 @1579b0254).
///
/// The C leaves eight `ggml_metal_cv_set_*` calls commented out here and
/// in `_blk` below, keeping the constant indices they would use. Only the
/// live ones are ported; the indices they reserve are visible in
/// `impl_c.zig`.
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_pad(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    has_mask: bool,
    ncpsg: i32,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}", .{"flash_attn_ext_pad"});
    name.set("{s}_mask={d}_ncpsg={d}", .{ base.str(), @as(c_int, if (has_mask) 1 else 0), ncpsg });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_mask, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_PAD + 0);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ncpsg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_PAD + 25);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16`
/// (ggml-metal-device.cpp:1881 @1579b0254).
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    var base: Name = .{};
    base.set("kernel_flash_attn_ext_kv_{s}_f16", .{typeName(src(op, 1).type)});

    return getOrCompile(lib, &base, &base, null);
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_blk`
/// (ggml-metal-device.cpp:1898 @1579b0254).
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_blk(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    nqptg: i32,
    ncpsg: i32,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}", .{"flash_attn_ext_blk"});
    name.set("{s}_nqptg={d}_ncpsg={d}", .{ base.str(), nqptg, ncpsg });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nqptg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_BLK + 24);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ncpsg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_BLK + 25);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_tensor`
/// (ggml-metal-device.cpp:1941 @1579b0254).
///
/// The tensor-API flash-attention kernel -- of `fa_tensor.metal`,
/// compiled only where
/// `GGML_METAL_HAS_TENSOR` is defined: F16 or BF16 K and V
/// of one of six head-size pairs, specialised on which optional inputs are
/// present. Any other K type (a quantized one the KV-to-F16 pass converts)
/// takes the F16 kernel.
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_tensor(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    has_mask: bool,
    has_sinks: bool,
    has_bias: bool,
    has_scap: bool,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    const dk: i32 = @truncate(src(op, 1).ne[0]);
    const dv: i32 = @truncate(src(op, 2).ne[0]);

    var base: Name = .{};
    var name: Name = .{};
    const type_name: []const u8 = if (src(op, 1).type == ggml.impl.ggml_c.GGML_TYPE_BF16) "bf16" else "f16";

    base.set("kernel_flash_attn_ext_tensor_{s}_dk{d}_dv{d}", .{ type_name, dk, dv });
    name.set("{s}_mask={d}_sinks={d}_bias={d}_scap={d}", .{
        base.str(),
        @intFromBool(has_mask),
        @intFromBool(has_sinks),
        @intFromBool(has_bias),
        @intFromBool(has_scap),
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_mask, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_TENSOR + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_sinks, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_TENSOR + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_bias, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_TENSOR + 2);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_scap, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_TENSOR + 3);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext`
/// (ggml-metal-device.cpp:1978 @1579b0254).
pub fn ggml_metal_library_get_pipeline_flash_attn_ext(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    has_mask: bool,
    has_sinks: bool,
    has_bias: bool,
    has_scap: bool,
    has_kvpad: bool,
    nsg: i32,
    use_kv_f16: bool,
    ns10: i32,
    ns20: i32,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    const dk: i32 = @intCast(src(op, 1).ne[0]);
    const dv: i32 = @intCast(src(op, 2).ne[0]);

    const kv_type = if (use_kv_f16) "f16" else typeName(src(op, 1).type);

    // do bounds checks for the mask?
    const src3 = srcOpt(op, 3);
    const bc_mask = src3 != null and @rem(src3.?.ne[1], 8) != 0;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}_{s}_dk{d}_dv{d}", .{ "flash_attn_ext", kv_type, dk, dv });
    name.set("{s}_mask={d}_sinks={d}_bias={d}_scap={d}_kvpad={d}_bcm={d}_ns10={d}_ns20={d}_nsg={d}", .{
        base.str(),
        @as(c_int, if (has_mask) 1 else 0),
        @as(c_int, if (has_sinks) 1 else 0),
        @as(c_int, if (has_bias) 1 else 0),
        @as(c_int, if (has_scap) 1 else 0),
        @as(c_int, if (has_kvpad) 1 else 0),
        @as(c_int, if (bc_mask) 1 else 0),
        ns10,
        ns20,
        nsg,
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_mask, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_sinks, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_bias, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 2);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_scap, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 3);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_kvpad, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 4);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, bc_mask, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 10);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ns10, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 20);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ns20, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 21);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nsg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT + 22);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_rows`
/// (ggml-metal-device.cpp:2045 @1579b0254): the kernel that
/// gathers the K/V cache rows a `ggml_flash_attn_ext_rows` op's lists
/// reference into contiguous F16 buffers.
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    var base: Name = .{};
    base.set("kernel_flash_attn_ext_rows", .{});

    return getOrCompile(lib, &base, &base, null);
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx`
/// (ggml-metal-device.cpp:2062 @1579b0254).
///
/// Gathers each mask row's finite entries into an index list, for the
/// sparse vec kernel (`ggml_flash_attn_ext_set_n_kv_max`).
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");
    ggml.impl.assert(op.src[3] != null, "op->src[3]");

    var name: Name = .{};
    name.set("kernel_flash_attn_ext_vec_idx", .{});

    return getOrCompile(lib, &name, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_vec`
/// (ggml-metal-device.cpp:2082 @1579b0254).
///
/// The only selection function that consults the tuning table: a
/// `(nqpsg, ne)` pair equal to the baseline for this `(dk, dv)` is left
/// out of the kernel name, so the generic kernel is reused rather than a
/// specialisation compiled per shape.
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_vec(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    has_mask: bool,
    has_sinks: bool,
    has_bias: bool,
    has_scap: bool,
    has_kvpad: bool,
    has_sparse: bool,
    has_rows: bool,
    nqpsg: i32,
    ne: i32,
    nsg: i32,
    nwg: i32,
    use_kv_f16: bool,
    ns10: i32,
    ns20: i32,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    const dk: i32 = @intCast(src(op, 1).ne[0]);
    const dv: i32 = @intCast(src(op, 2).ne[0]);

    const kv_type = if (use_kv_f16) "f16" else typeName(src(op, 1).type);

    // The C's `char qne_suffix[16] = {0}`, written by `snprintf` with that
    // size -- so it truncates rather than overflows, and the truncation is
    // kept.
    var qne_buf: [64]u8 = undefined;
    var qne_suffix: []const u8 = "";
    if (!(nqpsg == 1 and ne == ggml.metal.tuning.baselineNe(dk, dv))) {
        const out = std.mem.print(&qne_buf, "_q{d}_ne{d}", .{ nqpsg, ne }) catch
            ggml.impl.abort("metal: flash_attn_ext_vec suffix does not fit");
        qne_suffix = out[0..@min(out.len, 15)];
    }

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_{s}_{s}_dk{d}_dv{d}{s}", .{ "flash_attn_ext_vec", kv_type, dk, dv, qne_suffix });
    name.set("{s}_mask={d}_sink={d}_bias={d}_scap={d}_kvpad={d}_sparse={d}_rows={d}_ns10={d}_ns20={d}_nsg={d}_nwg={d}", .{
        base.str(),
        @as(c_int, if (has_mask) 1 else 0),
        @as(c_int, if (has_sinks) 1 else 0),
        @as(c_int, if (has_bias) 1 else 0),
        @as(c_int, if (has_scap) 1 else 0),
        @as(c_int, if (has_kvpad) 1 else 0),
        @as(c_int, if (has_sparse) 1 else 0),
        @as(c_int, if (has_rows) 1 else 0),
        ns10,
        ns20,
        nsg,
        nwg,
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_mask, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_sinks, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_bias, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 2);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_scap, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 3);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_kvpad, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 4);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_sparse, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 5);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, has_rows, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 6);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ns10, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 20);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, ns20, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 21);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nsg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 22);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nwg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC + 23);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce`
/// (ggml-metal-device.cpp:2159 @1579b0254).
pub fn ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
    lib: *ggml.metal.device_c.Library,
    op: *const ggml.impl.ggml_c.ggml_tensor,
    dv: i32,
    nwg: i32,
) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_FLASH_ATTN_EXT, "op->op == GGML_OP_FLASH_ATTN_EXT");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_flash_attn_ext_vec_reduce", .{});
    name.set("{s}_dv={d}_nwg={d}", .{ base.str(), dv, nwg });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, dv, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC_REDUCE + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int32(cv, nwg, ggml.metal.impl_c.FC_FLASH_ATTN_EXT_VEC_REDUCE + 1);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// The `op` constant the four `bin` ops share -- the switch inside
/// `ggml_metal_library_get_pipeline_bin` (ggml-metal-device.cpp:2189
/// @1579b0254) and its twin in `_bin_one`.
///
/// These four are literals in the C, not named constants, and they are the
/// same switch in `_bin` and `_bin_one`.
fn binOpNum(op: ggml.impl.ggml_c.enum_ggml_op) c_int {
    return switch (op) {
        ggml.impl.ggml_c.GGML_OP_ADD => 0,
        ggml.impl.ggml_c.GGML_OP_SUB => 1,
        ggml.impl.ggml_c.GGML_OP_MUL => 2,
        ggml.impl.ggml_c.GGML_OP_DIV => 3,
        else => ggml.impl.abort("metal: no bin pipeline for this op"),
    };
}

/// Ports `ggml_metal_library_get_pipeline_bin`
/// (ggml-metal-device.cpp:2189 @1579b0254).
pub fn ggml_metal_library_get_pipeline_bin(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, n_fuse: i32) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    const op_num = binOpNum(op.op);

    const t0_str = typeName(src0.type);
    const t1_str = typeName(src1.type);
    const t_str = typeName(op.type);

    const is_c4 = (@rem(src0.ne[0], 4) == 0) and (@rem(src1.ne[0], 4) == 0);

    const is_cb = src0.ne[0] != src1.ne[0];
    const is_rb = ggml.types.ggml_is_contiguous(src0) and ggml.types.ggml_is_contiguous(src1) and
        (ggml.types.ggml_nrows(src1) == 1) and ggml.types.ggml_nelements(op) < 65536;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_bin_fuse_{s}_{s}_{s}{s}", .{ t0_str, t1_str, t_str, if (is_c4) "_4" else "" });
    name.set("{s}_op={d}_nf={d}_rb={d}_cb={d}", .{
        base.str(),
        op_num,
        n_fuse,
        @as(c_int, if (is_rb) 1 else 0),
        @as(c_int, if (is_cb) 1 else 0),
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(op_num), ggml.metal.impl_c.FC_BIN + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(n_fuse), ggml.metal.impl_c.FC_BIN + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, is_rb, ggml.metal.impl_c.FC_BIN + 2);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, is_cb, ggml.metal.impl_c.FC_BIN + 3);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.c4 = is_c4;
    res.cnt = is_rb;

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_bin_one`
/// (ggml-metal-device.cpp:2235 @1579b0254).
///
/// Note the C sets only three of the four `FC_BIN` constants here, leaving
/// `+ 3` (`is_cb`) at the kernel's own default.
pub fn ggml_metal_library_get_pipeline_bin_one(lib: *ggml.metal.device_c.Library, op: ggml.impl.ggml_c.enum_ggml_op) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const op_num = binOpNum(op);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_bin_fuse_{s}_{s}_{s}", .{ "f32", "f32", "f32" });
    name.set("{s}_op={d}_nf={d}", .{ base.str(), op_num, @as(c_int, 1) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(op_num), ggml.metal.impl_c.FC_BIN + 0);
        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, 1, ggml.metal.impl_c.FC_BIN + 1);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, false, ggml.metal.impl_c.FC_BIN + 2);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_l2_norm`
/// (ggml-metal-device.cpp:2268 @1579b0254).
pub fn ggml_metal_library_get_pipeline_l2_norm(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_L2_NORM, "op->op == GGML_OP_L2_NORM");

    const src0 = src(op, 0);
    const is_c4 = @rem(src0.ne[0], 4) == 0;

    const t0_str = typeName(src0.type);
    const t_str = typeName(op.type);

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_l2_norm_{s}_{s}{s}", .{ t0_str, t_str, if (is_c4) "_4" else "" });
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.c4 = is_c4;
    res.smem = 32 * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_group_norm`
/// (ggml-metal-device.cpp:2293 @1579b0254).
///
/// The source need only have contiguous rows; a
/// layout that is not flat in both the source and `dst` compiles the
/// `_strided` variant (`FC_GROUP_NORM + 0` false).
pub fn ggml_metal_library_get_pipeline_group_norm(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_GROUP_NORM, "op->op == GGML_OP_GROUP_NORM");
    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src(op, 0)), "ggml_is_contiguous_rows(op->src[0])");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_group_norm_f32", .{});

    const src0 = src(op, 0);

    const flat = src0.nb[1] == @as(usize, @intCast(src0.ne[0])) * src0.nb[0] and
        src0.nb[2] == src0.nb[1] * @as(usize, @intCast(src0.ne[1])) and
        op.nb[1] == @as(usize, @intCast(op.ne[0])) * op.nb[0] and
        op.nb[2] == op.nb[1] * @as(usize, @intCast(op.ne[1]));

    if (flat) {
        name.set("{s}", .{base.str()});
    } else {
        name.set("{s}_strided", .{base.str()});
    }

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, flat, ggml.metal.impl_c.FC_GROUP_NORM + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = 32 * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_norm`
/// (ggml-metal-device.cpp:2331 @1579b0254). Every norm
/// kernel is compiled with `FC_NORM + 0` (use the fused scale) false.
pub fn ggml_metal_library_get_pipeline_norm(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, n_fuse: c_int) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_NORM or op.op == ggml.impl.ggml_c.GGML_OP_RMS_NORM, "op->op is NORM or RMS_NORM");
    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src(op, 0)), "ggml_is_contiguous_rows(op->src[0])");

    const suffix: []const u8 = if (@rem(op.ne[0], 4) == 0) "_4" else "";

    var base: Name = .{};
    switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_NORM => switch (n_fuse) {
            1 => base.set("kernel_norm_f32{s}", .{suffix}),
            2 => base.set("kernel_norm_mul_f32{s}", .{suffix}),
            3 => base.set("kernel_norm_mul_add_f32{s}", .{suffix}),
            else => ggml.impl.abort("metal: no norm pipeline for this fusion count"),
        },
        ggml.impl.ggml_c.GGML_OP_RMS_NORM => switch (n_fuse) {
            1 => base.set("kernel_rms_norm_f32{s}", .{suffix}),
            2 => base.set("kernel_rms_norm_mul_f32{s}", .{suffix}),
            3 => base.set("kernel_rms_norm_mul_add_f32{s}", .{suffix}),
            else => ggml.impl.abort("metal: no rms_norm pipeline for this fusion count"),
        },
        else => ggml.impl.abort("metal: no norm pipeline for this op"),
    }

    var name: Name = .{};
    name.set("{s}", .{base.str()});

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, false, ggml.metal.impl_c.FC_NORM + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = 32 * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_norm_scale`
/// (ggml-metal-device.cpp:2379 @1579b0254).
///
/// NORM/RMS_NORM + SCALE: the norm-and-multiply kernel specialised to
/// multiply by `args.scale` instead of reading a weight. Its cache key
/// carries `_use_scale`, so it never collides with the MUL fusion's.
pub fn ggml_metal_library_get_pipeline_norm_scale(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    // the C's `assert(op->op == NORM || op->op == RMS_NORM)` compiles out

    ggml.impl.assert(ggml.types.ggml_is_contiguous_rows(src(op, 0)), "ggml_is_contiguous_rows(op->src[0])");

    const suffix: []const u8 = if (@rem(op.ne[0], 4) == 0) "_4" else "";

    var base: Name = .{};
    switch (op.op) {
        ggml.impl.ggml_c.GGML_OP_NORM => base.set("kernel_norm_mul_f32{s}", .{suffix}),
        ggml.impl.ggml_c.GGML_OP_RMS_NORM => base.set("kernel_rms_norm_mul_f32{s}", .{suffix}),
        else => ggml.impl.abort("fatal error"),
    }

    var name: Name = .{};
    name.set("{s}_use_scale", .{base.str()});

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, true, ggml.metal.impl_c.FC_NORM + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = 32 * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_rope`
/// (ggml-metal-device.cpp:2415 @1579b0254).
pub fn ggml_metal_library_get_pipeline_rope(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_ROPE or op.op == ggml.impl.ggml_c.GGML_OP_ROPE_BACK, "op->op is ROPE or ROPE_BACK");

    const is_back = op.op == ggml.impl.ggml_c.GGML_OP_ROPE_BACK;

    const src0 = src(op, 0);

    const mode = ggml.impl.getOpParamsI32(op, 2);

    const is_neox = (mode & ggml.impl.ggml_c.GGML_ROPE_TYPE_NEOX) != 0;
    const is_mrope = (mode & ggml.impl.ggml_c.GGML_ROPE_TYPE_MROPE) != 0;
    const is_imrope = mode == ggml.impl.ggml_c.GGML_ROPE_TYPE_IMROPE;
    const is_vision = mode == ggml.impl.ggml_c.GGML_ROPE_TYPE_VISION;

    var base: Name = .{};
    if (is_neox) {
        base.set("kernel_rope_neox_{s}", .{typeName(src0.type)});
    } else if ((is_mrope or is_imrope) and !is_vision) {
        // need at least 4 pos per token
        ggml.impl.assert(src(op, 1).ne[0] * 4 >= src0.ne[2], "op->src[1]->ne[0]*4 >= op->src[0]->ne[2]");
        base.set("kernel_rope_multi_{s}", .{typeName(src0.type)});
    } else if (is_vision) {
        // need at least 4 pos per token
        ggml.impl.assert(src(op, 1).ne[0] * 4 >= src0.ne[2], "op->src[1]->ne[0]*4 >= op->src[0]->ne[2]");
        base.set("kernel_rope_vision_{s}", .{typeName(src0.type)});
    } else {
        base.set("kernel_rope_norm_{s}", .{typeName(src0.type)});
    }

    var name: Name = .{};
    name.set("{s}_imrope={d}_is_back={d}", .{
        base.str(),
        @as(c_int, if (is_imrope) 1 else 0),
        @as(c_int, if (is_back) 1 else 0),
    });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, is_imrope, ggml.metal.impl_c.FC_ROPE + 0);
        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, is_back, ggml.metal.impl_c.FC_ROPE + 1);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_im2col`
/// (ggml-metal-device.cpp:2459 @1579b0254).
pub fn ggml_metal_library_get_pipeline_im2col(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_IM2COL, "op->op == GGML_OP_IM2COL");

    const src0 = src(op, 0);
    // The C's `GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne)`.
    const ne00 = src0.ne[0];
    const ne01 = src0.ne[1];

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src(op, 1)), "ggml_is_contiguous(op->src[1])");
    ggml.impl.assert(src(op, 1).type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F16 or op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type is f16 or f32");

    const is_2D = ggml.impl.getOpParamsI32(op, 6) == 1;
    const KH: i64 = if (is_2D) ne01 else 1;
    const KW: i64 = ne00;

    var base: Name = .{};
    var name: Name = .{};
    if (KH * KW <= 1024) {
        base.set("kernel_im2col_{s}", .{typeName(op.type)});
    } else {
        base.set("kernel_im2col_ext_{s}", .{typeName(op.type)});
    }
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_transpose_1d`
/// (ggml-metal-device.cpp:2490 @1579b0254).
pub fn ggml_metal_library_get_pipeline_conv_transpose_1d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_1D, "op->op == GGML_OP_CONV_TRANSPOSE_1D");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src1), "ggml_is_contiguous(op->src[1])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type is f16 or f32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_transpose_1d_{s}_{s}", .{ typeName(src0.type), typeName(src1.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_col2im_1d`
/// (ggml-metal-device.cpp:2513 @1579b0254).
pub fn ggml_metal_library_get_pipeline_col2im_1d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_COL2IM_1D, "op->op == GGML_OP_COL2IM_1D");

    const src0 = src(op, 0);
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(
        src0.type == ggml.impl.ggml_c.GGML_TYPE_F32 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_BF16,
        "op->src[0]->type is f32, f16 or bf16",
    );

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_col2im_1d_{s}", .{typeName(src0.type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_snake`
/// (ggml-metal-device.cpp:2533 @1579b0254).
pub fn ggml_metal_library_get_pipeline_snake(lib: *ggml.metal.device_c.Library, @"type": ggml.impl.ggml_c.enum_ggml_type) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(
        @"type" == ggml.impl.ggml_c.GGML_TYPE_F32 or @"type" == ggml.impl.ggml_c.GGML_TYPE_F16 or @"type" == ggml.impl.ggml_c.GGML_TYPE_BF16,
        "type is f32, f16 or bf16",
    );

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_snake_{s}", .{typeName(@"type")});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_transpose_2d`
/// (ggml-metal-device.cpp:2550 @1579b0254).
pub fn ggml_metal_library_get_pipeline_conv_transpose_2d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CONV_TRANSPOSE_2D, "op->op == GGML_OP_CONV_TRANSPOSE_2D");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(ggml.types.ggml_is_contiguous(src1), "ggml_is_contiguous(op->src[1])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type is f16 or f32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_transpose_2d_{s}_{s}", .{ typeName(src0.type), typeName(src1.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_2d`
/// (ggml-metal-device.cpp:2573 @1579b0254).
pub fn ggml_metal_library_get_pipeline_conv_2d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CONV_2D, "op->op == GGML_OP_CONV_2D");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type is f16 or f32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_2d_{s}_{s}", .{ typeName(src0.type), typeName(src1.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_2d_mm`
/// (ggml-metal-device.cpp:2595 @1579b0254): the implicit-GEMM `CONV_2D`
/// kernels. With the tensor instructions, `kernel_mul_mm`'s tiles; without,
/// a simdgroup kernel whose tile is 32 or 64 output channels by 2048/that
/// output positions.
pub fn ggml_metal_library_get_pipeline_conv_2d_mm(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};

    const has_tensor = ggml.metal.device_c.ggml_metal_device_get_props(ggml.metal.device_c.ggml_metal_library_get_device(lib)).has_tensor;

    if (has_tensor) {
        // nr0 output positions per threadgroup, nr1 output channels, same tiles as kernel_mul_mm
        base.set("kernel_conv_2d_mm_tensor_{s}_{s}", .{ typeName(src0.type), typeName(src1.type) });
        name.set("{s}", .{base.str()});

        var res = getOrCompile(lib, &base, &name, null);

        res.nr0 = ggml.metal.impl_c.SZ_SIMDGROUP * ggml.metal.impl_c.N_MM_BLOCK_Y * ggml.metal.impl_c.N_MM_SIMD_GROUP_Y;
        res.nr1 = ggml.metal.impl_c.SZ_SIMDGROUP * ggml.metal.impl_c.N_MM_BLOCK_X * ggml.metal.impl_c.N_MM_SIMD_GROUP_X;
        res.nsg = ggml.metal.impl_c.N_MM_SIMD_GROUP_X * ggml.metal.impl_c.N_MM_SIMD_GROUP_Y;
        res.smem = @as(usize, @intCast(res.nr0 * ggml.metal.impl_c.N_MM_NK_TOTAL)) * @sizeOf(ggml.impl.ggml_c.ggml_fp16_t);

        return res;
    }

    const nr0: c_int = if (src0.ne[3] <= 32) 32 else 64;
    const nr1: c_int = @divTrunc(2048, nr0);

    base.set("kernel_conv_2d_mm_{s}_{s}_{d}x{d}", .{ typeName(src0.type), typeName(src1.type), nr0, nr1 });
    name.set("{s}", .{base.str()});

    var res = getOrCompile(lib, &base, &name, null);

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = ggml.metal.impl_c.N_SG_CONV_2D;

    res.smem = @as(usize, @intCast(nr0 * nr1)) * @sizeOf(f32);

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_conv_2d_mm_reduce`
/// (ggml-metal-device.cpp:2646 @1579b0254): the kernel that sums the
/// partial results of a `CONV_2D` whose reduction was split.
pub fn ggml_metal_library_get_pipeline_conv_2d_mm_reduce(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    _ = op;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_2d_mm_reduce", .{});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_2d_dw`
/// (ggml-metal-device.cpp:2660 @1579b0254).
pub fn ggml_metal_library_get_pipeline_conv_2d_dw(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor, tiled: bool) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CONV_2D_DW, "op->op == GGML_OP_CONV_2D_DW");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type is f16 or f32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_2d_dw{s}_{s}_{s}", .{
        if (tiled) "_tiled" else "",
        typeName(src0.type),
        typeName(src1.type),
    });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_conv_3d`
/// (ggml-metal-device.cpp:2683 @1579b0254).
pub fn ggml_metal_library_get_pipeline_conv_3d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_CONV_3D, "op->op == GGML_OP_CONV_3D");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    ggml.impl.assert(ggml.types.ggml_is_contiguous(src0), "ggml_is_contiguous(op->src[0])");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_F16 or src0.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[0]->type is f16 or f32");
    ggml.impl.assert(src1.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->src[1]->type == GGML_TYPE_F32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_F32, "op->type == GGML_TYPE_F32");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_conv_3d_{s}_{s}", .{ typeName(src0.type), typeName(src1.type) });
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_upscale`
/// (ggml-metal-device.cpp:2705 @1579b0254).
pub fn ggml_metal_library_get_pipeline_upscale(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_UPSCALE, "op->op == GGML_OP_UPSCALE");

    const src0 = src(op, 0);

    const mode_flags = ggml.impl.getOpParamsI32(op, 0);
    const mode: ggml.impl.ggml_c.enum_ggml_scale_mode = @intCast(mode_flags & 0xFF);

    const antialias = (mode_flags & ggml.impl.ggml_c.GGML_SCALE_FLAG_ANTIALIAS) != 0;

    var base: Name = .{};
    if (mode == ggml.impl.ggml_c.GGML_SCALE_MODE_BILINEAR) {
        base.set("kernel_upscale_bilinear_{s}", .{typeName(src0.type)});
    } else if (mode == ggml.impl.ggml_c.GGML_SCALE_MODE_BICUBIC) {
        base.set("kernel_upscale_bicubic_{s}", .{typeName(src0.type)});
    } else {
        base.set("kernel_upscale_nearest_{s}", .{typeName(src0.type)});
    }

    var name: Name = .{};
    name.set("{s}_aa={d}", .{ base.str(), @as(c_int, if (antialias) 1 else 0) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, antialias, ggml.metal.impl_c.FC_UPSCALE + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_roll`
/// (ggml-metal-device.cpp:2739 @1579b0254).
pub fn ggml_metal_library_get_pipeline_roll(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_ROLL, "op->op == GGML_OP_ROLL");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_roll_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_pad`
/// (ggml-metal-device.cpp:2756 @1579b0254).
///
/// There is no `_4` variant (`res.c4` is never set); circular padding,
/// op_params slot 8, is a function constant in the cache key. This is the
/// common shape.
pub fn ggml_metal_library_get_pipeline_pad(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_PAD, "op->op == GGML_OP_PAD");

    const circular = ggml.impl.getOpParamsI32(op, 8) != 0;

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_pad_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}_circular={d}", .{ base.str(), @intFromBool(circular) });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_bool(cv, circular, ggml.metal.impl_c.FC_PAD + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    return res;
}

/// Ports `ggml_metal_library_get_pipeline_pad_reflect_1d`
/// (ggml-metal-device.cpp:2781 @1579b0254).
pub fn ggml_metal_library_get_pipeline_pad_reflect_1d(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_PAD_REFLECT_1D, "op->op == GGML_OP_PAD_REFLECT_1D");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_pad_reflect_1d_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_arange`
/// (ggml-metal-device.cpp:2798 @1579b0254).
pub fn ggml_metal_library_get_pipeline_arange(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_ARANGE, "op->op == GGML_OP_ARANGE");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_arange_{s}", .{typeName(op.type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_timestep_embedding`
/// (ggml-metal-device.cpp:2815 @1579b0254).
pub fn ggml_metal_library_get_pipeline_timestep_embedding(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_TIMESTEP_EMBEDDING, "op->op == GGML_OP_TIMESTEP_EMBEDDING");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_timestep_embedding_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_opt_step_adamw`
/// (ggml-metal-device.cpp:2832 @1579b0254).
pub fn ggml_metal_library_get_pipeline_opt_step_adamw(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_OPT_STEP_ADAMW, "op->op == GGML_OP_OPT_STEP_ADAMW");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_opt_step_adamw_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_opt_step_sgd`
/// (ggml-metal-device.cpp:2849 @1579b0254).
pub fn ggml_metal_library_get_pipeline_opt_step_sgd(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_OPT_STEP_SGD, "op->op == GGML_OP_OPT_STEP_SGD");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_opt_step_sgd_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_silu_back`
/// (ggml-metal-device.cpp:2866 @1579b0254).
pub fn ggml_metal_library_get_pipeline_silu_back(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_SILU_BACK, "op->op == GGML_OP_SILU_BACK");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_silu_back_{s}", .{typeName(src(op, 0).type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_memset`
/// (ggml-metal-device.cpp:2883 @1579b0254).
pub fn ggml_metal_library_get_pipeline_memset(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_I64, "op->type == GGML_TYPE_I64");

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_memset_{s}", .{typeName(op.type)});
    name.set("{s}", .{base.str()});

    return getOrCompile(lib, &base, &name, null);
}

/// Ports `ggml_metal_library_get_pipeline_count_equal`
/// (ggml-metal-device.cpp:2900 @1579b0254).
pub fn ggml_metal_library_get_pipeline_count_equal(lib: *ggml.metal.device_c.Library, op: *const ggml.impl.ggml_c.ggml_tensor) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    ggml.impl.assert(op.op == ggml.impl.ggml_c.GGML_OP_COUNT_EQUAL, "op->op == GGML_OP_COUNT_EQUAL");

    const src0 = src(op, 0);
    const src1 = src(op, 1);

    // The C's `GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne)`.
    const ne00 = src0.ne[0];

    ggml.impl.assert(src0.type == src1.type, "op->src[0]->type == op->src[1]->type");
    ggml.impl.assert(src0.type == ggml.impl.ggml_c.GGML_TYPE_I32, "op->src[0]->type == GGML_TYPE_I32");
    ggml.impl.assert(op.type == ggml.impl.ggml_c.GGML_TYPE_I64, "op->type == GGML_TYPE_I64");

    // note: the kernel only supports i32 output due to metal atomic add only supporting atomic_int
    ggml.impl.assert(ggml.types.ggml_nelements(src0) < (@as(i64, 1) << 31), "ggml_nelements(op->src[0]) < (1LL << 31)");

    var nsg: c_int = 1;
    while (32 * nsg < ne00 and nsg < 32) {
        nsg *= 2;
    }

    var base: Name = .{};
    var name: Name = .{};
    base.set("kernel_count_equal_{s}", .{typeName(src0.type)});
    name.set("{s}_nsg={d}", .{ base.str(), nsg });

    var res = ggml.metal.device_c.ggml_metal_library_get_pipeline(lib, name.z());
    if (res.pipeline == null) {
        const cv = ggml.metal.device_c.ggml_metal_cv_init().?;
        defer ggml.metal.device_c.ggml_metal_cv_free(cv);

        ggml.metal.device_c.ggml_metal_cv_set_int16(cv, @intCast(nsg), ggml.metal.impl_c.FC_COUNT_EQUAL + 0);

        res = ggml.metal.device_c.ggml_metal_library_compile_pipeline(lib, base.z(), name.z(), cv);
    }

    res.smem = 32 * @sizeOf(i32);
    res.nsg = nsg;

    return res;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the pipeline cache copies its keys" {
    // The caller's `name` is a stack buffer in every call site, so a cache
    // that borrowed the key would read freed memory on the next lookup.
    //
    // The handles are real, from the `.m`'s own `pipeline_init`, because
    // `ggml_metal_pipelines_free` frees every value it holds -- as the C
    // does. Fake pointers crashed here the moment this file joined the
    // build and was linked against the `.m` for real.
    const ppls = ggml_metal_pipelines_init().?;
    defer ggml_metal_pipelines_free(ppls);

    const fake = ggml.metal.device_c.ggml_metal_pipeline_init().?;
    {
        var scratch: [32]u8 = undefined;
        const key = try std.mem.printSentinel(&scratch, "kernel_{s}", .{"abc"}, 0);
        ggml_metal_pipelines_add(ppls, key, fake);
        @memset(&scratch, 0xaa); // the caller's buffer goes away
    }
    try std.testing.expectEqual(fake, ggml_metal_pipelines_get(ppls, "kernel_abc").?);
    try std.testing.expectEqual(@as(?*ggml.metal.device_c.Pipeline, null), ggml_metal_pipelines_get(ppls, "kernel_xyz"));
}

test "adding the same name twice replaces rather than duplicating" {
    const ppls = ggml_metal_pipelines_init().?;
    defer ggml_metal_pipelines_free(ppls);

    const a = ggml.metal.device_c.ggml_metal_pipeline_init().?;
    const b = ggml.metal.device_c.ggml_metal_pipeline_init().?;
    ggml_metal_pipelines_add(ppls, "k", a);
    ggml_metal_pipelines_add(ppls, "k", b);
    // `add` replaces without freeing, as the C does, so `a` is now
    // unreachable from the cache and this test frees it by hand.
    ggml.metal.device_c.ggml_metal_pipeline_free(a);
    try std.testing.expectEqual(b, ggml_metal_pipelines_get(ppls, "k").?);

    const self: *Pipelines = @ptrCast(@alignCast(ppls));
    try std.testing.expectEqual(@as(u32, 1), self.data.count());
}

test "a name longer than the C's 256 aborts rather than truncating" {
    // Not runnable -- `Name.set` aborts -- so what is checked is that the
    // buffer is the C's size, since that is what the bound depends on.
    var n: Name = .{};
    n.set("kernel_{s}", .{"cpy_f32_f16"});
    try std.testing.expectEqualStrings("kernel_cpy_f32_f16", n.str());
    try std.testing.expectEqual(@as(u8, 0), n.buf[n.len]);
    try std.testing.expectEqual(@as(usize, 256), n.buf.len);
}
