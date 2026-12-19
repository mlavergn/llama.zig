//! The Metal objects behind the host layer: function constants, pipelines,
//! the kernel libraries, compute encoders, the device, residency sets,
//! events, the op predicate and device buffers.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-metal/ggml-metal-device.m` at v1.1.1
//! (`1579b0254`), Objective-C under manual reference counting, over the
//! Objective-C runtime (`stdlib.objc`): each message send is the selector
//! the C sends, each `retain`/`release` the C's.
//!
//! The build defines `GGML_METAL_EMBED_LIBRARY`, so `ggml_metal_library_init`
//! is its embedded arm: the kernel sources are the `ggml_metallib_<name>_*`
//! symbols `build/metal_embed.zig` assembles. The other arm's helpers
//! (`ggml_metal_library_flatten_*`, `ggml_metal_find_metallib`,
//! `ggml_metal_device_disable_tensor`, `GGMLMetalClass`) are not compiled
//! and not ported.
//!
//! Blocks: the two thread pools (`dispatch_group_async`) take
//! `dispatch_group_async_f` with a context, as the block would capture it;
//! the completion handler of `ggml_metal_buffer_set_tensor` is a block
//! literal built to the Block ABI, retaining its semaphore as clang's copy
//! helper does.
//!
//! The handles of `ggml-metal-device.h` stay opaque to the rest of the
//! port (`device_c.zig`); this file casts them to its own structs.

const std = @import("std");
const builtin = @import("builtin");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// Metal's enumerations, as the SDK defines them (Metal.framework,
/// `MTLArgument.h`, `MTLResource.h`, `MTLCommandBuffer.h`,
/// `MTLComputeCommandEncoder.h`, `MTLDevice.h`, `MTLCaptureManager.h`,
/// `MTLLibrary.h`).
pub const mtl = struct {
    pub const DataTypeShort: usize = 37;
    pub const DataTypeInt: usize = 29;
    pub const DataTypeBool: usize = 53;
    pub const ResourceStorageModeShared: usize = 0 << 4;
    pub const ResourceStorageModePrivate: usize = 2 << 4;
    pub const DispatchTypeConcurrent: usize = 1;
    pub const BarrierScopeBuffers: usize = 1;
    pub const CommandBufferStatusNotEnqueued: usize = 0;
    pub const CommandBufferStatusCompleted: usize = 4;
    pub const CommandBufferStatusError: usize = 5;
    pub const GPUFamilyApple1: isize = 1001;
    pub const GPUFamilyApple6: isize = 1006;
    pub const GPUFamilyApple7: isize = 1007;
    pub const GPUFamilyCommon1: isize = 3001;
    pub const CaptureDestinationGPUTraceDocument: isize = 2;
    pub const DeviceLocationExternal: usize = 2;

    /// `MTLSize`, passed by value.
    pub const Size = extern struct {
        width: usize,
        height: usize,
        depth: usize,
    };

    pub extern "c" fn MTLCreateSystemDefaultDevice() stdlib.objc.Id;
    pub extern "c" fn MTLCopyAllDevices() stdlib.objc.Id;
};

/// Ports `MTLGPUFamilyMetal3_GGML`, `MTLGPUFamilyMetal4_GGML`,
/// `MTLGPUFamilyApple10_GGML`, `MTLLanguageVersion4_0_GGML`
/// (ggml-metal-device.m:28, 29, 32, 35 @1579b0254).
const MTLGPUFamilyMetal3_GGML: isize = 5001;
const MTLGPUFamilyMetal4_GGML: isize = 5002;
const MTLGPUFamilyApple10_GGML: isize = 1010;
const MTLLanguageVersion4_0_GGML: usize = 4 << 16;

/// `GGML_METAL_HAS_RESIDENCY_SETS` (ggml-metal-device.m:24 @1579b0254):
/// every target but x86_64 macOS, as the SDKs the port builds with are past
/// each threshold. Its `@available` checks hold on every OS the port
/// supports (26.0 and later).
const has_residency_sets = !(builtin.os.tag == .macos and builtin.cpu.arch == .x86_64);

/// `TARGET_OS_OSX || (TARGET_OS_IOS && __clang_major__ >= 15)`: macOS, and
/// iOS with its simulator; not tvOS or visionOS.
const osx_or_ios = builtin.os.tag == .macos or builtin.os.tag == .ios;

// -----------------------------------------------------------------------------
// MTLFunctionConstantValues wrapper

/// Ports `struct ggml_metal_cv` (ggml-metal-device.m:49 @1579b0254).
const Cv = struct {
    obj: stdlib.objc.Id,
};

fn cvOf(cv: *ggml.metal.device_c.Cv) *Cv {
    return @ptrCast(@alignCast(cv));
}

/// Ports `ggml_metal_cv_init` (ggml-metal-device.m:53 @1579b0254).
pub fn ggml_metal_cv_init() callconv(.c) ?*ggml.metal.device_c.Cv {
    const res = std.heap.c_allocator.create(Cv) catch return null;
    res.obj = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLFunctionConstantValues"), "alloc", .{}), "init", .{});
    return @ptrCast(res);
}

/// Ports `ggml_metal_cv_free` (ggml-metal-device.m:61 @1579b0254).
pub fn ggml_metal_cv_free(cv: *ggml.metal.device_c.Cv) callconv(.c) void {
    stdlib.objc.release(cvOf(cv).obj);
    std.heap.c_allocator.destroy(cvOf(cv));
}

/// Ports `ggml_metal_cv_set_int16` (ggml-metal-device.m:66 @1579b0254).
pub fn ggml_metal_cv_set_int16(cv: *ggml.metal.device_c.Cv, value: i16, idx: i32) callconv(.c) void {
    var v = value;
    stdlib.objc.msgSend(void, cvOf(cv).obj, "setConstantValue:type:atIndex:", .{ @as(?*const anyopaque, &v), mtl.DataTypeShort, toNSUInteger(idx) });
}

/// Ports `ggml_metal_cv_set_int32` (ggml-metal-device.m:70 @1579b0254).
pub fn ggml_metal_cv_set_int32(cv: *ggml.metal.device_c.Cv, value: i32, idx: i32) callconv(.c) void {
    var v = value;
    stdlib.objc.msgSend(void, cvOf(cv).obj, "setConstantValue:type:atIndex:", .{ @as(?*const anyopaque, &v), mtl.DataTypeInt, toNSUInteger(idx) });
}

/// Ports `ggml_metal_cv_set_bool` (ggml-metal-device.m:74 @1579b0254).
pub fn ggml_metal_cv_set_bool(cv: *ggml.metal.device_c.Cv, value: bool, idx: i32) callconv(.c) void {
    var v = value;
    stdlib.objc.msgSend(void, cvOf(cv).obj, "setConstantValue:type:atIndex:", .{ @as(?*const anyopaque, &v), mtl.DataTypeBool, toNSUInteger(idx) });
}

/// An `int` where the C passes it as an `NSUInteger`: converted as C
/// converts, modulo 2^64.
fn toNSUInteger(v: anytype) usize {
    return @bitCast(@as(isize, v));
}

// -----------------------------------------------------------------------------
// MTLComputePipelineState wrapper

/// Ports `struct ggml_metal_pipeline` (ggml-metal-device.m:82 @1579b0254).
const Pipeline = struct {
    obj: stdlib.objc.Id,
};

fn pipelineOf(p: *ggml.metal.device_c.Pipeline) *Pipeline {
    return @ptrCast(@alignCast(p));
}

/// Ports `ggml_metal_pipeline_init` (ggml-metal-device.m:86 @1579b0254).
pub fn ggml_metal_pipeline_init() callconv(.c) ?*ggml.metal.device_c.Pipeline {
    const res = std.heap.c_allocator.create(Pipeline) catch return null;
    res.* = .{ .obj = null };
    return @ptrCast(res);
}

/// Ports `ggml_metal_pipeline_free` (ggml-metal-device.m:96 @1579b0254).
pub fn ggml_metal_pipeline_free(pipeline: *ggml.metal.device_c.Pipeline) callconv(.c) void {
    stdlib.objc.release(pipelineOf(pipeline).obj);
    std.heap.c_allocator.destroy(pipelineOf(pipeline));
}

/// Ports `ggml_metal_pipeline_max_theads_per_threadgroup`
/// (ggml-metal-device.m:102 @1579b0254).
pub fn ggml_metal_pipeline_max_theads_per_threadgroup(pipeline: ggml.metal.device_c.PipelineWithParams) callconv(.c) c_int {
    const n = stdlib.objc.msgSend(usize, pipelineOf(pipeline.pipeline.?).obj, "maxTotalThreadsPerThreadgroup", .{});
    return @truncate(@as(isize, @bitCast(n)));
}

// -----------------------------------------------------------------------------
// MTLLibrary collection (one library per op-source, compiled separately)

/// Ports `GGML_METAL_LIBS` and `k_lib_names` (ggml-metal-device.m:115, 161
/// @1579b0254): each kind's `kernels/<name>.metal` and embed-symbol stem,
/// in the enum's order.
const lib_names = [_][:0]const u8{
    "fa_aux",      "fa_f16",        "fa_f32",      "fa_q4_0",     "fa_q4_1",    "fa_q5_0",
    "fa_q5_1",     "fa_q8_0",       "fa_tensor",   "fa_vec_f16",  "fa_vec_f32", "fa_vec_q4_0",
    "fa_vec_q4_1", "fa_vec_q5_0",   "fa_vec_q5_1", "fa_vec_q8_0", "mul_mv",     "mul_mv_mma",
    "mul_mm",      "mul_mm_tensor", "quantize",    "softmax",     "norm",       "unary",
    "binbcast",    "reduce",        "tri",         "ssm",         "wkv",        "gated_delta_net",
    "solve_tri",   "rope",          "conv",        "upscale",     "argsort",    "pool",
    "misc",
};

/// `GGML_METAL_LIB_COUNT`.
const lib_count = lib_names.len;

/// `GGML_METAL_LIB_<NAME>`: the kind of `name`.
fn libKind(comptime name: []const u8) usize {
    inline for (lib_names, 0..) |n, i| if (comptime std.mem.eql(u8, n, name)) return i;
    @compileError("no metal library " ++ name);
}

/// Ports `struct ggml_metal_library` (ggml-metal-device.m:167 @1579b0254).
const Library = struct {
    /// Per-kind compiled libraries; in single-library mode the whole
    /// library is at `objs[0]` and the rest are nil.
    objs: [lib_count]stdlib.objc.Id = @splat(null),
    single_library: bool = false,

    /// Kernel function name -> `objs` index (`NSMutableDictionary`), from
    /// each library's `functionNames`; nil in single-library mode.
    fn_to_lib: stdlib.objc.Id = null,

    /// Kernels from a second metallib, resolved first. Only the non-embedded
    /// arm sets it; nil here.
    override_fns: stdlib.objc.Id = null,

    dev: *ggml.metal.device_c.Device,
    pipelines: ?*ggml.metal.device_c.Pipelines,

    lock: stdlib.objc.Id,
};

fn libraryOf(lib: *ggml.metal.device_c.Library) *Library {
    return @ptrCast(@alignCast(lib));
}

/// Ports `ggml_metal_library_build_index` (ggml-metal-device.m:192 @1579b0254).
fn buildIndex(lib: *Library) void {
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);
    const index = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSMutableDictionary"), "alloc", .{}), "init", .{});
    for (0..lib_count) |kind| {
        const names = stdlib.objc.msgSend(stdlib.objc.Id, lib.objs[kind], "functionNames", .{});
        const n = stdlib.objc.msgSend(usize, names, "count", .{});
        for (0..n) |i| {
            const fname = stdlib.objc.msgSend(stdlib.objc.Id, names, "objectAtIndex:", .{i});
            const num = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSNumber"), "numberWithInt:", .{@as(c_int, @intCast(kind))});
            stdlib.objc.msgSend(void, index, "setObject:forKeyedSubscript:", .{ num, fname });
        }
    }
    lib.fn_to_lib = index;
}

/// Ports `ggml_metal_compile_options_set_lang` (ggml-metal-device.m:208
/// @1579b0254): the tensor API headers need Metal language 4.0.
fn compileOptionsSetLang(options: stdlib.objc.Id, has_tensor: bool) void {
    if (!has_tensor) return;
    stdlib.objc.msgSend(void, options, "setLanguageVersion:", .{MTLLanguageVersion4_0_GGML});
}

/// The per-kind source `ggml_metal_library_compile_all` compiles: a retained
/// `NSString` it releases, or nil with `err` set.
const SourceForKind = *const fn (kind: c_int, err: *stdlib.objc.Id) stdlib.objc.Id;

/// What every worker of `ggml_metal_library_compile_all` shares: the
/// variables its block captures.
const CompileAll = struct {
    res: *Library,
    device: stdlib.objc.Id,
    prep: stdlib.objc.Id,
    source_for_kind: SourceForKind,
    t_per_lib: [lib_count]i64 = @splat(0),
    err_per_lib: [lib_count]stdlib.objc.Id = @splat(null),
    any_failure: std.atomic.Value(bool) = .init(false),
};

/// One worker's context: the shared state and its kind.
const CompileJob = struct {
    all: *CompileAll,
    kind: usize,
};

/// The block `ggml_metal_library_compile_all` hands `dispatch_group_async`
/// (ggml-metal-device.m:337 @1579b0254): compiles one kind's library.
fn compileKind(context: ?*anyopaque) callconv(.c) void {
    const job: *CompileJob = @ptrCast(@alignCast(context.?));
    const all = job.all;
    const kind = job.kind;

    const t0 = ggml.runtime.ggml_time_us();

    var err: stdlib.objc.Id = null;

    const src = all.source_for_kind(@intCast(kind), &err);
    if (src == null) {
        all.err_per_lib[kind] = stdlib.objc.retain(err);
        all.any_failure.store(true, .seq_cst);
        return;
    }

    var lib: stdlib.objc.Id = null;

    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);

        const options = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLCompileOptions"), "new", .{});
        stdlib.objc.msgSend(void, options, "setPreprocessorMacros:", .{all.prep});
        compileOptionsSetLang(options, ggml_metal_device_get_props(all.res.dev).has_tensor);

        lib = stdlib.objc.msgSend(stdlib.objc.Id, all.device, "newLibraryWithSource:options:error:", .{ src, options, &err });

        stdlib.objc.release(options);

        // retain the error before the autorelease pool drains it
        if (lib == null) {
            all.err_per_lib[kind] = stdlib.objc.retain(err);
        }
    }

    stdlib.objc.release(src);

    all.t_per_lib[kind] = ggml.runtime.ggml_time_us() - t0;

    if (lib == null) {
        all.any_failure.store(true, .seq_cst);
        return;
    }

    all.res.objs[kind] = lib;
}

/// Ports `ggml_metal_library_compile_all` (ggml-metal-device.m:321
/// @1579b0254): compiles every kind's library in parallel, then builds the
/// routing index.
///
/// Return: whether all compiled; each failure is logged.
fn compileAll(res: *Library, device: stdlib.objc.Id, prep: stdlib.objc.Id, source_for_kind: SourceForKind, origin: [*:0]const u8) bool {
    const t_start = ggml.runtime.ggml_time_us();

    var all: CompileAll = .{ .res = res, .device = device, .prep = prep, .source_for_kind = source_for_kind };
    var jobs: [lib_count]CompileJob = undefined;

    const group = stdlib.libc.dispatch_group_create().?;
    const queue = stdlib.libc.dispatch_get_global_queue(stdlib.libc.QOS_CLASS_USER_INITIATED, 0);

    for (0..lib_count) |kind| {
        jobs[kind] = .{ .all = &all, .kind = kind };
        stdlib.libc.dispatch_group_async_f(group, queue, &jobs[kind], compileKind);
    }
    _ = stdlib.libc.dispatch_group_wait(group, stdlib.libc.DISPATCH_TIME_FOREVER);
    stdlib.libc.dispatch_release(group);

    const ok = !all.any_failure.load(.seq_cst);

    if (ok) {
        const t_total = ggml.runtime.ggml_time_us() - t_start;
        var t_max: i64 = 0;
        for (0..lib_count) |kind| {
            ggml.impl.logDebug("%s: compiled '%s' library in %.3f sec\n", .{ "ggml_metal_library_compile_all", lib_names[kind].ptr, @as(f64, @floatFromInt(all.t_per_lib[kind])) / 1e6 });
            if (all.t_per_lib[kind] > t_max) t_max = all.t_per_lib[kind];
        }
        ggml.impl.logInfo("%s: loaded %d libraries from %s in %.3f sec (max single = %.3f sec)\n", .{ "ggml_metal_library_compile_all", @as(c_int, lib_count), origin, @as(f64, @floatFromInt(t_total)) / 1e6, @as(f64, @floatFromInt(t_max)) / 1e6 });

        buildIndex(res);
    } else {
        for (0..lib_count) |kind| {
            if (all.err_per_lib[kind] != null) {
                ggml.impl.logError("%s: failed to build '%s' library: %s\n", .{ "ggml_metal_library_compile_all", lib_names[kind].ptr, stdlib.objc.describe(all.err_per_lib[kind]) });
                stdlib.objc.release(all.err_per_lib[kind]);
            }
        }
    }

    return ok;
}

/// The block the embedded arm hands `ggml_metal_library_compile_all`
/// (ggml-metal-device.m:491 @1579b0254): a kind's source, the
/// `ggml_metallib_<name>_start` .. `_end` bytes.
fn embeddedSource(kind: c_int, err: *stdlib.objc.Id) stdlib.objc.Id {
    _ = err;
    inline for (lib_names, 0..) |name, i| {
        if (i == kind) {
            const start = @extern([*]const u8, .{ .name = "ggml_metallib_" ++ name ++ "_start" });
            const end = @extern([*]const u8, .{ .name = "ggml_metallib_" ++ name ++ "_end" });
            return stdlib.objc.stringFromBytes(start[0 .. @intFromPtr(end) - @intFromPtr(start)]);
        }
    }
    unreachable;
}

/// Ports `ggml_metal_library_init` (ggml-metal-device.m:452 @1579b0254), its
/// `GGML_METAL_EMBED_LIBRARY` arm.
pub fn ggml_metal_library_init(dev: *ggml.metal.device_c.Device) callconv(.c) ?*ggml.metal.device_c.Library {
    const device = ggml_metal_device_get_obj(dev);

    const res = std.heap.c_allocator.create(Library) catch return null;
    res.* = .{
        .dev = dev,
        .pipelines = ggml.metal.library.ggml_metal_pipelines_init(),
        .lock = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSLock"), "new", .{}),
    };

    // shared MTLCompileOptions preprocessor macros (matches the build-time defines)
    const prep = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSMutableDictionary"), "dictionary", .{});
    if (ggml_metal_device_get_props(dev).has_bfloat) {
        setMacro(prep, "GGML_METAL_HAS_BF16");
    }
    if (ggml_metal_device_get_props(dev).has_tensor) {
        setMacro(prep, "GGML_METAL_HAS_TENSOR");
    }
    setMacro(prep, "GGML_METAL_EMBED_LIBRARY");

    ggml.impl.logInfo("%s: using embedded metal library\n", .{"ggml_metal_library_init"});

    const ok = compileAll(res, device, prep, embeddedSource, "embedded data");

    if (!ok) {
        ggml_metal_library_free(@ptrCast(res));
        return null;
    }

    return @ptrCast(res);
}

/// `[prep setObject:@"1" forKey:@"<name>"]`.
fn setMacro(prep: stdlib.objc.Id, comptime name: [:0]const u8) void {
    stdlib.objc.msgSend(void, prep, "setObject:forKey:", .{ stdlib.objc.stringWithUTF8String("1"), stdlib.objc.stringWithUTF8String(name) });
}

/// Ports `ggml_metal_library_init_from_source` (ggml-metal-device.m:608
/// @1579b0254).
pub fn ggml_metal_library_init_from_source(dev: *ggml.metal.device_c.Device, source: ?[*:0]const u8, verbose: bool) callconv(.c) ?*ggml.metal.device_c.Library {
    if (source == null) {
        ggml.impl.logError("%s: source is NULL\n", .{"ggml_metal_library_init_from_source"});
        return null;
    }

    const device = ggml_metal_device_get_obj(dev);
    var library: stdlib.objc.Id = null;
    var err: stdlib.objc.Id = null;

    const t_start = ggml.runtime.ggml_time_us();

    const src = stdlib.objc.stringFromBytes(std.mem.span(source.?));
    if (src == null) {
        ggml.impl.logError("%s: failed to create NSString from source\n", .{"ggml_metal_library_init_from_source"});
        return null;
    }

    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);

        const prep = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSMutableDictionary"), "dictionary", .{});

        const options = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLCompileOptions"), "new", .{});
        stdlib.objc.msgSend(void, options, "setPreprocessorMacros:", .{prep});
        compileOptionsSetLang(options, ggml_metal_device_get_props(dev).has_tensor);

        library = stdlib.objc.msgSend(stdlib.objc.Id, device, "newLibraryWithSource:options:error:", .{ src, options, &err });
        if (err != null) {
            if (verbose) {
                ggml.impl.logError("%s: error compiling source: %s\n", .{ "ggml_metal_library_init_from_source", stdlib.objc.describe(err) });
            } else {
                ggml.impl.logError("%s: error compiling source\n", .{"ggml_metal_library_init_from_source"});
            }
            library = null;
        }

        stdlib.objc.release(options);
    }

    stdlib.objc.release(src);

    if (library == null) {
        if (verbose) {
            ggml.impl.logError("%s: failed to create Metal library from source\n", .{"ggml_metal_library_init_from_source"});
        }

        return null;
    }

    if (verbose) {
        ggml.impl.logInfo("%s: compiled in %.3f sec\n", .{ "ggml_metal_library_init_from_source", @as(f64, @floatFromInt(ggml.runtime.ggml_time_us() - t_start)) / 1e6 });
    }

    const res = std.heap.c_allocator.create(Library) catch {
        ggml.impl.logError("%s: calloc failed\n", .{"ggml_metal_library_init_from_source"});
        return null;
    };

    res.* = .{
        .single_library = true,
        .dev = dev,
        .pipelines = ggml.metal.library.ggml_metal_pipelines_init(),
        .lock = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSLock"), "new", .{}),
    };
    res.objs[0] = library;

    return @ptrCast(res);
}

/// Ports `ggml_metal_library_free` (ggml-metal-device.m:677 @1579b0254).
pub fn ggml_metal_library_free(lib_opt: ?*ggml.metal.device_c.Library) callconv(.c) void {
    const lib = libraryOf(lib_opt orelse return);

    for (0..lib_count) |kind| {
        if (lib.objs[kind] != null) {
            stdlib.objc.release(lib.objs[kind]);
        }
    }

    if (lib.fn_to_lib != null) {
        stdlib.objc.release(lib.fn_to_lib);
    }

    if (lib.override_fns != null) {
        stdlib.objc.release(lib.override_fns);
    }

    ggml.metal.library.ggml_metal_pipelines_free(lib.pipelines);

    stdlib.objc.release(lib.lock);

    std.heap.c_allocator.destroy(lib);
}

/// Ports `ggml_metal_library_get_device` (ggml-metal-device.m:703 @1579b0254).
pub fn ggml_metal_library_get_device(lib: *ggml.metal.device_c.Library) callconv(.c) *ggml.metal.device_c.Device {
    return libraryOf(lib).dev;
}

/// A `ggml_metal_pipeline_with_params` with no pipeline and every
/// parameter zero.
const no_pipeline: ggml.metal.device_c.PipelineWithParams = .{
    .pipeline = null,
    .nsg = 0,
    .nr0 = 0,
    .nr1 = 0,
    .smem = 0,
    .c4 = false,
    .cnt = false,
};

/// Ports `ggml_metal_library_get_pipeline` (ggml-metal-device.m:707
/// @1579b0254).
pub fn ggml_metal_library_get_pipeline(lib_h: *ggml.metal.device_c.Library, name: [*:0]const u8) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const lib = libraryOf(lib_h);
    stdlib.objc.msgSend(void, lib.lock, "lock", .{});

    var res = no_pipeline;

    res.pipeline = ggml.metal.library.ggml_metal_pipelines_get(lib.pipelines.?, name);

    stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

    return res;
}

/// Ports `ggml_metal_library_compile_pipeline` (ggml-metal-device.m:727
/// @1579b0254).
pub fn ggml_metal_library_compile_pipeline(lib_h: *ggml.metal.device_c.Library, base: [*:0]const u8, name: [*:0]const u8, cv: ?*ggml.metal.device_c.Cv) callconv(.c) ggml.metal.device_c.PipelineWithParams {
    const lib = libraryOf(lib_h);
    var res = no_pipeline;

    stdlib.objc.msgSend(void, lib.lock, "lock", .{});

    res.pipeline = ggml.metal.library.ggml_metal_pipelines_get(lib.pipelines.?, name);
    if (res.pipeline != null) {
        stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

        return res;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    var err: stdlib.objc.Id = null;

    const base_func = stdlib.objc.stringWithUTF8String(base);

    ggml.impl.logDebug("%s: compiling pipeline: base = '%s', name = '%s'\n", .{ "ggml_metal_library_compile_pipeline", base, name });

    // route to the library that actually defines this kernel; fn_to_lib is
    // built from -[MTLLibrary functionNames] so it's always in sync
    var lib_idx: usize = 0;
    if (lib.override_fns != null and stdlib.objc.msgSendBool(lib.override_fns, "containsObject:", .{base_func})) {
        lib_idx = libKind("mul_mm");
    } else if (!lib.single_library) {
        const idx = stdlib.objc.msgSend(stdlib.objc.Id, lib.fn_to_lib, "objectForKeyedSubscript:", .{base_func});
        if (idx == null) {
            stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

            ggml.impl.logError("%s: kernel not found in any metal library: base = '%s', name = '%s'\n", .{ "ggml_metal_library_compile_pipeline", base, name });

            return res;
        }
        lib_idx = toNSUInteger(stdlib.objc.msgSend(c_int, idx, "intValue", .{}));
    }

    const mtl_lib = lib.objs[lib_idx];

    const mtl_function = if (cv == null)
        stdlib.objc.msgSend(stdlib.objc.Id, mtl_lib, "newFunctionWithName:", .{base_func})
    else
        stdlib.objc.msgSend(stdlib.objc.Id, mtl_lib, "newFunctionWithName:constantValues:error:", .{ base_func, cvOf(cv.?).obj, &err });
    if (mtl_function == null) {
        stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

        ggml.impl.logError("%s: failed to compile pipeline: base = '%s', name = '%s'\n", .{ "ggml_metal_library_compile_pipeline", base, name });
        if (err != null) {
            ggml.impl.logError("%s: %s\n", .{ "ggml_metal_library_compile_pipeline", stdlib.objc.describe(err) });
        }

        return res;
    }

    const device = ggml_metal_device_get_obj(lib.dev);
    const obj = stdlib.objc.msgSend(stdlib.objc.Id, device, "newComputePipelineStateWithFunction:error:", .{ mtl_function, &err });

    stdlib.objc.release(mtl_function);

    if (obj == null) {
        stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

        ggml.impl.logError("%s: failed to create pipeline state: base = '%s', name = '%s'\n", .{ "ggml_metal_library_compile_pipeline", base, name });
        if (err != null) {
            ggml.impl.logError("%s: %s\n", .{ "ggml_metal_library_compile_pipeline", stdlib.objc.describe(err) });
        }

        return res;
    }

    const th_max = stdlib.objc.msgSend(usize, obj, "maxTotalThreadsPerThreadgroup", .{});
    const th_width = stdlib.objc.msgSend(usize, obj, "threadExecutionWidth", .{});

    ggml.impl.logDebug("%s: loaded %-40s %16p | th_max = %4d | th_width = %4d\n", .{
        "ggml_metal_library_compile_pipeline",                 name,
        obj,                                                   @as(c_int, @truncate(@as(isize, @bitCast(th_max)))),
        @as(c_int, @truncate(@as(isize, @bitCast(th_width)))),
    });

    if (th_max == 0 or th_width == 0) {
        stdlib.objc.release(obj);

        stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

        ggml.impl.logError("%s: incompatible pipeline %s\n", .{ "ggml_metal_library_compile_pipeline", name });

        return res;
    }

    res.pipeline = ggml_metal_pipeline_init();
    pipelineOf(res.pipeline.?).obj = obj;

    ggml.metal.library.ggml_metal_pipelines_add(lib.pipelines.?, name, res.pipeline.?);

    stdlib.objc.msgSend(void, lib.lock, "unlock", .{});

    return res;
}

// -----------------------------------------------------------------------------
// MTLComputeCommandEncoder wrapper

/// Ports `struct ggml_metal_encoder` (ggml-metal-device.m:836 @1579b0254).
const Encoder = struct {
    obj: stdlib.objc.Id,
};

fn encoderOf(e: *ggml.metal.device_c.Encoder) *Encoder {
    return @ptrCast(@alignCast(e));
}

/// Ports `ggml_metal_encoder_init` (ggml-metal-device.m:840 @1579b0254).
pub fn ggml_metal_encoder_init(cmd_buf_raw: ggml.metal.device_c.CmdBuf, concurrent: bool) callconv(.c) ?*ggml.metal.device_c.Encoder {
    const res = std.heap.c_allocator.create(Encoder) catch return null;

    const cmd_buf: stdlib.objc.Id = cmd_buf_raw;

    if (concurrent) {
        res.obj = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "computeCommandEncoderWithDispatchType:", .{mtl.DispatchTypeConcurrent});
    } else {
        res.obj = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "computeCommandEncoder", .{});
    }

    _ = stdlib.objc.retain(res.obj);

    return @ptrCast(res);
}

/// Ports `ggml_metal_encoder_free` (ggml-metal-device.m:856 @1579b0254).
pub fn ggml_metal_encoder_free(encoder: *ggml.metal.device_c.Encoder) callconv(.c) void {
    stdlib.objc.release(encoderOf(encoder).obj);
    std.heap.c_allocator.destroy(encoderOf(encoder));
}

/// Ports `ggml_metal_encoder_debug_group_push` (ggml-metal-device.m:861
/// @1579b0254).
pub fn ggml_metal_encoder_debug_group_push(encoder: *ggml.metal.device_c.Encoder, name: [*:0]const u8) callconv(.c) void {
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);
    const label = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSString"), "stringWithCString:encoding:", .{ name, stdlib.objc.NSUTF8StringEncoding });
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "pushDebugGroup:", .{label});
}

/// Ports `ggml_metal_encoder_debug_group_pop` (ggml-metal-device.m:867
/// @1579b0254).
pub fn ggml_metal_encoder_debug_group_pop(encoder: *ggml.metal.device_c.Encoder) callconv(.c) void {
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "popDebugGroup", .{});
}

/// Ports `ggml_metal_encoder_set_pipeline` (ggml-metal-device.m:871
/// @1579b0254).
pub fn ggml_metal_encoder_set_pipeline(encoder: *ggml.metal.device_c.Encoder, pipeline: ggml.metal.device_c.PipelineWithParams) callconv(.c) void {
    if (pipeline.pipeline == null) {
        ggml.runtime.ggml_abort("ggml-metal-device.m", 873, "%s: nil Metal pipeline (missing kernel; see compile_pipeline log above)\n", "ggml_metal_encoder_set_pipeline");
    }

    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "setComputePipelineState:", .{pipelineOf(pipeline.pipeline.?).obj});
}

/// Ports `ggml_metal_encoder_set_bytes` (ggml-metal-device.m:879 @1579b0254).
pub fn ggml_metal_encoder_set_bytes(encoder: *ggml.metal.device_c.Encoder, data: ?*anyopaque, size: usize, idx: c_int) callconv(.c) void {
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "setBytes:length:atIndex:", .{ @as(?*const anyopaque, data), size, toNSUInteger(idx) });
}

/// Ports `ggml_metal_encoder_set_buffer` (ggml-metal-device.m:883 @1579b0254).
pub fn ggml_metal_encoder_set_buffer(encoder: *ggml.metal.device_c.Encoder, buffer: ggml.metal.device_c.BufferId, idx: c_int) callconv(.c) void {
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "setBuffer:offset:atIndex:", .{ @as(stdlib.objc.Id, buffer.metal), buffer.offs, toNSUInteger(idx) });
}

/// Ports `ggml_metal_encoder_set_threadgroup_memory_size`
/// (ggml-metal-device.m:887 @1579b0254).
pub fn ggml_metal_encoder_set_threadgroup_memory_size(encoder: *ggml.metal.device_c.Encoder, size: usize, idx: c_int) callconv(.c) void {
    // ref: https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setthreadgroupmemorylength(_:index:)
    ggml.impl.assert(size % 16 == 0, "size % 16 == 0");

    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "setThreadgroupMemoryLength:atIndex:", .{ size, toNSUInteger(idx) });
}

/// Ports `ggml_metal_encoder_dispatch_threadgroups` (ggml-metal-device.m:894
/// @1579b0254).
pub fn ggml_metal_encoder_dispatch_threadgroups(encoder: *ggml.metal.device_c.Encoder, tg0: c_int, tg1: c_int, tg2: c_int, tptg0: c_int, tptg1: c_int, tptg2: c_int) callconv(.c) void {
    const tg: mtl.Size = .{ .width = toNSUInteger(tg0), .height = toNSUInteger(tg1), .depth = toNSUInteger(tg2) };
    const tptg: mtl.Size = .{ .width = toNSUInteger(tptg0), .height = toNSUInteger(tptg1), .depth = toNSUInteger(tptg2) };
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "dispatchThreadgroups:threadsPerThreadgroup:", .{ tg, tptg });
}

/// Ports `ggml_metal_encoder_memory_barrier` (ggml-metal-device.m:898
/// @1579b0254).
pub fn ggml_metal_encoder_memory_barrier(encoder: *ggml.metal.device_c.Encoder) callconv(.c) void {
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "memoryBarrierWithScope:", .{mtl.BarrierScopeBuffers});
}

/// Ports `ggml_metal_encoder_end_encoding` (ggml-metal-device.m:902
/// @1579b0254).
pub fn ggml_metal_encoder_end_encoding(encoder: *ggml.metal.device_c.Encoder) callconv(.c) void {
    stdlib.objc.msgSend(void, encoderOf(encoder).obj, "endEncoding", .{});
}

// -----------------------------------------------------------------------------
// The device

/// Ports `struct ggml_metal_device` (ggml-metal-device.m:906 @1579b0254).
const Device = struct {
    mtl_device: stdlib.objc.Id = null,

    /// A single global queue shared by all Metal backends; not needed for
    /// unified memory, but it lets discrete GPUs work.
    mtl_queue: stdlib.objc.Id = null,

    rsets: ?*Rsets = null,

    library: ?*ggml.metal.device_c.Library = null,

    props: ggml.metal.device_c.DeviceProps = std.mem.zeroes(ggml.metal.device_c.DeviceProps),

    /// Shared fusion debugging context.
    finfo: ?*ggml.metal.fusion.Info = null,

    /// Virtual address for GPU memory allocations.
    addr_virt: std.atomic.Value(usize) = .init(0),
};

fn deviceOf(d: *ggml.metal.device_c.Device) *Device {
    return @ptrCast(@alignCast(d));
}

// -----------------------------------------------------------------------------
// MTLResidencySet wrapper

/// Ports `struct ggml_metal_rsets` (ggml-metal-device.m:931 @1579b0254).
pub const Rsets = struct {
    lock: stdlib.objc.Id,

    data: stdlib.objc.Id,

    /// Seconds since the last graph computation the residency sets stay
    /// wired, so the OS does not collect them.
    keep_alive_s: c_int,
    loops_per_s: c_int,
    time_per_loop_ms: c_int,

    /// The background heartbeat that keeps the residency sets alive.
    d_stop: std.atomic.Value(bool),
    d_loop: std.atomic.Value(c_int),

    d_group: stdlib.libc.dispatch_object_t,
};

/// Ports `ggml_metal_dummy_work` (ggml-metal-device.m:950 @1579b0254).
fn dummyWork(dev: *Device) void {
    if (dev.mtl_queue == null) {
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    // perform a minimal dummy operation on the GPU
    const buf = stdlib.objc.msgSend(stdlib.objc.Id, dev.mtl_device, "newBufferWithLength:options:", .{ @as(usize, 1), mtl.ResourceStorageModePrivate });
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, dev.mtl_queue, "commandBuffer", .{});

    {
        const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

        stdlib.objc.msgSend(void, encoder, "fillBuffer:range:value:", .{ buf, stdlib.objc.NSRange{ .location = 0, .length = 1 }, @as(u8, 0) });

        stdlib.objc.msgSend(void, encoder, "endEncoding", .{});
    }

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});
    stdlib.objc.release(buf);
}

/// The block `ggml_metal_rsets_init` hands `dispatch_group_async`
/// (ggml-metal-device.m:1005 @1579b0254): requests residency for every set
/// in the collection until `keep_alive_s` of inactivity.
fn rsetsHeartbeat(context: ?*anyopaque) callconv(.c) void {
    const res: *Rsets = @ptrCast(@alignCast(context.?));
    if (!has_residency_sets) return;
    while (!res.d_stop.load(.monotonic)) {
        if (res.d_loop.load(.monotonic) > 0) {
            stdlib.objc.msgSend(void, res.lock, "lock", .{});

            const n: c_int = @truncate(@as(isize, @bitCast(stdlib.objc.msgSend(usize, res.data, "count", .{}))));
            var i: c_int = 0;
            while (i < n) : (i += 1) {
                const rset = stdlib.objc.msgSend(stdlib.objc.Id, res.data, "objectAtIndexedSubscript:", .{toNSUInteger(i)});
                stdlib.objc.msgSend(void, rset, "requestResidency", .{});
            }

            _ = res.d_loop.fetchSub(1, .monotonic);

            stdlib.objc.msgSend(void, res.lock, "unlock", .{});
        }

        stdlib.clock.sleepUs(@intCast(res.time_per_loop_ms * 1000));
    }
}

/// Ports `ggml_metal_rsets_init` (ggml-metal-device.m:974 @1579b0254).
pub fn ggml_metal_rsets_init(dev_h: *ggml.metal.device_c.Device) callconv(.c) ?*Rsets {
    const dev = deviceOf(dev_h);
    const res = std.heap.c_allocator.create(Rsets) catch return null;

    res.lock = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSLock"), "alloc", .{}), "init", .{});
    res.data = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSMutableArray"), "alloc", .{}), "init", .{});

    // by default keep the memory wired for 3 minutes
    res.keep_alive_s = 3 * 60;

    if (stdlib.env.getenv("GGML_METAL_RESIDENCY_KEEP_ALIVE_S")) |v| {
        res.keep_alive_s = stdlib.num.atoiC(v);
    }

    if (res.keep_alive_s <= 0) {
        res.keep_alive_s = 3 * 60;
    }

    res.time_per_loop_ms = 5;
    res.loops_per_s = @divTrunc(1000, res.time_per_loop_ms);

    ggml.impl.logInfo("%s: creating a residency set collection (keep_alive = %d s)\n", .{ "ggml_metal_rsets_init", res.keep_alive_s });

    res.d_stop = .init(false);
    res.d_loop = .init(res.loops_per_s *% res.keep_alive_s);

    res.d_group = stdlib.libc.dispatch_group_create().?;

    // start a background thread that periodically requests residency for all the currently active sets in the collection
    // the requests stop after a certain amount of time (keep_alive_s) of inactivity
    const d_queue = stdlib.libc.dispatch_get_global_queue(stdlib.libc.QOS_CLASS_DEFAULT, 0);
    stdlib.libc.dispatch_group_async_f(res.d_group, d_queue, res, rsetsHeartbeat);

    if (has_residency_sets) {
        // workaround for residency set memory not being released if no GPU operation occurs
        // https://developer.apple.com/forums/thread/839089
        // https://github.com/ggml-org/llama.cpp/issues/25937
        dummyWork(dev);
    }

    return res;
}

/// Ports `ggml_metal_rsets_free` (ggml-metal-device.m:1039 @1579b0254).
pub fn ggml_metal_rsets_free(rsets_opt: ?*Rsets) callconv(.c) void {
    const rsets = rsets_opt orelse return;

    // note: if you hit this assert, most likely you haven't deallocated all Metal resources before exiting
    ggml.impl.assert(stdlib.objc.msgSend(usize, rsets.data, "count", .{}) == 0, "[rsets->data count] == 0");

    rsets.d_stop.store(true, .monotonic);

    _ = stdlib.libc.dispatch_group_wait(rsets.d_group, stdlib.libc.DISPATCH_TIME_FOREVER);
    stdlib.libc.dispatch_release(rsets.d_group);

    stdlib.objc.release(rsets.data);
    stdlib.objc.release(rsets.lock);

    std.heap.c_allocator.destroy(rsets);
}

/// Ports `k_metal_devices` (ggml-metal-device.m:1062 @1579b0254).
const metal_devices = [_]struct { name: [:0]const u8, token: [:0]const u8, id: ggml.metal.device_c.DeviceId }{
    .{ .name = "M1", .token = "GGML_METAL_DEVICE_M1", .id = .m1 },
    .{ .name = "M1 Pro", .token = "GGML_METAL_DEVICE_M1_PRO", .id = .m1_pro },
    .{ .name = "M1 Max", .token = "GGML_METAL_DEVICE_M1_MAX", .id = .m1_max },
    .{ .name = "M1 Ultra", .token = "GGML_METAL_DEVICE_M1_ULTRA", .id = .m1_ultra },
    .{ .name = "M2", .token = "GGML_METAL_DEVICE_M2", .id = .m2 },
    .{ .name = "M2 Pro", .token = "GGML_METAL_DEVICE_M2_PRO", .id = .m2_pro },
    .{ .name = "M2 Max", .token = "GGML_METAL_DEVICE_M2_MAX", .id = .m2_max },
    .{ .name = "M2 Ultra", .token = "GGML_METAL_DEVICE_M2_ULTRA", .id = .m2_ultra },
    .{ .name = "M3", .token = "GGML_METAL_DEVICE_M3", .id = .m3 },
    .{ .name = "M3 Pro", .token = "GGML_METAL_DEVICE_M3_PRO", .id = .m3_pro },
    .{ .name = "M3 Max", .token = "GGML_METAL_DEVICE_M3_MAX", .id = .m3_max },
    .{ .name = "M3 Ultra", .token = "GGML_METAL_DEVICE_M3_ULTRA", .id = .m3_ultra },
    .{ .name = "M4", .token = "GGML_METAL_DEVICE_M4", .id = .m4 },
    .{ .name = "M4 Pro", .token = "GGML_METAL_DEVICE_M4_PRO", .id = .m4_pro },
    .{ .name = "M4 Max", .token = "GGML_METAL_DEVICE_M4_MAX", .id = .m4_max },
    .{ .name = "M5", .token = "GGML_METAL_DEVICE_M5", .id = .m5 },
    .{ .name = "M5 Pro", .token = "GGML_METAL_DEVICE_M5_PRO", .id = .m5_pro },
    .{ .name = "M5 Max", .token = "GGML_METAL_DEVICE_M5_MAX", .id = .m5_max },
    .{ .name = "M5 Ultra", .token = "GGML_METAL_DEVICE_M5_ULTRA", .id = .m5_ultra },
    .{ .name = "A18 Pro", .token = "GGML_METAL_DEVICE_A18_PRO", .id = .a18_pro },
};

/// Ports `ggml_metal_device_id_parse` (ggml-metal-device.m:1087 @1579b0254).
fn deviceIdParse(name_opt: ?[*:0]const u8) ggml.metal.device_c.DeviceId {
    const name = std.mem.span(name_opt orelse return .generic);

    const prefix = "Apple ";
    if (!std.mem.startsWith(u8, name, prefix)) {
        return .generic;
    }
    const suffix = name[prefix.len..];

    for (metal_devices) |d| {
        if (std.mem.eql(u8, suffix, d.name)) {
            return d.id;
        }
    }
    return .generic;
}

/// Ports `ggml_metal_device_id_token` (ggml-metal-device.m:1106 @1579b0254).
pub fn ggml_metal_device_id_token(id: ggml.metal.device_c.DeviceId) callconv(.c) [*c]const u8 {
    for (metal_devices) |d| {
        if (d.id == id) {
            return d.token.ptr;
        }
    }
    return "GGML_METAL_DEVICE_GENERIC";
}

/// Ports `ggml_metal_has_tensor` (ggml-metal-device.m:1115 @1579b0254).
fn hasTensor(device: stdlib.objc.Id) bool {
    if (!stdlib.objc.msgSendBool(device, "supportsFamily:", .{MTLGPUFamilyMetal4_GGML})) {
        return false;
    }

    if (stdlib.env.getenv("GGML_METAL_TENSOR_DISABLE") != null) {
        return false;
    }

    if (stdlib.env.getenv("GGML_METAL_TENSOR_ENABLE") != null) {
        return true;
    }

    // enable the tensor API by default for M5+ and A19+
    // disable it for older chips because with the current implementation it is not useful
    // - M2 Ultra:   ~5% slower
    // - M4, M4 Max: no significant difference
    //
    // TODO: try to update the tensor API kernels to at least match the simdgroup performance
    if (stdlib.objc.msgSendBool(device, "supportsFamily:", .{MTLGPUFamilyApple10_GGML})) {
        return true;
    }

    ggml.impl.logInfo("%s: tensor API disabled for pre-M5 and pre-A19 devices\n", .{"ggml_metal_has_tensor"});
    return false;
}

/// The dummy kernel `ggml_metal_device_init` compiles to test the tensor API
/// for one element type: `src_tensor_f16`, `src_tensor_bf16`
/// (ggml-metal-device.m:1182, 1232 @1579b0254). `elem`
/// carries the C's spacing: `" half"` (the f16 source has two spaces after
/// `device`), `"bfloat"`.
fn tensorProbeSource(comptime elem: []const u8) [:0]const u8 {
    return "\n" ++
        "#include <metal_stdlib> \n" ++
        "#include <metal_tensor> \n" ++
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h> \n" ++
        " \n" ++
        "using namespace metal; \n" ++
        "using namespace mpp::tensor_ops; \n" ++
        " \n" ++
        "kernel void dummy_kernel( \n" ++
        "    tensor<device " ++ elem ++ ", dextents<int32_t, 2>> A [[buffer(0)]], \n" ++
        "    tensor<device " ++ elem ++ ", dextents<int32_t, 2>> B [[buffer(1)]], \n" ++
        "    device float * C [[buffer(2)]], \n" ++
        "    uint2 tgid [[threadgroup_position_in_grid]]) \n" ++
        "{ \n" ++
        "    auto tA = A.slice(0, (int)tgid.y); \n" ++
        "    auto tB = B.slice((int)tgid.x, 0); \n" ++
        " \n" ++
        "    matmul2d< \n" ++
        "        matmul2d_descriptor(16, 16, dynamic_extent), \n" ++
        "        execution_simdgroups<4>> mm; \n" ++
        " \n" ++
        "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \n" ++
        " \n" ++
        "    auto sA = tA.slice(0, 0); \n" ++
        "    auto sB = tB.slice(0, 0); \n" ++
        "    mm.run(sB, sA, cT); \n" ++
        " \n" ++
        "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16)); \n" ++
        " \n" ++
        "    cT.store(tC); \n" ++
        "}";
}

/// Ports `ggml_metal_device_init` (ggml-metal-device.m:1142 @1579b0254).
pub fn ggml_metal_device_init(device: c_int, n_devices: c_int) callconv(.c) ?*ggml.metal.device_c.Device {
    const dev = std.heap.c_allocator.create(Device) catch return null;
    dev.* = .{};
    const dev_h: *ggml.metal.device_c.Device = @ptrCast(dev);

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    if (dev.mtl_device == null) {
        dev.mtl_device = mtl.MTLCreateSystemDefaultDevice();

        if (dev.mtl_device != null) {
            dev.mtl_queue = stdlib.objc.msgSend(stdlib.objc.Id, dev.mtl_device, "newCommandQueue", .{});
            if (dev.mtl_queue == null) {
                ggml.impl.logError("%s: error: failed to create command queue\n", .{"ggml_metal_device_init"});
            }

            dev.addr_virt.raw = 0x000000400;

            dev.props.device = device;

            // the Metal backend uses the system default device as the single physical device;
            // additional (virtual) devices are emulated on top of it via GGML_METAL_DEVICES
            dev.props.device_phys = 0;
            dev.props.device_virt = device;

            dev.props.has_simdgroup_reduction = supportsFamily(dev, mtl.GPUFamilyApple7);
            dev.props.has_simdgroup_reduction = dev.props.has_simdgroup_reduction or supportsFamily(dev, MTLGPUFamilyMetal3_GGML);

            dev.props.has_simdgroup_mm = supportsFamily(dev, mtl.GPUFamilyApple7);
            dev.props.has_unified_memory = stdlib.objc.msgSendBool(dev.mtl_device, "hasUnifiedMemory", .{});

            dev.props.has_bfloat = supportsFamily(dev, MTLGPUFamilyMetal3_GGML);
            dev.props.has_bfloat = dev.props.has_bfloat or supportsFamily(dev, mtl.GPUFamilyApple6);
            if (stdlib.env.getenv("GGML_METAL_BF16_DISABLE") != null) {
                dev.props.has_bfloat = false;
            }

            dev.props.has_tensor = hasTensor(dev.mtl_device);

            // double-check that the tensor API compiles
            if (dev.props.has_tensor) {
                ggml.impl.logInfo("%s: testing tensor API for f16 support\n", .{"ggml_metal_device_init"});
                const lib = ggml_metal_library_init_from_source(dev_h, tensorProbeSource(" half").ptr, false);
                if (lib == null) {
                    ggml.impl.logWarn("%s: - the tensor API is not supported in this environment - disabling\n", .{"ggml_metal_device_init"});
                    dev.props.has_tensor = false;
                } else {
                    const ppl = ggml_metal_library_compile_pipeline(lib.?, "dummy_kernel", "dummy_kernel", null);
                    if (ppl.pipeline == null) {
                        ggml.impl.logWarn("%s: - the tensor API is not supported in this environment - disabling\n", .{"ggml_metal_device_init"});
                        dev.props.has_tensor = false;
                    }

                    ggml_metal_library_free(lib);
                }
            }

            // try to compile a dummy kernel to determine if the tensor API is supported for bfloat
            if (dev.props.has_tensor and dev.props.has_bfloat) {
                ggml.impl.logInfo("%s: testing tensor API for bfloat support\n", .{"ggml_metal_device_init"});
                const lib = ggml_metal_library_init_from_source(dev_h, tensorProbeSource("bfloat").ptr, false);
                if (lib == null) {
                    ggml.impl.logWarn("%s: - the tensor API does not support bfloat - disabling bfloat support\n", .{"ggml_metal_device_init"});
                    dev.props.has_bfloat = false;
                } else {
                    const ppl = ggml_metal_library_compile_pipeline(lib.?, "dummy_kernel", "dummy_kernel", null);
                    if (ppl.pipeline == null) {
                        ggml.impl.logWarn("%s: - the tensor API does not support bfloat - disabling bfloat support\n", .{"ggml_metal_device_init"});
                        dev.props.has_bfloat = false;
                    }

                    ggml_metal_library_free(lib);
                }
            }

            dev.props.use_residency_sets = true;
            if (has_residency_sets) {
                dev.props.use_residency_sets = stdlib.env.getenv("GGML_METAL_NO_RESIDENCY") == null;
            }

            dev.props.use_shared_buffers = dev.props.has_unified_memory;
            if (builtin.os.tag == .macos and builtin.cpu.arch == .x86_64) {
                // In case of eGPU, shared memory may be preferable.
                dev.props.use_shared_buffers = dev.props.use_shared_buffers or stdlib.objc.msgSend(usize, dev.mtl_device, "location", .{}) == mtl.DeviceLocationExternal;
            }
            if (stdlib.env.getenv("GGML_METAL_SHARED_BUFFERS_DISABLE") != null) {
                dev.props.use_shared_buffers = false;
            }
            if (stdlib.env.getenv("GGML_METAL_SHARED_BUFFERS_ENABLE") != null) {
                dev.props.use_shared_buffers = true;
            }

            dev.props.device_id = deviceIdParse(stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, dev.mtl_device, "name", .{})));

            dev.props.op_offload_min_batch_size = if (stdlib.env.getenv("GGML_OP_OFFLOAD_MIN_BATCH")) |v| stdlib.num.atoiC(v) else 32;

            dev.props.max_buffer_size = stdlib.objc.msgSend(usize, dev.mtl_device, "maxBufferLength", .{});
            dev.props.max_theadgroup_memory_size = stdlib.objc.msgSend(usize, dev.mtl_device, "maxThreadgroupMemoryLength", .{});
            dev.props.max_working_set_size = @intCast(stdlib.objc.msgSend(u64, dev.mtl_device, "recommendedMaxWorkingSetSize", .{}));

            {
                const val = stdlib.env.getenv("GGML_METAL_FUSION_DEBUG");
                dev.finfo = ggml.metal.fusion.ggml_metal_fusion_info_init(
                    stdlib.env.getenv("GGML_METAL_FUSION_DISABLE") == null,
                    if (val) |v| stdlib.num.atoiC(v) else 0,
                );
            }

            _ = stdlib.libc.snprintf(&dev.props.name, dev.props.name.len, "%s%d", "MTL", device);
            const gpu_name = stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, dev.mtl_device, "name", .{}));
            if (n_devices > 1) {
                _ = stdlib.libc.snprintf(&dev.props.desc, dev.props.desc.len, "%s (dev p%d/v%d)", gpu_name, dev.props.device_phys, dev.props.device_virt);
            } else {
                _ = stdlib.libc.snprintf(&dev.props.desc, dev.props.desc.len, "%s", gpu_name);
            }

            dev.library = ggml_metal_library_init(dev_h);
            if (dev.library == null) {
                ggml.impl.logError("%s: error: failed to create library\n", .{"ggml_metal_device_init"});
            }

            if (dev.props.use_residency_sets) {
                dev.rsets = ggml_metal_rsets_init(dev_h);
            } else {
                dev.rsets = null;
            }

            // print MTL GPU family:
            ggml.impl.logInfo("%s: GPU name:   %s (%s)\n", .{ "ggml_metal_device_init", cstr(&dev.props.name), cstr(&dev.props.desc) });

            // determine max supported GPU family
            // https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
            // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
            {
                var i: c_int = @intCast(mtl.GPUFamilyApple1 + 20);
                while (i >= mtl.GPUFamilyApple1) : (i -= 1) {
                    if (supportsFamily(dev, i)) {
                        dev.props.gpu_family = i - @as(c_int, @intCast(mtl.GPUFamilyApple1)) + 1;
                        ggml.impl.logInfo("%s: GPU family: MTLGPUFamilyApple%d  (%d)\n", .{ "ggml_metal_device_init", dev.props.gpu_family, i });
                        break;
                    }
                }

                if (builtin.cpu.arch == .x86_64) {
                    i = @intCast(mtl.GPUFamilyCommon1 + 5);
                    while (i >= mtl.GPUFamilyCommon1) : (i -= 1) {
                        if (supportsFamily(dev, i)) {
                            ggml.impl.logInfo("%s: GPU family: MTLGPUFamilyCommon%d (%d)\n", .{ "ggml_metal_device_init", i - @as(c_int, @intCast(mtl.GPUFamilyCommon1)) + 1, i });
                            break;
                        }
                    }
                }

                i = @intCast(MTLGPUFamilyMetal3_GGML + 5);
                while (i >= MTLGPUFamilyMetal3_GGML) : (i -= 1) {
                    if (supportsFamily(dev, i)) {
                        ggml.impl.logInfo("%s: GPU family: MTLGPUFamilyMetal%d  (%d)\n", .{ "ggml_metal_device_init", i - @as(c_int, @intCast(MTLGPUFamilyMetal3_GGML)) + 3, i });
                        break;
                    }
                }
            }

            ggml.impl.logInfo("%s: simdgroup reduction   = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.has_simdgroup_reduction) });
            ggml.impl.logInfo("%s: simdgroup matrix mul. = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.has_simdgroup_mm) });
            ggml.impl.logInfo("%s: has unified memory    = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.has_unified_memory) });
            ggml.impl.logInfo("%s: has bfloat            = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.has_bfloat) });
            ggml.impl.logInfo("%s: has tensor            = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.has_tensor) });
            ggml.impl.logInfo("%s: use residency sets    = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.use_residency_sets) });
            ggml.impl.logInfo("%s: use shared buffers    = %s\n", .{ "ggml_metal_device_init", boolStr(dev.props.use_shared_buffers) });

            if (osx_or_ios) {
                ggml.impl.logInfo("%s: recommendedMaxWorkingSetSize  = %8.2f MB\n", .{ "ggml_metal_device_init", @as(f64, @floatFromInt(dev.props.max_working_set_size)) / 1e6 });
            }
        }
    }

    return dev_h;
}

/// `[dev->mtl_device supportsFamily:family]`.
fn supportsFamily(dev: *Device, family: anytype) bool {
    return stdlib.objc.msgSendBool(dev.mtl_device, "supportsFamily:", .{@as(isize, family)});
}

/// A `char[N]` field, as the C passes it to `%s`.
fn cstr(p: anytype) [*:0]const u8 {
    return @ptrCast(p);
}

/// `cond ? "true" : "false"`.
fn boolStr(cond: bool) [*:0]const u8 {
    return if (cond) "true" else "false";
}

/// Ports `ggml_metal_device_free` (ggml-metal-device.m:1388 @1579b0254).
pub fn ggml_metal_device_free(dev_h: *ggml.metal.device_c.Device) callconv(.c) void {
    const dev = deviceOf(dev_h);

    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);

        ggml.metal.fusion.ggml_metal_fusion_info_free(dev.finfo);

        ggml_metal_rsets_free(dev.rsets);

        ggml_metal_library_free(dev.library);
        dev.library = null;

        if (dev.mtl_queue != null) {
            stdlib.objc.release(dev.mtl_queue);
            dev.mtl_queue = null;
        }

        if (dev.mtl_device != null) {
            stdlib.objc.release(dev.mtl_device);
            dev.mtl_device = null;
        }
    }

    std.heap.c_allocator.destroy(dev);
}

/// Ports `ggml_metal_device_get_obj` (ggml-metal-device.m:1413 @1579b0254):
/// the `id<MTLDevice>`.
pub fn ggml_metal_device_get_obj(dev: *ggml.metal.device_c.Device) callconv(.c) ?*anyopaque {
    return deviceOf(dev).mtl_device;
}

/// Ports `ggml_metal_device_get_queue` (ggml-metal-device.m:1417 @1579b0254):
/// the `id<MTLCommandQueue>`.
pub fn ggml_metal_device_get_queue(dev: *ggml.metal.device_c.Device) callconv(.c) ?*anyopaque {
    return deviceOf(dev).mtl_queue;
}

/// Ports `ggml_metal_device_get_library` (ggml-metal-device.m:1421 @1579b0254).
pub fn ggml_metal_device_get_library(dev: *ggml.metal.device_c.Device) callconv(.c) ?*ggml.metal.device_c.Library {
    return deviceOf(dev).library;
}

/// Ports `ggml_metal_device_rsets_add` (ggml-metal-device.m:1425 @1579b0254).
pub fn ggml_metal_device_rsets_add(dev_h: *ggml.metal.device_c.Device, rset: ?*anyopaque) callconv(.c) void {
    if (rset == null) {
        return;
    }

    const dev = deviceOf(dev_h);
    ggml.impl.assert(dev.rsets != null, "dev->rsets");

    stdlib.objc.msgSend(void, dev.rsets.?.lock, "lock", .{});

    stdlib.objc.msgSend(void, dev.rsets.?.data, "addObject:", .{@as(stdlib.objc.Id, rset)});

    stdlib.objc.msgSend(void, dev.rsets.?.lock, "unlock", .{});
}

/// Ports `ggml_metal_device_rsets_rm` (ggml-metal-device.m:1439 @1579b0254).
pub fn ggml_metal_device_rsets_rm(dev_h: *ggml.metal.device_c.Device, rset: ?*anyopaque) callconv(.c) void {
    if (rset == null) {
        return;
    }

    const dev = deviceOf(dev_h);
    ggml.impl.assert(dev.rsets != null, "dev->rsets");

    stdlib.objc.msgSend(void, dev.rsets.?.lock, "lock", .{});

    stdlib.objc.msgSend(void, dev.rsets.?.data, "removeObject:", .{@as(stdlib.objc.Id, rset)});

    stdlib.objc.msgSend(void, dev.rsets.?.lock, "unlock", .{});
}

/// Ports `ggml_metal_device_rsets_keep_alive` (ggml-metal-device.m:1453
/// @1579b0254).
pub fn ggml_metal_device_rsets_keep_alive(dev_h: *ggml.metal.device_c.Device) callconv(.c) void {
    const rsets = deviceOf(dev_h).rsets orelse return;

    rsets.d_loop.store(rsets.loops_per_s *% rsets.keep_alive_s, .monotonic);
}

// -----------------------------------------------------------------------------
// Events

/// Ports `struct ggml_metal_event` (ggml-metal-device.m:1461 @1579b0254).
const Event = struct {
    /// `id<MTLSharedEvent>`.
    obj: stdlib.objc.Id,

    value: std.atomic.Value(c_int),
};

fn eventOf(ev: *ggml.metal.device_c.Event) *Event {
    return @ptrCast(@alignCast(ev));
}

/// `int` to `uint64_t`, as C converts it.
fn toU64(v: c_int) u64 {
    return @bitCast(@as(i64, v));
}

/// Ports `ggml_metal_event_encode_signal` (ggml-metal-device.m:1467
/// @1579b0254).
pub fn ggml_metal_event_encode_signal(ev_h: *ggml.metal.device_c.Event, cmd_buf_raw: ggml.metal.device_c.CmdBuf) callconv(.c) void {
    const ev = eventOf(ev_h);
    const cmd_buf: stdlib.objc.Id = cmd_buf_raw;

    stdlib.objc.msgSend(void, cmd_buf, "encodeSignalEvent:value:", .{ ev.obj, toU64(ev.value.fetchAdd(1, .monotonic) +% 1) });
}

/// Ports `ggml_metal_event_encode_wait` (ggml-metal-device.m:1475 @1579b0254).
pub fn ggml_metal_event_encode_wait(ev_h: *ggml.metal.device_c.Event, cmd_buf_raw: ggml.metal.device_c.CmdBuf) callconv(.c) void {
    const ev = eventOf(ev_h);
    const cmd_buf: stdlib.objc.Id = cmd_buf_raw;

    stdlib.objc.msgSend(void, cmd_buf, "encodeWaitForEvent:value:", .{ ev.obj, toU64(ev.value.load(.monotonic)) });
}

/// Ports `ggml_metal_device_event_init` (ggml-metal-device.m:1483 @1579b0254).
pub fn ggml_metal_device_event_init(dev: *ggml.metal.device_c.Device) callconv(.c) ?*ggml.metal.device_c.Event {
    const event = stdlib.objc.msgSend(stdlib.objc.Id, deviceOf(dev).mtl_device, "newSharedEvent", .{});

    const ev = std.heap.c_allocator.create(Event) catch return null;

    ev.* = .{ .obj = event, .value = .init(0) };

    return @ptrCast(ev);
}

/// Ports `ggml_metal_device_event_free` (ggml-metal-device.m:1494 @1579b0254).
pub fn ggml_metal_device_event_free(dev: *ggml.metal.device_c.Device, ev: *ggml.metal.device_c.Event) callconv(.c) void {
    _ = dev;
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    stdlib.objc.release(eventOf(ev).obj);

    std.heap.c_allocator.destroy(eventOf(ev));
}

/// Ports `ggml_metal_device_event_synchronize` (ggml-metal-device.m:1505
/// @1579b0254).
pub fn ggml_metal_device_event_synchronize(dev: *ggml.metal.device_c.Device, ev_h: *ggml.metal.device_c.Event) callconv(.c) void {
    _ = dev;
    const ev = eventOf(ev_h);
    const res = stdlib.objc.msgSendBool(ev.obj, "waitUntilSignaledValue:timeoutMS:", .{ toU64(ev.value.load(.monotonic)), @as(u64, 60000) });
    if (!res) {
        ggml.runtime.ggml_abort("ggml-metal-device.m", 1509, "%s: failed to wait for event\n", "ggml_metal_device_event_synchronize");
    }
}

/// Ports `ggml_metal_device_get_memory` (ggml-metal-device.m:1515 @1579b0254).
pub fn ggml_metal_device_get_memory(dev_h: *ggml.metal.device_c.Device, free: *usize, total: *usize) callconv(.c) void {
    const dev = deviceOf(dev_h);
    total.* = @intCast(stdlib.objc.msgSend(u64, dev.mtl_device, "recommendedMaxWorkingSetSize", .{}));
    const cur = stdlib.objc.msgSend(usize, dev.mtl_device, "currentAllocatedSize", .{});
    // it's possible to allocate more than `recommendedMaxWorkingSetSize`
    free.* = if (total.* > cur) total.* - cur else 0;
}

// -----------------------------------------------------------------------------
// The op predicate

fn srcOf(op: *const ggml.types.ggml_tensor, i: usize) *const ggml.types.ggml_tensor {
    return op.src[i].?;
}

/// Ports `ggml_metal_supports_mul_mat_src1_prec` (ggml-metal-device.m:1527
/// @1579b0254).
fn supportsMulMatSrc1Prec(op: *const ggml.types.ggml_tensor, has_bfloat: bool) bool {
    ggml.impl.assert(op.op == ggml.types.GGML_OP_MUL_MAT or op.op == ggml.types.GGML_OP_MUL_MAT_ID, "op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID");

    const prec = ggml.ops.ggml_prec_get_src(op, 1);

    if (prec == ggml.types.GGML_PREC_F32) {
        return true;
    }
    if (prec == ggml.types.GGML_PREC_BF16) {
        return has_bfloat and srcOf(op, 1).type == ggml.types.GGML_TYPE_F32;
    }
    return true;
}

/// Ports `ggml_metal_supports_mul_mat_op` (ggml-metal-device.m:1541
/// @1579b0254).
fn supportsMulMatOp(has_simdgroup_reduction: bool, op: *const ggml.types.ggml_tensor, src0_f16_has_mv: bool, mm_path: bool) bool {
    const t0 = srcOf(op, 0).type;
    const t1 = srcOf(op, 1).type;
    if (!has_simdgroup_reduction or
        t0 == ggml.types.GGML_TYPE_F8_E4M3 or
        t0 == ggml.types.GGML_TYPE_TQ1_0)
    {
        return false;
    }

    // BF16 src1 kernels: mul_mv for F32 and BF16 src0, mul_mm for BF16 src0
    if (t1 == ggml.types.GGML_TYPE_BF16) {
        return op.op == ggml.types.GGML_OP_MUL_MAT and (t0 == ggml.types.GGML_TYPE_BF16 or (t0 == ggml.types.GGML_TYPE_F32 and !mm_path));
    }

    if (t1 != ggml.types.GGML_TYPE_F16) {
        return true;
    }

    if (t0 == ggml.types.GGML_TYPE_BF16) {
        return false;
    }

    if (src0_f16_has_mv and t0 == ggml.types.GGML_TYPE_F16) {
        return true;
    }

    return mm_path;
}

/// Ports `ggml_metal_device_supports_op` (ggml-metal-device.m:1572 @1579b0254).
pub fn ggml_metal_device_supports_op(dev_h: *ggml.metal.device_c.Device, op: *const ggml.types.ggml_tensor) callconv(.c) bool {
    const dev = deviceOf(dev_h);
    const has_simdgroup_mm = dev.props.has_simdgroup_mm;
    const has_simdgroup_reduction = dev.props.has_simdgroup_reduction;
    const has_bfloat = dev.props.has_bfloat;

    const rows = ggml.types.ggml_is_contiguous_rows;
    const cont = ggml.types.ggml_is_contiguous;

    if (!has_bfloat) {
        if (op.type == ggml.types.GGML_TYPE_BF16) {
            return false;
        }

        for (0..3) |i| {
            if (op.src[i] != null and srcOf(op, i).type == ggml.types.GGML_TYPE_BF16) {
                return false;
            }
        }
    }

    switch (op.op) {
        ggml.types.GGML_OP_SCALE => return rows(srcOf(op, 0)) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_BF16),
        ggml.types.GGML_OP_FILL,
        ggml.types.GGML_OP_CLAMP,
        ggml.types.GGML_OP_SQR,
        ggml.types.GGML_OP_SQRT,
        ggml.types.GGML_OP_SIN,
        ggml.types.GGML_OP_COS,
        ggml.types.GGML_OP_LOG,
        => return rows(srcOf(op, 0)) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16),
        ggml.types.GGML_OP_UNARY => switch (ggml.types.ggml_get_unary_op(op)) {
            ggml.types.GGML_UNARY_OP_TANH,
            ggml.types.GGML_UNARY_OP_RELU,
            ggml.types.GGML_UNARY_OP_SIGMOID,
            ggml.types.GGML_UNARY_OP_GELU,
            ggml.types.GGML_UNARY_OP_GELU_ERF,
            ggml.types.GGML_UNARY_OP_GELU_QUICK,
            ggml.types.GGML_UNARY_OP_SILU,
            ggml.types.GGML_UNARY_OP_ELU,
            ggml.types.GGML_UNARY_OP_NEG,
            ggml.types.GGML_UNARY_OP_ABS,
            ggml.types.GGML_UNARY_OP_SGN,
            ggml.types.GGML_UNARY_OP_STEP,
            ggml.types.GGML_UNARY_OP_HARDSWISH,
            ggml.types.GGML_UNARY_OP_HARDSIGMOID,
            ggml.types.GGML_UNARY_OP_EXP,
            ggml.types.GGML_UNARY_OP_SOFTPLUS,
            ggml.types.GGML_UNARY_OP_EXPM1,
            ggml.types.GGML_UNARY_OP_FLOOR,
            ggml.types.GGML_UNARY_OP_CEIL,
            ggml.types.GGML_UNARY_OP_ROUND,
            ggml.types.GGML_UNARY_OP_TRUNC,
            ggml.types.GGML_UNARY_OP_XIELU,
            => return rows(srcOf(op, 0)) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16),
            else => return false,
        },
        ggml.types.GGML_OP_SILU_BACK => return (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32) and
            (srcOf(op, 1).type == ggml.types.GGML_TYPE_F32) and
            (op.type == ggml.types.GGML_TYPE_F32) and
            cont(srcOf(op, 0)) and
            cont(srcOf(op, 1)) and
            cont(op) and
            ggml.types.ggml_are_same_shape(srcOf(op, 0), srcOf(op, 1)),
        ggml.types.GGML_OP_GLU => switch (ggml.types.ggml_get_glu_op(op)) {
            ggml.types.GGML_GLU_OP_REGLU,
            ggml.types.GGML_GLU_OP_GEGLU,
            ggml.types.GGML_GLU_OP_SWIGLU,
            ggml.types.GGML_GLU_OP_SWIGLU_OAI,
            ggml.types.GGML_GLU_OP_GEGLU_ERF,
            ggml.types.GGML_GLU_OP_GEGLU_QUICK,
            ggml.types.GGML_GLU_OP_SWIGLU_CLAMP,
            => return ggml.types.ggml_is_contiguous_1(srcOf(op, 0)) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16),
            else => return false,
        },
        ggml.types.GGML_OP_NONE,
        ggml.types.GGML_OP_RESHAPE,
        ggml.types.GGML_OP_VIEW,
        ggml.types.GGML_OP_TRANSPOSE,
        ggml.types.GGML_OP_PERMUTE,
        => return true,
        ggml.types.GGML_OP_CONCAT => {
            const src0_type = srcOf(op, 0).type;
            const src1_type = srcOf(op, 1).type;
            if (src0_type != src1_type or src0_type != op.type) {
                return false;
            }
            switch (src0_type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                ggml.types.GGML_TYPE_I8,
                ggml.types.GGML_TYPE_I16,
                ggml.types.GGML_TYPE_I32,
                ggml.types.GGML_TYPE_I64,
                => return true,
                ggml.types.GGML_TYPE_BF16 => return has_bfloat,
                ggml.types.GGML_TYPE_Q4_0,
                ggml.types.GGML_TYPE_Q4_1,
                ggml.types.GGML_TYPE_Q5_0,
                ggml.types.GGML_TYPE_Q5_1,
                ggml.types.GGML_TYPE_Q8_0,
                => return true,
                else => return false,
            }
        },
        ggml.types.GGML_OP_ADD,
        ggml.types.GGML_OP_SUB,
        ggml.types.GGML_OP_MUL,
        ggml.types.GGML_OP_DIV,
        ggml.types.GGML_OP_ADD_ID,
        => return rows(srcOf(op, 0)) and rows(srcOf(op, 1)) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16) and (srcOf(op, 0).type == srcOf(op, 1).type),
        ggml.types.GGML_OP_ACC => return rows(srcOf(op, 0)) and rows(srcOf(op, 1)) and srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_REPEAT,
        ggml.types.GGML_OP_CONV_TRANSPOSE_1D,
        => return true,
        ggml.types.GGML_OP_CONV_TRANSPOSE_2D => return cont(srcOf(op, 0)) and cont(srcOf(op, 1)) and
            (srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F32) and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_COL2IM_1D => return (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_BF16) and
            op.type == srcOf(op, 0).type and
            cont(srcOf(op, 0)) and
            cont(op),
        ggml.types.GGML_OP_CONV_3D => return cont(srcOf(op, 0)) and
            cont(srcOf(op, 1)) and
            (srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F32) and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_SUM => return has_simdgroup_reduction and cont(srcOf(op, 0)),
        ggml.types.GGML_OP_TRI => return rows(srcOf(op, 0)),
        ggml.types.GGML_OP_SUM_ROWS,
        ggml.types.GGML_OP_CUMSUM,
        ggml.types.GGML_OP_MEAN,
        ggml.types.GGML_OP_SOFT_MAX,
        ggml.types.GGML_OP_L2_NORM,
        => return has_simdgroup_reduction and rows(srcOf(op, 0)),
        ggml.types.GGML_OP_GROUP_NORM => return has_simdgroup_reduction and
            srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32 and
            rows(srcOf(op, 0)),
        ggml.types.GGML_OP_COUNT_EQUAL => return has_simdgroup_reduction and
            srcOf(op, 0).type == ggml.types.GGML_TYPE_I32 and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_I32 and
            op.type == ggml.types.GGML_TYPE_I64,
        ggml.types.GGML_OP_ARGMAX => return has_simdgroup_reduction,
        ggml.types.GGML_OP_NORM => return has_simdgroup_reduction and (rows(srcOf(op, 0))),
        ggml.types.GGML_OP_RMS_NORM => return has_simdgroup_reduction and srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and (rows(srcOf(op, 0))),
        ggml.types.GGML_OP_ROPE,
        ggml.types.GGML_OP_ROPE_BACK,
        => return ggml.ops.ggml_rope_get_truncate(op) and (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16),
        ggml.types.GGML_OP_IM2COL => return cont(srcOf(op, 1)) and srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and (op.type == ggml.types.GGML_TYPE_F16 or op.type == ggml.types.GGML_TYPE_F32),
        ggml.types.GGML_OP_CONV_2D => return cont(srcOf(op, 0)) and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32 and
            (srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F32),
        ggml.types.GGML_OP_CONV_2D_DW => return srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32 and
            (srcOf(op, 0).type == ggml.types.GGML_TYPE_F16 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F32),
        ggml.types.GGML_OP_UPSCALE => return srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_POOL_1D => return cont(srcOf(op, 0)) and srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_POOL_2D => return srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_PAD,
        ggml.types.GGML_OP_PAD_REFLECT_1D,
        ggml.types.GGML_OP_TIMESTEP_EMBEDDING,
        => return srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_LEAKY_RELU => return srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 or srcOf(op, 0).type == ggml.types.GGML_TYPE_F16,
        ggml.types.GGML_OP_ARGSORT,
        ggml.types.GGML_OP_TOP_K,
        ggml.types.GGML_OP_ARANGE,
        => return true,
        ggml.types.GGML_OP_ROLL => return cont(srcOf(op, 0)),
        ggml.types.GGML_OP_FLASH_ATTN_EXT => {
            if (ggml.impl.flashAttnExtHasBias(op)) {
                return false;
            }
            // K/V row lists (ggml_flash_attn_ext_rows): one list of cache rows per q slice
            if (op.src[5] != null) {
                const kv_rows = srcOf(op, 5);

                if (kv_rows.type != ggml.types.GGML_TYPE_I32 or
                    !cont(kv_rows) or
                    kv_rows.ne[2] != 1 or kv_rows.ne[3] != 1 or
                    kv_rows.ne[1] != srcOf(op, 0).ne[3] or
                    op.src[3] == null or srcOf(op, 1).ne[3] != 1 or srcOf(op, 2).ne[3] != 1)
                {
                    return false;
                }

                // the non-vec kernels attend over a contiguous F16 copy of the referenced rows:
                // - F16 K/V is gathered directly
                // - quantized K/V is first dequantized with kernel_flash_attn_ext_kv_*_f16
                // - other types keep attending to the whole cache (dense mask)
                switch (srcOf(op, 1).type) {
                    ggml.types.GGML_TYPE_F16,
                    ggml.types.GGML_TYPE_Q4_0,
                    ggml.types.GGML_TYPE_Q4_1,
                    ggml.types.GGML_TYPE_Q5_0,
                    ggml.types.GGML_TYPE_Q5_1,
                    ggml.types.GGML_TYPE_Q8_0,
                    => {},
                    else => return false,
                }

                // the row gather copies F16 values in groups of 4
                if (@rem(srcOf(op, 2).ne[0], 4) != 0) {
                    return false;
                }
            }
            // for new head sizes, add checks here
            switch (srcOf(op, 0).ne[0]) {
                32, 40, 48, 64, 72, 80, 96, 112, 128, 192, 256, 320, 512, 576 => {},
                else => return false,
            }
            // the kernels exist for K == V and for these K > V pairs only
            const dk = srcOf(op, 1).ne[0];
            const dv = srcOf(op, 2).ne[0];
            if (dk != dv and
                !(dk == 96 and dv == 64) and
                !(dk == 128 and dv == 96) and
                !(dk == 192 and dv == 128) and
                !(dk == 320 and dv == 256) and
                !(dk == 576 and dv == 512))
            {
                return false;
            }
            if (srcOf(op, 1).type != srcOf(op, 2).type) {
                return false;
            }
            switch (srcOf(op, 1).type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                ggml.types.GGML_TYPE_Q8_0,
                ggml.types.GGML_TYPE_Q4_0,
                ggml.types.GGML_TYPE_Q4_1,
                ggml.types.GGML_TYPE_Q5_0,
                ggml.types.GGML_TYPE_Q5_1,
                => {},
                ggml.types.GGML_TYPE_BF16 => {
                    if (!has_bfloat) {
                        return false;
                    }
                },
                else => return false,
            }
            return has_simdgroup_mm; // TODO: over-restricted for vec-kernels
        },
        ggml.types.GGML_OP_LIGHTNING_INDEXER => {
            if (srcOf(op, 0).ne[0] != ggml.metal.impl_c.OP_LIGHTNING_INDEXER_DK) {
                return false;
            }
            if (!has_simdgroup_mm or
                srcOf(op, 0).type != ggml.types.GGML_TYPE_F32 or
                srcOf(op, 2).type != ggml.types.GGML_TYPE_F32 or
                srcOf(op, 3).type != ggml.types.GGML_TYPE_F16 or
                op.type != ggml.types.GGML_TYPE_F32 or
                !rows(srcOf(op, 0)) or
                !rows(srcOf(op, 1)) or
                !rows(srcOf(op, 2)) or
                !rows(srcOf(op, 3)))
            {
                return false;
            }
            switch (srcOf(op, 1).type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                ggml.types.GGML_TYPE_Q4_0,
                ggml.types.GGML_TYPE_Q4_1,
                ggml.types.GGML_TYPE_Q5_0,
                ggml.types.GGML_TYPE_Q5_1,
                ggml.types.GGML_TYPE_Q8_0,
                => return true,
                ggml.types.GGML_TYPE_BF16 => return has_bfloat,
                else => return false,
            }
        },
        ggml.types.GGML_OP_DSV4_HC_COMB => return has_simdgroup_reduction and
            srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 2).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 0).ne[0] == 24 and
            srcOf(op, 1).ne[0] >= 3 and
            srcOf(op, 2).ne[0] == 24 and
            rows(srcOf(op, 0)) and
            rows(srcOf(op, 1)) and
            rows(srcOf(op, 2)),
        ggml.types.GGML_OP_DSV4_HC_PRE => return has_simdgroup_reduction and
            srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            op.type == ggml.types.GGML_TYPE_F32 and
            rows(srcOf(op, 0)) and
            rows(srcOf(op, 1)),
        ggml.types.GGML_OP_DSV4_HC_POST => return has_simdgroup_reduction and
            srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 2).type == ggml.types.GGML_TYPE_F32 and
            (op.src[3] == null or srcOf(op, 3).type == ggml.types.GGML_TYPE_F32) and
            op.type == ggml.types.GGML_TYPE_F32 and
            srcOf(op, 1).ne[1] == 4 and
            srcOf(op, 2).ne[0] == 4 and
            (op.src[3] == null or (srcOf(op, 3).ne[0] == 4 and srcOf(op, 3).ne[1] == 4)) and
            rows(srcOf(op, 0)) and
            rows(srcOf(op, 1)) and
            rows(srcOf(op, 2)) and
            (op.src[3] == null or rows(srcOf(op, 3))),
        ggml.types.GGML_OP_TOP_K_MASK => return (op.type == ggml.types.GGML_TYPE_F16 or op.type == ggml.types.GGML_TYPE_F32) and
            srcOf(op, 0).type == op.type and
            srcOf(op, 0).nb[0] == ggml.types.ggml_type_size(srcOf(op, 0).type) and
            op.nb[0] == ggml.types.ggml_type_size(op.type) and
            srcOf(op, 1).type == ggml.types.GGML_TYPE_I32 and
            (op.src[2] == null or srcOf(op, 2).type == ggml.types.GGML_TYPE_F32) and
            (op.src[3] == null or srcOf(op, 3).type == ggml.types.GGML_TYPE_I32) and
            (op.src[4] == null or srcOf(op, 4).type == ggml.types.GGML_TYPE_I32),
        ggml.types.GGML_OP_SSM_SCAN => return has_simdgroup_reduction,
        ggml.types.GGML_OP_SSM_CONV => return has_simdgroup_reduction,
        ggml.types.GGML_OP_RWKV_WKV6,
        ggml.types.GGML_OP_RWKV_WKV7,
        => return true,
        ggml.types.GGML_OP_GATED_DELTA_NET => return has_simdgroup_reduction and @rem(srcOf(op, 2).ne[0], 32) == 0,
        ggml.types.GGML_OP_SOLVE_TRI => return has_simdgroup_reduction and srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_MUL_MAT => {
            if (!supportsMulMatSrc1Prec(op, dev.props.has_bfloat)) {
                return false;
            }
            // the FWHT kernels read an F16 source directly; every other F16 src1 path
            // still goes through ggml_metal_supports_mul_mat_op
            if (srcOf(op, 0).type == ggml.types.GGML_TYPE_F32 and srcOf(op, 1).type == ggml.types.GGML_TYPE_F16 and
                ggml.metal.common.ggml_metal_op_mul_mat_use_fwht(op, dev.props.max_theadgroup_memory_size))
            {
                return has_simdgroup_reduction;
            }
            return supportsMulMatOp(has_simdgroup_reduction, op, true, ggml.metal.common.ggml_metal_op_mul_mat_use_mm(op, has_simdgroup_mm));
        },
        ggml.types.GGML_OP_MUL_MAT_ID => {
            if (!supportsMulMatSrc1Prec(op, dev.props.has_bfloat)) {
                return false;
            }
            return supportsMulMatOp(has_simdgroup_reduction, op, false, ggml.metal.common.ggml_metal_op_mul_mat_id_use_mm(op, has_simdgroup_mm));
        },
        ggml.types.GGML_OP_SET,
        ggml.types.GGML_OP_CPY,
        ggml.types.GGML_OP_DUP,
        ggml.types.GGML_OP_CONT,
        => switch (srcOf(op, 0).type) {
            ggml.types.GGML_TYPE_F32 => switch (op.type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                ggml.types.GGML_TYPE_BF16,
                ggml.types.GGML_TYPE_Q8_0,
                ggml.types.GGML_TYPE_Q1_0,
                ggml.types.GGML_TYPE_Q2_0,
                ggml.types.GGML_TYPE_Q4_0,
                ggml.types.GGML_TYPE_Q4_1,
                ggml.types.GGML_TYPE_Q5_0,
                ggml.types.GGML_TYPE_Q5_1,
                ggml.types.GGML_TYPE_IQ4_NL,
                ggml.types.GGML_TYPE_TQ2_0,
                ggml.types.GGML_TYPE_I32,
                => return true,
                else => return false,
            },
            ggml.types.GGML_TYPE_F16 => switch (op.type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                => return true,
                else => return false,
            },
            ggml.types.GGML_TYPE_BF16 => switch (op.type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_BF16,
                => return true,
                else => return false,
            },
            ggml.types.GGML_TYPE_Q1_0,
            ggml.types.GGML_TYPE_Q2_0,
            ggml.types.GGML_TYPE_Q4_0,
            ggml.types.GGML_TYPE_Q4_1,
            ggml.types.GGML_TYPE_Q5_0,
            ggml.types.GGML_TYPE_Q5_1,
            ggml.types.GGML_TYPE_Q8_0,
            ggml.types.GGML_TYPE_TQ2_0,
            ggml.types.GGML_TYPE_NVFP4,
            => switch (op.type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                => return true,
                else => return false,
            },
            ggml.types.GGML_TYPE_I32 => return op.type == ggml.types.GGML_TYPE_F32 or op.type == ggml.types.GGML_TYPE_I32,
            else => return false,
        },
        ggml.types.GGML_OP_GET_ROWS => return srcOf(op, 0).type != ggml.types.GGML_TYPE_TQ1_0 and
            srcOf(op, 0).type != ggml.types.GGML_TYPE_F8_E4M3,
        ggml.types.GGML_OP_SET_ROWS => {
            if (srcOf(op, 0).type == ggml.types.GGML_TYPE_F16) {
                return op.type == ggml.types.GGML_TYPE_F16;
            }

            if (srcOf(op, 0).type != ggml.types.GGML_TYPE_F32) {
                return false;
            }

            switch (op.type) {
                ggml.types.GGML_TYPE_F32,
                ggml.types.GGML_TYPE_F16,
                ggml.types.GGML_TYPE_BF16,
                ggml.types.GGML_TYPE_Q8_0,
                ggml.types.GGML_TYPE_Q4_0,
                ggml.types.GGML_TYPE_Q4_1,
                ggml.types.GGML_TYPE_Q5_0,
                ggml.types.GGML_TYPE_Q5_1,
                ggml.types.GGML_TYPE_IQ4_NL,
                ggml.types.GGML_TYPE_TQ2_0,
                => return true,
                else => return false,
            }
        },
        ggml.types.GGML_OP_DIAG => return srcOf(op, 0).type == ggml.types.GGML_TYPE_F32,
        ggml.types.GGML_OP_OPT_STEP_ADAMW,
        ggml.types.GGML_OP_OPT_STEP_SGD,
        => return has_simdgroup_reduction,
        else => return false,
    }
}

/// Ports `ggml_metal_device_get_props` (ggml-metal-device.m:2054 @1579b0254).
pub fn ggml_metal_device_get_props(dev: *ggml.metal.device_c.Device) callconv(.c) *const ggml.metal.device_c.DeviceProps {
    return &deviceOf(dev).props;
}

/// Ports `ggml_metal_device_get_fusion_info` (ggml-metal-device.m:2062
/// @1579b0254).
pub fn ggml_metal_device_get_fusion_info(dev: *ggml.metal.device_c.Device) callconv(.c) ?*ggml.metal.fusion.Info {
    return deviceOf(dev).finfo;
}

// -----------------------------------------------------------------------------
// Device buffers

/// Ports `GGML_METAL_MAX_BUFFERS` (ggml-metal-device.m:2071 @1579b0254): the
/// most memory buffers one can map to the device.
const max_buffers = 64;

/// Ports `struct ggml_metal_buffer_wrapper` (ggml-metal-device.m:2073
/// @1579b0254).
const BufferWrapper = struct {
    data: ?*anyopaque = null,
    size: usize = 0,

    metal: stdlib.objc.Id = null,
};

/// Ports `struct ggml_metal_buffer` (ggml-metal-device.m:2080 @1579b0254).
const Buffer = struct {
    all_data: ?*anyopaque = null,
    all_size: usize = 0,

    /// False when the Metal buffer is in private GPU memory, not shared
    /// with the host.
    is_shared: bool = false,
    owned: bool = false,

    /// Several only to work around the maximum buffer size with mmap.
    n_buffers: c_int = 0,
    buffers: [max_buffers]BufferWrapper = @splat(.{}),

    use_residency_sets: bool = false,

    /// Optional `MTLResidencySet`.
    rset: stdlib.objc.Id = null,

    dev: *ggml.metal.device_c.Device,
};

fn bufferOf(b: *ggml.metal.device_c.Buffer) *Buffer {
    return @ptrCast(@alignCast(b));
}

fn deviceObj(buf: *const Buffer) stdlib.objc.Id {
    return deviceOf(buf.dev).mtl_device;
}

fn deviceQueue(buf: *const Buffer) stdlib.objc.Id {
    return deviceOf(buf.dev).mtl_queue;
}

/// Ports `ggml_metal_log_allocated_size` (ggml-metal-device.m:2102
/// @1579b0254).
fn logAllocatedSize(device: stdlib.objc.Id, size_aligned: usize) void {
    if (!osx_or_ios) return;
    const mib = 1024.0 * 1024.0;
    const cur = stdlib.objc.msgSend(usize, device, "currentAllocatedSize", .{});
    const max = stdlib.objc.msgSend(u64, device, "recommendedMaxWorkingSetSize", .{});
    ggml.impl.logDebug("%s: allocated buffer, size = %8.2f MiB, (%8.2f / %8.2f)\n", .{
        "ggml_metal_log_allocated_size",
        @as(f64, @floatFromInt(size_aligned)) / mib,
        @as(f64, @floatFromInt(cur)) / mib,
        @as(f64, @floatFromInt(max)) / mib,
    });

    if (cur > max) {
        ggml.impl.logWarn("%s: warning: current allocated size is greater than the recommended max working set size\n", .{"ggml_metal_log_allocated_size"});
    }
}

/// Ports `ggml_metal_buffer_rset_init` (ggml-metal-device.m:2128 @1579b0254).
fn bufferRsetInit(buf: *Buffer) bool {
    buf.rset = null;

    if (!buf.use_residency_sets) {
        return true;
    }

    if (has_residency_sets) {
        const desc = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLResidencySetDescriptor"), "alloc", .{}), "init", .{});
        stdlib.objc.msgSend(void, desc, "setLabel:", .{stdlib.objc.stringWithUTF8String("ggml_metal")});
        stdlib.objc.msgSend(void, desc, "setInitialCapacity:", .{toNSUInteger(buf.n_buffers)});

        var err: stdlib.objc.Id = null;
        buf.rset = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(buf), "newResidencySetWithDescriptor:error:", .{ desc, &err });
        if (err != null) {
            ggml.impl.logError("%s: error: %s\n", .{ "ggml_metal_buffer_rset_init", stdlib.objc.describe(err) });
            stdlib.objc.release(desc);
            return false;
        }

        stdlib.objc.release(desc);

        for (0..@intCast(buf.n_buffers)) |i| {
            stdlib.objc.msgSend(void, buf.rset, "addAllocation:", .{buf.buffers[i].metal});
        }

        stdlib.objc.msgSend(void, buf.rset, "commit", .{});
        stdlib.objc.msgSend(void, buf.rset, "requestResidency", .{});

        return true;
    }

    return true;
}

/// Ports `ggml_metal_buffer_rset_free` (ggml-metal-device.m:2166 @1579b0254).
fn bufferRsetFree(buf: *Buffer) void {
    if (!has_residency_sets) return;
    if (buf.rset != null) {
        stdlib.objc.msgSend(void, buf.rset, "endResidency", .{});
        stdlib.objc.msgSend(void, buf.rset, "removeAllAllocations", .{});
        stdlib.objc.msgSend(void, buf.rset, "commit", .{});
        stdlib.objc.release(buf.rset);
    }
}

/// Ports `ggml_metal_host_malloc` (ggml-metal-device.m:2181 @1579b0254).
fn hostMalloc(n: usize) ?*anyopaque {
    var data: usize = 0;

    const err = stdlib.libc.vm_allocate(std.c.mach_task_self(), &data, n, vm_flags_anywhere);
    if (err != kern_success) {
        ggml.impl.logError("%s: error: vm_allocate failed\n", .{"ggml_metal_host_malloc"});
        return null;
    }

    return @ptrFromInt(data);
}

/// `VM_FLAGS_ANYWHERE`, `KERN_SUCCESS` (`<mach/vm_statistics.h>`,
/// `<mach/kern_return.h>`).
const vm_flags_anywhere: c_int = 1;
const kern_success: c_int = 0;

/// `sysconf(_SC_PAGESIZE)`.
fn pageSize() usize {
    return @intCast(std.c.sysconf(@backingInt(std.c._SC.PAGESIZE)));
}

/// Ports `ggml_metal_buffer_init` (ggml-metal-device.m:2193 @1579b0254).
pub fn ggml_metal_buffer_init(dev: *ggml.metal.device_c.Device, size: usize, shared_in: bool) callconv(.c) ?*ggml.metal.device_c.Buffer {
    const res = std.heap.c_allocator.create(Buffer) catch return null;
    res.* = .{ .dev = dev };

    const size_page = pageSize();

    var size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const props_dev = ggml_metal_device_get_props(dev);

    const shared = shared_in and props_dev.use_shared_buffers;

    // allocate shared buffer if the device supports it and it is required by the buffer type
    if (shared) {
        res.all_data = hostMalloc(size_aligned);
        res.is_shared = true;
    } else {
        // use virtual address
        res.all_data = @ptrFromInt(deviceOf(dev).addr_virt.fetchAdd(size_aligned, .monotonic));
        res.is_shared = false;
    }
    res.all_size = size_aligned;

    res.owned = true;

    res.n_buffers = 1;

    if (res.all_data != null) {
        res.buffers[0].size = size;
        res.buffers[0].metal = null;

        if (size_aligned > 0) {
            if (props_dev.use_shared_buffers and shared) {
                res.buffers[0].metal = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(res), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ res.all_data, size_aligned, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });
            } else {
                res.buffers[0].metal = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(res), "newBufferWithLength:options:", .{ size_aligned, mtl.ResourceStorageModePrivate });
            }
        }

        res.buffers[0].data = res.all_data;
    }

    if (size_aligned > 0 and (res.all_data == null or res.buffers[0].metal == null)) {
        ggml.impl.logError("%s: error: failed to allocate buffer, size = %8.2f MiB\n", .{ "ggml_metal_buffer_init", @as(f64, @floatFromInt(size_aligned)) / 1024.0 / 1024.0 });
        std.heap.c_allocator.destroy(res);
        return null;
    }

    res.use_residency_sets = props_dev.use_residency_sets;

    if (!bufferRsetInit(res)) {
        ggml.impl.logError("%s: error: failed to initialize residency set\n", .{"ggml_metal_buffer_init"});
        std.heap.c_allocator.destroy(res);
        return null;
    }

    ggml_metal_device_rsets_add(dev, res.rset);

    return @ptrCast(res);
}

/// Ports `ggml_metal_buffer_map` (ggml-metal-device.m:2263 @1579b0254).
pub fn ggml_metal_buffer_map(dev: *ggml.metal.device_c.Device, ptr_in: ?*anyopaque, size_in: usize, max_tensor_size: usize) callconv(.c) ?*ggml.metal.device_c.Buffer {
    const res = std.heap.c_allocator.create(Buffer) catch return null;
    res.* = .{ .dev = dev };

    res.all_data = ptr_in;
    res.all_size = size_in;

    res.is_shared = true;
    res.owned = false;

    res.n_buffers = 0;

    const size_page = pageSize();

    // page-align the data ptr
    var ptr = @intFromPtr(ptr_in);
    var size = size_in;
    {
        const offs = ptr % size_page;
        ptr = ptr -% offs;
        size += offs;
    }

    var size_aligned = size;
    if ((size_aligned % size_page) != 0) {
        size_aligned += (size_page - (size_aligned % size_page));
    }

    const props_dev = ggml_metal_device_get_props(dev);

    // the buffer fits into the max buffer size allowed by the device
    if (size_aligned <= props_dev.max_buffer_size) {
        const nb: usize = @intCast(res.n_buffers);
        res.buffers[nb].data = @ptrFromInt(ptr);
        res.buffers[nb].size = size;
        res.buffers[nb].metal = null;

        if (size_aligned > 0) {
            res.buffers[nb].metal = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(res), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ @as(?*anyopaque, @ptrFromInt(ptr)), size_aligned, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

            if (res.buffers[nb].metal == null) {
                ggml.impl.logError("%s: error: failed to allocate buffer, size = %8.2f MiB\n", .{ "ggml_metal_buffer_map", @as(f64, @floatFromInt(size_aligned)) / 1024.0 / 1024.0 });
                std.heap.c_allocator.destroy(res);
                return null;
            }
        }

        logAllocatedSize(deviceObj(res), size_aligned);

        res.n_buffers += 1;
    } else {
        // this overlap between the views will guarantee that the tensor with the maximum size will fully fit into
        // one of the views
        const size_ovlp = ((max_tensor_size + size_page - 1) / size_page + 1) * size_page; // round-up 2 pages just in case
        const size_step = props_dev.max_buffer_size - size_ovlp;
        const size_view = props_dev.max_buffer_size;

        var i: usize = 0;
        while (i < size) : (i += size_step) {
            const size_step_aligned = if (i + size_view <= size) size_view else (size_aligned - i);

            const nb: usize = @intCast(res.n_buffers);
            res.buffers[nb].data = @ptrFromInt(ptr + i);
            res.buffers[nb].size = size_step_aligned;
            res.buffers[nb].metal = null;

            if (size_step_aligned > 0) {
                res.buffers[nb].metal = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(res), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ @as(?*anyopaque, @ptrFromInt(ptr + i)), size_step_aligned, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

                if (res.buffers[nb].metal == null) {
                    ggml.impl.logError("%s: error: failed to allocate buffer, size = %8.2f MiB\n", .{ "ggml_metal_buffer_map", @as(f64, @floatFromInt(size_step_aligned)) / 1024.0 / 1024.0 });
                    std.heap.c_allocator.destroy(res);
                    return null;
                }
            }

            logAllocatedSize(deviceObj(res), size_step_aligned);

            if (i + size_step < size) {
                ggml.impl.logInfo("\n", .{});
            }

            res.n_buffers += 1;
        }
    }

    res.use_residency_sets = props_dev.use_residency_sets;

    if (!bufferRsetInit(res)) {
        ggml.impl.logError("%s: error: failed to initialize residency set\n", .{"ggml_metal_buffer_map"});
        std.heap.c_allocator.destroy(res);
        return null;
    }

    ggml_metal_device_rsets_add(dev, res.rset);

    return @ptrCast(res);
}

/// Ports `ggml_metal_buffer_free` (ggml-metal-device.m:2358 @1579b0254).
pub fn ggml_metal_buffer_free(buf_h: *ggml.metal.device_c.Buffer) callconv(.c) void {
    const buf = bufferOf(buf_h);
    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);

        ggml_metal_device_rsets_rm(buf.dev, buf.rset);

        for (0..@intCast(buf.n_buffers)) |i| {
            stdlib.objc.release(buf.buffers[i].metal);
        }

        bufferRsetFree(buf);
    }

    if (buf.is_shared and buf.owned) {
        _ = std.c.vm_deallocate(std.c.mach_task_self(), @intFromPtr(buf.all_data), buf.all_size);
    }

    std.heap.c_allocator.destroy(buf);
}

/// Ports `ggml_metal_buffer_get_base` (ggml-metal-device.m:2376 @1579b0254).
pub fn ggml_metal_buffer_get_base(buf: *ggml.metal.device_c.Buffer) callconv(.c) ?*anyopaque {
    return bufferOf(buf).all_data;
}

/// Ports `ggml_metal_buffer_is_shared` (ggml-metal-device.m:2380 @1579b0254).
pub fn ggml_metal_buffer_is_shared(buf: *ggml.metal.device_c.Buffer) callconv(.c) bool {
    return bufferOf(buf).is_shared;
}

/// `[queue commandBufferWithUnretainedReferences]`, a blit encoder on it,
/// `encode` run on the encoder, then `endEncoding`, `commit` and
/// `waitUntilCompleted`: the synchronous blits of the buffer functions.
fn blitAndWait(queue: stdlib.objc.Id, encode: anytype) void {
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBufferWithUnretainedReferences", .{});

    {
        const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

        encode.run(encoder);

        stdlib.objc.msgSend(void, encoder, "endEncoding", .{});
    }

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});
    stdlib.objc.msgSend(void, cmd_buf, "waitUntilCompleted", .{});
}

/// `[encoder copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:]`.
fn blitCopy(encoder: stdlib.objc.Id, src: stdlib.objc.Id, src_offs: usize, dst: stdlib.objc.Id, dst_offs: usize, size: usize) void {
    stdlib.objc.msgSend(void, encoder, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ src, src_offs, dst, dst_offs, size });
}

/// `[encoder fillBuffer:range:value:]`.
fn blitFill(encoder: stdlib.objc.Id, buf: stdlib.objc.Id, offs: usize, size: usize, value: u8) void {
    stdlib.objc.msgSend(void, encoder, "fillBuffer:range:value:", .{ buf, stdlib.objc.NSRange{ .location = offs, .length = size }, value });
}

/// Ports `ggml_metal_buffer_memset_tensor` (ggml-metal-device.m:2384
/// @1579b0254).
pub fn ggml_metal_buffer_memset_tensor(buf_h: *ggml.metal.device_c.Buffer, tensor: *ggml.types.ggml_tensor, value: u8, offset: usize, size: usize) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        @memset(@as([*]u8, @ptrCast(tensor.data.?))[offset..][0..size], value);
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    // dst
    var bid_dst = ggml_metal_buffer_get_id(buf_h, tensor);
    bid_dst.offs += offset;

    blitAndWait(deviceQueue(buf), struct {
        bid: ggml.metal.device_c.BufferId,
        size: usize,
        value: u8,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            blitFill(encoder, self.bid.metal, self.bid.offs, self.size, self.value);
        }
    }{ .bid = bid_dst, .size = size, .value = value });
}

/// The block literal `ggml_metal_buffer_set_tensor` hands `addCompletedHandler`
/// (ggml-metal-device.m:2450 @1579b0254): it captures the semaphore.
const SignalBlock = stdlib.objc.Literal(extern struct { semaphore: stdlib.libc.dispatch_object_t });

/// The handler's body: `dispatch_semaphore_signal(completion_semaphore)`.
fn signalInvoke(block: *const SignalBlock, cb: stdlib.objc.Id) callconv(.c) void {
    _ = cb;
    _ = stdlib.libc.dispatch_semaphore_signal(block.captures.semaphore);
}

/// The copy helper clang emits for the block: retains the semaphore.
fn signalCopy(dst: *anyopaque, src: *const anyopaque) callconv(.c) void {
    const d: *SignalBlock = @ptrCast(@alignCast(dst));
    const s: *const SignalBlock = @ptrCast(@alignCast(src));
    stdlib.objc._Block_object_assign(@ptrCast(&d.captures.semaphore), s.captures.semaphore, stdlib.objc.block_field_is_object);
}

/// The dispose helper clang emits for the block: releases the semaphore.
fn signalDispose(src: *const anyopaque) callconv(.c) void {
    const s: *const SignalBlock = @ptrCast(@alignCast(src));
    stdlib.objc._Block_object_dispose(s.captures.semaphore, stdlib.objc.block_field_is_object);
}

const signal_descriptor: stdlib.objc.BlockDescriptor = .{
    .size = @sizeOf(SignalBlock),
    .copy = signalCopy,
    .dispose = signalDispose,
    .signature = "v16@?0@\"<MTLCommandBuffer>\"8",
};

/// Ports `ggml_metal_buffer_set_tensor` (ggml-metal-device.m:2412 @1579b0254).
pub fn ggml_metal_buffer_set_tensor(buf_h: *ggml.metal.device_c.Buffer, tensor: *ggml.types.ggml_tensor, data: ?*const anyopaque, offset: usize, size: usize) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        @memcpy(@as([*]u8, @ptrCast(tensor.data.?))[offset..][0..size], @as([*]const u8, @ptrCast(data.?))[0..size]);
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    // src
    const data_ptr: ?*anyopaque = @constCast(data); // "const cast" the src data
    const buf_src = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(buf), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ data_ptr, size, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

    ggml.impl.assert(buf_src != null, "buf_src");

    // dst
    var bid_dst = ggml_metal_buffer_get_id(buf_h, tensor);
    bid_dst.offs += offset;

    // note: for experimentation purposes, here we use a semaphore to wait for the copy to complete
    //       this is alternative to waitUntilCompleted, which should be faster, but don't seem to make much difference
    const completion_semaphore = stdlib.libc.dispatch_semaphore_create(0).?;

    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, deviceQueue(buf), "commandBufferWithUnretainedReferences", .{});

    {
        const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

        blitCopy(encoder, buf_src, 0, bid_dst.metal, bid_dst.offs, size);

        stdlib.objc.msgSend(void, encoder, "endEncoding", .{});
    }

    var handler: SignalBlock = .{
        .flags = stdlib.objc.block_has_copy_dispose | stdlib.objc.block_has_signature,
        .invoke = @ptrCast(&signalInvoke),
        .descriptor = &signal_descriptor,
        .captures = .{ .semaphore = completion_semaphore },
    };
    stdlib.objc.msgSend(void, cmd_buf, "addCompletedHandler:", .{@as(*anyopaque, @ptrCast(&handler))});

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    _ = stdlib.libc.dispatch_semaphore_wait(completion_semaphore, stdlib.libc.DISPATCH_TIME_FOREVER);
    stdlib.libc.dispatch_release(completion_semaphore);

    stdlib.objc.release(buf_src);
}

/// Ports `ggml_metal_buffer_get_tensor` (ggml-metal-device.m:2468 @1579b0254).
pub fn ggml_metal_buffer_get_tensor(buf_h: *ggml.metal.device_c.Buffer, tensor: *const ggml.types.ggml_tensor, data: ?*anyopaque, offset: usize, size: usize) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        @memcpy(@as([*]u8, @ptrCast(data.?))[0..size], @as([*]const u8, @ptrCast(tensor.data.?))[offset..][0..size]);
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    // src
    var bid_src = ggml_metal_buffer_get_id(buf_h, tensor);
    bid_src.offs += offset;

    // dst
    const buf_dst = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(buf), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ data, size, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

    ggml.impl.assert(buf_dst != null, "buf_dst");

    blitAndWait(deviceQueue(buf), struct {
        src: ggml.metal.device_c.BufferId,
        dst: stdlib.objc.Id,
        size: usize,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            blitCopy(encoder, self.src.metal, self.src.offs, self.dst, 0, self.size);
        }
    }{ .src = bid_src, .dst = buf_dst, .size = size });

    stdlib.objc.release(buf_dst);
}

/// Ports `ggml_metal_buffer_data_span` (ggml-metal-device.m:2508 @1579b0254).
fn bufferDataSpan(data: [*c]const ?*const anyopaque, sizes: [*c]const usize, n_tensors: usize, min_data: *usize, max_data: *usize) bool {
    var found = false;

    for (0..n_tensors) |i| {
        if (sizes[i] == 0) {
            continue;
        }

        const start = @intFromPtr(data[i]);
        const end = start + sizes[i];
        if (!found) {
            min_data.* = start;
            max_data.* = end;
            found = true;
        } else {
            if (start < min_data.*) {
                min_data.* = start;
            }
            if (end > max_data.*) {
                max_data.* = end;
            }
        }
    }

    return found;
}

/// `t->view_src ? t->view_src->buffer : t->buffer`, then its context: the
/// Metal buffer a tensor lives in.
fn tensorBuffer(t: *const ggml.types.ggml_tensor) *ggml.metal.device_c.Buffer {
    const b = if (t.view_src != null) t.view_src.*.buffer else t.buffer;
    return @ptrCast(ggml.impl.one(ggml.backend.ggml_backend_buffer, b).context.?);
}

/// Ports `ggml_metal_buffer_set_tensor_n` (ggml-metal-device.m:2535
/// @1579b0254).
pub fn ggml_metal_buffer_set_tensor_n(buf_h: *ggml.metal.device_c.Buffer, tensors: [*c]const [*c]ggml.types.ggml_tensor, data: [*c]const ?*const anyopaque, offsets: [*c]const usize, sizes: [*c]const usize, n_tensors: usize) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        for (0..n_tensors) |i| {
            if (sizes[i] == 0) {
                continue;
            }
            const t = ggml.impl.one(ggml.types.ggml_tensor, tensors[i]);
            @memcpy(@as([*]u8, @ptrCast(t.data.?))[offsets[i]..][0..sizes[i]], @as([*]const u8, @ptrCast(data[i].?))[0..sizes[i]]);
        }
        return;
    }

    var min_data: usize = 0;
    var max_data: usize = 0;
    if (!bufferDataSpan(data, sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const buf_src = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(buf), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ @as(?*anyopaque, @ptrFromInt(min_data)), max_data - min_data, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

    ggml.impl.assert(buf_src != null, "buf_src");

    blitAndWait(deviceQueue(buf), struct {
        buf_src: stdlib.objc.Id,
        tensors: [*c]const [*c]ggml.types.ggml_tensor,
        data: [*c]const ?*const anyopaque,
        offsets: [*c]const usize,
        sizes: [*c]const usize,
        n_tensors: usize,
        min_data: usize,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            for (0..self.n_tensors) |i| {
                if (self.sizes[i] == 0) {
                    continue;
                }

                const t = ggml.impl.one(ggml.types.ggml_tensor, self.tensors[i]);
                var bid_dst = ggml_metal_buffer_get_id(tensorBuffer(t), t);
                bid_dst.offs += self.offsets[i];

                blitCopy(encoder, self.buf_src, @intFromPtr(self.data[i]) - self.min_data, bid_dst.metal, bid_dst.offs, self.sizes[i]);
            }
        }
    }{ .buf_src = buf_src, .tensors = tensors, .data = data, .offsets = offsets, .sizes = sizes, .n_tensors = n_tensors, .min_data = min_data });

    stdlib.objc.release(buf_src);
}

/// Ports `ggml_metal_buffer_get_tensor_n` (ggml-metal-device.m:2593
/// @1579b0254).
pub fn ggml_metal_buffer_get_tensor_n(buf_h: *ggml.metal.device_c.Buffer, tensors: [*c]const [*c]const ggml.types.ggml_tensor, data: [*c]const ?*anyopaque, offsets: [*c]const usize, sizes: [*c]const usize, n_tensors: usize) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        for (0..n_tensors) |i| {
            if (sizes[i] == 0) {
                continue;
            }
            const t = ggml.impl.one(ggml.types.ggml_tensor, @constCast(tensors[i]));
            @memcpy(@as([*]u8, @ptrCast(data[i].?))[0..sizes[i]], @as([*]const u8, @ptrCast(t.data.?))[offsets[i]..][0..sizes[i]]);
        }
        return;
    }

    var min_data: usize = 0;
    var max_data: usize = 0;
    if (!bufferDataSpan(@ptrCast(data), sizes, n_tensors, &min_data, &max_data)) {
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const buf_dst = stdlib.objc.msgSend(stdlib.objc.Id, deviceObj(buf), "newBufferWithBytesNoCopy:length:options:deallocator:", .{ @as(?*anyopaque, @ptrFromInt(min_data)), max_data - min_data, mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

    ggml.impl.assert(buf_dst != null, "buf_dst");

    blitAndWait(deviceQueue(buf), struct {
        buf_dst: stdlib.objc.Id,
        tensors: [*c]const [*c]const ggml.types.ggml_tensor,
        data: [*c]const ?*anyopaque,
        offsets: [*c]const usize,
        sizes: [*c]const usize,
        n_tensors: usize,
        min_data: usize,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            for (0..self.n_tensors) |i| {
                if (self.sizes[i] == 0) {
                    continue;
                }

                const t = ggml.impl.one(ggml.types.ggml_tensor, @constCast(self.tensors[i]));
                var bid_src = ggml_metal_buffer_get_id(tensorBuffer(t), t);
                bid_src.offs += self.offsets[i];

                blitCopy(encoder, bid_src.metal, bid_src.offs, self.buf_dst, @intFromPtr(self.data[i]) - self.min_data, self.sizes[i]);
            }
        }
    }{ .buf_dst = buf_dst, .tensors = tensors, .data = data, .offsets = offsets, .sizes = sizes, .n_tensors = n_tensors, .min_data = min_data });

    stdlib.objc.release(buf_dst);
}

/// Ports `ggml_metal_buffer_cpy_tensor` (ggml-metal-device.m:2650 @1579b0254).
pub fn ggml_metal_buffer_cpy_tensor(buf_dst_h: *ggml.metal.device_c.Buffer, src: *const ggml.types.ggml_tensor, dst: *ggml.types.ggml_tensor) callconv(.c) bool {
    const buf_dst = bufferOf(buf_dst_h);
    const buf_src_h: *ggml.metal.device_c.Buffer = @ptrCast(ggml.impl.one(ggml.backend.ggml_backend_buffer, src.buffer).context.?);
    const buf_src = bufferOf(buf_src_h);

    const size = ggml.types.ggml_nbytes(src);

    // if both buffers are shared, we can use memcpy directly
    if (buf_dst.is_shared and buf_src.is_shared) {
        @memcpy(@as([*]u8, @ptrCast(dst.data.?))[0..size], @as([*]const u8, @ptrCast(src.data.?))[0..size]);
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const bid_src = ggml_metal_buffer_get_id(buf_src_h, src);
    const bid_dst = ggml_metal_buffer_get_id(buf_dst_h, dst);

    if (bid_src.metal == null or bid_dst.metal == null) {
        return false;
    }

    blitAndWait(deviceQueue(buf_dst), struct {
        src: ggml.metal.device_c.BufferId,
        dst: ggml.metal.device_c.BufferId,
        size: usize,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            blitCopy(encoder, self.src.metal, self.src.offs, self.dst.metal, self.dst.offs, self.size);
        }
    }{ .src = bid_src, .dst = bid_dst, .size = size });

    return true;
}

/// Ports `ggml_metal_buffer_cpy_tensor_n` (ggml-metal-device.m:2691
/// @1579b0254).
pub fn ggml_metal_buffer_cpy_tensor_n(buf_dst_h: *ggml.metal.device_c.Buffer, srcs: [*c]const [*c]const ggml.types.ggml_tensor, dsts: [*c]const [*c]ggml.types.ggml_tensor, n_tensors: usize) callconv(.c) bool {
    const buf_dst = bufferOf(buf_dst_h);
    if (n_tensors == 0) {
        return true;
    }

    var all_shared = true;
    for (0..n_tensors) |i| {
        const buf_src = bufferOf(tensorBuffer(ggml.impl.one(ggml.types.ggml_tensor, @constCast(srcs[i]))));
        if (!buf_dst.is_shared or !buf_src.is_shared) {
            all_shared = false;
            break;
        }
    }

    if (all_shared) {
        for (0..n_tensors) |i| {
            const s = ggml.impl.one(ggml.types.ggml_tensor, @constCast(srcs[i]));
            const d = ggml.impl.one(ggml.types.ggml_tensor, dsts[i]);
            const n = ggml.types.ggml_nbytes(s);
            @memcpy(@as([*]u8, @ptrCast(d.data.?))[0..n], @as([*]const u8, @ptrCast(s.data.?))[0..n]);
        }
        return true;
    }

    // for private buffers, we need to use Metal blit commands
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const bid_srcs = std.heap.c_allocator.alloc(ggml.metal.device_c.BufferId, n_tensors) catch return false;
    defer std.heap.c_allocator.free(bid_srcs);
    const bid_dsts = std.heap.c_allocator.alloc(ggml.metal.device_c.BufferId, n_tensors) catch return false;
    defer std.heap.c_allocator.free(bid_dsts);

    for (0..n_tensors) |i| {
        const s = ggml.impl.one(ggml.types.ggml_tensor, @constCast(srcs[i]));
        const d = ggml.impl.one(ggml.types.ggml_tensor, dsts[i]);
        bid_srcs[i] = ggml_metal_buffer_get_id(tensorBuffer(s), s);
        bid_dsts[i] = ggml_metal_buffer_get_id(tensorBuffer(d), d);

        if (bid_srcs[i].metal == null or bid_dsts[i].metal == null) {
            return false;
        }
    }

    blitAndWait(deviceQueue(buf_dst), struct {
        srcs: [*c]const [*c]const ggml.types.ggml_tensor,
        bid_srcs: []const ggml.metal.device_c.BufferId,
        bid_dsts: []const ggml.metal.device_c.BufferId,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            for (self.bid_srcs, self.bid_dsts, 0..) |s, d, i| {
                blitCopy(encoder, s.metal, s.offs, d.metal, d.offs, ggml.types.ggml_nbytes(ggml.impl.one(ggml.types.ggml_tensor, @constCast(self.srcs[i]))));
            }
        }
    }{ .srcs = srcs, .bid_srcs = bid_srcs, .bid_dsts = bid_dsts });

    return true;
}

/// Ports `ggml_metal_buffer_clear` (ggml-metal-device.m:2759 @1579b0254).
pub fn ggml_metal_buffer_clear(buf_h: *ggml.metal.device_c.Buffer, value: u8) callconv(.c) void {
    const buf = bufferOf(buf_h);
    if (buf.is_shared) {
        @memset(@as([*]u8, @ptrCast(buf.all_data.?))[0..buf.all_size], value);
        return;
    }

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    blitAndWait(deviceQueue(buf), struct {
        metal: stdlib.objc.Id,
        size: usize,
        value: u8,
        fn run(self: @This(), encoder: stdlib.objc.Id) void {
            blitFill(encoder, self.metal, 0, self.size, self.value);
        }
    }{ .metal = buf.buffers[0].metal, .size = buf.buffers[0].size, .value = value });
}

/// Ports `ggml_metal_buffer_get_id` (ggml-metal-device.m:2783 @1579b0254).
pub fn ggml_metal_buffer_get_id(buf_h: *ggml.metal.device_c.Buffer, t: *const ggml.types.ggml_tensor) callconv(.c) ggml.metal.device_c.BufferId {
    const buf = bufferOf(buf_h);
    var res: ggml.metal.device_c.BufferId = .{ .metal = null, .offs = 0 };

    const tsize: i64 = @intCast(ggml.types.ggml_nbytes(t));

    // find the view that contains the tensor fully
    for (0..@intCast(buf.n_buffers)) |i| {
        const ioffs: i64 = @as(i64, @bitCast(@intFromPtr(t.data))) -% @as(i64, @bitCast(@intFromPtr(buf.buffers[i].data)));

        if (ioffs >= 0 and ioffs + tsize <= @as(i64, @intCast(buf.buffers[i].size))) {
            res.metal = buf.buffers[i].metal;
            res.offs = @intCast(ioffs);

            return res;
        }
    }

    ggml.impl.logError("%s: error: tensor '%s' buffer is nil\n", .{ "ggml_metal_buffer_get_id", cstr(&t.name) });

    return res;
}
