//! A Metal backend's context: its command buffers, the graph encoders that
//! fill them, async copies, events and GPU capture.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-metal/ggml-metal-context.m` at
//! v1.1.1 (`1579b0254`), Objective-C under manual reference counting, over
//! the Objective-C runtime (`stdlib.objc`).
//!
//! The C keeps the graph encoder as a block (`encode_async`), copied in
//! `ggml_metal_set_n_cb` and capturing only the context, which it calls
//! directly and hands to `dispatch_apply`. Here it is a function of the
//! context, handed to `dispatch_apply_f`.

const std = @import("std");
const builtin = @import("builtin");
const ggml = @import("../module.zig");
const stdlib = @import("stdlib");

/// Ports `GGML_METAL_MAX_COMMAND_BUFFERS` (ggml-metal-context.m:21
/// @1579b0254): the most `MTLCommandBuffer`s one graph is submitted with.
const max_command_buffers = 8;

/// The graph encoder `ggml_metal_set_n_cb` installs: the block's body over
/// its captured context.
const EncodeAsync = *const fn (context: ?*anyopaque, iter: usize) callconv(.c) void;

/// Ports `struct ggml_metal` (ggml-metal-context.m:27 @1579b0254).
const Context = struct {
    name: [128]u8 = @splat(0),

    dev: *ggml.metal.device_c.Device,
    lib: ?*ggml.metal.device_c.Library = null,

    /// For async copies.
    ev_cpy: ?*ggml.metal.device_c.Event = null,
    /// Destination completion signal.
    ev_sync: ?*ggml.metal.device_c.Event = null,

    d_queue: ?stdlib.libc.dispatch_object_t = null,

    /// Additional, inference-time compiled pipelines.
    pipelines_ext: ?*ggml.metal.device_c.Pipelines = null,

    use_concurrency: bool = false,
    use_graph_optimize: bool = false,

    debug_graph: c_int = 0,

    finfo: ?*ggml.metal.fusion.Info = null,

    // capture state
    capture_compute: c_int = 0,
    capture_started: bool = false,

    capture_scope: stdlib.objc.Id = null,

    /// Extra threads used to submit the command buffers.
    n_cb: c_int = 0,

    /// The first node of each extra command buffer, then the end of the graph.
    cb_start: [max_command_buffers + 1]c_int = @splat(0),

    gf: ?*ggml.impl.CGraph = null,

    /// The callback given to the thread pool.
    encode_async: ?EncodeAsync = null,

    /// `n_cb` command buffers plus one for the main thread.
    cmd_bufs: [max_command_buffers + 1]stdlib.objc.Id = @splat(null),

    /// Extra command buffers for getting, setting and copying tensors.
    cmd_bufs_ext: stdlib.objc.Id = null,

    /// Buffers to release after async Metal operations complete: Metal would
    /// release them on an internal thread without an autorelease pool.
    buf_refs: stdlib.objc.Id = null,

    /// The last command buffer queued with operations of this backend.
    cmd_buf_last: stdlib.objc.Id = null,

    /// `ggml_metal_graph_compute` stops when this returns true.
    abort_callback: ggml.types.ggml_abort_callback = null,
    abort_callback_data: ?*anyopaque = null,

    /// Set when a command buffer fails in `synchronize`; graph compute then
    /// fails until the backend is recreated.
    has_error: bool = false,
};

fn contextOf(ctx: *ggml.metal.device_c.Context) *Context {
    return @ptrCast(@alignCast(ctx));
}

/// Ports `ggml_metal_init` (ggml-metal-context.m:87 @1579b0254).
pub fn ggml_metal_init(dev: *ggml.metal.device_c.Device) callconv(.c) ?*ggml.metal.device_c.Context {
    ggml.impl.logInfo("%s: allocating\n", .{"ggml_metal_init"});

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    if (builtin.os.tag == .macos) {
        // Show all the Metal device instances in the system
        const devices = ggml.metal.device.mtl.MTLCopyAllDevices();
        const n = stdlib.objc.msgSend(usize, devices, "count", .{});
        for (0..n) |i| {
            const device = stdlib.objc.msgSend(stdlib.objc.Id, devices, "objectAtIndex:", .{i});
            ggml.impl.logInfo("%s: found device: %s\n", .{ "ggml_metal_init", stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, device, "name", .{})) });
        }
        stdlib.objc.release(devices); // since it was created by a *Copy* C method
    }

    // init context
    const res = std.heap.c_allocator.create(Context) catch return null;
    res.* = .{ .dev = dev };

    const device = ggml.metal.device.ggml_metal_device_get_obj(dev);

    ggml.impl.logInfo("%s: picking default device: %s\n", .{ "ggml_metal_init", stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, device, "name", .{})) });

    // TODO: would it be better to have one queue for the backend and one queue for the device?
    //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
    const queue = ggml.metal.device.ggml_metal_device_get_queue(dev);
    if (queue == null) {
        ggml.impl.logError("%s: error: failed to create command queue\n", .{"ggml_metal_init"});
        std.heap.c_allocator.destroy(res);
        return null;
    }

    res.dev = dev;
    res.lib = ggml.metal.device.ggml_metal_device_get_library(dev);
    if (res.lib == null) {
        ggml.impl.logWarn("%s: the device does not have a precompiled Metal library - this is unexpected\n", .{"ggml_metal_init"});
        ggml.impl.logWarn("%s: will try to compile it on the fly\n", .{"ggml_metal_init"});

        res.lib = ggml.metal.device.ggml_metal_library_init(dev);
        if (res.lib == null) {
            ggml.impl.logError("%s: error: failed to initialize the Metal library\n", .{"ggml_metal_init"});

            std.heap.c_allocator.destroy(res);

            return null;
        }
    }

    res.ev_cpy = ggml.metal.device.ggml_metal_device_event_init(dev);
    res.ev_sync = ggml.metal.device.ggml_metal_device_event_init(dev);

    const props_dev = ggml.metal.device.ggml_metal_device_get_props(dev);

    _ = stdlib.libc.snprintf(&res.name, res.name.len, "%s", @as([*:0]const u8, @ptrCast(&props_dev.name)));

    res.d_queue = stdlib.libc.dispatch_queue_create("ggml-metal", @ptrCast(&stdlib.libc._dispatch_queue_attr_concurrent));

    res.use_concurrency = stdlib.env.getenv("GGML_METAL_CONCURRENCY_DISABLE") == null;

    {
        const val = stdlib.env.getenv("GGML_METAL_GRAPH_DEBUG");
        res.debug_graph = if (val) |v| stdlib.num.atoiC(v) else 0;
    }

    res.use_graph_optimize = true;

    if (stdlib.env.getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != null) {
        res.use_graph_optimize = false;
    }

    res.finfo = ggml.metal.device.ggml_metal_device_get_fusion_info(dev);
    if (ggml.metal.fusion.ggml_metal_fusion_info_stats(res.finfo.?)) {
        ggml.metal.fusion.ggml_metal_fusion_info_labels_init(res.finfo.?);
        res.n_cb = 0;
    }

    ggml.impl.logInfo("%s: use fusion         = %s\n", .{ "ggml_metal_init", boolStr(ggml.metal.fusion.ggml_metal_fusion_info_enabled(res.finfo.?)) });
    ggml.impl.logInfo("%s: use concurrency    = %s\n", .{ "ggml_metal_init", boolStr(res.use_concurrency) });
    ggml.impl.logInfo("%s: use graph optimize = %s\n", .{ "ggml_metal_init", boolStr(res.use_graph_optimize) });

    res.capture_compute = 0;
    res.capture_started = false;
    res.capture_scope = null;

    {
        if (stdlib.env.getenv("GGML_METAL_CAPTURE_COMPUTE")) |val| {
            res.capture_compute = stdlib.num.atoiC(val);
        }
    }

    res.has_error = false;

    res.gf = null;
    res.encode_async = null;
    for (0..max_command_buffers) |i| {
        res.cmd_bufs[i] = null;
    }

    res.cmd_bufs_ext = newObject("NSMutableArray");
    res.buf_refs = newObject("NSMutableArray");

    res.cmd_buf_last = null;

    res.pipelines_ext = ggml.metal.library.ggml_metal_pipelines_init();

    return @ptrCast(res);
}

/// `[[Name alloc] init]`.
fn newObject(comptime name: [:0]const u8) stdlib.objc.Id {
    return stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class(name), "alloc", .{}), "init", .{});
}

/// `cond ? "true" : "false"`.
fn boolStr(cond: bool) [*:0]const u8 {
    return if (cond) "true" else "false";
}

/// `[array count]`.
fn count(array: stdlib.objc.Id) usize {
    return stdlib.objc.msgSend(usize, array, "count", .{});
}

/// `array[i]`.
fn at(array: stdlib.objc.Id, i: usize) stdlib.objc.Id {
    return stdlib.objc.msgSend(stdlib.objc.Id, array, "objectAtIndexedSubscript:", .{i});
}

/// Ports `ggml_metal_free` (ggml-metal-context.m:195 @1579b0254).
pub fn ggml_metal_free(ctx_h: *ggml.metal.device_c.Context) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    ggml.impl.logInfo("%s: deallocating\n", .{"ggml_metal_free"});

    for (0..max_command_buffers) |i| {
        if (ctx.cmd_bufs[i] != null) {
            stdlib.objc.release(ctx.cmd_bufs[i]);
        }
    }

    {
        var i: usize = 0;
        while (i < count(ctx.cmd_bufs_ext)) : (i += 1) {
            if (at(ctx.cmd_bufs_ext, i) != null) {
                stdlib.objc.release(at(ctx.cmd_bufs_ext, i));
            }
        }
    }

    stdlib.objc.msgSend(void, ctx.cmd_bufs_ext, "removeAllObjects", .{});
    stdlib.objc.release(ctx.cmd_bufs_ext);

    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);
        stdlib.objc.msgSend(void, ctx.buf_refs, "removeAllObjects", .{});
        stdlib.objc.release(ctx.buf_refs);
    }

    if (ctx.pipelines_ext != null) {
        ggml.metal.library.ggml_metal_pipelines_free(ctx.pipelines_ext);
        ctx.pipelines_ext = null;
    }

    if (ggml.metal.fusion.ggml_metal_fusion_info_debug(ctx.finfo.?) > 0) {
        ggml.impl.logDebug("%s: fusion stats:\n", .{"ggml_metal_free"});

        const n_fusions = ggml.metal.fusion.ggml_metal_fusion_info_n_fusions(ctx.finfo.?);
        var i: c_int = 0;
        while (i < n_fusions) : (i += 1) {
            const n = ggml.metal.fusion.ggml_metal_fusion_info_count(ctx.finfo.?, i);
            if (n == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            ggml.impl.logDebug("%s: - %s: %llu\n", .{ "ggml_metal_free", ggml.metal.fusion.ggml_metal_fusion_info_label(ctx.finfo.?, i), @as(c_ulonglong, n) });
        }
    }

    ctx.encode_async = null;

    stdlib.libc.dispatch_release(ctx.d_queue.?);

    ggml.metal.device.ggml_metal_device_event_free(ctx.dev, ctx.ev_cpy.?);
    ggml.metal.device.ggml_metal_device_event_free(ctx.dev, ctx.ev_sync.?);

    std.heap.c_allocator.destroy(ctx);
}

/// Ports `ggml_metal_get_name` (ggml-metal-context.m:250 @1579b0254).
pub fn ggml_metal_get_name(ctx: *ggml.metal.device_c.Context) callconv(.c) [*c]const u8 {
    return &contextOf(ctx).name;
}

/// `[[cmd_buf error].localizedDescription UTF8String]`.
fn errorText(cmd_buf: stdlib.objc.Id) ?[*:0]const u8 {
    return stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "error", .{}), "localizedDescription", .{}));
}

/// `[cmd_buf status]`.
fn status(cmd_buf: stdlib.objc.Id) usize {
    return stdlib.objc.msgSend(usize, cmd_buf, "status", .{});
}

/// `(int) status`.
fn statusInt(s: usize) c_int {
    return @truncate(@as(isize, @bitCast(s)));
}

/// Ports `ggml_metal_synchronize` (ggml-metal-context.m:254 @1579b0254).
pub fn ggml_metal_synchronize(ctx_h: *ggml.metal.device_c.Context) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    // wait for any backend operations to finish
    if (ctx.cmd_buf_last != null) {
        stdlib.objc.msgSend(void, ctx.cmd_buf_last, "waitUntilCompleted", .{});
        ctx.cmd_buf_last = null;
    }

    // check status of all command buffers
    {
        const n_cb = ctx.n_cb;

        var cb_idx: c_int = 0;
        while (cb_idx <= n_cb) : (cb_idx += 1) {
            const cmd_buf = ctx.cmd_bufs[@intCast(cb_idx)];
            if (cmd_buf == null) {
                continue;
            }

            const st = status(cmd_buf);
            if (st != ggml.metal.device.mtl.CommandBufferStatusCompleted) {
                ggml.impl.logError("%s: error: command buffer %d failed with status %d\n", .{ "ggml_metal_synchronize", cb_idx, statusInt(st) });
                if (st == ggml.metal.device.mtl.CommandBufferStatusError) {
                    ggml.impl.logError("error: %s\n", .{errorText(cmd_buf)});
                }
                ctx.has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (count(ctx.cmd_bufs_ext) > 0) {
        var i: usize = 0;
        while (i < count(ctx.cmd_bufs_ext)) : (i += 1) {
            const cmd_buf = at(ctx.cmd_bufs_ext, i);

            const st = status(cmd_buf);
            if (st != ggml.metal.device.mtl.CommandBufferStatusCompleted) {
                ggml.impl.logError("%s: error: command buffer %d failed with status %d\n", .{ "ggml_metal_synchronize", @as(c_int, @truncate(@as(isize, @bitCast(i)))), statusInt(st) });
                if (st == ggml.metal.device.mtl.CommandBufferStatusError) {
                    ggml.impl.logError("error: %s\n", .{errorText(cmd_buf)});
                }

                // release this and all remaining command buffers before returning
                var j = i;
                while (j < count(ctx.cmd_bufs_ext)) : (j += 1) {
                    stdlib.objc.release(at(ctx.cmd_bufs_ext, j));
                }
                stdlib.objc.msgSend(void, ctx.cmd_bufs_ext, "removeAllObjects", .{});

                ctx.has_error = true;
                return;
            }

            stdlib.objc.release(cmd_buf);
        }

        stdlib.objc.msgSend(void, ctx.cmd_bufs_ext, "removeAllObjects", .{});
    }

    {
        const pool = stdlib.objc.poolPush();
        defer stdlib.objc.poolPop(pool);
        stdlib.objc.msgSend(void, ctx.buf_refs, "removeAllObjects", .{});
    }
}

/// Ports `ggml_metal_get_buffer_id` (ggml-metal-context.m:316 @1579b0254).
fn getBufferId(t_opt: ?*const ggml.types.ggml_tensor) ggml.metal.device_c.BufferId {
    const t = t_opt orelse return .{ .metal = null, .offs = 0 };

    const buffer = if (t.view_src != null) t.view_src.*.buffer else t.buffer;

    return ggml.metal.device.ggml_metal_buffer_get_id(@ptrCast(ggml.impl.one(ggml.backend.ggml_backend_buffer, buffer).context.?), t);
}

/// `[ctx->cmd_bufs_ext addObject:cmd_buf]; ctx->cmd_buf_last = cmd_buf;
/// [cmd_buf retain];`: remembers a committed command buffer, to wait for it
/// later instead of now.
fn keepExt(ctx: *Context, cmd_buf: stdlib.objc.Id) void {
    stdlib.objc.msgSend(void, ctx.cmd_bufs_ext, "addObject:", .{cmd_buf});
    ctx.cmd_buf_last = cmd_buf;

    _ = stdlib.objc.retain(cmd_buf);
}

/// Ports `ggml_metal_set_tensor_async` (ggml-metal-context.m:326 @1579b0254).
pub fn ggml_metal_set_tensor_async(ctx_h: *ggml.metal.device_c.Context, tensor: *ggml.types.ggml_tensor, data: ?*const anyopaque, offset: usize, size: usize) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    // wrap the source data into a Metal buffer
    const device = ggml.metal.device.ggml_metal_device_get_obj(ctx.dev);
    const buf_src = stdlib.objc.msgSend(stdlib.objc.Id, device, "newBufferWithBytes:length:options:", .{ data, size, ggml.metal.device.mtl.ResourceStorageModeShared });

    ggml.impl.assert(buf_src != null, "buf_src");

    var bid_dst = getBufferId(tensor);
    if (bid_dst.metal == null) {
        ggml.runtime.ggml_abort("ggml-metal-context.m", 338, "%s: failed to find buffer for tensor '%s'\n", "ggml_metal_set_tensor_async", @as([*:0]const u8, @ptrCast(&tensor.name)));
    }

    bid_dst.offs += offset;

    // queue the copy operation into the queue of the Metal context
    // this will be queued at the end, after any currently ongoing GPU operations
    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx.dev);
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBuffer", .{});
    const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

    stdlib.objc.msgSend(void, encoder, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ buf_src, @as(usize, 0), bid_dst.metal, bid_dst.offs, size });

    stdlib.objc.msgSend(void, encoder, "endEncoding", .{});
    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    stdlib.objc.msgSend(void, ctx.buf_refs, "addObject:", .{buf_src});
    stdlib.objc.release(buf_src);

    // do not wait here for completion
    // instead, remember a reference to the command buffer and wait for it later if needed
    keepExt(ctx, cmd_buf);
}

/// Ports `ggml_metal_get_tensor_async` (ggml-metal-context.m:372 @1579b0254).
pub fn ggml_metal_get_tensor_async(ctx_h: *ggml.metal.device_c.Context, tensor: *const ggml.types.ggml_tensor, data: ?*anyopaque, offset: usize, size: usize) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const device = ggml.metal.device.ggml_metal_device_get_obj(ctx.dev);
    const buf_dst = stdlib.objc.msgSend(stdlib.objc.Id, device, "newBufferWithBytesNoCopy:length:options:deallocator:", .{ data, size, ggml.metal.device.mtl.ResourceStorageModeShared, @as(?*anyopaque, null) });

    ggml.impl.assert(buf_dst != null, "buf_dst");

    var bid_src = getBufferId(tensor);
    if (bid_src.metal == null) {
        ggml.runtime.ggml_abort("ggml-metal-context.m", 384, "%s: failed to find buffer for tensor '%s'\n", "ggml_metal_get_tensor_async", @as([*:0]const u8, @ptrCast(&tensor.name)));
    }

    bid_src.offs += offset;

    // queue the copy operation into the queue of the Metal context
    // this will be queued at the end, after any currently ongoing GPU operations
    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx.dev);
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBuffer", .{});
    const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

    stdlib.objc.msgSend(void, encoder, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ bid_src.metal, bid_src.offs, buf_dst, @as(usize, 0), size });

    stdlib.objc.msgSend(void, encoder, "endEncoding", .{});
    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    stdlib.objc.msgSend(void, ctx.buf_refs, "addObject:", .{buf_dst});
    stdlib.objc.release(buf_dst);

    // do not wait here for completion
    // instead, remember a reference to the command buffer and wait for it later if needed
    keepExt(ctx, cmd_buf);
}

/// Ports `ggml_metal_cpy_tensor_async` (ggml-metal-context.m:418 @1579b0254).
pub fn ggml_metal_cpy_tensor_async(ctx_src_h: *ggml.metal.device_c.Context, ctx_dst_h: *ggml.metal.device_c.Context, src: *const ggml.types.ggml_tensor, dst: *ggml.types.ggml_tensor) callconv(.c) bool {
    const ctx_src = contextOf(ctx_src_h);
    const ctx_dst = contextOf(ctx_dst_h);
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const bid_src = getBufferId(src);
    const bid_dst = getBufferId(dst);

    if (bid_src.metal == null or bid_dst.metal == null) {
        return false;
    }

    const dst_queue = ggml.metal.device.ggml_metal_device_get_queue(ctx_dst.dev);
    const sync_cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, dst_queue, "commandBuffer", .{});

    ggml.metal.device.ggml_metal_event_encode_signal(ctx_dst.ev_sync.?, sync_cmd_buf);

    stdlib.objc.msgSend(void, sync_cmd_buf, "commit", .{});

    keepExt(ctx_dst, sync_cmd_buf);

    // queue the copy operation into the Metal context
    // this will be queued at the end, after any currently ongoing GPU operations
    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx_src.dev);
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBuffer", .{});
    ggml.metal.device.ggml_metal_event_encode_wait(ctx_dst.ev_sync.?, cmd_buf);
    const encoder = stdlib.objc.msgSend(stdlib.objc.Id, cmd_buf, "blitCommandEncoder", .{});

    stdlib.objc.msgSend(void, encoder, "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", .{ bid_src.metal, bid_src.offs, bid_dst.metal, bid_dst.offs, ggml.types.ggml_nbytes(src) });

    stdlib.objc.msgSend(void, encoder, "endEncoding", .{});

    const ev_cpy = ggml_metal_get_ev_cpy(ctx_src_h);
    ggml.metal.device.ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    // do not wait here for completion
    // instead, remember a reference to the command buffer and wait for it later if needed
    keepExt(ctx_src, cmd_buf);

    ggml_metal_event_wait(ctx_dst_h, ev_cpy);

    return true;
}

/// Encodes nodes `[idx_start, idx_end)` of `gf` into `cmd_buf`, as the C's
/// two encode loops do.
fn encodeRange(ctx: *Context, cmd_buf: stdlib.objc.Id, idx_start: c_int, idx_end: c_int, use_capture: bool) void {
    const ctx_op = ggml.metal.ops.ggml_metal_op_init(ctx.dev, cmd_buf, ctx.gf.?, ctx.finfo.?, idx_start, idx_end, ctx.use_concurrency, use_capture, ctx.debug_graph);

    var idx: c_int = 0;
    while (idx < ggml.metal.ops.ggml_metal_op_n_nodes(ctx_op)) : (idx += 1) {
        const res = ggml.metal.ops.ggml_metal_op_encode(ctx_op, idx);
        if (res == 0) {
            break;
        }

        idx += res - 1;
    }

    ggml.metal.ops.ggml_metal_op_free(ctx_op);
}

/// Ports `ggml_metal_graph_compute` (ggml-metal-context.m:474 @1579b0254).
pub fn ggml_metal_graph_compute(ctx_h: *ggml.metal.device_c.Context, gf_c: *ggml.types.ggml_cgraph) callconv(.c) ggml.types.ggml_status {
    const ctx = contextOf(ctx_h);
    const gf: *ggml.impl.CGraph = @ptrCast(@alignCast(gf_c));

    if (ctx.has_error) {
        ggml.impl.logError("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", .{"ggml_metal_graph_compute"});
        return ggml.types.GGML_STATUS_FAILED;
    }

    if (gf.n_nodes == 0) {
        return ggml.types.GGML_STATUS_SUCCESS;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const n_main: c_int = blk: {
        const x = 0.1 * @as(f64, @floatFromInt(gf.n_nodes));
        break :blk if (64 > x) 64 else @intFromFloat(x);
    };

    // number of threads in addition to the main thread
    const n_cb = ctx.n_cb;

    // keep the memory wired
    ggml.metal.device.ggml_metal_device_rsets_keep_alive(ctx.dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    ctx.gf = gf;

    // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
    // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
    // into and the encoders fuse the same nodes as with a single command buffer
    {
        const n_rest = gf.n_nodes - @min(n_main, gf.n_nodes);
        const n_per_cb = if (n_cb > 0) @divTrunc(n_rest + n_cb - 1, n_cb) else 0;

        var i: c_int = 0;
        var cb_idx: c_int = 0;
        while (cb_idx < n_cb) : (cb_idx += 1) {
            const target = @min(n_main + cb_idx * n_per_cb, gf.n_nodes);
            while (i < target) {
                i += ggml.metal.fusion.ggml_metal_fusion_max(gf, i);
            }
            ctx.cb_start[@intCast(cb_idx)] = @min(i, gf.n_nodes);
        }
        ctx.cb_start[@intCast(n_cb)] = gf.n_nodes;
    }

    if (ctx.capture_compute >= 0) {
        ctx.capture_compute -= 1;
    }

    const use_capture = ctx.capture_compute == 0;
    if (use_capture) {
        // make sure all previous computations have finished before starting the capture
        if (ctx.cmd_buf_last != null) {
            stdlib.objc.msgSend(void, ctx.cmd_buf_last, "waitUntilCompleted", .{});
            ctx.cmd_buf_last = null;
        }

        if (!ctx.capture_started) {
            var path_buf: [64]u8 = undefined;
            _ = stdlib.libc.snprintf(&path_buf, path_buf.len, "/tmp/perf-metal-%d.gputrace", std.c.getpid());
            const path = stdlib.objc.stringWithUTF8String(@ptrCast(&path_buf));

            ggml.impl.logWarn("%s: capturing graph in %s\n", .{ "ggml_metal_graph_compute", stdlib.objc.utf8(path) });

            // create capture scope
            const device = ggml.metal.device.ggml_metal_device_get_obj(ctx.dev);
            const manager = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLCaptureManager"), "sharedCaptureManager", .{});
            ctx.capture_scope = stdlib.objc.msgSend(stdlib.objc.Id, manager, "newCaptureScopeWithDevice:", .{device});

            const descriptor = stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLCaptureDescriptor"), "new", .{});
            stdlib.objc.msgSend(void, descriptor, "setCaptureObject:", .{ctx.capture_scope});
            stdlib.objc.msgSend(void, descriptor, "setDestination:", .{ggml.metal.device.mtl.CaptureDestinationGPUTraceDocument});
            stdlib.objc.msgSend(void, descriptor, "setOutputURL:", .{stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("NSURL"), "fileURLWithPath:", .{path})});

            var err: stdlib.objc.Id = null;
            const ok = stdlib.objc.msgSendBool(manager, "startCaptureWithDescriptor:error:", .{ descriptor, &err });

            stdlib.objc.release(descriptor);

            if (!ok) {
                ggml.impl.logError("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", .{ "ggml_metal_graph_compute", stdlib.objc.utf8(stdlib.objc.msgSend(stdlib.objc.Id, err, "localizedDescription", .{})) });
                stdlib.objc.release(ctx.capture_scope);
                ctx.capture_scope = null;
            } else {
                stdlib.objc.msgSend(void, ctx.capture_scope, "beginScope", .{});
                ctx.capture_started = true;
            }
        }
    }

    // short-hand
    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx.dev);

    // with one command buffer thread (the default), encode the graph in chunks and commit each chunk as soon as it
    // is encoded, so the GPU runs a chunk while the next one is encoded. the path below lets the GPU wait while the
    // last 90% of the nodes are encoded. the abort callback and the capture keep the path below
    if (n_cb == 1 and ctx.abort_callback == null and !use_capture) {
        const n_nodes_chunk = 256;

        var i_0: c_int = 0;
        while (i_0 < gf.n_nodes) {
            // a fusion cannot span two command buffers, so a chunk ends at the end of a fusable group
            var i_1 = i_0;
            while (i_1 < @min(i_0 + n_nodes_chunk, gf.n_nodes)) {
                i_1 += ggml.metal.fusion.ggml_metal_fusion_max(gf, i_1);
            }
            i_1 = @min(i_1, gf.n_nodes);

            const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBufferWithUnretainedReferences", .{});
            _ = stdlib.objc.retain(cmd_buf);
            stdlib.objc.msgSend(void, cmd_buf, "enqueue", .{});

            encodeRange(ctx, cmd_buf, i_0, i_1, false);

            stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

            // checked and released by ggml_metal_synchronize
            stdlib.objc.msgSend(void, ctx.cmd_bufs_ext, "addObject:", .{cmd_buf});

            ctx.cmd_buf_last = cmd_buf;

            i_0 = i_1;
        }

        return ggml.types.GGML_STATUS_SUCCESS;
    }

    const n_cb_u: usize = @intCast(n_cb);

    // the main thread commits the first few commands immediately
    // cmd_buf[n_cb]
    {
        const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBufferWithUnretainedReferences", .{});
        _ = stdlib.objc.retain(cmd_buf);

        if (ctx.cmd_bufs[n_cb_u] != null) {
            stdlib.objc.release(ctx.cmd_bufs[n_cb_u]);
        }
        ctx.cmd_bufs[n_cb_u] = cmd_buf;

        stdlib.objc.msgSend(void, cmd_buf, "enqueue", .{});

        ctx.encode_async.?(ctx, n_cb_u);
    }

    // remember the command buffer for the next iteration
    ctx.cmd_buf_last = ctx.cmd_bufs[n_cb_u];

    // prepare the rest of the command buffers asynchronously (optional)
    // cmd_buf[0.. n_cb)
    for (0..n_cb_u) |cb_idx| {
        const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBufferWithUnretainedReferences", .{});
        _ = stdlib.objc.retain(cmd_buf);

        if (ctx.cmd_bufs[cb_idx] != null) {
            stdlib.objc.release(ctx.cmd_bufs[cb_idx]);
        }
        ctx.cmd_bufs[cb_idx] = cmd_buf;

        // always enqueue the first two command buffers
        // enqueue all of the command buffers if we don't need to abort
        if (cb_idx < 2 or ctx.abort_callback == null) {
            stdlib.objc.msgSend(void, cmd_buf, "enqueue", .{});

            // update the pointer to the last queued command buffer
            // this is needed to implement synchronize()
            ctx.cmd_buf_last = cmd_buf;
        }
    }

    stdlib.libc.dispatch_apply_f(n_cb_u, ctx.d_queue, ctx, ctx.encode_async.?);

    // enter here only when capturing in order to wait for all computation to finish
    // otherwise, we leave the graph to compute asynchronously
    if (use_capture and ctx.capture_started) {
        var res: ggml.types.ggml_status = ggml.types.GGML_STATUS_SUCCESS;

        // wait for completion and check status of each command buffer
        // needed to detect if the device ran out-of-memory for example (#1881)
        {
            const cmd_buf = ctx.cmd_bufs[n_cb_u];
            stdlib.objc.msgSend(void, cmd_buf, "waitUntilCompleted", .{});

            const st = status(cmd_buf);
            if (st != ggml.metal.device.mtl.CommandBufferStatusCompleted) {
                ggml.impl.logInfo("%s: command buffer %d failed with status %lu\n", .{ "ggml_metal_graph_compute", n_cb, @as(c_ulong, st) });
                if (st == ggml.metal.device.mtl.CommandBufferStatusError) {
                    ggml.impl.logInfo("error: %s\n", .{errorText(cmd_buf)});
                }

                res = ggml.types.GGML_STATUS_FAILED;
            }
        }

        var i: usize = 0;
        while (i < n_cb_u and res == ggml.types.GGML_STATUS_SUCCESS) : (i += 1) {
            const cmd_buf = ctx.cmd_bufs[i];
            stdlib.objc.msgSend(void, cmd_buf, "waitUntilCompleted", .{});

            const st = status(cmd_buf);
            if (st != ggml.metal.device.mtl.CommandBufferStatusCompleted) {
                ggml.impl.logInfo("%s: command buffer %d failed with status %lu\n", .{ "ggml_metal_graph_compute", @as(c_int, @intCast(i)), @as(c_ulong, st) });
                if (st == ggml.metal.device.mtl.CommandBufferStatusError) {
                    ggml.impl.logInfo("error: %s\n", .{errorText(cmd_buf)});
                }
                res = ggml.types.GGML_STATUS_FAILED;
                break;
            }

            const next_buffer = if (i + 1 < n_cb_u) ctx.cmd_bufs[i + 1] else null;
            if (next_buffer == null) {
                continue;
            }

            const next_queued = status(next_buffer) != ggml.metal.device.mtl.CommandBufferStatusNotEnqueued;
            if (next_queued) {
                continue;
            }

            if (ctx.abort_callback != null and ctx.abort_callback.?(ctx.abort_callback_data)) {
                ggml.impl.logInfo("%s: command buffer %d aborted", .{ "ggml_metal_graph_compute", @as(c_int, @intCast(i)) });
                res = ggml.types.GGML_STATUS_ABORTED;
                break;
            }

            stdlib.objc.msgSend(void, next_buffer, "commit", .{});
        }

        stdlib.objc.msgSend(void, ctx.capture_scope, "endScope", .{});
        stdlib.objc.msgSend(void, stdlib.objc.msgSend(stdlib.objc.Id, stdlib.objc.class("MTLCaptureManager"), "sharedCaptureManager", .{}), "stopCapture", .{});

        stdlib.objc.release(ctx.capture_scope);
        ctx.capture_scope = null;

        ctx.capture_started = false;

        if (res != ggml.types.GGML_STATUS_SUCCESS) {
            return res;
        }
    }

    return ggml.types.GGML_STATUS_SUCCESS;
}

/// Ports `ggml_metal_graph_optimize` (ggml-metal-context.m:729 @1579b0254).
pub fn ggml_metal_graph_optimize(ctx: *ggml.metal.device_c.Context, gf: *ggml.types.ggml_cgraph) callconv(.c) void {
    if (contextOf(ctx).use_graph_optimize) {
        ggml.metal.common.ggml_graph_optimize(@ptrCast(@alignCast(gf)));
    }
}

/// Ports `ggml_metal_event_record` (ggml-metal-context.m:739 @1579b0254).
pub fn ggml_metal_event_record(ctx_h: *ggml.metal.device_c.Context, ev: *ggml.metal.device_c.Event) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx.dev);
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBuffer", .{});

    ggml.metal.device.ggml_metal_event_encode_signal(ev, cmd_buf);

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    keepExt(ctx, cmd_buf);
}

/// Ports `ggml_metal_event_wait` (ggml-metal-context.m:755 @1579b0254).
pub fn ggml_metal_event_wait(ctx_h: *ggml.metal.device_c.Context, ev: *ggml.metal.device_c.Event) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    const pool = stdlib.objc.poolPush();
    defer stdlib.objc.poolPop(pool);

    const queue = ggml.metal.device.ggml_metal_device_get_queue(ctx.dev);
    const cmd_buf = stdlib.objc.msgSend(stdlib.objc.Id, queue, "commandBuffer", .{});

    ggml.metal.device.ggml_metal_event_encode_wait(ev, cmd_buf);

    stdlib.objc.msgSend(void, cmd_buf, "commit", .{});

    keepExt(ctx, cmd_buf);
}

/// Ports `ggml_metal_get_ev_cpy` (ggml-metal-context.m:771 @1579b0254).
pub fn ggml_metal_get_ev_cpy(ctx: *ggml.metal.device_c.Context) callconv(.c) *ggml.metal.device_c.Event {
    return contextOf(ctx).ev_cpy.?;
}

/// The block `ggml_metal_set_n_cb` copies into `encode_async`
/// (ggml-metal-context.m:794 @1579b0254): encodes command buffer `iter`'s
/// share of the graph and commits it.
fn encodeAsync(context: ?*anyopaque, iter: usize) callconv(.c) void {
    const ctx: *Context = @ptrCast(@alignCast(context.?));
    const cb_idx: c_int = @intCast(iter);
    const n_cb_l = ctx.n_cb;

    var idx_start: c_int = 0;
    var idx_end = ctx.cb_start[0];

    if (cb_idx < n_cb_l) {
        idx_start = ctx.cb_start[iter];
        idx_end = ctx.cb_start[iter + 1];
    }

    const cmd_buf = ctx.cmd_bufs[iter];

    encodeRange(ctx, cmd_buf, idx_start, idx_end, ctx.capture_compute == 0);

    if (cb_idx < 2 or ctx.abort_callback == null) {
        stdlib.objc.msgSend(void, cmd_buf, "commit", .{});
    }
}

/// Ports `ggml_metal_set_n_cb` (ggml-metal-context.m:775 @1579b0254).
pub fn ggml_metal_set_n_cb(ctx_h: *ggml.metal.device_c.Context, n_cb_in: c_int) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    var n_cb = n_cb_in;
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml.metal.fusion.ggml_metal_fusion_info_stats(ctx.finfo.?)) {
        n_cb = 0;
    }

    if (ctx.n_cb != n_cb) {
        ctx.n_cb = @min(n_cb, max_command_buffers);

        if (ctx.n_cb > 2) {
            ggml.impl.logWarn("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", .{ "ggml_metal_set_n_cb", n_cb });
        }
    }

    ctx.encode_async = encodeAsync;
}

/// Ports `ggml_metal_set_abort_callback` (ggml-metal-context.m:836 @1579b0254).
pub fn ggml_metal_set_abort_callback(ctx_h: *ggml.metal.device_c.Context, abort_callback: ggml.types.ggml_abort_callback, user_data: ?*anyopaque) callconv(.c) void {
    const ctx = contextOf(ctx_h);
    ctx.abort_callback = abort_callback;
    ctx.abort_callback_data = user_data;
}

/// Ports `ggml_metal_supports_family` (ggml-metal-context.m:841 @1579b0254).
pub fn ggml_metal_supports_family(ctx_h: *ggml.metal.device_c.Context, family: c_int) callconv(.c) bool {
    const ctx = contextOf(ctx_h);

    const device = ggml.metal.device.ggml_metal_device_get_obj(ctx.dev);

    return stdlib.objc.msgSendBool(device, "supportsFamily:", .{ggml.metal.device.mtl.GPUFamilyApple1 + family - 1});
}

/// Ports `ggml_metal_capture_next_compute` (ggml-metal-context.m:849
/// @1579b0254).
pub fn ggml_metal_capture_next_compute(ctx: *ggml.metal.device_c.Context) callconv(.c) void {
    contextOf(ctx).capture_compute = 1;
}
