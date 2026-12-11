//! The server's MCP client: servers from a Cursor-style `mcpServers`
//! configuration, each a child process speaking newline-delimited JSON-RPC
//! over its standard streams, whose tools `tools.zig` exposes on `/tools`.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/server/server-mcp.cpp` and
//! `llama.cpp/tools/server/server-mcp.h` (llama.cpp v1.1.1, `1579b0254`):
//! `server_mcp_server_config`, `server_mcp_tool_def`,
//! `server_mcp_transport`, `server_mcp_stdio` and `server_mcp`, with the
//! file's static helpers. Each declaration names what it ports and the line
//! it began at.
//!
//! # Its shape
//!
//! `server_mcp_transport` and its one subclass are one `Transport`: the
//! JSON-RPC session and the stdio pumps. The C++ hands transports around as
//! `shared_ptr`s so a concurrent evict cannot destroy one mid-call; here a
//! `Transport` is reference-counted (`retain`/`release`), and the last
//! release closes it, as the last `shared_ptr` runs its destructor.
//! `std::function<bool()>` predicates are `StopFn`s. A C++ throw is an
//! error with its `what()` in `common.what` (`error.JsonError` in
//! `cli/json`'s buffer).
//!
//! # Windows
//!
//! The pumps take their `_WIN32` arms there (`PeekNamedPipe` then
//! `ReadFile`; `PIPE_NOWAIT` then `WriteFile`), `mcp_resolve_command`
//! searches with `SearchPathA` over `PATHEXT`, and `mcp_parent_env` reads
//! `GetEnvironmentStringsW`. On POSIX the command is spawned as given,
//! through `PATH`.

const std = @import("std");
const common_chat = @import("common_chat");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const json = @import("json");
const builtin = @import("builtin");

const is_windows = builtin.os.tag == .windows;

/// The Win32 calls `server-mcp.cpp`'s `_WIN32` arms make, with their
/// documented signatures; std's `kernel32` declares none of them. Their
/// constants are the MinGW headers' (`winbase.h`, `winerror.h`).
const win = struct {
    const HANDLE = std.os.windows.HANDLE;
    const BOOL = c_int;
    const DWORD = u32;

    /// `PIPE_NOWAIT` (MinGW's `winbase.h`).
    const pipe_nowait: DWORD = 0x00000001;
    /// `ERROR_PIPE_BUSY` (MinGW's `winerror.h`).
    const error_pipe_busy: DWORD = 231;
    /// `ERROR_NO_DATA` (MinGW's `winerror.h`).
    const error_no_data: DWORD = 232;

    extern "kernel32" fn PeekNamedPipe(pipe: HANDLE, buffer: ?*anyopaque, size: DWORD, read: ?*DWORD, available: ?*DWORD, left: ?*DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn ReadFile(file: HANDLE, buffer: [*]u8, size: DWORD, read: ?*DWORD, overlapped: ?*anyopaque) callconv(.winapi) BOOL;
    extern "kernel32" fn WriteFile(file: HANDLE, buffer: [*]const u8, size: DWORD, written: ?*DWORD, overlapped: ?*anyopaque) callconv(.winapi) BOOL;
    extern "kernel32" fn SetNamedPipeHandleState(pipe: HANDLE, mode: ?*DWORD, max_collection: ?*DWORD, timeout: ?*DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn SearchPathA(path: ?[*:0]const u8, file: [*:0]const u8, extension: ?[*:0]const u8, size: DWORD, buffer: ?[*]u8, file_part: ?*?[*:0]u8) callconv(.winapi) DWORD;
    extern "kernel32" fn GetEnvironmentStringsW() callconv(.winapi) ?[*:0]u16;
    extern "kernel32" fn FreeEnvironmentStringsW(block: [*:0]u16) callconv(.winapi) BOOL;
    extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;
};

/// One chunk off a child pipe, as the `_WIN32` arm of `mcp_pump_ndjson`
/// (server-mcp.cpp:29 @1579b0254) reads it: what `PeekNamedPipe` says is there, read
/// with `ReadFile`, after a `poll_ms` sleep when nothing is.
///
/// Return: the bytes read, 0 for nothing yet, or null once the pipe broke,
/// the child is gone, or a read failed.
fn readChunkWindows(handle: win.HANDLE, chunk: []u8, poll_ms: u64) ?usize {
    var avail: win.DWORD = 0;
    if (win.PeekNamedPipe(handle, null, 0, null, &avail, null) == 0) return null; // pipe broken / child gone
    if (avail == 0) {
        stdlib.clock.sleepMs(poll_ms);
        return 0;
    }
    const to_read: win.DWORD = @min(avail, @as(win.DWORD, @intCast(chunk.len)));
    var got: win.DWORD = 0;
    if (win.ReadFile(handle, chunk.ptr, to_read, &got, null) == 0 or got == 0) return null;
    return got;
}

/// `poll(fds, 1, timeout_ms)`, the C library's on Darwin and the system
/// call on Linux, as `std.posix.system` resolves it.
///
/// Return: the ready count, or the `errno` when it failed.
fn pollOne(pfd: *[1]std.posix.pollfd, timeout_ms: c_int) union(enum) { ready: usize, err: std.posix.E } {
    const rc = std.posix.system.poll(pfd, 1, @intCast(timeout_ms));
    const e = std.posix.errno(rc);
    if (e != .SUCCESS) return .{ .err = e };
    return .{ .ready = @intCast(rc) };
}

/// `const std::function<bool()> &`: a context and a predicate; a null
/// `StopFn` never stops.
pub const StopFn = struct {
    ctx: ?*anyopaque,
    f: *const fn (?*anyopaque) bool,

    pub fn call(self: StopFn) bool {
        return self.f(self.ctx);
    }
};

/// The pipe of serialized messages each way.
const StringPipe = mod.common.Pipe([]u8);

// -----------------------------------------------------------------------------
// the NDJSON pump

/// Ports `mcp_pump_ndjson` (server-mcp.cpp:29 @1579b0254): reads NDJSON lines
/// from a child pipe, calling `on_line` per line until `running` clears, EOF
/// or an error, or `on_line` returns false. Polled, not blocking: a
/// grandchild can inherit the pipe's write end and hold it open.
fn pumpNdjson(f: ?std.Io.File, running: *std.atomic.Value(bool), ctx: anytype, comptime on_line: fn (@TypeOf(ctx), []u8) bool) void {
    const file = f orelse return;
    const io = stdlib.file.defaultIo();
    const poll_ms: c_int = 50;
    const max_line: usize = 8 * 1024 * 1024; // drop any single NDJSON line larger than this, so a child that never emits '\n' can't grow buf without bound
    const fd = file.handle;
    if (comptime !is_windows) stdlib.subproc.setNonBlocking(fd);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.heap.c_allocator);
    var skipping = false; // discarding an over-long line until its terminating newline
    var chunk: [4096]u8 = undefined;
    while (running.load(.seq_cst)) {
        const r = if (comptime is_windows) win: {
            const n = readChunkWindows(fd, &chunk, poll_ms) orelse break;
            if (n == 0) continue;
            break :win n;
        } else posix: {
            var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
            const pr = switch (pollOne(&pfd, poll_ms)) {
                .ready => |n| n,
                .err => |e| if (e == .INTR) continue else break,
            };
            if (pr == 0) continue; // timeout -> re-check running
            if ((pfd[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) break;
            // EINTR is retried; EOF means the child (and any pipe writers) closed the stream
            break :posix file.readStreaming(io, &.{&chunk}) catch |err| switch (err) {
                error.WouldBlock => continue,
                else => break,
            };
        };
        buf.appendSlice(std.heap.c_allocator, chunk[0..r]) catch break;

        // resync after an over-long, unterminated line: discard bytes until the next newline
        if (skipping) {
            const nl = std.mem.findScalar(u8, buf.items, '\n') orelse {
                if (buf.items.len > max_line) buf.clearRetainingCapacity(); // stay bounded while waiting for a terminator
                continue;
            };
            buf.replaceRangeAssumeCapacity(0, nl + 1, &.{});
            skipping = false;
        }

        while (std.mem.findScalar(u8, buf.items, '\n')) |pos| {
            var line = buf.items[0..pos];
            if (line.len != 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
            const owned = if (line.len != 0) std.heap.c_allocator.dupe(u8, line) catch null else null;
            buf.replaceRangeAssumeCapacity(0, pos + 1, &.{});
            if (owned) |o| {
                if (!on_line(ctx, o)) return;
            }
        }

        // a partial line already larger than the cap and still no newline: drop it to avoid unbounded growth
        if (buf.items.len > max_line) {
            mod.common.srv(.wrn, "mcp_pump_ndjson", "MCP: dropping oversized line (> %zu bytes) from child pipe\n", .{max_line});
            buf.clearRetainingCapacity();
            skipping = true;
        }
    }
}

/// Ports `mcp_write_all` (server-mcp.cpp:556 @1579b0254): writes all of
/// `data` to the child's stdin, non-blocking and polled so teardown never
/// hangs. On `_WIN32` the pipe is set `PIPE_NOWAIT` and a full one is
/// waited out in 10 ms sleeps, as no writable-wait exists for it.
///
/// Return: false on an error, a close or shutdown.
fn writeAll(f: ?std.Io.File, data: []const u8, running: *std.atomic.Value(bool)) bool {
    const file = f orelse return false;
    if (comptime is_windows) {
        var total: usize = 0;
        var nowait: win.DWORD = win.pipe_nowait;
        _ = win.SetNamedPipeHandleState(file.handle, &nowait, null, null);
        while (total < data.len and running.load(.seq_cst)) {
            var written: win.DWORD = 0;
            const ok = win.WriteFile(file.handle, data[total..].ptr, @intCast(data.len - total), &written, null) != 0;
            if (ok and written > 0) {
                total += written;
                continue;
            }
            if (!ok) {
                const err = win.GetLastError();
                if (err != win.error_no_data and err != win.error_pipe_busy) return false;
            }
            // backpressure (pipe full) is rare for small JSON-RPC frames; sleep rather than spin.
            stdlib.clock.sleepMs(10);
        }
        return total == data.len;
    }
    const io = stdlib.file.defaultIo();
    var total: usize = 0;
    const fd = file.handle;
    stdlib.subproc.setNonBlocking(fd);
    while (total < data.len and running.load(.seq_cst)) {
        // EINTR is retried; EAGAIN waits for room below
        const n = file.writeStreaming(io, "", &.{data[total..]}, 1) catch |err| switch (err) {
            error.WouldBlock => 0,
            else => return false,
        };
        if (n > 0) {
            total += n;
            continue;
        }
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        switch (pollOne(&pfd, 50)) {
            .ready => {},
            .err => |e| if (e == .INTR) continue else return false,
        }
        if ((pfd[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL | std.posix.POLL.HUP)) != 0) return false;
    }
    return total == data.len;
}

// -----------------------------------------------------------------------------
// configuration

/// Ports `server_mcp_server_config` (server-mcp.h:19 @1579b0254): one entry
/// of `mcpServers`. Strings are owned by `gpa` and live as long as the
/// manager.
pub const ServerConfig = struct {
    name: []const u8, // config key, e.g. "filesystem"
    command: []const u8 = "",
    args: std.ArrayList([]const u8) = .empty,
    /// merged over the parent env; a `std::map`, so sorted by key
    env: std.ArrayList(EnvEntry) = .empty,
    cwd: []const u8 = "",
    timeout_ms: c_int = 30000, // per-tool-call timeout

    pub const EnvEntry = struct { key: []const u8, value: []const u8 };

    fn putEnv(self: *ServerConfig, key: []const u8, value: []const u8) !void {
        var lo: usize = 0;
        var hi = self.env.items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (std.mem.order(u8, self.env.items[mid].key, key) == .lt) lo = mid + 1 else hi = mid;
        }
        if (lo < self.env.items.len and std.mem.eql(u8, self.env.items[lo].key, key)) {
            self.env.items[lo].value = try std.heap.c_allocator.dupe(u8, value);
            return;
        }
        try self.env.insert(std.heap.c_allocator, lo, .{ .key = try std.heap.c_allocator.dupe(u8, key), .value = try std.heap.c_allocator.dupe(u8, value) });
    }

    fn findEnv(self: *const ServerConfig, key: []const u8) bool {
        for (self.env.items) |e| {
            if (std.mem.eql(u8, e.key, key)) return true;
        }
        return false;
    }

    /// Ports `server_mcp_server_config`'s `parse_from_json` (server-mcp.cpp:138 @1579b0254).
    pub fn parseFromJson(out: *std.ArrayList(ServerConfig), json_str: []const u8) !void {
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        var j = try json.parse(arena.allocator(), json_str);
        return parseCursorFormat(out, &j);
    }

    /// Ports `server_mcp_server_config`'s `parse_cursor_format` (server-mcp.cpp:142 @1579b0254):
    /// a missing `mcpServers` yields nothing; an entry without a `command`
    /// is skipped with a warning.
    pub fn parseCursorFormat(out: *std.ArrayList(ServerConfig), j: *const json.Value) !void {
        if (!j.contains("mcpServers") or !(try j.at("mcpServers")).isObject()) return;
        var it = (try j.at("mcpServers")).items();
        while (it.next()) |item| {
            const cfg = item.value;
            var sc: ServerConfig = .{ .name = try std.heap.c_allocator.dupe(u8, item.key) };
            sc.command = try std.heap.c_allocator.dupe(u8, try cfg.value("command", []const u8, ""));
            sc.cwd = try std.heap.c_allocator.dupe(u8, try cfg.value("cwd", []const u8, ""));
            sc.timeout_ms = try cfg.value("timeout_ms", c_int, sc.timeout_ms);

            if (cfg.contains("args") and (try cfg.at("args")).isArray()) {
                for ((try cfg.at("args")).array.items) |*a| try sc.args.append(std.heap.c_allocator, try std.heap.c_allocator.dupe(u8, try a.get([]const u8)));
            }
            if (cfg.contains("env") and (try cfg.at("env")).isObject()) {
                var eit = (try cfg.at("env")).items();
                while (eit.next()) |e| try sc.putEnv(e.key, try e.value.get([]const u8));
            }

            if (sc.command.len == 0) {
                const n = mod.common.dupZ(sc.name);
                defer mod.common.freeZ(n);
                mod.common.srv(.wrn, "parse_cursor_format", "MCP server '%s' has no command, skipping\n", .{n});
                continue;
            }
            try out.append(std.heap.c_allocator, sc);
        }
    }
};

/// Ports `server_mcp_tool_def` (server-mcp.h:33 @1579b0254): a tool an MCP
/// server advertises. Owned by `gpa`.
pub const ToolDef = struct {
    server_name: []const u8,
    name: []const u8, // bare tool name, no "<server>_" prefix
    description: []const u8,
    input_schema: json.Value = .null, // JSON Schema for the arguments, or null

    /// A deep copy.
    pub fn clone(self: *const ToolDef) !ToolDef {
        return .{
            .server_name = try std.heap.c_allocator.dupe(u8, self.server_name),
            .name = try std.heap.c_allocator.dupe(u8, self.name),
            .description = try std.heap.c_allocator.dupe(u8, self.description),
            .input_schema = try self.input_schema.clone(std.heap.c_allocator),
        };
    }
};

// -----------------------------------------------------------------------------
// the transport

/// Ports `MCP_PROTOCOL_VERSION` (server-mcp.cpp:182 @1579b0254).
const protocol_version = "2024-11-05";

/// Ports `rpc_error_message` (server-mcp.cpp:184 @1579b0254).
///
/// Return: borrowed from `resp`, or a literal.
fn rpcErrorMessage(resp: *const json.Value) ![]const u8 {
    if (resp.contains("error")) {
        const e = try resp.at("error");
        if (e.isObject()) return e.value("message", []const u8, "unknown error");
        if (e.isString()) return e.get([]const u8);
    }
    return "unknown error";
}

/// Ports `mcp_media_part_to_data_uri` (server-mcp.cpp:198 @1579b0254): an
/// MCP image or audio part as a single-line base64 data URI (wrapped base64
/// is joined).
///
/// Return: owned by `a`; empty without a MIME type or data.
fn mediaPartToDataUri(a: std.mem.Allocator, part: *const json.Value) ![]const u8 {
    const mime = try part.value("mimeType", []const u8, "");
    const raw = try part.value("data", []const u8, "");
    var data: std.ArrayList(u8) = .empty;
    for (raw) |c| {
        if (!std.ascii.isWhitespace(c)) try data.append(a, c);
    }
    if (mime.len == 0 or data.items.len == 0) {
        return "";
    }
    return std.mem.concat(a, u8, &.{ "data:", mime, ";base64,", data.items });
}

/// Ports `mcp_content_part_to_text` (server-mcp.cpp:209 @1579b0254): one
/// MCP content part as text; unsupported part types render as an empty
/// string.
///
/// Return: owned by `a` or borrowed from `part`.
fn contentPartToText(a: std.mem.Allocator, part: *const json.Value) ![]const u8 {
    if (!part.isObject()) {
        return "";
    }
    const ty = try part.value("type", []const u8, "");
    if (std.mem.eql(u8, ty, "text")) {
        return part.value("text", []const u8, "");
    }
    if (std.mem.eql(u8, ty, "image") or std.mem.eql(u8, ty, "audio")) {
        return mediaPartToDataUri(a, part);
    }
    return "";
}

/// Ports `mcp_result_to_response` (server-mcp.cpp:225 @1579b0254): the text
/// parts of `result.content[]` joined, media parts rendered as data URI
/// lines, and an `isError` result surfaced.
fn resultToResponse(a: std.mem.Allocator, result: *const json.Value) !json.Value {
    var text: std.ArrayList(u8) = .empty;
    if (result.contains("content") and (try result.at("content")).isArray()) {
        for ((try result.at("content")).array.items) |*part| {
            const piece = try contentPartToText(a, part);
            if (piece.len == 0) {
                continue;
            }
            if (text.items.len != 0) try text.append(a, '\n');
            try text.appendSlice(a, piece);
        }
    }
    var o = mod.common.Obj.init(a);
    if (result.isObject() and try result.value("isError", bool, false)) {
        try o.put("error", if (text.items.len == 0) "MCP tool returned an error" else text.items);
        return o.done();
    }
    try o.put("plain_text_response", text.items);
    return o.done();
}

/// `{"error": {"code": -32603, "message": msg}}`.
fn rpcError(a: std.mem.Allocator, msg: []const u8) !json.Value {
    var e = mod.common.Obj.init(a);
    try e.put("code", @as(i64, -32603));
    try e.put("message", msg);
    var o = mod.common.Obj.init(a);
    try o.put("error", e.done());
    return o.done();
}

/// Ports `server_mcp_transport` (server-mcp.h:50 @1579b0254) and
/// `server_mcp_stdio` (server-mcp.h:95 @1579b0254): one MCP server session
/// over a child's standard streams.
///
///   caller --send_rpc--> to_server   --[writer]--> framing --> server
///   caller <--send_rpc-- from_server <--[reader]-- framing <-- server
pub const Transport = struct {
    name: []const u8,
    timeout_ms: c_int = 30000,

    to_server: StringPipe, // serialized messages we send to the server
    from_server: StringPipe, // serialized messages read from the server

    // per-transport: send_rpc() holds it across the reply wait. guards the members below.
    rpc_mutex: stdlib.sync.Mutex = .{},
    next_id: u64 = 1, // reset to 1 per (re)spawn
    initialized: bool = false,
    last_error: std.ArrayList(u8) = .empty,
    tools: std.ArrayList(ToolDef) = .empty,

    config: *const ServerConfig,
    proc: ?*stdlib.subproc.Subproc = null,
    reader: ?std.Thread = null, // child stdout -> NDJSON de-framing -> from_server
    writer: ?std.Thread = null, // to_server -> NDJSON framing -> child stdin
    errlog: ?std.Thread = null, // child stderr -> debug log (must be drained or the child blocks)

    // cleared by close() or by the reader on stdout EOF; read without rpc_mutex
    running: std.atomic.Value(bool) = .init(false),

    // bounded tail of the child's stderr, for diagnostics when it dies
    err_mu: stdlib.sync.Mutex = .{},
    err_tail: std.ArrayList(u8) = .empty,

    /// The `shared_ptr`'s count.
    refs: std.atomic.Value(u32) = .init(1),

    /// Ports the constructor of `server_mcp_stdio` (server-mcp.cpp:480 @1579b0254).
    ///
    /// Return: a transport with one reference; `release` frees it.
    pub fn create(config: *const ServerConfig) !*Transport {
        const self = try std.heap.c_allocator.create(Transport);
        self.* = .{
            .name = config.name,
            .timeout_ms = config.timeout_ms,
            .to_server = StringPipe.init(std.heap.c_allocator),
            .from_server = StringPipe.init(std.heap.c_allocator),
            .config = config,
        };
        // bound the reply queue: send_rpc only drains during a call, so unsolicited notifications would otherwise grow it without limit
        self.from_server.max_size = 65536;
        return self;
    }

    pub fn retain(self: *Transport) *Transport {
        _ = self.refs.fetchAdd(1, .seq_cst);
        return self;
    }

    /// Drops a reference; the last runs the destructor
    /// (`~server_mcp_stdio`, server-mcp.cpp:487 @1579b0254): the pumps
    /// joined, the child reaped.
    pub fn release(self: *Transport) void {
        if (self.refs.fetchSub(1, .seq_cst) != 1) return;
        self.joinPumps();
        drain(&self.to_server);
        drain(&self.from_server);
        self.to_server.deinit();
        self.from_server.deinit();
        self.last_error.deinit(std.heap.c_allocator);
        self.err_tail.deinit(std.heap.c_allocator);
        for (self.tools.items) |*t| freeDef(t);
        self.tools.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(self);
    }

    fn drain(p: *StringPipe) void {
        p.closeWrite();
        var s: []u8 = undefined;
        while (p.read(&s, null, false)) std.heap.c_allocator.free(s);
    }

    fn setLastError(self: *Transport, comptime fmt: []const u8, args: anytype) void {
        self.last_error.clearRetainingCapacity();
        self.last_error.print(std.heap.c_allocator, fmt, args) catch {};
    }

    /// Ports `server_mcp_transport`'s `send_rpc` (server-mcp.cpp:245 @1579b0254): the
    /// reply, or an `{"error": ...}`; a request abandoned to a stop or the
    /// deadline is cancelled on the server. Assumes `rpc_mutex` is held.
    fn sendRpc(self: *Transport, a: std.mem.Allocator, request: *const json.Value, should_stop: ?StopFn) !json.Value {
        const dumped = try json.dump(std.heap.c_allocator, request, -1);
        if (!(try self.to_server.write(dumped))) {
            std.heap.c_allocator.free(dumped);
            return rpcError(a, "transport closed");
        }

        const has_id = request.contains("id");
        const deadline = stdlib.clock.steadyNs() + @as(i64, self.timeout_ms) * std.time.ns_per_ms;
        const Stop = struct {
            should_stop: ?StopFn,
            deadline: i64,
            fn f(ctx: *anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx));
                return (if (s.should_stop) |p| p.call() else false) or stdlib.clock.steadyNs() >= s.deadline;
            }
        };
        var stop: Stop = .{ .should_stop = should_stop, .deadline = deadline };

        var frame: []u8 = undefined;
        while (self.from_server.read(&frame, .{ .ctx = &stop, .f = Stop.f }, false)) {
            defer std.heap.c_allocator.free(frame);
            const reply = json.parse(a, frame) catch |e| {
                if (e == error.OutOfMemory) return e;
                if (stdlib.clock.steadyNs() >= deadline) break;
                continue; // skip malformed frame
            };
            // no id: a notification. mismatched id: a stale reply from a timed-out request (ids are monotonic, never a future one)
            if (!has_id or (reply.contains("id") and json.Value.eql(try reply.at("id"), try request.at("id")))) {
                return reply;
            }
            if (stdlib.clock.steadyNs() >= deadline) break; // a flood of notifications must not outrun the deadline
        }

        if (should_stop) |s| {
            if (s.call()) {
                try self.notifyCancelled(a, request, "cancelled");
                return rpcError(a, "cancelled");
            }
        }
        if (stdlib.clock.steadyNs() >= deadline) {
            try self.notifyCancelled(a, request, "request timed out");
            return rpcError(a, "request timed out");
        }
        return rpcError(a, "transport closed");
    }

    /// Ports `server_mcp_transport`'s `notify_cancelled` (server-mcp.cpp:289
    /// @1579b0254): MCP cancellation, a notification that lets the server
    /// abandon work nobody waits for anymore (e.g. a slow tool call after
    /// the client dropped the connection). The spec forbids cancelling
    /// `initialize`. Assumes `rpc_mutex` is held.
    fn notifyCancelled(self: *Transport, a: std.mem.Allocator, request: *const json.Value, reason: []const u8) !void {
        if (!request.contains("id")) return;
        if (request.contains("method")) {
            // request.value("method", "")
            const m = try request.at("method");
            if (m.isString() and std.mem.eql(u8, m.string, "initialize")) return;
        }
        var params = mod.common.Obj.init(a);
        try params.put("requestId", try (try request.at("id")).clone(a));
        try params.put("reason", reason);
        var notif = mod.common.Obj.init(a);
        try notif.put("jsonrpc", "2.0");
        try notif.put("method", "notifications/cancelled");
        try notif.put("params", params.done());
        const nv = notif.done();
        const dumped = try json.dump(std.heap.c_allocator, &nv, -1);
        if (!(try self.to_server.write(dumped))) std.heap.c_allocator.free(dumped);
    }

    /// Ports `server_mcp_transport`'s `ensure_init` (server-mcp.cpp:301 @1579b0254): the
    /// `initialize` handshake, once. Assumes `rpc_mutex` is held.
    fn ensureInit(self: *Transport, a: std.mem.Allocator, should_stop: ?StopFn) !bool {
        if (self.initialized) return true;

        var client_info = mod.common.Obj.init(a);
        try client_info.put("name", "llama.cpp");
        try client_info.put("version", "1.0");
        var params = mod.common.Obj.init(a);
        try params.put("protocolVersion", protocol_version);
        try params.put("capabilities", json.Value.emptyObject());
        try params.put("clientInfo", client_info.done());
        var init_req = mod.common.Obj.init(a);
        try init_req.put("jsonrpc", "2.0");
        try init_req.put("id", self.next_id);
        self.next_id += 1;
        try init_req.put("method", "initialize");
        try init_req.put("params", params.done());
        const req = init_req.done();
        const resp = try self.sendRpc(a, &req, should_stop);
        if (!resp.contains("result")) {
            const m = try rpcErrorMessage(&resp);
            self.setLastError("initialize failed: {s}", .{m});
            return false;
        }

        // notifications/initialized: no id, no reply expected
        var notif = mod.common.Obj.init(a);
        try notif.put("jsonrpc", "2.0");
        try notif.put("method", "notifications/initialized");
        const nv = notif.done();
        const nd = try json.dump(std.heap.c_allocator, &nv, -1);
        if (!(try self.to_server.write(nd))) std.heap.c_allocator.free(nd);

        self.initialized = true;
        return true;
    }

    /// Ports `server_mcp_transport`'s `list_tools` (server-mcp.cpp:330 @1579b0254): the
    /// server's tools, asked once and cached.
    ///
    /// Return: copies, owned by the caller (`freeDefs`).
    pub fn listTools(self: *Transport, should_stop: ?StopFn) ![]ToolDef {
        self.rpc_mutex.lock();
        defer self.rpc_mutex.unlock();
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        if (!try self.ensureInit(a, should_stop)) return &.{};
        if (self.tools.items.len != 0) return cloneDefs(self.tools.items);

        var req = mod.common.Obj.init(a);
        try req.put("jsonrpc", "2.0");
        try req.put("id", self.next_id);
        self.next_id += 1;
        try req.put("method", "tools/list");
        const rv = req.done();
        const resp = try self.sendRpc(a, &rv, should_stop);
        if (!resp.contains("result")) {
            const m = try rpcErrorMessage(&resp);
            self.setLastError("tools/list failed: {s}", .{m});
            return &.{};
        }

        const result = try resp.at("result");
        if (result.contains("tools") and (try result.at("tools")).isArray()) {
            for ((try result.at("tools")).array.items) |*t| {
                var def: ToolDef = .{
                    .server_name = try std.heap.c_allocator.dupe(u8, self.name),
                    .name = try std.heap.c_allocator.dupe(u8, try t.value("name", []const u8, "")),
                    .description = try std.heap.c_allocator.dupe(u8, try t.value("description", []const u8, "")),
                };
                if (t.contains("inputSchema")) def.input_schema = try (try t.at("inputSchema")).clone(std.heap.c_allocator);
                try self.tools.append(std.heap.c_allocator, def);
            }
        }
        return cloneDefs(self.tools.items);
    }

    /// Ports `server_mcp_transport`'s `call_tool` (server-mcp.cpp:362 @1579b0254): the
    /// `tools/call` result in the `/tools` shape, or an `{"error": ...}`.
    ///
    /// Return: allocated by `a`.
    pub fn callTool(self: *Transport, a: std.mem.Allocator, tool_name: []const u8, arguments: *const json.Value, should_stop: ?StopFn) !json.Value {
        self.rpc_mutex.lock();
        defer self.rpc_mutex.unlock();
        if (!try self.ensureInit(a, should_stop)) {
            var o = mod.common.Obj.init(a);
            try o.put("error", self.last_error.items);
            return o.done();
        }

        var params = mod.common.Obj.init(a);
        try params.put("name", tool_name);
        try params.put("arguments", try arguments.clone(a));
        var req = mod.common.Obj.init(a);
        try req.put("jsonrpc", "2.0");
        try req.put("id", self.next_id);
        self.next_id += 1;
        try req.put("method", "tools/call");
        try req.put("params", params.done());
        const rv = req.done();
        const resp = try self.sendRpc(a, &rv, should_stop);
        if (resp.contains("error")) {
            var o = mod.common.Obj.init(a);
            try o.put("error", try rpcErrorMessage(&resp));
            return o.done();
        }
        if (resp.contains("result")) return resultToResponse(a, try resp.at("result"));
        var o = mod.common.Obj.init(a);
        try o.put("error", "invalid response from MCP server");
        return o.done();
    }

    /// Ports `server_mcp_stdio`'s `start` (server-mcp.cpp:491 @1579b0254): spawns the
    /// child and its three pumps.
    pub fn start(self: *Transport) bool {
        const config = self.config;
        var argv_s: std.ArrayList([]const u8) = .empty;
        defer argv_s.deinit(std.heap.c_allocator);
        var resolve_arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer resolve_arena.deinit();
        argv_s.append(std.heap.c_allocator, resolveCommand(resolve_arena.allocator(), config.command) catch return false) catch return false;
        argv_s.appendSlice(std.heap.c_allocator, config.args.items) catch return false;

        var options = stdlib.subproc.option_no_window | stdlib.subproc.option_search_user_path;
        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        var envp_s: []const []const u8 = &.{};
        if (config.env.items.len == 0) {
            options |= stdlib.subproc.option_inherit_environment;
        } else {
            envp_s = buildEnv(arena.allocator(), config) catch return false;
        }

        const handle = std.heap.c_allocator.create(stdlib.subproc.Subproc) catch return false;
        handle.* = .{};
        const ok = handle.create(argv_s.items, options, envp_s, if (config.cwd.len == 0) null else config.cwd);
        if (!ok) {
            std.heap.c_allocator.destroy(handle);
            const n = mod.common.dupZ(config.name);
            defer mod.common.freeZ(n);
            const cmd = mod.common.dupZ(config.command);
            defer mod.common.freeZ(cmd);
            mod.common.srv(.wrn, "start", "MCP '%s': failed to spawn '%s'\n", .{ n, cmd });
            return false;
        }

        self.proc = handle;
        self.running.store(true, .seq_cst);
        self.reader = std.Thread.spawn(.{}, readerLoop, .{self}) catch null;
        self.writer = std.Thread.spawn(.{}, writerLoop, .{self}) catch null;
        self.errlog = std.Thread.spawn(.{}, errlogLoop, .{self}) catch null;
        return true;
    }

    /// Ports `server_mcp_stdio`'s `close` (server-mcp.cpp:522 @1579b0254): blocking and
    /// idempotent.
    pub fn close(self: *Transport) void {
        self.joinPumps();
    }

    /// Ports `server_mcp_stdio`'s `is_alive` (server-mcp.cpp:526 @1579b0254): never
    /// blocks behind an in-flight `send_rpc()`.
    pub fn isAlive(self: *Transport) bool {
        return self.running.load(.seq_cst);
    }

    /// Ports `server_mcp_stdio`'s `diagnostics` (server-mcp.cpp:530 @1579b0254): the last
    /// RPC error and the tail of the child's stderr.
    ///
    /// Return: owned by `a`.
    pub fn diagnostics(self: *Transport, a: std.mem.Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        {
            self.rpc_mutex.lock(); // last_error is written by send_rpc's callers
            defer self.rpc_mutex.unlock();
            try out.appendSlice(a, self.last_error.items);
        }
        self.err_mu.lock();
        defer self.err_mu.unlock();
        if (self.err_tail.items.len != 0) {
            if (out.items.len != 0) try out.appendSlice(a, "; ");
            try out.appendSlice(a, "last stderr: ");
            try out.appendSlice(a, self.err_tail.items);
        }
        return out.items;
    }

    /// Ports `server_mcp_stdio`'s `reader_loop` (server-mcp.cpp:546 @1579b0254).
    fn readerLoop(self: *Transport) void {
        const P = struct {
            fn onLine(t: *Transport, line: []u8) bool {
                const ok = t.from_server.write(line) catch false; // false => consumer gone, stop
                if (!ok) std.heap.c_allocator.free(line);
                return ok;
            }
        };
        pumpNdjson(self.proc.?.stdoutFile(), &self.running, self, P.onLine);
        self.running.store(false, .seq_cst);
        self.to_server.closeWrite(); // stop the writer
        self.from_server.closeWrite(); // EOF to any waiting caller
    }

    /// Ports `server_mcp_stdio`'s `writer_loop` (server-mcp.cpp:622 @1579b0254).
    fn writerLoop(self: *Transport) void {
        const Stop = struct {
            fn f(ctx: *anyopaque) bool {
                const t: *Transport = @ptrCast(@alignCast(ctx));
                return !t.running.load(.seq_cst);
            }
        };
        var msg: []u8 = undefined;
        while (self.to_server.read(&msg, .{ .ctx = self, .f = Stop.f }, true)) {
            const framed = std.mem.concat(std.heap.c_allocator, u8, &.{ msg, "\n" }) catch {
                std.heap.c_allocator.free(msg);
                break;
            };
            std.heap.c_allocator.free(msg);
            defer std.heap.c_allocator.free(framed);
            if (!writeAll(self.proc.?.stdinFile(), framed, &self.running)) break; // child gone or shutting down
        }
        self.running.store(false, .seq_cst);
        self.to_server.closeRead(); // fail fast on any further send_rpc write
        self.from_server.closeWrite(); // wake any caller waiting for a reply
    }

    /// Ports `server_mcp_stdio`'s `errlog_loop` (server-mcp.cpp:636 @1579b0254): drains
    /// stderr (an undrained pipe blocks the child), logging it and keeping a
    /// bounded tail for when the server dies.
    fn errlogLoop(self: *Transport) void {
        const err_tail_max: usize = 4096;
        const P = struct {
            fn onLine(t: *Transport, line: []u8) bool {
                defer std.heap.c_allocator.free(line);
                const n = mod.common.dupZ(t.name);
                defer mod.common.freeZ(n);
                const l = mod.common.dupZ(line);
                defer mod.common.freeZ(l);
                mod.common.srv(.dbg, "operator()", "MCP '%s' stderr: %s\n", .{ n, l });
                t.err_mu.lock();
                defer t.err_mu.unlock();
                t.err_tail.appendSlice(std.heap.c_allocator, line) catch |err| switch (err) {
                    error.OutOfMemory => {},
                };
                t.err_tail.append(std.heap.c_allocator, '\n') catch |err| switch (err) {
                    error.OutOfMemory => {},
                };
                if (t.err_tail.items.len > err_tail_max) {
                    t.err_tail.replaceRangeAssumeCapacity(0, t.err_tail.items.len - err_tail_max, &.{});
                }
                return true;
            }
        };
        pumpNdjson(self.proc.?.stderrFile(), &self.running, self, P.onLine);
    }

    /// Ports `server_mcp_stdio`'s `join_pumps` (server-mcp.cpp:652 @1579b0254).
    fn joinPumps(self: *Transport) void {
        const proc = self.proc orelse return;
        self.running.store(false, .seq_cst);
        self.to_server.closeWrite(); // wake the writer if it waits for a message
        self.from_server.closeWrite(); // wake any caller waiting for a reply

        proc.terminate(); // child death unblocks the blocked fread/fwrite

        if (self.writer) |t| t.join();
        if (self.reader) |t| t.join();
        if (self.errlog) |t| t.join();
        self.writer = null;
        self.reader = null;
        self.errlog = null;

        _ = proc.join(); // reap the child: never waiting would leave the pid a zombie for the process lifetime
        proc.deinit();
        std.heap.c_allocator.destroy(proc);
        self.proc = null;
    }
};

/// Ports `mcp_resolve_command` (server-mcp.cpp:397 @1579b0254): on `_WIN32`
/// the command as `SearchPathA` finds it -- exactly, already extensioned,
/// or as an `.exe` on `PATH` -- else with each `PATHEXT` extension in turn
/// (`.COM;.EXE;.BAT;.CMD` when unset), else as given, for the spawn to
/// report; elsewhere as given.
///
/// Return: the command, owned by `a` or borrowed from `command`.
fn resolveCommand(a: std.mem.Allocator, command: []const u8) ![]const u8 {
    if (comptime !is_windows) return command;
    const command_z = try a.dupeSentinel(u8, command, 0);
    const Search = struct {
        fn search(arena: std.mem.Allocator, file: [:0]const u8, ext: ?[*:0]const u8) !?[]const u8 {
            var result: []u8 = &.{};
            while (true) {
                const n = win.SearchPathA(null, file.ptr, ext, @intCast(result.len), if (result.len == 0) null else result.ptr, null);
                if (n == 0) return null;
                if (n < result.len) return result[0..n];
                result = try arena.alloc(u8, @as(usize, n) + 1);
            }
        }
    };
    // exact path / already-extensioned / .exe on PATH
    if (try Search.search(a, command_z, null)) |found| return found;
    const pathext_env = stdlib.env.getenv("PATHEXT");
    const pathext: []const u8 = if (pathext_env) |p| (if (std.mem.span(p).len == 0) ".COM;.EXE;.BAT;.CMD" else std.mem.span(p)) else ".COM;.EXE;.BAT;.CMD";
    var exts = std.mem.splitScalar(u8, pathext, ';');
    while (exts.next()) |ext| {
        if (ext.len == 0) continue;
        const ext_z = try a.dupeSentinel(u8, ext, 0);
        if (try Search.search(a, command_z, ext_z.ptr)) |found| return found;
    }
    return command; // give up and let subprocess.h report the spawn error
}

/// Ports `mcp_parent_env` (server-mcp.cpp:444 @1579b0254): the process's
/// environment, `KEY=VALUE` -- on `_WIN32` the block
/// `GetEnvironmentStringsW` returns, each string through
/// `wstring_to_utf8`; elsewhere the C library's, as `stdlib.env` copied it.
///
/// Return: the strings, owned by `a`.
fn parentEnv(a: std.mem.Allocator) ![]const []const u8 {
    var env: std.ArrayList([]const u8) = .empty;
    if (comptime is_windows) {
        const block = win.GetEnvironmentStringsW() orelse return env.items;
        defer _ = win.FreeEnvironmentStringsW(block);
        var e: [*:0]const u16 = block;
        while (e[0] != 0) {
            const wide = std.mem.span(e);
            try env.append(a, try std.unicode.utf16LeToUtf8Alloc(a, wide));
            e += wide.len + 1;
        }
        return env.items;
    }
    if (stdlib.env.map()) |inherited| {
        var it = inherited.iterator();
        while (it.next()) |e| try env.append(a, try std.mem.concat(a, u8, &.{ e.key_ptr.*, "=", e.value_ptr.* }));
    }
    return env.items;
}

/// Ports `mcp_build_env` (server-mcp.cpp:465 @1579b0254): the parent's
/// environment (`mcp_parent_env`) with the configured overrides applied,
/// `KEY=VALUE`.
fn buildEnv(a: std.mem.Allocator, config: *const ServerConfig) ![]const []const u8 {
    var env: std.ArrayList([]const u8) = .empty;
    for (try parentEnv(a)) |e| {
        const eq = std.mem.findScalar(u8, e, '=') orelse e.len;
        if (!config.findEnv(e[0..eq])) try env.append(a, e);
    }
    for (config.env.items) |kv| try env.append(a, try std.mem.concat(a, u8, &.{ kv.key, "=", kv.value }));
    return env.items;
}

fn cloneDefs(defs: []const ToolDef) ![]ToolDef {
    const out = try std.heap.c_allocator.alloc(ToolDef, defs.len);
    for (defs, 0..) |*d, i| out[i] = try d.clone();
    return out;
}

/// Frees one definition's strings and schema.
pub fn freeDef(d: *ToolDef) void {
    std.heap.c_allocator.free(d.server_name);
    std.heap.c_allocator.free(d.name);
    std.heap.c_allocator.free(d.description);
    d.input_schema.deinit(std.heap.c_allocator);
}

/// Frees what `listTools` returned.
pub fn freeDefs(defs: []ToolDef) void {
    for (defs) |*d| freeDef(d);
    if (defs.len != 0) std.heap.c_allocator.free(defs);
}

// -----------------------------------------------------------------------------
// server_mcp

/// Ports `MCP_COOLDOWN_SECONDS` (server-mcp.cpp:675 @1579b0254).
const cooldown_seconds = 5;
/// Ports `MCP_WARMUP_TIMEOUT_SECONDS` (server-mcp.cpp:676 @1579b0254): caps
/// per-server tool discovery at startup.
const warmup_timeout_seconds = 10;

/// Ports `server_mcp` (server-mcp.h:133 @1579b0254): the configured servers,
/// a live transport per server spawned on first use, and the tools
/// discovered at startup. Declare it before the HTTP context, so it
/// outlives every `/tools` handler.
pub const Mcp = struct {
    configs: std.ArrayList(ServerConfig) = .empty,

    mutex: stdlib.sync.Mutex = .{}, // guards transports, dead_servers, registry

    transports: std.ArrayList(Named(*Transport)) = .empty,
    dead_servers: std.ArrayList(Named(i64)) = .empty, // spawn-failure cooldown
    registry: std.ArrayList(ToolDef) = .empty,

    stopping: std.atomic.Value(bool) = .init(false),

    fn Named(comptime V: type) type {
        return struct { name: []const u8, value: V };
    }

    /// Ports `server_mcp`'s destructor (server-mcp.cpp:678 @1579b0254): shuts
    /// down, then closes every transport.
    pub fn deinit(self: *Mcp) void {
        self.shutdown();
        var to_close: std.ArrayList(*Transport) = .empty;
        defer to_close.deinit(std.heap.c_allocator);
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            for (self.transports.items) |t| to_close.append(std.heap.c_allocator, t.value) catch |err| switch (err) {
                error.OutOfMemory => {},
            };
            self.transports.clearRetainingCapacity();
        }
        for (to_close.items) |t| {
            t.close();
            t.release();
        }
        self.transports.deinit(std.heap.c_allocator);
        self.dead_servers.deinit(std.heap.c_allocator);
        for (self.registry.items) |*d| freeDef(d);
        self.registry.deinit(std.heap.c_allocator);
    }

    /// Ports `server_mcp`'s `create_transport` (server-mcp.cpp:694 @1579b0254): the
    /// only place that names a concrete transport.
    fn createTransport(cfg: *const ServerConfig) !*Transport {
        return Transport.create(cfg);
    }

    /// Ports `server_mcp`'s `shutdown` (server-mcp.cpp:698 @1579b0254): flips the cancel
    /// flag so in-flight calls return. Idempotent.
    pub fn shutdown(self: *Mcp) void {
        self.stopping.store(true, .seq_cst);
    }

    /// Ports `server_mcp`'s `find_config` (server-mcp.cpp:702 @1579b0254).
    fn findConfig(self: *const Mcp, name: []const u8) ?*const ServerConfig {
        for (self.configs.items) |*cfg| {
            if (std.mem.eql(u8, cfg.name, name)) return cfg;
        }
        return null;
    }

    /// Ports `server_mcp`'s `empty` (server-mcp.h:144 @1579b0254): true until
    /// `start` has parsed a server.
    pub fn empty(self: *const Mcp) bool {
        return self.configs.items.len == 0;
    }

    /// The `append` lambda of `start`: one JSON configuration's servers,
    /// names unique across both sources.
    fn append(self: *Mcp, json_str: []const u8) !void {
        var parsed: std.ArrayList(ServerConfig) = .empty;
        defer parsed.deinit(std.heap.c_allocator);
        ServerConfig.parseFromJson(&parsed, json_str) catch |e| {
            if (e == error.OutOfMemory) return e;
            return common_chat.exception.rethrow(error.RuntimeError, e, "failed to parse MCP config JSON: ", "");
        };
        if (parsed.items.len == 0) {
            mod.common.srv(.wrn, "operator()", "%s", .{@as([*:0]const u8, "MCP config: no servers found in JSON\n")});
        }
        for (parsed.items) |p| {
            // names must be unique across both config sources: get_or_create / find_config key on the name
            if (self.findConfig(p.name) != null) {
                const n = mod.common.dupZ(p.name);
                defer mod.common.freeZ(n);
                mod.common.srv(.wrn, "operator()", "MCP config: duplicate server name '%s', skipping\n", .{n});
                continue;
            }
            try self.configs.append(std.heap.c_allocator, p);
        }
    }

    /// Ports `server_mcp`'s `start` (server-mcp.cpp:711 @1579b0254): parses the
    /// configuration (file and inline JSON), then spawns each server once,
    /// lists its tools and shuts it down. Throws on a parse error; a spawn
    /// failure is logged.
    ///
    /// Parameters:
    /// - `config_path`: `--mcp-servers-config`, or empty.
    /// - `config_json`: `--mcp-servers-json`, or empty.
    pub fn start(self: *Mcp, config_path: []const u8, config_json: []const u8) !void {
        if (config_path.len != 0) {
            // `fs_open_ifstream` and `ss << f.rdbuf()`
            const text = (stdlib.file.readStream(stdlib.file.defaultIo(), std.heap.c_allocator, config_path) catch null) orelse
                return common_chat.exception.throw(error.RuntimeError, "failed to open MCP config file: {s}", .{config_path});
            defer std.heap.c_allocator.free(text);
            try self.append(text);
        }
        if (config_json.len != 0) try self.append(config_json);

        if (self.configs.items.len == 0) return;

        var discovered: std.ArrayList(ToolDef) = .empty;
        for (self.configs.items) |*cfg| {
            const t = try createTransport(cfg);
            defer t.release();
            if (!t.start()) {
                var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
                defer arena.deinit();
                const n = mod.common.dupZ(cfg.name);
                defer mod.common.freeZ(n);
                const d = mod.common.dupZ(try t.diagnostics(arena.allocator()));
                defer mod.common.freeZ(d);
                mod.common.srv(.wrn, "start", "MCP warmup: failed to spawn '%s': %s\n", .{ n, d });
                continue;
            }
            // bound warmup per server so an unresponsive one can't stall startup for the full per-call timeout
            const Stop = struct {
                mgr: *Mcp,
                deadline: i64,
                fn f(ctx: ?*anyopaque) bool {
                    const s: *@This() = @ptrCast(@alignCast(ctx.?));
                    return s.mgr.stopping.load(.seq_cst) or stdlib.clock.steadyNs() >= s.deadline;
                }
            };
            var stop: Stop = .{ .mgr = self, .deadline = stdlib.clock.steadyNs() + warmup_timeout_seconds * std.time.ns_per_s };
            const tools = try t.listTools(.{ .ctx = &stop, .f = Stop.f });
            defer if (tools.len != 0) std.heap.c_allocator.free(tools);
            const n = mod.common.dupZ(cfg.name);
            defer mod.common.freeZ(n);
            mod.common.srv(.inf, "start", "MCP warmup: '%s' discovered %zu tools\n", .{ n, tools.len });
            try discovered.appendSlice(std.heap.c_allocator, tools);
            t.close();
        }

        self.mutex.lock();
        defer self.mutex.unlock();
        for (self.registry.items) |*d| freeDef(d);
        self.registry.deinit(std.heap.c_allocator);
        self.registry = discovered;
    }

    /// Ports `server_mcp`'s `list_tools` (server-mcp.cpp:769 @1579b0254).
    ///
    /// Return: copies, owned by the caller (`freeDefs`).
    pub fn listTools(self: *Mcp) ![]ToolDef {
        self.mutex.lock();
        defer self.mutex.unlock();
        return cloneDefs(self.registry.items);
    }

    /// Ports `server_mcp`'s `call_tool` (server-mcp.cpp:774 @1579b0254): lazily
    /// (re)spawns the transport; the MCP result or an `{"error": ...}`.
    /// `should_stop` is or-ed with the manager's cancel flag.
    ///
    /// Return: allocated by `a`.
    pub fn callTool(self: *Mcp, a: std.mem.Allocator, server_name: []const u8, tool_name: []const u8, arguments: *const json.Value, should_stop: ?StopFn) !json.Value {
        const transport = (try self.getOrCreate(server_name)) orelse {
            var o = mod.common.Obj.init(a);
            try o.put("error", try std.mem.concat(a, u8, &.{ "MCP server unavailable: ", server_name }));
            return o.done();
        };
        defer transport.release();

        const Stop = struct {
            mgr: *Mcp,
            should_stop: ?StopFn,
            fn f(ctx: ?*anyopaque) bool {
                const s: *@This() = @ptrCast(@alignCast(ctx.?));
                return s.mgr.stopping.load(.seq_cst) or (if (s.should_stop) |p| p.call() else false);
            }
        };
        var stop: Stop = .{ .mgr = self, .should_stop = should_stop };
        return transport.callTool(a, tool_name, arguments, .{ .ctx = &stop, .f = Stop.f });
    }

    /// Ports `server_mcp`'s `get_or_create` (server-mcp.cpp:789 @1579b0254): the live
    /// transport, respawned when its child died; null during the cooldown
    /// after a failed spawn, or during shutdown.
    ///
    /// Return: a reference the caller releases.
    fn getOrCreate(self: *Mcp, name: []const u8) !?*Transport {
        var to_close: std.ArrayList(*Transport) = .empty; // closed after unlock
        defer to_close.deinit(std.heap.c_allocator);
        var result: ?*Transport = null;

        {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (self.stopping.load(.seq_cst)) return null;

            const now = stdlib.clock.steadyNs();
            for (self.dead_servers.items, 0..) |d, i| {
                if (std.mem.eql(u8, d.name, name)) {
                    if (now < d.value) return null;
                    _ = self.dead_servers.orderedRemove(i);
                    break;
                }
            }

            for (self.transports.items, 0..) |t, i| {
                if (!std.mem.eql(u8, t.name, name)) continue;
                if (t.value.isAlive()) return t.value.retain();
                var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
                defer arena.deinit();
                const n = mod.common.dupZ(name);
                defer mod.common.freeZ(n);
                const d = mod.common.dupZ(try t.value.diagnostics(arena.allocator()));
                defer mod.common.freeZ(d);
                mod.common.srv(.wrn, "get_or_create", "MCP '%s' is no longer alive: %s\n", .{ n, d });
                try to_close.append(std.heap.c_allocator, t.value);
                _ = self.transports.orderedRemove(i);
                break;
            }

            if (self.findConfig(name)) |cfg| {
                const fresh = try createTransport(cfg);
                if (fresh.start() and fresh.isAlive()) {
                    try self.transports.append(std.heap.c_allocator, .{ .name = cfg.name, .value = fresh });
                    result = fresh.retain();
                } else {
                    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
                    defer arena.deinit();
                    const n = mod.common.dupZ(name);
                    defer mod.common.freeZ(n);
                    const d = mod.common.dupZ(try fresh.diagnostics(arena.allocator()));
                    defer mod.common.freeZ(d);
                    mod.common.srv(.wrn, "get_or_create", "MCP '%s': failed to start: %s\n", .{ n, d });
                    try to_close.append(std.heap.c_allocator, fresh);
                    try self.setDead(cfg.name, now + cooldown_seconds * std.time.ns_per_s);
                }
            }
        }

        for (to_close.items) |t| {
            t.close(); // blocking call, no leaks
            t.release();
        }
        return result;
    }

    fn setDead(self: *Mcp, name: []const u8, until: i64) !void {
        for (self.dead_servers.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) {
                d.value = until;
                return;
            }
        }
        try self.dead_servers.append(std.heap.c_allocator, .{ .name = name, .value = until });
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
