//! cpp-httplib's `Server`: binding, the accept loop, one connection's
//! keep-alive loop, reading a request, routing it, and writing the
//! response.
//!
//! # Provenance
//!
//! Ports `Server` from `llama.cpp/vendor/cpp-httplib/httplib.cpp` and its
//! declaration in `llama.cpp/vendor/cpp-httplib/httplib.h` (cpp-httplib
//! 0.69.0, vendored at v1.1.1, `1579b0254`), as far as
//! `llama.cpp/tools/server/server-http.cpp` reaches it. Each declaration
//! names what it ports and the line it began at.
//!
//! # What is not here
//!
//! `server-http.cpp` registers plain handlers for GET, POST and DELETE and
//! `WebSocket` routes and nothing else, so the content-reader handlers,
//! `Put`, `Patch`, `Options` and `CustomRoute` are empty lists in the C and
//! absent here; the routing code that consults them still runs, finds nothing and
//! falls through as the C's does. It sets no logger, error logger,
//! pre-request, post-routing, `Expect: 100-continue` or start handler, so
//! `output_log` and `output_error_log` do nothing and are not called. It
//! never mounts a directory without `--path`: `set_mount_point` and the
//! file handler are not ported (`Context.init` refuses a `public_path`).
//! A route is a `PathParamsMatcher` or, when its pattern holds a regex
//! metacharacter and no `/:`, a `RegexMatcher` over `src/llama/regex.zig`,
//! the port of the libc++ `std::regex` the C compiles. The web UI's asset
//! routes are the server's regex routes: every asset name holds a `.`, which
//! matches any character, as upstream's does.
//!
//! # Exceptions
//!
//! A handler's thrown exception is an error here. Inside `routing` it goes
//! to the exception handler with the error, which reads its message where
//! the C reads `e.what()`; anywhere else it unwinds to
//! `process_and_close_socket` as the C's reaches `serve_guarded`, and the
//! connection closes.

const std = @import("std");
const mod = @import("module.zig");
const llama = @import("llama");
const stdlib = @import("stdlib");

/// `Handler`: a route's callback. An error is an exception it threw.
pub const Handler = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, req: *const mod.message.Request, res: *mod.message.Response) anyerror!void,
};

/// `HandlerResponse` (httplib.h:2293 @1579b0254).
pub const HandlerResponse = enum { handled, unhandled };

/// `HandlerWithResponse`: the pre-routing and error handlers.
pub const HandlerWithResponse = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, req: *const mod.message.Request, res: *mod.message.Response) anyerror!HandlerResponse,
};

/// `ExceptionHandler`: called with the error a route raised, where the C
/// passes its `std::exception_ptr`.
pub const ExceptionHandler = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, req: *const mod.message.Request, res: *mod.message.Response, err: anyerror) anyerror!void,
};

/// `new_task_queue`: makes the queue `listen_internal` hands connections to.
pub const TaskQueueFactory = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, a: std.mem.Allocator) anyerror!mod.thread_pool.TaskQueue,
};

/// Ports `PathParamsMatcher` (httplib.h:2197 @1579b0254): a pattern's
/// literal fragments, and the names of the `:param` segments between them.
const PathParamsMatcher = struct {
    pattern: []const u8,
    static_fragments: std.ArrayList([]const u8) = .empty,
    param_names: std.ArrayList([]const u8) = .empty,

    /// Ports `PathParamsMatcher` (httplib.cpp:8474 @1579b0254), the
    /// constructor. A repeated name throws `std::invalid_argument` in the
    /// C; this returns `error.InvalidArgument`.
    fn init(a: std.mem.Allocator, pattern: []const u8) !PathParamsMatcher {
        var self: PathParamsMatcher = .{ .pattern = pattern };
        const marker = "/:";
        var last_param_end: usize = 0;
        while (true) {
            const from = if (last_param_end == 0) last_param_end else last_param_end - 1;
            const marker_pos = std.mem.findPos(u8, pattern, from, marker) orelse break;
            try self.static_fragments.append(a, pattern[last_param_end .. marker_pos + 1]);
            const param_name_start = marker_pos + marker.len;
            const sep_pos = std.mem.findScalarPos(u8, pattern, param_name_start, '/') orelse pattern.len;
            const param_name = pattern[param_name_start..sep_pos];
            for (self.param_names.items) |n| if (std.mem.eql(u8, n, param_name)) return error.InvalidArgument;
            try self.param_names.append(a, param_name);
            last_param_end = sep_pos + 1;
        }
        if (last_param_end < pattern.len) try self.static_fragments.append(a, pattern[last_param_end..]);
        return self;
    }

    /// Ports `match` (httplib.cpp:8523 @1579b0254), a member of
    /// `PathParamsMatcher`: fills `path_params` as it goes, so a failed
    /// match can leave some behind, as the C's does.
    fn match(self: *const PathParamsMatcher, req: *mod.message.Request) error{OutOfMemory}!bool {
        req.path_params.clearRetainingCapacity();
        if (self.param_names.items.len == 0) return std.mem.eql(u8, req.path, self.pattern);
        const path = req.path;
        var starting_pos: usize = 0;
        for (self.static_fragments.items, 0..) |fragment, i| {
            if (starting_pos + fragment.len > path.len) return false;
            // strncmp: a NUL in the path ends the comparison as a mismatch,
            // no fragment holding one
            if (!std.mem.eql(u8, path[starting_pos..][0..fragment.len], fragment)) return false;
            starting_pos += fragment.len;
            if (i >= self.param_names.items.len) continue;
            const sep_pos = std.mem.findScalarPos(u8, path, starting_pos, '/') orelse path.len;
            try req.path_params.append(req.a, .{ .key = self.param_names.items[i], .value = path[starting_pos..sep_pos] });
            starting_pos = sep_pos + 1;
        }
        return starting_pos >= path.len;
    }
};

/// Ports `RegexMatcher` (httplib.h:2226 @1579b0254): the whole path
/// against a `std::regex` of the pattern.
const RegexMatcher = struct {
    pattern: []const u8,
    regex: llama.regex.Regex,

    /// `CPPHTTPLIB_REGEX_ROUTE_PATH_MAX_LENGTH` (httplib.h:187 @1579b0254).
    const path_max_length = 256;

    /// Ports `match` (httplib.cpp:8570 @1579b0254), a member of
    /// `RegexMatcher`: an overlong path is a non-match rather than a risk of
    /// overflowing the stack in `std::regex_match`. The C keeps the
    /// sub-matches in `request.matches`, which no handler of the server's
    /// reads; this drops them.
    fn match(self: *const RegexMatcher, req: *mod.message.Request) bool {
        req.path_params.clearRetainingCapacity();
        if (req.path.len > path_max_length) return false;
        var m: llama.regex.Match = .init();
        defer m.deinit();
        return self.regex.match(req.path, &m);
    }
};

/// `MatcherBase`'s two implementations.
const Matcher = union(enum) {
    params: PathParamsMatcher,
    regex: RegexMatcher,

    fn pattern(self: *const Matcher) []const u8 {
        return switch (self.*) {
            inline else => |*m| m.pattern,
        };
    }

    fn match(self: *const Matcher, req: *mod.message.Request) error{OutOfMemory}!bool {
        return switch (self.*) {
            .params => |*m| m.match(req),
            .regex => |*m| m.match(req),
        };
    }

    fn deinit(self: *Matcher, a: std.mem.Allocator) void {
        switch (self.*) {
            .params => |*m| {
                m.static_fragments.deinit(a);
                m.param_names.deinit(a);
            },
            .regex => |*m| m.regex.deinit(),
        }
        a.free(self.pattern());
    }
};

/// One route: its matcher and its handler.
const Route = struct { matcher: Matcher, handler: Handler };

/// `WebSocketHandler` (httplib.h:2310 @1579b0254): runs for the life of the
/// connection.
pub const WebSocketHandler = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, req: *const mod.message.Request, ws: *mod.ws.WebSocket) void,
};

/// Ports `WebSocketHandlerEntry` (httplib.h:2647 @1579b0254), with no
/// subprotocol selector.
const WebSocketRoute = struct { matcher: Matcher, handler: WebSocketHandler };

/// Ports `Server` (httplib.h:2286 @1579b0254). `compress_` (0.64.0's
/// `set_compress`) is not a member: no content coding is compiled in, so
/// `encoding_type` answers `None` whatever it says. Nor are 0.69.0's
/// keep-alive parking (`set_keep_alive_parking`, off by
/// `CPPHTTPLIB_KEEPALIVE_PARKING` and never turned on: its poller, event
/// loop and parked connections), accept handler, or
/// `websocket_max_message_length_` setter: `server-http.cpp` sets none.
pub const Server = struct {
    allocator: std.mem.Allocator,
    new_task_queue: ?TaskQueueFactory = null,

    svr_sock: std.atomic.Value(mod.socket.Socket) = .init(mod.socket.invalid_socket),
    keep_alive_max_count: usize = mod.detail.keepalive_max_count,
    keep_alive_timeout_sec: i64 = mod.detail.keepalive_timeout_second,
    read_timeout_sec: i64 = mod.detail.server_read_timeout_second,
    read_timeout_usec: i64 = 0,
    write_timeout_sec: i64 = mod.detail.server_write_timeout_second,
    write_timeout_usec: i64 = 0,
    idle_interval_sec: i64 = 0,
    idle_interval_usec: i64 = 0,
    payload_max_length: usize = mod.detail.payload_max_length,

    is_running: std.atomic.Value(bool) = .init(false),
    is_decommissioned: std.atomic.Value(bool) = .init(false),
    has_invalid_registration: bool = false,

    get_handlers: std.ArrayList(Route) = .empty,
    post_handlers: std.ArrayList(Route) = .empty,
    delete_handlers: std.ArrayList(Route) = .empty,
    websocket_handlers: std.ArrayList(WebSocketRoute) = .empty,

    error_handler: ?HandlerWithResponse = null,
    exception_handler: ?ExceptionHandler = null,
    pre_routing_handler: ?HandlerWithResponse = null,

    address_family: c_int = mod.socket.k.AF_UNSPEC,
    tcp_nodelay: bool = mod.detail.tcp_nodelay,
    ipv6_v6only: bool = false,
    socket_options: mod.socket.SocketOptions = .{ .func = mod.socket.defaultSocketOptions },
    default_headers: mod.detail.Headers = .{},

    /// Ports `is_stopping` (httplib.h:2485 @1579b0254), a member of
    /// `Server`: `stop` takes the listening socket away; `listen` then waits
    /// for the handlers.
    pub fn isStopping(self: *const Server) bool {
        return self.svr_sock.load(.seq_cst) == mod.socket.invalid_socket;
    }

    /// The `stopping` lambda `process_request` hands a WebSocket: a server
    /// connection's view of `stop`.
    fn stoppingThunk(ctx: ?*anyopaque) bool {
        const self: *const Server = @ptrCast(@alignCast(ctx.?));
        return self.isStopping();
    }

    /// Ports `Server` (httplib.cpp:9410 @1579b0254), the constructor:
    /// ignores `SIGPIPE`, as the C does; `set_keep_alive_parking(false)`
    /// leaves nothing to set.
    ///
    /// Parameters:
    /// - `allocator`: the server's routes and strings; must be thread-safe,
    ///   since each connection's arena draws on it.
    ///
    /// Return: the server, heap-allocated since its workers point at it.
    pub fn create(allocator: std.mem.Allocator) error{OutOfMemory}!*Server {
        const self = try allocator.create(Server);
        self.* = .{ .allocator = allocator };
        mod.socket.ignoreSigpipe();
        return self;
    }

    /// Frees the server; it must have stopped listening.
    pub fn destroy(self: *Server) void {
        const a = self.allocator;
        for ([_]*std.ArrayList(Route){ &self.get_handlers, &self.post_handlers, &self.delete_handlers }) |list| {
            for (list.items) |*r| r.matcher.deinit(a);
            list.deinit(a);
        }
        for (self.websocket_handlers.items) |*r| r.matcher.deinit(a);
        self.websocket_handlers.deinit(a);
        for (self.default_headers.entries.items) |e| {
            a.free(e.key);
            a.free(e.value);
        }
        self.default_headers.entries.deinit(a);
        a.destroy(self);
    }

    /// Ports `make_matcher` (httplib.cpp:9424 @1579b0254), a member of
    /// `Server`, with `add_handler`: `/:` or no regex metacharacter makes a
    /// `PathParamsMatcher`, anything else a `RegexMatcher`, whose
    /// `std::regex_error` on a malformed pattern is `error.RegexError`.
    fn makeMatcher(self: *Server, pattern: []const u8) !Matcher {
        const a = self.allocator;
        const owned = try a.dupe(u8, pattern);
        errdefer a.free(owned);
        return if (std.mem.find(u8, pattern, "/:") == null and std.mem.findAny(u8, pattern, ".^$|()[]{}*+?\\") != null)
            .{ .regex = .{ .pattern = owned, .regex = llama.regex.Regex.compile(owned) catch return error.RegexError } }
        else
            .{ .params = try PathParamsMatcher.init(a, owned) };
    }

    fn addHandler(self: *Server, list: *std.ArrayList(Route), pattern: []const u8, handler: Handler) !void {
        try list.append(self.allocator, .{ .matcher = try self.makeMatcher(pattern), .handler = handler });
    }

    /// Ports `WebSocket` (httplib.cpp:9541 @1579b0254), a member of `Server`.
    pub fn webSocket(self: *Server, pattern: []const u8, handler: WebSocketHandler) !void {
        try self.websocket_handlers.append(self.allocator, .{ .matcher = try self.makeMatcher(pattern), .handler = handler });
    }

    /// Ports `Get` (httplib.cpp:9442 @1579b0254), a member of `Server`.
    pub fn get(self: *Server, pattern: []const u8, handler: Handler) !void {
        try self.addHandler(&self.get_handlers, pattern, handler);
    }

    /// Ports `Post` (httplib.cpp:9446 @1579b0254), a member of `Server`.
    pub fn post(self: *Server, pattern: []const u8, handler: Handler) !void {
        try self.addHandler(&self.post_handlers, pattern, handler);
    }

    /// Ports `Delete` (httplib.cpp:9476 @1579b0254), a member of `Server`.
    pub fn delete(self: *Server, pattern: []const u8, handler: Handler) !void {
        try self.addHandler(&self.delete_handlers, pattern, handler);
    }

    /// Ports `set_error_handler_core` (httplib.cpp:9624 @1579b0254), a
    /// member of `Server`: a handler without an answer, which counts as
    /// `Handled` whatever it does.
    pub fn setErrorHandler(self: *Server, handler: Handler) error{OutOfMemory}!void {
        const Wrap = struct {
            h: Handler,
            fn call(ctx: ?*anyopaque, req: *const mod.message.Request, res: *mod.message.Response) anyerror!HandlerResponse {
                const w: *@This() = @ptrCast(@alignCast(ctx.?));
                try w.h.func(w.h.ctx, req, res);
                return .handled;
            }
        };
        const w = try self.allocator.create(Wrap);
        w.* = .{ .h = handler };
        self.error_handler = .{ .ctx = w, .func = Wrap.call };
    }

    /// Ports `set_exception_handler` (httplib.cpp:9633 @1579b0254), a member
    /// of `Server`.
    pub fn setExceptionHandler(self: *Server, handler: ExceptionHandler) void {
        self.exception_handler = handler;
    }

    /// Ports `set_pre_routing_handler` (httplib.cpp:9638 @1579b0254), a
    /// member of `Server`.
    pub fn setPreRoutingHandler(self: *Server, handler: HandlerWithResponse) void {
        self.pre_routing_handler = handler;
    }

    /// Ports `set_address_family` (httplib.cpp:9684 @1579b0254), a member of
    /// `Server`.
    pub fn setAddressFamily(self: *Server, family: c_int) void {
        self.address_family = family;
    }

    /// Ports `set_ipv6_v6only` (httplib.cpp:9694 @1579b0254), a member of
    /// `Server`: `IPV6_V6ONLY` on an IPv6 listening socket.
    pub fn setIpv6V6only(self: *Server, on: bool) void {
        self.ipv6_v6only = on;
    }

    /// Ports `set_socket_options` (httplib.cpp:9699 @1579b0254), a member of
    /// `Server`.
    pub fn setSocketOptions(self: *Server, socket_options: mod.socket.SocketOptions) void {
        self.socket_options = socket_options;
    }

    /// Ports `set_default_headers` (httplib.cpp:9704 @1579b0254), a member
    /// of `Server`: every response starts with these. The strings are
    /// copied.
    pub fn setDefaultHeaders(self: *Server, headers: []const mod.detail.Headers.Entry) error{OutOfMemory}!void {
        const a = self.allocator;
        for (headers) |h| _ = try self.default_headers.emplace(a, try a.dupe(u8, h.key), try a.dupe(u8, h.value));
    }

    /// Ports `set_read_timeout` (httplib.cpp:9744 @1579b0254), a member of
    /// `Server`.
    pub fn setReadTimeout(self: *Server, sec: i64, usec: i64) void {
        self.read_timeout_sec = sec;
        self.read_timeout_usec = usec;
    }

    /// Ports `set_write_timeout` (httplib.cpp:9750 @1579b0254), a member of
    /// `Server`.
    pub fn setWriteTimeout(self: *Server, sec: i64, usec: i64) void {
        self.write_timeout_sec = sec;
        self.write_timeout_usec = usec;
    }

    /// Ports `bind_to_port` (httplib.cpp:9825 @1579b0254), a member of
    /// `Server`.
    pub fn bindToPort(self: *Server, host: [:0]const u8, port: c_int) bool {
        const ret = self.bindInternal(host, port, 0);
        if (ret == -1) self.is_decommissioned.store(true, .seq_cst);
        return ret >= 0;
    }

    /// Ports `bind_to_any_port` (httplib.cpp:9831 @1579b0254), a member of
    /// `Server`.
    ///
    /// Return: the port bound, or -1.
    pub fn bindToAnyPort(self: *Server, host: [:0]const u8) c_int {
        const ret = self.bindInternal(host, 0, 0);
        if (ret == -1) self.is_decommissioned.store(true, .seq_cst);
        return ret;
    }

    /// Ports `listen_after_bind` (httplib.cpp:9837 @1579b0254), a member of
    /// `Server`: the accept loop, until `stop`.
    pub fn listenAfterBind(self: *Server) bool {
        return self.listenInternal();
    }

    /// Ports `wait_until_ready` (httplib.cpp:9846 @1579b0254), a member of
    /// `Server`: polls every millisecond.
    pub fn waitUntilReady(self: *const Server) void {
        while (!self.is_running.load(.seq_cst) and !self.is_decommissioned.load(.seq_cst)) stdlib.clock.sleepUs(1000);
    }

    /// Ports `stop` (httplib.cpp:9852 @1579b0254), a member of `Server`:
    /// closes the listening socket, which ends the accept loop. With no
    /// parking state, `release_listen` is never asked.
    pub fn stop(self: *Server) void {
        const sock = self.svr_sock.swap(mod.socket.invalid_socket, .seq_cst);
        if (sock != mod.socket.invalid_socket) {
            _ = mod.socket.shutdownSocket(sock);
            _ = mod.socket.closeSocket(sock);
        }
        self.is_decommissioned.store(false, .seq_cst);
    }

    /// Ports `create_server_socket` (httplib.cpp:10411 @1579b0254), a member
    /// of `Server`.
    fn createServerSocket(self: *Server, host: [:0]const u8, port: c_int, socket_flags: c_int) mod.socket.Socket {
        const S = struct {
            fn bindListen(_: ?*anyopaque, sock: mod.socket.Socket, addr: ?*const anyopaque, addrlen: u32, _: *bool) bool {
                mod.socket.bindAndListen(sock, addr, addrlen, mod.detail.listen_backlog) catch return false;
                return true;
            }
        };
        return mod.socket.createSocket(host, "", port, self.address_family, socket_flags, self.tcp_nodelay, self.ipv6_v6only, self.socket_options, .{ .ctx = null, .func = S.bindListen });
    }

    /// Ports `bind_internal` (httplib.cpp:10430 @1579b0254), a member of
    /// `Server`.
    fn bindInternal(self: *Server, host: [:0]const u8, port: c_int, socket_flags: c_int) c_int {
        if (self.is_decommissioned.load(.seq_cst)) return -1;
        if (self.has_invalid_registration) return -1;
        const sock = self.createServerSocket(host, port, socket_flags);
        self.svr_sock.store(sock, .seq_cst);
        if (sock == mod.socket.invalid_socket) return -1;
        if (port == 0) return mod.socket.boundPort(sock) catch -1;
        return port;
    }

    /// Ports `listen_internal` (httplib.cpp:10460 @1579b0254), a member of
    /// `Server`: with parking never turned on, the accept loop. No start
    /// handler is set.
    fn listenInternal(self: *Server) bool {
        if (self.is_decommissioned.load(.seq_cst) or self.svr_sock.load(.seq_cst) == mod.socket.invalid_socket) {
            self.is_decommissioned.store(true, .seq_cst);
            return false;
        }
        var ret = true;
        self.is_running.store(true, .seq_cst);
        defer self.is_running.store(false, .seq_cst);
        {
            const queue = self.makeTaskQueue() catch {
                // the C's `new_task_queue()` throws out of `listen_after_bind`
                self.is_decommissioned.store(true, .seq_cst);
                return false;
            };
            defer queue.destroy();
            ret = self.acceptLoop(queue);
            queue.shutdown();
        }
        self.is_decommissioned.store(!ret, .seq_cst);
        return ret;
    }

    /// Ports `admit_accepted_socket` (httplib.cpp:10490 @1579b0254), a
    /// member of `Server`: the read and write timeouts and `TCP_NODELAY`
    /// set. No accept handler is set, so none refuses it.
    fn admitAcceptedSocket(self: *const Server, sock: mod.socket.Socket) bool {
        _ = mod.socket.setSocketOptTime(sock, mod.socket.k.SOL_SOCKET, mod.socket.k.SO_RCVTIMEO, self.read_timeout_sec, self.read_timeout_usec);
        _ = mod.socket.setSocketOptTime(sock, mod.socket.k.SOL_SOCKET, mod.socket.k.SO_SNDTIMEO, self.write_timeout_sec, self.write_timeout_usec);
        if (self.tcp_nodelay) _ = mod.socket.setSocketOpt(sock, mod.socket.k.IPPROTO_TCP, mod.socket.k.TCP_NODELAY, 1);
        return true;
    }

    /// Ports `accept_loop` (httplib.cpp:10508 @1579b0254), a member of
    /// `Server`: each connection served on one worker thread for its whole
    /// life, until the listening socket closes.
    fn acceptLoop(self: *Server, queue: mod.thread_pool.TaskQueue) bool {
        var ret = true;
        while (self.svr_sock.load(.seq_cst) != mod.socket.invalid_socket) {
            if (self.idle_interval_sec > 0 or self.idle_interval_usec > 0) {
                const val = mod.socket.selectRead(self.svr_sock.load(.seq_cst), self.idle_interval_sec, self.idle_interval_usec);
                if (val == 0) continue;
            }
            const sock = mod.socket.acceptSocket(self.svr_sock.load(.seq_cst));
            if (sock == mod.socket.invalid_socket) {
                if (mod.socket.isAcceptResourceError()) {
                    stdlib.clock.sleepUs(1);
                    continue;
                } else if (mod.socket.isAcceptTransientError()) {
                    continue;
                }
                if (self.abandonListenSocket()) ret = false;
                break;
            }
            if (!self.admitAcceptedSocket(sock)) continue;
            if (!queue.enqueue(.{ .ctx = self, .arg = @intCast(sock), .run = processAndCloseSocketTask })) {
                _ = mod.socket.shutdownSocket(sock);
                _ = mod.socket.closeSocket(sock);
            }
        }
        return ret;
    }

    /// Ports `abandon_listen_socket` (httplib.cpp:11376 @1579b0254), a
    /// member of `Server`: after `accept` failed for good, the descriptor
    /// taken out of `svr_sock` before it is closed, which settles the race
    /// with a concurrent `stop`. No error logger is set.
    ///
    /// Return: false when `stop` took it first.
    fn abandonListenSocket(self: *Server) bool {
        const sock = self.svr_sock.swap(mod.socket.invalid_socket, .seq_cst);
        if (sock == mod.socket.invalid_socket) return false;
        _ = mod.socket.closeSocket(sock);
        return true;
    }

    /// `new_task_queue()`, or the C's default pool:
    /// `CPPHTTPLIB_THREAD_POOL_COUNT` threads, four times that at most.
    fn makeTaskQueue(self: *Server) !mod.thread_pool.TaskQueue {
        if (self.new_task_queue) |f| return f.func(f.ctx, self.allocator);
        const hw = stdlib.thread.hardwareConcurrency();
        const n: usize = @max(8, if (hw > 0) hw - 1 else 0);
        return (try mod.thread_pool.ThreadPool.create(self.allocator, n, n * 4)).taskQueue();
    }

    fn processAndCloseSocketTask(ctx: *anyopaque, arg: usize) void {
        const self: *Server = @ptrCast(@alignCast(ctx));
        _ = self.processAndCloseSocket(@intCast(arg));
    }

    /// Ports `process_and_close_socket` (httplib.cpp:11343 @1579b0254), a
    /// member of `Server`, with `serve_guarded` (httplib.h:2466
    /// @1579b0254): an error escaping a request ends the connection, as an
    /// exception escaping one does.
    fn processAndCloseSocket(self: *Server, sock: mod.socket.Socket) bool {
        var addrs = std.heap.ArenaAllocator.init(self.allocator);
        defer addrs.deinit();
        var remote_addr: []const u8 = "";
        var remote_port: c_int = 0;
        mod.socket.getRemoteIpAndPort(addrs.allocator(), sock, &remote_addr, &remote_port) catch |err| switch (err) {
            error.OutOfMemory => {},
        };
        var local_addr: []const u8 = "";
        var local_port: c_int = 0;
        mod.socket.getLocalIpAndPort(addrs.allocator(), sock, &local_addr, &local_port) catch |err| switch (err) {
            error.OutOfMemory => {},
        };
        const ret = self.processServerSocket(sock, remote_addr, remote_port, local_addr, local_port) catch false;
        mod.socket.drainAndCloseSocket(sock);
        return ret;
    }

    /// Ports `process_server_socket` (httplib.cpp:2136 @1579b0254) and
    /// `process_server_socket_core` (httplib.cpp:2116 @1579b0254): up to
    /// `keep_alive_max_count` requests on one `SocketStream`, while the peer
    /// keeps sending; the last is answered with `Connection: close`. A count
    /// of 0 sets no limit. A pipelined request already in the stream's buffer
    /// is served without waiting for the socket, whose bytes it no longer
    /// holds.
    fn processServerSocket(self: *Server, sock: mod.socket.Socket, remote_addr: []const u8, remote_port: c_int, local_addr: []const u8, local_port: c_int) !bool {
        // One stream per connection: its read buffer can already hold the start of
        // the next, pipelined request.
        var strm: mod.socket.SocketStream = .{
            .sock = sock,
            .read_timeout_sec = self.read_timeout_sec,
            .read_timeout_usec = self.read_timeout_usec,
            .write_timeout_sec = self.write_timeout_sec,
            .write_timeout_usec = self.write_timeout_usec,
        };
        var served: usize = 0;
        var ret = false;
        while (self.keep_alive_max_count == 0 or served < self.keep_alive_max_count) : (served += 1) {
            if (!strm.isReadable()) {
                // `wait_for_next_request`
                if (!mod.socket.keepAlive(&self.svr_sock, sock, self.keep_alive_timeout_sec)) break;
                strm.readable_hint = true;
            }
            const close_connection = served + 1 == self.keep_alive_max_count;
            var connection_closed = false;
            ret = try self.processRequest(&strm, remote_addr, remote_port, local_addr, local_port, close_connection, &connection_closed);
            if (!ret or connection_closed) break;
        }
        return ret;
    }

    /// Ports `builtin_methods` (httplib.cpp:9490 @1579b0254), a member of
    /// `Server`.
    fn isBuiltinMethod(m: []const u8) bool {
        inline for (.{ "GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH", "PRI" }) |b| {
            if (std.mem.eql(u8, m, b)) return true;
        }
        return false;
    }

    /// Ports `parse_request_line` (httplib.cpp:9866 @1579b0254), a member of
    /// `Server`: exactly one SP between three non-empty parts ending in
    /// CRLF, a built-in method, HTTP/1.0 or 1.1, a target of visible
    /// characters with no fragment, the path decoded and the query parsed.
    fn parseRequestLine(s: []const u8, req: *mod.message.Request) !bool {
        const a = req.a;
        if (s.len < 2 or s[s.len - 2] != '\r' or s[s.len - 1] != '\n') return false;
        const line = s[0 .. s.len - 2];
        // RFC 9112 §3: exactly one SP between the method, the target and the
        // version. Taking other whitespace as a separator too lets recipients
        // that parse more strictly see a different request.
        if (std.mem.count(u8, line, " ") != 2) return false;
        const sp1 = std.mem.findScalar(u8, line, ' ').?;
        const sp2 = std.mem.findScalarPos(u8, line, sp1 + 1, ' ').?;
        if (sp1 == 0 or sp2 == sp1 + 1 or sp2 + 1 == line.len) return false;
        req.method = try a.dupe(u8, line[0..sp1]);
        req.target = try a.dupe(u8, line[sp1 + 1 .. sp2]);
        req.version = try a.dupe(u8, line[sp2 + 1 ..]);
        if (!isBuiltinMethod(req.method)) return false;
        if (!std.mem.eql(u8, req.version, "HTTP/1.1") and !std.mem.eql(u8, req.version, "HTTP/1.0")) return false;
        // A request-target has no fragment (RFC 9112 §3.2), and one stripped here
        // would leave this server routing a different path than a cache or a
        // filter in front of it sees.
        if (!mod.detail.isRequestTarget(req.target) or std.mem.findScalar(u8, req.target, '#') != null) return false;
        const d = mod.detail.divide(req.target, '?');
        req.path = try mod.detail.decodePathComponent(a, d.lhs);
        try mod.detail.parseQueryText(a, d.rhs, &req.params);
        return true;
    }

    /// Ports `process_request` (httplib.cpp:10917 @1579b0254), a member of
    /// `Server`: one request off `strm` and its response back. `100
    /// Continue` is owed here and sent only when the body is read
    /// (`read_content_core`). A response that says `Connection: close`
    /// ends the connection, whichever path wrote it. A body the handlers
    /// left unread is drained up to `CPPHTTPLIB_UNREAD_PAYLOAD_MAX_LENGTH`
    /// within the read timeout, or the connection closes.
    ///
    /// Return: whether the connection may carry another request; an error
    /// is an exception escaping outside `routing`.
    fn processRequest(self: *Server, strm: *mod.socket.SocketStream, remote_addr: []const u8, remote_port: c_int, local_addr: []const u8, local_port: c_int, close_connection: bool, connection_closed: *bool) !bool {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();

        var buf: [2048]u8 = undefined;
        var line_reader = mod.socket.LineReader.init(a, strm, &buf);

        // The read timeout bounds the request line and headers as a whole, so a
        // client sending them a byte at a time cannot hold the worker any longer.
        const read_timeout_msec = self.read_timeout_sec * 1000 + @divTrunc(self.read_timeout_usec, 1000);
        strm.setMaxTimeout(read_timeout_msec);

        if (!try line_reader.getline()) return false;

        // RFC 9112 2.2: ignore an empty line received before the request-line. Some
        // clients send an extra CRLF after a request body, which would otherwise be
        // parsed as the next request on a persistent connection.
        if (std.mem.eql(u8, line_reader.cstr(), "\r\n") and !try line_reader.getline()) return false;

        var req: mod.message.Request = .{ .a = a, .remote_addr = remote_addr, .remote_port = remote_port, .local_addr = local_addr, .local_port = local_port };
        var res: mod.message.Response = .{ .a = a, .headers = try self.default_headers.clone(a) };
        defer res.deinit();

        // RFC 9112 §9.6: a server that sends the "close" connection option must
        // close the connection after that response, whichever path wrote it (an
        // error status, a handler, or a rejected request).
        defer if (mod.detail.hasHeaderToken(&res.headers, "Connection", "close")) {
            connection_closed.* = true;
        };

        // A rejected message leaves the rest of it (and any body) unread, so the
        // connection cannot be reused.
        if (!try parseRequestLine(line_reader.cstr(), &req)) {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.bad_request_400;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        if (!try mod.message.readHeaders(a, strm, &req.headers)) {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.bad_request_400;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        strm.setMaxTimeout(0);

        // a Content-Length that is not a valid decimal length ("42, 42", "+42",
        // empty) would otherwise be read as "no body"
        var is_invalid_content_length = false;
        _ = mod.detail.getHeaderValueU64(&req.headers, "Content-Length", 0, &is_invalid_content_length);
        if (is_invalid_content_length or
            mod.detail.hasConflictingContentLength(&req.headers) or
            (req.hasHeader("Transfer-Encoding") and !mod.detail.isChunkedTransferEncoding(&req.headers)))
        {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.bad_request_400;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        // RFC 9112 6.1: a lone "chunked" is the only transfer coding implemented
        if (req.hasHeader("Transfer-Encoding") and
            (req.headers.count("Transfer-Encoding") != 1 or
                !mod.detail.caseIgnoreEqual(req.getHeaderValue("Transfer-Encoding"), "chunked")))
        {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.not_implemented_501;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        // RFC 9112 §6.1: a Transfer-Encoding alongside a Content-Length, or in an
        // HTTP/1.0 request, is honoured, but the connection closes after the
        // response.
        if (mod.message.hasFaultyTransferEncoding(&req)) connection_closed.* = true;

        // RFC 9112 §3.2: Reject more than one Host field line, an invalid Host
        // value, or none in HTTP/1.1, so that every recipient of the request sees
        // the same authority.
        const host_count = req.headers.count("Host");
        if (host_count > 1 or (host_count == 0 and std.mem.eql(u8, req.version, "HTTP/1.1")) or !mod.detail.isHost(req.getHeaderValue("Host"))) {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.bad_request_400;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        if (req.target.len > mod.detail.request_uri_max_length) {
            connection_closed.* = true;
            res.status = mod.detail.StatusCode.uri_too_long_414;
            return self.writeResponse(strm, close_connection, &req, &res);
        }
        if (mod.detail.hasHeaderToken(&req.headers, "Connection", "close")) connection_closed.* = true;
        if (std.mem.eql(u8, req.version, "HTTP/1.0") and !mod.detail.hasHeaderToken(&req.headers, "Connection", "keep-alive")) connection_closed.* = true;

        // no trusted proxies are set, so X-Forwarded-For is never honoured
        req.remote_addr = remote_addr;
        req.remote_port = remote_port;
        req.local_addr = local_addr;
        req.local_port = local_port;

        if (req.hasHeader("Accept")) {
            const accept_header = try mod.detail.getCombinedHeaderValue(a, &req.headers, "Accept");
            if (!try mod.detail.parseAcceptHeader(a, accept_header)) {
                connection_closed.* = true;
                res.status = mod.detail.StatusCode.bad_request_400;
                return self.writeResponse(strm, close_connection, &req, &res);
            }
        }
        // RFC 9110 14.2: range handling is defined only for GET (and so for HEAD)
        if ((std.mem.eql(u8, req.method, "GET") or std.mem.eql(u8, req.method, "HEAD")) and req.hasHeader("Range")) {
            const range_header_value = req.getHeaderValue("Range");
            // RFC 9110 14.2: a range unit other than bytes must be ignored
            const unit = range_header_value[0 .. std.mem.indexOfScalar(u8, range_header_value, '=') orelse range_header_value.len];
            if (mod.detail.caseIgnoreEqual(unit, "bytes") and !try mod.detail.parseRangeHeader(a, range_header_value, &req.ranges)) {
                connection_closed.* = true;
                res.status = mod.detail.StatusCode.range_not_satisfiable_416;
                return self.writeResponse(strm, close_connection, &req, &res);
            }
        }

        // `100 Continue` itself is deferred until the body is actually read (see
        // read_content_core), so a request rejected by a later handler never
        // invites the client to send a body nobody will read.
        if (!std.mem.eql(u8, req.version, "HTTP/1.0") and mod.detail.hasHeaderToken(&req.headers, "Expect", "100-continue")) {
            // no Expect: 100-continue handler is set, so the status is 100
            req.expect_100_continue_pending = true;
        }

        req.sock = strm.sock;

        // The response says so when this connection closes after it.
        const close_after_response = close_connection or connection_closed.*;

        // An upgrade request has been through pre-routing before it reaches routing()
        const is_upgrade = mod.detail.isWebsocketUpgrade(req.method, &req.headers);
        if (is_upgrade) {
            // A response given here leaves the body unread, and it would be parsed as
            // the next request.
            const close_if_answered = close_after_response or mod.message.hasFramedBody(&req);

            // no pre-request handler is set, and no route has a subprotocol selector
            var ws_route: ?*const WebSocketRoute = null;
            const answered = self.answerBeforeUpgrade(&req, &res, &ws_route) catch |err| answered: {
                if (!try self.handleException(&req, &res, err)) {
                    return self.writeResponse(strm, close_if_answered, &req, &res);
                }
                break :answered true;
            };
            if (answered) {
                if (res.status == -1) res.status = mod.detail.StatusCode.ok_200;
                return self.writeResponseCore(strm, close_if_answered, &req, &res, true);
            }

            if (ws_route) |entry| {
                // Compute accept key
                var accept_buf: [28]u8 = undefined;
                const accept_key = mod.ws.websocketAcceptKey(req.getHeaderValue("Sec-WebSocket-Key"), &accept_buf);

                // Send 101 Switching Protocols
                const handshake_response = try std.mem.concat(a, u8, &.{
                    "HTTP/1.1 101 Switching Protocols\r\n",
                    "Upgrade: websocket\r\n",
                    "Connection: Upgrade\r\n",
                    "Sec-WebSocket-Accept: ",
                    accept_key,
                    "\r\n\r\n",
                });
                if (strm.write(handshake_response) < 0) return false;

                connection_closed.* = true;
                // the server sets no WebSocket option, so each is its default
                const options: mod.ws.Options = .{};
                if (mod.ws.websocket_tcp_nodelay) {
                    _ = mod.socket.setSocketOpt(strm.sock, mod.socket.k.IPPROTO_TCP, mod.socket.k.TCP_NODELAY, 1);
                }

                // Use WebSocket-specific read timeout instead of HTTP timeout
                strm.setReadTimeout(mod.ws.server_read_timeout_second, 0);
                var ws: mod.ws.WebSocket = undefined;
                ws.init(self.allocator, strm, true, options, .{ .ctx = self, .func = stoppingThunk });
                defer ws.deinit();
                entry.handler.func(entry.handler.ctx, &req, &ws);
                return true;
            }
            // No WebSocket route: route it as a plain HTTP request
        }

        var routed = false;
        if (self.routing(&req, &res, strm, is_upgrade)) |r| {
            routed = r;
        } else |err| {
            routed = try self.handleException(&req, &res, err);
        }

        var ret = false;
        if (routed) {
            if (res.status == -1) res.status = if (req.ranges.items.len == 0) mod.detail.StatusCode.ok_200 else mod.detail.StatusCode.partial_content_206;

            // Before the Range checks below, so they see the body's own length.
            res.preferAssignedBody();

            if (try mod.message.rangeError(&req, &res)) {
                res.clearContent();
                res.status = mod.detail.StatusCode.range_not_satisfiable_416;
                ret = try self.writeResponse(strm, close_after_response, &req, &res);
            } else {
                ret = try self.writeResponseCore(strm, close_after_response, &req, &res, true);
            }
        } else {
            if (res.status == -1) res.status = mod.detail.StatusCode.not_found_404;
            ret = try self.writeResponse(strm, close_after_response, &req, &res);
        }

        // A body read in part cannot be drained from where it stopped, so the
        // connection closes, as it does when the body is longer than the drain
        // limit or does not arrive within the read timeout.
        if (!req.body_consumed and mod.message.hasFramedBody(&req) and
            !mod.detail.hasHeaderToken(&res.headers, "Connection", "close"))
        {
            strm.setMaxTimeout(read_timeout_msec);
            const Discard = struct {
                pub fn receive(_: @This(), _: []const u8) !bool {
                    return true;
                }
            };
            var dummy_status: c_int = 0;
            if (req.body_read_started or !try mod.message.readContent(strm, &req, mod.detail.unread_payload_max_length, &dummy_status, Discard{}, false)) connection_closed.* = true;
        }
        return ret;
    }

    /// The `answer_before_upgrade` lambda of `process_request`
    /// (httplib.cpp:10917 @1579b0254): the pre-routing handler, then the
    /// first WebSocket route that matches. No pre-request handler is set and
    /// no route has a subprotocol selector, so neither runs.
    ///
    /// Return: whether a handler answered the request itself; otherwise
    /// `ws_route` is the route to upgrade on, or null for none. An error is
    /// an exception thrown before the upgrade.
    fn answerBeforeUpgrade(self: *Server, req: *mod.message.Request, res: *mod.message.Response, ws_route: *?*const WebSocketRoute) !bool {
        if (self.pre_routing_handler) |h| {
            if (try h.func(h.ctx, req, res) == .handled) return true;
        }
        for (self.websocket_handlers.items) |*entry| {
            if (!try entry.matcher.match(req)) continue;
            req.matched_route = entry.matcher.pattern();
            ws_route.* = entry;
            return false;
        }
        return false;
    }

    /// Ports `handle_exception` (httplib.cpp:10558 @1579b0254), a member of
    /// `Server`, called where the C catches: the response is a 500 unless
    /// the exception handler sets another status.
    ///
    /// Return: whether the exception handler ran; an error is one it
    /// raised, which escapes as the C's would.
    fn handleException(self: *Server, req: *mod.message.Request, res: *mod.message.Response, err: anyerror) !bool {
        res.status = mod.detail.StatusCode.internal_server_error_500;
        const h = self.exception_handler orelse return false;
        try h.func(h.ctx, req, res, err);
        return true;
    }

    /// Ports `routing` (httplib.cpp:10566 @1579b0254), a member of `Server`:
    /// the pre-routing handler, unless the request has been through it, then
    /// the route table for the method.
    fn routing(self: *Server, req: *mod.message.Request, res: *mod.message.Response, strm: *mod.socket.SocketStream, skip_pre_routing: bool) !bool {
        if (!skip_pre_routing) {
            if (self.pre_routing_handler) |h| {
                if (try h.func(h.ctx, req, res) == .handled) return true;
            }
        }
        // no mount point, so no file is served; no content-reader route is
        // registered, so expect_content's branch dispatches nothing
        const m = req.method;
        if (std.mem.eql(u8, m, "GET") or std.mem.eql(u8, m, "HEAD")) return self.dispatchRequest(req, res, self.get_handlers.items, strm);
        if (std.mem.eql(u8, m, "POST")) return self.dispatchRequest(req, res, self.post_handlers.items, strm);
        if (std.mem.eql(u8, m, "PUT")) return false;
        if (std.mem.eql(u8, m, "DELETE")) return self.dispatchRequest(req, res, self.delete_handlers.items, strm);
        if (std.mem.eql(u8, m, "OPTIONS")) return false;
        if (std.mem.eql(u8, m, "PATCH")) return false;
        res.status = mod.detail.StatusCode.bad_request_400;
        return false;
    }

    /// Ports `dispatch_request` (httplib.cpp:10678 @1579b0254), a member of
    /// `Server`: the first route that matches, its body read only then.
    fn dispatchRequest(self: *Server, req: *mod.message.Request, res: *mod.message.Response, handlers: []const Route, strm: *mod.socket.SocketStream) !bool {
        for (handlers) |*x| {
            if (try x.matcher.match(req)) {
                req.matched_route = x.matcher.pattern();
                if (mod.message.expectContent(req) and !try self.readContent(strm, req, res)) return false;
                try x.handler.func(x.handler.ctx, req, res);
                return true;
            }
        }
        return false;
    }

    /// Ports `read_content` (httplib.cpp:10092 @1579b0254), a member of
    /// `Server`: the body into `req.body` -- or, for `multipart/form-data`,
    /// into `req.form` -- and a form-urlencoded body's pairs into
    /// `req.params`.
    fn readContent(self: *Server, strm: *mod.socket.SocketStream, req: *mod.message.Request, res: *mod.message.Response) !bool {
        const Sink = struct {
            server: *Server,
            req: *mod.message.Request,
            count: usize = 0,
            is_text_field: bool = false,
            cur: usize = 0,

            pub fn receive(s: *@This(), d: []const u8) !bool {
                const body = &s.req.body;
                const pml = s.server.payload_max_length;
                if (pml > 0 and (body.items.len >= pml or d.len > pml - body.items.len)) return false;
                try body.appendSlice(s.req.a, d);
                return true;
            }

            pub fn header(s: *@This(), file: *const mod.message.FormData) !bool {
                const n = s.count;
                s.count += 1;
                if (n == mod.detail.multipart_form_data_file_max_count) return false;
                const a = s.req.a;
                if (file.filename.len == 0) {
                    s.cur = try s.req.form.fields.emplace(a, file.name, .{ .name = file.name, .headers = try file.headers.clone(a) });
                    s.is_text_field = true;
                } else {
                    var copy = file.*;
                    copy.headers = try file.headers.clone(a);
                    copy.content = .empty;
                    s.cur = try s.req.form.files.emplace(a, file.name, copy);
                    s.is_text_field = false;
                }
                return true;
            }

            pub fn content(s: *@This(), d: []const u8) !bool {
                const a = s.req.a;
                if (s.is_text_field) {
                    try s.req.form.fields.entries.items[s.cur].value.content.appendSlice(a, d);
                } else {
                    try s.req.form.files.entries.items[s.cur].value.content.appendSlice(a, d);
                }
                return true;
            }
        };
        var sink: Sink = .{ .server = self, .req = req };
        if (try self.readContentCore(strm, req, res, &sink)) {
            const content_type = req.getHeaderValue("Content-Type");
            if (mod.detail.caseIgnoreEqual(try mod.detail.extractMediaType(req.a, content_type, null), "application/x-www-form-urlencoded")) {
                if (req.body.items.len > mod.detail.form_url_encoded_payload_max_length) {
                    res.status = mod.detail.StatusCode.payload_too_large_413;
                    return false;
                }
                try mod.detail.parseQueryText(req.a, req.body.items, &req.params);
            }
            return true;
        }
        return false;
    }

    /// Ports `read_content_core` (httplib.cpp:10178 @1579b0254), a member of
    /// `Server`: a body framed by chunks or `Content-Length`, after the owed
    /// `100 Continue`; with neither, none (RFC 9112 6), whether or not the
    /// connection persists.
    fn readContentCore(self: *Server, strm: *mod.socket.SocketStream, req: *mod.message.Request, res: *mod.message.Response, sink: anytype) !bool {
        var parser: mod.message.FormDataParser = .{ .a = req.a };
        const multipart = try req.isMultipartFormData();
        if (multipart) {
            const boundary = try mod.detail.parseMultipartBoundary(req.a, req.getHeaderValue("Content-Type")) orelse {
                res.status = mod.detail.StatusCode.bad_request_400;
                return false;
            };
            try parser.setBoundary(boundary);
        }
        const Out = struct {
            multipart: bool,
            parser: *mod.message.FormDataParser,
            sink: @TypeOf(sink),
            pub fn receive(o: @This(), d: []const u8) !bool {
                if (o.multipart) return o.parser.parse(d, o.sink);
                return o.sink.receive(d);
            }
        };
        const out: Out = .{ .multipart = multipart, .parser = &parser, .sink = sink };

        // RFC 9112 §6: no Transfer-Encoding and no Content-Length means no body.
        if (!req.hasHeader("Content-Length") and !mod.detail.isChunkedTransferEncoding(&req.headers)) return true;

        // A second read would start where the first one stopped, or in the next
        // request.
        if (req.body_read_started) return false;

        // The client is waiting for this before it sends the body.
        if (req.expect_100_continue_pending) {
            req.expect_100_continue_pending = false;
            _ = mod.message.writeResponseLine(strm, mod.detail.StatusCode.continue_100);
            _ = strm.write("\r\n");
        }

        // Set before reading, since a receiver may also stop by throwing.
        req.body_read_started = true;

        if (!try mod.message.readContent(strm, req, self.payload_max_length, &res.status, out, true)) return false;
        req.body_consumed = true;
        if (multipart and !parser.is_valid) {
            res.status = mod.detail.StatusCode.bad_request_400;
            return false;
        }
        return true;
    }

    /// Ports `write_response` (httplib.cpp:9921 @1579b0254), a member of
    /// `Server`: a response whose ranges, if any, do not apply.
    fn writeResponse(self: *Server, strm: *mod.socket.SocketStream, close_connection: bool, req: *mod.message.Request, res: *mod.message.Response) !bool {
        req.ranges.clearRetainingCapacity();
        return self.writeResponseCore(strm, close_connection, req, res, false);
    }

    /// Ports `apply_ranges` (httplib.cpp:10776 @1579b0254), a member of
    /// `Server`: a 206's range or ranges cut from the body. No content coding
    /// is compiled in, so none is applied whatever `set_compress` says, and nothing here is a known-length
    /// provider a range can reach (`range_error` drops the ranges of a
    /// streamed body), so that arm of the C is not live.
    fn applyRanges(req: *const mod.message.Request, res: *mod.message.Response) !void {
        const a = res.a;
        var content_type: []const u8 = "";
        var boundary: []const u8 = "";
        if (req.ranges.items.len > 1 and res.status == mod.detail.StatusCode.partial_content_206) {
            if (res.headers.find("Content-Type")) |i| {
                content_type = res.headers.entries.items[i].value;
                _ = res.headers.entries.orderedRemove(i);
            }
            boundary = try mod.message.makeMultipartDataBoundary(a);
            try res.setHeader("Content-Type", try std.mem.concat(a, u8, &.{ "multipart/byteranges; boundary=", boundary }));
        }
        if (res.body.items.len != 0) {
            if (req.ranges.items.len == 0 or res.status != mod.detail.StatusCode.partial_content_206) {
                // the whole body
            } else if (req.ranges.items.len == 1) {
                const ol = mod.message.getRangeOffsetAndLength(req.ranges.items[0]);
                try res.setHeader("Content-Range", try mod.message.makeContentRangeHeaderField(a, ol.offset, ol.length, res.body.items.len));
                const sliced = try a.dupe(u8, res.body.items[ol.offset..][0..ol.length]);
                res.body.clearRetainingCapacity();
                try res.body.appendSlice(a, sliced);
            } else {
                const data = try mod.message.makeMultipartRangesData(a, req.ranges.items, boundary, content_type, res.body.items);
                res.body.clearRetainingCapacity();
                try res.body.appendSlice(a, data);
            }
            res.content_length = res.body.items.len;
        }
    }

    /// Ports `write_response_core` (httplib.cpp:9936 @1579b0254), a member
    /// of `Server`: the error handler for a status from 400, the fields
    /// `set_header` would refuse dropped, the ranges, the
    /// connection and framing headers, the head and a body under
    /// `CPPHTTPLIB_SEND_BUFSIZ` in one write, a larger one in a second, then
    /// a streamed body. The small-file arm is not live: only
    /// `set_file_content_provider` sets `is_file_content_provider_`, and no
    /// mount point or file content is ever set here. A body the client still withholds for a
    /// `100 Continue` never sent closes the connection.
    fn writeResponseCore(self: *Server, strm: *mod.socket.SocketStream, close_connection: bool, req: *const mod.message.Request, res: *mod.message.Response, need_apply_ranges_in: bool) !bool {
        const a = res.a;
        var need_apply_ranges = need_apply_ranges_in;
        if (400 <= res.status) {
            if (self.error_handler) |h| {
                if (try h.func(h.ctx, req, res) == .handled) need_apply_ranges = true;
            }
        }

        // Before anything below reads res.headers, which the handlers may have
        // filled directly
        mod.detail.eraseInvalidFields(&res.headers);

        if (!mod.message.bodyAllowedForStatus(res.status)) res.clearContent();
        res.preferAssignedBody();

        if (need_apply_ranges) try applyRanges(req, res);

        if (close_connection or mod.detail.hasHeaderToken(&req.headers, "Connection", "close") or
            400 <= res.status or // Don't leave connections open after errors
            // The client withholds the body until `100 Continue`, which was never
            // sent, so whether and when the body follows is unknown.
            (req.expect_100_continue_pending and mod.message.hasFramedBody(req)) or
            // The body was left partway, e.g. by a content receiver that returned
            // false, so the rest of it cannot be told from the next request.
            (req.body_read_started and !req.body_consumed))
        {
            try res.setHeader("Connection", "close");
        } else {
            try res.setHeader("Keep-Alive", if (self.keep_alive_max_count > 0)
                try std.fmt.allocPrint(a, "timeout={d}, max={d}", .{ self.keep_alive_timeout_sec, self.keep_alive_max_count })
            else
                try std.fmt.allocPrint(a, "timeout={d}", .{self.keep_alive_timeout_sec}));
        }
        if ((res.body.items.len != 0 or res.content_length > 0 or res.content_provider != null) and !res.hasHeader("Content-Type")) {
            try res.setHeader("Content-Type", "text/plain");
        }
        try mod.message.setFramingHeaders(req, res);

        const is_head = std.mem.eql(u8, req.method, "HEAD");
        if (is_head and !res.hasHeader("Accept-Ranges")) try res.setHeader("Accept-Ranges", "bytes");

        var bstrm: mod.socket.BufferStream = .{ .a = a };
        if (mod.message.writeResponseLine(&bstrm, res.status) < 0) return false;
        if (try mod.message.writeHeaders(a, &bstrm, &res.headers) <= 0) return false;
        // Combine a small body with the headers so the whole response leaves in a
        // single write. A large body is written on its own instead.
        const send_body = !is_head and mod.message.bodyAllowedForStatus(res.status);
        var body_is_separate = false;
        if (send_body and res.body.items.len != 0 and res.content_provider == null) {
            if (res.body.items.len < mod.detail.send_bufsiz) {
                _ = bstrm.write(res.body.items);
            } else {
                body_is_separate = true;
            }
        }
        if (bstrm.oom) return error.OutOfMemory;

        if (!mod.message.writeData(strm, bstrm.buffer.items)) return false;

        if (body_is_separate) return mod.message.writeData(strm, res.body.items);

        var ret = true;
        if (send_body) {
            if (res.content_provider) |provider| {
                // Ports `write_content_with_provider` (httplib.cpp:10052
                // @1579b0254), its `is_shutting_down` being `is_stopping`.
                // Every provider here is chunked; it has a
                // length only when the error handler gave the response a
                // body, which no 206 has, so the ranged arms stay out
                const ok = if (res.content_length > 0)
                    try mod.message.writeContent(strm, provider, 0, res.content_length, &self.svr_sock)
                else
                    try mod.message.writeContentChunked(a, strm, provider, &self.svr_sock);
                if (ok) {
                    res.content_provider_success = true;
                } else {
                    ret = false;
                }
            }
        }
        return ret;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a path-params pattern captures each segment by name" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const m = try PathParamsMatcher.init(aa, "/slots/:id_slot/x");
    var req: mod.message.Request = .{ .a = aa, .path = "/slots/3/x" };
    try std.testing.expect(try m.match(&req));
    try std.testing.expectEqualStrings("id_slot", req.path_params.items[0].key);
    try std.testing.expectEqualStrings("3", req.path_params.items[0].value);
    req.path = "/slots/3/y";
    try std.testing.expect(!try m.match(&req));
}
