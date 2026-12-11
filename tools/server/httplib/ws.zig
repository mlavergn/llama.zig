//! cpp-httplib's WebSocket: frames, the `WebSocket` connection, and the
//! client `server_models::proxy_ws` opens to a child.
//!
//! # Provenance
//!
//! Ports `ws::WebSocket`, `ws::WebSocketClient`, `ws::impl`,
//! `detail::write_websocket_frame` and the handshake helpers from
//! `llama.cpp/vendor/cpp-httplib/httplib.cpp` and
//! `llama.cpp/vendor/cpp-httplib/httplib.h` (cpp-httplib 0.69.0, vendored at
//! v1.1.1, `1579b0254`). Each declaration names what it ports and the line it
//! began at. `impl::read_websocket_frame`, which nothing calls since 0.69.0,
//! is not ported.
//!
//! # What is not here
//!
//! `server-http.cpp` and `server-models.cpp` set nothing on either side: no
//! subprotocol selector, proxy, TLS, read timeout, ping or message-length
//! setting. So the ping interval, missed-pong count and message limit stay
//! at their compile-time defaults (30 seconds; 0, which makes no pong check
//! and sets no read interrupt; 16 MiB), the client's read timeout stays 0
//! (wait forever), and the `set_proxy*`, TLS, `set_*timeout` and
//! `set_websocket_*` setters are not ported.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

/// `CPPHTTPLIB_WEBSOCKET_MAX_PAYLOAD_LENGTH` (httplib.h:252 @1579b0254).
const max_payload_length: usize = 16777216;
/// `CPPHTTPLIB_WEBSOCKET_SERVER_READ_TIMEOUT_SECOND` (httplib.h:284 @1579b0254).
pub const server_read_timeout_second: i64 = 300;
/// `CPPHTTPLIB_WEBSOCKET_CLOSE_TIMEOUT_SECOND` (httplib.h:288 @1579b0254).
const close_timeout_second: i64 = 5;
/// `CPPHTTPLIB_WEBSOCKET_PING_INTERVAL_SECOND` (httplib.h:292 @1579b0254).
const ping_interval_second: i64 = 30;
/// `CPPHTTPLIB_WEBSOCKET_TCP_NODELAY` (httplib.h:303 @1579b0254): a
/// WebSocket connection carries small messages each way, which Nagle's
/// algorithm would hold back for the peer's delayed ACK.
pub const websocket_tcp_nodelay = true;

/// Ports `Opcode` (httplib.h:4813 @1579b0254). Any four bits are read off
/// the wire, as the C's cast takes them.
pub const Opcode = enum(u8) {
    continuation = 0x0,
    text = 0x1,
    binary = 0x2,
    close = 0x8,
    ping = 0x9,
    pong = 0xA,
    _,
};

/// Ports `CloseStatus` (httplib.h:4822 @1579b0254). A peer's Close may
/// carry any code that may be sent, which `close_status` reports as it came.
pub const CloseStatus = enum(u16) {
    normal = 1000,
    going_away = 1001,
    protocol_error = 1002,
    unsupported_data = 1003,
    no_status = 1005,
    abnormal = 1006,
    invalid_payload = 1007,
    policy_violation = 1008,
    message_too_big = 1009,
    mandatory_extension = 1010,
    internal_error = 1011,
    _,
};

/// Ports `ReadResult` (httplib.h:4840 @1579b0254). `Timeout` is out of reach:
/// nothing here asks for a read timeout.
pub const ReadResult = enum(c_int) { fail = 0, text = 1, binary = 2 };

/// Ports `FrameRead` (httplib.h:4894 @1579b0254): a frame, a failure (the
/// connection cannot be read on), a timeout with the stream still usable, or
/// a frame the peer should not have sent: one that breaks the protocol, or
/// one longer than the limit.
const FrameRead = enum { ok, fail, timeout, protocol_error, too_big };

/// Ports `fill_random_bytes` (httplib.cpp:914 @1579b0254): unpredictable
/// bytes for masking keys (RFC 6455 Section 5.3) and nonces.
pub fn fillRandomBytes(out: []u8) void {
    if (comptime builtin.os.tag.isDarwin()) {
        std.c.arc4random_buf(out.ptr, out.len);
    } else {
        var filled: usize = 0;
        while (filled < out.len) {
            const n: isize = @bitCast(std.os.linux.getrandom(out[filled..].ptr, out.len - filled, 0));
            if (n > 0) filled += @intCast(n);
        }
    }
}

/// Ports `is_valid_utf8` (httplib.cpp:708 @1579b0254).
fn isValidUtf8(s: []const u8) bool {
    var i: usize = 0;
    const n = s.len;
    while (i < n) {
        const c = s[i];
        var len: usize = undefined;
        var cp: u32 = undefined;
        if (c < 0x80) {
            i += 1;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            len = 2;
            cp = c & 0x1F;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else {
            return false;
        }
        if (i + len > n) return false;
        for (1..len) |j| {
            const b = s[i + j];
            if ((b & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (b & 0x3F);
        }
        // Overlong encoding check
        if (len == 2 and cp < 0x80) return false;
        if (len == 3 and cp < 0x800) return false;
        if (len == 4 and cp < 0x10000) return false;
        // Surrogate halves (U+D800..U+DFFF) and beyond U+10FFFF are invalid
        if (cp >= 0xD800 and cp <= 0xDFFF) return false;
        if (cp > 0x10FFFF) return false;
        i += len;
    }
    return true;
}

/// Ports `close_code` (httplib.cpp:1094 @1579b0254): the status code a Close
/// payload of at least 2 bytes starts with.
fn closeCode(payload: []const u8) u16 {
    return (@as(u16, payload[0]) << 8) | payload[1];
}

/// Ports `is_valid_close_payload` (httplib.cpp:1099 @1579b0254): RFC 6455
/// §5.5.1, §7.4: a Close payload is empty, or a status code that may be sent
/// followed by a UTF-8 reason.
fn isValidClosePayload(payload: []const u8) bool {
    if (payload.len == 0) return true;
    if (payload.len < 2) return false;
    const code = closeCode(payload);
    const may_be_sent = (1000 <= code and code <= 1003) or
        (1007 <= code and code <= 1014) or
        (3000 <= code and code <= 4999);
    return may_be_sent and isValidUtf8(payload[2..]);
}

/// Ports `close_payload` (httplib.cpp:1112 @1579b0254): the payload of a Close
/// with this status and reason. The reason is cut to fit a control frame
/// (RFC 6455 Section 5.5), back to a whole UTF-8 character, and a code that
/// may not be sent, such as NoStatus, goes without a payload.
///
/// Return: a slice of `buf`.
fn closePayload(buf: *[125]u8, status: CloseStatus, reason: []const u8) []const u8 {
    const code: u16 = @backingInt(status);
    buf[0] = @intCast(code >> 8);
    buf[1] = @intCast(code & 0xff);
    var short_reason = reason[0..@min(reason.len, 123)];
    while (short_reason.len != 0 and !isValidUtf8(short_reason)) short_reason = short_reason[0 .. short_reason.len - 1];
    @memcpy(buf[2..][0..short_reason.len], short_reason);
    const payload: []const u8 = buf[0 .. 2 + short_reason.len];
    if (!isValidClosePayload(payload)) return "";
    return payload;
}

/// Ports `FrameReader` (httplib.h:4906 @1579b0254): a frame read in as many
/// calls as it takes. A timeout leaves what was read so far in place, and the
/// next `read` goes on from there. Its payload buffer belongs to the
/// `WebSocket`'s allocator.
const FrameReader = struct {
    head: [14]u8 = @splat(0), // FIN + opcode, MASK + length, its extension, key
    have: usize = 0, // bytes of the header read so far
    need: usize = 2, // bytes of the header, once the second is read
    sized: bool = false, // the header is whole and its length checked
    len: usize = 0, // the payload's length, once sized
    payload: std.ArrayList(u8) = .empty,

    fn deinit(self: *FrameReader, a: std.mem.Allocator) void {
        self.payload.deinit(a);
    }

    /// Ports `reset` (httplib.cpp:989 @1579b0254), a member of `FrameReader`.
    fn reset(self: *FrameReader) void {
        self.have = 0;
        self.need = 2;
        self.sized = false;
        self.len = 0;
        self.payload.clearRetainingCapacity();
    }

    /// Ports `read` (httplib.cpp:1001 @1579b0254), a member of
    /// `FrameReader`: each part of the frame read in a loop, a byte at a time
    /// if that is how it comes. On `ok` the frame's payload, unmasked, is
    /// swapped into `payload` (allocated with `a`, as this reader's is).
    fn read(self: *FrameReader, a: std.mem.Allocator, strm: *mod.socket.SocketStream, opcode: *Opcode, payload: *std.ArrayList(u8), fin: *bool, expect_masked: bool, max_len: usize) error{OutOfMemory}!FrameRead {
        while (self.have < self.need) {
            const n = strm.read(self.head[self.have..self.need]);
            if (n <= 0) return self.stopped(strm);
            self.have += @intCast(n);
            if (self.have < 2 or self.need > 2) continue;

            // RSV1, RSV2, RSV3 must be 0 when no extension is negotiated
            if ((self.head[0] & 0x70) != 0) return self.reject(.protocol_error);
            // RFC 6455 Section 5.5: control frames MUST NOT be fragmented and
            // MUST have a payload length of 125 bytes or less
            const len7 = self.head[1] & 0x7F;
            if ((self.head[0] & 0x08) != 0 and ((self.head[0] & 0x80) == 0 or len7 > 125)) {
                return self.reject(.protocol_error);
            }
            const masked = (self.head[1] & 0x80) != 0;
            if (masked != expect_masked) return self.reject(.protocol_error);
            // The extended length and the mask key follow
            self.need = 2 + @as(usize, if (len7 == 126) 2 else if (len7 == 127) 8 else 0) + @as(usize, if (masked) 4 else 0);
        }

        if (!self.sized) {
            var len: u64 = self.head[1] & 0x7F;
            if (len == 126) {
                len = (@as(u64, self.head[2]) << 8) | self.head[3];
            } else if (len == 127) {
                // RFC 6455 Section 5.2: the most significant bit MUST be 0
                if ((self.head[2] & 0x80) != 0) return self.reject(.protocol_error);
                len = 0;
                for (self.head[2..10]) |b| len = (len << 8) | b;
            }
            // A max_len of 0 means no limit, as payload_max_length does; every
            // length that survives the check above fits a 64-bit size_t.
            if (max_len > 0 and len > max_len) return self.reject(.too_big);
            self.len = @intCast(len);
            self.sized = true;
        }

        // Grow the payload only as it arrives, since a header alone can announce
        // max_len bytes that never come.
        while (self.payload.items.len < self.len) {
            const offset = self.payload.items.len;
            const n = @min(self.len - offset, mod.detail.recv_bufsiz);
            try self.payload.resize(a, offset + n);
            const got = strm.read(self.payload.items[offset..][0..n]);
            if (got <= 0) {
                self.payload.shrinkRetainingCapacity(offset);
                return self.stopped(strm);
            }
            self.payload.shrinkRetainingCapacity(offset + @as(usize, @intCast(got)));
        }

        if ((self.head[1] & 0x80) != 0) {
            const mask_key = self.head[self.need - 4 ..][0..4];
            for (self.payload.items, 0..) |*b, i| b.* ^= mask_key[i % 4];
        }
        fin.* = (self.head[0] & 0x80) != 0;
        opcode.* = @fromBackingInt(@intCast(self.head[0] & 0x0F));
        std.mem.swap(std.ArrayList(u8), payload, &self.payload);
        self.reset();
        return .ok;
    }

    /// The lambda `stopped` in `FrameReader::read`: a timeout keeps what was
    /// read; anything else ends the frame.
    fn stopped(self: *FrameReader, strm: *const mod.socket.SocketStream) FrameRead {
        if (strm.err == .timeout) return .timeout;
        self.reset();
        return .fail;
    }

    /// The lambda `reject` in `FrameReader::read`.
    fn reject(self: *FrameReader, r: FrameRead) FrameRead {
        self.reset();
        return r;
    }
};

/// Ports `write_websocket_frame` (httplib.cpp:925 @1579b0254): the header
/// (FIN + opcode, MASK + length, the extended length, the mask key: 14 bytes
/// at most) goes out in one write with the payload's first chunk, so that
/// under `TCP_NODELAY` a small frame is one segment, not three; the rest
/// masked a chunk at a time, or else as it is, each piece written whole
/// (`write_data`), however many writes it takes.
fn writeWebsocketFrame(strm: *mod.socket.SocketStream, opcode: Opcode, data: []const u8, fin: bool, mask: bool) bool {
    var header: [14]u8 = undefined;
    var header_len: usize = 0;
    header[header_len] = (if (fin) @as(u8, 0x80) else 0) | (@backingInt(opcode) & 0x0F);
    header_len += 1;
    const len = data.len;
    const mask_bit: u8 = if (mask) 0x80 else 0x00;
    if (len < 126) {
        header[header_len] = @as(u8, @intCast(len)) | mask_bit;
        header_len += 1;
    } else if (len <= 0xFFFF) {
        header[header_len] = 126 | mask_bit;
        header[header_len + 1] = @intCast((len >> 8) & 0xFF);
        header[header_len + 2] = @intCast(len & 0xFF);
        header_len += 3;
    } else {
        header[header_len] = 127 | mask_bit;
        header_len += 1;
        std.mem.writeInt(u64, header[header_len..][0..8], len, .big);
        header_len += 8;
    }
    var mask_key: [4]u8 = @splat(0);
    if (mask) {
        fillRandomBytes(&mask_key);
        @memcpy(header[header_len..][0..4], &mask_key);
        header_len += 4;
    }

    const Put = struct {
        /// The lambda `put`: `out.len` bytes of the payload from `offset`,
        /// masked if they are to be.
        fn put(out: []u8, d: []const u8, offset: usize, m: bool, key: *const [4]u8) void {
            for (out, 0..) |*o, i| o.* = if (m) d[offset + i] ^ key[(offset + i) % 4] else d[offset + i];
        }
    };

    const chunk_size = 4096;
    const first = @min(len, chunk_size);
    var buf: [14 + chunk_size]u8 = undefined;
    @memcpy(buf[0..header_len], header[0..header_len]);
    Put.put(buf[header_len..][0..first], data, 0, mask, &mask_key);
    if (!mod.message.writeData(strm, buf[0 .. header_len + first])) return false;

    // The rest, masked a chunk at a time, or else as it is
    if (!mask) {
        return first == len or mod.message.writeData(strm, data[first..]);
    }
    var offset: usize = first;
    while (offset < len) : (offset += chunk_size) {
        const n = @min(chunk_size, len - offset);
        Put.put(buf[0..n], data, offset, mask, &mask_key);
        if (!mod.message.writeData(strm, buf[0..n])) return false;
    }
    return true;
}

/// Ports `websocket_accept_key` (httplib.cpp:877 @1579b0254).
///
/// Return: the Base64 of the SHA-1, in `out`.
pub fn websocketAcceptKey(client_key: []const u8, out: *[28]u8) []const u8 {
    var h = std.crypto.hash.Sha1.init(.{});
    h.update(client_key);
    h.update("258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    var digest: [20]u8 = undefined;
    h.final(&digest);
    return std.base64.standard.Encoder.encode(out, &digest);
}

/// Ports `Options` (httplib.h:4897 @1579b0254): the settings a `Server` or
/// `WebSocketClient` gives each `WebSocket` it creates. Neither caller here
/// changes them, so `max_missed_pongs` (0) is not a member: no pong is
/// watched.
pub const Options = struct {
    ping_interval_sec: i64 = ping_interval_second,
    max_message_length: usize = max_payload_length,
};

/// Ports `WebSocket` (httplib.h:4932 @1579b0254). `max_missed_pongs_` is
/// `CPPHTTPLIB_WEBSOCKET_MAX_MISSED_PONGS`, 0, so no pong is watched and
/// the pong-timeout members are not here.
pub const WebSocket = struct {
    a: std.mem.Allocator,
    strm: *mod.socket.SocketStream,
    is_server: bool,
    ping_interval_sec: i64 = ping_interval_second,
    /// The largest frame or message `read` accepts; 0 means no limit.
    max_message_length: usize = max_payload_length,
    closed: std.atomic.Value(bool) = .init(false),
    write_mutex: stdlib.sync.Mutex = .{},
    /// Owned by whichever thread is parsing frames off `strm`. Only one
    /// thread may do so: a frame is read until it has the whole declared
    /// length, across several `read` calls when a timeout lands inside it
    /// (`frames`), so a second parser stealing bytes silently corrupts the
    /// message the first one is assembling.
    read_mutex: stdlib.sync.Mutex = .{},
    /// What `read` has of the frame and the message it has not finished,
    /// kept across a timeout. Guarded by `read_mutex`; `a`'s.
    frames: FrameReader = .{},
    message: std.ArrayList(u8) = .empty,
    message_kind: ReadResult = .fail, // text or binary while one is assembled
    /// The peer's Close, set once under `read_mutex`. `close_reason` is
    /// written before `close_status` leaves `abnormal` and is not changed
    /// after; `a`'s.
    close_status_: std.atomic.Value(CloseStatus) = .init(.abnormal),
    close_reason_: []u8 = &.{},
    ping_thread: ?std.Thread = null,
    ping_mutex: stdlib.sync.Mutex = .{},
    ping_cv: stdlib.sync.Condition = .{},
    /// `server_stopping_`: a server connection's view of `Server::stop`,
    /// which ends its `read` too.
    server_stopping_fn: ?mod.socket.ReadInterrupt = null,

    /// Ports `WebSocket` (httplib.h:4971 @1579b0254), the constructor,
    /// into `self`, which its ping thread and read interrupt point at.
    pub fn init(self: *WebSocket, a: std.mem.Allocator, strm: *mod.socket.SocketStream, is_server: bool, options: Options, server_stopping: ?mod.socket.ReadInterrupt) void {
        self.* = .{
            .a = a,
            .strm = strm,
            .is_server = is_server,
            .ping_interval_sec = options.ping_interval_sec,
            .max_message_length = options.max_message_length,
            .server_stopping_fn = server_stopping,
        };
        self.interruptReads();
        self.startHeartbeat();
    }

    /// Ports `server_stopping` (httplib.h:4996 @1579b0254), a member of
    /// `WebSocket`.
    fn serverStopping(self: *const WebSocket) bool {
        const f = self.server_stopping_fn orelse return false;
        return f.func(f.ctx);
    }

    /// Ports `interrupt_reads` (httplib.cpp:19920 @1579b0254), a member of
    /// `WebSocket`: the server stopping ends a `read` blocked on the peer,
    /// as `listen` waits for every handler to return. No pong is watched
    /// (`max_missed_pongs_` is 0), so only that sets the interrupt.
    fn interruptReads(self: *WebSocket) void {
        if (self.server_stopping_fn == null) return;
        const Interrupt = struct {
            fn stopping(ctx: ?*anyopaque) bool {
                const w: *const WebSocket = @ptrCast(@alignCast(ctx.?));
                return w.serverStopping();
            }
        };
        self.strm.setReadInterrupt(.{ .ctx = self, .func = Interrupt.stopping });
    }

    /// Ports the destructor of `WebSocket` (httplib.cpp:19907 @1579b0254).
    pub fn deinit(self: *WebSocket) void {
        {
            self.ping_mutex.lock();
            defer self.ping_mutex.unlock();
            self.closed.store(true, .seq_cst);
        }
        self.ping_cv.broadcast();
        if (self.ping_thread) |t| t.join();
        self.ping_thread = null;
        // A server's stream outlives this object
        self.strm.setReadInterrupt(null);
        self.frames.deinit(self.a);
        self.message.deinit(self.a);
        self.a.free(self.close_reason_);
    }

    /// Ports `send_frame` (httplib.cpp:19728 @1579b0254), a member of
    /// `WebSocket`.
    fn sendFrame(self: *WebSocket, op: Opcode, data: []const u8) bool {
        self.write_mutex.lock();
        defer self.write_mutex.unlock();
        if (self.closed.load(.seq_cst)) return false;
        // A failed write may have sent part of the frame, whose header announces the
        // whole length, so the peer would read the next frames as the rest of it.
        if (!writeWebsocketFrame(self.strm, op, data, true, !self.is_server)) {
            self.closed.store(true, .seq_cst);
            return false;
        }
        return true;
    }

    /// Ports `send_close` (httplib.cpp:19743 @1579b0254), a member of
    /// `WebSocket`: this side's one Close frame, and the connection marked
    /// closed.
    ///
    /// Return: false when it already was.
    fn sendClose(self: *WebSocket, payload: []const u8) bool {
        if (self.closed.swap(true, .seq_cst)) return false;
        self.ping_cv.broadcast();
        self.write_mutex.lock();
        defer self.write_mutex.unlock();
        _ = writeWebsocketFrame(self.strm, .close, payload, true, !self.is_server);
        return true;
    }

    /// The lambda `fail_with` in `WebSocket::read`: RFC 6455 Section 7.1.7,
    /// a connection failed on the peer's error is told why with a Close
    /// frame, and nothing more is read from it.
    fn failWith(self: *WebSocket, status: CloseStatus) ReadResult {
        var buf: [125]u8 = undefined;
        _ = self.sendClose(closePayload(&buf, status, ""));
        return .fail;
    }

    /// The lambda `handle_control` in `WebSocket::read`: answers a control
    /// frame; any other opcode here is a protocol error.
    ///
    /// Return: false when the connection is done.
    fn handleControl(self: *WebSocket, op: Opcode, payload: []const u8) error{OutOfMemory}!bool {
        switch (op) {
            .ping => return self.sendFrame(.pong, payload),
            // no pong is watched (`max_missed_pongs_` is 0)
            .pong => return true,
            .close => {
                // The reply to a close() of our own, too
                try self.setCloseStatus(payload);
                // RFC 6455 §5.5.1: a Close is echoed back, unless its payload is
                // malformed, which is answered with a protocol error instead.
                var buf: [125]u8 = undefined;
                _ = self.sendClose(if (isValidClosePayload(payload)) payload else closePayload(&buf, .protocol_error, ""));
                return false;
            },
            else => {
                _ = self.failWith(.protocol_error);
                return false;
            },
        }
    }

    /// Ports `read` (httplib.cpp:19752 @1579b0254), a member of `WebSocket`:
    /// the next whole message into `msg`, answering the control frames in
    /// between. A server going down closes the connection rather than wait
    /// on it (`going_away`): its `listen` waits for this handler to return.
    pub fn read(self: *WebSocket, a: std.mem.Allocator, msg: *std.ArrayList(u8)) error{OutOfMemory}!ReadResult {
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(self.a);

        self.read_mutex.lock();
        var read_locked = true;
        defer if (read_locked) {
            self.read_mutex.unlock();
        };

        // close() ends the read, even while the peer keeps sending fragments
        while (!self.closed.load(.seq_cst)) {
            var opcode: Opcode = undefined;
            var fin: bool = undefined;

            // What is left of the limit (all of it between messages), but always room
            // for a control frame, which the limit does not cover.
            const max_len: usize = if (self.max_message_length == 0) 0 else @max(@as(usize, 125), self.max_message_length -% self.message.items.len);
            const r = try self.frames.read(self.a, self.strm, &opcode, &payload, &fin, self.is_server, max_len);
            if (r != .ok and self.serverStopping()) {
                read_locked = false;
                self.read_mutex.unlock();
                self.close(.going_away, "server stopping");
                return .fail;
            }
            // No read timeout was asked for (`read_timeout_set_` stays false), so
            // the compile-time default is a backstop, and elapsing it closes the
            // connection.
            if (r == .protocol_error) return self.failWith(.protocol_error);
            if (r == .too_big) return self.failWith(.message_too_big);
            if (r != .ok) {
                self.closed.store(true, .seq_cst);
                return .fail;
            }

            const continues = opcode == .continuation;
            if (opcode != .text and opcode != .binary and !continues) {
                if (try self.handleControl(opcode, payload.items)) continue;
                return .fail;
            }
            // RFC 6455 5.4: a message is a Text or Binary frame and the continuation
            // frames after it, with only control frames between them.
            if (continues == (self.message_kind == .fail)) return self.failWith(.protocol_error);
            if (continues) {
                try self.message.appendSlice(self.a, payload.items);
            } else {
                std.mem.swap(std.ArrayList(u8), &self.message, &payload);
                self.message_kind = if (opcode == .text) .text else .binary;
            }
            if (self.max_message_length > 0 and self.message.items.len > self.max_message_length) {
                return self.failWith(.message_too_big);
            }
            if (!fin) continue;

            const result = self.message_kind;
            msg.clearRetainingCapacity();
            try msg.appendSlice(a, self.message.items);
            self.message.clearRetainingCapacity();
            self.message_kind = .fail;
            // RFC 6455 Section 5.6: text frames must contain valid UTF-8
            if (result == .text and !isValidUtf8(msg.items)) {
                // close() takes the read lock to wait for the peer's Close reply, so
                // it must not run while this thread still holds it.
                read_locked = false;
                self.read_mutex.unlock();
                self.close(.invalid_payload, "invalid UTF-8");
                return .fail;
            }
            return result;
        }
        return .fail;
    }

    /// Ports `send` (httplib.cpp:19865 @1579b0254), a member of `WebSocket`:
    /// a text frame.
    pub fn send(self: *WebSocket, data: []const u8) bool {
        return self.sendFrame(.text, data);
    }

    /// Ports `send` (httplib.cpp:19869 @1579b0254), the overload taking a
    /// pointer and a length, a member of `WebSocket`: a binary frame.
    pub fn sendBinary(self: *WebSocket, data: []const u8) bool {
        return self.sendFrame(.binary, data);
    }

    /// Ports `close` (httplib.cpp:19873 @1579b0254), a member of `WebSocket`.
    pub fn close(self: *WebSocket, status: CloseStatus, reason: []const u8) void {
        var buf: [125]u8 = undefined;
        if (!self.sendClose(closePayload(&buf, status, reason))) return;

        // RFC 6455 Section 7.1.1: after sending a Close frame, wait for the peer's
        // Close response before closing the TCP connection.
        //
        // Wait only when no other thread is parsing frames. When one is, it is the
        // thread positioned to see the peer's reply, and reading here would take
        // bytes out of the message it is assembling. Bailing out also leaves the
        // stream, including its read timeout, entirely to that thread.
        if (!self.read_mutex.tryLock()) return;
        defer self.read_mutex.unlock();

        // A max timeout turns a negative (unbounded) read timeout into 0
        self.strm.setReadTimeout(close_timeout_second, 0);
        self.strm.setMaxTimeout(close_timeout_second * 1000);
        // The max timeout cuts a trickled frame short, the deadline a frame flood
        const deadline = mod.socket.deadlineAfter(close_timeout_second, 0);

        // From where the last read() left the stream, inside a frame as it may be
        var op: Opcode = undefined;
        var resp: std.ArrayList(u8) = .empty;
        defer resp.deinit(self.a);
        var fin: bool = undefined;
        while (stdlib.clock.steadyUs() < deadline and
            (self.frames.read(self.a, self.strm, &op, &resp, &fin, self.is_server, 125) catch .fail) == .ok)
        {
            if (op == .close) {
                self.setCloseStatus(resp.items) catch |err| switch (err) {
                    error.OutOfMemory => {},
                };
                break;
            }
        }
    }

    /// Ports `is_open` (httplib.cpp:19953 @1579b0254), a member of
    /// `WebSocket`.
    pub fn isOpen(self: *const WebSocket) bool {
        return !self.closed.load(.seq_cst);
    }

    /// Ports `close_status` (httplib.cpp:19955 @1579b0254), a member of
    /// `WebSocket`: why the connection ended, once `read` has returned
    /// `fail` (RFC 6455 7.1.5, 7.1.6).
    pub fn closeStatus(self: *const WebSocket) CloseStatus {
        return self.close_status_.load(.seq_cst);
    }

    /// Ports `close_reason` (httplib.cpp:19957 @1579b0254), a member of
    /// `WebSocket`.
    ///
    /// Return: borrowed from `self`, for its life.
    pub fn closeReason(self: *const WebSocket) []const u8 {
        return if (self.close_status_.load(.seq_cst) == .abnormal) "" else self.close_reason_;
    }

    /// Ports `set_close_status` (httplib.cpp:19962 @1579b0254), a member of
    /// `WebSocket`, called with `read_mutex` held. Only the first Close
    /// counts.
    fn setCloseStatus(self: *WebSocket, payload: []const u8) error{OutOfMemory}!void {
        if (self.close_status_.load(.seq_cst) != .abnormal) return;
        if (payload.len == 0) {
            self.close_status_.store(.no_status, .seq_cst);
        } else if (isValidClosePayload(payload)) {
            self.close_reason_ = try self.a.dupe(u8, payload[2..]);
            self.close_status_.store(@fromBackingInt(closeCode(payload)), .seq_cst);
        } else {
            self.close_status_.store(.protocol_error, .seq_cst);
        }
    }

    /// Ports `start_heartbeat` (httplib.cpp:19927 @1579b0254), a member of
    /// `WebSocket`: a ping every interval until the connection closes.
    fn startHeartbeat(self: *WebSocket) void {
        if (self.ping_interval_sec <= 0) return;
        self.ping_thread = std.Thread.spawn(.{}, pingLoop, .{self}) catch null;
    }

    fn pingLoop(self: *WebSocket) void {
        self.ping_mutex.lock();
        while (true) {
            const deadline = stdlib.clock.steadyUs() + @as(i64, @intCast(self.ping_interval_sec)) * std.time.us_per_s;
            // The predicate keeps a spurious wakeup from sending a ping early
            while (!self.closed.load(.seq_cst)) {
                const now = stdlib.clock.steadyUs();
                if (now >= deadline) break;
                if (!self.ping_cv.timedWait(&self.ping_mutex, @as(u64, @intCast(deadline - now)) * std.time.ns_per_us)) break;
            }
            if (self.closed.load(.seq_cst)) {
                self.ping_mutex.unlock();
                return;
            }
            self.ping_mutex.unlock();
            if (!self.sendFrame(.ping, "")) return;
            self.ping_mutex.lock();
        }
    }
};

/// Ports `WebSocketClient` (httplib.h:5043 @1579b0254) over a `ws://` URL.
/// The router sets no credentials, address maps or proxy on it, so 0.64.0's
/// `set_basic_auth`, `set_bearer_token_auth` and the direct and tunnel
/// hostname maps are not members.
pub const WebSocketClient = struct {
    a: std.mem.Allocator,
    host: []const u8 = "",
    port: c_int = 0,
    path: []const u8 = "",
    headers: mod.detail.Headers,
    is_valid: bool = false,
    sock: mod.socket.Socket = mod.socket.invalid_socket,
    strm: ?*mod.socket.SocketStream = null,
    ws: ?*WebSocket = null,

    /// Ports `WebSocketClient` (httplib.cpp:19984 @1579b0254), the
    /// constructor: a scheme other than `ws` throws in the C, which no
    /// caller here reaches; this leaves the client invalid.
    pub fn init(a: std.mem.Allocator, scheme_host_port_path: []const u8, headers: mod.detail.Headers) WebSocketClient {
        var self: WebSocketClient = .{ .a = a, .headers = headers };
        var uc: mod.client.UrlComponents = undefined;
        const parsed = mod.client.parseUrl(a, scheme_host_port_path, &uc) catch return self;
        defer a.free(uc.scheme);
        if (parsed and uc.scheme.len != 0 and uc.host.len != 0 and uc.path.len != 0) {
            if (!std.mem.eql(u8, uc.scheme, "ws")) return self;
            self.host = uc.host;
            self.port = 80;
            if (uc.port.len != 0 and !mod.client.parsePort(uc.port, &self.port)) return self;
            self.path = uc.path;
            if (uc.query.len != 0) {
                self.path = std.mem.concat(a, u8, &.{ uc.path, uc.query }) catch return self;
            }
            self.is_valid = true;
        }
        return self;
    }

    /// Ports the destructor of `WebSocketClient` (httplib.cpp:20052
    /// @1579b0254).
    pub fn deinit(self: *WebSocketClient) void {
        self.shutdownAndClose();
    }

    /// Ports `shutdown_and_close` (httplib.cpp:20064 @1579b0254), a member
    /// of `WebSocketClient`.
    fn shutdownAndClose(self: *WebSocketClient) void {
        if (self.ws) |ws| {
            if (ws.isOpen()) ws.close(.normal, "");
            ws.deinit();
            self.a.destroy(ws);
            self.ws = null;
        }
        if (self.strm) |s| {
            self.a.destroy(s);
            self.strm = null;
        }
        if (self.sock != mod.socket.invalid_socket) {
            _ = mod.socket.shutdownSocket(self.sock);
            _ = mod.socket.closeSocket(self.sock);
            self.sock = mod.socket.invalid_socket;
        }
    }

    /// Ports `connect` (httplib.cpp:20173 @1579b0254), a member of
    /// `WebSocketClient`: a socket, the upgrade request, and its answer
    /// checked. `create_stream`'s stream waits without bound, the read
    /// timeout being unset.
    ///
    /// Return: whether the handshake succeeded, the C's `Result` read as a
    /// bool.
    pub fn connect(self: *WebSocketClient) error{OutOfMemory}!bool {
        if (!self.is_valid) return false;
        self.shutdownAndClose();

        var arena = std.heap.ArenaAllocator.init(self.a);
        defer arena.deinit();
        var impl = mod.client.ClientImpl.init(arena.allocator(), self.host, self.port);
        impl.read_timeout_sec = 0;
        // `create_and_connect_socket` passes the client's `tcp_nodelay_`
        impl.tcp_nodelay = websocket_tcp_nodelay;
        var err: mod.client.Error = .success;
        self.sock = try impl.createClientSocket(&err, null);
        if (self.sock == mod.socket.invalid_socket) return false;

        const strm = try self.a.create(mod.socket.SocketStream);
        errdefer self.a.destroy(strm);
        strm.* = .{
            .sock = self.sock,
            .read_timeout_sec = -1,
            .read_timeout_usec = 0,
            .write_timeout_sec = impl.write_timeout_sec,
            .write_timeout_usec = impl.write_timeout_usec,
        };
        self.strm = strm;

        // The handshakes belong to establishing the connection, so an unset read
        // timeout leaves them bounded by the connection timeout instead of forever
        // (`handshake_timeout`, httplib.cpp:20088 @1579b0254): the C's stream
        // waits unbounded for these reads all the same.
        if (!try self.performHandshake(strm)) {
            self.shutdownAndClose();
            return false;
        }

        const ws = try self.a.create(WebSocket);
        ws.init(self.a, strm, false, .{}, null);
        self.ws = ws;
        return true;
    }

    /// Ports `perform_websocket_handshake` (httplib.cpp:6097 @1579b0254) and
    /// `read_websocket_upgrade_response` (httplib.cpp:4096 @1579b0254), with
    /// `prepare_default_headers` (httplib.cpp:20155 @1579b0254) before them,
    /// whose `add_authorization_header` adds nothing with no credentials set.
    fn performHandshake(self: *WebSocketClient, strm: *mod.socket.SocketStream) error{OutOfMemory}!bool {
        const a = self.a;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();

        var headers = try self.headers.clone(ar);
        if (headers.find("Host") == null) {
            _ = try headers.emplace(ar, "Host", try mod.client.makeHostAndPortString(ar, self.host, self.port, false));
        }
        if (headers.find("User-Agent") == null) {
            _ = try headers.emplace(ar, "User-Agent", "cpp-httplib/" ++ mod.client.cpphttplib_version);
        }

        // Generate a random 16-byte Sec-WebSocket-Key (RFC 6455 Section 4.1)
        var key_bytes: [16]u8 = undefined;
        fillRandomBytes(&key_bytes);
        var key_buf: [24]u8 = undefined;
        const client_key = std.base64.standard.Encoder.encode(&key_buf, &key_bytes);

        for ([_][]const u8{ "Upgrade", "Connection", "Sec-WebSocket-Key", "Sec-WebSocket-Version" }) |n| _ = headers.eraseKey(n);
        _ = try headers.emplace(ar, "Upgrade", "websocket");
        _ = try headers.emplace(ar, "Connection", "Upgrade");
        _ = try headers.emplace(ar, "Sec-WebSocket-Key", client_key);
        _ = try headers.emplace(ar, "Sec-WebSocket-Version", "13");

        // `write_request_head` (httplib.cpp:6080 @1579b0254): built in memory
        // first, so a rejected header never leaves a partial request on the wire
        var bstrm: mod.socket.BufferStream = .{ .a = ar };
        if (!mod.detail.isRequestTarget(self.path)) return false;
        _ = bstrm.write(try std.mem.concat(ar, u8, &.{ "GET ", self.path, " HTTP/1.1\r\n" }));
        for (headers.entries.items) |h| {
            if (!mod.detail.isFieldValid(h.key, h.value)) return false;
        }
        if (try mod.message.writeHeaders(ar, &bstrm, &headers) <= 0) return false;
        if (!mod.message.writeData(strm, bstrm.buffer.items)) return false;

        // Verify 101 response and Sec-WebSocket-Accept header
        var accept_buf: [28]u8 = undefined;
        const expected_accept = websocketAcceptKey(client_key, &accept_buf);

        // `read_response_head` (httplib.cpp:4081 @1579b0254)
        var buf: [2048]u8 = undefined;
        var lr = mod.socket.LineReader.init(ar, strm, &buf);
        if (!try lr.getline()) return false;
        var version: []const u8 = "";
        var reason: []const u8 = "";
        var status: c_int = -1;
        var res_headers: mod.detail.Headers = .{};
        if (try mod.client.parseStatusLine(ar, lr.cstr(), &version, &status, &reason)) {
            if (!try mod.message.readHeaders(ar, strm, &res_headers)) return false;
        }

        if (status != 101) return false;
        if (!mod.detail.hasHeaderToken(&res_headers, "Upgrade", "websocket")) return false;
        if (!mod.detail.hasHeaderToken(&res_headers, "Connection", "upgrade")) return false;
        const accept = res_headers.get("Sec-WebSocket-Accept", 0) orelse return false;
        if (!std.mem.eql(u8, accept, expected_accept)) return false;
        // no subprotocol is offered, so none may come back
        if (res_headers.get("Sec-WebSocket-Protocol", 0)) |proto| {
            if (proto.len != 0) return false;
        }
        return true;
    }

    /// Ports `read` (httplib.cpp:20228 @1579b0254), a member of
    /// `WebSocketClient`.
    pub fn read(self: *WebSocketClient, a: std.mem.Allocator, msg: *std.ArrayList(u8)) error{OutOfMemory}!ReadResult {
        const ws = self.ws orelse return .fail;
        return ws.read(a, msg);
    }

    /// Ports `send` (httplib.cpp:20233 @1579b0254), a member of
    /// `WebSocketClient`.
    pub fn send(self: *WebSocketClient, data: []const u8) bool {
        const ws = self.ws orelse return false;
        return ws.send(data);
    }

    /// Ports `send` (httplib.cpp:20238 @1579b0254), the overload taking a
    /// pointer and a length, a member of `WebSocketClient`.
    pub fn sendBinary(self: *WebSocketClient, data: []const u8) bool {
        const ws = self.ws orelse return false;
        return ws.sendBinary(data);
    }

    /// Ports `close` (httplib.cpp:20243 @1579b0254), a member of
    /// `WebSocketClient`.
    pub fn close(self: *WebSocketClient) void {
        if (self.ws) |ws| ws.close(.normal, "");
    }

    /// Ports `close_status` (httplib.cpp:20250 @1579b0254), a member of
    /// `WebSocketClient`.
    pub fn closeStatus(self: *const WebSocketClient) CloseStatus {
        const ws = self.ws orelse return .abnormal;
        return ws.closeStatus();
    }

    /// Ports `close_reason` (httplib.cpp:20254 @1579b0254), a member of
    /// `WebSocketClient`.
    ///
    /// Return: borrowed from the connection, until the next `connect`.
    pub fn closeReason(self: *const WebSocketClient) []const u8 {
        const ws = self.ws orelse return "";
        return ws.closeReason();
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the accept key is RFC 6455's example" {
    var buf: [28]u8 = undefined;
    try std.testing.expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", websocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ==", &buf));
}

test "a Close payload is empty, or a code that may be sent and a UTF-8 reason" {
    try std.testing.expect(isValidClosePayload(""));
    try std.testing.expect(!isValidClosePayload("\x03"));
    try std.testing.expect(isValidClosePayload("\x03\xe8bye"));
    try std.testing.expect(!isValidClosePayload("\x03\xedbye")); // 1005
    try std.testing.expect(!isValidClosePayload("\x03\xe8\xff"));
}

test "UTF-8 validation refuses overlong forms and surrogates" {
    try std.testing.expect(isValidUtf8("a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80"));
    try std.testing.expect(!isValidUtf8("\xc0\x80"));
    try std.testing.expect(!isValidUtf8("\xed\xa0\x80"));
    try std.testing.expect(!isValidUtf8("\xf4\x90\x80\x80"));
    try std.testing.expect(!isValidUtf8("\xe2\x82"));
}
