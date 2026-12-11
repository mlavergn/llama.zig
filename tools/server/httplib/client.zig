//! cpp-httplib's plain-HTTP client, as `server_http_proxy` drives it: one
//! request sent with a response handler and a content receiver, redirects
//! followed, the connection closed after each request.
//!
//! # Provenance
//!
//! Ports parts of `llama.cpp/vendor/cpp-httplib/httplib.cpp` and
//! `llama.cpp/vendor/cpp-httplib/httplib.h` (cpp-httplib 0.69.0, vendored at
//! llama.cpp v1.1.1, `1579b0254`): `ClientImpl` -- `send`, `send_`,
//! `handle_request`, `process_request`, `write_request`, the redirect path
//! -- and the `detail` functions under it: `create_client_socket`,
//! `wait_until_socket_is_ready`, `parse_url`, `parse_port`,
//! `resolve_relative_location`,
//! `encode_request_target` with `encode_path` and
//! `normalize_query_string`, `parse_status_line`, `redirect`, the host
//! strings, and `to_string(Error)`. Each declaration names what it ports
//! and the line it began at.
//!
//! # What is not here
//!
//! What no caller sets is left at its default and its arm not ported:
//! `no_proxy`, bearer authentication, digest authentication (SSL-only), the tunnel address map, interface binding,
//! compression, content providers, upload and download progress, the
//! logger, and keep-alive (`keep_alive_` stays false, so every request
//! closes its connection). SSL is not built by the reference: an `https`
//! redirect fails with `SSLConnection`, as there. Only one thread ever
//! drives a client, so the request mutex is not ported; another may `stop`
//! it, through the socket mutex and the in-flight count.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

/// What a client call can fail with besides an `Error`: only allocation.
const Oom = error{OutOfMemory};

const is_darwin = builtin.os.tag.isDarwin();
const is_windows = builtin.os.tag == .windows;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const O_NONBLOCK: c_int = if (is_darwin) 0x0004 else 0o4000;
const EINPROGRESS: c_int = if (is_darwin) 36 else 115;
const SO_ERROR: c_int = if (is_windows) mod.socket.k.SO_ERROR else if (is_darwin) 0x1007 else 4;

/// Ports `CPPHTTPLIB_VERSION` (httplib.h:11 @1579b0254).
pub const cpphttplib_version = "0.69.0";
/// Ports `CPPHTTPLIB_CONNECTION_TIMEOUT_SECOND` (httplib.h:50 @1579b0254).
const connection_timeout_second: i64 = 300;
/// Ports `CPPHTTPLIB_CLIENT_READ_TIMEOUT_SECOND` (httplib.h:74 @1579b0254).
const client_read_timeout_second: i64 = 300;
/// Ports `CPPHTTPLIB_CLIENT_WRITE_TIMEOUT_SECOND` (httplib.h:82 @1579b0254).
const client_write_timeout_second: i64 = 5;
/// Ports `CPPHTTPLIB_EXPECT_100_THRESHOLD` (httplib.h:94 @1579b0254).
const expect_100_threshold: usize = 1024;
/// Ports `CPPHTTPLIB_EXPECT_100_TIMEOUT_MSECOND` (httplib.h:98 @1579b0254).
const expect_100_timeout_msecond: i64 = 1000;
/// Ports `CPPHTTPLIB_REDIRECT_MAX_COUNT` (httplib.h:134 @1579b0254).
const redirect_max_count: usize = 20;
/// Ports `CPPHTTPLIB_INTERIM_RESPONSE_MAX_COUNT` (httplib.h:139 @1579b0254).
const interim_response_max_count: usize = 100;

/// Ports `Error` (httplib.h:1998 @1579b0254), the members a client reaches.
pub const Error = enum {
    success,
    unknown,
    connection,
    bind_ip_address,
    read,
    write,
    exceed_redirect_count,
    canceled,
    ssl_connection,
    compression,
    connection_timeout,
    invalid_headers,
    unsupported_content_encoding,
    exceed_max_payload_size,

    /// Ports `to_string` (httplib.cpp:7185 @1579b0254).
    pub fn toString(self: Error) []const u8 {
        return switch (self) {
            .success => "Success (no error)",
            .unknown => "Unknown",
            .connection => "Could not establish connection",
            .bind_ip_address => "Failed to bind IP address",
            .read => "Failed to read connection",
            .write => "Failed to write connection",
            .exceed_redirect_count => "Maximum redirect count exceeded",
            .canceled => "Connection handling canceled",
            .ssl_connection => "SSL connection failed",
            .compression => "Compression failed",
            .connection_timeout => "Connection timed out",
            .invalid_headers => "Invalid headers",
            .unsupported_content_encoding => "Unsupported Content-Encoding",
            .exceed_max_payload_size => "Exceeded maximum payload size",
        };
    }
};

/// Ports `Response` (httplib.h:1923 @1579b0254), a client's: what the server
/// answered. Every string lives in `a`.
pub const Response = struct {
    a: std.mem.Allocator,
    version: []const u8 = "",
    status: c_int = -1,
    reason: []const u8 = "",
    headers: mod.detail.Headers = .{},
    trailers: mod.detail.Headers = .{},
    body: std.ArrayList(u8) = .empty,
    location: []const u8 = "", // Redirect location

    /// `get_header_value(key)`.
    pub fn getHeaderValue(self: *const Response, key: []const u8) []const u8 {
        return self.headers.get(key, 0) orelse "";
    }

    /// `has_header(key)`.
    pub fn hasHeader(self: *const Response, key: []const u8) bool {
        return self.headers.find(key) != null;
    }
};

/// `ResponseHandler`: false cancels the request.
pub const ResponseHandler = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, res: *const Response) bool,
};

/// `ContentReceiverWithProgress`, without the offsets the proxy ignores:
/// false cancels the request.
pub const ContentReceiver = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, data: []const u8) bool,
};

/// Ports `Request` (httplib.h:1847 @1579b0254), a client's. Strings live in
/// `a`; a copy (`clone`) shares the handlers.
pub const Request = struct {
    a: std.mem.Allocator,
    method: []const u8 = "",
    path: []const u8 = "",
    headers: mod.detail.Headers = .{},
    params: mod.detail.Params = .{},
    body: []const u8 = "",
    response_handler: ?ResponseHandler = null,
    content_receiver: ?ContentReceiver = null,
    redirect_count: usize = redirect_max_count,

    /// `Request(const Request &)`.
    pub fn clone(self: *const Request) Oom!Request {
        var r = self.*;
        r.headers = try self.headers.clone(self.a);
        r.params = try self.params.clone(self.a);
        return r;
    }

    /// `has_header(key)`.
    pub fn hasHeader(self: *const Request, key: []const u8) bool {
        return mod.detail.hasHeader(&self.headers, key);
    }

    /// `set_header(key, val)`: appended when valid.
    pub fn setHeader(self: *Request, key: []const u8, val: []const u8) Oom!void {
        try mod.detail.setHeader(self.a, &self.headers, try self.a.dupe(u8, key), try self.a.dupe(u8, val));
    }
};

/// What `send` returns: the response, or the error that ended the request.
pub const Result = struct {
    res: ?*Response,
    err: Error,
};

/// Ports `parse_port` (httplib.h:914 @1579b0254): over
/// `parse_int_in_range`, so the whole string must be the number.
pub fn parsePort(s: []const u8, port: *c_int) bool {
    return mod.detail.parseIntInRange(s, 1, 65535, port);
}

/// Ports `UrlComponents` (httplib.h:922 @1579b0254).
pub const UrlComponents = struct {
    scheme: []const u8 = "",
    host: []const u8 = "",
    port: []const u8 = "",
    path: []const u8 = "",
    query: []const u8 = "",
};

/// `url.find_first_of(set, pos)`.
fn findFirstOf(s: []const u8, set: []const u8, pos: usize) ?usize {
    var i = pos;
    while (i < s.len) : (i += 1) {
        if (std.mem.findScalar(u8, set, s[i]) != null) return i;
    }
    return null;
}

/// Ports `parse_url` (httplib.h:930 @1579b0254): the components a redirect's
/// `Location` names. A `://` counts only before any `/`, `?` or `#`, and
/// the scheme is case-insensitive (RFC 3986 3.1), so it is lowered.
///
/// Return: in `uc`, slices of `url` but for the scheme, a copy in `a`.
pub fn parseUrl(a: std.mem.Allocator, url: []const u8, uc: *UrlComponents) Oom!bool {
    uc.* = .{};
    var pos: usize = 0;

    const sep = std.mem.find(u8, url, "://") orelse std.math.maxInt(usize);
    if (sep < (findFirstOf(url, "/?#", 0) orelse std.math.maxInt(usize))) {
        uc.scheme = try mod.detail.toLowerString(a, url[0..sep]);
        // Scheme must be [a-z]+ only
        if (uc.scheme.len == 0) return false;
        for (uc.scheme) |c| {
            if (c < 'a' or c > 'z') return false;
        }
        pos = sep + 3;
    } else if (std.mem.startsWith(u8, url, "//")) {
        pos = 2;
    }

    const has_authority_prefix = pos > 0;
    const has_authority = has_authority_prefix or (url.len != 0 and url[0] != '/' and url[0] != '?' and url[0] != '#');
    if (has_authority) {
        // userinfo is not supported, and a backslash that some parsers take for
        // '/' would leave them seeing another host than this one.
        if ((findFirstOf(url, "@\\", pos) orelse std.math.maxInt(usize)) < (findFirstOf(url, "/?#", pos) orelse std.math.maxInt(usize))) return false;

        if (pos < url.len and url[pos] == '[') {
            const close = std.mem.findScalarPos(u8, url, pos, ']') orelse return false;
            uc.host = url[pos + 1 .. close];
            // IPv6 host must be [a-fA-F0-9:]+ only
            if (uc.host.len == 0) return false;
            for (uc.host) |c| {
                if (!(mod.detail.isAsciiDigit(c) or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F') or c == ':')) return false;
            }
            pos = close + 1;
            if (pos < url.len) {
                const c = url[pos];
                if (c != ':' and c != '/' and c != '?' and c != '#') return false;
            }
        } else {
            const end = findFirstOf(url, ":/?#", pos) orelse url.len;
            uc.host = url[pos..end];
            pos = end;
        }

        if (pos < url.len and url[pos] == ':') {
            pos += 1;
            const end = findFirstOf(url, "/?#", pos) orelse url.len;
            uc.port = url[pos..end];
            pos = end;
        }

        // Without :// or //, the entire input must be consumed as host[:port].
        if (!has_authority_prefix and pos < url.len) {
            uc.host = "";
            uc.port = "";
            pos = 0;
        }
    }

    if (pos < url.len and url[pos] != '?' and url[pos] != '#') {
        const end = findFirstOf(url, "?#", pos) orelse url.len;
        uc.path = url[pos..end];
        pos = end;
    }

    if (pos < url.len and url[pos] == '?') {
        const end = std.mem.findScalarPos(u8, url, pos, '#') orelse url.len;
        uc.query = url[pos..end];
    }

    return true;
}

/// `s.find_first_of(set)` from `pos`, or `s.len` (`npos` clamped, as every
/// caller below takes a `min` with the size).
fn firstOfOrLen(s: []const u8, set: []const u8, pos: usize) usize {
    return findFirstOf(s, set, pos) orelse s.len;
}

/// Ports `remove_dot_segments` (httplib.h:1027 @1579b0254): the "." and
/// ".." segments taken out of a path that starts with '/' (RFC 3986
/// section 5.2.4).
fn removeDotSegments(a: std.mem.Allocator, path: []const u8) Oom![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < path.len) {
        const next = @min(std.mem.findScalarPos(u8, path, i + 1, '/') orelse path.len, path.len);
        const segment = path[i + 1 .. next];
        const is_last = next == path.len;
        if (std.mem.eql(u8, segment, ".") or std.mem.eql(u8, segment, "..")) {
            if (std.mem.eql(u8, segment, "..")) {
                // out.erase(min(out.rfind('/'), out.size()))
                if (std.mem.findScalarLast(u8, out.items, '/')) |slash| out.shrinkRetainingCapacity(slash);
            }
            if (is_last) try out.append(a, '/');
        } else {
            try out.append(a, '/');
            try out.appendSlice(a, segment);
        }
        i = next;
    }
    if (out.items.len == 0) try out.append(a, '/');
    return out.items;
}

/// Ports `resolve_relative_location` (httplib.h:1052 @1579b0254): a
/// relative-path or query-only `Location` resolved against the path of the
/// request being redirected (RFC 3986 section 5.2). An absolute URI and a
/// reference starting with '/' come back unchanged. Since 0.66.0 a result
/// that starts with "//" is prefixed with "/." (`on_this_host`), so that it
/// is not re-parsed as an authority; `remove_dot_segments` strips it later.
fn resolveRelativeLocation(a: std.mem.Allocator, location: []const u8, base: []const u8) Oom![]const u8 {
    if (location.len == 0 or location[0] == '/') return location;

    // A ':' in the first segment means the value has a scheme.
    // (`find(':') < find_first_of("/?#")`, with npos the largest value)
    if (std.mem.findScalar(u8, location, ':')) |colon| {
        if (findFirstOf(location, "/?#", 0)) |sep| {
            if (colon < sep) return location;
        } else return location;
    }

    if (location[0] == '#') {
        const end = std.mem.findScalar(u8, base, '#') orelse base.len;
        return onThisHost(a, try std.mem.concat(a, u8, &.{ base[0..end], location }));
    }

    var base_path = base[0..firstOfOrLen(base, "?#", 0)];
    if (location[0] == '?') return onThisHost(a, try std.mem.concat(a, u8, &.{ base_path, location }));

    if (base_path.len == 0 or base_path[0] != '/') base_path = "/";
    const dir_end = (std.mem.findScalarLast(u8, base_path, '/') orelse 0) + 1;
    const merged = try std.mem.concat(a, u8, &.{ base_path[0..dir_end], location });

    // Remove "." and ".." segments from the merged path.
    const path_end = firstOfOrLen(merged, "?#", 0);
    return onThisHost(a, try std.mem.concat(a, u8, &.{ try removeDotSegments(a, merged[0..path_end]), merged[path_end..] }));
}

/// The `on_this_host` lambda of `resolve_relative_location`: a path starting
/// with "//" would be re-parsed as an authority, so it gets "/." in front,
/// as the URL Standard does.
fn onThisHost(a: std.mem.Allocator, path: []const u8) Oom![]const u8 {
    if (std.mem.startsWith(u8, path, "//")) return std.mem.concat(a, u8, &.{ "/.", path });
    return path;
}

/// Ports `apply_addr_map` (httplib.cpp:6167 @1579b0254): where a client
/// connects for `host`. A mapped IP literal goes to `ip`, which keeps
/// `create_socket`'s `AI_NUMERICHOST` path; anything else to
/// `connect_host`, resolved as a name (or used as the socket path under
/// `AF_UNIX`). An absent or empty mapping leaves `host`.
fn applyAddrMap(a: std.mem.Allocator, addr_map: []const AddrMapEntry, host: []const u8, connect_host: *[]const u8, ip: *[]const u8) Oom!void {
    connect_host.* = host;
    ip.* = "";
    const v = addrMapFind(addr_map, host) orelse return;
    if (v.len == 0) return;
    if (try mod.socket.isIpAddress(a, v)) {
        ip.* = v;
    } else {
        connect_host.* = v;
    }
}

/// Ports `addr_map_target` (httplib.cpp:8616 @1579b0254): where a client
/// connects for `host`, as one string -- the mapped address or name, or
/// `host` itself.
fn addrMapTarget(a: std.mem.Allocator, addr_map: []const AddrMapEntry, host: []const u8) Oom![]const u8 {
    var connect_host: []const u8 = undefined;
    var ip: []const u8 = undefined;
    try applyAddrMap(a, addr_map, host, &connect_host, &ip);
    return if (ip.len == 0) connect_host else ip;
}

/// One entry of `addr_map_`, a `std::map<std::string, std::string>`.
pub const AddrMapEntry = struct { host: []const u8, addr: []const u8 };

/// `addr_map.find(host)`: the value, or null.
fn addrMapFind(addr_map: []const AddrMapEntry, host: []const u8) ?[]const u8 {
    for (addr_map) |e| if (std.mem.eql(u8, e.host, host)) return e.addr;
    return null;
}

/// Ports `encode_path` (httplib.cpp:1237 @1579b0254): over the C string, so the
/// first NUL ends it.
fn encodePath(a: std.mem.Allocator, s: []const u8) Oom![]u8 {
    var result: std.ArrayList(u8) = .empty;
    for (s) |c| {
        if (c == 0) break;
        switch (c) {
            ' ' => try result.appendSlice(a, "%20"),
            '+' => try result.appendSlice(a, "%2B"),
            '\'' => try result.appendSlice(a, "%27"),
            ',' => try result.appendSlice(a, "%2C"),
            ';' => try result.appendSlice(a, "%3B"),
            else => {
                // Control characters (incl. CR/LF) and non-ASCII bytes are not allowed
                // in a request-target as-is.
                if (c < 0x20 or c == 0x7f or c >= 0x80) {
                    try result.print(a, "%{X:0>2}", .{c});
                } else {
                    try result.append(a, c);
                }
            },
        }
    }
    return result.items;
}

/// Ports `normalize_query_string` (httplib.cpp:4886 @1579b0254): each pair decoded
/// and re-encoded, an empty key dropped.
fn normalizeQueryString(a: std.mem.Allocator, query: []const u8) Oom![]u8 {
    const Ctx = struct {
        a: std.mem.Allocator,
        result: std.ArrayList(u8) = .empty,
        pub fn call(self: *@This(), seg: []const u8) Oom!void {
            const pair = mod.detail.divideQueryPair(seg);
            if (pair.key.len == 0) return;
            const dec_key = try mod.detail.decodeQueryComponent(self.a, pair.key);
            const dec_val = try mod.detail.decodeQueryComponent(self.a, pair.val);
            if (self.result.items.len != 0) try self.result.append(self.a, '&');
            try self.result.appendSlice(self.a, try mod.detail.encodeQueryComponent(self.a, dec_key));
            if (pair.val.len != 0 or std.mem.findScalar(u8, seg, '=') != null) {
                try self.result.append(self.a, '=');
                try self.result.appendSlice(self.a, try mod.detail.encodeQueryComponent(self.a, dec_val));
            }
        }
    };
    var ctx: Ctx = .{ .a = a };
    try mod.detail.split(query, '&', std.math.maxInt(usize), &ctx);
    return ctx.result.items;
}

/// Ports `query_of` (httplib.cpp:4910 @1579b0254): the query of a client's
/// path: what follows '?', up to the fragment.
fn queryOf(path: []const u8) []const u8 {
    const fragment_pos = std.mem.findScalar(u8, path, '#') orelse std.math.maxInt(usize);
    const query_pos = std.mem.findScalar(u8, path, '?') orelse std.math.maxInt(usize);
    if (query_pos < fragment_pos) return path[query_pos + 1 .. @min(fragment_pos, path.len)];
    return "";
}

/// Ports `encode_request_target` (httplib.cpp:4921 @1579b0254): the path encoded,
/// the query normalized, the fragment left with the client (RFC 9110 §7.1).
fn encodeRequestTarget(a: std.mem.Allocator, uri: []const u8, path_encode: bool) Oom![]u8 {
    const target = uri[0 .. std.mem.findScalar(u8, uri, '#') orelse uri.len];
    const query_pos = std.mem.findScalar(u8, target, '?');
    const path_part = target[0 .. query_pos orelse target.len];
    const query_part = if (query_pos) |q| target[q + 1 ..] else "";

    var result: std.ArrayList(u8) = .empty;
    try result.appendSlice(a, if (path_encode) try encodePath(a, path_part) else path_part);

    if (query_part.len != 0) {
        if (path_encode) {
            const normalized = try normalizeQueryString(a, query_part);
            if (normalized.len != 0) {
                try result.append(a, '?');
                try result.appendSlice(a, normalized);
            }
        } else {
            try result.append(a, '?');
            try result.appendSlice(a, query_part);
        }
    }
    return result.items;
}

/// Ports `prepare_host_string` (httplib.cpp:8581 @1579b0254): an IPv6 address
/// bracketed, unless it already is.
pub fn prepareHostString(a: std.mem.Allocator, host: []const u8) Oom![]const u8 {
    if (std.mem.findScalar(u8, host, ':') == null or (host.len != 0 and host[0] == '[')) return host;
    return std.mem.concat(a, u8, &.{ "[", host, "]" });
}

/// Ports `make_host_and_port_string` (httplib.cpp:8593 @1579b0254): the port
/// appended unless it is the scheme's default.
pub fn makeHostAndPortString(a: std.mem.Allocator, host: []const u8, port: c_int, is_ssl: bool) Oom![]const u8 {
    const result = try prepareHostString(a, host);
    if ((!is_ssl and port == 80) or (is_ssl and port == 443)) return result;
    return std.fmt.allocPrint(a, "{s}:{d}", .{ result, port });
}

/// Ports `parse_status_line` (httplib.cpp:4040 @1579b0254): by hand, as
/// `std::regex_match` recursed once per character of the reason phrase. `line`
/// is read as the C reads a `const char *`: past its end sits a NUL.
pub fn parseStatusLine(a: std.mem.Allocator, line: []const u8, version: *[]const u8, status: *c_int, reason: *[]const u8) Oom!bool {
    const At = struct {
        line: []const u8,
        fn at(self: @This(), i: usize) u8 {
            return if (i < self.line.len) self.line[i] else 0;
        }
    };
    const l: At = .{ .line = line };
    if (!std.mem.startsWith(u8, line, "HTTP/1.") or (l.at(7) != '0' and l.at(7) != '1') or l.at(8) != ' ' or
        !mod.detail.isAsciiDigit(l.at(9)) or !mod.detail.isAsciiDigit(l.at(10)) or !mod.detail.isAsciiDigit(l.at(11)))
    {
        return false;
    }

    var p: usize = 12;
    var reason_begin = p;
    if (l.at(p) == ' ') {
        p += 1;
        reason_begin = p;
        while (l.at(p) != 0 and l.at(p) != '\r' and l.at(p) != '\n') p += 1;
    }
    const reason_end = p;

    if (l.at(p) != '\r') return false;
    p += 1;
    if (l.at(p) != '\n') return false;
    p += 1;
    if (l.at(p) != 0) return false;

    version.* = try a.dupe(u8, line[0..8]);
    status.* = @as(c_int, line[9] - '0') * 100 + @as(c_int, line[10] - '0') * 10 + @as(c_int, line[11] - '0');
    reason.* = try a.dupe(u8, line[reason_begin..reason_end]);
    return true;
}

/// Ports `has_conflicting_content_length` (httplib.cpp:4306 @1579b0254): both a
/// `Transfer-Encoding` and a non-zero `Content-Length`.
fn hasConflictingContentLength(headers: *const mod.detail.Headers) bool {
    var invalid = false;
    return mod.detail.hasHeader(headers, "Transfer-Encoding") and mod.detail.getHeaderValueU64(headers, "Content-Length", 0, &invalid) > 0;
}

/// Ports `set_nonblocking` (httplib.cpp:2705 @1579b0254): `ioctlsocket`'s
/// `FIONBIO` on `_WIN32`.
fn setNonblocking(sock: mod.socket.Socket, nonblocking: bool) void {
    if (comptime is_windows) {
        var flags: c_ulong = if (nonblocking) 1 else 0;
        _ = mod.socket.ws2.ioctlsocket(sock, mod.socket.k.FIONBIO, &flags);
        return;
    }
    const flags = std.c.fcntl(sock, F_GETFL, @as(c_int, 0));
    _ = std.c.fcntl(sock, F_SETFL, if (nonblocking) flags | O_NONBLOCK else flags & ~O_NONBLOCK);
}

/// Ports `wait_until_socket_is_ready` (httplib.cpp:1989 @1579b0254): a
/// non-blocking connect's outcome, within the connection timeout; it ends
/// as `canceled` once `interrupted` returns true. A failed connect reports
/// its error through `SO_ERROR`, whatever events `poll` returned.
fn waitUntilSocketIsReady(sock: mod.socket.Socket, sec: i64, usec: i64, interrupted: ?mod.socket.ReadInterrupt) Error {
    const ret = mod.socket.selectInterruptible(sock, mod.socket.k.POLLIN | mod.socket.k.POLLOUT, sec, usec, interrupted);
    if (ret == 0) {
        if (interrupted) |it| {
            if (it.func(it.ctx)) return .canceled;
        }
        return .connection_timeout;
    }
    if (ret < 0) return .connection;

    var err: c_int = 0;
    const res = if (comptime is_windows) win: {
        var len: c_int = @sizeOf(c_int);
        break :win mod.socket.ws2.getsockopt(sock, mod.socket.k.SOL_SOCKET, SO_ERROR, @ptrCast(&err), &len);
    } else posix: {
        var len: u32 = @sizeOf(c_int);
        break :posix std.c.getsockopt(sock, mod.socket.k.SOL_SOCKET, @intCast(SO_ERROR), &err, &len);
    };
    return if (res >= 0 and err == 0) .success else .connection;
}

/// Ports `is_connection_error` (httplib.cpp:2716 @1579b0254): a connect
/// that failed outright rather than being under way.
fn isConnectionError() bool {
    if (comptime is_windows) return mod.socket.ws2.WSAGetLastError() != mod.socket.k.WSAEWOULDBLOCK;
    return mod.socket.errno() != EINPROGRESS;
}

/// Ports `is_redirect` (httplib.cpp:12308 @1579b0254): only 301, 302, 303,
/// 307 and 308 redirect. Any other 3xx, such as a 304, or a redirect
/// without a Location, is a final response.
fn isRedirect(res: *const Response) bool {
    return switch (res.status) {
        301, 302, 303, 307, 308 => res.getHeaderValue("Location").len != 0,
        else => false,
    };
}

/// Ports `ClientImpl` (httplib.h:2831 @1579b0254): one host and port, the
/// settings the proxy sets, the direct hostname map (`addr_map_`), and the
/// socket of the request in flight. No tunnel hostname map is ever set, and
/// nothing TLS is compiled in, so the TLS settings version 0.64.0 keeps
/// beside the socket is not a member.
pub const ClientImpl = struct {
    a: std.mem.Allocator,
    host: []const u8,
    port: c_int,

    connection_timeout_sec: i64 = connection_timeout_second,
    connection_timeout_usec: i64 = 0,
    read_timeout_sec: i64 = client_read_timeout_second,
    read_timeout_usec: i64 = 0,
    write_timeout_sec: i64 = client_write_timeout_second,
    write_timeout_usec: i64 = 0,

    keep_alive: bool = false,
    follow_location: bool = false,
    path_encode: bool = true,
    address_family: c_int = mod.socket.k.AF_UNSPEC,
    tcp_nodelay: bool = mod.detail.tcp_nodelay,
    ipv6_v6only: bool = false,
    decompress: bool = true,
    payload_max_length: usize = mod.detail.payload_max_length,

    basic_auth_username: []const u8 = "",
    basic_auth_password: []const u8 = "",
    default_headers: mod.detail.Headers = .{},

    proxy_host: []const u8 = "",
    proxy_port: c_int = -1,
    proxy_basic_auth_username: []const u8 = "",
    proxy_basic_auth_password: []const u8 = "",

    sock: mod.socket.Socket = mod.socket.invalid_socket,
    /// `socket_mutex_`, `socket_requests_in_flight_` and
    /// `socket_should_be_closed_when_request_is_done_`: what `stop` reads
    /// from another thread.
    socket_mutex: stdlib.sync.Mutex = .{},
    socket_requests_in_flight: usize = 0,
    socket_should_be_closed_when_request_is_done: bool = false,
    /// `stop_requested_`: set by `stop`, cleared as a `send` starts. Its
    /// waits poll it: `shutdown` does not reach a connection being opened,
    /// nor wake a read on Windows.
    stop_requested: std.atomic.Value(bool) = .init(false),
    /// `send_depth_`: how many `send` calls are running on this client; a
    /// same-origin redirect sends through `send` again. Guarded by the
    /// request mutex in the C, which is not ported: only one thread drives
    /// a client.
    send_depth: usize = 0,

    /// `addr_map_`: hostname to connection target, an IP literal or another
    /// name. Strings and the list live in `a`.
    addr_map: std.ArrayList(AddrMapEntry) = .empty,

    /// Ports `ClientImpl`'s constructor `ClientImpl(host, port)` (httplib.cpp:11587 @1579b0254).
    /// A host naming Linux's abstract socket namespace (a leading NUL,
    /// `escape_abstract_namespace_unix_domain`) is not supported: the proxy
    /// only connects over TCP.
    pub fn init(a: std.mem.Allocator, host: []const u8, port: c_int) ClientImpl {
        return .{ .a = a, .host = host, .port = port };
    }

    /// Ports `ClientImpl`'s destructor (httplib.cpp:11593 @1579b0254): the socket shut down and
    /// closed.
    pub fn deinit(self: *ClientImpl) void {
        if (self.sock != mod.socket.invalid_socket) _ = mod.socket.shutdownSocket(self.sock);
        self.closeSocket();
    }

    /// Ports `set_connection_timeout` (httplib.cpp:14130 @1579b0254).
    pub fn setConnectionTimeout(self: *ClientImpl, sec: i64, usec: i64) void {
        self.connection_timeout_sec = sec;
        self.connection_timeout_usec = usec;
    }

    /// Ports `set_read_timeout` (httplib.cpp:14135 @1579b0254).
    pub fn setReadTimeout(self: *ClientImpl, sec: i64, usec: i64) void {
        self.read_timeout_sec = sec;
        self.read_timeout_usec = usec;
    }

    /// Ports `set_write_timeout` (httplib.cpp:14140 @1579b0254).
    pub fn setWriteTimeout(self: *ClientImpl, sec: i64, usec: i64) void {
        self.write_timeout_sec = sec;
        self.write_timeout_usec = usec;
    }

    /// Ports `set_direct_hostname_addr_map` (httplib.cpp:14170 @1579b0254),
    /// for a map of one entry: requests to `host` connect to `addr` (an IP
    /// literal, or a name to resolve) instead, the `Host` header unchanged.
    /// Replaces any earlier map.
    pub fn setDirectHostnameAddrMap(self: *ClientImpl, host: []const u8, addr: []const u8) Oom!void {
        self.addr_map = .empty;
        try self.addr_map.append(self.a, .{ .host = try self.a.dupe(u8, host), .addr = try self.a.dupe(u8, addr) });
    }

    /// Ports `set_follow_location` (httplib.cpp:14161 @1579b0254).
    pub fn setFollowLocation(self: *ClientImpl, on: bool) void {
        self.follow_location = on;
    }

    /// Ports `set_basic_auth` (httplib.cpp:14149 @1579b0254).
    pub fn setBasicAuth(self: *ClientImpl, username: []const u8, password: []const u8) void {
        self.basic_auth_username = username;
        self.basic_auth_password = password;
    }

    /// Ports `set_default_headers` (httplib.cpp:14180 @1579b0254).
    pub fn setDefaultHeaders(self: *ClientImpl, headers: mod.detail.Headers) void {
        self.default_headers = headers;
    }

    /// Ports `set_proxy` (httplib.cpp:14214 @1579b0254).
    pub fn setProxy(self: *ClientImpl, host: []const u8, port: c_int) void {
        self.proxy_host = host;
        self.proxy_port = port;
    }

    /// Ports `set_proxy_basic_auth` (httplib.cpp:14221 @1579b0254).
    pub fn setProxyBasicAuth(self: *ClientImpl, username: []const u8, password: []const u8) void {
        self.proxy_basic_auth_username = username;
        self.proxy_basic_auth_password = password;
    }

    /// Ports `is_proxy_enabled_for_host` (httplib.cpp:11612 @1579b0254): no
    /// `no_proxy` list is ever set, so any proxy applies.
    fn isProxyEnabledForHost(self: *const ClientImpl) bool {
        return self.proxy_host.len != 0 and self.proxy_port != -1;
    }

    /// Ports `proxy_target_prefix` (httplib.cpp:12333 @1579b0254): a plain
    /// HTTP proxy reads the target in absolute-form (RFC 9112 3.2.2).
    fn proxyTargetPrefix(self: *const ClientImpl, a: std.mem.Allocator) Oom![]const u8 {
        if (!self.isProxyEnabledForHost()) return "";
        return std.mem.concat(a, u8, &.{ "http://", try makeHostAndPortString(a, self.host, self.port, false) });
    }

    /// Ports `add_credential_headers` (httplib.cpp:12693 @1579b0254), with
    /// `add_authorization_header` (httplib.cpp:7602 @1579b0254): each
    /// credential goes only to its own hop, unless the request already
    /// carries the header. `make_basic_authentication_header` (httplib.cpp:7583
    /// @1579b0254) writes it.
    fn addCredentialHeaders(self: *const ClientImpl, req: *Request) Oom!void {
        const Add = struct {
            fn basic(r: *Request, name: []const u8, username: []const u8, password: []const u8) Oom!void {
                if (r.hasHeader(name)) return;
                if (password.len == 0 and username.len == 0) return;
                const cred = try std.mem.concat(r.a, u8, &.{ username, ":", password });
                const enc = std.base64.standard.Encoder;
                const b64 = try r.a.alloc(u8, enc.calcSize(cred.len));
                _ = enc.encode(b64, cred);
                _ = try r.headers.emplace(r.a, name, try std.mem.concat(r.a, u8, &.{ "Basic ", b64 }));
            }
        };
        // A CONNECT request is read by the proxy; everything sent through the tunnel
        // it opens is read by the origin.
        if (!std.mem.eql(u8, req.method, "CONNECT")) {
            try Add.basic(req, "Authorization", self.basic_auth_username, self.basic_auth_password);
        }

        // Proxy-Authorization is only sent when the proxy reads this message —
        // otherwise NO_PROXY-matched requests, and requests inside a TLS tunnel,
        // would leak proxy credentials to the destination server.
        if (self.isProxyEnabledForHost()) {
            try Add.basic(req, "Proxy-Authorization", self.proxy_basic_auth_username, self.proxy_basic_auth_password);
        }
    }

    fn closeSocket(self: *ClientImpl) void {
        if (self.sock == mod.socket.invalid_socket) return;
        _ = mod.socket.closeSocket(self.sock);
        self.sock = mod.socket.invalid_socket;
    }

    /// Ports `disconnect` (httplib.cpp:11703 @1579b0254).
    fn disconnect(self: *ClientImpl) void {
        if (self.sock != mod.socket.invalid_socket) _ = mod.socket.shutdownSocket(self.sock);
        self.closeSocket();
    }

    /// Ports `stop` (httplib.cpp:14097 @1579b0254), a member of `ClientImpl`:
    /// sets `stop_requested` for the waits of a request, or of a connection
    /// being opened, to see; with a request in flight the only thread-safe
    /// thing to do is to shut the socket down, so that its thread discovers
    /// it cannot read or write any more and errors out, and flag it closed
    /// for when it is done.
    pub fn stop(self: *ClientImpl) void {
        self.socket_mutex.lock();
        defer self.socket_mutex.unlock();
        self.stop_requested.store(true, .seq_cst);
        if (self.socket_requests_in_flight > 0) {
            if (self.sock != mod.socket.invalid_socket) _ = mod.socket.shutdownSocket(self.sock);
            self.socket_should_be_closed_when_request_is_done = true;
            return;
        }
        self.disconnect();
    }

    /// Ports `stop_interrupt` (httplib.h:3141 @1579b0254), a member of
    /// `ClientImpl`: whether `stop` was called, for the waits to poll.
    fn stopInterrupt(self: *ClientImpl) mod.socket.ReadInterrupt {
        const Interrupt = struct {
            fn stopRequested(ctx: ?*anyopaque) bool {
                const c: *ClientImpl = @ptrCast(@alignCast(ctx.?));
                return c.stop_requested.load(.seq_cst);
            }
        };
        return .{ .ctx = self, .func = Interrupt.stopRequested };
    }

    /// Ports `ClientImpl`'s `create_client_socket` (httplib.cpp:11628 @1579b0254) over
    /// `detail`'s `create_client_socket` (httplib.cpp:3156 @1579b0254): resolved,
    /// connected without blocking past the connection timeout, then given
    /// the read and write timeouts. Through a proxy the proxy is reached by
    /// name; otherwise the address map is applied to the host. The client
    /// passes `stopInterrupt`, so a `stop` ends the connect as `canceled`;
    /// `WebSocketClient`'s `create_and_connect_socket` (httplib.cpp:20331
    /// @1579b0254) passes null.
    pub fn createClientSocket(self: *ClientImpl, err: *Error, interrupted: ?mod.socket.ReadInterrupt) Oom!mod.socket.Socket {
        const Ctx = struct {
            cli: *ClientImpl,
            err: *Error,
            interrupted: ?mod.socket.ReadInterrupt,
            fn bindOrConnect(ctx: ?*anyopaque, sock2: mod.socket.Socket, addr: ?*const anyopaque, addrlen: u32, quit: *bool) bool {
                const c: *@This() = @ptrCast(@alignCast(ctx.?));
                setNonblocking(sock2, true);
                const ret = if (comptime is_windows)
                    mod.socket.ws2.connect(sock2, addr.?, @intCast(addrlen))
                else
                    std.c.connect(sock2, @ptrCast(@alignCast(addr.?)), addrlen);
                if (ret < 0) {
                    if (isConnectionError()) {
                        c.err.* = .connection;
                        return false;
                    }
                    c.err.* = waitUntilSocketIsReady(sock2, c.cli.connection_timeout_sec, c.cli.connection_timeout_usec, c.interrupted);
                    if (c.err.* != .success) {
                        if (c.err.* == .connection_timeout or c.err.* == .canceled) quit.* = true;
                        return false;
                    }
                }
                setNonblocking(sock2, false);
                _ = mod.socket.setSocketOptTime(sock2, mod.socket.k.SOL_SOCKET, mod.socket.k.SO_RCVTIMEO, c.cli.read_timeout_sec, c.cli.read_timeout_usec);
                _ = mod.socket.setSocketOptTime(sock2, mod.socket.k.SOL_SOCKET, mod.socket.k.SO_SNDTIMEO, c.cli.write_timeout_sec, c.cli.write_timeout_usec);
                c.err.* = .success;
                return true;
            }
        };
        var ctx: Ctx = .{ .cli = self, .err = err, .interrupted = interrupted };
        const proxied = self.isProxyEnabledForHost();
        var connect_host: []const u8 = self.proxy_host;
        var ip: []const u8 = "";
        // Check is custom IP or hostname specified for host_
        if (!proxied) try applyAddrMap(self.a, self.addr_map.items, self.host, &connect_host, &ip);
        const hz = try self.a.dupeSentinel(u8, connect_host, 0);
        const ipz = try self.a.dupeSentinel(u8, ip, 0);
        const sock = mod.socket.createSocket(hz, ipz, if (proxied) self.proxy_port else self.port, self.address_family, 0, self.tcp_nodelay, self.ipv6_v6only, null, .{ .ctx = &ctx, .func = Ctx.bindOrConnect });
        if (sock != mod.socket.invalid_socket) {
            err.* = .success;
        } else if (err.* == .success) {
            err.* = .connection;
        }
        return sock;
    }

    /// Ports `read_response_line` (httplib.cpp:11752 @1579b0254): the status line,
    /// skipping interim (1xx) responses along with their header fields, except
    /// a 100 Continue the caller handles itself for Expect: 100-continue. 101
    /// ends HTTP on the connection, so it is final. A server sending them
    /// without end would hold the client, so there may be only so many.
    fn readResponseLine(self: *ClientImpl, strm: *mod.socket.SocketStream, res: *Response, skip_100_continue: bool) Oom!bool {
        _ = self;
        var buf: [2048]u8 = undefined;
        var lr = mod.socket.LineReader.init(res.a, strm, &buf);
        defer lr.deinit();

        if (!try lr.getline()) return false;
        if (!try parseStatusLine(res.a, lr.cstr(), &res.version, &res.status, &res.reason)) {
            return false; // req.method == "CONNECT" never
        }

        var interim_count: usize = 0;
        while (100 <= res.status and res.status < 200 and res.status != 101 and (skip_100_continue or res.status != 100)) {
            interim_count += 1;
            if (interim_count > interim_response_max_count) return false;
            var interim_headers: mod.detail.Headers = .{};
            if (!try mod.message.readHeaders(res.a, strm, &interim_headers)) return false;
            if (!try lr.getline()) return false; // next response line
            if (!try parseStatusLine(res.a, lr.cstr(), &res.version, &res.status, &res.reason)) return false;
        }
        return true;
    }

    /// Ports `ClientImpl`'s `send` (httplib.cpp:11790 @1579b0254), the overload taking a
    /// response and an error: one request, redirects followed. A same-origin
    /// redirect sends through here again; only the outermost call clears the
    /// error and an earlier `stop`. No error logger is ever set, so a
    /// failure is not reported from here, and the TLS retry has no arm.
    pub fn sendInto(self: *ClientImpl, req: *Request, res: *Response, err: *Error) Oom!bool {
        const outermost = self.send_depth == 0;
        self.send_depth += 1;
        defer self.send_depth -= 1;
        if (outermost) {
            err.* = .success;
            self.stop_requested.store(false, .seq_cst);
        }
        return self.sendImpl(req, res, err);
    }

    /// Ports `socket_reusable` (httplib.cpp:11709 @1579b0254), a member of
    /// `ClientImpl`, called under `socket_mutex`: whether the connection
    /// kept alive can take another request. One with anything to read is
    /// closed here, without a graceful shutdown: data with no request
    /// outstanding is not a response (RFC 9112 9.2). Nothing TLS is
    /// compiled in, so its settings never retire the connection.
    fn socketReusable(self: *ClientImpl) bool {
        if (self.sock == mod.socket.invalid_socket) return false;
        if (mod.socket.selectRead(self.sock, 0, 0) != 0) {
            self.disconnect();
            return false;
        }
        return true;
    }

    /// Ports `prepare_socket` (httplib.cpp:11725 @1579b0254), a member of
    /// `ClientImpl`, entered with `socket_mutex` held: makes the socket
    /// ready for a request. A new connection is opened without the lock,
    /// so that `stop` can end it; a `stop` seen afterwards drops the
    /// connection and fails the request as `canceled`. A plain client's
    /// `setup_proxy_connection` does nothing, so it has no call here.
    fn prepareSocket(self: *ClientImpl, success: *bool, err: *Error) Oom!bool {
        var opened = true;
        if (!self.socketReusable()) {
            self.socket_mutex.unlock();
            const sock = self.createClientSocket(err, self.stopInterrupt()) catch |e| {
                self.socket_mutex.lock();
                return e;
            };
            opened = sock != mod.socket.invalid_socket;
            if (!opened) success.* = false;
            self.socket_mutex.lock();
            self.sock = sock;
        }

        if (self.stop_requested.load(.seq_cst)) {
            self.disconnect();
            err.* = .canceled;
            success.* = false;
            return false;
        }
        return opened;
    }

    /// Ports `ClientImpl`'s `send_` (httplib.cpp:11814 @1579b0254): connects unless
    /// the open socket can be reused, runs the request with its reads
    /// interrupted by `stop`, and closes the connection after it (no
    /// keep-alive here).
    fn sendImpl(self: *ClientImpl, req: *Request, res: *Response, err: *Error) Oom!bool {
        {
            self.socket_mutex.lock();
            defer self.socket_mutex.unlock();

            // Set this to false immediately - if it ever gets set to true by the end
            // of the request, we know another thread instructed us to close the
            // socket.
            self.socket_should_be_closed_when_request_is_done = false;

            var success = true;
            if (!try self.prepareSocket(&success, err)) return success;

            // Mark the current socket as being in use so that it cannot be closed by
            // anyone else while this request is ongoing, even though we will be
            // releasing the mutex.
            self.socket_requests_in_flight += 1;
        }

        for (self.default_headers.entries.items) |h| {
            if (req.headers.find(h.key) == null) _ = try req.headers.emplace(req.a, h.key, h.value);
        }

        var ret = false;
        const close_connection = !self.keep_alive;
        defer {
            // Briefly lock mutex in order to mark that a request is no longer ongoing
            self.socket_mutex.lock();
            self.socket_requests_in_flight -= 1;
            if (self.socket_should_be_closed_when_request_is_done or close_connection or !ret) self.disconnect();
            self.socket_mutex.unlock();
        }

        // `process_socket`, then `process_client_socket` (httplib.cpp:2152 @1579b0254)
        var strm: mod.socket.SocketStream = .{
            .sock = self.sock,
            .read_timeout_sec = self.read_timeout_sec,
            .read_timeout_usec = self.read_timeout_usec,
            .write_timeout_sec = self.write_timeout_sec,
            .write_timeout_usec = self.write_timeout_usec,
        };
        strm.setReadInterrupt(self.stopInterrupt());
        ret = try self.handleRequest(&strm, req, res, close_connection, err);

        if (!ret and err.* == .success) err.* = .unknown;
        return ret;
    }

    /// Ports `ClientImpl`'s `send` (httplib.cpp:11883 @1579b0254), the overload taking a
    /// request, over `send_` (httplib.cpp:11888 @1579b0254): a copy of the request
    /// sent; the response only when it succeeded.
    pub fn send(self: *ClientImpl, req_in: *const Request) Oom!Result {
        var req = try req_in.clone();
        const res = try req.a.create(Response);
        res.* = .{ .a = req.a };
        var err: Error = .success;
        const ret = try self.sendInto(&req, res, &err);
        return .{ .res = if (ret) res else null, .err = err };
    }

    /// Ports `prepare_default_headers` (httplib.cpp:11904 @1579b0254): `Host` first,
    /// `Accept`, and -- with no content receiver -- the encoding and agent;
    /// the body's type and length.
    fn prepareDefaultHeaders(self: *ClientImpl, r: *Request, ct: []const u8) Oom!void {
        // Default headers are meant for the origin and may carry its credentials
        if (!std.mem.eql(u8, r.method, "CONNECT")) {
            for (self.default_headers.entries.items) |h| {
                if (!r.hasHeader(h.key)) _ = try r.headers.emplace(r.a, h.key, h.value);
            }
        }
        // RFC 9110 5.3 recommends sending control data such as Host first
        if (!r.hasHeader("Host")) {
            const v = if (self.address_family == mod.socket.k.AF_UNIX) "localhost" else try makeHostAndPortString(r.a, self.host, self.port, false);
            try r.headers.entries.insert(r.a, 0, .{ .key = "Host", .value = v });
        }
        if (!r.hasHeader("Accept")) _ = try r.headers.emplace(r.a, "Accept", "*/*");
        if (r.content_receiver == null) {
            if (!r.hasHeader("Accept-Encoding")) try r.setHeader("Accept-Encoding", "");
            // add_default_user_agent_header
            if (!r.hasHeader("User-Agent")) try r.setHeader("User-Agent", "cpp-httplib/" ++ cpphttplib_version);
        }
        if (r.body.len != 0) {
            if (ct.len != 0 and !r.hasHeader("Content-Type")) _ = try r.headers.emplace(r.a, "Content-Type", ct);
            if (!r.hasHeader("Content-Length")) _ = try r.headers.emplace(r.a, "Content-Length", try std.fmt.allocPrint(r.a, "{d}", .{r.body.len}));
        }
    }

    /// Ports `handle_request` (httplib.cpp:12338 @1579b0254): the request processed,
    /// the connection dropped if the server closes it or the request asked for
    /// it, and a redirect followed. Through a proxy, a path that does not
    /// begin with '/' would follow the authority and name another host, so it
    /// is a write error.
    fn handleRequest(self: *ClientImpl, strm: *mod.socket.SocketStream, req: *Request, res: *Response, close_connection: bool, err: *Error) Oom!bool {
        if (req.path.len == 0) {
            err.* = .connection;
            return false;
        }

        const req_save = try req.clone();

        const prefix = try self.proxyTargetPrefix(req.a);
        var ret: bool = undefined;
        if (prefix.len != 0) {
            // The path follows the authority in absolute-form, so one that does not
            // begin with '/' (e.g. "@evil.example/x") would name another host.
            if (req.path[0] != '/') {
                err.* = .write;
                return false;
            }

            var req2 = try req.clone();
            req2.path = try std.mem.concat(req.a, u8, &.{ prefix, req.path });
            ret = try self.processRequest(strm, &req2, res, close_connection, err);
            req.* = req2;
            req.path = req_save.path;
        } else {
            ret = try self.processRequest(strm, req, res, close_connection, err);
        }
        if (!ret) return false;

        {
            self.socket_mutex.lock();
            defer self.socket_mutex.unlock();
            // Also when the request asked for it (e.g. a body that was never sent,
            // or "Connection: close") or bytes follow the response (RFC 9112 9.2), so
            // that a redirect or an auth retry below does not reuse the socket.
            if (self.socket_should_be_closed_when_request_is_done or close_connection or
                strm.isReadable() or
                mod.detail.hasHeaderToken(&res.headers, "Connection", "close") or
                (std.mem.eql(u8, res.version, "HTTP/1.0") and !std.mem.eql(u8, res.reason, "Connection established")))
            {
                self.disconnect();
            }
        }

        if (self.follow_location and isRedirect(res)) {
            req.* = req_save;
            return self.redirect(req, res, err);
        }
        return ret;
    }

    /// Ports `ClientImpl`'s `redirect` (httplib.cpp:12439 @1579b0254): a same-host
    /// `Location` through this client, another host through a new one; a
    /// relative one resolved against the request's path first, and since
    /// 0.64.0 an absolute one's dot segments removed too. Since 0.69.0 only
    /// an `http`/`https` URL or a reference starting with '/' is followed. Since 0.60.0
    /// the path is kept as the `Location` spelled it, not percent-decoded,
    /// so `write_request`'s encoding sees what the server sent.
    fn redirect(self: *ClientImpl, req: *Request, res: *Response, err: *Error) Oom!bool {
        if (req.redirect_count == 0) {
            err.* = .exceed_redirect_count;
            return false;
        }

        const location = res.getHeaderValue("location");
        if (location.len == 0) return false;

        const next_url = try resolveRelativeLocation(req.a, location, req.path);

        var uc: UrlComponents = undefined;
        if (!try parseUrl(req.a, next_url, &uc)) return false;

        // Follow only http/https URLs and references starting with '/'
        // (an empty std::string reads its terminating NUL at [0])
        if ((next_url.len == 0 or next_url[0] != '/') and !std.mem.eql(u8, uc.scheme, "http") and !std.mem.eql(u8, uc.scheme, "https")) return false;

        const scheme = "http";
        var next_scheme = uc.scheme;
        var next_host = uc.host;
        const port_str = uc.port;
        var next_path = uc.path;
        const next_query = uc.query;

        var next_port = self.port;
        if (port_str.len != 0) {
            if (!parsePort(port_str, &next_port)) return false;
        } else if (next_scheme.len != 0) {
            next_port = if (std.mem.eql(u8, next_scheme, "https")) 443 else 80;
        }

        if (next_scheme.len == 0) next_scheme = scheme;
        if (next_host.len == 0) next_host = self.host;
        if (next_path.len == 0) next_path = "/";
        // An absolute or absolute-path location can have dot segments too.
        if (next_path[0] == '/') next_path = try removeDotSegments(req.a, next_path);

        const path = try std.mem.concat(req.a, u8, &.{ next_path, next_query });

        // A Unix socket client sends "Host: localhost", so a Location naming
        // localhost names this client too.
        const is_same_host = std.mem.eql(u8, next_host, self.host) or
            (self.address_family == mod.socket.k.AF_UNIX and std.mem.eql(u8, next_host, "localhost"));

        // Same host redirect - use current client
        if (std.mem.eql(u8, next_scheme, scheme) and is_same_host and next_port == self.port) {
            return redirectWith(self, req, res, path, location, err);
        }

        // Cross-host/scheme redirect - create new client with robust setup
        return self.createRedirectClient(next_scheme, next_host, next_port, req, res, path, location, err);
    }

    /// Ports `create_redirect_client` (httplib.cpp:12499 @1579b0254), with
    /// `setup_redirect_client` (httplib.cpp:12591 @1579b0254): the credentials and
    /// `Host` left behind; `https` is an SSL error in this build, so its CA
    /// handling is not here. The address map is copied, and a Unix socket
    /// client maps the new host to its own socket unless the map says
    /// otherwise: the `Location`'s host is never taken as a socket path.
    fn createRedirectClient(self: *ClientImpl, scheme: []const u8, host: []const u8, port: c_int, req: *Request, res: *Response, path: []const u8, location: []const u8, err: *Error) Oom!bool {
        // Remove headers that should not be carried over to new host
        for ([_][]const u8{ "Host", "Proxy-Authorization", "Authorization", "Cookie", "Cookie2" }) |name| {
            _ = req.headers.eraseKey(name);
        }

        if (std.mem.eql(u8, scheme, "https")) {
            // SSL not supported - set appropriate error
            err.* = .ssl_connection;
            return false;
        }

        var redirect_client = ClientImpl.init(self.a, host, port);
        defer redirect_client.deinit();
        redirect_client.setConnectionTimeout(self.connection_timeout_sec, self.connection_timeout_usec);
        redirect_client.setReadTimeout(self.read_timeout_sec, self.read_timeout_usec);
        redirect_client.setWriteTimeout(self.write_timeout_sec, self.write_timeout_usec);
        redirect_client.payload_max_length = self.payload_max_length;
        redirect_client.keep_alive = self.keep_alive;
        redirect_client.setFollowLocation(true); // Enable redirects to handle multi-step redirects
        redirect_client.path_encode = self.path_encode;
        redirect_client.decompress = self.decompress;
        // Copy network and socket settings
        redirect_client.addr_map = try self.addr_map.clone(self.a);
        // A Unix socket client reaches every host through its own socket, as curl's
        // --unix-socket does, unless the caller mapped that host elsewhere. The
        // Location's host is never taken as a socket path.
        if (self.address_family == mod.socket.k.AF_UNIX) {
            const target = addrMapFind(redirect_client.addr_map.items, redirect_client.host);
            if (target == null or target.?.len == 0) {
                const t = try addrMapTarget(self.a, self.addr_map.items, self.host);
                if (target == null) {
                    try redirect_client.addr_map.append(self.a, .{ .host = redirect_client.host, .addr = t });
                } else for (redirect_client.addr_map.items) |*e| {
                    if (std.mem.eql(u8, e.host, redirect_client.host)) e.addr = t;
                }
            }
        }
        redirect_client.address_family = self.address_family;
        redirect_client.tcp_nodelay = self.tcp_nodelay;
        redirect_client.ipv6_v6only = self.ipv6_v6only;
        if (self.proxy_host.len != 0 and self.proxy_port != -1) {
            redirect_client.setProxy(self.proxy_host, self.proxy_port);
            if (self.proxy_basic_auth_username.len != 0 or self.proxy_basic_auth_password.len != 0) {
                redirect_client.setProxyBasicAuth(self.proxy_basic_auth_username, self.proxy_basic_auth_password);
            }
        }
        return redirectWith(&redirect_client, req, res, path, location, err);
    }

    /// Ports `make_request_target` (httplib.cpp:12685 @1579b0254), a member of
    /// `ClientImpl`: what goes on the request line for `req`: its path, encoded
    /// and without the fragment, with `req.params` as the query when the path
    /// has none. No caller passes `req.params`, so the C's
    /// `append_query_params` arm is out of reach.
    fn makeRequestTarget(self: *const ClientImpl, req: *const Request) Oom![]u8 {
        return encodeRequestTarget(req.a, req.path, self.path_encode);
    }

    /// Ports `write_request` (httplib.cpp:12714 @1579b0254): the head -- a
    /// `Connection: close`, the default headers, a zero length for an empty
    /// write -- and, unless waiting on `100 Continue`, the body.
    /// `rejected_locally` says the request line or a header was refused
    /// before any byte reached the socket.
    fn writeRequest(self: *ClientImpl, strm: *mod.socket.SocketStream, req: *Request, close_connection: bool, err: *Error, skip_body: bool, rejected_locally: *bool) Oom!bool {
        rejected_locally.* = false;

        if (close_connection) {
            if (!req.hasHeader("Connection")) try req.setHeader("Connection", "close");
        }

        const ct_for_defaults: []const u8 = if (!req.hasHeader("Content-Type") and req.body.len != 0) "text/plain" else "";
        try self.prepareDefaultHeaders(req, ct_for_defaults);

        if (req.body.len == 0) {
            if (std.mem.eql(u8, req.method, "POST") or std.mem.eql(u8, req.method, "PUT") or std.mem.eql(u8, req.method, "PATCH")) {
                try req.setHeader("Content-Length", "0");
            }
        }

        try self.addCredentialHeaders(req);

        // Request line and headers
        {
            var bstrm: mod.socket.BufferStream = .{ .a = req.a };
            const path_with_query = try self.makeRequestTarget(req);

            // The query already came in through `req.path`; still populate
            // `req.params` for handlers/users who read them.
            const query_part = queryOf(req.path);
            if (query_part.len != 0) try mod.detail.parseQueryText(req.a, query_part, &req.params);

            // `write_request_line` (httplib.cpp:4432 @1579b0254): the method
            // must be a token, the target a request-target
            if (!mod.detail.isToken(req.method) or !mod.detail.isRequestTarget(path_with_query)) {
                err.* = .write;
                rejected_locally.* = true;
                return false;
            }
            _ = bstrm.write(try std.mem.concat(req.a, u8, &.{ req.method, " ", path_with_query, " HTTP/1.1\r\n" }));

            // `check_and_write_headers` (httplib.cpp:8830 @1579b0254)
            for (req.headers.entries.items) |h| {
                if (!mod.detail.isFieldValid(h.key, h.value)) {
                    err.* = .invalid_headers;
                    rejected_locally.* = true;
                    return false;
                }
            }
            if (try mod.message.writeHeaders(req.a, &bstrm, &req.headers) <= 0) {
                err.* = .write;
                return false;
            }

            if (!mod.message.writeData(strm, bstrm.buffer.items)) {
                err.* = .write;
                return false;
            }
        }

        // Body
        if (skip_body) return true;
        return self.writeRequestBody(strm, req, err);
    }

    /// Ports `write_request_body` (httplib.cpp:12838 @1579b0254).
    fn writeRequestBody(self: *ClientImpl, strm: *mod.socket.SocketStream, req: *Request, err: *Error) Oom!bool {
        _ = self;
        if (req.body.len == 0) return true; // no content provider here
        if (!mod.message.writeData(strm, req.body)) {
            err.* = .write;
            return false;
        }
        return true;
    }

    /// The `out` content receiver of `process_request`: a redirect's body is
    /// swallowed; otherwise the request's receiver, a false from which
    /// cancels; or, without one, the response's body.
    const Out = struct {
        cli: *ClientImpl,
        req: *Request,
        res: *Response,
        redirect: bool,
        err: *Error,

        pub fn receive(self: *Out, buf: []const u8) Oom!bool {
            if (self.req.content_receiver) |cr| {
                if (self.redirect) return true;
                const ret = cr.func(cr.ctx, buf);
                if (!ret) self.err.* = .canceled;
                return ret;
            }
            if (self.cli.payload_max_length > 0 and (self.res.body.items.len >= self.cli.payload_max_length or buf.len > self.cli.payload_max_length - self.res.body.items.len)) return false;
            try self.res.body.appendSlice(self.res.a, buf);
            return true;
        }
    };

    /// Ports `process_request` (httplib.cpp:13032 @1579b0254): the request written
    /// (with `Expect: 100-continue` past the threshold), the status line and
    /// headers read, the response handler told, the body read into the
    /// content receiver.
    fn processRequest(self: *ClientImpl, strm: *mod.socket.SocketStream, req: *Request, res: *Response, close_connection: bool, err: *Error) Oom!bool {
        // Auto-add Expect: 100-continue for large bodies
        if (expect_100_threshold > 0 and !req.hasHeader("Expect")) {
            if (req.body.len >= expect_100_threshold) try req.setHeader("Expect", "100-continue");
        }

        // Check for Expect: 100-continue
        var expect_100_continue = mod.detail.hasHeaderToken(&req.headers, "Expect", "100-continue");

        // Send request (skip body if using Expect: 100-continue)
        var rejected_locally = false;
        const write_request_success = try self.writeRequest(strm, req, close_connection, err, expect_100_continue, &rejected_locally);

        // A failed write normally still reads the response below, since the server
        // may have answered early (e.g. 413/414) and closed while the body was being
        // sent. A request rejected before any byte reached the socket gets no such
        // response, and waiting for one would block until the read timeout.
        if (rejected_locally) return false;

        // Handle Expect: 100-continue.
        var status_line_read = false;
        if (expect_100_continue and write_request_success) {
            if (expect_100_timeout_msecond > 0) {
                strm.read_timeout_sec = @divTrunc(expect_100_timeout_msecond, 1000);
                strm.read_timeout_usec = @mod(expect_100_timeout_msecond, 1000) * 1000;
                status_line_read = try self.readResponseLine(strm, res, false);
                strm.read_timeout_sec = self.read_timeout_sec;
                strm.read_timeout_usec = self.read_timeout_usec;
            }
            if (!status_line_read) {
                // No interim response within the timeout: send the body and handle the
                // response as usual.
                if (!try self.writeRequestBody(strm, req, err)) return false;
                expect_100_continue = false; // Switch to normal response handling
            }
        }

        // Receive response and headers
        // When using Expect: 100-continue, don't auto-skip `100 Continue` response
        if ((!status_line_read and !try self.readResponseLine(strm, res, !expect_100_continue)) or
            !try mod.message.readHeaders(res.a, strm, &res.headers))
        {
            if (write_request_success) err.* = .read;
            return false;
        }

        if (!write_request_success) return false;

        // Handle Expect: 100-continue response
        if (expect_100_continue) {
            if (res.status == 100) {
                // Server accepted, send the body
                if (!try self.writeRequestBody(strm, req, err)) return false;
                // Read the actual response
                res.headers = .{};
                res.body.clearRetainingCapacity();
                if (!try self.readResponseLine(strm, res, true) or !try mod.message.readHeaders(res.a, strm, &res.headers)) {
                    err.* = .read;
                    return false;
                }
            } else {
                // A final response came first, so the body this request declared was
                // never sent, and the server may still be waiting for it. The
                // connection cannot carry another request.
                self.socket_mutex.lock();
                defer self.socket_mutex.unlock();
                self.socket_should_be_closed_when_request_is_done = true;
            }
        }

        // Body
        if (res.status != 204 and !std.mem.eql(u8, req.method, "HEAD") and !std.mem.eql(u8, req.method, "CONNECT")) {
            // Reject ambiguous framing (RFC 9112 §6.3).
            if (res.status != 304) {
                if (hasConflictingContentLength(&res.headers)) {
                    err.* = .read;
                    return false;
                }
                if (mod.message.hasFaultyTransferEncoding(res)) {
                    self.socket_mutex.lock();
                    defer self.socket_mutex.unlock();
                    self.socket_should_be_closed_when_request_is_done = true;
                }
            }

            const is_redirect = self.follow_location and isRedirect(res);

            if (req.response_handler) |rh| {
                if (!is_redirect) {
                    if (!rh.func(rh.ctx, res)) {
                        err.* = .canceled;
                        return false;
                    }
                }
            }

            var out: Out = .{ .cli = self, .req = req, .res = res, .redirect = is_redirect, .err = err };

            if (res.status != 304) {
                var content_status: c_int = 0;
                const max_length = if (req.content_receiver != null) std.math.maxInt(usize) else self.payload_max_length;
                if (!try mod.message.readContent(strm, res, max_length, &content_status, &out, self.decompress)) {
                    if (err.* != .canceled) {
                        // Tell the caller apart from a plain read failure when the body was
                        // over the payload limit or could not be decoded because of its
                        // Content-Encoding.
                        err.* = switch (content_status) {
                            413 => .exceed_max_payload_size,
                            415 => .unsupported_content_encoding,
                            500 => .compression,
                            else => .read,
                        };
                    }
                    return false;
                }
            }
        }
        return true;
    }
};

/// `Error`, under the name the downloader uses.
pub const ErrorCode = Error;

/// Ports `to_string` (httplib.cpp:7185 @1579b0254), as a free function.
pub fn errorToString(e: Error) []const u8 {
    return e.toString();
}

/// Ports `Client` (httplib.h:3305 @1579b0254) for a plain-HTTP host: the
/// verbs over a `ClientImpl`. A failure to allocate is reported as
/// `Error.unknown`, where the C++ throws `std::bad_alloc`.
pub const Client = struct {
    impl: ClientImpl,

    /// `Client(host, port)`.
    pub fn init(a: std.mem.Allocator, host: []const u8, port: c_int) !Client {
        return .{ .impl = ClientImpl.init(a, try a.dupe(u8, host), port) };
    }

    pub fn deinit(self: *Client) void {
        self.impl.deinit();
    }

    pub fn setBasicAuth(self: *Client, username: []const u8, password: []const u8) void {
        self.impl.setBasicAuth(username, password);
    }

    pub fn setFollowLocation(self: *Client, on: bool) void {
        self.impl.setFollowLocation(on);
    }

    /// Ports `set_direct_hostname_addr_map` (httplib.cpp:14891 @1579b0254), a
    /// member of `Client`.
    pub fn setDirectHostnameAddrMap(self: *Client, host: []const u8, addr: []const u8) !void {
        try self.impl.setDirectHostnameAddrMap(host, addr);
    }

    pub fn setProxy(self: *Client, host: []const u8, port: c_int) void {
        self.impl.setProxy(host, port);
    }

    pub fn setProxyBasicAuth(self: *Client, username: []const u8, password: []const u8) void {
        self.impl.setProxyBasicAuth(username, password);
    }

    pub fn setDefaultHeaders(self: *Client, headers: mod.detail.Headers) void {
        self.impl.setDefaultHeaders(headers);
    }

    pub fn setConnectionTimeout(self: *Client, sec: i64, usec: i64) void {
        self.impl.setConnectionTimeout(sec, usec);
    }

    pub fn setReadTimeout(self: *Client, sec: i64, usec: i64) void {
        self.impl.setReadTimeout(sec, usec);
    }

    pub fn setWriteTimeout(self: *Client, sec: i64, usec: i64) void {
        self.impl.setWriteTimeout(sec, usec);
    }

    fn run(self: *Client, req: *const Request) Result {
        return self.impl.send(req) catch .{ .res = null, .err = .unknown };
    }

    /// Ports `ClientImpl`'s `Get` (httplib.cpp:13320 @1579b0254), with headers.
    pub fn get(self: *Client, a: std.mem.Allocator, path: []const u8, headers: *const mod.detail.Headers) Result {
        const req: Request = .{ .a = a, .method = "GET", .path = path, .headers = headers.clone(a) catch return .{ .res = null, .err = .unknown } };
        return self.run(&req);
    }

    /// Ports `ClientImpl`'s `Head` (httplib.cpp:13405 @1579b0254).
    pub fn head(self: *Client, a: std.mem.Allocator, path: []const u8) Result {
        const req: Request = .{ .a = a, .method = "HEAD", .path = path };
        return self.run(&req);
    }

    /// Ports `ClientImpl`'s `Get` (httplib.cpp:13356 @1579b0254), with a response handler
    /// and a content receiver.
    pub fn getStream(
        self: *Client,
        a: std.mem.Allocator,
        path: []const u8,
        headers: *const mod.detail.Headers,
        ctx: *anyopaque,
        on_response: ?*const fn (ctx: *anyopaque, r: *const Response) bool,
        on_data: *const fn (ctx: *anyopaque, data: []const u8) bool,
    ) Result {
        const Bind = struct {
            ctx: *anyopaque,
            on_response: ?*const fn (ctx: *anyopaque, r: *const Response) bool,
            on_data: *const fn (ctx: *anyopaque, data: []const u8) bool,
            fn rh(c: ?*anyopaque, r: *const Response) bool {
                const b: *@This() = @ptrCast(@alignCast(c.?));
                return b.on_response.?(b.ctx, r);
            }
            fn cr(c: ?*anyopaque, d: []const u8) bool {
                const b: *@This() = @ptrCast(@alignCast(c.?));
                return b.on_data(b.ctx, d);
            }
        };
        var bind: Bind = .{ .ctx = ctx, .on_response = on_response, .on_data = on_data };
        const req: Request = .{
            .a = a,
            .method = "GET",
            .path = path,
            .headers = headers.clone(a) catch return .{ .res = null, .err = .unknown },
            .response_handler = if (on_response != null) .{ .ctx = &bind, .func = Bind.rh } else null,
            .content_receiver = .{ .ctx = &bind, .func = Bind.cr },
        };
        return self.run(&req);
    }

    /// Ports `ClientImpl`'s `Post` (httplib.cpp:13434 @1579b0254), a body and its
    /// type, through `send_with_content_provider_and_receiver`
    /// (httplib.cpp:12982 @1579b0254).
    pub fn post(self: *Client, a: std.mem.Allocator, path: []const u8, body: []const u8, content_type: []const u8) Result {
        var req: Request = .{ .a = a, .method = "POST", .path = path, .body = body };
        if (content_type.len != 0) req.setHeader("Content-Type", content_type) catch return .{ .res = null, .err = .unknown };
        return self.run(&req);
    }

    /// Ports `ClientImpl`'s `Delete` (httplib.cpp:14060 @1579b0254), with no body.
    pub fn delete(self: *Client, a: std.mem.Allocator, path: []const u8) Result {
        const req: Request = .{ .a = a, .method = "DELETE", .path = path };
        return self.run(&req);
    }
};

/// Ports `detail`'s `redirect` (httplib.cpp:4802 @1579b0254): the request again at
/// `path`, without the original's query parameters, through `cli`; a 303
/// turns anything but `GET`/`HEAD` into a
/// bare `GET`. The content provider and length 0.60.0 also clears there
/// have no counterpart: a request here carries its body in `body`.
fn redirectWith(cli: *ClientImpl, req: *Request, res: *Response, path: []const u8, location: []const u8, err: *Error) Oom!bool {
    var new_req = try req.clone();
    new_req.path = path;
    new_req.params = .{};
    new_req.redirect_count -= 1;

    if (res.status == 303 and (!std.mem.eql(u8, req.method, "GET") and !std.mem.eql(u8, req.method, "HEAD"))) {
        new_req.method = "GET";
        new_req.body = "";
        new_req.headers = .{};
    }

    var new_res: Response = .{ .a = res.a };

    const ret = try cli.sendInto(&new_req, &new_res, err);
    if (ret) {
        req.* = new_req;
        res.* = new_res;
        if (res.location.len == 0) res.location = location;
    }
    return ret;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "encode_request_target and parse_url" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("/a%20b?x=1&y", try encodeRequestTarget(a, "/a b?x=1&y", true));
    var uc: UrlComponents = undefined;
    try std.testing.expect(try parseUrl(a, "HTTP://h:81/p?q#f", &uc));
    try std.testing.expectEqualStrings("http", uc.scheme);
    try std.testing.expectEqualStrings("h", uc.host);
    try std.testing.expectEqualStrings("81", uc.port);
    try std.testing.expectEqualStrings("/p", uc.path);
    try std.testing.expectEqualStrings("?q", uc.query);
    try std.testing.expect(!try parseUrl(a, "http://u@h/p", &uc));
    try std.testing.expect(!try parseUrl(a, "http://h\\evil/p", &uc));
    // a "://" after the path starts is no scheme separator
    try std.testing.expect(try parseUrl(a, "/x?u=http://h", &uc));
    try std.testing.expectEqualStrings("", uc.scheme);
    try std.testing.expectEqualStrings("/x", uc.path);
    try std.testing.expectEqualStrings("/a?x=1", try encodeRequestTarget(a, "/a?x=1#frag", true));
    try std.testing.expectEqualStrings("x=1", queryOf("/a?x=1#frag"));
    try std.testing.expectEqualStrings("", queryOf("/a#?x"));
}

test "parse_status_line reads what the regex read and no more" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var version: []const u8 = "";
    var reason: []const u8 = "";
    var status: c_int = 0;
    try std.testing.expect(try parseStatusLine(a, "HTTP/1.1 200 OK\r\n", &version, &status, &reason));
    try std.testing.expectEqual(@as(c_int, 200), status);
    try std.testing.expectEqualStrings("HTTP/1.1", version);
    try std.testing.expectEqualStrings("OK", reason);
    try std.testing.expect(try parseStatusLine(a, "HTTP/1.0 404\r\n", &version, &status, &reason));
    try std.testing.expectEqualStrings("", reason);
    try std.testing.expect(!try parseStatusLine(a, "HTTP/1.1 200 OK\n", &version, &status, &reason));
    try std.testing.expect(!try parseStatusLine(a, "HTTP/1.2 200 OK\r\n", &version, &status, &reason));
    try std.testing.expect(!try parseStatusLine(a, "HTTP/1.1 20 OK\r\n", &version, &status, &reason));
    try std.testing.expect(!try parseStatusLine(a, "HTTP/1.1 200 OK\r\nX", &version, &status, &reason));
}

test "remove_dot_segments answers as cpp-httplib 0.66.0" {
    // expected values printed by `detail::remove_dot_segments` from
    // llama.cpp/vendor/cpp-httplib/httplib.h
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "/a/b/../c", "/a/c" },
        .{ "/a/./b/.", "/a/b/" },
        .{ "/..", "/" },
        .{ "/a/..", "/" },
        .{ "/a/b/..", "/a/" },
        .{ "//x/../y", "//y" },
        .{ "/a/b/c/./../../g", "/a/g" },
        .{ "/.", "/" },
        .{ "/a//b/../", "/a//" },
        .{ "/a/.../b", "/a/.../b" },
    };
    for (cases) |cs| try std.testing.expectEqualStrings(cs[1], try removeDotSegments(a, cs[0]));
}

test "resolve_relative_location and parse_port answer as cpp-httplib 0.66.0" {
    // expected values printed by `detail::resolve_relative_location` and
    // `detail::parse_port` from llama.cpp/vendor/cpp-httplib/httplib.h
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][3][]const u8{
        .{ "../g", "/b/c/d;p?q", "/b/g" },
        .{ "g?y#s", "/b/c/d;p?q", "/b/c/g?y#s" },
        .{ "?y", "/b/c/d;p?q#f", "/b/c/d;p?y" },
        .{ "#s", "/a/b?x#y", "/a/b?x#s" },
        .{ "../../../../g", "/b/c/d", "/g" },
        .{ "g/..", "/b/c", "/b/" },
        .{ "a:b/c", "/x", "a:b/c" },
        .{ "a/b:c", "/x/y", "/x/a/b:c" },
        .{ "g", "noslash", "/g" },
        // 0.66.0: a result starting with "//" gets "/." in front (`on_this_host`)
        .{ "#s", "//a/b", "/.//a/b#s" },
        .{ "?y", "//x", "/.//x?y" },
        .{ "g", "//a/b", "/.//a/g" },
        .{ "//evil/x", "/a", "//evil/x" },
        .{ ".//g", "/", "/.//g" },
        .{ "..//g", "/a/b", "/.//g" },
        .{ "g//h", "/a", "/g//h" },
        .{ "x", "//", "/.//x" },
    };
    for (cases) |cs| try std.testing.expectEqualStrings(cs[2], try resolveRelativeLocation(a, cs[0], cs[1]));
    var port: c_int = -7;
    try std.testing.expect(!parsePort("8080x", &port));
    try std.testing.expect(!parsePort("+80", &port));
    try std.testing.expectEqual(@as(c_int, -7), port);
    try std.testing.expect(parsePort("65535", &port));
    try std.testing.expectEqual(@as(c_int, 65535), port);
    // 0.59.0: every control octet and DEL is escaped, CR and LF among them
    try std.testing.expectEqualStrings("/a%01b%7F%0D%0A%20%C3%A9%09", try encodePath(a, "/a\x01b\x7f\r\n \xc3\xa9\t"));
}

test "encode_uri_component and hosted_at answer as cpp-httplib 0.66.0" {
    // expected values printed by `httplib::encode_uri_component` and
    // `httplib::hosted_at` from llama.cpp/vendor/cpp-httplib/httplib.cpp
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("a%20b%2Fc%3Fd%3De%26f~g*'()!-_.%C3%A9%25", try mod.detail.encodeUriComponent(a, "a b/c?d=e&f~g*'()!-_.\xc3\xa9%"));
    var addrs: std.ArrayList([]const u8) = .empty;
    try mod.socket.hostedAt(a, "::ffff:127.0.0.1", &addrs);
    try std.testing.expectEqual(@as(usize, 1), addrs.items.len);
    try std.testing.expectEqualStrings("::ffff:127.0.0.1", addrs.items[0]);
    addrs.clearRetainingCapacity();
    try mod.socket.hostedAt(a, "fe80::1%lo", &addrs);
    try std.testing.expectEqualStrings("fe80::1%lo", addrs.items[0]);
    var ch: []const u8 = undefined;
    var ip: []const u8 = undefined;
    const map = [_]AddrMapEntry{ .{ .host = "h", .addr = "10.0.0.1" }, .{ .host = "n", .addr = "other" }, .{ .host = "e", .addr = "" } };
    try applyAddrMap(a, &map, "h", &ch, &ip);
    try std.testing.expectEqualStrings("h", ch);
    try std.testing.expectEqualStrings("10.0.0.1", ip);
    try applyAddrMap(a, &map, "n", &ch, &ip);
    try std.testing.expectEqualStrings("other", ch);
    try std.testing.expectEqualStrings("", ip);
    try std.testing.expectEqualStrings("e", try addrMapTarget(a, &map, "e"));
    try std.testing.expectEqualStrings("x", try addrMapTarget(a, &map, "x"));
}
