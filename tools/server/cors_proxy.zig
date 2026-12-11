//! `--ui-mcp-proxy`: `/cors-proxy?url=...` forwards a request to another
//! server for the web UI, which a browser's CORS rules would otherwise
//! keep from reaching an MCP server.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/server/server-cors-proxy.h` (llama.cpp v1.1.1,
//! `1579b0254`) -- `proxy_header_to_lower`, `proxy_request` and
//! `proxy_make_handler` -- and `common_http_parse_url` from `llama.cpp/common/http.h`.
//! Each declaration names what it ports and the line it began at. The
//! forwarding itself is `proxy.zig`'s `server_http_proxy`.

const std = @import("std");
const common_chat = @import("common_chat");
const mod = @import("module.zig");
const tools_common = @import("tools_common");

/// Ports `common_http_url` (common/http.h:17 @1579b0254).
pub const HttpUrl = struct {
    scheme: []const u8 = "",
    user: []const u8 = "",
    password: []const u8 = "",
    host: []const u8 = "",
    port: c_int = 0,
    path: []const u8 = "",
};

/// `std::stoi`: `std::invalid_argument` for no digits, `std::out_of_range`
/// past an `int`.
fn stoi(a: std.mem.Allocator, s: []const u8) !c_int {
    const zs = try a.dupeSentinel(u8, s, 0);
    return tools_common.arg.stoi(zs) catch {
        const w = tools_common.arg.what();
        if (std.mem.eql(u8, w, "stoi: no conversion")) return common_chat.exception.throw(error.InvalidArgument, "{s}", .{w});
        return common_chat.exception.throw(error.RuntimeError, "{s}", .{w});
    };
}

/// Ports `common_http_parse_url` (common/http.h:31 @1579b0254): scheme, user and
/// password, host (an IPv6 literal unbracketed), port and path.
pub fn parseUrl(a: std.mem.Allocator, url: []const u8) !HttpUrl {
    var parts: HttpUrl = .{};
    const scheme_end = std.mem.find(u8, url, "://") orelse return common_chat.exception.throw(error.RuntimeError, "invalid URL: no scheme", .{});
    parts.scheme = url[0..scheme_end];

    if (!std.mem.eql(u8, parts.scheme, "http") and !std.mem.eql(u8, parts.scheme, "https")) {
        return common_chat.exception.throw(error.RuntimeError, "unsupported URL scheme: {s}", .{parts.scheme});
    }

    var rest = url[scheme_end + 3 ..];
    if (std.mem.findScalar(u8, rest, '@')) |at_pos| {
        const auth = rest[0..at_pos];
        if (std.mem.findScalar(u8, auth, ':')) |colon_pos| {
            parts.user = auth[0..colon_pos];
            parts.password = auth[colon_pos + 1 ..];
        } else {
            parts.user = auth;
        }
        rest = rest[at_pos + 1 ..];
    }

    if (std.mem.findScalar(u8, rest, '/')) |slash_pos| {
        parts.host = rest[0..slash_pos];
        parts.path = rest[slash_pos..];
    } else {
        parts.host = rest;
        parts.path = "/";
    }

    // split the authority into host and optional port, a bracketed IPv6 literal keeps its inner colons (RFC 3986)
    var port_str: []const u8 = "";
    if (parts.host.len != 0 and parts.host[0] == '[') {
        const close = std.mem.findScalar(u8, parts.host, ']') orelse
            return common_chat.exception.throw(error.RuntimeError, "invalid IPv6 URL authority: {s}", .{parts.host});
        const after = parts.host[close + 1 ..];
        if (after.len != 0 and after[0] == ':') port_str = after[1..];
        parts.host = parts.host[1..close];
    } else if (std.mem.findScalar(u8, parts.host, ':')) |colon_pos| {
        port_str = parts.host[colon_pos + 1 ..];
        parts.host = parts.host[0..colon_pos];
    }

    if (port_str.len != 0) {
        parts.port = try stoi(a, port_str);
    } else if (std.mem.eql(u8, parts.scheme, "http")) {
        parts.port = 80;
    } else {
        parts.port = 443;
    }
    return parts;
}

/// Ports `proxy_header_to_lower` (server-cors-proxy.h:16 @1579b0254).
fn proxyHeaderToLower(a: std.mem.Allocator, header: []const u8) ![]u8 {
    return std.ascii.allocLowerString(a, header);
}

/// Ports `proxy_request` (server-cors-proxy.h:23 @1579b0254): the `url`
/// parameter's target, and the request's `x-llama-server-proxy-header-*`
/// headers with that prefix removed, forwarded. The target must resolve to
/// public addresses (unless `allow_private_urls`,
/// `--ui-mcp-proxy-allow-private-urls`), the client connects to the checked
/// one, and a redirect comes back through the proxy so that each hop is
/// checked.
fn proxyRequest(req: *const mod.http.Req, method: []const u8, allow_private_urls: bool) !*mod.http.Res {
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const target_url = req.getParam("url", "");
    var parsed_url = try parseUrl(a, target_url);

    if (parsed_url.host.len == 0) return common_chat.exception.throw(error.RuntimeError, "invalid target URL: missing host", .{});
    if (parsed_url.path.len == 0) parsed_url.path = "/";
    if (parsed_url.password.len != 0) return common_chat.exception.throw(error.RuntimeError, "authentication in target URL is not supported", .{});
    if (!std.mem.eql(u8, parsed_url.scheme, "http") and !std.mem.eql(u8, parsed_url.scheme, "https")) {
        return common_chat.exception.throw(error.RuntimeError, "unsupported URL scheme in target URL: {s}", .{parsed_url.scheme});
    }

    {
        const m = try a.dupeSentinel(u8, method, 0);
        const sc = try a.dupeSentinel(u8, parsed_url.scheme, 0);
        const h = try a.dupeSentinel(u8, try mod.http.commonHttpFormatHost(a, parsed_url.host), 0);
        const p = try a.dupeSentinel(u8, parsed_url.path, 0);
        mod.common.srv(.inf, "proxy_request", "proxying %s request to %s://%s:%i%s\n", .{ m.ptr, sc.ptr, h.ptr, parsed_url.port, p.ptr });
    }

    var headers: mod.http.StringMap = .{};
    const proxy_header_prefix = "x-llama-server-proxy-header-";
    for (req.headers.entries.items) |e| {
        const lowered_key = try proxyHeaderToLower(a, e.key);
        if (!std.mem.startsWith(u8, lowered_key, proxy_header_prefix)) continue;
        const new_key = e.key[proxy_header_prefix.len..];
        if (new_key.len == 0) continue;
        try headers.put(a, new_key, e.value);
    }

    const resolved = try mod.oaicompat.serverResolvePublicAddr(a, parsed_url.host, allow_private_urls);
    const res = try mod.proxy.Proxy.create(
        method,
        parsed_url.scheme,
        parsed_url.host,
        parsed_url.port,
        parsed_url.path,
        &headers,
        req.body,
        &req.files,
        req.should_stop,
        600, // timeout_read (default to 10 minutes)
        600, // timeout_write (default to 10 minutes)
        resolved,
    );
    errdefer res.vtable.destroy(res);

    // route redirects back through the proxy, so each hop is checked
    if (res.status >= 300 and res.status < 400) {
        const ra = res.allocator();
        for (res.headers.entries.items) |*e| {
            if (std.ascii.eqlIgnoreCase(e.key, "location")) {
                const target = try mod.download.commonHttpResolveLocation(a, target_url, e.value);
                e.value = try std.mem.concat(ra, u8, &.{ "?url=", try mod.httplib.encodeUriComponent(a, target) });
            }
        }
    }

    return res;
}

/// What a handler of `proxy_make_handler` captures.
const HandlerConfig = struct {
    method: []const u8,
    allow_private_urls: bool,
};

/// The captures of every handler `makeHandler` gives: the C's lambda holds
/// its own copy, the two methods the server registers times the flag.
const handler_configs = [_]HandlerConfig{
    .{ .method = "GET", .allow_private_urls = false },
    .{ .method = "GET", .allow_private_urls = true },
    .{ .method = "POST", .allow_private_urls = false },
    .{ .method = "POST", .allow_private_urls = true },
};

/// Ports `proxy_make_handler` (server-cors-proxy.h:88 @1579b0254): a handler
/// that proxies requests with `method`.
///
/// Parameters:
/// - `method`: "GET" or "POST", the methods the server registers.
/// - `allow_private_urls`: targets may resolve to local and private
///   addresses.
///
/// Return: the handler, whose context is static.
pub fn makeHandler(method: []const u8, allow_private_urls: bool) mod.http.Handler {
    for (&handler_configs) |*cfg| {
        if (std.mem.eql(u8, cfg.method, method) and cfg.allow_private_urls == allow_private_urls) {
            return .{ .ctx = @constCast(cfg), .func = handle };
        }
    }
    // the C captures any method; the server registers only these
    std.process.abort();
}

fn handle(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
    const cfg: *const HandlerConfig = @ptrCast(@alignCast(ctx.?));
    return proxyRequest(req, cfg.method, cfg.allow_private_urls);
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "common_http_parse_url splits authority, port and path" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const u = try parseUrl(arena.allocator(), "http://u:p@[::1]:81/x?y");
    try std.testing.expectEqualStrings("::1", u.host);
    try std.testing.expectEqual(@as(c_int, 81), u.port);
    try std.testing.expectEqualStrings("/x?y", u.path);
    try std.testing.expectEqualStrings("p", u.password);
}
