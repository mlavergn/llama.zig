//! cpp-httplib's sockets as the server half reaches them: the BSD calls,
//! readiness polling, `SocketStream` and `BufferStream`, the line reader,
//! the keep-alive loop, binding a listening socket and closing one.
//!
//! # Provenance
//!
//! Ports parts of `llama.cpp/vendor/cpp-httplib/httplib.cpp` (cpp-httplib
//! 0.69.0, vendored at v1.1.1, `1579b0254`): the POSIX arm of each `#if
//! _WIN32`, and the `_WIN32` arm of each call the client reaches. Each
//! declaration names what it ports and the line it began at.
//!
//! # The C library, called directly
//!
//! The BSD socket calls are declared here against libc with the C's types,
//! and their constants written out per OS, rather than taken from `std.c`:
//! the port has to make exactly the calls the C makes, in the C's order,
//! with the C's `errno` afterwards. Darwin and Linux are covered. On
//! Windows the client's calls go to Winsock (`ws2`, which std declares no
//! functions of); the server's -- accept, bind, listen, keep-alive -- stay
//! POSIX only, as llama-server's HTTP front is out of scope there.

const std = @import("std");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");

const is_darwin = builtin.os.tag.isDarwin();
const is_windows = builtin.os.tag == .windows;

/// `socket_t`: Winsock's `SOCKET`, a `UINT_PTR`, on Windows.
pub const Socket = if (is_windows) usize else c_int;
/// `INVALID_SOCKET`: `~0` on Windows.
pub const invalid_socket: Socket = if (is_windows) std.math.maxInt(usize) else -1;

/// The Winsock calls `httplib.h` makes on `_WIN32` (`<winsock2.h>`,
/// `<ws2tcpip.h>`), with the C's types; std's `ws2_32` declares none.
pub const ws2 = struct {
    /// `WSADATA` as `_WIN64` lays it out.
    pub const WSADATA = extern struct {
        wVersion: u16,
        wHighVersion: u16,
        iMaxSockets: u16,
        iMaxUdpDg: u16,
        lpVendorInfo: ?[*]u8,
        szDescription: [257]u8,
        szSystemStatus: [129]u8,
    };
    pub extern "ws2_32" fn WSAStartup(version: u16, data: *WSADATA) callconv(.winapi) c_int;
    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) c_int;
    pub extern "ws2_32" fn WSASocketW(af: c_int, kind: c_int, protocol: c_int, info: ?*anyopaque, group: u32, flags: u32) callconv(.winapi) Socket;
    pub extern "ws2_32" fn WSAPoll(fds: [*]PollFd, nfds: c_ulong, timeout: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn socket(af: c_int, kind: c_int, protocol: c_int) callconv(.winapi) Socket;
    pub extern "ws2_32" fn closesocket(s: Socket) callconv(.winapi) c_int;
    pub extern "ws2_32" fn shutdown(s: Socket, how: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn connect(s: Socket, name: *const anyopaque, namelen: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn recv(s: Socket, buf: [*]u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn send(s: Socket, buf: [*]const u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn setsockopt(s: Socket, level: c_int, optname: c_int, optval: [*]const u8, optlen: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn getsockopt(s: Socket, level: c_int, optname: c_int, optval: [*]u8, optlen: *c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn ioctlsocket(s: Socket, cmd: c_long, argp: *c_ulong) callconv(.winapi) c_int;
    pub extern "ws2_32" fn getaddrinfo(node: ?[*:0]const u8, service: ?[*:0]const u8, hints: *const Addrinfo, res: *?*Addrinfo) callconv(.winapi) c_int;
    pub extern "ws2_32" fn freeaddrinfo(ai: *Addrinfo) callconv(.winapi) void;
    pub extern "ws2_32" fn getnameinfo(sa: *const anyopaque, salen: c_int, host: [*]u8, hostlen: u32, serv: ?[*]u8, servlen: u32, flags: c_int) callconv(.winapi) c_int;
    pub extern "ws2_32" fn inet_pton(family: c_int, src: [*:0]const u8, dst: *anyopaque) callconv(.winapi) c_int;
};

/// `struct addrinfo`: Winsock's `ADDRINFOA` on Windows, where std has none.
pub const Addrinfo = if (is_windows) extern struct {
    flags: c_int,
    family: c_int,
    socktype: c_int,
    protocol: c_int,
    addrlen: usize,
    canonname: ?[*:0]u8,
    addr: ?*anyopaque,
    next: ?*Addrinfo,
} else std.c.addrinfo;

/// `struct pollfd`: Winsock's `WSAPOLLFD` on Windows.
pub const PollFd = if (is_windows) extern struct {
    fd: Socket,
    events: c_short,
    revents: c_short,
} else std.c.pollfd;

/// The `<sys/socket.h>`, `<netinet/*.h>`, `<poll.h>`, `<errno.h>` and
/// `<netdb.h>` constants the C passes, by OS.
pub const k = if (is_darwin) struct {
    pub const SOL_SOCKET: c_int = 0xffff;
    pub const SO_REUSEADDR: c_int = 0x4;
    pub const SO_REUSEPORT: c_int = 0x200;
    pub const SO_SNDTIMEO: c_int = 0x1005;
    pub const SO_RCVTIMEO: c_int = 0x1006;
    pub const IPPROTO_TCP: c_int = 6;
    pub const TCP_NODELAY: c_int = 1;
    pub const IPPROTO_IPV6: c_int = 41;
    pub const IPV6_V6ONLY: c_int = 27;
    pub const AF_UNSPEC: c_int = 0;
    pub const AF_UNIX: c_int = 1;
    pub const AF_INET: c_int = 2;
    pub const AF_INET6: c_int = 30;
    pub const SOCK_STREAM: c_int = 1;
    pub const SOCK_CLOEXEC: ?c_int = null;
    pub const POLLIN: c_short = 0x1;
    pub const POLLOUT: c_short = 0x4;
    pub const MSG_PEEK: c_int = 0x2;
    pub const SHUT_WR: c_int = 1;
    pub const SHUT_RDWR: c_int = 2;
    pub const EINTR: c_int = 4;
    pub const EBADF: c_int = 9;
    pub const ENOMEM: c_int = 12;
    pub const ENFILE: c_int = 23;
    pub const EMFILE: c_int = 24;
    pub const EAGAIN: c_int = 35;
    pub const EWOULDBLOCK: c_int = 35;
    pub const ECONNABORTED: c_int = 53;
    pub const ENOBUFS: c_int = 55;
    pub const NI_NUMERICHOST: c_int = 0x2;
    pub const AI_NUMERICHOST: c_int = 0x4;
    pub const NI_MAXHOST: usize = 1025;
    pub const F_SETFD: c_int = 2;
    pub const FD_CLOEXEC: c_int = 1;
    pub const SIGPIPE: c_int = 13;
    pub const sun_path_len: usize = 104;
} else if (is_windows) struct {
    // `<winsock2.h>`, `<ws2def.h>` and `<ws2ipdef.h>`; the `E*` values are
    // the UCRT's `<errno.h>`, which `handle_EINTR` reads there too.
    pub const SOL_SOCKET: c_int = 0xffff;
    pub const SO_REUSEADDR: c_int = 0x4;
    pub const SO_SNDTIMEO: c_int = 0x1005;
    pub const SO_RCVTIMEO: c_int = 0x1006;
    pub const SO_ERROR: c_int = 0x1007;
    pub const IPPROTO_TCP: c_int = 6;
    pub const TCP_NODELAY: c_int = 1;
    pub const IPPROTO_IPV6: c_int = 41;
    pub const IPV6_V6ONLY: c_int = 27;
    pub const AF_UNSPEC: c_int = 0;
    pub const AF_UNIX: c_int = 1;
    pub const AF_INET: c_int = 2;
    pub const AF_INET6: c_int = 23;
    pub const SOCK_STREAM: c_int = 1;
    pub const SOCK_CLOEXEC: ?c_int = null;
    /// `POLLRDNORM | POLLRDBAND`.
    pub const POLLIN: c_short = 0x300;
    /// `POLLWRNORM`.
    pub const POLLOUT: c_short = 0x10;
    pub const MSG_PEEK: c_int = 0x2;
    /// `SD_SEND` and `SD_BOTH`, which the C passes on `_WIN32`.
    pub const SHUT_WR: c_int = 1;
    pub const SHUT_RDWR: c_int = 2;
    pub const EINTR: c_int = 4;
    pub const EBADF: c_int = 9;
    pub const NI_NUMERICHOST: c_int = 0x2;
    pub const AI_NUMERICHOST: c_int = 0x4;
    pub const NI_MAXHOST: usize = 1025;
    pub const FIONBIO: c_long = @bitCast(@as(u32, 0x8004667e));
    pub const WSAEWOULDBLOCK: c_int = 10035;
    pub const WSA_FLAG_OVERLAPPED: u32 = 0x01;
    pub const WSA_FLAG_NO_HANDLE_INHERIT: u32 = 0x80;
} else struct {
    pub const SOL_SOCKET: c_int = 1;
    pub const SO_REUSEADDR: c_int = 2;
    pub const SO_REUSEPORT: c_int = 15;
    pub const SO_SNDTIMEO: c_int = 21;
    pub const SO_RCVTIMEO: c_int = 20;
    pub const IPPROTO_TCP: c_int = 6;
    pub const TCP_NODELAY: c_int = 1;
    pub const IPPROTO_IPV6: c_int = 41;
    pub const IPV6_V6ONLY: c_int = 26;
    pub const AF_UNSPEC: c_int = 0;
    pub const AF_UNIX: c_int = 1;
    pub const AF_INET: c_int = 2;
    pub const AF_INET6: c_int = 10;
    pub const SOCK_STREAM: c_int = 1;
    pub const SOCK_CLOEXEC: ?c_int = 0o2000000;
    pub const POLLIN: c_short = 0x1;
    pub const POLLOUT: c_short = 0x4;
    pub const MSG_PEEK: c_int = 0x2;
    pub const SHUT_WR: c_int = 1;
    pub const SHUT_RDWR: c_int = 2;
    pub const EINTR: c_int = 4;
    pub const EBADF: c_int = 9;
    pub const ENOMEM: c_int = 12;
    pub const ENFILE: c_int = 23;
    pub const EMFILE: c_int = 24;
    pub const EAGAIN: c_int = 11;
    pub const EWOULDBLOCK: c_int = 11;
    pub const ECONNABORTED: c_int = 103;
    pub const ENOBUFS: c_int = 105;
    pub const NI_NUMERICHOST: c_int = 1;
    pub const AI_NUMERICHOST: c_int = 4;
    pub const NI_MAXHOST: usize = 1025;
    pub const F_SETFD: c_int = 2;
    pub const FD_CLOEXEC: c_int = 1;
    pub const SIGPIPE: c_int = 13;
    pub const sun_path_len: usize = 108;
};

/// `struct sockaddr_storage`: 128 bytes; the family is a byte after the
/// length on Darwin and a `u16` on Linux and Windows.
const SockaddrStorage = extern struct {
    bytes: [128]u8 align(8) = @splat(0),

    fn family(self: *const SockaddrStorage) c_int {
        return if (is_darwin) self.bytes[1] else std.mem.readInt(u16, self.bytes[0..2], builtin.cpu.arch.endian());
    }

    /// `sin_port` and `sin6_port` both sit at offset 2, in network order.
    fn port(self: *const SockaddrStorage) c_int {
        return std.mem.readInt(u16, self.bytes[2..4], .big);
    }
};

/// The calling thread's `errno`.
pub fn errno() c_int {
    return std.c._errno().*;
}

/// `signal(SIGPIPE, SIG_IGN)`, as `Server`'s constructor does
/// (httplib.cpp:9410 @1579b0254).
pub fn ignoreSigpipe() void {
    _ = stdlib.libc.signal(k.SIGPIPE, 1); // SIG_IGN
}

/// Ports `WSInit` (httplib.cpp:5946 @1579b0254), the `_WIN32` static whose
/// constructor calls `WSAStartup`: Zig runs no static constructors, so the
/// process's first resolve or socket starts Winsock instead. The
/// destructor's `WSACleanup` at exit is not ported; the process's end
/// releases Winsock as it would. Nothing elsewhere.
fn wsInit() void {
    if (comptime !is_windows) return;
    ws_init_mutex.lock();
    defer ws_init_mutex.unlock();
    if (ws_init_done) return;
    ws_init_done = true;
    var data: ws2.WSADATA = undefined;
    _ = ws2.WSAStartup(0x0002, &data);
}

/// Guards `ws_init_done`.
var ws_init_mutex: stdlib.sync.Mutex = .{};
/// Whether `wsInit` has called `WSAStartup`.
var ws_init_done = false;

/// `getaddrinfo`, Winsock's on Windows.
fn getaddrinfo(node: ?[*:0]const u8, service: ?[*:0]const u8, hints: *const Addrinfo, res: *?*Addrinfo) c_int {
    if (comptime is_windows) return ws2.getaddrinfo(node, service, hints, res);
    return @backingInt(std.c.getaddrinfo(node, service, hints, res));
}

/// `freeaddrinfo`, Winsock's on Windows.
fn freeaddrinfo(ai: *Addrinfo) void {
    if (comptime is_windows) return ws2.freeaddrinfo(ai);
    std.c.freeaddrinfo(ai);
}

/// Ports `set_socket_opt_impl` (httplib.cpp:514 @1579b0254); the `_WIN32`
/// arm passes the value as `const char *`.
fn setSocketOptImpl(sock: Socket, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) bool {
    if (comptime is_windows) return ws2.setsockopt(sock, level, optname, @ptrCast(optval), @intCast(optlen)) == 0;
    return std.c.setsockopt(sock, level, @intCast(optname), optval, optlen) == 0;
}

/// Ports `set_socket_opt_time` (httplib.cpp:525 @1579b0254); the `_WIN32`
/// arm gives Winsock milliseconds in a `uint32_t`.
pub fn setSocketOptTime(sock: Socket, level: c_int, optname: c_int, sec: i64, usec: i64) bool {
    if (comptime is_windows) {
        const timeout: u32 = @truncate(@as(u64, @bitCast(sec * 1000 + @divTrunc(usec, 1000))));
        return setSocketOptImpl(sock, level, optname, &timeout, @sizeOf(u32));
    }
    const timeout: std.c.timeval = .{ .sec = @intCast(sec), .usec = @intCast(usec) };
    return setSocketOptImpl(sock, level, optname, &timeout, @sizeOf(std.c.timeval));
}

/// Ports `set_socket_opt` (httplib.cpp:7089 @1579b0254).
pub fn setSocketOpt(sock: Socket, level: c_int, optname: c_int, optval: c_int) bool {
    return setSocketOptImpl(sock, level, optname, &optval, @sizeOf(c_int));
}

/// Ports `close_socket` (httplib.cpp:1831 @1579b0254): `closesocket` on
/// `_WIN32`.
pub fn closeSocket(sock: Socket) c_int {
    if (comptime is_windows) return ws2.closesocket(sock);
    return std.c.close(sock);
}

/// Ports `shutdown_socket` (httplib.cpp:2164 @1579b0254): `SD_BOTH` on
/// `_WIN32`.
pub fn shutdownSocket(sock: Socket) c_int {
    if (comptime is_windows) return ws2.shutdown(sock, k.SHUT_RDWR);
    return std.c.shutdown(sock, k.SHUT_RDWR);
}

/// Ports `read_socket` (httplib.cpp:1866 @1579b0254), with `handle_EINTR`
/// (httplib.cpp:1839 @1579b0254): retried after a microsecond while
/// interrupted. The `_WIN32` arm passes the size as an `int`.
pub fn readSocket(sock: Socket, ptr: [*]u8, size: usize, flags: c_int) isize {
    while (true) {
        const res: isize = if (comptime is_windows) ws2.recv(sock, ptr, @intCast(size), flags) else std.c.recv(sock, ptr, size, flags);
        if (res < 0 and errno() == k.EINTR) {
            stdlib.clock.sleepUs(1);
            continue;
        }
        return res;
    }
}

/// Ports `send_socket` (httplib.cpp:1878 @1579b0254), under `handle_EINTR`.
/// The `_WIN32` arm passes the size as an `int`.
pub fn sendSocket(sock: Socket, ptr: [*]const u8, size: usize, flags: c_int) isize {
    while (true) {
        const res: isize = if (comptime is_windows) ws2.send(sock, ptr, @intCast(size), flags) else std.c.send(sock, ptr, size, @bitCast(flags));
        if (res < 0 and errno() == k.EINTR) {
            stdlib.clock.sleepUs(1);
            continue;
        }
        return res;
    }
}

/// Ports `poll_wrapper` (httplib.cpp:1891 @1579b0254): `WSAPoll` on
/// `_WIN32`.
pub fn pollWrapper(fds: []PollFd, timeout: c_int) c_int {
    if (comptime is_windows) return ws2.WSAPoll(fds.ptr, @intCast(fds.len), timeout);
    return std.c.poll(fds.ptr, @intCast(fds.len), timeout);
}

/// Ports `select_impl` (httplib.cpp:1899 @1579b0254): `poll` on one socket;
/// a negative `sec` waits forever.
fn selectImpl(sock: Socket, events: c_short, sec: i64, usec: i64) isize {
    var pfd: PollFd = .{ .fd = sock, .events = events, .revents = 0 };
    const timeout: c_int = if (sec < 0) -1 else @intCast(sec * 1000 + @divTrunc(usec, 1000));
    while (true) {
        const res = pollWrapper((&pfd)[0..1], timeout);
        if (res < 0 and errno() == k.EINTR) {
            stdlib.clock.sleepUs(1);
            continue;
        }
        return res;
    }
}

/// Ports `select_read` (httplib.cpp:1913 @1579b0254).
pub fn selectRead(sock: Socket, sec: i64, usec: i64) isize {
    return selectImpl(sock, k.POLLIN, sec, usec);
}

/// Ports `select_write` (httplib.cpp:1917 @1579b0254).
pub fn selectWrite(sock: Socket, sec: i64, usec: i64) isize {
    return selectImpl(sock, k.POLLOUT, sec, usec);
}

/// `std::function<bool()>`: `set_read_interrupt`'s callback.
pub const ReadInterrupt = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque) bool,
};

/// A `steady_clock` time point in microseconds; `never` is
/// `time_point::max()`.
pub const Deadline = i64;
pub const never: Deadline = std.math.maxInt(i64);

/// Ports `deadline_after` (httplib.cpp:1923 @1579b0254): the point `sec`
/// and `usec` from now, for `select_until`. A negative `sec`, or one past
/// what the clock reaches (libc++'s `steady_clock` counts nanoseconds in
/// 64 bits), never comes.
pub fn deadlineAfter(sec: i64, usec: i64) Deadline {
    const now_ns = stdlib.clock.steadyNs();
    if (sec < 0 or sec >= @divTrunc(std.math.maxInt(i64) - now_ns, 1_000_000_000)) return never;
    return @divTrunc(now_ns, 1000) + sec * 1_000_000 + usec;
}

/// Ports `select_until` (httplib.cpp:1940 @1579b0254): waits only for the
/// time left until `deadline`. With `interrupted`, it waits in slices and
/// gives up once `interrupted` returns true, as a local `shutdown` would
/// not wake the wait on Windows. The last slice is rounded up to a whole
/// millisecond, as `poll` takes milliseconds and would otherwise end
/// before the deadline.
pub fn selectUntil(sock: Socket, events: c_short, deadline: Deadline, interrupted: ?ReadInterrupt) isize {
    const it = interrupted orelse {
        if (deadline == never) return selectImpl(sock, events, -1, 0);
        const left = deadline - stdlib.clock.steadyUs();
        if (left <= 0) return 0;
        return selectImpl(sock, events, @divTrunc(left, 1000000), @rem(left, 1000000));
    };
    const slice: i64 = 100000;
    while (!it.func(it.ctx)) {
        const left = deadline -| stdlib.clock.steadyUs();
        const last = left < slice;
        // C++ integer division truncates toward zero.
        const wait_usec = if (last) @max(@divTrunc(left + 999, 1000) * 1000, 0) else slice;
        const ret = selectImpl(sock, events, 0, wait_usec);
        if (ret != 0 or last) return ret;
    }
    return 0;
}

/// Ports `select_interruptible` (httplib.cpp:1973 @1579b0254):
/// `select_impl`, but waits in slices and gives up once `interrupted`
/// returns true.
pub fn selectInterruptible(sock: Socket, events: c_short, sec: i64, usec: i64, interrupted: ?ReadInterrupt) isize {
    if (interrupted == null) return selectImpl(sock, events, sec, usec);
    return selectUntil(sock, events, deadlineAfter(sec, usec), interrupted);
}

/// Ports `select_read_interruptible` (httplib.cpp:1981 @1579b0254).
pub fn selectReadInterruptible(sock: Socket, sec: i64, usec: i64, interrupted: ?ReadInterrupt) isize {
    return selectInterruptible(sock, k.POLLIN, sec, usec, interrupted);
}

/// Ports `is_socket_alive` (httplib.cpp:2007 @1579b0254): nothing to read,
/// or a byte to peek at, means the peer is still there.
pub fn isSocketAlive(sock: Socket) bool {
    const val = selectRead(sock, 0, 0);
    if (val == 0) return true;
    if (val < 0 and errno() == k.EBADF) return false;
    var buf: [1]u8 = undefined;
    return readSocket(sock, &buf, 1, k.MSG_PEEK) > 0;
}

/// Ports `is_accept_resource_error` (httplib.cpp:2727 @1579b0254).
pub fn isAcceptResourceError() bool {
    const err = errno();
    return err == k.EMFILE or err == k.ENFILE or err == k.ENOBUFS or err == k.ENOMEM;
}

/// Ports `is_accept_transient_error` (httplib.cpp:2742 @1579b0254).
pub fn isAcceptTransientError() bool {
    const err = errno();
    return err == k.EINTR or err == k.EAGAIN or err == k.EWOULDBLOCK or err == k.ECONNABORTED;
}

/// Ports `accept_socket` (httplib.cpp:2754 @1579b0254), its POSIX arms:
/// `accept4` with `SOCK_CLOEXEC` where the target has it, else `accept`.
pub fn acceptSocket(sock: Socket) Socket {
    if (k.SOCK_CLOEXEC) |cloexec| return std.c.accept4(sock, null, null, @intCast(cloexec));
    return std.c.accept(sock, null, null);
}

/// Ports `drain_and_close_socket` (httplib.cpp:2178 @1579b0254) at its
/// default `wait_msec` of 100, the only one outside keep-alive parking:
/// half-close, read off what the peer still sends for up to 100 ms or 1 MiB,
/// then shut down and close, so the peer sees a FIN rather than a reset.
pub fn drainAndCloseSocket(sock: Socket) void {
    _ = if (comptime is_windows) ws2.shutdown(sock, k.SHUT_WR) else std.c.shutdown(sock, k.SHUT_WR);
    var buf: [mod.detail.recv_bufsiz]u8 = undefined;
    var total: usize = 0;
    const wait_msec = 100;
    const deadline = stdlib.clock.steadyUs() + wait_msec * 1000; // bound #1
    const usec_left = struct {
        fn f(d: i64) i64 {
            return @max(d - stdlib.clock.steadyUs(), 0);
        }
    }.f;
    while (true) {
        if (selectRead(sock, 0, usec_left(deadline)) <= 0) break;
        const n = readSocket(sock, &buf, buf.len, 0);
        if (n <= 0) break;
        total += @intCast(n);
        if (!(usec_left(deadline) > 0 and total < 1024 * 1024)) break; // bound #2
    }
    _ = shutdownSocket(sock);
    _ = closeSocket(sock);
}

/// Ports `get_ip_and_port` (httplib.cpp:3220 @1579b0254).
fn getIpAndPort(a: std.mem.Allocator, addr: *const SockaddrStorage, addr_len: u32, ip: *[]const u8, port: *c_int) error{OutOfMemory}!bool {
    const fam = addr.family();
    if (fam != k.AF_INET and fam != k.AF_INET6) return false;
    port.* = addr.port();
    var ipstr: [k.NI_MAXHOST]u8 = @splat(0);
    const res = if (comptime is_windows)
        ws2.getnameinfo(addr, @intCast(addr_len), &ipstr, ipstr.len, null, 0, k.NI_NUMERICHOST)
    else
        @backingInt(std.c.getnameinfo(@ptrCast(addr), addr_len, &ipstr, ipstr.len, null, 0, .{ .NUMERICHOST = true }));
    if (res != 0) return false;
    ip.* = try a.dupe(u8, std.mem.sliceTo(&ipstr, 0));
    return true;
}

/// Ports `is_ip_address` (httplib.cpp:6124 @1579b0254): an IPv4 or IPv6
/// literal, as `inet_pton` reads one.
pub fn isIpAddress(a: std.mem.Allocator, host: []const u8) error{OutOfMemory}!bool {
    const hz = try a.dupeSentinel(u8, host, 0);
    defer a.free(hz);
    var addr4: [4]u8 = undefined;
    var addr6: [16]u8 = undefined;
    if (comptime is_windows) return ws2.inet_pton(k.AF_INET, hz.ptr, &addr4) == 1 or ws2.inet_pton(k.AF_INET6, hz.ptr, &addr6) == 1;
    return stdlib.libc.inet_pton(k.AF_INET, hz.ptr, &addr4) == 1 or stdlib.libc.inet_pton(k.AF_INET6, hz.ptr, &addr6) == 1;
}

/// Ports `hosted_at` (httplib.cpp:7246 @1579b0254), the overload filling a
/// vector: every address `hostname` resolves to over `SOCK_STREAM`, as
/// `get_ip_and_port` spells it, appended to `addrs`. A failed lookup
/// appends nothing and, on Linux other than Android, calls `res_init` so
/// that a changed `resolv.conf` is read next time (glibc's `<resolv.h>`
/// renames it `__res_init`; musl's does not). `getaddrinfo_with_timeout`
/// with no timeout is `getaddrinfo`.
///
/// Parameters:
///   a: allocates `addrs`' strings, which the caller owns.
///   hostname: the name or literal to resolve.
///   addrs: appended to.
pub fn hostedAt(a: std.mem.Allocator, hostname: []const u8, addrs: *std.ArrayList([]const u8)) error{OutOfMemory}!void {
    wsInit();
    var hints: Addrinfo = std.mem.zeroes(Addrinfo);
    hints.family = k.AF_UNSPEC;
    hints.socktype = k.SOCK_STREAM;
    hints.protocol = 0;

    const hz = try a.dupeSentinel(u8, hostname, 0);
    defer a.free(hz);
    var result: ?*Addrinfo = null;
    if (getaddrinfo(hz.ptr, null, &hints, &result) != 0) {
        if (builtin.os.tag == .linux and !builtin.abi.isAndroid()) _ = if (builtin.abi.isGnu()) stdlib.libc.__res_init() else stdlib.libc.res_init();
        return;
    }
    defer if (result) |r| freeaddrinfo(r);

    var rp = result;
    while (rp) |ai| : (rp = ai.next) {
        const addr: *const SockaddrStorage = @ptrCast(@alignCast(ai.addr.?));
        var ip: []const u8 = "";
        var dummy: c_int = -1;
        if (try getIpAndPort(a, addr, @sizeOf(SockaddrStorage), &ip, &dummy)) {
            try addrs.append(a, ip);
        }
    }
}

/// Ports `get_local_ip_and_port` (httplib.cpp:3242 @1579b0254).
pub fn getLocalIpAndPort(a: std.mem.Allocator, sock: Socket, ip: *[]const u8, port: *c_int) error{OutOfMemory}!void {
    var addr: SockaddrStorage = .{};
    var len: u32 = @sizeOf(SockaddrStorage);
    if (std.c.getsockname(sock, @ptrCast(&addr), &len) == 0) _ = try getIpAndPort(a, &addr, len, ip, port);
}

/// Ports `get_remote_ip_and_port` (httplib.cpp:3251 @1579b0254). A Unix
/// socket's peer is left alone: Linux's `SO_PEERCRED` pid is not taken, and
/// Darwin defines no `SO_PEERPID`, so the C takes nothing there either.
pub fn getRemoteIpAndPort(a: std.mem.Allocator, sock: Socket, ip: *[]const u8, port: *c_int) error{OutOfMemory}!void {
    var addr: SockaddrStorage = .{};
    var len: u32 = @sizeOf(SockaddrStorage);
    if (std.c.getpeername(sock, @ptrCast(&addr), &len) == 0) {
        if (addr.family() == k.AF_UNIX) return;
        _ = try getIpAndPort(a, &addr, len, ip, port);
    }
}

/// `SocketOptions`: a callback run on each socket `create_socket` makes.
pub const SocketOptions = struct {
    ctx: ?*anyopaque = null,
    func: *const fn (ctx: ?*anyopaque, sock: Socket) void,

    pub fn call(self: SocketOptions, sock: Socket) void {
        self.func(self.ctx, sock);
    }
};

/// Ports `default_socket_options` (httplib.cpp:7079 @1579b0254).
pub fn defaultSocketOptions(_: ?*anyopaque, sock: Socket) void {
    _ = setSocketOpt(sock, k.SOL_SOCKET, k.SO_REUSEPORT, 1);
}

/// Ports `unescape_abstract_namespace_unix_domain` (httplib.cpp:2219
/// @1579b0254): a leading `@` names Linux's abstract namespace.
fn unescapeAbstractNamespaceUnixDomain(dst: []u8, s: []const u8) void {
    @memcpy(dst[0..s.len], s);
    if (s.len > 1 and s[0] == '@') dst[0] = 0;
}

/// What `create_socket` does with each candidate address: `bind` and
/// `listen` it, for the server.
pub const BindOrConnect = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque, sock: Socket, addr: ?*const anyopaque, addrlen: u32, quit: *bool) bool,
};

/// Ports `create_socket` (httplib.cpp:2561 @1579b0254): with an empty
/// `ip`, `host` goes to `getaddrinfo` with `address_family` and
/// `socket_flags`, or -- for `AF_UNIX` -- straight into a `sockaddr_un`; a
/// non-empty `ip` (a client's address map naming an IP literal) is
/// converted with `AI_NUMERICHOST` over `AF_UNSPEC` instead. No DNS timeout
/// is passed: `CPPHTTPLIB_USE_NON_BLOCKING_GETADDRINFO` is not defined, so
/// `getaddrinfo_with_timeout` is `getaddrinfo`. On `_WIN32` there is no
/// `AF_UNIX` arm (`CPPHTTPLIB_HAVE_AFUNIX_H` is not defined), and each
/// socket comes from `WSASocketW` without handle inheritance, or from
/// `socket` where that flag is refused.
///
/// Return: the bound socket, or `invalid_socket`.
pub fn createSocket(
    host: [:0]const u8,
    ip: [:0]const u8,
    port: c_int,
    address_family: c_int,
    socket_flags: c_int,
    tcp_nodelay: bool,
    ipv6_v6only: bool,
    socket_options: ?SocketOptions,
    bind_or_connect: BindOrConnect,
) Socket {
    wsInit();
    var hints: Addrinfo = std.mem.zeroes(Addrinfo);
    hints.socktype = k.SOCK_STREAM;
    hints.protocol = 0; // IPPROTO_IP
    var node: ?[*:0]const u8 = null;
    if (ip.len != 0) {
        node = ip.ptr;
        // Ask getaddrinfo to convert IP in c-string to address
        hints.family = k.AF_UNSPEC;
        hints.flags = @bitCast(@as(u32, @intCast(k.AI_NUMERICHOST)));
    } else {
        if (host.len != 0) node = host.ptr;
        hints.family = address_family;
        hints.flags = @bitCast(@as(u32, @bitCast(socket_flags)));
    }

    if (!is_windows and hints.family == k.AF_UNIX) {
        const addrlen = host.len;
        if (addrlen > k.sun_path_len) return invalid_socket;
        var sock = std.c.socket(@intCast(hints.family), @intCast(hints.socktype | (k.SOCK_CLOEXEC orelse 0)), @intCast(hints.protocol));
        if (sock != invalid_socket) {
            // sockaddr_un: Darwin leads with a length byte
            var addr: [2 + k.sun_path_len]u8 align(8) = @splat(0);
            if (is_darwin) {
                addr[1] = @intCast(k.AF_UNIX);
            } else {
                std.mem.writeInt(u16, addr[0..2], @intCast(k.AF_UNIX), builtin.cpu.arch.endian());
            }
            unescapeAbstractNamespaceUnixDomain(addr[2..], host);
            const len: u32 = @intCast(2 + addrlen);
            if (k.SOCK_CLOEXEC == null) _ = std.c.fcntl(sock, k.F_SETFD, k.FD_CLOEXEC);
            if (socket_options) |so| so.call(sock);
            var dummy = false;
            if (!bind_or_connect.func(bind_or_connect.ctx, sock, &addr, len, &dummy)) {
                _ = closeSocket(sock);
                sock = invalid_socket;
            }
        }
        return sock;
    }

    var service_buf: [16]u8 = @splat(0);
    const service_len = (std.fmt.bufPrint(service_buf[0..15], "{d}", .{port}) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    }).len;
    const service: [:0]const u8 = service_buf[0..service_len :0];

    var result: ?*Addrinfo = null;
    if (getaddrinfo(node, service.ptr, &hints, &result) != 0) return invalid_socket;
    defer if (result) |r| freeaddrinfo(r);

    var rp = result;
    while (rp) |ai| : (rp = ai.next) {
        const sock = if (comptime is_windows) win: {
            const s = ws2.WSASocketW(ai.family, ai.socktype, ai.protocol, null, 0, k.WSA_FLAG_NO_HANDLE_INHERIT | k.WSA_FLAG_OVERLAPPED);
            break :win if (s == invalid_socket) ws2.socket(ai.family, ai.socktype, ai.protocol) else s;
        } else std.c.socket(@intCast(ai.family), @intCast(ai.socktype | (k.SOCK_CLOEXEC orelse 0)), @intCast(ai.protocol));
        if (sock == invalid_socket) continue;
        if (!is_windows and k.SOCK_CLOEXEC == null) {
            if (std.c.fcntl(sock, k.F_SETFD, k.FD_CLOEXEC) == -1) {
                _ = closeSocket(sock);
                continue;
            }
        }
        if (tcp_nodelay) _ = setSocketOpt(sock, k.IPPROTO_TCP, k.TCP_NODELAY, 1);
        if (ai.family == k.AF_INET6) _ = setSocketOpt(sock, k.IPPROTO_IPV6, k.IPV6_V6ONLY, if (ipv6_v6only) 1 else 0);
        if (socket_options) |so| so.call(sock);
        var quit = false;
        if (bind_or_connect.func(bind_or_connect.ctx, sock, ai.addr, @intCast(ai.addrlen), &quit)) return sock;
        _ = closeSocket(sock);
        if (quit) break;
    }
    return invalid_socket;
}

/// `::bind` then `::listen`, as `create_server_socket`'s lambda does.
pub fn bindAndListen(sock: Socket, addr: ?*const anyopaque, addrlen: u32, backlog: c_uint) error{ Bind, Listen }!void {
    if (std.c.bind(sock, @ptrCast(@alignCast(addr)), addrlen) != 0) return error.Bind;
    if (std.c.listen(sock, backlog) != 0) return error.Listen;
}

/// The port a bound socket listens on, as `bind_internal` reads it.
///
/// Return: the port, or an error naming which step failed.
pub fn boundPort(sock: Socket) error{ GetSockName, UnsupportedAddressFamily }!c_int {
    var addr: SockaddrStorage = .{};
    var len: u32 = @sizeOf(SockaddrStorage);
    if (std.c.getsockname(sock, @ptrCast(&addr), &len) == -1) return error.GetSockName;
    const fam = addr.family();
    if (fam == k.AF_INET or fam == k.AF_INET6) return addr.port();
    return error.UnsupportedAddressFamily;
}

// -----------------------------------------------------------------------------
// Streams

/// What a `Stream` remembers of its last failure; only `get_error`'s
/// readers -- `BodyReader` -- look.
pub const StreamError = enum { success, timeout, connection_closed, read };

/// Ports `SocketStream` (httplib.cpp:8267 @1579b0254), the server's stream:
/// reads through a 4 KiB buffer of its own, writes straight to the socket
/// once it polls writable. The buffer is part of the stream here, where
/// 0.69.0 allocates it on the first read for keep-alive parking's sake
/// (`release_buffer`, which only parking calls, is not ported). One is made per request, so bytes buffered past
/// the end of one request are dropped with it, as the C drops them.
pub const SocketStream = struct {
    sock: Socket,
    read_timeout_sec: i64,
    read_timeout_usec: i64,
    write_timeout_sec: i64,
    write_timeout_usec: i64,
    read_buff: [read_buff_size]u8 = undefined,
    read_buff_off: usize = 0,
    read_buff_content_size: usize = 0,
    readable_hint: bool = false,
    err: StreamError = .success,
    /// `max_timeout_msec_`; `set_max_timeout` restarts `start_time_us`.
    max_timeout_msec: i64 = 0,
    start_time_us: i64 = 0,
    /// `read_interrupted_`.
    read_interrupted: ?ReadInterrupt = null,

    const read_buff_size: usize = 1024 * 4;

    /// Ports `is_readable` (httplib.cpp:8280 @1579b0254), a member of
    /// `SocketStream`: buffered bytes remain.
    pub fn isReadable(self: *const SocketStream) bool {
        return self.read_buff_off < self.read_buff_content_size;
    }

    /// Ports `wait_readable` (httplib.cpp:8284 @1579b0254), a member of
    /// `SocketStream`, under `calc_actual_timeout` (httplib.cpp:8251
    /// @1579b0254).
    fn waitReadable(self: *const SocketStream) bool {
        if (self.max_timeout_msec <= 0) {
            return selectReadInterruptible(self.sock, self.read_timeout_sec, self.read_timeout_usec, self.read_interrupted) > 0;
        }
        const duration_msec = @divTrunc(stdlib.clock.steadyUs() - self.start_time_us, 1000);
        const timeout_msec = self.read_timeout_sec * 1000 + @divTrunc(self.read_timeout_usec, 1000);
        var actual = @min(self.max_timeout_msec - duration_msec, timeout_msec);
        if (actual < 0) actual = 0;
        return selectReadInterruptible(self.sock, @divTrunc(actual, 1000), @rem(actual, 1000) * 1000, self.read_interrupted) > 0;
    }

    /// Ports `set_read_timeout` (httplib.cpp:8425 @1579b0254), a member of
    /// `SocketStream`.
    pub fn setReadTimeout(self: *SocketStream, sec: i64, usec: i64) void {
        self.read_timeout_sec = sec;
        self.read_timeout_usec = usec;
    }

    /// Ports `set_max_timeout` (httplib.cpp:8430 @1579b0254), a member of
    /// `SocketStream`: bounds the reads from now on to `msec` in total, on
    /// top of the timeout of each one. 0 lifts the bound.
    pub fn setMaxTimeout(self: *SocketStream, msec: i64) void {
        self.max_timeout_msec = msec;
        self.start_time_us = stdlib.clock.steadyUs();
    }

    /// Ports `set_read_interrupt` (httplib.cpp:8436 @1579b0254), a member
    /// of `SocketStream`.
    pub fn setReadInterrupt(self: *SocketStream, interrupted: ?ReadInterrupt) void {
        self.read_interrupted = interrupted;
    }

    /// Ports `wait_writable` (httplib.cpp:8299 @1579b0254), a member of
    /// `SocketStream`.
    pub fn waitWritable(self: *const SocketStream) bool {
        return selectWrite(self.sock, self.write_timeout_sec, self.write_timeout_usec) > 0;
    }

    /// Ports `ensure_readable` (httplib.cpp:8303 @1579b0254), a member of
    /// `SocketStream`: the keep-alive loop's readiness, once.
    fn ensureReadable(self: *SocketStream) bool {
        if (self.readable_hint) {
            self.readable_hint = false;
            return true;
        }
        return self.waitReadable();
    }

    /// Ports `buffered_data` (httplib.cpp:8311 @1579b0254), a member of
    /// `SocketStream`.
    pub fn bufferedData(self: *const SocketStream) []const u8 {
        return self.read_buff[self.read_buff_off..self.read_buff_content_size];
    }

    /// Ports `consume_buffered` (httplib.cpp:8321 @1579b0254), a member of
    /// `SocketStream`.
    pub fn consumeBuffered(self: *SocketStream, size: usize) void {
        self.read_buff_off += size;
    }

    /// Ports `is_peer_alive` (httplib.cpp:8326 @1579b0254), a member of
    /// `SocketStream`.
    pub fn isPeerAlive(self: *const SocketStream) bool {
        return isSocketAlive(self.sock);
    }

    /// Ports `read` (httplib.cpp:8330 @1579b0254), a member of
    /// `SocketStream`, its size clamped to `INT_MAX` on `_WIN32`: buffered bytes first; otherwise, for a small read, a
    /// 4 KiB `recv` into the buffer, and for a large one straight into
    /// `ptr`.
    ///
    /// Return: bytes read, 0 at end of stream, -1 on a timeout or error.
    pub fn read(self: *SocketStream, ptr: []u8) isize {
        const size = @min(ptr.len, @as(usize, if (comptime is_windows) std.math.maxInt(c_int) else std.math.maxInt(isize)));
        if (self.read_buff_off < self.read_buff_content_size) {
            const remaining_size = self.read_buff_content_size - self.read_buff_off;
            const n = @min(size, remaining_size);
            @memcpy(ptr[0..n], self.read_buff[self.read_buff_off..][0..n]);
            self.read_buff_off += n;
            return @intCast(n);
        }
        if (!self.ensureReadable()) {
            self.err = .timeout;
            return -1;
        }
        self.read_buff_off = 0;
        self.read_buff_content_size = 0;
        if (size < read_buff_size) {
            const n = readSocket(self.sock, &self.read_buff, read_buff_size, 0);
            if (n <= 0) {
                self.err = if (n == 0) .connection_closed else .read;
                return n;
            } else if (n <= @as(isize, @intCast(size))) {
                const un: usize = @intCast(n);
                @memcpy(ptr[0..un], self.read_buff[0..un]);
                return n;
            } else {
                @memcpy(ptr[0..size], self.read_buff[0..size]);
                self.read_buff_off = size;
                self.read_buff_content_size = @intCast(n);
                return @intCast(size);
            }
        } else {
            const n = readSocket(self.sock, ptr.ptr, size, 0);
            if (n <= 0) self.err = if (n == 0) .connection_closed else .read;
            return n;
        }
    }

    /// Ports `write` (httplib.cpp:8394 @1579b0254), a member of
    /// `SocketStream`: one `send` once the socket polls writable, clamped
    /// to `INT_MAX` on `_WIN32`, where Winsock's `send` takes an `int`.
    ///
    /// Return: bytes sent, or -1.
    pub fn write(self: *SocketStream, data: []const u8) isize {
        if (!self.waitWritable()) return -1;
        const size = if (comptime is_windows) @min(data.len, @as(usize, std.math.maxInt(c_int))) else data.len;
        return sendSocket(self.sock, data.ptr, size, 0);
    }
};

/// Ports `BufferStream` (httplib.h:4108 @1579b0254), the write side the
/// server stages a response's head in: `write` (httplib.cpp:8457
/// @1579b0254) appends, `get_buffer` (httplib.cpp:8472 @1579b0254) is
/// `buffer.items`.
pub const BufferStream = struct {
    a: std.mem.Allocator,
    buffer: std.ArrayList(u8) = .empty,
    oom: bool = false,

    pub fn write(self: *BufferStream, data: []const u8) isize {
        self.buffer.appendSlice(self.a, data) catch {
            self.oom = true;
            return -1;
        };
        return @intCast(data.len);
    }
};

/// Ports `stream_line_reader` (httplib.h:4247 @1579b0254) over a
/// `SocketStream`: one line at a time into a fixed buffer, spilling into a
/// growable one past it.
pub const LineReader = struct {
    strm: *SocketStream,
    fixed: []u8,
    fixed_used: usize = 0,
    growable: std.ArrayList(u8) = .empty,
    a: std.mem.Allocator,

    pub fn init(a: std.mem.Allocator, strm: *SocketStream, fixed: []u8) LineReader {
        return .{ .strm = strm, .fixed = fixed, .a = a };
    }

    pub fn deinit(self: *LineReader) void {
        self.growable.deinit(self.a);
    }

    /// Ports `ptr` (httplib.cpp:1607 @1579b0254), a member of
    /// `stream_line_reader`, with `size` (httplib.cpp:1615 @1579b0254):
    /// the line read so far.
    pub fn line(self: *const LineReader) []const u8 {
        if (self.growable.items.len == 0) return self.fixed[0..self.fixed_used];
        return self.growable.items;
    }

    /// The line as the C's `ptr()` hands it to a `const char *` reader:
    /// up to its first NUL.
    pub fn cstr(self: *const LineReader) []const u8 {
        return std.mem.sliceTo(self.line(), 0);
    }

    /// Ports `end_with_crlf` (httplib.cpp:1623 @1579b0254), a member of
    /// `stream_line_reader`.
    pub fn endWithCrlf(self: *const LineReader) bool {
        const l = self.line();
        return l.len >= 2 and l[l.len - 2] == '\r' and l[l.len - 1] == '\n';
    }

    /// Ports `append` (httplib.cpp:1710 @1579b0254), a member of
    /// `stream_line_reader`.
    fn append(self: *LineReader, data: []const u8) error{OutOfMemory}!void {
        if (self.growable.items.len == 0 and self.fixed_used + data.len < self.fixed.len) {
            @memcpy(self.fixed[self.fixed_used..][0..data.len], data);
            self.fixed_used += data.len;
            self.fixed[self.fixed_used] = 0;
        } else {
            if (self.growable.items.len == 0) try self.growable.appendSlice(self.a, self.fixed[0..self.fixed_used]);
            try self.growable.appendSlice(self.a, data);
        }
    }

    /// Ports `getline` (httplib.cpp:1628 @1579b0254), a member of
    /// `stream_line_reader`: through the first CRLF, scanning what the
    /// stream has buffered in one pass and reading a byte at a time
    /// otherwise. A bare LF does not end a line.
    ///
    /// Return: false at end of stream before any byte, on an error, or past
    /// `CPPHTTPLIB_MAX_LINE_LENGTH`.
    pub fn getline(self: *LineReader) error{OutOfMemory}!bool {
        self.fixed_used = 0;
        self.growable.clearRetainingCapacity();
        var prev_byte: u8 = 0;
        var i: usize = 0;
        while (true) : (i += 1) {
            const buffered = self.strm.bufferedData();
            if (buffered.len != 0) {
                var take = buffered.len;
                var terminated = false;
                var at: usize = 0;
                while (at < buffered.len) {
                    const pos = std.mem.findScalarPos(u8, buffered, at, '\n') orelse break;
                    if ((if (pos > 0) buffered[pos - 1] else prev_byte) == '\r') {
                        take = pos + 1;
                        terminated = true;
                        break;
                    }
                    at = pos + 1;
                }
                if (self.line().len + take > mod.detail.max_line_length) return false;
                prev_byte = buffered[take - 1];
                try self.append(buffered[0..take]);
                self.strm.consumeBuffered(take);
                i += take;
                if (terminated) return true;
                continue;
            }
            if (self.line().len >= mod.detail.max_line_length) return false;
            var byte: [1]u8 = undefined;
            const n = self.strm.read(&byte);
            if (n < 0) return false;
            if (n == 0) {
                if (i == 0) return false;
                break;
            }
            try self.append(&byte);
            if (prev_byte == '\r' and byte[0] == '\n') break;
            prev_byte = byte[0];
        }
        return true;
    }
};

/// Ports `keep_alive` (httplib.cpp:2075 @1579b0254): waits, polling every
/// 10 ms, for the next request's first byte, until the server socket
/// closes or `keep_alive_timeout_sec` passes.
pub fn keepAlive(svr_sock: *const std.atomic.Value(Socket), sock: Socket, keep_alive_timeout_sec: i64) bool {
    const interval_usec = mod.detail.keepalive_timeout_check_interval_usecond;
    if (selectRead(sock, 0, interval_usec) > 0) return true;
    const start = stdlib.clock.steadyUs() - interval_usec;
    const timeout = keep_alive_timeout_sec * 1000000;
    while (true) {
        if (svr_sock.load(.seq_cst) == invalid_socket) break;
        const val = selectRead(sock, 0, interval_usec);
        if (val < 0) {
            break;
        } else if (val == 0) {
            if (stdlib.clock.steadyUs() - start > timeout) break;
        } else {
            return true;
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "deadline_after never comes for a negative or out-of-range sec" {
    try std.testing.expectEqual(never, deadlineAfter(-1, 0));
    try std.testing.expectEqual(never, deadlineAfter(std.math.maxInt(i64) / 1_000_000_000, 0));
    const before = stdlib.clock.steadyUs();
    const d = deadlineAfter(2, 500);
    try std.testing.expect(d >= before + 2_000_500 and d != never);
}
