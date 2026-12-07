//! A child process with its standard streams on pipes: what the server's
//! built-in tools, its MCP clients and router mode spawn.
//!
//! # Provenance
//!
//! Ports `common_subproc` from `llama.cpp/common/subproc.cpp` and
//! `llama.cpp/common/subproc.h`, and the POSIX arm of the parts of
//! `llama.cpp/vendor/sheredom/subprocess.h` it calls --
//! `subprocess_create_ex`, `subprocess_join`, `subprocess_destroy`,
//! `subprocess_terminate`, `subprocess_alive` and the pipe helpers -- at
//! llama.cpp v1.1.0 (`171527522`). Each declaration names what it ports
//! and the line it began at.
//!
//! # Which arm
//!
//! `LLAMA_SUBPROCESS` is defined wherever the reference builds (every
//! platform but iOS, `llama.cpp.zmake`'s `subprocess_defines`), so
//! `is_supported()` is true there and false on iOS, where `create` fails.
//! Windows takes `subprocess.h`'s `_WIN32` arm (`createExWindows`:
//! `CreatePipe`, `CreateProcessW` with the standard streams as the only
//! inherited handles), its child's streams `std.Io.File`s over the pipes'
//! `HANDLE`s where the C wraps them in `FILE *`s. That arm's named pipes
//! for `option_enable_async` are not ported: no caller passes the option,
//! and Windows refuses it.
//!
//! # Over std
//!
//! The child is spawned by `std.process.spawn`, not `posix_spawn`: std
//! forks and execs, with the pipes created here and handed to it, so a
//! spawn that fails closes them as `subprocess_create_ex` does. One
//! difference remains: when the program cannot be executed, std returns
//! the error without the child's pid, so that child is never reaped and
//! stays a zombie until the server exits (glibc's and Darwin's
//! `posix_spawn` leave none). The pid is then the C's: `kill(SIGKILL)` and
//! `waitpid`, through `std.posix`, so `terminate` can run on another thread
//! while one reads the child's output, as upstream's timeout does.
//!
//! A program name without a `/` is searched in PATH under
//! `option_search_user_path` (`posix_spawnp`, std's `.detect`) and taken as
//! a path otherwise (`posix_spawn`). PATH and an inherited environment
//! come from `env`.

const std = @import("std");
const mod = @import("module.zig");
const builtin = @import("builtin");

const EXIT_FAILURE: c_int = 1;

const is_windows = builtin.os.tag == .windows;

/// The Win32 calls `subprocess.h`'s `_WIN32` arm makes, with their
/// documented signatures; std's `kernel32` declares none of them. Its
/// constants are the C's own (`subprocess_create_ex`'s locals).
const win = struct {
    const HANDLE = std.os.windows.HANDLE;
    const BOOL = c_int;
    const DWORD = u32;

    const startf_use_std_handles: DWORD = 0x00000100;
    const handle_flag_inherit: DWORD = 0x00000001;
    const create_no_window: DWORD = 0x08000000;
    const create_unicode_environment: DWORD = 0x00000400;
    const extended_startup_info_present: DWORD = 0x00080000;
    const proc_thread_attribute_handle_list: usize = 0x00020002;
    const infinite: DWORD = 0xFFFFFFFF;
    const wait_object_0: DWORD = 0x00000000;

    const SECURITY_ATTRIBUTES = extern struct {
        nLength: DWORD,
        lpSecurityDescriptor: ?*anyopaque,
        bInheritHandle: BOOL,
    };
    const STARTUPINFOW = extern struct {
        cb: DWORD = 0,
        lpReserved: ?[*:0]u16 = null,
        lpDesktop: ?[*:0]u16 = null,
        lpTitle: ?[*:0]u16 = null,
        dwX: DWORD = 0,
        dwY: DWORD = 0,
        dwXSize: DWORD = 0,
        dwYSize: DWORD = 0,
        dwXCountChars: DWORD = 0,
        dwYCountChars: DWORD = 0,
        dwFillAttribute: DWORD = 0,
        dwFlags: DWORD = 0,
        wShowWindow: u16 = 0,
        cbReserved2: u16 = 0,
        lpReserved2: ?*u8 = null,
        hStdInput: ?HANDLE = null,
        hStdOutput: ?HANDLE = null,
        hStdError: ?HANDLE = null,
    };
    const STARTUPINFOEXW = extern struct {
        StartupInfo: STARTUPINFOW,
        lpAttributeList: ?*anyopaque,
    };
    const PROCESS_INFORMATION = extern struct {
        hProcess: ?HANDLE = null,
        hThread: ?HANDLE = null,
        dwProcessId: DWORD = 0,
        dwThreadId: DWORD = 0,
    };

    extern "kernel32" fn CreatePipe(rd: *?HANDLE, wr: *?HANDLE, attributes: ?*const SECURITY_ATTRIBUTES, size: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn SetHandleInformation(handle: HANDLE, mask: DWORD, flags: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(handle: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn InitializeProcThreadAttributeList(list: ?*anyopaque, count: DWORD, flags: DWORD, size: *usize) callconv(.winapi) BOOL;
    extern "kernel32" fn UpdateProcThreadAttribute(list: *anyopaque, flags: DWORD, attribute: usize, value: *anyopaque, size: usize, previous: ?*anyopaque, returned: ?*usize) callconv(.winapi) BOOL;
    extern "kernel32" fn DeleteProcThreadAttributeList(list: *anyopaque) callconv(.winapi) void;
    extern "kernel32" fn CreateProcessW(application: ?[*:0]const u16, command_line: ?[*:0]u16, process_attributes: ?*anyopaque, thread_attributes: ?*anyopaque, inherit: BOOL, flags: DWORD, environment: ?*anyopaque, cwd: ?[*:0]const u16, startup: *STARTUPINFOEXW, info: *PROCESS_INFORMATION) callconv(.winapi) BOOL;
    extern "kernel32" fn WaitForSingleObject(handle: HANDLE, ms: DWORD) callconv(.winapi) DWORD;
    extern "kernel32" fn GetExitCodeProcess(handle: HANDLE, code: *DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn TerminateProcess(handle: HANDLE, code: c_uint) callconv(.winapi) BOOL;
    extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;

    /// Closes a handle and clears it, as `subprocess_close_handle` does.
    fn closeHandle(handle: *?HANDLE) void {
        if (handle.*) |h| _ = CloseHandle(h);
        handle.* = null;
    }
};

/// The `Io` that spawns children: `init_single_threaded` (`Threaded.init`
/// would install SIGPIPE and SIGIO handlers) with the process environment,
/// where std reads PATH and what a child inherits, and an allocator, where
/// std builds the child's `argv` and environment before it forks.
var spawner_state: std.Io.Threaded = .init_single_threaded;
var spawner_ready: std.atomic.Value(bool) = .init(false);
var spawner_mutex: mod.sync.Mutex = .{};

fn spawner() std.Io {
    if (!spawner_ready.load(.acquire)) {
        spawner_mutex.lock();
        defer spawner_mutex.unlock();
        if (!spawner_ready.load(.acquire)) {
            const environ = mod.env.processEnviron();
            spawner_state.environ = .{ .process_environ = environ };
            spawner_state.environ_initialized = environ.block.isEmpty();
            spawner_state.allocator = std.heap.page_allocator;
            spawner_ready.store(true, .release);
        }
    }
    return spawner_state.io();
}

fn closeFd(fd: std.posix.fd_t) void {
    _ = std.posix.system.close(fd);
}

fn pipeFile(fd: std.Io.File.Handle) std.Io.File {
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

/// `fcntl(fd, F_SETFL, flags | O_NONBLOCK)`, for the server's polled
/// pipes; an error leaves the descriptor as it was, as the C's unchecked
/// call does. Nothing on Windows, whose `_WIN32` arms poll an anonymous
/// pipe with `PeekNamedPipe` or set it `PIPE_NOWAIT` themselves.
///
/// Parameters:
/// - `fd`: a pipe end, `std.Io.File.handle`.
pub fn setNonBlocking(fd: std.posix.fd_t) void {
    if (comptime is_windows) return;
    const fl = std.posix.system.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
    if (std.posix.errno(fl) != .SUCCESS) return;
    const nonblock: u32 = @bitCast(std.posix.O{ .NONBLOCK = true });
    _ = std.posix.system.fcntl(fd, std.posix.F.SETFL, @as(c_int, @intCast(fl)) | @as(c_int, @bitCast(nonblock)));
}

/// Ports `subprocess_option_e` (subprocess.h:75 @171527522).
pub const option_combined_stdout_stderr: c_int = 0x1;
pub const option_inherit_environment: c_int = 0x2;
pub const option_enable_async: c_int = 0x4;
pub const option_no_window: c_int = 0x8;
pub const option_search_user_path: c_int = 0x10;
pub const option_enable_async_no_wait: c_int = 0x20;

/// Ports `subprocess_error_e` (subprocess.h:101 @171527522).
const err_unknown: c_int = -1;
const err_invalid_options: c_int = -2;
const err_invalid_environment: c_int = -3;
const err_not_found: c_int = -4;
const err_permission_denied: c_int = -5;
const err_no_memory: c_int = -6;
const err_pipe: c_int = -7;
const err_spawn: c_int = -8;

/// Ports `subprocess_s` (subprocess.h:563 @171527522): the POSIX members,
/// or the `_WIN32` ones (`hEventOutput` and `hEventError` belong to the
/// unported async pipes).
const Process = struct {
    stdin_file: ?std.Io.File = null,
    stdout_file: ?std.Io.File = null,
    stderr_file: ?std.Io.File = null, // stdout_file's when combined
    child: if (is_windows) void else std.posix.pid_t = if (is_windows) {} else 0,
    return_status: c_int = 0,
    h_process: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    h_std_input: if (is_windows) ?win.HANDLE else void = if (is_windows) null else {},
    alive: c_int = 0,
    no_wait: c_int = 0,
};

/// Ports `subprocess_error_from_windows_error` (subprocess.h:587 @171527522).
fn errorFromWindowsError(err: win.DWORD) c_int {
    return switch (err) {
        2, 3, 15, 161, 267 => err_not_found, // file, path, drive, pathname, directory
        5 => err_permission_denied,
        4, 8, 14 => err_no_memory, // open files, memory, out of memory
        6 => err_pipe, // invalid handle
        else => err_unknown,
    };
}

/// `subprocess_error_from_windows_error`, with `fallback` for an error of
/// no class of its own, as each step of the `_WIN32` arm falls back.
fn windowsError(fallback: c_int) c_int {
    const result = errorFromWindowsError(win.GetLastError());
    return if (result == err_unknown) fallback else result;
}

/// Ports the command-line building in the `_WIN32` arm of `subprocess_create_ex`
/// (subprocess.h:826 @171527522): the arguments joined by spaces, one with
/// a space, tab or vertical tab -- or an empty one -- quoted, a quote
/// escaped after doubling the backslashes before it, and the backslashes
/// before a closing quote doubled.
///
/// Parameters:
/// - `a`: owns the result.
/// - `argv`: the command line.
///
/// Return: the combined line; propagates allocation failure.
fn windowsCommandLine(a: std.mem.Allocator, argv: []const []const u8) std.mem.Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (argv, 0..) |arg, i| {
        if (i != 0) try out.append(a, ' ');
        const need_quoting = std.mem.findAny(u8, arg, "\t\x0b ") != null or arg.len == 0;
        if (need_quoting) try out.append(a, '"');
        var j: usize = 0;
        while (j < arg.len) {
            var bs_run: usize = 0;
            while (j < arg.len and arg[j] == '\\') : (j += 1) bs_run += 1;
            if (j < arg.len and arg[j] == '"') {
                // 2n + 1 slashes preserve n slashes and escape the quote.
                bs_run = bs_run * 2 + 1;
            } else if (j == arg.len and need_quoting) {
                // 2n slashes preserve n slashes before the closing quote.
                bs_run *= 2;
            }
            try out.appendNTimes(a, '\\', bs_run);
            if (j < arg.len) {
                try out.append(a, arg[j]);
                j += 1;
            }
        }
        if (need_quoting) try out.append(a, '"');
    }
    return out.toOwnedSlice(a);
}

/// Ports `subprocess_create_ex` (subprocess.h:826 @171527522), its `_WIN32`
/// arm: three anonymous pipes whose ends the child gets, made the only
/// handles it inherits, and `CreateProcessW` over the quoted command line.
/// UTF-8 is converted by std where the C calls `MultiByteToWideChar` with
/// `MB_ERR_INVALID_CHARS`: invalid input fails either way, as
/// `subprocess_error_spawn`.
///
/// Parameters:
/// - `argv`: the command line; `argv[0]` is the program.
/// - `environment`: `KEY=VALUE` strings replacing the child's, or null.
/// - `process_cwd`: the child's working directory, or null for ours.
///
/// Return: 0, or a `subprocess_error_e`.
fn createExWindows(argv: []const []const u8, options: c_int, environment: ?[]const []const u8, process_cwd: ?[]const u8, out: *Process) c_int {
    const async_no_wait = option_enable_async_no_wait == (options & option_enable_async_no_wait);
    if (async_no_wait and option_enable_async != (options & option_enable_async)) return err_invalid_options;
    // `subprocess_create_named_pipe_helper`'s overlapped pipes are not ported.
    if (option_enable_async == (options & option_enable_async)) return err_invalid_options;

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var flags: win.DWORD = 0;
    if (option_no_window == (options & option_no_window)) flags |= win.create_no_window;

    out.* = .{};

    var used_environment: ?[*]u16 = null;
    if (option_inherit_environment != (options & option_inherit_environment)) {
        flags |= win.create_unicode_environment;
        // Each string NUL-terminated, then one more NUL; none at all is the two.
        var block: std.ArrayList(u16) = .empty;
        if (environment) |env| {
            for (env) |entry| {
                const wide = std.unicode.utf8ToUtf16LeAllocZ(a, entry) catch |err| return switch (err) {
                    error.OutOfMemory => err_no_memory,
                    else => err_spawn,
                };
                block.appendSlice(a, wide[0 .. wide.len + 1]) catch return err_no_memory;
            }
        } else block.append(a, 0) catch return err_no_memory;
        block.append(a, 0) catch return err_no_memory;
        used_environment = block.items.ptr;
    } else if (environment != null) {
        return err_invalid_environment;
    }

    var attributes: win.SECURITY_ATTRIBUTES = .{ .nLength = @sizeOf(win.SECURITY_ATTRIBUTES), .lpSecurityDescriptor = null, .bInheritHandle = 1 };
    var rd: ?win.HANDLE = null;
    var wr: ?win.HANDLE = null;
    var start_info: win.STARTUPINFOW = .{ .cb = @sizeOf(win.STARTUPINFOW), .dwFlags = win.startf_use_std_handles };
    var process_info: win.PROCESS_INFORMATION = .{};
    var attribute_list: ?*anyopaque = null;

    const result: c_int = body: {
        if (win.CreatePipe(&rd, &wr, &attributes, 0) == 0) break :body err_pipe;
        if (win.SetHandleInformation(wr.?, win.handle_flag_inherit, 0) == 0) break :body err_pipe;
        out.stdin_file = pipeFile(wr.?);
        wr = null;
        start_info.hStdInput = rd;
        rd = null;

        if (win.CreatePipe(&rd, &wr, &attributes, 0) == 0) break :body err_pipe;
        if (win.SetHandleInformation(rd.?, win.handle_flag_inherit, 0) == 0) break :body err_pipe;
        out.stdout_file = pipeFile(rd.?);
        rd = null;
        start_info.hStdOutput = wr;
        wr = null;

        if (option_combined_stdout_stderr == (options & option_combined_stdout_stderr)) {
            out.stderr_file = out.stdout_file;
            start_info.hStdError = start_info.hStdOutput;
        } else {
            if (win.CreatePipe(&rd, &wr, &attributes, 0) == 0) break :body err_pipe;
            if (win.SetHandleInformation(rd.?, win.handle_flag_inherit, 0) == 0) break :body err_pipe;
            out.stderr_file = pipeFile(rd.?);
            rd = null;
            start_info.hStdError = wr;
            wr = null;
        }

        const command_line = windowsCommandLine(a, argv) catch break :body err_no_memory;
        const command_line_wide = std.unicode.utf8ToUtf16LeAllocZ(a, command_line) catch |err| break :body switch (err) {
            error.OutOfMemory => err_no_memory,
            else => err_spawn,
        };
        const cwd_wide: ?[:0]u16 = if (process_cwd) |d| std.unicode.utf8ToUtf16LeAllocZ(a, d) catch |err| break :body switch (err) {
            error.OutOfMemory => err_no_memory,
            else => err_spawn,
        } else null;

        // Restrict inheritance to this subprocess's standard streams. Without a
        // handle list, concurrent subprocess_create calls can inherit each other's
        // temporarily-inheritable child pipe handles.
        var inherited: [3]win.HANDLE = undefined;
        var inherited_count: usize = 0;
        inherited[inherited_count] = start_info.hStdInput.?;
        inherited_count += 1;
        inherited[inherited_count] = start_info.hStdOutput.?;
        inherited_count += 1;
        if (start_info.hStdError != start_info.hStdOutput) {
            inherited[inherited_count] = start_info.hStdError.?;
            inherited_count += 1;
        }

        var attribute_list_size: usize = 0;
        _ = win.InitializeProcThreadAttributeList(null, 1, 0, &attribute_list_size);
        if (attribute_list_size == 0) break :body err_spawn;
        const list_bytes = a.alignedAlloc(u8, .of(usize), attribute_list_size) catch break :body err_no_memory;
        if (win.InitializeProcThreadAttributeList(list_bytes.ptr, 1, 0, &attribute_list_size) == 0) break :body err_spawn;
        attribute_list = list_bytes.ptr;
        if (win.UpdateProcThreadAttribute(list_bytes.ptr, 0, win.proc_thread_attribute_handle_list, &inherited, inherited_count * @sizeOf(win.HANDLE), null, null) == 0) break :body err_spawn;

        var start_info_ex: win.STARTUPINFOEXW = .{ .StartupInfo = start_info, .lpAttributeList = list_bytes.ptr };
        start_info_ex.StartupInfo.cb = @sizeOf(win.STARTUPINFOEXW);
        flags |= win.extended_startup_info_present;

        if (win.CreateProcessW(null, command_line_wide.ptr, null, null, 1, flags, used_environment, if (cwd_wide) |d| d.ptr else null, &start_info_ex, &process_info) == 0) {
            break :body windowsError(err_spawn);
        }
        win.DeleteProcThreadAttributeList(list_bytes.ptr);
        attribute_list = null;

        out.h_process = process_info.hProcess;
        process_info.hProcess = null;
        out.h_std_input = start_info.hStdInput;
        start_info.hStdInput = null;

        // We don't need the handle of the primary thread in the called process.
        win.closeHandle(&process_info.hThread);

        if (start_info.hStdOutput != null) {
            if (start_info.hStdError != start_info.hStdOutput) win.closeHandle(&start_info.hStdError);
            win.closeHandle(&start_info.hStdOutput);
            start_info.hStdError = null;
        }

        out.alive = 1;
        out.no_wait = @intFromBool(async_no_wait);
        break :body 0;
    };
    if (result == 0) return 0;

    // cleanup:
    if (attribute_list) |list| win.DeleteProcThreadAttributeList(list);
    const io = spawner();
    if (out.stdin_file) |f| f.close(io);
    out.stdin_file = null;
    if (out.stdout_file) |f| {
        f.close(io);
        if (out.stderr_file) |e| {
            if (e.handle != f.handle) e.close(io);
        }
    }
    out.stdout_file = null;
    out.stderr_file = null;
    win.closeHandle(&rd);
    win.closeHandle(&wr);
    win.closeHandle(&start_info.hStdInput);
    if (start_info.hStdOutput == start_info.hStdError) {
        win.closeHandle(&start_info.hStdOutput);
        start_info.hStdError = null;
    } else {
        win.closeHandle(&start_info.hStdOutput);
        win.closeHandle(&start_info.hStdError);
    }
    win.closeHandle(&process_info.hThread);
    win.closeHandle(&process_info.hProcess);
    return result;
}

/// Ports `subprocess_error_from_errno` (subprocess.h:622 @171527522), over
/// std's errors for the same `errno`s; `subprocess_error_spawn` for one
/// with no class of its own, as each spawn step of `subprocess_create_ex`
/// does.
fn spawnError(err: anyerror) c_int {
    return switch (err) {
        error.FileNotFound, error.NotDir => err_not_found,
        error.AccessDenied, error.PermissionDenied => err_permission_denied,
        error.ProcessFdQuotaExceeded, error.SystemFdQuotaExceeded, error.SystemResources, error.OutOfMemory => err_no_memory,
        else => err_spawn,
    };
}

/// Ports `subprocess_fds_above_std` (subprocess.h:732 @171527522): moves a
/// pipe end off 0, 1 or 2, keeping it close-on-exec, so the child's
/// `dup2` onto its standard streams never meets it there.
fn fdsAboveStd(fds: *[2]std.posix.fd_t) error{Pipe}!void {
    for (0..2) |index| {
        if (fds[index] > 2) continue;
        const moved = std.posix.system.fcntl(fds[index], std.posix.F.DUPFD_CLOEXEC, @as(c_int, 3));
        if (std.posix.errno(moved) != .SUCCESS) {
            closeFd(fds[0]);
            closeFd(fds[1]);
            fds.* = .{ -1, -1 };
            return error.Pipe;
        }
        closeFd(fds[index]);
        fds[index] = @intCast(moved);
    }
}

/// Ports `subprocess_pipe_cloexec` (subprocess.h:774 @171527522): a pipe
/// whose ends later children do not inherit.
fn pipeCloexec() error{Pipe}![2]std.posix.fd_t {
    var fds = std.Io.Threaded.pipe2(.{ .CLOEXEC = true }) catch return error.Pipe;
    try fdsAboveStd(&fds);
    return fds;
}

/// Ports `subprocess_create_ex` (subprocess.h:826 @171527522), its POSIX
/// arm, over `std.process.spawn`.
///
/// Parameters:
/// - `argv`: the command line; `argv[0]` is the program.
/// - `environment`: replaces the child's, or null.
/// - `process_cwd`: the child's working directory, or null for ours.
///
/// Return: 0, or a `subprocess_error_e`.
fn createEx(argv: []const []const u8, options: c_int, environment: ?*const std.process.Environ.Map, process_cwd: ?[]const u8, out: *Process) c_int {
    var stdinfd: [2]std.posix.fd_t = .{ -1, -1 };
    var stdoutfd: [2]std.posix.fd_t = .{ -1, -1 };
    var stderrfd: [2]std.posix.fd_t = .{ -1, -1 };
    var result: c_int = 0;

    const async_no_wait = option_enable_async_no_wait == (options & option_enable_async_no_wait);
    if (async_no_wait and option_enable_async != (options & option_enable_async)) return err_invalid_options;
    const inherit = option_inherit_environment == (options & option_inherit_environment);
    if (inherit and environment != null) return err_invalid_environment;
    const combined = option_combined_stdout_stderr == (options & option_combined_stdout_stderr);

    out.* = .{};

    body: {
        stdinfd = pipeCloexec() catch {
            result = err_pipe;
            break :body;
        };
        stdoutfd = pipeCloexec() catch {
            result = err_pipe;
            break :body;
        };
        if (!combined) {
            stderrfd = pipeCloexec() catch {
                result = err_pipe;
                break :body;
            };
        }

        // no environment and no inheritance: an empty one (null inherits the spawner's)
        const empty: std.process.Environ.Map = .init(std.mem.Allocator.failing);
        const used_environment: ?*const std.process.Environ.Map = if (environment) |e| e else if (inherit) null else &empty;

        const child = std.process.spawn(spawner(), .{
            .exe = if (option_search_user_path == (options & option_search_user_path)) .detect else .{ .path = .cwd() },
            .argv = argv,
            .cwd = if (process_cwd) |d| .{ .path = d } else .inherit,
            .environ_map = used_environment,
            // the child's ends; std `dup2`s them onto its 0, 1 and 2, and the
            // close-on-exec originals (and our ends) close at its exec
            .stdin = .{ .file = pipeFile(stdinfd[0]) },
            .stdout = .{ .file = pipeFile(stdoutfd[1]) },
            .stderr = .{ .file = pipeFile(if (combined) stdoutfd[1] else stderrfd[1]) },
            .create_no_window = option_no_window == (options & option_no_window),
        }) catch |err| {
            result = spawnError(err);
            break :body;
        };

        // Close the child's ends, store ours
        closeFd(stdinfd[0]);
        stdinfd[0] = -1;
        out.stdin_file = pipeFile(stdinfd[1]);
        stdinfd[1] = -1;
        closeFd(stdoutfd[1]);
        stdoutfd[1] = -1;
        out.stdout_file = pipeFile(stdoutfd[0]);
        stdoutfd[0] = -1;
        // Set non blocking if we are async and asked not to wait.
        if (async_no_wait) setNonBlocking(out.stdout_file.?.handle);
        if (combined) {
            out.stderr_file = out.stdout_file;
        } else {
            closeFd(stderrfd[1]);
            stderrfd[1] = -1;
            out.stderr_file = pipeFile(stderrfd[0]);
            stderrfd[0] = -1;
            if (async_no_wait) setNonBlocking(out.stderr_file.?.handle);
        }

        // Store the child's pid
        out.child = child.id.?;
        out.alive = 1;
        out.no_wait = @intFromBool(async_no_wait);
    }

    // cleanup:
    for ([_]std.posix.fd_t{ stdinfd[0], stdinfd[1], stdoutfd[0], stdoutfd[1], stderrfd[0], stderrfd[1] }) |fd| {
        if (fd != -1) closeFd(fd);
    }
    return result;
}

/// `WIFEXITED` and `WEXITSTATUS`: `EXIT_FAILURE` when a signal ended it.
fn exitStatus(status: c_int) c_int {
    const s: u32 = @bitCast(status);
    if (std.posix.W.IFEXITED(s)) return std.posix.W.EXITSTATUS(s);
    return EXIT_FAILURE;
}

/// `waitpid(pid, &status, flags)`, the C library's on Darwin and the
/// system call on Linux, as `std.posix.system` resolves it.
///
/// Return: the pid reaped, 0 when `WNOHANG` found it running, -1 on an
/// error (EINTR included, as the C's single call).
fn waitPid(pid: std.posix.pid_t, status: *c_int, flags: u32) std.posix.pid_t {
    const rc = std.posix.system.waitpid(pid, status, @intCast(flags));
    if (std.posix.errno(rc) != .SUCCESS) return -1;
    return @intCast(rc);
}

/// Ports `subprocess_join` (subprocess.h:1903 @171527522), its POSIX and
/// `_WIN32` arms.
fn processJoin(p: *Process, out_return_code: ?*c_int) c_int {
    if (comptime is_windows) {
        if (p.stdin_file) |f| {
            f.close(spawner());
            p.stdin_file = null;
        }
        win.closeHandle(&p.h_std_input);
        _ = win.WaitForSingleObject(p.h_process.?, win.infinite);
        if (out_return_code) |r| {
            var code: win.DWORD = 0;
            if (win.GetExitCodeProcess(p.h_process.?, &code) == 0) return -1;
            r.* = @bitCast(code);
        }
        p.alive = 0;
        return 0;
    }
    if (p.stdin_file) |f| {
        f.close(spawner());
        p.stdin_file = null;
    }
    if (p.child != 0) {
        var status: c_int = 0;
        if (p.child != waitPid(p.child, &status, 0)) return -1;
        p.child = 0;
        p.return_status = exitStatus(status);
        p.alive = 0;
    }
    if (out_return_code) |r| r.* = p.return_status;
    return 0;
}

/// Ports `subprocess_destroy` (subprocess.h:1963 @171527522).
fn processDestroy(p: *Process) void {
    const io = spawner();
    if (p.stdin_file) |f| {
        f.close(io);
        p.stdin_file = null;
    }
    if (p.stdout_file) |f| {
        f.close(io);
        if (p.stderr_file) |e| {
            if (e.handle != f.handle) e.close(io);
        }
        p.stdout_file = null;
        p.stderr_file = null;
    }
    if (comptime is_windows) {
        if (p.h_process != null) {
            win.closeHandle(&p.h_process);
            win.closeHandle(&p.h_std_input);
        }
    }
}

/// Ports `subprocess_alive` (subprocess.h:2140 @171527522): reaps the child
/// when it has exited.
fn processAlive(p: *Process) c_int {
    var is_alive = p.alive;
    if (is_alive == 0) return 0;
    if (comptime is_windows) {
        is_alive = @intFromBool(win.WaitForSingleObject(p.h_process.?, 0) != win.wait_object_0);
        if (is_alive == 0) p.alive = 0;
        return is_alive;
    }
    var status: c_int = 0;
    is_alive = @intFromBool(waitPid(p.child, &status, std.posix.W.NOHANG) == 0);
    // If the process was successfully waited on we need to cleanup now.
    if (is_alive == 0) {
        p.return_status = exitStatus(status);
        // Since we've already successfully waited on the process, we need to wipe
        // the child now.
        p.child = 0;
        if (processJoin(p, null) != 0) return -1;
    }
    if (is_alive == 0) p.alive = 0;
    return is_alive;
}

/// Ports `common_subproc` (subproc.h:22 @171527522): a RAII wrapper around
/// `subprocess_s`. Not copyable: hold it in place.
pub const Subproc = struct {
    proc: Process = .{},
    is_created: std.atomic.Value(bool) = .init(false),

    /// Ports `common_subproc`'s `is_supported` (subproc.cpp:3 @171527522): true
    /// where the reference defines `LLAMA_SUBPROCESS`.
    pub fn isSupported() bool {
        return comptime builtin.os.tag != .ios;
    }

    /// Ports `common_subproc`'s destructor (subproc.cpp:23 @171527522).
    pub fn deinit(self: *Subproc) void {
        if (self.is_created.load(.seq_cst)) {
            processDestroy(&self.proc);
            self.is_created.store(false, .seq_cst);
        }
    }

    /// Ports `common_subproc`'s `create` (subproc.cpp:30 @171527522): spawns a
    /// child; a non-empty `env` replaces its environment (do not combine
    /// with `option_inherit_environment`).
    ///
    /// Parameters:
    /// - `args`: the command line; `args[0]` is the program.
    /// - `options`: `option_*` bits.
    /// - `env`: `KEY=VALUE` strings, or empty.
    /// - `cwd`: the child's working directory, or null for ours.
    ///
    /// Return: whether the child was spawned.
    pub fn create(self: *Subproc, args: []const []const u8, options: c_int, env_vars: []const []const u8, cwd: ?[]const u8) bool {
        if (comptime !isSupported()) return false;
        if (comptime is_windows) {
            // The strings as given: the C hands them to `CreateProcessW` as they are.
            const result = createExWindows(args, options, if (env_vars.len == 0) null else env_vars, cwd, &self.proc);
            self.is_created.store(result == 0, .seq_cst);
            return result == 0;
        }
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var environment: std.process.Environ.Map = .init(arena.allocator());
        if (env_vars.len != 0) toEnvironMap(&environment, env_vars) catch return false;
        const result = createEx(args, options, if (env_vars.len == 0) null else &environment, cwd, &self.proc);
        self.is_created.store(result == 0, .seq_cst);
        return result == 0;
    }

    /// Ports `to_cstr_vec` (subproc.cpp:13 @171527522) for the environment:
    /// the `KEY=VALUE` strings as std's map. A name given twice keeps its
    /// first value, the one the child's `getenv` reads from the C's vector;
    /// an entry without `=`, which `getenv` never matches, is left out.
    fn toEnvironMap(m: *std.process.Environ.Map, v: []const []const u8) std.mem.Allocator.Error!void {
        for (v) |entry| {
            const eq = std.mem.findScalar(u8, entry, '=') orelse continue;
            if (eq == 0 or m.contains(entry[0..eq])) continue;
            try m.put(entry[0..eq], entry[eq + 1 ..]);
        }
    }

    /// Ports `common_subproc`'s `has_handle` (subproc.cpp:49 @171527522): a
    /// process handle on `_WIN32`, a pid elsewhere.
    fn hasHandle(self: *const Subproc) bool {
        if (!self.is_created.load(.seq_cst)) return false;
        if (comptime is_windows) return self.proc.h_process != null;
        return self.proc.child > 0;
    }

    /// Ports `common_subproc`'s `alive` (subproc.cpp:60 @171527522).
    pub fn alive(self: *Subproc) bool {
        if (comptime !isSupported()) return false;
        return self.is_created.load(.seq_cst) and processAlive(&self.proc) != 0;
    }

    /// Ports `common_subproc`'s `stdin_file` (subproc.cpp:64 @171527522).
    pub fn stdinFile(self: *Subproc) ?std.Io.File {
        return if (self.is_created.load(.seq_cst)) self.proc.stdin_file else null;
    }

    /// Ports `common_subproc`'s `stdout_file` (subproc.cpp:68 @171527522).
    pub fn stdoutFile(self: *Subproc) ?std.Io.File {
        return if (self.is_created.load(.seq_cst)) self.proc.stdout_file else null;
    }

    /// Ports `common_subproc`'s `stderr_file` (subproc.cpp:72 @171527522), over
    /// `subprocess_stderr` (subprocess.h:1895 @171527522): null when stderr
    /// is combined with stdout.
    pub fn stderrFile(self: *Subproc) ?std.Io.File {
        if (!self.is_created.load(.seq_cst)) return null;
        const err = self.proc.stderr_file orelse return null;
        if (self.proc.stdout_file) |out| {
            if (out.handle == err.handle) return null;
        }
        return err;
    }

    /// Ports `common_subproc`'s `close_stdin` (subproc.cpp:76 @171527522):
    /// EOF to the child while it runs.
    pub fn closeStdin(self: *Subproc) void {
        if (self.is_created.load(.seq_cst)) {
            if (self.proc.stdin_file) |f| {
                f.close(spawner());
                self.proc.stdin_file = null;
            }
        }
    }

    /// Ports `common_subproc`'s `terminate` (subproc.cpp:83 @171527522), over
    /// `subprocess_terminate` (subprocess.h:2002 @171527522): `SIGKILL`, or
    /// `TerminateProcess` with exit code 99 on `_WIN32`.
    pub fn terminate(self: *Subproc) void {
        if (comptime !isSupported()) return;
        if (!self.hasHandle()) return;
        if (comptime is_windows) {
            _ = win.TerminateProcess(self.proc.h_process.?, 99);
            return;
        }
        _ = std.posix.system.kill(self.proc.child, .KILL);
    }

    /// Ports `common_subproc`'s `join` (subproc.cpp:89 @171527522): waits for
    /// the child, releases it.
    ///
    /// Return: its exit code -- `EXIT_FAILURE` when a signal ended it, -1
    /// when nothing was created.
    pub fn join(self: *Subproc) c_int {
        var exit_code: c_int = -1;
        if (comptime !isSupported()) return exit_code;
        if (self.is_created.load(.seq_cst)) {
            _ = processJoin(&self.proc, &exit_code);
            processDestroy(&self.proc);
            self.is_created.store(false, .seq_cst);
        }
        return exit_code;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "a child's combined output, its exit code, and a working directory" {
    if (comptime is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(p.create(&.{ "sh", "-c", "pwd; echo err >&2; exit 3" }, option_combined_stdout_stderr | option_inherit_environment | option_search_user_path, &.{}, "/"));
    p.closeStdin();
    try std.testing.expect(p.stderrFile() == null);
    var buf: [64]u8 = undefined;
    var n: usize = 0;
    while (true) n += p.stdoutFile().?.readStreaming(std.testing.io, &.{buf[n..]}) catch break;
    try std.testing.expectEqualStrings("/\nerr\n", buf[0..n]);
    try std.testing.expectEqual(@as(c_int, 3), p.join());
}

test "a replaced environment, separate stderr, and stdin through to the child" {
    if (comptime is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    // without option_search_user_path the program is a path, never a name
    try std.testing.expect(!p.create(&.{ "sh", "-c", "true" }, 0, &.{"A=1"}, null));
    try std.testing.expect(p.create(&.{ "/bin/sh", "-c", "read x; echo \"$x $A $B\"; echo e >&2" }, 0, &.{ "A=first", "A=second", "B=2", "junk" }, null));
    try p.stdinFile().?.writeStreamingAll(std.testing.io, "in\n");
    p.closeStdin();
    var buf: [64]u8 = undefined;
    var n: usize = 0;
    while (true) n += p.stdoutFile().?.readStreaming(std.testing.io, &.{buf[n..]}) catch break;
    try std.testing.expectEqualStrings("in first 2\n", buf[0..n]);
    n = 0;
    while (true) n += p.stderrFile().?.readStreaming(std.testing.io, &.{buf[n..]}) catch break;
    try std.testing.expectEqualStrings("e\n", buf[0..n]);
    try std.testing.expectEqual(@as(c_int, 0), p.join());
}

test "a program that is not there fails to spawn" {
    if (comptime is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(!p.create(&.{"/nonexistent/program"}, option_inherit_environment, &.{}, null));
    try std.testing.expectEqual(@as(c_int, -1), p.join());
}

test "a killed child exits with EXIT_FAILURE and is no longer alive" {
    if (comptime is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(p.create(&.{ "sleep", "10" }, option_search_user_path, &.{"A=1"}, null));
    try std.testing.expect(p.alive());
    p.terminate();
    try std.testing.expectEqual(@as(c_int, 1), p.join());
    try std.testing.expect(!p.alive());
}

/// Reads a child's stream to its end.
fn readAll(file: std.Io.File, buf: []u8) []u8 {
    var n: usize = 0;
    while (n < buf.len) {
        const got = file.readStreaming(std.testing.io, &.{buf[n..]}) catch break;
        if (got == 0) break;
        n += got;
    }
    return buf[0..n];
}

test "Windows: a child's combined output, its exit code, and a working directory" {
    if (comptime !is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(p.create(&.{ "cmd.exe", "/c", "cd & echo err>&2 & exit 3" }, option_combined_stdout_stderr | option_inherit_environment | option_search_user_path | option_no_window, &.{}, "C:\\Windows"));
    p.closeStdin();
    try std.testing.expect(p.stderrFile() == null);
    var buf: [256]u8 = undefined;
    const said = readAll(p.stdoutFile().?, &buf);
    try std.testing.expect(std.mem.find(u8, said, "C:\\Windows") != null);
    try std.testing.expect(std.mem.find(u8, said, "err") != null);
    try std.testing.expectEqual(@as(c_int, 3), p.join());
}

test "Windows: a replaced environment, separate stderr, and stdin through to the child" {
    if (comptime !is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(p.create(&.{ "cmd.exe", "/c", "echo %A% & echo e>&2" }, option_no_window, &.{ "A=first value", "B=2" }, null));
    p.closeStdin();
    var buf: [256]u8 = undefined;
    try std.testing.expect(std.mem.find(u8, readAll(p.stdoutFile().?, &buf), "first value") != null);
    try std.testing.expect(std.mem.find(u8, readAll(p.stderrFile().?, &buf), "e") != null);
    try std.testing.expectEqual(@as(c_int, 0), p.join());

    var q: Subproc = .{};
    defer q.deinit();
    try std.testing.expect(q.create(&.{ "findstr.exe", "x" }, option_inherit_environment | option_no_window, &.{}, null));
    try q.stdinFile().?.writeStreamingAll(std.testing.io, "x1\r\nyy\r\nx2\r\n");
    q.closeStdin();
    const found = readAll(q.stdoutFile().?, &buf);
    try std.testing.expect(std.mem.find(u8, found, "x1") != null and std.mem.find(u8, found, "x2") != null);
    try std.testing.expect(std.mem.find(u8, found, "yy") == null);
    try std.testing.expectEqual(@as(c_int, 0), q.join());
}

test "Windows: a quoted argument arrives whole" {
    if (comptime !is_windows) return error.SkipZigTest;
    const line = try windowsCommandLine(std.testing.allocator, &.{ "a b", "", "c\\\"d", "e\\" });
    defer std.testing.allocator.free(line);
    try std.testing.expectEqualStrings("\"a b\" \"\" c\\\\\\\"d e\\", line);
}

test "Windows: a terminated child exits 99, and a missing program does not spawn" {
    if (comptime !is_windows) return error.SkipZigTest;
    var p: Subproc = .{};
    defer p.deinit();
    try std.testing.expect(p.create(&.{ "ping.exe", "-n", "30", "127.0.0.1" }, option_inherit_environment | option_no_window, &.{}, null));
    try std.testing.expect(p.alive());
    p.terminate();
    try std.testing.expectEqual(@as(c_int, 99), p.join());

    var q: Subproc = .{};
    defer q.deinit();
    try std.testing.expect(!q.create(&.{"zigllm-nonexistent-program.exe"}, option_inherit_environment, &.{}, null));
    try std.testing.expectEqual(@as(c_int, -1), q.join());
}
