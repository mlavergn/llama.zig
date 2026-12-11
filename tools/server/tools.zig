//! The server's built-in tools (`--tools`) and the MCP servers' tools
//! behind them, on `GET /tools` and `POST /tools`, and the shell tool's
//! background tasks on `/tools/tasks`.
//!
//! # Provenance
//!
//! Ports `llama.cpp/tools/server/server-tools.cpp` and
//! `llama.cpp/tools/server/server-tools.h` (llama.cpp v1.1.1, `1579b0254`):
//! the eight tools, `tools_io` with its host (`tools_io_basic`) and isolate
//! (`tools_io_isolate`, `tools_io_container`, `tools_io_ssh`)
//! implementations, `run_job` and `run_subprocess`, the tasks
//! (`tools_tasks`), the `--tools-runtime` runtimes, `server_mcp_tool`, and
//! `server_tools` with its six handlers. Also
//! `glob_match` and `glob_class_match` from `llama.cpp/common/common.cpp`,
//! which only these tools call. Each declaration names what it ports and
//! the line it began at.
//!
//! # Its shape
//!
//! `server_tool` and its eight subclasses are one `Tool` with a `Kind`;
//! `tools_io` and its four subclasses are one `Io`, a tagged union of the
//! host and an isolate, the isolate's transport (`<engine> exec` or `ssh`)
//! a further union. A C++ throw is an error with its `what()` in
//! `common.what` (`error.JsonError`'s in `cli/json`'s buffer). Every JSON
//! value a call builds lives in that call's arena. `std::filesystem` is
//! `stdlib.path` and `stdlib.fs`, for POSIX paths; `directory_iterator` is
//! `stdlib.fs.Dir`, in `readdir`'s order.
//!
//! # POSIX only
//!
//! The `_WIN32` arms -- the OEM code page conversion, `cmd /d /s /c`,
//! `run_job`'s Job Object, NTFS's case-folded junk names, junction
//! detection -- are not ported, and only Darwin has run this. A job is
//! spawned by `stdlib.subproc.spawnJob`, which forks and execs as
//! upstream's `posix_spawnp` spawns: std's spawn cannot reset the SIGPIPE
//! the server ignores.

const std = @import("std");
const builtin = @import("builtin");
const common_chat = @import("common_chat");
const mod = @import("module.zig");
const llama = @import("llama");
const stdlib = @import("stdlib");
const json = @import("json");
const tools_common = @import("tools_common");

// -----------------------------------------------------------------------------
// internal helpers

/// Ports `SERVER_TOOL_GIT_LS_FILES_MAX_OUTPUT` (server-tools.cpp:112 @1579b0254).
const git_ls_files_max_output: usize = 8 * 1024 * 1024; // 8 MB
/// Ports `SERVER_TOOL_LIST_ENTRIES_TIMEOUT` (server-tools.cpp:114 @1579b0254): the
/// budget for one listing call, shared by the git and walker paths.
const list_entries_timeout: c_int = 15; // seconds

/// Ports `list_kind` (server-tools.cpp:117 @1579b0254): the entry kinds a directory
/// listing may return.
pub const ListKind = enum { files, dirs, all };

/// Ports `home_dir` (server-tools.cpp:124 @1579b0254): `HOME`. The C++ reads it
/// once, at first use; nothing here sets it, so reading it each time
/// gives the same answer.
fn homeDir() []const u8 {
    return stdlib.env.get("HOME") orelse "";
}

/// Ports `expand_home` (server-tools.cpp:136 @1579b0254): a leading `~` or `~/`.
fn expandHome(a: std.mem.Allocator, path: []const u8) ![]const u8 {
    if (path.len == 0 or path[0] != '~') return path;
    if (path.len > 1 and path[1] != '/' and path[1] != '\\') return path;
    const home = homeDir();
    if (home.len == 0) return path;
    return std.mem.concat(a, u8, &.{ home, path[1..] });
}

/// Ports `entry_depth` (server-tools.cpp:145 @1579b0254): `"a/b/c"` is 3.
fn entryDepth(rel: []const u8) c_int {
    return 1 + @as(c_int, @intCast(std.mem.count(u8, rel, "/")));
}

/// Ports `SERVER_TOOL_JUNK_DIR_NAMES` (server-tools.cpp:151 @1579b0254): directories a
/// listing reports but never descends into.
const junk_dir_names = [_][]const u8{
    ".git",   ".svn",  ".hg",     "node_modules", "__pycache__",
    ".venv",  "venv",  "dist",    "build",        "target",
    ".cache", ".idea", ".vscode",
};

fn isJunk(name: []const u8) bool {
    for (junk_dir_names) |n| {
        if (std.mem.eql(u8, n, name)) return true;
    }
    return false;
}

// -----------------------------------------------------------------------------
// tools_io

/// Ports `tools_io`'s `exec_result` (server-tools.cpp:158 @1579b0254).
const ExecResult = struct {
    output: []const u8 = "",
    exit_code: c_int = -1,
    timed_out: bool = false,
};

/// Ports `tools_io`'s `list_entry` (server-tools.cpp:173 @1579b0254).
const ListEntry = struct {
    rel: []const u8, // '/'-separated, relative to `base`
    is_dir: bool = false,
};

/// Ports `tools_io`'s `list_result` (server-tools.cpp:177 @1579b0254).
const ListResult = struct {
    entries: std.ArrayList(ListEntry) = .empty,
    err: []const u8 = "", // set when `base` is not a directory
    truncated: bool = false, // set when the walk could not see everything
};

/// The `on_chunk` callback of `run`: each chunk of output as it is read;
/// false stops the process early.
const OnChunk = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, chunk: []const u8) bool,
};

/// Ports `SERVER_TOOL_SUBPROCESS_DRAIN_MS` and `SERVER_TOOL_SUBPROCESS_POLL_MS`
/// (server-tools.cpp:198, 199 @1579b0254): the time the output gets to close
/// once the job is killed, and between two checks of exit, deadline and stop.
const subprocess_drain_ms: i64 = 2000;
const subprocess_poll_ms: c_int = 100;

/// Ports `subprocess_output` (server-tools.cpp:203 @1579b0254): the output of
/// a job, capped at `max_output`, handed to `on_chunk` as it arrives until
/// `on_chunk` returns false.
const SubprocessOutput = struct {
    a: std.mem.Allocator,
    max_output: usize,
    on_chunk: ?OnChunk,
    text: std.ArrayList(u8) = .empty,
    truncated: bool = false,
    stopped: bool = false,

    /// Ports `subprocess_output`'s `add` (server-tools.cpp:213 @1579b0254).
    fn add(self: *SubprocessOutput, buf_in: []const u8) !void {
        if (self.truncated) {
            return;
        }
        var buf = buf_in;
        if (self.text.items.len + buf.len > self.max_output) {
            buf = buf[0 .. self.max_output - self.text.items.len];
            self.truncated = true;
        }
        try self.text.appendSlice(self.a, buf);
        if (self.on_chunk) |cb| {
            // console_output_to_utf8: the identity off Windows
            if (!self.stopped and buf.len > 0) self.stopped = !cb.f(cb.ctx, buf);
        }
    }
};

/// Ports `subprocess_job_result` (server-tools.cpp:228 @1579b0254).
const JobResult = struct {
    spawned: bool = false,
    timed_out: bool = false,
    exit_code: c_int = -1,
};

/// `run_job`'s sink: the output as it arrives; false stops the job.
const Sink = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, buf: []const u8) bool,
};

/// A system call's result, or its `errno`.
fn sysResult(rc: anytype) union(enum) { ok: usize, err: std.posix.E } {
    return switch (std.posix.errno(rc)) {
        .SUCCESS => .{ .ok = @intCast(rc) },
        else => |e| .{ .err = e },
    };
}

fn closeFd(fd: std.posix.fd_t) void {
    _ = std.posix.system.close(fd);
}

/// Ports `run_job` (server-tools.cpp:529 @1579b0254), its POSIX arm: runs
/// `args` as a job, a process group of its own, killed with everything it
/// started once it exits, times out, or `sink` or `should_stop` asks to
/// stop. A `timeout_secs` of 0 or less means no deadline;
/// `combine_stderr` false keeps stderr out of the bytes, e.g. reading a
/// file. The `_WIN32` arm of `run_job` (server-tools.cpp:358 @1579b0254), a
/// Job Object, is not ported, as none of the tools' are (see the file's doc
/// comment): there this is the `!LLAMA_SUBPROCESS` arm, nothing spawned.
///
/// Parameters:
/// - `a`: the command line's C strings.
/// - `cwd`: the job's working directory, or "" for ours.
/// - `stdin_data`: written to the job's stdin, then closed; null or empty
///   closes it at once.
fn runJob(
    a: std.mem.Allocator,
    args: []const []const u8,
    combine_stderr: bool,
    cwd: []const u8,
    stdin_data: ?[]const u8,
    timeout_secs: c_int,
    sink: Sink,
    should_stop: ?mod.mcp.StopFn,
) !JobResult {
    var res: JobResult = .{};
    if (comptime builtin.os.tag == .windows) return res;

    const argv = try a.allocSentinel(?[*:0]const u8, args.len, null);
    for (args, 0..) |arg, i| argv[i] = (try a.dupeSentinel(u8, arg, 0)).ptr;
    const cwd_z = try a.dupeSentinel(u8, cwd, 0);

    // a pipe no concurrent spawn inherits (`subprocess_pipe`, server-tools.cpp:496 @1579b0254)
    const in = std.Io.Threaded.pipe2(.{ .CLOEXEC = true }) catch return res;
    const out_pipe = std.Io.Threaded.pipe2(.{ .CLOEXEC = true }) catch {
        closeFd(in[0]);
        closeFd(in[1]);
        return res;
    };

    // a group of its own, with the signals the server ignores back to their
    // default, so a pipeline dies of SIGPIPE as usual (`stdlib.subproc.spawnJob`);
    // `environ`: the environment the server was given, as every child it spawns gets
    const spawned = stdlib.subproc.spawnJob(
        a,
        argv.ptr,
        stdlib.env.processEnviron().block.slice.ptr,
        if (cwd.len != 0) cwd_z.ptr else null,
        in[0],
        out_pipe[1],
        if (combine_stderr) .stdout else .dev_null,
    );
    closeFd(in[0]);
    closeFd(out_pipe[1]);
    const pid = spawned catch |e| {
        closeFd(in[1]);
        closeFd(out_pipe[0]);
        return switch (e) {
            error.OutOfMemory => e,
            error.SpawnFailed => res,
        };
    };

    var in_fd: std.posix.fd_t = in[1];
    var out_fd: std.posix.fd_t = out_pipe[0];
    var written: usize = 0;
    if (stdin_data == null or stdin_data.?.len == 0) {
        closeFd(in_fd);
        in_fd = -1;
    } else {
        stdlib.subproc.setNonBlocking(in_fd);
    }

    res.spawned = true;
    var stopped = false;
    const deadline = stdlib.clock.steadyNs() + @as(i64, timeout_secs) * std.time.ns_per_s;
    var drain_end: i64 = std.math.maxInt(i64);
    var exited = false;
    var killed = false;
    var status: c_int = 0;

    while (true) {
        var fds = [2]std.posix.pollfd{
            .{ .fd = out_fd, .events = std.posix.POLL.IN, .revents = 0 },
            .{ .fd = in_fd, .events = std.posix.POLL.OUT, .revents = 0 },
        };
        switch (sysResult(std.posix.system.poll(&fds, 2, subprocess_poll_ms))) {
            .ok => {},
            .err => |e| if (e != .INTR) break,
        }
        if (out_fd >= 0 and (fds[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP | std.posix.POLL.ERR)) != 0) {
            var buf: [4096]u8 = undefined;
            switch (sysResult(std.posix.system.read(out_fd, &buf, buf.len))) {
                .ok => |got| if (got > 0) {
                    if (!sink.f(sink.ctx, buf[0..got])) {
                        stopped = true;
                    }
                } else {
                    closeFd(out_fd);
                    out_fd = -1;
                },
                .err => |e| if (e != .INTR) {
                    closeFd(out_fd);
                    out_fd = -1;
                },
            }
        }
        if (in_fd >= 0 and (fds[1].revents & (std.posix.POLL.OUT | std.posix.POLL.HUP | std.posix.POLL.ERR)) != 0) {
            const data = stdin_data.?;
            const rest = data[written..];
            var failed = false;
            switch (sysResult(std.posix.system.write(in_fd, rest.ptr, rest.len))) {
                .ok => |put| written += put,
                .err => |e| failed = e != .AGAIN and e != .INTR,
            }
            if (failed or written == data.len) {
                closeFd(in_fd);
                in_fd = -1;
            }
        }
        if (!exited) {
            switch (sysResult(std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG))) {
                .ok => |r| if (r == @as(usize, @intCast(pid))) {
                    exited = true;
                },
                .err => {},
            }
        }
        const now = stdlib.clock.steadyNs();
        if (!killed and !exited and timeout_secs > 0 and now >= deadline) {
            res.timed_out = true;
        }
        // the command exits or is ended: what it left running dies with it
        if (!killed and (exited or res.timed_out or stopped or (if (should_stop) |s| s.call() else false))) {
            killed = true;
            _ = std.posix.system.kill(-pid, .KILL);
            drain_end = now + subprocess_drain_ms * std.time.ns_per_ms;
        }
        if ((exited and out_fd < 0) or now >= drain_end) {
            break;
        }
    }

    if (in_fd >= 0) {
        closeFd(in_fd);
    }
    if (out_fd >= 0) {
        closeFd(out_fd);
    }
    if (!exited) {
        _ = std.posix.system.kill(-pid, .KILL);
        _ = std.posix.system.waitpid(pid, &status, 0);
    }

    const st: u32 = @bitCast(status);
    res.exit_code = if (std.posix.W.IFEXITED(st)) @intCast(std.posix.W.EXITSTATUS(st)) else 128 + @as(c_int, @intCast(@backingInt(std.posix.W.TERMSIG(st))));
    return res;
}

/// Ports `run_subprocess` (server-tools.cpp:677 @1579b0254): the job helper
/// both the host and the isolate `tools_io` run through.
fn runSubprocess(
    a: std.mem.Allocator,
    args: []const []const u8,
    max_output: usize,
    timeout_secs: c_int,
    on_chunk: ?OnChunk,
    combine_stderr: bool,
    cwd: []const u8,
    stdin_data: ?[]const u8,
    should_stop: ?mod.mcp.StopFn,
) !ExecResult {
    var out: SubprocessOutput = .{ .a = a, .max_output = max_output, .on_chunk = on_chunk };
    const Add = struct {
        fn f(ctx: *anyopaque, buf: []const u8) bool {
            const o: *SubprocessOutput = @ptrCast(@alignCast(ctx));
            o.add(buf) catch return false;
            return !o.stopped;
        }
    };
    const job = try runJob(a, args, combine_stderr, cwd, stdin_data, timeout_secs, .{ .ctx = &out, .f = Add.f }, should_stop);

    var res: ExecResult = .{};
    if (!job.spawned) {
        res.output = "failed to spawn process";
        return res;
    }
    res.exit_code = job.exit_code;
    res.timed_out = job.timed_out;
    res.output = out.text.items; // console_output_to_utf8: the identity off Windows
    if (out.truncated) res.output = try std.mem.concat(a, u8, &.{ res.output, "\n[output truncated]" });
    return res;
}

/// Ports `tools_io_basic` (server-tools.cpp:707 @1579b0254): the tools run on
/// the host. `cwd`, if set, resolves relative paths and is where `run`
/// runs.
const Basic = struct {
    cwd: []const u8 = "",

    /// Ports `tools_io_basic`'s `resolve` (server-tools.cpp:714 @1579b0254): `~`
    /// expanded, then against `cwd` (or the server's working directory), so
    /// the result is always absolute; `.` and `..` dropped.
    fn resolve(self: *const Basic, a: std.mem.Allocator, path: []const u8) ![]const u8 {
        const p = try expandHome(a, path);

        var full: []const u8 = p;
        if (!stdlib.path.isAbsolute(full)) {
            if (self.cwd.len == 0) {
                const cur = stdlib.fs.currentPathAlloc(a) orelse return p;
                full = try stdlib.path.join(a, cur, full);
            } else {
                full = try stdlib.path.join(a, self.cwd, full);
            }
        }

        // drop "." and ".." so they never reach git or the client
        full = try stdlib.path.normal(a, full);
        // a trailing ".." normalizes to a path that ends with a separator
        if (full.len > 1 and full[full.len - 1] == '/') full = full[0 .. full.len - 1];
        return full;
    }

    /// Ports `tools_io_basic`'s `is_directory` (server-tools.cpp:738 @1579b0254).
    fn isDirectory(self: *const Basic, a: std.mem.Allocator, path: []const u8) !bool {
        return stdlib.fs.isDirectory(try self.resolve(a, path));
    }

    /// Ports `tools_io_basic`'s `is_regular_file` (server-tools.cpp:743 @1579b0254).
    fn isRegularFile(self: *const Basic, a: std.mem.Allocator, path: []const u8) !bool {
        return stdlib.fs.isRegularFile(try self.resolve(a, path));
    }

    /// Ports `tools_io_basic`'s `file_size` (server-tools.cpp:748 @1579b0254): a
    /// regular file's size; anything else is an error.
    fn fileSize(self: *const Basic, a: std.mem.Allocator, path: []const u8, out_size: *u64) !bool {
        const p = try self.resolve(a, path);
        const regular = stdlib.fs.isRegularFile(p);
        out_size.* = if (regular) stdlib.fs.fileSize(p) orelse std.math.maxInt(u64) else std.math.maxInt(u64);
        return regular;
    }

    /// Ports `tools_io_basic`'s `read_file` (server-tools.cpp:754 @1579b0254).
    fn readFile(self: *const Basic, a: std.mem.Allocator, path: []const u8) !?[]const u8 {
        return stdlib.file.readStream(stdlib.file.defaultIo(), a, try self.resolve(a, path)) catch null;
    }

    /// Ports `tools_io_basic`'s `write_file` (server-tools.cpp:763 @1579b0254): parent
    /// directories created first.
    fn writeFile(self: *const Basic, a: std.mem.Allocator, path: []const u8, content: []const u8) !bool {
        const fpath = try self.resolve(a, path);
        const parent = stdlib.path.parent(fpath);
        if (parent.len != 0) {
            if (stdlib.fs.createDirectories(parent) != 0) return false;
        }
        std.Io.Dir.cwd().writeFile(stdlib.file.defaultIo(), .{ .sub_path = fpath, .data = content }) catch return false;
        return true;
    }

    /// Ports `tools_io_basic`'s `list_entries` (server-tools.cpp:776 @1579b0254): `git
    /// ls-files` for files inside a repository, the walker otherwise.
    fn listEntries(self: *const Basic, a: std.mem.Allocator, base: []const u8, max_depth: c_int, kind: ListKind) !ListResult {
        var out: ListResult = .{};

        if (!stdlib.fs.isDirectory(base)) {
            out.err = "path does not exist or is not a directory";
            return out;
        }

        const deadline = stdlib.clock.steadyNs() + @as(i64, list_entries_timeout) * std.time.ns_per_s;

        // git ls-files cannot list directories; use the walker when they are requested
        if (kind == .files) {
            const res = try self.run(a, &.{ "git", "-C", base, "ls-files", "--cached", "--others", "--exclude-standard" }, git_ls_files_max_output, list_entries_timeout, null, null);

            if (res.exit_code == 0 and !res.timed_out) {
                var it = GetLines.init(res.output);
                while (it.next()) |raw| {
                    var line = raw;
                    if (line.len != 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
                    if (line.len == 0) continue;
                    const l = try a.dupe(u8, line);
                    std.mem.replaceScalar(u8, l, '\\', '/');
                    if (max_depth > 0 and entryDepth(l) > max_depth) continue;
                    if (try self.isRegularFile(a, try stdlib.path.join(a, base, l))) {
                        try out.entries.append(a, .{ .rel = l, .is_dir = false });
                    }
                }
                return out;
            }
        }

        out.entries = try listEntriesFallback(a, base, max_depth, kind, deadline, &out.truncated);
        return out;
    }

    /// Ports `tools_io_basic`'s `run` (server-tools.cpp:813 @1579b0254): stdout and
    /// stderr combined, in `cwd`.
    fn run(self: *const Basic, a: std.mem.Allocator, args: []const []const u8, max_output: usize, timeout_secs: c_int, on_chunk: ?OnChunk, should_stop: ?mod.mcp.StopFn) !ExecResult {
        return runSubprocess(a, args, max_output, timeout_secs, on_chunk, true, self.cwd, null, should_stop);
    }

    /// Ports `tools_io_basic`'s `list_entries_fallback` (server-tools.cpp:867 @1579b0254): a
    /// depth-first walk that lists junk directories without entering them
    /// and never follows a link.
    fn listEntriesFallback(a: std.mem.Allocator, base: []const u8, max_depth: c_int, kind: ListKind, deadline: i64, truncated: *bool) !std.ArrayList(ListEntry) {
        var result: std.ArrayList(ListEntry) = .empty;

        const Frame = struct { dir: []const u8, rel_dir: []const u8, depth: c_int };
        var stack: std.ArrayList(Frame) = .empty;
        try stack.append(a, .{ .dir = base, .rel_dir = "", .depth = 0 });

        while (stack.pop()) |frame| {
            if (stdlib.clock.steadyNs() >= deadline) {
                truncated.* = true;
                return result;
            }

            var dir = switch (stdlib.fs.Dir.open(frame.dir)) {
                .ok => |d| d,
                .err => |e| {
                    // permission errors are skipped (skip_permission_denied); anything else is a subtree the caller never sees
                    if (e != @backingInt(std.posix.E.ACCES)) truncated.* = true;
                    continue;
                },
            };
            defer dir.close();
            while (true) {
                const fname = switch (dir.next()) {
                    .name => |n| try a.dupe(u8, n),
                    .end => break,
                    .err => {
                        truncated.* = true;
                        break;
                    },
                };
                if (stdlib.clock.steadyNs() >= deadline) {
                    truncated.* = true;
                    return result;
                }
                const entry_path = try stdlib.path.join(a, frame.dir, fname);
                const ty = stdlib.fs.fileType(entry_path, true);
                if (ty == .none) continue; // the status could not be read
                if (ty == .directory) {
                    const rel = try stdlib.path.join(a, frame.rel_dir, fname);
                    if (kind == .dirs or kind == .all) try result.append(a, .{ .rel = rel, .is_dir = true });
                    // junk directories stay selectable but are never walked: they can be enormous
                    if (isJunk(fname)) continue;
                    if (!isLink(a, entry_path) and (max_depth == 0 or frame.depth + 1 < max_depth)) {
                        try stack.append(a, .{ .dir = entry_path, .rel_dir = rel, .depth = frame.depth + 1 });
                    }
                } else if (ty == .regular) {
                    if (kind == .files or kind == .all) try result.append(a, .{ .rel = try stdlib.path.join(a, frame.rel_dir, fname), .is_dir = false });
                }
            }
        }

        return result;
    }

    /// Ports `tools_io_basic`'s `is_link` (server-tools.cpp:826 @1579b0254): a link can
    /// point back to an ancestor, so it is never walked.
    fn isLink(a: std.mem.Allocator, path: []const u8) bool {
        _ = a;
        const st = stdlib.fs.stat(path, false) orelse return true;
        return (st.mode & stdlib.fs.IFMT) == stdlib.fs.IFLNK;
    }
};

/// `std::getline` over a string: the lines between `'\n'`s, the last one
/// even without one, none after a final `'\n'`.
const GetLines = struct {
    text: []const u8,
    pos: usize = 0,

    fn init(text: []const u8) GetLines {
        return .{ .text = text };
    }

    fn next(self: *GetLines) ?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const start = self.pos;
        if (std.mem.findScalarPos(u8, self.text, start, '\n')) |nl| {
            self.pos = nl + 1;
            return self.text[start..nl];
        }
        self.pos = self.text.len;
        return self.text[start..];
    }
};

/// Ports `SERVER_TOOL_ISOLATE_EXEC_TIMEOUT` (server-tools.cpp:928 @1579b0254): auxiliary
/// isolate calls; `exec_shell_command` uses its own.
const isolate_exec_timeout: c_int = 15; // seconds
/// Ports `SERVER_TOOL_ISOLATE_READ_FILE_MAX_SIZE` (server-tools.cpp:929 @1579b0254).
const isolate_read_file_max_size: usize = 64 * 1024 * 1024; // 64 MB

/// Ports `tools_io_isolate` (server-tools.cpp:934 @1579b0254): every operation as a
/// command inside an isolate -- a container (`tools_io_container`) or a
/// remote host (`tools_io_ssh`) -- that provides `sh`, `cat`, `wc`,
/// `mkdir`, `dirname`, `find` and `timeout`. Paths are POSIX.
const Isolate = struct {
    cwd: []const u8 = "",
    transport: Transport,

    const Transport = union(enum) {
        container: struct { bin: []const u8, container_id: []const u8 },
        ssh: struct { target: []const u8 },
    };

    /// Ports `tools_io_isolate`'s `resolve` (server-tools.cpp:941 @1579b0254): against
    /// `cwd` when relative and `cwd` is set.
    fn resolve(self: *const Isolate, a: std.mem.Allocator, path: []const u8) ![]const u8 {
        if (self.cwd.len == 0 or (path.len != 0 and path[0] == '/')) return path;
        return std.mem.concat(a, u8, &.{ self.cwd, "/", path });
    }

    /// Ports `tools_io_isolate`'s `is_directory` (server-tools.cpp:948 @1579b0254).
    fn isDirectory(self: *const Isolate, a: std.mem.Allocator, path: []const u8) !bool {
        return self.shellTest(a, "-d", try self.resolve(a, path));
    }

    /// Ports `tools_io_isolate`'s `is_regular_file` (server-tools.cpp:952 @1579b0254).
    fn isRegularFile(self: *const Isolate, a: std.mem.Allocator, path: []const u8) !bool {
        return self.shellTest(a, "-f", try self.resolve(a, path));
    }

    /// Ports `tools_io_isolate`'s `file_size` (server-tools.cpp:956 @1579b0254): `wc
    /// -c`, read with `std::stoull`.
    fn fileSize(self: *const Isolate, a: std.mem.Allocator, path: []const u8, out_size: *u64) !bool {
        const res = try self.exec(a, &.{ "sh", "-c", "wc -c < \"$1\"", "_", try self.resolve(a, path) }, 64, true);
        if (res.exit_code != 0 or res.timed_out) return false;
        const p = stdlib.num.strtoull(res.output, 10);
        if (p.end == 0 or p.range) return false;
        out_size.* = p.value;
        return true;
    }

    /// Ports `tools_io_isolate`'s `read_file` (server-tools.cpp:968 @1579b0254): `cat`,
    /// with stderr kept out of the bytes.
    fn readFile(self: *const Isolate, a: std.mem.Allocator, path: []const u8) !?[]const u8 {
        const res = try self.exec(a, &.{ "cat", "--", try self.resolve(a, path) }, isolate_read_file_max_size, false);
        if (res.exit_code != 0 or res.timed_out) return null;
        return res.output;
    }

    /// Ports `tools_io_isolate`'s `write_file` (server-tools.cpp:976 @1579b0254): the
    /// content travels on stdin.
    fn writeFile(self: *const Isolate, a: std.mem.Allocator, path: []const u8, content: []const u8) !bool {
        const argv = try self.buildArgv(a, &.{ "sh", "-c", "mkdir -p \"$(dirname \"$1\")\" && cat > \"$1\"", "_", try self.resolve(a, path) }, true);
        const res = try runSubprocess(a, argv, 4096, isolate_exec_timeout, null, true, "", content, null);
        return res.exit_code == 0 and !res.timed_out;
    }

    /// Ports `tools_io_isolate`'s `list_entries` (server-tools.cpp:985 @1579b0254).
    fn listEntries(self: *const Isolate, a: std.mem.Allocator, base: []const u8, max_depth: c_int, kind: ListKind) !ListResult {
        var out: ListResult = .{};

        const abs_base = try self.resolve(a, base);
        if (!try self.isDirectory(a, base)) {
            out.err = "path does not exist or is not a directory";
            return out;
        }

        // git ls-files cannot list directories; use the walker when they are requested
        if (kind == .files) {
            const res = try self.exec(a, &.{ "sh", "-c", "cd \"$1\" && git ls-files --cached --others --exclude-standard", "_", abs_base }, git_ls_files_max_output, true);
            if (res.exit_code == 0 and !res.timed_out) {
                for ((try splitLines(a, res.output, false)).items) |rel| {
                    if (max_depth > 0 and entryDepth(rel) > max_depth) continue;
                    try out.entries.append(a, .{ .rel = rel, .is_dir = false });
                }
                return out;
            }
        }

        if (kind == .dirs or kind == .all) {
            for ((try self.findEntries(a, abs_base, max_depth, true, &out.truncated)).items) |rel| {
                try out.entries.append(a, .{ .rel = rel, .is_dir = true });
            }
        }
        if (kind == .files or kind == .all) {
            for ((try self.findEntries(a, abs_base, max_depth, false, &out.truncated)).items) |rel| {
                try out.entries.append(a, .{ .rel = rel, .is_dir = false });
            }
        }
        return out;
    }

    /// Ports `tools_io_isolate`'s `run` (server-tools.cpp:1025 @1579b0254): wrapped in an
    /// in-isolate `timeout`, since killing the host-side client does not
    /// kill the process tree inside.
    fn run(self: *const Isolate, a: std.mem.Allocator, args: []const []const u8, max_output: usize, timeout_secs: c_int, on_chunk: ?OnChunk, should_stop: ?mod.mcp.StopFn) !ExecResult {
        var inner: std.ArrayList([]const u8) = .empty;
        try inner.append(a, "timeout");
        try inner.append(a, try std.fmt.allocPrint(a, "{d}s", .{timeout_secs}));
        try inner.appendSlice(a, args);
        // small buffer over timeout_secs so the in-isolate `timeout` has a chance to exit cleanly
        // before the host-side supervisory timeout forcibly kills the client
        const argv = try self.buildArgv(a, try self.withCwd(a, inner.items), true);
        return runSubprocess(a, argv, max_output, timeout_secs +% 5, on_chunk, true, "", null, should_stop);
    }

    /// Ports `tools_io_container`'s `build_argv` (server-tools.cpp:1135 @1579b0254), and
    /// `tools_io_ssh`'s `build_argv` (server-tools.cpp:1169 @1579b0254): the host-side
    /// argv that runs `inner` in the isolate.
    fn buildArgv(self: *const Isolate, a: std.mem.Allocator, inner: []const []const u8, needs_stdin: bool) ![]const []const u8 {
        var argv: std.ArrayList([]const u8) = .empty;
        switch (self.transport) {
            .container => |c| {
                try argv.appendSlice(a, &.{ c.bin, "exec" });
                if (needs_stdin) try argv.append(a, "-i");
                try argv.append(a, c.container_id);
                try argv.appendSlice(a, inner);
            },
            .ssh => |s| {
                // the remote shell re-parses the command line, so `inner` travels as one quoted word
                try argv.appendSlice(a, &sshArgv());
                if (!needs_stdin) try argv.append(a, "-n");
                try argv.append(a, s.target);
                try argv.append(a, try shellQuoteJoin(a, inner));
            },
        }
        return argv.items;
    }

    /// Ports `tools_io_isolate`'s `shell_quote_join` (server-tools.cpp:1046 @1579b0254): one
    /// string a POSIX shell re-parses into exactly `argv`.
    fn shellQuoteJoin(a: std.mem.Allocator, argv: []const []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (argv) |arg| {
            if (out.items.len != 0) try out.append(a, ' ');
            try out.append(a, '\'');
            for (arg) |ch| {
                // a single quote cannot be escaped inside single quotes: close, escape, reopen
                if (ch == '\'') try out.appendSlice(a, "'\\''") else try out.append(a, ch);
            }
            try out.append(a, '\'');
        }
        return out.items;
    }

    /// Ports `tools_io_isolate`'s `with_cwd` (server-tools.cpp:1066 @1579b0254): the working
    /// directory set in the command itself.
    fn withCwd(self: *const Isolate, a: std.mem.Allocator, inner: []const []const u8) ![]const []const u8 {
        if (self.cwd.len == 0) return inner;
        // 127 is what a shell reports for a command it could not run
        var out: std.ArrayList([]const u8) = .empty;
        try out.appendSlice(a, &.{ "sh", "-c", "cd \"$1\" || exit 127; shift; exec \"$@\"", "_", self.cwd });
        try out.appendSlice(a, inner);
        return out.items;
    }

    /// Ports `tools_io_isolate`'s `exec` (server-tools.cpp:1076 @1579b0254).
    fn exec(self: *const Isolate, a: std.mem.Allocator, inner: []const []const u8, max_output: usize, combine_stderr: bool) !ExecResult {
        return runSubprocess(a, try self.buildArgv(a, inner, false), max_output, isolate_exec_timeout, null, combine_stderr, "", null, null);
    }

    /// Ports `tools_io_isolate`'s `shell_run` (server-tools.cpp:1082 @1579b0254).
    fn shellRun(self: *const Isolate, a: std.mem.Allocator, inner: []const []const u8) !bool {
        const res = try self.exec(a, inner, 4096, true);
        return res.exit_code == 0 and !res.timed_out;
    }

    /// Ports `tools_io_isolate`'s `shell_test` (server-tools.cpp:1087 @1579b0254).
    fn shellTest(self: *const Isolate, a: std.mem.Allocator, flag: []const u8, path: []const u8) !bool {
        return self.shellRun(a, &.{ "sh", "-c", try std.mem.concat(a, u8, &.{ "[ ", flag, " \"$1\" ]" }), "_", path });
    }

    /// Ports `tools_io_isolate`'s `split_lines` (server-tools.cpp:1091 @1579b0254).
    fn splitLines(a: std.mem.Allocator, text: []const u8, strip_dot_slash: bool) !std.ArrayList([]const u8) {
        var result: std.ArrayList([]const u8) = .empty;
        var it = GetLines.init(text);
        while (it.next()) |raw| {
            var line = raw;
            if (line.len != 0 and line[line.len - 1] == '\r') line = line[0 .. line.len - 1];
            if (line.len == 0) continue;
            if (strip_dot_slash and std.mem.startsWith(u8, line, "./")) line = line[2..];
            const l = try a.dupe(u8, line);
            std.mem.replaceScalar(u8, l, '\\', '/');
            try result.append(a, l);
        }
        return result;
    }

    /// Ports `tools_io_isolate`'s `find_entries` (server-tools.cpp:1107 @1579b0254): one
    /// `find` pass; junk directories listed but never entered.
    fn findEntries(self: *const Isolate, a: std.mem.Allocator, abs_base: []const u8, max_depth: c_int, dirs: bool, truncated: *bool) !std.ArrayList([]const u8) {
        var prune_expr: std.ArrayList(u8) = .empty;
        for (junk_dir_names) |n| {
            if (prune_expr.items.len != 0) try prune_expr.appendSlice(a, " -o ");
            try prune_expr.appendSlice(a, "-name ");
            try prune_expr.appendSlice(a, n);
        }

        var cmd: std.ArrayList(u8) = .empty;
        try cmd.appendSlice(a, "cd \"$1\" && find . -mindepth 1");
        if (max_depth > 0) try cmd.print(a, " -maxdepth {d}", .{max_depth});
        try cmd.print(a, " \\( {s} \\) -prune", .{prune_expr.items});
        try cmd.appendSlice(a, if (dirs) " -print -o -type d -print" else " -o -type f -print");

        const res = try self.exec(a, &.{ "sh", "-c", cmd.items, "_", abs_base }, git_ls_files_max_output, true);
        truncated.* = truncated.* or res.timed_out;
        return splitLines(a, res.output, true);
    }

    /// Ports `tools_io_ssh`'s `ssh_argv` (server-tools.cpp:1185 @1579b0254): no console, so
    /// key-based auth only and a host key trusted beforehand.
    fn sshArgv() [9][]const u8 {
        return .{ "ssh", "-o", "BatchMode=yes", "-o", "PasswordAuthentication=no", "-o", "KbdInteractiveAuthentication=no", "-o", "StrictHostKeyChecking=yes" };
    }
};

/// Ports `tools_io_ssh`'s `is_valid_target` (server-tools.cpp:1159 @1579b0254): a target
/// starting with `-` would be an ssh option.
fn sshIsValidTarget(target: []const u8) bool {
    if (target.len == 0 or target[0] == '-') return false;
    for (target) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_' or ch == '@')) return false;
    }
    return true;
}

/// Ports `container_runtime_spec` (server-tools.cpp:1197 @1579b0254):
/// `"<engine>:<image>"` spawns a container, `"<engine>-container:<id>"`
/// attaches to one.
const ContainerSpec = struct {
    bin: []const u8 = "",
    arg: []const u8 = "", // image name when spawning, container id when attaching
    attach: bool = false,

    /// Ports `container_runtime_spec`'s `parse` (server-tools.cpp:1202 @1579b0254).
    fn parse(spec: []const u8) ?ContainerSpec {
        // docker and podman take the same verbs, hence a single implementation
        for ([_][]const u8{ "docker", "podman" }) |bin| {
            if (std.mem.startsWith(u8, spec, bin) and std.mem.startsWith(u8, spec[bin.len..], "-container:")) {
                return .{ .bin = bin, .arg = spec[bin.len + "-container:".len ..], .attach = true };
            }
            if (std.mem.startsWith(u8, spec, bin) and std.mem.startsWith(u8, spec[bin.len..], ":")) {
                return .{ .bin = bin, .arg = spec[bin.len + 1 ..], .attach = false };
            }
        }
        return null;
    }

    /// Ports `container_runtime_spec`'s `is_valid_id` (server-tools.cpp:1222 @1579b0254): an
    /// id starting with `-` would be an engine option.
    fn isValidId(id: []const u8) bool {
        if (id.len == 0 or !std.ascii.isAlphanumeric(id[0])) return false;
        for (id) |ch| {
            if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '-' or ch == '_')) return false;
        }
        return true;
    }
};

/// Ports `tools_io` (server-tools.cpp:156 @1579b0254): where a tool's file and
/// process operations run.
const Io = union(enum) {
    basic: Basic,
    isolate: Isolate,

    fn resolve(self: *const Io, a: std.mem.Allocator, path: []const u8) ![]const u8 {
        return switch (self.*) {
            inline else => |*x| x.resolve(a, path),
        };
    }
    fn isDirectory(self: *const Io, a: std.mem.Allocator, path: []const u8) !bool {
        return switch (self.*) {
            inline else => |*x| x.isDirectory(a, path),
        };
    }
    fn isRegularFile(self: *const Io, a: std.mem.Allocator, path: []const u8) !bool {
        return switch (self.*) {
            inline else => |*x| x.isRegularFile(a, path),
        };
    }
    fn fileSize(self: *const Io, a: std.mem.Allocator, path: []const u8, out: *u64) !bool {
        return switch (self.*) {
            inline else => |*x| x.fileSize(a, path, out),
        };
    }
    fn readFile(self: *const Io, a: std.mem.Allocator, path: []const u8) !?[]const u8 {
        return switch (self.*) {
            inline else => |*x| x.readFile(a, path),
        };
    }
    fn writeFile(self: *const Io, a: std.mem.Allocator, path: []const u8, content: []const u8) !bool {
        return switch (self.*) {
            inline else => |*x| x.writeFile(a, path, content),
        };
    }
    fn listEntries(self: *const Io, a: std.mem.Allocator, base: []const u8, max_depth: c_int, kind: ListKind) !ListResult {
        return switch (self.*) {
            inline else => |*x| x.listEntries(a, base, max_depth, kind),
        };
    }
    fn run(self: *const Io, a: std.mem.Allocator, args: []const []const u8, max_output: usize, timeout_secs: c_int, on_chunk: ?OnChunk, should_stop: ?mod.mcp.StopFn) !ExecResult {
        return switch (self.*) {
            inline else => |*x| x.run(a, args, max_output, timeout_secs, on_chunk, should_stop),
        };
    }
};

/// Ports `make_tools_io` (server-tools.cpp:1232 @1579b0254): the host for an empty
/// `runtime`, an attached container or an ssh host otherwise; anything
/// else throws rather than fall back to the host.
fn makeToolsIo(a: std.mem.Allocator, params: *const json.Value) !Io {
    const cwd = try a.dupe(u8, mod.common.jsonValue(params, "cwd", []const u8, ""));
    const runtime = try a.dupe(u8, mod.common.jsonValue(params, "runtime", []const u8, ""));
    if (runtime.len == 0) {
        // an empty runtime runs the tools on the host
        return .{ .basic = .{ .cwd = cwd } };
    }
    if (ContainerSpec.parse(runtime)) |container| {
        // spawning belongs to the runtime that owns the container, a tool call only attaches
        if (!container.attach) return common_chat.exception.throw(error.RuntimeError, "tool runtime must name a running container: {s}", .{runtime});
        if (!ContainerSpec.isValidId(container.arg)) return common_chat.exception.throw(error.RuntimeError, "invalid container id: {s}", .{container.arg});
        return .{ .isolate = .{ .cwd = cwd, .transport = .{ .container = .{ .bin = container.bin, .container_id = container.arg } } } };
    }
    const ssh_prefix = "ssh:";
    if (std.mem.startsWith(u8, runtime, ssh_prefix)) {
        const target = runtime[ssh_prefix.len..];
        if (!sshIsValidTarget(target)) return common_chat.exception.throw(error.RuntimeError, "invalid ssh target: {s}", .{target});
        return .{ .isolate = .{ .cwd = cwd, .transport = .{ .ssh = .{ .target = target } } } };
    }
    // do not fall back to the host, the caller asked for an isolate
    return common_chat.exception.throw(error.RuntimeError, "unknown tool runtime: {s}", .{runtime});
}

// -----------------------------------------------------------------------------
// glob_match (common/common.cpp)

/// A byte as the C's (plain, signed on Darwin) `char` compares it.
fn cch(b: u8) c_char {
    return @bitCast(b);
}

/// Ports `glob_class_match` (common/common.cpp:721 @1579b0254): whether `c` is in
/// the class `pattern[0..class_end]` (after its `[`).
fn globClassMatch(ch: u8, pattern: []const u8, class_end: usize) bool {
    var class_start: usize = 0;
    var negated = false;

    if (pattern[class_start] == '!') {
        negated = true;
        class_start += 1;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (pattern[class_start] == ']' or pattern[class_start] == '-') {
        if (class_start < class_end and pattern[class_start] == ch) return !negated;
        class_start += 1;
    }

    var matched = false;
    while (class_start < class_end) {
        if (class_start + 2 < class_end and pattern[class_start + 1] == '-' and pattern[class_start + 2] != ']') {
            const start_char = cch(pattern[class_start]);
            const end_char = cch(pattern[class_start + 2]);
            if (cch(ch) >= start_char and cch(ch) <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (pattern[class_start] == ch) {
                matched = true;
                break;
            }
            class_start += 1;
        }
    }
    return if (negated) !matched else matched;
}

/// `pattern[i]` and `str[i]` with the C string's terminating NUL.
fn at0(s: []const u8, i: usize) u8 {
    return if (i < s.len) s[i] else 0;
}

/// Ports `COMMON_RECURSIVE_LIMIT` (common/common.h:34 @1579b0254).
const recursive_limit: usize = 128;

/// Ports `glob_match` (common/common.cpp:763 @1579b0254): `*` matches non-`/`
/// characters, `**` anything including `/`, `[]` a character class. Over
/// C strings, so the first NUL ends either.
fn globMatch(pattern: []const u8, str: []const u8) bool {
    return globMatchAt(pattern, str, 0);
}

/// `glob_match` with its `depth`: only wildcards recurse, too many
/// wildcards: no match.
fn globMatchAt(pattern_in: []const u8, str_in: []const u8, depth: usize) bool {
    if (depth >= recursive_limit) {
        return false;
    }
    var pattern = pattern_in;
    var str = str_in;
    while (at0(pattern, 0) != 0) {
        const p0 = pattern[0];
        if (p0 == '*' and at0(pattern, 1) == '*') {
            const p = pattern[2..];
            while (true) : (str = str[1..]) {
                if (globMatchAt(p, str, depth + 1)) return true;
                if (at0(str, 0) == 0) return false;
            }
        }
        if (p0 == '*') {
            const p = pattern[1..];
            while (at0(str, 0) != 0 and str[0] != '/') : (str = str[1..]) {
                if (globMatchAt(p, str, depth + 1)) return true;
            }
            return globMatchAt(p, str, depth + 1);
        }
        if (p0 == '?' and at0(str, 0) != 0 and str[0] != '/') {
            pattern = pattern[1..];
            str = str[1..];
            continue;
        }
        if (p0 == '[') {
            var class_end: usize = 1;
            // If first character after '[' is ']' or '-', treat it as literal
            if (at0(pattern, class_end) == ']' or at0(pattern, class_end) == '-') class_end += 1;
            while (at0(pattern, class_end) != 0 and pattern[class_end] != ']') class_end += 1;
            if (at0(pattern, class_end) == ']') {
                if (at0(str, 0) == 0 or !globClassMatch(str[0], pattern[1..], class_end - 1)) return false;
                pattern = pattern[class_end + 1 ..];
                str = str[1..];
                continue;
            }
            if (at0(str, 0) != '[') return false;
            pattern = pattern[1..];
            str = str[1..];
            continue;
        }
        if (p0 != at0(str, 0)) return false;
        pattern = pattern[1..];
        str = str[1..];
    }
    return at0(str, 0) == 0;
}

/// Ports `path_glob_match` (server-tools.cpp:1263 @1579b0254): no `/` in the pattern
/// matches the basename at any depth; otherwise the full relative path,
/// anchored with `**/` unless it already is.
fn pathGlobMatch(a: std.mem.Allocator, pattern: []const u8, rel_path: []const u8) !bool {
    if (std.mem.findScalar(u8, pattern, '/') == null) return globMatch(pattern, mod.common.pathFilename(rel_path));
    if (std.mem.eql(u8, pattern, "**") or std.mem.startsWith(u8, pattern, "**/") or std.mem.startsWith(u8, pattern, "/")) {
        return globMatch(pattern, rel_path);
    }
    return globMatch(try std.mem.concat(a, u8, &.{ "**/", pattern }), rel_path);
}

// -----------------------------------------------------------------------------
// the tools

/// Ports `SERVER_TOOL_READ_FILE_MAX_SIZE` (server-tools.cpp:1277 @1579b0254).
const read_file_max_size: usize = 16 * 1024; // 16 KB
/// Ports `SERVER_TOOL_READ_FILE_MAX_SIZE_BASE64` (server-tools.cpp:1278 @1579b0254).
const read_file_max_size_base64: usize = 32 * 1024 * 1024; // 32 MB
/// Ports `SERVER_TOOL_FILE_SEARCH_MAX_RESULTS` (server-tools.cpp:1383 @1579b0254).
const file_search_max_results: c_int = 100;
/// Ports `SERVER_TOOL_GREP_SEARCH_MAX_RESULTS` (server-tools.cpp:1501 @1579b0254).
const grep_search_max_results: usize = 100;
/// Ports `SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_OUTPUT_SIZE` (server-tools.cpp:2075 @1579b0254).
const exec_shell_command_max_output_size: usize = 16 * 1024; // 16 KB
/// Ports `SERVER_TOOL_EXEC_SHELL_COMMAND_MAX_TIMEOUT` (server-tools.cpp:2076 @1579b0254).
const exec_shell_command_max_timeout: c_int = 60; // seconds
/// Ports `SERVER_TOOL_GET_INFO_MAX_OUTPUT` (server-tools.cpp:2691 @1579b0254).
const get_info_max_output: usize = 4096;
/// Ports `SERVER_TOOL_GET_INFO_TIMEOUT` (server-tools.cpp:2692 @1579b0254).
const get_info_timeout: c_int = 5; // seconds

/// The definitions, as JSON text in the C++ initializer lists' order (an
/// ordered object keeps insertion order, so parsing the text builds the
/// same value).
const defs = struct {
    /// Ports `server_tool_read_file`'s `get_definition` (server-tools.cpp:1288 @1579b0254).
    const read_file =
        \\{"type":"function","function":{"name":"read_file","description":"Read the contents of a file. Optionally specify a 1-based line range. If append_loc is true, each line is prefixed with its line number (e.g. \"1→...\").","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file"},"start_line":{"type":"integer","description":"First line to read, 1-based (default: 1)"},"end_line":{"type":"integer","description":"Last line to read, 1-based inclusive (default: end of file)"},"append_loc":{"type":"boolean","description":"Prefix each line with its line number"}},"required":["path"]}}}
    ;
    /// Ports `server_tool_file_glob_search`'s `get_definition` (server-tools.cpp:1396 @1579b0254).
    const file_glob_search = std.fmt.comptimePrint(
        \\{{"type":"function","function":{{"name":"file_glob_search","description":"Recursively search for files matching a glob pattern under a directory. Automatically skips files ignored by .gitignore (when the directory is inside a git repo) and common junk directories (.git, node_modules, build, dist, etc.) otherwise. A pattern with no '/' (e.g. \"*.cpp\") matches the file's basename at any depth. A pattern containing '/' matches the full relative path; unless already anchored with \"**/\" or a leading '/', it is automatically prefixed with \"**/\". Use type=\"dir\" or \"all\" to also list directories; directory entries are suffixed with '/' in the output. Note: directory listings do not apply .gitignore filtering.","parameters":{{"type":"object","properties":{{"path":{{"type":"string","description":"Base directory to search in"}},"include":{{"type":"string","description":"Glob pattern for files to include (e.g. \"*.cpp\" or \"src/**/*.cpp\"). Default: **"}},"exclude":{{"type":"string","description":"Glob pattern for files to exclude"}},"type":{{"type":"string","description":"Entry type to return: \"file\" (default), \"dir\" or \"all\""}},"max_depth":{{"type":"integer","description":"Maximum depth to descend into subdirectories (default: 0 = unlimited; 1 = direct children only)"}},"limit":{{"type":"integer","description":"Maximum number of results to return, capped at {d} (default {d})"}}}},"required":["path"]}}}}}}
    , .{ file_search_max_results, file_search_max_results });
    /// Ports `server_tool_grep_search`'s `get_definition` (server-tools.cpp:1511 @1579b0254).
    const grep_search =
        \\{"type":"function","function":{"name":"grep_search","description":"Search for a pattern in files under a path. Returns matching lines with file paths (and, unless searching a single file, paths relative to the given directory). Automatically skips files ignored by .gitignore (when the directory is inside a git repo) and common junk directories (.git, node_modules, build, dist, etc.) otherwise. include/exclude: a pattern with no '/' matches the basename at any depth; a pattern containing '/' matches the full relative path (auto-anchored with \"**/\" unless already anchored).","parameters":{"type":"object","properties":{"path":{"type":"string","description":"File or directory to search in"},"pattern":{"type":"string","description":"Pattern to search for (regular expression unless literal is true)"},"include":{"type":"string","description":"Glob pattern to filter files (default: **)"},"exclude":{"type":"string","description":"Glob pattern to exclude files"},"return_line_numbers":{"type":"boolean","description":"If true, include line numbers in results"},"literal":{"type":"boolean","description":"Treat pattern as a literal string instead of a regular expression (default: false)"},"ignore_case":{"type":"boolean","description":"Case-insensitive search (default: false)"},"context_lines":{"type":"integer","description":"Number of lines of context to show before and after each match (default: 0)"},"offset":{"type":"integer","description":"Number of matching lines to skip (default: 0)"}},"required":["path","pattern"]}}}
    ;
    /// Ports `server_tool_exec_shell_command`'s `get_definition` (server-tools.cpp:2089 @1579b0254).
    /// "description" goes first, so a client can show it while the command
    /// still streams; the tool ignores it.
    const exec_shell_command = std.fmt.comptimePrint(
        \\{{"type":"function","function":{{"name":"exec_shell_command","description":"Execute a shell command and return its output (stdout and stderr combined).","parameters":{{"type":"object","properties":{{"description":{{"type":"string","description":"Short plain-language description of what this command does, starting with a verb, e.g. 'List files in the project root'. 3 to 10 words. Shown to the user."}},"command":{{"type":"string","description":"Shell command to execute"}},"timeout":{{"type":"integer","description":"Timeout in seconds (default 10, max {d}), none for a background command"}},"max_output_size":{{"type":"integer","description":"Maximum output size in bytes (default {d})"}},"background":{{"type":"boolean","description":"Run the command as a background task (default false), for long-running commands such as dev servers, watchers, builds or downloads. It has no timeout: if it still runs after background_after_seconds, the call returns with a task id and the first output; read the new output and stop the task with background_task. Do not add `&` or `nohup` yourself."}},"notify":{{"type":"string","enum":["exit","progress","none"],"description":"For a background task: when you want to get an update without asking, on exit (default), on new output too, or never"}},"background_after_seconds":{{"type":"integer","description":"For a background command: seconds to wait for its output before the call returns (default {d}, max {d})"}}}},"required":["description","command"]}}}}}}
    , .{ exec_shell_command_max_timeout, exec_shell_command_max_output_size, task_background_after, exec_shell_command_max_timeout });
    /// Ports `server_tool_background_task`'s `get_definition` (server-tools.cpp:2263 @1579b0254).
    const background_task =
        \\{"type":"function","function":{"name":"background_task","description":"List the background tasks started by exec_shell_command in this conversation, read the output a task printed since the last read, or stop a task.","parameters":{"type":"object","properties":{"action":{"type":"string","enum":["list","output","stop"]},"task_id":{"type":"integer","description":"Task to read or stop, not needed to list"}},"required":["action"]}}}
    ;
    /// Ports `server_tool_write_file`'s `get_definition` (server-tools.cpp:2325 @1579b0254).
    const write_file =
        \\{"type":"function","function":{"name":"write_file","description":"Write content to a file, creating it (including parent directories) if it does not exist. May use with edit_file for more complex edits.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path of the file to write"},"content":{"type":"string","description":"Content to write"}},"required":["path","content"]}}}
    ;
    /// Ports `server_tool_edit_file`'s `get_definition` (server-tools.cpp:2368 @1579b0254).
    const edit_file =
        \\{"type":"function","function":{"name":"edit_file","description":"Edit a file using exact text replacement. Each edits[].old_text must be unique in the file and is matched against the original content, not incrementally. Merge nearby changes into one edit instead of overlapping edits. Use write_file to replace the whole file.","parameters":{"type":"object","properties":{"path":{"type":"string","description":"Path to the file to edit"},"edits":{"type":"array","description":"One or more exact text replacements to apply","items":{"type":"object","properties":{"old_text":{"type":"string","description":"Exact text to find; must be unique in the file and must not overlap with other edits"},"new_text":{"type":"string","description":"Text to replace old_text with"}},"required":["old_text","new_text"]}}},"required":["path","edits"]}}}
    ;
    /// Ports `server_tool_get_info`'s `get_definition` (server-tools.cpp:2702 @1579b0254).
    const get_info =
        \\{"type":"function","function":{"name":"get_info","description":"Returns runtime info: the OS name/version and the current working directory","parameters":{"type":"object","properties":{}}}}
    ;
};

/// Which tool a `Tool` is: the eight built in, or one from an MCP server.
pub const Kind = enum { read_file, file_glob_search, grep_search, exec_shell_command, background_task, write_file, edit_file, get_info, mcp };

/// Ports `server_tool`'s `stream` (server-tools.h:23 @1579b0254): where a
/// streaming tool pushes its output.
pub const Stream = struct {
    qr: *ResultQueue,
    id: i32,
    alive: ?mod.mcp.StopFn, // true while the client is there

    /// Ports `server_tool`'s `stream`'s `push` (server-tools.cpp:2776 @1579b0254).
    fn push(self: *const Stream, chunk: []const u8) !void {
        if (chunk.len == 0) return;
        const r = try StreamResult.create();
        r.id = self.id;
        r.chunk = try std.heap.c_allocator.dupe(u8, chunk);
        try self.qr.send(r);
    }

    /// Ports `server_tool`'s `stream`'s `push_data` (server-tools.cpp:2784 @1579b0254):
    /// fields sent beside an empty chunk.
    ///
    /// Parameters:
    /// - `data`: an object allocated by `std.heap.c_allocator`; consumed.
    fn pushData(self: *const Stream, data: json.Value) !void {
        var d = data;
        const r = StreamResult.create() catch |e| {
            d.deinit(std.heap.c_allocator);
            return e;
        };
        r.id = self.id;
        r.data = d;
        try self.qr.send(r);
    }

    fn isAlive(self: *const Stream) bool {
        return if (self.alive) |f| f.call() else true;
    }
};

/// Ports `server_tool` (server-tools.h:12 @1579b0254) and its subclasses, one
/// per `Kind`; `server_mcp_tool` (server-tools.cpp:2809 @1579b0254) is `.mcp`.
pub const Tool = struct {
    name: []const u8,
    display_name: []const u8,
    permission_write: bool = false,
    support_stream: bool = false, // if true, output can be streamed
    uses_cwd: bool = false, // if true, the tool resolves paths and runs against the working directory
    kind: Kind,

    // server_tool_exec_shell_command and server_tool_background_task
    tasks: ?*Tasks = null,

    // server_mcp_tool
    server_name: []const u8 = "",
    tool_name: []const u8 = "",
    def: ?mod.mcp.ToolDef = null,
    mcp_mgr: ?*mod.mcp.Mcp = null,

    /// Ports `server_tool`'s `type` (server-tools.h:21 @1579b0254), and
    /// `server_mcp_tool`'s `type` (server-tools.cpp:2827 @1579b0254).
    fn typeName(self: *const Tool) []const u8 {
        return if (self.kind == .mcp) "mcp" else "server";
    }

    /// Ports each tool's `get_definition`, `server_mcp_tool`'s
    /// `get_definition` (server-tools.cpp:2836 @1579b0254) among them.
    fn getDefinition(self: *const Tool, a: std.mem.Allocator) !json.Value {
        const text = switch (self.kind) {
            .read_file => defs.read_file,
            .file_glob_search => defs.file_glob_search,
            .grep_search => defs.grep_search,
            .exec_shell_command => defs.exec_shell_command,
            .background_task => defs.background_task,
            .write_file => defs.write_file,
            .edit_file => defs.edit_file,
            .get_info => defs.get_info,
            .mcp => {
                var schema = try self.def.?.input_schema.clone(a);
                if (schema.isNull() or !schema.isObject()) schema = json.Value.emptyObject();
                var func = mod.common.Obj.init(a);
                try func.put("name", self.name);
                try func.put("description", self.def.?.description);
                try func.put("parameters", schema);
                var o = mod.common.Obj.init(a);
                try o.put("type", "function");
                try o.put("function", func.done());
                return o.done();
            },
        };
        return json.parse(a, text);
    }

    /// Ports `server_tool`'s `to_json` (server-tools.cpp:99 @1579b0254), and
    /// `server_mcp_tool`'s `to_json` (server-tools.cpp:2830 @1579b0254), which
    /// names the server, so a client can group its tools without splitting
    /// `<server>_<tool>`.
    fn toJson(self: *const Tool, a: std.mem.Allocator) !json.Value {
        var perms = mod.common.Obj.init(a);
        try perms.put("write", self.permission_write);
        var o = mod.common.Obj.init(a);
        try o.put("display_name", self.display_name);
        try o.put("tool", self.name);
        try o.put("type", self.typeName());
        try o.put("permissions", perms.done());
        try o.put("uses_cwd", self.uses_cwd);
        try o.put("definition", try self.getDefinition(a));
        if (self.kind == .mcp) {
            try o.put("mcp_server", self.server_name);
        }
        return o.done();
    }

    /// Ports each tool's `invoke`: the result, or null when it streamed.
    /// `should_stop` is true once the caller stopped waiting, e.g. the
    /// client dropped the connection; null means "never stop". The MCP
    /// tools and `exec_shell_command` read it.
    ///
    /// Return: allocated by `a`.
    fn invoke(self: *const Tool, a: std.mem.Allocator, params: *const json.Value, st: ?*const Stream, should_stop: ?mod.mcp.StopFn) !json.Value {
        return switch (self.kind) {
            .read_file => invokeReadFile(a, params),
            .file_glob_search => invokeFileGlobSearch(a, params),
            .grep_search => invokeGrepSearch(a, params),
            .exec_shell_command => invokeExecShellCommand(self, a, params, st, should_stop),
            .background_task => invokeBackgroundTask(self, a, params),
            .write_file => invokeWriteFile(a, params),
            .edit_file => invokeEditFile(a, params),
            .get_info => invokeGetInfo(a, params),
            // Ports `server_mcp_tool`'s `invoke` (server-tools.cpp:2851 @1579b0254).
            .mcp => self.mcp_mgr.?.callTool(a, self.server_name, self.tool_name, params, should_stop),
        };
    }
};

/// `{"error": msg}`.
fn errorObj(a: std.mem.Allocator, msg: []const u8) !json.Value {
    var o = mod.common.Obj.init(a);
    try o.put("error", msg);
    return o.done();
}

/// `{"plain_text_response": text}`.
fn plainText(a: std.mem.Allocator, text: []const u8) !json.Value {
    var o = mod.common.Obj.init(a);
    try o.put("plain_text_response", text);
    return o.done();
}

/// `params.at(key).get<std::string>()`.
fn atString(params: *const json.Value, key: []const u8) ![]const u8 {
    return (try params.at(key)).get([]const u8);
}

/// Ports `server_tool_read_file`'s `invoke` (server-tools.cpp:1309 @1579b0254): a
/// line range, optionally numbered; or, asked by the `x-resp-type` header,
/// the whole file in base64.
fn invokeReadFile(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const path = try atString(params, "path");
    const start_line = mod.common.jsonValue(params, "start_line", c_int, 1);
    const end_line = mod.common.jsonValue(params, "end_line", c_int, -1); // -1 = no limit
    const append_loc = mod.common.jsonValue(params, "append_loc", bool, false);
    // comes from the x-resp-type header, the model cannot ask for it
    const as_base64 = std.mem.eql(u8, mod.common.jsonValue(params, "resp_type", []const u8, ""), "base64");

    const io = try makeToolsIo(a, params);

    var file_size: u64 = 0;
    if (!try io.fileSize(a, path, &file_size)) {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "cannot stat file: ", path }));
    }

    if (as_base64) {
        if (file_size > read_file_max_size_base64) {
            return errorObj(a, try std.fmt.allocPrint(a, "file too large ({d} bytes, max {d})", .{ file_size, read_file_max_size_base64 }));
        }
        const content = (try io.readFile(a, path)) orelse return errorObj(a, try std.mem.concat(a, u8, &.{ "failed to open file: ", path }));
        const enc = std.base64.standard.Encoder;
        const out = try a.alloc(u8, enc.calcSize(content.len));
        _ = enc.encode(out, content);
        var o = mod.common.Obj.init(a);
        try o.put("base64", out);
        try o.put("size_bytes", @as(usize, content.len));
        return o.done();
    }

    if (file_size > read_file_max_size and end_line == -1) {
        return errorObj(a, try std.fmt.allocPrint(a, "file too large ({d} bytes, max {d}). Use start_line/end_line to read a portion.", .{ file_size, read_file_max_size }));
    }

    const content = (try io.readFile(a, path)) orelse return errorObj(a, try std.mem.concat(a, u8, &.{ "failed to open file: ", path }));

    var result: std.ArrayList(u8) = .empty;
    var lineno: c_int = 0;
    var it = GetLines.init(content);
    while (it.next()) |line| {
        lineno +%= 1;
        if (lineno < start_line) continue;
        if (end_line != -1 and lineno > end_line) break;

        const out_line = if (append_loc)
            try std.fmt.allocPrint(a, "{d}\u{2192}{s}\n", .{ lineno, line })
        else
            try std.mem.concat(a, u8, &.{ line, "\n" });

        if (result.items.len + out_line.len > read_file_max_size) {
            try result.appendSlice(a, "[output truncated]");
            break;
        }
        try result.appendSlice(a, out_line);
    }

    return plainText(a, result.items);
}

/// Ports `server_tool_file_glob_search`'s `invoke` (server-tools.cpp:1426 @1579b0254).
fn invokeFileGlobSearch(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const io = try makeToolsIo(a, params);

    const path = try atString(params, "path");

    const base = try io.resolve(a, path);
    const include = mod.common.jsonValue(params, "include", []const u8, "**");
    const exclude = mod.common.jsonValue(params, "exclude", []const u8, "");
    const ty = mod.common.jsonValue(params, "type", []const u8, "file");
    const max_depth = @max(0, mod.common.jsonValue(params, "max_depth", c_int, 0));
    const limit_req = mod.common.jsonValue(params, "limit", c_int, file_search_max_results);
    if (limit_req < 1) {
        return errorObj(a, try std.fmt.allocPrint(a, "invalid limit: {d} (expected 1 or more)", .{limit_req}));
    }
    const limit = @min(limit_req, file_search_max_results);

    const kind: ListKind = if (std.mem.eql(u8, ty, "file"))
        .files
    else if (std.mem.eql(u8, ty, "dir"))
        .dirs
    else if (std.mem.eql(u8, ty, "all"))
        .all
    else
        return errorObj(a, try std.mem.concat(a, u8, &.{ "invalid type: ", ty, " (expected \"file\", \"dir\" or \"all\")" }));

    const listing = try io.listEntries(a, base, max_depth, kind);
    if (listing.err.len != 0) {
        return errorObj(a, try std.mem.concat(a, u8, &.{ listing.err, ": ", path }));
    }

    var matches: std.ArrayList(ListEntry) = .empty;
    for (listing.entries.items) |entry| {
        if (!try pathGlobMatch(a, include, entry.rel)) continue;
        if (exclude.len != 0 and try pathGlobMatch(a, exclude, entry.rel)) continue;
        try matches.append(a, entry);
    }

    const total = matches.items.len;
    const shown = @min(total, @as(usize, @intCast(limit)));

    var output_text: std.ArrayList(u8) = .empty;
    var entries_json = json.Value.emptyArray();
    for (matches.items[0..shown]) |m| {
        try output_text.print(a, "{s}{s}\n", .{ m.rel, if (m.is_dir) "/" else "" });
        var e = mod.common.Obj.init(a);
        try e.put("path", m.rel);
        try e.put("type", if (m.is_dir) "dir" else "file");
        try entries_json.pushBack(a, e.done());
    }

    try output_text.print(a, "\n---\nTotal matches: {d}\n", .{total});
    if (total > shown) {
        try output_text.print(a, "[{d} results limit reached ({d} total matches). Refine the glob pattern to narrow the search.]\n", .{ shown, total });
    }
    if (listing.truncated) {
        try output_text.appendSlice(a, "[results truncated: time budget or unreadable directory]\n");
    }

    // `base` is always absolute (resolve falls back to the server cwd), so
    // API clients (e.g. the Llama Chat picker) can join the relative entries
    // into absolute paths.
    var o = mod.common.Obj.init(a);
    try o.put("plain_text_response", output_text.items);
    try o.put("entries", entries_json);
    try o.put("base", base);
    return o.done();
}

/// Ports `server_tool_grep_search`'s `invoke` (server-tools.cpp:1542 @1579b0254): an
/// ECMAScript regex (or a literal) over every line of the files under a
/// path, in path order, with context lines; `offset` matching lines are
/// skipped, so a search past the result cap continues where it stopped.
fn invokeGrepSearch(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const path = try atString(params, "path");
    const pat_str = try atString(params, "pattern");
    const include = mod.common.jsonValue(params, "include", []const u8, "**");
    const exclude = mod.common.jsonValue(params, "exclude", []const u8, "");
    const show_lineno = mod.common.jsonValue(params, "return_line_numbers", bool, false);
    const literal = mod.common.jsonValue(params, "literal", bool, false);
    const ignore_case = mod.common.jsonValue(params, "ignore_case", bool, false);
    const ctx_lines = @max(0, mod.common.jsonValue(params, "context_lines", c_int, 0));
    const offset: u64 = @intCast(@max(0, mod.common.jsonValue(params, "offset", i64, 0)));

    var pattern_src: []const u8 = pat_str;
    if (literal) {
        const specials = "\\^$.|?*+()[]{}";
        var escaped: std.ArrayList(u8) = .empty;
        for (pat_str) |ch| {
            if (std.mem.findScalar(u8, specials, ch) != null) try escaped.append(a, '\\');
            try escaped.append(a, ch);
        }
        pattern_src = escaped.items;
    }

    var pattern = llama.regex.Regex.compileWith(pattern_src, .{ .icase = ignore_case }) catch |e| {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "invalid regex: ", llama.regex.errorText(e) }));
    };
    defer pattern.deinit();

    const io = try makeToolsIo(a, params);

    // collect (absolute_path, display_path) pairs to search
    const FileEntry = struct { abs: []const u8, display: []const u8 };
    var files: std.ArrayList(FileEntry) = .empty;

    var listing_truncated = false;
    const abs_path = try io.resolve(a, path);
    if (try io.isRegularFile(a, abs_path)) {
        try files.append(a, .{ .abs = abs_path, .display = path });
    } else if (try io.isDirectory(a, abs_path)) {
        const listing = try io.listEntries(a, abs_path, 0, .files);
        if (listing.err.len != 0) {
            return errorObj(a, try std.mem.concat(a, u8, &.{ listing.err, ": ", path }));
        }
        listing_truncated = listing.truncated;
        for (listing.entries.items) |entry| {
            if (!try pathGlobMatch(a, include, entry.rel)) continue;
            if (exclude.len != 0 and try pathGlobMatch(a, exclude, entry.rel)) continue;
            try files.append(a, .{ .abs = try stdlib.path.join(a, abs_path, entry.rel), .display = entry.rel });
        }
    } else {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "path does not exist: ", path }));
    }
    // `std::sort` by display path: the paths are distinct, so any sort gives its order
    std.mem.sort(FileEntry, files.items, {}, struct {
        fn lessThan(_: void, x: FileEntry, y: FileEntry) bool {
            return std.mem.order(u8, x.display, y.display) == .lt;
        }
    }.lessThan);

    var output_text: std.ArrayList(u8) = .empty;
    var skipped: u64 = 0;
    var total: usize = 0;
    var has_more = false;
    const show_num = show_lineno or ctx_lines > 0;

    var m = llama.regex.Match.init();
    defer m.deinit();
    for (files.items) |file_entry| {
        if (has_more) break;
        const content = (try io.readFile(a, file_entry.abs)) orelse continue;
        var lines: std.ArrayList([]const u8) = .empty;
        var it = GetLines.init(content);
        while (it.next()) |line| try lines.append(a, line);

        for (lines.items, 0..) |line, i| {
            const found = pattern.trySearch(line, &m) catch |e| return common_chat.exception.throw(error.RuntimeError, "{s}", .{llama.regex.errorText(e)});
            if (!found) continue;
            if (skipped < offset) {
                skipped += 1;
                continue;
            }
            if (total >= grep_search_max_results) {
                has_more = true;
                break;
            }

            const ii: i64 = @intCast(i);
            const ctx_start: i64 = if (ctx_lines > 0) @max(0, ii - ctx_lines) else ii;
            const ctx_end: i64 = if (ctx_lines > 0) @min(@as(i64, @intCast(lines.items.len)) - 1, ii + ctx_lines) else ii;

            var j = ctx_start;
            while (j <= ctx_end) : (j += 1) {
                const is_match = j == ii;
                try output_text.appendSlice(a, file_entry.display);
                try output_text.append(a, if (is_match) ':' else '-');
                if (show_num) {
                    try output_text.print(a, "{d}", .{j + 1});
                    try output_text.append(a, if (is_match) ':' else '-');
                }
                try output_text.appendSlice(a, lines.items[@intCast(j)]);
                try output_text.append(a, '\n');
            }
            if (ctx_lines > 0) try output_text.appendSlice(a, "--\n");
            total += 1;
        }
    }

    try output_text.print(a, "\n---\nTotal matches: {d}\n", .{total});
    if (has_more) {
        try output_text.print(a, "Continue with offset={d} and the same search arguments.\n", .{offset +% total});
    }
    if (listing_truncated) {
        try output_text.appendSlice(a, "[results truncated: time budget or unreadable directory]\n");
    }

    return plainText(a, output_text.items);
}

// -----------------------------------------------------------------------------
// tasks: every exec_shell_command runs as a task, attached to the call that
// waits for it. A detached task outlives its call, owned by a conversation:
// started with background = true, it moves there after
// background_after_seconds, or a client moves it there while it runs; a
// detached task has no timeout. Everything still running is stopped when
// the server exits.

/// Ports `SERVER_TOOL_TASK_OUTPUT_MAX_BYTES`, `SERVER_TOOL_TASK_READ_MAX_BYTES`,
/// `SERVER_TOOL_TASKS_MAX_PER_CONV`, `SERVER_TOOL_TASKS_MAX`,
/// `SERVER_TOOL_TASK_OUTPUT_EVENT_MS` and `SERVER_TOOL_TASK_BACKGROUND_AFTER`
/// (server-tools.cpp:1669, 1670, 1671, 1672, 1673, 1674 @1579b0254).
const task_output_max_bytes: usize = 256 * 1024;
const task_read_max_bytes: usize = 16 * 1024; // tail a read gives the model
const tasks_max_per_conv: usize = 8; // detached tasks running in one conversation
const tasks_max: usize = 32; // detached tasks kept, running and finished
const task_output_event_ms: i64 = 500; // at most one output event per task in this time
const task_background_after: c_int = 1; // seconds a background command runs attached by default, so early errors show

/// Ports `tools_task_status` (server-tools.cpp:1676 @1579b0254).
const TaskStatus = enum {
    running,
    exited,
    stopped,

    /// Ports `tools_task_status_to_string` (server-tools.cpp:1682 @1579b0254).
    fn toString(self: TaskStatus) []const u8 {
        return switch (self) {
            .running => "running",
            .exited => "exited",
            .stopped => "stopped",
        };
    }
};

/// Ports `tools_task_now_ms` (server-tools.cpp:1691 @1579b0254): the steady clock.
fn taskNowMs() i64 {
    return @divTrunc(stdlib.clock.steadyNs(), std.time.ns_per_ms);
}

/// Ports `tools_task` (server-tools.cpp:1695 @1579b0254): one command and its
/// output. A `std::shared_ptr<tools_task>` is a `*Task` with an atomic
/// reference count: the registry holds one, its pump one, each caller one.
pub const Task = struct {
    refs: std.atomic.Value(u32) = .init(1),

    id: i32 = 0,
    conv_id: []u8 = &.{}, // empty when the client sent none: the task can not be detached
    command: []u8 = &.{},
    description: []u8 = &.{},
    cwd: []u8 = &.{},
    notify: []u8 = &.{},
    started_at: i64 = 0, // unix seconds
    detach_at_deadline: bool = false, // a background command: its deadline moves it to the background instead of killing it

    output: *mod.stream.Session,
    stop: std.atomic.Value(bool) = .init(false),
    deadline_ms: std.atomic.Value(i64) = .init(0), // steady clock, 0 for none
    attached: std.atomic.Value(bool) = .init(true), // written under Tasks.mutex, read without it
    pump: ?std.Thread = null,
    pump_mutex: stdlib.sync.Mutex = .{}, // guards pump, one joiner at a time

    // under Tasks.mutex
    timed_out: bool = false,
    status: TaskStatus = .running,
    exit_code: c_int = -1,
    model_offset: usize = 0, // output the model has already read

    fn create() !*Task {
        const output = try mod.stream.Session.create("", task_output_max_bytes);
        errdefer output.release();
        const self = try std.heap.c_allocator.create(Task);
        self.* = .{ .output = output };
        return self;
    }

    /// The `shared_ptr` copy.
    fn acquire(self: *Task) *Task {
        _ = self.refs.fetchAdd(1, .acq_rel);
        return self;
    }

    /// The `shared_ptr` release: the last one frees. Every path that drops
    /// a task from the registry joins its pump first; a pump that drops the
    /// last reference itself is detached.
    fn release(self: *Task) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        if (self.pump) |t| t.detach();
        self.output.release();
        for ([_][]u8{ self.conv_id, self.command, self.description, self.cwd, self.notify }) |s| std.heap.c_allocator.free(s);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `tools_task`'s `to_json` (server-tools.cpp:1718 @1579b0254), under
    /// `Tasks.mutex`.
    ///
    /// Return: owned by `a`.
    fn toJson(self: *Task, a: std.mem.Allocator) !json.Value {
        var j = mod.common.Obj.init(a);
        try j.put("id", self.id);
        try j.put("conv_id", self.conv_id);
        try j.put("command", self.command);
        try j.put("description", self.description);
        try j.put("cwd", self.cwd);
        try j.put("notify", self.notify);
        try j.put("started_at", self.started_at);
        try j.put("status", self.status.toString());
        try j.put("offset", self.output.totalSize());
        if (self.status != .running) {
            try j.put("exit_code", self.exit_code);
        }
        if (self.timed_out) {
            try j.put("timed_out", true);
        }
        return j.done();
    }
};

/// Ports `tools_task_read` (server-tools.cpp:1743 @1579b0254): the output of a
/// task from an offset, at most `max_bytes` of its tail, and where the next
/// read starts.
const TaskRead = struct {
    text: []const u8 = "",
    next: usize = 0,
    skipped: usize = 0, // bytes between offset and what text starts with, dropped or cut to max_bytes
};

/// Ports `tools_task_read_output` (server-tools.cpp:1749 @1579b0254).
///
/// Return: `text` owned by `a`.
fn taskReadOutput(a: std.mem.Allocator, task: *Task, offset_in: usize, max_bytes: usize) !TaskRead {
    var r: TaskRead = .{};
    var offset = offset_in;
    var text: std.ArrayList(u8) = .empty;
    if (try task.output.readAvailable(a, offset, &text) == .offset_lost) {
        r.skipped = task.output.droppedPrefix() -% offset;
        offset = task.output.droppedPrefix();
        _ = try task.output.readAvailable(a, offset, &text);
    }
    r.next = offset + text.items.len;
    r.text = text.items;
    if (r.text.len > max_bytes) {
        r.skipped += r.text.len - max_bytes;
        r.text = r.text[r.text.len - max_bytes ..];
    }
    return r;
}

/// Ports `server_task_result_router` (server-task.h:693 @1579b0254), as the
/// task events use it: a JSON object handed to every waiting client.
pub const TaskEvent = struct {
    id: i32 = -1,
    data: json.Value, // allocated by the queue's allocator

    pub fn destroy(self: *TaskEvent, gpa: std.mem.Allocator) void {
        self.data.deinit(gpa);
        gpa.destroy(self);
    }

    /// What a reader of the events gets once the queue is terminated:
    /// `make_result_terminated`'s `server_task_result_error`, as its
    /// `to_json` gives it. Nothing terminates this queue.
    pub fn makeTerminated(gpa: std.mem.Allocator, id: i32) !*TaskEvent {
        const r = try gpa.create(TaskEvent);
        errdefer gpa.destroy(r);
        r.* = .{ .id = id, .data = try mod.common.formatErrorResponse(gpa, "server is shutting down", .unavailable) };
        return r;
    }

    pub fn clone(self: *const TaskEvent, gpa: std.mem.Allocator) !*TaskEvent {
        const r = try gpa.create(TaskEvent);
        errdefer gpa.destroy(r);
        r.* = .{ .id = self.id, .data = try self.data.clone(gpa) };
        return r;
    }
};

/// `server_response` over task events.
pub const TaskEventQueue = mod.queue.Response(*TaskEvent);

/// Ports `tools_tasks` (server-tools.cpp:1764 @1579b0254): every task, the
/// events of the detached ones, and the pumps that run them.
pub const Tasks = struct {
    // SSE events of the detached tasks, see Tools.setupTasksRoutes
    events: TaskEventQueue,
    next_client_id: std.atomic.Value(i32) = .init(0),

    mutex: stdlib.sync.Mutex = .{},
    tasks: std.ArrayList(*Task) = .empty,
    rng: stdlib.libcxx.Mt19937,

    fn create() !*Tasks {
        const self = try std.heap.c_allocator.create(Tasks);
        errdefer std.heap.c_allocator.destroy(self);
        self.* = .{
            .events = try TaskEventQueue.init(std.heap.c_allocator),
            .rng = stdlib.libcxx.Mt19937.init(stdlib.libcxx.randomDevice()),
        };
        return self;
    }

    /// Ports `tools_tasks`'s destructor (server-tools.cpp:1769 @1579b0254):
    /// every task stopped, every pump joined.
    fn destroy(self: *Tasks) void {
        var all: std.ArrayList(*Task) = .empty;
        defer all.deinit(std.heap.c_allocator);
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            for (self.tasks.items) |t| all.append(std.heap.c_allocator, t.acquire()) catch {
                t.release();
            };
        }
        for (all.items) |t| {
            t.stop.store(true, .seq_cst);
        }
        for (all.items) |t| {
            join(t);
        }
        for (all.items) |t| t.release();
        for (self.tasks.items) |t| {
            join(t);
            t.release();
        }
        self.tasks.deinit(std.heap.c_allocator);
        self.events.deinit();
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `tools_tasks`'s `start` (server-tools.cpp:1786 @1579b0254): starts
    /// `args` as a task attached to the calling exec. A command is killed
    /// after `deadline_secs` (0 for none); a background command moves to the
    /// background then instead. Throws when a background command does not
    /// fit the limits.
    ///
    /// Return: a reference the caller releases.
    fn start(self: *Tasks, args: []const []const u8, conv_id: []const u8, params: *const json.Value, background: bool, deadline_secs: c_int) !*Task {
        const task = try Task.create();
        errdefer task.release();
        const gpa = std.heap.c_allocator;
        task.conv_id = try gpa.dupe(u8, conv_id);
        task.command = try gpa.dupe(u8, mod.common.jsonValue(params, "command", []const u8, ""));
        task.description = try gpa.dupe(u8, mod.common.jsonValue(params, "description", []const u8, ""));
        task.cwd = try gpa.dupe(u8, mod.common.jsonValue(params, "cwd", []const u8, ""));
        task.notify = try gpa.dupe(u8, mod.common.jsonValue(params, "notify", []const u8, "exit"));
        task.started_at = stdlib.clock.timeSeconds();
        task.detach_at_deadline = background;
        if (background or deadline_secs > 0) {
            task.deadline_ms.store(taskNowMs() + @as(i64, deadline_secs) * 1000, .seq_cst);
        }

        // the pump's own copy of the command line
        const pump_args = try gpa.alloc([]u8, args.len);
        var n_args: usize = 0;
        errdefer {
            for (pump_args[0..n_args]) |s| gpa.free(s);
            gpa.free(pump_args);
        }
        for (args) |s| {
            pump_args[n_args] = try gpa.dupe(u8, s);
            n_args += 1;
        }

        var evicted: ?*Task = null;
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (background) {
                // fail now rather than when it moves to the background
                evicted = try self.makeRoom(conv_id);
            }
            task.id = self.newId();
            try self.tasks.append(gpa, task.acquire());
        }
        if (evicted) |e| {
            join(e);
            e.release();
        }
        {
            task.pump_mutex.lock();
            defer task.pump_mutex.unlock();
            const pump = Pump{ .tasks = self, .task = task.acquire(), .args = pump_args };
            task.pump = std.Thread.spawn(.{}, Pump.run, .{pump}) catch |e| {
                task.release(); // the pump's
                return common_chat.exception.throw(error.RuntimeError, "thread constructor failed: {s}", .{@errorName(e)});
            };
        }
        return task;
    }

    /// Ports `tools_tasks`'s `detach` (server-tools.cpp:1824 @1579b0254): moves
    /// a running attached task to the background, so its exec stops waiting
    /// and the task outlives it.
    ///
    /// Return: false with the reason (static text, or `what()` until the
    /// next throw on this thread) when it can not.
    fn detach(self: *Tasks, task: *Task, reason: *[]const u8) !bool {
        var evicted: ?*Task = null;
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (!task.attached.load(.seq_cst)) {
                return true;
            }
            if (task.conv_id.len == 0) {
                reason.* = "a background task belongs to a conversation: the client must send the X-Conversation-Id header";
                return false;
            }
            if (task.status != .running) {
                reason.* = "the command already finished";
                return false;
            }
            evicted = self.makeRoom(task.conv_id) catch |e| {
                if (e == error.OutOfMemory) return e;
                reason.* = common_chat.exception.what(e);
                return false;
            };
            task.attached.store(false, .seq_cst);
            task.deadline_ms.store(0, .seq_cst); // a detached task has no timeout
        }
        if (evicted) |e| {
            join(e);
            e.release();
        }
        try self.notifyEvent("task_started", task, json.Value.emptyObject());
        return true;
    }

    /// Ports `tools_tasks`'s `get` (server-tools.cpp:1856 @1579b0254): a task of
    /// the conversation, attached ones only when asked for, to detach them.
    ///
    /// Return: a reference the caller releases, or null.
    fn get(self: *Tasks, id: c_int, conv_id: []const u8, include_attached: bool) ?*Task {
        self.mutex.lock();
        defer self.mutex.unlock();
        for (self.tasks.items) |t| {
            if (t.id == id and std.mem.eql(u8, t.conv_id, conv_id) and (include_attached or !t.attached.load(.seq_cst))) {
                return t.acquire();
            }
        }
        return null;
    }

    /// Ports `tools_tasks`'s `list` (server-tools.cpp:1866 @1579b0254): the
    /// detached tasks of these conversations.
    ///
    /// Return: owned by `a`.
    fn list(self: *Tasks, a: std.mem.Allocator, conv_ids: []const []const u8) !json.Value {
        self.mutex.lock();
        defer self.mutex.unlock();
        var result = json.Value.emptyArray();
        for (self.tasks.items) |t| {
            if (!t.attached.load(.seq_cst) and containsString(conv_ids, t.conv_id)) {
                try result.pushBack(a, try t.toJson(a));
            }
        }
        return result;
    }

    /// Ports `tools_tasks`'s `to_json` (server-tools.cpp:1877 @1579b0254).
    ///
    /// Return: owned by `a`.
    fn toJson(self: *Tasks, a: std.mem.Allocator, task: *Task) !json.Value {
        self.mutex.lock();
        defer self.mutex.unlock();
        return task.toJson(a);
    }

    /// Ports `tools_tasks`'s `is_attached` (server-tools.cpp:1883 @1579b0254):
    /// lock free, so it can be checked while holding the lock of the task
    /// output.
    fn isAttached(_: *const Tasks, task: *const Task) bool {
        return task.attached.load(.seq_cst);
    }

    /// Ports `tools_tasks`'s `read_for_model` (server-tools.cpp:1888 @1579b0254):
    /// the output the model has not read yet, marked as read.
    fn readForModel(self: *Tasks, a: std.mem.Allocator, task: *Task) !TaskRead {
        var from: usize = undefined;
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            from = task.model_offset;
        }
        const r = try taskReadOutput(a, task, from, task_read_max_bytes);
        self.mutex.lock();
        defer self.mutex.unlock();
        task.model_offset = r.next;
        return r;
    }

    /// Ports `tools_tasks`'s `mark_read` (server-tools.cpp:1900 @1579b0254).
    fn markRead(self: *Tasks, task: *Task, offset: usize) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        task.model_offset = offset;
    }

    /// Ports `tools_tasks`'s `stop` (server-tools.cpp:1906 @1579b0254): stops
    /// the task and waits for its job to end.
    fn stopTask(_: *Tasks, task: *Task) void {
        task.stop.store(true, .seq_cst);
        join(task);
    }

    /// Ports `tools_tasks`'s `remove` (server-tools.cpp:1912 @1579b0254): drops a
    /// finished attached task, once its exec has its result.
    fn remove(self: *Tasks, task: *Task) void {
        {
            self.mutex.lock();
            defer self.mutex.unlock();
            var w: usize = 0;
            for (self.tasks.items) |t| {
                if (t == task) {
                    t.release(); // the caller still holds one
                } else {
                    self.tasks.items[w] = t;
                    w += 1;
                }
            }
            self.tasks.shrinkRetainingCapacity(w);
        }
        join(task);
    }

    /// Ports `tools_tasks`'s `new_id` (server-tools.cpp:1932 @1579b0254): a
    /// random id, so a client can not guess the tasks of another
    /// conversation. `std::uniform_int_distribution<int>(1, INT_MAX)` over a
    /// `std::mt19937` is libc++'s one-word draw: the low 31 bits, again until
    /// below `INT_MAX`, plus one.
    fn newId(self: *Tasks) i32 {
        while (true) {
            var u: u32 = self.rng.next() & 0x7fffffff;
            while (u >= 0x7fffffff) u = self.rng.next() & 0x7fffffff;
            const id: i32 = @intCast(u + 1);
            var taken = false;
            for (self.tasks.items) |t| taken = taken or t.id == id;
            if (!taken) {
                return id;
            }
        }
    }

    /// Ports `tools_tasks`'s `join` (server-tools.cpp:1942 @1579b0254).
    fn join(task: *Task) void {
        task.pump_mutex.lock();
        defer task.pump_mutex.unlock();
        if (task.pump) |t| {
            t.join();
            task.pump = null;
        }
    }

    /// Ports `tools_tasks`'s `make_room` (server-tools.cpp:1950 @1579b0254):
    /// room for one more detached task of `conv_id`, evicting the oldest
    /// finished one when needed; under `mutex`.
    ///
    /// Return: the evicted task, whose registry reference the caller now
    /// holds, or null.
    fn makeRoom(self: *Tasks, conv_id: []const u8) !?*Task {
        var running_in_conv: usize = 0;
        var detached: usize = 0;
        for (self.tasks.items) |t| {
            if (t.attached.load(.seq_cst)) {
                continue;
            }
            detached += 1;
            if (std.mem.eql(u8, t.conv_id, conv_id) and t.status == .running) {
                running_in_conv += 1;
            }
        }
        if (running_in_conv >= tasks_max_per_conv) {
            return common_chat.exception.throw(error.RuntimeError, "this conversation already runs {d} background tasks, stop one first", .{tasks_max_per_conv});
        }
        if (detached < tasks_max) {
            return null;
        }
        for (self.tasks.items, 0..) |t, i| {
            if (!t.attached.load(.seq_cst) and t.status != .running) {
                return self.tasks.orderedRemove(i);
            }
        }
        return common_chat.exception.throw(error.RuntimeError, "the server already runs {d} background tasks", .{tasks_max});
    }

    /// Ports `tools_tasks`'s `notify_event` (server-tools.cpp:1979 @1579b0254):
    /// one event to every client of the task events.
    ///
    /// Parameters:
    /// - `data`: an object, the event's other fields; consumed.
    fn notifyEvent(self: *Tasks, event: []const u8, task: *Task, data: json.Value) !void {
        const gpa = std.heap.c_allocator;
        const result = gpa.create(TaskEvent) catch |e| {
            var d = data;
            d.deinit(gpa);
            return e;
        };
        result.* = .{ .data = data };
        {
            errdefer result.destroy(gpa);
            const d = &result.data;
            try d.set(gpa, "event", try json.Value.initString(gpa, event));
            try d.set(gpa, "conv_id", try json.Value.initString(gpa, task.conv_id));
            if (std.mem.eql(u8, event, "task_output")) {
                try d.set(gpa, "id", .{ .number_integer = task.id });
            } else {
                try d.set(gpa, "task", try self.toJson(gpa, task));
            }
        }
        try self.events.broadcast(result); // takes it, even on error
    }

    /// A throw out of the pump's thread, which upstream's `run_task` does not
    /// catch: `std::terminate`, with libc++abi's message on stderr.
    ///
    /// Parameters:
    /// - `err`: the error `notify_event` threw.
    ///
    /// Return: never.
    fn uncaught(err: anyerror) noreturn {
        const out = stdlib.stdio.stderr();
        out.write("libc++abi: terminating due to uncaught exception: ");
        out.write(common_chat.exception.what(err));
        out.write("\n");
        out.flush();
        std.process.abort();
    }

    /// Ports `tools_tasks`'s `run_task` (server-tools.cpp:1992 @1579b0254): the
    /// pump, on a thread of its own: runs the job, keeps its output and
    /// tells the clients.
    const Pump = struct {
        tasks: *Tasks,
        task: *Task, // the lambda's shared_ptr
        args: [][]u8,
        last_event: i64 = 0, // steady clock, ns
        dirty: bool = false,

        // one output event per detached task at most every task_output_event_ms, the reader fetches the rest by offset
        fn flush(self: *Pump, force: bool) void {
            const now = stdlib.clock.steadyNs();
            if (self.dirty and (force or now - self.last_event >= task_output_event_ms * std.time.ns_per_ms) and !self.tasks.isAttached(self.task)) {
                self.dirty = false;
                self.last_event = now;
                var data = json.Value.emptyObject();
                data.set(std.heap.c_allocator, "offset", .{ .number_unsigned = self.task.output.totalSize() }) catch return;
                self.tasks.notifyEvent("task_output", self.task, data) catch |err| switch (err) {
                    error.OutOfMemory => {},
                    else => uncaught(err),
                };
            }
        }

        fn sink(ctx: *anyopaque, buf: []const u8) bool {
            const self: *Pump = @ptrCast(@alignCast(ctx));
            _ = self.task.output.append(buf) catch |err| switch (err) {
                error.OutOfMemory => {},
            };
            self.dirty = true;
            self.flush(false);
            return true;
        }

        fn shouldStop(ctx: ?*anyopaque) bool {
            const self: *Pump = @ptrCast(@alignCast(ctx.?));
            const task = self.task;
            self.flush(false);
            const deadline = task.deadline_ms.load(.seq_cst);
            if (deadline > 0 and taskNowMs() >= deadline) {
                var reason: []const u8 = "";
                if (!task.detach_at_deadline or !(self.tasks.detach(task, &reason) catch false)) {
                    self.tasks.mutex.lock();
                    defer self.tasks.mutex.unlock();
                    task.timed_out = true;
                    return true;
                }
            }
            return task.stop.load(.seq_cst);
        }

        fn run(pump_in: Pump) void {
            var self = pump_in;
            const task = self.task;
            defer {
                for (self.args) |s| std.heap.c_allocator.free(s);
                std.heap.c_allocator.free(self.args);
                task.release();
            }
            var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            defer arena.deinit();

            const args: []const []const u8 = self.args;
            const job = runJob(arena.allocator(), args, true, task.cwd, null, 0, .{ .ctx = &self, .f = sink }, .{ .ctx = &self, .f = shouldStop }) catch JobResult{};
            if (!job.spawned) {
                const msg = "failed to spawn process";
                _ = task.output.append(msg) catch |err| switch (err) {
                    error.OutOfMemory => {},
                };
                self.dirty = true;
            }
            self.flush(true);
            var attached: bool = undefined;
            {
                self.tasks.mutex.lock();
                defer self.tasks.mutex.unlock();
                task.status = if (task.timed_out or !task.stop.load(.seq_cst)) .exited else .stopped;
                task.exit_code = job.exit_code;
                attached = task.attached.load(.seq_cst);
            }
            task.output.finalize();
            if (!attached) {
                self.tasks.notifyEvent("task_exited", task, json.Value.emptyObject()) catch |err| switch (err) {
                    error.OutOfMemory => {},
                    else => uncaught(err),
                };
            }
        }
    };
};

/// `conv_ids.count(id)` over the handful of ids a request names.
fn containsString(set: []const []const u8, s: []const u8) bool {
    for (set) |x| {
        if (std.mem.eql(u8, x, s)) return true;
    }
    return false;
}

/// Ports `tools_task_conv_id` (server-tools.cpp:2047 @1579b0254): a
/// conversation keeps its tasks when the user switches model:
/// `"<conv>::<model>"` is keyed on `<conv>`.
fn taskConvId(conv_id: []const u8) []const u8 {
    return conv_id[0 .. std.mem.find(u8, conv_id, "::") orelse conv_id.len];
}

/// Ports `tools_task_report` (server-tools.cpp:2052 @1579b0254): the text a
/// model reads for a task, its new output, then its state.
///
/// Return: owned by `a`.
fn taskReport(a: std.mem.Allocator, r: TaskRead, task: *const json.Value) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    if (r.skipped > 0) {
        try text.print(a, "[{d} bytes skipped]\n", .{r.skipped});
    }
    try text.appendSlice(a, r.text); // console_output_to_utf8: the identity off Windows
    if (text.items.len != 0 and text.items[text.items.len - 1] != '\n') {
        try text.append(a, '\n');
    }
    const id = try (try task.at("id")).get(c_int);
    const status = try (try task.at("status")).get([]const u8);
    if (std.mem.eql(u8, status, "running")) {
        try text.print(a, "[background task {d} running]", .{id});
    } else {
        try text.print(a, "[background task {d} {s}, exit code: {d}]", .{ id, status, try (try task.at("exit_code")).get(c_int) });
    }
    return text.items;
}

/// Ports `server_tool_exec_shell_command`'s `invoke` (server-tools.cpp:2113 @1579b0254):
/// `sh -c` with a timeout and an output cap, run as a task the call waits
/// for (in an isolate, directly); with a stream, its `exec_id` first, each
/// chunk as it comes and the exit code last.
fn invokeExecShellCommand(self: *const Tool, a: std.mem.Allocator, params: *const json.Value, st: ?*const Stream, should_stop: ?mod.mcp.StopFn) !json.Value {
    const command = try atString(params, "command");
    var timeout = mod.common.jsonValue(params, "timeout", c_int, 10);
    var max_output: usize = @bitCast(@as(isize, mod.common.jsonValue(params, "max_output_size", c_int, @intCast(exec_shell_command_max_output_size))));

    timeout = @min(timeout, exec_shell_command_max_timeout);
    max_output = @min(max_output, exec_shell_command_max_output_size);

    // an isolate is always POSIX regardless of host OS, so it always gets `sh -c`
    // (the `_WIN32` arm's `cmd /d /s /c "<command>"` is not ported, see the file's doc comment)
    const args = [_][]const u8{ "sh", "-c", command };

    const conv_id = mod.common.jsonValue(params, "conversation_id", []const u8, "");
    const background = mod.common.jsonValue(params, "background", bool, false);

    // a tools runtime runs the command in an isolate, where a task can not follow it
    if (mod.common.jsonValue(params, "runtime", []const u8, "").len != 0) {
        if (background) {
            return errorObj(a, "background tasks do not run in a tools runtime yet");
        }
        return runInRuntime(a, &args, params, max_output, timeout, st, should_stop);
    }
    if (background and conv_id.len == 0) {
        return errorObj(a, "a background task belongs to a conversation: the client must send the X-Conversation-Id header");
    }

    const tasks = self.tasks.?;
    // a background command has no timeout, its deadline only moves it to the background
    const after = std.math.clamp(mod.common.jsonValue(params, "background_after_seconds", c_int, task_background_after), 0, exec_shell_command_max_timeout);
    const task = tasks.start(&args, conv_id, params, background, if (background) after else timeout) catch |e| {
        return errorObj(a, common_chat.exception.what(e));
    };
    defer task.release();
    if (st) |s| {
        var data = mod.common.Obj.init(std.heap.c_allocator);
        try data.put("exec_id", task.id);
        try s.pushData(data.done());
    }
    return waitAttached(tasks, a, task, max_output, st, should_stop);
}

/// Ports `server_tool_exec_shell_command`'s `run_in_runtime`
/// (server-tools.cpp:2159 @1579b0254): the command in the isolate the
/// `runtime` names, with its own supervisory timeout.
fn runInRuntime(a: std.mem.Allocator, args: []const []const u8, params: *const json.Value, max_output: usize, timeout: c_int, st: ?*const Stream, should_stop: ?mod.mcp.StopFn) !json.Value {
    const io = try makeToolsIo(a, params);

    if (st) |s| {
        const Cb = struct {
            fn f(ctx: *anyopaque, chunk: []const u8) bool {
                const stream: *const Stream = @ptrCast(@alignCast(ctx));
                stream.push(chunk) catch |err| switch (err) {
                    error.OutOfMemory => {},
                };
                return stream.isAlive();
            }
            fn gone(ctx: ?*anyopaque) bool {
                const stream: *const Stream = @ptrCast(@alignCast(ctx.?));
                return !stream.isAlive();
            }
        };
        const res = try io.run(a, args, max_output, timeout, .{ .ctx = @constCast(s), .f = Cb.f }, .{ .ctx = @constCast(s), .f = Cb.gone });
        if (!s.isAlive()) return .null;
        var tail = try std.fmt.allocPrint(a, "\n[exit code: {d}]", .{res.exit_code});
        if (res.timed_out) tail = try std.mem.concat(a, u8, &.{ tail, " [exit due to timed out]" });
        try s.push(tail);
        return .null;
    }

    const res = try io.run(a, args, max_output, timeout, null, should_stop);

    var text_output = try std.fmt.allocPrint(a, "{s}\n[exit code: {d}]", .{ res.output, res.exit_code });
    if (res.timed_out) text_output = try std.mem.concat(a, u8, &.{ text_output, " [exit due to timed out]" });

    return plainText(a, text_output);
}

/// Ports `server_tool_exec_shell_command`'s `wait_attached`
/// (server-tools.cpp:2193 @1579b0254): waits for the command of an attached
/// task, streaming its output, until it ends, the client leaves, or it is
/// moved to the background.
fn waitAttached(tasks: *Tasks, a: std.mem.Allocator, task: *Task, max_output: usize, st: ?*const Stream, should_stop: ?mod.mcp.StopFn) !json.Value {
    const Wait = struct {
        const Self = @This();
        tasks: *Tasks,
        task: *Task,
        st: ?*const Stream,
        should_stop: ?mod.mcp.StopFn,
        out: SubprocessOutput,
        consumed: usize = 0,

        fn clientGone(self: *const @This()) bool {
            if (self.st) |s| return !s.isAlive();
            return if (self.should_stop) |f| f.call() else false;
        }

        fn onChunk(ctx: *anyopaque, chunk: []const u8) bool {
            const stream: *const Stream = @ptrCast(@alignCast(ctx));
            stream.push(chunk) catch |err| switch (err) {
                error.OutOfMemory => {},
            };
            return stream.isAlive();
        }

        // `read_from`'s sink and stop, as the session calls them
        const SinkFn = struct {
            w: *Self,
            pub fn call(self: SinkFn, chunk: []const u8) !bool {
                try self.w.out.add(chunk);
                self.w.consumed += chunk.len;
                return true;
            }
        };
        const StopFn = struct {
            w: *Self,
            pub fn call(self: StopFn) bool {
                return !self.w.tasks.isAttached(self.w.task) or self.w.clientGone();
            }
        };
    };
    var w: Wait = .{
        .tasks = tasks,
        .task = task,
        .st = st,
        .should_stop = should_stop,
        .out = .{ .a = a, .max_output = max_output, .on_chunk = if (st) |s| .{ .ctx = @constCast(s), .f = Wait.onChunk } else null },
    };
    _ = try task.output.readFrom(0, Wait.SinkFn{ .w = &w }, Wait.StopFn{ .w = &w });

    var text: []const u8 = w.out.text.items; // console_output_to_utf8: the identity off Windows
    if (w.out.truncated) {
        text = try std.mem.concat(a, u8, &.{ text, "\n[output truncated]" });
    }
    if (!tasks.isAttached(task)) {
        tasks.markRead(task, w.consumed);
        const tail = try std.fmt.allocPrint(a, "\n[moved to the background as task {d}: read its output and stop it with background_task]", .{task.id});
        if (st) |s| {
            try s.push(tail);
            return .null;
        }
        var o = mod.common.Obj.init(a);
        try o.put("plain_text_response", try std.mem.concat(a, u8, &.{ text, tail }));
        try o.put("task_id", task.id);
        return o.done();
    }
    if (!task.output.isDone()) {
        // the client left: a background command still moves to the background, any other is stopped
        var reason: []const u8 = "";
        if (!task.detach_at_deadline or !try tasks.detach(task, &reason)) {
            tasks.stopTask(task);
            tasks.remove(task);
        }
        return .null;
    }

    const result = try tasks.toJson(a, task);
    tasks.remove(task);
    var tail = try std.fmt.allocPrint(a, "\n[exit code: {d}]", .{try (try result.at("exit_code")).get(c_int)});
    if (result.contains("timed_out")) {
        tail = try std.mem.concat(a, u8, &.{ tail, " [exit due to timed out]" });
    }
    if (st) |s| {
        try s.push(tail);
        return .null;
    }
    return plainText(a, try std.mem.concat(a, u8, &.{ text, tail }));
}

/// Ports `server_tool_background_task`'s `invoke` (server-tools.cpp:2281 @1579b0254):
/// lists, reads and stops the background tasks of the conversation.
fn invokeBackgroundTask(self: *const Tool, a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const tasks = self.tasks.?;
    const conv_id = mod.common.jsonValue(params, "conversation_id", []const u8, "");
    if (conv_id.len == 0) {
        return errorObj(a, "background tasks belong to a conversation: the client must send the X-Conversation-Id header");
    }
    const action = try atString(params, "action");

    if (std.mem.eql(u8, action, "list")) {
        var text: std.ArrayList(u8) = .empty;
        const all = try tasks.list(a, &.{conv_id});
        for (all.array.items) |*t| {
            try text.print(a, "{d}: {s}", .{ try (try t.at("id")).get(c_int), try (try t.at("status")).get([]const u8) });
            if (t.contains("exit_code")) {
                try text.print(a, " (exit code: {d})", .{try (try t.at("exit_code")).get(c_int)});
            }
            try text.print(a, ", {s}\n", .{try (try t.at("command")).get([]const u8)});
        }
        return plainText(a, if (text.items.len == 0) "no background task" else text.items);
    }

    const task = tasks.get(mod.common.jsonValue(params, "task_id", c_int, 0), conv_id, false) orelse {
        return errorObj(a, "no such background task in this conversation");
    };
    defer task.release();
    if (std.mem.eql(u8, action, "stop")) {
        tasks.stopTask(task);
    } else if (!std.mem.eql(u8, action, "output")) {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "unknown action: ", action }));
    }
    // clang evaluates the arguments left to right: the read, then the state
    const r = try tasks.readForModel(a, task);
    var state = try tasks.toJson(a, task);
    return plainText(a, try taskReport(a, r, &state));
}

/// Ports `server_tool_write_file`'s `invoke` (server-tools.cpp:2343 @1579b0254).
fn invokeWriteFile(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const path = try atString(params, "path");
    const content = try atString(params, "content");

    const io = try makeToolsIo(a, params);
    if (!try io.writeFile(a, path, content)) {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "failed to write file: ", path }));
    }

    var o = mod.common.Obj.init(a);
    try o.put("result", "file written successfully");
    try o.put("path", path);
    try o.put("bytes", @as(usize, content.len));
    return o.done();
}

/// Ports `server_tool_edit_file`'s `matched_edit` (server-tools.cpp:2591 @1579b0254).
const MatchedEdit = struct {
    edit_index: usize,
    match_index: usize, // offset into the "base content"
    match_length: usize,
    new_text: []const u8,
};

/// `std::string::npos`.
const npos = std.math.maxInt(usize);

/// `s.substr(pos, n)`: throws `std::out_of_range` past the end.
fn substr(s: []const u8, pos: usize, n: usize) ![]const u8 {
    if (pos > s.len) return common_chat.exception.throw(error.RuntimeError, "basic_string", .{});
    return s[pos..@min(s.len, pos +| n)];
}

/// `s.find(needle)`, or `npos`.
fn find(s: []const u8, needle: []const u8) usize {
    return std.mem.find(u8, s, needle) orelse npos;
}

/// Ports `server_tool_edit_file`'s `normalize_line_for_fuzzy_match`
/// (server-tools.cpp:2491 @1579b0254): trailing whitespace stripped, smart quotes,
/// dashes and spaces made ASCII.
fn normalizeLineForFuzzyMatch(a: std.mem.Allocator, line: []const u8) ![]const u8 {
    var end = line.len;
    while (end > 0 and (line[end - 1] == ' ' or line[end - 1] == '\t' or line[end - 1] == '\r')) end -= 1;
    var s: []const u8 = line[0..end];

    // smart single quotes -> '
    for ([_]u8{ 0x98, 0x99, 0x9A, 0x9B }) |b| s = try stdlib.strings.replaceAll(a, s, &.{ 0xE2, 0x80, b }, "'");
    // smart double quotes -> "
    for ([_]u8{ 0x9C, 0x9D, 0x9E, 0x9F }) |b| s = try stdlib.strings.replaceAll(a, s, &.{ 0xE2, 0x80, b }, "\"");
    // various dashes -> -
    var b: u8 = 0x90;
    while (b <= 0x95) : (b += 1) s = try stdlib.strings.replaceAll(a, s, &.{ 0xE2, 0x80, b }, "-");
    s = try stdlib.strings.replaceAll(a, s, "\xE2\x88\x92", "-"); // minus sign
    // special spaces -> ' '
    s = try stdlib.strings.replaceAll(a, s, "\xC2\xA0", " "); // no-break space
    b = 0x82;
    while (b <= 0x8A) : (b += 1) s = try stdlib.strings.replaceAll(a, s, &.{ 0xE2, 0x80, b }, " ");
    s = try stdlib.strings.replaceAll(a, s, "\xE2\x80\xAF", " "); // narrow no-break space
    s = try stdlib.strings.replaceAll(a, s, "\xE2\x81\x9F", " "); // medium mathematical space
    s = try stdlib.strings.replaceAll(a, s, "\xE3\x80\x80", " "); // ideographic space
    return s;
}

/// Ports `server_tool_edit_file`'s `normalize_for_fuzzy_match` (server-tools.cpp:2533 @1579b0254):
/// every line normalized, line count and positions kept.
fn normalizeForFuzzyMatch(a: std.mem.Allocator, content: []const u8) ![]const u8 {
    var result: std.ArrayList(u8) = .empty;
    var start: usize = 0;
    while (true) {
        const nl = std.mem.findScalarPos(u8, content, start, '\n');
        const line = if (nl) |n| content[start..n] else content[start..];
        try result.appendSlice(a, try normalizeLineForFuzzyMatch(a, line));
        const n = nl orelse break;
        try result.append(a, '\n');
        start = n + 1;
    }
    return result.items;
}

/// Ports `server_tool_edit_file`'s `split_lines_with_endings` (server-tools.cpp:2550 @1579b0254).
fn splitLinesWithEndings(a: std.mem.Allocator, content: []const u8) !std.ArrayList([]const u8) {
    var lines: std.ArrayList([]const u8) = .empty;
    var start: usize = 0;
    while (start < content.len) {
        const nl = std.mem.findScalarPos(u8, content, start, '\n') orelse {
            try lines.append(a, content[start..]);
            break;
        };
        try lines.append(a, content[start .. nl + 1]);
        start = nl + 1;
    }
    return lines;
}

/// Ports `server_tool_edit_file`'s `line_span` (server-tools.cpp:2565 @1579b0254).
const LineSpan = struct { start: usize, end: usize };

/// Ports `server_tool_edit_file`'s `get_line_spans` (server-tools.cpp:2570 @1579b0254).
fn getLineSpans(a: std.mem.Allocator, content: []const u8) !std.ArrayList(LineSpan) {
    var spans: std.ArrayList(LineSpan) = .empty;
    var offset: usize = 0;
    for ((try splitLinesWithEndings(a, content)).items) |line| {
        try spans.append(a, .{ .start = offset, .end = offset + line.len });
        offset += line.len;
    }
    return spans;
}

/// Ports `server_tool_edit_file`'s `count_occurrences` (server-tools.cpp:2581 @1579b0254):
/// non-overlapping.
fn countOccurrences(content: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.findPos(u8, content, pos, needle)) |p| {
        count += 1;
        pos = p + needle.len;
    }
    return count;
}

/// Ports `server_tool_edit_file`'s `apply_replacements` (server-tools.cpp:2599 @1579b0254):
/// sorted, non-overlapping replacements applied from the back.
fn applyReplacements(a: std.mem.Allocator, content: []const u8, replacements: []const MatchedEdit, offset: usize) ![]const u8 {
    var result = content;
    var i = replacements.len;
    while (i > 0) {
        i -= 1;
        const it = replacements[i];
        const local_index = it.match_index -% offset;
        result = try std.mem.concat(a, u8, &.{ try substr(result, 0, local_index), it.new_text, try substr(result, local_index +% it.match_length, npos) });
    }
    return result;
}

/// Ports `server_tool_edit_file`'s `get_replacement_line_range` (server-tools.cpp:2612 @1579b0254):
/// a replacement's byte range widened to the lines it touches.
fn getReplacementLineRange(lines: []const LineSpan, match_index: usize, match_length: usize, out_start_line: *usize, out_end_line: *usize) bool {
    const replacement_start = match_index;
    const replacement_end = match_index +% match_length;

    var start_line: usize = npos;
    for (lines, 0..) |l, i| {
        if (replacement_start >= l.start and replacement_start < l.end) {
            start_line = i;
            break;
        }
    }
    if (start_line == npos) return false;

    var end_line = start_line;
    while (end_line < lines.len and lines[end_line].end < replacement_end) end_line += 1;
    if (end_line >= lines.len) return false;

    out_start_line.* = start_line;
    out_end_line.* = end_line + 1;
    return true;
}

/// Ports `server_tool_edit_file`'s `apply_replacements_preserving_unchanged_lines`
/// (server-tools.cpp:2640 @1579b0254): as `apply_replacements`, but untouched
/// lines come from the original content.
fn applyReplacementsPreservingUnchangedLines(a: std.mem.Allocator, original_content: []const u8, base_content: []const u8, replacements: []const MatchedEdit) ![]const u8 {
    const original_lines = (try splitLinesWithEndings(a, original_content)).items;
    const base_lines = (try getLineSpans(a, base_content)).items;

    const Group = struct {
        start_line: usize,
        end_line: usize, // exclusive
        reps: std.ArrayList(MatchedEdit),
    };
    var groups: std.ArrayList(Group) = .empty;

    for (replacements) |rep| {
        var start_line: usize = 0;
        var end_line: usize = 0;
        _ = getReplacementLineRange(base_lines, rep.match_index, rep.match_length, &start_line, &end_line);
        if (groups.items.len != 0 and start_line < groups.items[groups.items.len - 1].end_line) {
            const g = &groups.items[groups.items.len - 1];
            g.end_line = @max(g.end_line, end_line);
            try g.reps.append(a, rep);
        } else {
            var reps: std.ArrayList(MatchedEdit) = .empty;
            try reps.append(a, rep);
            try groups.append(a, .{ .start_line = start_line, .end_line = end_line, .reps = reps });
        }
    }

    var original_line_index: usize = 0;
    var result: std.ArrayList(u8) = .empty;
    for (groups.items) |g| {
        var i = original_line_index;
        while (i < g.start_line) : (i += 1) try result.appendSlice(a, original_lines[i]);

        const group_start_offset = base_lines[g.start_line].start;
        const group_end_offset = base_lines[g.end_line -% 1].end;
        const slice = try substr(base_content, group_start_offset, group_end_offset -% group_start_offset);
        try result.appendSlice(a, try applyReplacements(a, slice, g.reps.items, group_start_offset));

        original_line_index = g.end_line;
    }
    var i = original_line_index;
    while (i < original_lines.len) : (i += 1) try result.appendSlice(a, original_lines[i]);

    return result.items;
}

/// Ports `server_tool_edit_file`'s `invoke` (server-tools.cpp:2400 @1579b0254): every
/// edit matched against the original content, exactly or -- when any one
/// has no exact match -- after normalizing whitespace and typography.
fn invokeEditFile(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const path = try atString(params, "path");
    const edits_json = try params.at("edits");

    if (!edits_json.isArray() or edits_json.empty()) {
        return errorObj(a, "\"edits\" must be a non-empty array");
    }

    const EditReq = struct { old_text: []const u8, new_text: []const u8 };
    var edits: std.ArrayList(EditReq) = .empty;
    for (edits_json.array.items) |*e| {
        const er: EditReq = .{ .old_text = try atString(e, "old_text"), .new_text = try atString(e, "new_text") };
        if (er.old_text.len == 0) {
            return errorObj(a, try std.fmt.allocPrint(a, "edits[{d}].old_text must not be empty", .{edits.items.len}));
        }
        try edits.append(a, er);
    }

    const io = try makeToolsIo(a, params);
    const original_content = (try io.readFile(a, path)) orelse return errorObj(a, try std.mem.concat(a, u8, &.{ "failed to open file: ", path }));

    // does any old_text need fuzzy matching (no exact match found)?
    var any_fuzzy = false;
    for (edits.items, 0..) |e, i| {
        if (find(original_content, e.old_text) != npos) continue;
        const fuzzy_content = try normalizeForFuzzyMatch(a, original_content);
        const fuzzy_old = try normalizeForFuzzyMatch(a, e.old_text);
        if (find(fuzzy_content, fuzzy_old) == npos) {
            return errorObj(a, try std.fmt.allocPrint(a, "could not find edits[{d}].old_text in {s}, it must match the file's current content exactly", .{ i, path }));
        }
        any_fuzzy = true;
    }

    const base_content = if (any_fuzzy) try normalizeForFuzzyMatch(a, original_content) else original_content;

    // uniqueness check always uses fuzzy-normalized text, so a whitespace-only duplicate still counts
    var matched: std.ArrayList(MatchedEdit) = .empty;
    for (edits.items, 0..) |e, i| {
        const needle = if (any_fuzzy) try normalizeForFuzzyMatch(a, e.old_text) else e.old_text;
        const occurrences = countOccurrences(try normalizeForFuzzyMatch(a, original_content), try normalizeForFuzzyMatch(a, e.old_text));
        if (occurrences > 1) {
            return errorObj(a, try std.fmt.allocPrint(a, "found {d} occurrences of edits[{d}].old_text in {s}, it must be unique", .{ occurrences, i, path }));
        }
        const idx = find(base_content, needle);
        try matched.append(a, .{ .edit_index = i, .match_index = idx, .match_length = needle.len, .new_text = e.new_text });
    }

    const Less = struct {
        fn f(_: void, x: MatchedEdit, y: MatchedEdit) bool {
            return x.match_index < y.match_index;
        }
    };
    stdlib.libcxx.sort(MatchedEdit, matched.items, {}, Less.f);
    var i: usize = 1;
    while (i < matched.items.len) : (i += 1) {
        const prev = matched.items[i - 1];
        if (prev.match_index +% prev.match_length > matched.items[i].match_index) {
            return errorObj(a, try std.fmt.allocPrint(a, "edits[{d}] and edits[{d}] overlap in {s}; merge them into one edit or target disjoint regions", .{ prev.edit_index, matched.items[i].edit_index, path }));
        }
    }

    const new_content = if (any_fuzzy)
        try applyReplacementsPreservingUnchangedLines(a, original_content, base_content, matched.items)
    else
        try applyReplacements(a, base_content, matched.items, 0);

    if (std.mem.eql(u8, new_content, original_content)) {
        return errorObj(a, "no changes made: the replacement(s) produced identical content");
    }

    if (!try io.writeFile(a, path, new_content)) {
        return errorObj(a, try std.mem.concat(a, u8, &.{ "failed to write file: ", path }));
    }

    var o = mod.common.Obj.init(a);
    try o.put("result", "file edited successfully");
    try o.put("path", path);
    try o.put("edits_applied", @as(c_int, @intCast(matched.items.len)));
    return o.done();
}

/// Ports `server_tool_get_info`'s `invoke` (server-tools.cpp:2716 @1579b0254): `uname
/// -a` and the working directory.
fn invokeGetInfo(a: std.mem.Allocator, params: *const json.Value) !json.Value {
    const io = try makeToolsIo(a, params);

    // inside an isolate, we always use the linux command
    const res = try io.run(a, &.{ "uname", "-a" }, get_info_max_output, get_info_timeout, null, null);
    // a failed spawn or a timeout leaves a diagnostic in res.output, which is not an OS name
    const os_info = if (res.exit_code == 0 and !res.timed_out) stdlib.strings.strip(res.output) else "unknown";

    var cwd: []const u8 = mod.common.jsonValue(params, "cwd", []const u8, "");
    if (cwd.len == 0) {
        if (mod.common.jsonValue(params, "runtime", []const u8, "").len == 0) {
            cwd = stdlib.fs.currentPathAlloc(a) orelse "";
        } else {
            const pwd = try io.run(a, &.{"pwd"}, get_info_max_output, get_info_timeout, null, null);
            cwd = if (pwd.exit_code == 0 and !pwd.timed_out) stdlib.strings.strip(pwd.output) else "unknown";
        }
    }

    var o = mod.common.Obj.init(a);
    try o.put("os", os_info);
    try o.put("cwd", cwd);
    return o.done();
}

// -----------------------------------------------------------------------------
// streaming

/// Ports `server_tool_stream_result` (server-tools.cpp:2751 @1579b0254): one chunk of a
/// streamed tool's output, or the end.
pub const StreamResult = struct {
    id: i32 = -1,
    chunk: []u8 = &.{},
    data: json.Value = .null, // fields sent beside the chunk, e.g. the exec_id of a command
    done: bool = false,
    error_msg: []u8 = &.{},

    fn create() !*StreamResult {
        const r = try std.heap.c_allocator.create(StreamResult);
        r.* = .{};
        return r;
    }

    /// What a streamed call's reader gets once the queue is terminated:
    /// upstream's `server_task_result_error`, which the `next` lambda of
    /// `handle_post` refuses with its `GGML_ASSERT(r != nullptr)`.
    /// Nothing terminates this queue.
    pub fn makeTerminated(_: std.mem.Allocator, _: i32) !*StreamResult {
        tools_common.ggml.ggmlAssert(false, "server-tools.cpp", 3174, "r != nullptr");
        unreachable;
    }

    pub fn destroy(self: *StreamResult, al: std.mem.Allocator) void {
        al.free(self.chunk);
        self.data.deinit(std.heap.c_allocator);
        al.free(self.error_msg);
        al.destroy(self);
    }

    /// Ports `server_tool_stream_result`'s `to_json` (server-tools.cpp:2757 @1579b0254).
    fn toJson(self: *const StreamResult, a: std.mem.Allocator) !json.Value {
        var o = mod.common.Obj.init(a);
        if (!self.done) {
            try o.put("chunk", self.chunk);
            if (self.data.isObject()) {
                for (self.data.object.members.items) |m| {
                    try o.put(m.key, try m.value.clone(a));
                }
            }
        } else {
            try o.put("done", true);
            if (self.error_msg.len != 0) try o.put("error", self.error_msg);
        }
        return o.done();
    }
};

/// `server_response` over tool stream results.
pub const ResultQueue = mod.queue.Response(*StreamResult);

/// Ports `server_tools_res` (server-tools.cpp:2791 @1579b0254): a response whose
/// destructor joins the streaming worker and stops waiting for its id.
const ToolsRes = struct {
    base: mod.http.Res,
    worker: ?std.Thread = null,
    qr: ?*ResultQueue = null, // set only for streaming responses
    id: i32 = -1,

    // the stream's state, owned here
    owner: ?*Tools = null,
    worker_arena: ?*std.heap.ArenaAllocator = null,

    const vtable: mod.http.Res.VTable = .{ .on_complete = mod.http.Res.noComplete, .destroy = destroyRes };

    fn create() !*ToolsRes {
        const self = try std.heap.c_allocator.create(ToolsRes);
        self.* = .{ .base = .{ .arena = std.heap.ArenaAllocator.init(std.heap.c_allocator), .vtable = &vtable } };
        return self;
    }

    /// Ports `server_tools_res`'s destructor (server-tools.cpp:2796 @1579b0254).
    fn destroyRes(res: *mod.http.Res) void {
        const self: *ToolsRes = @fieldParentPtr("base", res);
        if (self.worker) |t| t.join();
        if (self.qr) |q| q.removeWaitingTaskId(self.id);
        if (self.worker_arena) |wa| {
            wa.deinit();
            std.heap.c_allocator.destroy(wa);
        }
        self.base.arena.deinit();
        std.heap.c_allocator.destroy(self);
    }
};

// -----------------------------------------------------------------------------
// runtimes

/// Ports `server_tools_runtime` (server-tools.cpp:2858 @1579b0254), and its two
/// subclasses: `server_tools_static_runtime` (server-tools.cpp:2865 @1579b0254), a
/// target that already exists, and `server_tools_container_runtime`
/// (server-tools.cpp:2875 @1579b0254), a container this server spawns and owns.
const Runtime = union(enum) {
    static: []const u8,
    container: *ContainerRuntime,

    /// Ports `server_tools_static_runtime`'s `spec` (server-tools.cpp:2867 @1579b0254)
    /// and `server_tools_container_runtime`'s `spec` (server-tools.cpp:2899 @1579b0254):
    /// the runtime string `make_tools_io` takes, once per tool call.
    ///
    /// Return: owned by `a`.
    fn spec(self: Runtime, a: std.mem.Allocator) ![]const u8 {
        return switch (self) {
            .static => |s| s,
            .container => |c| c.spec(a),
        };
    }

    fn deinit(self: Runtime) void {
        switch (self) {
            .static => |s| std.heap.c_allocator.free(s),
            .container => |c| c.destroy(),
        }
    }
};

/// Ports `server_tools_container_runtime` (server-tools.cpp:2875 @1579b0254): owns
/// the container `--tools-runtime "<engine>:<image>"` names, spawned here
/// and stopped when the server exits.
const ContainerRuntime = struct {
    bin: []const u8,
    image: []const u8,
    container_id: []u8 = &.{},
    proc: stdlib.subproc.Subproc = .{}, // `<engine> run` client that keeps the container alive
    mutex: stdlib.sync.Mutex = .{},

    /// Ports `server_tools_container_runtime`'s constructor (server-tools.cpp:2878 @1579b0254).
    fn create(spec_str: []const u8) !*ContainerRuntime {
        const parsed = ContainerSpec.parse(spec_str) orelse
            return common_chat.exception.throw(error.RuntimeError, "unknown --tools-runtime option: {s}", .{spec_str});
        if (parsed.arg.len == 0) {
            return common_chat.exception.throw(error.RuntimeError, "--tools-runtime {s}:<image> requires an image name", .{parsed.bin});
        }
        const self = try std.heap.c_allocator.create(ContainerRuntime);
        self.* = .{ .bin = parsed.bin, .image = try std.heap.c_allocator.dupe(u8, parsed.arg) };
        self.spawn() catch |e| {
            std.heap.c_allocator.free(self.image);
            std.heap.c_allocator.destroy(self);
            return e;
        };
        return self;
    }

    /// Ports `server_tools_container_runtime`'s destructor (server-tools.cpp:2892 @1579b0254): closing stdin signals
    /// the container's shell to exit; `--rm` then removes it.
    fn destroy(self: *ContainerRuntime) void {
        self.proc.closeStdin();
        _ = self.proc.join();
        self.proc.deinit();
        std.heap.c_allocator.free(self.container_id);
        std.heap.c_allocator.free(self.image);
        std.heap.c_allocator.destroy(self);
    }

    /// Ports `server_tools_container_runtime`'s `spec` (server-tools.cpp:2899 @1579b0254):
    /// respawns a container that died on its own.
    fn spec(self: *ContainerRuntime, a: std.mem.Allocator) ![]const u8 {
        self.mutex.lock();
        defer self.mutex.unlock();
        if (!self.proc.alive()) {
            const b = mod.common.dupZ(self.bin);
            defer mod.common.freeZ(b);
            const c = mod.common.dupZ(self.container_id);
            defer mod.common.freeZ(c);
            mod.common.srv(.wrn, "spec", "%s tools runtime container \"%s\" died, respawning\n", .{ b, c });
            try self.spawn();
        }
        return std.mem.concat(a, u8, &.{ self.bin, "-container:", self.container_id });
    }

    /// Ports `server_tools_container_runtime`'s `spawn` (server-tools.cpp:2917 @1579b0254):
    /// `<engine> run --rm -i --cidfile <tmp> <image> sh`, its stdin kept
    /// open so the shell blocks and the container stays up.
    fn spawn(self: *ContainerRuntime) !void {
        // create() writes over the handle it is given, so the previous one is released first
        _ = self.proc.join();

        var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer arena.deinit();
        const a = arena.allocator();
        // `std::hash<std::thread::id>` is libc++'s `pthread_self()`; any
        // number that tells this thread's file from another's will do
        const cidfile = try stdlib.path.join(a, stdlib.fs.tempDirectoryPath(), try std.fmt.allocPrint(a, "llama-tools-runtime-cid-{d}.tmp", .{std.Thread.getCurrentId()}));
        _ = stdlib.fs.remove(cidfile);

        const args = [_][]const u8{ self.bin, "run", "--rm", "-i", "--cidfile", cidfile, self.image, "sh" };
        const options = stdlib.subproc.option_no_window | stdlib.subproc.option_inherit_environment | stdlib.subproc.option_search_user_path;
        if (!self.proc.create(&args, options, &.{}, null)) {
            return common_chat.exception.throw(error.RuntimeError, "failed to spawn {s} container for tools runtime (image: {s})", .{ self.bin, self.image });
        }

        var cid: []const u8 = "";
        var i: usize = 0;
        while (i < 100 and cid.len == 0) : (i += 1) {
            if (stdlib.file.readStream(stdlib.file.defaultIo(), a, cidfile) catch null) |text| {
                cid = if (std.mem.findScalar(u8, text, '\n')) |nl| text[0..nl] else text;
            }
            if (cid.len == 0) stdlib.clock.sleepMs(100);
        }
        _ = stdlib.fs.remove(cidfile);
        if (cid.len == 0) {
            self.proc.terminate();
            return common_chat.exception.throw(error.RuntimeError, "timed out waiting for {s} container to start (image: {s})", .{ self.bin, self.image });
        }
        std.heap.c_allocator.free(self.container_id);
        self.container_id = try std.heap.c_allocator.dupe(u8, cid);
    }
};

/// Ports `make_tools_runtime` (server-tools.cpp:3003 @1579b0254): the
/// `"<engine>:<image>"` form owns a container; anything else names an
/// existing target, validated now.
fn makeToolsRuntime(spec_str: []const u8) !Runtime {
    if (ContainerSpec.parse(spec_str)) |parsed| {
        if (!parsed.attach) return .{ .container = try ContainerRuntime.create(spec_str) };
    }
    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
    defer arena.deinit();
    var params = json.Value.emptyObject();
    try params.set(arena.allocator(), "runtime", try json.Value.initString(arena.allocator(), spec_str));
    _ = try makeToolsIo(arena.allocator(), &params); // nothing to own, just reject a bad spec now
    return .{ .static = try std.heap.c_allocator.dupe(u8, spec_str) };
}

// -----------------------------------------------------------------------------
// server_tools

/// Ports `find_tool` (server-tools.cpp:2949 @1579b0254).
/// The built-in tools `build_tools` makes.
const n_builtin = 8;

fn findTool(tools: []const *Tool, name: []const u8, require_stream: bool) !*Tool {
    for (tools) |t| {
        if (std.mem.eql(u8, t.name, name)) {
            if (require_stream and !t.support_stream) {
                return common_chat.exception.throw(error.InvalidArgument, "tool \"{s}\" does not support stream = true", .{name});
            }
            return t;
        }
    }
    return common_chat.exception.throw(error.InvalidArgument, "unknown tool \"{s}\"", .{name});
}

/// Ports `build_tools` (server-tools.cpp:2965 @1579b0254), with each tool's constructor:
/// `server_tool_read_file` (server-tools.cpp:1281 @1579b0254),
/// `server_tool_file_glob_search` (server-tools.cpp:1389 @1579b0254),
/// `server_tool_grep_search` (server-tools.cpp:1504 @1579b0254),
/// `server_tool_exec_shell_command` (server-tools.cpp:2081 @1579b0254),
/// `server_tool_background_task` (server-tools.cpp:2258 @1579b0254),
/// `server_tool_write_file` (server-tools.cpp:2318 @1579b0254),
/// `server_tool_edit_file` (server-tools.cpp:2361 @1579b0254),
/// `server_tool_get_info` (server-tools.cpp:2695 @1579b0254).
fn buildTools(tasks: *Tasks) ![n_builtin]*Tool {
    const all = [n_builtin]Tool{
        .{ .name = "read_file", .display_name = "Read file", .uses_cwd = true, .kind = .read_file },
        .{ .name = "file_glob_search", .display_name = "File search", .uses_cwd = true, .kind = .file_glob_search },
        .{ .name = "grep_search", .display_name = "Grep search", .uses_cwd = true, .kind = .grep_search },
        .{ .name = "exec_shell_command", .display_name = "Execute shell command", .uses_cwd = true, .permission_write = true, .support_stream = true, .kind = .exec_shell_command, .tasks = tasks },
        .{ .name = "background_task", .display_name = "Background task", .kind = .background_task, .tasks = tasks },
        .{ .name = "write_file", .display_name = "Write file", .uses_cwd = true, .permission_write = true, .kind = .write_file },
        .{ .name = "edit_file", .display_name = "Edit file", .uses_cwd = true, .permission_write = true, .kind = .edit_file },
        .{ .name = "get_info", .display_name = "Get Runtime Info", .uses_cwd = true, .kind = .get_info },
    };
    var out: [n_builtin]*Tool = undefined;
    for (all, 0..) |t, i| {
        out[i] = try std.heap.c_allocator.create(Tool);
        out[i].* = t;
    }
    return out;
}

/// Ports `get_header` (server-tools.cpp:2988 @1579b0254) over `str_to_lower`
/// (server-tools.cpp:2982 @1579b0254): the first header whose name matches
/// without case, in the map's order.
fn getHeader(headers: *const mod.http.StringMap, key: []const u8) []const u8 {
    for (headers.entries.items) |h| {
        if (std.ascii.eqlIgnoreCase(h.key, key)) return h.value;
    }
    return "";
}

/// Ports `server_tools` (server-tools.h:39 @1579b0254): the enabled tools,
/// the queue their streams go through, the `--tools-runtime` isolate
/// every call is routed through, and the shell tool's background tasks.
pub const Tools = struct {
    tools: std.ArrayList(*Tool) = .empty,

    // for streaming
    queue_res: ResultQueue,
    res_id: std.atomic.Value(i32) = .init(0),

    // set when --tools-runtime is configured; routes every tool call through an isolate
    runtime: ?Runtime = null,

    // background tasks started by exec_shell_command, stopped with everything they started when this is destroyed
    tasks: ?*Tasks = null,

    /// Ports `server_tools`'s constructor (server-tools.cpp:2998 @1579b0254).
    pub fn init() !Tools {
        return .{ .queue_res = try ResultQueue.init(std.heap.c_allocator) };
    }

    /// Ports `server_tools`'s destructor (server-tools.cpp:2999 @1579b0254), the
    /// members in reverse: the tasks stopped, then the runtime's container.
    pub fn deinit(self: *Tools) void {
        if (self.tasks) |t| t.destroy();
        if (self.runtime) |r| r.deinit();
        for (self.tools.items) |t| {
            if (t.def) |*d| {
                var dd = d.*;
                mod.mcp.freeDef(&dd);
                std.heap.c_allocator.free(t.name);
            }
            std.heap.c_allocator.destroy(t);
        }
        self.tools.deinit(std.heap.c_allocator);
        self.queue_res.deinit();
    }

    /// Ports `server_tools`'s `setup` (server-tools.cpp:3012 @1579b0254): the runtime,
    /// the enabled built-in tools (`all` for every one), then the MCP
    /// servers' tools, skipping a name already taken; then the routes of
    /// the background tasks.
    pub fn setup(self: *Tools, enabled_tools: []const []const u8, mcp_mgr: *mod.mcp.Mcp, tools_runtime: []const u8) !void {
        if (tools_runtime.len != 0) self.runtime = try makeToolsRuntime(tools_runtime);

        if (enabled_tools.len != 0) {
            if (!stdlib.subproc.Subproc.isSupported()) return common_chat.exception.throw(error.RuntimeError, "subprocess is not enabled on this build", .{});

            self.tasks = try Tasks.create();
            var all_tools = try buildTools(self.tasks.?);
            var taken: [n_builtin]bool = @splat(false);
            defer for (all_tools, taken) |t, k| {
                if (!k) std.heap.c_allocator.destroy(t);
            };

            // validate that every requested tool is known
            for (enabled_tools) |name| {
                if (std.mem.eql(u8, name, "all")) continue;
                var known = false;
                for (all_tools) |t| known = known or std.mem.eql(u8, t.name, name);
                if (!known) {
                    var names: std.ArrayList(u8) = .empty;
                    defer names.deinit(std.heap.c_allocator);
                    for (all_tools, 0..) |t, i| {
                        if (i != 0) try names.appendSlice(std.heap.c_allocator, ", ");
                        try names.appendSlice(std.heap.c_allocator, t.name);
                    }
                    return common_chat.exception.throw(error.RuntimeError, "unknown tool \"{s}\". available tools: {s}", .{ name, names.items });
                }
            }

            self.tools.clearRetainingCapacity();
            for (&all_tools, 0..) |t, i| {
                var enabled = false;
                for (enabled_tools) |name| enabled = enabled or std.mem.eql(u8, name, t.name) or std.mem.eql(u8, name, "all");
                if (enabled) {
                    try self.tools.append(std.heap.c_allocator, t);
                    taken[i] = true;
                }
            }
        }

        // append MCP tools, skipping any that collide with a server tool or another MCP tool of the same "<server>_<tool>" name
        if (!mcp_mgr.empty()) {
            var seen_names: std.StringHashMapUnmanaged(void) = .empty;
            defer seen_names.deinit(std.heap.c_allocator);
            for (self.tools.items) |t| try seen_names.put(std.heap.c_allocator, t.name, {});
            var n_added: usize = 0;
            const list = try mcp_mgr.listTools();
            defer if (list.len != 0) std.heap.c_allocator.free(list);
            for (list) |*def| {
                const mcp_name = try std.mem.concat(std.heap.c_allocator, u8, &.{ def.server_name, "_", def.name });
                if (seen_names.contains(mcp_name)) {
                    const n = mod.common.dupZ(mcp_name);
                    defer mod.common.freeZ(n);
                    const s = mod.common.dupZ(def.server_name);
                    defer mod.common.freeZ(s);
                    mod.common.srv(.wrn, "setup", "MCP tool \"%s\" from server \"%s\" collides with an existing tool, skipping\n", .{ n, s });
                    std.heap.c_allocator.free(mcp_name);
                    mod.mcp.freeDef(def);
                    continue;
                }
                try seen_names.put(std.heap.c_allocator, mcp_name, {});
                // Ports `server_mcp_tool`'s constructor (server-tools.cpp:2815 @1579b0254).
                const t = try std.heap.c_allocator.create(Tool);
                t.* = .{
                    .name = mcp_name,
                    .display_name = mcp_name,
                    .kind = .mcp,
                    .server_name = def.server_name,
                    .tool_name = def.name,
                    .def = def.*,
                    .mcp_mgr = mcp_mgr,
                };
                try self.tools.append(std.heap.c_allocator, t);
                n_added += 1;
            }
            if (n_added > 0) mod.common.srv(.inf, "setup", "Added %zu MCP tools\n", .{n_added});
        }
    }

    /// `handle_get`, bound to this.
    pub fn handleGet(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = handleGetImpl };
    }

    /// `handle_post`, bound to this.
    pub fn handlePost(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = handlePostImpl };
    }

    /// `handle_tasks_events`, bound to this.
    pub fn handleTasksEvents(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = tasksEventsImpl };
    }

    /// `handle_tasks_output`, bound to this.
    pub fn handleTasksOutput(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = tasksOutputImpl };
    }

    /// `handle_tasks_create`, bound to this.
    pub fn handleTasksCreate(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = tasksCreateImpl };
    }

    /// `handle_tasks_stop`, bound to this.
    pub fn handleTasksStop(self: *Tools) mod.http.Handler {
        return .{ .ctx = self, .func = tasksStopImpl };
    }

    // `setup_tasks_routes` (server-tools.cpp:3219 @1579b0254) assigns the four
    // lambdas below; here each is a function of its own.

    /// The `res_error` lambda of `setup_tasks_routes`: a JSON error, 404 or
    /// an invalid request.
    fn tasksError(res: *mod.http.Res, status: c_int, msg: []const u8) !*mod.http.Res {
        const a = res.allocator();
        res.status = status;
        var v = try mod.common.formatErrorResponse(a, msg, if (status == 404) .not_found else .invalid_request);
        try res.setData(try mod.common.safeJsonToStr(a, &v));
        return res;
    }

    /// The `find_task` lambda of `setup_tasks_routes`: the task a request
    /// names, only within the conversation it names too.
    ///
    /// Return: a reference the caller releases, or null.
    fn findTask(self: *Tools, req: *const mod.http.Req) ?*Task {
        const tasks = self.tasks orelse return null;
        const id = switch (stdlib.num.stoi(req.getParam("id", ""))) {
            .ok => |v| v,
            else => return null,
        };
        return tasks.get(id, taskConvId(req.getParam("conv_id", "")), false);
    }

    /// Ports `SERVER_TOOL_TASKS_EVENTS_KEEPALIVE_SECS` (server-tools.cpp:3204 @1579b0254).
    const tasks_events_keepalive_secs: c_int = 15;

    /// Ports `tools_tasks_client` (server-tools.cpp:3207 @1579b0254), with the
    /// response it lives in: one SSE client of the task events, waiting on
    /// its own id until the response goes.
    const EventsRes = struct {
        base: mod.http.Res,
        events: *TaskEventQueue,
        id: i32,
        req: *const mod.http.Req,
        conv_ids: []const []const u8 = &.{},
        snapshot: []const u8 = "",

        const vtable: mod.http.Res.VTable = .{ .on_complete = mod.http.Res.noComplete, .destroy = destroyRes };

        /// The client's constructor: waits on `id` from now on.
        fn create(events: *TaskEventQueue, id: i32, req: *const mod.http.Req) !*EventsRes {
            const self = try std.heap.c_allocator.create(EventsRes);
            errdefer std.heap.c_allocator.destroy(self);
            try events.addWaitingTaskId(id);
            self.* = .{ .base = .{ .arena = std.heap.ArenaAllocator.init(std.heap.c_allocator), .vtable = &vtable }, .events = events, .id = id, .req = req };
            return self;
        }

        /// Ports `tools_tasks_client`'s destructor (server-tools.cpp:3214 @1579b0254).
        fn destroyRes(res: *mod.http.Res) void {
            const self: *EventsRes = @fieldParentPtr("base", res);
            self.events.removeWaitingTaskId(self.id);
            self.base.arena.deinit();
            std.heap.c_allocator.destroy(self);
        }

        /// The `next` lambda: the snapshot first, then each event of these
        /// conversations, a keepalive comment when nothing came for a while.
        fn next(ctx: ?*anyopaque, out: *std.ArrayList(u8), al: std.mem.Allocator) anyerror!bool {
            const self: *EventsRes = @ptrCast(@alignCast(ctx.?));
            if (self.snapshot.len != 0) {
                try out.appendSlice(al, self.snapshot);
                self.snapshot = "";
                return true;
            }
            var ids = try mod.queue.IdSet.init(std.heap.c_allocator);
            defer ids.deinit();
            try ids.insert(self.id);
            var idle: c_int = 0;
            while (true) : (idle += 1) {
                const result = self.events.recvWithTimeout(&ids, 1);
                defer if (result) |r| r.destroy(std.heap.c_allocator);
                if (self.req.should_stop.call()) {
                    return false;
                }
                const r = result orelse {
                    if (idle >= tasks_events_keepalive_secs) {
                        try out.appendSlice(al, ": keepalive\n\n");
                        return true;
                    }
                    continue;
                };
                if (containsString(self.conv_ids, mod.common.jsonValue(&r.data, "conv_id", []const u8, ""))) {
                    var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
                    defer arena.deinit();
                    try out.appendSlice(al, "data: ");
                    try out.appendSlice(al, try mod.common.safeJsonToStr(arena.allocator(), &r.data));
                    try out.appendSlice(al, "\n\n");
                    return true;
                }
            }
        }
    };

    /// Ports the `handle_tasks_events` lambda (server-tools.cpp:3242 @1579b0254):
    /// `GET /tools/tasks/events?conv_ids=a,b`, a snapshot of the tasks of
    /// these conversations, then their events. The server only answers for
    /// the conversations it is asked about, it never lists the others.
    fn tasksEventsImpl(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        var scratch = std.heap.ArenaAllocator.init(std.heap.c_allocator);
        defer scratch.deinit();
        var conv_ids: std.ArrayList([]const u8) = .empty;
        const parts = try stdlib.strings.split(scratch.allocator(), req.getParam("conv_ids", ""), ',');
        for (parts.items) |id| {
            // an unordered_set: each id once
            if (id.len != 0 and !containsString(conv_ids.items, taskConvId(id))) {
                try conv_ids.append(scratch.allocator(), taskConvId(id));
            }
        }
        const tasks = self.tasks orelse {
            const res = try mod.http.Res.create(std.heap.c_allocator);
            return tasksError(res, 400, "conv_ids is required");
        };
        if (conv_ids.items.len == 0) {
            const res = try mod.http.Res.create(std.heap.c_allocator);
            return tasksError(res, 400, "conv_ids is required");
        }
        const res = try EventsRes.create(&tasks.events, tasks.next_client_id.fetchAdd(1, .seq_cst), req);
        errdefer res.base.destroy();
        const a = res.base.allocator();
        var ids_owned = try a.alloc([]const u8, conv_ids.items.len);
        for (conv_ids.items, 0..) |id, i| ids_owned[i] = try a.dupe(u8, id);
        res.conv_ids = ids_owned;
        var snap = mod.common.Obj.init(a);
        try snap.put("event", "snapshot");
        try snap.put("tasks", try tasks.list(a, ids_owned));
        const snap_v = snap.done();
        res.snapshot = try std.mem.concat(a, u8, &.{ "data: ", try mod.common.safeJsonToStr(a, &snap_v), "\n\n" });

        res.base.status = 200;
        res.base.content_type = "text/event-stream";
        res.base.next = .{ .ctx = res, .func = EventsRes.next };
        return &res.base;
    }

    /// Ports the `handle_tasks_output` lambda (server-tools.cpp:3287 @1579b0254):
    /// `GET /tools/tasks/output?conv_id=c&id=n&from=offset`, the output of a
    /// task since an offset.
    fn tasksOutputImpl(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        const res = try mod.http.Res.create(std.heap.c_allocator);
        errdefer res.destroy();
        const a = res.allocator();
        const task = self.findTask(req) orelse return tasksError(res, 404, "no such background task in this conversation");
        defer task.release();
        const from: usize = switch (stdlib.num.stoull(req.getParam("from", "0"))) {
            .ok => |v| @intCast(v),
            else => return tasksError(res, 400, "from must be an offset"),
        };
        const r = try taskReadOutput(a, task, from, task_output_max_bytes);
        var data = try self.tasks.?.toJson(a, task);
        try data.set(a, "output", try json.Value.initString(a, r.text)); // console_output_to_utf8: the identity off Windows
        try data.set(a, "next", .{ .number_unsigned = r.next });
        try data.set(a, "skipped", .{ .number_unsigned = r.skipped });
        try res.setData(try mod.common.safeJsonToStr(a, &data));
        return res;
    }

    /// Ports the `handle_tasks_create` lambda (server-tools.cpp:3309 @1579b0254):
    /// `POST /tools/tasks {"conv_id": c, "from_exec_id": n}`, moves a running
    /// command to the background, so its call returns at once.
    fn tasksCreateImpl(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        const res = try mod.http.Res.create(std.heap.c_allocator);
        errdefer res.destroy();
        const a = res.allocator();
        const Body = struct { conv_id: []const u8, exec_id: c_int };
        const parsed: ?Body = parse: {
            const v = json.parse(a, req.body) catch break :parse null;
            const conv_id = (v.at("conv_id") catch break :parse null).get([]const u8) catch break :parse null;
            const exec_id = (v.at("from_exec_id") catch break :parse null).get(c_int) catch break :parse null;
            break :parse Body{ .conv_id = taskConvId(conv_id), .exec_id = exec_id };
        };
        const body = parsed orelse return tasksError(res, 400, "expected a JSON body with conv_id and from_exec_id");
        const tasks = self.tasks orelse return tasksError(res, 404, "no such command in this conversation");
        const task = tasks.get(body.exec_id, body.conv_id, true) orelse return tasksError(res, 404, "no such command in this conversation");
        defer task.release();
        var reason: []const u8 = "";
        if (!try tasks.detach(task, &reason)) {
            return tasksError(res, 400, reason);
        }
        var data = try tasks.toJson(a, task);
        try res.setData(try mod.common.safeJsonToStr(a, &data));
        return res;
    }

    /// Ports the `handle_tasks_stop` lambda (server-tools.cpp:3333 @1579b0254):
    /// `DELETE /tools/tasks?conv_id=c&id=n`, stops a task with everything it
    /// started.
    fn tasksStopImpl(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        const res = try mod.http.Res.create(std.heap.c_allocator);
        errdefer res.destroy();
        const a = res.allocator();
        const task = self.findTask(req) orelse return tasksError(res, 404, "no such background task in this conversation");
        defer task.release();
        self.tasks.?.stopTask(task);
        var data = try self.tasks.?.toJson(a, task);
        try res.setData(try mod.common.safeJsonToStr(a, &data));
        return res;
    }

    /// Ports the `handle_get` lambda (server-tools.cpp:3077 @1579b0254): every tool's
    /// `to_json`.
    fn handleGetImpl(ctx: ?*anyopaque, _: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        const res = try mod.http.Res.create(std.heap.c_allocator);
        errdefer res.destroy();
        const a = res.allocator();
        build: {
            var result = json.Value.emptyArray();
            for (self.tools.items) |t| {
                const v = t.toJson(a) catch |e| {
                    try serverError(res, e);
                    break :build;
                };
                try result.pushBack(a, v);
            }
            try res.setData(try mod.common.safeJsonToStr(a, &result));
        }
        return res;
    }

    /// The handlers' `catch (const std::exception & e)`: logged, 500.
    fn serverError(res: *mod.http.Res, e: anyerror) !void {
        const a = res.allocator();
        const w = common_chat.exception.what(e);
        const wz = try a.dupeSentinel(u8, w, 0);
        mod.common.srv(.err, "operator()", "got exception: %s\n", .{wz.ptr});
        res.status = 500;
        var v = try mod.common.formatErrorResponse(a, w, .server);
        try res.setData(try mod.common.safeJsonToStr(a, &v));
    }

    /// Ports the `handle_post` lambda (server-tools.cpp:3093 @1579b0254): one tool call,
    /// its `cwd`, `runtime`, `conversation_id` and `resp_type` taken from the
    /// `x-tool-cwd`, `x-tool-runtime`, `X-Conversation-Id` and `x-resp-type`
    /// headers and never from the body; streamed through `queue_res` when
    /// asked.
    fn handlePostImpl(ctx: ?*anyopaque, req: *const mod.http.Req) anyerror!*mod.http.Res {
        const self: *Tools = @ptrCast(@alignCast(ctx.?));
        const res = try ToolsRes.create();
        errdefer res.base.destroy();
        const a = res.base.allocator();
        self.post(res, req) catch |e| switch (e) {
            error.JsonError => {
                res.base.status = 400;
                var v = try mod.common.formatErrorResponse(a, json.what(), .invalid_request);
                try res.base.setData(try mod.common.safeJsonToStr(a, &v));
            },
            error.InvalidArgument => {
                res.base.status = 404;
                var v = try mod.common.formatErrorResponse(a, common_chat.exception.what(e), .invalid_request);
                try res.base.setData(try mod.common.safeJsonToStr(a, &v));
            },
            else => try serverError(&res.base, e),
        };
        return &res.base;
    }

    fn post(self: *Tools, res: *ToolsRes, req: *const mod.http.Req) !void {
        const a = res.base.allocator();
        var body = try json.parse(a, req.body);
        const tool_name = try (try body.at("tool")).get([]const u8);
        var params = if (body.contains("params")) try (try body.at("params")).clone(a) else json.Value.emptyObject();
        const stream = try body.value("stream", bool, false);

        // accept x-tool-cwd header to override of the process
        if (params.contains("cwd")) try params.erase(a, "cwd");
        const cwd = getHeader(&req.headers, "x-tool-cwd");
        if (cwd.len != 0) try params.set(a, "cwd", try json.Value.initString(a, cwd));

        // accept x-tool-runtime header to route tool I/O through an isolate, e.g. "docker-container:<id>";
        // --tools-runtime wins: it is the sandbox, the client must not move tools out of it
        if (params.contains("runtime")) try params.erase(a, "runtime");
        const runtime_header = getHeader(&req.headers, "x-tool-runtime");
        if (self.runtime) |r| {
            if (runtime_header.len != 0) {
                res.base.status = 403;
                var v = try mod.common.formatErrorResponse(a, "x-tool-runtime is not allowed when --tools-runtime is set", .permission);
                try res.base.setData(try mod.common.safeJsonToStr(a, &v));
                return;
            }
            try params.set(a, "runtime", try json.Value.initString(a, try r.spec(a)));
        } else if (runtime_header.len != 0) {
            try params.set(a, "runtime", try json.Value.initString(a, runtime_header));
        }

        // the conversation background tasks belong to, set by the client, never by the model
        try params.erase(a, "conversation_id");
        const conv_id = mod.stream.convIdFromHeaders(&req.headers);
        if (conv_id.len != 0) try params.set(a, "conversation_id", try json.Value.initString(a, taskConvId(conv_id)));

        // x-resp-type header is only used by read_file for now
        if (params.contains("resp_type")) try params.erase(a, "resp_type");
        const resp_type = getHeader(&req.headers, "x-resp-type");
        if (resp_type.len != 0) try params.set(a, "resp_type", try json.Value.initString(a, resp_type));

        const tool = try findTool(self.tools.items, tool_name, stream);

        if (stream) {
            const id = self.res_id.fetchAdd(1, .seq_cst);
            try self.queue_res.addWaitingTaskId(id);
            res.qr = &self.queue_res;
            res.id = id;

            const wa = try std.heap.c_allocator.create(std.heap.ArenaAllocator);
            wa.* = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            res.worker_arena = wa;
            const job = try wa.allocator().create(Worker);
            job.* = .{ .tools = self, .id = id, .req = req, .tool = tool, .params = try params.clone(wa.allocator()), .arena = wa.allocator() };
            res.worker = try std.Thread.spawn(.{}, Worker.run, .{job});

            res.base.content_type = "text/event-stream";
            res.base.status = 200;
            const next = try a.create(Next);
            next.* = .{ .tools = self, .id = id };
            res.base.next = .{ .ctx = next, .func = Next.call };
        } else {
            const result = try tool.invoke(a, &params, null, .{ .ctx = @constCast(req), .f = reqShouldStop });
            res.base.status = 200;
            try res.base.setData(try mod.common.safeJsonToStr(a, &result));
        }
    }

    /// `req.should_stop`, as the `std::function<bool()>` `invoke` takes.
    fn reqShouldStop(ctx: ?*anyopaque) bool {
        const req: *const mod.http.Req = @ptrCast(@alignCast(ctx.?));
        return req.should_stop.call();
    }

    /// The streaming worker's lambda: invokes the tool, then sends the
    /// final result with any exception's text.
    const Worker = struct {
        tools: *Tools,
        id: i32,
        req: *const mod.http.Req,
        tool: *Tool,
        params: json.Value,
        arena: std.mem.Allocator,

        fn alive(ctx: ?*anyopaque) bool {
            const req: *const mod.http.Req = @ptrCast(@alignCast(ctx.?));
            return !req.should_stop.call();
        }

        fn run(self: *Worker) void {
            const st: Stream = .{ .qr = &self.tools.queue_res, .id = self.id, .alive = .{ .ctx = @constCast(self.req), .f = alive } };
            const done = StreamResult.create() catch return;
            _ = self.tool.invoke(self.arena, &self.params, &st, .{ .ctx = @constCast(self.req), .f = reqShouldStop }) catch |e| {
                done.error_msg = std.heap.c_allocator.dupe(u8, if (e == error.JsonError or e == error.RuntimeError or e == error.InvalidArgument or e == error.OutOfMemory)
                    common_chat.exception.what(e)
                else
                    "An unknown error occurred") catch &.{};
            };
            done.id = st.id;
            done.done = true;
            st.qr.send(done) catch |err| switch (err) {
                error.OutOfMemory => {},
            };
        }
    };

    /// The `next` lambda of a streamed call: one result, as an SSE event.
    const Next = struct {
        tools: *Tools,
        id: i32,

        fn call(ctx: ?*anyopaque, out: *std.ArrayList(u8), al: std.mem.Allocator) anyerror!bool {
            const self: *Next = @ptrCast(@alignCast(ctx.?));
            var ids = try mod.queue.IdSet.init(std.heap.c_allocator);
            defer ids.deinit();
            try ids.insert(self.id);
            const result = self.tools.queue_res.recv(&ids);
            defer result.destroy(std.heap.c_allocator);
            var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            defer arena.deinit();
            const v = try result.toJson(arena.allocator());
            try out.appendSlice(al, "data: ");
            try out.appendSlice(al, try mod.common.safeJsonToStr(arena.allocator(), &v));
            try out.appendSlice(al, "\n\n");
            if (result.done) {
                self.tools.queue_res.removeWaitingTaskId(self.id);
                return false;
            }
            return true;
        }
    };
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "resolve agrees with std::filesystem on POSIX paths" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io: Basic = .{ .cwd = "/w" };
    try std.testing.expectEqualStrings("/w/s", try io.resolve(a, "s/"));
    try std.testing.expectEqualStrings("/", try io.resolve(a, "/x/.."));
}

test "glob_match: * stops at /, ** does not, classes and ranges" {
    try std.testing.expect(globMatch("*.cpp", "a.cpp"));
    try std.testing.expect(!globMatch("*.cpp", "x/a.cpp"));
    try std.testing.expect(globMatch("**/*.cpp", "x/y/a.cpp"));
    try std.testing.expect(globMatch("[a-c]?", "bz"));
    try std.testing.expect(!globMatch("[!a-c]?", "bz"));
    try std.testing.expect(globMatch("[]]", "]"));
    // too many wildcards: no match
    var pattern: [257]u8 = undefined;
    var str: [129]u8 = undefined;
    for (0..128) |i| {
        pattern[2 * i] = 'a';
        pattern[2 * i + 1] = '*';
        str[i] = 'a';
    }
    pattern[256] = 'x';
    str[128] = 'x';
    try std.testing.expect(globMatch(pattern[128..], str[64..]));
    // past the limit, with a walk that stays linear: `a*` this deep has
    // exponentially many ways to fail
    const stars: [300]u8 = @splat('*');
    try std.testing.expect(globMatch(stars[0..200], ""));
    try std.testing.expect(!globMatch(&stars, ""));
}

test "edit_file's fuzzy normalization keeps lines and drops trailing blanks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("a\n'b'\n", try normalizeForFuzzyMatch(a, "a  \n\xE2\x80\x98b\xE2\x80\x99\t\n"));
}

test "a job ends with what it left running, and a timeout kills its group" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t0 = stdlib.clock.steadyNs();
    const left = try runSubprocess(a, &.{ "sh", "-c", "sleep 30 & echo started" }, 1024, 20, null, true, "", null, null);
    // the shell's exit kills the sleep it left, so the output closes at once
    // rather than after the 2 s drain
    try std.testing.expect(stdlib.clock.steadyNs() - t0 < 1500 * std.time.ns_per_ms);
    try std.testing.expectEqualStrings("started\n", left.output);
    try std.testing.expectEqual(@as(c_int, 0), left.exit_code);

    const timed = try runSubprocess(a, &.{ "sh", "-c", "echo before; sleep 30; echo after" }, 1024, 1, null, true, "", null, null);
    try std.testing.expect(timed.timed_out);
    try std.testing.expectEqual(@as(c_int, 128 + 9), timed.exit_code);
    try std.testing.expectEqualStrings("before\n", timed.output);

    const fed = try runSubprocess(a, &.{ "sh", "-c", "cat; echo $?" }, 4, 5, null, false, "", "abcdef", null);
    try std.testing.expectEqualStrings("abcd\n[output truncated]", fed.output);

    const missing = try runSubprocess(a, &.{"/no/such/program"}, 1024, 5, null, true, "", null, null);
    try std.testing.expectEqualStrings("failed to spawn process", missing.output);
    try std.testing.expectEqual(@as(c_int, -1), missing.exit_code);
}

test "a task's conversation drops the model after ::" {
    try std.testing.expectEqualStrings("conv", taskConvId("conv::some/model"));
    try std.testing.expectEqualStrings("conv", taskConvId("conv"));
    try std.testing.expectEqualStrings("", taskConvId("::m"));
}
