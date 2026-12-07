//! Saving a context's state and restoring it: to a buffer, to a file, and
//! for one sequence to a copy kept on the device.
//!
//! # Provenance
//!
//! Ported from, in the reference checkout:
//!
//! - `llama.cpp/src/llama-context.h` -- `llama_memory_buffer` and
//!   `llama_memory_buffers`
//! - `llama.cpp/src/llama-context.cpp` -- the seven `llama_io_*` stream
//!   classes, and `llama_context`'s `state_*` and `state_seq_*` methods
//!
//! All at v1.1.0 (`171527522`).
//!
//! # Destructors
//!
//! The host and device streams do their real work in their destructors:
//! the tensor copies are queued as the state is walked and flushed when the
//! stream goes out of scope, on the exception path too. Here each is a
//! `finish` called through `defer`, at the point the C++ destroys it.

const std = @import("std");
const mod = @import("module.zig");

fn oom() noreturn {
    mod.impl.abort("llama-context.cpp", 0, "out of memory");
}

fn endOfBuffer(exc: *mod.impl.Exception) mod.impl.Thrown {
    return exc.throw(.runtime_error, "unexpectedly reached end of buffer", .{});
}

/// Ports `llama_memory_buffer` (llama-context.h:31 @171527522): one buffer
/// type's copies of a sequence's state tensors.
pub const MemoryBuffer = struct {
    n_tensors: c_int = 0,
    total_size: usize = 0,
    buf: mod.impl.llama_c.ggml_backend_buffer_t = null,
    ctx: ?*mod.impl.llama_c.ggml_context = null,
    org: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty,
    cpy: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty,

    fn deinit(self: *MemoryBuffer) void {
        if (self.buf != null) mod.impl.llama_c.ggml_backend_buffer_free(self.buf);
        if (self.ctx) |ctx| mod.impl.llama_c.ggml_free(ctx);
        self.org.deinit(std.heap.c_allocator);
        self.cpy.deinit(std.heap.c_allocator);
        self.* = .{};
    }
};

/// Ports `llama_memory_buffers` (llama-context.h:43 @171527522), a
/// `std`'s `map` from buffer type to its buffer: iterated in pointer order.
pub const MemoryBuffers = struct {
    entries: std.ArrayList(Entry) = .empty,

    pub const Entry = struct { buft: mod.impl.llama_c.ggml_backend_buffer_type_t, mbuf: MemoryBuffer };

    /// `operator[]`: the entry, inserted empty if absent.
    fn at(self: *MemoryBuffers, buft: mod.impl.llama_c.ggml_backend_buffer_type_t) *MemoryBuffer {
        var pos: usize = 0;
        while (pos < self.entries.items.len) : (pos += 1) {
            const k = self.entries.items[pos].buft;
            if (k == buft) return &self.entries.items[pos].mbuf;
            if (@intFromPtr(k) > @intFromPtr(buft)) break;
        }
        self.entries.insert(std.heap.c_allocator, pos, .{ .buft = buft, .mbuf = .{} }) catch oom();
        return &self.entries.items[pos].mbuf;
    }

    fn find(self: *const MemoryBuffers, buft: mod.impl.llama_c.ggml_backend_buffer_type_t) ?*const MemoryBuffer {
        for (self.entries.items) |*e| if (e.buft == buft) return &e.mbuf;
        return null;
    }

    pub fn deinit(self: *MemoryBuffers) void {
        for (self.entries.items) |*e| e.mbuf.deinit();
        self.entries.deinit(std.heap.c_allocator);
    }
};

/// `mem_storage` (llama-context.h:490 @171527522): each sequence's
/// on-device copy, a `std`'s `map` by sequence.
pub const MemStorage = struct {
    entries: std.ArrayList(Entry) = .empty,

    pub const Entry = struct { seq_id: i32, bufs: MemoryBuffers };

    fn at(self: *MemStorage, seq_id: i32) *MemoryBuffers {
        var pos: usize = 0;
        while (pos < self.entries.items.len) : (pos += 1) {
            const k = self.entries.items[pos].seq_id;
            if (k == seq_id) return &self.entries.items[pos].bufs;
            if (k > seq_id) break;
        }
        self.entries.insert(std.heap.c_allocator, pos, .{ .seq_id = seq_id, .bufs = .{} }) catch oom();
        return &self.entries.items[pos].bufs;
    }

    fn contains(self: *const MemStorage, seq_id: i32) bool {
        for (self.entries.items) |e| if (e.seq_id == seq_id) return true;
        return false;
    }

    pub fn deinit(self: *MemStorage) void {
        for (self.entries.items) |*e| e.bufs.deinit();
        self.entries.deinit(std.heap.c_allocator);
    }
};

const TensorIo = struct {
    tensor: *mod.impl.llama_c.ggml_tensor,
    /// The offset of the tensor's bytes in the host buffer.
    data_offset: usize,
    size: usize,
    offset: usize,
};

/// The four parallel arrays `ggml_backend_tensor_get_n` and `_set_n` take.
const TensorIoArrays = struct {
    tensors: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty,
    offsets: std.ArrayList(usize) = .empty,
    sizes: std.ArrayList(usize) = .empty,
    data_offsets: std.ArrayList(usize) = .empty,

    fn init(infos: []const TensorIo) TensorIoArrays {
        var self: TensorIoArrays = .{};
        self.tensors.ensureTotalCapacity(std.heap.c_allocator, infos.len) catch oom();
        self.offsets.ensureTotalCapacity(std.heap.c_allocator, infos.len) catch oom();
        self.sizes.ensureTotalCapacity(std.heap.c_allocator, infos.len) catch oom();
        self.data_offsets.ensureTotalCapacity(std.heap.c_allocator, infos.len) catch oom();
        for (infos) |info| {
            self.tensors.appendAssumeCapacity(info.tensor);
            self.offsets.appendAssumeCapacity(info.offset);
            self.sizes.appendAssumeCapacity(info.size);
            self.data_offsets.appendAssumeCapacity(info.data_offset);
        }
        return self;
    }

    fn deinit(self: *TensorIoArrays) void {
        self.tensors.deinit(std.heap.c_allocator);
        self.offsets.deinit(std.heap.c_allocator);
        self.sizes.deinit(std.heap.c_allocator);
        self.data_offsets.deinit(std.heap.c_allocator);
    }
};

/// `ggml_backend_tensor_copy_n` over two lists of tensors.
fn tensorCopyN(srcs: []const *mod.impl.llama_c.ggml_tensor, dsts: []const *mod.impl.llama_c.ggml_tensor) void {
    mod.impl.llama_c.ggml_backend_tensor_copy_n(@ptrCast(srcs.ptr), @ptrCast(dsts.ptr), srcs.len);
}

/// Ports `llama_io_write_dummy` (llama-context.cpp:3265 @171527522): counts
/// what would be written.
const WriteDummy = struct {
    skip_tensors: bool,
    size_written: usize = 0,

    fn writer(self: *WriteDummy) mod.io.Writer {
        return .{ .ptr = self, .vtable = &.{ .write = write, .writeTensor = writeTensor, .nBytes = nBytes } };
    }
    fn write(ptr: *anyopaque, src: []const u8, _: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteDummy = @ptrCast(@alignCast(ptr));
        self.size_written += src.len;
    }
    fn writeTensor(ptr: *anyopaque, _: *const mod.impl.llama_c.ggml_tensor, _: usize, size: usize, _: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteDummy = @ptrCast(@alignCast(ptr));
        if (self.skip_tensors) return;
        self.size_written += size;
    }
    fn nBytes(ptr: *anyopaque) usize {
        const self: *WriteDummy = @ptrCast(@alignCast(ptr));
        return self.size_written;
    }
};

/// Ports `llama_io_write_host` (llama-context.cpp:3291 @171527522): into a
/// host buffer, the tensors read back in one batch when the stream
/// finishes.
const WriteHost = struct {
    ptr: [*]u8,
    buf_size: usize,
    size_written: usize = 0,
    winfos: std.ArrayList(TensorIo) = .empty,

    fn writer(self: *WriteHost) mod.io.Writer {
        return .{ .ptr = self, .vtable = &.{ .write = write, .writeTensor = writeTensor, .nBytes = nBytes } };
    }

    /// The destructor of `llama_io_write_host` (llama-context.cpp:3296 @171527522).
    fn finish(self: *WriteHost) void {
        defer self.winfos.deinit(std.heap.c_allocator);
        if (self.winfos.items.len == 0) {
            return;
        }

        // Every write advances `ptr` and `size_written` alike.
        const base_ptr = self.ptr - self.size_written;

        var arrays = TensorIoArrays.init(self.winfos.items);
        defer arrays.deinit();

        mod.impl.llama_c.ggml_backend_tensor_get_n(@ptrCast(arrays.tensors.items.ptr), base_ptr, arrays.offsets.items.ptr, arrays.sizes.items.ptr, arrays.data_offsets.items.ptr, self.winfos.items.len);
    }

    fn write(p: *anyopaque, src: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteHost = @ptrCast(@alignCast(p));
        if (src.len > self.buf_size) return endOfBuffer(exc);
        @memcpy(self.ptr[0..src.len], src);
        self.ptr += src.len;
        self.size_written += src.len;
        self.buf_size -= src.len;
    }
    fn writeTensor(p: *anyopaque, tensor: *const mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteHost = @ptrCast(@alignCast(p));
        if (size > self.buf_size) return endOfBuffer(exc);
        self.winfos.append(std.heap.c_allocator, .{ .tensor = @constCast(tensor), .data_offset = self.size_written, .size = size, .offset = offset }) catch oom();
        self.ptr += size;
        self.size_written += size;
        self.buf_size -= size;
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *WriteHost = @ptrCast(@alignCast(p));
        return self.size_written;
    }
};

/// Ports `llama_io_read_host` (llama-context.cpp:3363 @171527522): from a
/// host buffer, the tensors written in one batch when the stream finishes,
/// unless a failed restore discarded them.
const ReadHost = struct {
    ptr: [*]const u8,
    buf_size: usize,
    size_read: usize = 0,
    rinfos: std.ArrayList(TensorIo) = .empty,

    fn reader(self: *ReadHost) mod.io.Reader {
        return .{ .ptr = self, .vtable = &.{ .read = read, .readTensor = readTensor, .nBytes = nBytes, .discard = discard } };
    }

    /// Ports `llama_io_read_host`'s `discard` (llama-context.cpp:3414 @171527522).
    fn discard(p: *anyopaque) void {
        const self: *ReadHost = @ptrCast(@alignCast(p));
        self.rinfos.clearRetainingCapacity();
    }

    /// The destructor of `llama_io_read_host` (llama-context.cpp:3367 @171527522).
    fn finish(self: *ReadHost) void {
        defer self.rinfos.deinit(std.heap.c_allocator);
        if (self.rinfos.items.len == 0) {
            return;
        }

        // Every read advances `ptr` and `size_read` alike.
        const base_ptr = self.ptr - self.size_read;

        var arrays = TensorIoArrays.init(self.rinfos.items);
        defer arrays.deinit();

        mod.impl.llama_c.ggml_backend_tensor_set_n(@ptrCast(arrays.tensors.items.ptr), base_ptr, arrays.offsets.items.ptr, arrays.sizes.items.ptr, arrays.data_offsets.items.ptr, self.rinfos.items.len);
    }

    fn read(p: *anyopaque, dst: []u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadHost = @ptrCast(@alignCast(p));
        if (dst.len > self.buf_size) return endOfBuffer(exc);
        @memcpy(dst, self.ptr[0..dst.len]);
        self.ptr += dst.len;
        self.size_read += dst.len;
        self.buf_size -= dst.len;
    }
    fn readTensor(p: *anyopaque, tensor: *mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadHost = @ptrCast(@alignCast(p));
        if (size > self.buf_size) return endOfBuffer(exc);
        self.rinfos.append(std.heap.c_allocator, .{ .tensor = tensor, .data_offset = self.size_read, .size = size, .offset = offset }) catch oom();
        self.ptr += size;
        self.size_read += size;
        self.buf_size -= size;
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *ReadHost = @ptrCast(@alignCast(p));
        return self.size_read;
    }
};

/// Ports `llama_io_write_file` (llama-context.cpp:3437 @171527522).
const WriteFile = struct {
    file: *mod.mmap.File,
    size_written: usize = 0,
    temp_buffer: std.ArrayList(u8) = .empty,

    fn writer(self: *WriteFile) mod.io.Writer {
        return .{ .ptr = self, .vtable = &.{ .write = write, .writeTensor = writeTensor, .nBytes = nBytes } };
    }
    fn deinit(self: *WriteFile) void {
        self.temp_buffer.deinit(std.heap.c_allocator);
    }

    fn write(p: *anyopaque, src: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteFile = @ptrCast(@alignCast(p));
        try self.file.writeRaw(src.ptr, src.len, exc);
        self.size_written += src.len;
    }
    fn writeTensor(p: *anyopaque, tensor: *const mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteFile = @ptrCast(@alignCast(p));
        self.temp_buffer.resize(std.heap.c_allocator, size) catch oom();
        mod.impl.llama_c.ggml_backend_tensor_get(tensor, self.temp_buffer.items.ptr, offset, size);
        try write(p, self.temp_buffer.items, exc);
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *WriteFile = @ptrCast(@alignCast(p));
        return self.size_written;
    }
};

/// Ports `llama_io_read_file` (llama-context.cpp:3462 @171527522).
const ReadFile = struct {
    file: *mod.mmap.File,
    size_read: usize = 0,
    temp_buffer: std.ArrayList(u8) = .empty,

    fn reader(self: *ReadFile) mod.io.Reader {
        return .{ .ptr = self, .vtable = &.{ .read = read, .readTensor = readTensor, .nBytes = nBytes } };
    }
    fn deinit(self: *ReadFile) void {
        self.temp_buffer.deinit(std.heap.c_allocator);
    }

    fn read(p: *anyopaque, dst: []u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadFile = @ptrCast(@alignCast(p));
        try self.file.readRaw(dst.ptr, dst.len, exc);
        self.size_read += dst.len;
    }
    fn readTensor(p: *anyopaque, tensor: *mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadFile = @ptrCast(@alignCast(p));
        self.temp_buffer.resize(std.heap.c_allocator, size) catch oom();
        try read(p, self.temp_buffer.items, exc);
        mod.impl.llama_c.ggml_backend_tensor_set(tensor, self.temp_buffer.items.ptr, offset, size);
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *ReadFile = @ptrCast(@alignCast(p));
        return self.size_read;
    }
};

/// Ports `llama_io_write_device` (llama-context.cpp:3487 @171527522): the
/// metadata into a host buffer, the tensors copied into buffers kept on
/// their own device for the sequence.
const WriteDevice = struct {
    ptr: [*]u8,
    buf_size: usize,
    size_written: usize = 0,
    winfos: std.ArrayList(TensorIo) = .empty,
    mbufs: *MemoryBuffers,

    fn writer(self: *WriteDevice) mod.io.Writer {
        return .{ .ptr = self, .vtable = &.{ .write = write, .writeTensor = writeTensor, .nBytes = nBytes } };
    }

    /// The destructor of `llama_io_write_device` (llama-context.cpp:3492 @171527522): lay out one
    /// copy per tensor range, reuse the sequence's buffers where the
    /// layout is unchanged, then copy on the device.
    fn finish(self: *WriteDevice) void {
        defer self.winfos.deinit(std.heap.c_allocator);
        var mbufs_new: MemoryBuffers = .{};
        defer mbufs_new.deinit();

        for (self.winfos.items) |w| {
            const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(w.tensor.buffer);
            const mb = mbufs_new.at(buft);
            mb.n_tensors += 1;
            mb.total_size += w.size;
        }
        for (mbufs_new.entries.items) |*e| {
            const n: usize = @intCast(e.mbuf.n_tensors);
            e.mbuf.ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = 2 * n * mod.impl.llama_c.ggml_tensor_overhead(), .mem_buffer = null, .no_alloc = true });
            e.mbuf.org.ensureTotalCapacity(std.heap.c_allocator, n) catch oom();
            e.mbuf.cpy.ensureTotalCapacity(std.heap.c_allocator, n) catch oom();
        }
        for (self.winfos.items) |w| {
            const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(w.tensor.buffer);
            mod.impl.assert(w.size % mod.impl.llama_c.ggml_type_size(w.tensor.type) == 0, "llama-context.cpp", 3518, "winfo.size % ggml_type_size(winfo.tensor->type) == 0");
            const n: i64 = @as(i64, @intCast(w.size / mod.impl.llama_c.ggml_type_size(w.tensor.type))) * mod.impl.llama_c.ggml_blck_size(w.tensor.type);
            const mb = mbufs_new.at(buft);
            mb.org.append(std.heap.c_allocator, mod.impl.llama_c.ggml_view_1d(mb.ctx, w.tensor, n, w.offset)) catch oom();
            mb.cpy.append(std.heap.c_allocator, mod.impl.llama_c.ggml_new_tensor_1d(mb.ctx, w.tensor.type, n)) catch oom();
        }

        for (mbufs_new.entries.items) |*e| {
            const buft = e.buft;
            const mbuf = &e.mbuf;
            const mbuf_cur = self.mbufs.at(buft);

            var need_alloc = false;
            need_alloc = need_alloc or mbuf_cur.buf == null;
            need_alloc = need_alloc or mbuf_cur.org.items.len != mbuf.org.items.len;
            need_alloc = need_alloc or mbuf_cur.total_size != mbuf.total_size;

            if (!need_alloc) {
                for (mbuf_cur.org.items, mbuf.org.items) |org0, org1| {
                    if (!mod.impl.llama_c.ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }
                    if (org0.view_src != org1.view_src or org0.view_offs != org1.view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (mbuf_cur.buf == null or mbuf_cur.total_size != mbuf.total_size) {
                    const total_size = mbuf.total_size;
                    mbuf_cur.deinit();
                    mbuf_cur.* = mbuf.*;
                    mbuf.* = .{};
                    mbuf_cur.buf = mod.impl.llama_c.ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx, buft);
                    // The C++ logs the moved-from total, which a move
                    // leaves in place.
                    mod.impl.logInfo("%s: allocated '%s' buffer %.3f MiB\n", .{ "~llama_io_write_device", mod.impl.llama_c.ggml_backend_buft_name(buft), @as(f64, @floatFromInt(total_size)) / 1024.0 / 1024.0 });
                } else {
                    // The old buffer, with the new tensors in it.
                    const buf = mbuf_cur.buf;
                    mbuf_cur.buf = null;
                    mbuf_cur.deinit();
                    mbuf_cur.* = mbuf.*;
                    mbuf.* = .{};
                    var talloc = mod.impl.llama_c.ggml_tallocr_new(buf);
                    for (mbuf_cur.org.items, mbuf_cur.cpy.items) |org, cpy| {
                        _ = mod.impl.llama_c.ggml_backend_view_init(org);
                        _ = mod.impl.llama_c.ggml_tallocr_alloc(&talloc, cpy);
                    }
                    mbuf_cur.buf = buf;
                }
            }

            tensorCopyN(mbuf_cur.org.items, mbuf_cur.cpy.items);
        }
    }

    fn write(p: *anyopaque, src: []const u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteDevice = @ptrCast(@alignCast(p));
        if (src.len > self.buf_size) return endOfBuffer(exc);
        @memcpy(self.ptr[0..src.len], src);
        self.ptr += src.len;
        self.size_written += src.len;
        self.buf_size -= src.len;
    }
    fn writeTensor(p: *anyopaque, tensor: *const mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, _: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *WriteDevice = @ptrCast(@alignCast(p));
        self.winfos.append(std.heap.c_allocator, .{ .tensor = @constCast(tensor), .data_offset = self.size_written, .size = size, .offset = offset }) catch oom();
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *WriteDevice = @ptrCast(@alignCast(p));
        return self.size_written;
    }
};

/// Ports `llama_io_read_device` (llama-context.cpp:3620 @171527522): the
/// metadata from a host buffer, the tensors copied back from the
/// sequence's device buffers.
const ReadDevice = struct {
    ptr: [*]const u8,
    buf_size: usize,
    size_read: usize = 0,
    rinfos: std.ArrayList(TensorIo) = .empty,
    mbufs: *const MemoryBuffers,

    fn reader(self: *ReadDevice) mod.io.Reader {
        return .{ .ptr = self, .vtable = &.{ .read = read, .readTensor = readTensor, .nBytes = nBytes, .discard = discard } };
    }

    /// Ports `llama_io_read_device`'s `discard` (llama-context.cpp:3779 @171527522).
    fn discard(p: *anyopaque) void {
        const self: *ReadDevice = @ptrCast(@alignCast(p));
        self.rinfos.clearRetainingCapacity();
        self.buf_size = 0;
    }

    /// The destructor of `llama_io_read_device` (llama-context.cpp:3625 @171527522).
    fn finish(self: *ReadDevice) void {
        defer self.rinfos.deinit(std.heap.c_allocator);
        var mbufs_new: MemoryBuffers = .{};
        defer mbufs_new.deinit();

        for (self.rinfos.items) |r| {
            const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(r.tensor.buffer);
            const mb = mbufs_new.at(buft);
            mb.n_tensors += 1;
            mb.total_size += r.size;
        }
        for (mbufs_new.entries.items) |*e| {
            const n: usize = @intCast(e.mbuf.n_tensors);
            e.mbuf.ctx = mod.impl.llama_c.ggml_init(.{ .mem_size = n * mod.impl.llama_c.ggml_tensor_overhead(), .mem_buffer = null, .no_alloc = true });
            e.mbuf.org.ensureTotalCapacity(std.heap.c_allocator, n) catch oom();
        }
        for (self.rinfos.items) |r| {
            const buft = mod.impl.llama_c.ggml_backend_buffer_get_type(r.tensor.buffer);
            mod.impl.assert(r.size % mod.impl.llama_c.ggml_type_size(r.tensor.type) == 0, "llama-context.cpp", 3650, "rinfo.size % ggml_type_size(rinfo.tensor->type) == 0");
            const n: i64 = @as(i64, @intCast(r.size / mod.impl.llama_c.ggml_type_size(r.tensor.type))) * mod.impl.llama_c.ggml_blck_size(r.tensor.type);
            const mb = mbufs_new.at(buft);
            const view = mod.impl.llama_c.ggml_view_1d(mb.ctx, r.tensor, n, r.offset);
            mb.org.append(std.heap.c_allocator, view) catch oom();
            _ = mod.impl.llama_c.ggml_backend_view_init(view);
        }
        for (mbufs_new.entries.items) |*e| {
            // `mbufs.at()` throws out of a destructor where there is no
            // entry, which terminates.
            const mbuf_cur = self.mbufs.find(e.buft) orelse mod.impl.abort("llama-context.cpp", 3661, "map::at:  key not found");
            if (mbuf_cur.buf == null or mbuf_cur.total_size != e.mbuf.total_size) {
                mod.impl.llama_c.ggml_abort("llama-context.cpp", 3664, "%s: memory buffer mismatch\n", "~llama_io_read_device");
            }

            if (mbuf_cur.n_tensors == e.mbuf.n_tensors) {
                // An equal tensor count does not mean the same chunking:
                // ranges [2,1] saved, runs [1,2] restored.
                var same_chunking = true;
                for (0..mbuf_cur.org.items.len) |i| {
                    if (mod.impl.llama_c.ggml_nbytes(mbuf_cur.cpy.items[i]) != mod.impl.llama_c.ggml_nbytes(e.mbuf.org.items[i])) {
                        same_chunking = false;
                        break;
                    }
                }
                if (same_chunking) {
                    // Copy one to one by index.
                    tensorCopyN(mbuf_cur.cpy.items, e.mbuf.org.items[0..mbuf_cur.cpy.items.len]);
                    continue;
                }
            }

            // Different chunking: the write side (`cpy`) and the read side
            // (`org`) enumerate the same bytes in the same order, so copy
            // with a byte cursor across tensor boundaries.
            const total = mbuf_cur.total_size;
            const ctx_scratch = mod.impl.llama_c.ggml_init(.{
                .mem_size = 2 * (mbuf_cur.cpy.items.len + e.mbuf.org.items.len) * mod.impl.llama_c.ggml_tensor_overhead(),
                .mem_buffer = null,
                .no_alloc = true,
            });

            var src_pos: usize = 0;
            var dst_pos: usize = 0;
            var src_j: usize = 0;
            var dst_i: usize = 0;
            var src_base: usize = 0;
            var dst_base: usize = 0;

            var chunk_srcs: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty;
            defer chunk_srcs.deinit(std.heap.c_allocator);
            var chunk_dsts: std.ArrayList(*mod.impl.llama_c.ggml_tensor) = .empty;
            defer chunk_dsts.deinit(std.heap.c_allocator);
            chunk_srcs.ensureTotalCapacity(std.heap.c_allocator, mbuf_cur.cpy.items.len + e.mbuf.org.items.len) catch oom();
            chunk_dsts.ensureTotalCapacity(std.heap.c_allocator, mbuf_cur.cpy.items.len + e.mbuf.org.items.len) catch oom();

            while (src_pos < total) {
                const src_t = mbuf_cur.cpy.items[src_j];
                const dst_t = e.mbuf.org.items[dst_i];

                const src_size = mod.impl.llama_c.ggml_nbytes(src_t);
                const dst_size = mod.impl.llama_c.ggml_nbytes(dst_t);

                const src_off = src_pos - src_base;
                const dst_off = dst_pos - dst_base;

                const n_copy = @min(src_size - src_off, dst_size - dst_off);

                mod.impl.assert(n_copy % mod.impl.llama_c.ggml_type_size(src_t.type) == 0, "llama-context.cpp", 3723, "n_copy % ggml_type_size(src_t->type) == 0");
                const n_el: i64 = @as(i64, @intCast(n_copy / mod.impl.llama_c.ggml_type_size(src_t.type))) * mod.impl.llama_c.ggml_blck_size(src_t.type);

                const src_v = mod.impl.llama_c.ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                _ = mod.impl.llama_c.ggml_backend_view_init(src_v);
                const dst_v = mod.impl.llama_c.ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                _ = mod.impl.llama_c.ggml_backend_view_init(dst_v);

                chunk_srcs.append(std.heap.c_allocator, src_v) catch oom();
                chunk_dsts.append(std.heap.c_allocator, dst_v) catch oom();

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    src_j += 1;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    dst_i += 1;
                }
            }

            mod.impl.assert(src_pos == total and dst_pos == total, "llama-context.cpp", 3747, "src_pos == total && dst_pos == total");
            // Tensors left unvisited hold no data.
            for (mbuf_cur.cpy.items[src_j..]) |t| mod.impl.assert(mod.impl.llama_c.ggml_nbytes(t) == 0, "llama-context.cpp", 3750, "ggml_nbytes(mbuf_cur.cpy[i]) == 0");
            for (e.mbuf.org.items[dst_i..]) |t| mod.impl.assert(mod.impl.llama_c.ggml_nbytes(t) == 0, "llama-context.cpp", 3753, "ggml_nbytes(mbuf.org[i]) == 0");

            tensorCopyN(chunk_srcs.items, chunk_dsts.items);

            mod.impl.llama_c.ggml_free(ctx_scratch);
        }

        mod.impl.assert(self.buf_size == 0, "llama-context.cpp", 3761, "buf_size == 0");
    }

    fn read(p: *anyopaque, dst: []u8, exc: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadDevice = @ptrCast(@alignCast(p));
        if (dst.len > self.buf_size) return endOfBuffer(exc);
        @memcpy(dst, self.ptr[0..dst.len]);
        self.ptr += dst.len;
        self.size_read += dst.len;
        self.buf_size -= dst.len;
    }
    fn readTensor(p: *anyopaque, tensor: *mod.impl.llama_c.ggml_tensor, offset: usize, size: usize, _: *mod.impl.Exception) mod.impl.Thrown!void {
        const self: *ReadDevice = @ptrCast(@alignCast(p));
        self.rinfos.append(std.heap.c_allocator, .{ .tensor = tensor, .data_offset = self.size_read, .size = size, .offset = offset }) catch oom();
    }
    fn nBytes(p: *anyopaque) usize {
        const self: *ReadDevice = @ptrCast(@alignCast(p));
        return self.size_read;
    }
};

/// Ports `io_magic` (llama-context.cpp:3835 @171527522).
const io_magic: u32 = 0xaf143cd8;

/// Ports `llama_context`'s `state_get_size` (llama-context.cpp:3804 @171527522).
pub fn stateGetSize(ctx: *mod.context.Context) usize {
    var dummy: WriteDummy = .{ .skip_tensors = false };
    var exc: mod.impl.Exception = .{};
    return stateWriteData(ctx, dummy.writer(), &exc) catch {
        mod.impl.logError("%s: error getting state size: %s\n", .{ "state_get_size", exc.whatZ() });
        return 0;
    };
}

/// Ports `llama_context`'s `state_get_data` (llama-context.cpp:3814 @171527522).
pub fn stateGetData(ctx: *mod.context.Context, dst: [*]u8, size: usize) usize {
    var host: WriteHost = .{ .ptr = dst, .buf_size = size };
    defer host.finish();
    var exc: mod.impl.Exception = .{};
    return stateWriteData(ctx, host.writer(), &exc) catch {
        mod.impl.logError("%s: error saving state: %s\n", .{ "state_get_data", exc.whatZ() });
        return 0;
    };
}

/// Ports `llama_context`'s `state_set_data` (llama-context.cpp:3824 @171527522):
/// a failed restore discards the tensor data read but not yet applied.
pub fn stateSetData(ctx: *mod.context.Context, src: [*]const u8, size: usize) usize {
    var host: ReadHost = .{ .ptr = src, .buf_size = size };
    defer host.finish();
    var exc: mod.impl.Exception = .{};
    const r = host.reader();
    return stateReadData(ctx, r, &exc) catch {
        mod.impl.logError("%s: error loading state: %s\n", .{ "state_set_data", exc.whatZ() });
        r.discard();
        return 0;
    };
}

/// Ports `llama_context`'s `state_seq_get_size` (llama-context.cpp:3837 @171527522).
pub fn stateSeqGetSize(ctx: *mod.context.Context, seq_id: i32, flags: u32) usize {
    var dummy: WriteDummy = .{ .skip_tensors = flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE != 0 };
    const w = dummy.writer();
    var exc: mod.impl.Exception = .{};
    return seqPrelude(ctx, w, seq_id, flags, &exc) catch {
        mod.impl.logError("%s: error getting state size: %s\n", .{ "state_seq_get_size", exc.whatZ() });
        return 0;
    };
}

fn seqPrelude(ctx: *mod.context.Context, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    try w.writeValue(io_magic, exc);
    try w.writeValue(seq_id, exc);
    return stateSeqWriteData(ctx, w, seq_id, flags, exc);
}

/// Ports `llama_context`'s `state_seq_get_data` (llama-context.cpp:3850 @171527522).
pub fn stateSeqGetData(ctx: *mod.context.Context, seq_id: i32, dst: [*]u8, size: usize, flags: u32) usize {
    var exc: mod.impl.Exception = .{};
    if (flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE != 0) {
        var dev: WriteDevice = .{ .ptr = dst, .buf_size = size, .mbufs = ctx.mem_storage.at(seq_id) };
        defer dev.finish();
        return seqPrelude(ctx, dev.writer(), seq_id, flags, &exc) catch {
            mod.impl.logError("%s: error saving state: %s\n", .{ "state_seq_get_data", exc.whatZ() });
            return 0;
        };
    }
    var host: WriteHost = .{ .ptr = dst, .buf_size = size };
    defer host.finish();
    return seqPrelude(ctx, host.writer(), seq_id, flags, &exc) catch {
        mod.impl.logError("%s: error saving state: %s\n", .{ "state_seq_get_data", exc.whatZ() });
        return 0;
    };
}

fn seqReadPrelude(ctx: *mod.context.Context, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    const magic_read = try r.readValue(u32, exc);
    if (magic_read != io_magic) return exc.throw(.runtime_error, "wrong sequence state magic", .{});
    _ = try r.readValue(i32, exc);
    return stateSeqReadData(ctx, r, seq_id, flags, exc);
}

/// The host-side preamble of an `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` restore in
/// `state_seq_set_data`: the magic and the source sequence, read with the
/// host stream before the C++ switches to the device stream.
///
/// Return: the device buffers stored for the source sequence, or
/// `error.Thrown` where the C++ throws.
fn seqDevicePrelude(ctx: *mod.context.Context, r: mod.io.Reader, exc: *mod.impl.Exception) mod.impl.Thrown!*const MemoryBuffers {
    const magic_read = try r.readValue(u32, exc);
    if (magic_read != io_magic) return exc.throw(.runtime_error, "wrong sequence state magic", .{});
    const seq_id_read = try r.readValue(i32, exc);
    if (!ctx.mem_storage.contains(seq_id_read)) {
        return exc.throw(.runtime_error, "no device state stored for seq_id {d}", .{seq_id_read});
    }
    return ctx.mem_storage.at(seq_id_read);
}

/// Ports `llama_context`'s `state_seq_set_data` (llama-context.cpp:3869
/// @171527522): a failed restore discards the tensor data read but not yet
/// applied.
pub fn stateSeqSetData(ctx: *mod.context.Context, seq_id: i32, src: [*]const u8, size: usize, flags: u32) usize {
    var exc: mod.impl.Exception = .{};
    var host: ReadHost = .{ .ptr = src, .buf_size = size };
    if (flags & mod.impl.llama_c.LLAMA_STATE_SEQ_FLAGS_ON_DEVICE != 0) {
        // read the magic and the src seq_id with the host io, then switch to
        // the device io
        const hr = host.reader();
        const mbufs = seqDevicePrelude(ctx, hr, &exc) catch {
            mod.impl.logError("%s: error loading state: %s\n", .{ "state_seq_set_data", exc.whatZ() });
            hr.discard();
            host.finish();
            return 0;
        };
        host.finish();

        var dev: ReadDevice = .{ .ptr = src, .buf_size = size, .mbufs = mbufs };
        defer dev.finish();
        const r = dev.reader();
        return seqReadPrelude(ctx, r, seq_id, flags, &exc) catch {
            mod.impl.logError("%s: error loading state: %s\n", .{ "state_seq_set_data", exc.whatZ() });
            r.discard();
            return 0;
        };
    }
    defer host.finish();
    const r = host.reader();
    return seqReadPrelude(ctx, r, seq_id, flags, &exc) catch {
        mod.impl.logError("%s: error loading state: %s\n", .{ "state_seq_set_data", exc.whatZ() });
        r.discard();
        return 0;
    };
}

/// Ports `llama_context`'s `state_load_file` (llama-context.cpp:3909 @171527522).
///
/// Return: whether it loaded, or `error.Thrown` for the caller to catch.
pub fn stateLoadFile(ctx: *mod.context.Context, filepath: [:0]const u8, tokens_out: [*]mod.impl.llama_c.llama_token, n_token_capacity: usize, n_token_count_out: *usize, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
    const func = "state_load_file";
    var file = try mod.mmap.File.open(filepath, "rb", false, exc);
    defer file.close();

    {
        const magic = try file.readU32(exc);
        const version = try file.readU32(exc);
        if (magic != mod.impl.llama_c.LLAMA_SESSION_MAGIC or version != mod.impl.llama_c.LLAMA_SESSION_VERSION) {
            mod.impl.logError("%s: unknown (magic, version) for session file: %08x, %08x\n", .{ func, magic, version });
            return false;
        }
    }
    {
        const n_token_count = try file.readU32(exc);
        if (n_token_count > n_token_capacity) {
            mod.impl.logError("%s: token count in session file exceeded capacity! %u > %zu\n", .{ func, n_token_count, n_token_capacity });
            return false;
        }
        try file.readRaw(tokens_out, @sizeOf(mod.impl.llama_c.llama_token) * n_token_count, exc);
        n_token_count_out.* = n_token_count;
    }
    {
        const n_state_size_cur = file.size - try file.tell(exc);
        var rf: ReadFile = .{ .file = &file };
        defer rf.deinit();
        const n_read = try stateReadData(ctx, rf.reader(), exc);
        if (n_read != n_state_size_cur) {
            mod.impl.logError("%s: did not read all of the session file data! size %zu, got %zu\n", .{ func, n_state_size_cur, n_read });
            return false;
        }
    }
    return true;
}

/// Ports `llama_context`'s `state_save_file` (llama-context.cpp:3952 @171527522).
pub fn stateSaveFile(ctx: *mod.context.Context, filepath: [:0]const u8, tokens: [*]const mod.impl.llama_c.llama_token, n_token_count: usize, exc: *mod.impl.Exception) mod.impl.Thrown!bool {
    var file = try mod.mmap.File.open(filepath, "wb", false, exc);
    defer file.close();

    try file.writeU32(mod.impl.llama_c.LLAMA_SESSION_MAGIC, exc);
    try file.writeU32(mod.impl.llama_c.LLAMA_SESSION_VERSION, exc);

    try file.writeU32(@truncate(n_token_count), exc);
    try file.writeRaw(tokens, @sizeOf(mod.impl.llama_c.llama_token) * n_token_count, exc);

    var wf: WriteFile = .{ .file = &file };
    defer wf.deinit();
    _ = try stateWriteData(ctx, wf.writer(), exc);
    return true;
}

/// Ports `llama_context`'s `state_seq_load_file` (llama-context.cpp:3969 @171527522).
pub fn stateSeqLoadFile(ctx: *mod.context.Context, seq_id: i32, filepath: [:0]const u8, tokens_out: ?[*]mod.impl.llama_c.llama_token, n_token_capacity: usize, n_token_count_out: *usize, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    const func = "state_seq_load_file";
    var file = try mod.mmap.File.open(filepath, "rb", false, exc);
    defer file.close();

    {
        const magic = try file.readU32(exc);
        const version = try file.readU32(exc);
        if (magic != mod.impl.llama_c.LLAMA_STATE_SEQ_MAGIC or version != mod.impl.llama_c.LLAMA_STATE_SEQ_VERSION) {
            mod.impl.logError("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", .{ func, magic, version });
            return 0;
        }
    }
    {
        const n_token_count = try file.readU32(exc);
        const out = tokens_out orelse {
            const n_token_max = (file.size - try file.tell(exc)) / @sizeOf(mod.impl.llama_c.llama_token);
            if (n_token_count > n_token_max) {
                mod.impl.logError("%s: token count in sequence state file exceeds the file size! %u > %zu\n", .{ func, n_token_count, n_token_max });
                return 0;
            }
            n_token_count_out.* = n_token_count;
            return file.tell(exc);
        };
        if (n_token_count > n_token_capacity) {
            mod.impl.logError("%s: token count in sequence state file exceeded capacity! %u > %zu\n", .{ func, n_token_count, n_token_capacity });
            return 0;
        }
        try file.readRaw(out, @sizeOf(mod.impl.llama_c.llama_token) * n_token_count, exc);
        n_token_count_out.* = n_token_count;
    }
    {
        const state_size = file.size - try file.tell(exc);
        var rf: ReadFile = .{ .file = &file };
        defer rf.deinit();
        const nread = try stateSeqReadData(ctx, rf.reader(), seq_id, 0, exc);
        if (nread == 0) {
            mod.impl.logError("%s: failed to restore sequence state\n", .{func});
            return 0;
        }
        mod.impl.assert(nread <= state_size, "llama-context.cpp", 4016, "nread <= state_size");
        mod.impl.assert(nread + @sizeOf(u32) * 3 + @sizeOf(mod.impl.llama_c.llama_token) * n_token_count_out.* == try file.tell(exc), "llama-context.cpp", 4017, "nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell()");
    }
    return file.tell(exc);
}

/// Ports `llama_context`'s `state_seq_save_file` (llama-context.cpp:4023 @171527522).
pub fn stateSeqSaveFile(ctx: *mod.context.Context, seq_id: i32, filepath: [:0]const u8, tokens: [*]const mod.impl.llama_c.llama_token, n_token_count: usize, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    var file = try mod.mmap.File.open(filepath, "wb", false, exc);
    defer file.close();

    try file.writeU32(mod.impl.llama_c.LLAMA_STATE_SEQ_MAGIC, exc);
    try file.writeU32(mod.impl.llama_c.LLAMA_STATE_SEQ_VERSION, exc);

    try file.writeU32(@truncate(n_token_count), exc);
    try file.writeRaw(tokens, @sizeOf(mod.impl.llama_c.llama_token) * n_token_count, exc);

    var wf: WriteFile = .{ .file = &file };
    defer wf.deinit();
    _ = try stateSeqWriteData(ctx, wf.writer(), seq_id, 0, exc);

    const res = try file.tell(exc);
    mod.impl.assert(res == @sizeOf(u32) * 3 + @sizeOf(mod.impl.llama_c.llama_token) * n_token_count + wf.size_written, "llama-context.cpp", 4038, "res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes()");
    return res;
}

/// Ports `llama_context`'s `state_write_data` (llama-context.cpp:4043 @171527522).
pub fn stateWriteData(ctx: *mod.context.Context, w: mod.io.Writer, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    const func = "state_write_data";
    mod.impl.logDebug("%s: writing state\n", .{func});
    {
        mod.impl.logDebug("%s: - writing model info\n", .{func});
        try w.writeString(mod.arch.archName(ctx.model.arch), exc);
    }
    if (ctx.mem) |m| {
        mod.impl.logDebug("%s: - writing memory module\n", .{func});
        try m.stateWrite(w, -1, 0, exc);
    }
    return w.nBytes();
}

/// Ports `llama_context`'s `state_read_data` (llama-context.cpp:4063 @171527522).
pub fn stateReadData(ctx: *mod.context.Context, r: mod.io.Reader, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    const func = "state_read_data";
    mod.impl.logDebug("%s: reading state\n", .{func});
    {
        mod.impl.logDebug("%s: - reading model info\n", .{func});
        const cur_arch_str = mod.arch.archName(ctx.model.arch);
        var arch_str: std.ArrayList(u8) = .empty;
        defer arch_str.deinit(std.heap.c_allocator);
        try r.readString(&arch_str, exc);
        if (!std.mem.eql(u8, cur_arch_str, arch_str.items)) {
            return exc.throw(.runtime_error, "wrong model arch: '{s}' instead of '{s}'", .{ arch_str.items, cur_arch_str });
        }
    }
    if (ctx.mem) |m| {
        mod.impl.logDebug("%s: - reading memory module\n", .{func});
        try m.stateRead(r, -1, 0, exc);
    }
    return r.nBytes();
}

/// Ports `llama_context`'s `state_seq_write_data` (llama-context.cpp:4089 @171527522).
pub fn stateSeqWriteData(ctx: *mod.context.Context, w: mod.io.Writer, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    if (ctx.mem) |m| try m.stateWrite(w, seq_id, flags, exc);
    return w.nBytes();
}

/// Ports `llama_context`'s `state_seq_read_data` (llama-context.cpp:4097 @171527522).
pub fn stateSeqReadData(ctx: *mod.context.Context, r: mod.io.Reader, seq_id: i32, flags: u32, exc: *mod.impl.Exception) mod.impl.Thrown!usize {
    if (ctx.mem) |m| try m.stateRead(r, seq_id, flags, exc);
    return r.nBytes();
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "the host streams refuse past the end and count what they moved" {
    var buf: [8]u8 = undefined;
    var host: WriteHost = .{ .ptr = &buf, .buf_size = buf.len };
    defer host.finish();
    var exc: mod.impl.Exception = .{};
    const w = host.writer();
    try w.writeValue(@as(u32, 7), &exc);
    try std.testing.expectError(error.Thrown, w.write("12345", &exc));
    try std.testing.expectEqualStrings("unexpectedly reached end of buffer", exc.what());
    try std.testing.expectEqual(@as(usize, 4), w.nBytes());

    var rh: ReadHost = .{ .ptr = &buf, .buf_size = 4 };
    defer rh.finish();
    try std.testing.expectEqual(@as(u32, 7), try rh.reader().readValue(u32, &exc));
}
