//! Batched host-device copies: many small `get_tensor`/`set_tensor` copies
//! in one kernel reading or writing registered host memory directly.
//!
//! # Provenance
//!
//! Ported from `llama.cpp/ggml/src/ggml-cuda/batch-copy.cu` and
//! `llama.cpp/ggml/src/ggml-cuda/batch-copy.cuh` at v1.1.1 (`1579b0254`),
//! the non-HIP, non-MUSA arm. The kernel, `ggml_cuda_batch_copy_kernel`,
//! stays CUDA and travels in `batch-copy.cu`'s fatbin. The callers are
//! `backend.zig`'s `get_tensor_n` and `set_tensor_n`.

const std = @import("std");
const ggml = @import("../module.zig");

/// `cudaStreamPerThread`.
const stream_per_thread: ggml.cuda.common.cuda_c.cudaStream_t = @ptrFromInt(0x2);

/// Ports `ggml_cuda_batch_copy_descriptor` (batch-copy.cu:8 @1579b0254): one
/// copy, as the kernel reads it.
const Descriptor = extern struct {
    src: ?[*]const u8,
    dst: ?[*]u8,
    size: usize,
};

comptime {
    // The kernel reads an array of them; three 8-byte fields on aarch64 Linux.
    std.debug.assert(@sizeOf(Descriptor) == 24);
}

/// Ports `ggml_cuda_batch_copy_mapping` (batch-copy.cu:53 @1579b0254): the
/// host span registered and mapped for the kernel, unregistered on `deinit`
/// only if this object registered it.
const Mapping = struct {
    host: ?*anyopaque = null,
    device: ?[*]u8 = null,

    /// The C's constructor.
    fn init(host: ?*anyopaque, size: usize) Mapping {
        var self: Mapping = .{};
        const err = ggml.cuda.common.cuda_c.cudaHostRegister(host, size, ggml.cuda.common.cuda_c.cudaHostRegisterMapped | ggml.cuda.common.cuda_c.cudaHostRegisterPortable);
        if (err != ggml.cuda.common.cuda_c.cudaSuccess) {
            _ = ggml.cuda.common.cuda_c.cudaGetLastError();
            ggml.impl.logDebug("%s: failed to register %.2f MiB of pinned memory: %s\n", .{
                "ggml_cuda_batch_copy_mapping",
                @as(f64, @floatFromInt(size)) / 1024.0 / 1024.0,
                ggml.cuda.common.cuda_c.cudaGetErrorString(err),
            });
            return self;
        }
        self.host = host;
        var dev: ?*anyopaque = null;
        if (ggml.cuda.common.cuda_c.cudaHostGetDevicePointer(&dev, host, 0) != ggml.cuda.common.cuda_c.cudaSuccess) {
            _ = ggml.cuda.common.cuda_c.cudaGetLastError();
            self.device = null;
            return self;
        }
        self.device = @ptrCast(dev);
        return self;
    }

    /// The C's destructor.
    fn deinit(self: *Mapping) void {
        if (self.host) |h| {
            // Release only the registration acquired by this object.
            ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaHostUnregister(h), "cudaHostUnregister(host)", @src());
        }
    }
};

/// A `ggml_backend_buffer_ptr`: frees its buffer at the end of its scope.
fn freeBuffer(buf: ggml.impl.ggml_c.ggml_backend_buffer_t) void {
    if (buf != null) ggml.backend.ggml_backend_buffer_free(buf);
}

const Range = struct { first: usize, second: usize };

/// `std::pair`'s `operator<`.
fn rangeLess(_: void, a: Range, b: Range) bool {
    return a.first < b.first or (a.first == b.first and a.second < b.second);
}

/// The C's `cudaMemcpyKind`, the two directions `ggml_cuda_copy_tensor_n`
/// takes.
const Direction = enum { device_to_host, host_to_device };

/// Ports `ggml_cuda_copy_tensor_n` (batch-copy.cu:85 @1579b0254).
///
/// Parameters:
/// - `device`: the buffer's device, already current.
/// - `direction`: which way every copy goes.
/// - `tensors`, `data`, `offsets`, `sizes`, `n_tensors`: the
///   `get_tensor_n`/`set_tensor_n` request; `data` is written when
///   `direction` is `device_to_host`.
///
/// Return: true when every copy was done here (by the kernel or by DMA
/// through the registered span), false when the caller must do them one at
/// a time.
fn copyTensorN(device: c_int, direction: Direction, tensors: [*c]const [*c]const ggml.impl.ggml_c.ggml_tensor, data: [*c]const ?*const anyopaque, offsets: [*c]const usize, sizes: [*c]const usize, n_tensors: usize) bool {
    const to_host = direction == .device_to_host;
    // Provisional dispatch values based on experiments.
    const min_batch_reads: usize = 128;
    const max_kernel_read_bytes: usize = 128 * 1024;
    // Collect destination ranges; repeated sources are allowed.
    var ranges: std.ArrayList(Range) = .empty;
    defer ranges.deinit(std.heap.c_allocator);
    ranges.ensureTotalCapacity(std.heap.c_allocator, n_tensors) catch ggml.impl.abort("ggml-cuda: out of memory");
    var payload_bytes: usize = 0;
    var begin: usize = std.math.maxInt(usize);
    var end: usize = 0;
    // Number of non-empty reads whose size is at most max_kernel_read_bytes.
    var n_reads_small: usize = 0;
    for (0..n_tensors) |i| {
        if (sizes[i] == 0) {
            continue;
        }
        const address: usize = @intFromPtr(data[i]);
        ggml.impl.assert(address <= std.math.maxInt(usize) - sizes[i], "address <= UINTPTR_MAX - sizes[i]");
        ggml.impl.assert(payload_bytes <= std.math.maxInt(usize) - sizes[i], "payload_bytes <= SIZE_MAX - sizes[i]");
        payload_bytes += sizes[i];
        n_reads_small += @intFromBool(sizes[i] <= max_kernel_read_bytes);
        begin = @min(begin, address);
        end = @max(end, address + sizes[i]);
        const destination: usize = if (to_host) address else @intFromPtr(tensorData(tensors[i])) +% offsets[i];
        ggml.impl.assert(destination <= std.math.maxInt(usize) - sizes[i], "destination <= UINTPTR_MAX - sizes[i]");
        ranges.appendAssumeCapacity(.{ .first = destination, .second = destination + sizes[i] });
    }
    if (ranges.items.len == 0) {
        return true;
    }
    // Total number of non-empty reads.
    const n_reads = ranges.items.len;
    if (n_reads > std.math.maxInt(usize) / @sizeOf(Descriptor) or n_reads > std.math.maxInt(c_int)) {
        return false;
    }
    if (n_reads < 2 or (n_reads < min_batch_reads and n_reads_small == n_reads)) {
        return false;
    }
    std.mem.sort(Range, ranges.items, {}, rangeLess);
    for (1..ranges.items.len) |i| {
        // Preserve the ordered copy path when destinations overlap.
        if (ranges.items[i].first < ranges.items[i - 1].second) {
            return false;
        }
    }
    // Limit gaps in the CPU span without underflow when sources overlap.
    if (end - begin > payload_bytes and end - begin - payload_bytes > payload_bytes) {
        return false;
    }
    // Register and map the CPU span for direct kernel access.
    var mapping = Mapping.init(@ptrFromInt(begin), end - begin);
    defer mapping.deinit();
    if (mapping.host == null) {
        return false;
    }
    // Reads selected for the kernel; zero means all reads use DMA.
    var n_reads_kernel: usize = if (mapping.device != null and n_reads_small >= min_batch_reads) n_reads_small else 0;
    // Keep descriptor storage alive until the final stream synchronization.
    const max_batch_descriptors: usize = 128 * 1024;
    const bytes: usize = @as(usize, @min(n_reads_kernel, max_batch_descriptors)) * @sizeOf(Descriptor);
    const descriptors: ggml.impl.ggml_c.ggml_backend_buffer_t = if (n_reads_kernel != 0) ggml.backend.ggml_backend_buft_alloc_buffer(ggml.cuda.backend.bufferType(device), bytes) else null;
    defer freeBuffer(descriptors);
    if (descriptors == null) {
        n_reads_kernel = 0;
    }
    const host_type = ggml.cuda.backend.hostBufferType();
    const host_descriptors: ggml.impl.ggml_c.ggml_backend_buffer_t = if (n_reads_kernel != 0) ggml.backend.ggml_backend_buft_alloc_buffer(host_type, bytes) else null;
    defer freeBuffer(host_descriptors);
    if (host_descriptors == null or ggml.backend.ggml_backend_buffer_get_type(host_descriptors) != host_type) {
        n_reads_kernel = 0;
    }
    if (n_reads_kernel != 0) {
        const copies: [*]Descriptor = @ptrCast(@alignCast(ggml.backend.ggml_backend_buffer_get_base(host_descriptors)));
        const device_copies: [*]Descriptor = @ptrCast(@alignCast(ggml.backend.ggml_backend_buffer_get_base(descriptors)));
        const threads = 256;
        const nsm: usize = @intCast(ggml.cuda.common.info().devices[@intCast(device)].nsm);
        var i: usize = 0;
        var first: usize = 0;
        while (first < n_reads_kernel) : (first += max_batch_descriptors) {
            const n_batch: usize = @min(n_reads_kernel - first, max_batch_descriptors);
            var count: usize = 0;
            while (i < n_tensors and count < n_batch) : (i += 1) {
                if (sizes[i] == 0 or sizes[i] > max_kernel_read_bytes) {
                    continue;
                }
                const host: [*]u8 = mapping.device.? + (@intFromPtr(data[i]) - begin);
                const tensor: [*]u8 = @as([*]u8, @ptrCast(tensorData(tensors[i]))) + offsets[i];
                copies[count] = .{
                    .src = if (to_host) tensor else host,
                    .dst = if (to_host) host else tensor,
                    .size = sizes[i],
                };
                count += 1;
            }
            const blocks_per_copy: usize = @min(@as(usize, std.math.maxInt(u16)), @max(@as(usize, 1), (nsm + n_batch - 1) / n_batch));
            const blocks: ggml.cuda.kernels.Dim3 = .{ .x = @truncate(n_batch), .y = @truncate(blocks_per_copy), .z = 1 };
            // Stream ordering keeps each kernel ahead of the next descriptor overwrite.
            ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaMemcpyAsync(device_copies, copies, n_batch * @sizeOf(Descriptor), ggml.cuda.common.cuda_c.cudaMemcpyHostToDevice, stream_per_thread), "cudaMemcpyAsync(device_copies, copies, n_batch * sizeof(copies[0]), cudaMemcpyHostToDevice, cudaStreamPerThread)", @src());
            ggml.cuda.kernels.launch(ggml.cuda.kernels.get("batch-copy", "ggml_cuda_batch_copy_kernel"), .{
                .grid = blocks,
                .block = .{ .x = threads },
                .shmem = 0,
                .stream = stream_per_thread,
            }, .{ @as(?[*]const Descriptor, device_copies), n_batch });
            ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaGetLastError(), "cudaGetLastError()", @src());
            if (first + n_batch < n_reads_kernel) {
                // Wait before refilling the pinned host descriptor buffer.
                ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaStreamSynchronize(stream_per_thread), "cudaStreamSynchronize(cudaStreamPerThread)", @src());
            }
        }
    }
    // Keep the CPU span pinned for DMA too; overlapping destinations already declined above.
    const kind: ggml.cuda.common.cuda_c.cudaMemcpyKind = if (to_host) ggml.cuda.common.cuda_c.cudaMemcpyDeviceToHost else ggml.cuda.common.cuda_c.cudaMemcpyHostToDevice;
    for (0..n_tensors) |i| {
        if (sizes[i] != 0 and (n_reads_kernel == 0 or sizes[i] > max_kernel_read_bytes)) {
            const host: ?*anyopaque = @constCast(data[i]);
            const tensor: ?*anyopaque = @as([*]u8, @ptrCast(tensorData(tensors[i]))) + offsets[i];
            ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaMemcpyAsync(if (to_host) host else tensor, if (to_host) tensor else host, sizes[i], kind, stream_per_thread), "cudaMemcpyAsync(to_host ? host : tensor, to_host ? tensor : host, sizes[i], direction, cudaStreamPerThread)", @src());
        }
    }
    // Wait for transfers before releasing the CPU mapping and descriptor buffers.
    ggml.cuda.common.cudaCheck(ggml.cuda.common.cuda_c.cudaStreamSynchronize(stream_per_thread), "cudaStreamSynchronize(cudaStreamPerThread)", @src());
    return true;
}

/// `tensors[i]->data`, read through `impl.one` (a `[*c]` field access
/// miscompiles otherwise).
fn tensorData(t: [*c]const ggml.impl.ggml_c.ggml_tensor) *anyopaque {
    return ggml.impl.one(ggml.impl.ggml_c.ggml_tensor, @constCast(t)).data.?;
}

/// Ports `ggml_cuda_get_tensor_n` (batch-copy.cu:209 @1579b0254).
///
/// Parameters:
/// - `device`: the buffer's device, already current.
/// - `tensors`, `data`, `offsets`, `sizes`, `n_tensors`: the
///   `get_tensor_n` request; `data` receives the bytes.
///
/// Return: true when every read was done here, false when the caller must
/// do them one at a time.
pub fn getTensorN(device: c_int, tensors: [*c]const [*c]const ggml.impl.ggml_c.ggml_tensor, data: [*c]const ?*anyopaque, offsets: [*c]const usize, sizes: [*c]const usize, n_tensors: usize) bool {
    return copyTensorN(device, .device_to_host, tensors, @ptrCast(data), offsets, sizes, n_tensors);
}

/// Ports `ggml_cuda_set_tensor_n` (batch-copy.cu:215 @1579b0254).
///
/// Parameters:
/// - `device`: the buffer's device, already current.
/// - `tensors`, `data`, `offsets`, `sizes`, `n_tensors`: the
///   `set_tensor_n` request; `data` is only read.
///
/// Return: true when every write was done here, false when the caller must
/// do them one at a time.
pub fn setTensorN(device: c_int, tensors: [*c]const [*c]ggml.impl.ggml_c.ggml_tensor, data: [*c]const ?*const anyopaque, offsets: [*c]const usize, sizes: [*c]const usize, n_tensors: usize) bool {
    return copyTensorN(device, .host_to_device, @ptrCast(tensors), data, offsets, sizes, n_tensors);
}
