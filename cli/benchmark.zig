//! `LLAMAZIG_BENCHMARK`'s report (`make benchmark`): what a run used -- the
//! model, the context and KV cache, the sampler -- and how fast it was.
//!
//! # Provenance
//!
//! **Not a port.** The rows, their order and their definitions are those of
//! `llama.cpp.zmake`'s `zig/benchmark/benchmark.sh`, which reads them from stock
//! `llama-cli`'s log, so the two reports compare line by line. The model and
//! context rows are libllama's own log lines here too, which keeps their
//! formatting upstream's; the timings are `mod.TurnStats`, measured
//! where upstream's server measures its slot.

const std = @import("std");
const log = std.log.scoped(.llamazig_benchmark);
const mod = @import("module.zig");
const llama = @import("llama");
const stdlib = @import("stdlib");

/// Which function logged a `key = value` line; `n_ctx_train` and `n_ctx`
/// style names are only unique within one.
const Scope = enum { model, context };

/// One `key = value` line.
const Entry = struct { scope: Scope, key: []const u8, value: []const u8 };

/// Collects the parameters libllama logs while it loads, and reports them.
///
/// They exist nowhere else in full: the API has no getter for the KV cache's
/// cells, types and sizes, nor for whether flash attention resolved to on.
pub const Benchmark = struct {
    const Self = @This();

    /// Holds every string below.
    arena: std.heap.ArenaAllocator,
    /// `print_info: key = value` and `llama_context: key = value` lines.
    info: std.ArrayList(Entry) = .empty,
    /// One per GPU libllama uses; none on a CPU run.
    devices: std.ArrayList([]const u8) = .empty,
    /// `25/25 layers to GPU`.
    offloaded: []const u8 = "",
    /// What `flash_attn = auto` resolved to.
    flash: []const u8 = "",
    /// One per KV cache: a sliding-window model has two.
    kv: std.ArrayList([]const u8) = .empty,
    /// One per recurrent state.
    recurrent: std.ArrayList([]const u8) = .empty,

    /// Starts an empty report.
    ///
    /// - `allocator`: Backs the collected strings.
    /// - Returns: The report; release it with `deinit`.
    pub fn init(allocator: std.mem.Allocator) !Self {
        log.debug("{s}:{d} :: {s}", .{ @src().file, @src().line, @src().fn_name });
        return Self{ .arena = std.heap.ArenaAllocator.init(allocator) };
    }

    /// Releases everything collected.
    pub fn deinit(self: *Self) void {
        log.debug("{s}:{d} :: {s}", .{ @src().file, @src().line, @src().fn_name });
        self.arena.deinit();
        self.* = undefined;
    }

    /// Takes one of libllama's INFO or WARN lines, keeping it when a row needs it.
    ///
    /// - `line`: The message, copied when kept.
    /// - Returns: Nothing; `error.OutOfMemory` when a kept line does not fit.
    pub fn add(self: *Self, line: []const u8) !void {
        const a = self.arena.allocator();
        if (Self.after(line, "print_info: ")) |rest| {
            try self.addInfo(.model, rest);
        } else if (Self.after(line, "llama_context: ")) |rest| {
            try self.addInfo(.context, rest);
        } else if (Self.after(line, "load_tensors: offloaded ")) |rest| {
            self.offloaded = try a.dupe(u8, Self.trim(rest));
        } else if (Self.after(line, "llama_prepare_model_devices: using device ")) |rest| {
            try self.devices.append(a, try std.mem.replaceOwned(u8, a, Self.trim(rest), " (unknown id)", ""));
        } else if (Self.after(line, "resolve_fused_ops: Flash Attention ")) |rest| {
            // "over K/V rows ..." is another fused op's line
            if (std.mem.startsWith(u8, rest, "enabled") or std.mem.startsWith(u8, rest, "not supported")) {
                self.flash = try a.dupe(u8, Self.trim(rest));
            }
        } else if (std.mem.startsWith(u8, line, "llama_kv_cache")) {
            // `llama_kv_cache_iswa` and its like log their own prefix
            if (std.mem.find(u8, line, ": size = ")) |i| try self.kv.append(a, try self.squeeze(line[i + ": size = ".len ..]));
        } else if (Self.after(line, "llama_memory_recurrent: size = ")) |rest| {
            try self.recurrent.append(a, try self.squeeze(rest));
        }
    }

    /// Writes the report. A row whose value libllama never logged is left out.
    ///
    /// - `session`: The session, after it generated; the timings are its most
    ///   recent turn's.
    /// - `w`: Where the report goes; flushed.
    /// - Returns: Nothing; propagates write and allocation errors.
    pub fn write(self: *Self, session: *const mod.Session, w: *std.Io.Writer) !void {
        const a = self.arena.allocator();
        const settings = &session.settings;

        try w.writeAll("\nModel\n");
        try Self.row(w, "file", settings.model);
        try Self.row(w, "name", self.get(.model, "general.name"));
        try Self.row(w, "architecture", try std.mem.join(a, ", ", &.{ self.get(.model, "arch"), self.get(.model, "model type") }));
        try Self.row(w, "parameters", self.get(.model, "model params"));
        try Self.row(w, "quantization", self.get(.model, "file type"));
        try Self.row(w, "size", self.get(.model, "file size"));
        try Self.row(w, "layers", self.get(.model, "n_layer"));
        try Self.row(w, "embedding", self.get(.model, "n_embd"));
        try Self.row(w, "heads", try std.fmt.allocPrint(a, "{s} ({s} KV)", .{ self.get(.model, "n_head"), self.get(.model, "n_head_kv") }));
        try Self.row(w, "trained context", self.get(.model, "n_ctx_train"));
        for (self.devices.items) |device| try Self.row(w, "device", device);
        try Self.row(w, "offloaded", self.offloaded);
        try Self.row(w, "threads", try std.fmt.allocPrint(a, "{d} (n_threads_batch = {d}) / {d}", .{
            llama.api.context.llama_n_threads(session.ctx),
            llama.api.context.llama_n_threads_batch(session.ctx),
            stdlib.thread.hardwareConcurrency(),
        }));

        try w.writeAll("\nContext and KV cache\n");
        try Self.row(w, "n_ctx", self.get(.context, "n_ctx"));
        try Self.row(w, "n_batch", self.get(.context, "n_batch"));
        try Self.row(w, "n_ubatch", self.get(.context, "n_ubatch"));
        try Self.row(w, "n_seq_max", self.get(.context, "n_seq_max"));
        const flash_attn = self.get(.context, "flash_attn");
        try Self.row(w, "flash attention", if (self.flash.len == 0) flash_attn else try std.fmt.allocPrint(a, "{s} ({s})", .{ flash_attn, self.flash }));
        try Self.row(w, "unified KV", self.get(.context, "kv_unified"));
        for (self.kv.items) |line| try Self.row(w, "KV cache", line);
        for (self.recurrent.items) |line| try Self.row(w, "recurrent state", line);

        try w.writeAll("\nSampler\n");
        try Self.row(w, "chain", try self.chainText(session.sampler));
        try Self.writeSamplerParams(w, settings);

        const stats = &session.stats;
        try w.writeAll("\nResult\n");
        try Self.row(w, "TTFT", try std.fmt.allocPrint(a, "{d:.2} ms", .{stats.promptMs()}));
        try Self.row(w, "prompt", try std.fmt.allocPrint(a, "{d} tokens, {d:.1} tok/s", .{ stats.n_prompt, stats.promptPerSecond() }));
        try Self.row(w, "generation", try std.fmt.allocPrint(a, "{d} tokens, {d:.1} tok/s", .{ stats.n_gen, stats.genPerSecond() }));
        try w.flush();
    }

    /// Keeps a `key = value` line; one without a `=` is progress, not a value.
    fn addInfo(self: *Self, scope: Scope, text: []const u8) !void {
        const a = self.arena.allocator();
        const eq = std.mem.findScalar(u8, text, '=') orelse return;
        try self.info.append(a, .{
            .scope = scope,
            .key = try a.dupe(u8, Self.trim(text[0..eq])),
            .value = try a.dupe(u8, Self.trim(text[eq + 1 ..])),
        });
    }

    /// The last value logged for a key, or "" when there was none.
    fn get(self: *const Self, scope: Scope, key: []const u8) []const u8 {
        var i = self.info.items.len;
        while (i > 0) {
            i -= 1;
            const e = self.info.items[i];
            if (e.scope == scope and std.mem.eql(u8, e.key, key)) return e.value;
        }
        return "";
    }

    /// Writes the sampler parameters in the shape of `common_params_sampling`'s
    /// `print` (common/sampling.cpp:175 @1579b0254).
    ///
    /// The constants are upstream's defaults for samplers this CLI refuses the
    /// flags of, all of them off: what a stock run with the same flags reports.
    fn writeSamplerParams(w: *std.Io.Writer, settings: *const mod.Args) !void {
        try w.print("  {s: <16} repeat_last_n = {d}, repeat_penalty = {d:.3}, frequency_penalty = 0.000, presence_penalty = 0.000\n", .{
            "parameters", settings.penalty_last_n, settings.penalty_repeat,
        });
        try w.print("  {s: <16} dry_multiplier = 0.000, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64\n", .{""});
        try w.print("  {s: <16} top_k = {d}, top_p = {d:.3}, min_p = {d:.3}, xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = {d:.3}\n", .{
            "", settings.top_k, settings.top_p, settings.min_p, settings.temp,
        });
        try w.print("  {s: <16} mirostat = 0, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900\n", .{""});
    }

    /// The chain as `logits -> name -> name`, the form of `common_sampler_print`
    /// (common/sampling.cpp:904 @1579b0254). A `?` marks a sampler that is off.
    /// Ours is shorter than stock's by the ones it never adds.
    fn chainText(self: *Self, chain: *llama.api.types.llama_sampler) ![]const u8 {
        const a = self.arena.allocator();
        var text: std.ArrayList(u8) = .empty;
        try text.appendSlice(a, "logits");
        var i: c_int = 0;
        while (i < llama.sampler.chain.llama_sampler_chain_n(chain)) : (i += 1) {
            const smpl = llama.sampler.chain.llama_sampler_chain_get(chain, i);
            try text.print(a, " -> {s}", .{std.mem.span(llama.sampler.core.llama_sampler_name(smpl))});
        }
        return text.items;
    }

    /// One aligned row, or nothing when there is no value.
    fn row(w: *std.Io.Writer, name: []const u8, value: []const u8) !void {
        if (value.len != 0) try w.print("  {s: <16} {s}\n", .{ name, value });
    }

    /// What follows `prefix`, or null when `line` does not start with it.
    fn after(line: []const u8, prefix: []const u8) ?[]const u8 {
        return if (std.mem.startsWith(u8, line, prefix)) line[prefix.len..] else null;
    }

    /// `text` without the padding and newline libllama's lines carry.
    fn trim(text: []const u8) []const u8 {
        return std.mem.trim(u8, text, " \t\r\n");
    }

    /// `text` without its column padding: runs of spaces become one, and none
    /// follows an opening parenthesis.
    fn squeeze(self: *Self, text: []const u8) ![]const u8 {
        const a = self.arena.allocator();
        var out: std.ArrayList(u8) = .empty;
        for (Self.trim(text)) |ch| {
            if (ch == ' ' and out.items.len != 0) switch (out.items[out.items.len - 1]) {
                ' ', '(' => continue,
                else => {},
            };
            try out.append(a, ch);
        }
        return out.items;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}

test "add keeps the lines a row needs" {
    var report = try Benchmark.init(std.testing.allocator);
    defer report.deinit();

    try report.add("print_info: n_ctx_train           = 262144\n");
    try report.add("print_info: file size   = 1.18 GiB (5.40 BPW) \n");
    try report.add("llama_context: constructing llama_context\n");
    try report.add("llama_context: n_ctx                 = 8192\n");
    try report.add("llama_prepare_model_devices: using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free\n");
    try report.add("load_tensors: offloading output layer to GPU\n");
    try report.add("load_tensors: offloaded 25/25 layers to GPU\n");
    try report.add("resolve_fused_ops: Flash Attention enabled\n");

    try std.testing.expectEqualStrings("262144", report.get(.model, "n_ctx_train"));
    try std.testing.expectEqualStrings("1.18 GiB (5.40 BPW)", report.get(.model, "file size"));
    try std.testing.expectEqualStrings("8192", report.get(.context, "n_ctx"));
    // the same key is not looked up across the two functions
    try std.testing.expectEqualStrings("", report.get(.model, "n_ctx"));
    try std.testing.expectEqual(@as(usize, 1), report.devices.items.len);
    try std.testing.expectEqualStrings("MTL0 (Apple M5 Max) - 110100 MiB free", report.devices.items[0]);
    try std.testing.expectEqualStrings("25/25 layers to GPU", report.offloaded);
    try std.testing.expectEqualStrings("enabled", report.flash);
}

test "add tells flash attention turned off from the K/V rows op" {
    var report = try Benchmark.init(std.testing.allocator);
    defer report.deinit();

    try report.add("resolve_fused_ops: Flash Attention not supported, set to disabled\n");
    try report.add("resolve_fused_ops: Flash Attention over K/V rows enabled\n");

    try std.testing.expectEqualStrings("not supported, set to disabled", report.flash);
}

test "add keeps every cache, without its padding" {
    var report = try Benchmark.init(std.testing.allocator);
    defer report.deinit();

    try report.add("llama_kv_cache:       MTL0 KV buffer size =  3072.00 MiB\n");
    try report.add("llama_kv_cache: size = 3072.00 MiB (262144 cells,   6 layers,  1/1 seqs), K (f16): 1536.00 MiB, V (f16): 1536.00 MiB\n");
    try report.add("llama_memory_recurrent: size =   19.27 MiB (     1 cells,  24 layers,  1 seqs  0 rs_seq), R (f32):    1.27 MiB\n");

    try std.testing.expectEqual(@as(usize, 1), report.kv.items.len);
    try std.testing.expectEqualStrings("3072.00 MiB (262144 cells, 6 layers, 1/1 seqs), K (f16): 1536.00 MiB, V (f16): 1536.00 MiB", report.kv.items[0]);
    try std.testing.expectEqual(@as(usize, 1), report.recurrent.items.len);
    try std.testing.expectEqualStrings("19.27 MiB (1 cells, 24 layers, 1 seqs 0 rs_seq), R (f32): 1.27 MiB", report.recurrent.items[0]);
}
