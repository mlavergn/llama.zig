//! How fast one generation was, on the wall clock.
//!
//! # Provenance
//!
//! **Not a port.** The definitions are upstream's server's, so the figures
//! compare with stock `llama-cli`'s; `TurnStats` cites them.

const std = @import("std");
const log = std.log.scoped(.llamazig_turn_stats);

/// One generation's wall-clock timings, taken where upstream's server takes a
/// slot's (`server_slot_stats`, tools/server/server-common.h:441 @1579b0254),
/// so that `LLAMAZIG_BENCHMARK`'s figures compare with stock `llama-cli`'s.
/// `mod.session.Timings` are libllama's own counters, which time the decodes
/// alone.
pub const TurnStats = struct {
    const Self = @This();

    /// Prompt tokens decoded; a conversation's kept prefix is not.
    n_prompt: usize = 0,
    /// Tokens sampled, the end-of-generation one included.
    n_gen: usize = 0,
    /// When work on the tokenized prompt began, in microseconds.
    t_start: i64 = 0,
    /// When the first token was sampled.
    t_prompt_last: i64 = 0,
    /// When the last token was sampled.
    t_gen_last: i64 = 0,

    /// Counts a token just sampled.
    ///
    /// - `now`: The steady clock, in microseconds.
    pub fn sampled(self: *Self, now: i64) void {
        self.n_gen += 1;
        if (self.n_gen == 1) self.t_prompt_last = now;
        self.t_gen_last = now;
    }

    /// The time to first token.
    ///
    /// - Returns: Milliseconds from the tokenized prompt to its first sampled
    ///   token, or 0 when nothing was sampled.
    pub fn promptMs(self: *const Self) f64 {
        if (self.n_gen == 0) return 0;
        return @as(f64, @floatFromInt(self.t_prompt_last - self.t_start)) / 1000.0;
    }

    /// The prompt's speed.
    ///
    /// - Returns: Prompt tokens per second over `promptMs`, or 0.
    pub fn promptPerSecond(self: *const Self) f64 {
        const ms = self.promptMs();
        return if (ms > 0) 1e3 / ms * @as(f64, @floatFromInt(self.n_prompt)) else 0;
    }

    /// The generation's speed.
    ///
    /// - Returns: Tokens per second after the first, which comes with the
    ///   prompt's logits and costs no decode of its own; 0 without a second.
    pub fn genPerSecond(self: *const Self) f64 {
        if (self.n_gen < 2) return 0;
        const us: f64 = @floatFromInt(@max(1, self.t_gen_last - self.t_prompt_last));
        return 1e6 / us * @as(f64, @floatFromInt(self.n_gen - 1));
    }
};

// -----------------------------------------------------------------------------
// Unit Tests

test {
    // Nothing here does I/O to trace.
    _ = log;
    std.testing.refAllDecls(@This());
}

test "TurnStats: the first token belongs to the prompt" {
    var stats: TurnStats = .{ .n_prompt = 29, .t_start = 1_000 };
    try std.testing.expectEqual(@as(f64, 0), stats.promptMs());
    try std.testing.expectEqual(@as(f64, 0), stats.promptPerSecond());
    stats.sampled(30_000);
    try std.testing.expectEqual(@as(f64, 29), stats.promptMs());
    try std.testing.expectApproxEqAbs(@as(f64, 1000), stats.promptPerSecond(), 1e-6);
    try std.testing.expectEqual(@as(f64, 0), stats.genPerSecond());
    stats.sampled(35_000);
    stats.sampled(40_000);
    try std.testing.expectEqual(@as(usize, 3), stats.n_gen);
    try std.testing.expectEqual(@as(f64, 29), stats.promptMs());
    try std.testing.expectApproxEqAbs(@as(f64, 200), stats.genPerSecond(), 1e-6);
}
