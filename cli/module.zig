//! Barrel for the `llamazig` CLI.
//!
//! # Provenance
//!
//! **Not a port.** Nothing under `cli/` corresponds to a file in the reference
//! checkout. The flag surface is modelled on upstream's `llama-cli` (see
//! `args.zig`), but the code is ours.
//!
//! Siblings import through this file rather than reaching for each other, and
//! the executable is thin enough that everything it does stays reachable from
//! the unit tests.

const std = @import("std");

pub const args = @import("args.zig");
pub const benchmark = @import("benchmark.zig");
pub const chat = @import("chat.zig");
pub const cli_fit = @import("cli_fit");
pub const common_chat = @import("common_chat");
pub const conversation = @import("conversation.zig");
pub const reasoning_budget = @import("reasoning_budget.zig");
pub const session = @import("session.zig");
pub const turn_stats = @import("turn_stats.zig");
pub const upstream_flags = @import("upstream_flags.zig");

pub const Args = args.Args;
pub const Benchmark = benchmark.Benchmark;
pub const Template = chat.Template;
pub const Message = chat.Message;
pub const Session = session.Session;
pub const TurnStats = turn_stats.TurnStats;

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
    _ = @import("args.zig");
    _ = @import("benchmark.zig");
    _ = @import("chat.zig");
    _ = @import("conversation.zig");
    _ = @import("reasoning_budget.zig");
    _ = @import("session.zig");
    _ = @import("turn_stats.zig");
}
