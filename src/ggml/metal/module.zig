//! Barrel for the `ggml-metal/` host-layer port.
//!
//! **Not a port.** It re-exports the pieces so siblings reach each other
//! through one import, per the project's barrel convention.
//!
//! `device.zig` and `context.zig` port the two Objective-C files
//! (`ggml-metal-device.m`, `ggml-metal-context.m`) over the Objective-C
//! runtime; `device_c.zig` is the C surface between them and the rest.

const std = @import("std");

pub const backend = @import("backend.zig");
pub const common = @import("common.zig");
pub const context = @import("context.zig");
pub const device = @import("device.zig");
pub const device_c = @import("device_c.zig");
pub const fusion = @import("fusion.zig");
pub const impl_c = @import("impl_c.zig");
pub const kargs = @import("kargs.zig");
pub const library = @import("library.zig");
pub const ops = @import("ops.zig");

pub const tuning = @import("tuning.zig");
pub const tuning_table = @import("tuning_table.zig");

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
