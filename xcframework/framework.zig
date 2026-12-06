//! `llama.framework`'s library root: libmtmd with libllama inside it, both
//! C APIs exported, the archive `zig build xcframework` links beside
//! `libggml.a`.
//!
//! # Provenance
//!
//! **Not a port.** Upstream's framework is one dylib exporting `llama.h` and
//! `mtmd.h`. Each library's `lib.zig` defines its symbols only when forced,
//! and a library forces its own only as the compilation root, so libmtmd at
//! the root would carry libllama's code without exporting it.

const std = @import("std");
const mtmd = @import("mtmd");
const llama = @import("llama");

comptime {
    _ = mtmd.lib;
    _ = llama.lib;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
