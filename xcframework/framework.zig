//! `llama.framework`'s library root: libmtmd, libllama and ggml compiled
//! together, all three C APIs exported, the one archive `zig build
//! xcframework` makes.
//!
//! # Provenance
//!
//! **Not a port.** Upstream's framework is one dylib exporting `ggml.h`,
//! `llama.h` and `mtmd.h`. Each library's `lib.zig` defines its symbols only
//! when forced, and a library forces its own only as the compilation root, so
//! libmtmd at the root would carry libllama's and ggml's code without
//! exporting it. One compilation holds one ggml: a separate `libggml.a`
//! beside it would be a second ggml state.

const std = @import("std");
const mtmd = @import("mtmd");
const llama = @import("llama");
const ggml = @import("ggml");

comptime {
    _ = mtmd.lib;
    _ = llama.lib;
    _ = ggml.lib;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
