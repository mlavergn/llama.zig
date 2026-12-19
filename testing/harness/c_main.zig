//! The Zig root of a gate's C or C++ driver compiled with the port in one
//! link.
//!
//! **Not a port.** Harness code. A driver that calls the port by its C names
//! is compiled in the same `zig build-exe` as the port's modules, from
//! source -- the port has no archive and no object of its own. This root
//! exports the C APIs of the module the command line names `port`
//! (`xcframework/framework.zig` for ggml, libllama and libmtmd;
//! `testing/harness/ggml_api.zig` for ggml alone). The program's `main` is
//! the driver's own, untouched: declared here with C's calling convention,
//! `std.start` defines none of its own.

comptime {
    _ = @import("port");
}

pub extern fn main(argc: c_int, argv: [*c][*c]u8) c_int;
