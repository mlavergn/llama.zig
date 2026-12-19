//! Exports the port's ggml C API from a harness, for the reference's C and
//! C++ to link against.
//!
//! **Not a port.** Harness code. A harness compiles ggml's Zig from source
//! (libllama imports it), and the reference it links -- upstream's libllama
//! in `llama-ref.o`, a C++ oracle's objects -- calls ggml by its C names.
//! Exporting them here gives both sides one ggml, as a single `libggml.a`
//! did, without a second copy of ggml's state beside the harness's own.
//! Import it from the harness root.

comptime {
    _ = @import("ggml").lib;
}
