//! The C functions of `llama.h`, ggml's headers and `gguf.h`, by name: in a
//! harness, the reference's.
//!
//! **Not a port.** Harness code. An in-process harness compiles the port
//! beside upstream's libllama (`llama-ref.o`) and libggml, and reaches the
//! reference through the C symbols they define. The port's libllama exports
//! nothing there (`src/llama/lib.zig` is forced only as a compilation root),
//! so a name resolves to the reference alone.
//!
//! Each function is typed from the port's declaration of the same name, so
//! both sides of a comparison share one type; `make abi-check` and the header
//! layout golden hold the port's types to the C.

const llama = @import("llama");
const ggml = @import("ggml");

/// Where the port declares the C functions, searched in order.
const homes = .{
    llama.api.llama,   llama.api.model,        llama.api.vocab, llama.api.context,
    llama.api.adapter, llama.api.state,        llama.api.batch, llama.api.chat,
    llama.api.cparams, llama.api.model_loader, llama.api.impl,  llama.api.quant,
    llama.api.opt,     ggml.types,             ggml.context,    ggml.runtime,
    ggml.ops,          ggml.graph,             ggml.quantize,   ggml.backend,
    ggml.backend_reg,  ggml.backend_sched,     ggml.alloc,      ggml.gguf,
    ggml.opt,          ggml.cpu.cpu_backend,
};

/// The port's type for the C function `name`.
///
/// Parameters:
/// - `name`: the C name.
///
/// Return: the function type; a compile error where the port declares none.
/// A declaration that is itself a pointer to a function -- a variadic Zig
/// cannot define, reached in `varargs.c` (`impl.zig_varargs`) -- gives the
/// function it points to.
pub fn Fn(comptime name: []const u8) type {
    inline for (homes) |m| {
        if (@hasDecl(m, name)) {
            const T = @TypeOf(@field(m, name));
            return switch (@typeInfo(T)) {
                .pointer => |p| if (@typeInfo(p.child) == .@"fn") p.child else T,
                else => T,
            };
        }
    }
    @compileError("the port declares no " ++ name);
}

/// The C function `name` as the link resolves it: the reference's.
///
/// Parameters:
/// - `name`: the C name.
///
/// Return: a pointer to the function, valid for the process.
pub fn c(comptime name: []const u8) *const Fn(name) {
    return @extern(*const Fn(name), .{ .name = name });
}
