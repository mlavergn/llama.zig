//! Build file for `mtmd_decode_diff`, wired into `testing/build.zig`.
//!
//! **Not a port.** This is build description. It adds `mtmd-decode-diff`:
//! `testing/harness/mtmd_decode_diff.zig` over `src/mtmd/vendor/`, with upstream's
//! vendored `stb_image.h` and `miniaudio.h` compiled unmodified in
//! `testing/harness/mtmd_decode_ref.cpp` under the defines `mtmd-helper.cpp` uses.

const std = @import("std");
const llamazig = @import("llamazig");
const gates = @import("gates.zig");

/// Adds this workstream's steps.
pub fn add(b: *std.Build, top: *std.Build, opts: gates.MtmdOptions) void {
    const vendor = b.createModule(.{
        .root_source_file = b.path("src/mtmd/vendor/module.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
    });
    const mod = b.createModule(.{
        .root_source_file = b.path("testing/harness/mtmd_decode_diff.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .link_libcpp = true,
        // reference code compiles as shipped
        .sanitize_c = .off,
    });
    vendor.addImport("stdlib", llamazig.llamacpp.stdlibModule(b, opts.target, opts.optimize));
    mod.addImport("vendor", vendor);
    mod.addImport("stdlib", llamazig.llamacpp.stdlibModule(b, opts.target, opts.optimize));
    mod.addIncludePath(b.path("llama.cpp/vendor"));
    mod.addCSourceFile(.{ .file = b.path("testing/harness/mtmd_decode_ref.cpp"), .flags = &.{ "-std=c++17", "-w" } });
    llamazig.llamacpp.addSdkPaths(b, mod, opts.sdk);
    llamazig.llamacpp.addCudaRuntime(b, mod, opts.cuda);

    const exe = b.addExecutable(.{ .name = "mtmd-decode-diff", .root_module = mod });
    const install = b.addInstallArtifact(exe, .{});
    const run = b.addRunArtifact(exe);
    run.has_side_effects = true;
    run.addPassthruArgs();
    run.step.dependOn(&install.step);
    const build_step = top.step("mtmd-decode-diff-build", "Build mtmd-decode-diff without running it");
    build_step.dependOn(&install.step);
    const step = top.step("mtmd-decode-diff", "Diff the vendored image and audio decoders against stb_image.h and miniaudio.h, on bits");
    step.dependOn(&run.step);

    const tests = b.addTest(.{ .root_module = vendor });
    const test_step = top.step("test-mtmd-vendor", "Run the vendored decoders' unit tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
}
