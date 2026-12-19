//! The upstream release the reference tree is pinned to, and what CMake
//! configures its version files with there.
//!
//! **Not a port.** Build description: the one place `build/` reads the pin
//! from. A sync moves it with the `llama.cpp/` submodule, and
//! `testing/scripts/check-reference-pin` holds it, `llama.cpp.zmake/build.zig` and
//! the two literals the port returns (`src/ggml/runtime.zig`,
//! `src/llama/api/llama.zig`) to the submodule's `HEAD`.

/// The release tag the submodule is checked out at.
pub const tag = "v1.1.1";

/// `LLAMA_VERSION` with `LLAMA_BUILD_IS_DEV` off, as for a release tag
/// (llama.cpp/CMakeLists.txt:6-21).
pub const version = "1.1.1";

/// `GGML_VERSION`: ggml's own version, not llama.cpp's
/// (llama.cpp/ggml/CMakeLists.txt:6-31).
pub const ggml_version = "1.2.0";

/// `git rev-parse --short HEAD`, as cmake/build-info.cmake takes it.
pub const commit = "1579b0254";

/// The build tag's number (`git describe --tags --match 'b*'`).
pub const build_number = 12977;

// The upstream files the port builds from, carried in its own tree so that
// no build outside the sync reads `llama.cpp/`. `testing/scripts/carry-upstream`
// copies them from the submodule and, with `--check`, holds them to it byte
// for byte; the reference builds compile the same copies.

/// `ggml.h`, `ggml-impl.h`, `ggml-common.h` and the rest of the headers the
/// carried CUDA sources and `src/ggml/varargs.c` include, flat.
pub const include_dir = "src/ggml/include";

/// `ggml-metal/kernels/` and `ggml-metal-impl.h`, flat.
pub const metal_kernels = "src/ggml/metal/kernels";

/// The directory holding upstream's `ggml-cuda/`, under that name: its
/// sources include `"ggml-cuda/<x>.cuh"`.
pub const cuda_kernels = "src/ggml/cuda/kernels";

/// `ggml-vulkan/vulkan-shaders/`: the GLSL and `feature-tests/`.
pub const vulkan_shaders = "src/ggml/vulkan/shaders";

/// `common/win-app.manifest`, embedded in every Windows executable.
pub const win_app_manifest = "build/win-app.manifest";

/// `ui/`: the web UI's sources, which `-Dui` builds with npm
/// (`build/ui.zig`).
pub const ui_source = "tools/server/ui";
