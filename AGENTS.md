# AGENTS.md

Guidance for agents working in this repository.

## Purpose

- **A Zig port of llama.cpp**: ggml, libllama, libmtmd, `llama-cli`, `llama-server` and upstream's smaller tools, pure Zig apart from GPU kernels and `src/ggml/varargs.c`.
- **Kept in sync with upstream one release at a time** (`SYNC.md`).
- **No idiomatic rewrite here.** An earlier rewrite of `src/ggml/` is on branch `ggml-rework` (`d4d1922`).

## Root files

Exactly four markdown files. Never add another.

| File | For |
|---|---|
| `README.md` | Users: what it is, build, run, `llama-cli`'s behaviour, known gaps |
| `AGENTS.md` | Agents: rules, decisions, traps, gates |
| `SYNC.md` | The sync procedure and its live state (pin, open pickups, deferred, scope) |
| `HISTORY.md` | One short entry per release |

- A plan is temporary: once executed, delete it; lasting decisions go below, a line goes in `HISTORY.md`.
- Code comments state their reason inline; never point at a markdown section.

## Layout

| Path | What |
|---|---|
| `src/ggml/` | ggml. Root `module.zig` is the **only** import list |
| `src/ggml/{cpu,metal,cuda,vulkan}/` | CPU backend and GPU host layers |
| `src/llama/` | libllama. `api/` holds every `llama.h` function (unexported); `lib.zig` exports them (with `exports.zig`) only as the compilation root or under test, so harnesses import `module.zig` |
| `src/mtmd/` | libmtmd; same wiring (`lib.zig`, `exports.zig`) |
| `stdlib/` | The platform layer every module shares: locks (`sync/`), standard streams, files, the file system and paths, clocks, the environment, `errno`, C number parsing and `GGML_PAD`, strings, libm (`libm.zig`), every C library function still called (`libc.zig`, the ledger), the Objective-C runtime and Block ABI (`objc.zig`), the libc++ reproductions (`libcxx.zig`), CPU count, tty, subprocesses. Its own module (`build/llamacpp.zig`'s `stdlibModule`) |
| `cli/` | `llama-cli`: `args.zig`, `fit.zig`, `session.zig`, `conversation.zig`, `benchmark.zig` and `turn_stats.zig` (`LLAMAZIG_BENCHMARK`'s report), `common_chat/`, `json/`, `peg/` |
| `tools/` | `llama-server` (`tools/server/`), the ten tools, `llama-tts`, `llama-mtmd-cli`, shared `tools/common/` |
| `testing/` | **Everything that exists only to port or to check the port**; nothing under it ships |
| `testing/harness/` | Gate drivers and reference-side code (`*_ref.cpp` wrap upstream's C++ in a C ABI) |
| `testing/scripts/` | Gate scripts, generators, sync tooling |
| `testing/golden/` | ggml's goldens: C-captured bits, their fixtures and the tests that check them; `test-port` runs it as its own test root importing `ggml` |
| `testing/build.zig` | **The sync's own build**: the root package as its dependency (`testing/build.zig.zon`, `.path = ".."`), every reference, harness and gate step beside it, and every root step under its own name. Run as `testing/scripts/sync-build <step>` (the root's cache and `zig-out`) |
| `testing/build/` | Its build code: `reference.zig` (`llama-ref.o`, the CUDA/Vulkan references, `ggml-module.args`), `tools_ref.zig` (upstream's tools, `llama-common`, libmtmd, server), `gates.zig` (goldens, `smoke`, `test-server-core`, `server-task-diff-bins`), `mtmd-*-diff`, `mmproj-fixtures`, `http-diff`. It reaches the root's build code through `@import("llamazig")` and builds through the root's builder |
| `testing/metrics/` | Performance of the stock C against the port; not a gate |
| `testing/Makefile` | Gate and oracle targets, included by the root `Makefile` |
| `build.zig`, `build/` | **The port's build alone**: modules, `llama-cli`, the tools, `llama-server`, `llama-server-core`, the xcframework, unit tests. Imports nothing from `testing/` and reads nothing of `llama.cpp/` unless a `-D<backend>-port=false` (upstream's host layer, for the gates) asks. `build.zig` records each configuration (`Port`, `portOf`) for the sync's build. `build/`: `llamacpp.zig` (ggml and libllama), `upstream.zig` (the pin and the carried paths), `metal_embed.zig`, `tools.zig`, `server_task.zig`, `mtmd.zig`, `ui.zig` |
| Carried | Upstream files the port builds from, copied by `testing/scripts/carry-upstream`, never hand-edited: `src/ggml/include/` (shared headers, flat), `src/ggml/metal/kernels/`, `src/ggml/cuda/kernels/ggml-cuda/`, `src/ggml/vulkan/shaders/`, `build/win-app.manifest`, `tools/server/ui/` (upstream's `ui/` sources; `-Dui`, default off, builds them with npm into the cache and embeds the bundle; never commit a built bundle) |
| `xcframework/` | `llama.xcframework`, drop-in for upstream's |
| `llama.cpp/` | Upstream at the pin. **Read-only** |
| `llama.cpp.zmake/` | Separate repo: Zig build of stock upstream, the reference. Gitignored here |

## Hard rules

- **Test, oracle and porting code lives under `testing/`, never in `src/`, `cli/`, `tools/` or `stdlib/`.** Unit tests of a file's own behaviour stay at its bottom; anything compared against bits captured from C (goldens, checksums, fixtures) goes to `testing/golden/`. No test hooks in library code.
- **Never edit `llama.cpp/`** (or `llama.cpp.zmake/llama.cpp/`). No fixes, no workarounds, no commits, no PRs. Its `CLAUDE.md`, `AGENTS.md`, skills and CI do not apply here. Moved only by `SYNC.md`.
- **The carried files are upstream's bytes**: refreshed only by `carry-upstream`, held to the submodule by `make check-carried`. Citations name the upstream path.
- **`llama.cpp.zmake`** is modified only under a grant: Zig 0.17, `arch/x86`, Vulkan, Windows, and the standing sync grant (its `build.zig`, `build.zig.zon`, `Makefile`, for that release only).
- **No dependencies.** One exception: `mlavergn/zigjinja`, confined to `cli/` and the server's `cli/common_chat`, fetched by URL at a tag and its commit (`v4.0.0`, `0962de2`; `SYNC.md`'s grant); a `.path` dependency breaks every consumer (`check-fetchable`).
- **`LICENSE` carries both copyrights** (this project, the ggml authors). Every file under `src/` is a translation of MIT C; keep the provenance headers.
- **Out of scope, by decision:** `llama-server`'s executable and HTTP front on Windows; any BLAS but Accelerate (zDNN, ZenDNN, OpenBLAS... are vendor libraries); x86 below `x86_64_v3` (`build.zig`'s `portTarget` raises a baseline x86_64 target to it, leaving the host's own modules and `zigjinja` at the baseline); Apple OS below 26.0 on any platform.
- **`llama-server-core` is in scope on Windows** (zigllm drives it in-process): `ServerContext`, its queues and the data layer build there, and so do `oaicompat`'s media loading (`download.zig`, httplib's client over Winsock) and MCP (`mcp.zig`'s `_WIN32` pumps and command search over `stdlib/subproc.zig`'s `CreateProcessW` arm). Each has run on DESKTOP-BR7J5S9 (`server-core-consumer`'s binary and `stdlib`'s `Windows:` tests through `testing/scripts/win-run`). The server-side tools and `subproc`'s waiter are POSIX only until their `_WIN32` arms are ported; `testing/harness/server_core_test.zig` lists both sets. A consumer targets `x86_64_v3` itself (`-Dcpu=x86_64_v3`) and sets `.use_llvm = true` on the step that includes ggml: with the compilation's root at baseline, LLVM rejects the AVX2 intrinsics' declarations even though `portTarget` raises the port's own modules (`check-fetchable`).
- **`llama-cli` refuses what it does not support** (non-zero exit, clear error), never ignores it; flags keep upstream's names and defaults.
- **Library logs go through upstream's callbacks** (`llama_log_set`, `ggml_log_set`): never `std.debug.print` or `std.log` in library code, which write to stderr past them. Never `@panic` either; abort with `impl.abort`. A `@panic` pulls in `compiler_rt`, whose `expf`/`logf` shadow libm's.
- **Library code that needs an `Io` takes `std.Io.Threaded.global_single_threaded`**: the C API hands it none. No worker threads or signal handlers; `concurrent` fails and `async` runs inline; it sees no environment on POSIX (`getenv` stays). Never `Threaded.init` in a library: it installs `SIGIO` and `SIGPIPE` handlers in the host. It builds and links in every Apple slice.
- **Keep upstream's `GGML_ASSERT` in every build mode**; port a C `assert` as nothing (`NDEBUG` in the reference) and its following unsigned arithmetic as `-%`/`+%`.

### Porting

- **A translation unit is ported whole, then swapped.** Missing-symbol link errors are the completeness check. Develop beside the C, unwired.
- **Contract of a C++ TU = its unmangled exports** (`testing/scripts/port-coverage LANG_=cxx`) -- but not always the whole contract: `repack.cpp`'s buffer type and traits are C++-linkage. Measure before estimating; survey counts were low twice.
- **ggml swaps file by file; libllama swapped once at `llama.h`** (one strongly connected component of C++); CUDA once at `ggml-cuda.h`.
- **The headers are ported beside their code**, each declaration cited (`ggml.h` in `src/ggml/types.zig`, the backend headers in `backend.zig`, `llama.h`'s types in `src/llama/api/types.zig`, ...), in translate-C's shapes (enums as integer plus constants, `[*c]` fields). Never a separate declarations layer, never a translated header in the port.
- **One compilation, one ggml.** libllama imports ggml's Zig (`@import("ggml")`); a Zig consumer compiles the port from source, so the compiler sees all of it and keeps only what is reached. **The port's only archive is the Swift framework's `llamazig.a`** (`zig build xcframework`): one compilation exporting every C API (`xcframework/framework.zig` forces ggml's, libllama's and libmtmd's `lib.zig`). No other archive and no object of the port exists, gates included: a merged relocatable object of it corrupted memory on macOS (a deadlocked mutex, garbage selectors) where one link of the same modules is sound. The build's only installed objects are upstream's reference (`llama-ref.o`, `llama-common-ref.o`, `mtmd-ref.o`); llama.cpp.zmake's archives are its own business. Never link a second ggml beside something that compiles ggml's Zig: that is a second ggml state. ggml resolves its own symbols through `@import` alone, so any compilation of it is self-contained; `useLlvmWithGgml` gives every compile step that includes it `use_llvm`, as its x86 kernels need.
- **Never import `exports.zig` or `lib.zig` from anything a harness compiles**: two definitions in one link, one picked silently. A harness that links upstream's libllama builds as an executable (`zig build-exe`), never `zig test`, which would force them.
- **libmtmd calls libllama through the port's `api`, never `c.llama_*`** (in a harness that symbol is the reference's).
- **A C++ throw is `error.Thrown`** with an `impl.Exception`; a `llama.h` entry terminates on it. Callers whose upstream catches it use `api/vocab.zig`'s unexported `tokenize`/`tokenToPiece`/`detokenize`.
- **No translated header in the port.** `addTranslateC` remains only for the CUDA toolkit's and Vulkan SDK's own headers (`src/ggml/{cuda,vulkan}/c_import.h`), which include no ggml header; a consumer imports `llama` (and `ggml`), whose `llama.api` is `llama.h` as Zig.
- **`ggml-impl.h` is not importable** (`__mfp8`); add what you need to `src/ggml/impl.zig`.
- **`zig translate-c` output is a draft to read, never to commit.**
- **Metal kernels, CUDA kernels and Vulkan shaders are never ported**; they travel as embedded data.
- **A newly ported file goes into `module.zig`.**
- **Ported code calls ported code through `@import`, never an `extern` of its C name**: the definition's type checks the call. Per-architecture definitions resolve by `builtin.cpu.arch`; an `arch-fallback.h` rename is an `@export` plus a `pub const` of the same name in that architecture's `fallback.zig`. `extern` stays only where something else may define the symbol: `varargs.c`'s variadics where Zig cannot define them (`impl.zig_varargs`; its two callbacks are weak exports of `runtime.zig`), Metal's and the Objective-C runtime's C functions, CUB shims, Accelerate, and upstream's CUDA/Vulkan/BLAS host layers under `-D<backend>-port=false`.
- **A harness reaches both sides by name at link time**: write it `@extern(*const T, .{ .name = ... })` with one shared `T` (`repack_diff.zig`'s `ours`/`reference`), never a hand-typed signature per symbol. The reference's `llama.h` and ggml API is `testing/harness/ref.zig`'s `reference.c("name")`, typed from the port's declaration; types come from the port's ported headers.
- **Every gate compiles the port into its own executable, from source, in one link, and the reference binds to that copy.** A Zig harness root imports `testing/harness/ggml_api.zig` (ggml's C API exported). A C or C++ driver is built with `port_exe <out> ggml|all ...` (`testing/scripts/platform-libs`): root `testing/harness/c_main.zig`, which exports the port's C APIs and declares the driver's own `main`; `PORT_EXE_ALL_EXPORTS=1` keeps the whole API for a gate that inspects exports. An executable of upstream's C++ alone gets ggml the same way (`port_exe ggml`, or `llamacpp.withPortGgml` in the build graph). Hand-declared modules come from `ggml_module`, which reads `zig-out/harness/ggml-module.args`: `zig build reference` writes ggml's whole module graph there (`llamacpp.moduleArgs`), so a gate gets the module the build compiles -- options, Metal kernels, and on the GB10 the CUDA and Vulkan host layers, fatbins and SPIR-V; `GATE_LIBDIR` selects another prefix's. `prefix_backend <libdir> cuda|vulkan` says from a prefix's own options whether it builds the port's host layer or upstream's (symbols cannot: the renamed reference sits in the same binary).
- **Locks are `stdlib.sync.Mutex` and `stdlib.sync.Condition`** (`stdlib/sync/`): futexes, no C library, no `std.Io`. Never `pthread_mutex_t`, `pthread_cond_t`, SRW locks, `std.Io.Mutex` or a per-file wrapper. A module that imports `stdlib` and compiles beside libllama takes libllama's instance (`llamacpp.stdlibOf`); a gate script that declares modules by hand passes `--dep stdlib` and `-Mstdlib=stdlib/module.zig`.
- **Platform helpers live only in `stdlib/`**: file reads and writes, the file system and `std::filesystem` paths, clocks and sleeps, the environment, `errno` text, C's number conversions, every C library declaration (`libc.zig`; a file never declares one itself; a function std declares is an alias of `std.c`'s, an `extern` only where std lacks it or types it stricter than C, as `mlock` and `setlocale`), libm declarations and clang's rewrites of them (`libm.sinCos`, `math_errno`), libc++'s algorithms, RNG and `random_device`, the CPU count, the C streams, `exit`. Never a local copy, never a function that only forwards. Where upstream does two different things, `stdlib` has one function per idiom (`file.readStream` keeps what came before a read error, `Dir.readFileAlloc` fails whole); a call site uses the one upstream's code there uses. A port of an upstream function that upstream defines twice keeps its citation where upstream put it and delegates. Where std already does the job (`std.ascii`, `std.mem.sliceTo`, `Dir.readFileAlloc`, `Dir.writeFile`), call std.

### Citations (`make port-links`)

- File header: the reference path from the repo root with extension (`llama.cpp/ggml/src/ggml-alloc.c`), tag and commit. Non-ports say so.
- Each declaration: ``Ports `ggml_hash_set_new` (ggml.c:6516 @c1d0e7a00)`` -- first line of the definition, **commit on every citation**. Several symbols: `(ggml-impl.h:173, 179 @sha)`. A folded definition: `…, inlining `g` (x.c:N @sha)`.
- Multiple `#if` arms: cite the one this target compiles and say which.
- `port-links` reads each citation at its own commit; it joins wrapped comment lines. A stale number sends a sync to the wrong function.

## Machines

| Machine | Runs | Cannot run |
|---|---|---|
| Mac (M5 Max) | Metal, Apple CPU, macOS-only gates, the xcframework | CUDA, Vulkan |
| GB10 (`spark-dbff`, Linux aarch64, compute 12.1, CUDA 13.0) | CUDA, Vulkan (SDK 1.4.363 in `.tools/vulkan/`), Linux arm64 CPU | Metal |
| DESKTOP-BR7J5S9 (Windows, Haswell) | x86 AVX2 gates via `testing/scripts/win-run` | everything else |
| LAPTOP-7VRPJ0S9 (Windows 11 arm64, Snapdragon X, `oryon_1`) | `make arm-win-gates`, `arm-win-host-diffs` (`WIN_TARGET=aarch64-windows-gnu`) at `generic` and `oryon_1` | everything else |
| JWHLPTOP (Windows, Tiger Lake) | AVX-512; **excluded** (no access) | |

- Reached through `../ziglink`'s `linksvc` (`SYNC.md`, Step 8). Work a machine cannot finish goes on `SYNC.md`'s open pickups, never skipped silently.
- A Linux arm64 podman container on the Mac (glibc 2.41, 2 GB, no model) runs the driver-twice gates natively before the GB10.

## Backends in brief

- **Metal:** all host C++ and Objective-C is Zig (`src/ggml/metal/`; `device.zig` and `context.zig` send messages through `stdlib/objc.zig`, blocks as `_f` dispatch calls or Block-ABI literals). Kernels embedded as flattened MSL (`build/metal_embed.zig`), compiled by the driver; never `xcrun metal`. `impl_c.zig`'s constants and `kargs.zig` (generated, `testing/scripts/gen-kargs`) are checked by `make struct-layout`. `tuning.zig` exports C++-mangled names via `@export` (take them from `nm`).
- **CUDA**: 278 files; unmodified `.cu` compiled to embedded fatbins loaded with `cuLibraryLoadData`, each kernel named by its demangled template spelling from a generated table, every launch's argument sizes checked against `cuKernelGetParamInfo` in every build mode, CUB behind `cub_shim.cu`; launches go through `cuLaunchKernelEx` from `src/ggml/cuda/`. Env flags `GGML_CUDA_ENABLE_UNIFIED_MEMORY`, `_NO_PINNED`, `_REGISTER_HOST` are `atoi != 0`. A CUDA build's own executables link the host's `libstdc++.so` for `nvcc`'s objects; a gate's never does (`moduleArgs` and the references' ggml leave it out, Zig's libc++ supplying `cub_shim.o`): on the line it wins `__gxx_personality_v0` and every throw in upstream's code aborts. Every GB10 gate runs on the default CUDA build.
- **Vulkan**: host in `src/ggml/vulkan/`; the carried GLSL is compiled by the SDK's `glslc` through `build/vulkan_shaders_gen.zig` (the port of `vulkan-shaders-gen.cpp`, held to it by `vk-gen-diff`), once per build graph and embedded (`build/vulkan_shaders.zig`): the gates share one generation, since `glslc -O` is not reproducible on `tri_f16`. No C++ compiles on a `-Dvulkan` path. It builds for Windows too: the loader links as `vulkan-1`, and `vulkanOptions` probes `.tools/vulkan` through the build root's handle, so `-Dvulkan` configures when llama.zig is a dependency (`accessAbsolute` asserted on its relative root). Four GB10 arms: coopmat2, KHR coopmat, none, none without integer dot. Vulkan gates build `-Dcuda=false`.
- **`supports_op`** on CUDA and Vulkan is the C's predicate alone. `-D<backend>-port=false` builds upstream's host layer for the gates.

## Gates

**A gate proves nothing until it has failed.** Inject a fault, watch it fail, undo by reverse replacement. Confirm the build succeeded and the artifact changed (a failed build leaves the old library; a script run directly links whatever `zig-out/lib` holds, so rebuild first -- the `make` targets do). Confirm the injection changes the computation. A checker that silently skips input looks like one that passes.

- Compare on **bits**, never a tolerance. Bit-exact gates build `--release=fast` on both sides; optimization level and compiler move bits.
- **A gate's input distribution is part of the gate**: amplitudes, tie cases, thread counts, shapes straddling thresholds.
- **A gate's optimization level is part of what it sees**: only safe builds (`parity-cli`, `FIT_DIFF_O=ReleaseSafe`, `chat-parse-diff`) catch UB.
- `testing/scripts/check-reference-pin` aborts every bit-exact gate unless zmake's checkout and tarball match the pin.
- `make validate` = format, scaffold, unit tests, ported tests (debug and release), `port-coverage`, `port-links`, `graph-diff`. Consistency, not correctness.
- `zig build test -Dtest-filter=...` skips non-matching codegen and a filter matching nothing looks green: check the count, run unfiltered.

| Gate | What only it sees |
|---|---|
| `graph-diff` | Constructor output (op, shape, strides, `op_params`, `src`); a halved softmax scale |
| `backend-ops` (`--diff`) | 30,010 op configs, Metal vs CPU at a tolerance; crashes and missing kernels, not values |
| goldens (`vecdot-`, `vec-`, `quants-golden`) | Unreachable `_generic` dot products and float reductions, exact bits; `generic` siblings |
| `header_layout_golden`, `llama_`, `mtmd_header_layout_golden` (`gen-header-golden`, run by `test-port`, `test-llama`, `test-mtmd`) | Every ported ggml, `llama.h` and `mtmd.h` struct's size, alignment and field offsets, every enum constant, enumerator order and macro, against the C headers |
| `ops-diff` | Every CPU op on bits, 1 and 3 threads, amplitudes 1 and 30; reference writes quantized blocks, port replays |
| `repack-diff` | The 36 repack kernels and 12 converters, 4 and 20 rows |
| `node-diff` (`ARGS=--gpu`) | Every node of a real decode on bits, per node and fused; `--gpu` is the only Metal host-layer gate |
| `metal-diff` | Metal buffer-type/device vtables, fusion table, `get_alloc_size` |
| `metal-ops-diff` | Metal encoders on bits for ops a Qwen decode lacks; sentinel-filled `dst` |
| `tuning-diff` | 10.3M flash-attention tuning lookups |
| `struct-layout` | Metal structs and constants by offset; `cuda-struct-layout` likewise |
| `abi-check` | By-value struct entry points called as C does |
| `sched-diff` | Scheduler backend assignments (parity cannot see *where*) |
| `parity-cli`, `parity-port` (`-cpu`) | Whole binary vs a C driver; coarse (doubling `freq_base` passes) |
| `context-diff` | Context, batch, KV/recurrent memory, graph, state API: every node and log line, 9 configs |
| `arch-model-diff`, `mtp-diff`, `gemma4-assistant-diff` | Every architecture, MTP heads, the assistant model, on fixtures |
| `moe-slru-diff` | The MoE cache policy (an expert elsewhere computes the same bits) |
| `sampler-diff`, `libcxx-diff`, `regex-diff` | Sampler and grammar; libc++ sort/heap/RNG; `std::regex`/`wregex` over all code points |
| `unicode-diff`, `vocab-diff`, `arch-diff`, `loader-diff`, `api-diff` | Unicode tables, vocabularies, arch tables, metadata loading, every other `llama.h` entry |
| `jinja-diff` | Template text, input marks and part boundaries, under two time zones |
| `json-`, `schema-`, `peg-`, `chat-parse-`, `chat-msg-diff` | The chat stack, against upstream's tests recorded and replayed |
| `cnv-diff` | `llama-cli -cnv` vs a reference conversation over upstream's chat stack; prefix reuse |
| `fit-diff` | `--fit` on fake GPUs; every arm of `fit.cpp` reached |
| `tools-diff` | The tools, `llama-tts`, `llama-mtmd-cli`: stdout, stderr, exit, written files |
| `mtmd-diff` (+ `-image-`, `-audio-`, `-decode-diff`, `mtmd-exports`) | libmtmd on mmproj fixtures, preprocessors, decoders |
| `spec-diff` | Speculative drafters, n-gram stores |
| `server-task-diff`, `http-diff`, `server-diff` | Server data layer; HTTP on the wire; whole server on transcripts (`--self` first) |
| `server-core-consumer` (`test-server-core`) | `llama-server-core` as a consumer builds it: exported names, one `llama.h`, the API compiled, a completion run; Windows compiled |
| `blas-diff`, `blas-node-diff` | BLAS backend |
| `adapter-`, `quant-`, `opt-`, `opt-llama-`, `meta-`, `batch-`, `chat-diff` | LoRA/control vectors, quantizer, optimizer, meta backend, batch, chat API |
| `host-arms-diff` | Thread priority, affinity, NUMA, default seed |
| `cuda-ops-`, `cuda-node-`, `cuda-backend-diff`, `cuda-parity-cli` | CUDA (GB10) |
| `vk-repro`, `vk-ops-`, `vk-node-`, `vk-backend-diff`, `vk-push-layout`, `vk-parity-cli` | Vulkan (GB10); `test-backend-ops` never calls `graph_optimize`, `vk-node-diff` does |
| `vk-gen-diff` | The shader generator: every variant, define, `glslc` flag and output byte against `vulkan-shaders-gen.cpp`, under each feature set, with a stand-in `glslc` (no GPU) |
| `x86-gates`, `win-host-diffs` | x86 kernels and host arms on Windows silicon |
| `arm-win-gates`, `arm-win-host-diffs` | CPU ops, a real decode and host arms on Windows arm64 silicon, at `generic` and `oryon_1` |
| `check-carried` | A carried file that drifted from upstream's, or one upstream deleted |
| `port-links`, `port-coverage` | Citations; symbol contracts (maintenance, not correctness) |
| `xcframework-check` | Drop-in compatibility with upstream's xcframework |
| `check-fetchable` | The port fetched by URL (`git archive`, no submodule, no zmake): `llama`, `ggml`, `llama-server-core` built and a completion run on the host, compiled for x86_64/aarch64 Linux and x86_64 Windows, `llama-server -Dui` from the read-only package. A `.path` dependency, a read of `llama.cpp/`, a path relative to the working directory |

Diagnostic, not a gate: `testing/scripts/vecdot-prefix` finds the first diverging row prefix of a dot product.

## Toolchain traps

Zig **0.17.0**, 0.16-style std (`std.process.Init`, explicit `std.Io`, `std.Io.Writer`).

- **`p.*.arr[i]` through `[*c]T` miscompiles** (indexes by the whole array). Narrow with `impl.one` first.
- **A small `extern struct` received by value across the C ABI reads zeros** unless its size is a multiple of 4 with no padding. Take an integer of the same size and `@bitCast`; add it to `testing/harness/abi_structs.c`.
- **`compiler_rt` shadows libm's `expf`/`logf`**: no `@panic` in libraries; native Linux executables link gcc's `libgcc.a` first (`llamacpp.addLibgcc`); `libm_check` guards it.
- **`std.c.LC` is glibc's numbering on every OS** (Darwin and Windows: `LC_ALL` 0, `LC_CTYPE` 2, `LC_NUMERIC` 4): use `libc.LC`. **`std.c.mlock` demands a page-aligned address**; C's takes any.
- **`std.c.Stat` is `void` on Linux and Windows** (`stdlib/fs.zig`); `std.c.clock_gettime` on Windows (`stdlib/clock.zig`); `std.c.write` takes a `HANDLE` on Windows (use `_write`).
- **`char` is `c_char`**, unsigned on aarch64 Linux.
- **`iN`/`uN` are type names**: the C's `i0`, `i11`... become `j0`, `j11`, digit for digit.
- **A Zig range `a..b` with `a > b` is illegal** where the C loop runs zero times.
- **A struct returned by value must not point into itself** (`Model.ownTensorSplit`).
- **No `@fence`**: `fetchAdd(0, .seq_cst)` on the field the C names. Keep the C's orderings verbatim.
- **No C variadic can be defined** on aarch64 Linux: the logger formats with `snprintf` over a tuple.
- **x86:** declare `extern fn @"llvm.x86..."` with `callconv(.{ .x86_64_sysv = .{} })`; `va_list` is a pointer parameter (`impl.cVaList`); the ggml library sets `use_llvm`.
- **`zig translate-c` on a cache hit hangs when stdout is a pipe**: redirect to a file.
- **Zig caches a build's configuration, the Apple SDK path in it**: after an Xcode update a cached configure names the old SDK (`MacOSX27.2.sdk`), and a non-native macOS build (`-Dcpu=...`, zmake's included) falls back to Zig's bundled headers beside the new frameworks (`vDSP.h`: `-Welaborated-enum-base`). Delete that checkout's whole `.zig-cache` (a partial delete leaves dangling manifests).
- 0.17 renames: `dupeZ` -> `dupeSentinel(u8, x, 0)`; `.decls` -> `decl_names`; no `**`; `@intFromEnum` -> `@backingInt`. Comptime loops over declarations need `@setEvalBranchQuota`.

## Float contraction

`zig cc` contracts `a*b + c` to FMA (`-ffp-contract=on`); Zig code is strict. **Name a fusion (`@mulAdd`) only where an oracle can say you got it wrong.**

- Quantizers (`src/ggml/quants/`): never fused; goldens built `-ffp-contract=off`.
- NEON kernels, `xielu`, repack epilogues (`cpu/repack/epilogue.zig`): fused where measured. Clang fuses the **left** operand of the `+`. In `sumf += d*x - m*y` only `fmadd(d, x, -(m*y))` fuses.
- Vectorized reductions `acc += a[i]*b[i]`: groups rounded, only the tail fused (`stdlib.strict`: `strictDot`, `strictLoopVectorized`, `strictSplit`; libmtmd uses it too). Interleave is per CPU model (`stdlib.strict.strict_loop`; A14+ and `oryon_1` = 4, `generic` and A7-A13 = 8); an unmeasured model is a compile error.
- Darwin folds `sinf`/`cosf` into `__sincosf_stret` (`ops/common.zig`'s `sinCos`); Linux does not (`-fmath-errno`, `simd.math_errno`).
- Read the whole loop's disassembly, not one `fmadd`.

## NEON and CPU targets

- NEON integer arithmetic wraps (`+%`, `*%`); `vaddvq_f32` is pairwise, not `@reduce(.Add)`; `vshlq_u8` shifts right on negative counts; `vmaxq_f32` is `FMAX` (NaN-propagating), not `@max`.
- `neon.dotq_s32`/`mmlaq_s32` call `sdot`/`smmla` by LLVM intrinsic name when available; portable forms otherwise. **`neon.ggml_vdotq_s32` is not `neon.dotq_s32`** without dotprod: call the one the C spells.
- Write kernels against `simd.F32`/`simd.F16` (`simd-mappings.h`), never hard-coded lane counts.
- **Gate `src/ggml/cpu/` changes at `GATE_CPU` default, `apple_m3` (i8mm: two rows per call, different repack shapes), `generic` (Linux arm64 baseline), `apple_a7`, `apple_a12`.** `testing/scripts/gate-cpu` checks both libraries were really built for that CPU. `generic` gives Linux's CPU, not its OS defaults.
- x86: load vectors through a vector pointer, never an array `@bitCast`; run-time shift counts via `psrli`/`pslli`; v3 has F16C and BMI2 (port that arm); a harness without `ggml_cpu_init` reads an all-zero fp16 table. AVX-512 is the AVX2 code at twice the width (`repack/x86/wide.zig`); confirm 512-bit code by disassembly. AVX512-BF16/FP16 are a compile error until gated.
- Windows: `std::random_device`, `wchar_t` and the C ctype table differ (the clock seed, 16-bit `wregex`, `[[:blank:]]` misses `\t`).

## libc++ reproduction

`stdlib/libcxx.zig` and `src/llama/regex.zig` reproduce the libc++ the reference links (Zig's bundled 22.1.8; headers identical to Apple's 22.1.6), not any correct algorithm.

- `make_heap` takes a different path for arithmetic element types.
- `<regex>`'s class/collating tables and `__match_any_but_newline` live in the dylib; measured, not guessed. `wregex` differs from `regex` (U+2028/9, names >= 127, `\u`, narrowing).
- `unordered_map` order matters (`llama-vocab.cpp` picks the first EOT match): `libcxx.StringMap` reproduces CityHash64 (Apple's unfixed 32-bit shift), prime growth, rehash.
- `std::sort` is insertion sort below 30 elements: ties only reorder in long ranges.
- `regex_iterator` is two flags (`__no_update_pos`, `match_prev_avail`), not a loop.

## Where the C is unspecified

Excluded from goldens, not matched:

- `quantize_row_iq4_nl_ref` reads uninitialized memory on an all-zero block; ours zeroes.
- 1-bit split search depends on `qsort`'s tie order; ours breaks ties on index.

## CLI and chat

- **The CLI compiles libllama's module into itself** (`@import("llama")`); `fit.zig` calls `llama-ext.h` functions as Zig. Output limit `n_outputs_max = 1`.
- **Chat renders through `cli/common_chat`**; `cli/chat.zig` keeps the CLI's `Segment` type and the renderer `jinja-diff` gates. Templating is opt-in (raw completion is what `make port`/`make ref` diff); any chat flag turns it on, `--no-jinja` vetoes.
- **Input is marked as upstream marks it**; zigjinja's provenance carries marks through what upstream carries them through. `bos_token`/`eos_token` are template text. Empty parts are parts.
- **Marks survive only on the AST path**: `Compiler.compile(template, false)`, never the bytecode VM.
- A render that produced nothing from a non-empty conversation is rejected (`{% bogus %}` renders empty).
- `-cnv` re-renders the whole history each turn and keeps the common token prefix. **`llama_memory_seq_rm` returns false on hybrid models** (Qwen3.5): clear the cache then.
- `upstream_flags.zig` (generated) separates "unsupported" from "unknown" flags.

## Building

```sh
zig build cli             # llama-cli (the port's build: build.zig)
zig build test            # unit tests; test-cli for the CLI's (~6s)
testing/scripts/sync-build reference   # the gates' inputs: llama-ref.o, ggml-module.args
testing/scripts/sync-build test-port   # ggml's unit tests and goldens (also test-llama, test-mtmd)
make validate             # fast consistency check
make port / make ref      # same loop, port vs stock C; must match (MODEL PROMPT NPRED TEMP SEED=42 ARGS)
make zmake                # build the reference through llama.cpp.zmake
make benchmark            # one chat turn's parameters, TTFT, tok/s, resources; rows match zmake's `make benchmark`
```

- **Gates build through `testing/scripts/sync-build`**, never the root's `zig build`: it is `zig build --build-file testing/build.zig` sharing the root's `.zig-cache` and `zig-out`, and has every root step too. A new reference or gate build goes under `testing/build/`, through the root's builder (`dep.builder`) so its paths are the repository's.
- **The checkout path has a space.** Quote every path in recipes; never pass an absolute path to a make function or use one as a target. macOS make is 3.81 (no `.SHELLFLAGS`).
- `sanitize_c = .off` for upstream (not UBSan-clean); never `-fobjc-arc`.
- zmake compiles the release tarball named in its `build.zig.zon` (fetched into `zig-pkg/`); the nested `llama.cpp.zmake/llama.cpp` checkout remains for `types-golden` and `check-reference-pin`.
- `make ref-chat` runs upstream's REPL `llama-cli`, which has no raw-completion mode; it will not match `make port`.
- Timings from `make port`/`make ref` are not a port-vs-C comparison (`make ref` links Apple-clang libraries; prompt figures swing).
- macOS SDK resolution: `build.zig`'s `Xcode` helper; `appleSdk` gives it to Apple targets only, never to a Windows or Linux one.

## Code conventions

- **`../styleguide/ZIGSTYLE.md` governs code that is not a port** (new files in `cli/`, `tools/`, `stdlib/`, `build/`, `testing/`; `cli/benchmark.zig` is the model): one struct per file named for it, `const Self = @This();` first, helpers inside the struct, qualified calls (`Self.row(...)`, `std.heap.ArenaAllocator.init(...)`, never `.init(...)`), a scoped logger (`.llamazig_<file>`), `std.mem.find*` over the deprecated `indexOf*`.
- **Where this file and the guide differ, this file wins**: ported code keeps upstream's names, free functions and file layout; same-directory siblings import by name; library code (`src/`, `stdlib/`) has no `std.log`. Older files are not converted wholesale.
- **Barrels.** Each directory's `module.zig` re-exports its files (`pub const x = @import("x.zig")`) and forces nothing. A file outside a directory reaches it only through that directory's barrel (`const quants = @import("../../quants/module.zig"); quants.blocks.X`); a parent's file through the parent's barrel (`const mtmd = @import("../module.zig"); mtmd.clip.x()`). Same-directory siblings import each other by name; a file importing its own barrel names it `mod`. `src/root.zig` is docs-only.
- **No file-scope member aliases** (`const libc = @import("stdlib").libc;`, `const Vocab = mod.Vocab;`, `const c = impl.c;`): write the full path at the use (`stdlib.libc.write(...)`). Values in a function may be named.
- **The C API is the library's, not the consumers'.** Ported code declares `pub fn … callconv(.c)`, never `export fn`; each library's `lib.zig` (`src/ggml/lib.zig`, `src/llama/lib.zig`, `src/mtmd/lib.zig`) is the one place those become C symbols, and the library's barrel forces it only when that library is the compilation root or under test. `tools/server/core.zig` is `llama-server-core`'s own C-FFI root. No other `comptime {}` keeps code alive: static layout checks only. `cli/`, `tools/` and the server call the Zig API (`llama.api.llama_decode(...)`). Harnesses call upstream by C name.
- Allocator first, owner frees; `init(allocator, ...)` stores it.
- `init` returns an error union even when it cannot fail.
- Public functions: doc comment with a bullet per parameter and `- Returns:` (what it borrows, how long), as the guide has it; older files say `Parameters:` and `Return:`. Struct `///` says why it exists.
- Tests at the bottom under `// ---` / `// Unit Tests`, starting `test { std.testing.refAllDecls(...) }`. `std.testing.allocator` is the leak check.
- Executables stay thin: `main.zig` unpacks `std.process.Init` and delegates.
