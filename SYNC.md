# SYNC.md -- the upstream-sync prompt

Moves the port forward through upstream's releases, one tag per run. Say "run
SYNC.md". Re-runnable: it reads its state from "Current state" below.

## Settings

| Setting | Value | Meaning |
|---|---|---|
| Stop after | `latest` | A release tag (`v1.1.0`), or `latest` |
| Push | `yes` | `git push origin master` after each sync commit, so the other machines can pull it; `no` stops at each sync's pickup |

## Rules

- **One release at a time.** Never jump a tag, never move to `master`.
- **Upstream is `https://github.com/ggml-org/llama.cpp`**, fetched by URL, never by whatever remote the checkout names.
- **Every citation ends a sync at the new basis.** Unchanged ones are repinned mechanically; only entries in "Deferred" below may lag.
- **New features inside the ported scope are ported in the same sync.** Deferring one needs a reason in "Deferred".
- **Mac gates block the sync. Other machines' gates go on "Open pickups"** and must clear before the next sync starts.
- **Version:** `build.zig.zon` is the bare upstream tag after a sync (`1.0.0`); any commit between syncs adds `+N` (`1.0.0+1`).
- **Granted:**
  - moving `llama.cpp/` and `llama.cpp.zmake/llama.cpp` to the next tag, and `.gitmodules`;
  - editing `llama.cpp.zmake`'s `build.zig`, `build.zig.zon` and `Makefile` for that release, and committing there;
  - one commit per sync here, plus one per pickup fix; pushing `master` when **Push** is `yes`;
  - fixing `../zigjinja` on its current branch when `jinja-diff` needs it: commit there, tag the next `vX.Y.Z` and push the tag, then `zig fetch --save=zigjinja "git+https://github.com/mlavergn/zigjinja?ref=<tag>#<sha>"` here. Delete the old entry first: `--save` over an entry keeps its fields and writes no hash. Never a `.path`: a consumer fetching the port cannot reach one (`check-fetchable`).
  - refreshing the carried files (`testing/scripts/carry-upstream`; never hand-edited).
- **Forbidden:** editing anything under `llama.cpp/` or `llama.cpp.zmake/llama.cpp/`; adding a dependency; force-pushing; changing Settings.

## Current state

- **Pin:** `build/upstream.zig` -- `v1.1.1`, `1579b0254`, build `b12977` (ggml 1.2.0). `testing/scripts/check-reference-pin` holds the submodule, zmake's checkout, its tarball URL and the version literals to it.
- **zigjinja:** `v4.0.0` (`0962de2`, on its `main`), fetched by URL (`build.zig.zon`).

### Open pickups (v1.1.1)

The v1.1.1 sync ran on the Mac; its CUDA, Vulkan and Windows gates ran before the commit on the merged tree, shipped as a patch. Every machine's checkout predates the history rewrite of 2026-12-10 (`Co-Authored-By` trailers removed): `git fetch && git reset --hard origin/master` first, then move `llama.cpp/` and zmake's checkout to `1579b0254`, zmake to `db27ea8`, zigjinja to `0962de2`.

- **Mac: clear.** Every Mac gate on the merged tree; the CPU set at `baseline`, `apple_m3`, `generic`, `apple_a7` and `apple_a12`.
- **GB10 (`spark-dbff`): clear.** CUDA host compiled at B; `cuda-ops-diff` 22,632/22,632 bit-identical (the new Inkling 2, internal-op, indexed-bias and scaled-matmul cases fault-injected), `cuda-node-diff`, `cuda-backend-diff`, `cuda-parity-cli`, `parity-port` (`-Dcuda=false`). Vulkan: `vk-ops-diff` on all four arms plus the Xe and no-halo variants, `vk-node-diff`, `vk-backend-diff` (its `moe_norm_bias` case fault-injected), `vk-push-layout`, `vk-parity-cli` on all four arms. Linux arm64: the CPU set at `baseline` and `generic`, `host-arms-diff`, every model, libmtmd, chat, tools and server gate; `server-diff tools` ran `stdlib.subproc.spawnJob`'s fork and exec on glibc. `parity-cli` (a safe build on CUDA) found the Inkling 2 short-conv fusion narrowing a null `src[1]` before its op check, fixed in v1.1.1+1. `mtmd-decode-diff` ran on the Mac's corpus (`sips` and `afconvert` are macOS only); `tts.cases`' "penalised" case ends at frame 15 on both sides here (upstream's `gen_code` encode fails), identical in every output.
- **DESKTOP-BR7J5S9: clear.** `x86-gates` at `x86_64_v3` (the tiled `src1` checks among them), `win-host-diffs`, the 1M-deep `json-diff`; `llama-cli.exe` and the tools build.
- **LAPTOP-7VRPJ0S9: clear.** `arm-win-gates` at `generic` and `oryon_1`, `arm-win-host-diffs`; `llama-cli.exe` and the tools build for `aarch64-windows-gnu`.
- **Self-contained build (v1.1.1+2): clear.** The port builds from its own tree (carried kernels, shaders, headers and manifest; ported Metal Objective-C, shader generator and headers), compiles into each consumer and each gate from source (no archive but `llamazig.a`), and the sync has its own build (`testing/build.zig`, `testing/scripts/sync-build`).
  - **zigjinja: clear.** Public, tagged `v4.0.0` on `0962de2`, fetched by URL; `check-fetchable` passes on the working tree: a completion in-process, x86_64/aarch64 Linux and x86_64 Windows compiled, `llama-server -Dui` from the read-only package.
  - **Windows: clear.** DESKTOP-BR7J5S9: `x86-gates`, `win-host-diffs`, `json-diff`; LAPTOP-7VRPJ0S9: `arm-win-gates`, `arm-win-host-diffs` at `generic` and `oryon_1`; `llama-cli.exe` and the tools build for both and start there.
  - **GB10: clear**, on the default CUDA build: every CUDA and Vulkan gate (all four arms), the CUDA build from the carried kernels and headers, the Linux arm64 CPU set at `baseline` and `generic`, every model, libmtmd, chat, tools and server gate, `context-diff` and `arch-model-diff` with their GPU-only cases. `parity-port` built `-Dcuda=false`. The exceptions are listed under "Known not to reproduce against itself".
  - **Mac: clear.** Every Step 6 gate through `testing/build.zig`, the CPU set at all five CPUs, `check-fetchable` on the working tree.
- **Vulkan host-allocation lock (v1.1.1+3): open.** `buffer.zig`'s `host_allocations_mutex` is a `stdlib.sync.Mutex`, not a pthread rwlock.
  - **GB10:** `vk-backend-diff`, `vk-node-diff` and `vk-parity-cli`, built `-Dcuda=false`.
  - **Windows:** a run of `llama-cli.exe` built `-Dvulkan` on a machine with a Vulkan driver. It links from the Mac for `x86_64-windows-gnu`, over an import library made from zmake's `vulkan-1.def`.
- **JWHLPTOP: excluded** (no access). Carries every AVX-512 item since v0.4.0, now including `ggml_vec_dot_f16_f32` and Q2_0's AVX512-VBMI/VNNI arms.

### Known not to reproduce against itself

Not port bugs; run `--self` before reading a failure here.

- GB10: `server-diff` `parallel`, `sleep`, and `decision`'s `!parallel` block (CUDA batches concurrent requests by timing; the 1 s idle timeout races startup); `sched.cases:93` (`loading` or `loaded` after a 2.5 s sleep: 1 of 3 runs, on both sides).
- GB10: `server-diff cache`'s `cache.cases:3` (the whole log), `--self` too.
- GB10: `tools-diff`'s `tts` "penalised" case: upstream's `gen_code` encode fails at frame 15 here, so the reference's exit differs from the case's expectation; the port's output matches it. And `tokenize`'s `-m ggml-vocab-llama-spm.gguf` with no prompt: upstream's background logger can lose its last line at exit (1 run in 3).
- GB10: `fit-diff`'s real-device (`metal-*`) cases: device free memory there is the system's, so the reference differs from itself.
- Mac and GB10: `server-diff tools`' startup cases (`tools.cases:319`, `321`, `327`, and `329` on the Mac, `330` on the GB10): the ports are not masked, and `--self` differs the same way.
- Mac: `server-diff realtime`: hangs, `--self` too.
- Mac: `server-diff audio`'s `GET /health` after an abort (`audio.cases:82`): which connection error the dead server gives, refused or reset, races its exit (1 run in 4).

---

## Steps

### 0. Preflight (every run)

1. `git status` clean here, in `llama.cpp.zmake` and in `../zigjinja`; no other agent or `zig build` running in this tree (`ps`). Otherwise stop and report.
2. Basis A = the pin above.
3. Next tag B:
   - `git -C llama.cpp fetch --tags https://github.com/ggml-org/llama.cpp.git`
   - `gh api 'repos/ggml-org/llama.cpp/releases?per_page=100'`: non-prerelease `v*` entries only (skip `bNNNNN`), `sort -V`, patch releases included; B is the first after A.
   - B must resolve to `gh api repos/ggml-org/llama.cpp/commits/<tag> --jq .sha`. Never use `target_commitish` (it is the branch head, later than the tag).
   - None: report the port is current and stop.
4. Any pickup open above: run it (Step 8) first.

### 1. Measure

- `git -C llama.cpp diff --stat A B`, `git log --oneline A B` over ported paths, plus the release notes.
- Scratchpad sizing note: files changed, lines ±, new/deleted files, new architectures, ops, flags, `llama.h` symbols.

### 2. Move the reference

1. Check out B in `llama.cpp/` and `llama.cpp.zmake/llama.cpp`; update `.gitmodules` (`branch = B`), zmake's tarball URL in `build.zig.zon`, and `build/upstream.zig` (tag, `LLAMA_VERSION`, `GGML_VERSION` from `ggml/CMakeLists.txt`, commit, build number from `git describe --tags --match 'b*'`). Set `build.zig.zon`'s `.version` to B now.
2. Sources added, moved or deleted: update `llama.cpp.zmake/build.zig` and `build/llamacpp.zig`.
3. Rebuild the zmake reference and `testing/scripts/sync-build reference`, both `--release=fast`. **Hash the artifacts and confirm they changed**: a failed build leaves A's library and every gate passes against it.

### 3. Work list

- `testing/scripts/upstream-map A B` > scratchpad. Three kinds: touched Zig functions; unmapped hunks (new definitions, uncited files, headers, structs, macros); deletions.
- Each item ends ported, deferred (with a reason, in "Deferred"), or out of scope (per "Scope").

### 4. Regenerate

Never hand-edit generated files. `build/upstream.zig` must already be at B.

- Carried files: `testing/scripts/carry-upstream`, then `make check-carried`. `git status` on the carried trees: a file added or removed may need `build/llamacpp.zig` (CUDA sources, the Metal embed list) or the script's table.
- Ported headers: port each changed declaration of `ggml*.h`, `gguf.h`, `llama.h` and `mtmd.h` where its citation sits (`src/ggml/`, `src/llama/api/types.zig`, `src/mtmd/mtmd.zig`), then `gen-common-tables` and `gen-header-golden`; `zig build test-port`, `test-llama` and `test-mtmd` hold every struct, constant and enumerator to the headers.
- Scripts: `gen-arch`, `gen-kargs` (then `zig fmt`, `make struct-layout`), `gen-hparams`, `gen-model-tables`, `gen-layer`, `gen-unicode-data`, `gen-mtmd-names`, `gen-vk-push`, `gen-tuning-table` (then `make tuning-diff`), `gen-upstream-flags`, `iq-grids`.
- A generator that stops on new C++: extend the generator, never the output.
- Hand-kept lists they feed: `impl_c.zig`'s `count`, `testing/harness/struct_layout.cpp`'s constants.
- Goldens: `make buildmacos` first (they link upstream's CMake build), then `vecdot-golden`, `vec-golden`, `quants-golden`, each also with `GOLDEN_CPU=generic`.
  - Delete the untracked `testing/golden/cpu_quants_golden_generic.zig` it writes.
  - Restore `quants-golden`'s `IQ4_NL` `zeros` line (uninitialized read upstream; differs every capture).
- Fixtures: `arch-fixtures`, `mmproj-fixtures`. Compare the "no fixture" count with the last sync's.
- GB10 only (to the pickup): `gen-fattn-config`, `gen-mmq-config`, the CUDA fatbins and kernel table, the Vulkan SPIR-V.
- **Diff every regenerated file**: a new ordinal, field or argument has a consumer to port.

### 5. Port

Mechanical moves first:

- `testing/scripts/upstream-map --repin A B`: moves every citation whose definition is unchanged; refuses changed ones.
- `testing/scripts/upstream-relines --write A B`: moves the `"<file>.cpp", <LINE>` literals passed to `impl.assert`/`impl.abort`.
  - **Run once**; it is not idempotent.
  - `--keep <zig>:<file>:<N>` for literals already set by hand; `--skip <prefix>` for files another agent is editing.
  - Its "changed at B" list is hand work.
- After everything else: read `testing/scripts/upstream-literals` (catches literals behind a name). A report, not a gate: check each before fixing.

Then by hand, in dependency order: ggml core, CPU kernels, backends, libllama, libmtmd, `cli/`, `tools/`.

- Every touched definition re-read and cited at B: ``(file.c:N @<B-sha>)``. `AGENTS.md`'s porting rules apply.
- Port CUDA and Vulkan host changes here too; the GB10 gates them.
- New in upstream:

| New | Do |
|---|---|
| Architecture | `src/llama/models/` file, registry entry, hparams arm, `arch-model-diff` fixture |
| Op | Constructor, CPU kernel, `metal/ops.zig` encoder, CUDA and Vulkan host, `supports_op` everywhere, `graph-diff` and `ops-diff` cases |
| Sampler | Port plus `sampler-diff` coverage |
| Flag | `cli/args.zig` or `tools/common/`, `upstream_flags.zig`, a `parity-cli`/`tools-diff` case |
| `llama.h`/`mtmd.h` symbol | `api/` plus export; `nm` count equal to the reference |
| Projector type | `arms_*.zig` arm, `mmproj-fixtures` type |
| Tool or backend | Out of scope: add it to "Not ported" |

- Sub-agents: disjoint files, own scratch dirs; nothing registered in a `module.zig` until `testing/scripts/sync-build test-llama` passes with it.
- Done when: `port-links` clean (bar "Deferred"); `git grep '@<A>' src cli tools` empty; `check-reference-pin` passes; every file header's "at vX (`sha`)" line moved.

### 6. Mac gates (block the sync)

1. `make validate`. With `../styleguide/Makefile.in`, `validate` runs `clean` and `zig fmt`: generate fixtures **after** it.
2. Bit-exact CPU set -- `ops-diff`, `repack-diff`, `node-diff`, `parity-port`, `parity-port-cpu` -- at default `GATE_CPU`, `apple_m3`, `generic`; plus `apple_a7`, `apple_a12` if `src/ggml/cpu/` changed.
3. `node-diff ARGS=--gpu`.
4. Every other Mac gate:
   - `graph-diff`, `backend-ops --diff`, `sched-diff`, `metal-diff`, `metal-ops-diff`, `tuning-diff`, `struct-layout`, `abi-check`, `vk-gen-diff`
   - `sampler-diff`, `libcxx-diff`, `regex-diff`, `unicode-diff`
   - `vocab-diff`, `arch-diff`, `loader-diff`, `context-diff`
   - `arch-model-diff`, `mtp-diff`, `gemma4-assistant-diff`, `moe-slru-diff`
   - `jinja-diff`, `cnv-diff`, `fit-diff` (also `FIT_DIFF_O=ReleaseSafe`), `tools-diff` one tool at a time
   - `json-diff`, `schema-diff`, `peg-diff`, `chat-parse-diff`, `chat-msg-diff`, `spec-diff`
   - `server-task-diff`, `http-diff`, `server-diff` one case file at a time
   - `blas-diff`, `blas-node-diff`, `mtmd-gates`
   - `api-diff`, `adapter-diff`, `quant-diff`, `opt-diff`, `opt-llama-diff`
   - `meta-diff` (after the port and zmake's library are built for the same `-Dcpu`: it links one against the other), `batch-diff`, `chat-diff`, `host-arms-diff`
   - `parity-cli`; `xcframework-check` after `make -C xcframework upstream`
   - `check-fetchable` (the port as a consumer fetches it, on the commit's tree: run it on the commit before pushing, or on a scratch `git commit-tree` of the working tree)
- A gate that did not build is not a pass.
- Every case added this sync: inject a fault, watch it fail, undo by reverse replacement.
- Fix the port, not the gate, unless the gate is wrong.

### 7. Record

- `HISTORY.md`: one entry for B (see its format).
- This file: "Current state" (pin, zigjinja, open pickups for B, all `open`), "Deferred".
- `AGENTS.md`: every count that changed (exports, architectures, projector types, gate counts, pinned tag). A stale number is a bug.

### 8. Pickups

Must clear before the next sync. The commit (Step 9) reaches GitHub first -- or, to run them beside Step 6, carry the uncommitted tree as a commit object (`git commit-tree` from a scratch index, never on a branch) in a bundle to a local branch there, and bring every fix back before committing.

Reaching the machines: `../ziglink`'s `linksvc` (`zig-out/bin/linksvc`).

- `tty <agent>` for a shell; it needs a terminal, so script it as `script -q /dev/null linksvc tty <agent>`, sending the command line only once it prints `Connected` (about 10 s), one command line per session, long jobs under `nohup`.
- `push <agent> <exe> --run` for programs. Executables only: ship files as a tar inside a carrier program (rebuild it with a changing `-D`; `zig cc` does not track an `.incbin`'d file).
- One updater host on the Mac: concurrent pushes refuse each other (`testing/scripts/win-run` retries).

Per machine:

- **GB10** (`spark-dbff`, `~/src/mlavergn/llama.zig`; needs a `llama.cpp.zmake -> ../llama.cpp.zmake` symlink):
  - Step 4's GB10 regenerations, committed back from the Mac
  - `cuda-ops-diff`, `cuda-node-diff` (per node and fused), `cuda-backend-diff`, `cuda-parity-cli`
  - `vk-toolchain` if the pin moved; `vk-repro`, `vk-ops-diff`, `vk-node-diff`, `vk-backend-diff`, `vk-push-layout`, `vk-parity-cli` on all four arms. `vk-node-diff` and `vk-backend-diff` loop the arms themselves; the others take it from the environment: `GGML_VK_DISABLE_COOPMAT2=1`, then plus `_COOPMAT=1`, then plus `_INTEGER_DOT_PRODUCT=1`
  - Linux arm64 CPU set, `host-arms-diff`, every model, libmtmd, chat, tools and server gate. Not `sampler-diff`, `graph-diff`, `sched-diff`, `meta-diff` or `opt-diff` (macOS only). Every gate on the default (CUDA) build but `parity-port`, as `SYNC_BUILD_FLAGS=-Dcuda=false make parity-port`: zmake's reference has no CUDA, so the default build would compare the port on the GPU with the reference on the CPU. `server-diff` through the script without `SERVER_UI` (the GB10's Node is older than the UI's 20); its `ui` case runs on the Mac
- **DESKTOP-BR7J5S9:** `make x86-gates` at `x86_64_v3`, `win-host-diffs`, the 1M-deep `json-diff`; `llama-cli.exe` and the tools build. `[The Agent could not open a terminal]` usually means Application Control refused the binary; run it in a `tty` to see.
- **LAPTOP-7VRPJ0S9** (Windows 11 arm64, Snapdragon X): `make arm-win-gates`, `make arm-win-host-diffs` (`ARM_WIN_MODEL` is the model under the agent's `.config\link\files`, where `linksvc push --file` saves it); `llama-cli.exe` and the tools build for `aarch64-windows-gnu`.
- **JWHLPTOP** (unavailable): `make x86-gates` with `X86_CPU=x86_64_v4`, then `tigerlake`; confirm 512-bit code by disassembly.
- Everywhere: find each named case in the gate's output; a total does not say which cases ran.

Fix failures on the Mac, commit (`… pickup fix for upstream B`), re-run, then mark the machine `clear` above. **An unreachable machine stops the loop.**

### 9. Commit

- Version: `B` without the `v` for a sync (set since Step 2); `+N` for a pickup fix.
- Message: `v<version> sync upstream B (<B-short-sha>)`, or `v<version> pickup fix for upstream B`. No attribution or `Co-Authored-By` lines.
- One commit here; one in `llama.cpp.zmake` if it changed. Push if **Push** is `yes`.

### 10. Next

Report in one or two lines: B, version, items ported and deferred, pickup state. Back to Step 0. Stop only at **Stop after**, the latest release, or a blocker:

- a gate failure you cannot resolve;
- an unreachable pickup machine;
- a decision only a human can make: a new dependency, a change against an `AGENTS.md` rule, a new backend or tool that may belong in scope.

A question that can wait goes in the `HISTORY.md` entry; keep going.

---

## Deferred

Upstream changes inside the ported scope deliberately not taken.

| Since | Change | Reason |
|---|---|---|
| v0.4.0 | `llama-cli` `-lzm/--lazy-mode`, `-ncffn/--n-cpu-ffn` | Our `llama-cli` has no loading flags; `upstream_flags.zig` reports them as unsupported. `LLAMA_LAZY_MODE_AUTO` applies |
| v0.4.1 | `llama-cli` `--log-jsonl`/`--no-log-jsonl` | No logging flags in our `llama-cli`; ported for `tools/common/` |
| v0.6.0 | `llama-cli` `--spec-draft-sampling`, `--rpc` | No speculative decoding or RPC in our `llama-cli`; `tools/common/` takes the former |
| v0.6.0 | zigjinja: `map`/`selectattr`/`rejectattr`/`join`/`sort`/`min`/`max` over array attributes; digit-string and bool indexes | No model template reaches them |
| v0.7.0 | `llama-cli` `--moe-cache-mib`, `--spec-draft-n-ubatch` | As `-lzm`; `tools/common/` takes both |
| v0.7.0 | `common_perf_print`'s "graph reallocs" line | Nothing ported calls it; the counters are ported |
| v0.8.0 | `llama-cli` `-hf` | No download path; our `error: no model given` stands |
| v0.8.0 | zigjinja: a list appended to itself | zigjinja copies by value, renders `[[]]` where upstream raises; no template does this |
| v0.8.0 | zigjinja: `mark_used`'s depth limit, `gather_string_parts`' depth in `for`/`if` | Only a list ~120 deep shows either |
| v0.9.0 | SVE arms in `arch/arm/repack.cpp` (and v1.1.0's q5_0/q5_1 dot products, `load_as_svbool`; v1.1.1's `ggml_gemv_q6_K_8x8_q8_K` and its helpers) | No target here has SVE |
| v0.9.0 | CUDA `ggml_backend_cuda_comm_init_rank`, its proc entry, NCCL `n_ranks` | `GGML_USE_NCCL` undefined; `cuda-backend-diff` checks the entry is null on both sides |
| v1.0.0 | `llama-cli` `--moe-cache-cpu-share`, `--ple/--shard` | As `-lzm`; `tools/common/` takes both |
| v1.0.0 | `MTMD_DEBUG_FUNCTIONS` image writers | Compiled out upstream; `mtmd_debug_*` unported |
| v1.1.0 | zigjinja: a list literal without commas (`[1 2]`) | Upstream accepts it; no template writes one |
| v1.1.0 | zigjinja: `caller()` re-rendered on each call | zigjinja renders it once, at the call block's start; only a block reading state its macro changes before calling `caller()` differs |
| pre-v0.3.0 | CUDA `allreduce.cu` pipeline | Falls back to the meta backend's butterfly with the C's own warning, as the C does when its pipeline fails; single-GPU GB10 cannot gate a port |

## Scope

- **Ported** (cited Zig, synced through citations and `upstream-map`): ggml core, `ggml-cpu/`, the Metal, CUDA, Vulkan and BLAS host layers, `src/` (libllama, every architecture), `tools/mtmd/`, `tools/server/` (with cpp-httplib), the ten tools, and the parts of `common/` they and `cli/` use.
- **Compiled unmodified:** CUDA `.cu`/`.cuh` (fatbins), Metal kernels (embedded), Vulkan GLSL (`glslc` through the ported generator, `build/vulkan_shaders_gen.zig`, gated by `vk-gen-diff`; embedded). All are carried (`testing/scripts/carry-upstream`), with the headers they share and the Windows manifest. The web UI is carried as source (`ui/`), never built: `-Dui` runs npm on it.
- **Generated** (Step 4): the `gen-*` scripts, `iq-grids`, the goldens, the arch and mmproj fixtures.
- **Not ported:** Hexagon, OpenCL, SYCL, OpenVINO, RPC, CANN, MUSA, HIP, HRX (experimental, from v1.1.1), zDNN, WebGPU, ET; KleidiAI; `examples/`, `tests/`; `tools/ui` (built by npm, embedded); `common/` beyond what `cli/` and `tools/common/` mirror.
