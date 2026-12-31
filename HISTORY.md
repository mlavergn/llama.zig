# HISTORY.md

Releases and major changes, newest first. One entry per upstream sync (`SYNC.md`, Step 7):

- heading: port version, date, upstream tag and commit, port commit
- **Changed:** major changes, one line each
- **Found:** bugs and gate holes it turned up, one line each, with the gate
- **Open:** anything left for a later sync

The detail behind any line is in that commit's diff and message.

---

## 1.1.1+3 -- 2026-12-30 -- upstream v1.1.1 (`1579b0254`, `b12977`)

- **Changed:**
  - `make benchmark` (`LLAMAZIG_BENCHMARK`): one chat turn's model, context, KV cache and sampler, TTFT and tokens/second, row for row as zmake's over stock; on macOS `testing/metrics/resources.c` adds peak memory, CPU and GPU
  - `-Dvulkan` builds for Windows (`vulkan-1`) and configures when llama.zig is a dependency
  - the unused `zigbuildx` dependency is gone: a consumer fetched it for nothing
- **Found:**
  - `llama-cli` left libllama's 4 threads standing; it now takes upstream's default (`stdlib.cpu.numMath`), and `-t 0` is every CPU (`make benchmark`)
  - the chat parsers were fed text without its tokens, so a `</think>` matched by id was never seen and the answer read as reasoning; `cnv-diff`'s reference had the same hole (`make benchmark`)

## 1.1.1+2 -- 2026-12-18 -- upstream v1.1.1 (`1579b0254`, `b12977`)

The self-contained build: the port builds from its own tree and is fetchable by URL; the sync has its own build.

- **Changed:**
  - carried upstream files (`testing/scripts/carry-upstream`, `make check-carried`): the shared headers, Metal and CUDA kernels, Vulkan GLSL, the Windows manifest, the web UI's sources (built with npm under `-Dui`)
  - ported: Metal's Objective-C (`device.zig`, `context.zig` over `stdlib/objc.zig`), `vulkan-shaders-gen.cpp` (`build/vulkan_shaders_gen.zig`, gated by `vk-gen-diff`), and `ggml*.h`, `gguf.h`, `llama.h` and `mtmd.h` beside their code, held by three layout goldens; no translated header remains but the CUDA toolkit's and Vulkan SDK's
  - one compilation, one ggml: libllama imports ggml's Zig; no archive but the xcframework's `llamazig.a`, no object of the port; every gate compiles the port into its own executable (`port_exe`, `ggml-module.args`)
  - consumers import `llama` (with `llama.api`), `ggml` and `llama-server-core`; `llama_h` and `tools_h` are gone (zigllm updated)
  - `testing/build.zig`, the sync's own build over the root as a dependency (`testing/scripts/sync-build`); the root `build.zig` is the port alone
  - zigjinja `v4.0.0` fetched by URL; `check-fetchable` builds the port from a `git archive` as a URL dependency on four targets
  - `llama-cli --version` reports the package version
  - `testing/metrics` builds its driver with the port compiled in (`port_exe`), as the gates do
- **Found:**
  - the carried CUDA set lacked `ggml-cpp.h` and `ggml-backend-dl.h`, and upstream's Vulkan host `ggml-vulkan.h` and `ggml-cpu.h` (GB10 builds)
  - Metal's kernel stubs `.incbin`ed a path relative to the working directory: a consumer building from elsewhere only worked by coincidence (`server-core-consumer` from a scratch directory)
  - a consumer must set `.use_llvm = true` and target `x86_64_v3` itself: LLVM rejects the AVX2 intrinsics when the compilation's root is baseline (`check-fetchable`)
  - ggml's module graph carried a CUDA build's `libstdc++.so` into every gate and reference executable, whose personality then aborted every upstream throw; `moduleArgs` and the references' ggml now leave it out, as the archives' links did (`vocab-diff`, `tools-diff`, `spec-diff` on the GB10)
  - a configure cached before an Xcode update names the old SDK, and zmake's non-native macOS builds failed in `vDSP.h` (the CPU set at `apple_m3`)
  - through the root's builder upstream's `__FILE__` became absolute (`spec-diff`); `ref.zig` mistyped `varargs.c`'s variadics on Linux (`context-diff`); `schema-diff` linked `common/` twice beside the merged `llama-common-ref.o`

## 1.1.1 -- 2026-12-10 -- upstream v1.1.1 (`1579b0254`, `b12977`)

Driven from the Mac in seven parallel lanes (ggml, Metal, CUDA, Vulkan, libllama, tools, chat), merged by file ownership; the GB10's CUDA and Vulkan gates and both Windows machines' ran on the merged tree before the commit.

- **Changed:**
  - 844 touched citations, 433 unmapped hunks, 30 uncited files; 12,255 citation sites repinned, 639 line literals moved
  - ggml 1.2.0: `ggml_mul_mat_ext`/`_id_ext` with weight and input scales (FP8, NVFP4), `ggml_needs_scale`, internal ops (`ggml_internal_saxpy`), `ggml_flash_attn_ext_set_sinks`/`set_bias`, CONCAT backward, BF16 `src1` in `MUL_MAT`/`MUL_MAT_ID`, gguf's NUL rule
  - libllama: per-layer `_s`/`_in_s` scale tensors become `llama_weight_scales` (every model file); pool spans, span types and attention scopes replace the decision order and group (`llama-ext.h`); 3 architectures (`clef-omni`, `ergo`, `minicpm5-moe`), qwen4, Apertus v1.5; recurrent states read in place; SWA cell reuse
  - Metal short-row softmax and sum-rows, weight-scale pass; CUDA fusion moved to `fusion.cu`, Inkling 2 fusions, internal ops; Vulkan FA kv rows, FP8 and scaled matmul, conv halo, SSM scan coopmat2
  - the Apertus and Olala chat parsers, Qwen4's think and tool format; the server's background shell tasks and jobs, `--json-schema` fallback, clef-omni decisions; cpp-httplib 0.69; stb_image 2.34
  - the shell tool spawns through `stdlib.subproc.spawnJob` (`fork`/`execve` from std, SIGPIPE back to default), not `posix_spawnp`: no new `libc.zig` declarations
  - zigjinja `0962de2` (v4.0.0): v1.1.1's jinja (Unicode strip, Python modulo, string iteration, truthy functions, negative indexes, `replace` count 0), positional `dict()`/`namespace()`
  - `upstream-map` scans `stdlib/` (37 citations there had never been repinned); `upstream-relines` knows `context.zig`'s helpers
- **Found:**
  - ggml's `impl.abort` passed assert text to `ggml_abort` as a format string, so 211 asserts with `%` printed garbage (`mmproj-fixtures`)
  - v1.1.1's 16-byte Q-stride assert in `ggml_flash_attn_ext` rejects 2-wide heads: the qwen3tts, drama3 and Fish S2 fixtures widened to 4 (`mmproj-fixtures`); `llama-dense` lost 28 scale tensors, so `gguf-split`'s splits were redone (`tools-diff`)
  - `context.zig`'s 59 assert line literals were still at v1.1.0 (`server-diff audio`); 6 swallowed errors in the shell tool and WebSocket close (`make validate`'s lint)
  - upstream itself: its Metal FLASH_ATTN_EXT with `kv=257` row lists aborts its own encoder (`backend-ops` filters it); pooled spans under `SPLIT_MODE_TENSOR` abort its meta backend (`context-diff` sends none there); every vllm-decision2 task fails "failed to get embeddings", and a queued question then raced the cancels (`decision.cases` now one question per request)
- **Open:**
  - the GB10's Linux CPU, model, libmtmd, chat, tools and server gates (`SYNC.md`), `server-diff tools` among them for the fork-based spawn on glibc
  - `server-diff` `tools`' four startup cases (unmasked ports) and `realtime` (hangs): harness defects from before this sync, each confirmed by `--self` and listed in `SYNC.md`
  - ggml core's other aborts print the placeholder location `ggml-alloc.zig:0`; `CLAUDE.md`'s "278" CUDA file count still has no derivation (B has 212 `.cu`, 99 `.cuh`)

## 1.1.0 -- 2026-12-07 -- upstream v1.1.0 (`171527522`, `b12774`)

Driven from the Mac: every Mac gate ran before the commit; the GB10's and the Windows machines' run as their pickups.

- **Changed:**
  - 1,115 touched citations, 917 unmapped hunks, 129 uncited files; 10,518 citation sites repinned, 777 line literals moved
  - ggml 99 -> 101 ops (`SLEEP`, `SIGMOID_BACK`), `ggml_gated_delta_net_ext`, flash-attention indexed bias; the scheduler's async host input and backend scratch
  - 10 architectures (`hy_v4_flash`, `zaya1`, `raon1`, `moshi`, `zonos3`, `kokoro`, `tiny-voca`, `inkling2`, `inkling2_loop`, `domynedge`: 181) and the DFlash split (`dflash2`, `dspark`, `lilicorr`)
  - 16 projector types (TTS generators, speaker encoders, `snake_vae`, `hy_v4_flash`, `inkling2v`, ...); `mtmd_*` 112 -> 120; stb_image 2.32 with its NEON IDCT
  - `llama.h` +3 (`llama_model_meta_arr_n/_str`, `llama_model_dflash_variant`), `llama-ext.h` +2; the quantizer's target-bpw search (`quant_bpw.zig`)
  - the server's slot scheduler (`slot_sched.zig`), the inkling chat parser, cpp-httplib 0.67
  - Metal implicit-GEMM `CONV_2D` and `mul_mm_tensor`; CUDA and Vulkan host changes (ported, compiled on the GB10 at the pickup)
  - zigjinja `06d1111` (v3.1.12): `tojson(sort_keys)`, floor division, byte-order string compares
  - Windows arm64 (LAPTOP-7VRPJ0S9, `oryon_1`) builds and gates: `make arm-win-gates`, `arm-win-host-diffs`
  - the strict-loop table moved to `stdlib/strict.zig` (ggml and libmtmd share it); generators fixed to emit the post-v1.0.0+13 import style
- **Found:**
  - qwen4exp lacked its FP8 PLE scale and the conv-state replay branch (`loader-diff`, `arch-model-diff`); the slot scheduler logged `get_reuse` for upstream's lambda `operator()` (`server-diff`)
  - zonos3's resampler summed in another order; two video inits read a NULL context (libmtmd's new gates)
  - `sched-diff` passed with both sides segfaulting (fake devices had no `get_props`): it now fails on a crash or an empty run
  - `ops-diff` could not tell an f8 tail group of 2 from 4 (lengths 18, 22, 39 added); `metal-diff`'s harness no longer compiled
  - the BLAS reference arm and the xcframework's x86_64 simulator slices did not build, and the xcframework exported no `llama.h` symbol (since `v1.0.0+13`)
- **Open:**
  - fault injection of the cases the porting agents added, and Metal coverage (CONV_2D GEMM, gated-delta-net replay, `prec_f32`/`bf16`, NVFP4, NORM+MUL as src1)
  - `server-diff` `tools` (unmasked ports, stops at 261) and `realtime` (hangs on both sides): harness defects from before this sync
  - x86's SSE2 `stbi__idct_simd` is not ported; `audio.zig`'s `strictSquareSum` hard-codes a group of 4; `CLAUDE.md`'s "278" CUDA file count has no recorded derivation
  - GB10, DESKTOP-BR7J5S9 and LAPTOP-7VRPJ0S9 pickups (`SYNC.md`)

## 1.0.0 -- 2026-11-17 -- upstream v1.0.0 (`b1b770d90`, `b12359`) -- `ba771ab`

Driven from the GB10: every Linux gate ran before the commit; the Mac's run as its pickup.

- **Changed:**
  - 2,016 touched citations, 966 unmapped hunks, 72 uncited files; 9,902 citation sites repinned, 707 line literals moved
  - the prune: ggml 102 -> 99 ops, `llama.h` 255 -> 237 exports, 13 `llama-ext.h` functions moved into it
  - the mtmd refactor: `clip.cpp` split into `mtmd-model`/`-subcontext`/`-graph`; 445 citations followed by `harness/upstream_moved.zig`
  - 3 architectures (`kimi-k31`, `ricursive`, `xing4-0`: 171), 2 projector types (`magevl`, `drama3-gen`)
  - F32 `src1` on the CPU (`ggml_vec_dot_f16_f32`), YaRN `truncate`, per-model RoPE
  - CUDA OCP FP8 and few-row MMQ; Intel's Vulkan FA prefill
  - MTP hidden states from a device buffer; the MoE cache's ClassLRU with CPU misses; external PLE files
  - TTS text normalizer (`tts_norm.zig`), `/v1/audio/speech`, the server's SSRF and CORS fixes, cpp-httplib 0.66
  - zigjinja `6efb5e4` (v3.1.11)
- **Open:** Mac and DESKTOP-BR7J5S9 pickups (`SYNC.md`); Metal ported blind.

## 0.9.0 -- 2026-11-10 -- upstream v0.9.0 (`cd959bae9`, `b12110`) -- `9e801bf`

- **Changed:**
  - 584 touched citations, 278 unmapped hunks, 43 uncited files; 11,020 citation sites repinned
  - 4 architectures (`clover_moe`, `limite`, `metis16`, `mistral_large4`: 168), 3 projector types (`nemotron_transcribe`, `chatterbox`, `chatterbox_spkenc`)
  - `GGML_TYPE_F8_E4M3`, `ggml_flash_attn_ext_rows`, batched `ggml_backend_tensor_{set,get,copy}_n`
  - Vulkan all-reduce (`ggml-vulkan-comm.cpp`), CUDA `batch-get.cu`
  - cross-layer KV sharing; layer-input device buffer (`llama-ext.h` 28 -> 31); voice API (`mtmd_*` 107 -> 112)
  - miniaudio 0.11.26, cpp-httplib 0.64
  - **Apple minimum OS 26.0 on every platform**
- **Found:**
  - a libmtmd write-after-free
  - NEON `vmaxq_f32` is `FMAX` (propagates NaN), Zig's `@max` is `FMAXNM`: a q8_0 block with a NaN got a different scale (GB10, a T5 fixture)
  - DeepSeek V4 / Qwen4-Exp embeddings: reported upstream (#32036)
- **Pickups:** GB10 clear (`dc96115`), DESKTOP-BR7J5S9 clear (`108fcae`).

## 0.8.0 -- 2026-11-09 -- upstream v0.8.0 (`8642541b2`, `b11960`) -- `e885615`

- **Changed:**
  - 793 touched citations, 784 unmapped hunks (`upstream-map` now covers `tools/server` and cpp-httplib); 10,066 sites repinned; `upstream-literals` added
  - 7 architectures (`lfm3`, `beam`, `flint`, `kolibri1`, `muse-spark`, `sensenova-u1`, `deepseek41`: 164), 9 projector types
  - `GGML_OP_TOP_K_MASK`, `-1` expert ids, the MoE cache's segmented LRU (`moe-slru-diff`), `no_alloc` on the memories
  - streaming audio API (`mtmd_*` 84 -> 107), 4 pre-tokenizers
  - `/v1/realtime`, `/tts`, the router's memory scheduler and `--connect`, cpp-httplib 0.62 with WebSockets
  - `harmony_xml` and `muse_spark` chat parsers
  - `metal-ops-diff`: Metal op encoders on bits against the reference
- **Found:**
  - a libllama throw is a Zig error where upstream catches it: the server aborted on a bad `/detokenize` id
  - five harness faults on the GB10; `cuda-ops-diff`/`vk-ops-diff` extras made to follow `-o` lists
- **Pickups:** GB10 clear (`t5-dense` CUDA-offload `kq-1` left unattributed); DESKTOP-BR7J5S9 clear.

## 0.7.0 -- 2026-11-04 -- upstream v0.7.0 (`620d2225c`, `b11669`) -- `803741a`

- **Changed:**
  - 770 touched citations, 336 unmapped hunks, 27 uncited files; 9,450 sites repinned
  - 4 architectures (157), 5 projector types (68)
  - the MoE cache, `prism.hadamard`, the scheduler's copy and realloc callbacks
  - PLaMo-3 tokenizer, Unigram NFC
  - the chat API refactor (`common_chat_prompt` parts), two chat parsers; `bos_token`/`eos_token` became plain template text
  - cpp-httplib 0.61.0, slot checkpoints and draft state, five new decision-API types
  - paths with a space fixed in the `Makefile`s and `xcframework/`
- **Found:** `decision_confidence_score`'s vectorization group (GB10).
- **Pickups:** GB10 clear; DESKTOP-BR7J5S9 clear, `llama-cli.exe` and the tools building for Windows again (`b332a4a`). JWHLPTOP excluded from here on.

## 0.6.0 -- 2026-11-03 -- upstream v0.6.0 (`d81235049`, `b11429`) -- `3b68dc8`

- **Changed:**
  - 760 touched citations, 413 unmapped hunks, 42 uncited files; 9,584 sites repinned
  - 2 architectures (`clef`, `glm5-next`), 2 projector types (`ling3vl`, `glm5v`)
  - 14 `llama.h` functions (`llama_batch_ext`, `llama_process`, `llama_get_causal_attn`)
  - `ggml_backend_buft_alloc_buffer_n`/`get_alloc_size_n`; `ggml-cpu/tiled` replacing `iqp`
  - Metal MMA mat-vec and FA tensor path; CUDA `CONV_3D` and shared-expert fusion; Vulkan coopmat1 integer-dot mmq
  - `/v1/systemone` decision API, `llm-jp-harmony` chat parser
- **Found:** one CUDA and one Linux build fix (GB10); the tiled kernels' first gate (Windows).

## 0.5.0 -- 2026-11-02 -- upstream v0.5.0 (`7fe450e19`, `b11146`) -- `3780dcc`

- **Changed:**
  - 762 touched citations (461 from Vulkan's file split), 246 unmapped hunks, 24 uncited files; 9,560 sites repinned
  - 1 architecture (`hrm_text`), 1 `llama.h` function, `ggml_dsv4_hc_pre_gated`
  - q1_0 repack; Metal tuning keyed by GPU family; four Metal fusions; the `ling3` chat parser
- **Found:** `impl_c.zig` missed five new `#define`s until `struct-layout` diffed the header's names.

## 0.4.1 -- 2026-10-29 -- upstream v0.4.1 (`b29c606e2`, `b10964`) -- `5d9e262`

- **Changed:**
  - 197 touched citations, 168 unmapped hunks, 43 uncited files; 7,231 sites repinned
  - 3 architectures (`hy_v4`, `maple`, `spark2_5`)
  - the Metal fusion table (`ggml-metal-fusion.cpp` -> `metal/fusion.zig`), the Vulkan matmul refactor
- **Found:** `diag_f16` (GB10); three gate fixes.

### Between 0.4.1 and 0.5.0

- **Stage 9, chat parsing** (`2531422`, `9914ef8`): `common_json`, JSON schema to grammar, the PEG parser, templates and the per-model parsers, all under `cli/`.
- **Stage 10, `llama-server`** (`9914ef8`): the server, cpp-httplib, the web UI, router mode and the downloader, under `tools/server/`.
- Found: a use-after-free in zigjinja's `loop.previtem`, seen only in ReleaseSafe (`chat-parse-diff`); nothing in `tools/server/` compiled for Linux (`std.c.Stat`); every native Linux Zig binary took `compiler_rt`'s `expf` (fixed by linking `libgcc.a` first).

## 0.4.0 -- 2026-10-28 -- upstream v0.4.0 (`5266f24da`, `b10809`) -- `51a5cfe`

The first sync, and the sync tooling's first real run.

- **Changed:** 456 touched citations, 217 unmapped hunks, 29 uncited files; 7,601 citations repinned, 529 line literals moved.
- **Found:** `gen-hparams` dropped every member after a mid-struct member function; `gen-model-tables` stopped on a conditional RoPE arm.

## 0.3.0 -- 2026-10-27 -- upstream v0.3.0 (`c1d0e7a00`, `b10621`) -- `b8d3f99`

The port as built before syncing began, pinned at v0.3.0 throughout. Versions `0.0.2`-`0.0.44`.

- **Stages 1-3** (2026-09-01 to 09-02): `build.zig` replaces CMake; every C translation unit in ggml ported to Zig.
- **Chat and conversation** (09-08): chat templates through zigjinja, `-cnv`.
- **Stage 4, ggml's C++** (09-30 to 10-06): `gguf`, the backend and scheduler, `ops.cpp`, sgemm, the repack vtable cluster, all of `ggml-metal/` but the two `.m` files.
- **libllama** (10-07 to 10-16): sampler, grammar, unicode, vocabulary, then everything, swapped once at `llama.h`; every architecture in `llama_model_mapping`.
- **Zig 0.17** (10-13), with Zig's bundled libc++.
- **Stage 6, CUDA** (10-16): host layer in Zig over unmodified fatbins, on the GB10.
- **Stage 5, cross-platform** (10-13 to 10-25): Linux arm64 bit-exact at `generic`; i8mm; the SIMD layer; x86_64 at AVX2 and AVX-512; Windows x86_64.
- **Stage 7, Vulkan** (10-17 to 10-24): host layer in Zig, embedded SPIR-V; run on the UNO Q's Adreno 702.
- **`--fit`** (10-24), **BLAS over Accelerate** (10-25).
- **Stage 8** (10-26): libmtmd, `llama-tts`, `llama-mtmd-cli`; upstream's ten smaller tools.
- **Apple** (10-13 to 10-26): `llama.xcframework`, a drop-in for upstream's; run on an iPhone 15.
- **Found:**
  - a real `ggml_permute` bug (`graph-diff`)
  - Zig miscompiles `p.*.arr[i]` through a `[*c]` pointer: scheduler copies took their source's `op` (`node-diff`)
  - Zig miscompiles small `extern struct`s received by value: `ggml_bf16_to_fp32` returned 0.0 for every input, past nine gates (`abi-check`)
  - the `q5_K`, `tq1_0`, `tq2_0` dot-product epilogues, which had passed their goldens (`node-diff`)
  - `GGML_USE_CPU_REPACK` was off, so `repack` was dead code; four faults in its kernels (`repack-diff`)
  - typical's unrolled entropy loop and libc++'s arithmetic heap order (`sampler-diff`)
  - `output_resolve_row`'s `uint32_t` wrap; `tensor_split` left pointing into a dead stack frame (`context-diff`)
  - a leaf-tensor narrowing in `supports_op` that only a safe build saw (`parity-cli`)
  - `compiler_rt` shadowing glibc's `expf` through a `@panic`; `char` unsigned on aarch64 Linux (GB10)
  - the portable `dotq_s32` cost the CPU path most of its speed (0.21x the C); `sdot` restored it (`perf-cpu`)
  - chat templates had marked the complement of the input, letting control tokens through as text (`jinja-diff`)
  - `port-links` had silently skipped wrapped citations and `.cu` files
  - the vocabulary's storage grew ~7 MB per model reload (iPhone)
