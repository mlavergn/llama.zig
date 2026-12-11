//! `common_init_from_params`: load the model and context a tool's command
//! line describes.
//!
//! # Provenance
//!
//! Ports `common_init_result`'s constructor, `common_init_from_params`,
//! `common_init_sampler_from_model`, `common_control_vector_load`,
//! `common_set_adapter_lora`, `common_threadpools::init`,
//! `ggml_threadpool_params_from_cpu_params` and `set_process_priority` from
//! `llama.cpp/common/common.cpp` (v1.1.1, `1579b0254`). Each declaration
//! names what it ports and the line it began at.
//!
//! # The sampler, for the tools
//!
//! `common_sampler_init` builds a chain whether or not a tool samples; it is
//! `sampling.zig`'s, whole.

const std = @import("std");
const tools_h = @import("tools_h");
const mod = @import("module.zig");
const stdlib = @import("stdlib");
const builtin = @import("builtin");
const llama = @import("llama");
const cli_fit = @import("cli_fit");

/// `COM_*`'s `cmn  %12.*s: ` prefix.
fn comPrefix(comptime fmt: []const u8) [:0]const u8 {
    return "cmn  %12.*s: " ++ fmt;
}

fn comTrc(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.trc(comPrefix(fmt), .{ @as(c_int, 12), func } ++ args);
}

fn comInf(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.inf(comPrefix(fmt), .{ @as(c_int, 12), func } ++ args);
}

fn comWrn(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.wrn(comPrefix(fmt), .{ @as(c_int, 12), func } ++ args);
}

fn comErr(comptime func: [*:0]const u8, comptime fmt: []const u8, args: anytype) void {
    mod.log.err(comPrefix(fmt), .{ @as(c_int, 12), func } ++ args);
}

/// Ports `common_init_result` (common/common.h:1024 @1579b0254).
pub const InitResult = struct {
    model: ?*llama.impl.llama_c.llama_model = null,
    context: ?*llama.impl.llama_c.llama_context = null,
    lora: std.ArrayList(*llama.impl.llama_c.llama_adapter_lora) = .empty,
    samplers: std.ArrayList(*mod.sampling.Sampler) = .empty,
    threadpool: ?*llama.impl.llama_c.ggml_threadpool = null,
    threadpool_batch: ?*llama.impl.llama_c.ggml_threadpool = null,

    /// Ports `reset_samplers` (common/common.cpp:1421 @1579b0254), a member of `common_init_result`.
    fn resetSamplers(self: *InitResult) void {
        for (self.samplers.items) |s| llama.sampler.core.llama_sampler_reset(s.get());
    }

    /// Ports `sampler` (common/common.cpp:1414 @1579b0254), a member of
    /// `common_init_result`.
    ///
    /// Return: the sampler for `seq_id`, or null past the last; owned by
    /// the result.
    pub fn sampler(self: *const InitResult, seq_id: llama.impl.llama_c.llama_seq_id) ?*mod.sampling.Sampler {
        if (seq_id < 0 or seq_id >= @as(c_int, @intCast(self.samplers.items.len))) return null;
        return self.samplers.items[@intCast(seq_id)];
    }

    /// The C++ destructor's order: context, model, adapters, samplers, pools.
    pub fn deinit(self: *InitResult) void {
        for (self.samplers.items) |s| s.destroy();
        if (self.context) |ctx| llama.api.context.llama_free(ctx);
        if (self.model) |m| llama.api.model.llama_model_free(m);
        if (self.threadpool) |t| llama.impl.llama_c.ggml_threadpool_free(t);
        if (self.threadpool_batch) |t| llama.impl.llama_c.ggml_threadpool_free(t);
    }
};

/// Ports `common_init_sampler_from_model` (common/common.cpp:1079 @1579b0254): the
/// model's recommended sampling, where the command line set none.
fn initSamplerFromModel(p: *mod.params.Params, model: ?*const llama.impl.llama_c.llama_model) !void {
    const sp = &p.sampling;
    const config = sp.user_sampling_config;
    const Cfg = mod.params.SamplingConfig;

    const Get = struct {
        fn int32(m: ?*const llama.impl.llama_c.llama_model, cfg: u64, key: llama.impl.llama_c.llama_model_meta_key, dst: *i32, user: u64) void {
            if (cfg & user != 0) return;
            var buf: [64]u8 = @splat(0);
            if (llama.api.model.llama_model_meta_val_str(m, llama.api.model.llama_model_meta_key_str(key), &buf, buf.len) > 0) {
                const parsed = stdlib.num.strtol(std.mem.sliceTo(&buf, 0), 10);
                if (parsed.end != 0) dst.* = @truncate(parsed.value);
            }
        }
        fn float(m: ?*const llama.impl.llama_c.llama_model, cfg: u64, key: llama.impl.llama_c.llama_model_meta_key, dst: *f32, user: u64) void {
            if (cfg & user != 0) return;
            var buf: [128]u8 = @splat(0);
            if (llama.api.model.llama_model_meta_val_str(m, llama.api.model.llama_model_meta_key_str(key), &buf, buf.len) > 0) {
                const parsed = stdlib.num.strtof(std.mem.sliceTo(&buf, 0));
                if (parsed.end != 0) dst.* = parsed.value;
            }
        }
    };

    // Sampling sequence
    if (config & Cfg.samplers == 0) {
        var buf: [512]u8 = @splat(0);
        if (llama.api.model.llama_model_meta_val_str(model, llama.api.model.llama_model_meta_key_str(llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), &buf, buf.len) > 0) {
            const s = std.mem.sliceTo(&buf, 0);
            var names: std.ArrayList([]const u8) = .empty;
            var it = std.mem.splitScalar(u8, s, ';');
            while (it.next()) |n| try names.append(p.arena, n);
            if (names.items.len != 0) sp.samplers = try mod.arg_options.samplerTypesFromNamesPub(p, names.items);
        }
    }

    Get.int32(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_TOP_K, &sp.top_k, Cfg.top_k);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_TOP_P, &sp.top_p, Cfg.top_p);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_MIN_P, &sp.min_p, Cfg.min_p);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY, &sp.xtc_probability, Cfg.xtc_probability);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD, &sp.xtc_threshold, Cfg.xtc_threshold);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_TEMP, &sp.temp, Cfg.temp);
    Get.int32(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N, &sp.penalty_last_n, Cfg.penalty_last_n);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT, &sp.penalty_repeat, Cfg.penalty_repeat);
    Get.int32(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT, &sp.mirostat, Cfg.mirostat);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU, &sp.mirostat_tau, Cfg.mirostat_tau);
    Get.float(model, config, llama.impl.llama_c.LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA, &sp.mirostat_eta, Cfg.mirostat_eta);
}

/// `common_sampler_init` over a tool's parameters; `sampling.init` is the
/// port.
///
/// Return: the sampler, which the caller owns (`Sampler.destroy`).
pub fn samplerInit(p: *mod.params.Params, model: ?*const llama.impl.llama_c.llama_model) !*mod.sampling.Sampler {
    return mod.sampling.init(model, &p.sampling);
}

/// Ports `ggml_threadpool_params_from_cpu_params` (common/common.cpp:1791 @1579b0254).
fn threadpoolParams(cp: *const mod.params.CpuParams) llama.impl.llama_c.ggml_threadpool_params {
    var tpp: llama.impl.llama_c.ggml_threadpool_params = undefined;
    llama.impl.llama_c.ggml_threadpool_params_init(&tpp, cp.n_threads); // setup the defaults
    if (cp.mask_valid) @memcpy(tpp.cpumask[0..llama.impl.llama_c.GGML_MAX_N_THREADS], cp.cpumask[0..]);
    tpp.prio = cp.priority;
    tpp.poll = cp.poll;
    tpp.strict_cpu = cp.strict_cpu;
    return tpp;
}

/// Ports `init` (common/common.cpp:1815 @1579b0254), a member of `common_threadpools`.
fn threadpoolsInit(res: *InitResult, ctx: ?*llama.impl.llama_c.llama_context, p: *const mod.params.Params) void {
    const func = "init";
    comInf(func, "llama threadpool init, n_threads = %d\n", .{p.cpuparams.n_threads});

    const cpu_dev = llama.impl.llama_c.ggml_backend_dev_by_type(llama.impl.llama_c.GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == null) {
        comWrn(func, "%s", .{@as([*:0]const u8, "no CPU backend found\n")});
        return;
    }

    const tpp_batch = threadpoolParams(&p.cpuparams_batch);
    var tpp = threadpoolParams(&p.cpuparams);

    // each pool needs to match the respective n_threads exactly
    if (!llama.impl.llama_c.ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        res.threadpool_batch = llama.impl.llama_c.ggml_threadpool_new(@constCast(&tpp_batch));
        if (res.threadpool_batch == null) {
            comWrn(func, "batch threadpool create failed : n_threads %d\n", .{tpp_batch.n_threads});
            return;
        }
        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    res.threadpool = llama.impl.llama_c.ggml_threadpool_new(&tpp);
    if (res.threadpool == null) {
        comWrn(func, "threadpool create failed : n_threads %d\n", .{tpp.n_threads});
        if (res.threadpool_batch) |t| llama.impl.llama_c.ggml_threadpool_free(t);
        res.threadpool_batch = null;
        return;
    }

    llama.api.context.llama_attach_threadpool(ctx, res.threadpool, res.threadpool_batch);
}

/// Ports `set_process_priority` (common/common.cpp:281 @1579b0254), the POSIX arm;
/// Windows has its own, through `SetPriorityClass`.
pub fn setProcessPriority(prio: llama.impl.llama_c.ggml_sched_priority) bool {
    if (prio == llama.impl.llama_c.GGML_SCHED_PRIO_NORMAL) return true;
    if (comptime builtin.os.tag == .windows) {
        const W = struct {
            extern "kernel32" fn SetPriorityClass(h: ?*anyopaque, p: u32) callconv(.winapi) c_int;
            extern "kernel32" fn GetCurrentProcess() callconv(.winapi) ?*anyopaque;
            extern "kernel32" fn GetLastError() callconv(.winapi) u32;
        };
        const pc: u32 = switch (prio) {
            llama.impl.llama_c.GGML_SCHED_PRIO_LOW => 0x4000, // BELOW_NORMAL_PRIORITY_CLASS
            llama.impl.llama_c.GGML_SCHED_PRIO_MEDIUM => 0x8000, // ABOVE_NORMAL_PRIORITY_CLASS
            llama.impl.llama_c.GGML_SCHED_PRIO_HIGH => 0x80, // HIGH_PRIORITY_CLASS
            llama.impl.llama_c.GGML_SCHED_PRIO_REALTIME => 0x100, // REALTIME_PRIORITY_CLASS
            else => 0x20, // NORMAL_PRIORITY_CLASS
        };
        if (W.SetPriorityClass(W.GetCurrentProcess(), pc) == 0) {
            comWrn("set_process_priority", "failed to set process priority class %d : (%d)\n", .{ @as(c_int, @intCast(prio)), @as(c_int, @intCast(W.GetLastError())) });
            return false;
        }
        return true;
    }
    const v: c_int = switch (prio) {
        llama.impl.llama_c.GGML_SCHED_PRIO_LOW => 5,
        llama.impl.llama_c.GGML_SCHED_PRIO_MEDIUM => -5,
        llama.impl.llama_c.GGML_SCHED_PRIO_HIGH => -10,
        llama.impl.llama_c.GGML_SCHED_PRIO_REALTIME => -20,
        else => 0,
    };
    if (stdlib.libc.setpriority(0, 0, v) != 0) {
        const e = std.c._errno().*;
        comWrn("set_process_priority", "failed to set process priority %d : %s (%d)\n", .{ @as(c_int, @intCast(prio)), stdlib.errno.strerror(e), e });
        return false;
    }
    return true;
}

/// Ports `common_control_vector_data` (common/common.h:1262 @1579b0254).
const ControlVectorData = struct { n_embd: i32, data: std.ArrayList(f32) };

/// Ports `common_control_vector_load_one` (common/common.cpp:2005 @1579b0254).
fn controlVectorLoadOne(a: std.mem.Allocator, info: mod.params.ControlVectorLoadInfo, n_layer: i32) !ControlVectorData {
    const func = "common_control_vector_load_one";
    var result: ControlVectorData = .{ .n_embd = -1, .data = .empty };

    var ctx: ?*llama.impl.llama_c.ggml_context = null;
    const meta: llama.impl.llama_c.gguf_init_params = .{ .no_alloc = false, .ctx = &ctx };
    const ctx_gguf = llama.impl.llama_c.gguf_init_from_file(info.fname.ptr, meta) orelse {
        comErr(func, "failed to load control vector file from %s\n", .{info.fname.ptr});
        return result;
    };

    const n_tensors: i32 = @truncate(llama.impl.llama_c.gguf_get_n_tensors(ctx_gguf));
    if (n_tensors == 0) comWrn(func, "no direction tensors found in %s\n", .{info.fname.ptr});

    var i: i32 = 0;
    while (i < n_tensors) : (i += 1) {
        const name = std.mem.span(llama.impl.llama_c.gguf_get_tensor_name(ctx_gguf, i));

        var layer_idx: c_int = -1;

        // split on '.'
        if (std.mem.indexOfScalar(u8, name, '.')) |dotpos| {
            if (std.mem.eql(u8, name[0..dotpos], "direction")) {
                const z = try a.dupeSentinel(u8, name[dotpos + 1 ..], 0);
                layer_idx = mod.arg.stoi(z) catch -1;
            }
        }
        if (layer_idx < 0) {
            comErr(func, "invalid/unparsable direction tensor layer index in %s\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            comErr(func, "invalid (zero) direction tensor layer index in %s\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        } else if (layer_idx > n_layer) {
            comErr(func, "direction tensor layer index %d exceeds the model layer count %d in %s\n", .{ layer_idx, n_layer, info.fname.ptr });
            result.n_embd = -1;
            break;
        }

        const tensor = llama.impl.llama_c.ggml_get_tensor(ctx, name.ptr);
        if (tensor.*.type != llama.impl.llama_c.GGML_TYPE_F32) {
            comErr(func, "invalid (non-F32) direction tensor type in %s\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        }
        if (llama.impl.llama_c.ggml_n_dims(tensor) != 1) {
            comErr(func, "invalid (non-1D) direction tensor shape in %s\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result.n_embd = @intCast(llama.impl.llama_c.ggml_nelements(tensor));
        } else if (llama.impl.llama_c.ggml_nelements(tensor) != result.n_embd) {
            comErr(func, "direction tensor in %s does not match previous dimensions\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        }

        // extend if necessary - do not store data for layer 0 (it's not used)
        const need: usize = @as(usize, @intCast(result.n_embd)) * @as(usize, @intCast(layer_idx));
        if (result.data.items.len < need) try result.data.appendNTimes(a, 0.0, need - result.data.items.len);

        const src: [*]const f32 = @ptrCast(@alignCast(tensor.*.data));
        const dst = result.data.items[@as(usize, @intCast(result.n_embd)) * @as(usize, @intCast(layer_idx - 1)) ..]; // layer 1 at [0]
        for (0..@intCast(result.n_embd)) |j| {
            // allows multiple directions for same layer in same file
            dst[j] = @mulAdd(f32, src[j], info.strength, dst[j]);
        }
    }

    if (result.n_embd == -1) {
        comWrn(func, "skipping %s due to invalid direction tensors\n", .{info.fname.ptr});
        result.data.clearRetainingCapacity();
    }

    llama.impl.llama_c.gguf_free(ctx_gguf);
    llama.impl.llama_c.ggml_free(ctx);
    return result;
}

/// Ports `common_control_vector_load` (common/common.cpp:2094 @1579b0254):
/// direction layer indices must be in `[1, n_layer]`.
fn controlVectorLoad(a: std.mem.Allocator, infos: []const mod.params.ControlVectorLoadInfo, n_layer: i32) !ControlVectorData {
    const func = "common_control_vector_load";
    var result: ControlVectorData = .{ .n_embd = -1, .data = .empty };

    for (infos) |info| {
        const cur = try controlVectorLoadOne(a, info, n_layer);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 and result.n_embd != cur.n_embd) {
            comErr(func, "control vectors in %s does not match previous dimensions\n", .{info.fname.ptr});
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = cur;
        } else {
            if (result.data.items.len < cur.data.items.len) try result.data.appendNTimes(a, 0.0, cur.data.items.len - result.data.items.len); // extend if necessary
            for (cur.data.items, 0..) |v, i| result.data.items[i] += v;
        }
    }

    if (result.n_embd == -1) {
        comErr(func, "%s", .{@as([*:0]const u8, "no valid control vector files passed\n")});
        result.data.clearRetainingCapacity();
    }
    return result;
}

/// Ports `common_fit_apply` (common/common.cpp:1239 @1579b0254): applies
/// `--fit` to `mparams` and `cparams`, a no-op if `fit_params` is false.
///
/// Parameters:
/// - `gpa`: for the measurements; `p.arena` holds what lives on.
/// - `p`: the parameters.
/// - `mparams`, `cparams`: what `--fit` writes to.
pub fn fitApply(gpa: std.mem.Allocator, p: *mod.params.Params, mparams: *llama.impl.llama_c.llama_model_params, cparams: *llama.impl.llama_c.llama_context_params) !void {
    if (!p.fit_params) return;

    const a = p.arena;
    const model_paths = try mod.common.modelPaths(a, &p.model);

    comTrc("common_fit_apply", "%s", .{@as([*:0]const u8, "fitting params to device memory ...\n")});
    comTrc("common_fit_apply", "%s", .{@as([*:0]const u8, "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n")});

    // the draft context is created from the same base params and follows the main context, fit both together
    const has_draft = p.speculative.hasDft();
    const spec_mtp = for (p.speculative.types.items) |t| {
        if (t == .draft_mtp) break true;
    } else false;

    var params_dft = mod.speculative.baseParamsToSpeculative(p);

    var mparams_dft = mod.common.modelParamsToLlama(&params_dft);
    var cparams_dft = mod.common.contextParamsToLlama(&params_dft);
    if (spec_mtp) cparams_dft.ctx_type = llama.impl.llama_c.LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq = 0;

    const extra: cli_fit.ExtraModel = .{
        .paths_model = try mod.common.modelPaths(a, &params_dft.model),
        .mparams = @ptrCast(&mparams_dft),
        .cparams = @ptrCast(&cparams_dft),
        .shares_model = !has_draft, // an MTP context runs on the weights of the main model
    };

    var patterns = try cli_fit.Patterns.init(a);
    _ = try cli_fit.fitParams(
        gpa,
        &patterns,
        .{ .verbosity = std.math.maxInt(i32), .sink = mod.common.fitLogSink, .json = mod.common.fitLogJson },
        model_paths,
        @ptrCast(mparams),
        @ptrCast(cparams),
        &p.tensor_split,
        @ptrCast(p.tensor_buft_overrides.items.ptr),
        p.fit_params_target.items.ptr,
        @bitCast(p.fit_params_min_ctx),
        if (has_draft or spec_mtp) &extra else null,
        if (p.verbosity >= mod.log.level_debug) llama.impl.llama_c.GGML_LOG_LEVEL_DEBUG else llama.impl.llama_c.GGML_LOG_LEVEL_ERROR,
    );
}

/// Ports `common_memory_reports` (fit.h:64 @1579b0254): the memory a model
/// needs at the smallest and largest context `--fit` may pick.
pub const MemoryReports = struct {
    n_ctx_train: u32 = 0,
    n_ctx_max: u32 = 0, // the largest context that fits the free device memory right now
    n_ctx_min: u32 = 0, // --fit-ctx (the smallest context --fit may pick), with the placement set in params
    info_max: []cli_fit.MemoryBreakdownRow = &.{}, // breakdown at n_ctx_max
    info_min: []cli_fit.MemoryBreakdownRow = &.{}, // breakdown at n_ctx_min
};

/// Ports `common_measure_memory` (fit.cpp:202 @1579b0254): measures the
/// smallest and largest context without allocating. `p` may be modified as
/// with `--fit`.
///
/// Parameters:
/// - `gpa`: for the measurements.
/// - `p`: the parameters.
/// - `what_out`: `what()` of the exception, on `error.Runtime`.
///
/// Return: the reports, their rows from `p.arena`.
pub fn measureMemory(gpa: std.mem.Allocator, p: *mod.params.Params, what_out: *[]const u8) !MemoryReports {
    const log_level: llama.impl.llama_c.enum_ggml_log_level = if (p.verbosity >= mod.log.level_debug) llama.impl.llama_c.GGML_LOG_LEVEL_DEBUG else llama.impl.llama_c.GGML_LOG_LEVEL_ERROR;
    const paths_model = try mod.common.modelPaths(p.arena, &p.model);

    var res: MemoryReports = .{};

    const mparams = mod.common.modelParamsToLlama(p);
    var cparams = mod.common.contextParamsToLlama(p);

    // max: what --fit picks now, no-op with -fit off
    {
        var mparams_fit = mparams;
        var cparams_fit = cparams;
        try fitApply(gpa, p, &mparams_fit, &cparams_fit);
        res.info_max = try cli_fit.fitMeasure(p.arena, paths_model, @ptrCast(&mparams_fit), @ptrCast(&cparams_fit), &res.n_ctx_train, &res.n_ctx_max, log_level, what_out);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    var n_ctx_min: u32 = cparams.n_ctx;
    if (n_ctx_min == 0 and p.fit_params) {
        const n_streams: u32 = if (cparams.kv_unified) 1 else @max(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = @truncate(@min(
            @as(u64, @as(u32, @bitCast(p.fit_params_min_ctx))) * n_streams,
            @as(u64, res.n_ctx_train) * n_streams,
        ));
    }
    if (n_ctx_min == 0 or n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min = try cli_fit.fitMeasure(p.arena, paths_model, @ptrCast(&mparams), @ptrCast(&cparams), null, &res.n_ctx_min, log_level, what_out);
    }

    return res;
}

/// Ports `common_init_result` (common/common.cpp:1277 @1579b0254), a member of `common_init_result`.
fn initResult(gpa: std.mem.Allocator, p: *mod.params.Params, model_only: bool, res: *InitResult) !void {
    const a = p.arena;
    var mparams = mod.common.modelParamsToLlama(p);
    var cparams = mod.common.contextParamsToLlama(p);

    const model_path = try a.dupeSentinel(u8, p.model.path, 0);

    try fitApply(gpa, p, &mparams, &cparams);

    const model = mod.common.modelLoad(try mod.common.modelPaths(a, &p.model), mparams) orelse return;
    res.model = model;

    if (model_only) return;

    const vocab = llama.api.model.llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const decision_type = mod.common.getDecisionType(model);
    // minicpm-ocr-jev reads its class scores from the pooled output, the pooling type is the one of the GGUF
    if (decision_type == .laya or decision_type == .kev or decision_type == .clef or
        decision_type == .clef_omni or
        decision_type == .lfm2_d1_omni or decision_type == .vllm_decision2 or
        decision_type == .minicpm_ocr_jev)
    {
        const pooling_type = if (decision_type == .minicpm_ocr_jev) llama.impl.llama_c.LLAMA_POOLING_TYPE_UNSPECIFIED else llama.impl.llama_c.LLAMA_POOLING_TYPE_NONE;

        p.embedding = true;
        p.pooling_type = pooling_type;

        cparams.embeddings = true;
        cparams.pooling_type = pooling_type;
        cparams.n_outputs_max = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        mod.log.inf("%s", .{@as([*:0]const u8, "decision model reads the embeddings output, enabling embedding mode\n")});
    }

    // 0 is n_batch
    if ((decision_type == .lfm3_d1 or decision_type == .lfm3_d1_omni) and cparams.n_outputs_max != 0) {
        cparams.n_outputs_max = @max(cparams.n_outputs_max, mod.common.decision_lfm3_d1_set_size);
    }

    if (llama.api.model.llama_model_classifier_free_guidance(@ptrCast(model))) { // llama-ext.h: C++ linkage, reached through the port's api
        p.kv_unified = true;
        cparams.kv_unified = true;
        cparams.n_seq_max *%= 2;
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings and cparams.n_batch > cparams.n_ubatch) {
        mod.log.wrn("embeddings enabled: setting n_batch = n_ubatch = %u\n", .{cparams.n_ubatch});
        cparams.n_batch = cparams.n_ubatch;
        p.n_batch = p.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (p.lora_adapters.items) |*la| {
        const lora = llama.api.adapter.llama_adapter_lora_init(model, la.path.ptr) orelse {
            comErr("common_init_result", "failed to load lora adapter '%s'\n", .{la.path.ptr});
            return;
        };
        var buf: [1024]u8 = @splat(0);
        la.ptr = lora;
        _ = llama.api.adapter.llama_adapter_meta_val_str(lora, "adapter.lora.task_name", &buf, buf.len);
        la.task_name = try a.dupe(u8, std.mem.sliceTo(&buf, 0));
        _ = llama.api.adapter.llama_adapter_meta_val_str(lora, "adapter.lora.prompt_prefix", &buf, buf.len);
        la.prompt_prefix = try a.dupe(u8, std.mem.sliceTo(&buf, 0));
        try res.lora.append(a, lora); // copy to list of loaded adapters
    }

    // updates params.sampling
    try initSamplerFromModel(p, model);

    if (p.sampling.ignore_eos and llama.api.vocab.llama_vocab_eos(vocab) == llama.impl.llama_c.LLAMA_TOKEN_NULL) {
        comWrn("common_init_result", "%s", .{@as([*:0]const u8, "vocab does not have an EOS token, ignoring --ignore-eos\n")});
        p.sampling.ignore_eos = false;
    }

    // initialize once
    var logit_bias_eog: std.ArrayList(llama.impl.llama_c.llama_logit_bias) = .empty;
    var i: llama.impl.llama_c.llama_token = 0;
    while (i < llama.api.vocab.llama_vocab_n_tokens(vocab)) : (i += 1) {
        if (llama.api.vocab.llama_vocab_is_eog(vocab, i)) {
            comTrc("common_init_result", "added %s logit bias = %f\n", .{ (try mod.common.tokenToPiece(a, vocab, i, true)).ptr, -std.math.inf(f64) });
            try logit_bias_eog.append(a, .{ .token = i, .bias = -std.math.inf(f32) });
        }
    }
    // `params.sampling.logit_bias_eog.push_back`: the server reads it back
    try p.sampling.logit_bias_eog.appendSlice(a, logit_bias_eog.items);

    if (p.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        try p.sampling.logit_bias.appendSlice(a, logit_bias_eog.items);
    }

    // init the backend samplers as part of the context creation
    var seq_config: std.ArrayList(llama.impl.llama_c.llama_sampler_seq_config) = .empty;
    var k: u32 = 0;
    while (k < cparams.n_seq_max) : (k += 1) {
        const s = samplerInit(p, model) catch |e| switch (e) {
            error.InvalidArgument => {
                mod.io.eprintf("libc++abi: terminating due to uncaught exception of type std::invalid_argument: %.*s\n", .{ @as(c_int, @intCast(mod.arg.what().len)), mod.arg.what().ptr });
                std.process.abort();
            },
            error.Runtime => {
                mod.io.eprintf("libc++abi: terminating due to uncaught exception of type std::runtime_error: %.*s\n", .{ @as(c_int, @intCast(mod.arg.what().len)), mod.arg.what().ptr });
                std.process.abort();
            },
            else => |other| return other,
        };
        try res.samplers.append(a, s);
        try seq_config.append(a, .{ .seq_id = @intCast(k), .sampler = s.get() });
    }

    if (p.sampling.backend_sampling) {
        cparams.samplers = seq_config.items.ptr;
        cparams.n_samplers = seq_config.items.len;
    }

    const lctx = llama.api.context.llama_init_from_model(model, cparams) orelse {
        comErr("common_init_result", "failed to create context with model '%s'\n", .{model_path.ptr});
        return;
    };
    res.context = lctx;

    _ = setProcessPriority(p.cpuparams.priority);

    threadpoolsInit(res, lctx, p);
}

/// Ports `common_init_from_params` (common/common.cpp:1439 @1579b0254).
///
/// Return: the model and context, either null where loading failed, having
/// logged why. The caller owns the result.
pub fn initFromParams(gpa: std.mem.Allocator, p: *mod.params.Params, model_only: bool) !InitResult {
    const func = "common_init_from_params";
    var res: InitResult = .{};
    try initResult(gpa, p, model_only, &res);

    const model_path = try p.arena.dupeSentinel(u8, p.model.path, 0);
    const model = res.model orelse {
        comErr(func, "failed to load model '%s'\n", .{model_path.ptr});
        return res;
    };

    if (model_only) return res;

    const lctx = res.context orelse {
        comErr(func, "failed to create context with model '%s'\n", .{model_path.ptr});
        return res;
    };

    const vocab = llama.api.model.llama_model_get_vocab(model);

    if (p.ctx_shift and !llama.api.context.llama_memory_can_shift(llama.api.context.llama_get_memory(lctx))) {
        comWrn(func, "%s", .{@as([*:0]const u8, "KV cache shifting is not supported for this context, disabling KV cache shifting\n")});
        p.ctx_shift = false;
    }

    if (p.control_vectors.items.len != 0) {
        if (p.control_vector_layer_start <= 0) p.control_vector_layer_start = 1;
        if (p.control_vector_layer_end <= 0) p.control_vector_layer_end = llama.api.model.llama_model_n_layer(model);

        const cvec = try controlVectorLoad(p.arena, p.control_vectors.items, llama.api.model.llama_model_n_layer(model));
        if (cvec.n_embd == -1) return res;

        const err = llama.api.adapter.llama_set_adapter_cvec(lctx, cvec.data.items.ptr, cvec.data.items.len, cvec.n_embd, p.control_vector_layer_start, p.control_vector_layer_end);
        if (err != 0) return res;
    }

    if (llama.api.context.llama_pooling_type(lctx) == llama.impl.llama_c.LLAMA_POOLING_TYPE_RANK) {
        var ok = true;

        if (llama.api.vocab.llama_vocab_bos(vocab) == llama.impl.llama_c.LLAMA_TOKEN_NULL) {
            comWrn(func, "%s", .{@as([*:0]const u8, "vocab does not have a  BOS token, reranking will not work\n")});
            ok = false;
        }

        const has_eos = llama.api.vocab.llama_vocab_eos(vocab) != llama.impl.llama_c.LLAMA_TOKEN_NULL;
        const has_sep = llama.api.vocab.llama_vocab_sep(vocab) != llama.impl.llama_c.LLAMA_TOKEN_NULL;
        const has_rerank_prompt = llama.api.model.llama_model_chat_template(model, "rerank") != null;

        if (!has_eos and !has_sep and !has_rerank_prompt) {
            comWrn(func, "%s", .{@as([*:0]const u8, "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n")});
            ok = false;
        } else if (!has_eos) {
            comWrn(func, "%s", .{@as([*:0]const u8, "vocab does not have an EOS token, using SEP token as fallback\n")});
        }

        if (!ok) return res;
    }

    if (!p.lora_init_without_apply) {
        // `common_set_adapter_lora` (common/common.cpp:1681 @1579b0254)
        var loras: std.ArrayList(?*llama.impl.llama_c.llama_adapter_lora) = .empty;
        var scales: std.ArrayList(f32) = .empty;
        for (p.lora_adapters.items) |la| {
            try loras.append(p.arena, la.ptr);
            try scales.append(p.arena, la.scale);
        }
        // an empty `std::vector`'s `data()` is null, and libllama logs it
        _ = llama.api.adapter.llama_set_adapters_lora(
            lctx,
            if (loras.items.len == 0) null else loras.items.ptr,
            loras.items.len,
            if (scales.items.len == 0) null else scales.items.ptr,
        );
    }

    if (p.warmup) {
        comTrc(func, "%s", .{@as([*:0]const u8, "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n")});

        var tmp: std.ArrayList(llama.impl.llama_c.llama_token) = .empty;
        const bos = llama.api.vocab.llama_vocab_bos(vocab);
        const eos = llama.api.vocab.llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != llama.impl.llama_c.LLAMA_TOKEN_NULL) try tmp.append(p.arena, bos);
        if (eos != llama.impl.llama_c.LLAMA_TOKEN_NULL) try tmp.append(p.arena, eos);
        if (tmp.items.len == 0) try tmp.append(p.arena, 0);

        if (llama.api.model.llama_model_has_encoder(model)) {
            var batch = mod.common.batchGetOne(gpa, lctx, tmp.items);
            defer batch.deinit();
            _ = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            var decoder_start_token_id = llama.api.model.llama_model_decoder_start_token(model);
            if (decoder_start_token_id == llama.impl.llama_c.LLAMA_TOKEN_NULL) decoder_start_token_id = bos;
            tmp.clearRetainingCapacity();
            try tmp.append(p.arena, decoder_start_token_id);
        }
        if (llama.api.model.llama_model_has_decoder(model)) {
            tmp.shrinkRetainingCapacity(@min(tmp.items.len, @as(usize, @intCast(p.n_batch))));
            var batch = mod.common.batchGetOne(gpa, lctx, tmp.items);
            defer batch.deinit();
            var zeros: std.ArrayList(f32) = .empty;
            defer zeros.deinit(gpa);
            mod.common.batchSetZeroState(gpa, &batch, model, &zeros);
            _ = llama.api.context.llama_process(lctx, llama.impl.llama_c.LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        llama.api.context.llama_memory_clear(llama.api.context.llama_get_memory(lctx), true);
        llama.api.context.llama_synchronize(lctx);
        llama.api.context.llama_perf_context_reset(lctx);

        // reset samplers to reset RNG state after warmup to the seeded state
        res.resetSamplers();
    }

    return res;
}

// -----------------------------------------------------------------------------
// Unit Tests

test {
    std.testing.refAllDecls(@This());
}
