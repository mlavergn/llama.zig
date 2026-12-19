//! End-to-end check that the port actually runs.
//!
//! Loads a GGUF model through libllama's `llama.h` entry points (the Zig
//! API, `llama.api`), offloads it to the GPU, and greedily decodes a few
//! tokens. A green build only proves the tree compiles and links; this
//! proves the result infers.
//!
//! Usage: zig build smoke -- <model.gguf> [prompt] [n_predict]

const std = @import("std");

const llama = @import("llama");

/// How many tokens to generate when the caller does not say.
const default_predict: usize = 24;

/// The prompt used when the caller does not supply one.
const default_prompt: []const u8 = "The capital of France is";

/// Largest prompt this accepts, in tokens. Small on purpose: this is a smoke
/// test, not a CLI.
const max_prompt_tokens = 512;

/// Loads a model, decodes greedily, and writes the completion to stdout.
///
/// Parameters:
/// - `init`: process capabilities supplied by the runtime (allocator, IO, args).
///
/// Return: nothing on success. Returns `error.MissingModelPath` when no model
/// is given, and surfaces libllama failures as distinct errors rather than a
/// single opaque one, so a failure names the stage it happened in.
pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 2) return error.MissingModelPath;

    const model_path = args[1];
    const prompt: []const u8 = if (args.len > 2) args[2] else default_prompt;
    const n_predict: usize = if (args.len > 3)
        try std.fmt.parseInt(usize, args[3], 10)
    else
        default_predict;

    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(init.io, &buffer);
    const out = &stdout.interface;

    llama.api.llama.llama_backend_init();
    defer llama.api.llama.llama_backend_free();

    var model_params = llama.api.model.llama_model_default_params();
    // The whole point of this check is that the Metal path works, so the model
    // goes entirely to the GPU rather than falling back to CPU on a bad build.
    model_params.n_gpu_layers = 99;

    const model = llama.api.llama.llama_model_load_from_file(model_path.ptr, model_params) orelse
        return error.ModelLoadFailed;
    defer llama.api.model.llama_model_free(model);

    const vocab = llama.api.model.llama_model_get_vocab(model) orelse return error.NoVocab;

    var tokens: [max_prompt_tokens]llama.api.types.llama_token = undefined;
    const n_prompt = llama.api.vocab.llama_tokenize(
        vocab,
        prompt.ptr,
        @intCast(prompt.len),
        &tokens,
        max_prompt_tokens,
        true,
        true,
    );
    if (n_prompt < 0) return error.TokenizeFailed;

    var ctx_params = llama.api.context.llama_context_default_params();
    ctx_params.n_ctx = max_prompt_tokens;
    ctx_params.n_batch = max_prompt_tokens;

    const ctx = llama.api.context.llama_init_from_model(model, ctx_params) orelse return error.ContextFailed;
    defer llama.api.context.llama_free(ctx);

    const sampler = llama.sampler.chain.llama_sampler_chain_init(llama.api.llama.llama_sampler_chain_default_params()) orelse
        return error.SamplerFailed;
    defer llama.sampler.core.llama_sampler_free(sampler);
    // Greedy, so the output is a function of the model and prompt alone. A
    // sampler with any randomness would make this check unable to fail loudly.
    llama.sampler.chain.llama_sampler_chain_add(sampler, llama.sampler.basic.llama_sampler_init_greedy());

    try out.print("{s}", .{prompt});
    try out.flush();

    // `llama_batch_get_one` borrows the token buffer rather than copying it,
    // and the batch built at the end of one iteration is not read until the
    // decode at the top of the next. So the sampled token lives out here,
    // outside the loop, where its lifetime covers both.
    var id: llama.api.types.llama_token = undefined;

    var batch = llama.api.batch.llama_batch_get_one(&tokens, n_prompt);
    var generated: usize = 0;
    while (generated < n_predict) : (generated += 1) {
        if (llama.api.context.llama_decode(ctx, batch) != 0) return error.DecodeFailed;

        id = llama.sampler.chain.llama_sampler_sample(sampler, ctx, -1);
        if (llama.api.vocab.llama_vocab_is_eog(vocab, id)) break;

        var piece: [256]u8 = undefined;
        const n = llama.api.vocab.llama_token_to_piece(vocab, id, &piece, piece.len, 0, true);
        if (n > 0) {
            try out.print("{s}", .{piece[0..@intCast(n)]});
            try out.flush();
        }

        batch = llama.api.batch.llama_batch_get_one(&id, 1);
    }

    try out.print("\n", .{});
    try out.flush();
}
