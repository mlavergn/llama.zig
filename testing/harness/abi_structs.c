/* Call the port's small-struct and scalar entry points as a C caller does,
 * and check the values arrive.
 *
 * **Not a port.** This is a gate, driven by `testing/scripts/abi-check`.
 *
 * Why it exists: Zig 0.16 on aarch64-macos miscompiles an `extern struct`
 * received by value across the C ABI unless its size is a multiple of 4
 * with no padding. `ggml_bf16_to_fp32` takes `ggml_bf16_t`, which is
 * `struct { uint16_t bits; }` -- two bytes -- and it returned 0.0 for
 * every input from the day `ggml.c` was ported. Nine correctness gates
 * missed it, because nothing on the inference path calls it: the row
 * variant takes a pointer, and Zig-internal callers never cross the C
 * ABI.
 *
 * The measured rule, over ten struct shapes:
 *
 *   1 byte                      zeros
 *   2 bytes                     zeros
 *   4 bytes, u16 + u8 + pad     zeros
 *   4 bytes, one u32 or f32     correct
 *   6 bytes, 3 x u16            zeros
 *   8 bytes, 8 x u8             correct
 *   8 bytes, 2 x f32            correct
 *   12 bytes, 3 x u32           correct
 *   16 bytes, bool + ptr        correct
 *   2 bytes declared align(4)   zeros
 *
 * One-directional: Zig as the *caller* passes these correctly; only Zig
 * as the *callee* is affected. Returns are unaffected: a 9-byte struct of
 * bools (`mtmd_helper_cap`) comes back intact, measured with Zig 0.17.
 *
 * Built with -DABI_MTMD (testing/scripts/abi-check does when it can build
 * libmtmd's port), it also calls the by-value entry points of
 * `mtmd-helper.h`.
 */
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <stdio.h>
#include <string.h>

#ifdef ABI_MTMD
#include "mtmd.h"
#include "mtmd-helper.h"

/* A video decoder that records the call: proof that the
 * mtmd_helper_init_opt / mtmd_helper_video_init_params passed by value
 * arrived with its last field (the decoder pointer, at offset 32) intact. */
static int   dec_open_calls = 0;
static void *dec_open_user  = NULL;
static int   dec_marker     = 0;

static void *abi_dec_open(void *user_data, const char *path, const unsigned char *buf, size_t len,
                          struct mtmd_helper_video_stream_info *info) {
    (void) path; (void) buf; (void) len; (void) info;
    dec_open_calls++;
    dec_open_user = user_data;
    return NULL; /* fail: nothing past the open is under test */
}
static bool abi_dec_read(void *state, unsigned char *rgb, uint32_t w, uint32_t h) {
    (void) state; (void) rgb; (void) w; (void) h;
    return false;
}
static void abi_dec_close(void *state) { (void) state; }
#endif

static int fails = 0;
static int checks = 0;

static void check(const char *what, double got, double want) {
    checks++;
    if (got == want) {
        printf("  %-40s %g\n", what, got);
    } else {
        printf("  %-40s got %g, want %g   WRONG\n", what, got, want);
        fails++;
    }
}

int main(void) {
    printf("=== small-struct and scalar entry points, as C calls them ===\n");

    /* ggml_bf16_t: struct { uint16_t bits; }, 2 bytes. The one that was
     * broken. Values are exact in bf16, so == is the right comparison.
     *
     * **The non-zero inputs are what make this a gate.** With the broken
     * signature the callee sees zeros, so 0x0000 -> 0.0 and 0x8000 ->
     * -0.0 both still compare equal and pass. Only the other four fail.
     * A gate whose inputs are all zero cannot see a bug that reads
     * zero. */
    {
        const uint16_t bits[] = { 0x3f80, 0x4000, 0xbfc0, 0x4120, 0x0000, 0x8000 };
        const float    want[] = {   1.0f,   2.0f,  -1.5f,  10.0f,   0.0f,  -0.0f };
        for (size_t i = 0; i < sizeof(want) / sizeof(*want); i++) {
            ggml_bf16_t b;
            b.bits = bits[i];
            char label[64];
            snprintf(label, sizeof label, "ggml_bf16_to_fp32(0x%04x)", bits[i]);
            check(label, ggml_bf16_to_fp32(b), want[i]);
        }
        /* and the round trip, which exercises the return direction */
        checks++;
        if (ggml_fp32_to_bf16(1.0f).bits == 0x3f80) {
            printf("  %-40s 0x3f80\n", "ggml_fp32_to_bf16(1.0)");
        } else {
            printf("  %-40s got 0x%04x, want 0x3f80   WRONG\n",
                   "ggml_fp32_to_bf16(1.0)", ggml_fp32_to_bf16(1.0f).bits);
            fails++;
        }
    }

    /* ggml_fp16_t is a typedef for uint16_t, not a struct -- included so a
     * future upstream change to a struct is caught here. */
    check("ggml_fp16_to_fp32(0x3c00)", ggml_fp16_to_fp32(0x3c00), 1.0);
    check("ggml_fp16_to_fp32(0xc000)", ggml_fp16_to_fp32(0xc000), -2.0);

    /* gguf_init_params: 16 bytes, bool + pointer with padding between.
     * Passed in two registers and measured correct, but it is the other
     * by-value struct in the exported surface, so it is pinned here. */
    {
        struct ggml_context *ctx = NULL;
        struct gguf_init_params p = { /* .no_alloc = */ true, /* .ctx = */ &ctx };
        /* A path that cannot exist, so this fails for file reasons and
         * never touches the parse -- what is under test is only that the
         * struct arrived intact enough to get there. */
        struct gguf_context *g = gguf_init_from_file("/nonexistent/abi-check.gguf", p);
        checks++;
        if (g == NULL) {
            printf("  %-40s returned NULL as expected\n", "gguf_init_from_file(missing)");
        } else {
            printf("  %-40s unexpectedly succeeded   WRONG\n", "gguf_init_from_file(missing)");
            fails++;
            gguf_free(g);
        }
    }

    /* ggml_init takes a 24-byte struct, passed in memory. */
    {
        struct ggml_init_params ip = { 1024 * 1024, NULL, true };
        struct ggml_context *c = ggml_init(ip);
        checks++;
        if (c != NULL) {
            printf("  %-40s non-NULL\n", "ggml_init(mem_size=1MiB, no_alloc)");
            ggml_free(c);
        } else {
            printf("  %-40s returned NULL   WRONG\n", "ggml_init");
            fails++;
        }
    }

    /* llama_sampler_chain_params: struct { bool no_perf; }, ONE byte -- the
     * shape the miscompile hits. The ported llama_sampler_chain_init takes
     * it as a u8 and bit-casts. Observable through the timing: with
     * no_perf set the chain must accumulate exactly nothing, and a callee
     * that saw zeros would time every call. Each case also checks
     * llama_perf_sampler, which *returns* a 16-byte struct. */
    {
        static llama_token_data cand[1 << 18];
        for (int no_perf = 0; no_perf <= 1; no_perf++) {
            struct llama_sampler_chain_params cp = llama_sampler_chain_default_params();
            cp.no_perf = no_perf;
            struct llama_sampler * c = llama_sampler_chain_init(cp);
            llama_sampler_chain_add(c, llama_sampler_init_top_k(40));
            for (int it = 0; it < 7; it++) {
                for (int i = 0; i < (1 << 18); i++) {
                    cand[i].id = i;
                    cand[i].logit = (float) ((i * 2654435761u) % 1000) * 0.001f;
                    cand[i].p = 0.0f;
                }
                llama_token_data_array a = { cand, 1 << 18, -1, false };
                llama_sampler_apply(c, &a);
                llama_sampler_accept(c, a.data[0].id);
            }
            struct llama_perf_sampler_data pd = llama_perf_sampler(c);
            char label[64];
            snprintf(label, sizeof label, "llama_perf_sampler(no_perf=%d).n_sample", no_perf);
            check(label, pd.n_sample, 7);
            checks++;
            const int timed = pd.t_sample_ms > 0.0;
            if (timed != !no_perf) {
                printf("  %-40s %s   WRONG\n", no_perf ? "chain_init(no_perf=1) still timed" : "chain_init(no_perf=0) never timed", "");
                fails++;
            } else {
                printf("  %-40s %s\n", no_perf ? "chain_init(no_perf=1)" : "chain_init(no_perf=0)", no_perf ? "untimed" : "timed");
            }
            llama_sampler_free(c);
        }
    }

    /* libllama's by-value structs, since it swapped to Zig: every
     * default-params function *returns* a struct from a Zig callee, the
     * one-byte llama_sampler_chain_params among them, and the batch
     * functions return and take llama_batch by value. */
    {
        struct llama_sampler_chain_params cp = llama_sampler_chain_default_params();
        check("chain_default_params().no_perf", cp.no_perf, 1);

        struct llama_model_params mp = llama_model_default_params();
        check("model_default_params().n_gpu_layers", mp.n_gpu_layers, -1);
        check("model_default_params().split_mode", mp.split_mode, LLAMA_SPLIT_MODE_LAYER);
        check("model_default_params().load_mode", mp.load_mode, LLAMA_LOAD_MODE_AUTO);
        check("model_default_params().use_extra_bufts", mp.use_extra_bufts, 1);

        struct llama_context_params xp = llama_context_default_params();
        check("context_default_params().n_ctx", xp.n_ctx, 512);
        check("context_default_params().n_batch", xp.n_batch, 2048);
        check("context_default_params().n_ubatch", xp.n_ubatch, 512);
        check("context_default_params().yarn_ext_factor", xp.yarn_ext_factor, -1.0);
        check("context_default_params().type_k", xp.type_k, GGML_TYPE_F16);
        check("context_default_params().offload_kqv", xp.offload_kqv, 1);
        check("context_default_params().n_outputs_max_per_seq", xp.n_outputs_max_per_seq, 1);

        struct llama_model_quantize_params qp = llama_model_quantize_default_params();
        check("quantize_default_params().ftype", qp.ftype, LLAMA_FTYPE_MOSTLY_Q8_0);
        check("quantize_default_params().quantize_output_tensor", qp.quantize_output_tensor, 1);

        llama_token toks[3] = { 11, 22, 33 };
        struct llama_batch one = llama_batch_get_one(toks, 3);
        check("batch_get_one().n_tokens", one.n_tokens, 3);
        check("batch_get_one().token[2]", one.token == toks ? one.token[2] : -1, 33);

        struct llama_batch b = llama_batch_init(8, 0, 2);
        check("batch_init().n_tokens", b.n_tokens, 0);
        checks++;
        if (b.token && b.pos && b.n_seq_id && b.seq_id && b.logits && !b.embd && b.seq_id[7] && !b.seq_id[8]) {
            printf("  %-40s arrays allocated\n", "batch_init(8, 0, 2)");
            /* by value back into Zig: freeing it must not crash */
            llama_batch_free(b);
        } else {
            printf("  %-40s arrays wrong   WRONG\n", "batch_init(8, 0, 2)");
            fails++;
        }

        struct llama_perf_context_data pc = llama_perf_context(NULL);
        check("perf_context(NULL).n_eval", pc.n_eval, 0);
    }

#ifdef ABI_MTMD
    /* libmtmd's helpers. mtmd_helper_cap is nine bools, returned by value;
     * with no context chat and text_gen are true and the rest false, so
     * a callee whose result read zeros fails the first two. */
    {
        struct mtmd_helper_cap cap = mtmd_helper_get_capabilities(NULL, NULL);
        check("helper_get_capabilities(NULL).chat", cap.chat, 1);
        check("helper_get_capabilities(NULL).text_gen", cap.text_gen, 1);
        check("helper_get_capabilities(NULL).vision", cap.vision, 0);
        check("helper_get_capabilities(NULL).audio_duplex", cap.audio_duplex, 0);
        check("helper_get_capabilities(NULL).spk_ref", cap.audio_gen_spk_ref, 0);

        /* 40-byte structs: returned, then passed back by value */
        struct mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        check("helper_init_opt_default().fps_target", opt.video_params.fps_target, 4.0);
        check("helper_init_opt_default().timestamp_ms", (double) opt.video_params.timestamp_interval_ms, 5000);
        check("helper_init_opt_default().decoder", opt.video_params.decoder == NULL, 1);

        static const struct mtmd_helper_video_decoder dec = {
            abi_dec_open, NULL, abi_dec_read, NULL, abi_dec_close, &dec_marker,
        };
        opt.video_params.decoder = &dec;
        /* a webp header: not audio, not stb_image's, so the helper hands it to the decoder */
        static const unsigned char webp[16] = { 'R', 'I', 'F', 'F', 8, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' ' };

        struct mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_buf(NULL, webp, sizeof webp, true, opt);
        check("helper_bitmap_init_from_buf(webp).bitmap", w.bitmap == NULL, 1);
        check("  ... reached the decoder in opt", dec_open_calls, 1);
        check("  ... with its user_data", dec_open_user == &dec_marker, 1);

        struct mtmd_helper_media_meta meta;
        check("helper_get_media_meta(webp)", mtmd_helper_get_media_meta(webp, sizeof webp, opt, &meta), 1);
        check("  ... reached the decoder in opt", dec_open_calls, 2);

        mtmd_helper_video * v = mtmd_helper_video_init(NULL, "/nonexistent/abi-check.webm", opt.video_params);
        check("helper_video_init(params by value)", v == NULL, 1);
        check("  ... reached the decoder in params", dec_open_calls, 3);
    }
#endif

    printf("\n");
    if (fails == 0) {
        printf("PASS: %d C-ABI entry points carry their arguments\n", checks);
        return 0;
    }
    printf("FAIL: %d of %d C-ABI entry points lose their arguments\n", fails, checks);
    return 1;
}
