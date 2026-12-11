// Small random mmproj fixtures for every mtmd projector type, the text
// models they load against, and a validator that runs each through
// upstream's own libmtmd.
//
// **Not a port.** This is test harness: it plays for libmtmd's gates the
// role `tests/test-llama-archs.cpp` plays for `make arch-model-diff`. No
// mmproj file exists on this machine and upstream ships no generator, so
// each projector type's keys and tensor shapes here are read off
// `llama.cpp/tools/mtmd/mtmd-model.cpp` (`load_hparams`, `load_tensors`,
// `mtmd_model::n_mmproj_embd`) and the graph builders under `models/`, at
// v1.1.0 (`171527522`). Weights are small and random (fixed seed per
// type), so a fixture checks plumbing and numerics, not output quality.
//
// Every projector targets n_embd 256, the arch fixtures' width. The text
// models are those arch fixtures (`zig-out/arch-fixtures`) with their
// `no_vocab` tokenizer rewritten as SPM: printable ASCII, a newline byte
// token and the special tokens `mtmd.cpp` and `mtmd-helper-gen.cpp` look
// up, so prompts tokenize and every `lookup_token` resolves.
//
// Usage:
//   mmproj-fixtures gen   <arch-fixtures-dir> <out-dir>   writes fixtures + manifest.txt
//   mmproj-fixtures check <out-dir>/manifest.txt [cpu|gpu|both] [type-filter]
//
// Manifest: one fixture per line, tab-separated:
//   projector  mmproj-path  text-model-path  modality  inputs
// where modality is vision|audio|vision+audio|tts-qwen3|tts-pocket|tts-soprano|tts-lfm3a|
// tts-chatterbox|tts-chatterbox-mtl|tts-drama3|tts-voxcpm2|duplex-moshi|tts-yue2|tts-music3|tts-zonos3|tts-fish-s2|tts-kokoro|tts-tiny-voca, or
// expect-fail for a type upstream declares but cannot load, and inputs lists
// what to feed, `;`-separated: `img:WxH,...` for images, `vid:WxHxN,...` for
// N mergeable frames of one video, `aud:N,...` audio sample counts,
// `tts:N` generation steps, `strm:N,...` PCM samples through
// `mtmd_audio_stream`, `dplx:N` frames of a full-duplex exchange. `check` runs each line in a
// child process (`one`), so an upstream abort is reported, not fatal.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

// the KEY_* / TN_* names the loader reads, from the header that defines them
#include "mtmd-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/wait.h>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static std::string fmt(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    char buf[512];
    vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

// -----------------------------------------------------------------------------
// GGUF writer

struct G {
    std::string name;
    gguf_context * g = nullptr;
    ggml_context * ctx = nullptr;
    std::mt19937 rng;
    std::set<std::string> seen;
    // tensors a derived fixture leaves out: built as usual, never written
    std::set<std::string> drop;

    G(const std::string & n, uint32_t seed) : name(n), rng(seed) {
        g = gguf_init_empty();
        ggml_init_params p = { (size_t) 1536 * 1024 * 1024, nullptr, false };
        ctx = ggml_init(p);
        gguf_set_val_str(g, "general.architecture", "clip");
        gguf_set_val_str(g, KEY_NAME, ("mtmd fixture " + n).c_str());
        gguf_set_val_str(g, KEY_DESCRIPTION, "random weights, for tests");
    }
    ~G() {
        gguf_free(g);
        ggml_free(ctx);
    }

    void u32(const std::string & k, uint32_t v) { gguf_set_val_u32(g, k.c_str(), v); }
    void i32(const std::string & k, int32_t v) { gguf_set_val_i32(g, k.c_str(), v); }
    void f32(const std::string & k, float v) { gguf_set_val_f32(g, k.c_str(), v); }
    void b(const std::string & k, bool v) { gguf_set_val_bool(g, k.c_str(), v); }
    void str(const std::string & k, const std::string & v) { gguf_set_val_str(g, k.c_str(), v.c_str()); }
    void ai32(const std::string & k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(g, k.c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    }
    void af32(const std::string & k, const std::vector<float> & v) {
        gguf_set_arr_data(g, k.c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }

    // a tensor of `ne` (ggml order), uniform in [base - scale, base + scale]
    ggml_tensor * t(const std::string & tname, std::vector<int64_t> ne, float scale = 0.05f, float base = 0.0f,
                    ggml_type type = GGML_TYPE_F32) {
        if (seen.count(tname)) {
            fprintf(stderr, "%s: duplicate tensor %s\n", name.c_str(), tname.c_str());
            exit(1);
        }
        seen.insert(tname);
        while (ne.size() < 4) ne.push_back(1);
        ggml_tensor * x = ggml_new_tensor(ctx, type, 4, ne.data());
        ggml_set_name(x, tname.c_str());
        std::uniform_real_distribution<float> d(base - scale, base + scale);
        const int64_t n = ggml_nelements(x);
        if (type == GGML_TYPE_F32) {
            float * p = (float *) x->data;
            for (int64_t i = 0; i < n; i++) p[i] = d(rng);
        } else if (type == GGML_TYPE_F16) {
            ggml_fp16_t * p = (ggml_fp16_t *) x->data;
            for (int64_t i = 0; i < n; i++) p[i] = ggml_fp32_to_fp16(d(rng));
        } else if (type == GGML_TYPE_I32) {
            int32_t * p = (int32_t *) x->data;
            for (int64_t i = 0; i < n; i++) p[i] = (int32_t) i;
        }
        if (!drop.count(tname)) gguf_add_tensor(g, x);
        return x;
    }
    // a matmul weight: rows of `in`, `out` of them, scaled for unit-ish activations
    ggml_tensor * w(const std::string & tname, int64_t in, int64_t out) {
        return t(tname, {in, out}, 1.0f / std::sqrt((float) in));
    }
    ggml_tensor * bias(const std::string & tname, int64_t n) { return t(tname, {n}, 0.02f); }
    ggml_tensor * norm(const std::string & tname, int64_t n) { return t(tname, {n}, 0.1f, 1.0f); }

    bool write(const std::string & path) {
        return gguf_write_to_file(g, path.c_str(), false);
    }
};

// -----------------------------------------------------------------------------
// shared building blocks

struct VitOpts {
    bool qkv = false;       // fused qkv
    bool attn_bias = true;  // q/k/v/o biases
    bool k_bias = true;     // whisper drops k's bias
    bool ln_bias = true;
    bool gated = false;     // ffn gate
    bool ffn_bias = true;
    int qk_norm = 0;        // 0 none, 1 full width, 2 per head
    bool ls = false;        // layer scales
    int n_head_kv = 0;      // GQA
    int d_head = 0;
    int n_expert = 0;       // MoE ffn on layers >= moe_from (dots3note)
    int moe_from = 0;
};

// the standard layer tensors `load_tensors` reads for every layer
static void vit_layers(G & g, const char * prefix, int n_layer, int E, int F, int n_head, const VitOpts & o = {}) {
    const int dh = o.d_head ? o.d_head : E / n_head;
    const int hkv = o.n_head_kv ? o.n_head_kv : n_head;
    for (int il = 0; il < n_layer; il++) {
        if (o.qkv) {
            g.w(fmt(TN_ATTN_QKV, prefix, il, "weight"), E, dh * (n_head + 2 * hkv));
            if (o.attn_bias) g.bias(fmt(TN_ATTN_QKV, prefix, il, "bias"), dh * (n_head + 2 * hkv));
        } else {
            g.w(fmt(TN_ATTN_Q, prefix, il, "weight"), E, dh * n_head);
            g.w(fmt(TN_ATTN_K, prefix, il, "weight"), E, dh * hkv);
            g.w(fmt(TN_ATTN_V, prefix, il, "weight"), E, dh * hkv);
            if (o.attn_bias) {
                g.bias(fmt(TN_ATTN_Q, prefix, il, "bias"), dh * n_head);
                if (o.k_bias) g.bias(fmt(TN_ATTN_K, prefix, il, "bias"), dh * hkv);
                g.bias(fmt(TN_ATTN_V, prefix, il, "bias"), dh * hkv);
            }
        }
        g.w(fmt(TN_ATTN_OUTPUT, prefix, il, "weight"), dh * n_head, E);
        if (o.attn_bias) g.bias(fmt(TN_ATTN_OUTPUT, prefix, il, "bias"), E);
        if (o.qk_norm == 1) {
            g.norm(fmt(TN_ATTN_Q_NORM, prefix, il, "weight"), dh * n_head);
            g.norm(fmt(TN_ATTN_K_NORM, prefix, il, "weight"), dh * hkv);
        } else if (o.qk_norm == 2) {
            g.norm(fmt(TN_ATTN_Q_NORM, prefix, il, "weight"), dh);
            g.norm(fmt(TN_ATTN_K_NORM, prefix, il, "weight"), dh);
        }
        if (o.ls) {
            g.norm(fmt(TN_LS_1, prefix, il, "weight"), E);
            g.norm(fmt(TN_LS_2, prefix, il, "weight"), E);
        }
        g.norm(fmt(TN_LN_1, prefix, il, "weight"), E);
        g.norm(fmt(TN_LN_2, prefix, il, "weight"), E);
        if (o.ln_bias) {
            g.bias(fmt(TN_LN_1, prefix, il, "bias"), E);
            g.bias(fmt(TN_LN_2, prefix, il, "bias"), E);
        }
        if (o.n_expert > 0 && il >= o.moe_from) {
            const int X = o.n_expert;
            g.w(fmt(TN_FFN_GATE_INP, prefix, il, "weight"), E, X);
            g.t(fmt(TN_FFN_GATE_EXPS, prefix, il, "weight"), {E, F, X}, 1.0f / std::sqrt((float) E));
            g.t(fmt(TN_FFN_UP_EXPS, prefix, il, "weight"), {E, F, X}, 1.0f / std::sqrt((float) E));
            g.t(fmt(TN_FFN_DOWN_EXPS, prefix, il, "weight"), {F, E, X}, 1.0f / std::sqrt((float) F));
            g.t(fmt(TN_FFN_EXP_PROBS_B, prefix, il, "weight"), {X}, 0.1f);
            continue;
        }
        g.w(fmt(TN_FFN_UP, prefix, il, "weight"), E, F);
        g.w(fmt(TN_FFN_DOWN, prefix, il, "weight"), F, E);
        if (o.gated) g.w(fmt(TN_FFN_GATE, prefix, il, "weight"), E, F);
        if (o.ffn_bias) {
            g.bias(fmt(TN_FFN_UP, prefix, il, "bias"), F);
            g.bias(fmt(TN_FFN_DOWN, prefix, il, "bias"), E);
            if (o.gated) g.bias(fmt(TN_FFN_GATE, prefix, il, "bias"), F);
        }
    }
}

// the modality keys and the common hparams `load_hparams` reads
static void hp(G & g, const char * prefix, int E, int F, int n_head, int n_layer, int proj_dim, float eps = 1e-6f) {
    g.u32(fmt(KEY_N_EMBD, prefix), E);
    g.u32(fmt(KEY_N_FF, prefix), F);
    g.u32(fmt(KEY_N_HEAD, prefix), n_head);
    g.u32(fmt(KEY_N_BLOCK, prefix), n_layer);
    g.u32(fmt(KEY_PROJ_DIM, prefix), proj_dim);
    g.f32(fmt(KEY_LAYER_NORM_EPS, prefix), eps);
}

static void vision(G & g, const std::string & proj, int image_size, int patch, bool gelu = true) {
    g.b(KEY_HAS_VISION_ENC, true);
    g.str(KEY_PROJ_TYPE, proj);
    g.u32(KEY_IMAGE_SIZE, image_size);
    g.u32(KEY_PATCH_SIZE, patch);
    g.af32(KEY_IMAGE_MEAN, {0.5f, 0.45f, 0.4f});
    g.af32(KEY_IMAGE_STD, {0.25f, 0.26f, 0.27f});
    if (gelu) g.b(KEY_USE_GELU, true);
}

static void audio(G & g, const std::string & proj, int n_mel) {
    g.b(KEY_HAS_AUDIO_ENC, true);
    g.str(KEY_PROJ_TYPE, proj);
    g.u32(KEY_A_NUM_MEL_BINS, n_mel);
}

// patch embedding conv [P, P, 3, E], its bias, and learned positions
static void patch_embd(G & g, int P, int E, int n_pos, bool bias = true) {
    g.t(TN_PATCH_EMBD, {P, P, 3, E}, 1.0f / std::sqrt((float) (P * P * 3)));
    if (bias) g.bias(TN_PATCH_BIAS, E);
    if (n_pos > 0) g.t(fmt(TN_POS_EMBD, "v"), {E, n_pos}, 0.02f);
}

static constexpr int N_TEXT = 256; // every text fixture's n_embd

// the Fish DAC decoder drama-3 and Fish S2 share (models/drama3-gen.cpp's
// build_codec): NCB codebooks, the first one V rows, the residual ones 48;
// 8 transformer layers of 16 heads, 2 upsample blocks, 4 DAC blocks.
// Every attention head is 4 F32 values, 16 bytes: since v1.1.1
// ggml_flash_attn_ext asserts that Q's row strides are multiples of 16
// (ggml.c:5535 @1579b0254), and the loader fixes these codecs at 16 heads.
static void fish_dac_codec(G & g, int NCB, int V) {
    const int C1 = 32, dht = 4, Ft = 64, Vr = 48;
    g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {C1, V}, 0.5f);
    g.t(fmt(TN_A_GEN_WAV_QUANT_REST_CB, "weight"), {C1, Vr, NCB - 1}, 0.5f);
    for (int il = 0; il < 8; il++) {
        const char * p = "a.gen.wav.tfm";
        g.w(fmt(TN_ATTN_Q, p, il, "weight"), C1, 16 * dht);
        g.w(fmt(TN_ATTN_K, p, il, "weight"), C1, 16 * dht);
        g.w(fmt(TN_ATTN_V, p, il, "weight"), C1, 16 * dht);
        g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), 16 * dht, C1);
        g.norm(fmt(TN_LN_1, p, il, "weight"), C1);
        g.norm(fmt(TN_LN_2, p, il, "weight"), C1);
        g.t(fmt(TN_LS_1, p, il, "weight"), {C1}, 0.05f, 0.1f);
        g.t(fmt(TN_LS_2, p, il, "weight"), {C1}, 0.05f, 0.1f);
        g.w(fmt(TN_FFN_GATE, p, il, "weight"), C1, Ft);
        g.w(fmt(TN_FFN_UP, p, il, "weight"), C1, Ft);
        g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Ft, C1);
    }
    g.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), C1);
    for (int il = 0; il < 2; il++) {
        g.t(fmt(TN_A_GEN_WAV_UP_CONV, il, "weight"), {2, C1, C1}, 0.15f);
        g.bias(fmt(TN_A_GEN_WAV_UP_CONV, il, "bias"), C1);
        g.t(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, C1}, 0.2f);
        g.bias(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"), C1);
        g.norm(fmt(TN_A_GEN_WAV_UP_NORM, il, "weight"), C1);
        g.bias(fmt(TN_A_GEN_WAV_UP_NORM, il, "bias"), C1);
        g.w(fmt(TN_A_GEN_WAV_UP_PW1, il, "weight"), C1, 4 * C1);
        g.bias(fmt(TN_A_GEN_WAV_UP_PW1, il, "bias"), 4 * C1);
        g.w(fmt(TN_A_GEN_WAV_UP_PW2, il, "weight"), 4 * C1, C1);
        g.bias(fmt(TN_A_GEN_WAV_UP_PW2, il, "bias"), C1);
        g.t(fmt(TN_A_GEN_WAV_UP_GAMMA, il), {C1}, 0.05f, 0.1f);
    }
    const int Cd[5] = { 32, 32, 16, 16, 8 };
    g.t(fmt(TN_A_GEN_WAV_DAC_ENTRY, "weight"), {7, C1, Cd[0]}, 0.1f);
    g.bias(fmt(TN_A_GEN_WAV_DAC_ENTRY, "bias"), Cd[0]);
    for (int il = 0; il < 4; il++) {
        const int IC = Cd[il], OC = Cd[il + 1];
        g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "alpha"), {IC}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "beta"), {IC}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_CONV, il, "weight"), {4, OC, IC}, 0.15f); // kernel 4 = 2 x stride 2
        g.bias(fmt(TN_A_GEN_WAV_DAC_CONV, il, "bias"), OC);
        for (int ir = 0; ir < 3; ir++) {
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "beta"), {OC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "weight"), {7, OC, OC}, 0.1f);
            g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "bias"), OC);
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "beta"), {OC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "weight"), {1, OC, OC}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "bias"), OC);
        }
    }
    g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "alpha"), {Cd[4]}, 0.1f, 1.0f);
    g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "beta"), {Cd[4]}, 0.1f, 1.0f);
    g.t(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "weight"), {7, Cd[4], 1}, 0.2f);
    g.bias(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "bias"), 1);
}

// the zonos3 ZAC codec decoder (models/zonos3-gen.cpp's build_gen_wav):
// what the graph and the host fix is kept (5 stages, 64-wide heads, the
// 736/2208-point iSTFT head, the 736 -> 735 resampler, 4096-row tables);
// one layer per stage, 64 wide, a 16-wide latent, 32-wide semantic convs
static void zonos3_codec(G & g) {
    const ggml_type H16 = GGML_TYPE_F16;
    const std::string p = "a.gen.wav";
    const int S = 32, L = 16, D = 64, Fz = 128, K = 7;
    auto convnext = [&](const std::string & q, int C) {
        g.t(q + ".dw.weight", {K, C}, 0.2f);
        g.bias(q + ".dw.bias", C);
        g.norm(q + ".norm.weight", C);
        g.bias(q + ".norm.bias", C);
        g.w(q + ".pw1.weight", C, 2 * C);
        g.bias(q + ".pw1.bias", 2 * C);
        g.w(q + ".pw2.weight", 2 * C, C);
        g.bias(q + ".pw2.bias", C);
    };
    g.t(p + ".sem.table", {S, 4096}, 0.5f, 0.0f, H16);
    g.bias(p + ".sem.bias", S);
    convnext(p + ".sem.0", S);
    g.w(p + ".sem.out.weight", S, L);
    g.bias(p + ".sem.out.bias", L);
    g.t(p + ".res.table", {L, 4096 * 9}, 0.3f, 0.0f, H16);
    g.t(p + ".res.bias", {L, 9}, 0.02f);
    for (int s = 0; s < 5; s++) {
        const std::string q = p + ".stage." + std::to_string(s);
        g.w(q + ".in.weight", L, D);
        if (s < 4) g.w(q + ".out.weight", D, 2 * L); // patch up x2 to L channels
        const std::string b = q + ".blk.0";
        g.norm(b + ".norm1.weight", D);
        g.bias(b + ".norm1.bias", D);
        g.w(b + ".qkv.weight", D, 3 * D);
        g.w(b + ".wo.weight", D, D);
        g.t(b + ".attn_scale", {D}, 0.05f, 0.1f);
        g.norm(b + ".norm2.weight", D);
        g.bias(b + ".norm2.bias", D);
        g.w(b + ".ffn1.weight", D, Fz);
        g.w(b + ".ffn2.weight", Fz, D);
        g.t(b + ".ffn_scale", {D}, 0.05f, 0.1f);
    }
    convnext(p + ".head.0", D);
    g.norm(p + ".head.norm.weight", D);
    g.bias(p + ".head.norm.bias", D);
    g.w(p + ".head.out.weight", D, 736 + 2 + 2208 + 2);
    g.bias(p + ".head.out.bias", 736 + 2 + 2208 + 2);
    g.t(p + ".mixer.weight", {5, 2}, 0.3f, 0.2f);
    g.t(p + ".resample.weight", {736 + 4, 735}, 0.01f, 0.0f);
}

// zonos3's gen side (models/zonos3-gen.cpp): 10 codebooks of 4098 logits
// (4096 codes, EOA, pad) from the backbone's width, the tables F16; the ZAC
// codec as zonos3_codec writes it
static void zonos3_gen_tensors(G & g) {
    g.b(KEY_HAS_GEN_AUDIO_ENC, true);
    g.str(KEY_GEN_AUDIO_PROJ_TYPE, "zonos3_gen");
    hp(g, "gen.audio", 64, 128, 1, 0, N_TEXT, 1e-5f);
    g.t(fmt(TN_A_GEN_CODE_HEAD, "weight"), {N_TEXT, 4098 * 10}, 0.2f, 0.0f, GGML_TYPE_F16);
    g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, 4098 * 10}, 0.02f, 0.0f, GGML_TYPE_F16);
    zonos3_codec(g);
}

// zonos3's speaker encoder (audio modality, ZONOS3_SPKENC,
// models/zonos3-spkenc.cpp): MECT-B2's block layout and strides as the
// graph fixes them, its 2560-wide features (80 fbank mels by 32 channels,
// then 40 x 64, 20 x 128, 10 x 256 after each frequency stride); the
// grouped 3x3 convs are depthwise (one slot per group), the ASTP pooling
// 64 wide, the speaker embedding 192, projected to the backbone's width
static void zonos3_spkenc_tensors(G & g) {
    g.b(KEY_HAS_AUDIO_ENC, true);
    g.str(KEY_AUDIO_PROJ_TYPE, "zonos3_spkenc");
    g.u32(KEY_A_NUM_MEL_BINS, 80);
    hp(g, "audio", 64, 128, 1, 0, N_TEXT);
    const std::string P = "a.spk.";
    auto bn = [&](const std::string & p, int C) {
        g.t(P + p + ".scale", {C}, 0.05f, 0.8f);
        g.bias(P + p + ".shift", C);
    };
    auto conv = [&](const std::string & p, int k, int IC, int OC, bool bias) {
        g.t(P + p + ".weight", {k, k, IC, OC}, 1.0f / std::sqrt((float) (k * k * IC)));
        if (bias) g.bias(P + p + ".bias", OC);
    };
    auto lin = [&](const std::string & p, int in, int out) {
        g.w(P + p + ".weight", in, out);
        g.bias(P + p + ".bias", out);
    };
    auto ln = [&](const std::string & p, int n) {
        g.norm(P + p + ".weight", n);
        g.bias(P + p + ".bias", n);
    };
    conv("fe.head.conv", 3, 1, 32, true);
    bn("fe.head.bn", 32);
    struct B { int cnn, s_f, s_t; };
    const std::vector<std::vector<B>> cfg = {
        { {3, 1, 1}, {3, 1, 1} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2}, {3, 1, 2} },
        { {3, 2, 1}, {2, 1, 2}, {2, 1, 2} },
    };
    const int H = 64, NX = 4, FEAT = 2560;
    int C = 32;
    for (size_t s = 0; s < cfg.size(); s++) {
        for (size_t k = 0; k < cfg[s].size(); k++) {
            const B & b = cfg[s][k];
            const std::string p = "fe.b" + std::to_string(s + 1) + "." + std::to_string(k) + ".";
            for (int r = 0; r < b.cnn; r++) {
                const std::string q = p + "cnn." + std::to_string(r) + ".";
                const int IC = C, OC = r == 0 && b.s_f == 2 ? 2 * C : C;
                const bool strided = r == 0 && (b.s_f > 1 || b.s_t > 1);
                g.t(P + q + "conv1.w0", {3, 3, 1, IC}, 0.3f);
                conv(q + "pw1", 1, IC, OC, true);
                bn(q + "bn1", OC);
                g.t(P + q + "conv2.w0", {3, 3, 1, OC}, 0.3f);
                conv(q + "pw2", 1, OC, OC, true);
                bn(q + "bn2", OC);
                if (IC != OC || strided) {
                    conv(q + "sc", 1, IC, OC, false);
                    bn(q + "sc.bn", OC);
                }
                C = OC;
            }
            lin(p + "rproj", FEAT, H);
            ln(p + "rproj.ln", H);
            g.t(P + p + "pos.dw.weight", {113, H}, 0.05f);
            g.bias(P + p + "pos.dw.bias", H);
            g.t(P + p + "pos.bn.scale", {H}, 0.05f, 0.8f);
            g.bias(P + p + "pos.bn.shift", H);
            lin(p + "pos.pw", H, H);
            for (const char * a : { "attn.q", "attn.k", "attn.v", "attn.o" }) lin(p + a, H, H);
            ln(p + "ln1", H);
            g.w(P + p + "moe.gate.weight", H, NX);
            g.w(P + p + "moe.experts.weight", H, H * NX);
            lin(p + "ffn_out", H, H);
            ln(p + "ln2", H);
            lin(p + "eproj", H, FEAT);
        }
    }
    g.t(P + "fe.dense_w", {FEAT, (int64_t) cfg.size()}, 0.1f, 0.25f);
    lin("pool.l1", FEAT, H);
    lin("pool.l2", H, FEAT);
    g.t(P + "bn.scale", {2 * FEAT}, 0.05f, 0.5f);
    g.bias(P + "bn.shift", 2 * FEAT);
    g.w(P + "linear.weight", 2 * FEAT, 192);
    lin("proj", 192, N_TEXT);
}

// Fish S2's gen side (models/fish-s2-gen.cpp): drama-3's tokens and Fish DAC
// codec, a fast AR as wide as the backbone (its row 0 is the backbone's
// hidden state) instead of the codebook tower: 2 layers, no qk norm, 10
// codebooks, a 4096-row input embedding shared by all (code 0 is a semantic
// token), 48-entry residual heads
static void fish_s2_gen_tensors(G & g) {
    const ggml_type H16 = GGML_TYPE_F16;
    g.b(KEY_HAS_GEN_AUDIO_ENC, true);
    g.str(KEY_GEN_AUDIO_PROJ_TYPE, "fish_s2_gen");
    const int NCB = 10, NL = 2, V = 4096, Vh = 48, NH = 4, NKV = 2, DH = 64, F = 512;
    hp(g, "gen.audio", N_TEXT, F, NH, NL, N_TEXT, 1e-5f);
    g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), NKV);
    for (int il = 0; il < NL; il++) {
        const char * p = "a.gen.code";
        g.w(fmt(TN_ATTN_Q, p, il, "weight"), N_TEXT, NH * DH);
        g.w(fmt(TN_ATTN_K, p, il, "weight"), N_TEXT, NKV * DH);
        g.w(fmt(TN_ATTN_V, p, il, "weight"), N_TEXT, NKV * DH);
        g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), NH * DH, N_TEXT);
        g.norm(fmt(TN_LN_1, p, il, "weight"), N_TEXT);
        g.norm(fmt(TN_LN_2, p, il, "weight"), N_TEXT);
        g.w(fmt(TN_FFN_GATE, p, il, "weight"), N_TEXT, F);
        g.w(fmt(TN_FFN_UP, p, il, "weight"), N_TEXT, F);
        g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, N_TEXT);
    }
    g.t(fmt(TN_A_GEN_CODE_TOK_EMBD, "weight"), {N_TEXT, V}, 0.05f, 0.0f, H16);
    g.w(fmt(TN_A_GEN_CODE_HEAD, "weight"), N_TEXT, Vh);
    g.norm(fmt(TN_A_GEN_CODE_NORM, "weight"), N_TEXT);
    g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {N_TEXT, V, NCB}, 0.05f, 0.0f, H16);
    g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, V}, 0.05f, 0.0f, H16);
    fish_dac_codec(g, NCB, V);
}

// Fish S2's speaker encoder (audio modality, FISH_S2_SPKENC,
// models/fish-s2-spkenc.cpp): the codec encoder (entry conv, 4 blocks of 3
// residual units and a strided conv at strides 2, 4, 8, 8, 4 transformer
// layers of 16 heads, post conv), the quantizer's 2 stride-2 downsamples and
// 8 layers, then the VQ search against the gen side's codebook tables
// (fish_dac_codec), so the encoder is as wide as those (32)
static void fish_s2_spkenc_tensors(G & g) {
    const int C = 32, Ft = 64, Dv = 8, V = 4096, Vr = 48, NCB = 10, K = 7;
    g.b(KEY_HAS_AUDIO_ENC, true);
    g.str(KEY_AUDIO_PROJ_TYPE, "fish_s2_spkenc");
    g.u32(KEY_A_NUM_MEL_BINS, 1);
    hp(g, "audio", C, Ft, 16, 12, N_TEXT, 1e-5f);
    // taps-major [stride * IC, OC, K / stride]
    g.t(fmt(TN_A_CODEC_ENC_ENTRY, "weight"), {1, C, K}, 0.3f);
    g.bias(fmt(TN_A_CODEC_ENC_ENTRY, "bias"), C);
    const int strides[4] = { 2, 4, 8, 8 };
    for (int il = 0; il < 4; il++) {
        for (int ir = 0; ir < 3; ir++) {
            g.t(fmt(TN_A_CODEC_ENC_RES_ACT1, il, ir, "alpha"), {C}, 0.1f, 1.0f);
            g.t(fmt(TN_A_CODEC_ENC_RES_ACT1, il, ir, "beta"), {C}, 0.1f, 1.0f);
            g.t(fmt(TN_A_CODEC_ENC_RES_CONV1, il, ir, "weight"), {C, C, K}, 0.05f);
            g.bias(fmt(TN_A_CODEC_ENC_RES_CONV1, il, ir, "bias"), C);
            g.t(fmt(TN_A_CODEC_ENC_RES_ACT2, il, ir, "alpha"), {C}, 0.1f, 1.0f);
            g.t(fmt(TN_A_CODEC_ENC_RES_ACT2, il, ir, "beta"), {C}, 0.1f, 1.0f);
            g.t(fmt(TN_A_CODEC_ENC_RES_CONV2, il, ir, "weight"), {C, C, 1}, 0.1f);
            g.bias(fmt(TN_A_CODEC_ENC_RES_CONV2, il, ir, "bias"), C);
        }
        g.t(fmt(TN_A_CODEC_ENC_SNAKE, il, "alpha"), {C}, 0.1f, 1.0f);
        g.t(fmt(TN_A_CODEC_ENC_SNAKE, il, "beta"), {C}, 0.1f, 1.0f);
        g.t(fmt(TN_A_CODEC_ENC_CONV, il, "weight"), {strides[il] * C, C, 2}, 0.05f); // kernel 2 x stride
        g.bias(fmt(TN_A_CODEC_ENC_CONV, il, "bias"), C);
    }
    // 16 heads of 4 F32 values, wider than C (fish_dac_codec says why)
    const int dh = 4;
    for (int il = 0; il < 12; il++) {
        const char * p = "a";
        g.w(fmt(TN_ATTN_Q, p, il, "weight"), C, 16 * dh);
        g.w(fmt(TN_ATTN_K, p, il, "weight"), C, 16 * dh);
        g.w(fmt(TN_ATTN_V, p, il, "weight"), C, 16 * dh);
        g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), 16 * dh, C);
        g.norm(fmt(TN_LN_1, p, il, "weight"), C);
        g.norm(fmt(TN_LN_2, p, il, "weight"), C);
        g.t(fmt(TN_LS_1, p, il, "weight"), {C}, 0.05f, 0.1f);
        g.t(fmt(TN_LS_2, p, il, "weight"), {C}, 0.05f, 0.1f);
        g.w(fmt(TN_FFN_GATE, p, il, "weight"), C, Ft);
        g.w(fmt(TN_FFN_UP, p, il, "weight"), C, Ft);
        g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Ft, C);
    }
    g.norm(fmt(TN_LN_POST, "a", "weight"), C);
    g.t(fmt(TN_A_CODEC_ENC_POST_SNAKE, "alpha"), {C}, 0.1f, 1.0f);
    g.t(fmt(TN_A_CODEC_ENC_POST_SNAKE, "beta"), {C}, 0.1f, 1.0f);
    g.t(fmt(TN_A_CODEC_ENC_POST_CONV, "weight"), {C, C, K}, 0.05f);
    g.bias(fmt(TN_A_CODEC_ENC_POST_CONV, "bias"), C);
    for (int il = 0; il < 2; il++) {
        g.t(fmt(TN_A_CODEC_DOWN_CONV, il, "weight"), {2 * C, C, 2}, 0.1f);
        g.bias(fmt(TN_A_CODEC_DOWN_CONV, il, "bias"), C);
        g.t(fmt(TN_A_CODEC_DOWN_DWCONV, il, "weight"), {C, K}, 0.2f);
        g.bias(fmt(TN_A_CODEC_DOWN_DWCONV, il, "bias"), C);
        g.norm(fmt(TN_A_CODEC_DOWN_NORM, il, "weight"), C);
        g.bias(fmt(TN_A_CODEC_DOWN_NORM, il, "bias"), C);
        g.w(fmt(TN_A_CODEC_DOWN_PW1, il, "weight"), C, 4 * C);
        g.bias(fmt(TN_A_CODEC_DOWN_PW1, il, "bias"), 4 * C);
        g.w(fmt(TN_A_CODEC_DOWN_PW2, il, "weight"), 4 * C, C);
        g.bias(fmt(TN_A_CODEC_DOWN_PW2, il, "bias"), C);
        g.t(fmt(TN_A_CODEC_DOWN_GAMMA, il), {C}, 0.05f, 0.1f);
    }
    g.norm(fmt(TN_A_CODEC_PRE_NORM, "weight"), C);
    g.w(fmt(TN_A_CODEC_VQ_FIRST_IN, "weight"), C, Dv);
    g.bias(fmt(TN_A_CODEC_VQ_FIRST_IN, "bias"), Dv);
    g.t(fmt(TN_A_CODEC_VQ_FIRST_CB, "weight"), {Dv, V}, 0.5f);
    g.t(fmt(TN_A_CODEC_VQ_REST_IN, "weight"), {C, Dv, NCB - 1}, 1.0f / std::sqrt((float) C));
    g.t(fmt(TN_A_CODEC_VQ_REST_IN, "bias"), {Dv, NCB - 1}, 0.02f);
    g.t(fmt(TN_A_CODEC_VQ_REST_CB, "weight"), {Dv, Vr, NCB - 1}, 0.5f);
}



// -----------------------------------------------------------------------------
// fixtures

struct Fixture {
    std::string type;     // projector name, as the manifest names it
    std::string text;     // text model key (see `text_models`)
    std::string modality; // vision | audio | tts-qwen3 | tts-pocket | tts-soprano | tts-lfm3a
    std::string inputs;
    std::function<void(G &)> build;
};

// chatterbox's speaker side (audio modality, CHATTERBOX_SPKENC:
// CAMPPlus, the voice encoder, the conditioning encoder and, when `mtl`,
// its perceiver), beside the gen side `chatterbox_gen_fixture` writes.
// The widths the graph and the host code fix are kept (80 fbank mels, 32
// FCM channels so 320 after it, 512 before the statistics pooling, a
// 192 x-vector, the voice encoder's 40 mels and 256 hidden, the talker's
// N_TEXT); the CAM blocks are one or two layers with a 32-wide bottleneck.
// The dense batchnorm is affine-free, as CAMPPlus's is; the voice encoder's
// matrices are F16 (clip_cbx_read_tensor's F16 path).
static void cbx_spkenc_fixture(G & g, bool mtl) {
    const ggml_type H = GGML_TYPE_F16;
    g.b(KEY_HAS_AUDIO_ENC, true);
    g.str(KEY_AUDIO_PROJ_TYPE, "chatterbox_spkenc");
    g.u32(KEY_A_NUM_MEL_BINS, 80);
    hp(g, "audio", 64, 128, 2, 1, N_TEXT);

    auto bn = [&](const std::string & p, int n, bool affine = true) {
        g.bias(p + ".running_mean", n);
        g.t(p + ".running_var", {n}, 0.2f, 1.0f);
        if (affine) {
            g.norm(p + ".weight", n);
            g.bias(p + ".bias", n);
        }
    };
    auto conv2d = [&](const std::string & p, int k, int in, int out) {
        g.t(p, {k, k, in, out}, 1.0f / std::sqrt((float) (k * k * in)));
    };
    auto conv1d = [&](const std::string & p, int k, int in, int out, bool bias = false) {
        g.t(p + ".weight", {k, in, out}, 1.0f / std::sqrt((float) (k * in)));
        if (bias) g.bias(p + ".bias", out);
    };
    auto res2d = [&](const std::string & p, bool shortcut) {
        conv2d(p + ".conv1.weight", 3, 32, 32);
        bn(p + ".bn1", 32);
        conv2d(p + ".conv2.weight", 3, 32, 32);
        bn(p + ".bn2", 32);
        if (shortcut) {
            conv2d(p + ".shortcut.0.weight", 1, 32, 32);
            bn(p + ".shortcut.1", 32);
        }
    };
    // returns the block's output channels before its transit
    auto cam_block = [&](const std::string & bp, const std::string & tp, int c_in, int n_layers, int c_out) {
        const int growth = 32, bott = 32;
        int c = c_in;
        for (int li = 1; li <= n_layers; li++) {
            const std::string p = bp + ".tdnnd" + std::to_string(li);
            bn(p + ".nonlinear1.batchnorm", c);
            conv1d(p + ".linear1", 1, c, bott);
            bn(p + ".nonlinear2.batchnorm", bott);
            conv1d(p + ".cam_layer.linear_local", 3, bott, growth);
            conv1d(p + ".cam_layer.linear1", 1, bott, bott / 2, true);
            conv1d(p + ".cam_layer.linear2", 1, bott / 2, growth, true);
            c += growth;
        }
        bn(tp + ".nonlinear.batchnorm", c);
        conv1d(tp + ".linear", 1, c, c_out);
    };

    // CAMPPlus: the FCM front, then the x-vector TDNN and CAM blocks
    conv2d("a.spk.head.conv1.weight", 3, 1, 32);
    bn("a.spk.head.bn1", 32);
    res2d("a.spk.head.layer1.0", true);
    res2d("a.spk.head.layer1.1", false);
    res2d("a.spk.head.layer2.0", true);
    res2d("a.spk.head.layer2.1", false);
    conv2d("a.spk.head.conv2.weight", 3, 32, 32);
    bn("a.spk.head.bn2", 32);
    conv1d("a.spk.xvector.tdnn.linear", 5, 320, 128);
    bn("a.spk.xvector.tdnn.nonlinear.batchnorm", 128);
    cam_block("a.spk.xvector.block1", "a.spk.xvector.transit1", 128, 2, 96);
    cam_block("a.spk.xvector.block2", "a.spk.xvector.transit2", 96, 1, 64);
    cam_block("a.spk.xvector.block3", "a.spk.xvector.transit3", 64, 2, 512);
    bn("a.spk.xvector.out_nonlinear.batchnorm", 512);
    conv1d("a.spk.xvector.dense.linear", 1, 1024, 192);
    bn("a.spk.xvector.dense.nonlinear.batchnorm", 192, false);

    // the voice encoder (3-layer lstm, read on the host)
    const int n_h = 256;
    for (int l = 0; l < 3; l++) {
        const std::string s = std::to_string(l);
        const int n_in = l == 0 ? 40 : n_h;
        g.t("a.ve.lstm.weight_ih_l" + s, {n_in, 4 * n_h}, 1.0f / std::sqrt((float) n_in), 0.0f, H);
        g.t("a.ve.lstm.weight_hh_l" + s, {n_h, 4 * n_h}, 1.0f / std::sqrt((float) n_h), 0.0f, H);
        g.t("a.ve.lstm.bias_ih_l" + s, {4 * n_h}, 0.1f);
        g.t("a.ve.lstm.bias_hh_l" + s, {4 * n_h}, 0.1f);
    }
    g.t("a.ve.proj.weight", {n_h, n_h}, 1.0f / std::sqrt((float) n_h), 0.0f, H);
    g.bias("a.ve.proj.bias", n_h);

    // the conditioning encoder: the speaker projection, and on mtl the perceiver
    g.t("a.cenc.spkr_enc.weight", {n_h, N_TEXT}, 1.0f / std::sqrt((float) n_h));
    g.bias("a.cenc.spkr_enc.bias", N_TEXT);
    if (mtl) {
        const int n_q = 4;
        g.t("a.cenc.perceiver.pre_attention_query", {N_TEXT, n_q}, 0.5f);
        g.norm("a.cenc.perceiver.attn.norm.weight", N_TEXT);
        g.bias("a.cenc.perceiver.attn.norm.bias", N_TEXT);
        for (const char * m : { "to_q", "to_k", "to_v", "proj_out" }) {
            const std::string p = std::string("a.cenc.perceiver.attn.") + m;
            g.w(p + ".weight", N_TEXT, N_TEXT);
            g.bias(p + ".bias", N_TEXT);
        }
        g.t("a.cenc.emotion_adv_fc.weight", {1, N_TEXT}, 0.5f);
    }
}

// chatterbox's gen side (models/chatterbox-gen.cpp, clip.cpp's
// CHATTERBOX load_tensors arm): flow encoder, CFM estimator, HiFT vocoder,
// S3 tokenizer, the host tables and two predefined voices. The widths the
// graph fixes are kept (512 in the flow encoder, 1280 in the S3 tokenizer,
// 80 mels, 192 x-vector, 18 STFT bins); the rest are small. Turbo has the
// meanflow mixer (2 euler steps, no cfg); `mtl` the 10-step cfg solver and
// the T3 position tables the multilingual pipeline reads.
static void chatterbox_gen_fixture(G & g, bool mtl) {
    // speech codebook: all 3^8 of the S3 tokenizer's FSQ codes (turbo's silence tail is
    // code 4299); with 4300 rows the speaker clip tokenized to code
    // 5467 and the reference refused it ("speech token out of range")
    const int NC = 6561;
    const int FF = 512, C = 64, TD = 64, C0 = 32, CF = 32;
    const ggml_type H = GGML_TYPE_F16;
    g.b(KEY_HAS_GEN_AUDIO_ENC, true);
    g.str(KEY_GEN_AUDIO_PROJ_TYPE, "chatterbox");
    hp(g, "gen.audio", 64, 128, 2, 1, N_TEXT);
    auto lin = [&](const std::string & p, int in, int out, bool bias = true, ggml_type type = GGML_TYPE_F32) {
        g.t(p + ".weight", {in, out}, 1.0f / std::sqrt((float) in), 0.0f, type);
        if (bias) g.bias(p + ".bias", out);
    };
    auto conv = [&](const std::string & p, int k, int in, int out, ggml_type type = GGML_TYPE_F32) {
        g.t(p + ".weight", {k, in, out}, 1.0f / std::sqrt((float) (k * in)), 0.0f, type);
        g.bias(p + ".bias", out);
    };
    auto ln = [&](const std::string & p, int n) {
        g.norm(p + ".weight", n);
        g.bias(p + ".bias", n);
    };
    auto enc_layer = [&](const std::string & p) {
        ln(p + ".norm_mha", 512);
        lin(p + ".self_attn.linear_q", 512, 512, true, H);
        lin(p + ".self_attn.linear_k", 512, 512, true, H);
        lin(p + ".self_attn.linear_v", 512, 512, true, H);
        lin(p + ".self_attn.linear_pos", 512, 512, false, H);
        g.t(p + ".self_attn.pos_bias_u", {64, 8}, 0.1f);
        g.t(p + ".self_attn.pos_bias_v", {64, 8}, 0.1f);
        lin(p + ".self_attn.linear_out", 512, 512, true, H);
        ln(p + ".norm_ff", 512);
        lin(p + ".feed_forward.w_1", 512, FF);
        lin(p + ".feed_forward.w_2", FF, 512);
    };
    auto causal = [&](const std::string & p, int in, int out) {
        conv(p + ".block.0", 3, in, out);
        ln(p + ".block.2", out);
    };
    auto resnet = [&](const std::string & p, int in) {
        causal(p + ".block1", in, C);
        causal(p + ".block2", C, C);
        lin(p + ".mlp.1", TD, C);
        conv(p + ".res_conv", 1, in, C);
    };
    auto tfm = [&](const std::string & p) {
        ln(p + ".norm1", C);
        lin(p + ".attn1.to_q", C, 512, false);
        lin(p + ".attn1.to_k", C, 512, false);
        lin(p + ".attn1.to_v", C, 512, false);
        lin(p + ".attn1.to_out.0", 512, C);
        ln(p + ".norm3", C);
        lin(p + ".ff.net.0.proj", C, 4 * C);
        lin(p + ".ff.net.2", 4 * C, C);
    };
    // a snake resblock of three units, dilations 1/3/5 on convs1
    auto hres = [&](const std::string & p, int ch, int k) {
        for (int j = 0; j < 3; j++) {
            g.t(fmt("%s.activations1.%d.alpha", p.c_str(), j), {ch}, 0.2f, 1.0f);
            g.t(fmt("%s.activations2.%d.alpha", p.c_str(), j), {ch}, 0.2f, 1.0f);
            conv(fmt("%s.convs1.%d", p.c_str(), j), k, ch, ch);
            conv(fmt("%s.convs2.%d", p.c_str(), j), k, ch, ch);
        }
    };

    // flow encoder
    g.t("a.gen.flow.input_embedding.weight", {512, NC}, 0.5f, 0.0f, H);
    lin("a.gen.flow.spk_embed_affine_layer", 192, 80);
    lin("a.gen.fenc.embed.out.0", 512, 512, true, H);
    ln("a.gen.fenc.embed.out.1", 512);
    conv("a.gen.fenc.pre_lookahead_layer.conv1", 4, 512, 512, H);
    conv("a.gen.fenc.pre_lookahead_layer.conv2", 3, 512, 512, H);
    enc_layer("a.gen.fenc.encoders.0");
    conv("a.gen.fenc.up_layer.conv", 5, 512, 512, H);
    lin("a.gen.fenc.up_embed.out.0", 512, 512, true, H);
    ln("a.gen.fenc.up_embed.out.1", 512);
    enc_layer("a.gen.fenc.up_encoders.0");
    ln("a.gen.fenc.after_norm", 512);
    lin("a.gen.flow.encoder_proj", 512, 80);

    // cfm estimator: [noise, mu, spks, cond] = 320 channels in
    lin("a.gen.est.time_mlp.linear_1", 320, TD);
    lin("a.gen.est.time_mlp.linear_2", TD, TD);
    if (!mtl) g.w("a.gen.est.time_embed_mixer.weight", 2 * TD, TD);
    resnet("a.gen.est.down_blocks.0.0", 320);
    tfm("a.gen.est.down_blocks.0.1.0");
    conv("a.gen.est.down_blocks.0.2", 3, C, C);
    resnet("a.gen.est.mid_blocks.0.0", C);
    tfm("a.gen.est.mid_blocks.0.1.0");
    resnet("a.gen.est.up_blocks.0.0", 2 * C);
    tfm("a.gen.est.up_blocks.0.1.0");
    tfm("a.gen.est.up_blocks.0.1.1");
    conv("a.gen.est.up_blocks.0.2", 3, C, C);
    causal("a.gen.est.final_block", C, C);
    conv("a.gen.est.final_proj", 1, C, 80);

    // hift vocoder: upsample x8, x5, x3 (120 samples / 4 hop = one stft frame per mel sample),
    // the source stft strided down to each stage
    conv("a.gen.hift.conv_pre", 7, 80, C0);
    const int up_k[3] = { 16, 11, 7 };
    const int src_k[3] = { 30, 6, 1 };
    for (int i = 0; i < 3; i++) {
        const int ci = C0 >> i, co = C0 >> (i + 1);
        g.t(fmt("a.gen.hift.ups.%d.weight", i), {up_k[i], co, ci}, 1.0f / std::sqrt((float) (up_k[i] * ci)));
        g.bias(fmt("a.gen.hift.ups.%d.bias", i), co);
        conv(fmt("a.gen.hift.source_downs.%d", i), src_k[i], 18, co);
        hres(fmt("a.gen.hift.source_resblocks.%d", i), co, 7);
        hres(fmt("a.gen.hift.resblocks.%d", 3 * i), co, 3);
        hres(fmt("a.gen.hift.resblocks.%d", 3 * i + 1), co, 5);
        hres(fmt("a.gen.hift.resblocks.%d", 3 * i + 2), co, 7);
    }
    conv("a.gen.hift.conv_post", 7, C0 >> 3, 18);
    for (int i = 0; i < 5; i++) conv(fmt("a.gen.hift.f0_predictor.condnet.%d", 2 * i), 3, i == 0 ? 80 : CF, CF);
    // f0 around the voiced threshold (10 Hz), so the source has both voiced and unvoiced samples
    g.t("a.gen.hift.f0_predictor.classifier.weight", {CF, 1}, 0.6f);
    g.t("a.gen.hift.f0_predictor.classifier.bias", {1}, 0.5f, 10.5f);
    // read on the host: the harmonic source merge, and the speech table rows a TOKENIZE gives
    g.t("a.gen.hift.m_source.l_linear.weight", {9, 1}, 0.3f);
    g.bias("a.gen.hift.m_source.l_linear.bias", 1);
    g.t("a.gen.code.out_embd.weight", {N_TEXT, 6561}, 0.2f, 0.0f, H);
    if (mtl) {
        g.t("a.gen.t3.text_pos_emb", {N_TEXT, 64}, 0.05f);
        g.t("a.gen.t3.speech_pos_emb", {N_TEXT, 64}, 0.05f);
    }

    // s3 tokenizer: 1280 wide (20 heads of 64), one block
    conv("a.s3tok.encoder.conv1", 3, 128, 1280, H);
    conv("a.s3tok.encoder.conv2", 3, 1280, 1280, H);
    {
        const std::string p = "a.s3tok.encoder.blocks.0";
        ln(p + ".attn_ln", 1280);
        lin(p + ".attn.query", 1280, 1280, true, H);
        lin(p + ".attn.key", 1280, 1280, false, H);
        lin(p + ".attn.value", 1280, 1280, true, H);
        g.t(p + ".attn.fsmn_block.weight", {5, 1, 1280}, 0.2f);
        lin(p + ".attn.out", 1280, 1280, true, H);
        ln(p + ".mlp_ln", 1280);
        lin(p + ".mlp.0", 1280, 256);
        lin(p + ".mlp.2", 256, 1280);
    }
    lin("a.s3tok.quantizer._codebook.project_down", 1280, 8);

    // predefined voices: talker rows of the backbone width, and the flow
    // decoder reference (ids as exact F32, two mel frames a token); a
    // capital sorts first in the voice map
    auto voice = [&](const std::string & name, int n_rows, std::vector<float> ids) {
        g.t("voice." + name, {N_TEXT, n_rows}, 0.5f);
        ggml_tensor * t = g.t("voice." + name + ".ref_tokens", {(int64_t) ids.size()});
        std::copy(ids.begin(), ids.end(), (float *) t->data);
        g.t("voice." + name + ".ref_feat", {80, 2 * (int64_t) ids.size()}, 1.0f);
        g.t("voice." + name + ".ref_spk", {192}, 1.0f);
    };
    voice("alba", 4, { 7, 4299, 12 });
    voice("Bob", 2, { 1, 2 });
}

static std::vector<Fixture> fixtures() {
    std::vector<Fixture> f;
    const char * IMG = "img:64x64,96x48,40x80";
    const char * AUD = "aud:16000,40000";

    // --- siglip family (models/siglip.cpp)
    f.push_back({"gemma3", "qwen3", "vision", "img:64x64,100x60", [](G & g) {
        const int E = 64, P = 8, S = 64;
        vision(g, "gemma3", S, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        patch_embd(g, P, E, (S / P) * (S / P));
        vit_layers(g, "v", 2, E, 128, 4);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        g.norm(TN_MM_SOFT_EMB_N, E);
        g.t(TN_MM_INP_PROJ, {N_TEXT, E}, 0.1f);
    }});
    f.push_back({"idefics3", "qwen3", "vision", "img:64x64,130x70", [](G & g) {
        const int E = 64, P = 8, S = 32;
        vision(g, "idefics3", S, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_PREPROC_IMAGE_SIZE, 64);
        patch_embd(g, P, E, (S / P) * (S / P));
        vit_layers(g, "v", 2, E, 128, 4);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), E * 4, N_TEXT);
    }});
    f.push_back({"lfm2", "qwen3", "vision", "img:64x64,200x120", [](G & g) {
        const int E = 64, P = 8, S = 64;
        vision(g, "lfm2", S, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        patch_embd(g, P, E, (S / P) * (S / P));
        vit_layers(g, "v", 2, E, 128, 4);
        g.norm(TN_MM_INP_NORM, E * 4);
        g.bias(TN_MM_INP_NORM_B, E * 4);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), E * 4, 128);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), 128);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), 128, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"janus_pro", "qwen3", "vision", "img:64x64", [](G & g) {
        const int E = 64, P = 8, S = 32;
        vision(g, "janus_pro", S, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        patch_embd(g, P, E, (S / P) * (S / P));
        vit_layers(g, "v", 2, E, 128, 4);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), E, 128);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), 128);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), 128, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), N_TEXT);
    }});

    // --- llava family (models/llava.cpp): q/k/v layers, class token,
    // positions by get_rows, a projector after the patches
    auto llava_body = [](G & g, const char * proj, int S, int P, int E, bool cls) {
        vision(g, proj, S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        const int n_patches = (S / P) * (S / P);
        patch_embd(g, P, E, n_patches + (cls ? 1 : 0), false);
        if (cls) g.t(TN_CLASS_EMBD, {E}, 0.05f);
        g.norm(fmt(TN_LN_PRE, "v", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "v", "bias"), E);
        vit_layers(g, "v", 2, E, 64, 2);
    };
    f.push_back({"mlp", "qwen3", "vision", "img:32x32,64x32,96x80", [llava_body](G & g) {
        // llava-1.6: grid pinpoints take the llava-uhd preprocessor
        const int E = 32;
        llava_body(g, "mlp", 32, 8, E, true);
        g.ai32(KEY_IMAGE_GRID_PINPOINTS, {32, 32, 32, 64, 64, 32, 64, 64});
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), E, 64);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), 64);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"mlp_norm", "qwen3", "vision", "img:32x32,50x30", [llava_body](G & g) {
        // the "mlp" type with a mm.3 tensor is the Yi-style mlp_norm
        const int E = 32;
        llava_body(g, "mlp", 32, 8, E, true);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), E, 64);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), 64);
        g.norm(fmt(TN_LLAVA_PROJ, 1, "weight"), 64);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), 64);
        g.w(fmt(TN_LLAVA_PROJ, 3, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 3, "bias"), N_TEXT);
        g.norm(fmt(TN_LLAVA_PROJ, 4, "weight"), N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 4, "bias"), N_TEXT);
    }});
    // LDP and LDPv2 hardcode a 24x24 patch grid
    f.push_back({"ldp", "qwen3", "vision", "img:96x96,60x90", [llava_body](G & g) {
        const int E = 32, D = N_TEXT;
        llava_body(g, "ldp", 96, 4, E, true);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), E, D);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 1, "bias"), D);
        g.w(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), D, D);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 3, "bias"), D);
        for (int blk = 1; blk <= 2; blk++) {
            // depthwise kernels are F16: ggml_conv_2d_dw's im2col is F16,
            // and the CPU multiplies it only by an F16 kernel
            g.t(fmt(TN_MVLM_PROJ_BLOCK, blk, 0, "0.weight"), {3, 3, 1, D}, 0.2f, 0.0f, GGML_TYPE_F16);
            g.norm(fmt(TN_MVLM_PROJ_BLOCK, blk, 0, "1.weight"), D);
            g.bias(fmt(TN_MVLM_PROJ_BLOCK, blk, 0, "1.bias"), D);
            g.w(fmt(TN_MVLM_PROJ_BLOCK, blk, 1, "fc1.weight"), D, D / 4);
            g.bias(fmt(TN_MVLM_PROJ_BLOCK, blk, 1, "fc1.bias"), D / 4);
            g.w(fmt(TN_MVLM_PROJ_BLOCK, blk, 1, "fc2.weight"), D / 4, D);
            g.bias(fmt(TN_MVLM_PROJ_BLOCK, blk, 1, "fc2.bias"), D);
            g.w(fmt(TN_MVLM_PROJ_BLOCK, blk, 2, "0.weight"), D, D);
            g.norm(fmt(TN_MVLM_PROJ_BLOCK, blk, 2, "1.weight"), D);
            g.bias(fmt(TN_MVLM_PROJ_BLOCK, blk, 2, "1.bias"), D);
        }
    }});
    f.push_back({"ldpv2", "qwen3", "vision", "img:96x96", [llava_body](G & g) {
        const int E = 32, D = N_TEXT;
        llava_body(g, "ldpv2", 96, 4, E, true);
        g.w(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), E, D);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 0, "bias"), D);
        g.w(fmt(TN_MVLM_PROJ_MLP, 2, "weight"), D, D);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 2, "bias"), D);
        g.t(fmt(TN_MVLM_PROJ_PEG, 0, "weight"), {3, 3, 1, D}, 0.2f, 0.0f, GGML_TYPE_F16);
        g.bias(fmt(TN_MVLM_PROJ_PEG, 0, "bias"), D);
    }});
    f.push_back({"adapter", "qwen3", "vision", "img:32x32", [llava_body](G & g) {
        // glm_edge: no class token (the adapter needs a square patch grid)
        const int E = 32, Ea = 48, Hg = 64, F2 = 96;
        llava_body(g, "adapter", 32, 4, E, false);
        g.t(fmt(TN_GLM_ADAPER_CONV, "weight"), {2, 2, E, Ea}, 0.1f);
        g.bias(fmt(TN_GLM_ADAPER_CONV, "bias"), Ea);
        g.w(fmt(TN_GLM_ADAPTER_LINEAR, "weight"), Ea, Hg);
        g.norm(fmt(TN_GLM_ADAPTER_NORM_1, "weight"), Hg);
        g.bias(fmt(TN_GLM_ADAPTER_NORM_1, "bias"), Hg);
        g.w(fmt(TN_GLM_ADAPTER_D_H_2_4H, "weight"), Hg, F2);
        g.w(fmt(TN_GLM_ADAPTER_GATE, "weight"), Hg, F2);
        g.w(fmt(TN_GLM_ADAPTER_D_4H_2_H, "weight"), F2, N_TEXT);
        g.t(TN_TOK_GLM_BOI, {N_TEXT, 1}, 0.1f);
        g.t(TN_TOK_GLM_EOI, {N_TEXT, 1}, 0.1f);
    }});

    // --- 2D-rope ViTs with a patch merger
    auto pixtral_like = [](G & g, const char * proj, bool img_break) {
        const int E = 32, P = 8, H = 64;
        vision(g, proj, 64, P, !img_break);
        if (img_break) g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        patch_embd(g, P, E, 0, false);
        VitOpts o;
        o.attn_bias = false;
        o.ln_bias = false;
        o.ffn_bias = false;
        o.gated = true;
        vit_layers(g, "v", 2, E, 64, 2, o);
        g.norm(TN_MM_INP_NORM, E);
        g.w(fmt(TN_MM_PATCH_MERGER, "weight"), E * 4, E);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
        if (img_break) g.t(TN_TOK_IMG_BREAK, {N_TEXT}, 0.1f);
    };
    f.push_back({"pixtral", "qwen3", "vision", "img:64x64,96x48", [pixtral_like](G & g) {
        pixtral_like(g, "pixtral", true);
    }});
    f.push_back({"lightonocr", "qwen3", "vision", "img:64x64,120x40", [pixtral_like](G & g) {
        g.u32(KEY_PREPROC_IMAGE_SIZE, 96);
        pixtral_like(g, "lightonocr", false);
    }});
    f.push_back({"internvl", "qwen3", "vision", "img:32x32,70x30", [](G & g) {
        const int E = 32, P = 8, S = 32, H = 64;
        vision(g, "internvl", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_PREPROC_MAX_TILES, 4);
        patch_embd(g, P, E, (S / P) * (S / P) + 1);
        g.t(TN_CLASS_EMBD, {E}, 0.05f);
        VitOpts o;
        o.ls = true;
        vit_layers(g, "v", 2, E, 64, 2, o);
        g.norm(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), 4 * E);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 0, "bias"), 4 * E);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), 4 * E, H);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 1, "bias"), H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MVLM_PROJ_MLP, 3, "bias"), N_TEXT);
    }});
    f.push_back({"nemotron_v2_vl", "qwen3", "vision", "img:32x32,64x40", [](G & g) {
        const int E = 32, P = 8, S = 32, H = 64;
        vision(g, "nemotron_v2_vl", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        patch_embd(g, P, E, (S / P) * (S / P));
        g.t(TN_CLASS_EMBD, {E, 3}, 0.05f); // three registers
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), 4 * E);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), 4 * E, H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), H, N_TEXT);
    }});
    auto merge_proj = [](G & g, int E, int H, bool inp_norm) {
        if (inp_norm) {
            g.norm(TN_MM_INP_NORM, E);
            g.bias(TN_MM_INP_NORM_B, E);
        }
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    };
    f.push_back({"kimivl", "qwen3", "vision", "img:64x64,96x48", [merge_proj](G & g) {
        const int E = 32, P = 8;
        vision(g, "kimivl", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, 64, 2);
        merge_proj(g, E, 64, true);
    }});
    f.push_back({"paddleocr", "qwen3", "vision", "img:64x64,96x48", [merge_proj](G & g) {
        const int E = 64, P = 8;
        vision(g, "paddleocr", 64, P);
        hp(g, "vision", E, 64, 4, 2, N_TEXT);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, 64, 4);
        merge_proj(g, E, 64, true);
    }});
    f.push_back({"phi4", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        const int E = 32, P = 8;
        vision(g, "phi4", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, 64, 2);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), E, 64);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), 64);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});

    // --- Qwen-VL family: two patch convs (temporal pairs), a 2x2 merger
    auto qwen2vl_like = [](G & g, const char * proj, bool rms, int wa_pattern) {
        const int E = 64, P = 8, H = 128;
        vision(g, proj, 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        if (wa_pattern) g.u32(KEY_WIN_ATTN_PATTERN, wa_pattern);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 0.05f);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.ln_bias = !rms;
        o.gated = rms;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    };
    f.push_back({"qwen2vl_merger", "qwen2vl", "vision", "img:64x64,96x48;vid:64x64x3", [qwen2vl_like](G & g) {
        qwen2vl_like(g, "qwen2vl_merger", false, 0);
    }});
    f.push_back({"qwen2.5vl_merger", "qwen2vl", "vision", "img:64x64,128x80", [qwen2vl_like](G & g) {
        qwen2vl_like(g, "qwen2.5vl_merger", true, 2);
    }});
    // one deepstack layer: the text model reads 2 x 256 per token
    auto qwen3vl_ds1_tensors = [](G & g) {
        const int E = 64, P = 8, H = 128;
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        patch_embd(g, P, E, 8 * 8);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.qkv = true;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_DEEPSTACK_NORM, 0, "weight"), 4 * E);
        g.bias(fmt(TN_DEEPSTACK_NORM, 0, "bias"), 4 * E);
        g.w(fmt(TN_DEEPSTACK_FC1, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_DEEPSTACK_FC1, 0, "bias"), H);
        g.w(fmt(TN_DEEPSTACK_FC2, 0, "weight"), H, N_TEXT);
        g.bias(fmt(TN_DEEPSTACK_FC2, 0, "bias"), N_TEXT);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    };
    f.push_back({"qwen3vl_merger", "qwen3vl-ds1", "vision", "img:64x64,96x48", [qwen3vl_ds1_tensors](G & g) {
        vision(g, "qwen3vl_merger", 64, 8);
        qwen3vl_ds1_tensors(g);
    }});

    f.push_back({"exaone4_5", "qwen2vl", "vision", "img:64x64,96x48", [](G & g) {
        // GQA through a fused qkv, two patch convs, a 2x2 merger
        const int E = 64, P = 8, H = 128;
        vision(g, "exaone4_5", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "vision"), 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        g.u32(KEY_WIN_ATTN_PATTERN, 2);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 0.05f);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.qkv = true;
        o.n_head_kv = 2;
        o.ln_bias = false;
        o.gated = true;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"glm4v", "qwen2vl", "vision", "img:64x64,96x48", [](G & g) {
        const int E = 64, P = 8, Em = 64, Hf = 96, Fm = 128;
        vision(g, "glm4v", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        patch_embd(g, P, E, 8 * 8);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        g.norm(fmt(TN_NORM_EMBD, "weight"), E);
        g.bias(fmt(TN_NORM_EMBD, "bias"), E);
        VitOpts o;
        o.ln_bias = false;
        o.gated = true;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.t(fmt(TN_MM_PATCH_MERGER, "weight"), {2, 2, E, Em}, 0.05f);
        g.bias(fmt(TN_MM_PATCH_MERGER, "bias"), Em);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), Em, Hf);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), Hf);
        g.bias(fmt(TN_MM_POST_NORM, "bias"), Hf);
        g.w(fmt(TN_MM_UP, "weight"), Hf, Fm);
        g.w(fmt(TN_MM_GATE, "weight"), Hf, Fm);
        g.w(fmt(TN_MM_DOWN, "weight"), Fm, N_TEXT);
    }});
    f.push_back({"glm5v", "qwen2vl", "vision", "img:64x64,96x48,20x12,40x200", [](G & g) {
        // GLM-5.3-Flash: the glm4v tower without the pos-conv
        // norm, every SwiGLU clamped, and its own ceil-aligned resize.
        // The budgets put 96x48 above the max (the height search), 20x12
        // below the min (the upscale) and 40x200 in between (the pad)
        const int E = 64, P = 8, Em = 64, Hf = 96, Fm = 128;
        vision(g, "glm5v", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        g.f32(KEY_SWIGLU_CLAMP, 0.3f);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 64 * 64);
        patch_embd(g, P, E, 8 * 8);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.ln_bias = false;
        o.gated = true;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.t(fmt(TN_MM_PATCH_MERGER, "weight"), {2, 2, E, Em}, 0.05f);
        g.bias(fmt(TN_MM_PATCH_MERGER, "bias"), Em);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), Em, Hf);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), Hf);
        g.bias(fmt(TN_MM_POST_NORM, "bias"), Hf);
        g.w(fmt(TN_MM_UP, "weight"), Hf, Fm);
        g.w(fmt(TN_MM_GATE, "weight"), Hf, Fm);
        g.w(fmt(TN_MM_DOWN, "weight"), Fm, N_TEXT);
    }});
    f.push_back({"ling3vl", "qwen3vl", "vision", "img:64x64,96x48", [](G & g) {
        // Ling 3.0 VL: Qwen3-VL's tower through build_vit, a
        // norm-only merger over n_embd, then the mm.0/mm.2 MLP
        const int E = 64, P = 8, H = 128;
        vision(g, "ling3vl", 64, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        patch_embd(g, P, E, 8 * 8);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.qkv = true;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(TN_MM_INP_NORM, E);
        g.bias(TN_MM_INP_NORM_B, E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"cogvlm", "qwen3", "vision", "img:32x32,60x40", [](G & g) {
        const int E = 32, P = 8, S = 32, Hc = 64, F = 96;
        vision(g, "cogvlm", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        patch_embd(g, P, E, (S / P) * (S / P) + 1);
        g.t(TN_CLASS_EMBD, {E}, 0.05f);
        // the graph reads a fused qkv; the loader takes q/k/v as optional,
        // so without one it loads and then dereferences a null weight
        VitOpts o;
        o.qkv = true;
        vit_layers(g, "v", 2, E, 64, 2, o);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), E, Hc);
        g.norm(fmt(TN_MM_POST_FC_NORM, "weight"), Hc);
        g.bias(fmt(TN_MM_POST_FC_NORM, "bias"), Hc);
        g.w(fmt(TN_MM_H_TO_4H, "weight"), Hc, F);
        g.w(fmt(TN_MM_GATE, "weight"), Hc, F);
        g.w(fmt(TN_MM_4H_TO_H, "weight"), F, N_TEXT);
        g.t(TN_TOK_BOI, {N_TEXT, 1}, 0.1f);
        g.t(TN_TOK_EOI, {N_TEXT, 1}, 0.1f);
    }});

    f.push_back({"llama4", "qwen3", "vision", "img:32x32,64x64,80x48", [](G & g) {
        // the patch embedding is a matmul over im2col: a 2-d [3 P P, E]
        const int E = 32, P = 8, S = 32, H = 64;
        vision(g, "llama4", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.t(TN_PATCH_EMBD, {3 * P * P, E}, 1.0f / std::sqrt(3.0f * P * P));
        g.t(fmt(TN_POS_EMBD, "v"), {E, (S / P) * (S / P) + 1}, 0.02f);
        g.t(TN_CLASS_EMBD, {E}, 0.05f);
        g.norm(fmt(TN_LN_PRE, "v", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "v", "bias"), E);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        vit_layers(g, "v", 2, E, 64, 2);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), 4 * E, H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 2, "weight"), H, H);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), H, N_TEXT);
    }});
    f.push_back({"kimik25", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        // positions are a 3-d [E, W, H] grid, resized per image
        const int E = 32, P = 8;
        vision(g, "kimik25", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 0);
        g.t(fmt(TN_POS_EMBD, "v"), {E, 8, 8}, 0.02f);
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(TN_MM_INP_NORM, E);
        g.bias(TN_MM_INP_NORM_B, E);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), 4 * E, 64);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), 64);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    // Kimi K3.1 (351025ec5) -- K2.5's ViT RMS-normed, positions
    // resized bilinearly, and patchmergerv2: no pre-norm, a bias-free MLP
    // (erf GELU), then an RMS post-norm
    f.push_back({"kimik31", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        const int E = 32, P = 8;
        vision(g, "kimik31", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 0);
        g.t(fmt(TN_POS_EMBD, "v"), {E, 8, 8}, 0.02f);
        VitOpts o;
        o.ln_bias = false;
        vit_layers(g, "v", 2, E, 64, 2, o);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), 4 * E, 64);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), 64, N_TEXT);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), N_TEXT);
    }});
    // MageVL-Cowork (9f0e5098a) -- an F32 im2col patch embedding,
    // 2x2 block order, M-RoPE pairs over the two halves of rope_freqs
    // (d_head 32: the smallest the 4:6:6 split allows), a 4-patch FFN
    f.push_back({"magevl", "qwen3", "vision", "img:64x64,96x48,48x80", [](G & g) {
        const int E = 64, P = 8, H = 128, NH = 2, DH = E / NH;
        vision(g, "magevl", 64, P, false);
        hp(g, "vision", E, 128, NH, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 1.0f / std::sqrt((float) (P * P * 3)));
        // ggml's theta = pos / rope_freqs: positive factors around 1
        g.t(TN_ROPE_FREQS, {DH}, 0.4f, 1.0f);
        VitOpts o;
        o.qkv = true;
        vit_layers(g, "v", 2, E, 128, NH, o);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"youtuvl", "qwen2vl", "vision", "img:64x64,96x48,40x80", [](G & g) {
        // the patch embedding is linear; layer 1 is full attention, 0 windowed
        const int E = 64, P = 8, H = 128;
        vision(g, "youtuvl", 64, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_ATTN_WINDOW_SIZE, 32);
        g.ai32(KEY_WIN_ATTN_LAYER_INDEXES, {1});
        g.t(TN_PATCH_EMBD, {3 * P * P, E}, 1.0f / std::sqrt(3.0f * P * P));
        g.bias(TN_PATCH_BIAS, E);
        vit_layers(g, "v", 2, E, 128, 4);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        g.norm(TN_MM_INP_NORM, E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"mimovl", "qwen2vl", "vision", "img:64x64,96x48", [](G & g) {
        // one layer of each window mode: full (-1), row (0), column (1)
        const int E = 64, P = 8, H = 128, NH = 4, NKV = 2;
        vision(g, "mimovl", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, NH, 3, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "vision"), NKV);
        g.u32(KEY_ATTN_WINDOW_SIZE, 2);
        g.ai32(KEY_WA_PATTERN_MODE, {-1, 0, 1});
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 0.05f);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        VitOpts o;
        o.qkv = true;
        o.n_head_kv = NKV;
        o.ln_bias = false;
        o.gated = true;
        vit_layers(g, "v", 3, E, 128, NH, o);
        for (int il = 0; il < 3; il++) g.t(fmt(TN_ATTN_SINKS, "v", il), {NH}, 0.5f);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
    }});
    f.push_back({"step3vl", "qwen3", "vision", "img:48x48,600x300", [](G & g) {
        // two stride-2 3x3 downsampling convs after the ViT. The crops are a
        // hardcoded 504 px and the token count floors 504 / (P * 4) where the
        // convs round up, so 504 / P must be a multiple of 4: P = 14
        const int E = 32, P = 14, S = 56, C1 = 48, C2 = 64;
        vision(g, "step3vl", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PREPROC_IMAGE_SIZE, 1008);
        patch_embd(g, P, E, (S / P) * (S / P), false);
        g.norm(fmt(TN_LN_PRE, "v", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "v", "bias"), E);
        vit_layers(g, "v", 2, E, 64, 2);
        g.t(fmt(TN_LLAVA_PROJ, 0, "weight"), {3, 3, E, C1}, 0.05f);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), C1);
        g.t(fmt(TN_LLAVA_PROJ, 1, "weight"), {3, 3, C1, C2}, 0.05f);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), C2);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), C2, N_TEXT);
    }});
    f.push_back({"dots_ocr", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        const int E = 64, P = 8, H = 128;
        vision(g, "dots_ocr", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 0);
        VitOpts o;
        o.ln_bias = false;
        o.gated = true;
        o.attn_bias = false;
        o.ffn_bias = false;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), E);
        g.norm(TN_MM_INP_NORM, E);
        g.bias(TN_MM_INP_NORM_B, E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});

    f.push_back({"hunyuanvl", "hunyuanvl", "vision", "img:64x64,96x48", [](G & g) {
        // positions are resampled on the host from an 8x8 grid. The text
        // model must decode with M-RoPE: otherwise mtmd counts nx = all the
        // tokens, ny = 1, and its own BOI/EOI/newline count asserts
        // (mtmd.cpp:1484)
        const int E = 32, P = 8, C1 = 64, C2 = 96;
        vision(g, "hunyuanvl", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_MM_PRE_NORM, "weight"), E);
        g.t(fmt(TN_LLAVA_PROJ, 0, "weight"), {2, 2, E, C1}, 0.08f);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), C1);
        g.t(fmt(TN_LLAVA_PROJ, 2, "weight"), {1, 1, C1, C2}, 0.1f);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), C2);
        g.t(TN_IMAGE_NEWLINE, {C2}, 0.1f);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), C2, N_TEXT);
        g.bias(fmt(TN_MM_PROJECTOR, "bias"), N_TEXT);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), N_TEXT);
        g.t(TN_MM_IMG_BEGIN, {N_TEXT}, 0.1f);
        g.t(TN_MM_IMG_END, {N_TEXT}, 0.1f);
    }});
    f.push_back({"minimax_m3", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        // 3-axis rope needs d_head >= 3 * axd: d_head 16
        const int E = 64, P = 8, H = 96, P2 = 64, M = 128;
        vision(g, "minimax_m3", 64, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 0.05f);
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 0.05f);
        vit_layers(g, "v", 2, E, 128, 4);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, P2);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), P2);
        g.w(fmt(TN_MM_MERGER_FC1, "weight"), 4 * P2, M);
        g.bias(fmt(TN_MM_MERGER_FC1, "bias"), M);
        g.w(fmt(TN_MM_MERGER_FC2, "weight"), M, N_TEXT);
        g.bias(fmt(TN_MM_MERGER_FC2, "bias"), N_TEXT);
    }});

    f.push_back({"dots3note_v", "qwen3", "vision", "img:64x64,96x48", [](G & g) {
        // dots_ocr's ViT with a MoE ffn on the second layer (top-2 of 4)
        const int E = 64, P = 8, H = 128;
        vision(g, "dots3note_v", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        g.u32(KEY_VISION_N_EXPERT_USED, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 0);
        VitOpts o;
        o.ln_bias = false;
        o.gated = true;
        o.attn_bias = false;
        o.ffn_bias = false;
        o.n_expert = 4;
        o.moe_from = 1;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.norm(fmt(TN_MM_POST_NORM, "weight"), E);
        g.norm(TN_MM_INP_NORM, E);
        g.bias(TN_MM_INP_NORM_B, E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});

    f.push_back({"resampler", "qwen3", "vision", "img:32x32,96x48,40x100", [](G & g) {
        // minicpmv 2.6-style (version 4): a perceiver resampler with 16
        // queries; ViT positions are 70x70 bucket ids, so 4900 rows
        const int E = 32, P = 8, D = N_TEXT;
        vision(g, "resampler", 32, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.i32(KEY_MINICPMV_VERSION, 4);
        g.u32(KEY_MINICPMV_QUERY_NUM, 16);
        patch_embd(g, P, E, 70 * 70);
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        g.t(TN_MINICPMV_POS_EMBD_K, {D, 64}, 0.02f);
        g.t(TN_MINICPMV_QUERY, {D, 16}, 0.1f);
        g.w(TN_MINICPMV_PROJ, D, D);
        g.w(TN_MINICPMV_KV_PROJ, E, D);
        for (const char * n : {"q", "k", "v", "out"}) {
            g.w(fmt(TN_MINICPMV_ATTN, n, "weight"), D, D);
            g.bias(fmt(TN_MINICPMV_ATTN, n, "bias"), D);
        }
        for (const char * n : {"q", "kv", "post"}) {
            g.norm(fmt(TN_MINICPMV_LN, n, "weight"), D);
            g.bias(fmt(TN_MINICPMV_LN, n, "bias"), D);
        }
    }});
    f.push_back({"minicpmv4_6", "qwen3", "vision", "img:64x64,96x48,40x100", [](G & g) {
        // the 4x merge: a windowed-attention ViT merger after layer 0, then
        // the final 2x2 merger
        const int E = 32, P = 8, F2 = 64, H = 128;
        vision(g, "minicpmv4_6", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.ai32(KEY_WIN_ATTN_LAYER_INDEXES, {0});
        patch_embd(g, P, E, 70 * 70);
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_LN_POST, "v", "weight"), E);
        g.bias(fmt(TN_LN_POST, "v", "bias"), E);
        g.norm(fmt(TN_VIT_MERGER_LN1, "weight"), E);
        g.bias(fmt(TN_VIT_MERGER_LN1, "bias"), E);
        for (const char * n : {TN_VIT_MERGER_ATTN_Q, TN_VIT_MERGER_ATTN_K, TN_VIT_MERGER_ATTN_V, TN_VIT_MERGER_ATTN_O}) {
            g.w(fmt(n, "weight"), E, E);
            g.bias(fmt(n, "bias"), E);
        }
        g.norm(fmt(TN_VIT_MERGER_DS_LN, "weight"), 4 * E);
        g.bias(fmt(TN_VIT_MERGER_DS_LN, "bias"), 4 * E);
        g.w(fmt(TN_VIT_MERGER_DS_UP, "weight"), 4 * E, F2);
        g.bias(fmt(TN_VIT_MERGER_DS_UP, "bias"), F2);
        g.w(fmt(TN_VIT_MERGER_DS_DOWN, "weight"), F2, E);
        g.bias(fmt(TN_VIT_MERGER_DS_DOWN, "bias"), E);
        g.norm(TN_MM_INP_NORM, 4 * E);
        g.bias(TN_MM_INP_NORM_B, 4 * E);
        g.w(fmt(TN_MM_UP, "weight"), 4 * E, H);
        g.bias(fmt(TN_MM_UP, "bias"), H);
        g.w(fmt(TN_MM_DOWN, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_DOWN, "bias"), N_TEXT);
    }});

    f.push_back({"yasa2", "qwen3", "vision", "img:128x128,200x90", [](G & g) {
        // a ConvNeXt: one 4x4 patchify, a block at 32x32, a 2x2 downsample to
        // 16x16 and a block there, then an 8x8 average pool: 64 tokens
        const int P = 4, C0 = 16, C1 = 32, H = 128;
        vision(g, "yasa2", 128, P);
        hp(g, "vision", C1, 64, 1, 0, N_TEXT); // no ViT layers
        g.t(TN_PATCH_EMBD, {P, P, 3, C0}, 0.2f);
        g.bias(TN_PATCH_BIAS, C0);
        g.norm(TN_YASA_PATCH_LN_W, C0);
        g.bias(TN_YASA_PATCH_LN_B, C0);
        auto block = [&](int st, int C) {
            // depthwise kernels are F16, as for LDP
            g.t(fmt(TN_YASA_STAGE_BLK, st, 0, "dw", "weight"), {7, 7, 1, C}, 0.1f, 0.0f, GGML_TYPE_F16);
            g.bias(fmt(TN_YASA_STAGE_BLK, st, 0, "dw", "bias"), C);
            g.norm(fmt(TN_YASA_STAGE_BLK, st, 0, "ln", "weight"), C);
            g.bias(fmt(TN_YASA_STAGE_BLK, st, 0, "ln", "bias"), C);
            g.w(fmt(TN_YASA_STAGE_BLK, st, 0, "pw1", "weight"), C, 4 * C);
            g.bias(fmt(TN_YASA_STAGE_BLK, st, 0, "pw1", "bias"), 4 * C);
            g.norm(fmt(TN_YASA_STAGE_BLK, st, 0, "grn", "weight"), 4 * C);
            g.bias(fmt(TN_YASA_STAGE_BLK, st, 0, "grn", "bias"), 4 * C);
            g.w(fmt(TN_YASA_STAGE_BLK, st, 0, "pw2", "weight"), 4 * C, C);
            g.bias(fmt(TN_YASA_STAGE_BLK, st, 0, "pw2", "bias"), C);
        };
        block(0, C0);
        g.norm(fmt(TN_YASA_STAGE_DOWN_LN, 1, "weight"), C0);
        g.bias(fmt(TN_YASA_STAGE_DOWN_LN, 1, "bias"), C0);
        g.t(fmt(TN_YASA_STAGE_DOWN_CONV, 1, "weight"), {2, 2, C0, C1}, 0.1f);
        g.bias(fmt(TN_YASA_STAGE_DOWN_CONV, 1, "bias"), C1);
        block(1, C1);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), C1, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    f.push_back({"muse-glimmer", "qwen2vl", "vision", "img:64x64,96x48", [](G & g) {
        // a 4x4 position grid sets 4x4-patch sparse windows: layer 0 is
        // windowed, the last layer global
        const int E = 32, P = 8, H = 64;
        vision(g, "muse-glimmer", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        patch_embd(g, P, E, 4 * 4);
        vit_layers(g, "v", 2, E, 64, 2);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), 4 * E, H);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), H, H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
    }});

    // --- gemma4: x/y position tables [E, n, 2], 2-axis neox rope, avg pool
    f.push_back({"gemma4v", "qwen3", "vision", "img:64x64,120x80", [](G & g) {
        const int E = 32, P = 8;
        vision(g, "gemma4v", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 1.0f / std::sqrt(3.0f * P * P));
        g.t(fmt(TN_POS_EMBD, "v"), {E, 32, 2}, 0.02f);
        VitOpts o;
        o.attn_bias = false;
        o.ln_bias = false;
        o.ffn_bias = false;
        o.gated = true;
        o.qk_norm = 2;
        vit_layers(g, "v", 2, E, 64, 2, o);
        for (int il = 0; il < 2; il++) {
            g.norm(fmt(TN_ATTN_POST_NORM, "v", il, "weight"), E);
            g.norm(fmt(TN_FFN_POST_NORM, "v", il, "weight"), E);
        }
        g.t(TN_STD_BIAS, {E}, 0.05f);
        g.t(TN_STD_SCALE, {E}, 0.1f, 1.0f);
        g.w(TN_MM_INP_PROJ, E, N_TEXT);
        // Gemma4ClippableLinear: scalar clamps on the projection's input
        // and output, and on one layer's q
        g.t("mm.input_projection.input_max", {1}, 0.0f, 3.0f);
        g.t("mm.input_projection.input_min", {1}, 0.0f, -3.0f);
        g.t("mm.input_projection.output_max", {1}, 0.0f, 2.0f);
        g.t("mm.input_projection.output_min", {1}, 0.0f, -2.0f);
        g.t(fmt(TN_ATTN_Q, "v", 1, "input_max"), {1}, 0.0f, 1.5f);
    }});
    f.push_back({"gemma4uv", "qwen3", "vision", "img:64x64,120x80", [](G & g) {
        // encoder-free: patch size 8 x merge 2 = 16, norms around a matmul
        const int E = 64, P = 8, PP = 16;
        vision(g, "gemma4uv", 64, P);
        hp(g, "vision", E, 64, 2, 0, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.norm(fmt(TN_PATCH_NORM, 1, "weight"), 3 * PP * PP);
        g.bias(fmt(TN_PATCH_NORM, 1, "bias"), 3 * PP * PP);
        g.w(TN_PATCH_EMBD, 3 * PP * PP, E);
        g.bias(TN_PATCH_BIAS, E);
        g.norm(fmt(TN_PATCH_NORM, 2, "weight"), E);
        g.bias(fmt(TN_PATCH_NORM, 2, "bias"), E);
        g.t(fmt(TN_POS_EMBD, "v"), {E, 32, 2}, 0.02f);
        g.norm(fmt(TN_PATCH_NORM, 3, "weight"), E);
        g.bias(fmt(TN_PATCH_NORM, 3, "bias"), E);
        g.w(TN_MM_INP_PROJ, E, N_TEXT);
    }});

    f.push_back({"granite4_vision", "qwen3", "vision", "img:64x64,128x64,100x140", [](G & g) {
        // anyres tiles through a SigLIP tower, then two window Q-Formers
        // (the Q-Former's head size is a hardcoded 64), one spatially
        // gathered and one average-pooled, concatenated to 2 x 128
        const int E = 64, P = 8, F = 128, PD = N_TEXT / 2;
        vision(g, "granite4_vision", 64, P);
        hp(g, "vision", E, F, 2, 2, PD);
        g.ai32(KEY_IMAGE_GRID_PINPOINTS, {64, 64, 64, 128, 128, 64, 128, 128});
        g.ai32(fmt(KEY_FEATURE_LAYERS, "vision"), {0, 1});
        g.ai32(KEY_PROJ_SPATIAL_OFFSETS, {0, -1});
        g.u32(KEY_PROJ_SAMPLE_QUERY_SIDE, 2);
        g.u32(KEY_PROJ_SAMPLE_WINDOW_SIDE, 4);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, F, 2);
        g.t(TN_IMAGE_NEWLINE, {PD}, 0.1f);
        for (int bid = 0; bid < 2; bid++) {
            g.t(fmt(TN_MULTI_PROJ_IMG_POS, bid), {E, 16}, 0.05f);
            g.t(fmt(TN_MULTI_PROJ_QUERY, "v", bid), {E, 4}, 0.5f);
            g.w(fmt(TN_MULTI_PROJ_LINEAR, "v", bid, "weight"), E, PD);
            g.bias(fmt(TN_MULTI_PROJ_LINEAR, "v", bid, "bias"), PD);
            g.norm(fmt(TN_MULTI_PROJ_NORM, "v", bid, "weight"), E);
            g.bias(fmt(TN_MULTI_PROJ_NORM, "v", bid, "bias"), E);
            g.norm(fmt(TN_MULTI_PROJ_POST_NORM, "v", bid, "weight"), E);
            g.bias(fmt(TN_MULTI_PROJ_POST_NORM, "v", bid, "bias"), E);
            auto lin = [&](const char * n, int in, int out) {
                g.w(fmt(n, "v", bid, "weight"), in, out);
                g.bias(fmt(n, "v", bid, "bias"), out);
            };
            auto nrm = [&](const char * n) {
                g.norm(fmt(n, "v", bid, "weight"), E);
                g.bias(fmt(n, "v", bid, "bias"), E);
            };
            lin(TN_QF_SELF_ATTN_Q, E, E);
            lin(TN_QF_SELF_ATTN_K, E, E);
            lin(TN_QF_SELF_ATTN_V, E, E);
            lin(TN_QF_SELF_ATTN_O, E, E);
            nrm(TN_QF_SELF_ATTN_N);
            lin(TN_QF_CROSS_ATTN_Q, E, E);
            lin(TN_QF_CROSS_ATTN_K, E, E);
            lin(TN_QF_CROSS_ATTN_V, E, E);
            lin(TN_QF_CROSS_ATTN_O, E, E);
            nrm(TN_QF_CROSS_ATTN_N);
            lin(TN_QF_FFN_UP, E, F);
            lin(TN_QF_FFN_DOWN, F, E);
            nrm(TN_QF_FFN_NORM);
        }
    }});

    // --- DeepSeek-OCR: a SAM ViT-B at a hardcoded 1024 px / patch 16 (640
    // and 768 px tiles), its neck and two stride-2 convs, then a CLIP or a
    // Qwen2 encoder. The loader reads as many SAM blocks as
    // sam.block_count says (clip.cpp:3360 @620d2225c). Only the 3 the key names are
    // written, so a loader that still reads 12 fails; block 2 is global
    // over 64x64 patches
    auto sam = [](G & g, int E) {
        const int Es = 32, F = 64, Cn = 32, C2 = 48, W = 14;
        g.u32(KEY_SAM_N_BLOCK, 3);
        g.u32(KEY_SAM_N_HEAD, 2);
        g.u32(KEY_SAM_N_EMBD, Es);
        g.u32(KEY_ATTN_WINDOW_SIZE, W);
        g.t(fmt(TN_SAM_PATCH_EMBD, "weight"), {16, 16, 3, Es}, 1.0f / 27.7f);
        g.bias(fmt(TN_SAM_PATCH_EMBD, "bias"), Es);
        g.t(fmt(TN_SAM_POS_EMBD, "weight"), {Es, 64, 64}, 0.02f);
        for (int il = 0; il < 3; il++) {
            const bool global = il % 3 == 2;
            g.w(fmt(TN_SAM_ATTN_QKV, il, "weight"), Es, 3 * Es);
            g.bias(fmt(TN_SAM_ATTN_QKV, il, "bias"), 3 * Es);
            g.w(fmt(TN_SAM_ATTN_OUT, il, "weight"), Es, Es);
            g.bias(fmt(TN_SAM_ATTN_OUT, il, "bias"), Es);
            g.norm(fmt(TN_SAM_PRE_NORM, il, "weight"), Es);
            g.bias(fmt(TN_SAM_PRE_NORM, il, "bias"), Es);
            g.norm(fmt(TN_SAM_POST_NORM, il, "weight"), Es);
            g.bias(fmt(TN_SAM_POST_NORM, il, "bias"), Es);
            g.t(fmt(TN_SAM_ATTN_POS_H, il, "weight"), {Es / 2, global ? 127 : 2 * W - 1}, 0.05f);
            g.t(fmt(TN_SAM_ATTN_POS_W, il, "weight"), {Es / 2, global ? 127 : 2 * W - 1}, 0.05f);
            g.w(fmt(TN_SAM_FFN_UP, il, "weight"), Es, F);
            g.bias(fmt(TN_SAM_FFN_UP, il, "bias"), F);
            g.w(fmt(TN_SAM_FFN_DOWN, il, "weight"), F, Es);
            g.bias(fmt(TN_SAM_FFN_DOWN, il, "bias"), Es);
        }
        g.t(fmt(TN_SAM_NECK, 0, "weight"), {1, 1, Es, Cn}, 0.15f);
        g.norm(fmt(TN_SAM_NECK, 1, "weight"), Cn);
        g.bias(fmt(TN_SAM_NECK, 1, "bias"), Cn);
        g.t(fmt(TN_SAM_NECK, 2, "weight"), {3, 3, Cn, Cn}, 0.05f);
        g.norm(fmt(TN_SAM_NECK, 3, "weight"), Cn);
        g.bias(fmt(TN_SAM_NECK, 3, "bias"), Cn);
        g.t(fmt(TN_SAM_NET, 2, "weight"), {3, 3, Cn, C2}, 0.05f);
        g.t(fmt(TN_SAM_NET, 3, "weight"), {3, 3, C2, E}, 0.04f);
    };
    f.push_back({"deepseekocr", "qwen3", "vision", "img:64x64,1300x700", [sam](G & g) {
        const int E = 64;
        vision(g, "deepseekocr", 1024, 16);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        sam(g, E);
        g.t(fmt(TN_POS_EMBD, "v"), {E, 16 * 16 + 1}, 0.02f);
        g.t(TN_CLASS_EMBD, {E}, 0.05f);
        g.norm(fmt(TN_LN_PRE, "v", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "v", "bias"), E);
        vit_layers(g, "v", 2, E, 128, 4);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), 2 * E, N_TEXT);
        g.bias(fmt(TN_MM_PROJECTOR, "bias"), N_TEXT);
        g.t(TN_IMAGE_NEWLINE, {N_TEXT}, 0.1f);
        g.t(TN_IMAGE_SEPERATOR, {N_TEXT}, 0.1f);
    }});
    f.push_back({"deepseekocr2", "qwen3", "vision", "img:64x64,1300x700", [sam](G & g) {
        // a Qwen2 encoder (GQA, rope, causal-mask input) over SAM features
        // and 256 (global) or 144 (768 px tile) learned queries
        const int E = 64;
        vision(g, "deepseekocr2", 1024, 16);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "vision"), 2);
        sam(g, E);
        VitOpts o;
        o.n_head_kv = 2;
        o.ln_bias = false;
        o.gated = true;
        o.ffn_bias = false;
        vit_layers(g, "v", 2, E, 128, 4, o);
        g.t(fmt(TN_RESMPL_QUERY, 1024, "weight"), {E, 256}, 0.1f);
        g.t(fmt(TN_RESMPL_QUERY, 768, "weight"), {E, 144}, 0.1f);
        g.w(fmt(TN_MM_PROJECTOR, "weight"), E, N_TEXT);
        g.bias(fmt(TN_MM_PROJECTOR, "bias"), N_TEXT);
        g.t(TN_IMAGE_SEPERATOR, {N_TEXT}, 0.1f);
    }});

    f.push_back({"gemma3nv", "qwen3", "vision", "img:64x64,300x200", [](G & g) {
        // MobileNetV5 at 512 px: a stem and four stride-2 stages (edge
        // residual; inverted residual; inverted residual + multi-query
        // attention; inverted residual), stages 2 and 3 fused at 32x32 and
        // pooled to 16x16. The token count is image_size / patch_size, so
        // patch_size is 2 to make it the 256 the graph produces.
        // clip_n_mmproj_embd reads mm.input_projection's ne[0] -- its input
        // width -- so the projection must be square: E = the text width
        const int E = N_TEXT, C0 = 8, C1 = 16, C2 = 24, C3 = 32, Cm = 64, NH = 2, D = 8;
        vision(g, "gemma3nv", 512, 2);
        hp(g, "vision", E, 64, 1, 0, N_TEXT);
        auto dw = [&](const std::string & n, int C) {
            // F16: ggml_conv_2d_dw's im2col is F16 (see LDP)
            g.t(n, {3, 3, 1, C}, 0.2f, 0.0f, GGML_TYPE_F16);
        };
        auto pw = [&](const std::string & n, int in, int out) {
            g.t(n, {1, 1, in, out}, 1.0f / std::sqrt((float) in));
        };
        auto ls = [&](const std::string & n, int C) { g.t(n, {1, 1, C}, 0.1f, 1.0f); };
        g.t(TN_MNV5_STEM_CONV, {3, 3, 3, C0}, 0.2f);
        g.t(TN_MNV5_STEM_BIAS, {1, 1, C0}, 0.02f);
        g.norm(TN_MNV5_STEM_BN, C0);
        // stage 0: edge residual
        g.t(fmt(TN_MNV5_BLK_S0_EXP_W, 0, 0), {3, 3, C0, 2 * C0}, 0.1f);
        g.norm(fmt(TN_MNV5_BLK_S0_BN1_W, 0, 0), 2 * C0);
        pw(fmt(TN_MNV5_BLK_S0_PWL_W, 0, 0), 2 * C0, C1);
        g.norm(fmt(TN_MNV5_BLK_S0_BN2_W, 0, 0), C1);
        // stages 1-3 open with an inverted residual
        auto uir = [&](int st, int blk, int in, int out) {
            dw(fmt(TN_MNV5_BLK_DW_START_W, st, blk), in);
            g.norm(fmt(TN_MNV5_BLK_DW_START_BN, st, blk), in);
            pw(fmt(TN_MNV5_BLK_PW_EXP_W, st, blk), in, 2 * in);
            g.norm(fmt(TN_MNV5_BLK_PW_EXP_BN, st, blk), 2 * in);
            dw(fmt(TN_MNV5_BLK_DW_MID_W, st, blk), 2 * in);
            g.norm(fmt(TN_MNV5_BLK_DW_MID_BN, st, blk), 2 * in);
            pw(fmt(TN_MNV5_BLK_PW_PROJ_W, st, blk), 2 * in, out);
            g.norm(fmt(TN_MNV5_BLK_PW_PROJ_BN, st, blk), out);
            ls(fmt(TN_MNV5_BLK_LAYER_SCALE, st, blk), out);
        };
        uir(1, 0, C1, C2);
        uir(2, 0, C2, C2);
        // stage 2, block 1: multi-query attention with strided k/v
        pw(fmt(TN_MNV5_ATTN_Q_W, 2, 1), C2, NH * D);
        pw(fmt(TN_MNV5_ATTN_K_W, 2, 1), C2, D);
        pw(fmt(TN_MNV5_ATTN_V_W, 2, 1), C2, D);
        pw(fmt(TN_MNV5_ATTN_O_W, 2, 1), NH * D, C2);
        dw(fmt(TN_MNV5_ATTN_K_DW, 2, 1), C2);
        g.norm(fmt(TN_MNV5_ATTN_K_NORM, 2, 1), C2);
        dw(fmt(TN_MNV5_ATTN_V_DW, 2, 1), C2);
        g.norm(fmt(TN_MNV5_ATTN_V_NORM, 2, 1), C2);
        g.norm(fmt(TN_MNV5_ATTN_NORM, 2, 1), C2);
        ls(fmt(TN_MNV5_BLK_LAYER_SCALE, 2, 1), C2);
        uir(3, 0, C2, C3);
        pw(TN_MNV5_MSFA_FFN_EXP_W, C2 + C3, Cm);
        g.norm(TN_MNV5_MSFA_FFN_EXP_BN, Cm);
        pw(TN_MNV5_MSFA_FFN_PROJ_W, Cm, E);
        g.norm(TN_MNV5_MSFA_FFN_PROJ_BN, E);
        g.norm(TN_MNV5_MSFA_NORM, E);
        g.norm(TN_MM_SOFT_EMB_N, E);
        g.w(TN_MM_INP_PROJ, E, N_TEXT);
    }});

    // --- whisper encoder family (models/whisper-enc.cpp)
    auto whisper = [](G & g, const char * proj, int E) {
        audio(g, proj, 32);
        hp(g, "audio", E, 128, 4, 2, N_TEXT);
        g.t(fmt(TN_CONV1D, 1, "weight"), {3, 32, E}, 0.1f);
        g.t(fmt(TN_CONV1D, 1, "bias"), {1, E}, 0.02f);
        g.t(fmt(TN_CONV1D, 2, "weight"), {3, E, E}, 0.05f);
        g.t(fmt(TN_CONV1D, 2, "bias"), {1, E}, 0.02f);
        g.t(fmt(TN_POS_EMBD, "a"), {E, 1500}, 0.02f);
        VitOpts o;
        o.k_bias = false;
        vit_layers(g, "a", 2, E, 128, 4, o);
        g.norm(fmt(TN_LN_POST, "a", "weight"), E);
        g.bias(fmt(TN_LN_POST, "a", "bias"), E);
    };
    f.push_back({"qwen2.5o", "qwen2vl", "vision+audio", "img:64x64,96x48;aud:16000", [whisper, qwen2vl_like](G & g) {
        // the legacy omni type: one file, both encoders; clip resolves it
        // to qwen2.5vl_merger for vision and qwen2a for audio
        qwen2vl_like(g, "qwen2.5o", true, 2);
        g.b(KEY_HAS_AUDIO_ENC, true);
        whisper(g, "qwen2.5o", 32);
        g.w(fmt(TN_MM_AUDIO_FC, "weight"), 32, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_FC, "bias"), N_TEXT);
    }});
    // three stride-2 conv2d over 100-frame chunks: 13 tokens a chunk
    auto qwen3a_tensors = [](G & g) {
        const int E = 64, C = 16, NM = 32, H = 128;
        hp(g, "audio", E, 128, 4, 2, N_TEXT);
        g.t(fmt(TN_CONV2D, 1, "weight"), {3, 3, 1, C}, 0.3f);
        g.bias(fmt(TN_CONV2D, 1, "bias"), C);
        g.t(fmt(TN_CONV2D, 2, "weight"), {3, 3, C, C}, 0.08f);
        g.bias(fmt(TN_CONV2D, 2, "bias"), C);
        g.t(fmt(TN_CONV2D, 3, "weight"), {3, 3, C, C}, 0.08f);
        g.bias(fmt(TN_CONV2D, 3, "bias"), C);
        g.w(fmt(TN_CONV_OUT, "weight"), C * (NM / 8), E);
        g.t(fmt(TN_POS_EMBD, "a"), {E, 13}, 0.02f);
        vit_layers(g, "a", 2, E, 128, 4);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), N_TEXT);
    };
    f.push_back({"qwen3a", "qwen3", "audio", AUD, [qwen3a_tensors](G & g) {
        audio(g, "qwen3a", 32);
        qwen3a_tensors(g);
    }});
    // qwen3-omni: Qwen3-VL's deepstack vision and Qwen3's audio in one file
    // (v1.1.1 f6d944f6d): the vision rows are twice the audio's, and the
    // audio rows are zero-padded to them
    f.push_back({"qwen3-omni", "qwen3vl-ds1", "vision+audio", "img:64x64,96x48;aud:16000,3000", [qwen3vl_ds1_tensors, qwen3a_tensors](G & g) {
        g.b(KEY_HAS_VISION_ENC, true);
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.str(KEY_VISION_PROJ_TYPE, "qwen3vl_merger");
        g.str(KEY_AUDIO_PROJ_TYPE, "qwen3a");
        g.u32(KEY_IMAGE_SIZE, 64);
        g.u32(KEY_PATCH_SIZE, 8);
        g.af32(KEY_IMAGE_MEAN, {0.5f, 0.45f, 0.4f});
        g.af32(KEY_IMAGE_STD, {0.25f, 0.26f, 0.27f});
        g.b(KEY_USE_GELU, true);
        g.u32(KEY_A_NUM_MEL_BINS, 32);
        qwen3vl_ds1_tensors(g);
        qwen3a_tensors(g);
    }});
    f.push_back({"dots3note_a", "qwen3", "audio", AUD, [](G & g) {
        // qwen3a's conv stack over the whole clip, then a rope'd RMS ViT
        const int E = 64, C = 16, NM = 32, H = 128;
        audio(g, "dots3note_a", NM);
        hp(g, "audio", E, 128, 4, 2, N_TEXT);
        g.t(fmt(TN_CONV2D, 1, "weight"), {3, 3, 1, C}, 0.3f);
        g.bias(fmt(TN_CONV2D, 1, "bias"), C);
        g.t(fmt(TN_CONV2D, 2, "weight"), {3, 3, C, C}, 0.08f);
        g.bias(fmt(TN_CONV2D, 2, "bias"), C);
        g.t(fmt(TN_CONV2D, 3, "weight"), {3, 3, C, C}, 0.08f);
        g.bias(fmt(TN_CONV2D, 3, "bias"), C);
        g.w(fmt(TN_CONV_OUT, "weight"), C * (NM / 8), E);
        VitOpts o;
        o.ln_bias = false;
        vit_layers(g, "a", 2, E, 128, 4, o);
        g.norm(fmt(TN_MM_NORM_PRE, "weight"), E);
        g.bias(fmt(TN_MM_NORM_PRE, "bias"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 3, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 3, "bias"), N_TEXT);
    }});
    // Gemma 4 (20c2e9665) streams audio too; 500000 samples cross its 30 s segment
    f.push_back({"gemma4a", "qwen3", "audio", std::string(AUD) + ";strm:0,1,3000,40000,500000", [](G & g) {
        // a conformer: two stride-2 conv2d, then per layer a half-step ffn,
        // chunked attention with a relative-position term, a gated depthwise
        // conv (ssm_conv, kernel 5) and a second half-step ffn
        const int E = 64, NH = 4, DH = 16, F = 128, NM = 32, C0 = 8, C1 = 16, Eo = 96;
        audio(g, "gemma4a", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT);
        g.t(fmt(TN_A_CONV1D, 0, "weight"), {3, 3, 1, C0}, 0.3f);
        g.norm(fmt(TN_A_CONV1D_NORM, 0, "weight"), C0);
        g.t(fmt(TN_A_CONV1D, 1, "weight"), {3, 3, C0, C1}, 0.1f);
        g.norm(fmt(TN_A_CONV1D_NORM, 1, "weight"), C1);
        g.w(fmt(TN_A_INP_PROJ, "weight"), C1 * (NM / 4), E);
        for (int il = 0; il < 2; il++) {
            const char * a = "a";
            g.norm(fmt(TN_FFN_NORM, a, il, "weight"), E);
            g.w(fmt(TN_FFN_UP, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, a, il, "weight"), F, E);
            g.norm(fmt(TN_FFN_POST_NORM, a, il, "weight"), E);
            g.norm(fmt(TN_A_ATTN_PRE_NORM, a, il, "weight"), E);
            g.w(fmt(TN_ATTN_Q, a, il, "weight"), E, E);
            g.w(fmt(TN_ATTN_K, a, il, "weight"), E, E);
            g.w(fmt(TN_ATTN_V, a, il, "weight"), E, E);
            g.w(fmt(TN_ATTN_OUTPUT, a, il, "weight"), E, E);
            g.t(fmt(TN_A_PER_DIM_SCALE, a, il, "weight"), {DH}, 0.2f, 1.0f);
            g.t(fmt(TN_A_PER_DIM_K_SCALE, a, il, "weight"), {DH}, 0.2f, 1.0f);
            g.w(fmt(TN_A_ATTN_K_REL, a, il, "weight"), E, NH * DH);
            g.norm(fmt(TN_ATTN_POST_NORM, a, il, "weight"), E);
            g.norm(fmt(TN_CONV_NORM, a, il, "weight"), E); // loaded as norm_conv
            g.w(fmt(TN_CONV_PW1, a, il, "weight"), E, 2 * E);
            g.t(fmt(TN_CONV_DW, a, il, "weight"), {5, E}, 0.3f);
            g.norm(fmt(TN_NORM_CONV, a, il, "weight"), E); // loaded as conv_norm
            g.w(fmt(TN_CONV_PW2, a, il, "weight"), E, E);
            g.norm(fmt(TN_FFN_NORM_1, a, il, "weight"), E);
            g.w(fmt(TN_FFN_UP_1, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN_1, a, il, "weight"), F, E);
            g.norm(fmt(TN_A_FFN_POST_NORM_1, a, il, "weight"), E);
            g.norm(fmt(TN_LN_2, a, il, "weight"), E);
        }
        g.w(fmt(TN_A_OUT_PROJ, "weight"), E, Eo);
        g.bias(fmt(TN_A_OUT_PROJ, "bias"), Eo);
        g.norm(fmt(TN_A_MM_SOFT_EMB_N, "weight"), Eo);
        g.w(fmt(TN_A_MM_INP_PROJ, "weight"), Eo, N_TEXT);
        g.t("a.blk.0.attn_q.input_max", {1}, 0.0f, 2.0f);
        g.t("a.blk.0.attn_q.input_min", {1}, 0.0f, -2.0f);
    }});
    f.push_back({"lfm2a", "qwen3", "audio", AUD, [](G & g) {
        // FastConformer: a conv2d + two depthwise-separable stride-2 stages,
        // then rel-pos attention (a hardcoded 512-wide sinusoid), a gated
        // depthwise conv (kernel 9) and two half-step ffns
        const int E = 64, NH = 4, DH = 16, F = 128, NM = 32, C = 16, H = 128;
        audio(g, "lfm2a", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.t(fmt(TN_CONV1D, 0, "weight"), {3, 3, 1, C}, 0.3f);
        g.t(fmt(TN_CONV1D, 0, "bias"), {1, 1, C}, 0.02f);
        for (int i : {2, 5}) {
            g.t(fmt(TN_CONV1D, i, "weight"), {3, 3, 1, C}, 0.3f);
            g.t(fmt(TN_CONV1D, i, "bias"), {1, 1, C}, 0.02f);
        }
        for (int i : {3, 6}) {
            g.t(fmt(TN_CONV1D, i, "weight"), {1, 1, C, C}, 0.25f);
            g.t(fmt(TN_CONV1D, i, "bias"), {1, 1, C}, 0.02f);
        }
        g.w(fmt(TN_PRE_ENCODE_OUT, "weight"), C * (NM / 8), E);
        g.bias(fmt(TN_PRE_ENCODE_OUT, "bias"), E);
        // only its width is read: clip_n_mmproj_embd is position_embd->ne[0]
        // and ne[1] must cover n_frames / 2, warmup included (3000 frames)
        g.t(fmt(TN_POS_EMBD, "a"), {N_TEXT, 1500}, 0.02f);
        VitOpts o;
        vit_layers(g, "a", 2, E, F, NH, o);
        for (int il = 0; il < 2; il++) {
            const char * a = "a";
            g.norm(fmt(TN_FFN_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM, a, il, "bias"), E);
            g.norm(fmt(TN_FFN_NORM_1, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM_1, a, il, "bias"), E);
            g.w(fmt(TN_FFN_UP_1, a, il, "weight"), E, F);
            g.bias(fmt(TN_FFN_UP_1, a, il, "bias"), F);
            g.w(fmt(TN_FFN_DOWN_1, a, il, "weight"), F, E);
            g.bias(fmt(TN_FFN_DOWN_1, a, il, "bias"), E);
            g.t(fmt(TN_POS_BIAS_U, a, il), {DH, NH}, 0.05f);
            g.t(fmt(TN_POS_BIAS_V, a, il), {DH, NH}, 0.05f);
            g.norm(fmt(TN_NORM_CONV, a, il, "weight"), E);
            g.bias(fmt(TN_NORM_CONV, a, il, "bias"), E);
            g.w(fmt(TN_LINEAR_POS, a, il, "weight"), 512, E);
            g.norm(fmt(TN_CONV_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_CONV_NORM, a, il, "bias"), E);
            g.t(fmt(TN_CONV_DW, a, il, "weight"), {9, E}, 0.2f);
            g.bias(fmt(TN_CONV_DW, a, il, "bias"), E);
            g.w(fmt(TN_CONV_PW1, a, il, "weight"), E, 2 * E);
            g.bias(fmt(TN_CONV_PW1, a, il, "bias"), 2 * E);
            g.w(fmt(TN_CONV_PW2, a, il, "weight"), E, E);
            g.bias(fmt(TN_CONV_PW2, a, il, "bias"), E);
        }
        g.norm(fmt(TN_MM_AUDIO_MLP, 0, "weight"), E);
        g.bias(fmt(TN_MM_AUDIO_MLP, 0, "bias"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 3, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 3, "bias"), N_TEXT);
    }});
    // Was expect-fail through v1.0.0: the global-attention relative shift
    // viewed past its source and upstream aborted in warmup. v1.1.0 merges the
    // rel-pos views (e6d624b9a, "mtmd : merge Parakeet rel-pos views to avoid
    // OOB"), so it loads and encodes like any audio type.
    f.push_back({"parakeet", "qwen3", "audio", AUD, [](G & g) {
        // NeMo FastConformer: mel filters and window ship as tensors, the
        // depthwise conv kernel is 9, batch norm is unfolded (mean / var)
        const int E = 64, NH = 4, DH = 16, F = 128, NM = 32, C = 16, H = 128, K = 9;
        audio(g, "parakeet", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.u32(KEY_AUDIO_SUBSMPL_FACTOR, 8);
        g.u32(KEY_A_CONV_KERNEL_SIZE, K);
        g.t(TN_MEL_FILTERS, {257, NM}, 0.01f, 0.01f);
        g.t(TN_WINDOW, {400}, 0.5f, 0.5f);
        g.t(fmt(TN_CONV1D, 0, "weight"), {3, 3, 1, C}, 0.3f);
        for (int i : {2, 5}) g.t(fmt(TN_CONV1D, i, "weight"), {3, 3, 1, C}, 0.3f);
        for (int i : {3, 6}) g.t(fmt(TN_CONV1D, i, "weight"), {1, 1, C, C}, 0.25f);
        for (int i : {0, 2, 3, 5, 6}) g.t(fmt(TN_CONV1D, i, "bias"), {1, 1, C}, 0.02f);
        g.w(fmt(TN_PRE_ENCODE_OUT, "weight"), C * (NM / 8), E);
        g.bias(fmt(TN_PRE_ENCODE_OUT, "bias"), E);
        VitOpts o;
        o.attn_bias = false;
        o.ffn_bias = false;
        vit_layers(g, "a", 2, E, F, NH, o);
        for (int il = 0; il < 2; il++) {
            const char * a = "a";
            g.w(fmt(TN_LINEAR_POS, a, il, "weight"), E, E);
            g.t(fmt(TN_POS_BIAS_U, a, il), {DH, NH}, 0.05f);
            g.t(fmt(TN_POS_BIAS_V, a, il), {DH, NH}, 0.05f);
            g.w(fmt(TN_CONV_PW1, a, il, "weight"), E, 2 * E);
            g.t(fmt(TN_CONV_DW, a, il, "weight"), {K, E}, 0.2f);
            g.norm(fmt(TN_CONV_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_CONV_NORM, a, il, "bias"), E);
            g.t(fmt(TN_CONV_NORM_MEAN, a, il), {E}, 0.05f);
            g.t(fmt(TN_CONV_NORM_VAR, a, il), {E}, 0.2f, 1.0f);
            g.w(fmt(TN_CONV_PW2, a, il, "weight"), E, E);
            g.norm(fmt(TN_FFN_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM, a, il, "bias"), E);
            g.norm(fmt(TN_FFN_NORM_1, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM_1, a, il, "bias"), E);
            g.w(fmt(TN_FFN_UP_1, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN_1, a, il, "weight"), F, E);
            g.norm(fmt(TN_NORM_CONV, a, il, "weight"), E);
            g.bias(fmt(TN_NORM_CONV, a, il, "bias"), E);
        }
        g.norm(fmt(TN_MM_NORM_PRE, "weight"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), H, N_TEXT);
        // loaded and required, never read by the graph
        g.w(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), E, H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), H, H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), H, N_TEXT);
    }});
    f.push_back({"mimo_audio", "qwen3", "audio", AUD, [](G & g) {
        // whisper-style convs, a rope'd encoder (full / windowed / full) with
        // layer 2's output added back, a stride-2 downsample, a 2-level RVQ
        // whose code embeddings feed a 1-layer local transformer over
        // groups of 2
        const int E = 64, NH = 4, F = 128, NM = 32, H = 128, GS = 2;
        audio(g, "mimo_audio", NM);
        hp(g, "audio", E, F, NH, 3, N_TEXT);
        g.u32(KEY_A_RVQ_NUM_QUANTIZERS, 2);
        g.ai32(KEY_A_RVQ_CODEBOOK_SIZE, {16, 8});
        g.u32(KEY_A_ATTN_WINDOW_SIZE, 8);
        g.ai32(KEY_A_WA_PATTERN_MODE, {-1, 0, -1});
        g.u32(KEY_A_LOCAL_BLOCK_COUNT, 1);
        g.u32(KEY_A_LOCAL_GROUP_SIZE, GS);
        g.t(fmt(TN_CONV1D, 1, "weight"), {3, NM, E}, 0.1f);
        g.t(fmt(TN_CONV1D, 1, "bias"), {1, E}, 0.02f);
        g.t(fmt(TN_CONV1D, 2, "weight"), {3, E, E}, 0.05f);
        g.t(fmt(TN_CONV1D, 2, "bias"), {1, E}, 0.02f);
        vit_layers(g, "a", 3, E, F, NH);
        g.norm(fmt(TN_LN_POST, "a", "weight"), E);
        g.bias(fmt(TN_LN_POST, "a", "bias"), E);
        g.t(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {2, E, E}, 0.1f);
        g.norm(fmt(TN_A_DOWNSAMPLE_NORM, "weight"), E);
        g.bias(fmt(TN_A_DOWNSAMPLE_NORM, "bias"), E);
        g.t(fmt(TN_A_RVQ_CODEBOOK, "weight"), {E, 16, 2}, 1.0f);
        g.t(fmt(TN_MM_A_CODE_EMBD, "weight"), {E, 16, 2}, 0.1f);
        g.w(fmt(TN_MM_A_LOCAL_ATTN_Q, 0, "weight"), E, E);
        g.bias(fmt(TN_MM_A_LOCAL_ATTN_Q, 0, "bias"), E);
        g.w(fmt(TN_MM_A_LOCAL_ATTN_K, 0, "weight"), E, E);
        g.bias(fmt(TN_MM_A_LOCAL_ATTN_K, 0, "bias"), E);
        g.w(fmt(TN_MM_A_LOCAL_ATTN_V, 0, "weight"), E, E);
        g.bias(fmt(TN_MM_A_LOCAL_ATTN_V, 0, "bias"), E);
        g.w(fmt(TN_MM_A_LOCAL_ATTN_OUT, 0, "weight"), E, E);
        g.w(fmt(TN_MM_A_LOCAL_FFN_GATE, 0, "weight"), E, F);
        g.w(fmt(TN_MM_A_LOCAL_FFN_UP, 0, "weight"), E, F);
        g.w(fmt(TN_MM_A_LOCAL_FFN_DOWN, 0, "weight"), F, E);
        g.norm(fmt(TN_MM_A_LOCAL_LN1, 0, "weight"), E);
        g.norm(fmt(TN_MM_A_LOCAL_LN2, 0, "weight"), E);
        g.norm(fmt(TN_MM_A_LOCAL_NORM, "weight"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E * GS, H);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), H, N_TEXT);
    }});
    f.push_back({"granite_speech", "qwen3", "audio", AUD, [](G & g) {
        // a block-chunked conformer with Shaw relative positions, a CTC
        // side-branch at the middle layer, layer 1's output concatenated to
        // the last, then a windowed Q-Former (window 4, 2 queries)
        const int E = 64, NH = 4, DH = 16, F = 128, NM = 32, K = 9, M = 16, V = 32, CI = 2 * E;
        audio(g, "granite_speech", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.u32(KEY_A_CHUNK_SIZE, 8);
        g.u32(KEY_A_CONV_KERNEL_SIZE, K);
        g.u32(KEY_A_MAX_POS_EMB, M);
        g.u32(KEY_A_PROJ_WINDOW_SIZE, 4);
        g.u32(KEY_A_PROJ_DOWNSAMPLE_RATE, 2);
        g.u32(KEY_A_PROJ_HEAD_COUNT, 2);
        g.ai32(fmt(KEY_FEATURE_LAYERS, "audio"), {1});
        g.w(fmt(TN_INP_PROJ, "weight"), NM, E);
        g.bias(fmt(TN_INP_PROJ, "bias"), E);
        g.w(fmt(TN_CTC_OUT, "weight"), E, V);
        g.bias(fmt(TN_CTC_OUT, "bias"), V);
        g.w(fmt(TN_CTC_OUT_MID, "weight"), V, E);
        g.bias(fmt(TN_CTC_OUT_MID, "bias"), E);
        VitOpts o;
        o.attn_bias = false;
        vit_layers(g, "a", 2, E, F, NH, o);
        for (int il = 0; il < 2; il++) {
            const char * a = "a";
            g.bias(fmt(TN_ATTN_OUTPUT, a, il, "bias"), E);
            g.t(fmt(TN_ATTN_REL_POS_EMB, a, il), {DH, 2 * M + 1}, 0.1f);
            g.norm(fmt(TN_FFN_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM, a, il, "bias"), E);
            g.norm(fmt(TN_FFN_NORM_1, a, il, "weight"), E);
            g.bias(fmt(TN_FFN_NORM_1, a, il, "bias"), E);
            g.w(fmt(TN_FFN_UP_1, a, il, "weight"), E, F);
            g.bias(fmt(TN_FFN_UP_1, a, il, "bias"), F);
            g.w(fmt(TN_FFN_DOWN_1, a, il, "weight"), F, E);
            g.bias(fmt(TN_FFN_DOWN_1, a, il, "bias"), E);
            g.norm(fmt(TN_NORM_CONV, a, il, "weight"), E);
            g.bias(fmt(TN_NORM_CONV, a, il, "bias"), E);
            g.norm(fmt(TN_CONV_NORM, a, il, "weight"), E);
            g.bias(fmt(TN_CONV_NORM, a, il, "bias"), E);
            g.t(fmt(TN_CONV_DW, a, il, "weight"), {K, E}, 0.2f);
            g.w(fmt(TN_CONV_PW1, a, il, "weight"), E, 2 * E);
            g.bias(fmt(TN_CONV_PW1, a, il, "bias"), 2 * E);
            g.w(fmt(TN_CONV_PW2, a, il, "weight"), E, E);
            g.bias(fmt(TN_CONV_PW2, a, il, "bias"), E);
        }
        g.t(fmt(TN_QF_PROJ_QUERY, "a"), {E, 2}, 0.5f);
        g.norm(fmt(TN_QF_PROJ_NORM, "a", "weight"), E);
        g.bias(fmt(TN_QF_PROJ_NORM, "a", "bias"), E);
        g.w(fmt(TN_QF_PROJ_LINEAR, "a", "weight"), E, N_TEXT);
        g.bias(fmt(TN_QF_PROJ_LINEAR, "a", "bias"), N_TEXT);
        for (int il = 0; il < 2; il++) {
            auto lin = [&](const char * n, int in, int out) {
                g.w(fmt(n, "a", il, "weight"), in, out);
                g.bias(fmt(n, "a", il, "bias"), out);
            };
            auto nrm = [&](const char * n) {
                g.norm(fmt(n, "a", il, "weight"), E);
                g.bias(fmt(n, "a", il, "bias"), E);
            };
            lin(TN_QF_SELF_ATTN_Q, E, E);
            lin(TN_QF_SELF_ATTN_K, E, E);
            lin(TN_QF_SELF_ATTN_V, E, E);
            lin(TN_QF_SELF_ATTN_O, E, E);
            nrm(TN_QF_SELF_ATTN_N);
            lin(TN_QF_CROSS_ATTN_Q, E, E);
            lin(TN_QF_CROSS_ATTN_K, CI, E);
            lin(TN_QF_CROSS_ATTN_V, CI, E);
            lin(TN_QF_CROSS_ATTN_O, E, E);
            nrm(TN_QF_CROSS_ATTN_N);
            lin(TN_QF_FFN_UP, E, F);
            lin(TN_QF_FFN_DOWN, F, E);
            nrm(TN_QF_FFN_NORM);
        }
    }});
    f.push_back({"gemma3na", "qwen3", "expect-fail", AUD, [](G & g) {
        // declared in clip-impl.h and nowhere else: no load_hparams arm, no
        // load_tensors arm, no graph. load_hparams' shared default throws
        // "unknown vision projector type gemma3na" -- "vision" though this
        // is an audio encoder -- and mtmd_init_from_file returns null
        audio(g, "gemma3na", 32);
        hp(g, "audio", 64, 128, 4, 0, N_TEXT);
    }});
    f.push_back({"gemma4ua", "qwen3", "audio", AUD, [](G & g) {
        // encoder-free: 640-sample frames, an RMS norm and one matmul
        audio(g, "gemma4ua", 640);
        hp(g, "audio", 640, 64, 1, 0, N_TEXT);
        g.w(fmt(TN_A_MM_INP_PROJ, "weight"), 640, N_TEXT);
    }});
    f.push_back({"ultravox", "qwen3", "audio", AUD, [whisper](G & g) {
        const int E = 32, s = 4;
        whisper(g, "ultravox", E);
        g.u32(KEY_A_PROJ_STACK_FACTOR, s);
        g.norm(fmt(TN_MM_NORM_PRE, "weight"), s * E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), s * E, 2 * 64);
        g.norm(fmt(TN_MM_NORM_MID, "weight"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), 64, N_TEXT);
    }});
    f.push_back({"qwen2a", "qwen3", "audio", AUD, [whisper](G & g) {
        const int E = 32;
        whisper(g, "qwen2a", E);
        g.w(fmt(TN_MM_AUDIO_FC, "weight"), E, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_FC, "bias"), N_TEXT);
    }});
    f.push_back({"voxtral", "qwen3", "audio", AUD, [whisper](G & g) {
        // stack factor 2, not 4: with avgpool the graph stacks 750 frames
        // and rounds up, where clip_n_output_tokens rounds down (187 vs 188
        // at factor 4) -- an upstream inconsistency, avoided here
        const int E = 32, s = 2;
        whisper(g, "voxtral", E);
        g.u32(KEY_A_PROJ_STACK_FACTOR, s);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), s * E, 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), 64, N_TEXT);
    }});
    f.push_back({"musicflamingo", "qwen3", "audio", AUD, [whisper](G & g) {
        const int E = 32;
        whisper(g, "musicflamingo", E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, 64);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), N_TEXT);
    }});
    f.push_back({"meralion", "qwen3", "audio", AUD, [whisper](G & g) {
        const int E = 32, s = 4;
        whisper(g, "meralion", E);
        g.u32(KEY_A_PROJ_STACK_FACTOR, s);
        g.norm(fmt(TN_MM_NORM_PRE, "weight"), s * E);
        g.bias(fmt(TN_MM_NORM_PRE, "bias"), s * E);
        g.w(fmt(TN_MM_AUDIO_MLP, 0, "weight"), s * E, 64);
        g.bias(fmt(TN_MM_AUDIO_MLP, 0, "bias"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), 64, 64);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), 64, 64);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 3, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 3, "bias"), N_TEXT);
    }});
    f.push_back({"glma", "qwen3", "audio", AUD, [whisper](G & g) {
        const int E = 32, s = 4;
        whisper(g, "glma", E);
        g.u32(KEY_A_PROJ_STACK_FACTOR, s);
        g.norm(fmt(TN_MM_NORM_PRE, "weight"), E);
        g.bias(fmt(TN_MM_NORM_PRE, "bias"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), s * E, 64);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), 64);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), 64, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), N_TEXT);
        g.t(TN_TOK_BOI, {N_TEXT, 1}, 0.1f);
        g.t(TN_TOK_EOI, {N_TEXT, 1}, 0.1f);
    }});

    // --- TTS: qwen3-tts (speaker encoder + code predictor / code2wav)
    // `shared`: the talker and the code predictor share a hidden size, so
    // the predictor has no proj_in (load_tensors reads it as optional)
    auto qwen3tts = [](G & g, bool shared) {
        // speaker encoder (audio modality, models/qwen3tts-spkenc.cpp)
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "qwen3tts_spkenc");
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "qwen3tts_gen");
        const int n_mel = 32, C = 32, Cs = C / 8, Cse = 16, Cm = 48, Ca = 16;
        g.u32(KEY_A_NUM_MEL_BINS, n_mel);
        hp(g, "audio", C, 64, 2, 3, N_TEXT);
        g.t(fmt(TN_CONV1D, 0, "weight"), {5, n_mel, C}, 0.1f);
        g.bias(fmt(TN_CONV1D, 0, "bias"), C);
        for (int il = 0; il < 3; il++) {
            const int bid = il + 1;
            g.t(fmt(TN_CONV_PW1, "a", bid, "weight"), {1, C, C}, 0.15f);
            g.bias(fmt(TN_CONV_PW1, "a", bid, "bias"), C);
            g.t(fmt(TN_CONV_PW2, "a", bid, "weight"), {1, C, C}, 0.15f);
            g.bias(fmt(TN_CONV_PW2, "a", bid, "bias"), C);
            g.t(fmt(TN_A_SE_CONV1, bid, "weight"), {1, C, Cse}, 0.15f);
            g.bias(fmt(TN_A_SE_CONV1, bid, "bias"), Cse);
            g.t(fmt(TN_A_SE_CONV2, bid, "weight"), {1, Cse, C}, 0.15f);
            g.bias(fmt(TN_A_SE_CONV2, bid, "bias"), C);
            for (int x = 0; x < 7; x++) {
                g.t(fmt(TN_A_CONV_RES2, bid, x, "weight"), {3, Cs, Cs}, 0.2f);
                g.bias(fmt(TN_A_CONV_RES2, bid, x, "bias"), Cs);
            }
        }
        g.t(fmt(TN_CONV_OUT, "weight"), {1, 3 * C, Cm}, 0.1f);
        g.bias(fmt(TN_CONV_OUT, "bias"), Cm);
        g.t(fmt(TN_A_ASP_TDNN, "weight"), {1, 3 * Cm, Ca}, 0.1f);
        g.bias(fmt(TN_A_ASP_TDNN, "bias"), Ca);
        g.t(fmt(TN_A_ASP_ATTN, "weight"), {1, Ca, Cm}, 0.1f);
        g.bias(fmt(TN_A_ASP_ATTN, "bias"), Cm);
        g.t(fmt(TN_MM_AUDIO_FC, "weight"), {1, 2 * Cm, N_TEXT}, 0.1f);
        g.bias(fmt(TN_MM_AUDIO_FC, "bias"), N_TEXT);

        // code predictor (gen modality, prefix "a.gen.code", models/qwen3tts-gen.cpp)
        const int E = shared ? N_TEXT : 64, H = 2, Hkv = 1, dh = 32, F = 128, V0 = 3968, Vh = 64, NA = 15;
        hp(g, "gen.audio", E, F, H, 2, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), Hkv);
        for (int il = 0; il < 2; il++) {
            const char * p = "a.gen.code";
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), E, H * dh);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), E, Hkv * dh);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), E, Hkv * dh);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), H * dh, E);
            g.norm(fmt(TN_ATTN_Q_NORM, p, il, "weight"), dh);
            g.norm(fmt(TN_ATTN_K_NORM, p, il, "weight"), dh);
            g.norm(fmt(TN_LN_1, p, il, "weight"), E);
            g.norm(fmt(TN_LN_2, p, il, "weight"), E);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), E, F);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, E);
        }
        if (!shared) {
            g.w(fmt(TN_A_GEN_CODE_PROJ_IN, "weight"), N_TEXT, E);
            g.bias(fmt(TN_A_GEN_CODE_PROJ_IN, "bias"), E);
        }
        g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {N_TEXT, Vh, NA}, 0.05f);
        g.t(fmt(TN_A_GEN_CODE_HEAD, "weight"), {E, Vh, NA}, 0.3f);
        g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, V0}, 0.05f);
        g.norm(fmt(TN_A_GEN_CODE_NORM, "weight"), E);

        // code2wav: the dimensions the loader hardcodes are layer and head
        // counts (8 layers, 16 heads, 2 upsample blocks, 4 DAC blocks of 3
        // residual units); every width comes from the tensors. The head width
        // is 4 F32 values, 16 bytes: since v1.1.1 ggml_flash_attn_ext asserts
        // that Q's row strides are multiples of 16 (ggml.c:5535 @1579b0254)
        const int Dc = 16, Hq = 32, C1 = 32, Ht = 32, dht = 4, Ft = 64;
        g.w(fmt(TN_A_GEN_WAV_QUANT_FIRST_IN, "weight"), Hq, Dc);
        g.w(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), Dc, Hq);
        g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {Dc, V0}, 0.5f);
        g.w(fmt(TN_A_GEN_WAV_QUANT_REST_IN, "weight"), Hq, Dc);
        g.w(fmt(TN_A_GEN_WAV_QUANT_REST_OUT, "weight"), Dc, Hq);
        g.t(fmt(TN_A_GEN_WAV_QUANT_REST_CB, "weight"), {Dc, Vh, NA}, 0.5f);
        g.t(fmt(TN_A_GEN_WAV_PRE_CONV, "weight"), {3, Hq, C1}, 0.1f);
        g.bias(fmt(TN_A_GEN_WAV_PRE_CONV, "bias"), C1);
        g.w(fmt(TN_A_GEN_WAV_TFM_IN_PROJ, "weight"), C1, Ht);
        g.bias(fmt(TN_A_GEN_WAV_TFM_IN_PROJ, "bias"), Ht);
        for (int il = 0; il < 8; il++) {
            const char * p = "a.gen.wav.tfm";
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), Ht, 16 * dht);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), Ht, 16 * dht);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), Ht, 16 * dht);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), 16 * dht, Ht);
            g.norm(fmt(TN_LN_1, p, il, "weight"), Ht);
            g.norm(fmt(TN_LN_2, p, il, "weight"), Ht);
            g.t(fmt(TN_LS_1, p, il, "weight"), {Ht}, 0.05f, 0.1f);
            g.t(fmt(TN_LS_2, p, il, "weight"), {Ht}, 0.05f, 0.1f);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), Ht, Ft);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), Ht, Ft);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Ft, Ht);
        }
        g.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), Ht);
        g.w(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "weight"), Ht, C1);
        g.bias(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "bias"), C1);
        for (int il = 0; il < 2; il++) {
            g.t(fmt(TN_A_GEN_WAV_UP_CONV, il, "weight"), {2, C1, C1}, 0.15f);
            g.bias(fmt(TN_A_GEN_WAV_UP_CONV, il, "bias"), C1);
            g.t(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, C1}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"), C1);
            g.norm(fmt(TN_A_GEN_WAV_UP_NORM, il, "weight"), C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_NORM, il, "bias"), C1);
            g.w(fmt(TN_A_GEN_WAV_UP_PW1, il, "weight"), C1, 4 * C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW1, il, "bias"), 4 * C1);
            g.w(fmt(TN_A_GEN_WAV_UP_PW2, il, "weight"), 4 * C1, C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW2, il, "bias"), C1);
            g.t(fmt(TN_A_GEN_WAV_UP_GAMMA, il), {C1}, 0.05f, 0.1f);
        }
        const int Cd[5] = { 32, 32, 16, 16, 8 };
        g.t(fmt(TN_A_GEN_WAV_DAC_ENTRY, "weight"), {7, C1, Cd[0]}, 0.1f);
        g.bias(fmt(TN_A_GEN_WAV_DAC_ENTRY, "bias"), Cd[0]);
        for (int il = 0; il < 4; il++) {
            const int IC = Cd[il], OC = Cd[il + 1];
            g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "alpha"), {IC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "beta"), {IC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_CONV, il, "weight"), {4, OC, IC}, 0.15f); // kernel 4 = 2 x stride 2
            g.bias(fmt(TN_A_GEN_WAV_DAC_CONV, il, "bias"), OC);
            for (int ir = 0; ir < 3; ir++) {
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "beta"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "weight"), {7, OC, OC}, 0.1f);
                g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "bias"), OC);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "beta"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "weight"), {1, OC, OC}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "bias"), OC);
            }
        }
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "alpha"), {Cd[4]}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "beta"), {Cd[4]}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "weight"), {7, Cd[4], 1}, 0.2f);
        g.bias(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "bias"), 1);
    };
    f.push_back({"qwen3tts", "qwen3tts", "tts-qwen3", "tts:3", [qwen3tts](G & g) { qwen3tts(g, false); }});

    // --- TTS: drama-3 (5851a8e50) (codebook tower / Fish DAC codec,
    // models/drama3-gen.cpp). What the host code fixes is kept: 10
    // codebooks (the helper's n_cb), so 9 heads and one shared layer before
    // them; a 4096-row tower vocabulary (code0 of a frame is any of the
    // helper's 4096 semantic tokens, and is bounded by embd's ne1); the
    // tower's codebook rows as wide as the backbone (they are added to the
    // backbone's embedding); 64-wide heads, as the tower's RoPE rotates
    // 64 dims. The codec's layer and head counts are hardcoded as qwen3-tts's
    // are; it has no quantizer projections, pre_conv or tfm projections, so
    // its width is the codebooks'. The 4096-row tables are F16, to keep the
    // file small.
    f.push_back({"drama3_gen", "qwen35moe-drama3", "tts-drama3", "tts:3", [](G & g) {
        const ggml_type H16 = GGML_TYPE_F16;
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "drama3_gen");
        const int NCB = 10, NHEAD = NCB - 1, NL = NHEAD + 1, V = 4096, Vh = 64;
        const int D = 64, NH = 2, NKV = 1, DH = 64, F = 128;
        hp(g, "gen.audio", D, F, NH, NL, N_TEXT, 1e-5f);
        g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), NKV);
        for (int il = 0; il < NL; il++) {
            const char * p = "a.gen.code";
            const int x_in = il == 0 ? N_TEXT : D; // layer 0 mixes in the backbone's hidden state
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), D, NH * DH);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), D, NKV * DH);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), D, NKV * DH);
            g.w(fmt(TN_ATTN_GATE, p, il, "weight"), D, NH * DH);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), NH * DH, D);
            g.norm(fmt(TN_ATTN_Q_NORM, p, il, "weight"), DH);
            g.norm(fmt(TN_ATTN_K_NORM, p, il, "weight"), DH);
            g.norm(fmt(TN_LN_1, p, il, "weight"), D);
            g.norm(fmt(TN_LN_2, p, il, "weight"), D);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), D, F);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), D, F);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, D);
            g.norm(fmt(TN_A_GEN_CODE_ENORM, il, "weight"), N_TEXT);
            g.norm(fmt(TN_A_GEN_CODE_HNORM, il, "weight"), x_in);
            g.w(fmt(TN_A_GEN_CODE_EH_PROJ, il, "weight"), N_TEXT + x_in, D);
            // the shared layer and the first head layer embed the main code, the others the previous head's
            g.t(fmt(TN_A_GEN_CODE_BLK_EMBD, il, "weight"), {N_TEXT, il <= NL - NHEAD ? V : Vh}, 0.05f, 0.0f, H16);
            g.norm(fmt(TN_A_GEN_CODE_BLK_OUT_NORM, il, "weight"), D);
        }
        g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {N_TEXT, V, NCB}, 0.05f, 0.0f, H16);
        g.t(fmt(TN_A_GEN_CODE_HEAD, "weight"), {D, Vh, NHEAD}, 0.3f);
        g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, V}, 0.05f, 0.0f, H16);

        // codec: codebook rows straight into the transformer (8 layers, 16 heads
        // of 4 F32 values: fish_dac_codec says why)
        const int C1 = 32, dht = 4, Ft = 64, Vr = 48;
        g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {C1, V}, 0.5f);
        g.t(fmt(TN_A_GEN_WAV_QUANT_REST_CB, "weight"), {C1, Vr, NCB - 1}, 0.5f);
        for (int il = 0; il < 8; il++) {
            const char * p = "a.gen.wav.tfm";
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), C1, 16 * dht);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), C1, 16 * dht);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), C1, 16 * dht);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), 16 * dht, C1);
            g.norm(fmt(TN_LN_1, p, il, "weight"), C1);
            g.norm(fmt(TN_LN_2, p, il, "weight"), C1);
            g.t(fmt(TN_LS_1, p, il, "weight"), {C1}, 0.05f, 0.1f);
            g.t(fmt(TN_LS_2, p, il, "weight"), {C1}, 0.05f, 0.1f);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), C1, Ft);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), C1, Ft);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Ft, C1);
        }
        g.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), C1);
        for (int il = 0; il < 2; il++) {
            g.t(fmt(TN_A_GEN_WAV_UP_CONV, il, "weight"), {2, C1, C1}, 0.15f);
            g.bias(fmt(TN_A_GEN_WAV_UP_CONV, il, "bias"), C1);
            g.t(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {7, 1, C1}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"), C1);
            g.norm(fmt(TN_A_GEN_WAV_UP_NORM, il, "weight"), C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_NORM, il, "bias"), C1);
            g.w(fmt(TN_A_GEN_WAV_UP_PW1, il, "weight"), C1, 4 * C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW1, il, "bias"), 4 * C1);
            g.w(fmt(TN_A_GEN_WAV_UP_PW2, il, "weight"), 4 * C1, C1);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW2, il, "bias"), C1);
            g.t(fmt(TN_A_GEN_WAV_UP_GAMMA, il), {C1}, 0.05f, 0.1f);
        }
        const int Cd[5] = { 32, 32, 16, 16, 8 };
        g.t(fmt(TN_A_GEN_WAV_DAC_ENTRY, "weight"), {7, C1, Cd[0]}, 0.1f);
        g.bias(fmt(TN_A_GEN_WAV_DAC_ENTRY, "bias"), Cd[0]);
        for (int il = 0; il < 4; il++) {
            const int IC = Cd[il], OC = Cd[il + 1];
            g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "alpha"), {IC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_SNAKE, il, "beta"), {IC}, 0.1f, 1.0f);
            g.t(fmt(TN_A_GEN_WAV_DAC_CONV, il, "weight"), {4, OC, IC}, 0.15f); // kernel 4 = 2 x stride 2
            g.bias(fmt(TN_A_GEN_WAV_DAC_CONV, il, "bias"), OC);
            for (int ir = 0; ir < 3; ir++) {
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT1, il, ir, "beta"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "weight"), {7, OC, OC}, 0.1f);
                g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV1, il, ir, "bias"), OC);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "alpha"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_ACT2, il, ir, "beta"), {OC}, 0.1f, 1.0f);
                g.t(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "weight"), {1, OC, OC}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_DAC_RES_CONV2, il, ir, "bias"), OC);
            }
        }
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "alpha"), {Cd[4]}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_SNAKE, "beta"), {Cd[4]}, 0.1f, 1.0f);
        g.t(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "weight"), {7, Cd[4], 1}, 0.2f);
        g.bias(fmt(TN_A_GEN_WAV_DAC_POST_CONV, "bias"), 1);
    }});

    // a.gen.vae.* (models/snake-vae.cpp): conv_in, one up block per
    // stride (ConvTranspose1d, k = 2 * stride, three dilated residual units),
    // post snake, conv_out; `C` are the widths, `n_in` the latent channels
    auto snake_vae = [](G & g, int n_in, const std::vector<int> & strides, const std::vector<int> & C, int n_out) {
        const char * p = "a.gen.vae";
        g.t(fmt("%s.conv_in.weight", p), {7, n_in, C[0]}, 0.1f);
        g.bias(fmt("%s.conv_in.bias", p), C[0]);
        for (size_t b = 0; b < strides.size(); b++) {
            const int IC = C[b], OC = C[b + 1], st = strides[b];
            g.t(fmt("%s.blk.%d.snake.alpha", p, (int) b), {IC}, 0.1f, 1.0f);
            g.t(fmt("%s.blk.%d.snake.beta", p, (int) b), {IC}, 0.1f, 1.0f);
            g.t(fmt("%s.blk.%d.up.weight", p, (int) b), {2 * st, OC, IC}, 0.15f);
            g.bias(fmt("%s.blk.%d.up.bias", p, (int) b), OC);
            for (int r = 0; r < 3; r++) {
                g.t(fmt("%s.blk.%d.res.%d.snake1.alpha", p, (int) b, r), {OC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.res.%d.snake1.beta", p, (int) b, r), {OC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.res.%d.conv1.weight", p, (int) b, r), {7, OC, OC}, 0.1f);
                g.bias(fmt("%s.blk.%d.res.%d.conv1.bias", p, (int) b, r), OC);
                g.t(fmt("%s.blk.%d.res.%d.snake2.alpha", p, (int) b, r), {OC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.res.%d.snake2.beta", p, (int) b, r), {OC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.res.%d.conv2.weight", p, (int) b, r), {1, OC, OC}, 0.2f);
                g.bias(fmt("%s.blk.%d.res.%d.conv2.bias", p, (int) b, r), OC);
            }
        }
        g.t(fmt("%s.post_snake.alpha", p), {C.back()}, 0.1f, 1.0f);
        g.t(fmt("%s.post_snake.beta", p), {C.back()}, 0.1f, 1.0f);
        g.t(fmt("%s.conv_out.weight", p), {7, C.back(), n_out}, 0.2f);
        g.bias(fmt("%s.conv_out.bias", p), n_out);
    };

    // --- v1.1.0: YuE2 (92192d31e) (models/yue2-gen.cpp, mtmd_gen_flow_yue2):
    // the NAR is a qwen3 model under a.gen.nar. with libllama's names, loaded
    // by libllama and fed the backbone's keys/values, so its layout is the
    // text fixture's (2 layers, 4 heads of 64, one KV head, ff 384); 64
    // latent channels, a 1920x stereo VAE (strides 2, 4, 4, 6, 10: even, so
    // each block gives exactly T * stride samples). The time embedder is read
    // on the host, F32.
    f.push_back({"yue2_gen", "qwen3-yue2", "tts-yue2", "tts:3", [snake_vae](G & g) {
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "yue2_gen");
        const int L = 64, FF = 384, NL = 2;
        hp(g, "gen.audio", N_TEXT, FF, 4, NL, N_TEXT, 1e-5f);
        g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), 1);
        g.w("a.gen.nar.inp.weight", L, N_TEXT);
        g.bias("a.gen.nar.inp.bias", N_TEXT);
        g.w("a.gen.nar.out.weight", N_TEXT, L);
        g.bias("a.gen.nar.out.bias", L);
        g.t("a.gen.nar.time.0.weight", {256, N_TEXT}, 0.05f);
        g.bias("a.gen.nar.time.0.bias", N_TEXT);
        g.t("a.gen.nar.time.2.weight", {N_TEXT, N_TEXT}, 0.05f);
        g.bias("a.gen.nar.time.2.bias", N_TEXT);
        for (int il = 0; il < NL; il++) {
            const std::string b = fmt("a.gen.nar.blk.%d.", il);
            g.norm(b + "attn_norm.weight", N_TEXT);
            g.w(b + "attn_q.weight", N_TEXT, 256);
            g.w(b + "attn_k.weight", N_TEXT, 64);
            g.w(b + "attn_v.weight", N_TEXT, 64);
            g.w(b + "attn_output.weight", 256, N_TEXT);
            g.norm(b + "attn_q_norm.weight", 64);
            g.norm(b + "attn_k_norm.weight", 64);
            g.norm(b + "ffn_norm.weight", N_TEXT);
            g.w(b + "ffn_gate.weight", N_TEXT, FF);
            g.w(b + "ffn_up.weight", N_TEXT, FF);
            g.w(b + "ffn_down.weight", FF, N_TEXT);
        }
        g.norm("a.gen.nar.output_norm.weight", N_TEXT);
        snake_vae(g, L, { 2, 4, 4, 6, 10 }, { 16, 16, 8, 8, 4, 4 }, 2);
    }});

    // --- v1.1.0: MiniMax Music 3 (d1599fca) (models/music3-gen.cpp,
    // mtmd_gen_code_music3 / mtmd_gen_wav_music3): the depth decoder is the
    // generic a.gen.code.* stack at the backbone's width (3 residual
    // codebooks of 64 rows, the out_embd table spans the 16384 semantic
    // codes, F16); a 128-wide DiT of 2 layers, a 32-wide condition, and a
    // 512x mono VAE (strides 2, 4, 8, 8) run once per channel half.
    f.push_back({"minimax_music3_gen", "qwen3-music3", "tts-music3", "tts:3", [snake_vae](G & g) {
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "minimax_music3_gen");
        const int D = N_TEXT, F = 512, NH = 4, NL = 2, NCB = 3, V = 64, NSEM = 16384;
        hp(g, "gen.audio", D, F, NH, NL, N_TEXT, 1e-6f);
        const char * p = "a.gen.code";
        for (int il = 0; il < NL; il++) {
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), D, D);
            g.norm(fmt(TN_LN_1, p, il, "weight"), D);
            g.norm(fmt(TN_LN_2, p, il, "weight"), D);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), D, F);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), D, F);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, D);
        }
        g.norm(fmt(TN_LN_POST, p, "weight"), D);
        g.t(fmt(TN_POS_EMBD, p), {D, NCB + 1}, 0.05f);
        g.w(fmt(TN_A_GEN_CODE_PROJ_IN, "weight"), D, D);
        g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {D, V, NCB}, 0.05f);
        g.t(fmt(TN_A_GEN_CODE_HEAD, "weight"), {D, V, NCB}, 0.3f);
        g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {D, NSEM}, 0.05f, 0.0f, GGML_TYPE_F16);

        const int NC = 32, ND = 128, NF = 16, NT = 64, LAT = 128;
        g.t("a.gen.cond.layer_w", {NCB + 1}, 0.2f, 0.25f);
        g.t("a.gen.cond.proj.weight", {3, D, NC}, 0.05f);
        g.bias("a.gen.cond.proj.bias", NC);
        g.t("a.gen.flow.time_freq", {NF}, 3.0f);
        g.w("a.gen.flow.time_in.weight", 2 * NF, NT);
        g.bias("a.gen.flow.time_in.bias", NT);
        g.w("a.gen.flow.time_out.weight", NT, ND);
        g.bias("a.gen.flow.time_out.bias", ND);
        g.w("a.gen.flow.pre.weight", 2 * LAT + NC, 2 * LAT + NC);
        g.w("a.gen.flow.proj_in.weight", 2 * LAT + NC, ND);
        g.w("a.gen.flow.proj_out.weight", ND, LAT);
        g.w("a.gen.flow.post.weight", LAT, LAT);
        const char * q = "a.gen.flow";
        for (int il = 0; il < 2; il++) {
            g.norm(fmt(TN_LN_1, q, il, "weight"), ND);
            g.bias(fmt(TN_LN_1, q, il, "bias"), ND);
            g.w(fmt(TN_ATTN_Q, q, il, "weight"), ND, ND);
            g.w(fmt(TN_ATTN_K, q, il, "weight"), ND, ND);
            g.w(fmt(TN_ATTN_V, q, il, "weight"), ND, ND);
            g.w(fmt(TN_ATTN_OUTPUT, q, il, "weight"), ND, ND);
            g.norm(fmt(TN_LN_2, q, il, "weight"), ND);
            g.bias(fmt(TN_LN_2, q, il, "bias"), ND);
            g.w(fmt(TN_FFN_UP, q, il, "weight"), ND, 2 * ND);
            g.bias(fmt(TN_FFN_UP, q, il, "bias"), 2 * ND);
            g.w(fmt(TN_FFN_GATE, q, il, "weight"), ND, 2 * ND);
            g.bias(fmt(TN_FFN_GATE, q, il, "bias"), 2 * ND);
            g.w(fmt(TN_FFN_DOWN, q, il, "weight"), 2 * ND, ND);
            g.bias(fmt(TN_FFN_DOWN, q, il, "bias"), ND);
        }
        snake_vae(g, LAT / 2, { 2, 4, 8, 8 }, { 16, 16, 8, 8, 4 }, 1);
    }});

    // --- TTS: zonos3 (models/zonos3-gen.cpp): 10 codebooks of 4098 logits
    // (4096 codes, EOA, pad) from the backbone's width, the tables F16;
    // the ZAC codec as zonos3_codec writes it. No speaker encoder: the
    // check runs without a speaker reference.
    f.push_back({"zonos3_gen", "qwen3-zonos3", "tts-zonos3", "tts:16", [](G & g) { zonos3_gen_tensors(g); }});

    // --- TTS: Fish Audio S2 (models/fish-s2-gen.cpp): drama-3's tokens
    // and Fish DAC codec, a fast AR as wide as the backbone (its row 0 is
    // the backbone's hidden state) instead of the codebook tower: 2 layers,
    // no qk norm, 10 codebooks, a 4096-row input embedding shared by all
    // (code 0 is a semantic token), 48-entry residual heads. No speaker
    // encoder: the check runs without a speaker reference.
    f.push_back({"fish_s2_gen", "qwen35moe-drama3", "tts-fish-s2", "tts:3", [](G & g) { fish_s2_gen_tensors(g); }});

    // --- TTS: zonos3 with its speaker encoder (zonos3_spkenc_tensors):
    // the check clones the speaker clip
    f.push_back({"zonos3_spkenc", "qwen3-zonos3", "tts-zonos3", "tts:16", [](G & g) {
        zonos3_spkenc_tensors(g);
        zonos3_gen_tensors(g);
    }});

    // --- TTS: Fish S2 with its speaker encoder (fish_s2_spkenc_tensors):
    // the check clones the speaker clip
    f.push_back({"fish_s2_spkenc", "qwen35moe-drama3", "tts-fish-s2", "tts:3", [](G & g) {
        fish_s2_spkenc_tensors(g);
        fish_s2_gen_tensors(g);
    }});


    // --- TTS: pocket-tts (mimi speaker encoder + flow decoder / mimi decoder)
    f.push_back({"pockettts", "pockettts", "tts-pocket", "tts:3", [](G & g) {
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "pockettts_spkenc");
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "pockettts_gen");
        g.u32(KEY_A_NUM_MEL_BINS, 1);
        // speaker path: SEANet encoder (strides 4, 5, 6), a transformer, downsample 16
        const int D = 32, Ft = 64;
        hp(g, "audio", D, Ft, 2, 1, N_TEXT);
        {
            const int ch[4] = { 8, 16, 32, 64 };
            const int ratios[3] = { 4, 5, 6 };
            g.t(fmt(TN_A_SEANET_CONV_IN, "weight"), {7, 1, ch[0]}, 0.3f);
            g.bias(fmt(TN_A_SEANET_CONV_IN, "bias"), ch[0]);
            for (int i = 0; i < 3; i++) {
                const int C = ch[i];
                g.t(fmt(TN_A_SEANET_RES_CONV1, i, "weight"), {3, C, C / 2}, 0.2f);
                g.bias(fmt(TN_A_SEANET_RES_CONV1, i, "bias"), C / 2);
                g.t(fmt(TN_A_SEANET_RES_CONV2, i, "weight"), {1, C / 2, C}, 0.2f);
                g.bias(fmt(TN_A_SEANET_RES_CONV2, i, "bias"), C);
                g.t(fmt(TN_A_SEANET_SCALE_CONV, i, "weight"), {2 * ratios[i], C, ch[i + 1]}, 0.1f);
                g.bias(fmt(TN_A_SEANET_SCALE_CONV, i, "bias"), ch[i + 1]);
            }
            g.t(fmt(TN_A_SEANET_CONV_OUT, "weight"), {3, ch[3], D}, 0.1f);
            g.bias(fmt(TN_A_SEANET_CONV_OUT, "bias"), D);
        }
        VitOpts o;
        o.attn_bias = false;
        o.ffn_bias = false;
        o.ls = true;
        vit_layers(g, "a", 1, D, Ft, 2, o);
        g.t(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {32, D, D}, 0.05f);
        g.w(fmt(TN_A_SPEAKER_PROJ, "weight"), D, N_TEXT);

        // gen path (prefix "gen.audio"): flow net, then the mimi decoder
        const int L = 16, Cf = 32, nf = 8;
        hp(g, "gen.audio", D, Ft, 2, 1, N_TEXT);
        g.w(fmt(TN_A_GEN_FLOW_INPUT_PROJ, "weight"), L, Cf);
        g.bias(fmt(TN_A_GEN_FLOW_INPUT_PROJ, "bias"), Cf);
        g.w(fmt(TN_A_GEN_FLOW_COND_EMBD, "weight"), N_TEXT, Cf);
        g.bias(fmt(TN_A_GEN_FLOW_COND_EMBD, "bias"), Cf);
        g.w(fmt(TN_A_GEN_FLOW_FINAL_ADA, "weight"), Cf, 2 * Cf);
        g.bias(fmt(TN_A_GEN_FLOW_FINAL_ADA, "bias"), 2 * Cf);
        g.w(fmt(TN_A_GEN_FLOW_FINAL_PROJ, "weight"), Cf, L);
        g.bias(fmt(TN_A_GEN_FLOW_FINAL_PROJ, "bias"), L);
        for (int i = 0; i < 2; i++) {
            g.t(fmt(TN_A_GEN_FLOW_TIME_FREQS, i), {nf}, 0.5f, 0.5f);
            g.w(fmt(TN_A_GEN_FLOW_TIME_UP, i, "weight"), 2 * nf, Cf);
            g.bias(fmt(TN_A_GEN_FLOW_TIME_UP, i, "bias"), Cf);
            g.w(fmt(TN_A_GEN_FLOW_TIME_DOWN, i, "weight"), Cf, Cf);
            g.bias(fmt(TN_A_GEN_FLOW_TIME_DOWN, i, "bias"), Cf);
            g.norm(fmt(TN_A_GEN_FLOW_TIME_NORM, i), Cf);
        }
        for (int il = 0; il < 2; il++) {
            g.norm(fmt(TN_A_GEN_FLOW_BLK_NORM, il, "weight"), Cf);
            g.bias(fmt(TN_A_GEN_FLOW_BLK_NORM, il, "bias"), Cf);
            g.w(fmt(TN_A_GEN_FLOW_BLK_UP, il, "weight"), Cf, Cf);
            g.bias(fmt(TN_A_GEN_FLOW_BLK_UP, il, "bias"), Cf);
            g.w(fmt(TN_A_GEN_FLOW_BLK_DOWN, il, "weight"), Cf, Cf);
            g.bias(fmt(TN_A_GEN_FLOW_BLK_DOWN, il, "bias"), Cf);
            g.w(fmt(TN_A_GEN_FLOW_BLK_ADA, il, "weight"), Cf, 3 * Cf);
            g.bias(fmt(TN_A_GEN_FLOW_BLK_ADA, il, "bias"), 3 * Cf);
        }
        g.w(fmt(TN_A_GEN_OUT_EOS, "weight"), N_TEXT, 1);
        g.bias(fmt(TN_A_GEN_OUT_EOS, "bias"), 1);
        g.w(fmt(TN_A_GEN_INPUT_LINEAR, "weight"), L, N_TEXT);
        g.t(TN_A_GEN_EMB_MEAN, {L}, 0.1f);
        g.t(TN_A_GEN_EMB_STD, {L}, 0.1f, 1.0f);
        g.w(fmt(TN_A_GEN_WAV_QUANT_OUT, "weight"), L, D);
        g.t(fmt(TN_A_GEN_WAV_UPSAMPLE, "weight"), {32, 1, D}, 0.1f);
        {
            // decoder: strides 6, 5, 4 (the encoder's, reversed)
            const int ch[4] = { 64, 32, 16, 8 };
            const int strides[3] = { 6, 5, 4 };
            g.t(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "weight"), {7, D, ch[0]}, 0.1f);
            g.bias(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "bias"), ch[0]);
            for (int i = 0; i < 3; i++) {
                const int IC = ch[i], OC = ch[i + 1];
                g.t(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "weight"), {2 * strides[i], OC, IC}, 0.1f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "bias"), OC);
                g.t(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1, i, "weight"), {3, OC, OC / 2}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1, i, "bias"), OC / 2);
                g.t(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2, i, "weight"), {1, OC / 2, OC}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2, i, "bias"), OC);
            }
            g.t(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "weight"), {3, ch[3], 1}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "bias"), 1);
        }
        for (int il = 0; il < 1; il++) {
            const char * p = "a.gen.wav.tfm";
            g.norm(fmt(TN_LN_1, p, il, "weight"), D);
            g.bias(fmt(TN_LN_1, p, il, "bias"), D);
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), D, D);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), D, D);
            g.t(fmt(TN_LS_1, p, il, "weight"), {D}, 0.05f, 0.1f);
            g.norm(fmt(TN_LN_2, p, il, "weight"), D);
            g.bias(fmt(TN_LN_2, p, il, "bias"), D);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), D, Ft);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Ft, D);
            g.t(fmt(TN_LS_2, p, il, "weight"), {D}, 0.05f, 0.1f);
        }
        // predefined voices, rows of the backbone width; a capital
        // sorts first in the voice map, and the lookup ignores case
        g.t("voice.alba", {N_TEXT, 4}, 0.5f);
        g.t("voice.Bob", {N_TEXT, 2}, 0.5f);
    }});

    (void) IMG;
    // --- last, so every earlier fixture keeps its seed
    // deepseek4v: an RMS-norm SwiGLU ViT with 2D M-RoPE, a 3x3 unfold
    // aligner, and the four sentinel embeddings get_rows lays out. The
    // sizes cover the min-pixel upscale (16x16), padding to the merge
    // (100x60), the extreme-aspect stretch (400x40) and the resize solver
    // (480x480, whose 20x20 aligner grid is over the 384-token cap).
    f.push_back({"deepseek4v", "qwen3", "vision", "img:64x64,100x60,16x16,400x40,480x480", [](G & g) {
        const int E = 32, P = 8, M = 3, H = 64;
        vision(g, "deepseek4v", 64, P, false);
        g.b(KEY_USE_SILU, true);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, M);
        g.u32(KEY_IMAGE_MIN_PIXELS, P * P * M * M * 4);
        patch_embd(g, P, E, 0, false);
        VitOpts o;
        o.ln_bias = false;
        o.gated = true;
        o.attn_bias = false;
        o.ffn_bias = false;
        vit_layers(g, "v", 2, E, 64, 2, o);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), E * M * M, H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
        g.t(TN_IMAGE_NEWLINE, {N_TEXT}, 0.1f);
        g.t(TN_TOK_IMG_START, {N_TEXT}, 0.1f);
        g.t(TN_TOK_IMG_END, {N_TEXT}, 0.1f);
        g.t(TN_TOK_IMG_PAD, {N_TEXT}, 0.1f);
    }});
    f.push_back({"qwen3tts_shared", "qwen3tts", "tts-qwen3", "tts:3", [qwen3tts](G & g) { qwen3tts(g, true); }});

    // --- the loader range checks (clip.cpp:1450, 1507 @620d2225c): a
    // good fixture with one key edited out of range must fail to load, each
    // with its own message
    auto variant = [&f](const std::string & base, const std::string & name, std::function<void(G &)> edit) {
        for (const Fixture & x : f) {
            if (x.type != base) continue;
            auto build = x.build;
            f.push_back({name, x.text, "expect-fail", x.inputs, [build, edit](G & g) { build(g); edit(g); }});
            return;
        }
        GGML_ABORT("no fixture %s", base.c_str());
    };
    // n_layer is 2: a feature layer of 2 is in range, 3 is not
    variant("granite4_vision", "granite4_vision-feature-oob", [](G & g) {
        g.ai32(fmt(KEY_FEATURE_LAYERS, "vision"), {0, 3});
    });
    // the merger insertion layer must lie in [0, n_layer)
    variant("minicpmv4_6", "minicpmv4_6-insert-oob", [](G & g) { g.ai32(KEY_WIN_ATTN_LAYER_INDEXES, {2}); });
    variant("minicpmv4_6", "minicpmv4_6-insert-neg", [](G & g) { g.ai32(KEY_WIN_ATTN_LAYER_INDEXES, {-1}); });

    // --- the five projector types of `8642541b2`, last
    // so every earlier fixture keeps its seed. Three are an older type's
    // fixture with the projector renamed and what the new arm adds.
    auto build_of = [&f](const std::string & base) -> std::function<void(G &)> {
        for (const Fixture & x : f) {
            if (x.type == base) return x.build;
        }
        GGML_ABORT("no fixture %s", base.c_str());
    };
    // d1omni_v: LFM2's tiles and thumbnail without separators, the exact
    // gelu in the projector, the refined image stretched (PAD_NONE), and the
    // resize algorithm read from the GGUF. 600x300 is past should_tile's
    // threshold, so it tiles.
    f.push_back({"d1omni_v", "qwen3", "vision", "img:64x64,200x120,600x300", [lfm2 = build_of("lfm2")](G & g) {
        lfm2(g);
        g.str(KEY_PROJ_TYPE, "d1omni_v");
        g.str(KEY_IMAGE_RESIZE_ALGO, "lanczos");
    }});
    // d1omni_a: LFM2-A's conformer with a residual norm/down/up block after
    // the projector, no position embeddings (the encoder's assert allows
    // none now), and audio cut to 30 s and padded to 0.5 s
    f.push_back({"d1omni_a", "qwen3", "audio", "aud:16000,40000,3000,500000", [lfm2a = build_of("lfm2a")](G & g) {
        const int H2 = 96;
        g.drop.insert(fmt(TN_POS_EMBD, "a"));
        lfm2a(g);
        g.str(KEY_PROJ_TYPE, "d1omni_a");
        g.norm(fmt(TN_MM_AUDIO_MLP, 4, "weight"), N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 4, "bias"), N_TEXT);
        g.w(fmt(TN_MM_AUDIO_MLP, 5, "weight"), N_TEXT, H2);
        g.bias(fmt(TN_MM_AUDIO_MLP, 5, "bias"), H2);
        g.w(fmt(TN_MM_AUDIO_MLP, 6, "weight"), H2, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 6, "bias"), N_TEXT);
    }});
    // nemotron_omni: Nemotron v2 VL's register-token ViT at dynamic size
    // (bilinear-resized positions), the exact gelu, and a 6-channel patch
    // kernel over two stacked frames for video: three frames make a pair and
    // a lone frame padded inside the graph
    f.push_back({"nemotron_omni", "qwen3", "vision", "img:32x32,64x40,40x96;vid:32x32x3", [](G & g) {
        const int E = 32, P = 8, S = 32, H = 64, M = 2;
        vision(g, "nemotron_omni", S, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, M);
        g.u32(KEY_IMAGE_MIN_PIXELS, 4 * P * P * M * M);
        g.u32(KEY_IMAGE_MAX_PIXELS, 48 * P * P * M * M);
        patch_embd(g, P, E, (S / P) * (S / P));
        g.t(TN_PATCH_EMBD_1, {P, P, 6, E}, 1.0f / std::sqrt((float) (P * P * 6)));
        g.t(TN_CLASS_EMBD, {E, 3}, 0.05f); // three registers
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_MVLM_PROJ_MLP, 0, "weight"), 4 * E);
        g.w(fmt(TN_MVLM_PROJ_MLP, 1, "weight"), 4 * E, H);
        g.w(fmt(TN_MVLM_PROJ_MLP, 3, "weight"), H, N_TEXT);
    }});
    // minicpmv4_7: MiniCPM-V 4.6's encoder, the overview and slices in one
    // canvas chunk with v.tok_embd_sep's separators appended after each
    // tile, max_slice_nums from the GGUF, decoded with M-RoPE so the canvas
    // positions are read
    f.push_back({"minicpmv4_7", "qwen3vl", "vision", "img:64x64,160x96,48x200,40x40,200x160", [m46 = build_of("minicpmv4_6")](G & g) {
        m46(g);
        g.str(KEY_PROJ_TYPE, "minicpmv4_7");
        g.u32(KEY_MAX_SLICE_NUMS, 4);
        g.t(TN_TOK_EMBD_SEP, {N_TEXT, 4}, 0.1f);
    }});
    // cohere2v: a SigLIP ViT on square tiles, the grid with the least
    // upscale, tiles then a thumbnail, and a SwiGLU projector (swapped
    // halves). Its text model holds the three image tokens.
    f.push_back({"cohere2v", "qwen3-c2v", "vision", "img:32x32,100x60,20x70,90x30", [](G & g) {
        const int E = 64, P = 8, S = 32, H = 128;
        vision(g, "cohere2v", S, P);
        hp(g, "vision", E, 128, 4, 2, N_TEXT);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
        g.u32(KEY_PREPROC_MAX_TILES, 6);
        patch_embd(g, P, E, (S / P) * (S / P));
        vit_layers(g, "v", 2, E, 128, 4);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), E * 4, 2 * H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), 2 * H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    // pplx-decider: a Qwen-VL mmproj may carry its own pixel limits, which
    // the loader reads unless custom token limits are set; these sit far
    // inside set_limit_image_tokens' defaults, so every size resizes
    f.push_back({"qwen2.5vl-pixels", "qwen2vl", "vision", "img:64x64,128x80,200x40", [q25 = build_of("qwen2.5vl_merger")](G & g) {
        q25(g);
        g.u32(KEY_IMAGE_MIN_PIXELS, 16 * 16 * 16);
        g.u32(KEY_IMAGE_MAX_PIXELS, 16 * 16 * 40);
    }});
    // the new load errors: a resize algorithm the loader does not know, a
    // tile count out of [1, 256], and a 4.7 without its separators
    variant("d1omni_v", "d1omni_v-bad-algo", [](G & g) { g.str(KEY_IMAGE_RESIZE_ALGO, "nearest"); });
    variant("cohere2v", "cohere2v-tiles-zero", [](G & g) { g.u32(KEY_PREPROC_MAX_TILES, 0); });
    variant("cohere2v", "cohere2v-tiles-257", [](G & g) { g.u32(KEY_PREPROC_MAX_TILES, 257); });
    f.push_back({"minicpmv4_7-no-sep", "qwen3vl", "expect-fail", "img:64x64", [m47 = build_of("minicpmv4_7")](G & g) {
        g.drop.insert(TN_TOK_EMBD_SEP);
        m47(g);
    }});

    // minicpm_ocr_1_0: MiniCPM-V 4.6's encoder, its own slice alignment
    f.push_back({"minicpm_ocr_1_0", "qwen3", "vision", "img:64x64,96x48,40x100,200x160", [m46 = build_of("minicpmv4_6")](G & g) {
        m46(g);
        g.str(KEY_PROJ_TYPE, "minicpm_ocr_1_0");
    }});
    // deepseek41v: deepseek4v's encoder and aligner, a plain reading-order
    // block, no IMAGE_PAD tensor, gray padding
    f.push_back({"deepseek41v", "qwen3", "vision", "img:64x64,100x60,16x16,400x40,480x480", [d4 = build_of("deepseek4v")](G & g) {
        g.drop.insert(TN_TOK_IMG_PAD);
        d4(g);
        g.str(KEY_PROJ_TYPE, "deepseek41v");
    }});
    // sensenova_u1: no transformer, a patch embedding with adjacent-pair
    // RoPE, downsampled by a strided conv; decoded with M-RoPE
    f.push_back({"sensenova_u1", "qwen3vl", "vision", "img:64x64,96x48,40x80", [](G & g) {
        const int E = 32, P = 8;
        vision(g, "sensenova_u1", 64, P);
        hp(g, "vision", E, 64, 2, 0, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 4 * P * P * 4);
        g.u32(KEY_IMAGE_MAX_PIXELS, 64 * P * P * 4);
        patch_embd(g, P, E, 0);
        g.t(fmt(TN_LLAVA_PROJ, 0, "weight"), {2, 2, E, N_TEXT}, 0.1f);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), N_TEXT);
    }});
    // lfm3vl: conv and attention layers in raster order, a temporally merged
    // patchifier (video frames in pairs), RMS norms, torchvision resize
    auto lfm3vl_tensors = [](G & g) {
        const int E = 64, P = 8, F = 128, NH = 4, NKV = 2, DH = 16, H = 128;
        hp(g, "vision", E, F, NH, 4, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "vision"), NKV);
        g.str(KEY_IMAGE_RESIZE_ALGO, "bicubic");
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        g.u32(KEY_IMAGE_MIN_PIXELS, 4 * P * P * 4);
        g.u32(KEY_IMAGE_MAX_PIXELS, 64 * P * P * 4);
        g.t(TN_PATCH_EMBD, {P, P, 3, E}, 1.0f / std::sqrt((float) (P * P * 3)));
        g.t(TN_PATCH_EMBD_1, {P, P, 3, E}, 1.0f / std::sqrt((float) (P * P * 3)));
        g.norm(fmt(TN_LFM3VL_EMBEDDING_NORM, "v", "weight"), E);
        for (int il = 0; il < 4; il++) {
            const char * p = "v";
            g.norm(fmt(TN_LN_1, p, il, "weight"), E);
            g.norm(fmt(TN_LN_2, p, il, "weight"), E);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, E);
            if (il % 2 == 0) {
                g.w(fmt(TN_LFM3VL_CONV2D_IN_PROJ, p, il, "weight"), E, 3 * E);
                if (il == 0) g.t(fmt(TN_LFM3VL_CONV2D_SPATIAL, p, il, "weight"), {3, 3, 1, E}, 0.2f);
                g.w(fmt(TN_LFM3VL_CONV2D_OUT_PROJ, p, il, "weight"), E, E);
            } else {
                g.w(fmt(TN_ATTN_Q, p, il, "weight"), E, NH * DH);
                g.w(fmt(TN_ATTN_K, p, il, "weight"), E, NKV * DH);
                g.w(fmt(TN_ATTN_V, p, il, "weight"), E, NKV * DH);
                g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), NH * DH, E);
                g.norm(fmt(TN_ATTN_Q_NORM, p, il, "weight"), DH);
                g.norm(fmt(TN_ATTN_K_NORM, p, il, "weight"), DH);
            }
        }
        g.norm(TN_MM_INP_NORM, E);
        g.bias(TN_MM_INP_NORM_B, E);
        g.w(fmt(TN_LLAVA_PROJ, 0, "weight"), E * 4, H);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    };
    f.push_back({"lfm3vl", "qwen3-lfm3", "vision", "img:64x64,100x60,40x96,300x200;vid:64x48x3,70x50x4,200x180x3,20x16x2", [lfm3vl_tensors](G & g) {
        vision(g, "lfm3vl", 64, 8);
        lfm3vl_tensors(g);
    }});
    f.push_back({"lfm3vl-no-tm", "qwen3-lfm3", "vision", "img:64x64,100x60", [lfm3vl_tensors](G & g) {
        vision(g, "lfm3vl", 64, 8);
        g.drop.insert(TN_PATCH_EMBD_1);
        lfm3vl_tensors(g);
    }});
    // muse-spark-audio: a causal conv pyramid over the raw waveform
    f.push_back({"muse-spark-audio", "qwen3", "audio", "aud:1000,4000,4007", [](G & g) {
        const std::vector<int32_t> hidden = {16, 32}, patches = {4, 5}, depths = {1, 2};
        const int K = 3, F = 48;
        audio(g, "muse-spark-audio", 1);
        hp(g, "audio", 32, F, 2, 3, N_TEXT);
        g.u32(KEY_A_CONV_KERNEL_SIZE, K);
        g.ai32(KEY_A_HIDDEN_SIZES, hidden);
        g.ai32(KEY_A_PATCH_SIZES, patches);
        g.ai32(KEY_A_DEPTHS, depths);
        int in = 1, il = 0;
        for (size_t s = 0; s < hidden.size(); s++) {
            g.w(fmt(TN_A_PATCH, (int) s, "weight"), in * patches[s], hidden[s]);
            g.bias(fmt(TN_A_PATCH, (int) s, "bias"), hidden[s]);
            g.norm(fmt(TN_A_PATCH_NORM, (int) s, "weight"), hidden[s]);
            for (int d = 0; d < depths[s]; d++, il++) {
                const char * a = "a";
                g.t(fmt(TN_CONV1D, il, "weight"), {K, 1, hidden[s]}, 0.3f);
                g.bias(fmt(TN_CONV1D, il, "bias"), hidden[s]);
                g.norm(fmt(TN_A_CONV1D_NORM, il, "weight"), hidden[s]);
                g.w(fmt(TN_FFN_UP, a, il, "weight"), hidden[s], F);
                g.bias(fmt(TN_FFN_UP, a, il, "bias"), F);
                g.w(fmt(TN_FFN_DOWN, a, il, "weight"), F, hidden[s]);
                g.bias(fmt(TN_FFN_DOWN, a, il, "bias"), hidden[s]);
            }
            in = hidden[s];
        }
        g.norm(fmt(TN_LN_PRE, "a", "weight"), in);
        g.w(fmt(TN_MM_AUDIO_FC, "weight"), in, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_FC, "bias"), N_TEXT);
        g.norm(fmt(TN_LN_POST, "a", "weight"), N_TEXT);
    }});
    // voxtral_rt: a causal whisper-like encoder over a sliding window of
    // past keys and values; only usable through mtmd_audio_stream, its text
    // model conditions on a token delay
    f.push_back({"voxtral_rt", "mistral3-rt", "audio", "strm:0,1,3000,40000", [](G & g) {
        const int E = 64, NH = 4, NKV = 2, DH = 16, F = 128, NM = 32, ST = 4, H = 128;
        audio(g, "voxtral_rt", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.u32(fmt(KEY_N_HEAD_KV, "audio"), NKV);
        g.u32(KEY_A_PROJ_STACK_FACTOR, ST);
        g.u32(KEY_A_ATTN_WINDOW_SIZE, 24);
        g.t(fmt(TN_CONV1D, 1, "weight"), {3, NM, E}, 0.1f);
        g.t(fmt(TN_CONV1D, 1, "bias"), {1, E}, 0.02f);
        g.t(fmt(TN_CONV1D, 2, "weight"), {3, E, E}, 0.1f);
        g.t(fmt(TN_CONV1D, 2, "bias"), {1, E}, 0.02f);
        for (int il = 0; il < 2; il++) {
            const char * a = "a";
            g.w(fmt(TN_ATTN_Q, a, il, "weight"), E, NH * DH);
            g.bias(fmt(TN_ATTN_Q, a, il, "bias"), NH * DH);
            g.w(fmt(TN_ATTN_K, a, il, "weight"), E, NKV * DH);
            g.w(fmt(TN_ATTN_V, a, il, "weight"), E, NKV * DH);
            g.bias(fmt(TN_ATTN_V, a, il, "bias"), NKV * DH);
            g.w(fmt(TN_ATTN_OUTPUT, a, il, "weight"), NH * DH, E);
            g.bias(fmt(TN_ATTN_OUTPUT, a, il, "bias"), E);
            g.norm(fmt(TN_LN_1, a, il, "weight"), E);
            g.norm(fmt(TN_LN_2, a, il, "weight"), E);
            g.w(fmt(TN_FFN_UP, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_GATE, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, a, il, "weight"), F, E);
            g.bias(fmt(TN_FFN_DOWN, a, il, "bias"), E);
        }
        g.norm(fmt(TN_LN_POST, "a", "weight"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E * ST, H);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), H, N_TEXT);
    }});
    // lfm3a: a stride-2 conv downsampler into a causal LFM2 stack of short
    // convs and windowed attention, then an MLP projector
    auto lfm3a_tensors = [](G & g) {
        const int E = 64, NH = 4, NKV = 2, DH = 16, F = 128, NM = 32, C = 8, H = 96, KC = 3;
        hp(g, "audio", E, F, NH, 3, N_TEXT, 1e-5f);
        g.u32(fmt(KEY_N_HEAD_KV, "audio"), NKV);
        g.u32(KEY_A_NUM_MEL_BINS, NM);
        g.u32(KEY_A_ATTN_WINDOW_SIZE, 10);
        g.t(fmt(TN_CONV1D, 0, "weight"), {3, 3, 1, C}, 0.3f);
        g.t(fmt(TN_CONV1D, 0, "bias"), {1, 1, C}, 0.02f);
        for (int i : {2, 5}) {
            g.t(fmt(TN_CONV1D, i, "weight"), {3, 3, 1, C}, 0.3f);
            g.t(fmt(TN_CONV1D, i, "bias"), {1, 1, C}, 0.02f);
        }
        for (int i : {3, 6}) {
            g.t(fmt(TN_CONV1D, i, "weight"), {1, 1, C, C}, 0.25f);
            g.t(fmt(TN_CONV1D, i, "bias"), {1, 1, C}, 0.02f);
        }
        g.w(fmt(TN_PRE_ENCODE_OUT, "weight"), C * (NM / 8), E);
        g.bias(fmt(TN_PRE_ENCODE_OUT, "bias"), E);
        for (int il = 0; il < 3; il++) {
            const char * a = "a";
            g.norm(fmt(TN_LN_1, a, il, "weight"), E);
            g.norm(fmt(TN_LN_2, a, il, "weight"), E);
            g.w(fmt(TN_FFN_UP, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_GATE, a, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, a, il, "weight"), F, E);
            if (il == 1) {
                g.w(fmt(TN_ATTN_Q, a, il, "weight"), E, NH * DH);
                g.w(fmt(TN_ATTN_K, a, il, "weight"), E, NKV * DH);
                g.w(fmt(TN_ATTN_V, a, il, "weight"), E, NKV * DH);
                g.w(fmt(TN_ATTN_OUTPUT, a, il, "weight"), NH * DH, E);
                g.norm(fmt(TN_ATTN_Q_NORM, a, il, "weight"), DH);
                g.norm(fmt(TN_ATTN_K_NORM, a, il, "weight"), DH);
            } else {
                g.w(fmt(TN_CONV_PW1, a, il, "weight"), E, 3 * E);
                g.t(fmt(TN_CONV_DW, a, il, "weight"), {KC, E}, 0.3f);
                g.w(fmt(TN_CONV_PW2, a, il, "weight"), E, E);
            }
        }
        g.norm(fmt(TN_LN_POST, "a", "weight"), E);
        g.norm(fmt(TN_MM_AUDIO_MLP, 0, "weight"), E);
        g.bias(fmt(TN_MM_AUDIO_MLP, 0, "bias"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 3, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 3, "bias"), N_TEXT);
    };
    f.push_back({"lfm3a", "qwen3-lfm3", "audio", "aud:16000,40000,300;strm:0,1,3000,40000,100000", [lfm3a_tensors](G & g) {
        audio(g, "lfm3a", 32);
        lfm3a_tensors(g);
    }});
    // lfm3a_gen: the depthformer (12 codebooks, MaskGIT) and the codec
    // decoder, whose width and depth clip.cpp hardcodes; beside an lfm3a
    // encoder, since only soprano's mmproj holds a decoder alone
    auto lfm3a_gen_tensors = [](G & g, int V, bool silence_eos) {
        const int E = 32, NH = 2, NKV = 1, DH = 16, F = 64, NCB = 12, NL = 2;
        const int DE = 512, DF = 96, DNH = 8, DNKV = 2, DDH = 64, NLVL = 4, D = 48, NB = 641, KC = 3;
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "lfm3a_gen");
        hp(g, "gen.audio", E, F, NH, NL, N_TEXT);
        g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), NKV);
        for (int il = 0; il < NL; il++) {
            const char * p = "a.gen.code";
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), E, NH * DH);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), E, NKV * DH);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), E, NKV * DH);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), NH * DH, E);
            g.w(fmt(TN_ATTN_GATE, p, il, "weight"), E, NH);
            g.norm(fmt(TN_ATTN_Q_NORM, p, il, "weight"), DH);
            g.norm(fmt(TN_ATTN_K_NORM, p, il, "weight"), DH);
            g.norm(fmt(TN_LN_1, p, il, "weight"), E);
            g.norm(fmt(TN_LN_2, p, il, "weight"), E);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), E, F);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), F, E);
        }
        g.w(fmt(TN_A_GEN_CODE_PROJ_IN, "weight"), N_TEXT, E * NCB);
        g.bias(fmt(TN_A_GEN_CODE_PROJ_IN, "bias"), E * NCB);
        ggml_tensor * embd = g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {E, V, NCB}, 0.2f);
        if (silence_eos) {
            // a zero row scores 0, so the end-of-audio code stays rare and the audio runs
            for (int cb = 0; cb < NCB; cb++) memset((float *) embd->data + ((size_t) cb * V + V - 1) * E, 0, E * sizeof(float));
        }
        g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, V * NCB}, 0.05f);
        g.norm(fmt(TN_A_GEN_CODE_NORM, "weight"), E);
        g.t(fmt(TN_A_GEN_CODE_HEAD_NORM, "weight"), {E, NCB}, 0.1f, 1.0f);
        g.t(TN_A_GEN_CODE_MASK_EMBD, {E}, 0.1f);
        // codec decoder, the end-of-audio code has no row in the level table
        g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {NLVL, V - 1}, 0.5f);
        g.w(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), NLVL * NCB, D);
        g.bias(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "bias"), D);
        g.w(fmt(TN_A_GEN_WAV_TFM_IN_PROJ, "weight"), D, DE);
        g.bias(fmt(TN_A_GEN_WAV_TFM_IN_PROJ, "bias"), DE);
        g.w(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "weight"), DE, 2 * NB);
        g.bias(fmt(TN_A_GEN_WAV_TFM_OUT_PROJ, "bias"), 2 * NB);
        g.norm(fmt(TN_A_GEN_WAV_TFM_OUT_NORM, "weight"), DE);
        for (int il = 0; il < 8; il++) {
            const char * p = "a.gen.wav.tfm";
            g.norm(fmt(TN_LN_1, p, il, "weight"), DE);
            g.norm(fmt(TN_ATTN_POST_NORM, p, il, "weight"), DE);
            g.norm(fmt(TN_LN_2, p, il, "weight"), DE);
            g.norm(fmt(TN_FFN_POST_NORM, p, il, "weight"), DE);
            g.w(fmt(TN_FFN_GATE, p, il, "weight"), DE, DF);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), DE, DF);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), DF, DE);
            if (il % 4 == 3) {
                g.w(fmt(TN_ATTN_Q, p, il, "weight"), DE, DNH * DDH);
                g.w(fmt(TN_ATTN_K, p, il, "weight"), DE, DNKV * DDH);
                g.w(fmt(TN_ATTN_V, p, il, "weight"), DE, DNKV * DDH);
                g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), DNH * DDH, DE);
                g.w(fmt(TN_ATTN_GATE, p, il, "weight"), DE, DNH);
                g.norm(fmt(TN_ATTN_Q_NORM, p, il, "weight"), DDH);
                g.norm(fmt(TN_ATTN_K_NORM, p, il, "weight"), DDH);
            } else {
                g.w(fmt(TN_CONV_PW1, p, il, "weight"), DE, 3 * DE);
                g.t(fmt(TN_CONV_DW, p, il, "weight"), {KC, DE}, 0.3f);
                g.w(fmt(TN_CONV_PW2, p, il, "weight"), DE, DE);
            }
        }
    };
    f.push_back({"lfm3a_gen", "qwen3-lfm3", "tts-lfm3a", "tts:6", [lfm3a_tensors, lfm3a_gen_tensors](G & g) {
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "lfm3a");
        lfm3a_tensors(g);
        lfm3a_gen_tensors(g, 65, true);
    }});
    // a small codebook: the end-of-audio code fires within a few frames
    f.push_back({"lfm3a_gen-eos", "qwen3-lfm3", "tts-lfm3a-eos", "tts:8", [lfm3a_tensors, lfm3a_gen_tensors](G & g) {
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "lfm3a");
        lfm3a_tensors(g);
        lfm3a_gen_tensors(g, 9, false);
    }});
    // lfm3-omni: LFM3-VL and LFM3-Audio in one file, each with its own
    // projector type; video frames take the audio span of the image markers
    f.push_back({"lfm3-omni", "qwen3-lfm3", "vision+audio", "img:64x64;aud:16000,3000;strm:3000,40000", [lfm3vl_tensors, lfm3a_tensors](G & g) {
        g.b(KEY_HAS_VISION_ENC, true);
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.str(KEY_VISION_PROJ_TYPE, "lfm3vl");
        g.str(KEY_AUDIO_PROJ_TYPE, "lfm3a");
        g.u32(KEY_IMAGE_SIZE, 64);
        g.u32(KEY_PATCH_SIZE, 8);
        g.af32(KEY_IMAGE_MEAN, {0.5f, 0.45f, 0.4f});
        g.af32(KEY_IMAGE_STD, {0.25f, 0.26f, 0.27f});
        g.b(KEY_USE_GELU, true);
        lfm3vl_tensors(g);
        lfm3a_tensors(g);
    }});
    // soprano: the Vocos decoder alone, hidden states to STFT frames
    auto soprano_tensors = [](G & g, bool conv_input) {
        const int E = 32, F = 64, K = 7, NL = 2, NB = 1025;
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "soprano");
        hp(g, "gen.audio", E, F, 2, NL, N_TEXT);
        if (conv_input) {
            g.t(fmt(TN_A_GEN_WAV_INPUT, "weight"), {3, N_TEXT, E}, 0.05f);
        } else {
            g.w(fmt(TN_A_GEN_WAV_INPUT, "weight"), N_TEXT, E);
        }
        g.bias(fmt(TN_A_GEN_WAV_INPUT, "bias"), E);
        g.norm(fmt(TN_A_GEN_WAV_NORM, "weight"), E);
        g.bias(fmt(TN_A_GEN_WAV_NORM, "bias"), E);
        for (int il = 0; il < NL; il++) {
            g.t(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "weight"), {K, 1, E}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_UP_DWCONV, il, "bias"), E);
            g.norm(fmt(TN_A_GEN_WAV_UP_NORM, il, "weight"), E);
            g.bias(fmt(TN_A_GEN_WAV_UP_NORM, il, "bias"), E);
            g.w(fmt(TN_A_GEN_WAV_UP_PW1, il, "weight"), E, F);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW1, il, "bias"), F);
            g.w(fmt(TN_A_GEN_WAV_UP_PW2, il, "weight"), F, E);
            g.bias(fmt(TN_A_GEN_WAV_UP_PW2, il, "bias"), E);
            g.t(fmt(TN_A_GEN_WAV_UP_GAMMA, il), {E}, 0.1f, 0.5f);
        }
        g.norm(fmt(TN_A_GEN_WAV_OUTPUT_NORM, "weight"), E);
        g.bias(fmt(TN_A_GEN_WAV_OUTPUT_NORM, "bias"), E);
        g.w(fmt(TN_A_GEN_WAV_OUTPUT, "weight"), E, 2 * NB);
        g.bias(fmt(TN_A_GEN_WAV_OUTPUT, "bias"), 2 * NB);
    };
    f.push_back({"soprano", "qwen3-soprano", "tts-soprano", "tts:4", [soprano_tensors](G & g) { soprano_tensors(g, true); }});
    f.push_back({"soprano-linear", "qwen3-soprano", "tts-soprano", "tts:4", [soprano_tensors](G & g) { soprano_tensors(g, false); }});
    // --- TTS: kokoro (307e3f155) (models/kokoro.cpp): every tensor is read
    // by name. The host side fixes the text width (512), the style width
    // (128) and the LSTMs (256 per direction): those keep their sizes, the
    // host-read LSTMs as F16. What the graphs leave free is small: the
    // prosody curves and the decoder at 32 channels, the generator at 16
    // then 8 (strides 10 and 6, the 300 samples per F0 step with the ISTFT
    // hop of 5), one text CNN layer and one duration encoder layer, 8
    // duration bins. The backbone is the plain text model: any hidden
    // state works, one token per phoneme character.
    f.push_back({"kokoro", "qwen3", "tts-kokoro", "tts:1", [](G & g) {
        const ggml_type H16 = GGML_TYPE_F16;
        const int H = 512, S = 128, HL = 256, NV = 128, NB = 8, CAT = H + S;
        const int Cp = 32, Cd = 32, Ca = 8, C1 = 16, C2 = 8, NF = 22;
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "kokoro");
        hp(g, "gen.audio", 64, 128, 2, 1, N_TEXT);
        auto lstm = [&](const std::string & p, int n_in) {
            for (const char * sfx : { "", "_reverse" }) {
                g.t(p + ".weight_ih_l0" + sfx, {n_in, 4 * HL}, 0.05f, 0.0f, H16);
                g.t(p + ".weight_hh_l0" + sfx, {HL, 4 * HL}, 0.05f, 0.0f, H16);
                g.t(p + ".bias_l0" + sfx, {4 * HL}, 0.1f);
            }
        };
        // AdaIN fc of `c` channels, from the style
        auto adain = [&](const std::string & p, int c) {
            g.t(p + ".fc.weight", {S, 2 * c}, 0.05f);
            g.t(p + ".fc.bias", {2 * c}, 0.05f);
        };
        auto conv = [&](const std::string & p, int k, int ic, int oc, bool bias = true) {
            g.t(p + ".weight", {k, ic, oc}, 1.0f / std::sqrt((float) (k * ic)));
            if (bias) g.bias(p + ".bias", oc);
        };
        // AdainResBlk1d: in -> out, with the depthwise upsampler if `up`
        auto resblk = [&](const std::string & p, int in, int out, bool up) {
            adain(p + ".norm1", in);
            if (up) {
                g.t(p + ".pool.weight", {in, 3}, 0.3f);
                g.bias(p + ".pool.bias", in);
            }
            conv(p + ".conv1", 3, in, out);
            adain(p + ".norm2", out);
            conv(p + ".conv2", 3, out, out);
            if (in != out) conv(p + ".conv1x1", 1, in, out, false);
        };
        // AdaINResBlock1 of the generator: three units of `c` channels
        auto gen_res = [&](const std::string & p, int c) {
            for (int j = 0; j < 3; j++) {
                const std::string js = std::to_string(j);
                adain(p + ".adain1." + js, c);
                g.t(p + ".alpha1." + js, {c}, 0.1f, 1.0f);
                conv(p + ".convs1." + js, 3, c, c);
                adain(p + ".adain2." + js, c);
                g.t(p + ".alpha2." + js, {c}, 0.1f, 1.0f);
                conv(p + ".convs2." + js, 3, c, c);
            }
        };

        // prosody predictor, read on the host
        g.w("a.gen.bert_enc.weight", N_TEXT, H);
        g.bias("a.gen.bert_enc.bias", H);
        lstm("a.gen.pred.text_encoder.lstms.0", CAT);
        g.t("a.gen.pred.text_encoder.lstms.1.fc.weight", {S, 2 * H}, 0.05f);
        g.t("a.gen.pred.text_encoder.lstms.1.fc.bias", {2 * H}, 0.05f);
        lstm("a.gen.pred.lstm", CAT);
        g.w("a.gen.pred.duration_proj.linear_layer.weight", H, NB);
        g.bias("a.gen.pred.duration_proj.linear_layer.bias", NB);
        lstm("a.gen.pred.shared", CAT);
        lstm("a.gen.text.lstm", H);

        // text encoder CNN
        g.t("a.gen.text.embedding.weight", {H, NV}, 0.5f);
        g.t("a.gen.text.cnn.0.0.weight", {3, H, H}, 1.0f / std::sqrt(3.0f * H), 0.0f, H16);
        g.bias("a.gen.text.cnn.0.0.bias", H);
        g.norm("a.gen.text.cnn.0.1.gamma", H);
        g.bias("a.gen.text.cnn.0.1.beta", H);

        // F0 and energy curves, the middle block doubles the length
        for (const char * curve : { "F0", "N" }) {
            const std::string p = std::string("a.gen.pred.") + curve;
            resblk(p + ".0", H, Cp, false);
            resblk(p + ".1", Cp, Cp, true);
            resblk(p + ".2", Cp, Cp, false);
            conv(p + "_proj", 1, Cp, 1);
        }

        // decoder: encode, then the decode blocks, the last one upsampling
        const std::string d = "a.gen.dec.";
        conv(d + "F0_conv", 3, 1, 1);
        conv(d + "N_conv", 3, 1, 1);
        resblk(d + "encode", H + 2, Cd, false);
        conv(d + "asr_res.0", 1, H, Ca);
        resblk(d + "decode.0", Cd + Ca + 2, Cd, false);
        resblk(d + "decode.1", Cd + Ca + 2, Cd, true);

        // generator: strides 10 and 6, the source STFT brought to each rate
        const std::string gp = d + "generator.";
        g.t(gp + "ups.0.weight", {20, C1, Cd}, 0.1f);
        g.bias(gp + "ups.0.bias", C1);
        conv(gp + "noise_convs.0", 12, NF, C1);
        gen_res(gp + "noise_res.0", C1);
        for (int j = 0; j < 3; j++) gen_res(gp + "resblocks." + std::to_string(j), C1);
        g.t(gp + "ups.1.weight", {12, C2, C1}, 0.1f);
        g.bias(gp + "ups.1.bias", C2);
        conv(gp + "noise_convs.1", 1, NF, C2);
        gen_res(gp + "noise_res.1", C2);
        for (int j = 3; j < 6; j++) gen_res(gp + "resblocks." + std::to_string(j), C2);
        conv(gp + "conv_post", 7, C2, NF);
        g.t(gp + "m_source.l_linear.weight", {9}, 0.3f);
        g.t(gp + "m_source.l_linear.bias", {1}, 0.05f);

        // voices: tables of style rows (decoder style, then predictor style)
        g.t("voice.af_fixture", {2 * S, 4}, 0.3f);
        g.t("voice.am_fixture", {2 * S, 2}, 0.3f);
    }});
    // --- TTS: tiny-voca (3574df84b) (models/tiny-voca.cpp): the duration
    // predictor and the source-filter heads (graphs), the host tables, a
    // small unknown-word model, and the prosody (2 layers) and acoustic (5)
    // stacks stored under a.gen.prosody. / a.gen.acoustic. with the
    // tiny-voca arch's names, as wide as the backbone. The head widths are
    // the graph's: 80 + 16 + 2 harmonic and 32 + 4 noise coefficients. The
    // token tables cover the backbone's 512-token vocabulary.
    f.push_back({"tiny_voca", "qwen3-tinyvoca", "tts-tiny-voca", "tts:1", [](G & g) {
        const int E = N_TEXT, F = 2 * N_TEXT, NH = 4, NP = 32, NV = 512, GW = 16, GH = 16;
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "tiny_voca");
        hp(g, "gen.audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.t("a.gen.dur.conv1.weight", {3, E, NP}, 1.0f / std::sqrt(3.0f * E));
        g.bias("a.gen.dur.conv1.bias", NP);
        g.norm("a.gen.dur.norm1.weight", NP);
        g.bias("a.gen.dur.norm1.bias", NP);
        g.t("a.gen.dur.conv2.weight", {3, NP, NP}, 1.0f / std::sqrt(3.0f * NP));
        g.bias("a.gen.dur.conv2.bias", NP);
        g.norm("a.gen.dur.norm2.weight", NP);
        g.bias("a.gen.dur.norm2.bias", NP);
        g.w("a.gen.dur.out.weight", NP, 2);
        // log(1 + frames) near 1.5 (about 3 frames), the pause logit positive
        g.t("a.gen.dur.out.bias", {2}, 0.1f, 1.5f);
        g.w("a.gen.voc.harmonic.weight", E, 80 + 16 + 2);
        g.bias("a.gen.voc.harmonic.bias", 80 + 16 + 2);
        g.w("a.gen.voc.noise.weight", E, 32 + 4);
        g.bias("a.gen.voc.noise.bias", 32 + 4);
        // token classes: pause, consonant, vowel by token id
        {
            ggml_tensor * tc = g.t("a.gen.token_class", {NV}, 0.0f);
            float * p = (float *) tc->data;
            for (int i = 0; i < NV; i++) p[i] = (float) (i % 3);
        }
        g.t("a.gen.frame_pos.weight", {3, E}, 0.1f);
        g.bias("a.gen.frame_pos.bias", E);
        g.w("a.gen.prosody_head.weight", E, 3);
        g.bias("a.gen.prosody_head.bias", 3);
        g.t("a.gen.prosody_proj.weight", {3, E}, 0.1f);
        g.bias("a.gen.prosody_proj.bias", E);
        // unknown-word model: one bidirectional GRU layer
        g.t("a.gen.g2p.embed.weight", {GW, 28}, 0.5f);
        g.t("a.gen.g2p.slot", {GW, 2}, 0.5f);
        for (const char * dir : { "", "_reverse" }) {
            g.t(std::string("a.gen.g2p.gru.weight_ih_l0") + dir, {GW, 3 * GH}, 0.3f);
            g.t(std::string("a.gen.g2p.gru.weight_hh_l0") + dir, {GH, 3 * GH}, 0.3f);
            g.t(std::string("a.gen.g2p.gru.bias_ih_l0") + dir, {3 * GH}, 0.1f);
            g.t(std::string("a.gen.g2p.gru.bias_hh_l0") + dir, {3 * GH}, 0.1f);
        }
        g.t("a.gen.g2p.out.weight", {2 * GH, 70}, 0.3f);
        g.t("a.gen.g2p.out.bias", {70}, 0.1f);
        // input tables of the pipeline: token rows, stress rows
        g.t("a.gen.tok_embd.weight", {E, NV}, 0.5f);
        g.t("a.gen.stress_embd.weight", {E, 3}, 0.1f);
        // the frame stacks, libllama's tiny-voca layers under a prefix
        auto stack = [&](const std::string & p, int n_layer) {
            for (int il = 0; il < n_layer; il++) {
                const std::string b = p + "blk." + std::to_string(il) + ".";
                g.norm(b + "attn_norm.weight", E);
                g.bias(b + "attn_norm.bias", E);
                for (const char * qkv : { "attn_q", "attn_k", "attn_v", "attn_output" }) {
                    g.w(b + qkv + ".weight", E, E);
                    g.bias(b + qkv + ".bias", E);
                }
                g.norm(b + "ffn_norm.weight", E);
                g.bias(b + "ffn_norm.bias", E);
                g.t(b + "ssm_conv1d.weight", {7, E}, 0.2f);
                g.bias(b + "ssm_conv1d.bias", E);
                g.w(b + "ffn_up.weight", E, F);
                g.bias(b + "ffn_up.bias", F);
                g.w(b + "ffn_down.weight", F, E);
                g.bias(b + "ffn_down.bias", E);
            }
            g.norm(p + "output_norm.weight", E);
            g.bias(p + "output_norm.bias", E);
        };
        stack("a.gen.prosody.", 2);
        stack("a.gen.acoustic.", 5);
        // voices: the encoder row, then the frame row
        g.t("voice.fixture", {2 * E}, 0.2f);
    }});
    // the 2x merge, where the slice alignment is not the 4x one's
    f.push_back({"minicpm_ocr_1_0-2x", "qwen3", "vision", "img:64x64,96x48,40x100,200x160,333x211", [m = build_of("minicpm_ocr_1_0")](G & g) {
        m(g);
        g.u32(KEY_PROJ_SCALE_FACTOR, 2);
    }});
    // Gemma 4's exact gelu is the arm's, whatever the keys say
    f.push_back({"gemma4uv-nogelu", "qwen3", "vision", "img:64x64,120x80", [m = build_of("gemma4uv")](G & g) {
        m(g);
        g.b(KEY_USE_GELU, false);
    }});
    // audio through the tokenizer on a stream-only model: upstream's assert
    f.push_back({"voxtral_rt-media", "mistral3-rt", "expect-fail-run", "aud:16000", [v = build_of("voxtral_rt")](G & g) { v(g); }});
    // the new load errors
    variant("lfm3vl", "lfm3vl-bad-algo", [](G & g) { g.str(KEY_IMAGE_RESIZE_ALGO, "lanczos"); });
    variant("lfm3vl", "lfm3vl-bad-merge", [](G & g) { g.u32(KEY_SPATIAL_MERGE_SIZE, 3); });
    variant("lfm3vl", "lfm3vl-bad-pixels", [](G & g) { g.u32(KEY_IMAGE_MAX_PIXELS, 1); });
    variant("lfm3a", "lfm3a-bad-window", [](G & g) { g.u32(KEY_A_ATTN_WINDOW_SIZE, 0); });
    variant("sensenova_u1", "sensenova_u1-bad-merge", [](G & g) { g.u32(KEY_SPATIAL_MERGE_SIZE, 3); });
    variant("muse-spark-audio", "muse-spark-audio-bad-depths", [](G & g) { g.ai32(KEY_A_DEPTHS, {1, 1}); });
    // LFM2's tiling from the GGUF: smaller tiles, a wider tile count
    f.push_back({"lfm2-tiles", "qwen3", "vision", "img:64x64,200x120,600x300", [lfm2 = build_of("lfm2")](G & g) {
        lfm2(g);
        g.u32(KEY_PREPROC_MIN_TILES, 3);
        g.u32(KEY_PREPROC_MAX_TILES, 6);
        g.u32(KEY_PREPROC_TILE_SIZE, 128);
        g.f32(KEY_PREPROC_MAX_PIXELS_TOLERANCE, 1.5f);
    }});
    // Pixtral's longest-edge path
    f.push_back({"pixtral-longest", "qwen3", "vision", "img:64x64,96x48,300x120", [px = build_of("pixtral")](G & g) {
        px(g);
        g.u32(KEY_PREPROC_IMAGE_SIZE, 96);
    }});

    // --- nemotron transcribe (models/nemotron-transcribe.cpp), NeMo's
    // ParallelExpertEncoder: an ASR and a speaker transformer over stacked
    // log-mel frames, a Sortformer head and the fusion. 700000 samples is two
    // 40 s windows, 1300000 three: the speaker cache fills, is compressed and
    // fed to the next window. The test audio is stationary, so each
    // speaker's prediction barely moves from frame to frame: `fc2_b` sets
    // which speakers are active (the logits without it were measured per
    // fixture), and with it which arms of `spk_compress_cache` run.
    auto nemotron_tr = [](G & g, const float * fc2_b) {
        const int E = 64, NH = 4, DH = 16, F = 128, NM = 32, SUB = 8;
        const int SE = 32, SH = 2, SF = 64, DTF = 16, HH = 32, NSPK = 4;
        audio(g, "nemotron_transcribe", NM);
        hp(g, "audio", E, F, NH, 2, N_TEXT, 1e-5f);
        g.u32(KEY_AUDIO_SUBSMPL_FACTOR, SUB);
        g.u32(KEY_A_ROPE_DIMS, 8);
        g.u32(KEY_A_SPK_N_BLOCK, 2);
        g.u32(KEY_A_SPK_N_HEAD, SH);
        g.t(TN_MEL_FILTERS, {257, NM}, 0.01f, 0.01f);
        g.t(TN_WINDOW, {400}, 0.5f, 0.5f);
        // ASR expert: fused qkv with per-head q/k layer norms (weight and bias), partial rotary
        g.w(fmt(TN_INP_PROJ, "weight"), NM * SUB, E);
        g.norm(fmt(TN_LN_PRE, "a", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "a", "bias"), E);
        VitOpts o;
        o.qkv = true;
        o.qk_norm = 2;
        vit_layers(g, "a", 2, E, F, NH, o);
        for (int il = 0; il < 2; il++) {
            g.bias(fmt(TN_ATTN_Q_NORM, "a", il, "bias"), DH);
            g.bias(fmt(TN_ATTN_K_NORM, "a", il, "bias"), DH);
        }
        g.norm(fmt(TN_LN_POST, "a", "weight"), E);
        g.bias(fmt(TN_LN_POST, "a", "bias"), E);
        // speaker expert: fused qkv without bias, full rotary
        const char * sp = "a.spk";
        g.w(fmt(TN_A_SPK_INP_PROJ, "weight"), NM * SUB, SE);
        g.norm(fmt(TN_LN_PRE, sp, "weight"), SE);
        g.bias(fmt(TN_LN_PRE, sp, "bias"), SE);
        g.norm(fmt(TN_LN_POST, sp, "weight"), SE);
        g.bias(fmt(TN_LN_POST, sp, "bias"), SE);
        for (int il = 0; il < 2; il++) {
            g.norm(fmt(TN_LN_1, sp, il, "weight"), SE);
            g.bias(fmt(TN_LN_1, sp, il, "bias"), SE);
            g.w(fmt(TN_ATTN_QKV, sp, il, "weight"), SE, 3 * SE);
            g.w(fmt(TN_ATTN_OUTPUT, sp, il, "weight"), SE, SE);
            g.bias(fmt(TN_ATTN_OUTPUT, sp, il, "bias"), SE);
            g.norm(fmt(TN_LN_2, sp, il, "weight"), SE);
            g.bias(fmt(TN_LN_2, sp, il, "bias"), SE);
            g.w(fmt(TN_FFN_UP, sp, il, "weight"), SE, SF);
            g.bias(fmt(TN_FFN_UP, sp, il, "bias"), SF);
            g.w(fmt(TN_FFN_DOWN, sp, il, "weight"), SF, SE);
            g.bias(fmt(TN_FFN_DOWN, sp, il, "bias"), SE);
        }
        // Sortformer head
        g.w(fmt(TN_A_SPK_HEAD, "proj", "weight"), SE, DTF);
        g.bias(fmt(TN_A_SPK_HEAD, "proj", "bias"), DTF);
        g.t(fmt(TN_A_SPK_HEAD, "upsample", "weight"), {3, DTF, SUB * DTF}, 0.15f);
        g.bias(fmt(TN_A_SPK_HEAD, "upsample", "bias"), SUB * DTF);
        g.w(fmt(TN_A_SPK_HEAD, "fc1", "weight"), DTF, HH);
        g.bias(fmt(TN_A_SPK_HEAD, "fc1", "bias"), HH);
        g.t(fmt(TN_A_SPK_HEAD, "fc2", "weight"), {HH, NSPK}, 4.0f);
        ggml_tensor * b2 = g.t(fmt(TN_A_SPK_HEAD, "fc2", "bias"), {NSPK}, 0.3f);
        for (int i = 0; i < NSPK; i++) ((float *) b2->data)[i] = fc2_b[i];
        g.t(TN_A_SPK_SIL_EMB, {SE}, 0.5f);
        // fusion and projection
        g.norm(fmt(TN_A_FUSION_NORM, "asr_norm", "weight"), E);
        g.bias(fmt(TN_A_FUSION_NORM, "asr_norm", "bias"), E);
        g.norm(fmt(TN_A_FUSION_NORM, "spk_norm", "weight"), NSPK);
        g.bias(fmt(TN_A_FUSION_NORM, "spk_norm", "bias"), NSPK);
        g.w(TN_A_FUSION_KERNEL, NSPK, E);
        g.w(fmt(TN_MM_AUDIO_FC, "weight"), E, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_FC, "bias"), N_TEXT);
    };
    // three speakers active on every frame, none scoring above 1: they
    // compete for the cache through the boosts
    f.push_back({"nemotron_transcribe", "qwen3", "audio", "aud:16000,40000,700000,1300000", [nemotron_tr](G & g) {
        static const float b[4] = {0.85f, 0.38f, 0.46f, -1.27f};
        nemotron_tr(g, b);
    }});
    // --- chatterbox, turbo and multilingual (models/chatterbox-gen.cpp)
    f.push_back({"chatterbox", "qwen3-cbx", "tts-chatterbox", "tts:4", [](G & g) {
        cbx_spkenc_fixture(g, false);
        chatterbox_gen_fixture(g, false);
    }});
    f.push_back({"chatterbox-mtl", "qwen3-cbx", "tts-chatterbox-mtl", "tts:4", [](G & g) {
        cbx_spkenc_fixture(g, true);
        chatterbox_gen_fixture(g, true);
    }});
    // the voice loader's two throws: a voice without its reference, and a
    // reference tensor of the wrong width
    variant("chatterbox", "chatterbox-voice-incomplete", [](G & g) { g.t("voice.zed", {N_TEXT, 2}, 0.5f); });
    variant("chatterbox", "chatterbox-voice-invalid", [](G & g) { g.t("voice.alba2.ref_feat", {81, 2}, 0.5f); });
    // nemotron transcribe with one dominant speaker scoring above 1 on every
    // frame: `spk_compress_cache`'s min_pos arm
    f.push_back({"nemotron_transcribe-dominant", "qwen3", "audio", "aud:700000,1300000", [nemotron_tr](G & g) {
        static const float b[4] = {-2.97f, 1.89f, -3.14f, -1.34f};
        nemotron_tr(g, b);
    }});

    // --- v1.1.0: Inkling 2 (5c008e000): a CLS + learned-position ViT with
    // 2D RoPE, 2x2 merge, gelu_erf MLP; the image is padded bottom-right to
    // a multiple of patch * merge (50x30 is padded), never upscaled
    f.push_back({"inkling2v", "qwen3", "vision", "img:64x64,96x48,50x30", [](G & g) {
        const int E = 32, P = 8, H = 64;
        vision(g, "inkling2v", 64, P, false);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_SPATIAL_MERGE_SIZE, 2);
        patch_embd(g, P, E, 8 * 8);
        g.t(TN_CLASS_EMBD, {E}, 0.05f);
        g.t(TN_CLASS_POS_EMBD, {E}, 0.05f);
        g.norm(fmt(TN_LN_PRE, "v", "weight"), E);
        g.bias(fmt(TN_LN_PRE, "v", "bias"), E);
        vit_layers(g, "v", 2, E, 64, 2);
        g.w(fmt(TN_LLAVA_PROJ, 1, "weight"), 4 * E, H);
        g.bias(fmt(TN_LLAVA_PROJ, 1, "bias"), H);
        g.w(fmt(TN_LLAVA_PROJ, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
    }});
    // --- Hy-V4-Flash (c94333133): HunyuanVL's host-resampled positions and
    // conv merger, a newline per row and no projector after it, so the second
    // conv is N_TEXT wide; it needs an M-RoPE text model
    f.push_back({"hy_v4_flash", "qwen2vl-hyv4", "vision", "img:64x64,96x48", [](G & g) {
        const int E = 32, P = 8, C1 = 64;
        vision(g, "hy_v4_flash", 64, P);
        hp(g, "vision", E, 64, 2, 2, N_TEXT);
        g.u32(KEY_IMAGE_MIN_PIXELS, 32 * 32);
        g.u32(KEY_IMAGE_MAX_PIXELS, 128 * 128);
        patch_embd(g, P, E, 8 * 8);
        vit_layers(g, "v", 2, E, 64, 2);
        g.norm(fmt(TN_MM_PRE_NORM, "weight"), E);
        g.t(fmt(TN_LLAVA_PROJ, 0, "weight"), {2, 2, E, C1}, 0.08f);
        g.bias(fmt(TN_LLAVA_PROJ, 0, "bias"), C1);
        g.t(fmt(TN_LLAVA_PROJ, 2, "weight"), {1, 1, C1, N_TEXT}, 0.1f);
        g.bias(fmt(TN_LLAVA_PROJ, 2, "bias"), N_TEXT);
        g.t(TN_IMAGE_NEWLINE, {N_TEXT}, 0.1f);
    }});
    // --- Higgs Audio v3 STT (fc504f91d): the whisper encoder over 4 s
    // chunks, avgpool, a stride-2 depthwise conv and a relu MLP; it streams
    f.push_back({"higgs_audio", "qwen3", "audio", "aud:16000,40000,64030;strm:0,1,3000,40000,100000", [whisper](G & g) {
        const int E = 32, H = 64;
        whisper(g, "higgs_audio", E);
        g.t(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {3, 1, E}, 0.3f);
        g.bias(fmt(TN_A_DOWNSAMPLE_CONV, "bias"), E);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), E, H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), N_TEXT);
    }});
    // --- VibeVoice-ASR (fc504f91d): two causal ConvNeXt pyramids over the
    // raw 24 kHz waveform (a stem, one strided conv per later stage, a head
    // conv), each through its own connector, summed. Strides 2 and 4, depths
    // 1 and 2, kernel 3: one row per 8 samples, 72 context samples a chunk;
    // 800000 samples cross the 30 s chunk. The depthwise kernels are F32
    f.push_back({"vibevoice_asr", "qwen3", "audio", "aud:4000,30001,800000;strm:0,1,3000,40000", [](G & g) {
        const std::vector<int32_t> patches = {2, 4}, depths = {1, 2};
        const int K = 3, F = 48, H = 64;
        const int C[2][2] = {{16, 24}, {12, 20}}; // stage widths of each encoder
        const int L[2] = {8, 6};                  // latent widths
        audio(g, "vibevoice_asr", 1);
        hp(g, "audio", 32, F, 2, 3, N_TEXT);
        g.u32(KEY_A_CONV_KERNEL_SIZE, K);
        g.ai32(KEY_A_PATCH_SIZES, patches);
        g.ai32(KEY_A_DEPTHS, depths);
        for (int e = 0; e < 2; e++) {
            int in = 1, il = 0;
            for (int s = 0; s <= 2; s++) {
                const int k   = (s == 0 || s == 2) ? K : 2 * patches[s];
                const int out = s < 2 ? C[e][s] : L[e];
                g.t(fmt(TN_A_CNX_CONV, e, s, "weight"), {k, in, out}, 1.0f / std::sqrt((float) (k * in)));
                g.bias(fmt(TN_A_CNX_CONV, e, s, "bias"), out);
                in = out;
                if (s == 2) break;
                for (int d = 0; d < depths[s]; d++, il++) {
                    const int c = C[e][s];
                    g.norm(fmt(TN_A_CNX_NORM, e, il, "weight"), c);
                    g.t(fmt(TN_A_CNX_DW, e, il, "weight"), {K, c}, 0.3f);
                    g.bias(fmt(TN_A_CNX_DW, e, il, "bias"), c);
                    g.t(fmt(TN_A_CNX_LS1, e, il, "weight"), {c}, 0.1f, 0.5f);
                    g.norm(fmt(TN_A_CNX_FFN_NORM, e, il, "weight"), c);
                    g.w(fmt(TN_A_CNX_FFN_UP, e, il, "weight"), c, F);
                    g.bias(fmt(TN_A_CNX_FFN_UP, e, il, "bias"), F);
                    g.w(fmt(TN_A_CNX_FFN_DOWN, e, il, "weight"), F, c);
                    g.bias(fmt(TN_A_CNX_FFN_DOWN, e, il, "bias"), c);
                    g.t(fmt(TN_A_CNX_LS2, e, il, "weight"), {c}, 0.1f, 0.5f);
                }
            }
        }
        g.w(fmt(TN_MM_AUDIO_MLP, 0, "weight"), L[0], H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 0, "bias"), H);
        g.norm(fmt(TN_MM_AUDIO_MLP_NORM, 0, "weight"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 1, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 1, "bias"), N_TEXT);
        g.w(fmt(TN_MM_AUDIO_MLP, 2, "weight"), L[1], H);
        g.bias(fmt(TN_MM_AUDIO_MLP, 2, "bias"), H);
        g.norm(fmt(TN_MM_AUDIO_MLP_NORM, 2, "weight"), H);
        g.w(fmt(TN_MM_AUDIO_MLP, 3, "weight"), H, N_TEXT);
        g.bias(fmt(TN_MM_AUDIO_MLP, 3, "bias"), N_TEXT);
    }});

    // --- Moshi family / Hibiki (c622f623f): the audio side is the streaming
    // mimi encoder (SEANet strides 4, 5, 6, 8, a transformer, downsample 2)
    // and its split RVQ, then the backbone embedding of every input code;
    // the gen side is the depformer (per-step weights on dim 2, 2 weight
    // sets for 4 codebooks so the last is reused) and the mimi decoder (8
    // layers, 8 heads, as the graph fixes). The gen codebooks keep the 2048
    // entries the helper's initial code (2048) indexes past; the 2049-row
    // feedback tables are F16 to keep the file small.
    f.push_back({"moshi", "qwen3-moshi", "duplex-moshi", "strm:0,1,3000,40000;dplx:6", [](G & g) {
        const ggml_type H16 = GGML_TYPE_F16;
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "moshi");
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "moshi_gen");
        g.u32(KEY_A_NUM_MEL_BINS, 1);
        const int NQ = 4, VE = 64, Dq = 16, VG = 2048;
        // audio: SEANet encoder, one transformer layer, downsample 2, RVQ, code embeddings
        const int D = 32, Ft = 64;
        hp(g, "audio", D, Ft, 2, 1, N_TEXT, 1e-5f);
        {
            const int ch[5] = { 4, 8, 16, 32, 64 };
            const int ratios[4] = { 4, 5, 6, 8 };
            g.t(fmt(TN_A_SEANET_CONV_IN, "weight"), {7, 1, ch[0]}, 0.3f);
            g.bias(fmt(TN_A_SEANET_CONV_IN, "bias"), ch[0]);
            for (int i = 0; i < 4; i++) {
                const int C = ch[i];
                g.t(fmt(TN_A_SEANET_RES_CONV1, i, "weight"), {3, C, C / 2}, 0.2f);
                g.bias(fmt(TN_A_SEANET_RES_CONV1, i, "bias"), C / 2);
                g.t(fmt(TN_A_SEANET_RES_CONV2, i, "weight"), {1, C / 2, C}, 0.2f);
                g.bias(fmt(TN_A_SEANET_RES_CONV2, i, "bias"), C);
                g.t(fmt(TN_A_SEANET_SCALE_CONV, i, "weight"), {2 * ratios[i], C, ch[i + 1]}, 0.1f);
                g.bias(fmt(TN_A_SEANET_SCALE_CONV, i, "bias"), ch[i + 1]);
            }
            g.t(fmt(TN_A_SEANET_CONV_OUT, "weight"), {3, ch[4], D}, 0.1f);
            g.bias(fmt(TN_A_SEANET_CONV_OUT, "bias"), D);
        }
        VitOpts o;
        o.attn_bias = false;
        o.ffn_bias = false;
        o.ls = true;
        vit_layers(g, "a", 1, D, Ft, 2, o);
        g.t(fmt(TN_A_DOWNSAMPLE_CONV, "weight"), {4, D, D}, 0.1f);
        g.w(fmt(TN_A_CODEC_VQ_FIRST_IN, "weight"), D, Dq);
        g.t(fmt(TN_A_CODEC_VQ_FIRST_CB, "weight"), {Dq, VE}, 0.5f);
        g.w(fmt(TN_A_CODEC_VQ_REST_IN, "weight"), D, Dq);
        g.t(fmt(TN_A_CODEC_VQ_REST_CB, "weight"), {Dq, VE, NQ - 1}, 0.5f);
        g.t(fmt(TN_MM_A_CODE_EMBD, "weight"), {N_TEXT, VE + 1, NQ}, 0.05f);

        // gen: depformer (prefix "gen.audio"), RVQ decode, mimi decoder
        const int Dd = 32, Fd = 64, NW = 2, VT = 64;
        hp(g, "gen.audio", Dd, Fd, 2, 1, N_TEXT, 1e-5f);
        for (int il = 0; il < 1; il++) {
            const char * p = "a.gen.code";
            g.norm(fmt(TN_LN_1, p, il, "weight"), Dd);
            g.norm(fmt(TN_LN_2, p, il, "weight"), Dd);
            g.t(fmt(TN_ATTN_Q, p, il, "weight"), {Dd, Dd, NW}, 0.2f);
            g.t(fmt(TN_ATTN_K, p, il, "weight"), {Dd, Dd, NW}, 0.2f);
            g.t(fmt(TN_ATTN_V, p, il, "weight"), {Dd, Dd, NW}, 0.2f);
            g.t(fmt(TN_ATTN_OUTPUT, p, il, "weight"), {Dd, Dd, NW}, 0.2f);
            g.t(fmt(TN_FFN_GATE, p, il, "weight"), {Dd, Fd, NW}, 0.2f);
            g.t(fmt(TN_FFN_UP, p, il, "weight"), {Dd, Fd, NW}, 0.2f);
            g.t(fmt(TN_FFN_DOWN, p, il, "weight"), {Fd, Dd, NW}, 0.15f);
        }
        g.t(fmt(TN_A_GEN_CODE_PROJ_IN, "weight"), {N_TEXT, Dd, NW}, 0.06f);
        g.t(fmt(TN_A_GEN_CODE_TOK_EMBD, "weight"), {Dd, VT}, 0.5f);
        g.t(fmt(TN_A_GEN_CODE_EMBD, "weight"), {Dd, VG, NQ - 1}, 0.5f);
        g.t(fmt(TN_A_GEN_CODE_HEAD, "weight"), {Dd, VG, NQ}, 0.3f);
        g.t(fmt(TN_A_GEN_CODE_OUT_EMBD, "weight"), {N_TEXT, VG + 1, NQ}, 0.05f, 0.0f, H16);
        const int Dm = 32, Fm = 64;
        g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_OUT, "weight"), {Dq, Dm}, 0.25f);
        g.t(fmt(TN_A_GEN_WAV_QUANT_FIRST_CB, "weight"), {Dq, VG}, 0.5f);
        g.t(fmt(TN_A_GEN_WAV_QUANT_REST_OUT, "weight"), {Dq, Dm}, 0.25f);
        g.t(fmt(TN_A_GEN_WAV_QUANT_REST_CB, "weight"), {Dq, VG, NQ - 1}, 0.5f);
        g.t(fmt(TN_A_GEN_WAV_UPSAMPLE, "weight"), {4, 1, Dm}, 0.3f);
        {
            // decoder: strides 8, 6, 5, 4 (the encoder's, reversed)
            const int ch[5] = { 32, 16, 16, 8, 8 };
            const int strides[4] = { 8, 6, 5, 4 };
            g.t(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "weight"), {7, Dm, ch[0]}, 0.1f);
            g.bias(fmt(TN_A_GEN_WAV_SEANET_CONV_IN, "bias"), ch[0]);
            for (int i = 0; i < 4; i++) {
                const int IC = ch[i], OC = ch[i + 1];
                g.t(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "weight"), {2 * strides[i], OC, IC}, 0.1f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_SCALE_CONV, i, "bias"), OC);
                g.t(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1, i, "weight"), {3, OC, OC / 2}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_RES_CONV1, i, "bias"), OC / 2);
                g.t(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2, i, "weight"), {1, OC / 2, OC}, 0.2f);
                g.bias(fmt(TN_A_GEN_WAV_SEANET_RES_CONV2, i, "bias"), OC);
            }
            g.t(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "weight"), {3, ch[4], 1}, 0.2f);
            g.bias(fmt(TN_A_GEN_WAV_SEANET_CONV_OUT, "bias"), 1);
        }
        for (int il = 0; il < 8; il++) {
            const char * p = "a.gen.wav.tfm";
            g.norm(fmt(TN_LN_1, p, il, "weight"), Dm);
            g.bias(fmt(TN_LN_1, p, il, "bias"), Dm);
            g.w(fmt(TN_ATTN_Q, p, il, "weight"), Dm, Dm);
            g.w(fmt(TN_ATTN_K, p, il, "weight"), Dm, Dm);
            g.w(fmt(TN_ATTN_V, p, il, "weight"), Dm, Dm);
            g.w(fmt(TN_ATTN_OUTPUT, p, il, "weight"), Dm, Dm);
            g.t(fmt(TN_LS_1, p, il, "weight"), {Dm}, 0.05f, 0.1f);
            g.norm(fmt(TN_LN_2, p, il, "weight"), Dm);
            g.bias(fmt(TN_LN_2, p, il, "bias"), Dm);
            g.w(fmt(TN_FFN_UP, p, il, "weight"), Dm, Fm);
            g.w(fmt(TN_FFN_DOWN, p, il, "weight"), Fm, Dm);
            g.t(fmt(TN_LS_2, p, il, "weight"), {Dm}, 0.05f, 0.1f);
        }
    }});
    // --- VoxCPM2 (e4b620af1): the audio side is the causal AudioVAE
    // encoder (strides 2, 5, 8, 8, so 2560 samples per 4-latent patch); the
    // gen side is LocEnc and the LocDiT (one MiniCPM layer each, GQA with
    // the 128-wide heads the graph fixes, LongRoPE factors), the FSQ, fusion
    // and stop heads, the causal AudioVAE decoder (strides 8, 5, 4, 3, 4:
    // the 1920 samples per latent the loader checks) and the residual LM,
    // a granite text model stored under a.gen.res. (two 128-wide heads over
    // the backbone width).
    f.push_back({"voxcpm2", "qwen3-voxcpm2", "tts-voxcpm2", "tts:6", [](G & g) {
        g.b(KEY_HAS_AUDIO_ENC, true);
        g.b(KEY_HAS_GEN_AUDIO_ENC, true);
        g.str(KEY_AUDIO_PROJ_TYPE, "voxcpm2_spkenc");
        g.str(KEY_GEN_AUDIO_PROJ_TYPE, "voxcpm2_gen");
        g.u32(KEY_A_NUM_MEL_BINS, 1);
        const int NL = 64; // n_latent
        // audio: AudioVAE encoder, no transformer layer
        hp(g, "audio", 32, 64, 2, 0, N_TEXT, 1e-5f);
        {
            const int ch[5] = { 8, 8, 16, 16, 32 };
            const int strides[4] = { 2, 5, 8, 8 };
            const char * p = "a.vae.enc";
            g.t(fmt("%s.conv_in.weight", p), {7, 1, ch[0]}, 0.3f);
            g.bias(fmt("%s.conv_in.bias", p), ch[0]);
            for (int b = 0; b < 4; b++) {
                const int C = ch[b];
                for (int r = 0; r < 3; r++) {
                    const std::string q = fmt("%s.blk.%d.res.%d", p, b, r);
                    g.t(q + ".snake1.alpha", {C}, 0.1f, 1.0f);
                    g.t(q + ".snake1.beta", {C}, 0.1f, 1.0f);
                    g.t(q + ".conv1.weight", {7, 1, C}, 0.3f);
                    g.bias(q + ".conv1.bias", C);
                    g.t(q + ".snake2.alpha", {C}, 0.1f, 1.0f);
                    g.t(q + ".snake2.beta", {C}, 0.1f, 1.0f);
                    g.t(q + ".conv2.weight", {1, C, C}, 0.2f);
                    g.bias(q + ".conv2.bias", C);
                }
                g.t(fmt("%s.blk.%d.snake.alpha", p, b), {C}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.snake.beta", p, b), {C}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.down.weight", p, b), {2 * strides[b], C, ch[b + 1]}, 0.1f);
                g.bias(fmt("%s.blk.%d.down.bias", p, b), ch[b + 1]);
            }
            g.t(fmt("%s.fc_mu.weight", p), {3, ch[4], NL}, 0.1f);
            g.bias(fmt("%s.fc_mu.bias", p), NL);
        }

        // gen: LocDiT (generic a.gen.code layers) and LocEnc, 128-wide heads
        const int E = 32, F = 64, NH = 2, NKV = 1, DH = 128;
        hp(g, "gen.audio", E, F, NH, 1, N_TEXT, 1e-5f);
        g.u32(fmt(KEY_N_HEAD_KV, "gen.audio"), NKV);
        for (const char * p : { "a.gen.code", "a.gen.enc" }) {
            g.norm(fmt(TN_LN_1, p, 0, "weight"), E);
            g.w(fmt(TN_ATTN_Q, p, 0, "weight"), E, NH * DH);
            g.w(fmt(TN_ATTN_K, p, 0, "weight"), E, NKV * DH);
            g.w(fmt(TN_ATTN_V, p, 0, "weight"), E, NKV * DH);
            g.w(fmt(TN_ATTN_OUTPUT, p, 0, "weight"), NH * DH, E);
            g.norm(fmt(TN_LN_2, p, 0, "weight"), E);
            g.w(fmt(TN_FFN_GATE, p, 0, "weight"), E, F);
            g.w(fmt(TN_FFN_UP, p, 0, "weight"), E, F);
            g.w(fmt(TN_FFN_DOWN, p, 0, "weight"), F, E);
        }
        g.norm(fmt(TN_LN_POST, "a.gen.code", "weight"), E);
        g.t("a.gen.rope_factors", {DH / 2}, 0.1f, 1.0f);
        g.t("a.gen.enc.special_token", {E}, 0.5f);
        g.w("a.gen.enc.in_proj.weight", NL, E);
        g.bias("a.gen.enc.in_proj.bias", E);
        g.norm("a.gen.enc.post_ln.weight", E);
        g.w("a.gen.enc_to_lm.weight", E, N_TEXT);
        g.bias("a.gen.enc_to_lm.bias", N_TEXT);
        g.w("a.gen.dit.in_proj.weight", NL, E);
        g.bias("a.gen.dit.in_proj.bias", E);
        g.w("a.gen.dit.cond_proj.weight", NL, E);
        g.bias("a.gen.dit.cond_proj.bias", E);
        g.w("a.gen.dit.out_proj.weight", E, NL);
        g.bias("a.gen.dit.out_proj.bias", NL);
        g.w("a.gen.dit.time_mlp.0.weight", E, E);
        g.bias("a.gen.dit.time_mlp.0.bias", E);
        g.w("a.gen.dit.time_mlp.1.weight", E, E);
        g.bias("a.gen.dit.time_mlp.1.bias", E);
        g.w("a.gen.lm_to_dit.weight", N_TEXT, E);
        g.bias("a.gen.lm_to_dit.bias", E);
        g.w("a.gen.res_to_dit.weight", N_TEXT, E);
        g.bias("a.gen.res_to_dit.bias", E);
        const int Q = 16, S = 32;
        g.w("a.gen.fsq.in.weight", N_TEXT, Q);
        g.bias("a.gen.fsq.in.bias", Q);
        g.w("a.gen.fsq.out.weight", Q, N_TEXT);
        g.bias("a.gen.fsq.out.bias", N_TEXT);
        g.w("a.gen.fusion.weight", 2 * N_TEXT, N_TEXT);
        g.bias("a.gen.fusion.bias", N_TEXT);
        g.w("a.gen.stop_proj.weight", N_TEXT, S);
        g.bias("a.gen.stop_proj.bias", S);
        g.w("a.gen.stop_head.weight", S, 2);
        {
            const int ch[6] = { 32, 32, 16, 16, 8, 8 };
            const int strides[5] = { 8, 5, 4, 3, 4 };
            const char * p = "a.gen.vae";
            g.t(fmt("%s.conv_in_dw.weight", p), {7, 1, NL}, 0.3f);
            g.bias(fmt("%s.conv_in_dw.bias", p), NL);
            g.t(fmt("%s.conv_in.weight", p), {1, NL, ch[0]}, 0.15f);
            g.bias(fmt("%s.conv_in.bias", p), ch[0]);
            for (int b = 0; b < 5; b++) {
                const int IC = ch[b], OC = ch[b + 1];
                g.t(fmt("%s.blk.%d.snake.alpha", p, b), {IC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.snake.beta", p, b), {IC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.up.weight", p, b), {2 * strides[b], OC, IC}, 0.1f);
                g.bias(fmt("%s.blk.%d.up.bias", p, b), OC);
                for (int r = 0; r < 3; r++) {
                    const std::string q = fmt("%s.blk.%d.res.%d", p, b, r);
                    g.t(q + ".snake1.alpha", {OC}, 0.1f, 1.0f);
                    g.t(q + ".snake1.beta", {OC}, 0.1f, 1.0f);
                    g.t(q + ".conv1.weight", {7, 1, OC}, 0.3f);
                    g.bias(q + ".conv1.bias", OC);
                    g.t(q + ".snake2.alpha", {OC}, 0.1f, 1.0f);
                    g.t(q + ".snake2.beta", {OC}, 0.1f, 1.0f);
                    g.t(q + ".conv2.weight", {1, OC, OC}, 0.2f);
                    g.bias(q + ".conv2.bias", OC);
                }
                g.t(fmt("%s.blk.%d.sr_scale", p, b), {IC}, 0.1f, 1.0f);
                g.t(fmt("%s.blk.%d.sr_bias", p, b), {IC}, 0.05f);
            }
            g.t(fmt("%s.post_snake.alpha", p), {ch[5]}, 0.1f, 1.0f);
            g.t(fmt("%s.post_snake.beta", p), {ch[5]}, 0.1f, 1.0f);
            g.t(fmt("%s.conv_out.weight", p), {7, ch[5], 1}, 0.2f);
            g.bias(fmt("%s.conv_out.bias", p), 1);
        }
        // residual LM: a granite text model in libllama's names, under a.gen.res.
        const int Fr = 128;
        for (int il = 0; il < 2; il++) {
            g.norm(fmt("a.gen.res.blk.%d.attn_norm.weight", il), N_TEXT);
            g.w(fmt("a.gen.res.blk.%d.attn_q.weight", il), N_TEXT, 2 * DH);
            g.w(fmt("a.gen.res.blk.%d.attn_k.weight", il), N_TEXT, DH);
            g.w(fmt("a.gen.res.blk.%d.attn_v.weight", il), N_TEXT, DH);
            g.w(fmt("a.gen.res.blk.%d.attn_output.weight", il), 2 * DH, N_TEXT);
            g.norm(fmt("a.gen.res.blk.%d.ffn_norm.weight", il), N_TEXT);
            g.w(fmt("a.gen.res.blk.%d.ffn_gate.weight", il), N_TEXT, Fr);
            g.w(fmt("a.gen.res.blk.%d.ffn_up.weight", il), N_TEXT, Fr);
            g.w(fmt("a.gen.res.blk.%d.ffn_down.weight", il), Fr, N_TEXT);
        }
        g.norm("a.gen.res.output_norm.weight", N_TEXT);
    }});

    return f;
}

// -----------------------------------------------------------------------------
// text models: an arch fixture with an SPM vocabulary

static const std::vector<std::string> k_specials = {
    // mtmd.cpp's lookup_token
    "<image>", "</image>", "<slice>", "</slice>", "<im_start>", "<im_end>",
    "<patch_start>", "<patch_end>", "<patch_newline>", "<fake_token_around_image>",
    "<global-img>", "<|img_thumbnail|>", "\n\n",
    // mtmd.cpp's img_beg/img_end for gemma3, so the media markers tokenize as
    // special tokens on one fixture: the 128-token vocabulary has room for no
    // more, and every other marker tokenizes as characters either way
    "<start_of_image>", "<end_of_image>",
    // markers outside ASCII: the vocabulary's only byte token is <0x0A>, so
    // the SPM byte fallback would throw on them
    "<\xef\xbd\x9chy_place\xe2\x96\x81holder\xe2\x96\x81no\xe2\x96\x81" "100\xef\xbd\x9c>",
    "<\xef\xbd\x9chy_place\xe2\x96\x81holder\xe2\x96\x81no\xe2\x96\x81" "101\xef\xbd\x9c>",
    // mtmd-helper-gen.cpp: qwen3-tts and pocket-tts
    "<|codec_bos|>", "<|codec_eos_token|>", "<|codec_pad|>", "<|codec_think|>",
    "<|codec_think_bos|>", "<|codec_think_eos|>", "<tts_pad>", "<tts_text_bos>",
    "<tts_text_eod>", "<|codec_language_english|>", "<|bos_before_voice|>", "<|audio_bos|>",
};

// hy_v4_flash's image markers (mtmd.cpp's init_vision), outside ASCII like
// HunyuanVL's: its M-RoPE text model trades the TTS tokens for these
static const std::vector<std::string> k_specials_hyv4 = {
    "<\xef\xbd\x9chy_image\xe2\x96\x81start:opensource\xef\xbd\x9c>",
    "<\xef\xbd\x9chy_image\xe2\x96\x81" "end:opensource\xef\xbd\x9c>",
};

// cohere2v's image tokens (mtmd.cpp's init_vision): its text model trades
// the TTS tokens, which no vision projector looks up, for these
static const std::vector<std::string> k_specials_c2v = {
    "<|START_OF_IMG|>", "<|END_OF_IMG|>", "<|IMG_LINE_BREAK|>",
};

// LFM3's control tokens, the stream's and the pipeline's
static const std::vector<std::string> k_specials_lfm3 = {
    "<|audio_start|>", "<|mixed_start|>", "<|text_end|>", "<|mixed_end|>", "<|im_start|>", "<|im_end|>",
    "<|endoftext|>", "<|vision_start|>", "<|vision_end|>",
};
// drama-3's prompt tokens (mtmd-helper-gen.cpp's drama3 pipeline);
// the <|semantic:N|> tokens fill the widened vocabulary after them
static const std::vector<std::string> k_specials_drama3 = { "<|im_start|>", "<|im_end|>", "<|voice|>" };
// zonos3's condition rows at their defaults (mtmd-helper-gen.cpp's zonos3 pipeline)
static const std::vector<std::string> k_specials_zonos3 = { "<|loudness_unk|>", "<|fmax_unk|>", "<|speaking_rate_unk|>" };
// soprano's prompt tokens (mtmd-helper-gen.cpp)
static const std::vector<std::string> k_specials_soprano = { "[TEXT]", "[START]", "[STOP]" };
// voxtral realtime's pad (mtmd.cpp's stream init)
static const std::vector<std::string> k_specials_voxtral = { "[STREAMING_PAD]" };
// moshi's first text token (mtmd.cpp's mtmd_audio_stream_moshi::init)
static const std::vector<std::string> k_specials_moshi = { "<|text_start|>" };
// voxcpm2's prompt tokens (mtmd-helper-gen.cpp's voxcpm2 pipeline)
static const std::vector<std::string> k_specials_voxcpm2 = { "<|audio_start|>", "<|audio_prompt_start|>", "<|audio_prompt_end|>" };
// tiny-voca's sentence tokens (mtmd-helper-gen.cpp's load_tables); "<unk>" and "." are already there
static const std::vector<std::string> k_specials_tinyvoca = { "<bos>", "<eos>", "<sp>", "<pad>" };

// chatterbox's fused vocabulary, text then the speech tokens
// (mtmd-helper-gen.cpp's ensure_cache), filled past the specials
static const std::vector<std::string> k_specials_cbx = {};

// YuE2's and MiniMax Music 3's protocol tokens sit at fixed ids of their
// Qwen vocabularies (mtmd-helper-gen.cpp's pipelines): written over the
// widened vocabulary at those ids; the codes after them are unused tokens
static const std::vector<std::pair<int, std::string>> k_at_yue2 = {
    { 151643, "<|endoftext|>" }, { 151847, "<abc>" }, { 151848, "</abc>" },
    { 151851, "<|music_start|>" }, { 151852, "<|music_end|>" },
};
static const std::vector<std::pair<int, std::string>> k_at_music3 = {
    { 151644, "<|im_start|>" }, { 151654, "<|audio_cfg|>" }, { 151669, "<|audio_start|>" }, { 151670, "<|audio_end|>" },
};

// `n_vocab` widens the vocabulary past the arch fixture's (token_embd and
// output gain rows, random in the range of the existing ones); `fill` names
// the tokens that fill it, as `codec` fills with codec tokens
static bool write_text_model(const std::string & in, const std::string & out, bool codec, int deepstack = 0, bool mrope = false,
                             const std::vector<std::string> * extra = nullptr, int delay = 0, const char * tmpl = nullptr,
                             const char * tmpl_tts = nullptr, int n_vocab = 0, const char * fill = nullptr, bool cfg = false,
                             const std::vector<std::pair<int, std::string>> * at = nullptr) {
    ggml_context * ctx = nullptr;
    gguf_init_params ip = { false, &ctx };
    gguf_context * src = gguf_init_from_file(in.c_str(), ip);
    if (!src) {
        fprintf(stderr, "cannot read %s\n", in.c_str());
        return false;
    }
    const char * arch = gguf_get_val_str(src, gguf_find_key(src, "general.architecture"));
    const int64_t kv = gguf_find_key(src, (std::string(arch) + ".vocab_size").c_str());
    const int N0 = kv >= 0 ? (int) gguf_get_val_u32(src, kv) : 128;
    const int N = n_vocab > N0 ? n_vocab : N0;

    std::vector<std::string> text;
    std::vector<int32_t> types;
    auto add = [&](const std::string & s, int t) { text.push_back(s); types.push_back(t); };
    add("<unk>", 2);
    add("<s>", 3);
    add("</s>", 3);
    add("\xe2\x96\x81", 1);
    for (int ch = 0x21; ch <= 0x7e; ch++) add(std::string(1, (char) ch), 1);
    add("<0x0A>", 6);
    if (extra) {
        // every special up to the first TTS one, then the model's own
        for (const auto & s : k_specials) {
            if (s == "<|codec_bos|>") break;
            add(s, 3);
        }
        for (const auto & s : *extra) add(s, 3);
    } else {
        for (const auto & s : k_specials) add(s, 3);
    }
    if (codec) {
        // qwen3-tts samples codec_0 + code: the rest of the vocabulary
        int i = 0;
        while ((int) text.size() < N) add(fmt("<|codec_%d|>", i++), 3);
    }
    if (fill) {
        int i = 0;
        while ((int) text.size() < N) add(fmt(fill, i++), 3);
    }
    while ((int) text.size() < N) add(fmt("<unused%d>", (int) text.size()), 5);
    if (at) {
        for (const auto & [id, s] : *at) {
            text[id]  = s;
            types[id] = 3;
        }
    }
    if ((int) text.size() > N) {
        fprintf(stderr, "%s: vocabulary of %d cannot hold %zu tokens\n", in.c_str(), N, text.size());
        return false;
    }
    std::vector<const char *> ptrs;
    std::vector<float> scores;
    for (size_t i = 0; i < text.size(); i++) {
        ptrs.push_back(text[i].c_str());
        scores.push_back(-(float) i);
    }

    gguf_context * dst = gguf_init_empty();
    gguf_set_kv(dst, src);
    gguf_set_val_str(dst, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(dst, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(dst, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(dst, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(dst, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(dst, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(dst, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(dst, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(dst, "tokenizer.ggml.add_eos_token", false);
    if (deepstack > 0) gguf_set_val_u32(dst, (std::string(arch) + ".n_deepstack_layers").c_str(), deepstack);
    if (mrope) {
        // hunyuan_vl decodes with M-RoPE only when its sections are set
        const int32_t sections[4] = { 4, 4, 4, 4 };
        gguf_set_arr_data(dst, (std::string(arch) + ".rope.dimension_sections").c_str(), GGUF_TYPE_INT32, sections, 4);
    }
    if (delay > 0) gguf_set_val_u32(dst, (std::string(arch) + ".realtime_delay_tokens").c_str(), delay);
    // (b1c902f02): multilingual chatterbox requires its backbone to declare classifier-free guidance
    if (cfg) gguf_set_val_bool(dst, (std::string(arch) + ".classifier_free_guidance").c_str(), true);
    if (tmpl) gguf_set_val_str(dst, "tokenizer.chat_template", tmpl);
    if (tmpl_tts) gguf_set_val_str(dst, "tokenizer.chat_template.tts", tmpl_tts);
    ggml_context * wide = nullptr;
    if (N > N0) {
        gguf_set_val_u32(dst, (std::string(arch) + ".vocab_size").c_str(), N);
        ggml_init_params wp = { (size_t) 64 * 1024 * 1024 + (size_t) N * 2 * 256 * sizeof(ggml_fp16_t) + 1024 * 1024, nullptr, false };
        wide = ggml_init(wp);
    }
    std::mt19937 wrng(4321);
    for (int64_t i = 0; i < gguf_get_n_tensors(src); i++) {
        ggml_tensor * t = ggml_get_tensor(ctx, gguf_get_tensor_name(src, i));
        const std::string tn = t->name;
        if (wide && (tn == "token_embd.weight" || tn == "output.weight") && t->ne[1] == N0) {
            if (t->type != GGML_TYPE_F32) {
                fprintf(stderr, "%s: cannot widen %s of type %s\n", in.c_str(), tn.c_str(), ggml_type_name(t->type));
                return false;
            }
            // a vocabulary past 64k rows widens to F16, to keep the file small
            const bool f16 = N > 65536 && t->ne[0] <= 256;
            ggml_tensor * x = ggml_new_tensor_2d(wide, f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, t->ne[0], N);
            ggml_set_name(x, tn.c_str());
            const float * s = (const float *) t->data;
            float m = 0.0f;
            for (int64_t j = 0; j < ggml_nelements(t); j++) m = std::max(m, std::fabs(s[j]));
            std::uniform_real_distribution<float> ud(-m, m);
            if (f16) {
                ggml_fp16_t * d = (ggml_fp16_t *) x->data;
                for (int64_t j = 0; j < ggml_nelements(x); j++) d[j] = ggml_fp32_to_fp16(j < ggml_nelements(t) ? s[j] : ud(wrng));
            } else {
                float * d = (float *) x->data;
                for (int64_t j = 0; j < ggml_nelements(x); j++) d[j] = j < ggml_nelements(t) ? s[j] : ud(wrng);
            }
            t = x;
        }
        gguf_add_tensor(dst, t);
    }
    const bool ok = gguf_write_to_file(dst, out.c_str(), false);
    gguf_free(dst);
    gguf_free(src);
    ggml_free(ctx);
    if (wide) ggml_free(wide);
    return ok;
}

static int cmd_gen(const std::string & arch_dir, const std::string & out_dir, const std::string & filter) {
    struct Text {
        const char * key; const char * fixture; bool codec; int deepstack; bool mrope = false;
        const std::vector<std::string> * extra = nullptr; int delay = 0; const char * tmpl = nullptr; const char * tmpl_tts = nullptr;
        int n_vocab = 0; const char * fill = nullptr; bool cfg = false; const std::vector<std::pair<int, std::string>> * at = nullptr;
    };
    const char * lfm3_chat = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                             "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    const char * lfm3_tts = "<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n<|audio_start|>";
    const Text texts[] = {
        { "qwen3", "qwen3-dense", false, 0 },
        { "qwen2vl", "qwen2vl-dense", false, 0 },
        { "qwen3vl", "qwen3vl-dense", false, 0 },
        { "qwen3vl-ds1", "qwen3vl-dense", false, 1 },
        { "hunyuanvl", "hunyuan_vl-dense", false, 0, true },
        { "qwen3tts", "qwen3tts-dense", true, 0 },
        { "pockettts", "pockettts-dense", false, 0 },
        // no projector names these: they give llama-server's multimodal
        // cases a hybrid (recurrent) and a sliding-window text model, where
        // the slots checkpoint and must skip a media chunk's batch
        { "qwen35", "qwen35-dense", false, 0 },
        { "gemma3", "gemma3-dense", false, 0 },
        // cohere2v's image tokens in the vocabulary
        { "qwen3-c2v", "qwen3-dense", false, 0, false, &k_specials_c2v },
        // hy_v4_flash's image markers, on an M-RoPE text model
        { "qwen2vl-hyv4", "qwen2vl-dense", false, 0, false, &k_specials_hyv4 },
        // LFM3-Audio's and Soprano's tokens, Voxtral Realtime's pad and delay
        { "qwen3-lfm3", "qwen3-dense", false, 0, false, &k_specials_lfm3, 0, lfm3_chat, lfm3_tts },
        { "qwen3-soprano", "qwen3-dense", false, 0, false, &k_specials_soprano },
        { "mistral3-rt", "mistral3-dense", false, 0, false, &k_specials_voxtral, 6 },
        // chatterbox's speech tokens after the text ones; 320 rows, as
        // the multilingual prompt opens with token 255
        { "qwen3-cbx", "qwen3-dense", false, 0, false, &k_specials_cbx, 0, nullptr, nullptr, 320, "<|speech_%d|>", true },
        // drama-3's Qwen3.5-MoE backbone, its 4096 semantic tokens after
        // the specials (the helper samples <|semantic:0|> + 0..4095)
        { "qwen35moe-drama3", "qwen35moe-moe", false, 0, false, &k_specials_drama3, 0, nullptr, nullptr, 4224, "<|semantic:%d|>" },
        // zonos3's condition tokens
        { "qwen3-zonos3", "qwen3-dense", false, 0, false, &k_specials_zonos3 },
        // YuE2's and MiniMax Music 3's Qwen vocabularies: the protocol tokens
        // at their ids, the codes past them (music3 runs cfg, a paired sequence)
        { "qwen3-yue2", "qwen3-dense", false, 0, false, &k_specials_cbx, 0, nullptr, nullptr, 151853 + 32768, nullptr, false, &k_at_yue2 },
        { "qwen3-music3", "qwen3-dense", false, 0, false, &k_specials_cbx, 0, nullptr, nullptr, 151675 + 16384, nullptr, true, &k_at_music3 },
        // moshi's text start token, voxcpm2's audio prompt tokens
        { "qwen3-moshi", "qwen3-dense", false, 0, false, &k_specials_moshi },
        { "qwen3-voxcpm2", "qwen3-dense", false, 0, false, &k_specials_voxcpm2 },
        // tiny-voca's sentence tokens, 512 rows to match the mmproj's token tables
        { "qwen3-tinyvoca", "qwen3-dense", false, 0, false, &k_specials_tinyvoca, 0, nullptr, nullptr, 512 },
    };
    for (const auto & t : texts) {
        const std::string out = out_dir + "/text-" + t.key + ".gguf";
        if (!write_text_model(arch_dir + "/" + t.fixture + ".gguf", out, t.codec, t.deepstack, t.mrope, t.extra, t.delay, t.tmpl, t.tmpl_tts,
                              t.n_vocab, t.fill, t.cfg, t.at)) return 1;
    }

    FILE * man = fopen((out_dir + "/manifest.txt").c_str(), "w");
    if (!man) {
        fprintf(stderr, "cannot write manifest\n");
        return 1;
    }
    uint32_t seed = 1;
    for (const auto & fx : fixtures()) {
        seed++;
        if (!filter.empty() && fx.type.find(filter) == std::string::npos) continue;
        G g(fx.type, seed);
        fx.build(g);
        const std::string path = out_dir + "/" + fx.type + ".gguf";
        if (!g.write(path)) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
        }
        fprintf(man, "%s\t%s\t%s\t%s\t%s\n", fx.type.c_str(), path.c_str(),
                (out_dir + "/text-" + fx.text + ".gguf").c_str(), fx.modality.c_str(), fx.inputs.c_str());
        printf("wrote %s\n", path.c_str());
    }
    fclose(man);
    return 0;
}

// -----------------------------------------------------------------------------
// validation through upstream's libmtmd

static int g_quiet = 1;
static void log_cb(enum ggml_log_level level, const char * text, void *) {
    if (!g_quiet || level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static bool check_embd(const float * e, size_t n, std::string & why) {
    if (!e || n == 0) {
        why = "no output";
        return false;
    }
    double s = 0;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(e[i])) {
            why = fmt("non-finite at %zu", i);
            return false;
        }
        s += std::fabs(e[i]);
    }
    if (s == 0) {
        why = "all zero";
        return false;
    }
    return true;
}

static std::vector<std::string> split(const std::string & s, char d) {
    std::vector<std::string> out;
    size_t p = 0, q;
    while ((q = s.find(d, p)) != std::string::npos) {
        out.push_back(s.substr(p, q - p));
        p = q + 1;
    }
    out.push_back(s.substr(p));
    return out;
}

// encode every media chunk of one prompt; returns "" or the failure
// (`adjacent`: the markers with no text between them, so mergeable video
// frames can merge)
static std::string run_media(mtmd_context * mctx, llama_model * model, std::vector<mtmd_bitmap *> & bitmaps, bool adjacent = false) {
    std::string prompt = "describe:";
    for (size_t i = 0; i < bitmaps.size(); i++) prompt += std::string(adjacent ? "" : " ") + mtmd_default_marker();
    prompt += " ok";
    mtmd_input_text text = { prompt.c_str(), prompt.size(), true, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    std::vector<const mtmd_bitmap *> bp(bitmaps.begin(), bitmaps.end());
    if (mtmd_tokenize(mctx, chunks, &text, bp.data(), bp.size()) != 0) {
        mtmd_input_chunks_free(chunks);
        return "tokenize failed";
    }
    const int n_embd = llama_model_n_embd_inp(model);
    std::string err;
    int n_media = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
        n_media++;
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            err = fmt("encode failed on chunk %zu", i);
            break;
        }
        std::string why;
        const size_t n = (size_t) n_embd * mtmd_input_chunk_get_n_tokens(ch);
        if (!check_embd(mtmd_get_output_embd(mctx), n, why)) {
            err = fmt("chunk %zu: %s", i, why.c_str());
            break;
        }
    }
    if (err.empty() && n_media == 0) err = "no media chunk";
    mtmd_input_chunks_free(chunks);
    return err;
}

// feed PCM to an audio stream in uneven pieces and sample nothing: the rows
// of every step must be finite, and the stream must end
static std::string run_stream(mtmd_context * mctx, llama_model * model, int n, bool prompted) {
    if (!mtmd_support_audio_stream(mctx)) return "no audio stream";
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> prompt;
    mtmd_audio_stream_params sp = mtmd_audio_stream_params_default();
    if (prompted) {
        prompt = { 5, 6, 7 };
        sp.prompt = prompt.data();
        sp.n_prompt = prompt.size();
    }
    mtmd_audio_stream * s = mtmd_audio_stream_init(mctx, sp);
    if (!s) return "stream init failed";
    std::vector<float> pcm(n);
    for (int i = 0; i < n; i++) pcm[i] = 0.4f * std::sin(0.05f * i);
    const int n_embd = llama_model_n_embd_inp(model);
    llama_token text_end = LLAMA_TOKEN_NULL;
    for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); t++) {
        if (std::string(llama_vocab_get_text(vocab, t)) == "<|text_end|>") { text_end = t; break; }
    }
    std::string err;
    int fed = 0, step = 0;
    bool flushed = false;
    llama_token tok = LLAMA_TOKEN_NULL;
    for (int it = 0; it < 100000 && err.empty(); it++) {
        const int32_t r = mtmd_audio_stream_step(s, tok);
        if (r == -1) break;
        if (r == -2) { err = "step error"; break; }
        if (r == 0) {
            if (fed < n) {
                const int cnt = std::min(n - fed, 1000 + 317 * (step++ % 5));
                mtmd_audio_stream_push(s, pcm.data() + fed, cnt);
                fed += cnt;
            } else if (!flushed) {
                mtmd_audio_stream_flush(s, true);
                flushed = true;
            } else {
                err = "stream did not end";
            }
            continue;
        }
        std::string why;
        if (!check_embd(mtmd_audio_stream_get_output_embd(s), (size_t) r * n_embd, why)) err = why;
        tok = prompted ? text_end : 5;
    }
    mtmd_audio_stream_free(s);
    return err;
}

// (`clip`: chatterbox clones the speaker clip instead of a predefined voice)
static std::string run_tts(mtmd_context * mctx, llama_model * model, const std::string & modality, int steps, bool clip = false) {
    const bool qwen = modality == "tts-qwen3";
    const bool soprano = modality == "tts-soprano";
    const bool lfm3a = modality == "tts-lfm3a" || modality == "tts-lfm3a-eos";
    const bool may_end_silent = modality == "tts-lfm3a-eos";
    // chatterbox's multilingual cfg pairs seq 0 with n_seq_max / 2
    const bool cbx = modality.rfind("tts-chatterbox", 0) == 0;
    // yue2 writes the codes of its prompt's score, music3 pairs its cfg sequence with n_seq_max / 2
    const bool yue2 = modality == "tts-yue2";
    const bool music3 = modality == "tts-music3";
    // kokoro and tiny-voca read a phoneme string and use a predefined voice
    const bool kokoro = modality == "tts-kokoro";
    const bool tiny = modality == "tts-tiny-voca";
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.embeddings = true;
    if (cbx || music3) cp.n_seq_max = 2;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) return "context failed";
    std::string err;
    mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(lctx, mctx);
    if (!gen) {
        llama_free(lctx);
        return "gen init failed";
    }
    // a speaker reference through the audio encoder
    std::vector<float> spk(24000);
    for (size_t i = 0; i < spk.size(); i++) spk[i] = 0.3f * std::sin(0.03f * i) + 0.1f * std::sin(0.31f * i);
    mtmd_bitmap * spk_bm = mtmd_bitmap_init_from_audio(spk.size(), spk.data());
    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.seq_id = 0;
    inp.prompt = lfm3a ? "hello<|audio_start|>"
               : yue2 ? "<|endoftext|>make a song\n<abc>X:1</abc><|music_start|>"
               : music3 ? "<|im_start|>make a song<|audio_start|>"
               : tiny ? "h \xcb\x88" "e l o , w \xcb\x8c" "o r l d ."
               : "hello there, test.";
    inp.prompt_len = strlen(inp.prompt);
    inp.speaker_ref = soprano || yue2 || music3 || kokoro || tiny ? nullptr : spk_bm;
    // zonos3 and fish_s2 clone through a speaker encoder of the same mmproj, the fixtures have none
    if ((modality == "tts-zonos3" || modality == "tts-fish-s2") && !mtmd_support_audio(mctx)) inp.speaker_ref = nullptr;
    mtmd_bitmap * voice_bm = cbx && !clip ? mtmd_gen_audio_get_voice(mctx, "alba") : nullptr;
    if (cbx && !clip) inp.speaker_ref = voice_bm;
    inp.lang = "";
    inp.top_k = 8;
    inp.top_p = 1.0f;
    inp.seed = 42;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) err = "set_input failed";
    while (err.empty()) {
        int32_t r = mtmd_helper_gen_audio_step_prompt(gen, 64);
        if (r < 0) err = "step_prompt failed";
        if (r <= 0) break;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    llama_token codec_0 = LLAMA_TOKEN_NULL;
    for (llama_token t = 0; t < llama_vocab_n_tokens(vocab) && (qwen || cbx); t++) {
        if (std::string(llama_vocab_get_text(vocab, t)) == (cbx ? "<|speech_0|>" : "<|codec_0|>")) { codec_0 = t; break; }
    }
    const float * h = llama_get_embeddings_ith(lctx, -1);
    for (int s = 0; err.empty() && s < steps; s++) {
        // the backbone's token: a codec token for qwen3-tts, a speech token for chatterbox, none for pocket-tts
        const llama_token sampled = qwen ? codec_0 + 7 * (s + 1) : cbx ? codec_0 + 5 * s + 3 : soprano ? 10 + s : LLAMA_TOKEN_NULL;
        const float * h_next = nullptr;
        bool stop = false;
        if (mtmd_helper_gen_audio_step_gen(gen, sampled, h, &h_next, &stop) != 0) {
            err = fmt("step_gen failed at %d", s);
            break;
        }
        if (!h_next) break;
        h = h_next;
    }
    if (err.empty()) {
        int32_t sr = 0;
        const char * data = nullptr;
        size_t len = 0;
        int64_t n_samples = 0;
        if (mtmd_helper_gen_audio_get_output(gen, &sr, &data, &len, &n_samples) != 0) {
            err = "get_output failed";
        } else if (may_end_silent && n_samples == 0) {
            // the first frame was already the end of audio
        } else if (len <= 44 || n_samples <= 0 || sr <= 0) {
            err = fmt("empty output (len %zu, samples %lld, sr %d)", len, (long long) n_samples, sr);
        } else {
            // 16-bit PCM after a 44-byte header: not silent
            const int16_t * pcm = (const int16_t *) (data + 44);
            int64_t nz = 0;
            for (int64_t i = 0; i < (int64_t) ((len - 44) / 2); i++) nz += pcm[i] != 0;
            if (nz == 0) err = "silent output";
        }
    }
    mtmd_bitmap_free(spk_bm);
    if (voice_bm) mtmd_bitmap_free(voice_bm);
    mtmd_helper_gen_audio_free(gen);
    llama_free(lctx);
    return err;
}

// full duplex (moshi): each stream row plus the feedback of the previous
// frame goes through the backbone, the text token is a fixed one, step_gen
// gives the codes of the frame and their feedback; the PCM of the frames
// past the acoustic delay must not be silent
static std::string run_duplex(mtmd_context * mctx, llama_model * model, int n_frames) {
    if (!mtmd_support_audio_stream(mctx)) return "no audio stream";
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.embeddings = true;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) return "context failed";
    std::string err;
    mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(lctx, mctx);
    mtmd_audio_stream * s = gen ? mtmd_audio_stream_init(mctx, mtmd_audio_stream_params_default()) : nullptr;
    if (!gen) err = "gen init failed";
    else if (!s) err = "stream init failed";
    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream = true;
    inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    inp.seed = 42;
    if (err.empty() && mtmd_helper_gen_audio_set_input(gen, &inp) != 0) err = "set_input failed";
    const int n_embd = llama_model_n_embd_inp(model);
    if (err.empty()) {
        std::vector<float> pcm((size_t) n_frames * 1920 + 700);
        for (size_t i = 0; i < pcm.size(); i++) pcm[i] = 0.4f * std::sin(0.05f * i);
        mtmd_audio_stream_push(s, pcm.data(), pcm.size());
        mtmd_audio_stream_flush(s, true);
    }
    std::vector<float> fb(n_embd, 0.0f), row(n_embd);
    llama_token tok = LLAMA_TOKEN_NULL;
    int64_t n_samples = 0;
    for (llama_pos p = 0; err.empty(); p++) {
        const int32_t r = mtmd_audio_stream_step(s, tok);
        if (r == -1) break;
        if (r != 1) { err = fmt("step returned %d", r); break; }
        const float * e = mtmd_audio_stream_get_output_embd(s);
        for (int i = 0; i < n_embd; i++) row[i] = e[i] + fb[i];
        llama_batch_ext * b = llama_batch_ext_init(lctx);
        const llama_embd emb = { row.data(), 1, (size_t) n_embd };
        const int32_t idx = llama_batch_ext_add_embd(b, 0, emb);
        llama_batch_ext_set_pos(b, idx, &p);
        llama_batch_ext_set_output_embd(b, idx, true);
        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, b);
        llama_batch_ext_free(b);
        if (idx < 0 || rc != 0) { err = "backbone decode failed"; break; }
        tok = 5;
        const float * h_next = nullptr;
        bool stop = false;
        if (mtmd_helper_gen_audio_step_gen(gen, tok, llama_get_embeddings_ith(lctx, -1), &h_next, &stop) != 0 || !h_next) {
            err = fmt("step_gen failed at %d", (int) p);
            break;
        }
        std::string why;
        if (!check_embd(h_next, n_embd, why)) { err = "feedback: " + why; break; }
        fb.assign(h_next, h_next + n_embd);
        int32_t sr = 0;
        const char * data = nullptr;
        size_t len = 0;
        int64_t n = 0;
        if (mtmd_helper_gen_audio_get_output(gen, &sr, &data, &len, &n) != 0) { err = "get_output failed"; break; }
        int64_t nz = 0;
        for (int64_t i = 0; i < n; i++) nz += ((const float *) data)[i] != 0.0f;
        if (n > 0 && nz == 0) { err = "silent output"; break; }
        n_samples += n;
    }
    if (err.empty() && n_samples == 0) err = "no audio";
    if (s) mtmd_audio_stream_free(s);
    if (gen) mtmd_helper_gen_audio_free(gen);
    llama_free(lctx);
    return err;
}

static std::string check_one(const std::vector<std::string> & m, bool gpu) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? 99 : 0;
    llama_model * model = llama_model_load_from_file(m[2].c_str(), mp);
    if (!model) return "text model load failed";
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.n_threads = 4;
    cp.warmup = true;
    mtmd_context * mctx = mtmd_init_from_file(m[1].c_str(), model, cp);
    if (!mctx) {
        llama_model_free(model);
        return "mtmd_init_from_file failed";
    }
    std::string err;
    const std::string & modality = m[3];
    std::mt19937 rng(7);
    for (const auto & item : split(m[4], ';')) {
        if (!err.empty()) break;
        const auto kv = split(item, ':');
        if (kv.size() != 2) continue;
        if (kv[0] == "img") {
            for (const auto & sz : split(kv[1], ',')) {
                const auto wh = split(sz, 'x');
                const int W = atoi(wh[0].c_str()), H = atoi(wh[1].c_str());
                std::vector<unsigned char> px((size_t) W * H * 3);
                for (auto & p : px) p = (unsigned char) (rng() & 0xff);
                std::vector<mtmd_bitmap *> bms = { mtmd_bitmap_init(W, H, px.data()) };
                err = run_media(mctx, model, bms);
                mtmd_bitmap_free(bms[0]);
                if (!err.empty()) {
                    err = sz + ": " + err;
                    break;
                }
            }
        } else if (kv[0] == "vid") {
            // WxHxN: N frames of one video, each mergeable with the next
            for (const auto & sz : split(kv[1], ',')) {
                const auto whn = split(sz, 'x');
                const int W = atoi(whn[0].c_str()), H = atoi(whn[1].c_str()), N = atoi(whn[2].c_str());
                std::vector<mtmd_bitmap *> bms;
                for (int k = 0; k < N; k++) {
                    std::vector<unsigned char> px((size_t) W * H * 3);
                    for (auto & p : px) p = (unsigned char) (rng() & 0xff);
                    bms.push_back(mtmd_bitmap_init(W, H, px.data()));
                    mtmd_bitmap_set_mergeable(bms.back(), true);
                    mtmd_bitmap_set_is_video(bms.back(), true);
                }
                err = run_media(mctx, model, bms, true);
                for (auto * b : bms) mtmd_bitmap_free(b);
                if (!err.empty()) {
                    err = "vid " + sz + ": " + err;
                    break;
                }
            }
        } else if (kv[0] == "aud") {
            for (const auto & ns : split(kv[1], ',')) {
                const int N = atoi(ns.c_str());
                std::vector<float> pcm(N);
                for (int i = 0; i < N; i++) pcm[i] = 0.4f * std::sin(0.05f * i) + 0.05f * ((rng() % 1000) / 500.0f - 1.0f);
                std::vector<mtmd_bitmap *> bms = { mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()) };
                err = run_media(mctx, model, bms);
                mtmd_bitmap_free(bms[0]);
                if (!err.empty()) {
                    err = "aud " + ns + ": " + err;
                    break;
                }
            }
        } else if (kv[0] == "tts") {
            err = run_tts(mctx, model, modality, atoi(kv[1].c_str()));
            // chatterbox clones a speaker clip too, once the mmproj has the speaker side
            if (err.empty() && modality.rfind("tts-chatterbox", 0) == 0 && mtmd_support_audio(mctx)) {
                err = run_tts(mctx, model, modality, atoi(kv[1].c_str()), true);
                if (!err.empty()) err = "clip: " + err;
            }
        } else if (kv[0] == "dplx") {
            err = run_duplex(mctx, model, atoi(kv[1].c_str()));
            if (!err.empty()) err = "dplx: " + err;
        } else if (kv[0] == "strm") {
            for (const auto & ns : split(kv[1], ',')) {
                err = run_stream(mctx, model, atoi(ns.c_str()), false);
                if (err.empty() && std::string(m[0]).find("lfm3") != std::string::npos) {
                    err = run_stream(mctx, model, atoi(ns.c_str()), true);
                }
                if (!err.empty()) {
                    err = "strm " + ns + ": " + err;
                    break;
                }
            }
        }
    }
    mtmd_free(mctx);
    llama_model_free(model);
    return err;
}

static void init_logs() {
    llama_log_set(log_cb, nullptr);
    mtmd_log_set(log_cb, nullptr);
    mtmd_helper_log_set(log_cb, nullptr);
    if (getenv("MMPROJ_VERBOSE")) g_quiet = 0;
    llama_backend_init();
}

// `one`: a single manifest line on one device, in this process. `check`
// runs each in a child so an upstream abort or crash is a result, not the
// end of the run; the last line is `RESULT ok` or `RESULT <why>`.
static int cmd_one(const std::vector<std::string> & m, bool gpu) {
    init_logs();
    const std::string err = check_one(m, gpu);
    printf("RESULT %s\n", err.empty() ? "ok" : err.c_str());
    fflush(stdout);
    return err.empty() ? 0 : 1;
}

static std::string g_self;

static std::string run_child(const std::vector<std::string> & m, bool gpu) {
    std::string cmd = "'" + g_self + "' one";
    for (size_t i = 0; i < 5; i++) cmd += " '" + m[i] + "'";
    cmd += gpu ? " gpu" : " cpu";
    cmd += " 2>&1";
    FILE * p = popen(cmd.c_str(), "r");
    if (!p) return "cannot start child";
    char buf[8192];
    std::string result, why;
    while (fgets(buf, sizeof buf, p)) {
        std::string l(buf);
        if (l.rfind("RESULT ", 0) == 0) {
            result = l.substr(7);
            while (!result.empty() && result.back() == '\n') result.pop_back();
            continue;
        }
        if (!g_quiet) fputs(buf, stderr);
        if (l.find("GGML_ASSERT") != std::string::npos || l.find("GGML_ABORT") != std::string::npos ||
            l.find(".cpp:") != std::string::npos || l.find("error") != std::string::npos) {
            why = l;
            while (!why.empty() && why.back() == '\n') why.pop_back();
        }
    }
    const int st = pclose(p);
    if (!result.empty()) return result == "ok" ? "" : result;
    if (WIFSIGNALED(st)) return fmt("crashed (signal %d): %s", WTERMSIG(st), why.c_str());
    return fmt("died (status %d): %s", WIFEXITED(st) ? WEXITSTATUS(st) : -1, why.c_str());
}

static int cmd_check(const std::string & manifest, const std::string & devs, const std::string & filter) {
    if (getenv("MMPROJ_VERBOSE")) g_quiet = 0;
    FILE * f = fopen(manifest.c_str(), "r");
    if (!f) {
        fprintf(stderr, "cannot read %s\n", manifest.c_str());
        return 2;
    }
    char line[4096];
    int n = 0, n_fail = 0;
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (s.empty() || s[0] == '#') continue;
        const auto m = split(s, '\t');
        if (m.size() < 5) continue;
        if (!filter.empty() && m[0].find(filter) == std::string::npos) continue;
        for (int pass = 0; pass < 2; pass++) {
            const bool gpu = pass == 1;
            if ((gpu && devs == "cpu") || (!gpu && devs == "gpu")) continue;
            n++;
            std::string err = run_child(m, gpu);
            if (m[3] == "expect-fail" || m[3] == "expect-fail-run") {
                // a type upstream declares and cannot load: it must fail
                err = err.empty() ? "loaded, but upstream has no implementation to load it with" : "";
            }
            if (!err.empty()) n_fail++;
            printf("%-4s %-18s %s  %s\n", err.empty() ? "ok" : "FAIL", m[0].c_str(), gpu ? "gpu" : "cpu",
                   m[3] == "expect-fail" && err.empty() ? "(fails, as expected)" : err.c_str());
            fflush(stdout);
        }
    }
    fclose(f);
    printf("%s: %d of %d checks passed\n", n_fail ? "FAIL" : "PASS", n - n_fail, n);
    return n_fail ? 1 : 0;
}

int main(int argc, char ** argv) {
    g_self = argv[0];
    if (argc >= 8 && std::string(argv[1]) == "one") {
        return cmd_one({argv[2], argv[3], argv[4], argv[5], argv[6]}, std::string(argv[7]) == "gpu");
    }
    if (argc >= 4 && std::string(argv[1]) == "gen") return cmd_gen(argv[2], argv[3], argc > 4 ? argv[4] : "");
    if (argc >= 3 && std::string(argv[1]) == "check") {
        return cmd_check(argv[2], argc > 3 ? argv[3] : "both", argc > 4 ? argv[4] : "");
    }
    fprintf(stderr, "usage: %s gen <arch-fixtures-dir> <out-dir> [type] | check <manifest> [cpu|gpu|both] [type]\n", argv[0]);
    return 2;
}
